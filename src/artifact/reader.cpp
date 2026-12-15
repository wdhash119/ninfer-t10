#include "artifact/reader.h"

#include "artifact/compression.h"
#include "artifact/file_io.h"
#include "artifact/formats.h"
#include "artifact/gguf_catalog.h"
#include "artifact/layouts.h"
#include "artifact/xxh3.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ninfer::artifact {

namespace {

struct EntryFile {
    std::unique_ptr<InputFile> file;
    Directory directory;
    ArtifactId id{};
    std::uint64_t payload_start     = 0;
    std::uint64_t payload_alignment = kPayloadAlignment;
    std::uint32_t format_version    = 3;
    // The header every continuation part of this entry begins with, which is what a payload offset
    // has to skip to become an offset in the file behind it. A GGUF shard has none: its window
    // already spans the file from byte 0, so a payload offset is that shard's own byte offset.
    std::uint64_t continuation_header = kPayloadAlignment;
    // Set for a GGUF entry, which is not an artifact and so carries no artifact id, no components and
    // no checksums. The plan that binds its tensors reads the metadata from here.
    std::optional<GgufCatalog> gguf;
    // The alignment a stored object's offset honors: `kObjectAlignment` for a `.ninfer` file's own
    // objects, the file's `general.alignment` for weights that stay where GGUF put them.
    std::uint64_t stored_alignment = kObjectAlignment;
};

EntryFile open_entry(const std::filesystem::path& path, DirectoryRole role) {
    EntryFile out;
    out.file = std::make_unique<InputFile>(path);
    if (out.file->bytes() < kHeaderBytes) {
        throw ArtifactError(path.string() + ": file is smaller than an artifact header");
    }
    std::array<std::byte, kHeaderBytes> prefix{};
    out.file->read_exact(0, prefix);

    const bool is_v3 = std::equal(kEntryMagic.begin(), kEntryMagic.end(), prefix.begin());
    const bool is_v4 = std::equal(kEntryMagicV4.begin(), kEntryMagicV4.end(), prefix.begin());
    if (!is_v3 && !is_v4) {
        if (std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, prefix.begin()) &&
            prefix[kEntryMagic.size() - 1] == std::byte{2}) {
            throw ArtifactError(
                path.string() +
                ": NInfer v2 artifact is not supported. Upgrade to v3 with: "
                "python3 tools/upgrade_ninfer_v2_to_v3.py INPUT.ninfer OUTPUT.ninfer");
        }
        throw ArtifactError(path.string() + ": expected NInfer v3/v4 entry magic");
    }

    std::string text;
    if (is_v3) {
        out.format_version    = 3;
        out.payload_alignment = kPayloadAlignment;
        const auto json_bytes = read_u64_le(prefix.data() + 8);
        if (!json_bytes || json_bytes > out.file->bytes() - kHeaderBytes ||
            json_bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError(path.string() + ": invalid directory length");
        }
        std::copy_n(prefix.begin() + 16, out.id.size(), out.id.begin());
        text.resize(static_cast<std::size_t>(json_bytes));
        out.file->read_exact(kHeaderBytes,
                             std::as_writable_bytes(std::span(text.data(), text.size())));
        out.directory =
            parse_directory(parse_json(text, "artifact directory"), path.filename().string(), role);
        out.directory.format_version               = 3;
        out.directory.payload_alignment            = kPayloadAlignment;
        out.directory.directory_stored_bytes       = json_bytes;
        out.directory.directory_uncompressed_bytes = json_bytes;
        out.payload_start = align_up(checked_add(kHeaderBytes, json_bytes, "metadata end"),
                                     kPayloadAlignment, "entry payload start");
    } else {
        out.format_version = 4;
        if (out.file->bytes() < kV4HeaderBytes) {
            throw ArtifactError(path.string() + ": truncated v4 header");
        }
        std::array<std::byte, kV4HeaderBytes> raw{};
        out.file->read_exact(0, raw);
        const V4Header h = decode_v4_header(raw.data());
        if (h.header_bytes != kV4HeaderBytes || (h.flags & ~kV4KnownFlags) != 0 ||
            h.reserved != 0) {
            throw ArtifactError(path.string() + ": unsupported or malformed v4 header");
        }
        if (h.payload_alignment < kPayloadAlignment ||
            (h.payload_alignment & (h.payload_alignment - 1)) != 0) {
            throw ArtifactError(path.string() + ": invalid v4 payload_alignment");
        }
        if (!h.directory_stored_bytes || !h.directory_uncompressed_bytes ||
            h.directory_stored_bytes > out.file->bytes() - kV4HeaderBytes ||
            h.directory_uncompressed_bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError(path.string() + ": invalid v4 directory length");
        }
        out.id                = h.id;
        out.payload_alignment = h.payload_alignment;
        out.continuation_header = h.payload_alignment;
        const auto min_payload =
            align_up(checked_add(kV4HeaderBytes, h.directory_stored_bytes, "v4 metadata end"),
                     h.payload_alignment, "v4 entry payload start");
        if (h.payload_offset < min_payload || (h.payload_offset % h.payload_alignment) != 0 ||
            h.payload_offset > out.file->bytes()) {
            throw ArtifactError(path.string() + ": invalid v4 payload_offset");
        }
        out.payload_start = h.payload_offset;

        if ((h.flags & kV4FlagDirectoryZstd) != 0) {
            std::vector<std::byte> compressed(static_cast<std::size_t>(h.directory_stored_bytes));
            out.file->read_exact(kV4HeaderBytes, compressed);
            text.resize(static_cast<std::size_t>(h.directory_uncompressed_bytes));
            decompress_block(CompressionCodec::Zstd, compressed,
                             std::as_writable_bytes(std::span(text.data(), text.size())));
        } else {
            if (h.directory_stored_bytes != h.directory_uncompressed_bytes) {
                throw ArtifactError(path.string() +
                                    ": uncompressed v4 directory length mismatch");
            }
            text.resize(static_cast<std::size_t>(h.directory_uncompressed_bytes));
            out.file->read_exact(kV4HeaderBytes,
                                 std::as_writable_bytes(std::span(text.data(), text.size())));
        }
        if (h.directory_xxh3 != 0) {
            const std::uint64_t actual = xxh3_64bits(text);
            if (actual != h.directory_xxh3) {
                throw ArtifactError(path.string() + ": v4 directory XXH3 mismatch (got " +
                                    format_xxh3_hex(actual) + ", expected " +
                                    format_xxh3_hex(h.directory_xxh3) + ")");
            }
        }
        out.directory =
            parse_directory(parse_json(text, "artifact directory"), path.filename().string(), role);
        out.directory.format_version               = 4;
        out.directory.payload_alignment            = h.payload_alignment;
        out.directory.directory_stored_bytes       = h.directory_stored_bytes;
        out.directory.directory_uncompressed_bytes = h.directory_uncompressed_bytes;
    }

    const auto expected =
        checked_add(out.payload_start, out.directory.files[0].payload_bytes, "entry length");
    if (expected != out.file->bytes()) {
        throw ArtifactError(path.string() + ": entry length differs from directory");
    }
    return out;
}

// `gguf.h`'s magic. The entry's first four bytes decide which container opens: a GGUF is weights
// that stay where they are, NInfer's magic is an artifact that carries its own directory.
constexpr std::array<std::byte, 4> kGgufMagic{
    std::byte{'G'}, std::byte{'G'}, std::byte{'U'}, std::byte{'F'},
};

bool opens_gguf(const std::filesystem::path& path) {
    const InputFile file(path);
    if (file.bytes() < kGgufMagic.size()) { return false; }
    std::array<std::byte, kGgufMagic.size()> prefix{};
    file.read_exact(0, prefix);
    return std::equal(kGgufMagic.begin(), kGgufMagic.end(), prefix.begin());
}

// The 16 bytes a `.ninfer` writer stamps into its header as an artifact's identity, which models use
// to key a loaded instance. A GGUF has no such field, so derive it from what a rewrite of one release
// keeps and a different release does not: its architecture, tensor count, weight bytes and the shape
// of each shard. Two GGUFs with the same architecture, size and shard layout are the same model as
// far as the container can tell, which is the most an identity built without reading weight bytes
// can honestly claim.
// The entry's identity spelled out. A cache key has to say which model its bytes belong to, and sixteen
// bytes are not something a file name or a header carries usefully.
[[nodiscard]] std::string id_text(const ArtifactId& id) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(id.size() * 2);
    for (const std::byte byte : id) {
        out += kDigits[std::uint8_t(byte) >> 4U];
        out += kDigits[std::uint8_t(byte) & 0xFU];
    }
    return out;
}

ArtifactId gguf_artifact_id(const GgufCatalog& catalog) {
    std::string signature = catalog.architecture() + "|" +
                            std::to_string(catalog.tensors().size()) + "|" +
                            std::to_string(catalog.payload_bytes());
    for (const auto& shard : catalog.shards()) {
        signature += "|" + std::to_string(shard.bytes) + ":" + std::to_string(shard.tensor_count);
    }
    const std::uint64_t low = xxh3_64bits(signature);
    // A second pass over a different message, so the two halves carry different bits rather than one
    // value widened.
    signature += "#";
    const std::uint64_t high = xxh3_64bits(signature);
    ArtifactId out{};
    for (unsigned byte = 0; byte < 8; ++byte) {
        out[byte]      = std::byte((low >> (8 * byte)) & 0xff);
        out[8 + byte]  = std::byte((high >> (8 * byte)) & 0xff);
    }
    return out;
}

// The directory a GGUF supports being read as.
//
// It states what the file states and no more: one tensor object per stored tensor that has an object
// format, at the payload offset the catalogue computed for it, ordered by payload offset the way a
// writer orders the objects it lays out. Components, config, bindings, uses and resources name the
// tensors as a model uses them, which a GGUF does not know; the loader's plan supplies those, and
// tensors whose ggml type has no object format stay in `Reader::gguf()` for it to report.
Directory gguf_directory(const GgufCatalog& catalog) {
    std::vector<const GgufTensor*> stored;
    stored.reserve(catalog.tensors().size());
    for (const auto& [name, tensor] : catalog.tensors()) {
        const auto naming = ggml_object_naming(tensor.type);
        if (!naming) { continue; } // no object format: the plan's to name and explain
        // A block layout puts each block inside one row, so it describes a matrix whose columns are a
        // whole number of blocks. A release whose columns are shorter than a block, or not a whole
        // number of them, has blocks straddling two rows, and no row geometry can say which row a
        // block's bytes belong to -- which is what an Op addressing rows has to know. Padding the
        // columns is the converter's job, and a GGUF row is copied without padding, so such a tensor
        // stays in the catalogue where a plan can report it instead of becoming a wrong object.
        if (naming->layout == "gguf_blocks_v1") {
            const auto block = ggml_block_shape(tensor.type);
            if (!block || tensor.shape.empty() || tensor.shape.back() % block->elements) { continue; }
        }
        stored.push_back(&tensor);
    }
    std::sort(stored.begin(), stored.end(),
              [](const GgufTensor* left, const GgufTensor* right) {
                  if (left->shard != right->shard) { return left->shard < right->shard; }
                  return left->data_offset < right->data_offset;
              });

    Directory directory;
    directory.format_version    = 3;
    directory.payload_alignment = catalog.alignment();
    directory.payload_bytes     = catalog.payload_bytes();
    directory.files             = catalog.file_records();
    for (const GgufTensor* tensor : stored) {
        const auto naming = ggml_object_naming(tensor->type);
        TensorObject object;
        object.id     = tensor->name;
        object.format = std::string(naming->format);
        object.layout = std::string(naming->layout);
        object.offset = catalog.payload_offset(tensor->name);
        object.bytes  = tensor->bytes;
        // A block layout describes a matrix, and a GGUF stack of them -- an expert bank -- is
        // addressed by its flattened rows, matrix-major, exactly as the file holds them. Words and
        // integers keep the rank the file states.
        if (naming->layout == "gguf_blocks_v1" && tensor->shape.size() != 2) {
            object.shape = Shape{tensor->rows(), tensor->shape.back()};
        } else {
            object.shape = Shape(tensor->shape.begin(), tensor->shape.end());
        }
        directory.object_index.emplace(object.id, ObjectHandle{directory.objects.size()});
        directory.objects.push_back(std::move(object));
    }
    directory.metadata = Json{{"container", "gguf"},
                              {"gguf_version", catalog.shards().front().version},
                              {"architecture", catalog.architecture()},
                              {"shards", catalog.shards().size()}};
    return directory;
}

// Open a GGUF, or a llama.cpp split of them, as an artifact-shaped entry: the weight bytes are the
// payload, the tensor directory becomes objects, and every read resolves to one contiguous range of
// the shard that holds it. Nothing is copied, and nothing of the file is rewritten -- a release is
// read where it lies.
//
// The alignment that holds is the file's `general.alignment` (32 unless the release raised it), not
// the 256 a `.ninfer` writer keeps between objects. Reads that want O_DIRECT need 4096, so a tensor
// whose rows begin inside a sector is read buffered; `segments()` says which file and where.
EntryFile open_gguf(const std::filesystem::path& path) {
    EntryFile out;
    out.file               = std::make_unique<InputFile>(path);
    out.gguf               = GgufCatalog(path);
    const GgufCatalog& catalog = *out.gguf;
    out.directory          = gguf_directory(catalog);
    out.id                 = gguf_artifact_id(catalog);
    // A GGUF file has no header of its own to step over: its payload window already covers it from
    // byte 0, which is what makes a payload offset in one file equal that file's own byte offset.
    out.payload_start      = 0;
    out.continuation_header = 0;
    out.payload_alignment  = catalog.alignment();
    out.stored_alignment   = catalog.alignment();
    out.format_version     = 3;
    return out;
}

ArtifactId combined_id(const ArtifactId& base, std::span<const ArtifactId> overlays) {
    std::uint64_t low  = 0xcbf29ce484222325ULL;
    std::uint64_t high = 0x6c62272e07bb0142ULL;
    const auto mix     = [&](const ArtifactId& id) {
        for (const std::byte byte : id) {
            low  = (low ^ std::to_integer<std::uint64_t>(byte)) * 0x100000001b3ULL;
            high = (high ^ std::to_integer<std::uint64_t>(byte) ^ (low >> 56)) * 0x100000001b3ULL;
        }
    };
    mix(base);
    for (const ArtifactId& id : overlays) { mix(id); }
    ArtifactId out{};
    for (unsigned i = 0; i < 8; ++i) {
        out[i]     = std::byte((low >> (8 * i)) & 0xff);
        out[8 + i] = std::byte((high >> (8 * i)) & 0xff);
    }
    return out;
}

void shift_handles(Binding& binding, std::size_t first) {
    for (Part& part : binding.parts) { part.object.index += first; }
}

void merge_overlay(Directory& base, Directory overlay, const std::filesystem::path& path,
                   std::size_t ordinal) {
    const std::string file = path.filename().string();
    const auto owned       = [&](std::string_view parameter) {
        return std::any_of(
            overlay.components.begin(), overlay.components.end(),
            [&](const auto& component) { return parameter.starts_with(component.first + "/"); });
    };
    for (const auto& [name, component] : overlay.components) {
        if (!base.components.contains(*component.target)) {
            throw ArtifactError(file + ": " + name + " targets " + *component.target +
                                ", which the base artifact lacks");
        }
        if (base.components.erase(name) != 0) {
            const std::string prefix = name + "/";
            std::erase_if(base.bindings,
                          [&](const auto& entry) { return entry.first.starts_with(prefix); });
            std::erase_if(base.uses,
                          [&](const auto& entry) { return entry.first.first.starts_with(prefix); });
        }
    }
    const std::size_t first = base.objects.size();
    const std::uint64_t align =
        std::max(base.payload_alignment, overlay.payload_alignment);
    const std::uint64_t logical  = align_up(base.payload_bytes, align, "overlay start");
    const std::string namespace_ = "overlay" + std::to_string(ordinal) + ":";
    for (Object& object : overlay.objects) {
        std::visit(
            [&](auto& value) {
                value.id     = namespace_ + value.id;
                value.offset = checked_add(value.offset, logical, "overlay object offset");
            },
            object);
        base.object_index.emplace(object_id(object), ObjectHandle{base.objects.size()});
        base.objects.push_back(std::move(object));
    }
    for (auto& dv : overlay.derived_views) {
        dv.source_object.index += first;
        dv.object.index += first;
        base.derived_views.push_back(std::move(dv));
    }
    for (auto& [name, binding] : overlay.bindings) {
        if (!owned(name)) {
            throw ArtifactError(file + ": " + name + " lies outside the overlay's components");
        }
        shift_handles(binding, first);
        base.bindings.emplace(name, std::move(binding));
    }
    for (auto& [key, use] : overlay.uses) {
        if (!owned(key.first)) {
            throw ArtifactError(file + ": the use of " + key.first +
                                " lies outside the overlay's components");
        }
        for (auto& [role, binding] : use.auxiliaries) { shift_handles(binding, first); }
        base.uses.emplace(key, std::move(use));
    }
    for (auto& [name, component] : overlay.components) {
        for (auto& [role, handle] : component.resources) { handle.index += first; }
        base.components.emplace(name, std::move(component));
    }
    base.files.push_back(FileRecord{.path          = std::filesystem::absolute(path).string(),
                                    .payload_bytes = overlay.files[0].payload_bytes,
                                    .logical_begin = logical});
    base.payload_bytes =
        checked_add(logical, overlay.files[0].payload_bytes, "total payload bytes");
    if (overlay.format_version > base.format_version) {
        base.format_version = overlay.format_version;
    }
}

} // namespace

struct Reader::Impl {
    std::filesystem::path entry;
    Directory directory;
    ArtifactId id{};
    ArtifactId entry_id{};
    std::uint32_t entry_format_version = 3;
    std::uint64_t part_payload_start   = kPayloadAlignment;
    std::vector<std::uint64_t> payload_starts;
    std::uint64_t file_bytes = 0;
    mutable std::mutex files_mutex;
    mutable std::vector<std::unique_ptr<InputFile>> files;
    mutable std::vector<std::optional<WeightGeometry>> geometries;
    // Objects belonging to v4 entries/overlays or referenced as derived views allow pre-packed layouts.
    std::vector<bool> allow_prepacked;
    // The alignment each object's stored offset honors, which is the container's, not the placement a
    // materialized weight takes.
    std::vector<std::uint64_t> stored_alignments;
    // Set when the entry was a GGUF rather than an artifact, which the plan layer reads to recover
    // what the container cannot state in objects.
    std::optional<GgufCatalog> gguf;
    // The entry's computed objects, indexed like the directory's: set for an object whose bytes are
    // produced from another object's, empty for one the files hold. `computed` holds the bytes once
    // they have been produced, which adopt_plan does at open so a plan is refused before anything
    // downstream can read a half-checked weight.
    std::vector<std::optional<DerivedObject>> derived;
    mutable std::vector<Bytes> computed;
    // Resource bytes adopted directly from a caller, indexed like the directory's objects. An engaged
    // slot is a resource the Reader owns; no file record or logical payload range belongs to it.
    std::vector<std::optional<Bytes>> memory_resources;
    // The cache of computed weights, when the caller named one. Only an entry that takes a plan has one,
    // because only a plan computes: a `.ninfer` artifact states its own weights and has nothing to keep.
    std::optional<Sidecar> sidecar;
    std::function<void(std::string_view)> sidecar_progress;

    Impl(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays,
         const SidecarOptions& sidecar_options)
        : entry(path) {
        // The entry's first four bytes choose the container. A GGUF is weights that stay where their
        // release put them, so it opens without overlays: an overlay is a NInfer artifact, and
        // nothing in this tree writes one against a GGUF's tensor names yet.
        const bool gguf_entry = opens_gguf(entry);
        if (gguf_entry && !overlays.empty()) {
            throw ArtifactError(entry.string() + ": a GGUF entry does not take overlays");
        }
        EntryFile base =
            gguf_entry ? open_gguf(entry) : open_entry(entry, DirectoryRole::Artifact);
        directory            = std::move(base.directory);
        gguf                 = std::move(base.gguf);
        entry_id             = base.id;
        entry_format_version = base.format_version;
        part_payload_start   = base.continuation_header;
        file_bytes           = checked_add(base.payload_start, directory.payload_bytes, "file bytes");
        file_bytes           = checked_add(
            file_bytes,
            checked_mul(directory.files.size() - 1, part_payload_start, "continuation headers"),
            "file bytes");
        files.resize(directory.files.size());
        files[0] = std::move(base.file);
        payload_starts.assign(directory.files.size(), part_payload_start);
        payload_starts[0] = base.payload_start;
        allow_prepacked.assign(directory.objects.size(), base.format_version >= 4);
        // A `.ninfer` writer starts every object at `kObjectAlignment`; a GGUF leaves each weight at
        // the offset its release gave it, which is only `general.alignment`-aligned. Each object
        // carries the alignment its container keeps, so neither is checked against the other.
        stored_alignments.assign(directory.objects.size(), base.stored_alignment);

        std::vector<ArtifactId> overlay_ids;
        for (std::size_t i = 0; i < overlays.size(); ++i) {
            EntryFile layer             = open_entry(overlays[i], DirectoryRole::Overlay);
            const std::size_t added_cnt = layer.directory.objects.size();
            const bool layer_prepacked  = layer.format_version >= 4;
            // An overlay is always a `.ninfer` artifact -- a GGUF entry refuses them -- so its
            // objects carry the alignment that format's writer keeps, at the handles they join.
            const std::uint64_t layer_stored = layer.stored_alignment;
            file_bytes                  = checked_add(file_bytes, layer.file->bytes(), "file bytes");
            merge_overlay(directory, std::move(layer.directory), overlays[i], i);
            files.push_back(std::move(layer.file));
            payload_starts.push_back(layer.payload_start);
            overlay_ids.push_back(layer.id);
            allow_prepacked.insert(allow_prepacked.end(), added_cnt, layer_prepacked);
            stored_alignments.insert(stored_alignments.end(), added_cnt, layer_stored);
        }
        for (const auto& dv : directory.derived_views) {
            if (dv.object.index < allow_prepacked.size()) {
                allow_prepacked[dv.object.index] = true;
            }
        }
        id = overlays.empty() ? entry_id : combined_id(entry_id, overlay_ids);
        if (!sidecar_options.directory.empty() && sidecar_options.mode != SidecarMode::Off) {
            // Only an entry that can take a plan has anything to keep, and a caller sets the mode once for
            // a whole run: a `.ninfer` artifact in that run simply uses none of it, which `stats` shows
            // as a cache that was never looked at.
            if (gguf) {
                // The key has to name the model whose bytes are cached, and the directory has to resolve
                // the way a file record does -- absolutely, so that it is found from wherever the entry's
                // own files are.
                auto directory = sidecar_options.directory;
                std::error_code error;
                if (const auto absolute = std::filesystem::absolute(directory, error); !error) {
                    directory = absolute;
                }
                sidecar.emplace(std::move(directory), id_text(id), sidecar_options.mode);
            }
        }
        sidecar_progress = sidecar_options.progress;
        geometries.resize(directory.objects.size());
        derived.assign(directory.objects.size(), std::nullopt);
        computed.resize(directory.objects.size());
        memory_resources.resize(directory.objects.size());
    }

    InputFile& file(std::size_t index) const {
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        const std::lock_guard lock(files_mutex);
        if (!files[index]) {
            const auto& record = directory.files[index];
            auto input         = std::make_unique<InputFile>(entry.parent_path() / *record.path);
            // A GGUF shard is a whole file of another container, so none of the part-header checks
            // below apply to it: it carries no NInfer header, and its payload begins at its own byte
            // 0 -- which is what makes `payload_starts` the identity mapping the catalogue assumes.
            if (gguf) {
                files[index] = std::move(input);
                return *files[index];
            }
            if (entry_format_version == 3) {
                std::array<std::byte, kHeaderBytes> header{};
                input->read_exact(0, header);
                if (!std::equal(kPartMagic.begin(), kPartMagic.end(), header.begin()) ||
                    read_u64_le(header.data() + 8) != index ||
                    !std::equal(entry_id.begin(), entry_id.end(), header.begin() + 16)) {
                    throw ArtifactError(*record.path +
                                        ": continuation header does not belong to this entry");
                }
                if (input->bytes() !=
                    checked_add(kPayloadAlignment, record.payload_bytes, "part length")) {
                    throw ArtifactError(*record.path +
                                        ": continuation length differs from directory");
                }
            } else {
                std::array<std::byte, kV4HeaderBytes> raw{};
                input->read_exact(0, raw);
                const V4Header h = decode_v4_header(raw.data());
                if (!std::equal(kPartMagicV4.begin(), kPartMagicV4.end(), raw.begin()) ||
                    h.header_bytes != kV4HeaderBytes || h.directory_stored_bytes != index ||
                    !std::equal(entry_id.begin(), entry_id.end(), h.id.begin()) ||
                    h.payload_offset != part_payload_start) {
                    throw ArtifactError(*record.path +
                                        ": v4 continuation header does not belong to this entry");
                }
                if (input->bytes() !=
                    checked_add(part_payload_start, record.payload_bytes, "v4 part length")) {
                    throw ArtifactError(*record.path +
                                        ": v4 continuation length differs from directory");
                }
            }
            files[index] = std::move(input);
        }
        return *files[index];
    }
};

Reader::Reader(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays,
               SidecarOptions sidecar)
    : impl_(std::make_unique<Impl>(path, overlays, sidecar)) {}

Reader::~Reader()                            = default;
Reader::Reader(Reader&&) noexcept            = default;
Reader& Reader::operator=(Reader&&) noexcept = default;

const Directory& Reader::directory() const noexcept { return impl_->directory; }

const ArtifactId& Reader::artifact_id() const noexcept { return impl_->id; }

const GgufCatalog* Reader::gguf() const noexcept { return impl_->gguf ? &*impl_->gguf : nullptr; }

// A plan says what a GGUF cannot: which tensor, or which runs of which tensor, each logical parameter
// is; what activation multiplies it; and what the model's shape is. It is merged only after every
// reference in it has been resolved against the objects this Reader already holds, so a plan that
// mistypes a name or drifts from the release's geometry fails here, at open, where the message can
// name the file -- not later, as an unbound parameter or a wrong-length read.
void Reader::adopt_plan(const LoadPlan& incoming) {
    if (!impl_->gguf) {
        throw ArtifactError(impl_->entry.string() +
                            ": only an entry that lacks its own semantics takes a plan, and a "
                            "`.ninfer` artifact states its components, bindings and uses");
    }
    const Directory& plan = incoming.semantics;
    auto& directory = impl_->directory;
    std::vector<std::string> ids; // the computed ids already claimed, including within this plan
    if (!plan.objects.empty() || !plan.derived_views.empty() || !plan.files.empty()) {
        throw ArtifactError(impl_->entry.string() +
                            ": a plan that brings weight bytes of its own needs somewhere to keep "
                            "them, which is the sidecar's decision and not a plan's");
    }
    // A computed object's bytes are produced here, at open: that is what proves the object the plan
    // declares is the object its source and transform produce, rather than a plausible weight whose
    // values belong to someone else. Nothing lands in the entry until every reference in the plan has
    // resolved, because a plan refused halfway would leave the entry holding a set of computed objects
    // and half its parameters -- and the caller's next attempt would then fail with "an object with this
    // id is already here" instead of the mistake it actually made.
    const std::size_t stored_objects = directory.objects.size();
    std::vector<TensorObject> prospective;
    // One entry per derived object, in plan order -- so a hit's slot is empty, and the commit loop may
    // index by the object rather than by the subset that happened to be computed.
    std::vector<Bytes> produced;
    // A cached copy stands in for computed bytes at the same index. It is kept apart from `produced`
    // because the two join the entry differently: one is a weight in a file, the other is bytes the
    // Reader holds.
    std::vector<std::optional<SidecarHit>> kept;
    prospective.reserve(incoming.derived.size());
    produced.reserve(incoming.derived.size());
    kept.reserve(incoming.derived.size());
    const auto derived_start = std::chrono::steady_clock::now();
    auto last_report         = derived_start;
    std::size_t computed_cnt = 0;
    const auto emit_progress = [&](const std::string& message) {
        if (impl_->sidecar_progress) { impl_->sidecar_progress(message); }
    };
    if (impl_->sidecar && !incoming.derived.empty()) {
        emit_progress("sidecar: checking " + std::to_string(incoming.derived.size()) +
                      " derived weights (mode=" +
                      std::string(sidecar_mode_name(impl_->sidecar->mode())) + ", file=" +
                      impl_->sidecar->pack_path().filename().string() + ")");
    }
    for (std::size_t index = 0; index < incoming.derived.size(); ++index) {
        const auto& spec    = incoming.derived[index];
        const auto id       = std::string(spec.object.id);
        const ObjectHandle handle{stored_objects + index};
        if (directory.object_index.contains(id) ||
            std::ranges::find(ids, id) != ids.end()) {
            throw ArtifactError(id + ": the entry already holds an object with this id, or the plan "
                                    "lists the same computed object twice");
        }
        ids.emplace_back(id);
        if (spec.handle.index != handle.index) {
            throw ArtifactError(id + ": the plan numbers it object " +
                                std::to_string(spec.handle.index) + ", and the entry would give it " +
                                std::to_string(handle.index) +
                                ": a plan numbers its computed objects in the order it lists them");
        }
        if (spec.source.index >= stored_objects) {
            throw ArtifactError(id + ": its source is not an object the entry opened");
        }
        if (!std::holds_alternative<TensorObject>(directory.object(spec.source))) {
            throw ArtifactError(id + ": its source is a resource, not a tensor");
        }
        if (spec.second_source.index != std::numeric_limits<std::size_t>::max()) {
            if (spec.transform != DerivedTransform::Concatenate) {
                throw ArtifactError(id + ": only concatenate takes a second source");
            }
            if (spec.second_source.index >= stored_objects) {
                throw ArtifactError(id + ": its second source is not an object the entry opened");
            }
            if (!std::holds_alternative<TensorObject>(directory.object(spec.second_source))) {
                throw ArtifactError(id + ": its second source is a resource, not a tensor");
            }
        } else if (spec.transform == DerivedTransform::Concatenate) {
            throw ArtifactError(id + ": concatenate needs a second source");
        }
        // A computed object's source is always an object the entry opened, which the range check above
        // is what says: a plan cannot chain one computed object onto another, because the cache that
        // held the first would then have to know what produced it.
        if (spec.transform == DerivedTransform::GatherRows ||
            spec.transform == DerivedTransform::GatherColumns) {
            if (spec.gather.empty()) {
                throw ArtifactError(id + ": a gather needs at least one source range");
            }
            const auto& source = directory.tensor(spec.source);
            const auto elements = weight_element_count(source.shape);
            if (spec.transform == DerivedTransform::GatherColumns && source.shape.size() != 2) {
                throw ArtifactError(id + ": gather_columns requires a two-dimensional source");
            }
            for (const auto& part : spec.gather) {
                const auto limit = spec.transform == DerivedTransform::GatherRows
                                       ? elements
                                       : source.shape[1];
                if (part.object.index != spec.source.index || part.begin >= part.end ||
                    part.end > limit) {
                    throw ArtifactError(id + ": a gather range does not belong to its source object or "
                                            "ends past its last element/column");
                }
            }
        } else if (!spec.gather.empty()) {
            throw ArtifactError(id + ": only gather_rows or gather_columns takes source ranges");
        }
        //
        // A transform that reads its source's values is a function of them, and this entry's id names
        // the container rather than its numbers: two releases quantized and laid out alike share an id
        // while their weights differ, so the cache key has to carry the bytes those values were. That
        // read is taken here, once, and handed to the derivation -- a miss digests and computes from the
        // same bytes, and a hit wastes only the read that makes the hit safe. A transform that reads its
        // source's shape alone is never read at all.
        std::optional<Bytes> source_values;
        std::optional<Bytes> second_values;
        std::optional<std::uint64_t> second_xxh3;
        std::optional<SidecarKey> key;
        if (spec.second_source.index != std::numeric_limits<std::size_t>::max()) {
            second_values = read_object(spec.second_source);
            second_xxh3 = xxh3_64bits(*second_values);
        }
        if (impl_->sidecar) {
            std::optional<std::uint64_t> source_xxh3;
            if (derived_reads_source(spec.transform)) {
                source_values = read_object(spec.source);
                source_xxh3    = xxh3_64bits(*source_values);
            }
            key = impl_->sidecar->key_for(spec, directory.tensor(spec.source).id, source_xxh3,
                                          spec.second_source.index != std::numeric_limits<std::size_t>::max()
                                              ? directory.tensor(spec.second_source).id
                                              : std::string_view{},
                                          second_xxh3);
        }
        const auto compute = [&] {
            // A head-order gather follows from the widths, so its source is consulted for its shape and
            // not read: pulling a multi-megabyte projection through the reader to produce four bytes per
            // column would spend the load on values nothing looks at.
            Bytes values;
            if (derived_reads_source(spec.transform)) {
                // The bytes the digest was taken over, or -- with no cache to ask -- the read the
                // derivation would have made anyway. Reset after the move: a moved-from vector is
                // empty, and empty is not the same claim as "no read has been taken yet".
                if (source_values.has_value()) {
                    values = std::move(*source_values);
                    source_values.reset();
                } else {
                    values = read_object(spec.source);
                }
            }
            auto fresh = derive_bytes(spec.object, directory.tensor(spec.source), values,
                                      spec.transform, spec.channels, spec.gather,
                                      second_values.has_value() ? std::move(*second_values)
                                                                : std::span<const std::byte>{},
                                      spec.second_source.index != std::numeric_limits<std::size_t>::max()
                                          ? &directory.tensor(spec.second_source)
                                          : nullptr);
            if (fresh.size() != spec.object.bytes) {
                throw ArtifactError(id + ": its transform produced " + std::to_string(fresh.size()) +
                                    " bytes, and the plan declares " +
                                    std::to_string(spec.object.bytes));
            }
            return fresh;
        };

        // The cache is asked first, because not computing is the whole point of it.
        if (impl_->sidecar) {
            if (const auto located = impl_->sidecar->locate(*key, spec.object.bytes)) {
                if (impl_->sidecar->mode() != SidecarMode::Refresh) {
                    prospective.emplace_back(spec.object);
                    produced.emplace_back(); // parallel: these bytes come from a file, not from here
                    kept.emplace_back(located);
                    continue;
                }
                // `refresh` computes anyway, because it is the only mode that can tell a cached copy of
                // what *this* entry computes from a cached copy of what some older rule computed.
                const auto fresh  = compute();
                const auto cached = impl_->sidecar->read(*located);
                if (cached && *cached == fresh) {
                    (void) impl_->sidecar->write(*key, fresh); // rewrite: that is what was asked for
                    prospective.emplace_back(spec.object);
                    produced.emplace_back();
                    kept.emplace_back(located);
                    continue;
                }
                // Either the payload could not be read, or it vouched for bytes this entry would not have
                // produced -- the second being the case `refresh` exists for, since a payload consistent
                // with a hash rewritten to cover it is a copy of an older rule and nothing else can tell.
                // The answer is the bytes just computed, and the stale copy is replaced rather than served
                // or made a failure: a cache the caller suspects is a cache they asked to be fixed.
                impl_->sidecar->replaced_one();
                (void) impl_->sidecar->write(*key, fresh);
                prospective.emplace_back(spec.object);
                produced.emplace_back(std::move(fresh));
                kept.emplace_back(std::nullopt);
                continue;
            }
        }
        // Nothing usable was cached: compute it, and leave a copy for the next load if the mode writes.
        auto bytes = compute();
        ++computed_cnt;
        if (impl_->sidecar) { (void) impl_->sidecar->write(*key, bytes); }
        prospective.emplace_back(spec.object);
        produced.emplace_back(std::move(bytes));
        kept.emplace_back(std::nullopt);
        if (impl_->sidecar_progress) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_report >= std::chrono::seconds(2)) {
                last_report = now;
                const double sec = std::chrono::duration<double>(now - derived_start).count();
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "sidecar: %zu/%zu derived weights (hits=%zu, computed=%zu, %.1fs)",
                              index + 1, incoming.derived.size(),
                              impl_->sidecar ? impl_->sidecar->stats().hits : std::size_t{0},
                              computed_cnt, sec);
                emit_progress(buf);
            }
        }
    }
    if (impl_->sidecar) {
        if (impl_->sidecar->stats().writes > 0) {
            emit_progress("sidecar: committing " +
                          std::to_string(impl_->sidecar->stats().writes) + " weights to " +
                          impl_->sidecar->pack_path().filename().string());
        }
        (void) impl_->sidecar->commit();
        if (!incoming.derived.empty()) {
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - derived_start)
                    .count();
            const auto st = impl_->sidecar->stats();
            char buf[224];
            std::snprintf(buf, sizeof(buf),
                          "sidecar: ready %zu/%zu derived weights (hits=%zu, written=%zu, "
                          "replaced=%zu, %.1fs)",
                          incoming.derived.size(), incoming.derived.size(), st.hits, st.writes,
                          st.replaced, sec);
            emit_progress(buf);
        }
    }

    // A planned Binding may name a computed object that is not in the entry yet, so a handle resolves
    // against the stored objects and these prospective ones together. A null means the plan named a
    // handle nothing fills, which is refused below.
    const auto tensor_at = [&](std::size_t number) -> const TensorObject* {
        if (number < stored_objects) {
            const auto& object = directory.object(ObjectHandle{number});
            return std::holds_alternative<TensorObject>(object)
                       ? &std::get<TensorObject>(object)
                       : nullptr;
        }
        const auto offset = number - stored_objects;
        return offset < prospective.size() ? &prospective[offset] : nullptr;
    };

    // One Binding's parts, checked against the objects that will exist once the plan is adopted. The
    // same rule covers a Use's auxiliaries: an `input_columns` array that ends past its tensor reads a
    // neighbour's bytes as indices, and every element total still adds up.
    const auto check_binding = [&](const Binding& binding, std::string_view what) {
        if (binding.parts.empty() || binding.elements == 0) {
            throw ArtifactError(std::string(what) + ": a planned Binding covers no elements");
        }
        for (const auto& part : binding.parts) {
            const auto* tensor = tensor_at(part.object.index);
            if (!tensor || part.begin >= part.end) {
                throw ArtifactError(std::string(what) + ": its Binding names elements " +
                                    std::to_string(part.begin) + ".." + std::to_string(part.end) +
                                    " of object " + std::to_string(part.object.index) +
                                    ", which the entry does not hold");
            }
            // The range has to lie inside the tensor it names. `elements` totals the whole Binding, so a
            // part that ran past its tensor's last row would still add up, and would read the bytes of
            // whatever follows -- an adjacent weight, and a value no shape check would question.
            if (const auto elements = weight_element_count(tensor->shape); part.end > elements) {
                throw ArtifactError(std::string(what) + ": its Binding ends at element " +
                                    std::to_string(part.end) + " of " + tensor->id + ", which holds " +
                                    std::to_string(elements) +
                                    ": a plan cannot read past the tensor it names");
            }
        }
    };

    for (const auto& [name, binding] : plan.bindings) {
        if (directory.bindings.contains(name)) {
            throw ArtifactError(name + ": the entry already binds this parameter");
        }
        check_binding(binding, name);
    }
    for (const auto& [key, use] : plan.uses) {
        const auto& [parameter, input] = key;
        if (directory.uses.contains(key)) {
            throw ArtifactError(parameter + "@" + input + ": the entry already states this Use");
        }
        if (!plan.bindings.contains(parameter)) {
            throw ArtifactError(parameter + "@" + input +
                                ": a Use names a parameter the plan leaves unbound");
        }
        if (!use.activation_policy) {
            throw ArtifactError(parameter + "@" + input + ": a Use must state an activation policy");
        }
        for (const auto& [role, auxiliary] : use.auxiliaries) {
            check_binding(auxiliary, parameter + "@" + input + "/" + role);
        }
    }
    for (const auto& [name, component] : plan.components) {
        if (directory.components.contains(name)) {
            throw ArtifactError(name + ": the entry already states this component");
        }
        if (!component.config.is_object()) {
            throw ArtifactError(name + ": a planned component config is not an object");
        }
        for (const auto& [role, object] : component.resources) {
            if (!tensor_at(object.index)) {
                throw ArtifactError(name + ": its resource " + role +
                                    " names an object the entry does not hold");
            }
        }
    }

    // Every reference resolved, so the entry may change: the computed objects take the handles their
    // plan numbered them with, and their bytes are kept because a weight is read more than once.
    std::uint64_t window       = directory.payload_bytes;
    std::uint64_t cached_bytes = 0;
    // All cached weights from a single `.nids` pack file share ONE FileRecord and ONE FD.
    std::map<std::string, std::uint64_t, std::less<>> pack_logical_base;
    for (std::size_t index = 0; index < incoming.derived.size(); ++index) {
        auto& object = prospective[index];
        if (kept[index]) {
            const auto& hit = *kept[index];
            const std::string pack_key = hit.path.string();
            auto [it, inserted] = pack_logical_base.emplace(pack_key, 0);
            if (inserted) {
                window     = align_up(window, kObjectAlignment, "cached weight placement");
                it->second = window;
                directory.files.push_back(FileRecord{.path          = pack_key,
                                                     .payload_bytes = hit.pack_payload_bytes,
                                                     .logical_begin = window});
                impl_->payload_starts.push_back(kSidecarPayloadOffset);
                impl_->files.push_back(nullptr); // opened lazily on first read: 1 FD per pack
                window       = checked_add(window, hit.pack_payload_bytes, "cached weight window");
                cached_bytes = checked_add(cached_bytes, hit.file_bytes, "cached weight bytes");
            }
            object.offset = checked_add(it->second, hit.payload_offset - kSidecarPayloadOffset,
                                        "cached weight offset");
            object.xxh3   = hit.xxh3;
            impl_->derived.emplace_back(std::nullopt);
            impl_->computed.emplace_back();
        } else {
            object.offset = 0; // no file holds a computed weight: the Reader has its bytes
            impl_->derived.emplace_back(incoming.derived[index]);
            impl_->computed.emplace_back(std::move(produced[index]));
        }
        directory.objects.emplace_back(std::move(object));
        directory.object_index.emplace(incoming.derived[index].object.id,
                                       ObjectHandle{stored_objects + index});
        impl_->allow_prepacked.push_back(false);
        impl_->stored_alignments.push_back(kObjectAlignment);
    }
    if (!incoming.derived.empty()) {
        impl_->geometries.resize(directory.objects.size());
        impl_->memory_resources.resize(directory.objects.size());
    }
    if (cached_bytes != 0) {
        directory.payload_bytes = window;
        impl_->file_bytes =
            checked_add(impl_->file_bytes, cached_bytes, "entry bytes with a sidecar");
    }
    for (const auto& [name, component] : plan.components) {
        directory.components.emplace(name, component);
    }
    for (const auto& [name, binding] : plan.bindings) {
        directory.bindings.emplace(name, binding);
    }
    for (const auto& [key, use] : plan.uses) {
        directory.uses.emplace(key, use);
    }
}

void Reader::adopt_resources(std::span<const ResourceFile> incoming) {
    if (!impl_->gguf) {
        throw ArtifactError(impl_->entry.string() +
                            ": only an entry that lacks its own semantics takes files it did not choose, "
                            "and a `.ninfer` artifact carries its resources beside its weights");
    }
    auto& directory = impl_->directory;
    struct PendingResource {
        const ResourceFile* input;
        std::string id;
        std::filesystem::path path;
        std::uint64_t size;
        std::uint64_t offset;
        std::uint64_t xxh3;
    };
    std::vector<PendingResource> pending;
    std::set<std::string> ids;
    pending.reserve(incoming.size());
    std::uint64_t window = directory.payload_bytes;
    std::uint64_t added_bytes = 0;
    // Validate and read the whole batch before changing the entry. Besides making a missing second file
    // atomic, precomputing every placement means no alignment/overflow error can happen mid-commit.
    for (const auto& file : incoming) {
        if (file.component.empty() || file.role.empty()) {
            throw ArtifactError(file.path.string() +
                                ": a resource names the component it belongs to and the role it fills, "
                                "and this one names neither");
        }
        if (!directory.components.contains(file.component)) {
            throw ArtifactError(file.component + ": no component of this entry takes a resource, so "
                                                "nothing would read " + file.role);
        }
        const auto id = "resource/" + file.component + "/" + file.role;
        if (directory.object_index.contains(id) || !ids.insert(id).second) {
            throw ArtifactError(id + ": the entry already holds an object with this id, or the batch "
                                    "lists the same resource twice");
        }
        std::error_code code;
        const auto path = std::filesystem::absolute(file.path, code);
        if (code) {
            throw ArtifactError(file.path.string() + ": " + file.component + "/" + file.role +
                                " cannot be resolved to an absolute path: " + code.message());
        }
        const auto size = std::filesystem::file_size(path, code);
        if (code) {
            throw ArtifactError(path.string() + ": " + file.component + "/" + file.role +
                                " is not there to be read: " + code.message());
        }
        if (size == 0) {
            throw ArtifactError(path.string() + ": " + file.component + "/" + file.role +
                                " is empty, and an empty tokenizer is not a smaller model");
        }
        std::ifstream in(path, std::ios::binary);
        Bytes bytes(static_cast<std::size_t>(size));
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
        if (!in) {
            throw ArtifactError(path.string() + ": could not be read whole, though it declares " +
                                std::to_string(size) + " bytes");
        }
        window = align_up(window, kObjectAlignment, "resource placement");
        pending.push_back(PendingResource{&file, id, path, size, window, xxh3_64bits(bytes)});
        window = checked_add(window, size, "resource window");
        added_bytes = checked_add(added_bytes, size, "resource bytes");
    }
    const auto final_window = window;
    const auto final_file_bytes = checked_add(impl_->file_bytes, added_bytes,
                                              "entry bytes with resources");
    for (const auto& item : pending) {
        ResourceObject object;
        object.id = item.id;
        object.encoding = std::string(kRawBytesEncoding);
        object.offset = item.offset;
        object.bytes = item.size;
        object.xxh3 = item.xxh3;
        directory.files.push_back(FileRecord{.path = item.path.string(),
                                             .payload_bytes = item.size,
                                             .logical_begin = item.offset});
        impl_->payload_starts.push_back(0);
        impl_->files.emplace_back();
        const auto handle = ObjectHandle{directory.objects.size()};
        directory.objects.emplace_back(std::move(object));
        directory.object_index.emplace(item.id, handle);
        impl_->allow_prepacked.push_back(false);
        impl_->stored_alignments.push_back(kObjectAlignment);
        impl_->derived.emplace_back(std::nullopt);
        impl_->computed.emplace_back();
        impl_->memory_resources.emplace_back(std::nullopt);
        directory.components.at(item.input->component).resources.emplace(item.input->role, handle);
    }
    if (!incoming.empty()) {
        impl_->geometries.resize(directory.objects.size());
        directory.payload_bytes = final_window;
        impl_->file_bytes = final_file_bytes;
    }
}

void Reader::adopt_entry(const Reader& other, std::span<const std::string> shared_objects,
                         std::string_view collision_prefix) {
    if (this == &other) { throw ArtifactError("an entry cannot adopt itself"); }
    const auto& source = other.directory();
    auto& directory = impl_->directory;
    const auto shared = [&](std::string_view id) {
        return std::ranges::find(shared_objects, id) != shared_objects.end();
    };
    // Every final name is checked before mutation. A shared id is an alias, never a second object;
    // namespacing must also be injective within the source, not only against the destination.
    std::set<std::string> final_ids;
    for (const auto& object : source.objects) {
        const auto& id = object_id(object);
        std::string final_id(id);
        if (directory.object_index.contains(id) && !shared(id)) {
            if (collision_prefix.empty()) {
                throw ArtifactError(id + ": the entry already holds an object with this id");
            }
            final_id = std::string(collision_prefix) + id;
            if (directory.object_index.contains(final_id)) {
                throw ArtifactError(final_id + ": the collision namespace is already occupied");
            }
        }
        if (!final_ids.insert(final_id).second) {
            throw ArtifactError(final_id + ": the collision namespace maps two source objects to one id");
        }
    }
    for (const auto& [name, component] : source.components) {
        if (directory.components.contains(name) &&
            !(name == "ngram" && shared("per_layer_token_embd.weight"))) {
            throw ArtifactError(name + ": the entry already states this component");
        }
    }
    for (const auto& [name, binding] : source.bindings) {
        const bool shared_head = name == "text/output_head" && shared("output.weight");
        const bool shared_embedding = name == "text/token_embedding" && shared("token_embd.weight");
        const bool shared_table = name == "ngram/table" && shared("per_layer_token_embd.weight");
        if (directory.bindings.contains(name) && !shared_head && !shared_embedding && !shared_table) {
            throw ArtifactError(name + ": the entry already binds this parameter");
        }
    }
    for (const auto& [key, use] : source.uses) {
        const bool shared_head = key.first == "text/output_head" && key.second == "text/final_hidden" &&
                                 shared("output.weight");
        if (directory.uses.contains(key) && !shared_head) {
            throw ArtifactError(key.first + "@" + key.second + ": the entry already states this Use");
        }
    }

    const auto window = align_up(directory.payload_bytes, kObjectAlignment, "adopted entry window");
    const auto final_payload_bytes = checked_add(window, source.payload_bytes, "adopted payload bytes");
    const auto final_file_bytes = checked_add(impl_->file_bytes, other.impl_->file_bytes,
                                              "adopted file bytes");
    std::vector<FileRecord> adopted_files;
    std::vector<std::uint64_t> adopted_payload_starts;
    adopted_files.reserve(source.files.size());
    adopted_payload_starts.reserve(source.files.size());
    for (std::size_t index = 0; index < source.files.size(); ++index) {
        const auto& record = source.files[index];
        const auto candidate = record.path
                                   ? other.impl_->entry.parent_path() / *record.path
                                   : other.impl_->entry;
        std::error_code code;
        const auto absolute = std::filesystem::absolute(candidate, code);
        if (code) {
            throw ArtifactError(candidate.string() + ": adopted file cannot be made absolute: " +
                                code.message());
        }
        adopted_files.push_back(FileRecord{.path = absolute.string(),
                                           .payload_bytes = record.payload_bytes,
                                           .logical_begin = checked_add(window, record.logical_begin,
                                                                        "adopted file window")});
        adopted_payload_starts.push_back(other.impl_->payload_starts[index]);
    }

    std::vector<ObjectHandle> handles;
    std::vector<bool> added(source.objects.size(), false);
    std::vector<std::optional<Object>> prepared;
    handles.reserve(source.objects.size());
    prepared.reserve(source.objects.size());
    std::size_t new_objects = 0;
    for (std::size_t index = 0; index < source.objects.size(); ++index) {
        const auto& object = source.objects[index];
        const auto& id = object_id(object);
        if (shared(id) && directory.object_index.contains(id)) {
            handles.push_back(directory.object_index.at(id));
            prepared.emplace_back(std::nullopt);
            continue;
        }
        auto copy = object;
        if (directory.object_index.contains(id)) {
            const auto renamed = std::string(collision_prefix) + id;
            std::visit([&](auto& value) { value.id = renamed; }, copy);
        }
        const bool computed = other.impl_->derived[index].has_value();
        const bool memory = other.impl_->memory_resources[index].has_value();
        if (!computed && !memory) {
            std::visit([&](auto& value) { value.offset = checked_add(value.offset, window,
                                                                     "adopted object offset"); }, copy);
        }
        handles.push_back(ObjectHandle{directory.objects.size() + new_objects++});
        added[index] = true;
        prepared.emplace_back(std::move(copy));
    }
    for (std::size_t index = 0; index < source.objects.size(); ++index) {
        if (!added[index]) { continue; }
        const auto id = object_id(*prepared[index]);
        const auto [where, inserted] = directory.object_index.emplace(id, handles[index]);
        if (!inserted) {
            throw ArtifactError(id + ": the adopted object id was already claimed");
        }
        directory.objects.push_back(std::move(*prepared[index]));
    }

    for (const auto& [name, component] : source.components) {
        auto copy = component;
        for (auto& [role, handle] : copy.resources) { handle = handles[handle.index]; }
        directory.components.emplace(name, std::move(copy));
    }
    for (const auto& [name, binding] : source.bindings) {
        auto copy = binding;
        for (auto& part : copy.parts) { part.object = handles[part.object.index]; }
        directory.bindings.emplace(name, std::move(copy));
    }
    for (const auto& [key, use] : source.uses) {
        auto copy = use;
        for (auto& [role, binding] : copy.auxiliaries) {
            for (auto& part : binding.parts) { part.object = handles[part.object.index]; }
        }
        directory.uses.emplace(key, std::move(copy));
    }
    for (auto view : source.derived_views) {
        view.source_object = handles[view.source_object.index];
        view.object = handles[view.object.index];
        directory.derived_views.push_back(std::move(view));
    }

    for (std::size_t index = 0; index < adopted_files.size(); ++index) {
        directory.files.push_back(std::move(adopted_files[index]));
        impl_->payload_starts.push_back(adopted_payload_starts[index]);
        impl_->files.emplace_back();
    }

    for (std::size_t index = 0; index < source.objects.size(); ++index) {
        if (!added[index]) { continue; // a shared object takes no second slot
        }
        auto spec = other.impl_->derived[index];
        if (spec) {
            spec->handle = handles[index];
            spec->object.id = object_id(directory.object(handles[index]));
            spec->source = handles[spec->source.index];
            if (spec->second_source.index != std::numeric_limits<std::size_t>::max()) {
                spec->second_source = handles[spec->second_source.index];
            }
            for (auto& part : spec->gather) { part.object = handles[part.object.index]; }
        }
        impl_->derived.push_back(std::move(spec));
        impl_->computed.push_back(other.impl_->computed[index]);
        impl_->memory_resources.push_back(other.impl_->memory_resources[index]);
        impl_->allow_prepacked.push_back(other.impl_->allow_prepacked[index]);
        impl_->stored_alignments.push_back(other.impl_->stored_alignments[index]);
    }
    directory.payload_alignment = std::max(directory.payload_alignment, source.payload_alignment);
    directory.format_version = std::max(directory.format_version, source.format_version);
    impl_->entry_format_version = std::max(impl_->entry_format_version,
                                           other.impl_->entry_format_version);
    directory.payload_bytes = final_payload_bytes;
    impl_->file_bytes = final_file_bytes;
    impl_->geometries.resize(directory.objects.size());
    const std::array<ArtifactId, 1> other_id{other.impl_->id};
    impl_->id = combined_id(impl_->id, other_id);
}

void Reader::adopt_resource_bytes(std::span<const ResourceBytes> incoming) {
    if (!impl_->gguf) {
        throw ArtifactError(impl_->entry.string() +
                            ": only an entry that lacks its own semantics takes resources it did not "
                            "choose, and a `.ninfer` artifact carries its resources beside its weights");
    }
    auto& directory = impl_->directory;
    // Validate the complete batch before changing the entry, so a missing component or a repeated role
    // cannot leave half a frontend behind.
    std::vector<std::string> ids;
    for (const auto& resource : incoming) {
        if (resource.component.empty() || resource.role.empty()) {
            throw ArtifactError("an in-memory resource must name its component and role");
        }
        if (!directory.components.contains(resource.component)) {
            throw ArtifactError(resource.component + ": no component of this entry takes resource " +
                                resource.role);
        }
        const auto id = "resource/" + resource.component + "/" + resource.role;
        if (directory.object_index.contains(id) || std::ranges::find(ids, id) != ids.end()) {
            throw ArtifactError(id + ": the entry already holds an object with this id, or the batch "
                                    "names it twice");
        }
        ids.push_back(id);
        if (resource.bytes.empty()) {
            throw ArtifactError(id + ": an in-memory resource is empty");
        }
    }
    for (const auto& resource : incoming) {
        const auto id = "resource/" + resource.component + "/" + resource.role;
        ResourceObject object;
        object.id       = id;
        object.encoding = std::string(kRawBytesEncoding);
        object.offset   = 0; // the Reader owns these bytes; no file holds them
        object.bytes    = resource.bytes.size();
        object.xxh3     = xxh3_64bits(resource.bytes);

        const auto handle = ObjectHandle{directory.objects.size()};
        directory.objects.emplace_back(std::move(object));
        directory.object_index.emplace(id, handle);
        impl_->allow_prepacked.push_back(false);
        impl_->stored_alignments.push_back(kObjectAlignment);
        impl_->derived.emplace_back(std::nullopt);
        impl_->computed.emplace_back();
        impl_->memory_resources.emplace_back(resource.bytes);
        directory.components.at(resource.component).resources.emplace(resource.role, handle);
    }
    if (!incoming.empty()) { impl_->geometries.resize(directory.objects.size()); }
}

std::uint64_t Reader::file_bytes() const noexcept { return impl_->file_bytes; }

ObjectHandle Reader::find(std::string_view id) const {
    const auto found = directory().object_index.find(id);
    if (found == directory().object_index.end()) {
        throw ArtifactError("missing object " + std::string(id));
    }
    return found->second;
}

const WeightGeometry& Reader::geometry(ObjectHandle handle) const {
    const auto& tensor = directory().tensor(handle);
    auto& result       = impl_->geometries[handle.index];
    if (!result) {
        result = describe_tensor(tensor, impl_->allow_prepacked[handle.index],
                                 impl_->stored_alignments[handle.index]);
    }
    return *result;
}

void Reader::validate_object(ObjectHandle handle) const {
    const auto& object = directory().object(handle);
    if (std::holds_alternative<TensorObject>(object)) {
        (void)geometry(handle);
    } else if (std::get<ResourceObject>(object).encoding != kRawBytesEncoding) {
        throw ArtifactError(object_id(object) + ": unsupported resource encoding");
    }
}

std::optional<ObjectHandle> Reader::find_derived_view(ObjectHandle source,
                                                      std::string_view target_arch,
                                                      std::string_view usage,
                                                      std::optional<QType> format,
                                                      std::optional<QuantLayout> layout) const {
    std::optional<ObjectHandle> fallback_any;
    for (const auto& dv : directory().derived_views) {
        if (dv.source_object != source) { continue; }
        if (!usage.empty() && dv.usage != usage) { continue; }
        const bool exact_arch = !target_arch.empty() && dv.target_arch == target_arch;
        const bool any_arch   = dv.target_arch == "any";
        if (!exact_arch && !any_arch) { continue; }
        if (format || layout) {
            const auto& g = geometry(dv.object);
            if (format && g.format != *format) { continue; }
            if (layout && g.layout != *layout) { continue; }
        }
        if (exact_arch) { return dv.object; }
        if (!fallback_any) { fallback_any = dv.object; }
    }
    return fallback_any;
}

std::vector<ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes) const {
    const auto& data = directory();
    if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    std::vector<ReadSegment> result;
    if (!bytes) { return result; }
    const auto found     = std::upper_bound(data.files.begin(), data.files.end(), offset,
                                            [](std::uint64_t position, const FileRecord& file) {
                                            return position < file.logical_begin;
                                        });
    std::size_t index    = static_cast<std::size_t>(found - data.files.begin() - 1);
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto& file = data.files[index];
        const auto local = offset + copied - file.logical_begin;
        const auto count = std::min(bytes - copied, file.payload_bytes - local);
        const auto start = impl_->payload_starts[index];
        result.push_back({index, checked_add(start, local, "file offset"), copied, count});
        copied += count;
        ++index;
    }
    return result;
}

void Reader::read_into(std::uint64_t offset, std::span<std::byte> destination) const {
    for (const auto& segment : segments(offset, destination.size())) {
        impl_->file(segment.file_index)
            .read_exact(segment.file_offset,
                        destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                            static_cast<std::size_t>(segment.bytes)));
    }
}

std::vector<std::byte> Reader::read_range(std::uint64_t offset, std::uint64_t bytes) const {
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host read size exceeds size_t");
    }
    (void)segments(offset, bytes);
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    read_into(offset, result);
    return result;
}

bool Reader::derived(ObjectHandle handle) const noexcept {
    return handle.index < impl_->derived.size() && impl_->derived[handle.index].has_value();
}

bool Reader::in_memory(ObjectHandle handle) const noexcept {
    return handle.index < impl_->memory_resources.size() &&
           impl_->memory_resources[handle.index].has_value();
}

SidecarMode Reader::sidecar_mode() const noexcept {
    return impl_->sidecar ? impl_->sidecar->mode() : SidecarMode::Off;
}

SidecarStats Reader::sidecar_stats() const noexcept {
    return impl_->sidecar ? impl_->sidecar->stats() : SidecarStats{};
}

// The bytes of a computed object. They are produced once and kept: a materializer reads a weight more
// than once, and these objects are small by construction -- a norm, a control, a convolution.
const Bytes& Reader::computed_bytes(ObjectHandle handle) const {
    if (!derived(handle)) {
        throw ArtifactError(std::to_string(handle.index) + ": the entry holds no computed object");
    }
    auto& cache = impl_->computed[handle.index];
    if (cache.empty()) {
        const auto& spec = *impl_->derived[handle.index];
            cache            = derive_bytes(directory().tensor(handle), directory().tensor(spec.source),
                             read_object(spec.source), spec.transform, spec.channels, spec.gather,
                             spec.second_source.index != std::numeric_limits<std::size_t>::max()
                                 ? read_object(spec.second_source)
                                 : std::span<const std::byte>{},
                             spec.second_source.index != std::numeric_limits<std::size_t>::max()
                                 ? &directory().tensor(spec.second_source)
                                 : nullptr);
    }
    return cache;
}

void Reader::read_object_range(ObjectHandle handle, std::uint64_t logical_offset,
                               std::span<std::byte> destination) const {
    if (in_memory(handle)) {
        const auto& bytes = *impl_->memory_resources[handle.index];
        if (logical_offset > bytes.size() || destination.size() > bytes.size() - logical_offset) {
            throw ArtifactError(object_id(directory().object(handle)) +
                                ": read range exceeds the in-memory resource");
        }
        std::memcpy(destination.data(), bytes.data() + logical_offset, destination.size());
        return;
    }
    if (derived(handle)) {
        // A computed object has no file range, which is why the materializer routes it the way it
        // routes a compressed one: the bytes come from the Reader, not from a positional read.
        const auto& bytes = computed_bytes(handle);
        if (logical_offset > bytes.size() || destination.size() > bytes.size() - logical_offset) {
            throw ArtifactError(object_id(directory().object(handle)) +
                                ": read range exceeds the computed object");
        }
        std::memcpy(destination.data(), bytes.data() + logical_offset, destination.size());
        return;
    }
    validate_object(handle);
    const auto& obj            = directory().object(handle);
    const std::uint64_t total  = object_bytes(obj);
    if (logical_offset > total || destination.size() > total - logical_offset) {
        throw ArtifactError(object_id(obj) + ": read range exceeds logical object length");
    }
    if (destination.empty()) { return; }
    const auto& comp = object_compression(obj);
    if (!comp) {
        read_into(checked_add(object_offset(obj), logical_offset, "object offset"), destination);
        return;
    }
    const std::uint64_t base_offset = object_offset(obj);
    const std::uint64_t chunk_bytes = comp->chunk_bytes;
    const std::size_t first_chunk   = static_cast<std::size_t>(logical_offset / chunk_bytes);
    const std::size_t last_chunk =
        static_cast<std::size_t>((logical_offset + destination.size() - 1) / chunk_bytes);

    std::vector<std::byte> compressed_buf;
    std::vector<std::byte> decompressed_buf;
    std::size_t out_pos = 0;

    for (std::size_t c = first_chunk; c <= last_chunk; ++c) {
        const std::uint64_t chunk_logical_start = static_cast<std::uint64_t>(c) * chunk_bytes;
        const std::uint64_t chunk_logical_len =
            std::min<std::uint64_t>(chunk_bytes, total - chunk_logical_start);
        const std::uint64_t stored_off = comp->chunk_stored_offsets[c];
        const std::uint64_t stored_len = comp->chunk_stored_bytes[c];

        compressed_buf.resize(static_cast<std::size_t>(stored_len));
        read_into(checked_add(base_offset, stored_off, "compressed chunk offset"), compressed_buf);

        const std::uint64_t copy_begin =
            (logical_offset > chunk_logical_start) ? (logical_offset - chunk_logical_start) : 0;
        const std::uint64_t copy_len =
            std::min<std::uint64_t>(chunk_logical_len - copy_begin, destination.size() - out_pos);

        if (copy_begin == 0 && copy_len == chunk_logical_len) {
            auto target = destination.subspan(out_pos, static_cast<std::size_t>(chunk_logical_len));
            decompress_block(comp->codec, compressed_buf, target);
            if (!comp->chunk_xxh3.empty()) {
                const std::uint64_t actual = xxh3_64bits(target);
                if (actual != comp->chunk_xxh3[c]) {
                    throw ArtifactError(object_id(obj) + ": chunk " + std::to_string(c) +
                                        " XXH3 mismatch");
                }
            }
        } else {
            decompressed_buf.resize(static_cast<std::size_t>(chunk_logical_len));
            decompress_block(comp->codec, compressed_buf, decompressed_buf);
            if (!comp->chunk_xxh3.empty()) {
                const std::uint64_t actual = xxh3_64bits(decompressed_buf);
                if (actual != comp->chunk_xxh3[c]) {
                    throw ArtifactError(object_id(obj) + ": chunk " + std::to_string(c) +
                                        " XXH3 mismatch");
                }
            }
            std::memcpy(destination.data() + out_pos, decompressed_buf.data() + copy_begin,
                        static_cast<std::size_t>(copy_len));
        }
        out_pos += static_cast<std::size_t>(copy_len);
    }
}

std::vector<std::byte> Reader::read_object(ObjectHandle handle) const {
    validate_object(handle);
    const auto& obj          = directory().object(handle);
    const std::uint64_t size = object_bytes(obj);
    if (size > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host read size exceeds size_t");
    }
    std::vector<std::byte> result(static_cast<std::size_t>(size));
    read_object_range(handle, 0, result);
    return result;
}

bool Reader::verify_object(ObjectHandle handle) const {
    const auto& obj      = directory().object(handle);
    const auto& expected = object_xxh3(obj);
    const auto& comp     = object_compression(obj);
    if (!expected && (!comp || comp->chunk_xxh3.empty())) { return false; }

    const std::uint64_t total = object_bytes(obj);
    Xxh3Stream hasher;
    constexpr std::uint64_t kWindow = 16ULL << 20;
    std::vector<std::byte> buf(static_cast<std::size_t>(std::min(total, kWindow)));
    for (std::uint64_t pos = 0; pos < total; pos += buf.size()) {
        const std::size_t step = static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), total - pos));
        read_object_range(handle, pos, std::span(buf.data(), step));
        hasher.update(buf.data(), step);
    }
    if (expected) {
        const std::uint64_t actual = hasher.digest();
        if (actual != *expected) {
            throw ArtifactError(object_id(obj) + ": XXH3 mismatch (got " + format_xxh3_hex(actual) +
                                ", expected " + format_xxh3_hex(*expected) + ")");
        }
    }
    return true;
}

std::size_t Reader::verify_all() const {
    std::size_t verified = 0;
    for (std::size_t i = 0; i < directory().objects.size(); ++i) {
        if (verify_object(ObjectHandle{i})) { ++verified; }
    }
    return verified;
}

std::size_t Reader::read_direct(std::size_t file_index, std::uint64_t file_offset,
                                std::span<std::byte> destination) const {
    return impl_->file(file_index).read_direct(file_offset, destination);
}

std::vector<std::size_t> Reader::read_direct_batch(std::size_t file_index,
                                                   std::span<const DirectReadOp> ops) const {
    return impl_->file(file_index).read_direct_batch(ops);
}

#ifndef _WIN32
int Reader::direct_fd(std::size_t file_index) const { return impl_->file(file_index).direct_fd(); }
bool Reader::is_o_direct(std::size_t file_index) const {
    (void)impl_->file(file_index).direct_fd();
    return impl_->file(file_index).is_o_direct();
}
#endif

std::set<std::string, std::less<>> inspect_overlay_components(const std::filesystem::path& path) {
    const EntryFile layer = open_entry(path, DirectoryRole::Overlay);
    std::set<std::string, std::less<>> components;
    for (const auto& [name, component] : layer.directory.components) {
        (void)component;
        components.insert(name);
    }
    return components;
}

GgufComponentKind classify_gguf_component(const GgufCatalog& catalog) noexcept {
    if (catalog.cardinal("clip.vision.block_count").has_value() ||
        catalog.holds("v.patch_embd.weight")) {
        return GgufComponentKind::Vision;
    }
    if (catalog.architecture() == "dflash") {
        return GgufComponentKind::DFlash2;
    }
    for (const auto& [name, tensor] : catalog.tensors()) {
        (void)tensor;
        if (name.ends_with(".nextn.eh_proj.weight")) {
            return GgufComponentKind::Mtp;
        }
    }
    if (catalog.holds("per_layer_token_embd.weight") &&
        !catalog.holds("blk.0.attn_q.weight") && !catalog.holds("blk.0.ssm_a")) {
        return GgufComponentKind::Ple;
    }
    return GgufComponentKind::Unknown;
}

std::string_view gguf_component_name(GgufComponentKind kind) noexcept {
    switch (kind) {
    case GgufComponentKind::Vision:
        return "vision";
    case GgufComponentKind::Mtp:
        return "mtp";
    case GgufComponentKind::DFlash2:
        return "dflash2";
    case GgufComponentKind::Ple:
        return "ple";
    case GgufComponentKind::Unknown:
        return {};
    }
    return {};
}

} // namespace ninfer::artifact
