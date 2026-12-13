#include "models/qwen4_exp/ngram_component.h"

#include "artifact/framing.h"
#include "models/qwen4_exp/load/gguf_plan.h"
#include "models/qwen4_exp/ngram_hash.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kTableBinding = "ngram/table";

std::vector<std::uint64_t> u64_array(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_array()) { throw ArtifactError(std::string(name) + " must be an array"); }
    std::vector<std::uint64_t> out;
    for (const auto& item : value) { out.push_back(artifact::require_u64(item, name)); }
    return out;
}

void require_equal(const std::filesystem::path& artifact, std::uint64_t actual,
                   std::uint64_t expected, const char* name) {
    if (actual != expected) {
        throw ArtifactError(artifact.string() + ": the n-gram table's " + name + " is " +
                            std::to_string(actual) + "; the model needs " +
                            std::to_string(expected));
    }
}

ops::NgramRowFormat row_format(const std::filesystem::path& artifact, const std::string& format) {
    if (format == "gguf_iq4_nl") { return ops::NgramRowFormat::Iq4Nl; }
    if (format == "gguf_q8_0") { return ops::NgramRowFormat::Q8_0; }
    if (format == "bf16") { return ops::NgramRowFormat::Bf16; }
    if (format == "fp8_e4m3fn_row_fp16") { return ops::NgramRowFormat::Fp8E4M3RowScale; }
    throw ArtifactError(artifact.string() + ": the n-gram table is stored as " + format +
                        "; the runtime decodes gguf_iq4_nl, gguf_q8_0, bf16 and fp8_e4m3fn_row_fp16 rows");
}

bool has_tiered_storage(const artifact::Directory& directory) {
    if (!directory.components.contains("ngram")) { return false; }
    const auto& comp = directory.component("ngram");
    return comp.config.contains("storage_mode") && comp.config.at("storage_mode").is_string() &&
           comp.config.at("storage_mode").get<std::string>() == "tiered_v1" &&
           comp.resources.contains("table_hot") && comp.resources.contains("table_cold") &&
           comp.resources.contains("hot_bitmap");
}

std::filesystem::path component_file(const std::filesystem::path& artifact,
                                     const artifact::FileRecord& record) {
    if (!record.path) { return artifact; }
    const std::filesystem::path path(*record.path);
    return path.is_absolute() ? path : artifact.parent_path() / path;
}

struct Descriptor {
    std::string format;
    std::string digest;
    std::uint64_t rows  = 0;
    std::uint64_t width = 0;
    bool tiered         = false;
    std::uint64_t hot_rows         = 0;
    std::string hot_format;
    std::string cold_format;
    std::uint32_t hot_block_bytes  = 0;
    std::uint32_t cold_block_bytes = 0;
};

Descriptor descriptor(const artifact::Reader& reader, const std::filesystem::path& artifact,
                      const TextConfig& config) {
    const auto& directory = reader.directory();
    if (!directory.components.contains("ngram")) {
        throw ArtifactError(artifact.string() +
                            " describes no n-gram table (its `ngram` component); convert it "
                            "with its table source, --source ngram=PATH");
    }
    const Json& c = directory.component("ngram").config;
    artifact::require_members(
        c,
        {"architectures", "model_type", "vocab_size", "eos_token_id", "ngram_size",
         "heads_per_ngram", "row_width", "rows", "multipliers", "head_vocab", "head_offset",
         "format", "table_sha256"},
        {"storage_mode", "hot_rows", "hot_format", "cold_format", "hot_block_bytes",
         "cold_block_bytes", "hot_table_sha256", "cold_table_sha256"},
        "n-gram table config");
    if (!c.at("architectures").is_array() || c.at("architectures").size() != 1 ||
        c.at("architectures")[0] != "Qwen4ExpNgramTable") {
        throw ArtifactError(artifact.string() +
                            ": the `ngram` component is not a Qwen3.8-Flash-Next n-gram table");
    }
    const NgramHashConstants expected = derive_ngram_hash_constants(config.ngram);
    require_equal(artifact, artifact::require_u64(c.at("vocab_size"), "vocab_size"),
                  config.vocab_size, "vocab_size");
    require_equal(artifact, artifact::require_u64(c.at("eos_token_id"), "eos_token_id"),
                  static_cast<std::uint64_t>(config.eos_token_id), "eos_token_id");
    require_equal(artifact, artifact::require_u64(c.at("ngram_size"), "ngram_size"),
                  config.ngram.ngram_size, "ngram_size");
    require_equal(artifact, artifact::require_u64(c.at("heads_per_ngram"), "heads_per_ngram"),
                  config.ngram.heads_per_ngram, "heads_per_ngram");
    Descriptor out;
    out.width = config.ngram_width();
    out.rows  = expected.rows;
    require_equal(artifact, artifact::require_u64(c.at("row_width"), "row_width"), out.width,
                  "row_width");
    require_equal(artifact, artifact::require_u64(c.at("rows"), "rows"), out.rows, "rows");
    if (u64_array(c, "multipliers") != expected.multipliers ||
        u64_array(c, "head_vocab") != expected.head_vocab ||
        u64_array(c, "head_offset") != expected.head_offset) {
        throw ArtifactError(artifact.string() +
                            ": the n-gram table's hash constants differ from the model's");
    }
    out.format = artifact::require_id(c.at("format"), "n-gram table format");
    if (!c.at("table_sha256").is_string()) {
        throw ArtifactError(artifact.string() + ": table_sha256 must be a string");
    }
    out.digest = c.at("table_sha256").get<std::string>();
    if (out.digest.size() != 64 ||
        out.digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw ArtifactError(artifact.string() +
                            ": table_sha256 must be 64 lowercase hexadecimal digits");
    }
    if (c.contains("storage_mode")) {
        const std::string mode = artifact::require_id(c.at("storage_mode"), "storage_mode");
        if (mode == "tiered_v1") {
            out.tiered      = true;
            out.hot_rows    = artifact::require_u64(c.at("hot_rows"), "hot_rows", true);
            out.hot_format  = artifact::require_id(c.at("hot_format"), "hot_format");
            out.cold_format = artifact::require_id(c.at("cold_format"), "cold_format");
            if (out.hot_rows > out.rows) {
                throw ArtifactError(artifact.string() + ": hot_rows exceeds total rows");
            }
            if (c.contains("hot_block_bytes")) {
                out.hot_block_bytes = static_cast<std::uint32_t>(
                    artifact::require_u64(c.at("hot_block_bytes"), "hot_block_bytes"));
            }
            if (c.contains("cold_block_bytes")) {
                out.cold_block_bytes = static_cast<std::uint32_t>(
                    artifact::require_u64(c.at("cold_block_bytes"), "cold_block_bytes"));
            }
        } else if (mode != "flat") {
            throw ArtifactError(artifact.string() + ": unknown n-gram storage_mode " + mode);
        }
    }
    return out;
}

std::uint64_t tier_expected_bytes(std::uint64_t rows, std::uint32_t row_bytes,
                                  std::uint32_t block_bytes) {
    if (rows == 0) { return 0; }
    if (block_bytes == 0) { return rows * row_bytes; }
    if (block_bytes < row_bytes) {
        throw ArtifactError("tiered n-gram block_bytes is smaller than one row");
    }
    const std::uint64_t rpb    = block_bytes / row_bytes;
    const std::uint64_t blocks = (rows + rpb - 1) / rpb;
    return blocks * block_bytes;
}

NgramTableSource stored_tiered_rows(const artifact::Reader& reader,
                                    const std::filesystem::path& artifact, const Descriptor& d,
                                    const TextConfig& config, bool read_profile) {
    const auto& directory = reader.directory();
    const auto& resources = directory.component("ngram").resources;
    const auto it_hot     = resources.find("table_hot");
    const auto it_cold    = resources.find("table_cold");
    const auto it_bmp     = resources.find("hot_bitmap");
    if (it_hot == resources.end() || it_cold == resources.end() || it_bmp == resources.end()) {
        throw ArtifactError(artifact.string() +
                            ": tiered_v1 n-gram table requires table_hot, table_cold, hot_bitmap");
    }
    NgramTableSource out;
    out.tiered       = true;
    out.table_format = d.hot_format + "+" + d.cold_format;
    out.table_digest = d.digest;
    out.hot_format   = row_format(artifact, d.hot_format);
    out.cold_format  = row_format(artifact, d.cold_format);
    out.format       = out.hot_format;

    const auto width = static_cast<std::uint32_t>(d.width);
    out.layout.rows  = d.rows;
    out.layout.row_bytes =
        ops::ngram_tiered_staged_row_bytes(out.hot_format, out.cold_format, width);

    auto& t             = out.layout.tiered;
    t.enabled           = true;
    t.hot_rows          = d.hot_rows;
    t.cold_rows         = d.rows - d.hot_rows;
    t.hot_row_bytes     = ops::ngram_row_bytes(out.hot_format, width);
    t.cold_row_bytes    = ops::ngram_row_bytes(out.cold_format, width);
    t.hot_block_bytes   = d.hot_block_bytes;
    t.cold_block_bytes  = d.cold_block_bytes;

    const auto& hot_obj  = directory.object(it_hot->second);
    const auto& cold_obj = directory.object(it_cold->second);
    if (artifact::object_compression(hot_obj) || artifact::object_compression(cold_obj)) {
        throw ArtifactError(artifact.string() +
                            ": tiered table_hot / table_cold must be stored uncompressed for random I/O");
    }
    const std::uint64_t hot_bytes  = artifact::object_bytes(hot_obj);
    const std::uint64_t cold_bytes = artifact::object_bytes(cold_obj);
    const std::uint64_t exp_hot    = tier_expected_bytes(t.hot_rows, t.hot_row_bytes, t.hot_block_bytes);
    const std::uint64_t exp_cold   = tier_expected_bytes(t.cold_rows, t.cold_row_bytes, t.cold_block_bytes);
    if (hot_bytes < exp_hot || cold_bytes < exp_cold) {
        throw ArtifactError(artifact.string() + ": tiered table_hot or table_cold is truncated");
    }

    t.hot_byte_offset  = 0;
    t.cold_byte_offset = hot_bytes;
    t.stored_bytes     = hot_bytes + cold_bytes;

    const auto append_segments = [&](std::uint64_t offset, std::uint64_t bytes) {
        for (const auto& segment : reader.segments(offset, bytes)) {
            const auto& record = directory.files.at(segment.file_index);
            const auto file = component_file(artifact, record);
            out.layout.segments.push_back({file, segment.file_offset, segment.bytes});
        }
    };
    append_segments(artifact::object_offset(hot_obj), hot_bytes);
    append_segments(artifact::object_offset(cold_obj), cold_bytes);

    // Load hot_bitmap (compressed or raw) into u64 vector.
    const auto bmp_bytes      = reader.read_object(it_bmp->second);
    const std::uint64_t words = (d.rows + 63) / 64;
    if (bmp_bytes.size() != words * 8) {
        throw ArtifactError(artifact.string() + ": hot_bitmap length mismatch");
    }
    t.hot_bitmap.resize(static_cast<std::size_t>(words));
    for (std::size_t w = 0; w < words; ++w) {
        t.hot_bitmap[w] = artifact::read_u64_le(bmp_bytes.data() + w * 8);
    }

    // Optional hot_perm mapping bitmap_rank -> physical hot slot (clusters hottest rows at offset 0).
    if (const auto it_perm = resources.find("hot_perm"); it_perm != resources.end()) {
        const auto perm_bytes = reader.read_object(it_perm->second);
        if (perm_bytes.size() != t.hot_rows * 4) {
            throw ArtifactError(artifact.string() + ": hot_perm length mismatch");
        }
        t.hot_perm.resize(static_cast<std::size_t>(t.hot_rows));
        for (std::size_t i = 0; i < t.hot_rows; ++i) {
            t.hot_perm[i] = artifact::read_u32_le(perm_bytes.data() + i * 4);
        }
    }

    if (read_profile) {
        const auto found_profile = resources.find("hot_profile");
        if (found_profile != resources.end()) {
            const auto bytes = reader.read_object(found_profile->second);
            out.hot_profile =
                decode_ngram_profile(bytes, artifact.string() + ":ngram.hot_profile");
            check_ngram_profile(*out.hot_profile, derive_ngram_hash_constants(config.ngram),
                                artifact);
        }
    }
    return out;
}

NgramTableSource stored_rows(const artifact::Reader& reader, const std::filesystem::path& artifact,
                             const Descriptor& d, const TextConfig& config, bool read_profile) {
    if (d.tiered) { return stored_tiered_rows(reader, artifact, d, config, read_profile); }
    const auto& directory = reader.directory();
    const auto found      = directory.bindings.find(kTableBinding);
    if (found == directory.bindings.end() || found->second.parts.size() != 1) {
        throw ArtifactError(artifact.string() + ": the n-gram table must be one stored object");
    }
    const auto& part   = found->second.parts.front();
    const auto& tensor = directory.tensor(part.object);
    if (tensor.format != d.format) {
        throw ArtifactError(artifact.string() + ": the n-gram table is stored as " +
                            tensor.format + " but described as " + d.format);
    }
    NgramTableSource out;
    out.table_format = d.format;
    out.table_digest = d.digest;
    out.format       = row_format(artifact, tensor.format);
    out.layout.row_bytes =
        ops::ngram_row_bytes(out.format, static_cast<std::uint32_t>(d.width));
    out.layout.rows                 = d.rows;
    const std::uint64_t table_bytes = out.layout.rows * out.layout.row_bytes;
    if (tensor.shape != artifact::Shape{d.rows, d.width} || part.begin != 0 ||
        tensor.bytes != table_bytes) {
        throw ArtifactError(artifact.string() + ": the n-gram table has an unexpected geometry");
    }
    (void)reader.geometry(part.object);
    for (const auto& segment : reader.segments(tensor.offset, table_bytes)) {
        const auto& record = directory.files.at(segment.file_index);
        const auto file = component_file(artifact, record);
        out.layout.segments.push_back({file, segment.file_offset, segment.bytes});
    }
    if (read_profile) {
        const auto& resources    = directory.component("ngram").resources;
        const auto found_profile = resources.find("hot_profile");
        if (found_profile != resources.end()) {
            const auto bytes = reader.read_object(found_profile->second);
            out.hot_profile =
                decode_ngram_profile(bytes, artifact.string() + ":ngram.hot_profile");
            check_ngram_profile(*out.hot_profile, derive_ngram_hash_constants(config.ngram),
                                artifact);
        }
    }
    return out;
}

} // namespace

bool is_ngram_table_artifact(const artifact::Reader& reader) {
    const auto& directory = reader.directory();
    return !directory.components.contains("text") && directory.components.contains("ngram") &&
           (directory.bindings.contains(kTableBinding) || has_tiered_storage(directory));
}

NgramTableSource ngram_table_source(const artifact::Reader& reader,
                                    const std::filesystem::path& artifact,
                                    const TextConfig& config, const std::filesystem::path& table,
                                    bool read_hot_profile, std::string_view table_sha256) {
    const bool model_has_descriptor = reader.directory().components.contains("ngram");
    const std::optional<Descriptor> model = model_has_descriptor
                                                ? std::optional<Descriptor>(descriptor(reader, artifact, config))
                                                : std::nullopt;
    if (table.empty()) {
        if (!model || (!reader.directory().bindings.contains(kTableBinding) &&
                       !has_tiered_storage(reader.directory()))) {
            throw ArtifactError(
                artifact.string() + ": the model's n-gram table (sha256 " +
                (model ? model->digest.substr(0, 16) : std::string("unavailable")) +
                "...) is stored separately; pass its table artifact with --ngram-table PATH. "
                "--no-ngram-table runs the model without it, a non-standard experimental mode "
                "that badly degrades the output");
        }
        NgramTableSource out = stored_rows(reader, artifact, *model, config, read_hot_profile);
        out.model_format     = model->format;
        out.model_digest     = model->digest;
        return out;
    }
    artifact::Reader other(table);
    if (other.gguf()) {
        if (!reader.directory().components.contains("text")) {
            throw ArtifactError(artifact.string() + ": native GGUF table needs the text component's config");
        }
        other.adopt_plan(plan_qwen4exp_ngram(other, reader.directory().component("text").config,
                                             table_sha256, /*full_sha256=*/model.has_value()));
    }
    if (!other.directory().bindings.contains(kTableBinding) &&
        !has_tiered_storage(other.directory())) {
        throw ArtifactError(table.string() + " stores no n-gram table");
    }
    const Descriptor theirs = descriptor(other, table, config);
    const Descriptor& expected = model ? *model : theirs;
    NgramTableSource out    = stored_rows(other, table, theirs, config, read_hot_profile);
    out.model_format        = expected.format;
    out.model_digest        = expected.digest;
    return out;
}

} // namespace ninfer::models::qwen4_exp
