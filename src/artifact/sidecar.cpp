#include "artifact/sidecar.h"

#include "artifact/layouts.h"
#include "artifact/xxh3.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>
#include <vector>

namespace ninfer::artifact {
namespace {

// `NIDSPACK` -- NInfer Derived Sidecar Pack v2: all cached derived weights for an entry (or
// bundle) stored in ONE 4096-aligned container file so positional O_DIRECT reads use a single FD.
constexpr std::array<std::byte, 8> kPackMagic{
    std::byte{'N'}, std::byte{'I'}, std::byte{'D'}, std::byte{'S'},
    std::byte{'P'}, std::byte{'A'}, std::byte{'C'}, std::byte{'K'}};
constexpr std::uint32_t kPackVersion = 2;

constexpr std::uint64_t kHeaderBytes     = kSidecarPayloadOffset; // 4096
constexpr std::uint64_t kVersionAt       = 8;
constexpr std::uint64_t kEntryCountAt    = 12;
constexpr std::uint64_t kIndexOffsetAt   = 16;
constexpr std::uint64_t kIndexBytesAt    = 24;
constexpr std::uint64_t kIndexHashAt     = kSidecarPayloadHashOffset; // 32
constexpr std::uint64_t kIndexRecordHead = 36; // 4 * u64 + 1 * u32

void put_u32(std::byte* at, std::uint32_t value) noexcept {
    for (std::size_t byte = 0; byte < 4; ++byte) {
        at[byte] = std::byte((value >> (byte * 8U)) & 0xFFU);
    }
}

void put_u64(std::byte* at, std::uint64_t value) noexcept {
    for (std::size_t byte = 0; byte < 8; ++byte) {
        at[byte] = std::byte((value >> (byte * 8U)) & 0xFFULL);
    }
}

[[nodiscard]] std::uint32_t at_u32(const std::byte* at) noexcept {
    std::uint32_t value = 0;
    for (std::size_t byte = 0; byte < 4; ++byte) {
        value |= static_cast<std::uint32_t>(std::uint8_t(at[byte])) << (byte * 8U);
    }
    return value;
}

[[nodiscard]] std::uint64_t at_u64(const std::byte* at) noexcept {
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < 8; ++byte) {
        value |= static_cast<std::uint64_t>(std::uint8_t(at[byte])) << (byte * 8U);
    }
    return value;
}

[[nodiscard]] std::string hex(std::uint64_t value) { return format_xxh3_hex(value); }

[[nodiscard]] std::string readable_name(std::string_view id) {
    constexpr std::size_t kLimit = 96;
    std::string out;
    for (const char symbol : id) {
        const bool keep = (symbol >= 'a' && symbol <= 'z') || (symbol >= 'A' && symbol <= 'Z') ||
                          (symbol >= '0' && symbol <= '9') || symbol == '.' || symbol == '_' ||
                          symbol == '-';
        out += keep ? symbol : '-';
        if (out.size() == kLimit) { break; }
    }
    return out;
}

[[nodiscard]] std::uint64_t temporary_tag() noexcept {
    static const std::uint64_t start = xxh3_64bits(std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    static std::atomic<std::uint64_t> next{0};
    return start + next.fetch_add(1);
}

void append_u32(std::vector<std::byte>& out, std::uint32_t value) {
    std::array<std::byte, 4> buf{};
    put_u32(buf.data(), value);
    out.insert(out.end(), buf.begin(), buf.end());
}

void append_u64(std::vector<std::byte>& out, std::uint64_t value) {
    std::array<std::byte, 8> buf{};
    put_u64(buf.data(), value);
    out.insert(out.end(), buf.begin(), buf.end());
}

bool stream_copy_bytes(std::ifstream& in, std::uint64_t src_offset, std::ofstream& out,
                       std::uint64_t count) {
    if (!in.seekg(static_cast<std::streamoff>(src_offset))) { return false; }
    std::vector<char> buf(static_cast<std::size_t>(std::min<std::uint64_t>(count, 4ULL << 20)));
    std::uint64_t remaining = count;
    while (remaining > 0) {
        const auto chunk = static_cast<std::streamsize>(std::min<std::uint64_t>(remaining, buf.size()));
        if (!in.read(buf.data(), chunk)) { return false; }
        if (!out.write(buf.data(), chunk)) { return false; }
        remaining -= static_cast<std::uint64_t>(chunk);
    }
    return true;
}

} // namespace

std::string_view sidecar_mode_name(SidecarMode mode) noexcept {
    switch (mode) {
    case SidecarMode::Off: return "off";
    case SidecarMode::Auto: return "auto";
    case SidecarMode::ReadOnly: return "readonly";
    case SidecarMode::Refresh: return "refresh";
    }
    return "unknown";
}

Sidecar::Sidecar(std::filesystem::path location, std::string entry, SidecarMode mode)
    : entry_(std::move(entry)), mode_(mode) {
    if (location.extension() == ".nids") {
        pack_path_ = std::move(location);
        const auto parent = pack_path_.parent_path();
        directory_ = parent.empty() ? SidecarPath(".") : parent;
    } else {
        directory_ = std::move(location);
        pack_path_ = directory_ / ("sidecar-" + hex(xxh3_64bits(entry_)) + ".nids");
    }
}

Sidecar::~Sidecar() {
    if (staged_stream_.is_open()) {
        (void) commit();
    }
}

void Sidecar::discard_staged() const noexcept {
    if (staged_stream_.is_open()) {
        staged_stream_.close();
    }
    if (!staged_tmp_path_.empty()) {
        std::error_code error;
        std::filesystem::remove(staged_tmp_path_, error);
        staged_tmp_path_.clear();
    }
    staged_offset_ = 0;
    staged_order_.clear();
    staged_entries_.clear();
}

void Sidecar::ensure_loaded() const {
    if (loaded_) { return; }
    loaded_ = true;
    index_.clear();
    pack_payload_bytes_ = 0;
    pack_file_bytes_    = 0;

    std::error_code error;
    const auto size = std::filesystem::file_size(pack_path_, error);
    if (error) { return; } // pack does not exist yet

    const auto parse_pack = [&]() {
        if (size < kHeaderBytes) {
            throw ArtifactError(pack_path_.string() + ": sidecar pack is " + std::to_string(size) +
                                " bytes, shorter than the " + std::to_string(kHeaderBytes) +
                                "-byte header");
        }
        std::ifstream in(pack_path_, std::ios::binary);
        std::array<std::byte, kHeaderBytes> header{};
        if (!in.read(reinterpret_cast<char*>(header.data()),
                     static_cast<std::streamsize>(header.size()))) {
            throw ArtifactError(pack_path_.string() + ": could not read sidecar pack header");
        }
        if (!std::equal(kPackMagic.begin(), kPackMagic.end(), header.begin())) {
            throw ArtifactError(pack_path_.string() + ": not a NInfer sidecar pack");
        }
        const auto version = at_u32(header.data() + kVersionAt);
        if (version != kPackVersion) {
            throw ArtifactError(pack_path_.string() + ": sidecar pack is version " +
                                std::to_string(version) + ", and this build expects " +
                                std::to_string(kPackVersion));
        }
        const auto entry_count  = at_u32(header.data() + kEntryCountAt);
        const auto index_offset = at_u64(header.data() + kIndexOffsetAt);
        const auto index_bytes  = at_u64(header.data() + kIndexBytesAt);
        const auto index_hash   = at_u64(header.data() + kIndexHashAt);
        if (index_offset < kHeaderBytes || (index_offset % kObjectAlignment) != 0) {
            throw ArtifactError(pack_path_.string() + ": invalid payload span offset " +
                                std::to_string(index_offset));
        }
        if (size != index_offset + index_bytes) {
            throw ArtifactError(pack_path_.string() + ": holds " + std::to_string(size) +
                                " bytes, but its payload span and index declare " +
                                std::to_string(index_offset + index_bytes) + " bytes");
        }
        std::vector<std::byte> index_buf(static_cast<std::size_t>(index_bytes));
        if (index_bytes > 0) {
            if (!in.seekg(static_cast<std::streamoff>(index_offset)) ||
                !in.read(reinterpret_cast<char*>(index_buf.data()),
                         static_cast<std::streamsize>(index_buf.size()))) {
                throw ArtifactError(pack_path_.string() + ": could not read sidecar pack index");
            }
        }
        if (const auto got = xxh3_64bits(index_buf); got != index_hash) {
            throw ArtifactError(pack_path_.string() + ": sidecar pack index hash mismatch (got " +
                                hex(got) + ", expected " + hex(index_hash) +
                                "): refresh the sidecar, or remove this file");
        }
        std::map<std::string, PackEntry, std::less<>> parsed;
        std::size_t cursor = 0;
        for (std::uint32_t i = 0; i < entry_count; ++i) {
            if (cursor + kIndexRecordHead > index_buf.size()) {
                throw ArtifactError(pack_path_.string() + ": truncated sidecar pack index record");
            }
            const std::byte* rec = index_buf.data() + cursor;
            PackEntry pe;
            pe.payload_offset = at_u64(rec + 0);
            pe.payload_bytes  = at_u64(rec + 8);
            pe.object_bytes   = at_u64(rec + 16);
            pe.xxh3           = at_u64(rec + 24);
            const auto key_len = at_u32(rec + 32);
            cursor += kIndexRecordHead;
            if (cursor + key_len > index_buf.size()) {
                throw ArtifactError(pack_path_.string() + ": truncated sidecar pack key");
            }
            std::string key(reinterpret_cast<const char*>(index_buf.data() + cursor), key_len);
            cursor += key_len;
            if (pe.payload_offset < kHeaderBytes || (pe.payload_offset % kObjectAlignment) != 0 ||
                pe.payload_bytes < pe.object_bytes || (pe.payload_bytes % kObjectAlignment) != 0 ||
                pe.payload_offset + pe.payload_bytes > index_offset) {
                throw ArtifactError(pack_path_.string() + ": entry has invalid payload span " +
                                    std::to_string(pe.payload_bytes));
            }
            parsed.emplace(std::move(key), pe);
        }
        if (cursor != index_buf.size()) {
            throw ArtifactError(pack_path_.string() + ": trailing bytes in sidecar pack index");
        }
        index_              = std::move(parsed);
        pack_payload_bytes_ = index_offset - kHeaderBytes;
        pack_file_bytes_    = size;
    };

    try {
        parse_pack();
    } catch (const ArtifactError&) {
        if (mode_ != SidecarMode::Refresh) { throw; }
        std::filesystem::remove(pack_path_, error);
        ++stats_.failure;
        index_.clear();
        pack_payload_bytes_ = 0;
        pack_file_bytes_    = 0;
    }
}

SidecarKey Sidecar::key_for(const DerivedObject& object, std::string_view source_id,
                            std::optional<std::uint64_t> source_xxh3,
                            std::string_view second_source_id,
                            std::optional<std::uint64_t> second_xxh3) const {
    const bool reads_source = derived_reads_source(object.transform);
    if (reads_source != source_xxh3.has_value()) {
        throw ArtifactError(object.object.id + ": a cache key " +
                            (reads_source ? "needs its source's bytes, which this transformation reads"
                                          : "takes no source digest, and this object's transformation "
                                            "reads only its source's shape"));
    }
    std::string text = "nids:v2\nentry:";
    text += entry_;
    text += "\nsource:";
    text += source_id;
    text += source_xxh3.has_value() ? "\nsource-content:" + hex(*source_xxh3)
                                    : "\nsource-shape-only";
    if (object.second_source.index != std::numeric_limits<std::size_t>::max()) {
        if (object.transform != DerivedTransform::Concatenate || !second_xxh3) {
            throw ArtifactError(object.object.id + ": concatenate needs its second source's bytes");
        }
        text += "\nsecond:" + std::string(second_source_id) + "\nsecond-content:" + hex(*second_xxh3);
    } else if (second_xxh3) {
        throw ArtifactError(object.object.id + ": a second source digest has no second source");
    }
    text += "\nidentity:";
    text += object.identity();
    text += "\nobject:";
    text += object.object.id;
    text += '|';
    text += object.object.format;
    text += '|';
    text += object.object.layout;
    text += '|';
    for (std::size_t rank = 0; rank < object.object.shape.size(); ++rank) {
        text += (rank ? "," : "");
        text += std::to_string(object.object.shape[rank]);
    }
    text += '|';
    text += std::to_string(object.object.bytes);
    return SidecarKey{.text     = std::move(text),
                      .readable = readable_name(object.object.id)};
}

std::optional<SidecarHit> Sidecar::locate(const SidecarKey& key, std::uint64_t payload) const {
    if (mode_ == SidecarMode::Off) { return std::nullopt; }
    ++stats_.looked;
    ensure_loaded();
    const auto it = index_.find(key.text);
    if (it == index_.end()) { return std::nullopt; }
    const auto& pe = it->second;
    if (pe.object_bytes != payload) {
        if (mode_ != SidecarMode::Refresh) {
            throw ArtifactError(pack_path_.string() + ": caches " + std::to_string(pe.object_bytes) +
                                " bytes for " + key.readable + ", and the plan declares " +
                                std::to_string(payload) + ": refresh the sidecar, or remove this file");
        }
        ++stats_.failure;
        return std::nullopt;
    }
    ++stats_.hits;
    return SidecarHit{
        .path               = pack_path_,
        .payload_offset     = pe.payload_offset,
        .payload_bytes      = pe.payload_bytes,
        .object_bytes       = pe.object_bytes,
        .xxh3               = pe.xxh3,
        .pack_payload_bytes = pack_payload_bytes_,
        .file_bytes         = pack_file_bytes_,
    };
}

std::optional<Bytes> Sidecar::read(const SidecarHit& hit) const {
    Bytes bytes(static_cast<std::size_t>(hit.object_bytes));
    std::ifstream in(hit.path, std::ios::binary);
    if (!in.seekg(static_cast<std::streamoff>(hit.payload_offset)) ||
        !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw ArtifactError(hit.path.string() +
                            ": could not read the cached payload its index declares");
    }
    if (const auto got = xxh3_64bits(bytes); got != hit.xxh3) {
        if (mode_ != SidecarMode::Refresh) {
            throw ArtifactError(hit.path.string() + ": cached payload hashes to " + hex(got) +
                                ", and its index says " + hex(hit.xxh3) +
                                ": refresh the sidecar, or remove this file");
        }
        ++stats_.failure;
        return std::nullopt;
    }
    return bytes;
}

bool Sidecar::write(const SidecarKey& key, std::span<const std::byte> bytes) const {
    if (mode_ == SidecarMode::Off || mode_ == SidecarMode::ReadOnly) { return false; }
    if (staged_failed_) {
        ++stats_.failure;
        return false;
    }
    ensure_loaded();

    std::error_code error;
    if (!staged_stream_.is_open()) {
        if (!std::filesystem::is_directory(directory_)) {
            std::filesystem::create_directories(directory_, error);
            if (error && !std::filesystem::is_directory(directory_)) {
                staged_failed_ = true;
                ++stats_.failure;
                return false;
            }
        }
        staged_tmp_path_ = SidecarPath(pack_path_.string() + ".tmp" + hex(temporary_tag()));
        staged_stream_.open(staged_tmp_path_, std::ios::binary | std::ios::trunc);
        std::array<std::byte, kHeaderBytes> blank{};
        staged_stream_.write(reinterpret_cast<const char*>(blank.data()),
                             static_cast<std::streamsize>(blank.size()));
        if (!staged_stream_) {
            discard_staged();
            staged_failed_ = true;
            ++stats_.failure;
            return false;
        }
        staged_offset_ = kHeaderBytes;
        staged_preserved_existing_ = false;
        // In non-Refresh modes, copy the existing pack's payload region verbatim up front so that
        // every existing entry keeps its exact payload_offset across commit(). Any hits already
        // registered in `Reader::adopt_plan` remain valid after the atomic rename.
        if (!index_.empty() && pack_payload_bytes_ > 0 && mode_ != SidecarMode::Refresh &&
            std::filesystem::is_regular_file(pack_path_)) {
            std::ifstream existing(pack_path_, std::ios::binary);
            if (!existing ||
                !stream_copy_bytes(existing, kHeaderBytes, staged_stream_, pack_payload_bytes_)) {
                discard_staged();
                staged_failed_ = true;
                ++stats_.failure;
                return false;
            }
            staged_offset_ = kHeaderBytes + pack_payload_bytes_;
            staged_preserved_existing_ = true;
        }
    }

    const auto span = align_up(static_cast<std::uint64_t>(bytes.size()), kObjectAlignment,
                               "cached payload span");
    const std::uint64_t offset = staged_offset_;
    const std::uint64_t hash   = xxh3_64bits(bytes);
    staged_stream_.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
    if (span > bytes.size()) {
        const std::vector<std::byte> padding(static_cast<std::size_t>(span - bytes.size()),
                                             std::byte{0});
        staged_stream_.write(reinterpret_cast<const char*>(padding.data()),
                             static_cast<std::streamsize>(padding.size()));
    }
    if (!staged_stream_) {
        discard_staged();
        staged_failed_ = true;
        ++stats_.failure;
        return false;
    }
    PackEntry pe{
        .payload_offset = offset,
        .payload_bytes  = span,
        .object_bytes   = static_cast<std::uint64_t>(bytes.size()),
        .xxh3           = hash,
    };
    if (!staged_entries_.contains(key.text)) {
        staged_order_.emplace_back(key.text, pe);
    } else {
        for (auto& [k, v] : staged_order_) {
            if (k == key.text) { v = pe; break; }
        }
    }
    staged_entries_[key.text] = pe;
    staged_offset_ += span;
    ++stats_.writes;
    return true;
}

bool Sidecar::commit() const {
    if (!staged_stream_.is_open()) { return !staged_failed_; }

    // Preserve any untouched entries from an existing pack file (e.g. another component sharing
    // the same `.nids` pack, or an incremental `Auto` fill).
    std::vector<std::pair<std::string, PackEntry>> final_entries;
    if (staged_preserved_existing_) {
        final_entries.reserve(index_.size() + staged_order_.size());
        for (const auto& [key, old_pe] : index_) {
            if (staged_entries_.contains(key)) { continue; }
            final_entries.emplace_back(key, old_pe);
        }
        for (const auto& entry : staged_order_) {
            final_entries.push_back(entry);
        }
    } else {
        final_entries = staged_order_;
        if (!index_.empty() && std::filesystem::is_regular_file(pack_path_)) {
            std::ifstream existing(pack_path_, std::ios::binary);
            if (existing) {
                for (const auto& [key, old_pe] : index_) {
                    if (staged_entries_.contains(key)) { continue; }
                    const std::uint64_t new_offset = staged_offset_;
                    if (!stream_copy_bytes(existing, old_pe.payload_offset, staged_stream_,
                                           old_pe.payload_bytes)) {
                        discard_staged();
                        staged_failed_ = true;
                        ++stats_.failure;
                        return false;
                    }
                    PackEntry moved = old_pe;
                    moved.payload_offset = new_offset;
                    final_entries.emplace_back(key, moved);
                    staged_offset_ += old_pe.payload_bytes;
                }
            }
        }
    }

    const std::uint64_t index_offset = staged_offset_;
    std::vector<std::byte> index_buf;
    index_buf.reserve(final_entries.size() * 256);
    for (const auto& [key, pe] : final_entries) {
        append_u64(index_buf, pe.payload_offset);
        append_u64(index_buf, pe.payload_bytes);
        append_u64(index_buf, pe.object_bytes);
        append_u64(index_buf, pe.xxh3);
        append_u32(index_buf, static_cast<std::uint32_t>(key.size()));
        const auto* raw = reinterpret_cast<const std::byte*>(key.data());
        index_buf.insert(index_buf.end(), raw, raw + key.size());
    }
    const std::uint64_t index_hash = xxh3_64bits(index_buf);
    if (!index_buf.empty()) {
        staged_stream_.write(reinterpret_cast<const char*>(index_buf.data()),
                             static_cast<std::streamsize>(index_buf.size()));
    }

    std::array<std::byte, kHeaderBytes> header{};
    std::memcpy(header.data(), kPackMagic.data(), kPackMagic.size());
    put_u32(header.data() + kVersionAt, kPackVersion);
    put_u32(header.data() + kEntryCountAt, static_cast<std::uint32_t>(final_entries.size()));
    put_u64(header.data() + kIndexOffsetAt, index_offset);
    put_u64(header.data() + kIndexBytesAt, static_cast<std::uint64_t>(index_buf.size()));
    put_u64(header.data() + kIndexHashAt, index_hash);

    staged_stream_.seekp(0);
    staged_stream_.write(reinterpret_cast<const char*>(header.data()),
                         static_cast<std::streamsize>(header.size()));
    staged_stream_.flush();
    const bool ok = static_cast<bool>(staged_stream_);
    staged_stream_.close();
    if (!ok) {
        discard_staged();
        staged_failed_ = true;
        ++stats_.failure;
        return false;
    }

    std::error_code error;
    std::filesystem::rename(staged_tmp_path_, pack_path_, error);
    if (error) {
        discard_staged();
        staged_failed_ = true;
        ++stats_.failure;
        return false;
    }

    staged_tmp_path_.clear();
    staged_offset_ = 0;
    staged_preserved_existing_ = false;
    staged_order_.clear();
    staged_entries_.clear();

    // Update in-memory index to reflect the published pack.
    index_.clear();
    for (auto& [key, pe] : final_entries) {
        index_.emplace(std::move(key), pe);
    }
    pack_payload_bytes_ = index_offset - kHeaderBytes;
    pack_file_bytes_    = index_offset + static_cast<std::uint64_t>(index_buf.size());
    loaded_             = true;
    return true;
}

} // namespace ninfer::artifact
