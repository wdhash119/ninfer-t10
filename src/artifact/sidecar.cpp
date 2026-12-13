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

// `NIDS` -- NInfer Derived Sidecar -- with the format's own version, because a cache written by another
// build has to be recognized or refused, never trusted by assuming. It is not the artifact's version:
// a sidecar holds computed weights of an entry, not an entry.
constexpr std::array<std::byte, 8> kMagic{
    std::byte{'N'}, std::byte{'I'}, std::byte{'D'}, std::byte{'S'},
    std::byte{0}, std::byte{1}, std::byte{0}, std::byte{0}};
constexpr std::uint32_t kFormatVersion = 1;

// The payload begins here, so that a cached weight can be read positionally the way a weight of a
// continuation part can: the same span a NInfer part leaves before its payload, for the same reason.
constexpr std::uint64_t kHeaderBytes = kSidecarPayloadOffset;
constexpr std::uint64_t kVersionAt   = 8;
constexpr std::uint64_t kKeyLengthAt = 12;
constexpr std::uint64_t kSpanAt      = 16;
constexpr std::uint64_t kObjectAt    = 24;
constexpr std::uint64_t kHashAt      = kSidecarPayloadHashOffset;
constexpr std::uint64_t kKeyAt       = 40;
constexpr std::uint64_t kKeyLimit    = kHeaderBytes - kKeyAt;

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

// A file name a person can read next to the hash: the declared object's id with what a path cannot
// carry replaced, and shortened, because a file system's patience for a name is finite and the hash
// behind it is what actually says which bytes these are.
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

// A key in a message, shortened when it is long. The point is to say which weight disagrees with what,
// not to fill a terminal with a description of an object.
[[nodiscard]] std::string brief(std::string_view text) {
    constexpr std::size_t kLimit = 160;
    if (text.size() <= kLimit) { return std::string(text); }
    return std::string(text.substr(0, kLimit)) + "...";
}

void read_header(const std::filesystem::path& path, std::span<std::byte> header) {
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        throw ArtifactError(path.string() + ": could not read the sidecar header it declares");
    }
}

// A name no other writer of this cache is using at the same moment: the first use of a process picks a
// starting value from the clock, and every entry after it takes the next one.
[[nodiscard]] std::uint64_t temporary_tag() noexcept {
    static const std::uint64_t start = xxh3_64bits(std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    static std::atomic<std::uint64_t> next{0};
    return start + next.fetch_add(1);
}

// What a file that claims to hold `key` actually says about itself. Everything it must not disagree
// with is checked here, because the file's name is a hash and a hash says nothing on its own.
[[nodiscard]] SidecarHit inspect(const std::filesystem::path& path, std::uint64_t size,
                                const SidecarKey& key, std::uint64_t payload) {
    if (size < kHeaderBytes) {
        throw ArtifactError(path.string() + ": a sidecar entry is " + std::to_string(size) +
                            " bytes, shorter than the " + std::to_string(kHeaderBytes) +
                            "-byte header that says what it is");
    }
    std::array<std::byte, kHeaderBytes> header{};
    read_header(path, header);
    if (!std::equal(kMagic.begin(), kMagic.end(), header.begin())) {
        throw ArtifactError(path.string() + ": not a NInfer sidecar entry");
    }
    if (const auto version = at_u32(header.data() + kVersionAt); version != kFormatVersion) {
        throw ArtifactError(path.string() + ": sidecar entry is version " +
                            std::to_string(version) + ", and this build writes " +
                            std::to_string(kFormatVersion));
    }
    const auto key_length = at_u32(header.data() + kKeyLengthAt);
    if (key_length > kKeyLimit) {
        throw ArtifactError(path.string() + ": its header declares a key of " +
                            std::to_string(key_length) + " bytes, which does not fit it");
    }
    const std::string stored(reinterpret_cast<const char*>(header.data() + kKeyAt), key_length);
    if (stored != key.text) {
        // The name is a hash, so this is the only thing standing between two weights and each other's
        // bytes. It is checked rather than assumed, and what it disagrees with is said.
        throw ArtifactError(path.string() + ": caches bytes for " + brief(stored) +
                            ", and this entry asked for " + brief(key.text) +
                            ": refresh the sidecar, or remove this file");
    }
    const auto span         = at_u64(header.data() + kSpanAt);
    const auto object_bytes = at_u64(header.data() + kObjectAt);
    const auto hash         = at_u64(header.data() + kHashAt);
    if (object_bytes != payload) {
        throw ArtifactError(path.string() + ": caches " + std::to_string(object_bytes) +
                            " bytes for this weight, and the plan declares " +
                            std::to_string(payload) + ": refresh the sidecar, or remove this file");
    }
    if (span < object_bytes || span % kObjectAlignment) {
        throw ArtifactError(path.string() + ": declares a payload span of " + std::to_string(span) +
                            " bytes, which does not hold the weight it caches or does not end on NInfer's "
                            "object alignment");
    }
    if (size != kHeaderBytes + span) {
        throw ArtifactError(path.string() + ": holds " + std::to_string(size) +
                            " bytes and declares a payload span of " + std::to_string(span) +
                            ", which with its header would be " + std::to_string(kHeaderBytes + span));
    }
    return SidecarHit{
        .path          = path,
        .payload_bytes = span,
        .object_bytes  = object_bytes,
        .xxh3          = hash,
        .file_bytes    = size,
    };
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

Sidecar::Sidecar(std::filesystem::path directory, std::string entry, SidecarMode mode)
    : directory_(std::move(directory)), entry_(std::move(entry)), mode_(mode) {}

SidecarKey Sidecar::key_for(const DerivedObject& object, std::string_view source_id,
                            std::optional<std::uint64_t> source_xxh3,
                            std::string_view second_source_id,
                            std::optional<std::uint64_t> second_xxh3) const {
    // A transformation that reads its source's values is a function of them, and the entry's id says
    // which container those values are in -- architecture, tensor count, shard lengths -- not which
    // numbers it holds. So the key names the bytes too, and a plan that changes what a weight is, or a
    // release that differs only in its values, misses the cache instead of reading a plausible stale
    // weight. A transformation that reads only the source's shape is a function of the widths the
    // declared object already states, so it neither needs nor pays for a digest.
    const bool reads_source = derived_reads_source(object.transform);
    if (reads_source != source_xxh3.has_value()) {
        throw ArtifactError(object.object.id + ": a cache key " +
                            (reads_source ? "needs its source's bytes, which this transformation reads"
                                          : "takes no source digest, and this object's transformation "
                                            "reads only its source's shape"));
    }
    // One line per question a cached copy has to answer: which entry, which object of it, which bytes
    // of that object (or that only its shape was read), which transformation with which widths, and
    // which result was declared.
    std::string text = "nids:v2\nentry:";
    text += entry_;
    text += "\nsource:";
    text += source_id;
    // Two spellings rather than one with a placeholder: a digest can never be read as the marker that
    // says there is none.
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

SidecarPath Sidecar::path_for(const SidecarKey& key) const {
    return directory_ / (key.readable + '-' + hex(xxh3_64bits(key.text)) + ".nids");
}

std::optional<SidecarHit> Sidecar::locate(const SidecarKey& key, std::uint64_t payload) const {
    if (mode_ == SidecarMode::Off) { return std::nullopt; }
    ++stats_.looked;
    const auto path = path_for(key);

    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) { return std::nullopt; } // the cache holds nothing for this weight

    try {
        const auto hit = inspect(path, size, key, payload);
        ++stats_.hits;
        return hit;
    } catch (const ArtifactError&) {
        if (mode_ != SidecarMode::Refresh) { throw; }
        // A copy that cannot be used is the thing `refresh` exists to replace: it is removed and
        // reported as a miss, so the caller computes and writes fresh bytes where the file disagreed.
        std::filesystem::remove(path, error);
        ++stats_.failure;
        return std::nullopt;
    }
}

std::optional<Bytes> Sidecar::read(const SidecarHit& hit) const {
    Bytes bytes(static_cast<std::size_t>(hit.object_bytes));
    std::ifstream in(hit.path, std::ios::binary);
    if (!in.seekg(static_cast<std::streamoff>(kHeaderBytes)) ||
        !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw ArtifactError(hit.path.string() +
                            ": could not read the cached payload its header declares");
    }
    if (const auto got = xxh3_64bits(bytes); got != hit.xxh3) {
        if (mode_ != SidecarMode::Refresh) {
            throw ArtifactError(hit.path.string() + ": its cached payload hashes to " + hex(got) +
                                ", and its header says " + hex(hit.xxh3) +
                                ": refresh the sidecar, or remove this file");
        }
        // The payload is what was corrupt, and `refresh` is the mode that was asked to fix payloads.
        std::error_code error;
        std::filesystem::remove(hit.path, error);
        ++stats_.failure;
        return std::nullopt;
    }
    return bytes;
}

bool Sidecar::write(const SidecarKey& key, std::span<const std::byte> bytes) const {
    if (mode_ == SidecarMode::Off || mode_ == SidecarMode::ReadOnly) { return false; }
    if (key.text.size() > kKeyLimit) {
        throw ArtifactError(key.readable + ": what this weight is cannot be described in the " +
                            std::to_string(kKeyLimit) + " bytes a cache header has");
    }

    std::error_code error;
    if (!std::filesystem::is_directory(directory_)) {
        std::filesystem::create_directories(directory_, error);
        if (error && !std::filesystem::is_directory(directory_)) {
            ++stats_.failure; // nowhere to keep a copy, which is the sidecar's problem and not the load's
            return false;
        }
    }

    const auto span = align_up(static_cast<std::uint64_t>(bytes.size()), kObjectAlignment,
                               "cached payload span");
    std::array<std::byte, kHeaderBytes> header{};
    std::memcpy(header.data(), kMagic.data(), kMagic.size());
    put_u32(header.data() + kVersionAt, kFormatVersion);
    put_u32(header.data() + kKeyLengthAt, static_cast<std::uint32_t>(key.text.size()));
    put_u64(header.data() + kSpanAt, span);
    put_u64(header.data() + kObjectAt, static_cast<std::uint64_t>(bytes.size()));
    // The hash covers the weight, not the padding after it, which is what the object's own checksum
    // field will be asked to cover when the Reader materializes it.
    put_u64(header.data() + kHashAt, xxh3_64bits(bytes));
    std::memcpy(header.data() + kKeyAt, key.text.data(), key.text.size());

    const auto path      = path_for(key);
    const auto temporary = SidecarPath(path.string() + ".tmp" + hex(temporary_tag()));
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        const std::vector<std::byte> padding(static_cast<std::size_t>(span - bytes.size()),
                                             std::byte{0});
        out.write(reinterpret_cast<const char*>(header.data()),
                  static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.write(reinterpret_cast<const char*>(padding.data()),
                  static_cast<std::streamsize>(padding.size()));
        out.flush();
        if (!out) {
            ++stats_.failure;
            std::filesystem::remove(temporary, error);
            return false;
        }
    }
    // Renamed rather than written into place: a load either sees a whole cached weight or does not see
    // one, and a machine that died mid-write leaves at worst a stray `.tmp` behind.
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        ++stats_.failure;
        return false;
    }
    ++stats_.writes;
    return true;
}

} // namespace ninfer::artifact
