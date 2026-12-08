#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::artifact {

inline constexpr std::array<std::byte, 8> kEntryMagic = {
    std::byte{'N'}, std::byte{'I'}, std::byte{'N'}, std::byte{'F'},
    std::byte{'E'}, std::byte{'R'}, std::byte{0},   std::byte{3},
};
inline constexpr std::array<std::byte, 8> kPartMagic = {
    std::byte{'N'}, std::byte{'I'}, std::byte{'N'}, std::byte{'P'},
    std::byte{'R'}, std::byte{'T'}, std::byte{0},   std::byte{3},
};
inline constexpr std::array<std::byte, 8> kEntryMagicV4 = {
    std::byte{'N'}, std::byte{'I'}, std::byte{'N'}, std::byte{'F'},
    std::byte{'E'}, std::byte{'R'}, std::byte{0},   std::byte{4},
};
inline constexpr std::array<std::byte, 8> kPartMagicV4 = {
    std::byte{'N'}, std::byte{'I'}, std::byte{'N'}, std::byte{'P'},
    std::byte{'R'}, std::byte{'T'}, std::byte{0},   std::byte{4},
};

inline constexpr std::size_t kHeaderBytes          = 32;
inline constexpr std::size_t kV4HeaderBytes        = 80;
inline constexpr std::uint64_t kPayloadAlignment   = 4096;
inline constexpr std::uint64_t kHugePageAlignment  = 2ULL << 20;

// v4 header flags
inline constexpr std::uint32_t kV4FlagDirectoryZstd = 1U << 0;
inline constexpr std::uint32_t kV4FlagPayloadAlign2M = 1U << 1;
inline constexpr std::uint32_t kV4FlagHasChecksums   = 1U << 2;
inline constexpr std::uint32_t kV4KnownFlags =
    kV4FlagDirectoryZstd | kV4FlagPayloadAlign2M | kV4FlagHasChecksums;

using ArtifactId = std::array<std::byte, 16>;

inline std::uint64_t read_u64_le(const std::byte* bytes) noexcept {
    std::uint64_t out = 0;
    for (unsigned i = 0; i < 8; ++i) {
        out |= std::uint64_t(std::to_integer<unsigned>(bytes[i])) << (8 * i);
    }
    return out;
}

inline std::uint32_t read_u32_le(const std::byte* bytes) noexcept {
    std::uint32_t out = 0;
    for (unsigned i = 0; i < 4; ++i) {
        out |= std::uint32_t(std::to_integer<unsigned>(bytes[i])) << (8 * i);
    }
    return out;
}

inline void write_u32_le(std::byte* bytes, std::uint32_t value) noexcept {
    for (unsigned i = 0; i < 4; ++i) {
        bytes[i] = std::byte((value >> (8 * i)) & 0xffU);
    }
}

inline void write_u64_le(std::byte* bytes, std::uint64_t value) noexcept {
    for (unsigned i = 0; i < 8; ++i) {
        bytes[i] = std::byte((value >> (8 * i)) & 0xffULL);
    }
}

struct V4Header {
    std::uint32_t flags                        = 0;
    std::uint32_t header_bytes                 = kV4HeaderBytes;
    ArtifactId id{};
    std::uint64_t directory_stored_bytes       = 0; // or part_index for continuation files
    std::uint64_t directory_uncompressed_bytes = 0;
    std::uint64_t payload_offset               = 0;
    std::uint64_t payload_alignment            = kPayloadAlignment;
    std::uint64_t directory_xxh3               = 0;
    std::uint64_t reserved                     = 0;
};

inline V4Header decode_v4_header(const std::byte* bytes) noexcept {
    V4Header h;
    h.flags                        = read_u32_le(bytes + 8);
    h.header_bytes                 = read_u32_le(bytes + 12);
    for (std::size_t i = 0; i < h.id.size(); ++i) { h.id[i] = bytes[16 + i]; }
    h.directory_stored_bytes       = read_u64_le(bytes + 32);
    h.directory_uncompressed_bytes = read_u64_le(bytes + 40);
    h.payload_offset               = read_u64_le(bytes + 48);
    h.payload_alignment            = read_u64_le(bytes + 56);
    h.directory_xxh3               = read_u64_le(bytes + 64);
    h.reserved                     = read_u64_le(bytes + 72);
    return h;
}

inline void encode_v4_header(std::byte* out, const std::array<std::byte, 8>& magic,
                             const V4Header& h) noexcept {
    for (std::size_t i = 0; i < 8; ++i) { out[i] = magic[i]; }
    write_u32_le(out + 8, h.flags);
    write_u32_le(out + 12, h.header_bytes);
    for (std::size_t i = 0; i < h.id.size(); ++i) { out[16 + i] = h.id[i]; }
    write_u64_le(out + 32, h.directory_stored_bytes);
    write_u64_le(out + 40, h.directory_uncompressed_bytes);
    write_u64_le(out + 48, h.payload_offset);
    write_u64_le(out + 56, h.payload_alignment);
    write_u64_le(out + 64, h.directory_xxh3);
    write_u64_le(out + 72, h.reserved);
}

} // namespace ninfer::artifact
