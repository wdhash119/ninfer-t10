#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::artifact {

// Standard XXH3-64 hash (seed = 0), bit-identical to libxxhash's XXH3_64bits.
[[nodiscard]] std::uint64_t xxh3_64bits(const void* data, std::size_t len) noexcept;
[[nodiscard]] inline std::uint64_t xxh3_64bits(std::span<const std::byte> data) noexcept {
    return xxh3_64bits(data.data(), data.size());
}
[[nodiscard]] inline std::uint64_t xxh3_64bits(std::string_view data) noexcept {
    return xxh3_64bits(data.data(), data.size());
}

// Streaming XXH3-64 state (seed = 0) for hashing multi-segment or multi-GiB objects without
// buffering the entire object in memory.
class Xxh3Stream {
public:
    Xxh3Stream() noexcept;
    void update(const void* data, std::size_t len) noexcept;
    void update(std::span<const std::byte> data) noexcept { update(data.data(), data.size()); }
    [[nodiscard]] std::uint64_t digest() const noexcept;

private:
    alignas(64) std::uint64_t acc_[8];
    alignas(64) std::uint8_t buffer_[256];
    std::size_t buffered_       = 0;
    std::size_t stripes_done_   = 0;
    std::uint64_t total_len_    = 0;
    std::uint8_t last_64_[64]   = {};
    bool have_long_             = false;
};

[[nodiscard]] std::string format_xxh3_hex(std::uint64_t value);
[[nodiscard]] std::optional<std::uint64_t> parse_xxh3_hex(std::string_view hex) noexcept;

} // namespace ninfer::artifact
