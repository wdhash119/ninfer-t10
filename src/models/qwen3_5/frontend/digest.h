#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::models::qwen3_5::frontend {

using Sha256Digest = std::array<std::uint8_t, 32>;

// Incremental SHA-256 for objects too large to hold in one host allocation (native PLE tables).
// `update` may split a block across calls; `finish` applies the one standard padding/final block pair.
class Sha256Stream {
public:
    Sha256Stream();
    void update(std::span<const std::uint8_t> input);
    [[nodiscard]] Sha256Digest finish();

private:
    std::array<std::uint32_t, 8> state_;
    std::array<std::uint8_t, 64> block_{};
    std::uint64_t total_bytes_ = 0;
    std::size_t block_bytes_ = 0;
    bool finished_ = false;
};

[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> input);
[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> input,
                                  const std::function<void()>& checkpoint);
[[nodiscard]] Sha256Digest sha256(std::string_view input);
[[nodiscard]] std::string sha256_hex(const Sha256Digest& digest);

} // namespace ninfer::models::qwen3_5::frontend
