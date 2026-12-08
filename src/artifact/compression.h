#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

enum class CompressionCodec : std::uint8_t {
    None = 0,
    Zstd = 1,
    Lz4  = 2,
};

[[nodiscard]] CompressionCodec parse_compression_codec(std::string_view name);
[[nodiscard]] std::string_view compression_codec_name(CompressionCodec codec) noexcept;

[[nodiscard]] std::vector<std::byte> compress_block(CompressionCodec codec,
                                                    std::span<const std::byte> input,
                                                    int level = 3);

void decompress_block(CompressionCodec codec, std::span<const std::byte> compressed,
                      std::span<std::byte> output);

} // namespace ninfer::artifact
