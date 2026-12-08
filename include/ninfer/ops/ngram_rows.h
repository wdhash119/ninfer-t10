#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Stored row encodings of the Qwen3.8-Flash-Next family's n-gram table. One row is one hash head's
// `width`-wide slice of the embedding: 160 values for Qwen3.8-Flash-Next (an embedding of 2560 over
// 16 heads), 128 for Qwen4-35B-A3B (2048 over 16). A width is a multiple of 32 up to 256.
enum class NgramRowFormat : std::uint8_t {
    Bf16,
    Fp8E4M3RowScale,
    Iq4Nl,
    Q8_0,
};

[[nodiscard]] std::uint32_t ngram_row_bytes(NgramRowFormat format, std::uint32_t width);

// Staged row stride (bytes) for tiered mixed-precision n-gram tables:
// byte 0 = tier tag (0 = hot, 1 = cold), byte 1 = 0, bytes [2 .. 2 + tier_row_bytes) = raw row
// payload, aligned up to 4 bytes for clean staging.
[[nodiscard]] std::uint32_t ngram_tiered_staged_row_bytes(NgramRowFormat hot_format,
                                                          NgramRowFormat cold_format,
                                                          std::uint32_t width);

void ngram_embed_rows(const Tensor& rows, NgramRowFormat format, std::int32_t heads,
                      Tensor& embedding, cudaStream_t stream);

// Decodes staged tiered mixed-precision n-gram rows where each staged row carries a 1-byte tier
// tag (0 = hot_format, 1 = cold_format) followed by 1 padding byte and the raw row bytes.
void ngram_embed_tiered_rows(const Tensor& rows, NgramRowFormat hot_format,
                             NgramRowFormat cold_format, std::int32_t heads, Tensor& embedding,
                             cudaStream_t stream);

} // namespace ninfer::ops
