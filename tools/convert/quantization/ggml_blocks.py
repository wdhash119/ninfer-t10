"""ggml K-quant block writer, so a conversion can target `gguf_blocks_v1` tensors.

Why this exists: these cards sit at the DRAM bandwidth wall while decoding with eight
lanes (374 of 375 GB/s, see docs/performance/tesla-t10-p0-night-2026-11-27.md section 15),
so bytes moved per round convert almost one-for-one into throughput. The production
artifact carries 6.04 GiB of `gguf_q6_k` (attention projections) and 3.43 GiB of
`gguf_q8_0`; dropping either to `gguf_q4_k` is worth about 9.5% of the whole artifact.
Nothing on this machine can write a ggml block - `third_party/ggml-quants` vendors only
the dequantizers (llama.cpp `a25c9865`), and the recipes in /public/llm/models/qwen that
name `ggml_q4_k` belong to a quantizer built elsewhere. So the block writer lives here.

The block contract is read off the vendored sources rather than from memory, and the two
places that define it are cited inline:
  * `src/ggml-common.h:343-353` - `block_q4_K` is two binary16 (`d`, `dmin`), then
    `scales[12]` holding eight 6-bit scales and eight 6-bit mins, then `qs[128]` of 4-bit
    codes; 144 bytes per 256 values.
  * `src/ggml-cuda/dequantize.cuh:177-213` - `get_scale_min_k4` and `dequantize_q4_K`,
    which say how the six-bit scale/min pairs share bytes and which nibble belongs to
    which value: `y = d * scale6[j] * code - dmin * min6[j]`, low nibble of a byte to the
    first 32 values of a 64-value sub-block pair, high nibble to the second 32.

`quantize_q4_k` below is the exact inverse of `dequantize_q4_k`, which is what makes this
module testable without the engine: quantizing the FP8 source weights and dequantizing the
result must land at the same error as the artifact's own `gguf_q4_k` tensors, which were
quantized by llama.cpp for the same weights. Running that comparison is what
`python -m tools.convert.quantization.ggml_blocks` does.
"""

from __future__ import annotations

# Resolved by the interpreter the conversions run under (/public/llm/venv/sm75), not by the one
# the python language server defaults to - the same import sits in quantization/groupwise.py,
# tools/artifact/tensor_output.py and tools/eval/gguf_eval.py, and the repo ships no pyright
# configuration to point at that venv.
import numpy as np  # pyright: ignore[reportMissingImports]

Q4_K_BLOCK_VALUES = 256
Q4_K_BLOCK_BYTES = 144
Q4_K_SUB_BLOCK_VALUES = 32


def pack_scale_min_k4(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """Pack eight 6-bit scales and eight 6-bit mins into twelve bytes.

    Inverse of `get_scale_min_k4` in `src/ggml-cuda/dequantize.cuh:177`, reproduced here
    as the reader it must agree with:

        j < 4:  d = q[j] & 63;         m = q[j+4] & 63
        j >= 4: d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
                m = (q[j+4] >>  4) | ((q[j]   >> 6) << 4)

    so bytes 0..3 carry the low six bits of scales 0..3 and bytes 4..7 the low six bits of
    mins 0..3; the two high bits of scales 4..7 ride in the top of bytes 0..3 and those of
    mins 4..7 in the top of bytes 4..7, while bytes 8..11 hold the low nibbles of
    scale/min pairs 4..7.
    """
    scales = np.asarray(scales, dtype=np.uint8).reshape(-1, 8)
    mins = np.asarray(mins, dtype=np.uint8).reshape(-1, 8)
    out = np.zeros((scales.shape[0], 12), dtype=np.uint8)
    low = slice(0, 4)
    out[:, low] = scales[:, low] & 0x3F
    out[:, 4:8] = mins[:, low] & 0x3F
    high = slice(4, 8)
    out[:, low] |= ((scales[:, high] >> 4) & 0x3) << 6
    out[:, 4:8] |= ((mins[:, high] >> 4) & 0x3) << 6
    out[:, 8:12] = (scales[:, high] & 0x0F) | ((mins[:, high] & 0x0F) << 4)
    return out


def unpack_scale_min_k4(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The reader, kept so the round trip is checked against the vendored formula."""
    q = np.asarray(q, dtype=np.uint8).reshape(-1, 12)
    scales = np.zeros((q.shape[0], 8), dtype=np.uint8)
    mins = np.zeros((q.shape[0], 8), dtype=np.uint8)
    scales[:, 0:4] = q[:, 0:4] & 63
    mins[:, 0:4] = q[:, 4:8] & 63
    scales[:, 4:8] = (q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)
    mins[:, 4:8] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return scales, mins


def quantize_q4_k(weight: np.ndarray) -> bytes:
    """Quantize logical [N, K] values into `gguf_q4_k` blocks, row-major blocks.

    Real-value reconstruction is `d * scale6[j] * code - dmin * min6[j]`, so per
    sub-block the pair (scale, min) must reproduce the block's maximum and minimum
    values, and the super-block's `d`/`dmin` bound the per-sub-block steps. Rounding the
    scale down (never up) keeps a code at 15 from exceeding the sub-block maximum.
    """
    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("q4_K quantization needs a matrix")
    rows, cols = values.shape
    if cols % Q4_K_BLOCK_VALUES:
        raise ValueError(f"K must be a multiple of {Q4_K_BLOCK_VALUES}, got {cols}")

    blocks = values.reshape(-1, Q4_K_BLOCK_VALUES)
    subs = blocks.reshape(-1, 8, Q4_K_SUB_BLOCK_VALUES)
    sub_max = subs.max(axis=2)
    sub_min = subs.min(axis=2)

    # A sub-block's 4-bit code spans 0..15 against an offset, so its real step is its value
    # range divided by 15 and its real offset is -min (code 0 reconstructs the minimum).
    # The super-block's binary16 fields are then the coarse units that carry those two real
    # values in six bits each: d = max(step)/63, dmin = max(offset)/63. Getting this wrong is
    # loud - dividing by 127 instead rebuilds half the amplitude and shows up as a relative
    # L1 error near 0.7 on a round trip.
    step = np.maximum((sub_max - sub_min) / 15.0, 1e-38)
    offset = np.maximum(-sub_min, 0.0)
    d = np.maximum(step.max(axis=1) / 63.0, 1e-38).astype(np.float16).astype(np.float32)
    dmin = np.maximum(offset.max(axis=1) / 63.0, 1e-38)
    dmin = np.where(offset.max(axis=1) > 0.0, dmin, np.float32(1.0)).astype(np.float16).astype(np.float32)

    scales = np.clip(np.round(step / np.maximum(d[:, None], 1e-38)), 1, 63).astype(np.uint8)
    mins = np.clip(np.round(offset / np.maximum(dmin[:, None], 1e-38)), 0, 63).astype(np.uint8)

    real_scale = (d[:, None] * scales).astype(np.float32)
    real_min = (dmin[:, None] * mins).astype(np.float32)
    # A sub-block whose 6-bit scale index rounds to zero has no step at all, so its codes are

    # defined only as zero; dividing by 1e-38 instead of not dividing overflowed to inf and the
    # following cast produced nan. An infinite denominator gives code 0 directly and stays finite.
    divisor = np.where(real_scale[:, :, None] > 0, real_scale[:, :, None], np.inf)
    codes = np.rint((subs + real_min[:, :, None]) / divisor)
    codes = np.clip(codes, 0, 15).astype(np.uint8).reshape(-1, 8 * Q4_K_SUB_BLOCK_VALUES)

    # `dequantize_q4_K` reads a byte's low nibble as value 64j + l and its high nibble as
    # value 64j + 32 + l, i.e. the codes of sub-blocks 2j and 2j + 1 are interleaved.
    pairs = codes.reshape(-1, 4, 2, Q4_K_SUB_BLOCK_VALUES)
    qs = pairs[:, :, 0, :] | (pairs[:, :, 1, :] << 4)

    dm = np.empty((blocks.shape[0], 4), dtype=np.uint8)
    # One reinterpret each: the two binary16 fields are the block's first four bytes, so
    # cast to float16 and view the bytes - stacking a second view on top of the first
    # silently doubles the element count.
    dm[:, 0:2] = np.ascontiguousarray(d, dtype=np.float16).view(np.uint8).reshape(-1, 2)
    dm[:, 2:4] = np.ascontiguousarray(dmin, dtype=np.float16).view(np.uint8).reshape(-1, 2)
    scales_bytes = pack_scale_min_k4(scales, mins)

    out = np.concatenate([dm, scales_bytes, qs.reshape(blocks.shape[0], 128)], axis=1)
    assert out.shape[1] == Q4_K_BLOCK_BYTES, out.shape
    return out.tobytes()


def dequantize_q4_k(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Mirror of `dequantize_q4_K` in `src/ggml-cuda/dequantize.cuh:188`."""
    rows, cols = shape
    if cols % Q4_K_BLOCK_VALUES:
        raise ValueError(f"K must be a multiple of {Q4_K_BLOCK_VALUES}, got {cols}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q4_K_BLOCK_BYTES)
    if blocks.shape[0] * Q4_K_BLOCK_VALUES != rows * cols:
        raise ValueError(f"{len(raw)} bytes cannot hold {shape} as q4_K blocks")

    # Column slices of the block table are not contiguous, and numpy refuses to reinterpret
    # a non-contiguous buffer, so each view is taken over an explicit copy.
    dm = np.ascontiguousarray(blocks[:, 0:4])
    d = dm[:, 0:2].view(np.float16).astype(np.float32)[:, 0]
    dmin = dm[:, 2:4].view(np.float16).astype(np.float32)[:, 0]
    scales, mins = unpack_scale_min_k4(np.ascontiguousarray(blocks[:, 4:16]))
    qs = np.ascontiguousarray(blocks[:, 16:144])
    low = qs & 0x0F
    high = qs >> 4
    codes = np.empty((blocks.shape[0], 8, Q4_K_SUB_BLOCK_VALUES), dtype=np.uint8)
    codes[:, 0::2] = low.reshape(-1, 4, 32)
    codes[:, 1::2] = high.reshape(-1, 4, 32)

    real_scale = d[:, None] * scales
    real_min = dmin[:, None] * mins
    values = real_scale[:, :, None] * codes - real_min[:, :, None]
    return values.reshape(rows, cols)


if __name__ == "__main__":
    # A round trip on random data only proves the two functions agree with each other; the
    # run against the production artifact's own q4_K tensors, comparing both against the
    # FP8 source weights, is what ties them to the engine's dequantizer.
    rng = np.random.default_rng(20261129)
    for _ in range(3):
        w = rng.normal(0.0, 0.02, size=(8, 512)).astype(np.float32)
        back = dequantize_q4_k(quantize_q4_k(w), (8, 512))
        rel = np.abs(back - w).mean() / np.abs(w).mean()
        print(f"round trip relative L1 {rel:.5f}")
