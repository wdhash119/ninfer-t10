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

Q8_0_BLOCK_VALUES = 32
Q8_0_BLOCK_BYTES = 34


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


Q6_K_BLOCK_VALUES = 256
Q6_K_BLOCK_BYTES = 210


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


def dequantize_q8_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Mirror of `dequantize_q8_0` in `src/ggml-cuda/dequantize.cuh:110-120`.

    `block_q8_0` is `ggml_half d; int8_t qs[32]` (`src/ggml-common.h:255-260`), 34 bytes per
    32 values = 8.5 bpw. The reader there is `v = qs * d` with **no** `-128` offset: `qs` is
    declared `int8_t`, so the stored code is already signed. That is the one convention that
    is easy to get backwards and cheap to check - taking the bytes as unsigned and subtracting
    128 changes the reconstruction by a full scale step everywhere, which lands at relative L1
    ~1.15 against the source rather than ~0.01.

    It lives here because the byte census for the q6_K -> q4_K lever has to price q8_0 too
    (3.43 GiB of it), and the third quality tier is `q8_0 -> q6_K`.
    """
    rows, cols = shape
    if cols % Q8_0_BLOCK_VALUES:
        raise ValueError(f"K must be a multiple of {Q8_0_BLOCK_VALUES}, got {cols}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q8_0_BLOCK_BYTES)
    if blocks.shape[0] * Q8_0_BLOCK_VALUES != rows * cols:
        raise ValueError(f"{len(raw)} bytes cannot hold {shape} as q8_0 blocks")
    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).astype(np.float32)[:, 0]
    codes = np.ascontiguousarray(blocks[:, 2:34]).view(np.int8).astype(np.float32)
    return (d[:, None] * codes).reshape(rows, cols)


def dequantize_q6_k(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Mirror of `dequantize_q6_K` in `src/ggml-cuda/dequantize.cuh:246-266`.

    `block_q6_K` is `ql[128]`, `qh[64]`, `scales[16]`, `d` (`src/ggml-common.h:378-384`),
    210 bytes per 256 values = 6.5625 bpw. Reconstruction is
    `y = d * scale[j] * (code - 32)` with a 6-bit code built from a low nibble in `ql` and two
    high bits in `qh`; the kernel's thread layout says how the three arrays interleave, and it
    is *not* the order the struct fields are declared in:

        value v = 128*ip + il + 32*sub      (ip in 0..1, il in 0..31, sub in 0..3)
        ql byte = 64*ip + il + 32*(sub & 1), low nibble if sub < 2 else high nibble
        qh byte = 32*ip + il,               bits 2*sub..2*sub+1 are the top two code bits
        scale   = scales[v // 16]           (int8, whole byte)

    The scale index is the value index divided by 16, which is what the kernel's odd-looking
    `is = 8*ip + il/16` followed by `sc[0], sc[2], sc[4], sc[6]` adds up to - the kernel walks
    values 128*ip+il, +32, +64, +96 while the writer stores the 16 sub-block scales in value
    order (`quantize_row_q6_K_ref` in `ggml/src/ggml-quants.c:1913`). Pairing them any other
    way is silent and expensive: `2*(sub & 1)` instead of `2*sub` permutes the scales between
    the four 32-value quarters and lands at relative L1 1.34 against the source weight, i.e.
    the same magnitude as an unrelated tensor.
    `scales` is signed and used as stored: `y` multiplies it directly, with no `& 63` (the 6-bit
    range is a property of the other K-quants, not of q6_K - `quantize_row_q6_K_ref` writes
    `MIN(127, nearest_int(iscale * scale))` into an int8, and both `d` and the scales can be
    negative because `iscale = -128/max_scale`). Reading it unsigned, or pairing nibbles with
    the wrong sub-block, both land at relative L1 ~1.4 against the source weight the tensor
    came from - which is exactly the check
    `profiles/bench/t10-plan-20261127/validate_q4k.py` runs on the production artifact.

    This is the input side of the `q6_K -> q4_K` lever: 6.04 GiB of the artifact is q6_K, and
    the tier-1 damage is measured by quantizing what this returns.
    """
    rows, cols = shape
    if cols % Q6_K_BLOCK_VALUES:
        raise ValueError(f"K must be a multiple of {Q6_K_BLOCK_VALUES}, got {cols}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q6_K_BLOCK_BYTES)
    if blocks.shape[0] * Q6_K_BLOCK_VALUES != rows * cols:
        raise ValueError(f"{len(raw)} bytes cannot hold {shape} as q6_K blocks")

    ql = np.ascontiguousarray(blocks[:, 0:128])
    qh = np.ascontiguousarray(blocks[:, 128:192])
    scales = np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(blocks[:, 208:210]).view(np.float16).astype(np.float32)[:, 0]

    # (ip, il, sub) -> value position, and the byte/nibble each of the three arrays comes from.
    # Kept in uint8 until the last multiply: a (349k x 256) float32 temporary is 358 MB, and
    # this ran on a 46 GB box already holding the engine, so widening early is what OOMed.
    ip = np.repeat(np.arange(2, dtype=np.int64), 128)  # per value, aligned with pos below
    pos = np.arange(256, dtype=np.int64)
    # `sub` is the 32-value quarter *within its own 128-value half* - the kernel restarts it
    # at 0 for the second half (`y = yy + 128*ip + il`), so using pos//32 would run it to 7
    # and shift qh by up to 14 bits, which silently zeroes the top code bits of every value
    # from 128 on: the first half of each block decodes perfectly and the second half is noise.
    il, sub = pos % 32, (pos % 128) // 32
    nibble_source = ql[:, 64 * ip + il + 32 * (sub & 1)]
    nibble = np.where(sub < 2, nibble_source, nibble_source >> 4) & 0x0F
    high = (qh[:, 32 * ip + il] >> (2 * sub)) & 0x03
    scale = scales[:, pos // 16]
    codes = nibble | (high << 4)
    values = d[:, None] * scale * (codes.astype(np.float32) - 32.0)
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
