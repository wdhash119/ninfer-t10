"""Zstd and LZ4 block/seekable-chunk compression via system libzstd.so.1 / liblz4.so.1."""

from __future__ import annotations

import ctypes
import ctypes.util

from .xxh3 import xxh3_64bits_hex


def _load_zstd():
    for name in ("libzstd.so.1", "libzstd.so", ctypes.util.find_library("zstd")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
            lib.ZSTD_getErrorName.restype = ctypes.c_char_p
            return lib
        except OSError:
            continue
    return None


def _load_lz4():
    for name in ("liblz4.so.1", "liblz4.so", ctypes.util.find_library("lz4")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.LZ4_compressBound.argtypes = [ctypes.c_int]
            lib.LZ4_compressBound.restype = ctypes.c_int
            lib.LZ4_compress_default.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ]
            lib.LZ4_compress_default.restype = ctypes.c_int
            lib.LZ4_decompress_safe.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ]
            lib.LZ4_decompress_safe.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


_ZSTD = _load_zstd()
_LZ4 = _load_lz4()


def compress_block(codec: str, data: bytes | memoryview, level: int = 3) -> bytes:
    raw = bytes(data) if not isinstance(data, bytes) else data
    if codec == "none":
        return raw
    if codec == "zstd":
        if _ZSTD is None:
            raise RuntimeError("libzstd.so.1 is not available")
        bound = int(_ZSTD.ZSTD_compressBound(len(raw)))
        out = ctypes.create_string_buffer(bound)
        written = int(_ZSTD.ZSTD_compress(out, bound, ctypes.c_char_p(raw), len(raw), int(level)))
        if _ZSTD.ZSTD_isError(written):
            msg = _ZSTD.ZSTD_getErrorName(written).decode("utf-8", errors="replace")
            raise RuntimeError(f"Zstd compress failed: {msg}")
        return out.raw[:written]
    if codec == "lz4":
        if _LZ4 is None:
            raise RuntimeError("liblz4.so.1 is not available")
        cap = int(_LZ4.LZ4_compressBound(len(raw)))
        out = ctypes.create_string_buffer(cap)
        written = int(_LZ4.LZ4_compress_default(ctypes.c_char_p(raw), out, len(raw), cap))
        if written <= 0:
            raise RuntimeError("LZ4 compress failed")
        return out.raw[:written]
    raise ValueError(f"unsupported compression codec: {codec!r}")


def decompress_block(codec: str, data: bytes | memoryview, expected_len: int) -> bytes:
    raw = bytes(data) if not isinstance(data, bytes) else data
    if codec == "none":
        if len(raw) != expected_len:
            raise ValueError("uncompressed block length mismatch")
        return raw
    if codec == "zstd":
        if _ZSTD is None:
            raise RuntimeError("libzstd.so.1 is not available")
        out = ctypes.create_string_buffer(expected_len)
        written = int(_ZSTD.ZSTD_decompress(out, expected_len, ctypes.c_char_p(raw), len(raw)))
        if _ZSTD.ZSTD_isError(written):
            msg = _ZSTD.ZSTD_getErrorName(written).decode("utf-8", errors="replace")
            raise RuntimeError(f"Zstd decompress failed: {msg}")
        if written != expected_len:
            raise RuntimeError(f"Zstd decompressed {written} != expected {expected_len}")
        return out.raw
    if codec == "lz4":
        if _LZ4 is None:
            raise RuntimeError("liblz4.so.1 is not available")
        out = ctypes.create_string_buffer(expected_len)
        written = int(_LZ4.LZ4_decompress_safe(ctypes.c_char_p(raw), out, len(raw), expected_len))
        if written != expected_len:
            raise RuntimeError(f"LZ4 decompress failed or size mismatch ({written} != {expected_len})")
        return out.raw
    raise ValueError(f"unsupported compression codec: {codec!r}")


def compress_seekable_chunks(
    codec: str,
    data: bytes | memoryview,
    *,
    chunk_bytes: int = 262144,
    level: int = 3,
    with_chunk_xxh3: bool = True,
) -> tuple[bytes, dict]:
    """Compress `data` into independent seekable chunks and return (payload_bytes, compression_meta)."""
    mv = memoryview(data).cast("B")
    total = len(mv)
    if total == 0:
        raise ValueError("cannot compress empty object")
    chunks: list[bytes] = []
    chunk_sizes: list[int] = []
    chunk_hashes: list[str] = []
    for off in range(0, total, chunk_bytes):
        piece = mv[off : min(total, off + chunk_bytes)]
        raw_piece = piece.tobytes()
        comp = compress_block(codec, raw_piece, level=level)
        chunks.append(comp)
        chunk_sizes.append(len(comp))
        if with_chunk_xxh3:
            chunk_hashes.append(xxh3_64bits_hex(raw_piece))
    blob = b"".join(chunks)
    meta: dict = {
        "codec": codec,
        "stored_bytes": len(blob),
        "chunk_bytes": chunk_bytes,
        "chunk_stored_bytes": chunk_sizes,
    }
    if with_chunk_xxh3:
        meta["chunk_xxh3"] = chunk_hashes
    return blob, meta
