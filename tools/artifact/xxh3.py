"""Fast XXH3-64 hashing via system libxxhash.so.0 (with pure-Python fallback)."""

from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path
from typing import Iterable


def _load_libxxhash():
    for name in ("libxxhash.so.0", "libxxhash.so", ctypes.util.find_library("xxhash")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.XXH3_64bits.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.XXH3_64bits.restype = ctypes.c_uint64
            lib.XXH3_createState.argtypes = []
            lib.XXH3_createState.restype = ctypes.c_void_p
            lib.XXH3_freeState.argtypes = [ctypes.c_void_p]
            lib.XXH3_freeState.restype = ctypes.c_int
            lib.XXH3_64bits_reset.argtypes = [ctypes.c_void_p]
            lib.XXH3_64bits_reset.restype = ctypes.c_int
            lib.XXH3_64bits_update.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.XXH3_64bits_update.restype = ctypes.c_int
            lib.XXH3_64bits_digest.argtypes = [ctypes.c_void_p]
            lib.XXH3_64bits_digest.restype = ctypes.c_uint64
            return lib
        except OSError:
            continue
    return None


_LIB = _load_libxxhash()


def _as_buf(data: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, int]:
    if isinstance(data, bytes):
        return ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p), len(data)
    mv = memoryview(data).cast("B")
    if not mv.c_contiguous:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), len(b)
    arr = (ctypes.c_ubyte * len(mv)).from_buffer(mv) if not mv.readonly else None
    if arr is not None:
        return ctypes.cast(arr, ctypes.c_void_p), len(mv)
    b = mv.tobytes()
    return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), len(b)


def xxh3_64bits(data: bytes | bytearray | memoryview) -> int:
    if _LIB is None:
        raise RuntimeError("libxxhash.so.0 is required for XXH3-64 hashing")
    if isinstance(data, memoryview) and not data.readonly and data.c_contiguous:
        raw = (ctypes.c_char * data.nbytes).from_buffer(data)
        return int(_LIB.XXH3_64bits(ctypes.addressof(raw), data.nbytes))
    b = bytes(data) if not isinstance(data, bytes) else data
    return int(_LIB.XXH3_64bits(ctypes.c_char_p(b), len(b)))


def xxh3_64bits_hex(data: bytes | bytearray | memoryview) -> str:
    return f"{xxh3_64bits(data):016x}"


class Xxh3Stream:
    """Streaming XXH3-64 hasher backed by libxxhash."""

    def __init__(self) -> None:
        if _LIB is None:
            raise RuntimeError("libxxhash.so.0 is required for Xxh3Stream")
        self._state = _LIB.XXH3_createState()
        if not self._state:
            raise MemoryError("XXH3_createState failed")
        _LIB.XXH3_64bits_reset(self._state)

    def update(self, data: bytes | bytearray | memoryview) -> None:
        if not self._state:
            raise RuntimeError("Xxh3Stream is closed")
        if not data:
            return
        if isinstance(data, bytes):
            _LIB.XXH3_64bits_update(self._state, ctypes.c_char_p(data), len(data))
            return
        mv = memoryview(data).cast("B")
        if not mv.readonly and mv.c_contiguous:
            arr = (ctypes.c_char * len(mv)).from_buffer(mv)
            _LIB.XXH3_64bits_update(self._state, ctypes.addressof(arr), len(mv))
            return
        b = mv.tobytes()
        _LIB.XXH3_64bits_update(self._state, ctypes.c_char_p(b), len(b))

    def digest_int(self) -> int:
        if not self._state:
            raise RuntimeError("Xxh3Stream is closed")
        return int(_LIB.XXH3_64bits_digest(self._state))

    def hexdigest(self) -> str:
        return f"{self.digest_int():016x}"

    def close(self) -> None:
        if getattr(self, "_state", None):
            _LIB.XXH3_freeState(self._state)
            self._state = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Xxh3Stream:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def hash_file_xxh3_hex(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    with Xxh3Stream() as h, open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
        return h.hexdigest()
