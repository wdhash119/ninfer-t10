"""Demand-driven reads of a NInfer v3/v4 entry and its recorded continuation files."""

from __future__ import annotations

from bisect import bisect_right
import os
from pathlib import Path
from typing import Iterator

from .compression import decompress_block
from .file_io import IO_CHUNK_BYTES, discard_cached_pages, open_read, pread
from .framing import (
    HEADER,
    HEADER_V4,
    MAGIC,
    MAGIC_V4,
    PART_MAGIC,
    PART_MAGIC_V4,
    PAYLOAD_ALIGNMENT,
    V4_FLAG_DIRECTORY_ZSTD,
    V4_KNOWN_FLAGS,
)
from .layouts import align_up
from .schema import (
    ArtifactError,
    ArtifactObject,
    Directory,
    decode_directory,
    integer,
    validate_encoding,
)
from .xxh3 import Xxh3Stream, xxh3_64bits, xxh3_64bits_hex

READ_CHUNK_BYTES = IO_CHUNK_BYTES


class Artifact:
    """Own file handles; supports both v3 and v4 containers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fds: dict[int, int] = {}
        self._validated: set[str] = set()
        self.format_version: int = 3
        self.payload_alignment: int = PAYLOAD_ALIGNMENT
        self.directory_stored_bytes: int = 0
        self.directory_uncompressed_bytes: int = 0
        try:
            fd = open_read(self.path)
            self._fds[0] = fd
            entry_bytes = os.fstat(fd).st_size
            raw = pread(fd, HEADER.size, 0)
            if len(raw) != HEADER.size:
                raise ArtifactError("truncated entry header")
            magic = raw[:8]
            if magic == MAGIC:
                self.format_version = 3
                _, json_bytes, self.artifact_id = HEADER.unpack(raw)
                integer(json_bytes, "json_bytes", positive=True)
                if json_bytes > entry_bytes - HEADER.size:
                    raise ArtifactError("directory JSON exceeds entry file")
                raw_json = pread(fd, json_bytes, HEADER.size)
                if len(raw_json) != json_bytes:
                    raise ArtifactError("truncated directory JSON")
                self.directory_stored_bytes = json_bytes
                self.directory_uncompressed_bytes = json_bytes
                self.payload_alignment = PAYLOAD_ALIGNMENT
                self.payload_offset = integer(
                    align_up(HEADER.size + json_bytes, PAYLOAD_ALIGNMENT),
                    "entry payload offset",
                )
            elif magic == MAGIC_V4:
                self.format_version = 4
                raw4 = pread(fd, HEADER_V4.size, 0)
                if len(raw4) != HEADER_V4.size:
                    raise ArtifactError("truncated v4 entry header")
                (
                    _,
                    flags,
                    header_bytes,
                    self.artifact_id,
                    dir_stored,
                    dir_uncomp,
                    payload_offset,
                    payload_align,
                    dir_xxh3,
                    reserved,
                ) = HEADER_V4.unpack(raw4)
                if header_bytes != HEADER_V4.size or (flags & ~V4_KNOWN_FLAGS) or reserved != 0:
                    raise ArtifactError("malformed v4 header")
                if payload_align < PAYLOAD_ALIGNMENT or (payload_align & (payload_align - 1)):
                    raise ArtifactError("invalid v4 payload_alignment")
                integer(dir_stored, "dir_stored", positive=True)
                integer(dir_uncomp, "dir_uncomp", positive=True)
                if dir_stored > entry_bytes - HEADER_V4.size:
                    raise ArtifactError("v4 directory exceeds entry file")
                raw_dir = pread(fd, dir_stored, HEADER_V4.size)
                if len(raw_dir) != dir_stored:
                    raise ArtifactError("truncated v4 directory")
                if flags & V4_FLAG_DIRECTORY_ZSTD:
                    raw_json = decompress_block("zstd", raw_dir, dir_uncomp)
                else:
                    if dir_stored != dir_uncomp:
                        raise ArtifactError("uncompressed v4 directory length mismatch")
                    raw_json = raw_dir
                if dir_xxh3 != 0:
                    actual = xxh3_64bits(raw_json)
                    if actual != dir_xxh3:
                        raise ArtifactError(
                            f"v4 directory XXH3 mismatch: {actual:016x} != {dir_xxh3:016x}"
                        )
                self.directory_stored_bytes = dir_stored
                self.directory_uncompressed_bytes = dir_uncomp
                self.payload_alignment = payload_align
                min_payload = align_up(HEADER_V4.size + dir_stored, payload_align)
                if payload_offset < min_payload or payload_offset % payload_align != 0:
                    raise ArtifactError("invalid v4 payload_offset")
                self.payload_offset = payload_offset
            else:
                raise ArtifactError("expected NInfer v3/v4 entry magic")

            self.directory: Directory = decode_directory(
                raw_json, entry_name=self.path.name
            )
            expected = integer(
                self.payload_offset + self.directory.files[0].payload_bytes,
                "entry file bytes",
            )
            if entry_bytes != expected:
                raise ArtifactError(
                    f"entry length {entry_bytes} does not match {expected}"
                )
            self._prefixes = [0]
            for file in self.directory.files:
                self._prefixes.append(self._prefixes[-1] + file.payload_bytes)
            self.by_id = {obj.id: obj for obj in self.directory.objects}
        except BaseException:
            self.close()
            raise

    @classmethod
    def open(cls, path: str | Path) -> Artifact:
        return cls(path)

    @property
    def objects(self) -> tuple[ArtifactObject, ...]:
        return self.directory.objects

    @property
    def payload_bytes(self) -> int:
        return self.directory.payload_bytes

    @property
    def file_bytes(self) -> int:
        return (
            self.payload_bytes
            + self.payload_offset
            + (len(self.directory.files) - 1) * self.payload_alignment
        )

    def _file(self, index: int) -> int:
        if 0 not in self._fds:
            raise ArtifactError("artifact is closed")
        if index in self._fds:
            return self._fds[index]
        file = self.directory.files[index]
        path = self.path.parent / file.path
        fd = open_read(path)
        try:
            if self.format_version == 3:
                raw = pread(fd, HEADER.size, 0)
                if len(raw) != HEADER.size:
                    raise ArtifactError(f"{path}: truncated continuation header")
                magic, actual_index, artifact_id = HEADER.unpack(raw)
                if magic != PART_MAGIC or actual_index != index or artifact_id != self.artifact_id:
                    raise ArtifactError(f"{path}: continuation header does not belong to this entry")
                expected = integer(PAYLOAD_ALIGNMENT + file.payload_bytes, "continuation file bytes")
            else:
                raw = pread(fd, HEADER_V4.size, 0)
                if len(raw) != HEADER_V4.size:
                    raise ArtifactError(f"{path}: truncated v4 continuation header")
                (
                    magic, _, header_bytes, artifact_id, actual_index, _, payload_offset, _, _, _
                ) = HEADER_V4.unpack(raw)
                if (
                    magic != PART_MAGIC_V4
                    or header_bytes != HEADER_V4.size
                    or actual_index != index
                    or artifact_id != self.artifact_id
                    or payload_offset != self.payload_alignment
                ):
                    raise ArtifactError(f"{path}: v4 continuation header mismatch")
                expected = integer(self.payload_alignment + file.payload_bytes, "v4 part bytes")
            if os.fstat(fd).st_size != expected:
                raise ArtifactError(f"{path}: continuation length does not match {expected}")
        except BaseException:
            os.close(fd)
            raise
        self._fds[index] = fd
        return fd

    def iter_range(
        self, offset: int, length: int, *, chunk_bytes: int = READ_CHUNK_BYTES
    ) -> Iterator[bytes]:
        integer(offset, "range offset")
        integer(length, "range length")
        integer(chunk_bytes, "read chunk bytes", positive=True)
        end = integer(offset + length, "range end")
        if end > self.payload_bytes:
            raise ArtifactError(f"range [{offset},{end}) exceeds payload {self.payload_bytes}")
        if 0 not in self._fds:
            raise ArtifactError("artifact is closed")
        while offset < end:
            index = bisect_right(self._prefixes, offset) - 1
            count = min(end - offset, self._prefixes[index + 1] - offset, chunk_bytes)
            file_offset = self.payload_offset if index == 0 else self.payload_alignment
            file_offset += offset - self._prefixes[index]
            fd = self._file(index)
            data = pread(fd, count, file_offset)
            if len(data) != count:
                raise ArtifactError(f"short read at logical offset {offset}: {len(data)} of {count}")
            discard_cached_pages(fd, file_offset, count)
            yield data
            offset += count

    def read_range(self, offset: int, length: int) -> bytes:
        return b"".join(self.iter_range(offset, length))

    def object(self, object_id: str) -> ArtifactObject:
        try:
            obj = self.by_id[object_id]
        except KeyError as error:
            raise ArtifactError(f"missing object {object_id!r}") from error
        if object_id not in self._validated:
            validate_encoding(obj, allow_prepacked=(self.format_version >= 4))
            self._validated.add(object_id)
        return obj

    def iter_object(
        self, object_id: str, *, chunk_bytes: int = READ_CHUNK_BYTES
    ) -> Iterator[bytes]:
        obj = self.object(object_id)
        if obj.compression is None:
            yield from self.iter_range(obj.offset, obj.bytes, chunk_bytes=chunk_bytes)
            return
        comp = obj.compression
        codec = comp["codec"]
        csize = comp["chunk_bytes"]
        hashes = comp.get("chunk_xxh3")
        stored_off = obj.offset
        remaining = obj.bytes
        for idx, clen in enumerate(comp["chunk_stored_bytes"]):
            raw = self.read_range(stored_off, clen)
            expected = min(csize, remaining)
            plain = decompress_block(codec, raw, expected)
            if hashes is not None and xxh3_64bits_hex(plain) != hashes[idx]:
                raise ArtifactError(f"{obj.id}: chunk {idx} XXH3 mismatch")
            yield plain
            stored_off += clen
            remaining -= expected

    def read_object(self, object_id: str) -> bytes:
        return b"".join(self.iter_object(object_id))

    def verify_object(self, object_id: str) -> bool:
        obj = self.object(object_id)
        if obj.xxh3 is None and (obj.compression is None or "chunk_xxh3" not in obj.compression):
            return False
        with Xxh3Stream() as h:
            for chunk in self.iter_object(object_id):
                h.update(chunk)
            if obj.xxh3 is not None:
                actual = h.hexdigest()
                if actual != obj.xxh3:
                    raise ArtifactError(f"{obj.id}: XXH3 mismatch ({actual} != {obj.xxh3})")
        return True

    def verify_all(self) -> int:
        count = 0
        for obj in self.objects:
            if self.verify_object(obj.id):
                count += 1
        return count

    def close(self) -> None:
        for fd in self._fds.values():
            discard_cached_pages(fd)
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> Artifact:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
