"""Single-pass streaming NInfer v4 writer with Zstd directory, bank compaction, 2 MiB hugepage
alignment, XXH3-64 checksums, seekable Zstd/LZ4 compression, derived views, and IO hints."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Iterable, Sequence
from uuid import uuid4

from .compression import compress_block, compress_seekable_chunks
from .file_io import IO_CHUNK_BYTES, Writeback, pwrite
from .framing import (
    HEADER_V4,
    HUGEPAGE_ALIGNMENT,
    MAGIC_V4,
    PAYLOAD_ALIGNMENT,
    V4_FLAG_DIRECTORY_ZSTD,
    V4_FLAG_HAS_CHECKSUMS,
    V4_FLAG_PAYLOAD_ALIGN_2M,
)
from .layouts import align_up
from .schema import (
    ArtifactError,
    RAW_BYTES_V1,
    compact_bindings_and_uses,
    encode_directory,
    parse_directory,
)
from .xxh3 import Xxh3Stream, xxh3_64bits


class ArtifactV4Writer:
    """Streams payload objects directly into a single v4 .ninfer file, reserving the first
    2 MiB (or `payload_alignment`) for the 80-byte v4 header + Zstd-compressed directory JSON.
    Writes header + directory at finish() once all XXH3 checksums and compressed sizes are known."""

    def __init__(
        self,
        path: str | Path,
        *,
        payload_alignment: int = HUGEPAGE_ALIGNMENT,
        hugepage_threshold: int = HUGEPAGE_ALIGNMENT,
        compress_directory: bool = True,
        zstd_dir_level: int = 9,
        compact_banks: bool = True,
    ) -> None:
        self.path = Path(path)
        self.payload_alignment = payload_alignment
        self.hugepage_threshold = hugepage_threshold
        self.compress_directory = compress_directory
        self.zstd_dir_level = zstd_dir_level
        self.compact_banks = compact_banks
        self.artifact_id = uuid4().bytes

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".v4tmp", dir=self.path.parent
        )
        self._fd: int | None = fd
        self._tmp = Path(tmp)
        self._writeback = Writeback()
        self._payload_offset = payload_alignment
        self._cursor = 0  # logical payload cursor
        self._objects: list[dict] = []
        self._object_ids: set[str] = set()
        self._finished = False

    def _pwrite_all(self, file_offset: int, data: bytes | bytearray | memoryview) -> None:
        assert self._fd is not None
        mv = memoryview(data).cast("B")
        while mv:
            n = pwrite(self._fd, mv[:IO_CHUNK_BYTES], file_offset)
            if n <= 0:
                raise OSError(f"short write at offset {file_offset}")
            mv = mv[n:]
            file_offset += n
            self._writeback.written(self._fd, n)

    def align_payload(self, alignment: int) -> int:
        self._cursor = align_up(self._cursor, alignment)
        return self._cursor

    def _choose_alignment(self, logical_bytes: int, align: int | None) -> int:
        if align is not None:
            return align
        if logical_bytes >= self.hugepage_threshold:
            return self.payload_alignment
        return PAYLOAD_ALIGNMENT

    def write_tensor(
        self,
        object_id: str,
        shape: Sequence[int],
        fmt: str,
        layout: str,
        data: bytes | bytearray | memoryview | Iterable[bytes],
        *,
        logical_bytes: int | None = None,
        divisors: int = 1,
        compression: str | None = None,
        chunk_bytes: int = 262144,
        compression_level: int = 3,
        io_hint: dict | None = None,
        align: int | None = None,
        compute_xxh3: bool = True,
    ) -> dict:
        if object_id in self._object_ids:
            raise ArtifactError(f"duplicate object id {object_id!r}")
        if isinstance(data, (bytes, bytearray, memoryview)):
            mv = memoryview(data).cast("B")
            total = len(mv)
            if logical_bytes is not None and logical_bytes != total:
                raise ArtifactError(f"{object_id}: logical_bytes mismatch ({total} != {logical_bytes})")
            return self._write_object_bytes(
                {
                    "id": object_id,
                    "kind": "tensor",
                    "shape": list(shape),
                    "format": fmt,
                    "layout": layout,
                    **({"divisors": divisors} if divisors != 1 else {}),
                },
                mv,
                compression=compression,
                chunk_bytes=chunk_bytes,
                compression_level=compression_level,
                io_hint=io_hint,
                align=align,
                compute_xxh3=compute_xxh3,
            )
        if compression is not None:
            raise ArtifactError(f"{object_id}: streaming compressed write requires contiguous bytes")
        if logical_bytes is None:
            raise ArtifactError(f"{object_id}: streaming write requires logical_bytes")
        return self._write_object_stream(
            {
                "id": object_id,
                "kind": "tensor",
                "shape": list(shape),
                "format": fmt,
                "layout": layout,
                **({"divisors": divisors} if divisors != 1 else {}),
            },
            data,
            logical_bytes=logical_bytes,
            io_hint=io_hint,
            align=align,
            compute_xxh3=compute_xxh3,
        )

    def write_resource(
        self,
        object_id: str,
        data: bytes | bytearray | memoryview | Iterable[bytes],
        *,
        logical_bytes: int | None = None,
        encoding: str = RAW_BYTES_V1,
        compression: str | None = None,
        chunk_bytes: int = 262144,
        compression_level: int = 3,
        io_hint: dict | None = None,
        align: int | None = None,
        compute_xxh3: bool = True,
    ) -> dict:
        if object_id in self._object_ids:
            raise ArtifactError(f"duplicate object id {object_id!r}")
        if isinstance(data, (bytes, bytearray, memoryview)):
            mv = memoryview(data).cast("B")
            total = len(mv)
            if logical_bytes is not None and logical_bytes != total:
                raise ArtifactError(f"{object_id}: logical_bytes mismatch")
            return self._write_object_bytes(
                {"id": object_id, "kind": "resource", "encoding": encoding},
                mv,
                compression=compression,
                chunk_bytes=chunk_bytes,
                compression_level=compression_level,
                io_hint=io_hint,
                align=align,
                compute_xxh3=compute_xxh3,
            )
        if compression is not None:
            raise ArtifactError(f"{object_id}: streaming compressed write requires contiguous bytes")
        if logical_bytes is None:
            raise ArtifactError(f"{object_id}: streaming write requires logical_bytes")
        return self._write_object_stream(
            {"id": object_id, "kind": "resource", "encoding": encoding},
            data,
            logical_bytes=logical_bytes,
            io_hint=io_hint,
            align=align,
            compute_xxh3=compute_xxh3,
        )

    def _write_object_bytes(
        self,
        record: dict,
        mv: memoryview,
        *,
        compression: str | None,
        chunk_bytes: int,
        compression_level: int,
        io_hint: dict | None,
        align: int | None,
        compute_xxh3: bool,
    ) -> dict:
        logical_bytes = len(mv)
        if logical_bytes <= 0:
            raise ArtifactError(f"{record['id']}: empty object")
        xxh3_hex = None
        if compute_xxh3:
            with Xxh3Stream() as h:
                h.update(mv)
                xxh3_hex = h.hexdigest()

        comp_meta = None
        payload_to_write: bytes | memoryview = mv
        if compression is not None:
            blob, meta = compress_seekable_chunks(
                compression, mv, chunk_bytes=chunk_bytes, level=compression_level
            )
            # Only keep compression if it actually saves space (> 2% savings).
            if len(blob) < logical_bytes * 98 // 100:
                payload_to_write = blob
                comp_meta = meta

        stored_bytes = len(payload_to_write)
        obj_align = self._choose_alignment(stored_bytes, align)
        offset = align_up(self._cursor, obj_align)
        self._pwrite_all(self._payload_offset + offset, payload_to_write)
        self._cursor = offset + stored_bytes

        record["offset"] = offset
        record["bytes"] = logical_bytes
        if xxh3_hex is not None:
            record["xxh3"] = xxh3_hex
        if comp_meta is not None:
            record["compression"] = comp_meta
        if io_hint is not None:
            record["io_hint"] = io_hint
        self._objects.append(record)
        self._object_ids.add(record["id"])
        return record

    def _write_object_stream(
        self,
        record: dict,
        chunks: Iterable[bytes],
        *,
        logical_bytes: int,
        io_hint: dict | None,
        align: int | None,
        compute_xxh3: bool,
    ) -> dict:
        if logical_bytes <= 0:
            raise ArtifactError(f"{record['id']}: empty object")
        obj_align = self._choose_alignment(logical_bytes, align)
        offset = align_up(self._cursor, obj_align)
        written = 0
        hasher = Xxh3Stream() if compute_xxh3 else None
        try:
            for chunk in chunks:
                if not chunk:
                    continue
                mv = memoryview(chunk).cast("B")
                self._pwrite_all(self._payload_offset + offset + written, mv)
                if hasher is not None:
                    hasher.update(mv)
                written += len(mv)
            if written != logical_bytes:
                raise ArtifactError(
                    f"{record['id']}: streamed {written} bytes != declared {logical_bytes}"
                )
            xxh3_hex = hasher.hexdigest() if hasher is not None else None
        finally:
            if hasher is not None:
                hasher.close()

        self._cursor = offset + logical_bytes
        record["offset"] = offset
        record["bytes"] = logical_bytes
        if xxh3_hex is not None:
            record["xxh3"] = xxh3_hex
        if io_hint is not None:
            record["io_hint"] = io_hint
        self._objects.append(record)
        self._object_ids.add(record["id"])
        return record

    def finish(
        self,
        *,
        components: dict,
        bindings: dict,
        uses: Sequence[dict] = (),
        derived_views: Sequence[dict] = (),
        metadata: dict | None = None,
        provenance: dict | None = None,
    ) -> dict:
        if self._finished:
            raise ArtifactError("writer already finished")
        if self._fd is None:
            raise ArtifactError("writer is closed")
        if not self._objects:
            raise ArtifactError("cannot finish v4 artifact with no objects")
        try:
            payload_bytes = align_up(self._cursor, PAYLOAD_ALIGNMENT)
            if self.compact_banks:
                rem_bindings, b_banks, rem_uses, u_banks = compact_bindings_and_uses(bindings, uses)
            else:
                rem_bindings, b_banks, rem_uses, u_banks = dict(bindings), [], list(uses), []

            root: dict = {
                "components": components,
                "objects": self._objects,
                "bindings": rem_bindings,
                "uses": rem_uses,
                "files": [{"path": None, "payload_bytes": payload_bytes}],
                "metadata": {} if metadata is None else dict(metadata),
                "provenance": {} if provenance is None else dict(provenance),
            }
            if b_banks:
                root["binding_banks"] = b_banks
            if u_banks:
                root["use_banks"] = u_banks
            if derived_views:
                root["derived_views"] = list(derived_views)

            # Validate full directory contract before publishing.
            parse_directory(root, entry_name=self.path.name)

            raw_json = encode_directory(root)
            dir_xxh3 = xxh3_64bits(raw_json)
            flags = V4_FLAG_HAS_CHECKSUMS
            if self.payload_alignment >= HUGEPAGE_ALIGNMENT:
                flags |= V4_FLAG_PAYLOAD_ALIGN_2M
            if self.compress_directory:
                stored_dir = compress_block("zstd", raw_json, level=self.zstd_dir_level)
                flags |= V4_FLAG_DIRECTORY_ZSTD
            else:
                stored_dir = raw_json

            if HEADER_V4.size + len(stored_dir) > self._payload_offset:
                raise ArtifactError(
                    f"compressed v4 directory ({len(stored_dir)} B) exceeds reserved header "
                    f"region ({self._payload_offset - HEADER_V4.size} B)"
                )

            header = HEADER_V4.pack(
                MAGIC_V4,
                flags,
                HEADER_V4.size,
                self.artifact_id,
                len(stored_dir),
                len(raw_json),
                self._payload_offset,
                self.payload_alignment,
                dir_xxh3,
                0,
            )
            self._pwrite_all(0, header)
            self._pwrite_all(HEADER_V4.size, stored_dir)

            total_file_bytes = self._payload_offset + payload_bytes
            cur_size = os.fstat(self._fd).st_size
            if cur_size < total_file_bytes:
                os.ftruncate(self._fd, total_file_bytes)
            self._writeback.flush()
            os.close(self._fd)
            self._fd = None
            os.replace(self._tmp, self.path)
            self._finished = True
            return {
                "path": str(self.path),
                "file_bytes": total_file_bytes,
                "payload_bytes": payload_bytes,
                "directory_uncompressed_bytes": len(raw_json),
                "directory_stored_bytes": len(stored_dir),
                "binding_banks": len(b_banks),
                "use_banks": len(u_banks),
                "objects": len(self._objects),
                "derived_views": len(derived_views),
            }
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        if not self._finished:
            self._tmp.unlink(missing_ok=True)

    def __enter__(self) -> ArtifactV4Writer:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is not None:
            self.abort()
