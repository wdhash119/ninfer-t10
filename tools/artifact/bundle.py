"""Content-addressed .ninfer-bundle manifest builder, deduplicator, and verifier."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Mapping

from .xxh3 import Xxh3Stream


def hash_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> tuple[str, str, int]:
    """Return (sha256_hex, xxh3_hex, size_bytes) in a single streaming pass."""
    sha = hashlib.sha256()
    size = 0
    with Xxh3Stream() as xh, open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            sha.update(buf)
            xh.update(buf)
            size += len(buf)
        xh_hex = xh.hexdigest()
    return sha.hexdigest(), xh_hex, size


def create_bundle(
    manifest_path: str | Path,
    components: Mapping[str, str | Path],
    *,
    name: str,
    blobs_dir: str | Path | None = None,
    move_blobs: bool = False,
    metadata: dict | None = None,
) -> dict:
    """Place component artifacts into a content-addressed blob store (`blobs/sha256/<sha256>.ninfer`)
    with automatic deduplication, and write `<manifest_path>` (`ninfer-bundle-v1`)."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    store = Path(blobs_dir) if blobs_dir is not None else (manifest_path.parent / "blobs" / "sha256")
    store.mkdir(parents=True, exist_ok=True)

    comp_entries: dict[str, dict] = {}
    for role, src in components.items():
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"bundle component {role!r} not found: {src_path}")
        sha256_hex, xxh3_hex, size = hash_file(src_path)
        blob_path = store / f"{sha256_hex}.ninfer"
        if blob_path.exists():
            if blob_path.stat().st_size != size:
                raise RuntimeError(f"content-addressed blob size mismatch at {blob_path}")
            if move_blobs and src_path.resolve() != blob_path.resolve():
                src_path.unlink()
        else:
            if move_blobs:
                try:
                    os.replace(src_path, blob_path)
                except OSError:
                    shutil.copy2(src_path, blob_path)
                    src_path.unlink()
            else:
                try:
                    os.link(src_path, blob_path)
                except OSError:
                    shutil.copy2(src_path, blob_path)
        rel = os.path.relpath(blob_path, manifest_path.parent).replace("\\", "/")
        comp_entries[role] = {
            "path": rel,
            "sha256": sha256_hex,
            "xxh3": xxh3_hex,
            "bytes": size,
        }

    manifest: dict = {
        "format": "ninfer-bundle-v1",
        "name": name,
        "created_by": "ninfer-v4",
        "components": comp_entries,
    }
    if metadata:
        manifest["metadata"] = metadata
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest


def load_bundle(manifest_path: str | Path, *, verify: bool = False) -> dict:
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("format") != "ninfer-bundle-v1":
        raise ValueError(f"{manifest_path}: unsupported bundle format {data.get('format')!r}")
    base_dir = manifest_path.parent
    for role, entry in data["components"].items():
        p = Path(entry["path"])
        full = p if p.is_absolute() else (base_dir / p)
        if not full.is_file():
            raise FileNotFoundError(f"missing bundle component {role!r}: {full}")
        actual_size = full.stat().st_size
        if "bytes" in entry and entry["bytes"] != actual_size:
            raise ValueError(f"{role}: size {actual_size} != manifest {entry['bytes']}")
        if verify:
            sha256_hex, xxh3_hex, _ = hash_file(full)
            if "sha256" in entry and sha256_hex != entry["sha256"]:
                raise ValueError(f"{role}: SHA-256 mismatch")
            if "xxh3" in entry and xxh3_hex != entry["xxh3"]:
                raise ValueError(f"{role}: XXH3 mismatch")
    return data
