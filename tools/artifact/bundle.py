"""Readable-named .ninfer-bundle manifest builder, content deduplicator, and verifier."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path

from .xxh3 import Xxh3Stream

# A component keeps its source file's suffix, so a readable name also says what the file is:
# `...-text-UD-Q4_K_XL.ninfer` for a converted artifact, `...-vision-FP16.gguf` for a stored GGUF.
_DEFAULT_COMPONENT_SUFFIX = ".ninfer"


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


def _name_part(value: str, label: str) -> str:
    """Reject a bundle name, component role or precision label that cannot be one file-name part."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{label} must be nonempty")
    if value in (".", ".."):
        raise ValueError(f"{label} must not be {value!r}")
    if "/" in value or "\\" in value or Path(value).is_absolute():
        raise ValueError(f"{label} must not contain a path separator or form an absolute path: {value!r}")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ValueError(f"{label} must not contain control characters: {value!r}")
    return value


def _component_file_name(name: str, role: str, label: str | None, src: Path) -> str:
    """`<name>-<role>[-<label>]<source suffix>`: the readable name of one component file."""
    stem = "-".join([name, role] if label is None else [name, role, label])
    suffix = src.suffix
    return stem + (suffix if len(suffix) > 1 and suffix[1].isalnum() else _DEFAULT_COMPONENT_SUFFIX)


def _materialize(src: Path, target: Path, *, move: bool) -> None:
    """Put `src`'s bytes at `target`: move when asked, otherwise hard link, otherwise copy."""
    if move:
        try:
            os.replace(src, target)
            return
        except OSError:
            pass  # A move across file systems degrades to link-or-copy; the caller drops the source.
    try:
        os.link(src, target)
    except OSError:
        shutil.copy2(src, target)


def create_bundle(
    manifest_path: str | Path,
    components: Mapping[str, str | Path],
    *,
    name: str,
    architecture: str | None = None,
    sidecar: str | Path | None = None,
    slim: bool = False,
    labels: Mapping[str, str] | None = None,
    blobs_dir: str | Path | None = None,
    move_blobs: bool = False,
    metadata: dict | None = None,
) -> dict:
    """Place component artifacts into readable-named bundle files and write `<manifest_path>`.

    Each component is stored next to the manifest, or in `blobs_dir` when one is given, as
    `<name>-<role>[-<label>]<source suffix>`. With `name="Qwen4-35B-A3B-unc"`, role `text`, label
    `UD-Q4_K_XL` and a `.ninfer` source that is `Qwen4-35B-A3B-unc-text-UD-Q4_K_XL.ninfer`; role
    `vision` with label `FP16` and a `.gguf` source is `Qwen4-35B-A3B-unc-vision-FP16.gguf`. A role
    without a label omits that part. Every component's SHA-256, XXH3-64 and byte count go into the
    `ninfer-bundle-v1` manifest, which stays the only thing a loader reads: manifests that name
    `blobs/sha256/<sha256>.ninfer` files keep loading, and such files need no migration.

    Roles are names, not storage: two roles whose sources hold the same bytes get their own
    readable file names and share the bytes through a hard link (a copy when hard links are
    unavailable or cross a file system), with equal `sha256` in the manifest. With `move_blobs`,
    a source is removed only after its bytes are in place, and never when that path is itself a
    bundle target.

    A target path that already holds other bytes raises `FileExistsError` rather than being
    replaced, so renaming or relabelling a component never silently overwrites a file. The manifest
    itself is replaced atomically.
    """
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    store = manifest_path.parent if blobs_dir is None else Path(blobs_dir)
    store.mkdir(parents=True, exist_ok=True)

    bundle_name = _name_part(name, "bundle name")
    component_labels = dict(labels or {})
    unknown = [key for key in component_labels if key not in components]
    if unknown:
        raise ValueError(f"labels name no component role: {', '.join(map(str, unknown))}")

    # Hash every source before moving any of it, so one missing or unreadable component leaves the
    # inputs untouched. Roles may share a source file; its digest is computed once.
    digests: dict[Path, tuple[str, str, int]] = {}
    plan: list[tuple[str, Path, Path, tuple[str, str, int]]] = []
    targets: dict[Path, str] = {}
    for key, src in components.items():
        role = _name_part(key, "bundle role")
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"bundle component {role!r} not found: {src_path}")
        source_key = src_path.resolve()
        digest = digests.get(source_key)
        if digest is None:
            digest = hash_file(src_path)
            digests[source_key] = digest
        label = component_labels.get(role)
        if label is not None:
            label = _name_part(label, f"label of role {role!r}")
        target = store / _component_file_name(bundle_name, role, label, src_path)
        if target in targets:
            raise ValueError(
                f"bundle roles {targets[target]!r} and {role!r} both name {target.name!r}; "
                "give one of them a distinguishing label"
            )
        targets[target] = role
        plan.append((role, src_path, target, digest))
    target_paths = {target.resolve() for target in targets}

    comp_entries: dict[str, dict] = {}
    materialized: dict[str, Path] = {}
    for role, src_path, target, (sha256_hex, xxh3_hex, size) in plan:
        if target.exists():
            if not target.is_file():
                raise FileExistsError(f"bundle target {target} exists and is not a regular file")
            if hash_file(target)[0] != sha256_hex:
                raise FileExistsError(
                    f"bundle target {target} holds different bytes than component {role!r}; "
                    "refusing to replace it"
                )
            materialized.setdefault(sha256_hex, target)
        elif sha256_hex in materialized:
            _materialize(materialized[sha256_hex], target, move=False)
        else:
            _materialize(src_path, target, move=move_blobs)
            materialized[sha256_hex] = target
        # The bytes are stored, so a moved source may go: a role that shares this source, or this
        # content, is served from the target from here on. A source that is itself a target stays.
        if move_blobs and src_path.exists() and src_path.resolve() not in target_paths:
            src_path.unlink()
        rel_path = os.path.relpath(target, manifest_path.parent).replace("\\", "/")
        if slim:
            comp_entries[role] = rel_path
        else:
            comp_entries[role] = {
                "path": rel_path,
                "sha256": sha256_hex,
                "xxh3": xxh3_hex,
                "bytes": size,
            }

    if sidecar is not None:
        sidecar_path = Path(sidecar)
        comp_entries["sidecar"] = os.path.relpath(
            sidecar_path, manifest_path.parent
        ).replace("\\", "/")

    manifest: dict = {
        "format": "ninfer-bundle-v1",
        "name": bundle_name,
    }
    if architecture:
        manifest["architecture"] = architecture
    if not slim:
        manifest["created_by"] = "ninfer-v4"
    manifest["components"] = comp_entries
    if metadata:
        manifest["metadata"] = metadata
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest


_SPLIT_GGUF = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def _gguf_shards(path: Path) -> list[Path]:
    """The one file, or the complete ordered split release named by its first shard."""
    match = _SPLIT_GGUF.match(path.name)
    if match is None:
        return [path]
    first, count = int(match.group(2)), int(match.group(3))
    if first != 1 or count < 2:
        raise ValueError(f"GGUF split path must be shard 00001 of at least 2: {path}")
    return [path.with_name(f"{match.group(1)}-{index:05d}-of-{count:05d}.gguf")
            for index in range(1, count + 1)]


def create_gguf_bundle(
    manifest_path: str | Path,
    components: Mapping[str, str | Path],
    *,
    name: str,
    architecture: str | None = None,
    sidecar: str | Path | None = None,
    slim: bool = False,
    labels: Mapping[str, str] | None = None,
    blobs_dir: str | Path | None = None,
    move_blobs: bool = False,
    metadata: dict | None = None,
) -> dict:
    """Build a self-contained native GGUF product with readable per-role, per-shard names.

    `components` maps text/vision/mtp/ple (draft and ngram are accepted aliases) to a single GGUF
    or the first file of a split release. Every shard is materialized and hashed independently;
    `components.<role>.path` names shard 1 and `shards` records the complete ordered release.
    """
    manifest_path = Path(manifest_path)
    if manifest_path.suffix != ".gguf-bundle":
        raise ValueError("a native GGUF manifest must use the .gguf-bundle suffix")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    store = manifest_path.parent if blobs_dir is None else Path(blobs_dir)
    store.mkdir(parents=True, exist_ok=True)
    bundle_name = _name_part(name, "bundle name")
    labels = dict(labels or {})
    unknown = set(labels) - set(components)
    if unknown:
        raise ValueError(f"labels name no component role: {', '.join(sorted(unknown))}")
    if "text" not in components:
        raise ValueError("a GGUF bundle requires a text component")
    if "mtp" in components and "draft" in components:
        raise ValueError("use only one of the mtp and draft roles")
    if "ple" in components and "ngram" in components:
        raise ValueError("use only one of the ple and ngram roles")
    allowed = {"text", "vision", "mtp", "draft", "ple", "ngram"}
    if set(components) - allowed:
        raise ValueError(f"unknown GGUF roles: {', '.join(sorted(set(components) - allowed))}")

    # Hash every source before moving anything, so a missing later shard leaves all inputs intact.
    digests: dict[Path, tuple[str, str, int]] = {}
    plans: dict[str, list[tuple[Path, Path, tuple[str, str, int]]]] = {}
    targets: dict[Path, str] = {}
    for role, source in components.items():
        role = _name_part(role, "bundle role")
        label = labels.get(role)
        if label is not None:
            label = _name_part(label, f"label of role {role!r}")
        first = Path(source)
        shards = _gguf_shards(first)
        readable = _component_file_name(bundle_name, role, label, first)
        readable_stem = readable[:-len(".gguf")]
        role_plan = []
        for index, src in enumerate(shards, 1):
            if not src.is_file():
                raise FileNotFoundError(f"bundle component {role!r} shard {index} not found: {src}")
            try:
                with open(src, "rb") as stream:
                    magic = stream.read(4)
            except OSError as exc:
                raise ValueError(f"{src}: cannot read GGUF header: {exc}") from exc
            if magic != b"GGUF":
                raise ValueError(f"{src}: not a GGUF file")
            key = src.resolve()
            digest = digests.get(key)
            if digest is None:
                digest = hash_file(src)
                digests[key] = digest
            if len(shards) == 1:
                target_name = readable
            else:
                target_name = f"{readable_stem}-{index:05d}-of-{len(shards):05d}.gguf"
            target = store / target_name
            if target in targets and targets[target] != role:
                raise ValueError(f"bundle roles {targets[target]!r} and {role!r} both name {target}")
            targets[target] = role
            role_plan.append((src, target, digest))
        plans[role] = role_plan
    target_paths = {path.resolve() for path in targets}

    comp_entries: dict[str, dict] = {}
    materialized: dict[str, Path] = {}
    for role, role_plan in plans.items():
        shard_entries = []
        for src, target, (sha256_hex, xxh3_hex, size) in role_plan:
            if target.exists():
                if not target.is_file() or hash_file(target)[0] != sha256_hex:
                    raise FileExistsError(f"bundle target {target} holds different bytes")
                materialized.setdefault(sha256_hex, target)
            elif sha256_hex in materialized:
                _materialize(materialized[sha256_hex], target, move=False)
            else:
                _materialize(src, target, move=move_blobs)
                materialized[sha256_hex] = target
            if move_blobs and src.exists() and src.resolve() not in target_paths:
                src.unlink()
            shard_entries.append({
                "path": os.path.relpath(target, manifest_path.parent).replace("\\", "/"),
                "sha256": sha256_hex,
                "xxh3": xxh3_hex,
                "bytes": size,
            })
        if slim:
            comp_entries[role] = shard_entries[0]["path"]
            if role == "text" and len(shard_entries) > 1:
                comp_entries["shards"] = [entry["path"] for entry in shard_entries]
        else:
            comp_entries[role] = {**shard_entries[0], "shards": shard_entries}

    if sidecar is not None:
        sidecar_path = Path(sidecar)
        comp_entries["sidecar"] = os.path.relpath(
            sidecar_path, manifest_path.parent
        ).replace("\\", "/")

    manifest: dict = {
        "format": "gguf-bundle-v1",
        "name": bundle_name,
    }
    if architecture:
        manifest["architecture"] = architecture
    if not slim:
        manifest["created_by"] = "ninfer-v4"
    manifest["components"] = comp_entries
    if metadata:
        manifest["metadata"] = metadata
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest


def _normalize_component_records(role: str, entry: str | list | dict) -> list[tuple[str, dict]]:
    if isinstance(entry, str):
        return [(role, {"path": entry})]
    if isinstance(entry, list):
        if not entry:
            raise ValueError(f"{role} must be a nonempty array")
        out: list[tuple[str, dict]] = []
        for index, item in enumerate(entry):
            item_role = f"{role}[{index}]"
            out.append((item_role, {"path": item} if isinstance(item, str) else item))
        return out
    if "shards" in entry:
        shards = entry["shards"]
        if not isinstance(shards, list) or not shards:
            raise ValueError(f"{role}.shards must be a nonempty array")
        return [
            (f"{role}.shards[{index}]", {"path": shard} if isinstance(shard, str) else shard)
            for index, shard in enumerate(shards)
        ]
    return [(role, entry)]


def load_bundle(manifest_path: str | Path, *, verify: bool = False) -> dict:
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_format = data.get("format")
    if bundle_format not in ("ninfer-bundle-v1", "gguf-bundle-v1"):
        raise ValueError(f"{manifest_path}: unsupported bundle format {bundle_format!r}")
    base_dir = manifest_path.parent
    for role, entry in data["components"].items():
        if role == "sidecar":
            if not isinstance(entry, (str, dict)):
                raise ValueError("components.sidecar must be a path string or object")
            continue
        for record_role, record in _normalize_component_records(role, entry):
            p = Path(record["path"])
            full = p if p.is_absolute() else (base_dir / p)
            if not full.is_file():
                raise FileNotFoundError(f"missing bundle component {record_role!r}: {full}")
            actual_size = full.stat().st_size
            if "bytes" in record and record["bytes"] != actual_size:
                raise ValueError(
                    f"{record_role}: size {actual_size} != manifest {record['bytes']}"
                )
            if verify:
                sha256_hex, xxh3_hex, _ = hash_file(full)
                if "sha256" in record and sha256_hex != record["sha256"]:
                    raise ValueError(f"{record_role}: SHA-256 mismatch")
                if "xxh3" in record and xxh3_hex != record["xxh3"]:
                    raise ValueError(f"{record_role}: XXH3 mismatch")
    return data
