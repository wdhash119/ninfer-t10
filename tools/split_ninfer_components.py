#!/usr/bin/env python3
"""Losslessly split an NInfer v3 artifact into independent component files.

Supported split roles:
  - text:   Base language-model layers (`text` component + `ngram` shape metadata only, no table payload)
  - ple:    Standalone PLE / Engram table (`ngram` component + `ngram/table`, loadable via --ple-table / --ngram-table)
  - vision: Component overlay (`vision` component with metadata.overlay=true, loadable via --vision-model / --overlay)
  - draft:  Component overlay (`mtp`, `dflash2`, or `dspark` with metadata.overlay=true, loadable via --draft-overlay / --overlay)
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
import uuid

MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
HEADER_STRUCT = struct.Struct("<8sQ16s")
HEADER_BYTES = 32
PAYLOAD_ALIGNMENT = 4096
COPY_CHUNK_BYTES = 64 * 1024 * 1024


def align_up(value: int, alignment: int = PAYLOAD_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def binding_object_ids(binding) -> list[str]:
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict):
        if "object" in binding:
            return [binding["object"]]
        if "parts" in binding:
            out: list[str] = []
            for p in binding["parts"]:
                if isinstance(p, str):
                    out.append(p)
                else:
                    out.append(p["object"])
            return out
    raise ValueError(f"Unsupported binding format: {binding!r}")


class SourceArtifact:
    def __init__(self, entry_path: Path) -> None:
        self.entry_path = entry_path.resolve()
        with self.entry_path.open("rb") as f:
            hdr = f.read(HEADER_BYTES)
            if len(hdr) != HEADER_BYTES:
                raise ValueError(f"{entry_path}: truncated v3 header")
            magic, json_bytes, aid = HEADER_STRUCT.unpack(hdr)
            if magic != MAGIC:
                raise ValueError(f"{entry_path}: expected NInfer v3 entry magic {MAGIC!r}, got {magic!r}")
            self.artifact_id = aid
            self.directory = json.loads(f.read(json_bytes).decode("utf-8"))
        entry_payload_start = align_up(HEADER_BYTES + json_bytes)

        self.files: list[tuple[Path, int, int, int]] = []
        self.logical_begins: list[int] = []
        logical = 0
        for idx, rec in enumerate(self.directory["files"]):
            rec_path = rec.get("path")
            payload_bytes = int(rec["payload_bytes"])
            fpath = self.entry_path if rec_path is None else (self.entry_path.parent / rec_path)
            if idx == 0:
                pstart = entry_payload_start
            else:
                with fpath.open("rb") as pf:
                    phdr = pf.read(HEADER_BYTES)
                    pmagic, _, paid = HEADER_STRUCT.unpack(phdr)
                    if pmagic != PART_MAGIC or paid != self.artifact_id:
                        raise ValueError(f"{fpath}: invalid NInfer v3 continuation header")
                pstart = PAYLOAD_ALIGNMENT
            self.files.append((fpath, pstart, payload_bytes, logical))
            self.logical_begins.append(logical)
            logical += payload_bytes
        self.total_payload_bytes = logical
        self.objects_by_id = {obj["id"]: obj for obj in self.directory["objects"]}

    def copy_slice(self, logical_offset: int, byte_count: int, dst_f) -> None:
        copied = 0
        while copied < byte_count:
            pos = logical_offset + copied
            fidx = bisect_right(self.logical_begins, pos) - 1
            fpath, pstart, plen, lbegin = self.files[fidx]
            local = pos - lbegin
            take = min(byte_count - copied, plen - local, COPY_CHUNK_BYTES)
            if take <= 0:
                raise ValueError(f"Logical range [{logical_offset}, {logical_offset + byte_count}) exceeds file bounds")
            with fpath.open("rb") as sf:
                sf.seek(pstart + local)
                left = take
                while left > 0:
                    buf = sf.read(min(left, COPY_CHUNK_BYTES))
                    if not buf:
                        raise EOFError(f"Unexpected EOF in {fpath}")
                    dst_f.write(buf)
                    left -= len(buf)
            copied += take


def detect_draft_component(directory: dict) -> str:
    comps = directory.get("components", {})
    for cand in ("mtp", "dflash2", "dspark"):
        if cand in comps:
            return cand
    raise ValueError("Source artifact has no draft component (mtp / dflash2 / dspark)")


def build_split_directory(src: SourceArtifact, role: str, prefix: str, draft_component: str | None) -> tuple[dict, list[tuple[str, int, int]]]:
    d = src.directory
    comps = d["components"]
    meta_name = f"{prefix}-{role}"

    if role == "text":
        if "text" not in comps:
            raise ValueError("Source artifact lacks 'text' component")
        kept_components = {"text": deepcopy(comps["text"])}
        if "ngram" in comps:
            ngram_meta = deepcopy(comps["ngram"])
            ngram_meta.pop("resources", None)
            kept_components["ngram"] = ngram_meta
        kept_bindings = {k: deepcopy(v) for k, v in d["bindings"].items() if k.startswith("text/")}
        kept_uses = [deepcopy(u) for u in d["uses"] if u["parameter"].startswith("text/")]
        is_overlay = False
    elif role == "ple":
        if "ngram" not in comps or "ngram/table" not in d["bindings"]:
            raise ValueError("Source artifact lacks 'ngram' component or 'ngram/table' binding")
        kept_components = {"ngram": deepcopy(comps["ngram"])}
        kept_components["ngram"].pop("target", None)
        kept_bindings = {k: deepcopy(v) for k, v in d["bindings"].items() if k.startswith("ngram/")}
        kept_uses = [deepcopy(u) for u in d["uses"] if u["parameter"].startswith("ngram/")]
        is_overlay = False
    elif role in ("vision", "draft"):
        cname = "vision" if role == "vision" else (draft_component or detect_draft_component(d))
        if cname not in comps:
            raise ValueError(f"Source artifact lacks '{cname}' component")
        comp = deepcopy(comps[cname])
        comp["target"] = comp.get("target") or "text"
        kept_components = {cname: comp}
        pfx = cname + "/"
        kept_bindings = {k: deepcopy(v) for k, v in d["bindings"].items() if k.startswith(pfx)}
        kept_uses = [deepcopy(u) for u in d["uses"] if u["parameter"].startswith(pfx)]
        is_overlay = True
    else:
        raise ValueError(f"Unknown split role: {role}")

    # Collect referenced objects in source order so sequential layout stays deterministic.
    referenced: set[str] = set()
    for bval in kept_bindings.values():
        referenced.update(binding_object_ids(bval))
    for u in kept_uses:
        for aux_b in u.get("auxiliaries", {}).values():
            referenced.update(binding_object_ids(aux_b))
    for comp in kept_components.values():
        for res_oid in comp.get("resources", {}).values():
            referenced.add(res_oid)

    kept_objects = []
    copy_plan: list[tuple[str, int, int]] = []  # (object_id, src_offset, bytes)
    logical_offset = 0
    for obj in d["objects"]:
        oid = obj["id"]
        if oid not in referenced:
            continue
        new_obj = deepcopy(obj)
        src_offset = int(obj["offset"])
        nbytes = int(obj["bytes"])
        aligned = align_up(logical_offset)
        new_obj["offset"] = aligned
        kept_objects.append(new_obj)
        copy_plan.append((oid, src_offset, nbytes))
        logical_offset = aligned + nbytes

    total_payload = align_up(logical_offset) if logical_offset > 0 else 0
    metadata = {"name": meta_name}
    if is_overlay:
        metadata["overlay"] = True

    out_dir = {
        "metadata": metadata,
        "files": [{"path": None, "payload_bytes": total_payload}],
        "components": kept_components,
        "objects": kept_objects,
        "bindings": kept_bindings,
        "uses": kept_uses,
    }
    if "provenance" in d and not is_overlay:
        out_dir["provenance"] = deepcopy(d["provenance"])
    return out_dir, copy_plan


def write_split_file(src: SourceArtifact, out_path: Path, out_dir: dict, copy_plan: list[tuple[str, int, int]]) -> None:
    json_raw = json.dumps(out_dir, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload_start = align_up(HEADER_BYTES + len(json_raw))
    artifact_id = uuid.uuid4().bytes
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as dst:
            dst.write(HEADER_STRUCT.pack(MAGIC, len(json_raw), artifact_id))
            dst.write(json_raw)
            pad = payload_start - (HEADER_BYTES + len(json_raw))
            if pad:
                dst.write(b"\x00" * pad)
            cursor = 0
            for obj, (oid, src_offset, nbytes) in zip(out_dir["objects"], copy_plan):
                assert obj["id"] == oid
                target_rel = int(obj["offset"])
                if target_rel > cursor:
                    dst.write(b"\x00" * (target_rel - cursor))
                    cursor = target_rel
                src.copy_slice(src_offset, nbytes, dst)
                cursor += nbytes
            total_payload = int(out_dir["files"][0]["payload_bytes"])
            if total_payload > cursor:
                dst.write(b"\x00" * (total_payload - cursor))
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def verify_output(out_path: Path, expected_objs: int, expected_payload_bytes: int) -> None:
    with out_path.open("rb") as f:
        hdr = f.read(HEADER_BYTES)
        magic, jlen, _ = HEADER_STRUCT.unpack(hdr)
        if magic != MAGIC:
            raise AssertionError(f"{out_path}: bad magic {magic!r}")
        d = json.loads(f.read(jlen).decode("utf-8"))
        pstart = align_up(HEADER_BYTES + jlen)
        f.seek(0, os.SEEK_END)
        actual_size = f.tell()
    expected_size = pstart + expected_payload_bytes
    if actual_size != expected_size:
        raise AssertionError(f"{out_path}: size {actual_size} != expected {expected_size}")
    if len(d["objects"]) != expected_objs:
        raise AssertionError(f"{out_path}: objects {len(d['objects'])} != expected {expected_objs}")
    if int(d["files"][0]["payload_bytes"]) != expected_payload_bytes:
        raise AssertionError(f"{out_path}: payload_bytes mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description="Split NInfer v3 artifact into independent text/ple/vision/draft files")
    parser.add_argument("input", type=Path, help="Source monolithic .ninfer v3 artifact")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--prefix", type=str, default=None, help="Output filename prefix (default: source stem)")
    parser.add_argument("--components", type=str, default="text,ple,vision,draft",
                        help="Comma-separated roles to extract: text,ple,vision,draft")
    parser.add_argument("--draft-component", type=str, default=None,
                        help="Explicit draft component name (mtp, dflash2, dspark)")
    parser.add_argument("--verify", action="store_true", help="Verify header, directory, and file sizes after writing")
    args = parser.parse_args()

    src = SourceArtifact(args.input)
    prefix = args.prefix or args.input.stem
    roles = [r.strip() for r in args.components.split(",") if r.strip()]

    for role in roles:
        out_dir, plan = build_split_directory(src, role, prefix, args.draft_component)
        out_path = args.out_dir / f"{prefix}-{role}.ninfer"
        obj_bytes = sum(nb for _, _, nb in plan)
        print(f"Writing {out_path} ({len(plan)} objects, {obj_bytes / (1024**3):.3f} GiB payload)...", flush=True)
        write_split_file(src, out_path, out_dir, plan)
        if args.verify:
            verify_output(out_path, len(plan), int(out_dir["files"][0]["payload_bytes"]))
            print(f"  verified {out_path.name} ({out_path.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
