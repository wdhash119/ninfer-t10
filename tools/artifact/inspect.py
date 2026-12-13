"""Inspect NInfer v3/v4 artifacts and .ninfer-bundle manifests."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .bundle import load_bundle
from .reader import Artifact
from .schema import TensorObject


def artifact_summary(artifact: Artifact) -> dict:
    tensors = [obj for obj in artifact.objects if isinstance(obj, TensorObject)]
    compressed = [obj for obj in artifact.objects if obj.compression is not None]
    with_xxh3 = sum(1 for obj in artifact.objects if obj.xxh3 is not None)
    with_hint = sum(1 for obj in artifact.objects if obj.io_hint is not None)
    summary: dict = {
        "path": str(artifact.path),
        "version": artifact.format_version,
        "artifact_id": artifact.artifact_id.hex(),
        "name": artifact.directory.metadata.get("name"),
        "components": artifact.directory.components,
        "file_bytes": artifact.file_bytes,
        "payload_bytes": artifact.payload_bytes,
        "payload_alignment": artifact.payload_alignment,
        "directory_stored_bytes": artifact.directory_stored_bytes,
        "directory_uncompressed_bytes": artifact.directory_uncompressed_bytes,
        "files": len(artifact.directory.files),
        "objects": len(artifact.objects),
        "tensors": len(tensors),
        "resources": len(artifact.objects) - len(tensors),
        "bindings": len(artifact.directory.bindings),
        "binding_banks": artifact.directory.binding_bank_count,
        "uses": len(artifact.directory.uses),
        "use_banks": artifact.directory.use_bank_count,
        "derived_views": len(artifact.directory.derived_views),
        "compressed_objects": len(compressed),
        "xxh3_objects": with_xxh3,
        "io_hint_objects": with_hint,
        "formats": dict(sorted(Counter(obj.format for obj in tensors).items())),
        "layouts": dict(sorted(Counter(obj.layout for obj in tensors).items())),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument(
        "--objects", action="store_true", help="include physical object records"
    )
    parser.add_argument(
        "--bindings", action="store_true", help="include logical bindings and Uses"
    )
    parser.add_argument(
        "--verify", action="store_true", help="verify XXH3/SHA-256 checksums"
    )
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args()

    if args.artifact.suffix == ".gguf-bundle":
        manifest = load_bundle(args.artifact, verify=args.verify)
        base_dir = args.artifact.parent
        top_shards = manifest["components"].get("shards")

        def _entry_size(item: str | dict) -> int:
            if isinstance(item, dict) and "bytes" in item:
                return int(item["bytes"])
            rel = Path(item if isinstance(item, str) else item["path"])
            full = rel if rel.is_absolute() else (base_dir / rel)
            return full.stat().st_size

        details = {}
        total_bytes = 0
        for role, component in manifest["components"].items():
            if role == "shards":
                continue
            if role == "sidecar":
                details[role] = {
                    "path": component if isinstance(component, str) else component["path"],
                }
                continue
            if isinstance(component, str):
                shards = top_shards if (role == "text" and top_shards) else [component]
                details[role] = {
                    "path": component,
                    "bytes": _entry_size(component),
                    "shards": len(shards),
                }
                total_bytes += sum(_entry_size(s) for s in shards)
            elif isinstance(component, list):
                details[role] = {
                    "path": component[0] if isinstance(component[0], str) else component[0]["path"],
                    "bytes": _entry_size(component[0]),
                    "shards": len(component),
                }
                total_bytes += sum(_entry_size(s) for s in component)
            else:
                shards = component.get("shards") or (top_shards if (role == "text" and top_shards) else [component])
                details[role] = {
                    "path": component["path"],
                    "sha256": component.get("sha256"),
                    "xxh3": component.get("xxh3"),
                    "bytes": _entry_size(component),
                    "shards": len(shards),
                }
                total_bytes += sum(_entry_size(s) for s in shards)
        print(json.dumps({
            "bundle": str(args.artifact),
            "format": manifest["format"],
            "name": manifest.get("name") or args.artifact.stem,
            "architecture": manifest.get("architecture"),
            "verified": args.verify,
            "total_bytes": total_bytes,
            "components": details,
        }, ensure_ascii=False, indent=2))
        return

    if args.artifact.suffix == ".ninfer-bundle":
        manifest = load_bundle(args.artifact, verify=args.verify)
        base_dir = args.artifact.parent
        details = {}
        total_bytes = 0
        for role, comp in manifest["components"].items():
            if role == "sidecar":
                details[role] = {
                    "path": comp if isinstance(comp, str) else comp["path"],
                }
                continue
            comp_path = comp if isinstance(comp, str) else comp["path"]
            p = Path(comp_path)
            full = p if p.is_absolute() else (base_dir / p)
            with Artifact(full) as art:
                s = artifact_summary(art)
                if args.verify:
                    s["verified_objects"] = art.verify_all()
                details[role] = {
                    "path": comp_path,
                    "sha256": None if isinstance(comp, str) else comp.get("sha256"),
                    "xxh3": None if isinstance(comp, str) else comp.get("xxh3"),
                    "version": s["version"],
                    "file_bytes": s["file_bytes"],
                    "directory_stored_bytes": s["directory_stored_bytes"],
                    "directory_uncompressed_bytes": s["directory_uncompressed_bytes"],
                    "objects": s["objects"],
                    "bindings": s["bindings"],
                    "binding_banks": s["binding_banks"],
                    "uses": s["uses"],
                    "use_banks": s["use_banks"],
                    "derived_views": s["derived_views"],
                    "compressed_objects": s["compressed_objects"],
                    "xxh3_objects": s["xxh3_objects"],
                    "formats": s["formats"],
                }
                total_bytes += s["file_bytes"]
        out = {
            "bundle": str(args.artifact),
            "format": manifest["format"],
            "name": manifest.get("name") or args.artifact.stem,
            "architecture": manifest.get("architecture"),
            "verified": args.verify,
            "total_bytes": total_bytes,
            "components": details,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    with Artifact(args.artifact) as artifact:
        summary = artifact_summary(artifact)
        if args.verify:
            summary["verified_objects"] = artifact.verify_all()
        if args.json:
            if args.objects:
                summary["object_records"] = [obj.to_json() for obj in artifact.objects]
            if args.bindings:
                summary["binding_records"] = artifact.directory.bindings
                summary["use_records"] = list(artifact.directory.uses)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return
        for key, value in summary.items():
            print(f"{key}: {value}")
        if args.objects:
            for obj in artifact.objects:
                storage = (
                    f"{obj.format}/{obj.layout} {list(obj.shape)}"
                    if isinstance(obj, TensorObject)
                    else obj.encoding
                )
                extra = ""
                if obj.compression:
                    extra += f" [{obj.compression['codec']}:{obj.stored_bytes}]"
                print(
                    f"{obj.offset:>14} {obj.bytes:>14} {obj.kind:<8} {storage:<42} {obj.id}{extra}"
                )
        if args.bindings:
            print(
                json.dumps(
                    {
                        "bindings": artifact.directory.bindings,
                        "uses": list(artifact.directory.uses),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
