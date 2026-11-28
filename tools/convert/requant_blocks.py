"""Rewrite selected ggml-block tensors of an existing artifact into a smaller block format.

Why this exists: decoding with eight lanes puts the production artifact at 374 of 375 GB/s of
DRAM (docs/performance/tesla-t10-p0-night-2026-11-27.md section 15), so bytes moved per round
convert into rounds/s almost one-for-one, and the only remaining decode lever is fewer bytes per
round. This tool implements the first tier of that lever - `gguf_q6_k` -> `gguf_q4_k` - by
requantizing the artifact's **own** blocks rather than re-deriving them from HF weights:

  * every byte that is not in scope is copied through unchanged, so a ppl/NIAH/GPQA delta is the
    lever and nothing else (the alternative, re-quantizing all 27B in llama.cpp, re-bases every
    tensor and needs a source GGUF that is not on this box);
  * the measured damage is ~0.083 relative L1 against the base weights, ~3% above a fresh
    llama.cpp `q4_K` of the same weights, and that comparison is what
    `profiles/bench/t10-plan-20261127/validate_q4k.py` proves - it is not re-checked here;
  * `uses` and `bindings` are inherited verbatim, so a name keeps pointing at the same logical
    rows; only `format`, `bytes` and the payload offsets of the touched objects move.

Scoping is done by **parameter name**, resolved through `tools/artifact/bindings.py`, and applied
at the object level: `mlp/gate` and `mlp/up` share one object, and so does a qkv(z) quartet, so
converting one of those names converts the shared tensor for all of them. The production numbers
(2026-11-29, each object counted once) are `text/mlp/down` 1.770 GiB, `text/mlp/gate_up` 0.953,
`text/attention/gate_up` 0.785, `text/gdn/out` 0.841, `text/gdn/qkvz` 0.385,
`text/attention/out` 0.336, `text/output_head` 0.971 -> q4_K saves 0.31-0.34 of each GiB; the head
is deliberately left alone because it is host-resident and does not touch the GPU DRAM path.

Run (repo root on PYTHONPATH, the venv that carries numpy):

    python -m tools.convert.requant_blocks ARTIFACT.ninfer OUT.ninfer \
        --rule gguf_q6_k=gguf_q4_k --scope 'text/layers/**' --exclude text/output_head --dry-run
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import time
from collections.abc import Iterable, Iterator
from copy import deepcopy
from pathlib import Path

from ..artifact.bindings import ParameterMap
from ..artifact.reader import Artifact
from ..artifact.schema import ResourceObject, ResourceSpec, TensorObject, TensorSpec
from ..artifact.writer import ArtifactWriter
from .quantization.ggml_blocks import (
    dequantize_q6_k,
    quantize_q4_k,
)

# Format pair -> (reader of the old blocks, writer of the new ones, bpw of each). Only pairs
# whose reader *and* writer both exist here can be listed; q5_K and q8_0 readers/writers for
# tiers 2 and 3 are not all implemented yet, and a tier is worth nothing if it silently falls
# back to a copy.
CONVERSIONS = {
    ("gguf_q6_k", "gguf_q4_k"): (dequantize_q6_k, quantize_q4_k, 6.5625, 4.5),
}

COPY_CHUNK_BYTES = 8 << 20


def parse_rule(text: str) -> tuple[str, str]:
    """`gguf_q6_k=gguf_q4_k` -> the pair, checked against CONVERSIONS."""
    if "=" not in text:
        raise SystemExit(f"--rule wants OLD=NEW, got {text!r}")
    old, new = (part.strip() for part in text.split("=", 1))
    if (old, new) not in CONVERSIONS:
        raise SystemExit(
            f"no implemented conversion {old} -> {new}; implemented: "
            + ", ".join(f"{a}->{b}" for a, b in CONVERSIONS)
        )
    return old, new


def planned_formats(
    pm: ParameterMap, rules: list[tuple[str, str]], scopes: list[str], excludes: list[str]
) -> dict[str, str]:
    """Object id -> new format, for objects whose *own* bytes are in scope.

    An object is in scope when any parameter that binds it matches a scope pattern and no
    exclusion matches all of them: the shared gate/up and qkv(z) objects are reached through
    several names, and refusing to convert an object because one of its names was excluded would
    leave the other name pointing at a half-converted tensor.
    """
    by_id: dict[str, list[str]] = {}
    for name, parts in pm.bindings.items():
        by_id.setdefault(parts[0].object_id, []).append(name)
    planned: dict[str, str] = {}
    for object_id, names in by_id.items():
        obj = pm.objects[object_id]
        if not isinstance(obj, TensorObject):
            continue
        rule = next((r for r in rules if r[0] == obj.format), None)
        if rule is None:
            continue
        matched = [n for n in names if any(fnmatch.fnmatch(n, s) for s in scopes)]
        blocked = [n for n in matched if any(fnmatch.fnmatch(n, e) for e in excludes)]
        if not matched or len(blocked) == len(matched):
            continue
        planned[object_id] = rule[1]
    return planned


def spec_for(obj: TensorObject, fmt: str) -> TensorSpec:
    return TensorSpec(obj.id, tuple(obj.shape), fmt, obj.layout, obj.divisors)


def converted_chunks(
    artifact: Artifact, obj: TensorObject, new_format: str, rows_per_chunk: int
) -> Iterator[bytes]:
    """Stream one tensor as new-format blocks, a few rows at a time.

    Both ggml block formats lay blocks out row-major along the contiguous dimension, so a row
    chunk of the old format converts to a row chunk of the new one and the concatenation is the
    whole tensor - which is what lets this run in a bounded footprint on a box that is already
    holding four GPUs' worth of weights in host memory.
    """
    reader, writer, _, _ = CONVERSIONS[(obj.format, new_format)]
    rows, cols = obj.shape[-2], obj.shape[-1]
    if obj.format.startswith("gguf_"):
        # Bytes per row comes from the manifest's own count rather than the nominal bpw: q_K
        # formats carry per-block scales, and a hand-derived bpw is one rounding away from a
        # silently truncated tensor.
        bytes_per_row = obj.bytes // rows
        if bytes_per_row * rows != obj.bytes:
            raise SystemExit(f"{obj.id}: {obj.bytes} bytes do not divide into {rows} rows")
    else:  # pragma: no cover - guarded by CONVERSIONS, which is ggml-block only today
        raise SystemExit(f"{obj.id}: {obj.format} is not a ggml block format")
    for begin in range(0, rows, rows_per_chunk):
        count = min(rows_per_chunk, rows - begin)
        raw = artifact.read_range(obj.offset + begin * bytes_per_row, count * bytes_per_row)
        values = reader(raw, (count, cols))
        yield writer(values)


def copied_chunks(artifact: Artifact, obj: TensorObject | ResourceObject) -> Iterator[bytes]:
    """Byte-for-byte passthrough of one object; both object kinds carry offset and length."""
    for begin in range(0, obj.bytes, COPY_CHUNK_BYTES):
        yield artifact.read_range(obj.offset + begin, min(COPY_CHUNK_BYTES, obj.bytes - begin))


def rewrite(
    source: str,
    destination: str,
    rules: list[tuple[str, str]],
    scopes: list[str],
    excludes: list[str],
    *,
    name: str,
    rows_per_chunk: int,
    dry_run: bool,
) -> dict:
    artifact = Artifact.open(source)
    pm = ParameterMap(artifact)
    planned = planned_formats(pm, rules, scopes, excludes)
    specs = []
    report_rows = []
    before = after = 0
    for obj in artifact.directory.objects:
        if isinstance(obj, ResourceObject):
            specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
            before += obj.bytes
            after += obj.bytes
            continue
        new_format = planned.get(obj.id, obj.format)
        specs.append(spec_for(obj, new_format))
        before += obj.bytes
        if new_format == obj.format:
            after += obj.bytes
            continue
        _, _, old_bpw, new_bpw = CONVERSIONS[(obj.format, new_format)]
        expected = int(obj.bytes * new_bpw / old_bpw)
        names = sorted(n for n in pm.name_of(obj.id) if n in pm.bindings)
        report_rows.append(
            {
                "object": obj.id,
                "parameters": names,
                "from": obj.format,
                "to": new_format,
                "shape": list(obj.shape),
                "bytes_before": obj.bytes,
                "bytes_after": expected,
            }
        )
        after += expected
    report = {
        "source": str(source),
        "name": name,
        "rules": [f"{a}={b}" for a, b in rules],
        "scopes": scopes,
        "excludes": excludes,
        "objects_converted": len(report_rows),
        "parameters_touched": sorted({n for row in report_rows for n in row["parameters"]}),
        "payload_bytes_before": before,
        "payload_bytes_after": after,
        "saved_bytes": before - after,
        "converted": report_rows,
    }
    if dry_run:
        artifact.close()
        return report

    started = time.time()
    with ArtifactWriter(
        destination,
        specs,
        components=deepcopy(artifact.directory.components),
        bindings=deepcopy(artifact.directory.bindings),
        uses=deepcopy(list(artifact.directory.uses)),
        metadata={"name": name},
        provenance={
            **deepcopy(artifact.directory.provenance),
            "rewritten_from": str(source),
            "rewrite": {
                "tool": "tools/convert/requant_blocks.py",
                "rules": report["rules"],
                "scopes": scopes,
                "excludes": excludes,
                "objects_converted": len(report_rows),
                "saved_bytes": before - after,
            },
        },
    ) as writer:
        for obj in artifact.directory.objects:
            if isinstance(obj, ResourceObject) or planned.get(obj.id, obj.format) == obj.format:
                writer.write_object(obj.id, copied_chunks(artifact, obj))
                continue
            writer.write_object(
                obj.id,
                converted_chunks(artifact, obj, planned[obj.id], rows_per_chunk),
            )
        report["artifact_id"] = writer.artifact_id.hex()
        report["seconds"] = round(time.time() - started, 1)
    artifact.close()
    return report


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Requantize selected ggml-block tensors of a .ninfer artifact in place."
    )
    ap.add_argument("source", help="existing .ninfer artifact")
    ap.add_argument("destination", help="artifact to write (must not exist; --dry-run ignores it)")
    ap.add_argument(
        "--rule",
        action="append",
        default=[],
        help="OLD=NEW, repeatable (default gguf_q6_k=gguf_q4_k)",
    )
    ap.add_argument(
        "--scope",
        action="append",
        default=[],
        help="parameter glob, repeatable (default text/layers/*); a shared object is converted "
        "if any parameter binding it matches",
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="parameter glob, repeatable; only excludes an object when every matching name is "
        "excluded (so gate/up cannot be left half-converted)",
    )
    ap.add_argument("--name", default="", help="metadata.name for the new artifact")
    ap.add_argument("--rows-per-chunk", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="plan and report bytes, write nothing")
    args = ap.parse_args(list(argv) if argv is not None else None)

    rules = [parse_rule(r) for r in (args.rule or ["gguf_q6_k=gguf_q4_k"])]
    scopes = args.scope or ["text/layers/*"]
    source = Path(args.source)
    destination = Path(args.destination)
    if not args.dry_run and destination.exists():
        raise SystemExit(f"{destination} exists; this tool never overwrites an artifact")

    report = rewrite(
        str(source),
        str(destination),
        rules,
        scopes,
        args.exclude,
        name=args.name or (destination.stem if not args.dry_run else source.stem),
        rows_per_chunk=args.rows_per_chunk,
        dry_run=args.dry_run,
    )

    converted = report["converted"]
    print(f"source     {report['source']}")
    print(f"rules      {', '.join(report['rules'])}  scopes {scopes}  excludes {args.exclude}")
    print(f"objects    {len(converted)} converted, of which {len(report['parameters_touched'])} "
          "parameter names")
    print(f"bytes      {report['payload_bytes_before'] / 2**30:.3f} GiB -> "
          f"{report['payload_bytes_after'] / 2**30:.3f} GiB  "
          f"(saved {report['saved_bytes'] / 2**30:.3f} GiB, "
          f"{100 * report['saved_bytes'] / report['payload_bytes_before']:.2f}%)")
    for row in converted[:10]:
        print(f"  {row['object']:16s} {row['from']} -> {row['to']}  "
              f"{row['bytes_before'] / 2**20:8.1f} -> {row['bytes_after'] / 2**20:8.1f} MiB  "
              f"{', '.join(row['parameters'])[:60]}")
    if len(converted) > 10:
        print(f"  ... {len(converted) - 10} more")
    if "seconds" in report:
        print(f"seconds    {report['seconds']}")
        report_path = destination.with_suffix(destination.suffix + ".conversion.json")
        report_path.write_text(json.dumps(report, indent=1, allow_nan=False))
        print(f"report     {report_path}")


if __name__ == "__main__":
    main()
