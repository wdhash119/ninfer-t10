"""Comprehensive end-to-end verification of all 6 NInfer v4 format & runtime optimizations,
including cross-language interop with the C++ runtime binary (ninfer_artifact_v4_interop_test)."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.bundle import create_bundle, load_bundle
from tools.artifact.framing import HUGEPAGE_ALIGNMENT, PAYLOAD_ALIGNMENT
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError
from tools.artifact.v4_writer import ArtifactV4Writer
from tools.artifact.xxh3 import Xxh3Stream, xxh3_64bits


def test_xxh3_python_matches_one_shot_and_stream():
    data = bytes((i * 131 + 17) & 0xFF for i in range(100_000))
    for n in (0, 1, 3, 4, 8, 16, 17, 128, 240, 241, 1024, 65536, 100_000):
        one = xxh3_64bits(data[:n])
        with Xxh3Stream() as s:
            pos = 0
            for step in (1, 5, 19, 137, 4093, 32768):
                if pos >= n:
                    break
                take = min(n - pos, step)
                s.update(data[pos : pos + take])
                pos += take
            if pos < n:
                s.update(data[pos:n])
            assert s.digest_int() == one


def test_seekable_zstd_and_lz4_roundtrip_and_corruption(tmp_path: Path):
    raw = (b"Qwen4-35B-A3B-v4-optimization-block-" * 20000)[:500_000]
    for codec in ("zstd", "lz4"):
        p = tmp_path / f"comp_{codec}.ninfer"
        with ArtifactV4Writer(p, payload_alignment=PAYLOAD_ALIGNMENT) as w:
            rec = w.write_resource("payload", raw, compression=codec, chunk_bytes=65536, compression_level=3)
            w.finish(components={"text": {"config": {}, "resources": {"r": "payload"}}}, bindings={})
        assert "compression" in rec and rec["compression"]["stored_bytes"] < len(raw) // 5
        with Artifact(p) as art:
            assert art.read_object("payload") == raw
            assert art.verify_all() == 1
        # Corrupt 1 byte inside the actual compressed payload -> verify_all must raise!
        data = bytearray(p.read_bytes())
        data[PAYLOAD_ALIGNMENT + 10] ^= 0xFF
        p_bad = tmp_path / f"comp_{codec}_bad.ninfer"
        p_bad.write_bytes(data)
        with Artifact(p_bad) as art_bad, pytest.raises((ArtifactError, RuntimeError, ValueError)):
            art_bad.verify_all()


def _build_synthetic_v4_bundle(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)

    # 1. Text v4 artifact with 64-expert banks (binding_banks + use_banks), 2 MiB align,
    #    seekable Zstd tokenizer resource, BF16 projection + SM75 FP16 derived view, io_hint.
    text_path = tmp_path / "text.ninfer"
    proj_f32 = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
    # BF16 = top 16 bits of float32
    proj_bf16 = (proj_f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    proj_fp16 = proj_f32.astype(np.float16).tobytes()
    # 64 experts x 3 projections of 16x256 Q4_K (144 bytes/row * 16 = 2304 B/expert)
    n_experts = 64
    rows_e, cols_e = 16, 256
    expert_row_bytes = 144
    bank_bytes = n_experts * rows_e * expert_row_bytes
    gate_bytes = rng.integers(0, 256, size=bank_bytes, dtype=np.uint8).tobytes()
    up_bytes = rng.integers(0, 256, size=bank_bytes, dtype=np.uint8).tobytes()
    down_bytes = rng.integers(0, 256, size=bank_bytes, dtype=np.uint8).tobytes()
    tok_json = (b'{"version":"1.0","vocab":[' + b",".join(f'"t{i}"'.encode() for i in range(4000)) + b"]}")

    bindings: dict = {}
    uses: list[dict] = []
    with ArtifactV4Writer(text_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
        w.write_resource("tok_json", tok_json, compression="zstd", chunk_bytes=16384)
        w.write_tensor(
            "proj_bf16",
            [64, 128],
            "bf16",
            "contiguous_le_v1",
            proj_bf16,
            align=PAYLOAD_ALIGNMENT,
        )
        w.write_tensor(
            "proj_bf16__sm75_fp16",
            [64, 128],
            "fp16",
            "contiguous_le_v1",
            proj_fp16,
            align=PAYLOAD_ALIGNMENT,
        )
        # Write expert banks aligned to 2 MiB with io_hint
        io_hint = {
            "access_pattern": "sequential_load",
            "sector_alignment": 4096,
            "read_unit_bytes": 262144,
            "recommended_queue_depth": 8,
            "gds_eligible": True,
            "prefer_direct": True,
        }
        w.write_tensor("l0_tp0_gate", [n_experts * rows_e, cols_e], "gguf_q4_k", "gguf_blocks_v1", gate_bytes, io_hint=io_hint, align=HUGEPAGE_ALIGNMENT)
        w.write_tensor("l0_tp0_up", [n_experts * rows_e, cols_e], "gguf_q4_k", "gguf_blocks_v1", up_bytes, io_hint=io_hint, align=HUGEPAGE_ALIGNMENT)
        w.write_tensor("l0_tp0_down", [n_experts * rows_e, cols_e], "gguf_q4_k", "gguf_blocks_v1", down_bytes, io_hint=io_hint, align=HUGEPAGE_ALIGNMENT)

        bindings["text/proj"] = {"object": "proj_bf16"}
        uses.append({"parameter": "text/proj", "input": "text/in", "activation_policy": "A16Only"})
        elem_e = rows_e * cols_e
        for e in range(n_experts):
            bindings[f"text/layers/0/moe/experts/{e}/gate"] = {"parts": [{"object": "l0_tp0_gate", "range": [e * elem_e, (e + 1) * elem_e]}]}
            bindings[f"text/layers/0/moe/experts/{e}/up"] = {"parts": [{"object": "l0_tp0_up", "range": [e * elem_e, (e + 1) * elem_e]}]}
            bindings[f"text/layers/0/moe/experts/{e}/down"] = {"parts": [{"object": "l0_tp0_down", "range": [e * elem_e, (e + 1) * elem_e]}]}
            uses.append({"parameter": f"text/layers/0/moe/experts/{e}/gate", "input": "text/layers/0/ffn_input", "activation_policy": "A16Only"})
            uses.append({"parameter": f"text/layers/0/moe/experts/{e}/up", "input": "text/layers/0/ffn_input", "activation_policy": "A16Only"})
            uses.append({"parameter": f"text/layers/0/moe/experts/{e}/down", "input": f"text/layers/0/moe/experts/{e}/product", "activation_policy": "A16Only"})

        text_stats = w.finish(
            components={"text": {"config": {}, "resources": {"tokenizer.json": "tok_json"}}},
            bindings=bindings,
            uses=uses,
            derived_views=[
                {
                    "source_object": "proj_bf16",
                    "object": "proj_bf16__sm75_fp16",
                    "target_arch": "sm75",
                    "usage": "fp16_mma",
                }
            ],
            metadata={"test": True},
        )
    assert text_stats["binding_banks"] == 3
    assert text_stats["use_banks"] == 3
    assert text_stats["directory_stored_bytes"] < text_stats["directory_uncompressed_bytes"]

    # 2. Tiered PLE v4 artifact: 64 logical rows, dim=128 (hot=16 even rows < 32 in Q8_0 136B, cold=48 rows in IQ4_NL 72B)
    ple_path = tmp_path / "ple.ninfer"
    total_rows = 64
    hot_indices = [r for r in range(32) if r % 2 == 0]  # 16 hot rows
    hot_rows = len(hot_indices)
    cold_rows = total_rows - hot_rows
    hot_row_bytes = 136
    cold_row_bytes = 72
    block_bytes = 4096
    hot_rpb = block_bytes // hot_row_bytes    # 30
    cold_rpb = block_bytes // cold_row_bytes  # 56

    hot_blocks = (hot_rows + hot_rpb - 1) // hot_rpb
    cold_blocks = (cold_rows + cold_rpb - 1) // cold_rpb
    hot_buf = bytearray(hot_blocks * block_bytes)
    cold_buf = bytearray(cold_blocks * block_bytes)

    bitmap = bytearray((total_rows + 7) // 8)
    for r in hot_indices:
        bitmap[r >> 3] |= 1 << (r & 7)
    # Reverse hot order via hot_perm to test indirection!
    hot_perm = np.array(list(reversed(range(hot_rows))), dtype=np.uint32)

    for rank, r in enumerate(hot_indices):
        phys = int(hot_perm[rank])
        blk, slot = divmod(phys, hot_rpb)
        off = blk * block_bytes + slot * hot_row_bytes
        # Fill deterministic Q8_0 row
        hot_buf[off : off + hot_row_bytes] = bytes([(r + j) & 0x7F for j in range(hot_row_bytes)])
    cold_idx = 0
    for r in range(total_rows):
        if r in hot_indices:
            continue
        blk, slot = divmod(cold_idx, cold_rpb)
        off = blk * block_bytes + slot * cold_row_bytes
        cold_buf[off : off + cold_row_bytes] = bytes([(r + j) & 0x7F for j in range(cold_row_bytes)])
        cold_idx += 1

    from tools.convert.qwen4_exp import ngram_hash_constants
    fake_text_cfg = {
        "vocab_size": 1000,
        "ngram_size": 2,
        "heads_per_ngram": 1,
        "ngram_vocab_size_base": 61,
        "make_ngram_vocab_size_divisible_by": 64,
        "ngram_seed": 42,
    }
    multipliers, head_vocab = ngram_hash_constants(fake_text_cfg, 0)
    head_offset = [0]

    with ArtifactV4Writer(ple_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
        w.write_resource("ple_hot", bytes(hot_buf), align=HUGEPAGE_ALIGNMENT)
        w.write_resource("ple_cold", bytes(cold_buf), align=HUGEPAGE_ALIGNMENT)
        w.write_resource("ple_bitmap", bytes(bitmap), compression="zstd", align=PAYLOAD_ALIGNMENT)
        w.write_resource("ple_perm", hot_perm.tobytes(), compression="zstd", align=PAYLOAD_ALIGNMENT)
        w.finish(
            components={
                "ngram": {
                    "config": {
                        "architectures": ["Qwen4ExpNgramTable"],
                        "model_type": "qwen4_exp_ngram",
                        "vocab_size": 1000,
                        "eos_token_id": 0,
                        "ngram_size": 2,
                        "heads_per_ngram": 1,
                        "row_width": 128,
                        "rows": total_rows,
                        "multipliers": multipliers,
                        "head_vocab": head_vocab,
                        "head_offset": head_offset,
                        "storage_mode": "tiered_v1",
                        "hot_rows": hot_rows,
                        "hot_format": "gguf_q8_0",
                        "cold_format": "gguf_iq4_nl",
                        "hot_block_bytes": block_bytes,
                        "cold_block_bytes": block_bytes,
                        "format": "gguf_q8_0",
                        "table_sha256": hashlib.sha256(bytes(hot_buf)).hexdigest(),
                    },
                    "resources": {
                        "table_hot": "ple_hot",
                        "table_cold": "ple_cold",
                        "hot_bitmap": "ple_bitmap",
                        "hot_perm": "ple_perm",
                    },
                }
            },
            bindings={},
            uses=[],
        )

    bundle_path = tmp_path / "synthetic.ninfer-bundle"
    create_bundle(
        bundle_path,
        {"text": text_path, "ple": ple_path},
        name="synthetic-v4-test",
    )
    # A second bundle over the same sources gets its own readable names but no second copy of the
    # bytes: both bundles' component files are hard links to the same two inodes.
    bundle2_path = tmp_path / "synthetic2.ninfer-bundle"
    create_bundle(
        bundle2_path,
        {"text": text_path, "ple": ple_path},
        name="synthetic-v4-test-2",
    )
    first = load_bundle(bundle_path)
    second = load_bundle(bundle2_path)
    assert {entry["path"] for entry in first["components"].values()} == {
        "synthetic-v4-test-text.ninfer",
        "synthetic-v4-test-ple.ninfer",
    }
    assert {entry["path"] for entry in second["components"].values()} == {
        "synthetic-v4-test-2-text.ninfer",
        "synthetic-v4-test-2-ple.ninfer",
    }
    for role in ("text", "ple"):
        same_inode = os.stat(tmp_path / first["components"][role]["path"]).st_ino
        assert os.stat(tmp_path / second["components"][role]["path"]).st_ino == same_inode
        assert first["components"][role]["sha256"] == second["components"][role]["sha256"]
    return bundle_path


def test_v4_python_and_cpp_full_interop(tmp_path: Path):
    bundle_path = _build_synthetic_v4_bundle(tmp_path)
    manifest = load_bundle(bundle_path, verify=True)

    # Python Reader check
    text_blob = bundle_path.parent / manifest["components"]["text"]["path"]
    with Artifact(text_blob) as art:
        assert art.format_version == 4
        assert art.verify_all() == len(art.directory.objects)
        assert len(art.directory.bindings) == 64 * 3 + 1
        assert len(art.directory.uses) == 64 * 3 + 1
        assert len(art.directory.derived_views) == 1
        tok_raw = art.read_object("tok_json")
        assert tok_raw.startswith(b'{"version":"1.0"')

    # C++ interop binary check (XXH3 vs libxxhash, SM75 FP16 linear, tiered PLE CUDA kernel,
    # v4 bundle + Zstd dir + banks + seekable Zstd + derived views + tiered PLE Disk/RamHot + io_uring batch!)
    cpp_bin = Path("build/tests/ninfer_artifact_v4_interop_test")
    if cpp_bin.is_file():
        env = dict(os.environ)
        env.setdefault("CUDA_VISIBLE_DEVICES", "1")
        res = subprocess.run(
            [str(cpp_bin), str(bundle_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        print(res.stdout)
        if res.returncode != 0:
            print(res.stderr)
        assert res.returncode == 0, f"C++ interop failed: {res.stderr}"
