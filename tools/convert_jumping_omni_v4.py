#!/usr/bin/env python3
"""Convert Hugging Face Qwen4-35B-A3B (jumping-omni-qwen4-35b-a3b-uncensored) into an
optimized NInfer v4 Content-Addressed Bundle (.ninfer-bundle) implementing all 6 format
optimizations:
  1. Directory metadata compaction (binding_banks + use_banks + Zstd-compressed directory).
  2. TP=4 / PP topology & load-stage physical reordering + 2 MiB hugepage alignment.
  3. Hot-clustered tiered mixed-precision PLE (Q8_0 hot tier at offset 0 + IQ4_NL cold tier,
     4 KiB block-packed zero page-splits, Zstd-compressed hot_bitmap + hot_perm).
  4. Pre-packed SM75 FP16 MMA derived views (zero BF16->FP16 conversion on Turing Tensor Cores).
  5. Content-addressed .ninfer-bundle (blobs/sha256/) + XXH3-64 checksums + seekable Zstd.
  6. Native io_uring & GPUDirect Storage (cuFile) io_hint metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Iterable

import numpy as np
import torch
from safetensors import safe_open

from tools.artifact.bundle import create_bundle
from tools.artifact.compression import compress_block
from tools.artifact.framing import (
    HEADER_V4,
    HUGEPAGE_ALIGNMENT,
    MAGIC_V4,
    PAYLOAD_ALIGNMENT,
    V4_FLAG_DIRECTORY_ZSTD,
    V4_FLAG_HAS_CHECKSUMS,
    V4_FLAG_PAYLOAD_ALIGN_2M,
)
from tools.artifact.reader import Artifact
from tools.artifact.schema import encode_directory, parse_directory
from tools.artifact.v4_writer import ArtifactV4Writer
from tools.artifact.xxh3 import Xxh3Stream, xxh3_64bits
from tools.convert import qwen3_5, qwen4_exp, resources as res_mod
from tools.convert.quantization import ggml_blocks

IQ4_NL_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
IQ4_NL_MIDPOINTS = tuple(
    0.5 * (IQ4_NL_CODEBOOK[i] + IQ4_NL_CODEBOOK[i + 1]) for i in range(15)
)


# ---------------------------------------------------------------------------
# GPU-accelerated GGUF block quantizers (exact ggml block binary layout)
# ---------------------------------------------------------------------------


def quantize_q8_0_torch(w: torch.Tensor, device: torch.device, row_chunk: int = 8192) -> bytes:
    """Quantize [N, K] tensor into gguf_q8_0 (34 bytes per 32 values)."""
    assert w.ndim == 2 and w.shape[1] % 32 == 0, f"bad q8_0 shape {tuple(w.shape)}"
    n_rows, k = w.shape
    blocks_per_row = k // 32
    chunks: list[bytes] = []
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        x = w[r0:r1].to(device=device, dtype=torch.float32).reshape(-1, 32)
        amax = x.abs().amax(dim=1)
        d_f16 = (amax / 127.0).to(torch.float16)
        d_f32 = d_f16.to(torch.float32)
        inv = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        qs = torch.round(x * inv[:, None]).clamp(-127.0, 127.0).to(torch.int8)
        d_bytes = d_f16.view(torch.uint8).reshape(-1, 2)
        q_bytes = qs.view(torch.uint8)
        packed = torch.cat([d_bytes, q_bytes], dim=1).contiguous()
        chunks.append(packed.cpu().numpy().tobytes())
    out = b"".join(chunks)
    assert len(out) == n_rows * blocks_per_row * 34
    return out


def quantize_q4_k_torch(w: torch.Tensor, device: torch.device, row_chunk: int = 4096) -> bytes:
    """Quantize [N, K] tensor into gguf_q4_k (144 bytes per 256 values), matching
    ggml_blocks.quantize_q4_k / dequantize_q4_k."""
    assert w.ndim == 2 and w.shape[1] % 256 == 0, f"bad q4_k shape {tuple(w.shape)}"
    n_rows, k = w.shape
    blocks_per_row = k // 256
    chunks: list[bytes] = []
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        subs = w[r0:r1].to(device=device, dtype=torch.float32).reshape(-1, 8, 32)
        nblk = subs.shape[0]
        sub_max = subs.amax(dim=2)
        sub_min = subs.amin(dim=2)

        step = torch.clamp((sub_max - sub_min) / 15.0, min=1e-38)
        offset = torch.clamp(-sub_min, min=0.0)

        d_f16 = torch.clamp(step.amax(dim=1) / 63.0, min=1e-38).to(torch.float16)
        d_f32 = d_f16.to(torch.float32)

        max_off = offset.amax(dim=1)
        dmin_raw = torch.where(max_off > 0.0, torch.clamp(max_off / 63.0, min=1e-38), torch.ones_like(max_off))
        dmin_f16 = dmin_raw.to(torch.float16)
        dmin_f32 = dmin_f16.to(torch.float32)

        scales = torch.round(step / torch.clamp(d_f32[:, None], min=1e-38)).clamp(1.0, 63.0).to(torch.uint8)
        mins = torch.round(offset / torch.clamp(dmin_f32[:, None], min=1e-38)).clamp(0.0, 63.0).to(torch.uint8)

        real_scale = d_f32[:, None] * scales.to(torch.float32)
        real_min = dmin_f32[:, None] * mins.to(torch.float32)
        inv_scale = torch.where(real_scale > 0.0, 1.0 / real_scale, torch.zeros_like(real_scale))
        codes = torch.round((subs + real_min[:, :, None]) * inv_scale[:, :, None]).clamp(0.0, 15.0).to(torch.uint8)

        # Interleave sub-block pairs (2j low nibble, 2j+1 high nibble) -> [nblk, 128]
        pairs = codes.reshape(nblk, 4, 2, 32)
        qs = (pairs[:, :, 0, :] | (pairs[:, :, 1, :] << 4)).reshape(nblk, 128)

        # Pack scales & mins -> [nblk, 12]
        sc_b = torch.empty((nblk, 12), dtype=torch.uint8, device=device)
        sc_b[:, 0:4] = (scales[:, 0:4] & 0x3F) | (((scales[:, 4:8] >> 4) & 0x03) << 6)
        sc_b[:, 4:8] = (mins[:, 0:4] & 0x3F) | (((mins[:, 4:8] >> 4) & 0x03) << 6)
        sc_b[:, 8:12] = (scales[:, 4:8] & 0x0F) | ((mins[:, 4:8] & 0x0F) << 4)

        dm = torch.cat(
            [d_f16.view(torch.uint8).reshape(nblk, 2), dmin_f16.view(torch.uint8).reshape(nblk, 2)],
            dim=1,
        )
        packed = torch.cat([dm, sc_b, qs], dim=1).contiguous()
        chunks.append(packed.cpu().numpy().tobytes())
    out = b"".join(chunks)
    assert len(out) == n_rows * blocks_per_row * 144
    return out


class Iq4NlQuantizer:
    """Fast GPU IQ4_NL quantizer (18 bytes per 32 values) with 1-step LS scale refinement."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cb = torch.tensor(IQ4_NL_CODEBOOK, dtype=torch.float32, device=device)
        self.mids = torch.tensor(IQ4_NL_MIDPOINTS, dtype=torch.float32, device=device)

    def quantize_chunk(self, w: torch.Tensor) -> np.ndarray:
        """Return uint8 numpy array [N, K//32 * 18]."""
        assert w.ndim == 2 and w.shape[1] % 32 == 0
        n_rows, k = w.shape
        x = w.to(device=self.device, dtype=torch.float32).reshape(-1, 32)
        # Signed max magnitude element -> initial scale d = x_max / -127.0
        idx_max = x.abs().argmax(dim=1, keepdim=True)
        x_max = x.gather(1, idx_max).squeeze(1)
        d = x_max / (-127.0)
        inv = torch.where(d.abs() > 1e-30, 1.0 / d, torch.zeros_like(d))
        q = torch.bucketize(x * inv[:, None], self.mids).clamp(0, 15)

        # One least-squares scale refinement step to minimize MSE
        qv = self.cb[q]
        denom = (qv * qv).sum(dim=1)
        num = (x * qv).sum(dim=1)
        d = torch.where(denom > 0.0, num / denom, torch.zeros_like(d))
        d_f16 = d.to(torch.float16)
        d_f32 = d_f16.to(torch.float32)
        inv2 = torch.where(d_f32.abs() > 1e-30, 1.0 / d_f32, torch.zeros_like(d_f32))
        q = torch.bucketize(x * inv2[:, None], self.mids).clamp(0, 15).to(torch.uint8)

        # Low nibble: elements 0..15, high nibble: elements 16..31
        qs = q[:, :16] | (q[:, 16:] << 4)
        d_b = d_f16.view(torch.uint8).reshape(-1, 2)
        packed = torch.cat([d_b, qs], dim=1).reshape(n_rows, (k // 32) * 18).contiguous()
        return packed.cpu().numpy()


def self_test_quantizers(device: torch.device) -> None:
    """Verify GPU Q4_K, Q8_0, and IQ4_NL quantizers against exact CPU reference decoders."""
    torch.manual_seed(2026)
    x = torch.randn((64, 512), dtype=torch.float32) * 0.05

    # 1. Q4_K vs ggml_blocks.quantize_q4_k / dequantize_q4_k
    q4_raw = quantize_q4_k_torch(x, device)
    q4_ref_raw = ggml_blocks.quantize_q4_k(x.numpy())
    x_q4 = ggml_blocks.dequantize_q4_k(q4_raw, (64, 512))
    x_q4_ref = ggml_blocks.dequantize_q4_k(q4_ref_raw, (64, 512))
    rel_q4 = float(np.linalg.norm(x.numpy() - x_q4) / np.linalg.norm(x.numpy()))
    rel_q4_ref = float(np.linalg.norm(x.numpy() - x_q4_ref) / np.linalg.norm(x.numpy()))
    diff_vs_ref = float(np.linalg.norm(x_q4 - x_q4_ref) / np.linalg.norm(x.numpy()))
    assert diff_vs_ref < 1e-3, f"Q4_K GPU vs ggml_blocks CPU mismatch: {diff_vs_ref}"
    assert rel_q4 < 0.09, f"Q4_K self-test rel L2 too high: {rel_q4}"

    # 2. Q8_0 decode check
    q8_raw = quantize_q8_0_torch(x, device)
    blk = np.frombuffer(q8_raw, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
    qs = blk[:, 2:].view(np.int8).astype(np.float32)
    x_q8 = (d * qs).reshape(64, 512)
    rel_q8 = float(np.linalg.norm(x.numpy() - x_q8) / np.linalg.norm(x.numpy()))
    assert rel_q8 < 0.01, f"Q8_0 self-test rel L2 too high: {rel_q8}"

    # 3. IQ4_NL decode check
    iq4 = Iq4NlQuantizer(device)
    iq4_raw = iq4.quantize_chunk(x).tobytes()
    ib = np.frombuffer(iq4_raw, dtype=np.uint8).reshape(-1, 18)
    d4 = np.ascontiguousarray(ib[:, :2]).view(np.float16).astype(np.float32)
    lo = ib[:, 2:] & 0x0F
    hi = ib[:, 2:] >> 4
    cb = np.array(IQ4_NL_CODEBOOK, dtype=np.float32)
    x_iq4 = (d4 * np.concatenate([cb[lo], cb[hi]], axis=1)).reshape(64, 512)
    rel_iq4 = float(np.linalg.norm(x.numpy() - x_iq4) / np.linalg.norm(x.numpy()))
    assert rel_iq4 < 0.12, f"IQ4_NL self-test rel L2 too high: {rel_iq4}"

    print(
        f"[OK] GPU quantizer self-test on {device}: "
        f"Q8_0 rel_L2={rel_q8:.5f}, Q4_K rel_L2={rel_q4:.5f} (ref={rel_q4_ref:.5f}, diff={diff_vs_ref:.2e}), "
        f"IQ4_NL rel_L2={rel_iq4:.5f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Safetensors helper (keeps open handles cached per shard)
# ---------------------------------------------------------------------------


class HfCheckpoint:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._handles: dict[str, object] = {}

    def _open(self, fname: str):
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(self.root / fname, framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def tensor(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        return self._open(fname).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def fp32_bytes(t: torch.Tensor) -> bytes:
    return t.to(dtype=torch.float32).contiguous().numpy().tobytes()


def try_fp16_bytes(t: torch.Tensor) -> bytes | None:
    f32 = t.to(dtype=torch.float32)
    if not torch.isfinite(f32).all():
        return None
    if float(f32.abs().max()) >= 65000.0:
        return None
    f16 = f32.to(dtype=torch.float16).contiguous()
    if not torch.isfinite(f16).all():
        return None
    return f16.view(torch.uint16).numpy().tobytes()


def _seq_hint(stage: int = 0, tp_rank: int | None = None) -> dict:
    h = {
        "access_pattern": "sequential_load",
        "sector_alignment": 4096,
        "read_unit_bytes": 4194304,
        "recommended_queue_depth": 8,
        "gds_eligible": True,
        "prefer_direct": True,
        "stage": stage,
    }
    if tp_rank is not None:
        h["tp_rank"] = tp_rank
    return h


def _expert_hint(stage: int, tp_rank: int, expert_bytes: int) -> dict:
    return {
        "access_pattern": "expert_block",
        "sector_alignment": 4096,
        "read_unit_bytes": expert_bytes,
        "recommended_queue_depth": 16,
        "gds_eligible": True,
        "prefer_direct": True,
        "stage": stage,
        "tp_rank": tp_rank,
    }


def _activation_policy_for(param: str) -> str:
    if param.startswith("vision/"):
        return "A16Only"
    for kw in ("/attn_hc/", "/mlp_hc/", "/final_mixer/", "/indexer/", "/ple/", "/moe/router", "/moe/shared_score"):
        if kw in param:
            return "A16Only"
    return "AllowA8"


def _cold_hint() -> dict:
    return {
        "access_pattern": "cold_resource",
        "sector_alignment": 4096,
        "read_unit_bytes": 262144,
        "recommended_queue_depth": 4,
        "gds_eligible": False,
        "prefer_direct": False,
    }


# ---------------------------------------------------------------------------
# 1. Text component builder (TP=4 rank-striped MoE + stage clustered + 2 MiB align)
# ---------------------------------------------------------------------------


def build_text_v4(
    ckpt: HfCheckpoint,
    out_path: Path,
    device: torch.device,
    *,
    work_dir: Path,
    tp_ranks: int = 4,
) -> tuple[dict, dict, dict]:
    t0 = time.monotonic()
    text_cfg = qwen4_exp.text_config(ckpt.config)
    ngram_cfg = qwen4_exp.ngram_config(ckpt.config)
    # Placeholder digest; patched in-place in 5 ms once tiered PLE artifact is written.
    ngram_cfg["format"] = "gguf_q8_0"
    ngram_cfg["table_sha256"] = "0" * 64

    h = text_cfg["hidden_size"]
    n_layers = text_cfg["num_hidden_layers"]
    n_experts = text_cfg["num_experts"]
    moe_inter = text_cfg["moe_intermediate_size"]
    shared_inter = text_cfg["shared_expert_intermediate_size"]
    hc_width = text_cfg["hc_count"] * h
    hc_low = text_cfg["hc_lowrank"]
    assert n_experts % tp_ranks == 0
    experts_per_rank = n_experts // tp_ranks

    # Load & normalize frontend tokenizer resources
    with tempfile.TemporaryDirectory(dir=work_dir) as rtmp:
        overrides = qwen4_exp.tokenizer_resources(ckpt.root, {}, rtmp)
        res_refs, res_payloads, tok_count, _ = res_mod.load_resources(
            ckpt.root,
            vocab_size=text_cfg["vocab_size"],
            vision_config=None,
            overrides=overrides,
        )
    print(f"[text] normalized tokenizer resources ({tok_count} public tokens)", flush=True)

    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    derived_views: list[dict] = []

    def add_use(param: str, inp: str) -> None:
        uses.append({"parameter": param, "input": inp, "activation_policy": _activation_policy_for(param)})

    def bind_whole(param: str, obj_id: str) -> None:
        bindings[param] = {"object": obj_id}

    def bind_slice(param: str, obj_id: str, begin: int, end: int) -> None:
        bindings[param] = {"parts": [{"object": obj_id, "range": [begin, end]}]}

    # Temporary per-rank raw files for TP=4 rank-contiguous expert placement
    tp_tmp_paths = [work_dir / f".text_tp{r}.bin" for r in range(tp_ranks)]
    tp_fds = [open(p, "wb") for p in tp_tmp_paths]
    # List of (obj_id, shape, fmt, stage, tp_rank, byte_len, xxh3_hex) per tp_rank
    tp_records: list[list[tuple[str, list[int], str, int, int, int, str]]] = [
        [] for _ in range(tp_ranks)
    ]

    try:
        with ArtifactV4Writer(out_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
            # --- Stage 0: Bootstrap (Zstd tokenizer resources + embedding + output_head + final_mixer) ---
            text_res_map: dict[str, str] = {}
            for role, obj_id in res_refs["text"].items():
                raw = res_payloads[obj_id]
                w.write_resource(
                    obj_id,
                    raw,
                    compression="zstd",
                    chunk_bytes=262144,
                    compression_level=6,
                    io_hint=_cold_hint(),
                    align=PAYLOAD_ALIGNMENT,
                )
                text_res_map[role] = obj_id

            print("[text] quantizing token_embedding & output_head (gguf_q8_0)...", flush=True)
            emb = ckpt.tensor("model.language_model.embed_tokens.weight")
            w.write_tensor(
                "text/token_embedding",
                list(emb.shape),
                "gguf_q8_0",
                "gguf_blocks_v1",
                quantize_q8_0_torch(emb, device),
                io_hint=_seq_hint(stage=0),
                align=HUGEPAGE_ALIGNMENT,
            )
            bind_whole("text/token_embedding", "text/token_embedding")
            del emb

            head = ckpt.tensor("lm_head.weight")
            w.write_tensor(
                "text/output_head",
                list(head.shape),
                "gguf_q8_0",
                "gguf_blocks_v1",
                quantize_q8_0_torch(head, device),
                io_hint=_seq_hint(stage=1),
                align=HUGEPAGE_ALIGNMENT,
            )
            bind_whole("text/output_head", "text/output_head")
            add_use("text/output_head", "text/final_hidden")
            add_use("text/output_head", "mtp/final_hidden")
            del head

            # Final mixer HC
            fm_sp = "model.language_model.hyper_connection_mixer."
            w.write_tensor(
                "text/final_mixer/norm",
                [hc_width],
                "bf16",
                "contiguous_le_v1",
                bf16_bytes(ckpt.tensor(fm_sp + "hc_norm.weight")),
                align=PAYLOAD_ALIGNMENT,
            )
            bind_whole("text/final_mixer/norm", "text/final_mixer/norm")
            for role, field, inp in (
                ("down", "input_mix_weight_down.weight", "text/final_mixer/normalized"),
                ("up", "input_mix_weight_up.weight", "text/final_mixer/low"),
            ):
                t = ckpt.tensor(fm_sp + field)
                oid = f"text/final_mixer/{role}"
                w.write_tensor(
                    oid,
                    list(t.shape),
                    "gguf_q8_0",
                    "gguf_blocks_v1",
                    quantize_q8_0_torch(t, device),
                    io_hint=_seq_hint(stage=1),
                )
                bind_whole(oid, oid)
                add_use(oid, inp)

            # --- Stage 1: Dense per-layer weights (layer 0..39) + stream TP-striped MoE experts to temp files ---
            for layer_i in range(n_layers):
                stage = 0 if layer_i < (n_layers // 2) else 1
                p = f"text/layers/{layer_i}/"
                sp = f"model.language_model.layers.{layer_i}."
                kind = text_cfg["layer_types"][layer_i]

                # Hyper-connections (attn_hc & mlp_hc)
                for hc_name, hc_src in (
                    ("attn_hc", "attn_hyper_connection"),
                    ("mlp_hc", "mlp_hyper_connection"),
                ):
                    hp = p + hc_name + "/"
                    hsp = sp + hc_src + "."
                    w.write_tensor(
                        hp + "norm",
                        [hc_width],
                        "bf16",
                        "contiguous_le_v1",
                        bf16_bytes(ckpt.tensor(hsp + "hc_norm.weight")),
                    )
                    bind_whole(hp + "norm", hp + "norm")
                    for role, field, inp in (
                        ("down", "input_mix_weight_down.weight", hp + "normalized"),
                        ("up", "input_mix_weight_up.weight", hp + "low"),
                        ("inject", "block_inject_weight.weight", hp + "normalized"),
                    ):
                        t = ckpt.tensor(hsp + field)
                        oid = hp + role
                        w.write_tensor(
                            oid,
                            list(t.shape),
                            "gguf_q8_0",
                            "gguf_blocks_v1",
                            quantize_q8_0_torch(t, device),
                            io_hint=_seq_hint(stage=stage),
                        )
                        bind_whole(oid, oid)
                        add_use(oid, inp)

                if kind == "linear_attention":
                    gp = p + "gdn/"
                    gsp = sp + "linear_attn."
                    # Pack query(2048), key(2048), value(4096), z(4096) -> [12288, 2048]
                    qkv = ckpt.tensor(gsp + "in_proj_qkv.weight")  # [8192, 2048]
                    z = ckpt.tensor(gsp + "in_proj_z.weight")      # [4096, 2048]
                    qkvz = torch.cat([qkv, z], dim=0)
                    oid_qkvz = gp + "qkvz"
                    w.write_tensor(
                        oid_qkvz,
                        list(qkvz.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(qkvz, device),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    kg = text_cfg["linear_num_key_heads"] * text_cfg["linear_key_head_dim"]
                    vg = text_cfg["linear_num_value_heads"] * text_cfg["linear_value_head_dim"]
                    off = 0
                    for role, rows in (("query", kg), ("key", kg), ("value", vg), ("z", vg)):
                        bind_slice(gp + role, oid_qkvz, off * h, (off + rows) * h)
                        add_use(gp + role, p + "mixer_input")
                        off += rows
                    del qkv, z, qkvz

                    # Pack a_projection(32) + b_projection(32) -> [64, 2048]
                    a_p = ckpt.tensor(gsp + "in_proj_a.weight")
                    b_p = ckpt.tensor(gsp + "in_proj_b.weight")
                    ab = torch.cat([a_p, b_p], dim=0)
                    oid_ab = gp + "ab"
                    w.write_tensor(
                        oid_ab,
                        list(ab.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(ab, device),
                        io_hint=_seq_hint(stage=stage),
                    )
                    nv = text_cfg["linear_num_value_heads"]
                    bind_slice(gp + "a_projection", oid_ab, 0, nv * h)
                    bind_slice(gp + "b_projection", oid_ab, nv * h, 2 * nv * h)
                    add_use(gp + "a_projection", p + "mixer_input")
                    add_use(gp + "b_projection", p + "mixer_input")

                    # Output projection [2048, 4096]
                    out_p = ckpt.tensor(gsp + "out_proj.weight")
                    w.write_tensor(
                        gp + "output",
                        list(out_p.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(out_p, device),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    bind_whole(gp + "output", gp + "output")
                    add_use(gp + "output", gp + "gated_output")

                    # Direct scalars/conv: a_log(fp32), dt_bias(fp32), norm(bf16), conv([8192,1,4]->transpose->[4,8192] bf16)
                    w.write_tensor(gp + "a_log", [nv], "fp32", "contiguous_le_v1", fp32_bytes(ckpt.tensor(gsp + "A_log")))
                    bind_whole(gp + "a_log", gp + "a_log")
                    w.write_tensor(gp + "dt_bias", [nv], "fp32", "contiguous_le_v1", fp32_bytes(ckpt.tensor(gsp + "dt_bias")))
                    bind_whole(gp + "dt_bias", gp + "dt_bias")
                    w.write_tensor(gp + "norm", [text_cfg["linear_value_head_dim"]], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(gsp + "norm.weight")))
                    bind_whole(gp + "norm", gp + "norm")
                    conv_t = ckpt.tensor(gsp + "conv1d.weight").permute(2, 0, 1).reshape(text_cfg["linear_conv_kernel_dim"], 2 * kg + vg)
                    w.write_tensor(gp + "convolution", list(conv_t.shape), "bf16", "contiguous_le_v1", bf16_bytes(conv_t))
                    bind_whole(gp + "convolution", gp + "convolution")
                else:
                    # Full sparse attention + indexer
                    ap = p + "attention/"
                    asp = sp + "self_attn."
                    nh = text_cfg["num_attention_heads"]
                    nkv = text_cfg["num_key_value_heads"]
                    hd = text_cfg["head_dim"]
                    q_rows = nh * hd
                    kv_rows = nkv * hd

                    # Head-deinterleave q_proj [16, 2, 256, 2048] -> query[4096, 2048] + gate[4096, 2048]
                    qp_raw = ckpt.tensor(asp + "q_proj.weight").reshape(nh, 2, hd, h)
                    q_mat = qp_raw[:, 0].reshape(q_rows, h)
                    g_mat = qp_raw[:, 1].reshape(q_rows, h)
                    qg = torch.cat([q_mat, g_mat], dim=0)
                    oid_qg = ap + "q_gate"
                    w.write_tensor(
                        oid_qg,
                        list(qg.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(qg, device),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    bind_slice(ap + "query", oid_qg, 0, q_rows * h)
                    bind_slice(ap + "gate", oid_qg, q_rows * h, 2 * q_rows * h)
                    add_use(ap + "query", p + "mixer_input")
                    add_use(ap + "gate", p + "mixer_input")
                    del qp_raw, q_mat, g_mat, qg

                    kv = torch.cat([ckpt.tensor(asp + "k_proj.weight"), ckpt.tensor(asp + "v_proj.weight")], dim=0)
                    oid_kv = ap + "kv"
                    w.write_tensor(
                        oid_kv,
                        list(kv.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(kv, device),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    bind_slice(ap + "key", oid_kv, 0, kv_rows * h)
                    bind_slice(ap + "value", oid_kv, kv_rows * h, 2 * kv_rows * h)
                    add_use(ap + "key", p + "mixer_input")
                    add_use(ap + "value", p + "mixer_input")

                    o_mat = ckpt.tensor(asp + "o_proj.weight")
                    w.write_tensor(
                        ap + "output",
                        list(o_mat.shape),
                        "gguf_q8_0",
                        "gguf_blocks_v1",
                        quantize_q8_0_torch(o_mat, device),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    bind_whole(ap + "output", ap + "output")
                    add_use(ap + "output", ap + "gated_output")

                    w.write_tensor(ap + "query_norm", [hd], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(asp + "q_norm.weight")))
                    bind_whole(ap + "query_norm", ap + "query_norm")
                    w.write_tensor(ap + "key_norm", [hd], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(asp + "k_norm.weight")))
                    bind_whole(ap + "key_norm", ap + "key_norm")

                    # Indexer: BF16 primary + SM75 FP16 MMA derived view!
                    ip = p + "indexer/"
                    isp = asp + "indexer."
                    iqk = ckpt.tensor(isp + "index_qk_proj.weight")  # [640, 2048]
                    iq_rows = text_cfg["indexer_n_heads"] * text_cfg["indexer_head_dim"]
                    ik_rows = text_cfg["indexer_head_dim"]
                    oid_iqk = ip + "qk"
                    w.write_tensor(
                        oid_iqk,
                        list(iqk.shape),
                        "bf16",
                        "contiguous_le_v1",
                        bf16_bytes(iqk),
                        io_hint=_seq_hint(stage=stage),
                    )
                    fp16_b = try_fp16_bytes(iqk)
                    if fp16_b is not None:
                        dv_id = oid_iqk + "__sm75_fp16"
                        w.write_tensor(
                            dv_id,
                            list(iqk.shape),
                            "fp16",
                            "contiguous_le_v1",
                            fp16_b,
                            io_hint=_seq_hint(stage=stage),
                        )
                        derived_views.append(
                            {
                                "source_object": oid_iqk,
                                "object": dv_id,
                                "target_arch": "sm75",
                                "usage": "fp16_mma",
                            }
                        )
                    bind_slice(ip + "query", oid_iqk, 0, iq_rows * h)
                    bind_slice(ip + "key", oid_iqk, iq_rows * h, (iq_rows + ik_rows) * h)
                    add_use(ip + "query", p + "mixer_input")
                    add_use(ip + "key", p + "mixer_input")
                    w.write_tensor(ip + "query_norm", [ik_rows], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(isp + "q_layernorm.weight")))
                    bind_whole(ip + "query_norm", ip + "query_norm")
                    w.write_tensor(ip + "key_norm", [ik_rows], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(isp + "k_layernorm.weight")))
                    bind_whole(ip + "key_norm", ip + "key_norm")

                # PLE projections on layer 1 (with SM75 FP16 MMA derived view!)
                if layer_i in text_cfg["ple_layers"]:
                    pp = p + "ple/"
                    psp = sp + "ple."
                    pk = ckpt.tensor(psp + "key_proj.weight")    # [8192, 2048]
                    pv = ckpt.tensor(psp + "value_proj.weight")  # [2048, 2048]
                    pkv = torch.cat([pk, pv], dim=0)             # [10240, 2048]
                    oid_pkv = pp + "kv"
                    w.write_tensor(
                        oid_pkv,
                        list(pkv.shape),
                        "bf16",
                        "contiguous_le_v1",
                        bf16_bytes(pkv),
                        io_hint=_seq_hint(stage=stage),
                        align=HUGEPAGE_ALIGNMENT,
                    )
                    fp16_b = try_fp16_bytes(pkv)
                    if fp16_b is not None:
                        dv_id = oid_pkv + "__sm75_fp16"
                        w.write_tensor(
                            dv_id,
                            list(pkv.shape),
                            "fp16",
                            "contiguous_le_v1",
                            fp16_b,
                            io_hint=_seq_hint(stage=stage),
                            align=HUGEPAGE_ALIGNMENT,
                        )
                        derived_views.append(
                            {
                                "source_object": oid_pkv,
                                "object": dv_id,
                                "target_arch": "sm75",
                                "usage": "fp16_mma",
                            }
                        )
                    ple_dim = text_cfg["ple_embed_dim"]
                    bind_slice(pp + "key", oid_pkv, 0, hc_width * ple_dim)
                    bind_slice(pp + "value", oid_pkv, hc_width * ple_dim, (hc_width + h) * ple_dim)
                    add_use(pp + "key", pp + "embedding")
                    add_use(pp + "value", pp + "embedding")
                    for role in ("norm_key", "norm_query", "norm_conv"):
                        w.write_tensor(pp + role, [hc_width], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(psp + role + ".weight")))
                        bind_whole(pp + role, pp + role)
                    pconv = ckpt.tensor(psp + "conv1d.weight").reshape(hc_width, text_cfg["ple_conv_kernel_size"])
                    w.write_tensor(pp + "convolution", list(pconv.shape), "bf16", "contiguous_le_v1", bf16_bytes(pconv))
                    bind_whole(pp + "convolution", pp + "convolution")
                    del pk, pv, pkv

                # MoE Router + Shared score (packed [257, 2048] bf16, direct)
                mp = p + "moe/"
                msp = sp + "mlp."
                rs = torch.cat([ckpt.tensor(msp + "gate.weight"), ckpt.tensor(msp + "shared_expert_gate.weight")], dim=0)
                oid_rs = mp + "router_shared"
                w.write_tensor(oid_rs, list(rs.shape), "bf16", "contiguous_le_v1", bf16_bytes(rs), io_hint=_seq_hint(stage=stage))
                bind_slice(mp + "router", oid_rs, 0, n_experts * h)
                bind_slice(mp + "shared_score", oid_rs, n_experts * h, (n_experts + 1) * h)
                add_use(mp + "router", p + "ffn_input")
                add_use(mp + "shared_score", p + "ffn_input")

                # Shared expert (gguf_q8_0)
                sgu = torch.cat(
                    [ckpt.tensor(msp + "shared_expert.gate_proj.weight"), ckpt.tensor(msp + "shared_expert.up_proj.weight")],
                    dim=0,
                )
                oid_sgu = mp + "shared/gate_up"
                w.write_tensor(
                    oid_sgu,
                    list(sgu.shape),
                    "gguf_q8_0",
                    "gguf_blocks_v1",
                    quantize_q8_0_torch(sgu, device),
                    io_hint=_seq_hint(stage=stage),
                    align=HUGEPAGE_ALIGNMENT,
                )
                bind_slice(mp + "shared/gate", oid_sgu, 0, shared_inter * h)
                bind_slice(mp + "shared/up", oid_sgu, shared_inter * h, 2 * shared_inter * h)
                add_use(mp + "shared/gate", p + "ffn_input")
                add_use(mp + "shared/up", p + "ffn_input")

                sd = ckpt.tensor(msp + "shared_expert.down_proj.weight")
                w.write_tensor(
                    mp + "shared/down",
                    list(sd.shape),
                    "gguf_q8_0",
                    "gguf_blocks_v1",
                    quantize_q8_0_torch(sd, device),
                    io_hint=_seq_hint(stage=stage),
                )
                bind_whole(mp + "shared/down", mp + "shared/down")
                add_use(mp + "shared/down", mp + "shared/product")

                # Routed experts -> quantize to gguf_q4_k in TP=4 rank stripes [64 experts/rank],
                # stream to per-rank temp files so Stage 2 writes tp0 -> tp1 -> tp2 -> tp3 contiguously!
                gu_all = ckpt.tensor(msp + "experts.gate_up_proj")  # [256, 1024, 2048]
                dn_all = ckpt.tensor(msp + "experts.down_proj")     # [256, 2048, 512]
                elem_g = moe_inter * h
                elem_d = h * moe_inter
                for r in range(tp_ranks):
                    e0 = r * experts_per_rank
                    e1 = e0 + experts_per_rank
                    g_stripe = gu_all[e0:e1, :moe_inter, :].reshape(experts_per_rank * moe_inter, h)
                    u_stripe = gu_all[e0:e1, moe_inter:, :].reshape(experts_per_rank * moe_inter, h)
                    d_stripe = dn_all[e0:e1].reshape(experts_per_rank * h, moe_inter)

                    for proj_name, mat, elem_e in (
                        ("gate", g_stripe, elem_g),
                        ("up", u_stripe, elem_g),
                        ("down", d_stripe, elem_d),
                    ):
                        qbytes = quantize_q4_k_torch(mat, device)
                        oid = f"l{layer_i:02d}_tp{r}_exp_{proj_name}"
                        tp_fds[r].write(qbytes)
                        tp_records[r].append(
                            (oid, list(mat.shape), "gguf_q4_k", stage, r, len(qbytes), "")
                        )
                        for local_e in range(experts_per_rank):
                            e_idx = e0 + local_e
                            ep = f"{mp}experts/{e_idx}/"
                            bind_slice(ep + proj_name, oid, local_e * elem_e, (local_e + 1) * elem_e)
                            add_use(ep + proj_name, (p + "ffn_input") if proj_name != "down" else (ep + "product"))
                del gu_all, dn_all
                if (layer_i + 1) % 5 == 0 or layer_i == n_layers - 1:
                    print(
                        f"[text] quantized layer {layer_i + 1}/{n_layers} ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

            # Flush & close temp rank files, then append tp_rank 0 -> 1 -> 2 -> 3 contiguously (2 MiB aligned)!
            for f in tp_fds:
                f.close()
            tp_fds.clear()

            expert_q4k_bytes = (moe_inter * h // 256) * 144  # 589,824 B per expert
            for r in range(tp_ranks):
                print(
                    f"[text] appending contiguous TP rank {r} expert block (40 layers, 2 MiB aligned)...",
                    flush=True,
                )
                with open(tp_tmp_paths[r], "rb") as rf:
                    for oid, shape, fmt, stage, rank, blen, _ in tp_records[r]:
                        def _stream_exact(fh=rf, total=blen):
                            rem = total
                            while rem > 0:
                                chunk = fh.read(min(rem, 16 * 1024 * 1024))
                                if not chunk:
                                    raise EOFError(f"short read from temp stripe for {oid}")
                                rem -= len(chunk)
                                yield chunk

                        w.write_tensor(
                            oid,
                            shape,
                            fmt,
                            "gguf_blocks_v1",
                            _stream_exact(),
                            logical_bytes=blen,
                            io_hint=_expert_hint(stage, rank, expert_q4k_bytes),
                            align=HUGEPAGE_ALIGNMENT,
                        )
                tp_tmp_paths[r].unlink(missing_ok=True)

            stats = w.finish(
                components={
                    "text": {"config": text_cfg, "resources": text_res_map},
                    "ngram": {"config": ngram_cfg},
                },
                bindings=bindings,
                uses=uses,
                derived_views=derived_views,
                metadata={
                    "name": "jumping-omni-qwen4-35b-a3b-uncensored-v4-text",
                    "topology_order": "bootstrap->dense_by_layer->experts_by_tp4_rank",
                },
            )
    finally:
        for f in tp_fds:
            f.close()
        for p in tp_tmp_paths:
            p.unlink(missing_ok=True)

    print(
        f"[text] DONE in {time.monotonic() - t0:.1f}s: file={stats['file_bytes']/2**30:.3f} GiB, "
        f"dir={stats['directory_stored_bytes']/1024:.1f} KiB Zstd "
        f"(raw {stats['directory_uncompressed_bytes']/1024:.1f} KiB), "
        f"binding_banks={stats['binding_banks']}, use_banks={stats['use_banks']}, "
        f"derived_views={stats['derived_views']}",
        flush=True,
    )
    return stats, text_cfg, ngram_cfg


def patch_text_ngram_digest_in_place(text_path: Path, table_sha256: str) -> None:
    """Update ngram.config.table_sha256 inside the reserved 2 MiB v4 header in milliseconds."""
    with Artifact(text_path) as art:
        assert art.format_version == 4
        raw_dir = art.directory.to_json()
        raw_dir["components"]["ngram"]["config"]["table_sha256"] = table_sha256
        # Re-compact to keep exact bank form
        from tools.artifact.schema import compact_bindings_and_uses
        rem_b, b_banks, rem_u, u_banks = compact_bindings_and_uses(
            raw_dir["bindings"], raw_dir["uses"]
        )
        raw_dir["bindings"] = rem_b
        raw_dir["uses"] = rem_u
        if b_banks:
            raw_dir["binding_banks"] = b_banks
        if u_banks:
            raw_dir["use_banks"] = u_banks
        parse_directory(raw_dir, entry_name=text_path.name)
        raw_json = encode_directory(raw_dir)
        dir_xxh3 = xxh3_64bits(raw_json)
        stored_dir = compress_block("zstd", raw_json, level=9)
        payload_offset = art.payload_offset
        payload_alignment = art.payload_alignment
        artifact_id = art.artifact_id

    if HEADER_V4.size + len(stored_dir) > payload_offset:
        raise RuntimeError("patched directory exceeds reserved header")
    flags = V4_FLAG_HAS_CHECKSUMS | V4_FLAG_DIRECTORY_ZSTD | V4_FLAG_PAYLOAD_ALIGN_2M
    header = HEADER_V4.pack(
        MAGIC_V4,
        flags,
        HEADER_V4.size,
        artifact_id,
        len(stored_dir),
        len(raw_json),
        payload_offset,
        payload_alignment,
        dir_xxh3,
        0,
    )
    with open(text_path, "r+b") as f:
        f.seek(0)
        f.write(header)
        f.write(stored_dir)
        pad = payload_offset - HEADER_V4.size - len(stored_dir)
        if pad > 0:
            f.write(b"\x00" * min(pad, 65536))
        f.flush()
        os.fsync(f.fileno())
    print(f"[text] patched ngram.table_sha256={table_sha256[:16]}... in-place ({len(stored_dir)} B Zstd dir)", flush=True)


# ---------------------------------------------------------------------------
# 2. Tiered Mixed-Precision PLE builder (Q8_0 hot + IQ4_NL cold, 4 KiB block-packed)
# ---------------------------------------------------------------------------


def collect_profile_corpora() -> list[Path]:
    """Gather diverse English, Chinese, and Code corpora on the host for n-gram frequency profiling."""
    candidates: list[Path] = []
    for p in (
        Path("/public/llm/models/qwen/ninfer-qwen3.8-27b/imatrix/coder390-imatrix-calibration.txt"),
        Path("/public/llm/models/calib.txt"),
        Path("/public/llm/models/qwen/jumping-omni-qwen4-35b-a3b-uncensored/README.md"),
        Path("/public/llm/models/qwen/jumping-omni-qwen4-35b-a3b-uncensored/llms.txt"),
        Path("/public/src/ninfer-t10/README.md"),
    ):
        if p.is_file():
            candidates.append(p)
    # Also add repo docs & C++/Python source files for rich code/tech coverage
    for sub in ("docs", "tools/artifact", "tools/convert", "src/artifact", "src/models/qwen4_exp"):
        d = Path("/public/src/ninfer-t10") / sub
        if d.is_dir():
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and fp.suffix in (".md", ".py", ".cpp", ".h", ".cu", ".txt") and fp.stat().st_size > 100:
                    candidates.append(fp)
    return candidates


def run_ngram_profiler(
    text_path: Path, profile_out: Path, corpora: list[Path], max_rows: int
) -> tuple[np.ndarray, int]:
    """Run build/apps/ninfer-ngram-profile on text_path and return (hot_rows_u32_by_freq, tokens)."""
    profiler_bin = Path("/public/src/ninfer-t10/build/apps/ninfer-ngram-profile")
    cmd = [str(profiler_bin), str(text_path), "--out", str(profile_out), "--max-rows", str(max_rows)]
    cmd.extend(str(c) for c in corpora)
    print(f"[ple] profiling n-gram hot rows over {len(corpora)} corpus files...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    raw = profile_out.read_bytes()
    assert raw[:8] == b"NFNGHOT1", "bad profile magic"
    table_rows, fingerprint, tokens, count = struct.unpack("<4Q", raw[8:40])
    rows = np.frombuffer(raw[40:], dtype=np.uint32).copy()
    assert len(rows) == count
    print(
        f"[ple] profiled {tokens:,} tokens -> {count:,} unique hot rows (table_rows={table_rows:,})",
        flush=True,
    )
    return rows, int(tokens)


def build_ple_tiered_v4(
    ckpt: HfCheckpoint,
    text_path: Path,
    out_path: Path,
    ngram_cfg: dict,
    device: torch.device,
    *,
    work_dir: Path,
    target_hot_rows: int = 8_000_000,
) -> tuple[dict, str]:
    t0 = time.monotonic()
    total_rows = int(ngram_cfg["rows"])
    row_width = int(ngram_cfg["row_width"])
    assert row_width == 128
    hot_row_bytes = 136    # gguf_q8_0 (4 * 34)
    cold_row_bytes = 72    # gguf_iq4_nl (4 * 18)
    block_bytes = 4096
    hot_rpb = block_bytes // hot_row_bytes    # 30
    cold_rpb = block_bytes // cold_row_bytes  # 56

    # 1. Profile hot rows from real corpora using C++ ninfer-ngram-profile
    corpora = collect_profile_corpora()
    profile_path = work_dir / ".ple_profile.bin"
    hot_rows_freq, profiled_tokens = run_ngram_profiler(
        text_path, profile_path, corpora, max_rows=target_hot_rows
    )
    profile_path.unlink(missing_ok=True)
    hot_rows = int(len(hot_rows_freq))
    cold_rows = total_rows - hot_rows
    assert 0 < hot_rows < total_rows

    # 2. Build hot_bitmap (uint8[ceil(total_rows/8)]) and hot_perm (uint32[hot_rows])
    #    and an O(1) lookup mapping hot logical row -> physical slot in table_hot!
    print(
        f"[ple] building hot_bitmap & hot_perm: hot={hot_rows:,} ({100.0*hot_rows/total_rows:.2f}% Q8_0), "
        f"cold={cold_rows:,} (IQ4_NL)...",
        flush=True,
    )
    # Sort hot_rows_freq ascending -> order[bitmap_rank] = freq_rank (= physical slot in table_hot)!
    hot_order = np.argsort(hot_rows_freq)
    hot_sorted = hot_rows_freq[hot_order]
    hot_perm = hot_order.astype(np.uint32)
    del hot_rows_freq, hot_order

    # Build LSB-first bitset matching C++ (word = r >> 6, bit = r & 63)
    bitmap_bytes_len = ((total_rows + 63) // 64) * 8
    bitmap_u8 = np.zeros(bitmap_bytes_len, dtype=np.uint8)
    np.bitwise_or.at(bitmap_u8, (hot_sorted >> 3).astype(np.int64), (1 << (hot_sorted & 7)).astype(np.uint8))

    # 3. Allocate temp files for table_hot (4 KiB block-packed) & table_cold (4 KiB block-packed)
    hot_blocks = (hot_rows + hot_rpb - 1) // hot_rpb
    cold_blocks = (cold_rows + cold_rpb - 1) // cold_rpb
    hot_total_bytes = hot_blocks * block_bytes
    cold_total_bytes = cold_blocks * block_bytes
    print(
        f"[ple] tiered layout: table_hot={hot_total_bytes/2**30:.3f} GiB ({hot_blocks:,} x 4KiB pages), "
        f"table_cold={cold_total_bytes/2**30:.3f} GiB ({cold_blocks:,} x 4KiB pages), "
        f"total={(hot_total_bytes+cold_total_bytes)/2**30:.3f} GiB vs 20.266 GiB flat Q8_0",
        flush=True,
    )

    # Keep table_hot in a host bytearray (~0.5–1.0 GiB) for zero-seek vectorized scatter by freq rank!
    hot_buf = bytearray(hot_total_bytes)
    hot_2d = np.frombuffer(hot_buf, dtype=np.uint8).reshape(hot_blocks, block_bytes)
    hot_3d = hot_2d[:, : hot_rpb * hot_row_bytes].reshape(hot_blocks, hot_rpb, hot_row_bytes)
    cold_tmp = work_dir / ".ple_cold.bin"
    iq4 = Iq4NlQuantizer(device)

    # Stream all 128 BF16 shards (shard_0 .. shard_127) in exact logical row order!
    shard_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    n_shards = 128
    hot_cursor = 0
    cold_page = bytearray(block_bytes)
    cold_in_page = 0
    cold_pages_written = 0
    row_base = 0

    with open(cold_tmp, "wb") as cf:
        for s_idx in range(n_shards):
            w_shard = ckpt.tensor(f"{shard_prefix}{s_idx}.weight")  # [1250028, 128] BF16
            s_rows = int(w_shard.shape[0])
            row_end = row_base + s_rows

            # Find slice of hot_sorted falling in [row_base, row_end)
            h_lo = hot_cursor
            h_hi = int(np.searchsorted(hot_sorted, row_end, side="left"))
            hot_cursor = h_hi

            local_hot = (hot_sorted[h_lo:h_hi] - row_base).astype(np.int64)
            is_hot = np.zeros(s_rows, dtype=bool)
            if len(local_hot) > 0:
                is_hot[local_hot] = True

                # Quantize hot rows of this shard on GPU to gguf_q8_0 & scatter into hot_buf by hot_perm!
                hot_t = w_shard[torch.from_numpy(local_hot)]
                q8_bytes = quantize_q8_0_torch(hot_t, device, row_chunk=65536)
                q8_arr = np.frombuffer(q8_bytes, dtype=np.uint8).reshape(len(local_hot), hot_row_bytes)
                phys_slots = hot_perm[h_lo:h_hi]
                # Scatter each hot row into its exact 4 KiB page slot (blk*4096 + slot*136) in 1 C call!
                blks = (phys_slots // hot_rpb).astype(np.int64)
                slots = (phys_slots % hot_rpb).astype(np.int64)
                hot_3d[blks, slots] = q8_arr

            # Quantize cold rows of this shard on GPU in 200k-row chunks to gguf_iq4_nl & pack 56/4KiB page
            local_cold = np.flatnonzero(~is_hot)
            cold_batch = 200_000
            for c0 in range(0, len(local_cold), cold_batch):
                c_idx = local_cold[c0 : c0 + cold_batch]
                cold_t = w_shard[torch.from_numpy(c_idx)]
                iq4_arr = iq4.quantize_chunk(cold_t)  # [M, 72] uint8
                pos = 0
                m = iq4_arr.shape[0]
                # Fill partial cold_page if needed
                if cold_in_page > 0:
                    take = min(cold_rpb - cold_in_page, m)
                    off_p = cold_in_page * cold_row_bytes
                    cold_page[off_p : off_p + take * cold_row_bytes] = iq4_arr[:take].tobytes()
                    cold_in_page += take
                    pos += take
                    if cold_in_page == cold_rpb:
                        cf.write(cold_page)
                        cold_pages_written += 1
                        cold_page[:] = b"\x00" * block_bytes
                        cold_in_page = 0
                # Bulk-pack complete 56-row 4 KiB pages with vectorized numpy!
                rem = m - pos
                full_pages = rem // cold_rpb
                if full_pages > 0:
                    end_pos = pos + full_pages * cold_rpb
                    page_mat = np.zeros((full_pages, block_bytes), dtype=np.uint8)
                    page_mat[:, : cold_rpb * cold_row_bytes] = iq4_arr[pos:end_pos].reshape(
                        full_pages, cold_rpb * cold_row_bytes
                    )
                    cf.write(page_mat.tobytes())
                    cold_pages_written += full_pages
                    pos = end_pos
                # Store trailing partial rows
                if pos < m:
                    tail = m - pos
                    cold_page[: tail * cold_row_bytes] = iq4_arr[pos:m].tobytes()
                    cold_in_page = tail

            row_base = row_end
            del w_shard
            if (s_idx + 1) % 16 == 0 or s_idx == n_shards - 1:
                print(
                    f"[ple] quantized shard {s_idx + 1}/{n_shards} ({row_base:,}/{total_rows:,} rows, "
                    f"{time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        if cold_in_page > 0:
            cf.write(cold_page)
            cold_pages_written += 1

    assert row_base == total_rows, f"row count mismatch {row_base} != {total_rows}"
    assert hot_cursor == hot_rows
    assert cold_pages_written == cold_blocks, f"{cold_pages_written} != {cold_blocks}"

    # Compute SHA-256 of hot & cold tiers for table_sha256
    sha_hot = hashlib.sha256(hot_buf).hexdigest()
    sha_cold_h = hashlib.sha256()
    with open(cold_tmp, "rb") as cf:
        while True:
            b = cf.read(32 * 1024 * 1024)
            if not b:
                break
            sha_cold_h.update(b)
    sha_cold = sha_cold_h.hexdigest()
    table_sha256 = hashlib.sha256((sha_hot + sha_cold).encode("ascii")).hexdigest()

    rand_hint = {
        "access_pattern": "random_row",
        "sector_alignment": 4096,
        "read_unit_bytes": 4096,
        "recommended_queue_depth": 64,
        "gds_eligible": False,
        "prefer_direct": False,
    }

    ple_cfg = dict(ngram_cfg)
    ple_cfg.update(
        {
            "format": "gguf_q8_0",
            "table_sha256": table_sha256,
            "storage_mode": "tiered_v1",
            "hot_rows": hot_rows,
            "hot_format": "gguf_q8_0",
            "cold_format": "gguf_iq4_nl",
            "hot_block_bytes": block_bytes,
            "cold_block_bytes": block_bytes,
            "hot_table_sha256": sha_hot,
            "cold_table_sha256": sha_cold,
        }
    )

    try:
        with ArtifactV4Writer(out_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
            # Release numpy buffer views before streaming & freeing hot_buf.
            del hot_3d, hot_2d
            # Place table_hot FIRST at payload offset 0 (2 MiB aligned) for maximum OS page cache locality!
            w.write_resource(
                "ngram/table_hot",
                hot_buf,
                io_hint=rand_hint,
                align=HUGEPAGE_ALIGNMENT,
            )
            del hot_buf

            def _stream_cold():
                with open(cold_tmp, "rb") as cf:
                    while True:
                        chunk = cf.read(32 * 1024 * 1024)
                        if not chunk:
                            break
                        yield chunk

            w.write_resource(
                "ngram/table_cold",
                _stream_cold(),
                logical_bytes=cold_total_bytes,
                io_hint=rand_hint,
                align=HUGEPAGE_ALIGNMENT,
            )
            w.write_resource(
                "ngram/hot_bitmap",
                bitmap_u8.tobytes(),
                compression="zstd",
                chunk_bytes=262144,
                compression_level=6,
                io_hint=_cold_hint(),
                align=PAYLOAD_ALIGNMENT,
            )
            w.write_resource(
                "ngram/hot_perm",
                hot_perm.tobytes(),
                compression="zstd",
                chunk_bytes=262144,
                compression_level=6,
                io_hint=_cold_hint(),
                align=PAYLOAD_ALIGNMENT,
            )
            stats = w.finish(
                components={
                    "ngram": {
                        "config": ple_cfg,
                        "resources": {
                            "table_hot": "ngram/table_hot",
                            "table_cold": "ngram/table_cold",
                            "hot_bitmap": "ngram/hot_bitmap",
                            "hot_perm": "ngram/hot_perm",
                        },
                    }
                },
                bindings={},
                uses=[],
                metadata={
                    "name": "jumping-omni-qwen4-35b-a3b-uncensored-v4-ple-tiered",
                    "profiled_tokens": profiled_tokens,
                    "hot_rows": hot_rows,
                    "cold_rows": cold_rows,
                },
            )
    finally:
        cold_tmp.unlink(missing_ok=True)

    print(
        f"[ple] DONE in {time.monotonic() - t0:.1f}s: file={stats['file_bytes']/2**30:.3f} GiB "
        f"(vs 20.266 GiB flat Q8_0, saved {100.0*(1.0 - stats['file_bytes']/(20.266*2**30)):.1f}%), "
        f"dir={stats['directory_stored_bytes']} B",
        flush=True,
    )
    return stats, table_sha256


# ---------------------------------------------------------------------------
# 3. Vision overlay builder (seekable Zstd BF16 + SM75 FP16 derived views)
# ---------------------------------------------------------------------------


def build_vision_v4(ckpt: HfCheckpoint, text_cfg: dict, out_path: Path) -> dict:
    t0 = time.monotonic()
    vis_cfg = qwen3_5.vision_config(ckpt.config, text_cfg)
    proc_cfg = json.loads((ckpt.root / "processor_config.json").read_text(encoding="utf-8"))
    preproc_bytes = (json.dumps(proc_cfg["image_processor"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    video_bytes = (json.dumps(proc_cfg["video_processor"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    h = vis_cfg["hidden_size"]
    inter = vis_cfg["intermediate_size"]
    depth = vis_cfg["depth"]
    out_h = text_cfg["hidden_size"]
    merger_w = h * (vis_cfg["spatial_merge_size"] ** 2)  # 4608

    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    derived_views: list[dict] = []
    raw_total = 0
    stored_total = 0

    with ArtifactV4Writer(out_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
        def write_bf16_proj(obj_id: str, t: torch.Tensor, *, with_sm75_fp16: bool = True) -> None:
            nonlocal raw_total, stored_total
            b = bf16_bytes(t)
            raw_total += len(b)
            rec = w.write_tensor(
                obj_id,
                list(t.shape),
                "bf16",
                "contiguous_le_v1",
                b,
                compression="zstd",
                chunk_bytes=262144,
                compression_level=3,
                io_hint=_cold_hint(),
                align=PAYLOAD_ALIGNMENT,
            )
            stored_total += rec["compression"]["stored_bytes"] if "compression" in rec else rec["bytes"]
            if with_sm75_fp16 and t.ndim == 2:
                f16_b = try_fp16_bytes(t)
                if f16_b is not None:
                    dv_id = obj_id + "__sm75_fp16"
                    w.write_tensor(
                        dv_id,
                        list(t.shape),
                        "fp16",
                        "contiguous_le_v1",
                        f16_b,
                        compression="zstd",
                        chunk_bytes=262144,
                        compression_level=3,
                        io_hint=_cold_hint(),
                        align=PAYLOAD_ALIGNMENT,
                    )
                    derived_views.append(
                        {
                            "source_object": obj_id,
                            "object": dv_id,
                            "target_arch": "sm75",
                            "usage": "fp16_mma",
                        }
                    )

        w.write_resource("resource/vision/preprocessor_config.json", preproc_bytes, compression="zstd", io_hint=_cold_hint())
        w.write_resource("resource/vision/video_preprocessor_config.json", video_bytes, compression="zstd", io_hint=_cold_hint())

        pe = ckpt.tensor("model.visual.patch_embed.proj.weight").reshape(h, -1)
        write_bf16_proj("vision/patch_embedding", pe)
        bindings["vision/patch_embedding"] = {"object": "vision/patch_embedding"}
        uses.append({"parameter": "vision/patch_embedding", "input": "vision/patch_input", "activation_policy": "A16Only"})

        write_bf16_proj("vision/patch_embedding_bias", ckpt.tensor("model.visual.patch_embed.proj.bias"), with_sm75_fp16=False)
        bindings["vision/patch_embedding_bias"] = {"object": "vision/patch_embedding_bias"}

        write_bf16_proj("vision/position_embedding", ckpt.tensor("model.visual.pos_embed.weight"), with_sm75_fp16=False)
        bindings["vision/position_embedding"] = {"object": "vision/position_embedding"}

        for i in range(depth):
            p = f"vision/layers/{i}/"
            sp = f"model.visual.blocks.{i}."
            for norm in ("norm1", "norm2"):
                for suf in ("weight", "bias"):
                    oid = f"{p}{norm}_{suf}"
                    write_bf16_proj(oid, ckpt.tensor(f"{sp}{norm}.{suf}"), with_sm75_fp16=False)
                    bindings[oid] = {"object": oid}

            qkv_w = ckpt.tensor(sp + "attn.qkv.weight")  # [3456, 1152]
            oid_qkv = p + "attention/qkv"
            write_bf16_proj(oid_qkv, qkv_w)
            qkv_b = ckpt.tensor(sp + "attn.qkv.bias")    # [3456]
            oid_qkvb = p + "attention/qkv_bias"
            write_bf16_proj(oid_qkvb, qkv_b, with_sm75_fp16=False)
            for idx_r, role in enumerate(("query", "key", "value")):
                bindings[p + "attention/" + role] = {
                    "parts": [{"object": oid_qkv, "range": [idx_r * h * h, (idx_r + 1) * h * h]}]
                }
                bindings[p + "attention/" + role + "_bias"] = {
                    "parts": [{"object": oid_qkvb, "range": [idx_r * h, (idx_r + 1) * h]}]
                }
                uses.append({"parameter": p + "attention/" + role, "input": p + "attention_input", "activation_policy": "A16Only"})

            write_bf16_proj(p + "attention/output", ckpt.tensor(sp + "attn.proj.weight"))
            bindings[p + "attention/output"] = {"object": p + "attention/output"}
            uses.append({"parameter": p + "attention/output", "input": p + "attention_output", "activation_policy": "A16Only"})
            write_bf16_proj(p + "attention/output_bias", ckpt.tensor(sp + "attn.proj.bias"), with_sm75_fp16=False)
            bindings[p + "attention/output_bias"] = {"object": p + "attention/output_bias"}

            write_bf16_proj(p + "mlp/fc1", ckpt.tensor(sp + "mlp.linear_fc1.weight"))
            bindings[p + "mlp/fc1"] = {"object": p + "mlp/fc1"}
            uses.append({"parameter": p + "mlp/fc1", "input": p + "mlp_input", "activation_policy": "A16Only"})
            write_bf16_proj(p + "mlp/fc1_bias", ckpt.tensor(sp + "mlp.linear_fc1.bias"), with_sm75_fp16=False)
            bindings[p + "mlp/fc1_bias"] = {"object": p + "mlp/fc1_bias"}

            write_bf16_proj(p + "mlp/fc2", ckpt.tensor(sp + "mlp.linear_fc2.weight"))
            bindings[p + "mlp/fc2"] = {"object": p + "mlp/fc2"}
            uses.append({"parameter": p + "mlp/fc2", "input": p + "mlp_activation", "activation_policy": "A16Only"})
            write_bf16_proj(p + "mlp/fc2_bias", ckpt.tensor(sp + "mlp.linear_fc2.bias"), with_sm75_fp16=False)
            bindings[p + "mlp/fc2_bias"] = {"object": p + "mlp/fc2_bias"}

        # Merger
        for suf in ("weight", "bias"):
            oid = f"vision/merger/norm_{suf}"
            write_bf16_proj(oid, ckpt.tensor(f"model.visual.merger.norm.{suf}"), with_sm75_fp16=False)
            bindings[oid] = {"object": oid}
        for role, field, inp in (
            ("fc1", "linear_fc1", "vision/merger/input"),
            ("fc2", "linear_fc2", "vision/merger/activation"),
        ):
            oid = f"vision/merger/{role}"
            write_bf16_proj(oid, ckpt.tensor(f"model.visual.merger.{field}.weight"))
            bindings[oid] = {"object": oid}
            uses.append({"parameter": oid, "input": inp, "activation_policy": "A16Only"})
            write_bf16_proj(oid + "_bias", ckpt.tensor(f"model.visual.merger.{field}.bias"), with_sm75_fp16=False)
            bindings[oid + "_bias"] = {"object": oid + "_bias"}

        stats = w.finish(
            components={
                "vision": {
                    "target": "text",
                    "config": vis_cfg,
                    "resources": {
                        "preprocessor_config.json": "resource/vision/preprocessor_config.json",
                        "video_preprocessor_config.json": "resource/vision/video_preprocessor_config.json",
                    },
                }
            },
            bindings=bindings,
            uses=uses,
            derived_views=derived_views,
            metadata={"name": "jumping-omni-qwen4-35b-a3b-uncensored-v4-vision", "overlay": True},
        )
    print(
        f"[vision] DONE in {time.monotonic() - t0:.1f}s: file={stats['file_bytes']/2**20:.1f} MiB "
        f"(primary BF16 Zstd {stored_total/2**20:.1f}/{raw_total/2**20:.1f} MiB, "
        f"derived_views={stats['derived_views']}, dir={stats['directory_stored_bytes']/1024:.1f} KiB)",
        flush=True,
    )
    return stats


# ---------------------------------------------------------------------------
# 4. MTP Draft overlay builder (TP=4 striped Q8_0 experts + SM75 FP16 indexer)
# ---------------------------------------------------------------------------


def build_draft_v4(
    ckpt: HfCheckpoint, text_cfg: dict, out_path: Path, device: torch.device, *, tp_ranks: int = 4
) -> dict:
    t0 = time.monotonic()
    mtp_cfg = qwen4_exp.mtp_config(ckpt.config)
    h = text_cfg["hidden_size"]
    hc_width = text_cfg["hc_count"] * h
    nh = text_cfg["num_attention_heads"]
    nkv = text_cfg["num_key_value_heads"]
    hd = text_cfg["head_dim"]
    q_rows, kv_rows = nh * hd, nkv * hd
    n_experts = mtp_cfg["num_experts"]
    moe_inter = text_cfg["moe_intermediate_size"]
    shared_inter = text_cfg["shared_expert_intermediate_size"]
    experts_per_rank = n_experts // tp_ranks

    bindings: dict[str, dict] = {}
    uses: list[dict] = []
    derived_views: list[dict] = []

    with ArtifactV4Writer(out_path, payload_alignment=HUGEPAGE_ALIGNMENT) as w:
        def bind_whole(param: str, oid: str) -> None:
            bindings[param] = {"object": oid}

        def bind_slice(param: str, oid: str, begin: int, end: int) -> None:
            bindings[param] = {"parts": [{"object": oid, "range": [begin, end]}]}

        def add_use(param: str, inp: str) -> None:
            uses.append({"parameter": param, "input": inp, "activation_policy": _activation_policy_for(param)})

        # Stem norms + projections
        w.write_tensor("mtp/embedding_norm", [h], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor("mtp.pre_fc_norm_embedding.weight")))
        bind_whole("mtp/embedding_norm", "mtp/embedding_norm")
        w.write_tensor("mtp/hidden_norm", [hc_width], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor("mtp.pre_fc_norm_hidden.weight")))
        bind_whole("mtp/hidden_norm", "mtp/hidden_norm")
        for role, field, inp in (
            ("fc_embedding", "mtp.fc_embedding.weight", "mtp/embedding_normalized"),
            ("fc_hidden", "mtp.fc_hidden.weight", "mtp/hidden_normalized"),
        ):
            t = ckpt.tensor(field)
            oid = "mtp/" + role
            w.write_tensor(oid, list(t.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(t, device), io_hint=_seq_hint(stage=1))
            bind_whole(oid, oid)
            add_use(oid, inp)

        # Final mixer
        w.write_tensor("mtp/final_mixer/norm", [hc_width], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor("mtp.hyper_connection_mixer.hc_norm.weight")))
        bind_whole("mtp/final_mixer/norm", "mtp/final_mixer/norm")
        for role, field, inp in (
            ("down", "input_mix_weight_down.weight", "mtp/final_mixer/normalized"),
            ("up", "input_mix_weight_up.weight", "mtp/final_mixer/low"),
        ):
            t = ckpt.tensor("mtp.hyper_connection_mixer." + field)
            oid = f"mtp/final_mixer/{role}"
            w.write_tensor(oid, list(t.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(t, device), io_hint=_seq_hint(stage=1))
            bind_whole(oid, oid)
            add_use(oid, inp)

        # Layer 0 HCs
        p = "mtp/layer/"
        sp = "mtp.layers.0."
        for hc_name, hc_src in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
            hp = p + hc_name + "/"
            hsp = sp + hc_src + "."
            w.write_tensor(hp + "norm", [hc_width], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(hsp + "hc_norm.weight")))
            bind_whole(hp + "norm", hp + "norm")
            for role, field, inp in (
                ("down", "input_mix_weight_down.weight", hp + "normalized"),
                ("up", "input_mix_weight_up.weight", hp + "low"),
                ("inject", "block_inject_weight.weight", hp + "normalized"),
            ):
                t = ckpt.tensor(hsp + field)
                oid = hp + role
                w.write_tensor(oid, list(t.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(t, device), io_hint=_seq_hint(stage=1))
                bind_whole(oid, oid)
                add_use(oid, inp)

        # Attention + Indexer
        ap = p + "attention/"
        asp = sp + "self_attn."
        qp_raw = ckpt.tensor(asp + "q_proj.weight").reshape(nh, 2, hd, h)
        qg = torch.cat([qp_raw[:, 0].reshape(q_rows, h), qp_raw[:, 1].reshape(q_rows, h)], dim=0)
        w.write_tensor(ap + "q_gate", list(qg.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(qg, device), io_hint=_seq_hint(stage=1), align=HUGEPAGE_ALIGNMENT)
        bind_slice(ap + "query", ap + "q_gate", 0, q_rows * h)
        bind_slice(ap + "gate", ap + "q_gate", q_rows * h, 2 * q_rows * h)
        add_use(ap + "query", p + "mixer_input")
        add_use(ap + "gate", p + "mixer_input")

        kv = torch.cat([ckpt.tensor(asp + "k_proj.weight"), ckpt.tensor(asp + "v_proj.weight")], dim=0)
        w.write_tensor(ap + "kv", list(kv.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(kv, device), io_hint=_seq_hint(stage=1), align=HUGEPAGE_ALIGNMENT)
        bind_slice(ap + "key", ap + "kv", 0, kv_rows * h)
        bind_slice(ap + "value", ap + "kv", kv_rows * h, 2 * kv_rows * h)
        add_use(ap + "key", p + "mixer_input")
        add_use(ap + "value", p + "mixer_input")

        o_m = ckpt.tensor(asp + "o_proj.weight")
        w.write_tensor(ap + "output", list(o_m.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(o_m, device), io_hint=_seq_hint(stage=1), align=HUGEPAGE_ALIGNMENT)
        bind_whole(ap + "output", ap + "output")
        add_use(ap + "output", ap + "gated_output")

        w.write_tensor(ap + "query_norm", [hd], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(asp + "q_norm.weight")))
        bind_whole(ap + "query_norm", ap + "query_norm")
        w.write_tensor(ap + "key_norm", [hd], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(asp + "k_norm.weight")))
        bind_whole(ap + "key_norm", ap + "key_norm")

        ip = p + "indexer/"
        isp = asp + "indexer."
        iqk = ckpt.tensor(isp + "index_qk_proj.weight")
        iq_rows = text_cfg["indexer_n_heads"] * text_cfg["indexer_head_dim"]
        ik_rows = text_cfg["indexer_head_dim"]
        w.write_tensor(ip + "qk", list(iqk.shape), "bf16", "contiguous_le_v1", bf16_bytes(iqk), io_hint=_seq_hint(stage=1))
        fp16_b = try_fp16_bytes(iqk)
        if fp16_b is not None:
            dv_id = ip + "qk__sm75_fp16"
            w.write_tensor(dv_id, list(iqk.shape), "fp16", "contiguous_le_v1", fp16_b, io_hint=_seq_hint(stage=1))
            derived_views.append({"source_object": ip + "qk", "object": dv_id, "target_arch": "sm75", "usage": "fp16_mma"})
        bind_slice(ip + "query", ip + "qk", 0, iq_rows * h)
        bind_slice(ip + "key", ip + "qk", iq_rows * h, (iq_rows + ik_rows) * h)
        add_use(ip + "query", p + "mixer_input")
        add_use(ip + "key", p + "mixer_input")
        w.write_tensor(ip + "query_norm", [ik_rows], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(isp + "q_layernorm.weight")))
        bind_whole(ip + "query_norm", ip + "query_norm")
        w.write_tensor(ip + "key_norm", [ik_rows], "bf16", "contiguous_le_v1", bf16_bytes(ckpt.tensor(isp + "k_layernorm.weight")))
        bind_whole(ip + "key_norm", ip + "key_norm")

        # MoE router + shared + TP=4 striped Q8_0 routed experts
        mp = p + "moe/"
        msp = sp + "mlp."
        rs = torch.cat([ckpt.tensor(msp + "gate.weight"), ckpt.tensor(msp + "shared_expert_gate.weight")], dim=0)
        w.write_tensor(mp + "router_shared", list(rs.shape), "bf16", "contiguous_le_v1", bf16_bytes(rs), io_hint=_seq_hint(stage=1))
        bind_slice(mp + "router", mp + "router_shared", 0, n_experts * h)
        bind_slice(mp + "shared_score", mp + "router_shared", n_experts * h, (n_experts + 1) * h)
        add_use(mp + "router", p + "ffn_input")
        add_use(mp + "shared_score", p + "ffn_input")

        sgu = torch.cat([ckpt.tensor(msp + "shared_expert.gate_proj.weight"), ckpt.tensor(msp + "shared_expert.up_proj.weight")], dim=0)
        w.write_tensor(mp + "shared/gate_up", list(sgu.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(sgu, device), io_hint=_seq_hint(stage=1), align=HUGEPAGE_ALIGNMENT)
        bind_slice(mp + "shared/gate", mp + "shared/gate_up", 0, shared_inter * h)
        bind_slice(mp + "shared/up", mp + "shared/gate_up", shared_inter * h, 2 * shared_inter * h)
        add_use(mp + "shared/gate", p + "ffn_input")
        add_use(mp + "shared/up", p + "ffn_input")

        sd = ckpt.tensor(msp + "shared_expert.down_proj.weight")
        w.write_tensor(mp + "shared/down", list(sd.shape), "gguf_q8_0", "gguf_blocks_v1", quantize_q8_0_torch(sd, device), io_hint=_seq_hint(stage=1))
        bind_whole(mp + "shared/down", mp + "shared/down")
        add_use(mp + "shared/down", mp + "shared/product")

        gu_all = ckpt.tensor(msp + "experts.gate_up_proj")
        dn_all = ckpt.tensor(msp + "experts.down_proj")
        elem_g, elem_d = moe_inter * h, h * moe_inter
        exp_q8_bytes = (moe_inter * h // 32) * 34
        for r in range(tp_ranks):
            e0 = r * experts_per_rank
            e1 = e0 + experts_per_rank
            g_s = gu_all[e0:e1, :moe_inter, :].reshape(experts_per_rank * moe_inter, h)
            u_s = gu_all[e0:e1, moe_inter:, :].reshape(experts_per_rank * moe_inter, h)
            d_s = dn_all[e0:e1].reshape(experts_per_rank * h, moe_inter)
            for proj_name, mat, elem_e in (("gate", g_s, elem_g), ("up", u_s, elem_g), ("down", d_s, elem_d)):
                oid = f"mtp_tp{r}_exp_{proj_name}"
                w.write_tensor(
                    oid,
                    list(mat.shape),
                    "gguf_q8_0",
                    "gguf_blocks_v1",
                    quantize_q8_0_torch(mat, device),
                    io_hint=_expert_hint(1, r, exp_q8_bytes),
                    align=HUGEPAGE_ALIGNMENT,
                )
                for local_e in range(experts_per_rank):
                    e_idx = e0 + local_e
                    ep = f"{mp}experts/{e_idx}/"
                    bind_slice(ep + proj_name, oid, local_e * elem_e, (local_e + 1) * elem_e)
                    add_use(ep + proj_name, (p + "ffn_input") if proj_name != "down" else (ep + "product"))

        stats = w.finish(
            components={"mtp": {"target": "text", "config": mtp_cfg}},
            bindings=bindings,
            uses=uses,
            derived_views=derived_views,
            metadata={"name": "jumping-omni-qwen4-35b-a3b-uncensored-v4-draft", "overlay": True},
        )
    print(
        f"[draft] DONE in {time.monotonic() - t0:.1f}s: file={stats['file_bytes']/2**20:.1f} MiB, "
        f"dir={stats['directory_stored_bytes']/1024:.1f} KiB Zstd, "
        f"binding_banks={stats['binding_banks']}, use_banks={stats['use_banks']}, "
        f"derived_views={stats['derived_views']}",
        flush=True,
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--hf-dir",
        type=Path,
        default=Path("/public/llm/models/qwen/jumping-omni-qwen4-35b-a3b-uncensored"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/public/llm/models/qwen/ninfer-qwen4-35b-a3b"),
    )
    ap.add_argument(
        "--bundle-name",
        default="jumping-omni-qwen4-35b-a3b-uncensored",
    )
    ap.add_argument("--hot-rows", type=int, default=8_000_000)
    ap.add_argument("--tp-ranks", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    self_test_quantizers(device)
    if args.self_test_only:
        return 0

    t_all = time.monotonic()
    work_dir = args.out_dir / ".v4_convert_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt = HfCheckpoint(args.hf_dir)
    try:
        text_tmp = work_dir / f"{args.bundle_name}-v4-text.ninfer"
        ple_tmp = work_dir / f"{args.bundle_name}-v4-ple.ninfer"
        vis_tmp = work_dir / f"{args.bundle_name}-v4-vision.ninfer"
        draft_tmp = work_dir / f"{args.bundle_name}-v4-draft.ninfer"

        text_stats, text_cfg, ngram_cfg = build_text_v4(
            ckpt, text_tmp, device, work_dir=work_dir, tp_ranks=args.tp_ranks
        )
        ple_stats, table_sha256 = build_ple_tiered_v4(
            ckpt, text_tmp, ple_tmp, ngram_cfg, device, work_dir=work_dir, target_hot_rows=args.hot_rows
        )
        patch_text_ngram_digest_in_place(text_tmp, table_sha256)
        vis_stats = build_vision_v4(ckpt, text_cfg, vis_tmp)
        draft_stats = build_draft_v4(ckpt, text_cfg, draft_tmp, device, tp_ranks=args.tp_ranks)

        manifest_path = args.out_dir / f"{args.bundle_name}.ninfer-bundle"
        print(f"[bundle] packaging content-addressed blobs into {manifest_path}...", flush=True)
        manifest = create_bundle(
            manifest_path,
            {"text": text_tmp, "ple": ple_tmp, "vision": vis_tmp, "draft": draft_tmp},
            name=args.bundle_name,
            blobs_dir=args.out_dir / "blobs" / "sha256",
            move_blobs=True,
            metadata={
                "source_checkpoint": str(args.hf_dir),
                "format_version": 4,
                "optimizations": [
                    "directory_compaction_banks_zstd",
                    "tp4_topology_reorder_2mib_hugepage",
                    "ple_hot_clustered_tiered_q8_iq4_4k_blocks",
                    "sm75_fp16_mma_derived_views",
                    "content_addressed_bundle_xxh3_seekable_zstd",
                    "io_uring_gds_io_hints",
                ],
                "summary": {
                    "text": text_stats,
                    "ple": ple_stats,
                    "vision": vis_stats,
                    "draft": draft_stats,
                },
            },
        )
    finally:
        ckpt.close()
        try:
            work_dir.rmdir()
        except OSError:
            pass

    total_bytes = sum(c["bytes"] for c in manifest["components"].values())
    print("\n================ CONVERSION COMPLETE ================", flush=True)
    print(f"Bundle manifest : {manifest_path}", flush=True)
    print(f"Total bundle    : {total_bytes / 2**30:.3f} GiB (elapsed {time.monotonic() - t_all:.1f}s)", flush=True)
    for role, info in manifest["components"].items():
        print(f"  - {role:6s}: {info['bytes']/2**30:6.3f} GiB  sha256={info['sha256'][:16]}  xxh3={info['xxh3']}  path={info['path']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
