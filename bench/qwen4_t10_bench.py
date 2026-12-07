#!/usr/bin/env python3
"""Reproducible benchmark & correctness suite for Qwen4-35B-A3B on 4x Tesla T10."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


SENTENCES = [
    "The mountain trail wound past ancient cedars and granite boulders into a quiet valley.",
    "Careful instrumentation separates true kernel speedups from scheduling jitter and cache artifacts.",
    "Each pipeline stage processes a distinct batch while the peer interconnect streams activations.",
    "Quantized weights reduce memory traffic while tensor cores accelerate dense matrix products.",
    "Observing steady free memory under concurrent load prevents late allocation surprises.",
    "Deterministic greedy decoding preserves exact token parity across kernel implementations.",
    "Archival records indexed by position allow sparse attention to attend selectively over long spans.",
    "Balancing compute and transfer streams keeps every card busy throughout long prompt chunks.",
]


def make_text(target_chars: int, salt: str) -> str:
    parts = [f"[SALT:{salt}] "]
    cur = len(parts[0])
    idx = 0
    while cur < target_chars:
        s = f"({idx}) {SENTENCES[idx % len(SENTENCES)]} "
        parts.append(s)
        cur += len(s)
        idx += 1
    return "".join(parts)


def make_png_b64(width: int = 64, height: int = 64) -> str:
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend((220 if x < width // 2 else 40, 30, 30))
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # Check zombie state on Linux
    stat_p = f"/proc/{pid}/stat"
    if os.path.exists(stat_p):
        try:
            with open(stat_p, "r") as f:
                if ") Z " in f.read():
                    return False
        except OSError:
            pass
    return True


def wait_healthy(port: int, timeout: float, log_path: str = "", server_pid: int = 0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pid_alive(server_pid):
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    tail = ""
    if log_path and os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-30:])
    raise RuntimeError(f"Server on port {port} did not become healthy within {timeout}s.\n{tail}")


def stream_chat(port: int, key: str, model: str, messages: list, max_tokens: int, ignore_eos: bool = False) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    chunks = []
    usage = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0] or {}
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunks.append(piece)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end
    text = "".join(chunks)
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    ttft = t_first - t_start
    gen_dur = max(t_last - t_first, 1e-6)
    decode_tok_s = ((ct - 1) / gen_dur) if ct > 1 else (ct / max(t_end - t_first, 1e-6))
    prefill_tok_s = (pt - cached) / max(ttft, 1e-6) if pt > cached else 0.0
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "gen_s": round(t_end - t_first, 4),
        "total_s": round(t_end - t_start, 4),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_tok_s": round(decode_tok_s, 2),
        "finish_reason": finish_reason,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "preview": text[:120],
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
    }


def run_concurrent(fn_args: list[tuple]) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fn_args)) as pool:
        futs = [pool.submit(stream_chat, *args) for args in fn_args]
        res = [f.result() for f in futs]
    t1 = time.perf_counter()
    sum_pt = sum(r["prompt_tokens"] - r["cached_tokens"] for r in res)
    sum_ct = sum(r["completion_tokens"] for r in res)
    max_first = max(r["t_first"] for r in res)
    min_first = min(r["t_first"] for r in res)
    max_end = max(r["t_end"] for r in res)
    # Overlap decode window from max(t_first) or mean(t_first) to max(t_end)
    agg_prefill = sum_pt / max(max_first - t0, 1e-6)
    agg_decode_wall = sum(max(r["completion_tokens"] - 1, 0) for r in res) / max(max_end - min_first, 1e-6)
    sum_lane_decode = sum(r["decode_tok_s"] for r in res)
    return {
        "lanes": res,
        "wall_s": round(t1 - t0, 4),
        "worst_ttft_s": round(max(r["ttft_s"] for r in res), 4),
        "mean_ttft_s": round(sum(r["ttft_s"] for r in res) / len(res), 4),
        "agg_prefill_tok_s": round(agg_prefill, 1),
        "sum_lane_decode_tok_s": round(sum_lane_decode, 2),
        "wall_decode_tok_s": round(agg_decode_wall, 2),
        "mean_lane_decode_tok_s": round(sum_lane_decode / len(res), 2),
    }


def parse_serve_log(log_path: str) -> dict:
    info = {"devices": [], "capacity": None, "warnings": []}
    if not log_path or not os.path.exists(log_path):
        return info
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if "capacity |" in s:
                info["capacity"] = s.split("capacity |", 1)[1].strip()
            elif re.search(r"device \d+ \|", s):
                info["devices"].append(s.split("INFO", 1)[-1].strip())
            elif "WARN" in s and "device profile" in s:
                info["warnings"].append(s)
    return info


def parse_vram_csv(csv_path: str) -> dict:
    if not csv_path or not os.path.exists(csv_path):
        return {}
    mins = {}
    maxs = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                idx = int(row[0].strip())
                used = int(row[1].strip())
                free = int(row[2].strip())
            except ValueError:
                continue
            mins[idx] = min(mins.get(idx, free), free)
            maxs[idx] = max(maxs.get(idx, used), used)
    return {
        "min_free_mib": mins,
        "max_used_mib": maxs,
        "overall_min_free_mib": min(mins.values()) if mins else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--key", default="devTokenQWE123zxc123")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve-log", default="")
    ap.add_argument("--vram-csv", default="")
    ap.add_argument("--niah-chars", type=int, default=256000)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-niah", action="store_true")
    ap.add_argument("--server-pid", type=int, default=0)
    args = ap.parse_args()

    wait_healthy(args.port, 600, args.serve_log, args.server_pid)

    # Warmup
    _ = stream_chat(
        args.port, args.key, args.model,
        [{"role": "user", "content": "Reply with OK only."}],
        max_tokens=8, ignore_eos=False,
    )

    run_salt = f"{int(time.time())}"
    results = {"arm": args.arm, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1. C1 Decode 256 tokens (fixed prompt for deterministic hash across arms)
    c1_dec = stream_chat(
        args.port, args.key, args.model,
        [{"role": "user", "content": "Write a detailed, systematic technical essay explaining how pipelined execution overlaps memory transfers and matrix multiplications across multiple GPUs."}],
        max_tokens=256, ignore_eos=True,
    )
    results["c1_decode_256"] = {k: v for k, v in c1_dec.items() if k not in ("t_start", "t_first", "t_end")}
    print(f"[{args.arm}] C1 decode 256: {c1_dec['decode_tok_s']} tok/s (ttft={c1_dec['ttft_s']}s, sha={c1_dec['sha256']})", flush=True)

    # 2. C4 Concurrent Decode 256 tokens
    c4_prompts = [
        [{"role": "user", "content": f"Lane {i}: Provide a comprehensive step-by-step analysis of distributed cache coherence and tensor parallelism trade-offs in transformer inference."}]
        for i in range(4)
    ]
    c4_dec = run_concurrent([(args.port, args.key, args.model, p, 256, True) for p in c4_prompts])
    for l in c4_dec["lanes"]:
        for k in ("t_start", "t_first", "t_end"):
            l.pop(k, None)
    results["c4_decode_256"] = c4_dec
    print(f"[{args.arm}] C4 decode 256: mean_lane={c4_dec['mean_lane_decode_tok_s']} tok/s, sum_lanes={c4_dec['sum_lane_decode_tok_s']} tok/s, wall_agg={c4_dec['wall_decode_tok_s']} tok/s", flush=True)

    # 3. C1 Cold Prefill 16K (~68000 chars -> ~16K tokens)
    p16k = make_text(68000, f"{run_salt}-c1-16k") + "\nSummarize the main theme in one short sentence."
    c1_16k = stream_chat(
        args.port, args.key, args.model,
        [{"role": "user", "content": p16k}],
        max_tokens=64, ignore_eos=True,
    )
    results["c1_prefill_16k"] = {k: v for k, v in c1_16k.items() if k not in ("t_start", "t_first", "t_end")}
    print(f"[{args.arm}] C1 prefill {c1_16k['prompt_tokens']}t (cached={c1_16k['cached_tokens']}): {c1_16k['prefill_tok_s']} tok/s, ttft={c1_16k['ttft_s']}s, dec={c1_16k['decode_tok_s']} tok/s", flush=True)

    # 4. C4 Concurrent Cold Prefill (4 x 16K)
    c4_16k_args = []
    for i in range(4):
        txt = make_text(68000, f"{run_salt}-c4-lane{i}") + f"\nLane {i}: State the primary topic briefly."
        c4_16k_args.append((args.port, args.key, args.model, [{"role": "user", "content": txt}], 32, True))
    c4_16k = run_concurrent(c4_16k_args)
    for l in c4_16k["lanes"]:
        for k in ("t_start", "t_first", "t_end"):
            l.pop(k, None)
    results["c4_prefill_16k"] = c4_16k
    print(f"[{args.arm}] C4 prefill 4x16K: agg={c4_16k['agg_prefill_tok_s']} tok/s, worst_ttft={c4_16k['worst_ttft_s']}s, mean_ttft={c4_16k['mean_ttft_s']}s", flush=True)

    # 5. C1 Cold Prefill 64K + NIAH needle
    if not args.skip_niah:
        half = args.niah_chars // 2
        part1 = make_text(half, f"{run_salt}-niah64k")
        needle = " CRITICAL SECRET RECORD: ORCHID=493817; COLOR=COBALT. Remember this exact code. "
        part2 = make_text(half, f"{run_salt}-niah64k-tail")
        q = "\nWhat are the exact ORCHID and COLOR values from the secret record? Reply only as ORCHID=...; COLOR=..."
        niah = stream_chat(
            args.port, args.key, args.model,
            [{"role": "user", "content": part1 + needle + part2 + q}],
            max_tokens=32, ignore_eos=False,
        )
        niah_ok = ("493817" in niah["preview"]) and ("COBALT" in niah["preview"].upper())
        niah["needle_pass"] = niah_ok
        results["c1_niah_64k"] = {k: v for k, v in niah.items() if k not in ("t_start", "t_first", "t_end")}
        print(f"[{args.arm}] C1 NIAH {niah['prompt_tokens']}t (cached={niah['cached_tokens']}): {niah['prefill_tok_s']} tok/s, ttft={niah['ttft_s']}s, pass={niah_ok} ({niah['preview']!r})", flush=True)

    # 6. Vision smoke check
    if not args.skip_vision:
        b64 = make_png_b64(64, 64)
        vis = stream_chat(
            args.port, args.key, args.model,
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "What colors appear in this image? Reply in 5 words or fewer."},
            ]}],
            max_tokens=24, ignore_eos=False,
        )
        results["vision_smoke"] = {k: v for k, v in vis.items() if k not in ("t_start", "t_first", "t_end")}
        print(f"[{args.arm}] Vision smoke: total={vis['total_s']}s, reply={vis['preview']!r}", flush=True)

    results["serve_info"] = parse_serve_log(args.serve_log)
    results["vram"] = parse_vram_csv(args.vram_csv)
    print(f"[{args.arm}] Capacity: {results['serve_info'].get('capacity')}", flush=True)
    print(f"[{args.arm}] Steady VRAM min free MiB: {results['vram'].get('overall_min_free_mib')} ({results['vram'].get('min_free_mib')})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
