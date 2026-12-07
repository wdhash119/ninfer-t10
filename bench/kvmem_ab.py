#!/usr/bin/env python3
"""Measures the request-to-token behaviour a KV-memory layer changes.

Two conversations grow in lockstep, so each turn re-reads a prefix that the other
conversation has been pushing out of device KV. Without host/SSD recall that prefix
is re-prefilled; with it the prefix comes back from the retained history. The script
records time-to-first-token and decode rate per turn so an A/B run shows the recall
path instead of a single lucky sample.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

FILLER = (
    "The archive records the same argument under a different heading: a model remembers what it "
    "was told only while the hardware keeps the corresponding keys and values resident. When that "
    "residency ends, the conversation has to be rebuilt token by token, and the cost lands on the "
    "next reader rather than on the writer. "
)


def post(port: int, path: str, body: dict, key: str):
    """Stream one chat request, yielding (seconds-to-first-token, usage)."""
    data = json.dumps(body).encode()
    # The scheme is pinned to http against the loopback server this harness drives.
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    assert url.startswith("http://127.0.0.1:")  # noqa: S310 - loopback http only, never file://
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r, r:  # noqa: S310
            first = None
            usage = {}
            for raw in r:
                if not raw.startswith(b"data:"):
                    continue
                text = raw[5:].strip()
                if text == b"[DONE]":
                    break
                try:
                    chunk = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or [{}]
                delta = (choices[0] or {}).get("delta") or {}
                # A thinking model streams its reasoning before its answer; the first token of
                # either is the reader-visible first token.
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.perf_counter() - t0
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise RuntimeError(f"request to {url} failed: {exc}") from exc
    yield first if first is not None else time.perf_counter() - t0, usage


def first_model_id(port: int, key: str) -> str:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {key}"}
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read()).get("data") or []
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError):
        return ""
    return str(data[0].get("id")) if data and isinstance(data[0], dict) else ""


def healthy(port: int, limit: float) -> bool:
    deadline = time.time() + limit
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--key", default="devTokenQWE123zxc123")
    ap.add_argument("--label", default="run")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--chunk-chars", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--convs", type=int, default=2)
    ap.add_argument("--model", default="")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--health-timeout", type=float, default=1200)
    a = ap.parse_args()
    if not healthy(a.port, a.health_timeout):
        print(f"{a.label}: server never became healthy", file=sys.stderr)
        return 2
    if not a.model:
        a.model = first_model_id(a.port, a.key)
        if not a.model:
            print(f"{a.label}: server advertises no model", file=sys.stderr)
            return 2
    histories = [
        [{"role": "system", "content": "You are a careful archivist. Answer briefly."}]
        for _ in range(a.convs)
    ]
    rows = []
    for turn in range(a.turns):
        for conv in range(a.convs):
            filler = FILLER * (a.chunk_chars // len(FILLER))
            histories[conv].append(
                {
                    "role": "user",
                    "content": f"[{conv}/{turn}] {filler} Summarise the residency argument in one sentence.",
                }
            )
            body = {
                "model": a.model,
                "enable_thinking": a.thinking,
                "messages": histories[conv],
                "stream": True,
                "max_tokens": a.max_tokens,
                "temperature": 0.0,
                "stream_options": {"include_usage": True},
            }
            ttft, usage = 0.0, {}
            try:
                for sample in post(a.port, "/v1/chat/completions", body, a.key):
                    ttft, usage = sample
            except RuntimeError as exc:
                print(f"{a.label} conv{conv} turn{turn}: {exc}", file=sys.stderr)
                return 3
            histories[conv].append({"role": "assistant", "content": f"recorded turn {turn}"})
            rows.append(
                {
                    "conv": conv,
                    "turn": turn,
                    "ttft_s": round(ttft, 3),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
            )
            print(
                f"{a.label} conv{conv} turn{turn}: ttft={ttft:.2f}s "
                f"prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')}",
                flush=True,
            )
    late = [r["ttft_s"] for r in rows if r["turn"] >= 1]
    summary = {
        "label": a.label,
        "turns": a.turns,
        "convs": a.convs,
        "mean_ttft_late_turns_s": round(statistics.fmean(late), 3) if late else None,
        "max_ttft_s": max(late, default=None),
        "prompt_tokens_final": rows[-1]["prompt_tokens"] if rows else None,
        "rows": rows,
    }
    print("RESULT " + json.dumps(summary))
    if a.out:
        try:
            with open(a.out, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, indent=1) + "\n")
        except OSError as exc:
            print(f"{a.label}: could not write {a.out}: {exc}", file=sys.stderr)
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
