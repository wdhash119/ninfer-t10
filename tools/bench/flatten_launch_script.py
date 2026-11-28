#!/usr/bin/env python3
"""Flatten a production launch script into the one-line form `bench/agentic_ab/runner.py` parses.

`parse_bat()` reads a Windows-style `.bat`: a single `ninfer-serve` line whose second token is the
model. The T10 launch scripts are bash: the flags live in a `PARAMS=( ... )` array with comments and
`$VAR` references, so the parser sees an argument list split across forty lines. This tool resolves
the array into one line and drops `--request-log-jsonl`, which the A/B runner always replaces.

    python3 tools/bench/flatten_launch_script.py /public/llm/ninfer-qwen3.8-27b.sh \
        > bench/agentic_ab/launch_t10_prod.sh

The scripts also `export` environment (CUDA_VISIBLE_DEVICES, NINFER_GGUF_MARLIN). Those are *not*
flags and this tool cannot carry them: set them in the runner's own environment.
"""
import re
import shlex
import sys

DROP = {"--request-log-jsonl"}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        with open(sys.argv[1], encoding="utf-8") as handle:
            src = handle.read()
    except OSError as exc:
        print(f"cannot read {sys.argv[1]}: {exc}", file=sys.stderr)
        return 2
    assign = {}
    for name, quoted, single, bare in re.findall(r"(?m)^(\w+)=(?:\"([^\"]*)\"|'([^']*)'|(\S+))", src):
        assign[name] = quoted or single or bare
    exe = re.search(r'(?m)^\s*(?:export\s+)?NINFER_BIN="([^"]+)"', src)
    array = re.search(r"(?m)^PARAMS=\((.*?)^\)", src, re.S)
    if not array:
        print(f"no PARAMS=( ) array in {sys.argv[1]}", file=sys.stderr)
        return 2
    tokens = shlex.split(re.sub(r"(?m)^\s*#.*$", "", array.group(1)))
    flags, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            value = None
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                value = tokens[i + 1]
                i += 1
            if tok in DROP:
                i += 1
                continue
            flags.append(tok if value is None else f"{tok} {value}")
        else:
            flags.append(tok)
        i += 1
    line = " ".join(flags)
    for name, value in assign.items():
        line = line.replace("${" + name + "}", value).replace("$" + name, value)
    left = re.findall(r"\$\{?\w+\}?", line)
    if left:
        print(f"unresolved references: {left}", file=sys.stderr)
        return 2
    binary = exe.group(1) if exe else "ninfer-serve"
    print("#!/bin/bash")
    print(f"# Flattened from {sys.argv[1]} by tools/bench/flatten_launch_script.py - do not hand edit.")
    print("# The source script also exports environment; put that in the runner's environment.")
    # No `exec`: parse_bat() reads token 0 as the command and token 1 as the model, so an `exec`
    # prefix would make the binary itself the model path.
    print(f"{binary} {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
