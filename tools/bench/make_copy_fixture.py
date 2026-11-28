#!/usr/bin/env python3
"""Build a copy-heavy chat fixture: the answer must reproduce a real file verbatim.

Why this exists: every decode fixture on this box drafts against *novel* text - the concurrency
suite's `long_decode_aime26_15.json` is 344 tokens of math prompt whose 512-token answer is
generated reasoning, and the `long_niah_*` fixtures copy a single short needle. Ngram copy proposals
(`--ngram-draft-tokens`, off in production) only earn where the completion repeats the prompt, so no
existing point can price them; `docs/ngram.md` says the same thing ("its ordinary one-token decode
seed is not a copy workload").

The fixture is deliberately the *upper bound* on copy productivity: the instruction asks the model to
print a file that sits verbatim in the prompt, changing one line near the end of it, so the whole
measured 512-token window is a chain of verbatim matches. If a lever loses here it loses in production
too, where only some turns are copies.

    ./tools/bench/make_copy_fixture.py            # writes examples/cli/messages/copy_edit_8k.json

The generator checks the two properties the measurement depends on: the target really is inside the
prompt byte-for-byte, and the edit lands far enough into the file that a 512-token answer cannot
reach it.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SYSTEM = ("You are a coding agent working in a checkout. Follow the output contract exactly: when "
          "asked for a file, emit its contents and nothing else.")

TASK = """Two files from the checkout are shown below, each inside a `<tool_result>` block, exactly as \
the file-read tool returned them.

Change exactly one line in `{target}`: the `--{flag}` argument's `default={old}` becomes \
`default={new}`. Leave every other character of that file as it is, and leave `{support}` alone.

Output contract: print the complete new contents of `{target}`, starting from its first line. No \
explanation, no code fences, no elisions, no second file. Everything before the changed line must \
come out character-identical to the copy below.
"""


def block(path: Path, text: str) -> str:
    return f'<tool_result path="{path}">\n{text.rstrip(chr(10))}\n</tool_result>\n'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tools/convert/requant_blocks.py")
    ap.add_argument("--support", default="tools/artifact/bindings.py")
    ap.add_argument("--support2", default="src/ops/linear/q4/q4_general.cu")
    ap.add_argument("--flag", default="rows-per-chunk")
    ap.add_argument("--old", default="256")
    ap.add_argument("--new", default="512")
    ap.add_argument("--out", default="examples/cli/messages/copy_edit_8k.json")
    ap.add_argument("--min-edit-chars", type=int, default=6000,
                    help="the changed line must sit at least this far into the target file")
    args = ap.parse_args()

    files = {}
    for rel in (args.target, args.support, args.support2):
        p = REPO / rel
        if not p.is_file():
            print(f"missing source file: {p}", file=sys.stderr)
            return 2
        files[rel] = p.read_text(encoding="utf-8")

    # The edit anchor has to be a line that exists exactly once, or the fixture is not well posed.
    needle = f"default={args.old}"
    hits = files[args.target].count(needle)
    if hits != 1:
        print(f"{args.target}: 'default={args.old}' appears {hits} times, need exactly 1", file=sys.stderr)
        return 2
    edit_offset = files[args.target].index(needle)
    if edit_offset < args.min_edit_chars:
        print(f"edit lands at char {edit_offset} of {args.target}, need >= {args.min_edit_chars}; "
              "a 512-token answer would reach the change and stop being a pure copy", file=sys.stderr)
        return 2

    user = (TASK.format(target=args.target, support=args.support, flag=args.flag, old=args.old,
                        new=args.new)
            + "\n" + block(Path(args.target), files[args.target])
            + "\n" + block(Path(args.support), files[args.support])
            + "\n" + block(Path(args.support2), files[args.support2]))
    if files[args.target].rstrip("\n") not in user:
        print("the target file is not verbatim inside the prompt", file=sys.stderr)
        return 2

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    chars = sum(len(m["content"]) for m in messages)
    target = files[args.target].rstrip("\n")
    print(f"wrote {out.relative_to(REPO)}: {chars} chars (~{chars // 3200}k tokens at 3.2 "
          f"chars/token); target {len(target)} chars embedded verbatim at prompt char "
          f"{user.index(target)}, edited line at +{edit_offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
