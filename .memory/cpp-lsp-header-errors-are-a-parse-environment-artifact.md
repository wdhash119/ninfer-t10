---
name: cpp-lsp-header-errors-are-a-parse-environment-artifact
description: Headers in this repo are parsed as C with no include roots by the harness C++ server, so a clean header reports "file not found" plus "Unknown type name 'namespace'" - verify with g++ instead, and do not trust .clangd edits you cannot run
type: reference
---

`effective_config` on `include/ninfer/observability/snapshot.h` answers `"file": {"language": "c",
"kind": "cxx"}` with `0 config file(s)`, and there is no `compile_commands.json` at the repo root. So a
`*.h` opened on its own is parsed as **C**: `#include "ninfer/observability/resources.h"` resolves against
the header's own directory and misses, and the `namespace` line below it is not a C keyword. The result is
two or three blocking errors (`pp_file_not_found`, `unknown_typename`,
`invalid_token_after_toplevel_declarator`) on a header that the compiler takes without complaint.

**Why**: the cascade's first line names a missing header, which invites a fix to `.clangd` include roots;
the second line names `namespace`, which no include path explains and which is the actual tell that the
language is wrong. Treating it as a code defect wastes a turn, and treating the `.clangd` edit as verified
wastes another.

**How to apply**:

* Confirm with the compiler before touching anything:
  `g++ -fsyntax-only -std=c++20 -Iinclude -Isrc include/ninfer/<file>.h` (the project is C++20,
  `CMakeLists.txt:258`). Clean there means the finding is environmental.
* **`.clangd` cannot be verified on this box.** There is no `clangd`, `clang` or `clang++` executable here -
  the C++ server the harness talks to lives elsewhere - and the live server's findings did not change after
  `CompileFlags.Add` was edited (a running clangd reads config when it starts). Whether `${workspaceRoot}` is
  even substituted is unknown. So a config claim committed here is an unverified claim: say so in the commit
  message, or leave it out. The CUDA-flag removals in `.clangd` are the exception - those were demonstrated
  by the errors disappearing in a session that had them.
* Pass **absolute** paths to `lens_diagnostics`: relative ones resolve against the harness cwd (`/public/src`
  here, not the repo) and come back as `path not found`, which reads as a missing file rather than a missing
  prefix.
* An `lsp` result with `failed=1` or `unconfirmed` is not a clean bill of health, and a `session` cache that
  repeats an old finding is not new evidence either.

**Related**: [[manual-server-probe-recipe]], [[shared-pass-wider-than-one-chunk]]
