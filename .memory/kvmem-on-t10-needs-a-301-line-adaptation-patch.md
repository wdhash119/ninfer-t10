---
name: kvmem-on-t10-needs-a-301-line-adaptation-patch
description: The 11-patch KVMem chain applies to ninfer-t10 with only 44 rejected hunks and builds to a linked ninfer-serve after a 301-line / 10-file t10 adaptation patch — the fork's qtype numbering, source lists and engine_options are the only real collisions
type: decision
---

Proven on this box 2026-11-30: `kvmem/backends/patches/ninfer-*.patch` (11 patches, 166,871 lines,
5,135 hunks, based on upstream `5fe3107`) applied onto ninfer-t10 `5fb2c58b` (forked from upstream
`4633e490`, 321 t10-only commits) rejected **44 hunks in 29 files — 0.86%**. After hand-fixing those,
`cmake --build . --target ninfer-serve` **compiled, linked and produced a working binary**
(`--kvmem-capabilities` answers). The complete hand-fix delta is 301 lines across 10 files, stored
alongside this note as `.memory/kvmem-t10-adaptation.patch`.

The collisions are all in three classes, none of them KVMem-vs-attention-kernel:

- **`src/core/qtype.h` — enum value collision.** KVMem wants `PTQ1_G128_FP16 = 35`, `T5_G128_FP16 = 36`;
  t10 already occupies 35 with `MXFP8`. Renumber to 36/37 and carry the `is_ternary` /
  `row_split_format` helpers (33 call sites depend on them).
- **Missing includes only.** `parameters.cpp` and `linear_swiglu.cpp` need `ops/linear/common/route_table.h`,
  `gguf_linear.h`, `ptq1_dispatch.h`, `<set>` — t10's copies dropped includes the newer upstream had.
  `load.cpp` needs the `*_impl` rename from its own rejected hunk applied by hand (duplicate
  `default_tensor_split` otherwise).
- **Build lists + one duplicated function.** `gguf_mxfp8.cu` / `gguf_nvfp4.cu` and
  `nvfp4/shapes/dflash2{,_unified}.cu` are created by the chain but not listed; `CUDA::cublasLt` is not
  linked anywhere in t10 (t10 uses `${NINFER_CUBLAS_TARGET}` and deleted the entire non-SM120 NVFP4
  shape directory). `make_engine_options` exists twice — keep KVMem's copy in `serve_options.cpp` and
  port t10's unique line: `engine_options.tensor_parallel_decode_partials`.

**The compile-driven fix loop is not enough.** Two of the 29 rejects produce **no compile error at
all**, and both are required for layerwise recall to run:

- `src/models/qwen3_5/program/planning/startup.cpp` — one hunk, 86 added lines, the whole
  `if (plan.kvmem_window_tokens) { … }` block in `persistent_layout()` that plans the Mean-K
  **candidate-statistics producer** (`out.memory_statistics`, `memory_layerwise_query_storage`,
  `memory_query_workspace`, optional rank-0 extra storage). Without it the build is clean and startup
  dies with `layerwise Program has no actual candidate statistics producer`
  (`program_impl.cpp:292`). Its anchor moved because t10 reflowed the function and renamed
  `Layout{1, tokens, hidden}, Alignment` to `DType::BF16, {hidden_size, prefill_columns}` — paste it
  after the `"step prefill hidden"` statement, **not** after the `text_common_root(... chunk)` line in
  `build_workspace_plan()` (both match `out.prefill_hidden`-style anchors; only one is the right function).
- `src/runtime/engine/model_instance.cpp` — one hunk: strict-residency verification plus the DFlash2
  `recent` ring resolution (`KVMEM_DFLASH_RECENT`). Still unapplied; harmless for an MTP arm, needed
  for DFlash2 or `--cuda-memory-policy strict`.

**Why**: a merged tree that configures, compiles and links can still be functionally incomplete, and the
missing pieces are exactly the ones the compiler cannot see (a block that *adds* planning rather than
referencing a missing symbol). "It builds" was two hours of work away from "it starts".

**How to apply**: after any chain replay, do not stop at a green build — start the binary with
`--kvmem --kvmem-recall-strategy layerwise` on a real device and read the startup log for
`KVMEM_RECALL` / `KVMEM_CHECKPOINT_RETENTION` / `capacity | KV … explicit`, because layerwise failures
surface as runtime `startup failed | …` lines. Then re-check every `.rej` whose diff only *inserts*
planning or layout code. Related: [[kvmem-layerwise-cannot-run-on-the-tp4-production-route]],
[[prefill-is-exclusive-not-saturated]].
