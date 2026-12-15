# Tesla T10 — 2026-12-15 Upstream Merge & Verification

- **Date**: 2026-12-15
- **Machine**: 4× NVIDIA Tesla T10 16 GB (SM75, TU102GL, PCIe Gen3 P2P), Debian 13, Xeon E5-2698 v3, 48 GB RAM, CUDA 13.4 (`nvcc 13.4.92`)
- **Merge commit**: `5741a8434` — merged `upstream/master` `8b469b52a` from merge-base `63d1f4663` (**101 upstream commits**, through tag `2026-12-15.1` and later master)
- **Preceding T10 commits**: `415fdfe2b` (`perf(qwen4_exp): capture DFlash2 batch graphs over tensor parallel`), `f489c5295` (`perf(qwen4_exp): pipeline plain decode with the DFlash2 drafter`), `11d1b3907` (`feat(bundle): prefer CLI component overrides over bundle entries`)

## 1. Upstream highlights (`63d1f4663..8b469b52a`)

- **Native FP8 Qwen4 experts** and **Ada FP8 fallback** (`--ada-fp8`, `--ada-fp8-fallback a16|int8`), with host/disk FP8 residency and a streamed FP8 expert path (`PR #827`, `PR #830`, `PR #851`, and follow-ups).
- **Shared streamed-KV pool and context store** when the sequences' own pools or `max_context` do not fit (`d27553e71`, `a8ab9ab3a`), plus **pinned host snapshot storage** for snapshots the device lacks room for (`3d5a0a41b`).
- **Model copies behind one name** (`--copies`, `5db776226`), `DeviceMemoryExhausted` / `HostMemoryExhausted` allocation exceptions, streamed KV page sharing and context page admission fixes.
- **Dense grouped Q5_K calibration** (`gguf_grouped_columns/q5_k`, `a170e531f`), with a new route-catalog key and a separate dense/sparse candidate schedule.
- **Frontend tool-call envelope updates**: open thinking ends at tool calls in every markup and beside a response format; Hy4/DeepSeek/Gemma response formats and forced-call handling updated; strict/constrained tool grammar keeps working with open thinking.
- **Route catalog moved** with the new `gguf_grouped_columns/q5_k` key. The Turing catalog digest (`calibration_route_catalog_digest(DeviceTier::Turing)`) moved `f6b3f6b11c7a36c2` → `8207fcff91ef863b`; the Ampere/Blackwell full digest is `7780fb524391ca3f` (the pre-MXFP8 digest recomputed as `91e84b8df4472e6f`). T10 was recalibrated after the merge (see §4).

## 2. Merge conflict resolution (22 files)

The fork's T10 SM75 kernels, 2TP+2PP pipelined decode, native GGUF DFlash2, DFlash2 concurrent batch graphs and drafter-aware pipelined plain decode, shared KV pages, `--default-tool-constraints`, and KVMem integration were preserved while adopting the upstream changes:

- **`src/models/qwen4_exp/executor.cpp` / `executor.h`**: adopted upstream's shared streamed-KV pool allocation (`map_memory`, pool owner, shared pool accounting), shared index keys (`paged_index`, `index_base`), `SnapshotBuffer` for MTP snapshots (kept the multi-rank `2 * mtp_rank_count()` layout and `cudaMemcpyDefault` copies), and `ImageRegion` paged-index regions; kept our DFlash2 per-slot features/plain pipeline and batch graph capture.
- **`src/models/qwen4_exp/model.cpp`**: `bind_moe` takes both `rank_offset` and `stream_fp8`; `bind_mtp` call sites use `stream_fp8 ? ExpertResidency::Device : options.experts` while keeping T10's multi-rank MTP binding (`rank`, `rank_offset`).
- **`src/models/qwen4_exp/expert_stream.cpp`**: kept the fork's `FileReadQueue io_queue` path and upstream's `batch_requantize`; gave the mirror-scale read its `Read::file_index`.
- **`src/runtime/engine/qwen4_exp_core.cpp`**: adopted upstream host_memory/host_pages includes and `kv_capacity` from `shared_context() ? context_pages() * page : device_kv_capacity()`; kept our batch-graph/plain-concurrency logic.
- **`src/runtime/engine/model_instance.cpp`**: kept the fork's split validation, added upstream's `peer_prefill_span_chunks` range check.
- **`src/calibration/device_calibration.cu`**: merged `output_dtype` (fork) with upstream's `exact_f32`; the new grouped-Q5 family initialises with `DType::FP32, true` (exact FP32 check).
- **`src/models/qwen3_5/frontend/frontend.cpp`, `output_session.{h,cpp}`**: kept the fork's `suppressed_tool_open` and adopted upstream's `reasoning_call`; `compile_model` (strict/constrained tool grammar) now honours the reasoning envelope (`reasoning_format`, `response_alternative_format`) so strict calls can end open thinking; Hy4 is excluded from the Qwen tool-syntax contract selection so Hy4's own formats apply.
- **`src/serve/{generation_service,serve_options}.cpp`**: kept the fork's single `make_engine_options` in `serve_options.cpp` and added upstream's `ada_fp8_fallback`, `kv_page_budget_mib`, `peer_prefill_span_chunks`; adopted upstream's `--copies`/`--peer-prefill-span-chunks` help text and removed the duplicate upstream definition in `generation_service.cpp`.
- **`src/runtime/engine/mxfp8_profile_compat.h` + `tests/test_device_profile.cpp`**: re-audited the additive catalog compatibility constants (`kBeforeMxfp8Catalog = 91e84b8df4472e6f`, `kWithMxfp8Catalog = 7780fb524391ca3f`, Turing digest `8207fcff91ef863b`) after the upstream `gguf_grouped_columns/q5_k` catalog addition; profiles calibrated against the previous catalog are rejected and require recalibration, as intended.
- **Docs (`README.md`, `docs/qwen4-35b-a3b.md`, `docs/serving.md`) and small core headers**: kept the fork's T10 docs/sections while adopting upstream additions (`SidecarMode` + `AdaFp8Fallback`, memory exception classes, frontend/format notes).

## 3. Build & test verification

Built on WS-DEVGUET with Ninja and NVCC 13.4.92 (`-DCMAKE_CUDA_ARCHITECTURES=75`): `ninfer`, `ninfer-serve`, `ninfer-calibrate`, `ninfer-ngram-profile`, `ninfer_tests`, plus the standalone Qwen4Exp/GGUF/profile test targets.

- **39 targeted CTest suites** (qwen4_exp, frontend families, device profile, DMTP, MTP round/pack, GGUF grouped-Q5/NVFP4/MXFP8/epilogue), run sequentially (`-j1`): **38/39 passed**. The only failure is the pre-existing fork-side `ninfer_serve_options_test` (`KVMem requires ordinary/fixed/adaptive MTP...`), unchanged from the 2026-12-14 merge report.
- Additional structured/frontend/tool suites (`ninfer_structured_output_test`, `ninfer_structured_unique_test`, `ninfer_gemma4_output_test`, `ninfer_tool_call_parser_test`, `ninfer_qwen3_5_structured_round_test`, `ninfer_tool_constraints_test`): **6/6 passed**.
- `ninfer_qwen3_5_frontend_test`, `ninfer_hy4_flash_frontend_test`, `ninfer_device_profile_test` all pass after the conflict-resolution fixes above. `ninfer_qwen4_exp_hybrid_experts_test` passes when run alone (a `-j4` failure was GPU-memory contention between concurrent CUDA tests, not a regression).

## 4. T10 profile recalibration

The catalog digest moved with the new `gguf_grouped_columns/q5_k` key. `build/apps/ninfer-calibrate --device 0` was run once against the merged build; the calibrated T10 profile is saved in `~/.cache/ninfer/device-profiles.json` and is accepted by the new build. `ninfer-calibrate --device 0` measured **145 keys** (up from 144) in **431.4 s**, with **99 routed off the compiled route**, and stored the profile for `nvidia-tesla-t10-sm75` (56 SMs, route catalog `8207fcff91ef863b`).

## 5. Notes

- Upstream's `--copies`, shared context store, host snapshots and FP8 fallback paths are compiled and unit-tested but were not load-tested on the 4×T10 Qwen4-35B-A3B bundle in this merge verification.
- No binary artifact or build directory is mirrored; all remote builds remain under `/public/src/ninfer-t10/build`.
