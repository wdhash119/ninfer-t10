# Tesla T10 — 2026-12-14 Upstream Merge & 4-Tier Qwen4-35B-A3B Serving Verification

- **Date**: 2026-12-14
- **Machine**: 4× NVIDIA Tesla T10 16 GB (SM75, TU102GL, PCIe Gen3 P2P, no NVLink), Debian 13, Xeon E5-2698 v3, 48 GB RAM, CUDA 13.4 (`nvcc 13.4.92`)
- **Merge commit**: `723ec0eea` — merged `0d4225d0d..63d1f4663` (**165 upstream commits / 64 PRs**, through tag `2026-12-14.3` at `8b736a7a8` + PR #831 `63d1f4663`)
- **Preceding T10 commits**: `2bec46191..53ef65575`
- **Model**: `Qwen4-35B-A3B-OpenUncensored.gguf-bundle` (native split GGUF bundle: `UD-Q4_K_XL` text + `Q8_0` PLE/MTP + `FP16` vision + `.nids` sidecar; companion `-dflash2.gguf-bundle` with `dflash2-Qwen4-35B-A3B-Q8_0.gguf`, 412 MiB)

## 1. Upstream merge & T10 kernel changes

### Upstream highlights (`0d4225d0d..63d1f4663`)
- **Qwen4 `KvPages` shared live KV & retained prefix branches** (PR #828, `4fb7b77ed`): shares live KV pages across active lanes and retains reusable prefix branches in host/device context cache.
- **Concurrent prefill on by default** (PR #814, `cd706b24c`) and **bounded QSA indexer scores** for device-resident experts at any KV residency (PR #813, `d5a193573`).
- **RAM vision embedding cache** (`--vision-embedding-cache`, PR #805 `14b00ebe3` / `b1d6b6458`), **optional DMTP draft model** (`72e487cd0`), **`banned_scripts` structured output filter**, **Ada FP8 opt-in flags**, and **Qwen strict tool-call delimiters** (PR #803).
- **Route catalog digest**: unchanged (`be91e7e60c67d763`). Startup logs confirm `device profile nvidia-tesla-t10-sm75: 144 routed keys` is accepted without recalibration.

### Preceding T10-side commits (`2bec46191..53ef65575`)
- `2bec46191` — `perf(ops): reduce register pressure in hyper_connection Q8 up-mix`
- `fc84e87b9` — `feat(ops): support Q8_0 GGUF codebooks in candidate selector path`
- `d4d27d64a` — `perf(ops): support direct FP32 output in moe_experts_gguf_part`
- `53ef65575` — `feat(qwen4_exp): add native GGUF DFlash2 (4TP/2TP+2PP) and 2PP pipeline optimizations` (adds 2PP pipelined decode CUDA graphs and native GGUF DFlash2 support).

### Build & test verification (`723ec0eea`)
Built `ninfer`, `ninfer-serve`, and `ninfer_tests` cleanly with Ninja/NVCC 13.4.92 (`-DCMAKE_CUDA_ARCHITECTURES=75`). Conflict resolution covered `executor.cpp`, the 7-argument `ToolChoice` overload in `frontend.h`, and `serve_options.cpp`.

**13/13 targeted CTest suites passed**:
`ninfer_host_timing_test`, `ninfer_banned_scripts_test`, `ninfer_unicode_scalar_output_test`, `ninfer_structured_unique_test`, `ninfer_unique_strings_masks_test`, `ninfer_cli_options_test`, `ninfer_openai_schema_test`, `ninfer_qwen3_5_frontend_test`, `ninfer_qwen3_5_mtp_adaptive_test`, `ninfer_qwen4_exp_shared_kv_test`, `ninfer_qwen4_exp_verification_test`, `ninfer_qwen4_exp_ngram_hash_test`, `ninfer_qwen4_exp_kv_pages_test`.

*(Pre-existing fork-side note: `ninfer_serve_options_test` fails on `"layerwise startup K must be a block multiple of at least two blocks"`, unchanged from the 2026-12-11 merge report.)*
﻿
## 2. Live 4-tier serving verification (4× Tesla T10)

All four profiles in `/public/llm/ninfer-qwen4-35b-a3b.sh` run `Qwen4-35B-A3B-OpenUncensored.gguf-bundle` (or its `-dflash2.gguf-bundle` twin for `single`) with `NINFER_GGUF_MARLIN=0`, `--vision --vision-residency overlay --vision-embedding-cache`, `--prefill-cublas --prefill-chunk 2048 --concurrent-prefill`, `--expert-residency device`, and `--ngram-ram-mib 2048`.

Benchmark fixture: `/v1/chat/completions`, `2,101` prompt tokens / `256` output tokens, greedy (`temperature=0.0`).

| Tier (`PROFILE`) | Lanes | Context / lane (GPU KV pool) | Topology & precision | Spec | States / rounds / headroom | Startup | C1 Prefill | C1 Decode | C*n* Decode (lane / sum / wall) | Steady VRAM used/free (MiB, GPU0–3) | Min free VRAM |
|---|---:|---|---|---|---|---:|---:|---:|---|---|---:|
| `single` (`turbo`) | 1 | **1M** (`1,048,576`) | `2TP+2PP (19,21)`, `rk8v4`, `bf16/int8` | `dflash2` (7) | `2` / `1` / `768` | `26.1 s` | `1,852.9 tok/s` | **`93.5 tok/s`** *(acc 0.22)* | — | `10191/5740`, `9139/6792`, `13103/2828`, `11495/4436` | `2,828 MiB` |
| `fast` | 2 | **1M** (`2,097,152`) | `2TP+2PP (21,19)`, `rk8v4`, `bf16/bf16` | `none` | `2` / `4` / `768` | `24.0 s` | `1,907.7 tok/s` | `90.5 tok/s` | **C2**: `84.6` / **`169.2`** / `161.2 tok/s` | `13933/1998`, `12879/3052`, `14003/1928`, `13145/2786` | `1,928 MiB` |
| `balanced` *(default)* | 4 | **512K** (`2,097,152`) | `2TP+2PP (21,19)`, `rk8v4`, `bf16/bf16` | `none` | `2` / `8` / `1024` | `23.0 s` | **`2,088.5 tok/s`** | `90.5 tok/s` | **C4**: `65.8` / **`263.1`** / `242.1 tok/s` | `14065/1866`, `13011/2920`, `14121/1810`, `13259/2672` | `1,810 MiB` |
| `long` | 4 | **768K** (`3,145,728`) | `2TP+2PP (21,19)`, `rk4v4`, `bf16/int8` | `none` | `1` / `6` / `768` | `23.0 s` | `2,082.2 tok/s` | `90.4 tok/s` | **C4**: `65.5` / **`262.1`** / `240.6 tok/s` | `14825/1106`, `13771/2160`, `14881/1050`, `14021/1910` | `1,050 MiB` |

### Key operational findings
1. **`--stage-layers 21,19` VRAM balance**: Moving one layer onto Stage 0 balances peak steady-state VRAM between GPU 0 and GPU 2 within **56–70 MiB** across `fast`, `balanced`, and `long`, unlocking a full **2M GPU-resident `rk8v4` KV pool** (`1M/lane` at C2 or `512K/lane` at C4) and a **3M GPU-resident `rk4v4` KV pool** (`768K/lane` at C4) without host-streamed KV stalls.
2. **Native GGUF DFlash2 constraints**: `ninfer-serve` rejects `--draft-overlay` on `.gguf-bundle` inputs, so `single` loads a companion `.gguf-bundle` declaring `"draft": "draft/dflash2-Qwen4-35B-A3B-Q8_0.gguf"`. On `2TP+2PP`, DFlash2 requires all target tap layers (`>= 19`) on the final pipeline stage (`--stage-layers 19,21`). Even on a cold English summary (`acc=0.22`), `single` delivers `93.5 tok/s` with `2,828 MiB` free VRAM headroom; higher-acceptance code/continuation workloads scale further.
