# Qwen4-35B-A3B on 4脳Tesla T10: End-to-End Throughput & Context Optimization (2026-12-08)

## Overview & Hardware

- **Host / GPUs**: `4脳 NVIDIA Tesla T10 (16 GiB, SM75, 56 SMs, 4 MiB L2)`, CUDA 13.4 (`nvcc 13.4.92`), topology `GPU0-GPU1 PIX`, `GPU2-GPU3 PIX`, cross-pair `PHB`.
- **Model**: `/public/llm/models/qwen/ninfer-qwen4-35b-a3b/qwen4-35b-a3b-uncensored-ud-q4_k_xl-q8-engram.ninfer` (`Qwen4-35B-A3B`, `26.6 GiB`, Vision overlay in host memory).
- **Topology**: `2TP + 2PP` (`--devices 0,1,2,3 --tensor-parallel --stage-layers 21,19 --kv-dtype rk4v4 --spec none`).
- **Branch**: `dev/qwen4-t10-opt-20261208` in `/public/src/ninfer-t10`.

## Summary vs Baseline

Comparing baseline (`ninfer-serve.bak-20261208`, `--max-context 524288`, `--prefill-chunk 4096`, `--stage-layers 20,20`) against the final default production profile (`mesh-long`: `--max-context 786432`, `--prefill-chunk 2048`, `--stage-layers 21,19`) and streamed `1M` profile (`mesh-1m`: `--max-context 1048576 --kv-resident 32768`):

| Metric | Baseline (512K) | Final `mesh` (512K, `21,19`) | Final `mesh-long` (768K, `21,19`) | Final `mesh-1m` (1M, `21,19`, `kv-res=32K`) |
| --- | ---: | ---: | ---: | ---: |
| Max Context / Lane (Total KV) | 524,288 (2,097,152) | 524,288 (2,097,152) | **786,432 (3,145,728)** | **1,048,576 (4,194,304)** |
| C1 Decode 256 (tok/s) | 83.42 | **86.52** (+3.7%) | **85.56** (+2.6%) | **83.57** (+0.2%, `3.0x` vs Phase 1B `27.91`) |
| C4 Decode 256 mean/lane (sum / wall agg) | 45.64 (182.55 / 171.89) | **67.04** (268.17 / 250.09, **+46.9%**) | **66.63** (266.52 / 248.46, **+46.0%**) | **52.69** (210.76 / 197.58, `+3.3x` vs Phase 1B `15.97`) |
| C1 Prefill 13,556t (tok/s, TTFT) | 1,770.6 (7.66s) | **3,453.2** (3.93s, **1.95x**) | **3,474.6** (3.90s, **1.96x**) | **3,441.4** (3.94s, **1.94x**) |
| C4 Prefill 4脳16K agg (mean / worst TTFT) | 1,729.1 (21.74s / 31.35s) | **2,483.6** (14.54s / 21.83s, **1.44x**) | **2,538.9** (13.61s / 21.35s, **1.47x**) | **2,524.8** (13.67s / 21.47s, **1.46x**) |
| C1 NIAH 51,562t (tok/s, TTFT) | 1,774.0 (29.07s) | **3,868.3** (13.33s, **2.18x**) | **3,876.3** (13.30s, **2.19x**) | **3,807.8** (13.54s, **2.15x**) |
| Vision Smoke (total) | 0.3894s | **0.2843s** | **0.2856s** | **0.3224s** |
| Steady Min Free VRAM (MiB) | 940 (`GPU2`) | **3,114** (`{0:3174, 1:4228, 2:3114, 3:3976}`) | **1,072** (`{0:1132, 1:2186, 2:1072, 3:1934}`) | **4,110** (`{0:4170, 1:5224, 2:4110, 3:4970}`) |

Additional context-ceiling arm (`phase4-896k-sl21_19`, `--max-context 917504`, `3,670,016` KV tokens GPU-resident): C1 decode `86.17 tok/s`, C4 decode `66.75 tok/lane` (`267.02` sum), C1 prefill `3456.2 tok/s`, NIAH 51.5K `3863.5 tok/s` (`pass=True`), steady min free VRAM `34 MiB`.

## Key Root Causes & Optimizations

1. **QSA Indexer Selection Workspace Cap (`4ce699812`)**:
   - Unbounded `select_key_bytes` consumed ~1.5+ GiB per stage at long contexts (`workspace` up to `3.14 GiB` on GPU2).
   - Capping `NINFER_QSA_SELECT_KEY_MIB` (default `256` MiB) in `src/models/qwen4_exp/executor.cpp` reclaimed `~1.57 GiB` on GPU2 (`940 MiB -> 2,508 MiB` at 512K) and enabled all-GPU-resident `768K` (`3,145,728` KV tokens).
2. **TP-Aware `--kv-resident` + MFlashKV Layer-Ahead Staging (`4b418ab11`)**:
   - Enabled host-tier KV residency capping per-rank GPU KV allocations with async layer-ahead staging, unlocking `1M` (`1,048,576` tokens/lane = `4,194,304` total) with `3.5鈥?.1 GiB` free VRAM.
3. **SM75 FP16 Tensor Core Route for BF16 cuBLAS GEMMs (`5f28960d2`)**:
   - Tesla T10 (SM75) lacks native BF16 Tensor Cores, causing BF16 cuBLAS GEMMs to fall back off Tensor Cores.
   - Routing SM75 BF16 GEMMs (`linear/sm70_gemm.cu`, `linear.cpp`, `hyper_connection.cu`, `moe_route.cu`, `gguf/ggml_bridge.cu`) through FP16 Tensor Cores raised C1 prefill `1,776 -> 2,200 tok/s` and NIAH `1,776 -> 2,195 tok/s`.
4. **2-Stage Overlapped Prefill Pipeline (`437926a3d`)**:
   - **Bottlenecks identified**: synchronous `wait_for_stream(head_stream())` on `prompt_progress` in `qwen4_exp_core.cpp`, Stage-1 barriers on cross-stage transfers, and CUDA's ~920-entry pending kernel launch queue stalling the single CPU submission thread for ~180鈥?92 ms per 2048-token chunk (~1,539 kernels/GPU).
   - **Fix**: non-blocking `PendingProgress` queue with explicit `HeadEvent` atomic `recorded` handshake (`cudaEventQuery` returns `cudaSuccess` on unrecorded events), 2-slot `pipe_alt_planes` + `cross_stream` + `staging_alt`, and a dedicated persistent `stage1_worker` thread feeding Stage 1 asynchronously.
   - Pairing with `--prefill-chunk 2048` lifted C1 prefill to `3,511.5 tok/s`, NIAH 51.5K to `4,000.9 tok/s`, and trimmed workspace further (`2,852 MiB` steady min free at 512K).
5. **Continuous 2-Wave Pipelined Decode (`38a51284d`, `a46c68245`)**:
   - Split decode across Stage 0 (`decode_stage0`) and Stage 1 (`decode_stage1`) with `PendingDecodeWave` ping-pong across batches, draining cleanly on `begin()`, `persist()`, prefill/stop transitions, and cancelling cleanly on error/recovery.
   - Also enabled 2-wave decode when `--kv-resident` is active (`stream_slots != 0` in `supports_pipelined_decode()`).
   - Lifted `20,20` C4 decode from `48.68 -> 64.16 tok/lane` (`256.62 tok/s` sum) and `1M` C4 decode from `44.31 -> 52.69 tok/lane` (`210.76 tok/s` sum; `58.32` in the earlier `StageWaveGraphs` A/B).
6. **Balanced Layer Partition `--stage-layers 21,19` & Negative CUDA-Graph Check**:
   - At `20,20`, Stage 1 carried `7.09 + 6.70 GiB` weights (plus LM head) vs `5.99 + 6.00 GiB` on Stage 0, making GPU2 both the compute and VRAM bottleneck.
   - `--stage-layers 21,19` balanced GPU weights (`6.23 / 6.25 GiB` vs `6.84 / 6.46 GiB`), increasing C4 decode at 512K to **`67.04 tok/lane` (`268.17` sum)** and balancing steady free VRAM at **`{0: 3174, 1: 4228, 2: 3114, 3: 3976}` MiB** 鈥?leaving `1,072 MiB` free at `768K`.
   - `--stage-layers 22,18` regressed C4 decode to `60.71 tok/lane`; `--no-cuda-graph` regressed C1 (`86.52 -> 84.97`) and C4 (`67.04 -> 63.51`); per-stage `StageWaveGraphs` for 2-wave decode regressed C4 (`64.16 -> 60.27`) due to cross-device fork/join overhead and was reverted.

## Phase-by-Phase Progression (`bench/run_qwen4_arm.sh`)

| Arm | Context | Chunk | Stages | C1 Decode | C4 Decode (lane / sum) | C1 Prefill 13.5K | C4 Prefill 4脳16K | NIAH 51.5K | Min Free VRAM |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase0-baseline` | 512K | 4096 | 20,20 | 83.42 | 45.64 / 182.55 | 1770.6 | 1729.1 | 1774.0 | 940 |
| `phase1a-512k` | 512K | 4096 | 20,20 | 86.77 | 47.67 / 190.67 | 1776.3 | 1730.7 | 1775.6 | 2508 |
| `phase1a-768k` | 768K | 4096 | 20,20 | 86.59 | 47.61 / 190.45 | 1768.6 | 1723.2 | 1770.8 | 466 |
| `phase1b-1m` (`kv-res=32K`) | 1M | 4096 | 20,20 | 27.91 | 15.97 / 63.87 | 1735.6 | 1698.7 | 1762.3 | 3504 |
| `phase2-512k` | 512K | 4096 | 20,20 | 82.77 | 47.12 / 188.47 | 2199.5 | 2132.5 | 2195.0 | 2506 |
| `phase3a-v2-512k-c2048` | 512K | 2048 | 20,20 | 86.02 | 48.68 / 194.73 | 3511.5 | 2540.4 | 4000.9 | 2852 |
| `phase3b-512k-c2048` | 512K | 2048 | 20,20 | 86.34 | 64.16 / 256.62 | 3532.7 | 2557.0 | 3999.1 | 2854 |
| `phase3b-768k-c2048` | 768K | 2048 | 20,20 | 86.05 | 64.28 / 257.10 | 3520.9 | 2538.1 | 4000.8 | 812 |
| `phase4-512k-sl21_19` | 512K | 2048 | 21,19 | 86.52 | 67.04 / 268.17 | 3453.2 | 2483.6 | 3868.3 | 3114 |
| `phase4-512k-sl22_18` | 512K | 2048 | 22,18 | 86.58 | 60.71 / 242.85 | 3374.6 | 2505.9 | 3749.0 | 2912 |
| `phase4-512k-sl21_19-nograph` | 512K | 2048 | 21,19 | 84.97 | 63.51 / 254.04 | 3440.3 | 2547.5 | 鈥?| 3116 |
| `phase4-768k-sl21_19` | 768K | 2048 | 21,19 | 85.56 | 66.63 / 266.52 | 3474.6 | 2538.9 | 3876.3 | 1072 |
| `phase4-896k-sl21_19` | 896K | 2048 | 21,19 | 86.17 | 66.75 / 267.02 | 3456.2 | 2536.7 | 3863.5 | 34 |
| `phase4-final-1m` (`kv-res=32K`) | 1M | 2048 | 21,19 | 83.57 | 52.69 / 210.76 | 3441.4 | 2524.8 | 3807.8 | 4110 |

## Verification & Production Launcher

- `ctest --test-dir /public/src/ninfer-t10/build -R 'qsa|kv_stream|hyper_connection|moe_route|linear_bf16|linear_gguf' --output-on-failure`: **14 passed, 4 skipped** (`ninfer_linear_gguf_nvfp4_test`, `ninfer_linear_gguf_mxfp8_test`, `ninfer_linear_gguf_mxfp8_unaligned_test`, `ninfer_linear_gguf_moe_nvfp4_a4_test` skipped on SM75), **0 failed**.
- Mixed concurrent decode + 16K prefill smoke (`/tmp/test_mixed_3b.py`, `--stage-layers 21,19`, `--max-context 786432`, `--prefill-chunk 2048`): **PASSED** (3脳200t decode streams + concurrent 16K streaming prefill).
- Production launcher `/public/llm/ninfer-qwen4-35b-a3b-uncensored-q4.sh` (backup at `/public/llm/ninfer-qwen4-35b-a3b-uncensored-q4.sh.bak-20261208`) updated with `--stage-layers 21,19`, `--prefill-chunk 2048`, default `PROFILE=mesh-long` (`786432`), `mesh` (`524288`), `mesh-max` (`917504`), and `mesh-1m` (`1048576 --kv-resident 32768`). Rollback binary `/public/llm/ninfer-serve.pre-kvmem` untouched.
