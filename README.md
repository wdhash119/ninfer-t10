# NInfer-t10

C++/CUDA inference work aimed at the **NVIDIA Tesla T10 (SM75)**. The machine is a workstation with
4× Tesla T10 16 GB and nothing but PCIe between the cards. Current effort covers **Qwen4-35B-A3B**
(MoE + PLE n-gram table + Vision + MTP, with the NInfer v4 artifact/bundle format) alongside
**Qwen3.8-27B**: prefill, plain decode, MTP speculative decoding, 2TP+2PP mesh execution, and
storage/loading optimization across four cards. Every number here comes from a run measured on this
machine.

This is a **fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)**. 

The upstream documentation stays the reference for everything NInfer does; this README does not
replace it and does not claim that inherited features were checked on T10. What we maintain here is
narrower: configurations, kernels, performance reports and launch lines that have been measured on
T10.

## Goals

1. Optimize inference kernels for SM75: quantized GEMM, GGUF MMQ, NVFP4, GDN, attention, and the
   Tensor Core paths around them.
2. Optimize execution across cards: TP2/TP4, PCIe P2P, the load rank 0 carries, prompt partials,
   pipeline and scheduling.
3. Keep prefill and decode apart in the reporting. We write down prefill, plain decode, MTP decode,
   steady state and aggregate concurrent throughput as separate figures and never add them up.
4. Compare fairly on weights from the same source, with one fixture shared by the
   vLLM-2080Ti-Definitive build on this machine and the older NInfer paths.
5. Keep every experiment revertible. The default path adopts nothing that measured slower; an
   experimental kernel ships off, and we only discuss enabling it after it passes numerical
   validation.

## The machine the numbers come from

| Item | What we measured on |
|---|---|
| GPU | 4× Tesla T10 16 GB, TU102GL, SM75, 56 SM per card |
| Interconnect | PCIe Gen3, P2P available, no NVLink; bandwidth inside one bridge differs from bandwidth across bridges |
| Host | Debian 13, Xeon E5-2698 v3, 48 GB RAM |
| Build | CUDA 13.4 / NVCC 13.4.92, CMake, Ninja, GCC 14, `libzstd` (optional `liblz4`, `libxxhash`, `libcufile`) |
| Main models | Qwen4-35B-A3B (`Qwen4-35B-A3B-OpenUncensored` native split `.gguf-bundle` + `-dflash2.gguf-bundle`, plus `.ninfer` v4 bundle support); Qwen3.8-27B Coder390 q4lynn (and QUASAR NVFP4 comparison) |
| Main runtime | `build/apps/ninfer-serve`, with no NCCL dependency |

SM75 has none of the SM80 machinery: no `cp.async`, no `m16n8k16` or `m16n8k32`, no TF32 MMA, no
mbarrier. The T10 kernels run on `m16n8k8` FP16 Tensor Core, `m8n8k16` INT8 Tensor Core, `ldmatrix`,
DP4A and hand-built pipelines. An SM80+ kernel does not move over as it is.

## What runs today

### Qwen4-35B-A3B & NInfer v4 format (4× Tesla T10)

Merged on `master` (100% backward compatible with `.ninfer` v3), the **NInfer v4** container,
runtime, and Python toolchain implement six format and I/O optimizations targeting multi-GPU Turing
serving:

1. **Directory metadata compaction**: `binding_banks` / `use_banks` collapse 30,720 repeated MoE
   expert JSON entries into structured bank templates, wrapped in a Zstd-compressed v4 directory
   (`NINFER\0\4` 80-byte header). On Qwen4-35B-A3B `text`, directory storage shrinks from
   **7,182,803 B → 66,040 B (-99.1%)** and C++ `Reader` startup parse speeds up **3.18×**
   (`250.2 ms → 85.6 ms`).
2. **TP/PP topology physical reordering + 2 MiB hugepage alignment**: weights are laid out in
   load-stage order (`bootstrap → dense layers → TP4 rank-striped experts`), putting each GPU's
   64 experts per layer in one contiguous 4.22 GiB 2 MiB-aligned LBA block with `MADV_HUGEPAGE` and
   multi-object `Bindings::joint_piece()` (works across both `4TP` and `2TP+2PP`). Mid-load
   bandwidth rises from `1.66 GiB/s` (v3) to **`2.15–2.45 GiB/s`** (`2.24 GiB/s` measured on a
   512 MiB `io_uring O_DIRECT` contiguous TP0 expert read).
3. **Hot-clustered tiered mixed-precision PLE (`storage_mode: "tiered_v1"`)**: `ninfer-ngram-profile`
   clusters the top 8,000,000 hot n-gram rows (5.0% of 160M rows) at payload offset 0 in `gguf_q8_0`
   (`1.017 GiB`, 30 rows per 4 KiB page, zero page splits) followed by 152M cold rows in
   `gguf_iq4_nl` (`10.354 GiB`, 56 rows per 4 KiB page), decoded in one CUDA launch
   (`ops::ngram_embed_tiered_rows`). Total PLE storage drops from **20.27 GiB → 11.40 GiB
   (-43.7%)**; Disk `io_uring` 16-head lookup drops from `78.0 µs` avg / `415.3 µs` p95 to
   **`12.2 µs` avg / `19.5 µs` p95** (47.2% held-out hot-tier hit rate); `--ngram-residency ram-hot`
   sequentially streams the 1.14 GiB hot tier without an external profile, reducing live generation
   PLE stalls from **`30.41 ms → 0.34 ms` (89× lower)**.
4. **Hardware pre-packed layout & SM75 `fp16_mma` derived views**: `derived_views` attach
   architecture-tagged pre-packed weights (`row_split_panel4_v1` zero-permute and SM75 `fp16_mma`
   zero-conversion linear/cuBLAS FP16 Tensor Core path). The converted Qwen4-35B-A3B bundle carries
   **123 SM75 FP16 derived views** (11 text indexer/PLE, 111 Vision linear projections, 1 MTP
   indexer).
5. **Content-addressed `.ninfer-bundle` + XXH3-64 + seekable Zstd/LZ4**: `ninfer-bundle-v1`
   manifests deduplicate shared `text` / `ple` / `vision` / `draft` components under
   `blobs/sha256/`, every object carries an XXH3-64 checksum, and cold resources / Vision BF16
   weights use seekable 256 KiB Zstd chunks (`851.8 MiB → 665.8 MiB`, -21.8%). Total bundle size
   drops from **44.42 GiB → 33.775 GiB (-24.0%)** while reducing 4-GPU weight VRAM by **1.85–2.35 GiB**.
6. **Native `io_uring` & GPUDirect Storage (`cuFile`)**: `FileReadQueue` uses zero-bounce
   `IORING_OP_READ` with single-syscall submit+wait; `file_io` adds multi-chunk `read_direct` and
   `read_direct_batch`; `ExpertStream` batches async reads via `io_uring`; dynamic `libcufile.so.0`
   GDS (`NINFER_GDS=auto|on|compat|off`) falls back cleanly when `nvidia_fs` is absent.

#### Measured Qwen4-35B-A3B v4 vs v3 on 4× Tesla T10 (`build/apps/ninfer`, greedy, 256 tok)

| Workload | v3 Split (Disk PLE) | v4 Bundle (Tiered PLE) | Delta |
|---|---|---|---|
| TP=4 + MTP3 + Vision overlay (ZH) | `128.8 tok/s` decode, `569.7 tok/s` prefill, `25.1 s` startup, `30.41 ms` PLE stalls | **`136.3 tok/s`** decode, **`673.3 tok/s`** prefill, **`23.3 s`** startup, **`0.34 ms`** PLE stalls | +5.8% decode, +18.2% prefill, 89× less PLE stall |
| TP=4 + MTP3 (EN + Python) | `140.9 tok/s` decode, `24.4 s` startup, `11.99 ms` PLE stalls | **`149.8 tok/s`** decode (`RamHot`), **`22.9 s`** startup, **`0.28 ms`** PLE stalls | +6.3% decode, 43× less PLE stall |
| 2TP+2PP (`21,19`), `--spec none` (ZH) | `87.7 tok/s` decode, `25.78 GiB` GPU weights, `22.86 ms` PLE stalls | **`89.9 tok/s`** decode (`RamHot`), **`23.43 GiB`** GPU weights, **`0.31 ms`** PLE stalls | -2.35 GiB VRAM, 74× less PLE stall |
| Multimodal Vision (`hero_banner.jpg`) | — | Vision encode `1.2 s` (`1,073` tok), text prefill **`2.07k tok/s`**, decode **`134.8 tok/s`** (`52.2%` MTP3 acc) | 111 SM75 FP16 views + Zstd overlay verified |

#### Four production serving tiers for Qwen4-35B-A3B (4× Tesla T10, `ninfer-serve`)

All four tiers run `Qwen4-35B-A3B-OpenUncensored.gguf-bundle` (native split GGUF: `UD-Q4_K_XL` text + `Q8_0` PLE/MTP + `FP16` vision + `.nids` sidecar; `single` uses the companion `-dflash2.gguf-bundle`) via `/public/llm/ninfer-qwen4-35b-a3b.sh` with `--vision --vision-residency overlay --vision-embedding-cache`, `--prefill-cublas --prefill-chunk 2048 --concurrent-prefill`, `--expert-residency device`, `--ngram-ram-mib 2048`, and `NINFER_GGUF_MARLIN=0` (live `/v1/chat/completions`, `2,101` prompt / `256` output tokens, greedy; see [the 2026-12-14 report](docs/performance/tesla-t10-upstream-merge-2026-12-14.md)):

| Tier (`PROFILE`) | Goal | Lanes | Context / lane (GPU KV pool) | Topology & precision | Spec | Startup | C1 Prefill / Decode | C*n* Decode (sum / wall) | Min free VRAM |
|---|---|---:|---|---|---|---|---|---|---:|
| `single` (`turbo`) | 1-lane max decode speed | 1 | **1M** (`1,048,576` GPU) | `2TP+2PP (19,21)`, `rk8v4`, `bf16/int8` | `dflash2` (7) | `26.1 s` | `1,852.9` / **`93.5 tok/s`** *(acc 0.22)* | — | `2,828 MiB` |
| `fast` | 2-lane speed & huge KV | 2 | **1M** (`2,097,152` GPU) | `2TP+2PP (21,19)`, `rk8v4`, `bf16/bf16` | `none` | `24.0 s` | `1,907.7` / `90.5 tok/s` | **C2**: **`169.2`** / `161.2 tok/s` (`84.6`/lane) | `1,928 MiB` |
| `balanced` *(default)* | 4-lane speed, precision & context | 4 | **512K** (`2,097,152` GPU) | `2TP+2PP (21,19)`, `rk8v4`, `bf16/bf16` | `none` | `23.0 s` | **`2,088.5`** / `90.5 tok/s` | **C4**: **`263.1`** / `242.1 tok/s` (`65.8`/lane) | `1,810 MiB` |
| `long` | 4-lane max GPU-resident context | 4 | **768K** (`3,145,728` GPU) | `2TP+2PP (21,19)`, `rk4v4`, `bf16/int8` | `none` | `23.0 s` | `2,082.2` / `90.4 tok/s` | **C4**: **`262.1`** / `240.6 tok/s` (`65.5`/lane) | `1,050 MiB` |

### Qwen3.8-27B production route

We recommend **q4lynn NInfer + TP4 + INT8 KV + MTP3**.

- 8K prefill at C1: about **1200 tok/s**
- 64K prefill at C1: about **1060-1080 tok/s**
- 4K MTP3 decode: about **96.6 tok/s**
- the fixed NIAH answer stays `ORCHID=493817; COLOR=COBALT`

The flags that carry it:

```text
--tensor-parallel-prompt-partials int8
--tensor-split 0.8,1,1,1
--spec mtp --draft-tokens 3 --adaptive-mtp
--ngram-draft-tokens 0 --mtp-attention-window 4096
```

An uneven `--tensor-split` is validated at C1. Under C4 with CUDA Graph the split has to be the even
`1,1,1,1`, otherwise GGUF shapes can mismatch. The long configuration (262K context, C4, vision,
CUDA Graph) starts and passes an API smoke test with little memory left over.

### The conservative quality tier

INT8 and BF16 prompt partials change how the reduction associates. A matching fixed NIAH answer is
not a claim of lossless math, and full perplexity has not been rerun. Where output quality is the
constraint we start from:

```text
--tensor-parallel-prompt-partials bf16
```

which measured about **1060 / 992 tok/s** for 8K and 64K prefill.

### Experimental routes

| Route | Where it stands | Switch |
|---|---|---|
| GGUF SM75 Marlin-like | correct numerically; about 759 tok/s at 8K against roughly 912 for MMQ | `NINFER_GGUF_MARLIN=1` |
| NVFP4 SM75 QPN | about 60.5 tok/s once the codec is vectorized, against 67.6 for W4A8 | `NINFER_NVFP4_QPN=1` |
| QUASAR NVFP4 W4A8 | good for comparing INT8 kernels, no replacement for q4lynn | `--nvfp4-w4a8-int` |
| row-FP8 | regresses on SM75 | not recommended |

The production defaults stay on **GGUF MMQ and the existing W4A8 paths**. Marlin, QPN and the other
numeric paths do not turn themselves on.

## Quick start

### Build

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS_RELEASE="-O3 -DNDEBUG"
cmake --build build --target ninfer ninfer-serve ninfer-ngram-profile ninfer-calibrate -j16
```

Configure requires `libzstd-dev` (for v4 directory & seekable chunk compression) and refuses to run
without the pinned media archives (`third_party/media-sources/`: FFmpeg 9.0.2, dav1d 1.5.4 and,
since the 2026-11-27 upstream merge, Mbed TLS 4.3.0). Fetch them once per checkout with
`scripts/fetch-media-sources.sh` ([upstream's build guide](docs/build-linux.md)); the build itself
never downloads anything.

Run the C++/Python v4 verification suite (including XXH3 parity against `libxxhash.so.0`, SM75
native `QType::FP16` linear, tiered PLE CUDA kernel, seekable Zstd/LZ4, and `.ninfer-bundle`
interop):

```bash
cmake --build build --target ninfer_artifact_v4_interop_test -j16
PYTHONPATH=. pytest tests/artifact/
```

After an upstream merge, run `build/apps/ninfer-calibrate --device 0` once. The calibrated
`nvidia-tesla-t10-sm75` entry is keyed to the build's route-catalog digest, and an entry measured
against another catalog is ignored, which leaves the engine timing the routes at every start
(273 s instead of 39 s). The 2026-11-27 merge moved the digest `b70799ec7029a5c2` →
`04dc2a532ffaf48d` and the entry from 87 keys to 125; see
[the merge report](docs/performance/tesla-t10-upstream-merge-2026-11-27.md). Whether a merge moved
the digest is one startup line away, not a measurement: start any build and read the first lines for
`device profile nvidia-tesla-t10-sm75: 144 routed keys` (accepted) or for `was calibrated against
route catalog …, this build's is …; it is ignored` (refused). Read it before spending a calibration,
and build `ninfer-calibrate` in the same pass: a target list that stops at
`ninfer-serve` leaves the calibration app on the previous build's version header.

### Convert & inspect a Qwen4-35B-A3B v4 bundle

```bash
# GPU-accelerated conversion to content-addressed .ninfer-bundle (TP4 stripes, tiered PLE, SM75 FP16 views)
PYTHONPATH=. python3 tools/convert_jumping_omni_v4.py \
  --hf-dir /path/to/jumping-omni-qwen4-35b-a3b-uncensored \
  --out-dir /path/to/output-dir \
  --bundle-name jumping-omni-qwen4-35b-a3b-uncensored \
  --hot-rows 8000000 --tp-ranks 4

# Verify every blob SHA-256, object XXH3-64, and compressed chunk checksum
PYTHONPATH=. python3 -m tools.artifact.inspect --verify \
  /path/to/output-dir/jumping-omni-qwen4-35b-a3b-uncensored.ninfer-bundle
```

### Start Qwen4-35B-A3B (default `balanced` 4-lane 512K tier)

```bash
BUNDLE=/path/to/Qwen4-35B-A3B-OpenUncensored.gguf-bundle

NINFER_GGUF_MARLIN=0 build/apps/ninfer-serve "$BUNDLE" \
  --model-id Qwen4-35B-A3B --host 0.0.0.0 --port 8123 \
  --devices 0,1,2,3 --tensor-parallel --tensor-split 1,1,1,1 \
  --expert-residency device --ngram-ram-mib 2048 \
  --vision --vision-residency overlay --vision-embedding-cache \
  --tensor-parallel-prompt-partials bf16 --tensor-parallel-decode-partials bf16 \
  --prefill-cublas --prefill-chunk 2048 \
  --max-context 524288 --kv-capacity auto --kv-headroom-mib 1024 --kv-dtype rk8v4 \
  --max-concurrency 4 --device-state-slots 2 \
  --concurrent-prefill --decode-rounds-per-prefill 8 \
  --stage-layers 21,19 --spec none

# Or use the 4-tier launcher directly:
PROFILE=single|fast|balanced|long /public/llm/ninfer-qwen4-35b-a3b.sh
```

### Start the Qwen3.8-27B C1 optimized configuration

```bash
MODEL=/path/to/qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer   # from the nerkyor release, see Weights

build/apps/ninfer-serve "$MODEL" \
  --devices 0,1,2,3 --tensor-parallel \
  --tensor-split 0.8,1,1,1 \
  --tensor-parallel-prompt-partials int8 \
  --prefill-cublas --prefill-chunk 4096 \
  --embedding-residency host \
  --max-context 66560 --kv-capacity auto --kv-dtype int8 \
  --max-concurrency 1 \
  --spec mtp --draft-tokens 3 --adaptive-mtp \
  --ngram-draft-tokens 0 --mtp-attention-window 4096
```

For C4, change `--tensor-split` to `1,1,1,1`. 

## Weights and baselines

### The main artifact

[nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2](https://huggingface.co/nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2)
`Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP.ninfer`, under `GGUF-NInfer/`. The same release carries the other
LynnStyle tiers, their GGUF twins, and the INT8/INT4/NVFP4 trees.

### The QUASAR experimental artifact

```text
qwen3_8_27b_nvfp4-quasar-proposal.ninfer
```
[wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3](https://huggingface.co/wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3)

Its INT8 comparison route:

```bash
build/apps/ninfer-serve /path/to/qwen3_8_27b_nvfp4-quasar-proposal.ninfer \
  --devices 0,1,2,3 --tensor-parallel \
  --nvfp4-w4a8-int \
  --spec mtp --draft-tokens 4 --kv-dtype int8
```

## What changed upstream

Upstream moves fast; this fork takes it in whole merges and measures what lands on a Turing card.
The most recent batch is **101 commits through `8b469b52a` (upstream `2026-12-15.1` and later
master), merged as `5741a8434`**: native FP8 Qwen4 experts and the `--ada-fp8-fallback` A16/Int8
route, a shared streamed-KV pool and shared context store when per-sequence pools do not fit,
pinned host snapshot storage, `--copies` serving one model on several device lists behind one
name, dense grouped Q5_K calibration (`gguf_grouped_columns/q5_k`), and frontend tool-call
envelope updates including open-thinking calls ending in every markup. The new catalog key moved
the T10 digest `f6b3f6b11c7a36c2` → `8207fcff91ef863b`; the T10 profile was re-measured after the
merge (145 keys in 431.4 s, catalog `8207fcff91ef863b`). See [the 2026-12-15 merge report](docs/performance/tesla-t10-upstream-merge-2026-12-15.md).
Before it, the **165 commits / 64 PRs through `63d1f4663` (upstream `2026-12-14.3` + PR #831),
merged as `723ec0eea`**: Qwen4 gains `KvPages` shared live KV and retained prefix
branches (PR #828), concurrent prefill turns on by default (PR #814), QSA indexer scores are
bounded for device-resident experts at any KV residency (PR #813), `--vision-embedding-cache`
caches encoded vision embeddings in host RAM (PR #805), and upstream adds optional DMTP draft
models, the `banned_scripts` filter, Ada FP8 opt-in flags, and strict Qwen tool-call delimiters.
The route catalog digest stayed at `be91e7e60c67d763` (`144 routed keys`), so the calibrated T10
profile survived without re-measuring. Preceding T10-side work (`2bec46191..53ef65575`) reduced
register pressure in `hyper_connection` Q8 up-mix, added `Q8_0` GGUF codebooks in the candidate
selector and direct FP32 output in `moe_experts_gguf_part`, and brought native GGUF DFlash2
(`4TP`/`2TP+2PP`) alongside 2PP pipelined decode CUDA graphs; see
[the 2026-12-14 merge & 4-tier serving report](docs/performance/tesla-t10-upstream-merge-2026-12-14.md).
Before it, **69 commits through `0d4225d0d` (upstream `2026-12-08.2` → `2026-12-10.1`),
merged as `4a3a6b0d6`**: Pascal `sm_60`/`sm_61` becomes a build tier of its own, with SIMT linear,
GGUF FlashAttention, the 48 KiB shared-memory guards, GTX 1080 Ti and Tesla P40 profiles and CUDA
12.9 packaging; an `sm_89` optimization branch arrives behind strict opt-in guards; MTP and DFlash2
draft tokens are selected on the vocabulary shards, so a TP head exchanges ordered keys instead of
whole logit shards; the A40 profile gains the `gguf_projection/*` route keys; and the serving side
accepts compressed System One requests, single-level scores, and pins host images on demand under
WDDM. None of the new tiers is this machine: what the Pascal work cost here is twelve conflicted
files, mostly because it renamed the pre-Turing catalog gate and generalised the executor for a flat
TP layout, and what it gave is `core::device_poll_pause`, which spins Pascal cards on the global
timer instead of not pausing at all. The new profile keys are the 2048- and 2560-wide shapes, so the
T10 entry grew to 144 keys and the digest moved `233549f6dff80811` → `be91e7e60c67d763`; it was
measured again (144 keys in 250 s), and 44 of the 60 band changes sit in the GGUF MoE column
products ([the merge report](docs/performance/tesla-t10-upstream-merge-2026-12-11.md), which also
carries the two merges that conflicted only at compile time). Before it, **68 commits through
`ca4b29d3c` (upstream `2026-12-06.3` → `2026-12-07.2`), merged as `9241a8fc2`**: a decode step reads
a pass's weights into the L2 cache ahead of the kernels that take them, several sequences' one-token
parts take a projection or a convolution in one call, a conversation's context images share host
pages by default, the GDN and GGUF MoE workspaces are sized by the shapes a rank actually runs, and
Qwen4-35B-A3B gains ModelOpt NVFP4 imports with published GSQ-RCO IQ2_S and IQ3_S artifacts. The
read-ahead reaches none of this machine: its floor is a 16 MiB cache, the T10 has 4 MiB, and a rank
under tensor parallelism creates no lanes at all, so what remains open here is the batched one-call
decode. Its catalog digest did move, after upstream pruned two small-T attention candidates, so the
T10 entry was measured again (125 keys in 241.8 s, `b6194792580e7d69`); [the merge
report](docs/performance/tesla-t10-upstream-merge-2026-12-07.md) carries that, the startup and
capacity comparison, and the test classification. Before that, **45 commits through `009f86c48`
(upstream `2026-12-05.6`), merged as `5894379`**: every request in a prompt pass samples its own
first token, a context cache may hold
more requests than the serving batch, the context lookup widths are sized from the batch (the 8 GB
tier takes them from the measured route), Qwen4's Vision tower streams over pipeline stages with an
optional host copy beside the experts, expert streams are built and published outside the global
lock, and the WDDM graph-replay expert copy is fixed. Its catalog digest did not move, so the
calibrated T10 profile survived it; the mesh re-check that came with it is in
[the mesh report](docs/performance/tesla-t10-qwen4-tp2pp2-2026-12-06.md). The preceding **8-commit
batch (`6a5a4feb`, merged as `f5c095fc`)** published loop adapters for Qwen3.8-Flash-Next and
Inkling 2 window-decode splits that fill one wave with at most 12 splits. The **269-commit batch
(`2026-11-20.1` → `cbb6b024`)** added:
Ternary Bonsai 2.5 (`PTQ1_0`, `PQ2_0`), Inkling 2 Mini with MXFP8 expert banks, Qwen3.8-Flash-Next
span progress, WDDM expert delivery graphs, Volta far-field attention, qwen4_exp tensor-core prompt
attention on Turing, an Mbed TLS/cpp-httplib media fetch path, and static CUDA/cuBLAS linking.
What reaches this line from it is narrow: the GGUF vector path was rewritten around our opt-in SM75
Marlin branch without touching it, and the route catalog gained the `gguf_moe_columns/*` keys, which
invalidated the calibrated T10 profile. [The merge
report](docs/performance/tesla-t10-upstream-merge-2026-11-27.md) carries the measurement, the
digest move, and the recalibration;
[2026-11-20](docs/performance/tesla-t10-upstream-merge-2026-11-20.md) is the merge before it. The
entry has moved four times since (144 keys, `be91e7e60c67d763` today); the 2026-12-06 batch is the
counterexample, a merge whose digest did not move, so the stored entry was accepted as it stood. The
check is one startup log line, not a re-measurement: see the calibration note in
[Build](#build) and [the 2026-12-11 report](docs/performance/tesla-t10-upstream-merge-2026-12-11.md).

## Where this comes from

### Direct lineage

| Project | Relation |
|---|---|
| [Neroued/ninfer](https://github.com/Neroued/ninfer) | the original NInfer project |
| [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) | the direct upstream of this fork, supplying model execution, serving, quant formats, conversion tools and the test framework |

### Implementations we read

| Reference | What it contributed |
|---|---|
| vLLM-2080Ti-Definitive | SM75 Marlin, FP8/W4A16, TP all-reduce, FlashQLA, performance baselines |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | vLLM's architecture and its Turing Marlin work |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the GGUF format, MMQ/MMVQ, how quantization kernels are organized |
| ninfer-v100xN | NVFP4 QPN, the T9-64 packed projection, MTP, TP push, sum/norm fusion, and how its results were accepted |
| [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) | TurboMind/QPN, E2M1/E4M3 codec, communication and reduction mechanics |
| [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) | QPN layout, K partitioning, separate accumulation chains, fragment organization |
| `geoffwatts/ninfer-v100`, `plus1998/Ninfer-V100-Duo` | study references for V100 scheduling, communication and optimization |
| CUTLASS / ggml / FlashQLA-SM70-SM75 | Tensor Core tiles, GGUF kernels, GDN prefill |

Reading a reference is not porting. Volta's `m8n8k4`, its tile shapes and occupancy, the NVLink
thresholds and SM80's async pipeline all stop being true on T10.

## Performance reports

Recent T10 reports live in `docs/performance/`:

- `tesla-t10-upstream-merge-2026-12-15.md`: 2026-12-15 upstream merge (`5741a8434`, 101 commits,
  through upstream `2026-12-15.1`+): FP8 experts, shared streamed-KV pool/context store, host
  snapshots, `--copies`, grouped Q5_K calibration; T10 profile recalibration
- `tesla-t10-upstream-merge-2026-12-14.md`: 2026-12-14 upstream merge (`723ec0eea`, 165 commits /
  64 PRs, catalog digest unchanged at `be91e7e60c67d763`), T10 SM75 & native GGUF DFlash2 updates,
  and live 4-tier (`single`/`fast`/`balanced`/`long`) VRAM and throughput verification on 4× T10
- `tesla-t10-qwen4-opt-2026-12-08.md`: 4× T10 Qwen4-35B-A3B 2TP+2PP (`21,19`) 2-wave decode & 1M streamed KV optimization
- `tesla-t10-qwen4-speculative-decoding-2026-12-07.md`: Qwen4-35B-A3B speculative decoding ladder on T10
- `tesla-t10-qwen4-vision-overlay-2026-12-07.md`: Qwen4-35B-A3B Vision overlay streaming on 4× T10
- `tesla-t10-qwen4-tp2pp2-2026-12-06.md`: Qwen4-35B-A3B 2TP+2PP mesh evaluation
- `tesla-t10-qwen4-concurrency-2026-12-05.md` / `tesla-t10-qwen4-2026-12-04.md`: initial Qwen4-35B-A3B bring-up & concurrency curves
- `tesla-t10-upstream-merge-2026-12-11.md`: 2026-12-11 upstream merge (69 commits), the 144-key T10
  profile, the launcher rewrite that moved the live tier to `balanced`, that tier's first gate rows
  (88.7 / 141.0 / 237.6 tok/s at 1 / 2 / 4 clients, and a 409 ms C4 first token) and the idle-card
  sweep (456/486)
- `tesla-t10-upstream-merge-2026-12-07.md`: 2026-12-07 upstream merge and T10 profile recalibration
  (125 routed keys, catalog `b6194792580e7d69`)
- `tesla-t10-2026-11-14.md`: the first pass at SM75 TP prefill optimization
- `tesla-t10-part-projections-2026-11-14.md`: part projections and the cuBLAS paths
- `tesla-t10-mtp-concurrency-2026-11-15.md`: MTP against a concurrency matrix
- `tesla-t10-same-hf-comparison-2026-11-15.md`: comparison on weights from the same source
- `tesla-t10-definitive-baseline-2026-11-15.md`: the corrected Definitive baseline
- `tesla-t10-prefill-formats-engine-2026-11-15.md`: weight formats and the prefill engine
- `tesla-t10-sm75-marlin-prototype-2026-11-15.md`: the Marlin-like prototype
- `tesla-t10-survey-quasar-prompt-partials-2026-11-15.md`: prompt partials and tensor-split
- `tesla-t10-v100xN-quasar-portability-2026-11-15.md`: what ports from V100
- `tesla-t10-turing-qpn-first-stage-2026-11-15.md`: the first QPN stage
- `tesla-t10-turing-qpn-stage2-2026-11-15.md`: the vectorized codec and paired SwiGLU
- `tesla-t10-turing-qpn-stage3-2026-11-15.md`: K split and fragment sharing, which regressed

Upstream documentation starts at [docs/README.md](docs/README.md).

## License and thanks

The upstream `LICENSE`, `CONTRIBUTORS.md` and the notices under `third_party` stay where they are.
Code, algorithm notes and comments taken from reference implementations keep their original
attribution, and the license for a given file follows the project that file came from.

NInfer and this fork are licensed under Apache-2.0. See NOTICE for required attribution; 
third-party dependencies retain their own license files.