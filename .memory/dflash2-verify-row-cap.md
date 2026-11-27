---
name: dflash2-verify-row-cap
description: DFlash2 speculative decoding on 4xT10 collapses ~2.5x once verification rows per round exceed 8; the cause is a q4/q5 GEMM route bucket, one line of which recovers 40-43%
type: fact
---

Measured on 2026-11-27 with 12 points x 2 rounds (each round agreed within 0.2 tok/s). Rows per
round = `concurrency x (draft tokens + 1)`. Artifact `coder390-fp8-to-q4q5-dflash2.ninfer`
(same coder390 weights as production, row-split, DFlash2 drafter as an artifact component):

| config | rows | tok/s per stream | aggregate |
|---|---:|---:|---:|
| MTP3 (control) | 4 | 80.6 | - |
| dflash2/3, /5, **/7** | 4, 6, **8** | 79.6, 94.3, **135.8 (+68%)** | - |
| dflash2/9 | 10 | 51.2 | - |
| dflash2/3 @ C2 | 8 | 51.8 | 104.6 |
| dflash2/5 @ C2, /7 @ C2 | 12, 16 | 23.9, 25.6 | 47.4, 49.6 |
| **dflash2/1 @ C4** | **8** | 31.7 | **126.7** |
| dflash2/3 @ C4 | 16 | 19.1 | 75.8 |

Every fast point has <= 8 rows; every point past 8 falls off ~2.5x. The nvfp4 artifact reproduces it
independently (C1 d7 = 8 rows -> 75.0, C1 d9 = 10 rows -> 48.7, C2 d7 = 16 rows -> 42.0), and the
+68%/+76% single-stream gain over MTP3 agrees across the two artifacts.

**It is a DFlash2-path defect, not an engine or hardware limit**: the production MTP path has no such
cap — C4 with 16 rows is the best aggregate measured (245.9), where dropping to 8 rows costs 23%
(190.0) and 12 rows sits in between (228.3).

**Why**: without this, DFlash2 looks like a lost concurrency lever (C2 aggregate 49.6 vs MTP3 112.5)
and the +68% single-stream number looks like it cannot reach the concurrency KPI at all.

**How to apply**: (1) do not conclude "DFlash2 is bad for concurrency" — the C2 numbers were all
above 8 rows; (2) until the route fix is promoted, the policy is `drafts = 8 / concurrency - 1`
(C1 -> 7, C2 -> 3, C4 -> 1); (3) the cap is **located**: above 8 verification rows the q4/q5
projections leave the small-M kernels and fall into `*_a16_sliced_k_mma_kernel`, ~6x per launch; see
[[q4-q5-small-m-route-bucket]] for the one-line change and its measured +40-42%. Even after it, C2
prefers 3 drafts (104.6 aggregate) over 7 (69.5), so the policy stays until q5's small-M path is
extended too. Note `run_night.py`'s SKIP logic treats a failed point as done, so delete the point
directory before re-running a block.

**Related**: [[production-t10-instance-launch]],
[the night results](../docs/performance/tesla-t10-p0-night-2026-11-27.md)
