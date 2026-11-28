---
name: artifact-manifest-name-pairing
description: A v3 artifact names tensors only by opaque id; the only name-to-bytes mapping is `bindings` (plus `uses` for liveness), the offsets are payload-relative, and unrelated weights of equal shape sit at relative L1 1.414 - which is what made an earlier q4_K block validation meaningless
type: fact
---

`tools/artifact/bindings.py` (added 2026-11-29) is the resolver: `ParameterMap.artifact(path)`
gives `bindings` (parameter -> one object, or byte-part ranges into a shared object), `uses`
(which parameters a component actually consumes), and `read(name)`. Three traps it exists to
close, all of them hit in practice:

1. **Offsets are payload-relative.** The payload begins at `filesize - files[0].payload_bytes`
   (339,968 on the production artifact). `Artifact.read_object` already handles this; hand-rolled
   `seek(offset)` reads land in the header and look like a layout bug (absmean 1e6).
2. **Shape does not identify a tensor.** The first `gguf_q4_k` object with shape [5120, 17408] is
   `text/layers/12/mlp/down` (`weight/000250`); layer 3's `down` is `gguf_q8_0`
   (`weight/000168`). Comparing the two gave relative L1 **1.416** - the independent-sample value
   (sqrt(2) = 1.41421 for zero-mean gaussian weights) - and that number was then used to argue
   about block layout. Any paired/unpaired comparison should be reported against that baseline:
   wrong-layer controls land at 1.39-1.42, a real pair at 0.05-0.10.
3. **Names are packed and shared.** `mlp/gate` + `mlp/up` bind two row-halves of one
   `(34816, K)` object, and the qkv(z) quartet shares one object; so the *parameter* shape is the
   sum of its binding ranges, not the object shape (`logical_shape()`), and a byte census keyed on
   parameter names double-bills shared objects unless each object id is counted once.
   `uses` is what separates a live weight from dead weight (vision tower, unused heads).

Separately, the FP8 reference source
(`/public/llm/models/qwen/qwen3.8-27b-merkyor-coder390/FP8`) is **not** the base the GGUF-block
artifact was quantized from (`provenance.sources.base` = a BF16 model that is not on this box,
and `provenance.sources.gguf` = `/opt/coder390/Q4LynnStyle/...gguf`, also absent). Measured with
the artifact's own `gguf_q8_0` tensors - which are ~0.006 from their own source by construction -
the FP8-vs-base difference is **0.063 (MLP down/gate) and 0.047-0.049 (attention key/value/output)**
in relative L1. That is a floor under *every* source-referenced quantization error on this box:
an artifact q6_K tensor measures 0.0635 against the FP8 source even though the reader is byte-exact.
`weight_scale_inv` must be expanded per (128x128) tile, and note `arr[:n]` always slices axis 0 -
clip axis 1 with `[:, :n]`. The index also interleaves components: `mtp.layers.0.mlp.down_proj.weight`
matches the suffix `layers.0.mlp.down_proj.weight` and carries **no** FP8 scale (it is bf16), so
filter by namespace (`model.language_model.`) or the pairing is silently wrong.

**Why**: two rounds were spent on "the block layout is wrong" when the layout was right and the
*comparison* was wrong; the fix is a pairing and a floor measurement, both free (no GPU).

**How to apply**: before quoting any quantization error, say (a) which object id the bytes came
from and which parameter names bind it, (b) what the wrong-layer control gives, and (c) what the
q8_0 floor for that role is, then refer numbers to the base rather than to the FP8 export.
Related: [[t10-q6k-to-q4k-requant-route]], [[t10-decode-c8-bandwidth-saturation]]
