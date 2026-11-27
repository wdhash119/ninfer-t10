---
name: eval-gpqa-env
description: The GPQA eval campaign needs eval/.venv with evalscope, and the Tencent PyPI mirror serves byte-unstable word2number zips, so hash verification always fails unless that one package comes from pypi.org
type: gotcha
---

`eval/run_qwen3_8_27b_gpqa_budgets.sh`-style campaigns require three files that do not exist in a
fresh checkout: `eval/.venv/bin/python`, the artifact they hardcode, and a reachable dataset hub
(`eval/configs/qwen3_8_27b_nvfp4_gpqa_budgets.yaml` pulls `gpqa_diamond` with
`dataset_hub: modelscope`).

Installing `eval/requirements.txt` fails on this box with
`ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE` on `word2number`
(a dependency of evalscope 1.10.0, not only of its extras). The configured index is
`https://mirrors.cloud.tencent.com/pypi/simple` and its `word2number-1.1.zip` hash differs on every
fetch (two attempts gave two different `Got` values), so the mirror check can never pass.

**Why**: pip verifies the `#sha256=` fragment the index puts in the download URL, and that mirror's
zip is not byte-stable — a plain retry never helps, which makes this look like a flaky network when
it is not.

**How to apply**: install the offending package from PyPI first, then install the rest from the
mirror, so the second pass finds it already satisfied:

```bash
eval/.venv/bin/python -m pip install --no-cache-dir --index-url https://pypi.org/simple word2number
eval/.venv/bin/python -m pip install --no-cache-dir evalscope==1.10.0 PyYAML==6.0.3 rich==15.0.0
```

The campaign script also hardcodes `out/qwen3_8_27b_nvfp4.ninfer` and port 18080 (it refuses to run
if something healthy is already on 18080), so point a copy of it at the artifact under test.

**Related**: [[production-t10-instance-launch]]
