# Vendored KVMem core

`kvmem/` is the portable, host-first KVMem core (KV history in RAM/SSD, layerwise recall,
checkpoint policy) that the Engine's `--kvmem` path builds on. It is a copy, kept byte-for-byte
with its source, and it is the whole of KVMem's own code in this tree: everything else KVMem needs
lives in `src/models/qwen3_5/program/storage/`, `src/serve/`, and the engine, where it is ordinary
NInfer code.

| | |
| --- | --- |
| Source | `kvmem/kvmem` in the KVMem repository (upstream `kvmem/kvmem`) |
| Taken at | `f2200851` (2026-12-07); the core itself last changed in `90f6220b` (2026-12-05) |
| Patches applied | none — the copy is unmodified |
| Consumer | the `kvmem` CMake target, added by the top-level `CMakeLists.txt` |

CMake resolves the core through the cache variable `NINFER_KVMEM_SOURCE_DIR`, which defaults to this
directory. Point it at another checkout to build against an unvendored core:

```
cmake -DNINFER_KVMEM_SOURCE_DIR=/path/to/kvmem/kvmem ...
```

## Re-syncing

The core carries no NInfer-specific code, so a re-sync is a copy plus a rebuild, not a rebase:

```
rsync -a --delete /path/to/kvmem/kvmem/ kvmem/
```

Then check the two places where the seam can move: the recall contract in
`include/kvmem/memory_contract.hpp` and `kvmem_enable_cuda_recall()` in the core's `CMakeLists.txt`
(both are the interface the Engine's `kvmem_window.cpp` and the Program's storage layer call), and
re-run the KVMem smoke: `apps/ninfer-serve --kvmem-capabilities`, then a `--kvmem
--kvmem-recall-strategy layerwise` startup on a device.
