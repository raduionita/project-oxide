# 0.1.0 - Foundation

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Build

- [x] Cargo workspace, 12 crates, `rust-toolchain.toml`, edition 2024, lints
- [x] `xtask` with `metal`, `digest`, `floors`, `bench`, `ci`
- [x] `oxide-metal`: device, queue, buffers, heap, residency set, PSO, capability probe
  - [x] device + capability probe + shared/no-copy buffers + blit bench
  - [x] command queue / command buffer / compute + blit encoders, GPU timestamps
  - [x] shader library load from embedded `metallib`, function lookup, pipeline creation
  - [x] `MTLHeap` sub-allocation, `MTLResidencySet` add/remove/commit/request/end
  - [x] `MemoryInfo` (`os_proc_available_memory` with VM fallback; returns 0 on macOS 27)
- [x] `oxide-metal`: `MTLBinaryArchive` load/store for pipeline cache
- [x] `oxide-tensor`: `DType`, `Shape`, `Strides`, `TensorView`, quant metadata
- [x] `oxide-io`: safetensors header parser + zero-copy shard mapping (one buffer per shard)
- [x] `oxide-io`: MLX `config.json` typed parse (quant, rope, layer_types, experts, PLE)
- [x] `oxide-io`: `LoadEstimate` from headers only (<100 ms, no weights)
- [x] `oxide-engine`: `MemorySnapshot` + budget ledger (single source for all frontends)
- [x] `oxide-cli`: `info`, `model inspect`, `model plan`, `model list`, `bench micro copy|mem|fill|gemv`, `bench cache`, `logit info|compare|selftest`
- [x] `metal/bench/fill.metal` + end-to-end dispatch proof (`oxide bench fill`)
- [x] `xtask digest` → `kernels.lock` (FNV-1a manifest of `.metal` sources)
- [x] `tests/floors/` schema (kapitsa-derived gate block)
- [x] `logit_dump` / `logit_compare` tooling skeleton (`oxide logit info|compare|selftest`)
- [x] Pin model revisions and emit `tests/fixtures/*/config.json` for the three target models

## Read (reference gap closure)

- [x] mtplx `generation.py` + `mtp_patch.py` → MTP tensor layout (docs/PHASE0_NOTES.md)
- [x] splash `runtime/model/ExpertStore.hpp` → slot/lease protocol (docs/PHASE0_NOTES.md)
- [x] Strata `suffix_drafter.cpp` → n-gram proposer (docs/PHASE0_NOTES.md)
- [x] kapitsa `tools/logit_floors/*.json` → floor schema (docs/PHASE0_NOTES.md)
