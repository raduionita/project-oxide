# Update 0.1.0 - Foundation

**Status:** done. Prove the machine envelope before any model work.

## Specs

**Goal.** Stand up the workspace, the Metal layer, the memory ledger and the first kernels, and prove the numbers the later engine depends on: copy bandwidth, pipeline caching, zero-copy shard mapping and a memory plan that refuses instead of swapping.

**Scope.** 12 crates on edition 2024; `oxide-metal`, `oxide-tensor`, `oxide-io`, `oxide-engine`, `oxide-cli`; `xtask` with `metal`, `digest`, `floors`, `bench`, `ci`; the first quantized GEMV; the three target model configs.

## Decisions

None recorded separately.

## Tasks

All shipped.

- `oxide-metal`: device and capability probe, shared/no-copy buffers, queue and encoders, GPU timestamps, `metallib` pipeline creation, `MTLHeap`, `MTLResidencySet`, `MTLBinaryArchive`, `MemoryInfo`.
- `oxide-io`: safetensors header parser, one buffer per shard, typed MLX `config.json`, header-only load estimate.
- `oxide-engine`: memory snapshot and budget ledger, the single source for every frontend.
- `oxide-cli`: `info`, `model inspect|plan|list`, `bench micro copy|mem|fill|gemv`, `bench cache`, `logit info|compare|selftest`.
- `xtask digest` writing `kernels.lock`; floor schema; pinned revisions.

## Validation

M3 Max 40c / 64 GB, macOS 27.0.1:

- copy 344.6 GB/s, 86% of the 400 GB/s peak; 4-bit GEMV at M=1 387-391 GB/s, 97-98% of peak on 288 MiB.
- fill 64 MiB in 0.210 ms; pipeline archive 20.2 KiB cold 1.6 ms to warm 0.2 ms, proven with `FailOnBinaryArchiveMiss`.
- 27B shard set (3 shards, 15.0 GiB, 1,532 tensors) maps zero-copy in 10.8 ms.
- `model plan --ram 32G --ctx 32K`: Qwen4 RESIDENT at 19.9 of 27.2 GiB, Qwen3.8-27B 19.0 GiB, Flash-Next PARTIAL 33%.
- digest `0618a06325afdb45`; `cargo xtask ci` green.

Gates: all passed.
