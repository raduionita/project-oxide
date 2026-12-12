# 0.1.0 - Foundation

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured (M3 Max 40c / 64 GB, macOS 27.0.1)

copy 344.6 GB/s = 86% of 400 GB/s peak (gate passed); Metal Toolchain 27B47 installed; 2 shaders compiled to a 12,314-byte `default.metallib`; end-to-end fill kernel 64 MiB in 0.210 ms GPU (≈305 GB/s write) with pipeline compile 48.5 ms; 4-bit GEMV at M=1 387–391 GB/s = 97–98% of peak on 288 MiB of weights (0.78 ms/iter, median of 5 warmed passes, 2% spread; a cold first run reports ~310 GB/s); `kernels.lock` digest `0618a06325afdb45`; pipeline archive 20.2 KiB takes cold compile 1.6 ms → warm 0.2 ms (8.5×, `FailOnBinaryArchiveMiss` proves the hit); 27B shard set (3 shards, 15.0 GiB, 1,532 tensors) maps zero-copy in 10.8 ms (gate <3 s); Qwen4-35B-A3B real config parsed (40L = 10 attn / 30 GDN, 256 experts × 8, PLE 10.7 GiB streamed); `model plan --ram 32G --ctx 32K` → RESIDENT, 19.9 GiB used of 27.2 GiB budget; Qwen3.8-27B RESIDENT 19.0 GiB; Flash-Next PARTIAL 33% at 4.9–7.9 tok/s (66% expert hit); 20 GiB buffer measured 5.7 GiB of headroom reclaimed.

## Exit gates

- [x] `oxide bench micro copy` ≥ 85% of peak (≥340 GB/s on M3 Max)
- [x] Dense 4-bit GEMV microbench ≥ 75% of peak bandwidth at M=1
- [x] 27B shard set maps in <3 s with zero copies (asserted in a test)
- [x] PSO cold start <4 s warm archive; warm time reported
- [x] `model plan` on all three models in <100 ms, ledger closes to ±5%
- [x] `os_proc_available_memory()` measured before/after a 20 GB `MTLBuffer`
- [x] `cargo xtask ci` green
