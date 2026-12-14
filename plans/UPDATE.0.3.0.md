# Update 0.3.0 - Quantization and kernel framework

**Status:** done. Every supported quant is functional and the fastest candidate is the registered default.

## Specs

**Goal.** Build the quant and kernel framework the model updates sit on: affine 2/4/6/8 pack and unpack, per-module quant plans, GEMV and GEMM candidate selection, KV codecs, fusions, and the Metal 4 capability gate with an Apple9 fallback.

**Scope.** Heterogeneous bit widths; split-K GEMV; double-buffered GEMM; residency sets around every measurement; PSO archives; ICB replay; `KvCodec` trait with affine 4/8, INT8 and the TurboQuant family; fused norm, RoPE, QKV and SwiGLU; `xtask bench matrix`.

## Decisions

None recorded separately.

## Tasks

All shipped: pack/unpack, candidate registry, split-K GEMV, double-buffered GEMM, residency sets, PSO archives, ICB replay, KV codecs, fused kernels, `matmul2d` gate and Apple9 fallback, kernel matrix.

## Validation

- Quant kernel matrix: 10 tests, packing word-exact, throughput in `tests/bench/0.3.0.json`.
- Claimed-bitwise kernels verified bitwise; reassociated paths gated by floor files, not by a bitwise claim.
- KV codecs pass their KL floors at 16K, 32K and 128K (`tests/floors/kv-codecs.json`).
- The default kernel is the fastest measured candidate and matches the artifact.
- PSO archive round-trip: 1.2 ms cold to 0.2 ms warm.

Gates: all passed.
