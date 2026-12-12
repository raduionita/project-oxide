# 0.3.0 - Quantization and kernel framework (4-5 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] Affine 2/4/6/8 pack/unpack, per-module quant plan (heterogeneous bits supported)
- [x] GEMV (M ≤ 16) and GEMM (M ≥ 32) candidates per quant, with a measured candidate registry
- [x] Split-K GEMV (`gemv_q4_splitk`, splits = 4)
- [x] Double-buffered GEMM (`gemm_q4`: two 32×32 float tiles per operand = 16 KiB, one barrier per K tile)
- [x] Residency sets (every matrix measurement holds its weight buffers in one)
- [x] PSO archives (`bench cache`: cold 1.2 ms → warm 0.2 ms, hit proven by `FailOnBinaryArchiveMiss`)
- [x] ICB replay - `oxide_metal::IndirectCommandBuffer` (descriptor, allocate, reset/pipeline/buffers/dispatch per slot) replayed through `ComputeEncoder::execute_commands`; `oxide-ops/tests/icb_replay.rs` replays four `gemv_q4` slots and matches a direct dispatch bit for bit
- [x] `KvCodec` trait (`encode`, `decode_tile`, `slice`, `concat`, `reserve`, `batch`)
- [x] Affine 4/8 KV, INT8 KV (bf16 queries), TurboQuant family (MSE/Polar/PolarProd/Prod/Split)
- [x] Fused rotate+quantize on KV write; dequant inside attention
- [x] Fusions: `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`
- [x] Metal 4 `matmul2d` capability gate + Apple9 simdgroup fallback
- [x] `xtask bench matrix` for kernel candidates; results in `tests/bench/0.3.0.json`
