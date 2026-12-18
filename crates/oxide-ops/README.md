# oxide-ops

## Purpose

`oxide-ops` contains Oxide's deterministic CPU reference operations and the Rust wrappers that upload packed weights and dispatch project Metal kernels. It is the validation boundary between CPU math and GPU implementations.

## Responsibilities

- Implement scalar/reference versions of `dot`, `matvec`, `rms_norm`, `rope`, `silu_mul`, `add_inplace`, `softmax`, `attention`, and `embedding`.
- Provide float16 encode/decode helpers.
- Wrap quantized affine GEMV and GEMM kernels, weight repacking, fused kernels, MoE grouping/gather, QSA-independent utility kernels, RNG/SIMD probes, and kernel bandwidth measurement.
- Maintain a registry of candidate implementations with shape classification, ranking, and selection.
- Validate argument lengths and finite inputs, returning `OpError` instead of silently continuing.

## Architecture

The crate has two layers. `src/lib.rs` contains pure CPU reference operations. `src/quant_kernels.rs` binds Metal pipelines from the embedded metallib, uploads weights into shared buffers, selects candidate kernels by shape class, encodes dispatches, and re-exports measured selection APIs. `src/half.rs` provides IEEE half conversion used by upload paths.

CPU operations use fixed reduction order and no fast math so tests can compare GPU output against stable references. GPU wrappers depend on `oxide-metal`, `oxide-kernels`, and `oxide-quant`; they do not own a device or queue themselves except where a caller passes a `Device`.

## Directory Structure

```text
crates/oxide-ops/
  src/
    lib.rs           CPU reference ops and OpError
    half.rs          f16 conversion helpers
    quant_kernels.rs GPU wrappers, candidate registry, packing and selection
  tests/
    quant_kernels.rs kernel validation tests
    icb_replay.rs    indirect command buffer replay tests
    bench_registry.rs benchmark registry checks
  examples/
    gemm_simd_bench.rs, pipeline_latency.rs, queue_latency.rs
```

## Important Files

- `src/lib.rs`: CPU ops with shape and finiteness validation.
- `src/quant_kernels.rs`: `shader_library`, `GpuAffine`, GEMV/GEMM dispatch families, repack helpers, `MoeGroups`, fused kernels, candidate registry, and `Selection`.
- `src/half.rs`: `to_f16`, `from_f16`, `encode`, `decode`.
- `tests/bench_registry.rs`: validates candidate/benchmark registry expectations and refers to `tests/bench/0.3.0.json`.
- `examples/`: standalone Metal timing probes for GEMM SIMD, pipelined submissions, and queue latency; they require a device and embedded metallib.

## Core Concepts

- Reference operations validate lengths and shapes and reject non-finite values through `OpError::Length`, `OpError::Shape`, and `OpError::NonFinite`.
- `GpuAffine` uploads packed quantized weights with scales and biases and can request BF16 sides, half precision, or tiled 4/8-bit layouts via builder methods.
- Candidate registry: `ShapeClass` describes a matrix problem, `Candidate` names an implementation, `candidates()` enumerates them, and `default_candidate`, `ranking`, and `select` choose one. `matmul2d_available` reports availability of a Metal 2D matmul path.
- `MoeGroups` prepares grouped expert gathers and padded layouts for MoE projection kernels.
- Fused wrappers combine stages such as RMSNorm plus linear, RoPE plus quantized KV write, QKV GEMV, and SwiGLU to reduce dispatch overhead.
- `QuantizedTile` and `rope_kv_quant_write` wrap the fused KV quantization path.

## Execution Flow

### CPU reference call

1. Caller passes slices with expected dimensions.
2. The op checks length/shape and finite values.
3. Computation runs in fixed order on the host and returns results or `OpError`.

### GPU kernel call

1. Caller obtains a `Device` and `shader_library` (embedded metallib must be available).
2. `GpuAffine` uploads packed bytes plus scales/biases and chooses a layout or BF16/half sides.
3. A GEMV/GEMM/fused helper selects a kernel variant for the shape, encodes argument buffers and dispatch sizes into a Metal encoder, commits, and returns completion or results.
4. Repetition helpers reuse encoded dispatch plans for benchmarking or batched loops.
5. Tests compare outputs against CPU references or validation manifests.

## Public Interfaces

- CPU ops: `dot`, `matvec`, `rms_norm`, `rope`, `silu_mul`, `add_inplace`, `softmax`, `attention`, `embedding`, `OpError`, `Result`.
- Half: `to_f16`, `from_f16`, `encode`, `decode`.
- GPU setup: `shader_library`, `GpuAffine::upload`, `view`, `with_bf16_sides`, `with_half`, `with_tiled`, `with_tiled8`.
- GEMV: `gemv_default`, `gemv_select`, `gemv_block`, `gemv_repeat`, `gemv_batch`, `gemv_bandwidth`, `gemv_split`, `gemv_split_repeat`, `gemv_split_bandwidth`, `GemvJob`.
- GEMM: `gemm`, `gemm_repeat`, `gemm_simd`, `gemm_simd_repeat`, `gemm_strided`, `repack_half`, `repack_tiled4`, `repack_tiled8`, `repack_half_hyper`, `upload_f16_matrix`, `gemm_f16_repeat`.
- MoE and fused: `MoeGroups::build`, `build_padded`, `moe_gather`, `moe_gather_repeat`, `rmsnorm_linear`, `rmsnorm_qk`, `QuantizedTile`, `rope_kv_quant_write`, `qkv_fused_gemv`, `swiglu`.
- Probes and selection: `simd_peak`, `gemm_bandwidth`, `ShapeClass`, `Candidate`, `candidates`, `default_candidate`, `ranking`, `matmul2d_available`, `select`, `Selection`.

## Internal Dependencies

- `oxide-tensor` for shapes and quantized metadata.
- `oxide-metal` for device, buffers, queues, encoders, pipelines.
- `oxide-kernels` for the embedded metallib.
- `oxide-quant` for packed affine layouts and constants.
- `thiserror` for `OpError`.
- `serde_json` as a dev dependency for benchmark registry tests.

## Consumers

- `oxide-engine::executor` uses CPU ops for the reference graph.
- `oxide-engine::qwen4` and `qwen4_gpu` use GEMV/GEMM/fused/MoE wrappers for model projections and probes.
- `oxide-cli bench gemv`, `bench matrix`, and diagnostics use wrappers and selection.
- Kernel validation tests and engine examples call these wrappers directly.

## Invariants and Constraints

- CPU references use fixed reduction order with no fast math.
- Input shapes and lengths are validated; non-finite values are rejected by CPU ops.
- GPU wrappers require a valid Metal device, embedded metallib, and matching quantized layout; failures surface instead of silently falling back to CPU.
- Q/quoted packing and scale/bias indexing must match `oxide-quant` and `metal/` layouts.
- `unsafe_code` is denied here; all FFI goes through `oxide-metal`.

## Extension Points

- Register a new generic kernel candidate in `candidates()` and rank it by shape class.
- Add a new wrapper in `quant_kernels.rs` and a corresponding CPU reference op with tests.
- Extend `MoeGroups` or repacking helpers when adding new weight layouts.
- Benchmark examples can be extended to compare new pipelines; they are diagnostic tools, not library API.

## Testing

- Unit tests in `lib.rs` and `half.rs` cover CPU ops, shape errors, finite checks, and f16 conversion.
- `tests/quant_kernels.rs` validates quantized GPU kernel output against references.
- `tests/icb_replay.rs` validates indirect command buffer recording and replay.
- `tests/bench_registry.rs` checks the candidate/benchmark registry and expects `tests/bench/0.3.0.json`, which is absent in the current checkout.
- Examples require a Metal device and embedded metallib.

## Implementation Notes

Quantized GEMV is the decode hot path; split-K and candidate selection allow different row/column shapes to use the best available kernel. Repack helpers upload dense projections into half or tiled 4/8-bit forms. `GpuAffine` owns its buffers, so callers must keep it alive while dispatch is in flight. The registry is intended to make benchmark results reproducible; benchmark artifacts must carry the kernel digest checked by `xtask bench check`.

## Related Documentation

- [Root README](../../README.md)
- [oxide-tensor](../oxide-tensor/README.md)
- [oxide-metal](../oxide-metal/README.md)
- [oxide-kernels](../oxide-kernels/README.md)
- [oxide-quant](../oxide-quant/README.md)
- [metal/README.md](../../metal/README.md)
- [tests/README.md](../../tests/README.md)
