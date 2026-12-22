# Metal Shaders

## Purpose

`metal/` contains the project-owned Metal Shading Language sources compiled into Oxide's embedded `default.metallib`. The shaders implement GPU kernels for quantized GEMV and GEMM, fused operations, Qwen4 decode and batch paths, QSA indexing, tree verification, DFlash2 drafting, speculative acceptance, deterministic RNG, and microbenchmarks.

## Responsibilities

- Serve as the source of truth for GPU kernel entry points looked up by name at runtime.
- Provide numeric behavior matching the deterministic CPU references in `oxide-ops` and `oxide-engine`.
- Supply specialized decode, prefill, batched, verification, tree, and draft kernels without conditional branching in Rust wrapper code.

## Architecture

The build crate `oxide-kernels` recursively collects and sorts every `.metal` file under this directory, compiles each to AIR with `xcrun -sdk macosx metal -c -O2`, and links them into `default.metallib`. The FNV-1a digest of sorted source bytes is recorded in `kernels.lock` through `cargo xtask digest`.

There is no static kernel signature manifest in Rust. `oxide-metal::Library` loads the metallib and resolves `Function`/`ComputePipeline` objects by kernel name; `oxide-ops` and `oxide-engine` keep the dispatch parameter layouts in their wrappers. Adding a shader or changing a signature therefore requires updating the corresponding wrapper and tests.

## Directory Structure

```text
metal/
  bench/      buffer fill/touch and SIMD peak probes
  dflash2/    DFlash2 8-row block draft kernels
  fused/      fused QKV GEMV, RMSNorm+linear, RMSNorm QK, RoPE+KV quant write, SwiGLU
  gemm/       dense tiled 4-bit repack, f16 experiment, q4/q8 GEMM variants, rows, prepare/repack, MoE helpers
  gemv/       q2/q4/q6/q8 GEMV and q4 split-K decode hot path
  qwen4/      Qwen4 decode, batch, QSA, tree, argmax, and LoRA adapter kernels
  rng/        SplitMix64 host-parity derivation
  spec/       device-side speculative acceptance kernels
```

## Important Files and Kernel Groups

- `bench/fill.metal`: `fill_u32`, `touch_u32`. `bench/simd_peak.metal`: `simd_peak`.
- `dflash2/dflash2.metal`: twelve kernels for RMSNorm, QKV/attention chunks, KV write/finish, convolution, RoPE, SwiGLU, top-16 selection, and copies used by the block draft.
- `fused/`: one-stage fused kernels `qkv_fused_gemv`, `rmsnorm_linear`, `rmsnorm_qk`, `rope_kv_quant_write`, and `swiglu`.
- `gemm/`: tiled 4-bit register-MMA kernels (`gemm_dense_tiled`), f16 experiment (`gemm_f16`), Q4 direct/half/small/u4b/prefill variants, Q8 blocks, row kernels, dense prepare/repack kernels, grouped MoE gathers, and tree MoE kernels that fold the shared expert into the indirect grid.
- `gemv/`: affine q2/q4/q6/q8 matrix-vector kernels, with `gemv_q4_splitk` for split-K decode, plus `gemv_ggml` for native GGUF blocks.
- `qwen4/qwen4.metal`: decode-side elementwise, routing, recurrence, and hyper-connection kernels; projections reuse GEMV kernels.
- `qwen4/qwen4_batch.metal`: shared batch, prefill, and verification kernels with BF16 source scale widening where needed.
- `qwen4/qsa.metal`: pooled indexer block keys, query normalization and partial RoPE, block selection, and selected-KV flash attention.
- `qwen4/tree.metal`: tree attention mask, QSA short-history score skip, and GDN tree-path verification helpers.
- `qwen4/argmax.metal`: split argmax reduction.
- `qwen4/lora*.metal`: LoRA adapter and fast/reduce/up paths.
- `rng/splitmix.metal`: SplitMix64 derivation matching the host `Rng64`.
- `spec/spec_accept.metal`: device-side acceptance and residual preparation kernels.

## Core Concepts

- Quantized GEMV is the token-generation hot path; GEMV kernels read packed affine weights and per-group scales/biases at M = 1.
- GEMM kernels cover prefill and batched rows, using tiled register-MMA paths for dense 4-bit weights and direct/half/small variants for different row regimes.
- Qwen4 decode reuses projection kernels but has own kernels for hybrid mixer operations, routing, PLE, hyper-connections, and GDN recurrence.
- Batch kernels share prefill, batched decode, and verification work across 128-row tiles and perform chunk-wide scans, routing, sorting, and reductions.
- QSA kernels implement the pooled indexer and selected-KV attention path shared conceptually with the CPU reference in `oxide-engine::qwen4_qsa`.
- Tree kernels support branching verification where descendants use ancestor masks and packed 64-bit tree attention masks.
- DFlash2 kernels implement the separate block draft head; their output is still verified by the target model.

## Execution Flow

1. `oxide-kernels` compiles and embeds all sources at build time.
2. `oxide-metal` loads the embedded metallib and resolves named kernels.
3. `oxide-ops` uploads quantized weights, selects candidates, encodes pipelines, sets buffers, and dispatches GEMV/GEMM/fused kernels.
4. `oxide-engine::qwen4_gpu` pre-encodes fixed step lists for decode, batched prefill, verification, and tree verification, then replays them through Metal encoders.
5. Speculative acceptance can run in `metal/spec/spec_accept.metal`, and tree verification uses `metal/qwen4/tree.metal`.
6. Tests and examples compare GPU results against CPU references and golden logits.

## Public Interfaces

Shaders are not linked through a generated Rust API; the interface is the set of kernel function names plus the buffer/index layouts bound by wrappers in `oxide-ops` and `oxide-engine`.

Kernel names are resolved at runtime from `oxide_kernels::METALLIB`. `cargo xtask digest` and `kernels.lock` track source changes.

## Internal Dependencies

- `oxide-kernels` build script compiles these sources.
- `oxide-metal` provides device, library, pipeline, encoder, and buffer types.
- `oxide-ops` and `oxide-engine` bind the kernels and enforce parameter layouts.
- CPU math in `oxide-ops`, `oxide-quant`, `oxide-engine::qwen4_qsa`, and `oxide-models` serves as the reference behavior.

## Consumers

- `oxide-kernels` compiles all shader sources into the embedded metallib.
- `oxide-metal` loads the library and resolves named functions and pipelines.
- `oxide-ops` wraps generic GEMV, GEMM, fused, and quantized kernels and selects candidates.
- `oxide-engine` binds model-specific Qwen4 decode, batch, tree, QSA, DFlash2, and speculative acceptance kernels from its GPU runtimes.
- Device tests and diagnostic examples validate kernel behavior against CPU references.

## Invariants and Constraints

- Only files with the `.metal` extension are compiled; other files such as `.DS_Store` are ignored by discovery.
- Source ordering and digest must remain deterministic. Do not rename or edit a shader without updating `kernels.lock` via `cargo xtask digest`.
- Kernel names are runtime strings; a typo fails when a pipeline is looked up, not at compile time. Wrappers should resolve and validate at setup.
- CPU and GPU SplitMix64 derivation must match. QSA and tree verification have dedicated parity tests.
- Qwen4 decode assumes pre-encoded fixed layouts and persistent buffers. New bindings need updates in `oxide-engine::qwen4_gpu` step builders.
- Some experimental variants (`gemm_f16`, half-repack switches) are controlled by code constants and may be disabled by default in the runtime.

## Extension Points

- Add new `.metal` files anywhere under `metal/`; the build discovers them recursively.
- Add wrapper functions and candidate registration in `oxide-ops` for generic kernels, or step builders in `oxide-engine::qwen4_gpu` for model-specific kernels.
- Extend tests with CPU reference parity cases and run `cargo xtask digest --check` afterward.

## Testing

- `oxide-ops` tests cover quantized kernel wrappers, ICB replay, and candidate registry behavior.
- `oxide-engine` tests cover host/GPU RNG parity, QSA parity, and Qwen4 floor/correctness checks. The heavy Qwen4 tests are ignored by default and require a real checkpoint and supported GPU.
- Diagnostic examples in `crates/oxide-engine/examples` profile kernels, verify logits, and debug trees and drafts.
- Bindings that require Metal skip or return an error when no device or embedded library is available, depending on the test.

## Implementation Notes

Shaders are compiled with `-O2`. BF16 scale widening is handled explicitly in batch kernels. The `qwen4_batch.metal` file contains the shared batch/prefill/verify kernels; decode-only operations are in `qwen4.metal`. Keep comments and shader changes aligned with the deterministic CPU references rather than relying on tolerance alone where bitwise parity is claimed.

## Related Documentation

- [Root README](../README.md)
- [oxide-kernels](../crates/oxide-kernels/README.md)
- [oxide-metal](../crates/oxide-metal/README.md)
- [oxide-ops](../crates/oxide-ops/README.md)
- [oxide-engine Qwen4 GPU](../crates/oxide-engine/src/qwen4_gpu/README.md)
- [oxide-engine spec](../crates/oxide-engine/src/spec/README.md)
