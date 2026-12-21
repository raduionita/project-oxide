# oxide-quant

## Purpose

`oxide-quant` implements quantization data formats on the CPU: MLX-compatible affine packing and dequantization, GGUF GGML block decoding, KV cache codecs, a quality ladder harness, and per-module quantization plans. It does not issue Metal work.

## Responsibilities

- Pack, unpack, dequantize, and reference-GEMV affine weights at 2, 4, and 8 bits, plus the engine-specific 6-bit layout that stores five values per word.
- Decode GGUF GGML blocks for the supported Apple GPU formats: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS.
- Provide KV cache codecs: affine, int8, and Turbo variants (`Mse`, `Prod`, `Split`, `Polar`, `PolarProd`) with Walsh-Hadamard rotation and token-major streams.
- Run a quality ladder comparing bytes and logits under KL and top-1 constraints.
- Classify tensors into module classes and validate quantization plans with divisibility checks.
- Offer deterministic CPU reference behavior used to validate GPU kernels and partial checkpoint dequantization.

## Architecture

The crate depends on `oxide-tensor` and `thiserror` only. Format math lives in `affine.rs`; cache compression in `kvcodec.rs`; measurement policy in `ladder.rs`; planning logic in `plan.rs`. `oxide-ops` wraps GPU kernels that match these layouts, `oxide-models` uses affine dequantization when reading slab weights, and `oxide-engine` uses plans and codecs when loading Qwen4 weights and sizing KV storage.

## Directory Structure

```text
crates/oxide-quant/
  src/
    lib.rs       public exports
    affine.rs    QuantError, Affine, Quantized, values_per_word, packing/dequant/GEMV
    ggml.rs      GgmlType, block geometry, row and tensor CPU decoders
    kvcodec.rs   KV codecs, Turbo variants, KvCodec/KvStream
    ladder.rs    quality ladder measurement
    plan.rs      ModuleClass, Scheme, QuantPlan
  tests/
    kv_floors.rs KL floor checks
```

## Important Files

- `src/affine.rs`: affine quantization layout, the MLX-compatible modes, the 6-bit five-values-per-word packing, and reference GEMV.
- `src/ggml.rs`: GGUF block type registry, row width checks, CPU dequantization and reference row dot products.
- `src/kvcodec.rs`: token-major KV codecs and rotation transforms.
- `src/ladder.rs`: fixed-shape ladder (`ROWS = 512`, `COLS = 960`) with KL/top-1 limits and policy.
- `src/plan.rs`: tensor-name classification and plan validation.
- `tests/kv_floors.rs`: KL floors at 16K, 32K, and 128K read from `tests/floors/kv-codecs.json`.

## Core Concepts

- Affine quantization stores per-group scale and bias plus packed integer codes. `values_per_word(bits)` describes packing density, and `Quantized` holds packed data with scales and biases.
- 6-bit affine is engine-specific: five values fit per 32-bit word. Do not assume it matches a power-of-two grouping from 2, 4, or 8-bit modes.
- KV codecs compress key/value cache contents. Turbo variants add rotations before quantization; all are token-major streams.
- The quality ladder is an evidence tool: it measures both compressed bytes and logit behavior rather than assuming a bit width is acceptable.
- Module plans constrain group sizes and per-class schemes before packing so invalid divisibility is caught at plan time.

## Execution Flow

1. A caller classifies tensors with `plan` and validates a `QuantPlan` against group divisibility.
2. Checkpoints are unpacked or dequantized through `affine` for CPU reference and slab paths.
3. GPU kernel wrappers in `oxide-ops` use the same packing rules and constants.
4. KV codecs encode/decode streams during KV spill or storage; the ladder benchmarks candidate schemes against logits.
5. `xtask ladder` runs the ladder and writes JSON results to `tests/bench/quant-ladder.json`.

## Public Interfaces

- `affine`: `Affine`, `Quantized`, `values_per_word`, pack/unpack/dequantize helpers, reference GEMV, `QuantError`.
- `ggml`: `GgmlType`, `GgmlError`, block geometry, row/tensor decode and row dot products.
- `kvcodec`: `AffineKv`, `Int8Kv`, `TurboKv` variants, `KvCodec`, `KvStream`.
- `ladder`: `Entry`, `Ladder`, policy and policy evaluation, `run`.
- `plan`: `ModuleClass`, `Scheme`, `QuantPlan`, classification and validation.

The crate root re-exports the main types. See `src/lib.rs` for the exact export list.

## Internal Dependencies

- `oxide-tensor` for `Quantization`, `DType`, and shape vocabulary.
- `thiserror` for `QuantError`.

## Consumers

- `oxide-models` for slab weight dequantization.
- `oxide-ops` for matching packed layouts in GPU wrappers and tests.
- `oxide-engine` for quantization plans and KV codecs.
- `oxide` for `model plan`/`pack` and bit-width validation.
- `xtask` for the quality ladder tooling.

## Invariants and Constraints

- CPU-only: no Metal dependency or GPU calls.
- `unsafe_code` is denied.
- Packing and dequantization must match MLX-compatible affine semantics for 2/4/8-bit modes and the documented 6-bit layout.
- Plan validation rejects group sizes that do not divide the affected dimensions.
- `tests/kv_floors.rs` expects floor data at `tests/floors/kv-codecs.json`; that directory is absent in the current checkout, so the test cannot pass until the fixture exists.

## Extension Points

- Add new KV codecs behind the `KvCodec` interface and wire them into stream selection and spill tests.
- Add scheme classes in `plan.rs` with explicit validation rules.
- New affine widths require updates in `affine.rs`, matching Metal packing kernels, and plan validation.

## Testing

- Unit tests inside `affine`, `kvcodec`, `ladder`, and `plan` cover packing round-trips, divisibility, and codec behavior.
- `tests/kv_floors.rs` validates KL floors at long contexts when the floor fixture is present.
- GPU kernel equivalence is exercised in `oxide-ops` and engine tests rather than here.

## Implementation Notes

The ladder shape and limits are constants in `ladder.rs`. `xtask ladder` can use synthetic data or dequantize real checkpoint weights when a checkpoint is supplied. The 6-bit layout is specific to this engine and should be treated as distinct from the 2/4/8-bit MLX-compatible paths.

## Related Documentation

- [Root README](../../README.md)
- [oxide-tensor](../oxide-tensor/README.md)
- [oxide-ops](../oxide-ops/README.md)
- [oxide-io](../oxide-io/README.md)
- [tests/README.md](../../tests/README.md)
