# oxide-models

## Purpose

`oxide-models` implements a plain, deterministic host reference transformer. It exists to validate numerical behavior, graph execution, speculative decoding, and serving flows without relying on Metal kernels or quantized GPU code.

## Responsibilities

- Define the reference model configuration and validate it.
- Build synthetic or checkpoint weights, including slab-backed dequantized weights through `oxide-quant`.
- Run single-token forward passes with dense attention, grouped-query attention, RoPE, RMSNorm, and SwiGLU.
- Maintain a flat host KV cache with checkpoint, restore, truncate, and reset operations.
- Provide prefill, greedy generation, and hidden-state access for tests and speculative decoding.

## Architecture

The crate is a single module exposing `ReferenceConfig`, `ReferenceError`, `Checkpoint`, `Weights`, and `ReferenceModel`. All math is row-major `f32` on the host. There is no Metal and no direct quantization except affine dequantization when constructing weights from a slab.

`ReferenceModel::forward` processes one token against the flat KV cache and returns logits. `forward_with_hidden` exposes hidden states for tests or verification. `prefill` runs a token sequence and `generate_greedy` is a convenience loop. Weight storage is row-major and tensor names match the reference graph expected by `oxide-engine::graphs::dense_attention`.

The tiny default configuration is intended for fast CPU tests: hidden 32, 2 layers, 4 heads, 2 KV heads, head dimension 8, FFN 64, vocabulary 128, RoPE theta 10000, epsilon 1e-6, and QK norm disabled. It also supports constructing a reference configuration from a checkpoint `ModelConfig`.

## Directory Structure

```text
crates/oxide-models/
  Cargo.toml
  src/lib.rs    configuration, weights, checkpoint, reference model, tests
```

## Important Files

- `src/lib.rs`: all public types, weight views, forward/prefill/generate, KV state, and `rope_frequency`.

## Core Concepts

- Dense attention with GQA: query heads exceed KV heads, so KV heads are repeated across query groups.
- RoPE applies rotary frequencies derived from `theta`; the crate exposes `rope_frequency` for tests.
- RMSNorm and SwiGLU define the reference MLP and normalization numerics.
- Flat KV cache: one contiguous per-layer host cache with explicit position tracking. `checkpoint`/`restore` copy state, and `truncate` rolls back speculative tokens.
- Checkpoints and slabs: weights can be loaded from a directory checkpoint, a slab through `from_slab`, or constructed with deterministic random initialization for the tiny config.

## Execution Flow

1. Create a configuration (`ReferenceConfig::tiny()` defaults, explicit fields, or `from_model_config`).
2. Validate it with `ReferenceConfig::validate`.
3. Build weights with `ReferenceModel::random`, `from_checkpoint`, or `from_slab`.
4. Run `prefill(prompt)` to advance the flat KV cache.
5. Use `forward(token)`, `forward_with_hidden(token)`, or `generate_greedy` for decoding.
6. Tests or speculative decoding may call `checkpoint`, `restore`, or `truncate` around proposals and verification.

## Public Interfaces

- `ReferenceConfig`: model dimensions and settings; `validate`, `from_model_config`.
- `ReferenceError`: configuration, shape, checkpoint, and slab errors.
- `Checkpoint`: on-disk or in-memory weight container.
- `Weights`: named tensor storage and weight views.
- `ReferenceModel`: `random`, `from_checkpoint`, `from_slab`, `share`, `tensor_named`, `weight_views`, `config`, `position`, `checkpoint`, `restore`, `truncate`, `reset`, `forward`, `forward_with_hidden`, `prefill`, `generate_greedy`.
- `rope_frequency`: rotary frequency helper.

## Internal Dependencies

- `thiserror` for errors.
- `oxide-tensor` for dtypes, shapes, and bytes.
- `oxide-io` for `ModelConfig`, checkpoint mapping, and slab reading.
- `oxide-quant` for affine dequantization of slab weights.
- `serde_json` where config metadata is parsed in tests/helpers.
- No `oxide-metal`, no `oxide-kernels`, no GPU calls.

## Consumers

- `oxide-engine::executor` and `graphs` for reference graph parity.
- `oxide-engine::spec` for reference block and language model implementations in tests.
- `oxide-serve` for the reference model path.
- `oxide-cli` for `oxide run --reference-demo` and `model conform`.
- Golden and correctness tests in `oxide-engine` and serving gates.

## Invariants and Constraints

- Deterministic host `f32` math with no fast-math relaxation.
- Single-token forward passes are sequential; the model owns a flat KV cache and a position counter.
- Shape mismatches, invalid configurations, and malformed checkpoints return errors rather than panicking.
- No GPU or unsafe code.
- Slab weight loading dequantizes through `oxide-quant`; it does not introduce a second affine format.

## Extension Points

- Add configuration fields carefully and mirror them in `oxide-engine::graphs` if the graph path must stay aligned.
- New reference ops should have deterministic CPU semantics and be covered by golden logits.
- `forward_with_hidden` and `weight_views` let diagnostics inspect intermediates without changing the public forward signature.

## Testing

- Unit tests inside `src/lib.rs` cover config validation, deterministic weights, forward/prefill, checkpoints, and truncation.
- `oxide-engine/tests/golden_reference.rs` compares reference logits to graph executor logits and enforces the logit dump format and perturbation rejection.
- `oxide-engine/tests/spec_gates.rs` uses the reference model to validate speculative acceptance, trees, cancellation, and device/CPU sync audits.
- `oxide-serve/tests/gates.rs` exercises serving with the reference model.

## Implementation Notes

The crate is intentionally small and host-only so correctness failures point to math or graph wiring rather than GPU plumbing. The tiny configuration is the default correctness fixture. For real checkpoint reference runs, use `from_checkpoint` or `from_slab` and match the checkpoint config with `from_model_config`.

## Related Documentation

- [Root README](../../README.md)
- [oxide-io](../oxide-io/README.md)
- [oxide-quant](../oxide-quant/README.md)
- [oxide-engine](../oxide-engine/README.md)
- [oxide-serve](../oxide-serve/README.md)
