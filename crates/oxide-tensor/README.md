# oxide-tensor

## Purpose

`oxide-tensor` is the shared metadata and numeric vocabulary crate for Oxide. It defines byte counts, data types, tensor shapes, strides, layouts, and quantization descriptors without performing I/O or GPU work.

## Responsibilities

- Represent byte sizes and common binary unit conversions through `Bytes`.
- Enumerate tensor element types through `DType`, including float, integer, and boolean types, with fallible string parsing.
- Describe layouts with `Shape`, `Strides`, and `Layout`, including overflow-checked dimension arithmetic.
- Carry quantization metadata through `QuantMode` and `Quantization`.

## Architecture

The crate is intentionally small and leaf-level. It depends only on `thiserror` and is consumed by almost every other workspace crate. Keeping this crate free of `oxide-metal` and `oxide-io` lets format parsing, CPU references, and GPU wrappers share one set of types without pulling device or filesystem concerns into each layer.

## Directory Structure

```text
crates/oxide-tensor/
  src/
    lib.rs       re-exported public interface
    bytes.rs     byte-count wrapper and unit helpers
    dtype.rs     DType and parsing
    quant.rs     QuantMode and Quantization
    shape.rs     Shape, Strides, Layout, dimension overflow
```

## Important Files

- `src/lib.rs`: public re-exports; denies `unsafe_code`.
- `src/bytes.rs`: `Bytes` values, formatting, arithmetic, and GiB/MiB constructors.
- `src/dtype.rs`: `DType` variants and `UnknownDType` parse error.
- `src/quant.rs`: quantization mode and metadata.
- `src/shape.rs`: shape and layout validation, including `DimensionOverflow`.

## Core Concepts

- `Bytes` is a newtype over a `u64` byte count used for model sizes, memory budgets, and slab offsets.
- `DType` names storage element types such as `F32`, `F16`, `BF16`, `I8`, `U8`, and `Bool`. It is metadata only; conversion and interpretation live in `oxide-ops` and `oxide-io`.
- `Quantization` describes how packed data is grouped and scaled. `QuantMode` distinguishes affine quantization from other modes.
- `Shape`, `Strides`, and `Layout` describe multidimensional indexing in row-major form and report dimension overflow rather than wrapping.

## Execution Flow

This crate has no runtime orchestration or device execution. Its types are constructed, validated, and transformed inside the consuming crates; `Shape`/`Strides` layout arithmetic is the shared path used when headers, weights, and graph buffers are described.

## Public Interfaces

Main exports from `src/lib.rs`:

- `Bytes`
- `DType`
- `QuantMode`, `Quantization`
- `Shape`, `Strides`, `Layout`

Error types such as `UnknownDType` and `DimensionOverflow` come from their defining modules through the public type APIs.

## Internal Dependencies

- `thiserror` only.

## Consumers

- `oxide-io` for tensor headers, shapes, dtypes, and model metadata.
- `oxide-quant` for quantization descriptors and packed tensor metadata.
- `oxide-models` for reference weight shapes and checkpoint views.
- `oxide-ops` for matrix and tensor operation shape validation.
- `oxide-engine` for model configuration, KV sizing, graph buffers, and stats.

## Invariants and Constraints

- No Metal, Objective-C, filesystem, or network code belongs in this crate.
- `unsafe_code` is denied.
- Layout arithmetic must surface overflow explicitly through error values instead of silently truncating.
- DType parsing rejects unknown names rather than coercing them to a default.

## Extension Points

- New dtypes should be added to `DType` and handled by the crates that decode or upload them.
- New quantization metadata belongs in `Quantization` only if it is generic vocabulary shared across crates; codec-specific details stay in `oxide-quant`.

## Testing

Unit tests live inside the source modules, including dtype parsing and shape/layout checks. There is no dedicated integration test directory in this crate.

## Implementation Notes

The crate stays dependency-light on purpose. Changing public numeric types affects nearly the whole workspace, so additions should preserve existing `Bytes` and shape semantics.

## Related Documentation

- [Root README](../../README.md)
- [oxide-io](../oxide-io/README.md)
- [oxide-quant](../oxide-quant/README.md)
- [oxide-ops](../oxide-ops/README.md)
