# Repository Tests and Fixtures

## Purpose

`tests/` holds repository-level golden artifacts and benchmark output locations shared across crates, `xtask`, and CLI workflows. Most automated tests live inside individual crates and their `tests/` directories; this directory is for cross-cutting fixtures and generated benchmark reports.

## Responsibilities

- Store golden logit and conformance artifacts used by engine, quantization, ops, and CLI gates.
- Provide the expected output location for benchmark matrices and quantization ladder reports.
- Document which referenced fixtures are present, generated, or absent in this checkout.
- Explain how to run workspace tests, GPU-gated tests, and `xtask` validation stages.

## Architecture

Integration tests are colocated with their crates under `crates/*/tests/`. Unit tests live in crate source modules with `#[cfg(test)]`. This root `tests/` directory has two subdirectories in the current checkout:

- `tests/golden/`: tracked golden artifacts such as `qwen4_source_dequant.json` and a `.gitkeep`.
- `tests/bench/`: output directory for benchmark matrices, quantization ladder output, conformance prompts and the `bench-compare.py` engine reports (`splash-parity.json`, `splash-parity.md`) plus `floors.json` regression rules.

Several source paths refer to `tests/floors/` schema and floor files, `tests/bench/0.3.0.json`, `tests/bench/conformance-prompts.json`, and `tests/fixtures/qwen4-35b-a3b`. Those paths are absent in this checkout and are documented as unresolved gaps rather than invented fixtures.

`scripts/conformance-mlx.py` produces external reference logit dumps for use with `oxide-cli model conform-check`, and `scripts/bench-compare.py` runs the cold/hot Oxide versus Splash benchmark and writes results into `tests/bench/`; see [scripts/README.md](../scripts/README.md).

## Directory Structure

```text
tests/
  golden/
    .gitkeep
    qwen4_source_dequant.json
  bench/                    generated benchmark outputs, empty in this checkout
```

Referenced but absent paths:

```text
tests/floors/               floor JSON files and schema
tests/bench/0.3.0.json      benchmark matrix expected by ops tests and xtask
tests/bench/conformance-prompts.json  prompt file for MLX conformance script
tests/fixtures/qwen4-35b-a3b          template detection fixture referenced by serve tests
```

## Important Files

- `golden/qwen4_source_dequant.json`: golden data for Qwen4 source dequantization checks.
- `golden/.gitkeep`: keeps the golden directory tracked when otherwise empty.
- `bench/`: expected destination for `oxide-cli bench matrix --out tests/bench/0.3.0.json` and `cargo xtask ladder` output `quant-ladder.json`.

## Core Concepts

### Integration tests by crate

- `oxide-engine/tests/`:
  - `golden_reference.rs`: builds the reference graph, compares logits against the CPU reference transformer, roundtrips the `OXL1` dump format, and verifies the gate rejects deliberate perturbations and seed mismatches. It reads `tests/floors/reference-tiny.json`, which is absent here.
  - `gpu_rng.rs`: host/GPU SplitMix64 parity and sampling stability; requires Metal.
  - `qsa_floor.rs`: QSA head norm, partial RoPE, block pooling, scoring, top selection, gather, and split attention against CPU references.
  - `qwen4_correctness.rs`, `qwen4_floor.rs`: ignored heavy tests that need a real Qwen4 checkpoint and supported Apple Silicon GPU.
  - `rss_ledger.rs`: checks `MemoryLedger` agreement with process RSS within tolerance.
  - `spec_gates.rs`: depth-zero byte identity, exact speculative acceptance, tree verification, device sync audit, ngram repeat behavior, and cancellation preserving the exact prefix.
- `oxide-io/tests/`: `shard_map.rs` checks zero-copy mapping of a sparse shard layout; `slab_tiers.rs` checks slab tier rules for 6-bit grouping.
- `oxide-ops/tests/`: `quant_kernels.rs`, `icb_replay.rs`, and `bench_registry.rs` validate GPU wrappers, indirect command replay, and candidate registry expectations.
- `oxide-quant/tests/kv_floors.rs`: validates KV codec KL floors at multiple context lengths using `tests/floors/kv-codecs.json`.
- `oxide-serve/tests/gates.rs`: actor-level serving gates for stop handling, reasoning budget, concurrency, checkpoint restore, and two-pass scheduling.

Unit tests also live inside `oxide-engine`, `oxide-io`, `oxide-metal`, `oxide-quant`, `oxide-tui`, `oxide-gui`, `oxide-cli`, and `oxide-serve` modules.

### GPU and heavy test behavior

Many GPU tests acquire a Metal device and return early or skip when no device or embedded metallib is available. Heavy Qwen4 correctness and floor tests are marked ignored and require a large real checkpoint plus supported GPU. They are not established as passing in this checkout.

### Gates and scripts

- `cargo xtask floors` structurally validates files in `tests/floors/` and fails if the directory is missing.
- `cargo xtask bench check` requires benchmark JSON with `candidates` and matching `kernels.lock` digest.
- `cargo xtask fuzz --iterations ...` runs parser and fingerprint fuzz iterations through `oxide-io`.
- `scripts/conformance-mlx.py` dumps `mlx-lm` logits for prompts; `oxide-cli model conform` and `model conform-check` compare against them.
- `oxide-engine/tests/golden_reference.rs` uses `tests/floors/reference-tiny.json`; `oxide-models` and engine gates rely on shared `Gate` metrics.

## Execution Flow

### Running tests

1. `cargo test --workspace` runs unit and integration tests.
2. Tests that need Metal check device availability and skip when unavailable as implemented.
3. Ignored Qwen4 heavy tests run only when explicitly requested with `--ignored` and the required checkpoint and hardware.
4. `cargo xtask ci` runs format, clippy, workspace tests, digest check, floor validation, benchmark check, fuzzing, and headless TUI gate.

### Producing fixtures and reports

1. Run `cargo run -p oxide-cli -- model conform <checkpoint> --prompts <prompts.json> --out <dump.bin>` to dump candidate logits.
2. Use the MLX script to produce a reference dump from `mlx-lm`.
3. Run `oxide-cli model conform-check` with both dumps, vocabulary size, and thresholds to write a comparison report.
4. Run `cargo run -p oxide-cli -- bench matrix --out tests/bench/0.3.0.json` to generate a benchmark matrix; run `cargo xtask ladder` to write `tests/bench/quant-ladder.json`.

## Public Interfaces

Test fixtures are plain files consumed by crate tests and CLI commands:

- Golden logit dumps use the engine `OXL1` format for engine logit tools; conformance dumps use row-major float32 values with fixed vocabulary width.
- Floor files are JSON validated by `xtask floors` and crate tests.
- Benchmark matrix JSON files contain `candidates` with kernel digest metadata checked against `kernels.lock`.

## Internal Dependencies

- Crates under `crates/` own the tests and fixture parsers.
- `oxide-io` owns parsing for config, safetensors, slabs, cache, and fuzz inputs.
- `oxide-engine` owns logit dump format and `Gate` metrics.
- `scripts/conformance-mlx.py` depends on an external `mlx-lm` Python environment.
- `xtask` owns structural validation and CI orchestration.

## Consumers

- Crate integration and unit tests.
- `xtask floors`, `xtask bench check`, and `xtask ci`.
- `scripts/conformance-mlx.py` and CLI conformance workflows.
- Engine examples may read local checkpoints and fixture paths from their own arguments.

## Invariants and Constraints

- Tests must not require a window server, and GUI tests exercise IPC without a webview.
- Memory ledger tests require agreement with RSS within tolerance.
- Speculative tests assert exact accepted output and synchronization guarantees; relaxed verifier modes are separate variants.
- Golden gate tests must reject deliberate perturbations and mismatches.
- Floor and benchmark validators reject missing or stale artifacts rather than silently skipping.
- Absent fixtures must be reported as unresolved, never fabricated.

## Extension Points

- Add crate integration tests under `crates/<crate>/tests/` for automated gates.
- Add cross-cutting fixtures or generated reports under this root directory and document their format and producers.
- Add floor file shapes carefully and update `xtask floors` validation plus corresponding tests.
- Add conformance prompt sets and reference dumps while keeping token layout and vocabulary width explicit.

## Testing

This directory itself is fixture storage, not a test crate. Run crate tests with `cargo test --workspace`. The current checkout lacks several referenced fixtures, so tests and commands that require them cannot pass without external artifacts.

## Implementation Notes

- Integration tests live in the owning crate under `crates/<crate>/tests/`; this root directory holds cross-crate golden fixtures and generated benchmark reports rather than test source.
- Tests that need Metal generally check for a device and skip or return early when none is available. Heavy Qwen4 checkpoint tests are marked ignored and must be requested explicitly.
- Absent fixture directories are not generated automatically; commands that depend on them fail rather than silently passing. Add fixtures deliberately and keep producers and schemas documented.

## Known Gaps and Unresolved Areas

- `tests/floors/` and its referenced files (`reference-tiny.json`, `kv-codecs.json`, schema) are absent, blocking golden floor setup, KV floor tests, and the `xtask floors` CI stage.
- `tests/bench/0.3.0.json` and `tests/bench/conformance-prompts.json` are absent.
- `tests/fixtures/qwen4-35b-a3b` referenced by serve HTTP template detection tests is absent.
- `tests/golden/qwen4_source_dequant.json` is present, but the exact heavy checkpoint tests around Qwen4 are ignored and not established here.
- No CI report or golden pass artifact is stored in this checkout, so pass status is determined by running the tests.

## Related Documentation

- [Root README](../README.md)
- [scripts/README.md](../scripts/README.md)
- [xtask/README.md](../xtask/README.md)
- [oxide-engine README](../crates/oxide-engine/README.md)
- [oxide-io README](../crates/oxide-io/README.md)
- [oxide-ops README](../crates/oxide-ops/README.md)
- [oxide-quant README](../crates/oxide-quant/README.md)
- [oxide-serve README](../crates/oxide-serve/README.md)
- [oxide-cli README](../crates/oxide-cli/README.md)
