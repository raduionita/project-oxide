# Splash parity handoff

Date: 2026-12-22

## Objective and release gates

Make Oxide surpass Splash for Qwen4-35B-A3B text serving in prefill tok/s, decode tok/s and TTFT, while keeping process RAM and Metal memory within approximately 10% of Splash. Output correctness and code-review quality are blocking gates: Oxide must find at least as many valid issues as Splash without a material false-positive regression.

Use the same Qwen4 MLX checkpoint, DFlash2 draft, LoRA, prompt, sampling settings and 32K context on both engines. Keep GGUF as a separate required format gate. Do not claim general Splash product parity from this scenario.

The authoritative task roadmap is `.plans/splash-parity.md`. Preserve all existing uncommitted work and inspect `git diff` before editing. Do not commit, stage or push.

## Latest measured baseline

Command:

```bash
python3 scripts/bench-compare.py --cold-runs 3 --hot-runs 3 --gate --out tests/bench/splash-parity
```

Raw data and report: `tests/bench/splash-parity.json` and `tests/bench/splash-parity.md`.

| Engine | Condition | PP tok/s | TG tok/s | TTFT ms | Current RSS GiB | Peak RSS GiB | Metal GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Oxide | cold | 1280.0 | 181.7 | 412.2 | 5.60 | 18.01 | 30.01 |
| Oxide | hot | cached | 189.1 | 8.3 | 3.72 | 3.72 | 30.01 |
| Splash | cold | 1463.4 | 151.6 | 358.7 | 2.82 | 2.82 | 21.41 |
| Splash | hot | 459.4 | 171.2 | 28.3 | 2.83 | 2.83 | 21.45 |

The combined gate exits 1. Oxide currently wins cold and hot TG and hot TTFT, but loses cold PP, cold TTFT and every memory gate. Spread between cold Oxide runs is also too high for a final result. These numbers are a diagnostic baseline, not evidence of completed parity.

## Work completed in this investigation

- Expanded `scripts/bench-compare.py` with 100 ms process-tree RSS and public Metal-memory sampling, loaded/current/request-peak records and 10% memory floors.
- Smoke-tested endpoint formats, process-tree sampling and floor behavior. Python compilation, JSON validation and `git diff --check` passed at that point.
- Updated `scripts/README.md` and pinned comparative runs to release binaries and matched 32K contexts.
- Built successfully with `cargo build --release -p oxide --no-default-features` and captured 3 cold plus 3 hot measured requests per engine.
- Added a diagnostic ledger print to `crates/oxide-engine/examples/qwen4_pp.rs`. It prints `Device::allocated_memory()` plus weights, KV, scratch and host-cache bytes immediately after model load.
- Traced dense-weight alternate layouts and prefill scratch ownership. No layout removal, plan-cache policy change or numerics change has been applied.

## Concrete memory findings

A target-only `qwen4_pp` load at 32K context reported approximately:

- 18.07 GiB of original packed weights and side channels.
- 3.40 GiB of additional half and tiled weight layouts.
- 2.92 GiB of plan scratch.
- 0.63 GiB of KV.

The full server also carries the draft and serving state, reaching 30.01 GiB of live Metal allocations versus Splash at 21.41 GiB. Both engines keep the roughly 11 GiB PLE table on host storage, so that table does not explain the Metal gap.

`Qwen4Layer::repack_dense` currently retains all three representations through `GpuAffine`:

- Packed affine buffers are used by decode/GEMV and MoE paths.
- `w16` is used by wide prefill tiles.
- `tiled` is used by short/tree verification and selected small-row paths.

Removing a representation is therefore not automatically a free memory win. Any experiment must compare PP, TG, TTFT and output identity against the immediately preceding build. `HALF_DENSE_WEIGHTS` in `crates/oxide-engine/src/qwen4.rs` can disable the half copy for an experiment, but there is no equivalent single switch for all tiled uses.

The 4096-row prefill plan is another major target. `Qwen4Gpu` keeps full-size and small-plan scratch through different fields, while `batch_cache`, `batch_big`, `batch_scratch` and `batch_small_scratch` have different ownership and cloning behavior. A bounded byte-aware cache or shared scratch design must preserve buffer lifetime and plan bindings; simply dropping cached vectors or globally reusing one buffer is unsafe.

RSS is not stable enough to diagnose the Metal gap by itself. Otherwise identical cold Oxide runs ranged from roughly 2.5 to 14.4 GiB after the request, with peaks up to 19.4 GiB, while Splash stayed near 2.8 GiB. Transient file-backed mappings and purgeable pages are likely polluting the comparison. Add external macOS physical-footprint sampling before treating cold peak RSS as an optimization target. Splash exposes a related diagnostic at `memory_governor.host_telemetry.phys_footprint_bytes` in `/status`; Oxide `/oxide/v1/usage` currently reports resident memory rather than physical footprint. Keep external process-tree measurement authoritative and internal counters diagnostic.

## Immediate next steps

1. [ ] Add a per-allocation memory census or temporary labels around dense repacking and batch-plan construction. Confirm exact half, tiled, full-plan, small-plan, draft and KV totals before deleting anything.
2. [ ] Run controlled layout experiments with identical model/draft/LoRA/prompt settings. Start with `HALF_DENSE_WEIGHTS=false` to quantify the 3.40 GiB layout component, then test tiled layouts separately. Save before/after raw output and speed reports; revert any change that loses a speed or correctness gate.
3. [ ] Redesign prefill scratch caching around an explicit byte budget and deterministic LRU, or safely share compatible scratch between row classes. Include dense/sparse QSA keys and cloned buffer ownership in accounting. Add warm-hit, eviction and alternation tests.
4. [ ] Add process-tree physical-footprint sampling to `scripts/bench-compare.py`, retain RSS as a secondary signal, and make missing memory samples fail the gate. Compare loaded idle, request peak and post-request idle.
5. [ ] Re-run the matched benchmark after each memory change. Cold PP must recover above Splash without sacrificing the current TG and hot-TTFT wins.
6. [ ] Finish raw answer capture and validation in the harness: response text, finish reason, HTTP failures, prompt/completion token counts and content hash. Add a reviewed code-finding rubric, unique valid-finding counts and false-positive counts under `tests/bench/`.
7. [ ] Close the Phase 5 correctness work before declaring the padded prefill/plan-cache changes complete.

## Known correctness and coverage blockers

- `batched_prefill_floor_matches_token_path` is still an ignored failure at row 502 in `crates/oxide-engine/tests/qwen4_correctness.rs`.
- `long_context_qsa_floor_and_rollback_matrix` still fails the bitmap assertion at `(512, 513)`.
- The plan cache still needs tests at different positions and across the dense/sparse QSA boundary, plus padded-row state-identity tests around row-class and QSA block boundaries.
- GGUF still uses the host path. `Qwen4Gpu` rejects it with `GGUF weights use the host plan for now`.
- Full CI still lacks the documented real fixtures under `tests/floors/`, `tests/fixtures/qwen4-35b-a3b` and related paths. Do not fabricate golden values or count ignored tests as passing.

## Useful commands

Build the server:

```bash
cargo build --release -p oxide --no-default-features
```

Inspect target-only memory at 32K:

```bash
cargo run --release -p oxide-engine --example qwen4_pp -- \
  /Users/Radu/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  1 0 ctx=32768
```

Run the current matched benchmark:

```bash
python3 scripts/bench-compare.py --cold-runs 3 --hot-runs 3 --gate --out tests/bench/splash-parity
```

Before finishing a change, run focused tests serially where real-model GPU state is involved, then `cargo fmt`, relevant clippy/test targets and `git diff --check`. Full workspace CI and the ignored real-model correctness suites remain required for final completion.

## Key files

- `crates/oxide-engine/src/qwen4.rs`: dense repacking, `HALF_DENSE_WEIGHTS`, public model ledger.
- `crates/oxide-ops/src/quant_kernels.rs`: `GpuAffine`, `with_half`, `with_tiled`, buffer ownership.
- `crates/oxide-engine/src/qwen4_gpu.rs`: batch-plan cache, scratch ownership, KV and memory ledger.
- `crates/oxide-engine/src/qwen4_gpu/batch.rs`: packed, half and tiled kernel selection plus batch scratch layout.
- `crates/oxide-engine/src/qwen4_gpu/README.md`: nearest engine/GPU documentation; update it if allocation behavior changes.
- `crates/oxide-serve/src/engine.rs`: startup and admission plan warmup.
- `crates/oxide-engine/examples/qwen4_pp.rs`: target-only timing and new memory-ledger diagnostic.
- `scripts/bench-compare.py`: matched benchmark and memory gates.
- `tests/bench/floors.json`: speed and 10% memory thresholds.
- `tests/bench/splash-parity.{json,md}`: latest raw measurements and failed-gate report.
- `crates/oxide-engine/tests/qwen4_correctness.rs`: known heavy correctness gates.

No memory optimization has yet been validated, and complete parity is not achieved.
