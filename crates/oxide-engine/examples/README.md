# Engine Examples

## Purpose

`crates/oxide-engine/examples/` is a development and benchmarking suite for kernels, Qwen4 execution, verification, trees, drafts, memory, and performance. These binaries are diagnostic evidence and experiment drivers, not public library APIs and not part of the automated workspace test suite.

## Responsibilities

- Measure bandwidth, GEMM/GEMV throughput, queue latency, prefill/decode phases, and resident RSS.
- Check numerical determinism, phase hashes, replay behavior, layer outputs, tap capture, and logits against references.
- Profile Qwen4 plans, step timings, reprints, uploads, streaming, QSA, and tree verification.
- Exercise speculative drafting, DFlash2, MTP, tree simulation, acceptance diagnostics, and draft accuracy.
- Provide the pinned Qwen4 goal benchmark and long-run soak helpers.

## Architecture

Each file is a standalone `main` binary built against `oxide-engine` and supporting crates. Most examples require a local Qwen4 checkpoint, a Metal device with embedded kernels, or both. Synthetic examples can run without checkpoint files; examples that inspect real weights read checkpoint paths or environment-driven defaults from their own source. They intentionally use internal instrumentation and diagnostic hooks that are not promised as stable API.

## Directory Structure

```text
crates/oxide-engine/examples/
  bench_*        bandwidth, dense, GEMM, and gather benchmarks
  check_*        determinism, commit, drift, layer, linear tree, tiled, verify, tree checks
  profile_*      cycle, decode, kernel, propose, skip, and step profiling
  debug_*        count and GEMM debug dumps
  diag_*         draft accuracy and tree diagnostics
  replay_*       replay comparison and cycle checks
  qwen4_*        Qwen4 performance, path, logits, QSA, plan, stream, upload, verify, draft, tree, and soak tools
```

## Important Files and Groups

- `qwen4_goal.rs`: goal benchmark for a pinned Qwen4 Q4 setup.
- `qwen4_soak.rs`: long-run Qwen4 stability probe.
- `qwen4_prompt.rs`: prompt hashing and conformance-side prompt behavior.
- `qwen4_verify.rs`, `qwen4_verify_logits.rs`, `qwen4_verify_profile.rs`, `qwen4_verify_skip.rs`: target verification correctness and timing.
- `qwen4_dflash2.rs`, `qwen4_draft_probe.rs`, `qwen4_mtp.rs`, `qwen4_spec.rs`: draft head and speculative execution diagnostics.
- `qwen4_tree_profile.rs`, `qwen4_qsa_debug.rs`, `qwen4_replan.rs`, `qwen4_stream.rs`, `qwen4_upload.rs`, `qwen4_replay_cost.rs`, `qwen4_split.rs`, `qwen4_stage.rs`, `qwen4_trace.rs`, `qwen4_resident_rss.rs`, `qwen4_rate.rs`, `qwen4_pp.rs`, `qwen4_paths.rs`, `qwen4_logits.rs`, `qwen4_ab.rs`, `qwen4_gather_audit.rs`, `qwen4_smoke.rs`: Qwen4 plan, telemetry, and audit tools.
- `bench_bw.rs`, `bench_dense*.rs`, `bench_gemm_x.rs`, `bench_gather.rs`: bandwidth and matrix microbenchmarks.
- `check_tiled*.rs`, `check_n8.rs`, `check_halfgemm.rs`, `check_det.rs`, `check_seq_hash.rs`, `check_commit.rs`, `check_layers.rs`, `check_ple_cost.rs`, `check_div.rs`, `check_drift*.rs`, `check_target_det*.rs`, `check_linear_tree.rs`, `check_treerow.rs`, `check_tree*.rs`, `check_verify_token.rs`: numerical and state checks.
- `profile_cycle.rs`, `profile_decode.rs`, `profile_kernel.rs`, `profile_propose.rs`, `profile_skip.rs`, `profile_steps.rs`: profiling drivers.
- `checkdraft.rs`, `diag_draft_acc.rs`, `diag_tree.rs`, `draft_acc.rs`, `sim_tree.rs`, `tapcheck.rs`, `replay_compare.rs`, `replay_cycles.rs`, `debug_counts.rs`, `debug_gemm.rs`: draft, tree, tap, replay, and debug tools.

## Core Concepts

- Goal benchmarks measure the engine's target metrics (prefill throughput, token generation throughput, time to first token) under explicit hardware and checkpoint assumptions.
- Verification examples inspect accepted rows, logits deltas, tap capture, and commit behavior on the Qwen4 GPU plans.
- Draft diagnostics measure proposal accuracy, tree shapes, lookup behavior, and profile-time tradeoffs, but target verification remains the correctness boundary.
- Replay and determinism checks compare repeated executions and host/GPU phase hashes to detect drift or nondeterminism.
- Soak tools look for long-run leaks, slot/lease invariant violations, and stability issues.

## Execution Flow

Run an example from the workspace root, for example:

```sh
cargo run -p oxide-engine --example qwen4_goal --release
cargo run -p oxide-engine --example qwen4_smoke --release
cargo run -p oxide-engine --example sim_tree
```

Most Qwen4 examples accept a checkpoint path or look for a configured local checkpoint, and require a supported Apple Silicon GPU. Read the example source first to see its arguments, checkpoint assumptions, and output format. Build failures or runtime errors on unsupported hardware or missing checkpoints are expected diagnostics, not unit-test failures.

## Public Interfaces

Examples have no stable library interface. They use public and diagnostic APIs from:

- `oxide_engine::qwen4`, `qwen4_gpu`, `spec`, `dflash2`, `mtp`, `expert`, `metrics`, `logits`.
- `oxide_ops` kernel wrappers and `oxide_metal` device helpers.
- `oxide_io` checkpoints and tokenizers.

Command-line arguments are defined per example in its `main` function. There is no shared argument parser guarantee.

## Internal Dependencies

All examples depend on the `oxide-engine` crate plus its dependencies. Many directly use `oxide-metal`, `oxide-ops`, `oxide-io`, `oxide-models`, `oxide-quant`, or `oxide-kernels` dev/runtime crates as allowed by the engine manifest. They are compiled as Cargo examples and are not included in downstream library artifacts.

## Consumers

- Developers use them for performance tuning, kernel validation, and Qwen4 bring-up.
- Some diagnostics feed decisions about constants or plans but are not wired into CI gates.
- `xtask` packaging and CI do not run these examples by default. Tests and specific workflows may invoke them manually.

## Invariants and Constraints

- Examples must not be treated as canonical architecture documentation or public stability commitments.
- No example should be required to run for normal CLI, serving, or workspace tests.
- Real-checkpoint examples may require large model files and supported GPUs; synthetic examples may require Metal.
- Instrumentation and skip hooks change runtime behavior and must be used only for diagnostics.
- `notes/future-research.md` ideas are not implemented here unless the example and engine source actually provide them.

## Extension Points

- Add focused diagnostic examples when validating a new kernel or plan.
- Name examples with the existing `bench_`, `check_`, `profile_`, `diag_`, `replay_`, or `qwen4_` conventions.
- Prefer adding automated validation to crate integration tests when a check must gate changes; keep examples for evidence, exploration, and profiling.

## Testing

Examples are not executed by `cargo test --workspace` and are not part of the headless TUI gate. They compile as part of `cargo build -p oxide-engine --examples`. Their correctness depends on preconditions and assertions internal to each file. Some files print measurements without asserting pass/fail. Use the integration tests under `crates/oxide-engine/tests/` for gating correctness.

## Implementation Notes

Because the suite grew around Qwen4 bring-up, many files share similar argument and checkpoint conventions without a common helper. Prefer inspecting source over inferring behavior from names. Memory and QSA examples touch larger plans and can take substantial time or memory. Release builds are recommended for timing measurements; debug builds are suitable only for logic checks.

## Related Documentation

- [oxide-engine README](../README.md)
- [spec subsystem](../src/spec/README.md)
- [Qwen4 GPU subsystem](../src/qwen4_gpu/README.md)
- [metal/README.md](../../../metal/README.md)
- [tests/README.md](../../../tests/README.md)
