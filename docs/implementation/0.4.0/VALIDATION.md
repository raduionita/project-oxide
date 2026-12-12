# 0.4.0 - Serving, scheduling, reasoning, loop executor

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured (M3 Max 40c / 64 GB, macOS 27.0.1, debug build)

`crates/oxide-serve/tests/gates.rs` runs its five gate tests in 16.85 s; the isolation gate - four concurrent 4,096-token prefills plus four sequential re-runs of the same prompts - is the bulk of that. No tok/s figure is claimed: the reference model is a 2-layer correctness fixture, not a throughput target, and the first speed gate is `1.3.0`. `cargo test --workspace` → 231 passing, 0 failing (4 of them `oxide-serve::wire` dialect tests); `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo xtask ci` exit 0; `kernels.lock ok (602586fbaa46f049, 13 shader(s))` - no `.metal` source changed in this update. The refusal policy was also exercised against a live listener: `oxide serve … --force-path x` exits 1 before binding, `--allow-reference-fallback` is required for the reference path, and `/status` reports `path: "reference"`.

## Exit gates (functional; latency/throughput reported)

- [x] Reasoning budget enforced; no leakage into `content` - budget 3 → 3 reasoning tokens, budget 1 → 1, forced close on the over-budget token, and `content` contains neither reasoning text nor a marker (`the_reasoning_budget_is_enforced_without_leaking_into_content`)
- [x] Four concurrent 4K requests stay isolated: no cross-request KV, state or prefix leakage - four 4,096-token prompts on four slots run together, then each runs alone, and all four produce identical token streams; the four answers are pairwise distinct, so the agreement is not a shared answer (`four_concurrent_requests_stay_isolated`)
- [x] `/v1/draft` restores the checkpoint and yields an identical continuation - checkpoint at `prompt+1` registered as `cp-<position>-<bytes>`; the resumed run and the unprefilled run over the same tokens agree token-for-token (`a_draft_checkpoint_restores_an_identical_continuation`)
- [x] A synthetic 2-pass loop matches manually unrolled execution bitwise - `LoopSpec::new(0, 3, 2)` with one convex mixer: the executor's final state equals a hand-written pass → mix → pass unroll exactly (`a_two_pass_loop_matches_manual_execution_bitwise`)
