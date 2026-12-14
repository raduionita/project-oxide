# Update 1.3.0 - Cross-model baseline and no-regression gates

**Status:** planned. Prerequisite: 1.0.0, 1.1.0 and 1.2.0 are functionally complete and green, so all three models run correctly.

## Specs

**Goal.** Run each covered model, re-check its code path, and freeze the measured result as a floor that later changes cannot regress. The minimum is the model's own measured median, not a hand-picked target. For Qwen4 the minimum is the 1.0.6 result once its gates are recorded.

**Superseded framing.** The original "first update where performance is a gate" no longer holds: Qwen4 is gated in [1.0.6](UPDATE.1.0.6.md) now. 1.3.0 is the cross-model no-regression line for the other paths.

## Decisions

No update-specific decisions.

## Tasks

1. **Freeze the baseline.** Run `xtask bench matrix` on all three models, every supported quant and 4K/32K/128K where applicable, on the 40-core M3 Max with 64 GB and on the 32 GB arm. At least 3 seeds, ABBA interleaving, pinned binary and commit, declared cache state, recorded thermal state. Commit `tests/bench/1.3.0-baseline.json`. Define the minimum per (model, quant, context, metric) as the baseline median with a 2% noise tolerance. Record decode tok/s, prefill tok/s, TTFT, p99 miss stall, 32K to 128K switch time, RSS, expert hit rate and spec tokens per cycle.
2. **Per-model optimization tracks.** 27B: fusions, split-K GEMV, prefill GEMM tuning, KV codec choice, spec tree. Qwen4: mixed 2/4-bit kernels, PLE row cache, batched GEMM prefill, routing and prefetch. Flash-Next: sparse attention, 4-stream hyper-connection fusions, tiering and prefetch, 64 GB arm. Every candidate A/B measured on the same protocol; keep only a measured win.
3. **Speed gates.** Decode, prefill, TTFT, p99 stall and context-switch time at or above baseline minus 2% for every model, quant and context. The default path within 2% of the fastest measured candidate. Floors unchanged. Leak and RSS checks unchanged. CI fails on any gated regression. The new median becomes the minimum for the next update.

## Validation

- The baseline is committed and reproducible; every later measurement compares against the file, not against memory.
- Each track either improves a primary metric or publishes a ceiling analysis explaining why the baseline is already at the bandwidth or compute limit.
- Exit gates: [ ] baseline committed and every gated metric at or above baseline minus noise; [ ] fastest-path selection proven per model and quant; [ ] changelog reports achieved percentage of peak and delta per model; [ ] `cargo xtask ci` green with the speed gate.
