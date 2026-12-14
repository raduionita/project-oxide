# 1.3.0 - Cross-model optimization (speed gates)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 - Freeze the baseline

- [ ] Run `xtask bench matrix` on all three models, every supported quant, 4K/32K/128K where applicable, on M3 Max 40c / 64 GB and the 32 GB arm
- [ ] ≥3 seeds, ABBA interleaving, pinned binary/commit, declared cache state, recorded thermal state
- [ ] Commit `tests/bench/1.3.0-baseline.json`
- [ ] Define the speed minimum per `(model, quant, context, metric)` as the baseline median, with a ±2% noise tolerance
- [ ] Record at least: decode tok/s, prefill tok/s, TTFT, p99 miss stall, 32K↔128K switch time, RSS, expert hit rate, spec tokens/cycle

## Step 2 - Per-model optimization tracks

- [ ] **27B:** fusions, split-K GEMV, prefill GEMM tuning, KV codec choice, spec tree
- [ ] **Qwen4:** mixed 2/4 kernels, PLE row cache, batched GEMM prefill, routing and prefetch policy
- [ ] **Flash-Next:** sparse attention, 4-stream HC fusions, tiering/prefetch, 64 GB arm
- [ ] Every candidate is A/B measured on the same protocol; keep only a measured win

## Step 3 - Speed gates

**[S]** This is no longer "the new contract". Qwen4 is already gated in `1.0.6`; the gates below
apply to the remaining models and to no-regression against recorded baselines.


- [ ] Decode, prefill, TTFT, p99 stall and context-switch time are **≥ baseline − 2%** for every model, quant and context
- [ ] The default path is within **2% of the fastest measured candidate** (selection gate now active)
- [ ] Quality floors are unchanged; no top-1/KL regression
- [ ] Leak and RSS checks are unchanged
- [ ] A change that lowers any gated metric fails CI
- [ ] The new measured median becomes the minimum for the next update
