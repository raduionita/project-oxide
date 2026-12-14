# 1.1.0 - Qwen3.8-27B

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 gate

every supported HF release variant resolves to a registered path; everything else refuses with a mismatch report.

## Step 2 gate

top-1 agreement ≥ 99.5%; mean KL ≤ 1e-3; greedy 200 tokens byte-identical on 8 prompts; sampler unit tests cover every mode.

## Step 3 gate

cached vs uncached prefix logits are identical; a 128K run completes with correct logits; ledger closes ±2%; no stale leases/KV pages; over-budget models refuse.

## Step 4 gate

**[S]** Amended: Qwen4 is speed-gated in `1.0.6`, so "none for speed" is no longer a global rule. For
the 27B path the matrix is committed and the correct path is selected; its fastest-path and
no-regression gates activate once this path has a recorded baseline.

## Exit gates

- [ ] All supported variants pass their quality floors; `tests/bench/1.1.0.json` committed
- [ ] `model plan` within 15% of measured for 32/64 GB
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; KV/buffer refcounts balance
- [ ] No harmful changes: `1.0.0` Qwen4 tests, floors and streaming metrics stay green
- [ ] `cargo xtask ci` green
