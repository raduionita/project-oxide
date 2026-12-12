# 1.2.0 - Qwen3.8-Flash-Next

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 gate

fingerprint matches the live checkpoint census; unsupported releases refuse.

## Step 2 gate

top-1 ≥ 99.5% / mean KL ≤ 1e-3 on short context; long-context floor per `tests/floors`; greedy identity on fixed prompts.

## Gate (functional)

a simulated 32 GB run completes and matches the 64 GB arm's logits within the long-context floor; no deadlock, corruption or stale lease; expert bytes/token, hit rate and p99 stall are reported, not gated.

## Gate (functional)

a context switch preserves KV/state and yields an identical continuation; ledger closes ±5%; switch latency is reported, not gated.

## Exit gates

- [ ] All supported variants pass their quality floors; `tests/bench/1.2.0.json` committed
- [ ] Correct path selected with no fallback on M3 Max and M5
- [ ] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [ ] Streaming and context re-plan stay within `max_process`; caches reconcile to zero on teardown
- [ ] No harmful changes: `1.0.0` and `1.1.0` tests and floors stay green
- [ ] `cargo xtask ci` green
