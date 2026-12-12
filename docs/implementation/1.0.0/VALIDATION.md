# 1.0.0 - Qwen4-35B-A3B

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured at 1.0.0

- Decode on an M3 Max 64 GB, 4-bit, 32K context: 557 dispatches per token (364 gemv, 193 elementwise) in one submission split across two command buffers. Five runs gave cadence 9.37-9.84 ms (median 9.72 ms, **102.9 tok/s**), device time 9.09-9.43 ms (106-110 tok/s) and CPU encode 0.25-0.32 ms; the best run on a quiet machine was 9.37 ms, 106.8 tok/s. The first command buffer carries the first 40 steps and is committed early, so the GPU wakes while the remaining 517 are encoded.
- 1,737 MB of weights move per token, so 9.40 ms of device time is ~185 GB/s effective, 46% of the 400 GB/s peak, and the gemv class alone is ~204 GB/s (51%). Inside the plan the single `lm_head` dispatch lands at 196 GB/s against 320 GB/s in the microbench, so the remaining gap is per-dispatch ramp over 557 dependent steps, not any one kernel body. The bandwidth floor is 4.34 ms, and the token spends about 95% of its wall time in GPU work.
- Quality: mean KL 5.5e-11, p99 KL 5.5e-10, NLL delta -9.2e-7, zero top-1 flips over 24 positions on three prose prompts, and a 24-token greedy continuation that matches the reference token for token. The worst logit difference is 9.2e-5.
- Soak: 2,048 tokens, best 92.7, median 88.1, worst 82.8 tok/s, resident 21.1 GB with 21.8 GB available.

## Exit gates

- [x] The 4-bit primary passes its quality floor and later arms carry their own floors; `tests/bench/1.0.0.json` committed
- [x] `model plan` within 15% of measured for 32/64 GB (estimator accuracy), with `--max-memory` reflected in the verdict
- [x] Memory cap enforced end to end: `model plan --slots 8 --ctx 32K` predicts 2.7 GiB resident plus a 542.1 MiB arena and 4.3 GiB cache headroom, the 8-slot arm at 32K derives a 4868 MiB cache and uses 540.0 MiB with 2880/2880 second-round hits, and the ledger closes without double counting (weights 1763 + kv 1280 + scratch 151 + cache 540 = 3734 MiB) against a 4,258,729,560-byte peak footprint under the 8 GiB cap
- [x] Correct path selected with no fallback on M3 Max, `moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1`, exact
- [x] Leak checks: RSS stable over 2,048 decode tokens; slot/lease/refcount balance
- [x] Expert streaming returns to baseline on teardown: the 8-slot arm peaks at 7.2 GB physical footprint and returns to 162.1 MB after drop (`ps rss` is stale here)
- [x] Host-RAM expert cache and GPU slots reconcile to zero, and streamed bytes stay within `max_process`: the 8 GiB arm derives a 1028 MiB ARC cache, hits 2880/2880 on round 1, clears to `(0,0,0,0)` on release, and peaks at 8,291,375,512 bytes
- [x] No harmful changes: every previously covered path's tests and floors stay green
- [x] `cargo xtask ci` green
