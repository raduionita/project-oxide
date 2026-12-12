# 0.5.0 - Speculative decoding framework (3 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Measured (M3 Max, 64 GB, macOS 27.0.1, debug build)

Exact-mode TV distance **3.89e-4** against the analytic target over **1e6** speculative steps (212 ms), and 1.26e-3 against an independently sampled plain-decode arm (two empirical estimates, so both carry sampling noise; the analytic comparison is the gate). `--spec 0` is byte-identical to the default path on `tests/fixtures/reference-tiny` (`oxide run … --spec 0` vs the default, same `output`/`decoded` lines) and the engine-level test also proves depths 1–6 change no token. The synthetic `MoE` arm verifies **0 of 17** paths from the wrong expert and **1 of 17** from the routed expert, with 16 rejected sibling branches. `spec_accept` costs **exactly one wait per cycle at every depth 1–8**, with **0** waits between an encode and its commit, over 500 cycles per depth. Kernel digest moved to `3b11480adbcf54a3` (**14 shaders**) because `spec_accept` is new; `cargo xtask ci` green at **261 tests**. Speedup is reported, not gated: on the random tiny fixture the n-gram arm accepts nothing (there is no repetition to find), and the repeated-phrase arm reports its own proposal instead of a fabricated rate.

## Exit gates (exactness; speedup reported)

- [x] Exact-mode TV distance < 1e-3 over 1e6 samples; product sampler matches plain decode - 3.89e-4 (`exact_mode_matches_the_target_over_a_million_samples`, `exact_mode_stays_within_one_thousandth_of_the_target`)
- [x] `--spec 0` is byte-identical to plain decode on the reference path - `spec_zero_is_byte_identical_to_plain_decoding` and the CLI comparison above
- [x] A synthetic MoE tree accepts only verified tokens; speedup is reported - `a_synthetic_moe_tree_accepts_only_verified_tokens` (0/17 wrong, 1/17 routed, every accepted token equal to the routed expert's prediction)
- [x] `spec_accept` produces no host synchronization in the trace - `spec_accept_produces_no_host_sync_in_the_trace` (1 wait/cycle at depth 1–8, 0 mid-cycle)
