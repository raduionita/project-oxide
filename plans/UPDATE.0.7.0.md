# Update 0.7.0 - Hardening: soak, fuzz, floors, CI

**Status:** done. A day-long soak and three million fuzz cases with nothing leaked.

## Specs

**Goal.** Prove the engine survives time and hostile input: crash-safe cache recovery, cancellation, jetsam handling, thermal backoff, parser fuzzing, a 24 h soak and a CI gate that fails on a floor regression.

**Scope.** Atomic cache writes with quarantine; cancel with an exact prefix; `JetsamPlan`; monotone thermal policy; fuzz config, safetensors, slab and fingerprint parsers; soak through generations, leases, spill and ledger; CI with goldens, floors, fuzz and bench freshness.

## Decisions

None recorded separately.

## Tasks

All shipped: cache recovery, cancellation, jetsam, thermal backoff, four parser fuzz targets, soak driver, CI wiring.

## Validation

- 24 h soak: 86,400.42 s, 83,536 cycles, 5,221 generations, 83,536 leases, 249,675 pages revoked, 83,280 spill evictions. `leaked_leases 0`, `stale_leases 0`, max and final drift 0, `recovery_discards 0`, RSS 6.02 to 5.66 MiB (peak 6.86), `violations []`.
- Fuzz: 3,000,002 cases, zero panics, exit 0.
- Floors and goldens in CI; a deliberate 1% perturbation is rejected.
- `cargo xtask ci` green: fmt, clippy, 365 tests, digest `3b11480adbcf54a3` with 14 shaders, floor schema, bench check, 20k fuzz pass.

Gates: all passed.
