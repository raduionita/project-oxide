# 0.7.0 - Hardening (continuous)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [x] 24 h soak with no leak, no stale lease, no ledger drift: 86,400.42 s, 83,536 cycles, 5,221 generations, 83,536 leases, 83,280 evictions, `leaked_leases 0`, `stale_leases 0`, `max_drift 0`, `final_drift 0`, `recovery_discards 0`, RSS 6.02 → 5.66 MiB (peak 6.86 MiB), `violations []`.
- [x] Fuzz targets clean for 1e6 iterations - 3,000,002 total cases, zero panics (`cargo xtask fuzz --iterations 1000000 --seed 20261209`, exit 0).
- [x] Any regression beyond a quality floor fails CI - `crates/oxide-engine/tests/golden_reference.rs` requires bitwise-equal graph/reference logits against `tests/floors/reference-tiny.json` and rejects a deliberate 1% perturbation; `crates/oxide-quant/tests/kv_floors.rs` enforces the per-codec ceilings in `tests/floors/kv-codecs.json`; `cargo xtask ci` validates both floor files and runs the tests.
