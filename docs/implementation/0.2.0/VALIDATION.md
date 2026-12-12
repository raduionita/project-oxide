# 0.2.0 - Execution core (4 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates (functional)

- [x] 2-layer fp32 pure-attention fixture: every op matches the CPU reference
- [x] Greedy continuation deterministic across runs and host/GPU RNG paths
- [x] Fingerprints for the three target fixtures are stable and round-trip
- [x] Unknown fingerprint refuses to run with a field-level mismatch report
- [x] RSS within the ledger ±2%
