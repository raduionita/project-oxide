# 1.0.7 - 6-bit variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [ ] Pack a 6-bit arm and register its per-slot bits descriptor
- [ ] Pack 6-bit with the per-tensor tail rules from `0.8.0` and verify a byte-identical round trip
- [ ] Own floor file for the 6-bit arm; no claim until it passes
- [ ] Report quality per byte and decode tok/s against the 4-bit arm
- [ ] Add the arm to `tests/bench/1.0.7.json`
