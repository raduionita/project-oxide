# 1.0.8 - 8-bit variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [ ] Load the upstream 8-bit artifact on 64 GB+ machines and register it
- [ ] Own floor file; resident fit checked by `model plan` before load
- [ ] Report quality per byte and decode tok/s against the 4-bit and 6-bit arms
- [ ] Add the arm to `tests/bench/1.0.8.json`
- [S] Pack an 8-bit arm. Prohibited for the current objective; use the upstream export.
