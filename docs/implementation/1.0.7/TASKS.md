# 1.0.7 - 6-bit variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [ ] Load the upstream 6-bit artifact directly and register its per-slot bits descriptor
- [ ] Verify the loader preserves the upstream codes, scales, biases and group size exactly
- [ ] Own floor file for the 6-bit arm; no claim until it passes
- [ ] Report quality per byte and decode tok/s against the 4-bit arm
- [ ] Add the arm to `tests/bench/1.0.7.json`
- [S] Pack a 6-bit arm from the 4-bit or full-precision weights. Prohibited for the current
  objective: that is re-quantization and a persistent transformed copy. Use the upstream 6-bit
  export instead.
