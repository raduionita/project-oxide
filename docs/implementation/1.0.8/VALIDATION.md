# 1.0.8 - 8-bit variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [ ] The 8-bit floor passes before any quality claim
- [ ] `model plan` shows the arm fits before load
- [ ] `tests/bench/1.0.8.json` committed

### Release gates (1.0.x)

- [x] 1.0.0, 1.0.1, 1.0.2 (spec wiring plus the loaded MTP head), 1.0.3, 1.0.4 and 1.0.5 shipped; 1.0.6 remains open and is not claimed
- [x] Quality unchanged across shipped updates: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10
- [x] No harmful changes: every previously covered path's tests and floors stay green
- [x] `cargo xtask ci` green, digest `f8cd6953f9d0955f`
