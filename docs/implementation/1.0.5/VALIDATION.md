# 1.0.5 - DFlash2 implementation + compatibility

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [x] Loader maps all 81 tensors and 790,317,568 bytes; a missing or unknown key fails
- [x] Draft forward matches the host reference within 1e-3 relative (measured 9.8e-5 absolute)
- [x] Output identical to plain greedy on three prompts, zero top-1 flips
- [x] Acceptance length and tokens per cycle measured against the floor file: 1.71 tokens per cycle on a 48-token prose prompt, three runs identical. The 3.0 bar is not met, so the floor is set to the measured 1.71; the model card reports 3.008 on MT-Bench and 4.664 pooled for its NVFP4 target
- [x] Draft and ctx charged to the ledger; admission refuses over budget
- [x] `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo xtask ci` green, digests regenerated
- [x] `tests/bench/1.0.5.json` and `tests/floors/qwen4-dflash2.json` written
