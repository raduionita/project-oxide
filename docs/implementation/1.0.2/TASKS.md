# 1.0.2 - MTP/speculative wiring

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Status: shipped

The head ships in `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (76 `mtp.*` tensors, 507,549,824 bytes at 4.74 effective bits) and loads through `MtpHead::load` with the widths and groups stored per tensor. On the target's layer-39 tap it agrees with the target's greedy next token 45.5% on prose and 53.0% on the pattern at depth 1. The spec cycle keeps its n-gram proposer; the head is measured standalone through `qwen4_mtp`, so the two draft arms stay independent.

## Tasks

- [x] Load `mtp.*` heads from the checkpoint with their own quant width and group size (head source `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`; `MtpHead::load` reads widths 4 and 8, groups 64 and 128, and builds each expert through `GpuAffine::view`)
- [x] Typed spec config, off by default; no environment variables
- [x] `--spec 0` is byte-identical to plain decode
- [x] Exact verification of every accepted token when enabled
- [x] GPU GDN snapshot so a draft can start from the target's state
- [x] Depth 1-3 wiring and acceptance accounting
- [x] Floor file for the MTP arm: `--spec 0` identity and exact-mode TV < 1e-3
