# 1.0.7 - 6-bit variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

The update title is the scope; the work sits in [TASKS.md](TASKS.md) and the proof in
[VALIDATION.md](VALIDATION.md).

## Status note

Planned, off the critical path. The active objective in [`1.0.6`](../1.0.6/SPECS.md) is the
4-bit artifact performance gate. A 6-bit arm is a separate quality arm with its own upstream
artifact (`mlx-community/Qwen4-35B-A3B-6bit`, revision `019909c5435af1b764de1d342cfd710d1e90fbcb`);
it is never produced by re-quantizing or repacking the 4-bit model (root `ARCHITECTURE.md`
section 2).
