# 0.8.1 - CLI pack target

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Exit gates

- [x] Pack target rules covered by CLI tests; `cargo fmt --check` and clippy `-D warnings` clean
- [x] `cargo xtask ci` green with kernel digest `3b11480adbcf54a3` and both floor files valid
- [x] A real pack wrote `~/.oxide/models/qvonyx/Qwen3-0.6B-MLX-4bit-oxide/model.slab` (316,879,833 bytes) and read back 704 tensors
