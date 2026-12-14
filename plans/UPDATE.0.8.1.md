# Update 0.8.1 - CLI pack target

**Status:** done. A pack no longer writes beside a read-only source, and `--out` behaves as documented.

## Specs

**Goal.** Make the pack target rules explicit and tested: refuse to write into the source checkpoint, resolve a default under the namespaced store, and verify the result without a second full allocation.

**Scope.** CLI target rules, default store resolution, post-write verification through `SlabIndex::open`.

## Decisions

None recorded separately.

## Tasks

All shipped: pack target rules, default path, verification, CLI tests.

## Validation

- Pack target rules covered by CLI tests; fmt and clippy clean.
- A real pack wrote `~/.oxide/models/qvonyx/Qwen3-0.6B-MLX-4bit-oxide/model.slab`, 316,879,833 bytes, and read back 704 tensors.
- `cargo xtask ci` green, digest `3b11480adbcf54a3`.

Gates: all passed.
