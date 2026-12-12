# 0.8.1 - CLI pack target

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] `oxide model pack` defaults to `~/.oxide/models/<org>/<name>-oxide/model.slab`; a source checkpoint is never written to
- [x] `--out` resolves a directory to `<dir>/model.slab` and a `.slab` path to the file itself, creating missing parents
- [x] The resolved output path prints on dry runs and real writes
- [x] The installed binary is `oxide` while the Cargo package stays `oxide-cli`
