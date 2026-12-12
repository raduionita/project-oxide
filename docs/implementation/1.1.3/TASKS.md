# 1.1.3 - Looped variant

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Tasks

- [ ] Register `dense-gdn-loop` as a structural variant (Looped-Qwen releases)
- [ ] Bind the `0.4.0` loop executor to the variant
- [ ] 3-pass loop matches manually unrolled 72-layer execution bitwise
- [ ] Greedy identity on fixed prompts against the unlooped arm
- [ ] Exact-mode TV < 1e-3 and `--spec 0` matches the previous patch bitwise
