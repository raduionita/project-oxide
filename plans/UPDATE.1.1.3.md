# Update 1.1.3 - Looped Qwen3.8-27B variant

**Status:** planned, part of the 1.1.x line.

## Specs

**Goal.** Support the Looped-Qwen3.8-27B releases as the separate structural variant `dense-gdn-loop`, reusing the 0.4.0 loop executor over the 1.1.0 weights and kernels.

**Scope.** Loop fields join the fingerprint. The executor reuses layer weights across passes, so the ledger charges the physical weights once.

## Decisions

None recorded separately.

## Tasks

- [ ] Register `dense-gdn-loop` for the Looped-Qwen releases.
- [ ] Bind the 0.4.0 loop executor to the variant.
- [ ] A 3-pass loop matches manually unrolled 72-layer execution bitwise.
- [ ] Greedy identity on fixed prompts against the unlooped arm.
- [ ] Exact-mode TV below 1e-3 and `--spec 0` matches 1.1.2 bitwise.

## Validation

- [ ] 3-pass loop equals manually unrolled 72-layer execution bitwise.
- [ ] Greedy identity on fixed prompts against the unlooped arm.
- [ ] Exact-mode TV below 1e-3.
