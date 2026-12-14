# Update 1.0.8 - 8-bit quality arm

**Status:** planned, off the critical path, queued behind [1.0.6](UPDATE.1.0.6.md).

## Specs

**Goal.** Add the upstream 8-bit Qwen4 arm for 64 GB and larger machines, as a quality reference beside the 4-bit and 6-bit arms.

**Artifact.** An upstream 8-bit distribution with a pinned revision. It is not built by converting or re-quantizing a smaller checkpoint (root [ARCHITECTURE.md](../ARCHITECTURE.md) section 2).

**Non-goals.** Any speed gate. Any packing path.

## Decisions

**[S] Pack an 8-bit arm from an existing checkpoint.** Prohibited as a persistent transformed copy; use the upstream export.

## Tasks

- [ ] Load the upstream 8-bit artifact on 64 GB+ machines and register it.
- [ ] Give the arm its own floor file; check the resident fit with `model plan` before load.
- [ ] Report quality per byte and decode tok/s against the 4-bit and 6-bit arms.
- [ ] Commit `tests/bench/1.0.8.json`.

## Validation

- [ ] The 8-bit floor passes before any quality claim.
- [ ] `model plan` shows the arm fits before load.
- [ ] `tests/bench/1.0.8.json` committed.

### 1.0.x line status

Recorded when this plan was consolidated:

- 1.0.0 through 1.0.5 shipped; 1.0.6 remains open and is not claimed.
- Quality unchanged across the shipped updates: 24/24 greedy, mean KL 5.490e-11, p99 5.505e-10.
- Every previously covered path stays green; `cargo xtask ci` green at digest `f8cd6953f9d0955f`.
