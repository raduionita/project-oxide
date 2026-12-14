# Update 1.0.7 - 6-bit quality arm

**Status:** planned, off the critical path, queued behind [1.0.6](UPDATE.1.0.6.md).

## Specs

**Goal.** Add the upstream 6-bit Qwen4 distribution as a quality arm: read it directly, prove the loader preserves every stored code, scale, bias and group size, and measure quality per byte against the 4-bit arm.

**Artifact.** `mlx-community/Qwen4-35B-A3B-6bit`, revision `019909c5435af1b764de1d342cfd710d1e90fbcb`. Never produced by re-quantizing or repacking the 4-bit model (root [ARCHITECTURE.md](../ARCHITECTURE.md) section 2).

**Non-goals.** Any speed gate; this arm is compared, not gated. Any conversion path.

## Decisions

**[S] Pack a 6-bit arm from the 4-bit or full-precision weights.** Prohibited: that is re-quantization and a persistent transformed copy. The arm must come from the upstream 6-bit export.

## Tasks

- [ ] Load the upstream artifact directly and register its per-slot bits descriptor.
- [ ] Verify the loader preserves codes, scales, biases and group size exactly.
- [ ] Give the arm its own floor file; no quality claim until it passes.
- [ ] Report quality per byte and decode tok/s against the 4-bit arm.
- [ ] Commit `tests/bench/1.0.7.json`.

## Validation

Exit gates:

- [ ] The 6-bit floor passes before any quality claim.
- [ ] Direct load preserves every code, scale, bias and group size.
- [ ] `tests/bench/1.0.7.json` committed.
