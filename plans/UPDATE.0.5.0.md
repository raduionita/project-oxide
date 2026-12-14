# Update 0.5.0 - Speculative decoding framework

**Status:** done. Exact verification is the default; approximate verifiers must be named explicitly.

## Specs

**Goal.** Ship the speculative machinery with an exactness contract: n-gram, draft-model and block proposers, a best-first tree, a measured tree budget, and device-side accept with one host sync per cycle.

**Scope.** `Proposer`/`Verifier` traits with `Exact` as the only mode that makes a distribution claim; suffix-tree n-gram; draft-model proposer; MTP layout and separately quantized head; DFlash/DFlash2/DSpark block proposers; KFlash-style tree, ancestor mask and packed tree attention; tree budget from a cost table; `spec_accept`; greedy tail.

## Decisions

None recorded separately.

## Tasks

All shipped: proposer and verifier traits, n-gram, draft model, MTP framework, block proposers, tree and mask, budget controller, `spec_accept`, greedy tail.

## Validation

M3 Max 64 GB, debug build:

- Exact-mode TV distance 3.89e-4 against the analytic target over 1e6 speculative steps; 1.26e-3 against an independently sampled plain-decode arm, which is sampling noise.
- `--spec 0` is byte-identical to plain decode; depths 1-6 change no token.
- Synthetic MoE tree: 0 of 17 paths accepted from the wrong expert, 1 of 17 from the routed one.
- `spec_accept` costs exactly one wait per cycle at depths 1-8, zero mid-cycle, over 500 cycles per depth.
- Digest `3b11480adbcf54a3`, 14 shaders; 261 tests; `cargo xtask ci` green.

Gates: all passed. Speedup is reported, not gated.
