# 1.0.0 - Qwen4-35B-A3B

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

**Family:** Qwen4 MoE hybrid (attention + GDN) with PLE. **Path id:** `moe256x8-gdn/hc4+ple/affine{2,4,6,8}-mixed@apple{9,10}/vN`.

**Known structure:** 40L = 10 attention + 30 GDN, 256 experts x 8 active, head_dim 256, hidden 2048, vocab 248320, PLE ~10.7 GiB, hyper-connections.

**Release scope:** `Update 1.0.0` is the base path; `1.0.1` the 4-bit optimization pass; `1.0.2` MTP/speculative wiring; `1.0.3` the PLE and n-gram table path; `1.0.4` 128K context; `1.0.5` DFlash2; `1.0.6` batched prefill and grouped MoE; `1.0.7` 6-bit; `1.0.8` 8-bit. 2-bit cold and the loop variant stay unscheduled.

**Variants covered:** 4-bit primary for `1.0.0`; 6-bit and 8-bit follow in `1.0.7` and `1.0.8`; 2-bit cold is unscheduled until a new ladder and a per-model floor pass; fine-tunes and re-uploads with the same architecture (path parameterized by vocab/tokenizer); MTP checkpoints (`1.0.2`) and the DFlash2 draft head (`1.0.5`). A genuinely different layer schedule (e.g. looped) is a new structural variant. The path id names the whole family; `1.0.0` validates `affine4` only, and every later bit width carries its own floor.

**Builds on:** the `0.x` execution core, quantization framework and kernel set. This release
establishes the memory contract, GDN, MoE routing, PLE and hyper-connections. **Expert streaming**
ships in `Update 1.0.0` Step 3: the arena, slab slices, host ARC cache, slot reuse, prompt
pass-through and bounded reads are implemented and measured on the forced-small arm. `Update 1.2.0`,
Step 3 scales the same path to 512 experts and the 32 GB machine. Gates here are correctness, tests,
leaks and no harmful changes; streaming hit rates and throughput are reported, not gated.

**Current status of 1.0.0:** historical. Its streaming and slab framing describes what shipped then.
The active objective is [`1.0.6`](../1.0.6/SPECS.md), which reads the upstream MLX artifact directly
and does not require a slab (root `ARCHITECTURE.md` section 2, `1.0.6/DECISIONS.md` D-030).

Base path: memory contract, fingerprint, routing, attention, recurrence, hyper-connections, PLE projection, golden logits and the first bench matrix.
