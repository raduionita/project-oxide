# 1.1.0 - Qwen3.8-27B

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Family

Qwen3.8 dense hybrid (attention + GDN). **Path id:** `dense-gdn/affine{2,4,6,8}@apple{9,10}/vN`.

## Known structure

64L = 16 attention / 48 recurrent, GQA 24Q/4KV, head_dim 256, ~25.9B params, 17.0 GiB at 4-bit.

## Variants covered

MLX 2/4/6/8-bit; fine-tunes, abliterated and re-uploads with the same architecture and vocab; MTP checkpoints (`Update 1.1.1`); Looped-Qwen3.8-27B (separate structural variant `dense-gdn-loop` using the `0.4.0` loop executor).

## Why second

the dense sibling lands after the newer MoE family because it adds no new machinery - the same GDN path on a 64-layer dense schedule, with no experts, no PLE and no routing. Landing it second gives the memory contract and the streaming scheduler a simpler second consumer before Flash-Next adds 512-expert scale, and keeps the dense reference arm available for every later comparison.

## Builds on

`1.0.0` GDN kernels, the memory contract and the streaming scheduler, with no expert stores. Gates
are correctness, tests, leaks and no harmful changes. **[S]** "Performance is measured and reported,
not gated" is superseded as a global rule: Qwen4 is gated now in `1.0.6`. The 27B path stays
report-only until its own baseline is recorded.
