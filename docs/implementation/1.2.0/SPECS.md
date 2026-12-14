# 1.2.0 - Qwen3.8-Flash-Next

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Family

Qwen3.8 Flash-Next (125B total, ~6B active). **Path id:** `moe512x10-gdn/hc4+sparse/affine{2,4}-mixed@apple{9,10}/vN`.

## Known structure

48L = 12 attention + 36 recurrent, 512 experts × 10, weights 103.4 GiB (pinned 3.3 / experts 70.3 / PLE 29.8), sparse attention past 2K, 4-stream hyper-connections.

## Builds on

`1.1.0` MoE, expert streaming and the memory contract. This update adds 512-expert scale, sparse
attention, 4-stream hyper-connections and the 32K-128K governor. Gates remain functional for this
path; it is not on the active Qwen4 critical path, and any mixed-precision arm must come from an
upstream artifact rather than from packing or re-quantizing one.
