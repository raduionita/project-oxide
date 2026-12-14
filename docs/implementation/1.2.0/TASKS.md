# 1.2.0 - Qwen3.8-Flash-Next

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 - Fingerprint verification

- [ ] Confirm 512 experts × 10 and the layer schedule from the checkpoint tensors
- [ ] Sparse-attention pattern, 4-stream hyper-connection layout
- [ ] PLE 29.8 GiB `StreamOnly` row cache
- [ ] Register the `moe512x10-gdn/hc4+sparse` path; enumerate 2-bit, 4-bit and mixed releases

## Step 2 - Correctness

- [ ] Sparse attention past 2K, hyper-connection streams, PLE row cache, router top-10
- [ ] Mixed-precision expert policy (`--cold-bits 2 --hot-bits 4`)
- [ ] Golden logits against the reference arm at short and 32K context

## Step 3 - Extreme expert streaming and tiering

- [ ] Bind `ResidencyStrategy::MoePle` to the 125B path: attention, GDN and shared weights resident; hot experts in a host-RAM cache; cold experts streamed from SSD on demand
- [ ] 512-expert host-RAM cache and GPU slots sized by the memory plan
- [ ] Expert-aware prefill chunking (128-token chunk touches 300-450 experts)
- [ ] ARC + prefetch policy for 32 GB; EXPERTDEC-style verify staging (rows 2..8 near-free)
- [ ] SSD admission control; deadlock-free eviction under pressure
- [S] `oxide model pack` with mixed-precision slabs
- [ ] Mixed-precision loading from upstream artifacts directly, if a mixed upstream export exists

The base streamed path, slot arena, staging and prefetch policy ship from `Update 1.0.0`, Step 3; this
step scales them to 512 experts and the 32 GB machine. The governor ledger and slab packer already
ship from `0.7.0` and `0.8.0`.

**[S]** The slab pack task is superseded: the current objective reads upstream artifacts unchanged
and prohibits creating a repacked or re-quantized model copy (root `ARCHITECTURE.md` section 2). If a
mixed 2/4-bit arm is wanted it has to be an upstream distribution with a pinned revision, or the cold
tier is dropped for that model.

## Step 4 - Context governor correctness

- [ ] 32K ↔ 128K live re-plan; evict experts, never KV
- [ ] Visible RAM/context trade-off in CLI/TUI/GUI
- [ ] Checkpoint/restore across a context switch
