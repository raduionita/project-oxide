# Update 1.2.0 - Qwen3.8-Flash-Next with tiered experts

**Status:** planned. Third model family, not on the Qwen4 critical path.

## Specs

**Family.** Qwen3.8 Flash-Next, 125B total and about 6B active. Path id `moe512x10-gdn/hc4+sparse/affine{2,4}-mixed@apple{9,10}/vN`.

**Known structure.** 48 layers as 12 attention and 36 recurrent, 512 experts with top-10 routing, 103.4 GiB of weights (3.3 pinned, 70.3 experts, 29.8 PLE), sparse attention past 2K, 4-stream hyper-connections.

**Builds on.** 1.1.0's dense path, 1.0.0's expert store and streaming, and the memory contract. This update adds 512-expert scale, sparse attention, 4-stream hyper-connections and the 32K to 128K governor.

**Non-goals.** Any mixed 2/4-bit arm built by packing; only an upstream mixed export qualifies.

## Decisions

**[S] `oxide model pack` with mixed-precision slabs.** The current objective reads upstream artifacts unchanged. If a mixed 2/4-bit arm is wanted it must be an upstream distribution with a pinned revision, or the cold tier is dropped for this model.

## Tasks

1. **Fingerprint.** Confirm 512 experts and the layer schedule from the tensors. Capture the sparse-attention pattern and the 4-stream hyper-connection layout. Bind the 29.8 GiB PLE row cache as `StreamOnly`. Register the path and enumerate the 2-bit, 4-bit and mixed releases.
2. **Correctness.** Sparse attention past 2K, hyper-connection streams, PLE row cache, top-10 router. Mixed-precision expert policy (`--cold-bits 2 --hot-bits 4`). Golden logits against the reference arm at short and 32K context.
3. **Extreme expert streaming.** Bind `ResidencyStrategy::MoePle`: attention, GDN and shared weights resident, hot experts in a host-RAM cache, cold experts streamed from SSD. Size the 512-expert host cache and GPU slots from the plan. Expert-aware prefill chunking, since a 128-token chunk touches 300-450 experts. ARC plus prefetch policy for 32 GB. EXPERTDEC-style verify staging so rows 2 to 8 are near-free. SSD admission control and deadlock-free eviction under pressure.
4. **Context governor.** 32K to 128K live re-plan that evicts experts and never KV. Visible RAM/context trade-off in CLI, TUI and GUI. Checkpoint/restore across a context switch.

## Validation

Step gates:

- Fingerprint matches the live census; unsupported releases refuse.
- Quality: top-1 at least 99.5% and mean KL at most 1e-3 at short context; long-context floor from `tests/floors`; greedy identity on fixed prompts.
- A simulated 32 GB run completes and matches the 64 GB arm within the long-context floor, with no deadlock, corruption or stale lease. Expert bytes per token, hit rate and p99 stall reported, not gated.
- A context switch preserves KV and state and yields an identical continuation; ledger closes within 5%; switch latency reported.

Exit gates:

- [ ] All supported variants pass their floors; `tests/bench/1.2.0.json` committed.
- [ ] Correct path selected with no fallback on M3 Max and M5.
- [ ] Leak checks: RSS stable over 2,048 decode tokens; slot, lease and refcount balance.
- [ ] Streaming and re-plan stay within `max_process`; caches reconcile to zero on teardown.
- [ ] No harmful changes: 1.0.0 and 1.1.0 tests and floors stay green.
- [ ] `cargo xtask ci` green.
