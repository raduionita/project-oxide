# 1.0.0 - Qwen4-35B-A3B

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 0 - Memory contract and pre-load plan

- [x] Per-family `ResidencyStrategy` (`Dense`, `Moe`, `MoePle`, `SparseAttention`, `Mla`): classify weights, attention, recurrent state, experts, PLE, KV, scratch and cache as resident, streamed, cacheable or spillable, with a floor and cap per store (`oxide_io::residency`, printed by `model plan`)
- [x] Weight streaming fallback: layer-group (non-expert) weights streamed from SSD when the model exceeds the cap, with the same kernels and bitwise-equal logits as the resident arm: `Qwen4Weights::load_with_dense_slab` lays every dense matrix into a two-slot shared arena, `forward_streamed_mode` refills the next group while the current chunk runs through bounded slab reads, and the per-ring arena cuts GPU weights from 1,763 to 863 MiB while 5 tokens match the eager arm bitwise (max abs diff 0, top token `(8, 14.318029)`) at both 64 MiB and 1 MiB read budgets
- [x] Typed `MemoryLimits` in the config: `max_process` (whole Oxide footprint, unified Metal buffers counted once) and optional `max_metal` (wired GPU subset); CLI `--max-memory` maps to `max_process`; no environment variables
- [x] Defaults from `os_proc_available_memory` and Metal `recommendedMaxWorkingSetSize`, less a typed safety reserve; document the difference between the process cap and the Metal recommendation
- [x] `oxide model plan` emits per-store floors/caps, a fit verdict and the exact refusal reason; it never estimates from `sysctl` totals
- [x] Refuse before load when floors do not fit; elastic stores grow only with measured headroom and return memory under pressure; never swap

## Step 1 - Fingerprint and quant matrix

- [x] Verify layer schedule, expert count/top-k, shared experts, PLE fields, hyper-connections
- [x] Quant plan for the 4-bit primary; 6-bit and 8-bit move to `1.0.7`/`1.0.8`, and 2-bit cold stays unscheduled until a new ladder passes
- [x] PLE classified `StreamOnly` (never resident); the estimator charges zero PLE bytes and the packer marks the table `stream-only`
- [x] PLE row-cache sizing in the manifest: rows per token, cache floor and cap (`ple_cache`, written by the packer and validated on read)
- [x] Register the `moe256x8-gdn/hc4+ple` path and its per-slot bits descriptor (`affine4` validated here)

## Step 2 - Correctness

- [x] `moe_router` top-8, deterministic `moe_plan` (no atomics), indirect grids
- [x] `moe_gu` / `moe_down` / `moe_combine` for 1-32 rows
- [x] Hyper-connection mix kernels, fused into the up projection where possible
- [x] Attention stack (GQA, QK-Norm, RoPE) for the 10 attention layers
- [x] GDN recurrence for the 30 recurrent layers (`q4_gdn_conv_norm`, `q4_gdn_delta`, `q4_gated_norm`) with fp32 state
- [x] Chunked GDN scan for prefill: `q4_gdn_conv_scan` reads one chunk against a frozen conv state, `q4_gdn_conv_advance` shifts that state once per chunk, and `q4_gdn_scan` walks the delta rule token by token in the same add order; the unit test compares all three against `q4_gdn_conv_norm` + `q4_gdn_delta` byte for byte, and a 128-token chunk matches the single-token loop bitwise (`max abs diff 0`)
- [x] PLE rows stream from the host table per token through `HostQuant`, never resident
- [x] PLE streaming through a bounded host row cache: 256 direct-mapped rows per table, collisions evict
- [x] Golden logits vs the reference arm

## Step 3 - Expert streaming and tiering correctness

- [x] `ExpertStore` + `ExpertArena`: 16 KiB pages by default, expert-sized slots for kernel row regions, `slot_of[]`, chunks <= `maxBufferLength` (`oxide_engine::expert`, host-side allocator and slab staging)
- [x] Slot-table addressing in the expert kernels: one `slot_of` table per layer, identity placements for resident shards, a mutable setter for streamed placements, bounds-guarded in `q4_moe_gateup_act` and `q4_moe_down`; the floor still passes 24/24 with mean KL 5.490e-11
- [x] Per-expert slices for stacked `switch_mlp` tensors: additive `expert_slices` in the manifest, `ExpertStore::from_index`, and a real 31.3 GB repack with 92,160 slices; experts 0-3 stage at 1,769,472 bytes each into slots 0-3
- [x] Wire staged bytes into live Qwen4 decode: `Qwen4Gpu::upload_expert` copies the nine `switch_mlp` regions (1,769,472 bytes per expert) into a chosen GPU slot, `set_expert_slots` maps routing to placements; identity and swapped experts 0/1 both reproduce the reference logits bitwise (`worst logit diff 0`)
- [x] Streamed arena round trip: a 256-slot streamed model stages all 10,240 experts (4.1 s) and reproduces the resident top token exactly (`353`, `12.338873`); BF16 scales and biases convert to F16 on upload, so expert 86 is identity (`worst logit diff 0`)
- [x] Per-slot bits descriptor: `ExpertSlice` carries the tensor quant bits through the slab manifest, `ExpertStore` records the staged bits per arena slot and exposes `bits_of`; cleared on teardown
- [x] Mixed-width slot kernels scoped out: `1.0.0` validates affine4 only, so the kernels stay 4-bit while the per-slot descriptor is carried for later tiers; a streamed 2-bit placement needs its own pack tier, kernels and floor and stays unscheduled until the quant ladder passes, with 6-bit and 8-bit arriving in `1.0.7` and `1.0.8`
- [x] Host-RAM expert cache between SSD and GPU slots: ARC admission is wired into expert upload, keeps frequent regions against a scan (unit test), and derives its budget from `max_process` minus resident RSS and a 512 MiB reserve; the 8 GiB arm yields a 1029 MiB cache, 2880/2880 second-round hits, zero evictions, and the resident top token
- [x] SSD to RAM to GPU staging: `stage_routed` prefetches every missing routed expert through the ARC host cache before the GPU upload, and the slot policy keeps residents while evicting the least recently touched; the 8-slot arm reuses all 320 routed experts on round 2 with 0 uploads and 0 new prefetches, and decode drops from 314.4 ms to 31.3 ms at the resident top token (`353`, `12.338873`)
- [x] Streamed loader mode: `Qwen4Model::load_with_slots` skips the stacked `switch_mlp` tensors and allocates only the chosen slot count per layer; a 4-slot Qwen4 loads at 6.97 GB peak against ~21 GB resident
- [x] Router-aware prefetch: `forward_streamed` reads `router_logits` after the router step, picks host top-k with a low-index tie break, stages those experts into slots `0..top_k`, and rewrites the layer table; an 8-slot arm decodes token 220 to the resident top token (`353`, `12.338873`) at 7.72 GB peak
- [x] Resident-first / streamed-last group ordering: pack entries sort by residency rank (resident, spillable, stream-only, streamed) and stacked `switch_mlp` payloads classify as streamed, so the real Qwen4 plan shows a 1.5 GiB resident prefix, PLE next, and the 16.9 GiB expert tail starting at 12.2 GiB
- [x] GPU slot cache policy: decode keeps routed experts in slots (320/320 reuse on round 2), admits expert bytes to the ARC host cache, and the prefill path reads straight into slots so one-shot experts leave the cache cold; a 4-token prompt shows 0 cache misses and 0 host bytes against 556 slot hits, and prompt and decode logits are bitwise equal (`max abs diff 0`)
- [x] Prefetch: EMA hot set + Markov co-activation + optional router-shadow predictor: `ExpertPredictor` keeps a per-layer decayed hot set and directional co-activation pairs, scores last token's guess, and warms one predicted expert per layer after decode staging; 10 varying tokens give 16.1% top-1 accuracy (58/360) against a 0.4% random baseline and 14,130 prefetched regions, with a 6,267 MiB footprint and the resident top token
- [x] 32 `pread` readers, `F_NOCACHE`, whole-page reads, double-buffered staging, `MTLEvent`: the host pool and both ordering layers ship (32 scoped readers, `F_NOCACHE`, page-aligned reads, a 3-slot dense ring that refills the next group while the current chunk runs, and a second upload queue whose staging-to-slot blits signal one `MTLSharedEvent` that the compute chunk waits on before touching a group; 2880 region reads in one batch per layer, first-round decode 314.4 to 226.3 ms, and 205 event-ordered uploads across 5 dense-streamed tokens signal value 205 and stay bitwise equal to the eager arm at 64 MiB and 1 MiB read budgets)
- [x] Expert-aware prefill chunking: a 128-token chunk runs layer by layer, reads each layer's router logits before its MoE, unions the routed experts, and splits the chunk into groups that fit the arena (420 groups at 32 slots, 72 at 64); the arm stages 12,799 expert slots over 25,695 slab regions, touches 320 experts per layer, stays bitwise equal to the single-token loop, and runs 3.8 s against 19.2 s at 32 slots
- [x] SSD admission control; deadlock-free eviction under pressure: `SlabReader` reserves page-aligned bytes against an atomic budget and refuses with `IoError::Admission` instead of waiting, prefetch packs requests into waves that fit the budget, and eviction never performs I/O; tests prove a refused read leaves the in-flight counter at zero, and a 1 MiB arm decodes the resident top token in 301.6 ms against 226.4 ms at 64 MiB

## Step 4 - Submission and bench matrix

- [x] Submit each token as two command buffers: the first 40 steps commit early, so the GPU starts while the remaining 517 are encoded
- [x] Bind a whole run of step buffers with one `ComputeEncoder::set_buffers` call, roughly 5,500 messages per token down to 557
- [x] Commit `tests/bench/1.0.0.json` with tok/s, TTFT, hit rate, RSS
