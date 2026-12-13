# 1.0.6 — Technical decisions

**Status:** in progress · decisions reviewed against commit `215017c4262f7bef7365b66cbf62135637bd7fd9`.  
[Specs](SPECS.md) · [Tasks](TASKS.md) · [Validation](VALIDATION.md)

This file records decisions that constrain implementation. A decision marked **locked** may not be changed by the implementation agent. A decision marked **to validate** is the required approach unless repository/reference evidence disproves its assumptions; any alternative requires an explicit amendment before implementation.

## D-001 — 1.0.6 has explicit Qwen4 performance release gates

**Status:** locked by user requirement  
**Decision:** PP target is 1,500 tok/s, with 1,350 tok/s as the defined “close to 1,500” release floor on the 4K primary coding-prompt benchmark. TG must reach 250 tok/s sustained under the long-context protocol in `SPECS.md`.

**Reasoning:** the current 1.0.6 plan's 1,000 floor / 2,000 target is no longer the active requirement. The previous performance addendum's 250 TG target is retained and integrated into 1.0.6 instead of being deferred to 1.3.2. The current roadmap's general statement that pre-1.3 performance is report-only must not waive these Qwen4-specific gates.

**Consequences:** the implementation index and cross-version architecture must identify this as an explicit model-specific exception. Report the 1,500 target and 1,350 floor separately; do not lower either after a benchmark miss. The 1.3.0 cross-model speed policy remains separate.

## D-002 — Benchmark only the pinned Q4 target and canonical device

**Status:** locked  
**Decision:** headline results use Qwen4-35B-A3B checkpoint revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`, affine Q4 group 64, one sequence, resident model path and Apple M3 Max 16-core GPU / 64 GB unified memory.

**Reasoning:** a different checkpoint revision, quantization, group size, device family, streamed path or multi-request batch changes the cost and/or output contract.

**Consequences:** benchmark metadata must pin the revision, quant, device, OS build, binary and metallib digest. Streamed, M5 and non-Q4 results are separate rows and cannot satisfy the primary gate.

## D-003 — Do not weaken the Q4 target quality contract

**Status:** locked  
**Decision:** keep target weight codes/scales/biases and affine Q4 group-64 semantics unchanged. Preserve `tests/floors/qwen4-35b-a3b.json` limits: top-1 1.0, mean KL ≤1e-8, p99 KL ≤1e-7 and zero far flips. No lower-bit expert fallback or reduced precision is accepted merely to reach TPS.

**Reasoning:** performance is not a valid improvement if it changes the target model's output quality.

**Consequences:** FP16 staging, accumulation order, KV codecs, alternate layouts and fusions must be evaluated against the current reference and floors. Extend coverage rather than loosening thresholds.

## D-004 — Implement the checkpoint's QSA, not full-history dense attention

**Status:** to validate against independent reference; mandatory architecture requirement  
**Decision:** implement Qwen4's sparse indexer and QSA execution semantics. Four-token indexer blocks, up to 512 selected blocks, current partial-block causality, checkpoint-specific scoring and RoPE are part of the target architecture.

**Evidence in current repository:** `Qwen4Config` has no explicit QSA indexer geometry; `AttnWeights` currently holds ordinary Q/K/V/O and norms; `qwen4_gpu/batch.rs::plan_attn` dispatches `q4_attn_decode_rows`; the Metal kernel scans positions from zero to the row's causal length. The current code path therefore behaves as dense full-history attention for these layers.

**Reasoning:** the official Qwen4-35B-A3B layout is 3 GDN layers followed by one QSA layer, repeated ten times. Full-history attention is both an architectural mismatch and a major long-context cost.

**Consequences:** add indexer config/tensors to loader, fingerprint, registry and memory plan; add independent CPU reference and Metal path. Do not claim production QSA or >128K performance until selected block IDs, masks and logits are validated.

## D-005 — The current batched-plan architecture is the base; do not build a second Qwen4 engine

**Status:** locked  
**Decision:** reuse `Qwen4Model::prefill`, `Qwen4Gpu::forward_chunk`, `qwen4_gpu/batch.rs::plan`, the shared `Builder`/pool and existing kernel families. Extend the plan for QSA, accept reduction and required context shapes rather than introducing a parallel inference engine.

**Reasoning:** the current batch plan already batches dense projections, GDN scans, router/MoE work, row-batched attention and per-row head output. A second engine would duplicate state, buffer and correctness paths.

**Consequences:** keep plan interfaces coherent; use explicit new buffer roles and plan variants. Any broad rewrite requires a separate decision and comparative evidence.

## D-006 — Reduce greedy accept on the GPU; do not transfer the full block logits

**Status:** locked direction; exact kernel contract to be implemented  
**Decision:** the greedy block-verify fast path computes target argmax for every verification row and longest matching prefix on the GPU. Transfer only compact accept/correction metadata to the host. Full per-row vocabulary logits remain available only for diagnostic/reference paths that explicitly request them.

**Evidence:** `Qwen4Gpu::forward_chunk(..., per_row=true)` currently reads `rows × vocab` float values into a host `Vec<f32>`. For vocabulary 248,320 this is approximately 0.95 MiB per row; 64 rows are approximately 60.6 MiB. `SpecDecoder::run_block` then loops over host rows and calls `argmax`.

**Reasoning:** large host readbacks and CPU row scans undermine the very weight reuse block verification is meant to provide.

**Consequences:** define deterministic tie-breaking (lowest token ID, matching `spec::argmax`), return accepted prefix count/correction/bonus metadata, and keep a CPU oracle. Validate that one cycle needs only one host-visible accept synchronization.

## D-007 — Recurrent rollback copies recurrent state, not the full KV cache

**Status:** locked direction; queue semantics to validate  
**Decision:** snapshot and restore GDN convolution state, GDN recurrent state and PLE recurrent state on device; restore logical position and PLE history/segment from the host mark. KV rows beyond the accepted logical position are left in the allocation but must be causally invisible and overwritten before they can be read again.

**Evidence:** `Qwen4Gpu::snapshot_recurrent`/`restore_recurrent` already blit conv/GDN/PLE state buffers. `Qwen4Model` marks position and PLE history/segment separately. The current code does not copy all KV rows.

**Reasoning:** copying the full KV cache per cycle would be prohibitively expensive; state restoration must be proportional to recurrent state.

**Consequences:** test accept lengths 0 through full block, stale KV visibility, PLE history, position, queue ordering and subsequent logits. Both snapshot/restore currently commit command buffers without an explicit wait; same-queue ordering must be proven, and latency measurement must account for GPU completion.

## D-008 — Keep block verification exact and greedy for the TG claim

**Status:** locked  
**Decision:** candidate tokens are compared to target row argmax; a rejection emits the target correction token. The production 250 tok/s path must be token-identical to sequential Q4 greedy. Do not use `Typical`, `TokenV3` or another output-changing policy.

**Reasoning:** the headline is faster execution of the same target model, not a quality/sampling trade-off.

**Consequences:** tests compare full token streams across long runs, mixed accept lengths and multiple corpora. Approximate proposers are allowed because target verification decides every emitted token.

## D-009 — Unify and bound the block-size contract

**Status:** to validate; mandatory safety requirement  
**Decision:** define one typed, memory-budgeted maximum block size for the production decoder and standalone benchmark path. Do not silently let the example and production decoder imply different guarantees.

**Evidence:** `SpecDecoder::run_block` checks `MAX_BLOCK_ROWS = 64`; `qwen4_verify` calls lower-level `Qwen4Model::forward_verify` directly and has been measured at depths that produce more than 64 rows. Larger direct blocks allocate `rows × vocab` output and therefore have a materially different memory profile.

**Consequences:** after GPU-side accept reduction, set the maximum based on scratch, QSA, logit/reduction buffers and actual memory budget. Reject unsupported sizes explicitly. Benchmark both the production API and low-level kernel path; only the production path can satisfy the release gate.

## D-010 — Benchmark input must represent coding/repository workloads

**Status:** locked  
**Decision:** repeated-token patterns and oracle n-gram prompts remain useful for deterministic tests and upper-bound diagnostics, but cannot be the headline PP/TG corpus.

**Reasoning:** repetitive input inflates PLE and n-gram acceptance. The current `qwen4_pp` and `qwen4_verify` examples build their prompts from a short repeated token pattern; the reported 285 tok/s at depth 126 and acceptance 1.00 is not evidence of 250 tok/s on real coding context.

**Consequences:** use deterministic real coding/repository corpora with recorded token IDs/hash. Report prose, code and repeated-token results separately. The sustained TG release run begins after a real 131,072-token prompt.

## D-011 — Context limit comes from validated checkpoint semantics, not an arbitrary constant

**Status:** locked direction; parser/scaling implementation to validate  
**Decision:** support the checkpoint's documented native context up to 1,048,576 tokens using the official context/RoPE settings and dynamic memory planning. Keep a smaller default context (currently 128K) and allocate only what is requested.

**Reasoning:** the sustained TG test starts at 131,072 prompt tokens and generates at least 75,000 additional tokens, so a 128K cap is insufficient. Raising a constant without correct RoPE and QSA semantics is not valid support.

**Consequences:** parse all required config fields, test boundary and partial QSA block positions, use checked arithmetic for offsets/sizes, account memory by requested position and refuse plans that exceed budget.

## D-012 — Keep proven GEMM and MoE choices unless a measured A/B disproves them

**Status:** locked measurement policy  
**Decision:** preserve the current 64-row × 128-column Q4 GEMM tile with 32-wide K stage as the incumbent; preserve deterministic split-K; select MoE padding/gather variants by block/chunk shape using measured evidence. Revisit an earlier rejected kernel only with a new hypothesis and same-shape A/B proof.

**Evidence:** the current plan records that three-stage K prefetch, 128-row tile variants, 256-column gather and two-stage gather alternatives regressed or failed. The current 64×128 dense tile and 16/32/64 MoE pad strategy are measured winners for their recorded shapes.

**Consequences:** do not repeat the rejected experiments as unqualified TODOs. Optimize current bottlenecks (including MoE gather, GEMM issue/occupancy, GDN scans, dispatch and QSA) and keep per-shape results.

## D-013 — Scratch and all speculative/QSA state are part of the memory contract

**Status:** locked  
**Decision:** include chunk scratch (approximately 400 MB for the documented 1,024-row prefill plan), split-K scratch, per-row verify/accept buffers, QSA indexer/selected-KV state, recurrent snapshots, draft model, codebooks and selector scratch in the memory ledger.

**Reasoning:** the current plan's scratch accounting is explicitly open; a plan that fits only by ignoring scratch is not a valid memory plan.

**Consequences:** `model plan` must expose the new charges and reject over-budget plans. Benchmark output includes peak process and Metal memory and confirms the resident path does not unexpectedly read SSD.

## D-014 — DFlash2, MTP and hybrid proposer selection is measurement-driven

**Status:** locked evaluation policy; final proposer choice pending evidence  
**Decision:** audit DFlash2 taps and selector, compare unary/lattice/top-k margin, evaluate pinned MTP and n-gram candidates, then select one candidate path or implement an explicit verification tree. Never pass competing proposals as sequential drafts unless the decoder semantics explicitly support that.

**Evidence:** 1.0.5 records DFlash2 at 1.71 accepted tokens/cycle and 38.5–39.5 tok/s, slower than 92.3–100.8 tok/s greedy. The draft forward is ~10 ms/cycle; selector/readback is ~4.5 ms/cycle. The current draft stage materializes seven vocabulary rows on the host.

**Consequences:** optimize end-to-end TG, not acceptance length in isolation. Keep actual acceptance-by-prompt-class. A 3.0 accepted-token/cycle figure is a tuning target, not a pass if the complete run remains under 250 tok/s.

## D-015 — PP and TG are separate metrics and separate benchmark workloads

**Status:** locked  
**Decision:** PP is gated on a 4K coding/repository prefill; TG is gated after a 131,072-token prompt with at least 75,000 further tokens and a five-minute measured soak. Report TTFT separately. Never average PP and TG or context lengths into one figure.

**Reasoning:** PP measures batched prompt execution; TG includes single-token or speculative decode, proposal/verification and long-context attention. They have different bottlenecks and thermal behaviour.

**Consequences:** all rate curves and raw timing series go into `tests/bench/1.0.6.json`. Run measurements on release builds with declared warm-up, cache and thermal state.

## D-016 — Historical measurements remain historical

**Status:** locked  
**Decision:** preserve prior recorded data as historical facts; new results are appended with commit and environment identity. Do not rewrite 1.0.5 or prior 1.0.6 numbers to make a new benchmark comparable.

**Evidence:** the existing 1.0.6 notes contain materially different cold/warm PP ranges, 32K context measurements, synthetic block verification rates and an older 1,000/2,000 PP goal.

**Consequences:** `VALIDATION.md` labels every baseline by source commit, workload, cache state and benchmark method. Superseded goals are explicitly marked superseded, not erased.

## D-017 — A staged tile wins on MMA density, but only while two threadgroups stay resident

**Status:** locked by measurement  
**Decision:** keep dense and grouped MoE on a 64x128 output tile, 256 threads, kstep 32, one
or two buffered stages in dynamic threadgroup memory (24704 B). Do not add 32-row or 128-row
tiles and do not raise the threadgroup to 512 threads.

**Evidence:** the MMA density of a staged tile is `M*N/(M+N)`, 42.7 for 64x128 and 25.6 for
32x128, and every narrow variant measured slower: `moe_gather_q4_m32` 2203.22 ms, a
512-thread 32-row dynamic tile 2698.05 ms, a kstep-16 double-buffered 32-row tile 2344.00 ms,
all against 1738-1786 ms for the 64x128 double-buffered kernel. The wide direction loses too:
a 512-thread 128x128 dense tile measured 2584.06 ms against 1686.86-1709.74 ms. 512 threads
with 16 KB of threadgroup memory drop to one resident threadgroup on this 40-core part, so all
warps stall on each barrier together.

**Consequences:** both GEMM families sit at 6.3 to 7.0 TFLOP/s against a measured 13.45
TFLOP/s pure-MMA pipe, and that ratio is the ceiling this tile can reach. Reaching the PP gate
needs a different structure (fewer staged bytes per flop, or work removed), not another tile
shape.

## D-018 — Kernel dispatch width is part of the kernel contract

**Status:** locked  
**Decision:** a dispatch width change is a kernel change. Verify the kernel's `tid` bounds
before editing the grid or the threadgroup size, and treat any unexplained speedup as a
correctness bug until the arbiter set agrees.

**Evidence:** sixteen dispatches in `crates/oxide-engine/src/qwen4_gpu/batch.rs` had been
widened from `[256, 1, 1]` to `[512, 1, 1]` without a matching kernel change. The scatter and
prefix path corrupted routing, which collapsed the MoE from 1786 to 196 ms and made
`qwen4_pp` decode `last_token=248319`. `qwen4_logits` (batch 16, 512, 1024, 2048),
`qwen4_verify ... check` and `qwen4_spec ... check` all still passed, because none of them
exercises the routing collapse the same way.

**Consequences:** the arbiter set for any batch-path change is `qwen4_floor`,
`qwen4_verify ... check` (catches the prefill-to-decode seam), `qwen4_spec ... check` and
`qwen4_logits batch 512` top-1. A four-arbiter agreement is required before a profile is
recorded, and every profile diff is read against the dispatch counts printed by `profile`.

## D-019 — PP and TG are measured on a pinned code corpus, not a repeated token pattern

**Status:** locked  
**Decision:** the release numbers come from `qwen4_pp ... prompt=<file>` with the corpus
pinned by sha256 in `VALIDATION.md`, never from the internal eight-token pattern.

**Evidence:** the pattern keeps routing lopsided, so most experts see a zero count and return
before staging a weight tile. The same binary read 711 tok/s cold and 5213.50 ms warm on the
pattern, and 266.7 to 345.6 tok/s cold and 5570.08 ms warm on the corpus: the pattern
flattered cold prefill by 2.6x. The old 32K context curve (675.6/591.7/425.5/216.8 tok/s) was
also measured on the pattern and is kept as a shape, not as a gate number.

**Consequences:** the cold/warm split is reported separately for PP, because a broad-routing
corpus pages in about 12 GB of expert weights on the first pass of each process. The 250 TG
gate cannot be measured until the context cap moves past 206,072 positions (D-011, T03).

## D-020 — QSA stays out of the PP number at 4K and stays mandatory for TG

**Status:** locked  
**Decision:** do not credit QSA for prefill performance at 4096 tokens, and do not close the
TG gate without a real QSA path.

**Evidence:** at 4096 rows and 4096 context the average query attends roughly 2048 positions,
which is exactly the configured `indexer_budget`, so top-block selection removes no work from
a 4K prefill. The measured prefill attention term is 944.43 ms of a 5570.08 ms pass, and
`q4_attn_decode_rows` is already the four-row kernel. At 128K the dense history instead costs
about 16 ms per token, which no decode path can absorb at 250 tok/s.

**Consequences:** PP improvements must come from the weight-bound GEMM and elementwise paths,
while TG depends on the indexer plus dynamic context. Both remain open in `TASKS.md`.
