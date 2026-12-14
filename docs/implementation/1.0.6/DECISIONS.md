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

## D-021 — The staged-tile family tops out near 7 TFLOP/s, so PP 1,500 is out of reach on M3 Max

Four more variants were built and measured at 4096 rows this pass, each aimed at the same ~50% MMA utilisation: the dense 8-wide K stage (`gemm_q4_m64n128_k8d`, 6176 B of threadgroup memory so four threadgroups fit per core) at 1837.39 ms, a 256-wide gathered MoE tile (`moe_gather_q4_n256_k16d`, 64 accumulator fragments per thread) at 16250.67 ms, the assignment row map hoisted from a per-value device load into 256 B of threadgroup memory at 1766.73 ms against 1766-1786, and the dense staging stores split over two threads per row at 7.70 TFLOP/s against 7.72. None separates.

The occupancy theory is now refuted by measurement: cutting the dense tile's threadgroup memory from 24704 to 6176 bytes, which should let four threadgroups reside where one did, made it 6% slower because the stage boundary count quadruples. Register pressure refutes the wide-tile theory: doubling accumulator fragments costs 9x. The staged 4-bit dequant plus `simdgroup_matrix` pattern therefore settles at 6.4 to 7.0 TFLOP/s for both families regardless of tile, buffering, padding or staging shape.

Against the measured 13.45 TFLOP/s pure-MMA pipe (`simd_peak`, 640 threadgroups) and 6.15 GFLOP/token of useful work, PP 1,500 needs 9.2 TFLOP/s of useful throughput over a 2.73 s pass. That is 69% of the pipe before any staging, attention or elementwise cost, and the padded MoE pushes the issued figure to 85%. The best single shape ever measured in this engine is 8.94 TFLOP/s on an irregular 8192x256 projection, and no kernel that touches a full model pass exceeds 7.0. PP stays a recorded miss; a gate above roughly 800 tok/s warm is not reachable on this device without changing the model, the precision, or the hardware.

TG is different and still plausible: one-token decode reads about 1.75 GB of weights, which caps plain decode near 228 tok/s at the 400 GB/s peak, so 250 tok/s needs multi-row weight reuse. `qwen4_verify` already measures 285.0 tok/s at depth 126 with acceptance 1.00 on the oracle prompt, so the mechanism works; what it needs is a real draft with high acceptance plus QSA and the 128K context lift (T02 and T03), not a faster decode kernel.

## D-022 — Half-precision dense weights reopen the PP path; experts stay 4-bit

D-021's ceiling was measured on one kernel family only. `gemm_f16_m64n128_k32d` keeps the tile, the K stage, the threadgroup budget and the grid identical and only changes what is staged, and at the shapes the prefill plan uses it reads 9.53 to 9.95 TFLOP/s against 7.03 to 7.93 for the packed kernel, 71 to 74% of the measured 13.34 TFLOP/s pipe. The dequant is therefore 25 to 35% of the dense GEMM time, not noise.

Scope is deliberately narrow. The routed experts are 12 GB at 4-bit and would be 48 GB in half precision, so they stay packed and the MoE gather keeps its 4-bit stage. The resident dense weights are about 0.9 GB at 4-bit and 3.6 GB at half, and lm_head alone is 508 M parameters, which is where most of that difference sits. Repacking them costs roughly 2.7 GB of resident memory against a 27.2 GiB ledger budget, which is affordable on 64 GB and not affordable on the 32 GB floor machine, so the cache has to be a typed configuration choice with a ledger check, never an unconditional conversion.

What this buys is 30% off the dense GEMM: 1738 ms to about 1254 ms in the warm 4096-row pass, 786 to about 860 tok/s. It does not by itself reach 1350. The remaining order is attention (944 ms at 1.5 TFLOP/s), the elementwise cluster (about 830 ms across a dozen kernels), and then the MoE gather, which needs a wider N tile without the register blowup that killed the 256-wide attempt.

## D-023 — Half weights only pay once the row tile stops re-reading them

The isolated probe promised 30% and the model delivered 1.4% (dense 1738 to 1713.89 ms), and the gap is fully explained by weight traffic. A 64-row output tile streams a projection's weights once per 64-row group, so a 4096-row pass re-reads them 64 times: 58 GB at 4-bit, 186 GB at half. The extra 128 GB costs about 350 ms against a 400 GB/s peak, which is the size of the dequant saving it was supposed to buy. The benchmark hid this because it replays one matrix inside a single command buffer and stays in L2.

Two consequences follow. First, the half copy is not a win on its own; it is a win combined with a taller row tile, which halves the re-reads at 128 rows and quarters them at 256. Second, the same model says the routed MoE is running at 5.6 TFLOP/s on 12.4 TFLOP of padded work because a 1024-row chunk routes only 32 rows per expert against a 64-row tile, so half its MMA is on padding.

The chosen shape is 128 rows by 64 columns with 256 threads, eight simdgroups as 4x2 of 32x32. Density stays 42.7, the thread count stays at the winner from D-017, and it applies to both the half dense tile and the 4-bit gather. The half cache stays wired through `GpuAffine::w16`, `repack_half`, `gemm_half` and `repack_dense`, but dormant behind `HALF_DENSE_WEIGHTS = false` until that tile is measured, because 2.7 GB of resident memory for 1.4% is not a trade worth shipping.

## D-024 - Grid order does not move the dense tile, so the weight re-read is not an L2 miss

The dense tile re-reads every weight tile once per 64-row block of the batch, which at 4096 rows is 64 reads. Swapping the grid so the row index runs fastest, which should let 64 consecutive threadgroups share one hot weight tile in L2, measured 1896.62 ms dense against 1797.83 in the same session, and the MoE line moved 2289.26 to 2531.79 without being touched at all, so the whole pass drifted and the swap separated nothing.

That closes the traffic story: the dense and MoE kernels are not waiting on DRAM or on L2 for weights, they are issue bound in the staging path, where each staged value costs a nibble extract, a half convert, a multiply and an add plus one 2-byte threadgroup store. The half-weight cache established the same thing from the other side: it removes the dequant work entirely and gains only 1.8% in model while the isolated probe gains 29%, because in model the tile is not stalling on those loads at all.

What is left for PP is therefore a staging path that writes 8-bit or 16-bit groups with vector stores instead of one scalar store per value, which needs the dequantized tile produced in MMA fragment order rather than k-major order. That is a new kernel family, not a tuning pass.

## D-024 — Staging in fragment order is worth its alignment cost, grid order is not

The 4-bit tile spends most of its non-MMA issue slots building the dequantized stage. Writing
it one value at a time costs thirty-two scalar stores per thread; writing it as four rows by
eight k gives eight `half4` stores for the same values. The only price is the tile stride,
which has to leave 129 halves behind and become 136 so every row starts 16-byte aligned, and
that raises the dynamic threadgroup request from 24704 to 25600 bytes.

Measured with interleaved pairs at 4096 rows: the gathered expert tile drops 7.3% (2257.14 to
2091.52 ms) with the same sign twice, the dense tile drops 1% (1752.55 to 1735.09, inside the
drift, so it is not separated), and the whole pass drops 3.7%. Both are kept because neither
costs anything and the MoE win is consistent.

Grid order was tried and rejected in the same block. Reordering the dense dispatch so
sixty-four consecutive threadgroups share one weight tile, which should keep that tile in L2
across a whole m sweep, read 1896.62 ms against 1797.83 for the existing n-major order, while
the untouched MoE line drifted 10% in the same pair. The tile is therefore not limited by
weight traffic reaching DRAM; it is limited by the instructions that build the stage, which is
why the fragment-order rewrite pays and the ordering trick does not.

## D-025 — Amortizing the weight dequant over two row blocks needs registers, not a bigger tile

`gemm_q4_m128n128_k32s` staged one 128x128 weight tile and ran two 64-row activation blocks against it, which halves the dequant work per output row, with `simdgroup_float8x8 acc[2][4][4]` (64 floats per lane) and 16896 B of dynamic threadgroup memory. It measured **20207.20 and 20002.44 ms** against 1753.12 and 1655.81 for the 64-row tile in the same interleaved runs, with the untouched MoE moving only 2%. Logits at batch 512 stayed exact (`at 220 20.548754`), so the arithmetic was right and the loss is register pressure: a fragment array indexed by the block loop is not promoted to registers, so the accumulators live in local memory and every MMA round-trips it. The kernel and its dispatch are deleted; the digest is back to `726ae70efccde1f5`.

That closes the last cheap way to amortize the dequant. What remains is either a 64-float-per-lane tile written with fully duplicated accumulator arrays (no dynamic index anywhere), or moving the weights to half precision and letting a wide-M fp16 tile run without any dequant at all, which costs 2.7 GB of resident memory and a ledger check because the 32 GB floor machine cannot hold it.

## D-026 — Tensor-pipe fp32 attention and a shared-stage dense tile (2026-12-13)

The Metal Performance Primitives `matmul2d` pipe accepts `float` operands on Apple9. A standalone
probe reads 11.88 TFLOP/s in float against 12.70 in half, and a 32x32x32 float tile agrees with a
float CPU dot to 2.4e-7 relative. That makes the tensor pipe usable without changing the served
attention precision: `q4_attn_flash_rows` keeps float Q/K/V and P, tiles 32 query rows over 128
keys with 128 threads, and stores scores and probabilities in one 16 KiB threadgroup tile.

The dense tile copies splash's Apple9 geometry (`GGUF_PREFILL_ROWS` 128, 64 columns, 64-wide K
step): four simdgroups own 32 rows each and share one dequantized weight stage, while the
activation operand is read straight from device memory as float. The face is 128x64x64 with one
`execution_simdgroups<1>` operation per simdgroup. At 4096 rows this cuts the dense term from
1678.85 to 1475.17 ms; at 8192 from 3822.48 to 3500.55 ms.

Rejected alternatives and why:

- **128x128 with 512 threads** (4x4 simdgroups): 1973.92 ms against 1679, because 512-thread
  threadgroups and the 32 KiB stage lose more residency than the halved weight reads win.
- **128x128 with 256 threads**: the 64-float accumulator per thread spills to local memory,
  20808 ms.
- **Shared-stage MoE gather** (128x64x64): 2043.56 ms against 1324.34, because gathered rows have
  to be staged into threadgroup memory and the 64-column N doubles the activation re-reads for a
  projection that is only 512 or 2048 columns wide. The dense version wins because its activation
  operand is contiguous and read directly, not gathered.

The fp32 tensor-pipe sum order differs from the old per-lane dot, so batched prefill logits move
by up to 0.24 at fixed vocabulary indices while top-1 and the 200-token greedy stream stay
unchanged. The one-token floor path does not use these kernels.

## D-027 — QSA prefill waits for an 8-row sparse tile (2026-12-13)

The QSA indexer and selection are wired and exact at the all-selected boundary, but the
32-row sparse attention tile is not profitable. A tile runs a key tile when any of its 32
rows selected it; with 512 selected blocks the union covers 100% of 1024 blocks at 4K, 100%
of 2048 at 8K and 87% of 8192 at 32K. The masked tile is 1.9x the dense flash tile at 4K and
1.7x at 8K, and the three indexer passes add 110-293 ms. Enabling the path today would lose
146 ms at 4K, about 1 s at 8K and 6 s at 32K.

Splash's `SPLASH_ATTENTION_TILE_ROWS` is 8 for the same reason: the union of 8 rows' 512
selections is about 40% at 32K and 12% at 128K. The next QSA step is an 8-row selected-KV
tile (or an equivalent per-row gather) and only then flipping `QSA_PREFILL_ENABLED`. Until
that exists the prefill path stays on the dense flash tile, which is also the exact
(quality-preserving) choice for short contexts; the reference engine's own selector falls
back to dense below 512 blocks.

## D-028 — QSA on for prefill, 512K dev ceiling, verify flash tile (2026-12-13)

QSA is enabled for prefill with the 16-row selected-KV tile. The 32-row tile's union of 32
rows' selections is 100% of the blocks at 4K and 8K and 87% at 32K, so it was a net loss; the
16-row union is small enough at 32K and beyond. Measured warm passes: 32K 29,385 ms
(1115 tok/s) against 53,615 ms dense (611), and 128K 111,277 ms (1178 tok/s) against splash's
1043.4. 4K and 8K stay on the same path and lose 3-7% to dense, accepted for selection parity
with the reference engine and because the 32K/128K gain is decisive.

The development cap is 524,288 positions, not the checkpoint's 1,048,576. On this 64 GiB
machine, 1M fp32 KV is about 40 GiB beside 19.4 GiB of resident weights, past the process
headroom; 512K KV is about 20 GiB and ran a 524,288-token prompt at 690.9 tok/s cold. The
constant is documented; a larger machine or half/paged KV raises it.

Verify blocks of 16 or more rows now use the flash tile instead of the eight-row decode
kernel, which is the 30-row long-context path. The first 128K diagnostic reads 147.4 tok/s
with acceptance 21.7/30 and an exact greedy match; 98.3 ms of each cycle is verify and
46.9 ms is rollback, so rollback and the verify kernels are the next TG targets, ahead of
the 250 tok/s gate.
