# 1.0.6 — Implementation tasks

**Status:** in progress · task states reflect the reviewed repository at `215017c4262f7bef7365b66cbf62135637bd7fd9`.  
[Specs](SPECS.md) · [Decisions](DECISIONS.md) · [Validation](VALIDATION.md) · [Index](../README.md)

Legend: `[ ]` todo · `[~]` in progress · `[x]` done in the reviewed source/doc state · `[!]` blocked. A checked task is not proof of release completion; see `VALIDATION.md`.

## Phase 0 — Baseline and benchmark harness

- [x] **T00.1 — Existing measurement entry points.** `qwen4_pp`, `qwen4_verify`, `qwen4_dflash2`, profile and floor examples exist. They provide useful smoke/profiling paths but the PP/verify examples use deterministic repeated-token input, not a representative coding corpus.
- [ ] **T00.2 — Real coding/repository corpus.** Add deterministic, redistributable or locally provisioned token-ID corpora for code, repository context and prose. Store corpus metadata/hash and exact tokenizer/checkpoint identity; do not commit private user repositories or model data.
- [ ] **T00.3 — Reproducible benchmark driver.** Add a release-mode driver for PP and TG with independent repetitions, ABBA interleaving, warm-up, cache declaration, thermal/memory-pressure sampling and raw JSON output. Keep load/tokenizer time outside PP and report TTFT separately.
- [ ] **T00.4 — GPU-completion-aware phase timing.** Separate host enqueue/encode, device execution, wait, snapshot, verify, accept, restore/replay and proposal. Current snapshot/restore methods enqueue and commit without waiting; ensure phase figures do not label host enqueue time as completed GPU work or double-charge snapshot time to verification.
- [ ] **T00.5 — 1.0.6 baseline artifact.** Re-run incumbent and current candidate arms under the same machine/workload protocol. Populate a provisional `tests/bench/1.0.6.json`; retain the 1.0.5 file as historical evidence.

## Phase 1 — Close existing batched-path accounting and correctness

- [x] **T01.1 — Batched Q4 dense projections.** `gemm_q4_simd` family and split-K path are integrated into `qwen4_gpu/batch.rs`.
- [x] **T01.2 — Deterministic split-K reduction.** `kspan`/`kstride` slices are reduced in ascending order through `gemm_q4_reduce`.
- [x] **T01.3 — Row-batched GDN and hyper operations.** Batch kernels cover GDN scan/convolution advance and hyper/norm paths.
- [x] **T01.4 — Grouped MoE prefill.** GPU router/top-k, count/prefix/scatter, expert-major grouped projections and fixed-order reduction are integrated.
- [x] **T01.5 — Small-M verification kernels.** `gemm_q4_row8`, `moe_gather_q4_16` and row padding logic exist for smaller block shapes.
- [ ] **T01.6 — Scratch ledger.** Charge the approximately 400 MB 1,024-row batch scratch plus split-K scratch, verify logits, QSA/indexer buffers and any new allocations. Expose actual per-plan bytes in `model plan` and refuse over-budget plans.
- [ ] **T01.7 — Batched prefill reference floor.** Add a batched CPU/reference oracle or a sequentially equivalent comparison for all relevant row/causal boundaries. Current `qwen4-35b-a3b.json` is based on one-token forward and does not by itself validate batched QSA/prefill semantics.
- [ ] **T01.8 — Activation precision decision.** Measure the existing half activation staging in grouped MoE against the FP32 path on the full Q4 floor. Retain the current variant only if all limits pass; otherwise correct it. Do not relax the floor.

## Phase 2 — QSA architecture support (correctness blocker for long context)

- [x] **T02.1 — Indexer config model.** Extend normalized config and `Qwen4Config` to parse/checkpoint-pin QSA indexer query-head count, KV-head count, indexer head dimension, four-token compression ratio, selection budget and all required RoPE/scoring parameters. Done: `qsa_*` fields, `qsa_top_blocks()`, `has_qsa()`, `qsa_geometry_reads_the_fixture` against the 35B-A3B fixture (4/1/128/2048/4 -> 512 blocks). Fingerprint/path selection is still T02.3.
- [~] **T02.2 — Indexer tensor loader.** Load every QSA indexer tensor by explicit name and checked shape. Missing, unknown or unsupported geometry must fail clearly; no silent dense-attention fallback. `IndexerWeights` loads `index_qk_proj`, `q_layernorm` and `k_layernorm` for every full-attention layer; explicit shape checks and the missing-indexer refusal are still open.
- [ ] **T02.3 — Fingerprint and registry.** Include indexer structure/flags/tensor census in model fingerprint and path selection so a checkpoint without QSA cannot accidentally select the production Qwen4 path.
- [~] **T02.4 — CPU QSA reference.** Implement the published four-token compressed-indexer scoring and deterministic top-512 block selection, including ties, partial/current block causal semantics and selected-row attention. Validate against an independent Transformers/vLLM Qwen4 reference. Arithmetic landed in `qwen4_qsa` (norm, partial RoPE, float32 pool, relu score sum, deterministic select) with 7 unit tests; the independent engine comparison and the selected-row attention oracle are still open.
- [ ] **T02.5 — Metal indexer scoring.** Implement batched/GPU scoring of compressed keys using the checkpoint's exact semantics and precision.
- [~] **T02.6 — Deterministic top-k block selection.** Implement GPU top-512 selection with explicit deterministic tie-break. Validate exact selected block IDs against the CPU reference. `qsa_select_rows` uses four radix passes plus an ascending block-id prefix scan; synthetic top-8 selection matches the CPU on 32/32 rows. Tie-heavy and checkpoint cases are still open.
- [~] **T02.7 — Selected K/V gather and QSA attention.** QSA prefill is NaN at 4096 rows (partial selection); the 32K/128K PP rows in 1.18-1.20 are withdrawn until the bitmap/row_sum bug is fixed and the logit check passes. The 512-row all-selected case is finite and exact. Gather all source token rows belonging to selected four-token blocks; preserve causal current-block handling; execute selected-row attention with stable accumulation semantics. `qsa_attn_sparse_rows` plus `qsa_group_masks` are written, validated (all-selected bit-identical to dense, two-block mask 1.4e-6) and wired into `plan_attn` behind `QSA_PREFILL_ENABLED`, including the current-block tail bit. The 32-row tile is not profitable: the selection union is 100%/100%/87% of blocks at 4K/8K/32K (D-027). A 16-row tile and its 16-row group mask are written, exact in the harness (5e-6), and wired with `QSA_PREFILL_ENABLED = true`. Warm pass: 32K 29,385 ms = 1115 tok/s against 611 dense; 128K 111,277 ms = 1178 tok/s against splash's 1043.4, the first row Oxide wins. 4K/8K lose 3-7% to dense because the union is still large there.
- [ ] **T02.8 — QSA cache/state.** Make indexer compressed keys, selected block IDs and incremental updates persistent/reusable. Avoid a per-token full-history rebuild or full GPU↔CPU index readback.
- [ ] **T02.9 — QSA tests/floors.** Compare logits, indexer scores/selected IDs, mask behaviour and greedy tokens with the independent reference at 4K, 32K, 128K and >128K. Add a dedicated QSA floor and long-context regression test.

## Phase 3 — Context and memory planning beyond 128K

- [ ] **T03.1 — Official context/RoPE parsing.** Audit checkpoint `max_position_embeddings`, rope scaling/original context and model-card 1M support. Encode only documented Qwen4 scaling semantics; reject inconsistent combinations.
- [~] **T03.2 — Dynamic KV allocation.** Remove the unconditional 128K cap where it conflicts with the checkpoint-supported range. Allocate KV for requested context, not 1M by default; ensure all offsets/lengths and Metal parameters use checked-width types. Done: `MAX_CONTEXT` 1,048,576, `DEFAULT_CONTEXT` 128K for plain loads, requested windows up to 1M, `qwen4_pp ctx=`. A 262,144-token prompt runs (231.40 s cold, 1132.8 tok/s). A 1M prompt at fp32 KV needs about 40 GB of KV alone and is deferred to half/paged KV.
- [ ] **T03.3 — Dynamic QSA/indexer allocation.** Charge compressed indexer history, selected rows, current block scratch and cache updates based on requested position.
- [ ] **T03.4 — Memory estimator/ledger.** Include KV, QSA, recurrent snapshots, target chunk scratch, proposer state and selector buffers. Compare `model plan` estimates with measured peak process/Metal memory.
- [ ] **T03.5 — Context correctness.** Validate positions around 128K, partial four-token blocks, block boundaries, 206,072+ positions and the configured maximum; no position wrap, stale KV visibility or incorrect RoPE.

## Phase 4 — Exact block verification and rollback

- [x] **T04.1 — Batched target verify API.** `Qwen4Model::forward_verify` and `Qwen4Gpu::forward_verify` return per-row logits through a batched plan.
- [x] **T04.2 — Device recurrent snapshots.** Existing snapshot/restore copies conv, GDN and PLE state on device; the mark also stores position and PLE history/segment.
- [x] **T04.3 — BlockModel integration.** Qwen4 implements `BlockModel::forward_block`, `mark` and `rewind`.
- [ ] **T04.4 — Queue ordering audit.** Prove that snapshot completion precedes verify and restore completion precedes replay for the exact command queue(s). Add explicit event/wait or dependency handling if needed. Test repeated snapshot/restore/verify cycles.
- [~] **T04.5 — Rollback semantics.** Verify GDN conv/recurrent state, PLE state/history/segment and logical position for accept lengths 0, 1, middle, block-1 and full block. Verify future attention never reads stale KV rows beyond restored position.
- [ ] **T04.6 — GPU argmax per row.** Add an argmax kernel with deterministic tie-to-lowest-index semantics matching `spec::argmax`.
- [ ] **T04.7 — GPU longest-prefix accept.** Compare each candidate token to its target row argmax and produce compact accepted-count, correction token and bonus state; one host-visible synchronization per cycle.
- [ ] **T04.8 — Bounded output transfer.** Keep full per-row logits on device for acceptance. Copy compact decisions to host; do not read `rows × vocab` floats for the greedy fast path.
- [ ] **T04.9 — Block size contract.** Reconcile `SpecDecoder::run_block`'s current 64-row cap with the standalone example's larger direct `forward_verify` blocks. Define a typed, memory-budgeted maximum; reject unsafe sizes instead of silently resizing or overflowing scratch.
- [ ] **T04.10 — Exact cycle test.** Compare 200+ cycles against sequential Q4 greedy on code, prose and repository prompts with forced zero/short/long/full accepts. Require identical token streams and zero top-1 flips.
- [ ] **T04.11 — Rollback latency.** Measure completed device restore plus required replay, not host enqueue only. Target <0.5 ms/cycle; publish p50/p95/p99 and include queue synchronization cost.

## Phase 5 — Proposer quality and selector cost

- [ ] **T05.1 — DFlash2 tap audit.** Verify taps `[19,23,27,31,35]`, shift 0/1 and capture point relative to the first `plan_hyper` against the pinned DFlash2 reference recipe.
- [ ] **T05.2 — Acceptance alternatives.** Compare unary, existing lattice and top-k margin selectors on real code/prose/repository corpora. Report accepted tokens/cycle and end-to-end TG, not only acceptance length.
- [ ] **T05.3 — GPU top-k selector.** Remove the seven-row, 248,320-vocabulary full-logit readback from `Dflash2Draft::stage`; move top-k extraction and feasible lattice scoring to Metal. Keep a CPU reference test.
- [ ] **T05.4 — Draft buffer reuse.** Reuse codebook, projection, top-k and selector buffers across cycles. Avoid per-cycle `Vec` allocations/copies on hot path.
- [~] **T05.5 — MTP evaluation.** Inspect the official Qwen4 MTP checkpoint, pin the revision and benchmark it against DFlash2 and n-gram. Do not adopt from model-card claims alone.
- [ ] **T05.6 — Correct hybrid proposer.** Select one proposer by prompt class or represent alternatives as an explicit verification tree. Do not treat alternative drafts as a continuation chain in the current `SpecDecoder` API.
- [ ] **T05.7 — Adaptive draft depth.** Select depth from measured AL/row cost by prompt class and context; account for full target MoE traffic per extra row. Keep depth within the verified plan/memory limit.
- [ ] **T05.8 — Production acceptance floor.** On at least three non-repetitive prompts × three runs, measure DFlash2/MTP/ngram/hybrid AL. The 3.0 AL goal is a tuning target, not a substitute for end-to-end TG; if below 3.0, record it and keep TG gate open unless another method passes TG.

## Phase 6 — PP performance to 1,500 tok/s

- [x] **T06.1 — Reproduce current PP profile.** Use the new 4K coding corpus and collect wall time, kernel-family time, effective bandwidth, dispatch counts and per-layer cost. Done: `prompt=<file>` added to `qwen4_pp`, corpus recipe and sha256 in `VALIDATION.md`, warm pass 5570.08 ms at 4096 rows, per-kernel table recorded.
- [~] **T06.2 — Dense GEMM optimization.** Tune the existing 64×128 Q4 tile, K-step, double buffering, split-K slice count, occupancy and weight staging only with same-shape A/B tests. Preserve deterministic reduction and Q4 floor. Two variants tried and rejected: kstep 16 static 1750.83 ms and a 128×128 512-thread tile 2584.06 ms, both against 1686.86-1709.74 ms for `gemm_q4_m64n128_k32d`; 256 threads over a 64×128 tile with 24704 B of dynamic threadgroup memory is the occupancy ceiling here. A splash-style 128×64×64 tile with four simdgroups sharing one dequantized stage and float device activations kept: dense 1678.85 -> 1475.17 ms at 4096 rows and 3822.48 -> 3500.55 ms at 8192, digest `0280c7c95b8e9486`. 128×128 variants at 512 and 256 threads both rejected (1973.92 ms and a local-memory spill at 20808 ms).
- [~] **T06.3 — Grouped MoE optimization.** Profile expert assignment distribution, pad waste, group sizes, union reuse, gather bandwidth and reduction. Compare current 16/32/64 padding and existing 16/32/128 gather variants. No assumptions from nominal FLOPs alone. Kept `moe_gather_q4_n128_k32d` (1941.89 -> 1738-1786 ms) and the vectorized `moe_reduce` (194.97 -> 77-82 ms); three 32-row tiles, `moe_pad` 128 and `PREFILL_BATCH` 2048 all measured slower or unchanged, numbers in `VALIDATION.md`. `PREFILL_BATCH` 4096 kept: MoE 2018.68 -> 1326.70 ms at 4096 rows (2048 read 1538.44), pass 5182.39 -> 4586.45. A shared-stage 128×64×64 gather rejected at 2043.56 against 1324.34 because gathered rows need staging and N=64 doubles activation re-reads.
- [~] **T06.4 — GDN and hyper fusion.** Evaluate fusion of norm/down/up-mix/post and GDN operations where profile shows launch/binding cost. Preserve scan order and recurrent semantics. `q4_gdn_scan_reg` keeps the 128×128 state in registers across the chunk, 407.16 -> 241.35 ms, bit-equal order; hyper fusion still open.
- [ ] **T06.5 — QSA PP integration.** Measure QSA/indexer and selected-KV overhead separately at short and long context. Use the actual QSA path for all release results.
- [ ] **T06.6 — Scratch reuse and ledger.** Eliminate unnecessary allocation/zeroing and command submission without violating buffer lifetime and memory accounting.
- [~] **T06.7 — Primary PP gate.** Reach ≥1,350 tok/s in each 4K coding-prompt candidate run; target median ≥1,500. Store raw results and context curve. Still open: warm 4096-row pass 3557.31 ms = 1151 tok/s and 8192 rows 7454.58 ms = 1099 tok/s after the tensor-pipe attention, shared-stage dense tile and router work (2026-12-13, digest `9ebecc91a3a32b5d`). Cold first-pass rates remain far below the gate; the resident weights are not warm on a fresh process.

## Phase 7 — TG performance to 250 tok/s sustained

- [ ] **T07.1 — Per-token traffic audit.** Recompute active Q4 bytes and effective model-plan bandwidth from exact checkpoint tensor headers and routed experts actually used. Attribute dense, MoE, PLE, QSA, selector and output-head traffic.
- [ ] **T07.2 — Multi-row weight reuse.** Ensure target Q4 GEMM and grouped MoE paths load each active weight tile once for multiple candidate rows when selected by the block. Measure union size and resident/streamed path separately.
- [ ] **T07.3 — Kernel fusion.** Revisit the unfinished hyper-chain fusion and other dispatch-heavy small operations. Only keep fusions that improve end-to-end TG and pass floors.
- [~] **T07.4 — Speculative cycle optimization.** At 128K, depth 30 reads 147.4 tok/s (verify 98.3 ms, replay 46.9 ms); depth 8 reads 95.9 tok/s after the QSA verify gate dropped to 8 rows (verify 68.1 ms, replay 20.5 ms). The depth-30 verify phase alone is 221 tok/s. `plans_rebuilt=2` rules out plan rebuilds: the replay is the full MoE expert sweep for the accepted rows (~20 GB at 22 rows), so commit-on-accept needs per-row GDN/conv/PLE snapshots written by the scans, not a plan cache. Remove avoidable host synchronization, full logits transfers, redundant replays and per-cycle allocations. Ensure correction/bonus handling is exact.
- [ ] **T07.5 — Long-context TG soak.** Run the full 131,072-token prompt + 75,000-token generation at >206K final position, with p10 window/thermal/memory telemetry.
- [!] **T07.6 — Primary TG gate.** Meet §3.2 in `SPECS.md` across three independent runs. Synthetic n-gram/oracle runs remain diagnostics only. Cannot be executed: `MAX_CONTEXT = 131_072` in `crates/oxide-engine/src/qwen4.rs:1975` while the protocol needs 206,072 positions, so the run is gated behind T03.1-T03.5.

## Phase 8 — Release integration

- [ ] **T08.1 — Q4 and QSA floors.** Preserve existing target floor and add batched prefill/QSA/long-context/block-verify floor artifacts.
- [ ] **T08.2 — Kernel manifest/digests.** Update kernel signatures and `kernels.lock`; run the digest check.
- [x] **T08.3 — Bench artifact.** Commit `tests/bench/1.0.6.json` with environment, binary/metallib, model/corpus hashes, all raw runs and full rate series. Written with raw runs, corpus sha256, digest `4247b5b4dad4bc61` and the honest gate verdict.
- [ ] **T08.4 — CI and soak.** Run formatting, clippy, workspace tests, `cargo xtask ci`, memory/lease checks and the relevant soak.
- [x] **T08.5 — Documentation.** Update this plan, `CHANGELOG.md`, the implementation index and model/run documentation with measured—not theoretical—numbers.
- [ ] **T08.6 — Release gate review.** Sol/reviewer checks actual diff and artifacts; user approves any deviation; tag only after every mandatory gate passes.

## Dependency order

```text
T00 benchmark baseline
  ├─ T01 scratch accounting + batch floor
  ├─ T02 QSA config/reference/Metal selection
  │    └─ T03 context, RoPE, memory planning >128K
  ├─ T04 block verify, device accept and rollback
  └─ T05 proposer/selector quality
       ├─ T06 PP kernel/profile work (T01 + T02 required for final benchmark)
       └─ T07 sustained TG (T02 + T03 + T04 + T05 required)
            └─ T08 release evidence and gate review
```

T01, T02 and T04 can have independent investigation or reference tests in parallel. Do not parallelize modifications that share `Qwen4Config`, `Qwen4Layer`, `Qwen4Gpu` buffer layout or kernel manifests without first freezing their interfaces. The final PP/TG measurements require the same QSA-correct release candidate.

## Gap budget after the 2026-12-13 tensor-pipe block

Warm 8192-row pass with QSA is 8301.95 ms (986.8 tok/s); the dense path was 7454.58 ms. The
rows still missing to splash's 5109 ms are approximately dense -700 ms (half activation
operand or a 128-row tile that does not spill), MoE -700 ms, GDN -250 ms, elementwise -300 ms
and the QSA indexer -250 ms. The 4K gate needs 2730 ms; QSA costs about 3% there, so the 4K
path may want the dense fallback once the plan can see the runtime position. The 128K row now
beats splash (1178 against 1043.4).

The 128K PP row and the 128K TG row cannot be reached with dense attention: at 113K tokens
the flash tile alone is about 0.5 PFLOP of QK/PV, and the decode KV stream is 2.56 GB per
token. QSA (T02.4-T02.9) selects 512 four-token blocks per row, which cuts both by roughly
16x and is also the only way to make 1M context meaningful (T03). That remains the critical
path; `MAX_CONTEXT` stays 131,072 until the selected-KV path and its floor exist.

## Current verified baseline and open release blockers

- Batched prefill and grouped MoE are implemented; resident chunks currently use `PREFILL_BATCH = 1024`.
- The Qwen4 batch path has deterministic split-K and small-M paths; scratch accounting is still open.
- `forward_verify` returns `rows × vocab` logits to the host. `SpecDecoder::run_block` currently allows at most 64 rows; the standalone example uses lower-level model methods for larger blocks.
- Recurrent device snapshots/restores exist for conv/GDN/PLE, with host position and PLE metadata. Completion-aware timing and full rollback regression coverage remain open.
- Current attention path is dense full-history attention; QSA indexer parameters and weights are not represented in `Qwen4Config`/`AttnWeights`.
- The 128K context cap must be reconciled with the >206K TG acceptance run using official context/RoPE semantics.
- Current repeated-pattern measurements: PP 216.8 tok/s at 32K after latest attention row reuse; block verify 285 tok/s at depth 126 on an oracle-like repeating prompt with acceptance 1.00. These do not pass the required coding-corpus/realistic acceptance gates.
- Current release-quality floor remains strict; no floor has been loosened.

## Status update (2026-12-13, digest `1d3502dc7b58c340`)

Acceptance work moved from blocked to measured. `Dflash2Proposer` now reads the target's
declared tap tensor (mean of the layer's output streams, next-layer norm), `run_block` feeds
verified rows back as draft context, and block verify is exact under greedy
(`greedy_match=true` on every row). Real acceptance: **4.91 tokens/cycle at 131,136 prompt
tokens, 2.82 at 32,832, 7.00 on a periodic pattern**.

- T05.1/T05.2/T05.8: the harness exists (`qwen4_draft_probe` for proposal-only agreement,
  `qwen4_spec ... draft=<dir>` for end-to-end). 128K acceptance is 0.65 of the drafted rows, in
  line with the checkpoint card; no selector tuning has been tried yet.
- T07.6 stays `[!]`: TG at 128K is 11.3 tok/s. The step now accepts 4.9 tokens but costs 437 ms,
  which is 4.9 plain decodes. Measured decomposition: 8-row GEMM is not the limiter (M=64 tile
  A/B neutral), attention is not the limiter at 32K (block 7 vs 31 costs +12%), so the fixed cost
  is the MoE gather's 16-row per-expert padding (a verify step touches 8x the experts of a
  decode) and the context term is the QSA index scan plus the 16-row union tile.
- New ordered work under Phase 7: (1) grouped MoE gather with no per-expert row pad, (2) the
  partial-accept tail (proposal + tap append + rewind/kept-prefill is half a cycle), (3)
  dispatch/fusion cleanup after the first two move the cycle time.
- T07.5 remains blocked only by the context cap, not by acceptance: the generation can run at
  `ctx=262144` today and a 75K continuation ends near 206K positions.

## Status update (2026-12-13, digest `88a74330f389126e`)

The per-row QSA gather landed and is selected for chunks of 64 rows or fewer; wide prefill keeps
the 16-row tile because tensor cores win there. Audited equal to the tile within 6e-6 from 1K to
32K rows, and deterministic across processes.

- Block verify, greedy-exact: 7.00 tok/cycle at 4K, 2.82 at 32K, 4.67 at 128K.
- TG: 41.8 tps at 4K, 11.9 at 32K, 13.7 at 128K (tile-only 128K step was 437 ms, gather 347 ms).
- PP is unchanged (prefill still runs the tile): 128K prefill 304 s = 431 tok/s.
- Step split at 32K: verify 123 ms/cycle, and the same again outside the forward (proposal, tap
  append, and the rewind plus kept-prefill after a partial accept, 16 rejects in 23 cycles).
- Small-batch split-K was measured and rejected: it halved verify logits and 32K acceptance.

Next: attack the non-verify half of the cycle. A layer-major verify plan cannot snapshot
recurrent state per row, so the partial accept must either re-prefill cheaply (a fixed 8-row
plan for the kept prefix instead of a fresh small batch plan) or be avoided with a draft tree
that raises tokens per verify. The MoE 16-row per-expert pad (35 ms of a 32K step) stays second.

## Status update (2026-12-13, digest `88a74330f389126e`, replay measured)

`SpecStats::replay_ns` and the proposal timer split a block-verify cycle: at 32K it is verify
2,743 ms, replay 2,409 ms, draft 299 ms, other 31 ms. The replay is a rewind plus `prefill` of
the kept prefix, 150 ms per reject, and a one-row replay already costs 96 ms because the
small-batch GEMM runs 474 dispatches at 6.6 GB/s. Plan rebuild is only ~15 ms of that, so a
plan cache is not the fix.

Two follow-ups, in order:

1. Fill the small-batch GEMM grid. Split-K is the right shape (13.0 ms for the whole GEMM row in
   the profile) but the engine path is nondeterministic despite a correct standalone kernel, so
   first prove the partial-buffer write/reduce ordering or add an explicit sync step.
2. Shorten the replay itself: the pending token is already scored by the previous cycle, so a
   block of `[g0..g7]` accepted prefix would replay one row less per reject; a draft tree is the
   larger version of the same idea.

## Status update (2026-12-14, digest `1628c0f2ead297d8`, 8-row expert tile)

`moe_gather_tile<kM>` gives the 8-row tile to plans of 8 rows or fewer: the MoE leg of a verify
step reads 33.8 -> 26 ms and the cycle moves 4K 41.8 -> 45.9 tps, 32K 12.2 -> 12.6, 128K
13.7 -> 13.9, all greedy-exact.

The 128K split now reads verify 4,020 ms, replay 4,736 ms, draft 422 ms. The replay is the
largest leg because 1-8 row chunks take dense attention; the QSA gate is `rows >= 8`.

Next, in order:

1. Absolute-block QSA indexing: `qsa_pool_keys`, `qsa_score_rows` and `qsa_select_rows` must
   count blocks from the sequence position, not the chunk start, so a chunk that begins
   mid-block pools only its complete blocks and attends the rest as a tail. That unlocks sparse
   replay (about 4.7 s of the 9.2 s decode at 128K) and sparse single-token decode (86 ms/token
   at 128K today). Gate with `qwen4_verify_logits`, the two-run 4096 logits and a spec run.
2. Then re-measure the 128K cycle and revisit the remaining verify leg (MoE 26 ms plus the
   attention/indexer share).

## Status update (2026-12-15, digest `1ca8251dd576ad34`, absolute-block QSA)

`qsa_pool_keys` pools absolute blocks with an `qsa_open` carry ring (snapshotted and restored with
the recurrent state), so chunks that start mid-block no longer overwrite the sequence's early
block keys. Aligned chunks are bit-identical; the QSA gate is now `rows >= 1`, which makes the
1-8 row replay sparse.

- 4K 45.9 -> 46.5 tps, 32K 12.6 -> 14.3, 128K 13.9 -> **19.5** (decode 9.227 -> 6.569 s).
- Block verify stays 2.82 / 4.62 tok/cycle and greedy-exact at every prompt.
- 128K split: verify 4,035 ms, replay 2,068, draft 415.

Next:

1. The verify leg is now the largest (4,035 ms of 6,569). Its cost is the indexer scan plus the
   MoE tick at 8 rows; profile the 8-row verify at 128K to split them before touching kernels.
2. Single-token decode still runs the dense `steps` plan at 87 ms/token; porting the QSA
   selection into that plan would also speed a non-speculative user.
