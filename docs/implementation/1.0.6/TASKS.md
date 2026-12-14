# 1.0.6 - Implementation tasks

**Status:** in progress. Task states reflect the tree at `df05dde6b2ddbe0237739b143a843e67155b9358`.

[Specs](SPECS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md) | [Index](../README.md)

Legend: `[ ]` todo, `[~]` in progress, `[x]` done with evidence, `[!]` blocked, `[S]` superseded by
the current direction with the old scope kept for history. A checked task is not release proof;
the gates are in `VALIDATION.md`.

The contract these tasks serve is section 3 of `SPECS.md`: 131,072-token PP above 1,500 tok/s and
sustained TG above 250 tok/s after that prompt, on the unchanged `mlx-community/Qwen4-35B-A3B-4bit`
revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`, compared against Splash on the same run.

## Phase 0 - Gate harness and identity

- [ ] **T00.1 - Paired Splash harness.** One driver that loads both engines with the same artifact
  path and revision, feeds the same token-id prompt, and records startup, load, preparation,
  pipeline compile, warm-up, PP and TG as separate phases. Current state: no such driver exists,
  the Splash rows in `VALIDATION.md` 1.9b were taken by hand at different prompt lengths.
- [ ] **T00.2 - 131,072-token corpus.** A deterministic coding/repository corpus that encodes to at
  least 131,072 tokens without cycling. `qwen4_pp prompt=<file>` cycles the ids to the requested row
  count today, and the pinned corpus is 4,096 tokens after encode, so the 128K rows repeat it 32x.
  Record recipe and sha256.
- [ ] **T00.3 - Identity capture.** Record commit, dirty state, binary sha256, metallib digest and
  shader count, artifact revision and per-shard hashes in every record. `tests/bench/1.0.6.json`
  already carries most of these fields and is the template.
- [ ] **T00.4 - GPU-completion-aware phase timing.** Snapshot, restore, verify and replay currently
  enqueue and commit without a wait, so a phase figure can label host enqueue as device work.
  Split enqueue, device time and wait, and do not double-charge snapshot to verify.
- [ ] **T00.5 - Thermal and memory telemetry.** Sample power/thermal state and process plus Metal
  memory during the sustained run and store the series.

## Phase 1 - Sparse prefill and replay path

- [x] **T01.1 - Batched Q4 dense projections.** `gemm_q4_simd` family plus deterministic split-K
  wired into `qwen4_gpu/batch.rs`, with `gemm_q4_reduce` summing slices in ascending order.
- [x] **T01.2 - Row-batched GDN, hyper and grouped MoE.** Chunk kernels in
  `metal/qwen4/qwen4_batch.metal` cover norms, hyper post/mix, GDN scan, router with count, prefix
  and scatter, grouped gathers and fixed-order reduce.
- [x] **T01.3 - Indexer config and tensors.** `Qwen4Config` parses `qsa_*` geometry (4/1/128/2048/4
  -> 512 blocks), `has_qsa()`, and `IndexerWeights` loads `index_qk_proj`, `q_layernorm` and
  `k_layernorm` per full-attention layer with explicit shape checks. Fixture test
  `qsa_geometry_reads_the_fixture`.
- [x] **T01.4 - CPU QSA reference.** `qwen4_qsa` holds the norm, partial RoPE, float32 four-token
  pool, relu score sum and deterministic top-block select, with unit tests for the scale, RoPE
  identity, pool arithmetic, tie order and key-order independence.
- [x] **T01.5 - Metal indexer and selection.** `qsa_pool_keys`, `qsa_score_rows` and
  `qsa_select_rows` (four radix passes plus ascending prefix scan) with synthetic parity against
  the CPU reference.
- [x] **T01.6 - Selected-KV attention tiles.** `qsa_attn_sparse16_rows` and `qsa_group_masks` wired
  behind `QSA_PREFILL_ENABLED`; the 32-row tile was measured unprofitable (D-027) and the 16-row
  tile is the incumbent.
- [x] **T01.7 - Absolute-block pooling.** `qsa_pool_keys` addresses blocks by absolute id and keeps
  a per-layer `qsa_open` ring for chunks that start mid-block, snapshotted with the recurrent state.
  Aligned chunks bit-identical, gate widened from `rows >= 8` to `rows >= 1`, all three prompts
  greedy-exact (digest `1ca8251dd576ad34`).
- [x] **T01.8 - NaN defect resolved.** The 4096-row NaN was the group-mask overflow; a finite-logit
  check is now part of `qwen4_pp`, and the withdrawn 32K/128K rows in sections 1.18-1.20 are marked
  withdrawn rather than deleted.
- [x] **T01.9 - Per-row QSA gather.** `qsa_attn_gather_rows` is in `metal/qwen4/qsa.metal` and wired
  in `batch.rs` for chunks of `QSA_GATHER_ROWS = 64` rows or fewer; the union tile is behind
  `QSA_GATHER_AUDIT = false`. The CPU oracle is `qwen4_qsa::gather_attention` with 3 unit tests, and
  the audit that compared gather to tile from 1K to 32K rows read 6e-6.
- [ ] **T01.10 - Gather for wide prefill chunks.** Wide prefill still runs the 16-row union tile
  because `PREFILL_BATCH = 4096` chunks are above `QSA_GATHER_ROWS`, and that is the geometry behind
  the 392.1 tok/s 128K row. Measure the gather at 4096-row chunks (or shrink the chunk and pay the
  re-reads) and keep the faster arm. This is the first order of work for the PP gate.
- [ ] **T01.11 - Sparse single-token decode.** Single-token decode still reads the dense steps plan
  at about 87 ms/token at 128K, so a non-speculative run is far slower than the block-verify path.
  Port the absolute-block selection into the steps plan and measure.

## Phase 2 - Verify leg and acceptance cost

- [~] **T02.1 - 8-row verify profile.** Split the 128K verify leg (about 4,035 ms) into indexer,
  MoE and attention before touching kernels. Recorded order in the 2026-12-15 note.
- [ ] **T02.2 - GPU argmax per row.** Argmax kernel with lowest-index tie-break matching
  `spec::argmax`.
- [ ] **T02.3 - GPU longest-prefix accept.** Compare candidate rows to target argmax on device and
  return compact accepted count, correction token and bonus state; one host-visible sync per cycle.
- [ ] **T02.4 - Bounded output transfer.** Keep per-row logits on device for the greedy fast path;
  `Qwen4Gpu::forward_chunk(..., per_row=true)` still reads `rows x vocab` floats (about 0.95 MiB per
  row at vocab 248,320).
- [ ] **T02.5 - Block size contract.** Reconcile `SpecDecoder::run_block`'s 64-row cap with the
  larger direct `forward_verify` blocks in `qwen4_verify`; one typed, memory-budgeted maximum.
- [ ] **T02.6 - Rollback semantics and latency.** Prove snapshot before verify and restore before
  replay on the actual queue, cover accept lengths 0, 1, middle, block-1 and full, and confirm no
  stale KV row is visible. Measure completed device restore plus replay; the old 0.5 ms/cycle target
  is retained as a diagnostic, not as the gate.
- [ ] **T02.7 - Queue completion audit.** Assert every encoded command buffer completed in the batch
  and verify paths; the QSA debugging session showed a silent non-executing step is possible.

## Phase 3 - Proposer quality

- [x] **T03.1 - DFlash2 tap capture on the batch path.** `batch::plan` takes the tapped layer list
  and `prefill_taps` routes a tap model through batch prefill, which turned the 131K tap prefill from
  about an hour into the batch prefills.
- [x] **T03.2 - Real block-verify acceptance.** `run_block` feeds verified rows back as draft
  context and verify is greedy-exact on every measured prompt: 7.00 tokens/cycle at 4,160, 2.82 at
  32,832 and 4.62 at 131,136 prompt tokens.
- [ ] **T03.3 - GPU top-k selector.** Remove the seven-row, 248,320-vocabulary host readback from
  `Dflash2Draft::stage`; keep a CPU reference test.
- [ ] **T03.4 - Proposer comparison.** DFlash2, n-gram and the pinned MTP head by accepted tokens
  per wall-clock second on the same prompts, not by acceptance length.
- [ ] **T03.5 - Hybrid proposer contract.** One candidate path per cycle or a real verification
  tree; never pass competing proposals as a sequential `Draft` chain.

## Phase 4 - PP kernel work

- [x] **T04.1 - Dense tile and staging.** Shared-stage 128x64x64 dense tile (dense 1678.85 ->
  1475.17 ms at 4096 rows) and fragment-order vectorized staging in both 4-bit tiles (gathered tile
  7.3% off). Rejected shapes and their numbers are kept in `VALIDATION.md` and D-017, D-021,
  D-022, D-024, D-025, D-026.
- [x] **T04.2 - Grouped MoE and reduce.** `moe_gather_q4_n128_k32d` (1941.89 -> 1738-1786 ms) and
  the vectorized `moe_reduce` (194.97 -> 77-82 ms).
- [x] **T04.3 - GDN scan in registers.** `q4_gdn_scan_reg` keeps the 128x128 state in registers,
  407.16 -> 241.35 ms, bit-equal order.
- [x] **T04.4 - fp32 tensor-pipe attention.** `q4_attn_flash_rows` with float operands on Apple9,
  11.88 TFLOP/s in the probe (D-026).
- [ ] **T04.5 - Long-row attention cost.** Dense attention is about 384 s of the 495.9 s 128K dense
  pass (VALIDATION 1.23). The sparse path must replace it; measure the replaced row, do not model it.
- [ ] **T04.6 - Elementwise cluster.** About 830 ms across a dozen kernels at 4096 rows; hyper chain
  fusion is still open (T06.4 legacy item).
- [ ] **T04.7 - Scratch reuse and ledger.** Charge and reuse batch, split-K and QSA scratch; expose
  real per-plan bytes in `model plan` and refuse over-budget plans.

## Phase 5 - Release evidence

- [ ] **T05.1 - Floors.** Keep the Q4 target floor, add batched prefill, QSA long-context and
  block-verify floors. `qsa_floor_passed` is false in the committed bench file and must be resolved
  or the gate stays open.
- [ ] **T05.2 - Kernel manifest.** Update signatures and `kernels.lock`, run the digest check.
- [ ] **T05.3 - Bench artifact.** Append the paired 131,072 PP and sustained TG rows to
  `tests/bench/1.0.6.json` with raw runs and the honest verdict. Existing rows stay untouched.
- [ ] **T05.4 - CI and soak.** `cargo fmt --check`, clippy, workspace tests, `cargo xtask ci`,
  memory and lease checks, and the sustained TG soak.
- [ ] **T05.5 - Release review.** Diff, artifacts, model hashes and gates reviewed; changelog
  updated for what was measured; tag only after every mandatory gate passes.

## Superseded scope

- [S] **4,096-token PP gate at 1,350 tok/s with a 1,500 target.** The primary PP workload is now
  exactly 131,072 tokens (SPECS 3.1, D-029). The 4K rows stay as shape evidence.
- [S] **PP/TG measured only on a 4K corpus.** The corpus must encode to at least 131,072 tokens
  without cycling (D-029).
- [S] **TG protocol of 75,000 generated tokens to pass 206,072 positions.** The run now stays inside
  the validated context; 1.0.6 measures 16,384 tokens or 60 s, whichever is longer (SPECS 3.2,
  D-011).
- [S] **PP 1,500 declared unreachable on M3 Max (D-021).** Superseded by the per-row gather and the
  Splash comparison requirement; D-021's kernel measurements stay as evidence.
- [S] **QSA kept out of the 4K PP number and mandatory only for TG (D-020).** QSA is now the release
  prefill path at 131,072 tokens.
- [S] **Deferring any speed gate to 1.3.0.** The 1.0.6 gates are active (D-029, and the 1.3.0 docs
  are marked superseded on this point).
- [S] **Slab-only runtime format for this objective.** The gate artifact is the upstream MLX
  directory read directly (D-030).
- [S] **T01.6-T01.8 legacy scratch/floor wording** that assumed the 1,024-row dense chunk was the
  release shape; the sparse path is the release shape now.
- [S] **`oxide model pack` round-trip work in 1.0.7/1.0.8** as a prerequisite for a performance
  arm; quant arms are quality work and do not gate this objective.

## Historical status notes (kept verbatim in substance)

These were written against earlier protocols and earlier tasks. They remain the record of what was
measured; they are not the current acceptance protocol.

### 2026-12-13, digest `1d3502dc7b58c340`

Acceptance work moved from blocked to measured. `Dflash2Proposer` reads the target's declared tap
tensor (mean of the layer's output streams, next-layer norm), `run_block` feeds verified rows back
as draft context, and block verify is exact under greedy (`greedy_match=true` on every row). Real
acceptance: 4.91 tokens/cycle at 131,136 prompt tokens, 2.82 at 32,832, 7.00 on a periodic pattern.
128K acceptance was 0.65 of the drafted rows, in line with the checkpoint card; no selector tuning
tried yet.

Measured decomposition then: the 8-row GEMM is not the limiter, attention is not the limiter at 32K
(block 7 against 31 costs +12%), so the fixed cost is the MoE gather's 16-row per-expert padding and
the context term is the QSA index scan plus the 16-row union tile.

### 2026-12-13, digest `88a74330f389126e`

The per-row QSA gather landed for chunks of 64 rows or fewer; wide prefill keeps the 16-row tile
because tensor cores win there. Audited equal to the tile within 6e-6 from 1K to 32K rows,
deterministic across processes. Block verify stayed greedy-exact at 7.00 / 2.82 / 4.67 tokens per
cycle for 4K / 32K / 128K, TG 41.8 / 11.9 / 13.7 tok/s. Step split at 32K: verify 123 ms/cycle and
the same again outside the forward. Small-batch split-K was measured and rejected: it halved verify
logits and 32K acceptance.

Replay measurement on the same digest: at 32K verify 2,743 ms, replay 2,409 ms, draft 299 ms,
other 31 ms. The replay is a rewind plus `prefill` of the kept prefix; a one-row replay already
costs 96 ms because the small-batch GEMM runs 474 dispatches at 6.6 GB/s. Plan rebuild is about
15 ms of that, so a plan cache was not the fix.

### 2026-12-14, digest `1628c0f2ead297d8`, 8-row expert tile

`moe_gather_tile<kM>` gives the 8-row tile to plans of 8 rows or fewer: the MoE leg of a verify step
reads 33.8 -> 26 ms and the cycle moves 4K 41.8 -> 45.9 tok/s, 32K 12.2 -> 12.6, 128K 13.7 -> 13.9,
all greedy-exact. 128K split: verify 4,020 ms, replay 4,736, draft 422. The replay was the largest
leg because 1-8 row chunks took dense attention (QSA gate `rows >= 8`).

### 2026-12-15, digest `1ca8251dd576ad34`, absolute-block QSA

`qsa_pool_keys` pools absolute blocks with a `qsa_open` carry ring, so mid-block chunks no longer
overwrite the sequence's early block keys. Aligned chunks bit-identical, QSA gate `rows >= 1`.
4K 45.9 -> 46.5 tok/s, 32K 12.6 -> 14.3, 128K 13.9 -> 19.5 (decode 9.227 -> 6.569 s). Block verify
stays 2.82 / 4.62 tokens per cycle and greedy-exact. 128K split: verify 4,035 ms, replay 2,068,
draft 415.

## Current verified state and open blockers

- Batched prefill, grouped MoE, QSA selection and sparse 16-row prefill attention are implemented
  and greedy-exact on the measured prompts.
- Warm 4,096-row PP reads about 1151 tok/s and 8,192 rows 1099 tok/s (2026-12-13, digest
  `9ebecc91a3a32b5d`); the best recorded 128K sparse row is 392.1 tok/s. Both are far under the
  1,500 gate.
- Sustained TG at 128K reads 19.5 tok/s in the standalone block-verify path, against a 250 gate.
- `MAX_CONTEXT` is 524,288 with a 128K default, so the TG run no longer needs a position beyond the
  cap; the earlier "blocked on 206,072 positions" blocker is gone.
- No GGUF reader exists, so an upstream GGUF arm would need direct support before it can be used.
- The workspace version string is `1.0.3` while this plan is `1.0.6`; release metadata must be
  reconciled before any tag.
