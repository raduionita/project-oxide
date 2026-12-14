# Update 1.0.6 - Beat Splash at 8K, 32K and 128K

**Status:** WIP. Splash-relative gates open; no paired run has met them.

**Reviewed source:** `df05dde6b2ddbe0237739b143a843e67155b9358`. The docs-only commit `2722633e1988b53d4cd6e0695a5a252f4086cc3c` leaves the source identical, so every command and number below refers to `df05dde`.

**Cross-version contract:** root [ARCHITECTURE.md](../ARCHITECTURE.md). This file is the only plan for the update.

## Specs

### Goal

Surpass Splash on the same Apple M3 Max, with the same unchanged upstream Qwen4-35B-A3B 4-bit artifact, at 8K, 32K and 128K context. The project goal is to surpass Splash at every supported context length up to 512K.

| Metric | Workloads | Gate |
|---|---|---:|
| Prompt processing (PP) | exactly 8,192, 32,768 and 131,072 uncached prompt tokens | median Oxide tok/s above the paired Splash median at each length |
| Token generation (TG) | one sequence after each prompt, at least 16,384 tokens or 60 s | median Oxide tok/s above the paired Splash median at each length; p10 reported |

Both are end-to-end. A win at one length is not a pass. A 4K-only prompt, a repeated-token prompt, an isolated kernel rate, a short speculative burst or multi-request throughput does not satisfy the goal. The paired run must use the same artifact, tokenizer, prompt tokens, generation length and session at each length.

### Target configuration

| Dimension | Required value |
|---|---|
| Model | Qwen4-35B-A3B text backbone; vision tensors ignored |
| Artifact | upstream `mlx-community/Qwen4-35B-A3B-4bit` |
| Revision | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Quantization | affine 4-bit, group 64, BF16 scales and biases, codes unchanged |
| Loading | direct read of the upstream safetensors shards, one buffer per shard |
| Machine | Apple M3 Max, 40 GPU cores as reported by the hardware, 64 GB unified memory |
| Context | 524,288 positions (512K) maximum; 1.0.6 gates at 8,192, 32,768 and 131,072 |
| GPU path | Apple9 / Metal; record the exact macOS build and metallib digest |
| Runtime | resident weights for headline rows; streamed mode reported separately |
| Sequences | one, no request batching |
| Output | greedy, token-identical to sequential Q4 decoding |

Model geometry: 40 layers as ten repetitions of three GDN layers and one QSA layer, 256 routed experts with top-8 plus a shared expert, head_dim 256, hidden 2048, vocab 248,320, PLE about 10.7 GiB, hyper-connections. QSA uses a four-token indexer block and selects up to 512 blocks (2,048 source tokens) per query. The checkpoint's geometry, masks and RoPE are what must be implemented; dense full-history attention is not a substitute.

### Context policy

The checkpoint advertises 1,048,576 positions. Oxide caps the window at 524,288 (512K) on this 64 GiB machine because 1M of fp32 KV is about 40 GiB beside 19.4 GiB of resident weights. The default window is 131,072 and allocation follows the requested window, so nothing reserves 512K by default.

The 1.0.6 gates are 8,192, 32,768 and 131,072 prompt tokens. The 128K TG row needs at least 147,456 positions (131,072 prompt plus 16,384 generated), so it runs with an explicit window such as `ctx=262144`. Use the same window for the 8K and 32K rows so allocation cost is comparable. The 512K window is the supported ceiling and a later diagnostic row, not a 1.0.6 gate.

### Artifact policy

The artifact is read-only. Codes, scales, biases, group size and layout are used as stored. Device buffers, transient BF16-to-F16 side-channel conversion and threadgroup staging are execution scratch. A slab, pack, converted or re-quantized copy is not an eligible artifact, even though the slab path remains in the tree for other work (D-030).

### Gate protocol

**PP.** Exactly 8,192, 32,768 and 131,072 tokens from the pinned coding/repository corpus, with the shorter rows taken from the same corpus prefix. No prefix-cache hit, no reuse from an earlier run at the same length. Resident Q4 weights, release binary, warmed pipelines and warmed expert pages. Timed inside the prefill path; tokenization and checkpoint load are excluded and reported separately. At least three paired runs against Splash in ABBA or randomized order at each length; report every run, median, spread and the Splash row from the same session.

Also report a diagnostic PP curve at 4,096, 8,192, 16,384, 32,768, 65,536 and 131,072 tokens. Those rows explain shape and do not substitute for the three gate lengths.

**TG.** Continues from each PP state with no restart and no re-prefill. One sequence, at least 16,384 generated tokens or 60 s, whichever is longer, inside the validated context. Time includes proposer, selection, target verification, acceptance, correction, rollback, replay, synchronization and every required host/device transfer. No truncation, no excluded speculative work, no batching.

Sustained means the whole run: report the rolling 10-second rate series, its p10, and the first and last 60-second means. The gate is the median against Splash at the same context; a median win with a p10 far below Splash is recorded as a miss.

**Splash fairness.** Both engines must run on the same machine in comparable thermal and memory state; load the same artifact file and revision and the same tokenizer; process the same prompt token sequence at 8,192, 32,768 and 131,072 tokens; generate the same count at each length; be fully loaded, prepared, compiled and warmed before steady-state timing; and report startup, load, preparation, pipeline compile and warm-up separately. Normal optimizations stay on. Record ANE/GPU mode, KV precision, speculative settings and residency for each engine. Splash's one-time preparation is an operational metric, never charged to steady-state tok/s. A cold Oxide run is never compared against a warm Splash run.

The historical Splash rows used `unsloth/Qwen4-35B-A3B-MLX-4bit` with KV int8 at 8,197 / 28,706 / 113,216 prompt tokens. Different repository, revision, KV precision and prompt length, so they are a shape reference only (D-031). The gate requires Splash on the pinned `mlx-community` artifact at the three exact lengths. If Splash cannot load that artifact, record the blocker and do not substitute the historical row.

### Correctness and quality

1. Preserve Q4 affine group-64 target weights: no lower-bit fallback, no lossy repack, no changed scales or biases.
2. Preserve `tests/floors/qwen4-35b-a3b.json`: `min_top1=1.0`, `max_mean_kl=1e-8`, `max_p99_kl=1e-7`, `max_far_flips=0`.
3. QSA needs an independent reference and a long-context floor. Dense attention is not a reference for sparse QSA semantics.
4. Block verification stays exact greedy: every emitted token equals the target's sequential greedy argmax. Proposals may be approximate; accepted and correction tokens may not.
5. No `Typical`, `TokenV3`, relaxed acceptance or any other output-changing policy on the gate path.
6. Rollback restores GDN conv state, GDN recurrent state, PLE state, PLE history and segment, the QSA open-block ring and the logical position. KV rows past the restored position must be causally invisible.
7. A bitwise claim needs a bitwise test. Matching top-1 or a small max error is not enough.
8. Batch scratch, split-K scratch, QSA indexer and selected-KV buffers, recurrent snapshots, draft weights, codebooks and selector buffers are all charged to the memory ledger.
9. Keep a tested reference path until the replacement passes correctness and the end-to-end comparison.

### Non-goals

- Hitting the gate with 6-bit, 8-bit or a lower-quality representation. 1.0.7 and 1.0.8 are separate quality arms, off this critical path.
- Packing, converting or re-quantizing the artifact.
- Weakening a floor or an exactness requirement.
- Synthetic repeated-token input as a headline number.
- Declaring victory on one context length while another gate length is behind Splash.
- Claiming a win from a burst, a best-case drafter or a kernel microbenchmark.
- A second inference runtime, or production code taken from MLX or llama.cpp.
- Unrelated model families, serving features, UI work or cleanup.

### Definition of done

1. Every mandatory task below is `[x]` with evidence, or `[S]` where the direction was replaced.
2. Every correctness, QSA, rollback, floor, memory and CI gate passes.
3. PP at exactly 8,192, 32,768 and 131,072 uncached tokens reads a median above the Splash median at each length from the same paired session.
4. TG after each prompt reads a median above the Splash median at each length, with p10 reported, one sequence, all speculative work included.
5. The same run is token-identical to sequential Q4 greedy on the correctness corpus.
6. `tests/bench/1.0.6.json` records raw runs, identity, thermal and cache state, the three PP/TG contexts, acceptance statistics, phase breakdowns and the paired Splash rows, appended without rewriting old rows.
7. `cargo xtask ci` is green, kernel signatures and digests are current, and the changelog is updated only for what was measured.

A missed gate stays open and is reported with the measured value. The bar is the paired Splash median and is not redefined after seeing a miss.

## Decisions

### Current contract

- **D-029 - Gate workload is the 8K/32K/128K context sweep.** PP is one pass at 8,192, 32,768 and 131,072 tokens on the pinned corpus, with the shorter rows from the same prefix. TG is the single sequence continuing from each prompt for at least 16,384 tokens or 60 s. Each row is median-based and paired against Splash in the same session. The old single-length and absolute-threshold gates are gone; 4K, 16K, 64K and 512K are diagnostic rows.
- **D-030 - Gate artifact is the upstream MLX directory.** Read `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c017` directly from its shards. No slab, pack, conversion or repack for this objective. The existing loader (`Qwen4Weights::load_inner`) already does this: it copies packed tensors into device buffers and converts the BF16 side channel to F16 in memory. That is a source-backed view plus transient scratch, not a repack.
- **D-031 - Existing Splash rows are a shape reference, not the gate.** A cross-artifact or cross-KV comparison would let quantization decide the result. The gate requires Splash on the pinned `mlx-community` artifact at 8,192, 32,768 and 131,072 tokens. Until that paired run exists, Oxide's status is "ahead of a non-identical Splash row", which is not the claim.
- **D-032 - Version identity is inconsistent; do not invent a release.** The plan is 1.0.6, the last commits say 1.0.6, and `tests/bench/1.0.6.json` exists, but `Cargo.toml` says 1.0.3 and `CHANGELOG.md` records 1.0.6 as shipped while the gates are open. No tag, no version bump, no claim. Reconciling the metadata is release work after the measurement.
- **D-033 - The gather plus the weight term is the route to the PP win.** A per-row QSA gather is necessary but not sufficient. At 128K the recorded GEMM/MoE term is about 112 s and sparse attention plus indexer about 222 s out of the 334.3 s row. Beating Splash needs both terms to fall, not just attention. Measure both terms together on the 131,072 row.
- **D-034 - The project goal is Splash-relative at every context, not an absolute threshold.** 1.0.6 covers 8K, 32K and 128K; later updates extend the sweep toward 512K. A row passes only when Oxide's median beats the paired Splash median at the same artifact, prompt, generation length and session. Absolute PP/TG thresholds are superseded and must not be reintroduced as the primary gate.

### Locked constraints

These were set earlier in the update and still bind. Do not re-litigate them without a measured A/B and an amendment here.

| ID | Constraint |
|---|---|
| D-001 | The update has explicit Splash-relative PP and TG gates at 8K, 32K and 128K; the bar is the paired Splash median and does not move after a miss |
| D-002 | Headline results use the pinned Q4 revision on the 40-core M3 Max with 64 GB; streamed, M5 and non-Q4 rows cannot satisfy the gate |
| D-003 | The Q4 quality contract and floor file are unchanged |
| D-004 | Implement the checkpoint's QSA indexer and execution semantics, not dense full-history attention |
| D-005 | Extend the existing batch plan; do not build a second Qwen4 engine |
| D-006 | Greedy argmax and longest accepted prefix move to the GPU; only compact metadata returns to the host |
| D-007 | Recurrent rollback copies recurrent state, not the whole KV cache; stale KV must be causally invisible |
| D-008 | Block verification is exact greedy; rejection emits the target correction token |
| D-009 | One typed, memory-budgeted maximum block size for the production decoder and bench path |
| D-010 | The corpus represents coding/repository text, not repeated tokens |
| D-011 | Context comes from validated checkpoint semantics; the dev cap is 524,288 (512K) because 1M of fp32 KV does not fit |
| D-012 | Keep the proven 64x128 Q4 GEMM tile and split-K unless a same-shape A/B disproves them |
| D-013 | Scratch, QSA state, snapshots and draft buffers are part of the memory ledger |
| D-014 | Proposer choice is measurement-driven; compare accepted tokens per wall-clock second |
| D-015 | PP and TG are separate workloads and separate numbers; TTFT is reported separately |
| D-016 | Historical measurements stay historical; new rows are appended with identity |
| D-017 | The 64x128 tile with 256 threads and kstep 32 is the measured winner; narrower and wider tiles lost |
| D-018 | Dispatch width is part of the kernel contract; check `tid` bounds before changing grid or threadgroup shape |
| D-019 | PP and TG run on a pinned corpus with a recorded recipe, bytes and hash, never the internal eight-token pattern |

### Measured ceilings and dead ends

Do not repeat these. The numbers are the evidence; the pre-rebase log is in `docs/implementation/1.0.6/VALIDATION.md` at commit `2722633` and in the history of this file.

- **Staged 4-bit GEMM tops out at 6.3-7.0 TFLOP/s** against a 13.45 TFLOP/s pure-MMA pipe. Every tile variant lost: 32-row MoE 2,203.22 ms, 512-thread 32-row 2,698.05, kstep-16 2,344.00, 512-thread 128x128 dense 2,584.06, 256-wide gather 16,250.67, 128x128 two-block 20,207.20 against 1,738-1,786. Cutting threadgroup memory to 6,176 B made it 6% slower; the stage boundary count quadruples.
- **Grid order is not the problem.** Swapping so 64 consecutive threadgroups share a weight tile read 1,896.62 ms against 1,797.83, while the untouched MoE drifted 10%. The tile is issue-bound in the staging path, not waiting on DRAM or L2.
- **Half-precision dense weights do not pay.** The isolated probe reads 9.53-9.95 TFLOP/s, but in the model the dense term moves 1,738 to 1,713.89 ms (1.4%) because a 64-row tile re-reads the projection 64 times, and the extra traffic cancels the dequant saving. A 128x64 half tile was 34% slower. The artifact policy also prohibits a persistent half copy; any future half staging is transient per tile.
- **Eight-row attention** cut 3,915.43 to 3,326.47 ms, only 15%, because it is issue-bound, not bandwidth-bound. More rows per threadgroup is past the register limit.
- **The 32-row QSA tile loses.** At 512 selected blocks the union covers 100% of 1,024 blocks at 4K, 100% of 2,048 at 8K and 87% of 8,192 at 32K. At 128K the union covers about 22% of 4-token blocks, but one 128-key tile holds 32 blocks, so almost every tile is visited. The 16-row tile is the incumbent for narrow rows; wide prefill needs per-row block-granular work (T01.10).
- **The 128K QSA row is a single pass on a cycled corpus.** It is shape evidence, not a gate row. A natural 131,072-token corpus and three paired runs are required before any Splash claim (T00.1/T00.2).
- **The first QSA "wins" were NaN.** The 32K 1115 tok/s and 128K 1177.9 tok/s rows came from a path with all-NaN logits and no finite check. The defect was a group-mask overflow. Corrected rows are 32K 626.4 and 128K 392.1. Never quote the withdrawn rows.
- **Small-batch split-K** is fixed but only wins when the row tile is under-filled. It is gated to `batch < 8`: 8-row verify goes 41.2 to 53.2 ms (slower), 1-row replay 75.2 to 57.7 ms.
- **A wider block verify is not cheaper.** Depth 30 verifies in 98.3 ms while depth 8 takes 359-380 ms before the QSA row gate was widened; after it, depth 8 verifies in 68.1 ms but still yields fewer tokens per cycle.
- **The n-gram proposer cannot drive real code.** `NgramProposer::new(2,1,30)` accepted 0 of 59,970 drafts on the 131K corpus because the index clears; `(2,2,30)` with a larger capacity drafted 0 because the seed pair is usually not in the prompt.
- **The base 4-bit checkpoint has no `mtp.*` tensors.** The `oQ4e-mtp` head is a mixed 8-bit/4-bit checkpoint that `MtpHead::load` cannot read under the base 4-bit group-64 scheme. The head needs a per-tensor quant map or a 4-bit requantization before it can drive the proposer.

### Rules for this update

- Read this file, the task it touches, and the source before changing anything.
- Every prefill change passes the finite-logit check. `qwen4_pp` refuses to time a non-finite prefill; keep it that way.
- The arbiter set for any batch-path change is `qwen4_floor`, `qwen4_verify ... check`, `qwen4_spec ... check` and `qwen4_logits batch 512` top-1. Four-way agreement before a profile is recorded.
- Do not retune a shape that the ceiling table already closed. Bring a new hypothesis, not the same experiment.
- Do not create a persistent transformed weight copy, not even to "just test" a faster path.
- New measurements are appended with commit, environment and cache state. Withdrawn rows stay visible and marked.
- If the gate misses, record the miss. Do not lower the number, do not substitute a shorter prompt.

## Tasks

### Current state

- PP: best 128K sparse row is **392.1 tok/s** (334.261 s); dense 128K is 264.3 (495.907 s). Warm 4K reads about 1,151, 8K about 1,099 and 32K 626.4 (52.315 s). All are single passes on a cycled corpus, so they are shape rows, not gate rows. No same-artifact Splash row exists at any gate length, so the gate is unmeasured.
- TG: the best 128K block-verify probe is **19.5 tok/s** on the repeated pattern. Plain decode at 128K is 11.4 tok/s; the production SpecDecoder on the real corpus reads 4.1 tok/s because n-gram accepts nothing. No paired Splash row exists, so the gate is unmeasured.
- Correctness: greedy-exact on the 4,160 pattern, 32,832 corpus and 131,136 corpus prompts. The Q4 floor passes; the QSA floor does not.
- Terms at 128K: about 112 s of GEMM/MoE and 222 s of sparse attention plus indexer out of the 334.3 s row. The old absolute budget is gone; the comparison is the paired Splash row at each context.

### Open tasks

Ordered by what the gate needs first. IDs are stable; the old phase names are not.

**Harness and identity**

- [ ] **T00.1 - Paired Splash harness.** One driver that loads both engines from the same artifact path and revision, feeds the same token ids at 8,192, 32,768 and 131,072 tokens, and records startup, load, preparation, pipeline compile, warm-up, PP and TG as separate phases per context. Done when one command runs ABBA and writes raw JSON with the Splash rows beside the Oxide rows.
- [ ] **T00.2 - 131,072-token corpus.** A deterministic coding/repository corpus that encodes past 131,072 tokens without cycling. Record the recipe, bytes and sha256. The 8K and 32K gate rows use prefixes of the same corpus. The current 337,819-byte corpus is cycled for the 32K and 128K rows, which is shape evidence only.
- [ ] **T00.3 - Identity capture.** Commit, dirty state, binary sha256, metallib digest, shader count, artifact revision and per-shard hashes in every record. `tests/bench/1.0.6.json` is the template.
- [ ] **T00.4 - GPU-completion-aware phase timing.** Snapshot, restore, verify and replay currently enqueue without a wait, so host enqueue can be labelled device work. Split enqueue, device time and wait; do not double-charge snapshot to verify.
- [ ] **T00.5 - Thermal and memory telemetry.** Sample power, thermal state, process and Metal memory through the sustained run and store the series.

**Prefill**

- [ ] **T01.10 - Gather for wide chunks.** Wide prefill still runs the 16-row union tile because `PREFILL_BATCH = 4096` is above `QSA_GATHER_ROWS = 64`. Measure the per-row gather at 4,096-row chunks, or shrink the chunk and pay the weight re-reads, and keep the faster arm at 8K, 32K and 128K. Acceptance: finite logits, greedy-exact, and ahead of Splash at each gate length.
- [ ] **T04.8 - Weight term inside the 128K row.** The recorded GEMM/MoE term is about 112 s at 128K. A 64-row group re-reads every projection 64 times at 4,096 rows, so measure a chunk or row-tiling shape with real weight reuse, or raise the per-token weight rate. Report the attention and weight terms together on the 131,072 row and compare the total against the paired Splash row.
- [ ] **T04.5 - Long-row attention cost.** Dense attention is about 384 s of the 495.9 s 128K dense pass. Measure the replaced row, do not model it.
- [ ] **T04.6 - Elementwise cluster.** About 830 ms across a dozen kernels at 4,096 rows. The hyper chain (norm, down, up-mix, post) fusion is still open.
- [ ] **T01.11 - Sparse single-token decode.** The steps plan is still dense at about 87 ms/token at 128K. Port absolute-block selection into it and measure.

**Decode and acceptance**

- [~] **T02.1 - 8-row verify profile.** Split the 128K verify leg (about 4,035 ms) into indexer, MoE and attention before touching kernels. The order is recorded in the 2026-12-15 note; the full split is not.
- [ ] **T02.2 - GPU argmax per row.** Lowest-index tie-break matching `spec::argmax`.
- [ ] **T02.3 - GPU longest-prefix accept.** Compare candidate rows to target argmax on device; return compact accepted count, correction token and bonus state; one host-visible sync per cycle.
- [ ] **T02.4 - Bounded output transfer.** Keep per-row logits on device for the greedy fast path. `forward_chunk(..., per_row=true)` still reads `rows x vocab` floats, about 0.95 MiB per row at vocab 248,320.
- [ ] **T02.5 - One block-size contract.** Reconcile `SpecDecoder::run_block`'s 64-row cap with the larger direct `forward_verify` blocks. One typed, memory-budgeted maximum; reject unsupported sizes explicitly.
- [ ] **T02.6 - Rollback semantics and latency.** Prove snapshot before verify and restore before replay on the real queue. Cover accept lengths 0, 1, middle, block-1 and full; confirm no stale KV row is visible. Measure completed device restore plus replay, not enqueue.
- [ ] **T02.7 - Queue completion audit.** Assert every encoded command buffer completed in the batch and verify paths. A silent non-executing step is possible; the QSA debugging session proved it.
- [ ] **T03.3 - GPU top-k selector.** Remove the seven-row, 248,320-vocabulary host readback from `Dflash2Draft::stage`; keep a CPU reference test.
- [ ] **T03.4 - Proposer comparison.** DFlash2, n-gram and the pinned MTP head by accepted tokens per wall-clock second on the same prompts, not by acceptance length.
- [ ] **T03.5 - Hybrid proposer contract.** One candidate path per cycle or a real verification tree. Never pass competing proposals as a sequential draft chain.

**Evidence and release**

- [ ] **T04.7 - Scratch reuse and ledger.** Charge and reuse batch, split-K and QSA scratch; expose real per-plan bytes in `model plan`; refuse over-budget plans.
- [ ] **T05.1 - Floors.** Keep the Q4 target floor and add batched prefill, long-context QSA and block-verify floors. `qsa_floor_passed` is false in the committed bench file; resolve it or the gate stays open.
- [ ] **T05.2 - Kernel manifest.** Update signatures and `kernels.lock`, then run the digest check.
- [ ] **T05.3 - Bench artifact.** Append the paired 8K, 32K and 128K PP and sustained TG rows to `tests/bench/1.0.6.json` with raw runs and the honest verdict. Existing rows stay untouched.
- [ ] **T05.4 - CI and soak.** fmt, clippy, workspace tests, `cargo xtask ci`, memory and lease checks, and the sustained TG soak.
- [ ] **T05.5 - Release review.** Diff, artifacts, model hashes and gates reviewed; changelog updated for what was measured; tag only after every mandatory gate passes.

### Done

Do not redo these. One line each, evidence in the log below.

- [x] **T01.1** Batched Q4 dense projections (`gemm_q4_simd` plus deterministic split-K).
- [x] **T01.2** Row-batched GDN, hyper and grouped MoE in `qwen4_batch.metal`.
- [x] **T01.3** Indexer config and tensors parsed with shape checks.
- [x] **T01.4** CPU QSA reference with unit tests.
- [x] **T01.5** Metal indexer, scoring and radix selection, parity against the CPU reference.
- [x] **T01.6** Selected-KV attention tiles; the 16-row tile is the incumbent.
- [x] **T01.7** Absolute-block pooling with the `qsa_open` ring, snapshotted with recurrent state.
- [x] **T01.8** NaN defect fixed (group-mask overflow); finite-logit check added to `qwen4_pp`.
- [x] **T01.9** Per-row QSA gather wired for chunks of 64 rows or fewer, audited to 6e-6 against the tile.
- [x] **T03.1** DFlash2 tap capture on the batch path; the 131K tap prefill went from about an hour to a batch prefill.
- [x] **T03.2** Real block-verify acceptance: 7.00 tokens/cycle at 4,160, 2.82 at 32,832, 4.62 at 131,136, greedy-exact.
- [x] **T04.1** Shared-stage 128x64x64 dense tile and fragment-order staging.
- [x] **T04.2** Grouped MoE gather and vectorized reduce.
- [x] **T04.3** GDN scan with the state in registers, 407.16 to 241.35 ms, bit-equal order.
- [x] **T04.4** fp32 tensor-pipe attention (`q4_attn_flash_rows`).

### Superseded scope

- [S] **4,096-token PP gate at an absolute tok/s floor.** Replaced by the 8K/32K/128K sweep against Splash (D-029). The 4K rows stay as shape evidence.
- [S] **PP/TG on a 4K corpus.** The gate corpus must encode past 131,072 tokens and be sampled at all three gate lengths.
- [S] **A 75,000-token TG continuation to reach 206,072 positions.** The run stays inside the validated context: at least 16,384 tokens or 60 s.
- [S] **An absolute PP target declared unreachable on M3 Max (D-021).** The kernel measurements stand; the conclusion is withdrawn because it only covered dense attention and because the gate is now the paired Splash row.
- [S] **QSA kept out of PP at 4K and mandatory only for TG (D-020).** QSA is the release prefill path now.
- [S] **Deferring speed gates to 1.3.0.** 1.0.6 gates are active; 1.3.0 is the later cross-model no-regression line.
- [S] **A slab-only runtime format.** The gate reads the upstream artifact directly (D-030).
- [S] **Legacy scratch and floor wording** that assumed a 1,024-row dense chunk was the release shape.
- [S] **`oxide model pack` work in 1.0.7/1.0.8** as a prerequisite for a performance arm. Those are quality arms.

### Blockers

- No paired Splash row exists at any gate length, so Oxide's standing is unmeasured. The best Oxide rows are 392.1 PP and 19.5 TG on shape evidence, with 4.1 TG on the real corpus.
- The paired harness and the 131,072-token corpus do not exist.
- The QSA floor is open and `qsa_floor_passed` is false.
- Batch scratch is not fully charged to the ledger.
- Version identity is inconsistent (D-032).

## Validation

### Gate status

| ID | Metric | Required | Status |
|---|---|---|---|
| G-01 | PP at exactly 8,192 / 32,768 / 131,072 uncached tokens | a median row at each length | `[ ]` best 1,099 / 626.4 / 392.1, single passes on a cycled corpus |
| G-02 | PP vs Splash | median above the paired Splash median at each of the three lengths | `[ ]` not measured; the 1043.4 row is a different artifact |
| G-03 | Sustained TG after each prompt | median above the paired Splash median at each length, one sequence | `[ ]` best 19.5 synthetic block verify, 4.1 production |
| G-04 | TG p10 of rolling 10 s windows | reported at each length; a p10 far below Splash is recorded as a miss | `[ ]` not measured |
| G-05 | TG vs Splash | median above the paired Splash median at each length | `[ ]` not measured |
| G-06 | Greedy exactness | token-identical to sequential Q4 greedy | `[~]` exact on three prompts; long sustained corpus open |
| G-07 | Q4 floor | file thresholds unchanged | `[x]` mean KL 5.296e-11, p99 3.861e-10, top-1 1.0, 0 flips |
| G-08 | QSA floor | independent reference plus long-context floor | `[ ]` `qsa_floor_passed` is false |
| G-09 | Rollback correctness | all recurrent state and the QSA ring restored, stale KV invisible | `[~]` device snapshots exist; accept-length matrix open |
| G-10 | Memory ledger | closes within 2%, no uncharged scratch | `[~]` batch scratch untracked (T04.7) |
| G-11 | Paired harness | phases reported per engine | `[ ]` does not exist (T00.1) |
| G-12 | CI | green, digests current | `[ ]` to run on the release candidate |

A valid benchmark can still miss. Record the value, keep the gate open, do not redefine the threshold.

### Current best rows

M3 Max 40c / 64 GB, pinned Q4 revision, release build:

| Workload | Result | Note |
|---|---:|---|
| PP 4K, warm | about 1,151 tok/s | coding corpus, QSA path |
| PP 8K, warm | about 1,099 tok/s | coding corpus |
| PP 32K, QSA | 626.4 tok/s | 52,314.62 ms |
| PP 128K, QSA | **392.1 tok/s** | 334.261 s, single pass, finite logits |
| PP 128K, dense | 264.3 tok/s | 495.907 s |
| TG 128K, plain decode | 11.4 tok/s | 87.49 ms/token, dense steps plan |
| TG 128K, block verify | **19.5 tok/s** | greedy-exact, 4.62 tokens/cycle |
| TG 128K, production SpecDecoder | 4.1 tok/s | real corpus, n-gram accepted 0 |

Q4 floor: mean KL 5.296e-11, p99 KL 3.861e-10, top-1 1.000000, zero far flips.

Splash reference, `unsloth` artifact with KV int8, 192 generated tokens: PP **1604.8** at 8,197 prompt tokens, **1353.6** at 28,706, **1043.4** at 113,216; TG **305.1 / 293.3 / 205.3**. Not the gate artifact (D-031).

### Where the 128K cycle goes

From the 2026-12-15 digest `1ca8251dd576ad34`, block verify, greedy-exact:

| Leg | Time |
|---|---:|
| draft | 415 ms |
| verify | 4,035 ms |
| replay | 2,068 ms |
| other | 50 ms |

Verify is 61% of the decode. Replay fell from 4,736 ms once QSA ran on replayed rows. The verify leg is the first target; then replay.

### Recorded evidence

**1.0.5 baseline** (`tests/bench/1.0.5.json`): plain greedy 92.3/99.6/100.8 tok/s; DFlash2 38.5/39.4/39.5; 1.71 accepted tokens/cycle; draft 10.0-11.5 ms, verify 17.0-17.3 ms per cycle. DFlash2 was slower than plain greedy, so it is not a demonstrated speedup.

**Batched prefill, early 1.0.6 notes:** 512 rows 473.2-496.8 tok/s; 1,024 rows 518.9-597.5; 2,048 rows 552.0 for roughly 2x scratch, so 1,024 stayed. Repeated-pattern curve: 4K 675.6, 8K 591.7, 16K 425.5, 32K 216.8. Pattern rows are shape only.

**Synthetic block verify:** depth 30, 32 rows, 210.1 tok/s; depth 60, 61 rows, 222.3; depth 126, 129 rows, 285.0 with acceptance 1.00 on the repeating prompt. Best-case probes, not gate rows on real code.

**Warm 4,096-row profile, 5,570.08 ms** (digest `4247b5b4dad4bc61`):

| Kernel | ms |
|---|---:|
| `moe_gather_q4_n128_k32d` | 2,206.54 |
| `gemm_q4_m64n128_k32d` | 1,709.74 |
| `q4_attn_decode_rows` | 944.43 |
| `q4_gdn_scan_reg` | 245.39 |
| `router_rows` | 174.61 |
| `q4_attn_qkv_rows` | 154.76 |
| `moe_act_slots` | 121.34 |
| `rmsnorm_rows` | 103.13 |
| `hyper_mix` | 83.31 |
| `moe_reduce` | 81.81 |

**Kept kernels, same-session A/B:** MoE gather 1,941.89 to 1,738-1,786 ms; GDN scan 407.16 to 241.35; MoE reduce 194.97 to 77-82; attention four-row 836-870 to 215-240 ms at 32K.

**Rejected, measured:** 32-row MoE 2,203.22; 512-thread 32-row 2,698.05; kstep-16 2,344.00; 128x128 512-thread dense 2,584.06; `moe_pad` 128 1,766.63; `PREFILL_BATCH` 2048 1,769.90; kstep-16 static 1,750.83; 8-wide K stage 1,837.39; 256-wide gather 16,250.67; assignment map in threadgroup 1,766.73; staging split over two threads 7.70 against 7.72 TFLOP/s; 128x128 two-block 20,207.20; `moe_act_slots` one threadgroup per row 153.32 and float4 150.51; 128x64 half tile 1,877.95 against 1,403.36.

**Tensor-pipe pass, 4,096 rows:** start 5,182.39 ms, `PREFILL_BATCH` 4096 4,586.45, flash attention 3,898.69, splash dense tile 3,687.45, MPP router 3,540.79, final 3,557.31 = **1,151 tok/s**. At 8,192 rows the final pass is 7,454.58-7,781.15 ms = **1,053-1,099 tok/s**. The 8K pair drifted 4.4% from a hot GPU, so quote the range.

**Vectorized staging:** MoE mean 2,257.14 to 2,091.52 (7.3%, same sign twice); pass mean 5,475.11 to 5,274.74 (3.7%, 776 tok/s warm). Dense 1,752.55 to 1,735.09 is inside the drift.

**QSA path.**
- Scorer, bitmap and 16-row attention are exact in the standalone harness to 5.0e-6. The early integrated path returned NaN; the cause was a group-mask mismatch/overflow, not the kernel math. Rows from that build are withdrawn.
- Corrected rows with the finite-logit gate: 4K 1,103.8 tok/s, 8K 1,015.2, 32K 626.4, 128K **392.1**. 4K and 8K lose 3-7% to dense; 32K is +2.5%; 128K is 1.48x over dense and 2.66x behind the non-identical 1,043.4 Splash row.
- Per-row gather audit against the tile, worst absolute difference: 1,024 rows 2.3e-6, 2,048 3.2e-6, 4,096 5.0e-6, 8,192 6.0e-6, 16,384 4.3e-6, 32,768 4.8e-6. Two processes read identical logits.
- Gather end to end, greedy-exact: 4K 41.8 tok/s, 32K 11.9, 128K 13.7; step 437 to 347 ms at 128K, a 21% gain.

**8-row expert tile:** MoE leg 33.8 to 26.3/25.2 ms; 4K 45.9, 32K 12.6, 128K 13.9 tok/s; 128K decode 9.227 s.

**Absolute-block pooling:** 4K 45.9 to 46.5, 32K 12.6 to 14.3, 128K 13.9 to **19.5**; replay 4,736 to 2,068 ms; tokens unchanged.

**Production SpecDecoder, 131,072 corpus prompt:** prefill 84,338 ms; decode 490,460 ms for 2,000 tokens = 4.1 tok/s; drafted 59,970, accepted 0. The 84,338 ms figure conflicts with the 334.261 s prefill row and is unresolved; do not quote it as a PP result. The n-gram pair seed is usually absent from the prompt, so this proposer cannot drive the model.

**Draft candidates:** base checkpoint has no MTP tensors; `oQ4e-mtp` is mixed 8/4-bit and will not load under the base scheme; DFlash2 is exact on the batch path and accepts 1.42-1.76 tokens/cycle at short context.

**Withdrawn rows, keep marked:** 32K 1,115 tok/s, 128K 1,177.9, 256K 1,132.8, 512K 690.9 tok/s. All came from the NaN QSA build. The 512K run did prove positions, block addressing and chunked prefill beyond 128K, and that the 524,288 cap is reachable.

### Acceptance protocol

**Identity.** Artifact `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c017`, direct read, affine 4-bit group 64, tokenizer from the same revision. Prompt: pinned coding/repository corpus encoding past 131,072 tokens, no cycling on any gate row. PP at exactly 8,192, 32,768 and 131,072 tokens, the shorter rows taken as prefixes of the same corpus; TG at least 16,384 tokens or 60 s after each prompt; one sequence; greedy exact argmax. Use one KV window for all three lengths, sized for prompt plus output at 128K (`ctx=262144`), so allocation cost is comparable.

**Cache and warm-up.** Primary PP must process the prompt; a prefix-cache or KV reuse hit is not prompt processing. Report cold and warm separately. Cold means a fresh process whose expert weights are not yet in the page cache; warm means the same process after a discarded pass. Warm-up passes are timed and reported, never included in steady-state tok/s. Record whether the shards were in the page cache at start.

**Repetitions.** At least three paired runs against Splash, ABBA or randomized. Report every run, median and spread. Report the rolling 10 s TG series, its p10 and the first and last 60 s means. Exclusions need a documented cause and are recorded.

**Phases.** process startup; model read/load; runtime preparation; pipeline compilation; warm-up; steady-state PP; TTFT; steady-state TG; correctness and floors; microbenchmarks.

**Metadata per record.** commit and dirty state; binary sha256; metallib digest and shader count; artifact repository, revision, per-shard hashes and tokenizer revision; device, GPU core count from the hardware, unified memory, macOS, Xcode/Metal and Rust toolchains, power mode; corpus recipe, bytes, sha256, token count; generated tokens and final absolute position; PP, TTFT and TG boundaries; cache state, warm-up and residency mode; KV and recurrent precision, QSA config, proposer/verifier settings and acceptance; memory pressure, thermal state, run order and throttling; raw timing series.

Do not commit private repositories or user code. The fixture must be redistributable or locally provisioned with a stable hash.

### Commands

These are smoke and profiling tools, not the gate harness.

```bash
# resident prefill plus greedy decode at a fixed row count
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 pass

# on a text file, explicit KV window
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 pass prompt=coding.txt ctx=262144

# per-kernel profile of one warm pass
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 131072 0 profile prompt=coding.txt

# block verify against sequential greedy
cargo run --release -p oxide-engine --example qwen4_verify -- <CKPT> 131072 200 30 check

# production speculative cycle on the corpus
cargo run --release -p oxide-engine --example qwen4_spec -- <CKPT> 131072 1 2000 30 prompt=coding.txt ctx=262144 check

# same, with the DFlash2 draft
cargo run --release -p oxide-engine --example qwen4_spec -- <CKPT> 131072 1 2000 30 prompt=coding.txt ctx=262144 draft=<DFLASH2_DIR> check

# Q4 floor, real checkpoint and Metal machine
cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture

# quality and manifest checks
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask ci
```

The gate harness does not exist yet. When it does, its exact spelling goes here: one command that runs both engines in ABBA order on one artifact path and writes raw JSON. No ambient environment-variable mode.

### Bench record shape

Append to `tests/bench/1.0.6.json`; never substitute existing rows. `null` means not measured.

```json
{
  "protocol": "2026-12-14-sweep",
  "artifact": {"repo": "mlx-community/Qwen4-35B-A3B-4bit", "revision": "8f55c0174eea7d6ee46ccaefdc1b59b219800209", "shards": [{"name": "<file>", "sha256": "<hash>"}]},
  "phases": {"startup_s": null, "load_s": null, "prepare_s": null, "pipeline_compile_s": null, "warmup_s": null},
  "contexts": [8192, 32768, 131072],
  "pp": {"prompt_tokens": null, "runs": [], "median_tps": null, "splash_median_tps": null, "ahead": null},
  "tg": {"continuation_from_pp": true, "generated_tokens": null, "final_position": null, "runs": [], "median_tps": null, "rolling_10s_p10_tps": null, "splash_median_tps": null, "ahead": null},
  "splash": {"same_artifact": null, "interleave": "ABBA", "pp_runs": [], "tg_runs": [], "artifact_revision": "<revision>"}
}
```

### Release decision

1. Run correctness tests and floors first. A performance run on an inexact path is not evidence.
2. Confirm the artifact directory and revision hash match the gate identity.
3. Run PP and TG on the same release candidate commit, binary and metallib.
4. Run the paired Splash comparison and record every phase.
5. Review raw data, diff, memory ledger and thermal trace.
6. Close a task or gate only with evidence; then update the index and changelog.
7. If a gate misses, record the miss and do not tag.
