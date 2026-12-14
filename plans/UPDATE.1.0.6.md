# Update 1.0.6 - Beat the goal benchmark

**Status:** WIP. Source semantics, QSA correctness, completion-aware timing and both goal throughput gates are open.

**Reviewed source:** `df05dde6b2ddbe0237739b143a843e67155b9358`. Later documentation commits through `53c938b8eb6de0319b6ff6852a085644ff96feca` leave the source identical. Existing Oxide commands and historical measurements below refer to `df05dde`; `goal.json` is an independent user-supplied target.

**Cross-version contract:** root [ARCHITECTURE.md](../ARCHITECTURE.md).

## Specs

### Goal

Achieve the highest sustainable Oxide PP and TG throughput, then prove 1.0.6 by beating the user-supplied [`tests/bench/goal.json`](../tests/bench/goal.json) benchmark on the same declared workload shape.

| Metric | Required Oxide workload | Gate |
|---|---|---:|
| Prompt processing (PP) | exactly 502 uncached prompt tokens | median above 1,526 tok/s |
| Token generation (TG) | exactly 9,218 generated tokens continuing directly from that PP state | median above 156 tok/s; rolling p10 reported |

`goal.json` also reports TTFT 515 ms, memory 21.6 GB and a 524,288-token context limit. TTFT and memory are operational diagnostics, not additional 1.0.6 throughput thresholds. The context limit is a capability reference, not the prompt length of the throughput runs.

A synthetic repeated-token prompt, isolated kernel rate, short speculative burst or multi-request aggregate does not satisfy the gate. Historical rows at other prompt lengths are diagnostics only.

### Target configuration

| Dimension | Required value |
|---|---|
| Model | Qwen4-35B-A3B text backbone; vision tensors ignored |
| Artifact | upstream `mlx-community/Qwen4-35B-A3B-4bit` |
| Revision | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Quantization | affine 4-bit, group 64, BF16 scales and biases, codes unchanged |
| Loading | direct read of upstream safetensors shards, one source-backed buffer per shard |
| Machine | Apple M3 Max, 40 GPU cores as reported by hardware, 64 GB unified memory |
| Goal prompt | `prompts/review-find-issues-go.md`, verified to encode as exactly 502 tokens (T00.2) |
| Goal output | exactly 9,218 tokens, greedy and token-identical to sequential Q4 decoding |
| Runtime | resident weights, release binary, one sequence, no request batching |
| GPU path | Apple9 / Metal; record macOS build and metallib digest |
| Supported ceiling | 524,288 positions; not a 1.0.6 throughput workload |

Model geometry: 40 layers as ten repetitions of three GDN layers and one QSA layer, 256 routed experts with top-8 plus a shared expert, head_dim 256, hidden 2048, vocab 248,320, PLE about 10.7 GiB, hyper-connections. QSA uses a four-token indexer block and selects up to 512 blocks. Checkpoint geometry, masks and RoPE are authoritative.

The goal record identifies the model repository but leaves reference revision, machine, quantization, cache state and timing repetitions null. Preserve those unknowns. This is a stored target comparison, not a claim of a controlled paired same-revision run.

### Artifact policy

The artifact is read-only. Codes, scales, biases, group size and layout are used as stored. Buffers containing unmodified source bytes, temporary activation/state and threadgroup/register staging must follow `ARCHITECTURE.md` section 2 and preserve independently validated source semantics. Model-lifetime converted side-channel buffers are not execution scratch. No slab, pack, conversion or re-quantization is eligible.

### Gate protocol

**Prompt.** T00.2 verifies that `prompts/review-find-issues-go.md` encodes as exactly 502 tokens with the pinned tokenizer and records the file, token IDs and hashes. If the count differs, stop and resolve the fixture explicitly. Do not cycle, pad or silently substitute another prompt.

**PP.** Process exactly those 502 uncached tokens. Reset prefix/KV state before every run. Use resident Q4 weights, a warmed release binary, warmed pipelines and warmed expert pages. Timed inside the prefill path; tokenization and checkpoint load are excluded and reported separately. Run at least three times, report every run, median and spread, and require median PP above 1,526 tok/s.

**TG.** Continue directly from each measured PP state with no restart or re-prefill. Generate exactly 9,218 tokens under the declared greedy EOS/stop policy. Include proposer, selection, target verification, acceptance, correction, rollback, replay, state maintenance, synchronization and required host/device transfers. No truncation, excluded speculative work or batching. Require median TG above 156 tok/s across at least three runs.

Report rolling 10-second TG rates, their p10, first and last 60-second means, final absolute position 9,720, acceptance statistics and any throttling. The goal record has no rolling series or p10, so do not claim a p10 comparison.

**Phases.** Record process startup, model read/load, runtime preparation, pipeline compilation, warm-up, PP, TTFT and TG separately. Split host enqueue, device execution and completion wait without losing an unambiguous end-to-end wall clock or double-charging snapshot work.

### Correctness and quality

1. Preserve Q4 affine group-64 target weights: no lower-bit fallback, lossy repack or changed scales/biases. Current model-lifetime BF16-to-F16 scale/bias buffers are an open compliance blocker (T00.6).
2. Establish source dequantization against an independent trusted reference. The existing CPU reference repeats F16 rounding and proves parity only.
3. Preserve `tests/floors/qwen4-35b-a3b.json`: `min_top1=1.0`, `max_mean_kl=1e-8`, `max_p99_kl=1e-7`, `max_far_flips=0`.
4. QSA needs an independent reference and long-context floor. Dense attention is not a reference for sparse QSA semantics.
5. Block verification stays exact greedy. Proposals may be approximate; accepted and correction tokens may not.
6. No `Typical`, `TokenV3`, relaxed acceptance or other output-changing policy on the gate path.
7. Rollback restores every recurrent component, the QSA open-block ring and logical position. Stale KV must be causally invisible.
8. A bitwise claim needs a bitwise test. Top-1 agreement alone is insufficient for numerical equivalence.
9. Charge batch, split-K, QSA, recurrent snapshot, draft and selector buffers to the memory ledger.
10. Keep a tested reference path until the replacement passes correctness and the end-to-end comparison.

### Non-goals

- Adding another target benchmark or reintroducing superseded context gates.
- Packing, converting or re-quantizing the artifact.
- Weakening correctness or floors for throughput.
- Claiming the gate from another prompt length, a synthetic burst or a kernel microbenchmark.
- A second production inference runtime.
- Unrelated models, serving features, UI work or cleanup.

### Definition of done

1. Every mandatory task is `[x]` with evidence or `[S]` with a recorded replacement.
2. Source semantics, correctness, QSA, rollback, timing, memory and CI gates pass.
3. Median Oxide PP exceeds 1,526 tok/s on exactly 502 uncached prompt tokens.
4. Median Oxide TG exceeds 156 tok/s for exactly 9,218 tokens continuing from that state, with p10 reported.
5. The goal run is token-identical to sequential Q4 greedy.
6. `tests/bench/1.0.6.json` appends raw goal runs, identity, environment, cache state, phases, acceptance and verdict without rewriting historical rows.
7. `cargo xtask ci` is green, kernel signatures/digests are current and the changelog records only measured outcomes.

A missed gate stays open. The bar in `tests/bench/goal.json` does not move after a miss.

## Decisions

### Current contract

- **D-029 - Goal workload comes from `goal.json`.** PP uses exactly 502 prompt tokens and TG exactly 9,218 generated tokens from that PP state. Other prompt lengths and the former long TG protocol are diagnostics, not 1.0.6 gates.
- **D-030 - Oxide uses the upstream MLX directory unchanged.** Read `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c017` directly. The existing `quant_buf` copies tensors and creates model-lifetime F16 scale/bias buffers from BF16 source values; that behavior is not accepted as compliant (D-035/T00.6).
- **D-032 - Version identity is inconsistent.** `Cargo.toml` says 1.0.3 while the plan and changelog say 1.0.6. No tag, version bump or release claim until the gates and metadata are reconciled.
- **D-033 - PP work is measurement-driven.** Historical 4K and 128K cost splits are not the goal workload. Profile the valid 502-token path after correctness and timing prerequisites close.
- **D-035 - Current side-channel handling is an open blocker.** `side_value` repeats the GPU path's F16 rounding, so the current floor is not independent source-semantics proof.
- **D-036 - Diagnostic rows are not optimization baselines.** A relevant failing floor, unresolved source semantics or unverified command completion prevents keep/drop decisions.
- **D-038 - `goal.json` is the only external throughput target.** PP 1,526 and TG 156 tok/s are the bars. TTFT, memory and context limit are diagnostics. Unknown reference fields stay null, and no live external-engine run is required.

### Locked constraints

| ID | Constraint |
|---|---|
| D-001 | The target is `tests/bench/goal.json`; do not move the bar after a miss |
| D-002 | Headline rows use the pinned Q4 revision on the 40-core M3 Max with 64 GB |
| D-003 | The Q4 quality contract and floor file are unchanged |
| D-004 | Implement checkpoint QSA semantics, not dense full-history attention as a substitute |
| D-005 | Extend the existing batch plan; do not build a second Qwen4 engine |
| D-006 | Greedy argmax and longest accepted prefix move to GPU; only compact metadata returns |
| D-007 | Rollback restores recurrent state and logical position; stale KV is invisible |
| D-008 | Block verification is exact greedy; rejection emits the target correction token |
| D-009 | One typed, memory-budgeted maximum block size for production and bench paths |
| D-010 | The goal prompt is natural input from `prompts/`, never a repeated synthetic pattern |
| D-011 | The development ceiling is 524,288 positions; the goal run needs 9,720 |
| D-012 | Keep the incumbent kernels unless a valid same-workload A/B disproves them |
| D-013 | Scratch, QSA state, snapshots and draft buffers belong to the memory ledger |
| D-014 | Compare proposers by accepted tokens per wall-clock second |
| D-015 | PP and TG are separate metrics; TTFT is reported separately |
| D-016 | Historical measurements stay historical; new rows are appended with identity |
| D-018 | Dispatch width is part of the kernel contract; check bounds before changing geometry |
| D-019 | Pin the goal prompt bytes and token IDs with hashes |

### Measured ceilings and dead ends

These are historical diagnostics. Do not repeat an experiment without a new hypothesis and a valid goal-workload baseline.

- Staged 4-bit GEMM reached 6.3-7.0 TFLOP/s against a 13.45 TFLOP/s pure-MMA pipe. Tested 32-row, 512-thread, kstep-16, 128x128 and wide-gather variants lost.
- Half-precision dense weights did not pay end to end. Persistent half copies remain prohibited.
- The 32-row QSA union tile lost to the incumbent 16-row tile in the old long-context shapes.
- Early QSA rows at 32K 1,115 tok/s and 128K 1,177.9 tok/s were NaN and are withdrawn. Corrected diagnostic rows were 626.4 and 392.1.
- Small-batch split-K only won for under-filled row tiles.
- Wider block verify was not cheaper in the recorded probes.
- The tested n-gram proposer accepted 0 of 59,970 drafts on the old 131K corpus.
- The base checkpoint has no `mtp.*` tensors. The mixed 8/4-bit `oQ4e-mtp` head needs a direct per-tensor reader preserving unchanged values; re-quantization is prohibited.

### Rules for this update

- Inspect the actual source and active task before changing anything.
- Every prefill change passes the finite-logit check.
- The parity set is `qwen4_floor`, `qwen4_verify ... check`, `qwen4_spec ... check` and `qwen4_logits batch 512` top-1. It does not replace T00.6, independent QSA validation, T00.4 or T02.7.
- Do not create a persistent transformed weight copy, even for an experiment.
- Append new measurements with commit, environment and cache state.
- Record misses and failed experiments without moving the target.

## Tasks

### Current state

- No valid Oxide measurement exists for the 502-token goal prompt or the 9,218-token goal continuation.
- Historical Oxide PP rows include warm 4K about 1,151 tok/s and 128K 392.1 tok/s, but they are not goal evidence.
- Historical TG includes plain short-context decode around 100 tok/s, synthetic block verify above 156 tok/s and production long-context SpecDecoder 4.1 tok/s. None is a goal row.
- The Q4 parity floor passes. Independent source side-channel semantics are unresolved and the QSA floor fails.
- Enqueue, device execution and completion waits are not yet separated, and queue completion is not fully audited.

### Open tasks

**Prompt, correctness and harness**

- [ ] **T00.2 - Goal prompt fixture.** Verify `prompts/review-find-issues-go.md` encodes as exactly 502 tokens with the pinned tokenizer. Record file bytes/sha256, token-count proof and token-IDs sha256. If the count differs, report the mismatch and resolve the fixture without cycling or hidden padding.
- [ ] **T00.6 - Source quantization semantics and loader compliance.** Audit `Qwen4Weights::load_inner`, `quant_buf`, `bf16_side_to_f16`, `side_value` and GPU equivalents. Establish independent upstream semantics, implement a compliant source-side path, add regression coverage and align documentation with actual buffers.
- [ ] **T05.1 - Correctness floors.** Keep Q4 parity green, add the independent source check from T00.6, and maintain batched-prefill, long-context QSA and block-verify floors. Resolve `qsa_floor_passed=false` before PP tuning. Prove block-verify and rollback correctness before TG tuning.
- [ ] **T00.4 - Completion-aware timing.** Split host enqueue, device execution and completion wait, retain end-to-end wall time and avoid double-charging snapshot work.
- [ ] **T02.7 - Queue completion audit.** Assert every encoded command buffer completes in batch and verify paths, with tests that expose silent non-execution.
- [ ] **T00.1 - Goal harness.** One command runs at least three uncached 502-token PP passes and 9,218-token continuations, resets prefix/KV state, records all phases and raw JSON, and compares medians with `goal.json`.
- [ ] **T00.3 - Identity capture.** Record Oxide commit/dirty state, binary and metallib hashes, artifact/tokenizer/prompt/token-ID hashes, `goal.json` sha256, settings and environment.
- [ ] **T00.5 - Thermal and memory telemetry.** Store power, thermal, process memory and Metal memory series through sustained TG.

**Performance**

- [ ] **T01.12 - Goal PP bottleneck.** After prerequisites close, profile the complete 502-token prefill across dense projections, MoE, GDN/hyper work, QSA/indexer, elementwise work, dispatch and synchronization. Form a falsifiable hypothesis and keep only full-path improvements.
- [~] **T02.1 - Verify profile on the goal path.** Reprofile draft, verify, replay and other costs on the 502-to-9,720-position workload. The old 128K split is diagnostic only.
- [ ] **T02.2 - GPU argmax per row.** Match `spec::argmax` lowest-index tie-breaking.
- [ ] **T02.3 - GPU longest-prefix accept.** Return compact accepted count, correction token and bonus state with one host-visible sync per cycle.
- [ ] **T02.4 - Bounded output transfer.** Keep per-row logits on device for the greedy fast path instead of reading `rows x vocab` floats.
- [ ] **T02.5 - One block-size contract.** Reconcile production and direct verify limits with one typed, memory-budgeted maximum.
- [ ] **T02.6 - Rollback semantics and latency.** Cover accept lengths 0, 1, middle, block-1 and full; prove stale KV is invisible and measure completed restore/replay.
- [ ] **T03.3 - GPU top-k selector.** Remove the seven-row full-vocabulary host readback from `Dflash2Draft::stage`; keep a CPU reference test.
- [ ] **T03.4 - Proposer comparison.** Compare eligible unchanged proposers by accepted tokens per wall-clock second on the goal prompt. Record proposer artifact hashes; no re-quantized head.
- [ ] **T03.5 - Hybrid proposer contract.** Verify one candidate path per cycle or a real tree; never pass competing proposals as a sequential draft chain.

**Evidence and release**

- [ ] **T04.7 - Scratch reuse and ledger.** Charge and reuse batch, split-K and QSA scratch; expose real per-plan bytes and refuse over-budget plans.
- [ ] **T05.2 - Kernel manifest.** Keep signatures and `kernels.lock` current and run digest checks.
- [ ] **T05.3 - Bench artifact.** Append raw goal PP/TG runs, goal-file identity and honest verdicts to `tests/bench/1.0.6.json` without rewriting historical rows.
- [ ] **T05.4 - CI and soak.** Run fmt, clippy, workspace tests, `cargo xtask ci`, memory/lease checks and the goal TG soak.
- [ ] **T05.5 - Release review.** Review diff, artifacts, model hashes and all gates; tag only after every mandatory gate passes.

### Done

- [x] **T00.7** User-supplied `tests/bench/goal.json` registered as the sole external PP/TG target (D-038).
- [x] **T01.1** Batched Q4 dense projections with deterministic split-K.
- [x] **T01.2** Row-batched GDN, hyper and grouped MoE.
- [x] **T01.3** Indexer config and tensors parsed with shape checks.
- [x] **T01.4** CPU QSA reference with unit tests.
- [x] **T01.5** Metal indexer, scoring and radix selection parity against that reference.
- [x] **T01.6** Selected-KV attention tiles.
- [x] **T01.7** Absolute-block pooling with the QSA open ring snapshotted.
- [x] **T01.8** QSA NaN defect fixed and finite-logit check added.
- [x] **T01.9** Per-row QSA gather for narrow chunks, audited against the tile.
- [x] **T03.1** DFlash2 tap capture on the batch path.
- [x] **T03.2** Real block-verify acceptance on historical probes, greedy-exact.
- [x] **T04.1** Shared-stage dense tile and fragment-order staging.
- [x] **T04.2** Grouped MoE gather and vectorized reduce.
- [x] **T04.3** GDN scan with state in registers, bit-equal order.
- [x] **T04.4** FP32 tensor-pipe attention.

### Superseded scope

- [S] Pre-goal throughput targets, context gates and extended TG protocols. The current workload and bars come only from `goal.json` (D-029/D-038).
- [S] Live external-engine feasibility and paired-harness prerequisites. `goal.json` is the target.
- [S] Long-context tasks T01.10, T01.11, T04.5, T04.6 and T04.8 as 1.0.6 requirements. Their measurements remain diagnostics for later updates.
- [S] Slab-only runtime and any converted or re-quantized model path.

### Blockers

- Goal prompt token count and IDs are not yet verified (T00.2).
- Independent source-quantization semantics and loader compliance are unresolved (T00.6).
- QSA correctness is open and `qsa_floor_passed` is false.
- Completion-aware timing and queue audit are open (T00.4/T02.7).
- The goal harness does not exist and no valid goal medians exist.
- Batch scratch is not fully charged to the ledger.
- Version identity is inconsistent (D-032).

## Validation

### Gate status

| ID | Metric | Required | Status |
|---|---|---|---|
| G-01 | Goal PP workload | valid medians on exactly 502 uncached tokens | `[ ]` not measured |
| G-02 | PP target | median above 1,526 tok/s | `[ ]` not measured |
| G-03 | Goal TG workload | exactly 9,218 tokens from each PP state, one sequence | `[ ]` not measured |
| G-04 | TG rolling p10 | reported; target p10 unknown | `[ ]` not measured |
| G-05 | TG target | median above 156 tok/s | `[ ]` not measured |
| G-06 | Greedy exactness | token-identical to sequential Q4 greedy on goal run | `[ ]` not measured |
| G-07 | Q4 parity floor | existing thresholds unchanged | `[x]` mean KL 5.296e-11, p99 3.861e-10, top-1 1.0, 0 flips |
| G-08 | QSA floor | independent reference plus long-context floor | `[ ]` failing |
| G-09 | Rollback correctness | full accept-length matrix and stale-KV checks | `[~]` incomplete |
| G-10 | Memory ledger | closes within 2%, no uncharged scratch | `[~]` incomplete |
| G-11 | Goal harness | raw phases and medians recorded | `[ ]` does not exist |
| G-12 | CI | green, digests current | `[ ]` release candidate not run |
| G-13 | Source semantics and loader | independent validation and artifact-policy compliance | `[ ]` unresolved |
| G-14 | Goal identity | `goal.json` values and hash recorded | `[x]` registered; sha256 `3dcf04ab74f560c72c153cf1026d1b19749a21fd8cb6ed7c006c38667942f279` |
| G-15 | Completion-aware timing | queue audit plus enqueue/device/wait/wall split | `[ ]` unresolved |

### Historical Oxide diagnostics

These rows are retained as measurements, not goal evidence:

| Workload | Result |
|---|---:|
| PP 4K warm | about 1,151 tok/s |
| PP 8K warm | about 1,099 tok/s |
| PP 32K QSA | 626.4 tok/s |
| PP 128K QSA | 392.1 tok/s, single pass |
| PP 128K dense | 264.3 tok/s |
| TG 128K plain | 11.4 tok/s |
| TG 128K block verify | 19.5 tok/s |
| TG 128K production SpecDecoder | 4.1 tok/s |

Q4 parity floor: mean KL 5.296e-11, p99 KL 3.861e-10, top-1 1.000000, zero far flips.

### Recorded evidence

- **1.0.5 baseline:** plain greedy 92.3/99.6/100.8 tok/s; DFlash2 38.5/39.4/39.5; 1.71 accepted tokens/cycle. DFlash2 was slower than plain greedy.
- **Early batched prefill:** 512 rows 473.2-496.8 tok/s; 1,024 rows 518.9-597.5; 2,048 rows 552.0. Repeated-pattern rows are shape only.
- **Synthetic block verify:** depth 30, 32 rows, 210.1 tok/s; depth 60, 61 rows, 222.3; depth 126, 129 rows, 285.0 with acceptance 1.00. These are best-case probes.
- **Warm 4,096-row profile:** 5,570.08 ms. MoE gather 2,206.54 ms, dense GEMM 1,709.74, attention 944.43, GDN scan 245.39, router 174.61, QKV 154.76, activation 121.34, norm 103.13, hyper 83.31, reduce 81.81.
- **Kept historical A/Bs:** MoE gather 1,941.89 to 1,738-1,786 ms; GDN scan 407.16 to 241.35; MoE reduce 194.97 to 77-82; attention four-row 836-870 to 215-240 ms at 32K.
- **Rejected historical experiments:** 32-row MoE 2,203.22 ms; 512-thread 32-row 2,698.05; kstep-16 2,344.00; 128x128 dense 2,584.06; 256-wide gather 16,250.67; 128x128 two-block 20,207.20; 128x64 half tile 1,877.95 against 1,403.36.
- **QSA diagnostics:** corrected 4K 1,103.8 tok/s, 8K 1,015.2, 32K 626.4, 128K 392.1. NaN rows at 32K 1,115, 128K 1,177.9, 256K 1,132.8 and 512K 690.9 are withdrawn.
- **Old 128K verify split:** draft 415 ms, verify 4,035 ms, replay 2,068 ms, other 50 ms. Reprofile on the goal path.
- **Production SpecDecoder old corpus:** decode 490,460 ms for 2,000 tokens, 4.1 tok/s, drafted 59,970, accepted 0. Its 84,338 ms prefill conflicts with another 334.261 s diagnostic and must not be quoted as a PP result.
- **Legacy external-engine measurements:** PP 1,604.8 / 1,353.6 / 1,043.4 tok/s and TG 305.1 / 293.3 / 205.3 tok/s on a different artifact, KV precision and prompt lengths. Retained only as old measurements; they are not `goal.json`.

### Acceptance protocol

**Identity.** Record the `goal.json` path and sha256, Oxide commit/dirty state, binary/metallib hashes, pinned artifact/tokenizer revisions and per-shard hashes, goal prompt file/token-ID hashes, device and toolchain environment.

**Cache and warm-up.** Reset prefix/KV state before every PP run and record verification. Keep only permitted warmed weights and pipelines. Report cold and warm operational phases separately, never blending them into steady-state throughput.

**Repetitions.** At least three Oxide runs. Report every run, median and spread, rolling 10-second TG series, p10, first/last 60-second means and final position 9,720. Record exclusions and their causes.

**Phases.** Startup, load, preparation, pipeline compilation, warm-up, PP, TTFT, TG, correctness and microbenchmarks. For device work, record enqueue, execution, completion wait and end-to-end wall time without double-counting.

### Commands

These are smoke and profiling tools, not the goal harness:

```bash
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 502 0 pass prompt=prompts/review-find-issues-go.md
cargo run --release -p oxide-engine --example qwen4_pp -- <CKPT> 502 0 profile prompt=prompts/review-find-issues-go.md
cargo run --release -p oxide-engine --example qwen4_verify -- <CKPT> 502 200 30 check
cargo run --release -p oxide-engine --example qwen4_spec -- <CKPT> 502 1 9218 30 prompt=prompts/review-find-issues-go.md check
cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask ci
```

The goal harness does not exist yet. Add its exact one-command spelling when T00.1 lands. The Q4 floor command checks parity against the current CPU reference and does not close T00.6.

### Goal bench record shape

Append a `goal_benchmark` object to `tests/bench/1.0.6.json`. Keep all historical top-level rows unchanged. `null` means not measured.

```json
{
  "protocol": "2026-12-15-goal-v1",
  "goal": {
    "path": "tests/bench/goal.json",
    "sha256": "3dcf04ab74f560c72c153cf1026d1b19749a21fd8cb6ed7c006c38667942f279",
    "prompt_tokens": 502,
    "generated_tokens": 9218,
    "pp_tps": 1526.0,
    "tg_tps": 156.0,
    "ttft_ms": 515.0,
    "memory_gb": 21.6
  },
  "oxide": {"commit": "<hash>", "dirty": null, "binary_sha256": "<hash>", "metallib_digest": "<digest>", "settings": {}},
  "prompt": {"path": "prompts/review-find-issues-go.md", "sha256": "<hash>", "token_ids_sha256": "<hash>", "token_count": 502},
  "eligibility": {"source_semantics_passed": null, "qsa_floor_passed": null, "correctness_passed": null, "completion_timing_valid": null},
  "runs": [
    {
      "run_id": 0,
      "cache_reset_before_pp": {"performed": null, "verified": null, "method": null},
      "phases": {"startup_s": null, "load_s": null, "prepare_s": null, "pipeline_compile_s": null, "warmup_s": null, "ttft_s": null},
      "pp": {"prompt_tokens": 502, "wall_s": null, "tps": null, "host_enqueue_s": null, "device_s": null, "completion_wait_s": null},
      "tg": {"continuation_from_pp": true, "generated_tokens": 9218, "wall_s": null, "tps": null, "final_position": 9720, "host_enqueue_s": null, "device_s": null, "completion_wait_s": null, "rolling_10s_tps": [], "rolling_10s_p10_tps": null, "first_60s_tps": null, "last_60s_tps": null},
      "acceptance": {},
      "logs": []
    }
  ],
  "summary": {
    "pp": {"median_tps": null, "spread_tps": [], "goal_tps": 1526.0, "ahead": null},
    "tg": {"median_tps": null, "spread_tps": [], "rolling_10s_p10_tps": null, "goal_tps": 156.0, "ahead": null}
  }
}
```

Set `ahead` only when every eligibility field is true and the complete protocol is present.

### Release decision

1. Close source semantics, relevant correctness floors and completion-aware timing.
2. Verify the goal file, prompt token IDs, artifact and Oxide identity.
3. Run the goal harness on one release candidate and record every phase and cache reset.
4. Review raw data, diff, memory ledger and thermal trace.
5. Close tasks only with evidence. If a gate misses, record it and do not tag.
