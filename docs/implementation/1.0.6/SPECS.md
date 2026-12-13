# 1.0.6 — Qwen4-35B-A3B Q4: high-throughput prefill and sustained exact decode

**Status:** in progress · performance gates open  
**Reviewed repository commit:** `215017c4262f7bef7365b66cbf62135637bd7fd9`  
**Previous version:** [1.0.5](../1.0.5/SPECS.md) · [Implementation index](../README.md) · [Cross-version architecture](../../../ARCHITECTURE.md)

## 1. Purpose

Complete the Qwen4-35B-A3B 4-bit execution path so it delivers approximately **1,500 prompt-processing tokens/s (PP)** and **250 generated tokens/s (TG) sustained** on the canonical M3 Max 64 GB machine, without changing the target model's Q4 weight quality or weakening exact greedy output correctness.

This update is not complete when the kernels compile, when the block verifier reaches 250 tok/s on a synthetic repeated-token prompt, or when one short benchmark produces a peak result. Both throughput gates are end-to-end release requirements under the protocols in `VALIDATION.md`.

## 2. Scope and target configuration

| Dimension | Required configuration |
|---|---|
| Model | Qwen4-35B-A3B text model |
| Checkpoint revision | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Target weights | Affine Q4, group size 64; preserve codes, scales and biases |
| Canonical machine | Apple M3 Max, 16-core GPU, 64 GB unified memory |
| GPU path | Apple9 / Metal path; record exact macOS build and metallib digest |
| Runtime path | Resident target weights for headline benchmarks; report streamed mode separately |
| Sequence count | One active sequence; no request batching or aggregate throughput |
| Output semantics | Greedy Q4 target output, exact token-for-token equivalence with sequential greedy |

The official model architecture is 40 layers arranged as ten repetitions of three GDN layers followed by one QSA layer, with 256 routed experts, top-8 routing and a shared expert. QSA uses a four-token indexer block and selects up to 512 blocks (up to 2,048 source tokens) per query. Implement and validate the checkpoint's actual indexer configuration and masks; ordinary full-history attention is not an acceptable substitute.

## 3. Performance objectives and gates

### 3.1 Prompt processing (PP)

**Objective:** 1,500 tokens/s.  
**Release floor:** at least **1,350 tokens/s** (90% of the objective) on the primary benchmark.  
**Stretch:** median of the primary runs reaches or exceeds 1,500 tokens/s.

Primary PP measurement:

- 4,096-token real coding/repository prompt corpus.
- Resident Q4 group-64 weights, release binary, warm model/pipelines, no prompt-cache hit.
- Measure token processing inside the model prefill path. Exclude checkpoint load and tokenizer time; report TTFT separately.
- Three independent ABBA interleaved candidate/control repetitions. Record raw times and compute per-run TPS and median.
- All three candidate runs must be at least 1,350 tok/s; the median target is 1,500 tok/s.

Also report a PP curve at 512, 1,024, 4,096, 8,192, 16,384, 32,768 and 131,072 tokens where the harness and memory budget permit. The 1,500 objective is explicitly the 4K primary result; do not imply that the same rate applies at 32K or 128K. Long-context PP is reported by actual prompt length and context position.

### 3.2 Sustained token generation (TG)

**Objective and release gate:** at least **250 generated tokens/s sustained**.

Primary TG acceptance run:

- A real coding/repository prompt of exactly 131,072 tokens.
- Generate at least 75,000 tokens after the prompt, so the sequence passes 128K context and reaches at least 206,072 tokens.
- At least five measured minutes after warm-up; generation itself must account for at least 75,000 output tokens.
- One sequence, pinned release binary and pinned Q4 checkpoint; no request batching, prompt-cache replay, output truncation or excluded speculative work.
- TG time includes proposer, selector, target block verification, acceptance, correction, rollback/replay, synchronization and host overhead. Prefill/TTFT is reported separately.
- Three independent runs interleaved with the plain-greedy control under the same benchmark protocol.

Acceptance conditions:

- Median sustained TG across the three candidate runs is at least 250 tok/s, and no candidate run is below 237.5 tok/s.
- p10 of rolling 10-second decode windows is at least 225 tok/s.
- Final-minute mean is at least 95% of the first measured minute's mean.
- Report every window, the complete decode-rate time series, acceptance length by prompt class, actual context positions and per-cycle phase times.
- The generated stream is exactly identical to sequential Q4 greedy for the correctness corpus. A faster non-exact verifier is not an acceptable result.

The current context policy caps execution at 128K. The required TG run exceeds that cap. Implement the checkpoint's official context/RoPE handling and dynamic memory planning so the test can run beyond 206K; do not fake a 128K context by allocating 128K and starting decode from a short prompt. The model's published maximum is 1,048,576 tokens, but the effective limit must come from validated checkpoint configuration and supported scaling semantics, not an unconditional hard-coded override.

## 4. Correctness and quality requirements

1. Preserve Q4 affine group-64 target weights. No 2-bit or other lower-bit target fallback, no lossy repack, and no changed scales/biases to meet throughput.
2. Preserve `tests/floors/qwen4-35b-a3b.json` thresholds: `min_top1=1.0`, `max_mean_kl=1e-8`, `max_p99_kl=1e-7`, `max_far_flips=0`.
3. Any new QSA path must have an independent reference implementation and a long-context floor. The current dense attention reference cannot validate sparse QSA semantics.
4. Block verification is exact greedy verification: each emitted token equals the target's sequential greedy argmax. Proposals may be approximate; accepted output and correction tokens may not be.
5. Do not enable `Typical`, `TokenV3`, relaxed acceptance or any other distribution-changing policy for the 250 tok/s claim.
6. Recurrent rollback restores every GDN convolution state, GDN recurrent state, PLE state, PLE token history/segment and logical position. Stale KV rows beyond the restored logical position must not be visible to subsequent queries.
7. A bitwise-equality claim requires bitwise tests. A small max error or matching top-1 alone is not proof of bitwise equality.
8. Scratch, snapshots, QSA indexer/selected-KV buffers, draft weights, selector state and temporary output buffers must be included in the memory ledger.
9. Keep a tested reference path. Do not delete the incumbent implementation before the new path has passed correctness and benchmark comparison.

## 5. Functional requirements

### F-01 — Q4 batched prefill

Complete the current resident batched prefill path using the existing chunk-plan architecture. Keep deterministic split-K reduction, grouped MoE and row-batched GDN/attention operations. Profile the complete path and optimize the dominant cost, not only isolated microbenchmarks.

### F-02 — QSA architecture correctness

Parse the official indexer geometry and all indexer tensors; include them in the checkpoint fingerprint and memory accounting. Implement four-token block compression, scoring, deterministic top-512 selection, selected K/V gathering and causal current-block handling. Reject unsupported geometry rather than silently using dense attention.

### F-03 — Context beyond 128K

Use official Qwen4 context/RoPE semantics and dynamically allocate KV, indexer and scratch structures for requested context. The 1.0.6 long-context TG benchmark must operate beyond 206K actual sequence position. 1M is the model maximum, not the default allocation.

### F-04 — Batched target block verification

Use one batched target forward for multiple candidate rows, returning the predictions needed for acceptance. Reuse existing batch plans and small-M kernels where appropriate. Avoid a second independent target engine.

### F-05 — Device-side acceptance

Move per-row target argmax and longest accepted-prefix selection to GPU. Copy only compact acceptance/correction data to the host. Do not materialize `rows × vocab` float logits on the host for the greedy block-verify fast path.

### F-06 — Recurrent rollback

Use device-side recurrent snapshots. Keep snapshot/restore and verification ordering explicit, preserve logical position and PLE history/segment, and avoid copying the full KV cache. Demonstrate rollback below 0.5 ms/cycle using GPU-completion-aware timing.

### F-07 — Proposer and selector quality

Audit DFlash2 tap locations/shift against its reference recipe. Compare unary, lattice and top-k margin selection on real prose, code and repository prompts. Move vocabulary top-k (and feasible selector stages) to GPU to avoid the current seven-row full-vocabulary host readback. Evaluate the latest official Qwen4 MTP head only as a measured alternative; pin its revision and compare it to DFlash2 and n-gram.

### F-08 — Candidate selection

A hybrid proposer must select one candidate path per cycle or represent a real verification tree. It must not return independent proposals as sequential `Draft` values when the decoder interprets those values as a continuation. Record which proposer wins by prompt class and the resulting end-to-end TPS.

### F-09 — Q4 weight reuse

Reuse target Q4 weights across verification rows. Route each row independently, construct the selected-expert union for the block, and batch expert work only when measurements show a net benefit. Preserve deterministic reductions and group-64 dequantization.

### F-10 — Memory ledger and release evidence

Charge the approximately 400 MB batch scratch currently associated with 1,024-row prefill plans and all additional verification/QSA buffers. Write a pinned `tests/bench/1.0.6.json`, extend model/QSA/spec floors, update shader signatures and digests, and record release notes.

## 6. Non-goals

- Changing the Qwen4 target to 6-bit/8-bit or a lower-quality weight representation; those remain separate 1.0.7/1.0.8 updates.
- Weakening any existing numerical floor.
- Using synthetic repeated-token input as the headline PP/TG benchmark.
- Claiming 250 tok/s from a short block-verify pass, a best-case proposer, a single burst, a speculative-only microbenchmark or multi-sequence throughput.
- Introducing a second inference runtime or changing the frozen slab format without a separately approved format decision.
- Unrelated model families, serving features, UI work or cleanup.

## 7. Definition of Done

1. Every mandatory task in `TASKS.md` is `[x]` with evidence.
2. All correctness, QSA, state rollback, floor, memory and CI gates in `VALIDATION.md` pass.
3. PP is at least 1,350 tok/s on all three primary candidate runs; 1,500 tok/s is the target median.
4. TG meets the sustained 250 tok/s acceptance protocol across the three runs.
5. `tests/bench/1.0.6.json` records raw runs, machine/build/model identity, thermal/cache state, PP/TG curves, effective bandwidth, acceptance statistics and phase breakdowns.
6. No existing supported model path regresses its quality floor or memory safety invariants.
7. `cargo xtask ci` is green, kernel signatures/digests are current, changelog is updated and the release tag is created only after all gates pass.

A missed gate stays `[ ]` or `[!]` and is reported with the measured result. Do not redefine the threshold after seeing a miss.
