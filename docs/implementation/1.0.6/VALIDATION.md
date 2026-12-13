# 1.0.6 — Validation and benchmark record

**Status:** release gates open  
**Reviewed repository commit:** `215017c4262f7bef7365b66cbf62135637bd7fd9`  
[Specs](SPECS.md) · [Tasks](TASKS.md) · [Decisions](DECISIONS.md)

This file separates previously recorded measurements from the new release acceptance protocol. The existing numbers are useful baselines, but they do not prove the revised 1,500 PP / 250 TG gates.

## 1. Existing measurements (historical; not release acceptance)

### 1.1 Q4 single-token and DFlash2 baseline — 1.0.5

From `tests/bench/1.0.5.json`, pinned Qwen4-35B-A3B Q4 group-64 on Apple M3 Max 16-core GPU / 64 GB:

| Metric | Recorded values |
|---|---:|
| Plain greedy TG | 92.3, 99.6, 100.8 tok/s |
| DFlash2 TG | 38.5, 39.4, 39.5 tok/s |
| DFlash2 accepted tokens/cycle | 1.71 each run |
| DFlash2 draft time/cycle | 11.5, 10.0, 10.0 ms |
| DFlash2 verify time/cycle | 17.0, 17.3, 17.3 ms |
| Draft + selector detail | approximately 4.5 ms block and 4.5 ms selector on the recorded keeper |
| Sequence equivalence | true for the recorded prompts |

DFlash2 at 38.5–39.5 tok/s was slower than plain greedy in that benchmark. It is not a demonstrated speedup yet.

### 1.2 Batched prefill — existing 1.0.6 notes

The existing `docs/implementation/1.0.6/VALIDATION.md` records:

| Workload / path | Recorded PP | Notes |
|---|---:|---|
| 1.0.5 baseline, 512 tokens | 83.8 tok/s | 6.106 s |
| Batched 512-row chunk | 473.2–496.8 tok/s | cold/back-to-back runs |
| Batched 1,024-row chunk | 518.9 and 597.5 tok/s | current recorded keeper chunk size |
| Batched 2,048-row chunk | 552.0 tok/s | approximately 2% gain for roughly 2× scratch; 1,024 rows retained |
| 4,096 context | 675.6 tok/s | recorded repeated-pattern prompt |
| 8,192 context | 591.7 tok/s | repeated-pattern prompt |
| 16,384 context | 425.5 tok/s | repeated-pattern prompt |
| 32,768 context | 216.8 tok/s | repeated-pattern prompt |

The 1,024-row plan has approximately 400 MB chunk scratch in the existing plan analysis; its accounting in `model plan` remains open. A three-stage prefetch variant was measured slower than the two-stage kernel. The current 64×128 Q4 GEMM tile and grouped MoE variants should be treated as incumbents, not as unmeasured assumptions.

### 1.3 Block verification — existing synthetic results

The existing example `qwen4_verify` builds an n-gram table from a short repeated token pattern. The old validation records:

| Verify depth | Rows | Recorded rate |
|---:|---:|---:|
| 30 | 32 | 210.1 tok/s |
| 60 | 61 | 222.3 tok/s |
| 126 | 129 | 285.0 tok/s |

The depth-126 result had acceptance 1.00 on the repeating prompt. It is a useful best-case probe, not proof of 250 tok/s on realistic code/repository prompts. It calls lower-level model methods directly; `SpecDecoder::run_block` currently enforces a 64-row limit. The current example also returns the complete per-row logits to host memory. These distinctions must be explicit in new results.

### 1.4 Numerical floor

`tests/floors/qwen4-35b-a3b.json` currently records mean KL `7.953e-11`, p99 KL `5.64e-10`, NLL delta `-9.809e-7`, zero top-1 flips and 24 records. Gate thresholds are:

- min top-1 agreement: 1.0
- max mean KL: `1e-8`
- max p99 KL: `1e-7`
- max far flips: 0

The current file is driven through one-token `model.forward()` and therefore does not arbitrate batched prefill/QSA semantics. Do not treat it as sufficient coverage for the new batched path.

### 1.5 Measurements from the 2026-12-13 implementation pass

Recorded against `kernels.lock` digest `4247b5b4dad4bc61` (20 shaders, 490869-byte
metallib), release examples, Apple M3 Max with a 40-core GPU (docs still say 16-core; the
hardware reports 40 cores and that is what the numbers come from), 64 GB.

`qwen4_pp` gained `prompt=<file>` during this pass: it encodes a text file with the
checkpoint tokenizer and cycles the ids to the requested row count, so PP can finally be
measured on code instead of the repeated eight-token pattern. The corpus is built from the
repository itself and pinned by hash:

```
cat crates/oxide-engine/src/qwen4_gpu/batch.rs crates/oxide-engine/src/qwen4.rs \
    crates/oxide-engine/src/qwen4_gpu.rs metal/gemm/gemm_q4.metal > coding.txt
```

337,819 bytes, sha256 `2942cd431ec6d53dd5e5379f86fc68f9dadebb44a8ecc1af6b02edb76258ba18`,
4096 tokens after encode and cycle.

`./target/release/examples/qwen4_pp <ckpt> 4096 8 prompt=coding.txt`, three independent
processes, no other GPU work running:

| run | prefill | PP | decode | last token |
|-----|---------|----|--------|------------|
| 1 | 15.564 s | 263.2 tok/s | 63.4 tok/s | 309 |
| 2 | 13.440 s | 304.8 tok/s | 62.8 tok/s | 309 |
| 3 | 14.808 s | 276.6 tok/s | 60.5 tok/s | 309 |
| 4 | 15.356 s | 266.7 tok/s | 63.0 tok/s | 309 |
| 5 | 11.853 s | 345.6 tok/s | 66.8 tok/s | 309 |
| 6 | 14.705 s | 278.6 tok/s | 64.0 tok/s | 309 |

Runs 4 to 6 repeated the measurement after the example was rebuilt with an equivalent
`if let` shape over the same argument handling. The spread across all six is 263.2 to 345.6
tok/s and comes from how much of the expert weight set a fresh process pages in, not from the
kernel path, which is why six runs are recorded rather than the best three.

Median 278.6 tok/s, 21% of the 1350 floor. These are cold runs and the cold penalty is
content-dependent: a broad-routing prompt reads about 12 GB of expert weights that the
pattern prompt never touches, and a fresh process pays to page them in. The same process
reads `profile all` at 5570.08 ms on its second pass, 735 tok/s, so both states are real and
both are recorded. The same binary on the repeated pattern reads 711 tok/s cold and 5213.50
ms warm (786 tok/s), which is how much the old prompt flattered prefill: 2.6x cold, 7% warm.

Warm pass, 4096 rows, `profile all`:

| kernel | ms | note |
|--------|----|------|
| `moe_gather_q4_n128_k32d` | 2206.54 | 30 layers, pad 64 against a count near 32 |
| `gemm_q4_m64n128_k32d` | 1709.74 | 6.3 TFLOP/s against a 13.45 TFLOP/s pure-MMA pipe |
| `q4_attn_decode_rows` | 944.43 | 10 full-attention layers, dense history |
| `q4_gdn_scan_reg` | 245.39 | 128x128 state held in registers |
| `router_rows` | 174.61 | 256x2048 fp32, one thread per expert |
| `q4_attn_qkv_rows` | 154.76 | 10 layers |
| `moe_act_slots` | 121.34 | silu and gate over 8192 slot rows |
| `rmsnorm_rows` | 103.13 | 81 dispatches |
| `hyper_mix` | 83.31 | 4 copies per layer |
| `moe_reduce` | 81.81 | float4, 512 threads |
| rest | under 70 each | 18 kernels |

Kept kernels, each with a same-session A/B, floor passing, `qwen4_verify ... check`
`match=true`, `qwen4_spec ... check` 252/252 accepted, `qwen4_logits batch 16` unchanged at
`220 14.831436`:

| kernel | change | before | after |
|--------|--------|--------|-------|
| `moe_gather_q4_n128_k32d` | double-buffered 64x128 tile, 24704 B dynamic threadgroup memory | 1941.89 ms | 1738-1786 ms |
| `q4_gdn_scan_reg` | state in registers, one write-back per chunk | 407.16 ms | 241.35 ms |
| `moe_reduce` | float4 accumulator, 512 threads, dead routed store dropped | 194.97 ms | 77-82 ms |
| `q4_attn_decode_rows` | four rows per threadgroup, one key/value read per position | 836-870 ms at 32k | 215-240 ms at 32k |

Rejected, measured against the same warm profile:

| variant | ms | verdict |
|---------|----|---------|
| 32-row MoE tile, single buffered | 2203.22 | half the rows per weight stage |
| 32-row MoE tile, 512 threads, dynamic tile | 2698.05 | one threadgroup per SM, all warps stall on each barrier |
| 32-row MoE tile, kstep 16, double buffered | 2344.00 | buffering did not rescue the narrow tile |
| `moe_pad` 128 for wide rows | 1766.63 | padding rows are never read back |
| `PREFILL_BATCH` 2048 | 1769.90 | no gain for 4x the scalar scratch |
| dense 64x128 at kstep 16, static tile | 1750.83 | same tile without double buffering |
| dense 128x128, 512 threads, dynamic tile | 2584.06 | occupancy loss beats the wider tile |
| `moe_act_slots`, one threadgroup per row | 153.32 | worse than 128.47 |
| `moe_act_slots`, float4 per slot | 150.51 | worse than 128.48 |

The MMA density of a staged tile is `M*N/(M+N)`: 64x128 gives 42.7 and 32x128 gives 25.6, so
a narrower tile needs more staging work per flop and cannot win here. The wider direction
needs more than 8 warps to keep the tile fed, and 512-thread threadgroups with about 16 KB of
threadgroup memory drop to one resident threadgroup on this part. 256 threads over 64x128 with
24704 B of dynamic threadgroup memory is where the two curves cross, for dense and for MoE.

One regression was found and fixed during this pass: sixteen dispatches in
`crates/oxide-engine/src/qwen4_gpu/batch.rs` had been widened from `[256, 1, 1]` to
`[512, 1, 1]` without a matching kernel change, so the scatter and prefix path corrupted
routing. It presented as a 9x too-fast MoE and `last_token=248319` in `qwen4_pp` while
`qwen4_logits`, `qwen4_verify` and `qwen4_spec` all still read correctly. Only `moe_reduce`
legitimately runs 512 threads now.

The TG protocol cannot be executed yet: it needs 206,072 logical positions and `MAX_CONTEXT`
is 131,072 (`crates/oxide-engine/src/qwen4.rs:1975`), clamped in `Qwen4Gpu::new`, so the run
aborts at the 128K boundary. Plain decode on the corpus reads 60 to 63 tok/s and block verify
reads 210 to 285 tok/s on the oracle-style prompt, both far from 250.

## 2. Required benchmark harness

The current examples are starting points, not the final acceptance harness. `qwen4_pp` and `qwen4_verify` generate repeated token patterns; implement the coding/repository corpus and reproducible benchmark driver in T00 before reporting new release numbers.

### 2.1 Metadata required in every record

- Git commit, release binary hash, Metal library digest and Rust toolchain.
- Machine identifier, M3 Max GPU core count, unified memory, macOS build and Xcode version.
- Model ID and checkpoint revision, quant format/group, code-path ID and resident/streamed path.
- Corpus ID/hash, tokenizer identity, prompt token count, decode token count and actual context positions reached.
- Warm-up policy, cache state, memory pressure, power/thermal state and run order.
- Raw per-run elapsed time and derived TPS, TTFT, PP, TG, GPU time, host encode/wait and memory metrics.
- Per-kernel/per-family timing, dispatch counts, effective model-plan GB/s and actual active bytes/token.
- Speculative acceptance distribution, tokens/cycle, proposer winner, draft/selector/verify/accept/rollback/replay timings.
- Rolling 10-second decode-rate samples and first/final-minute means for the sustained TG run.

Do not commit private repository prompts or private user code. The benchmark fixture must be redistributable or locally provisioned; record a stable hash and setup instructions.

### 2.2 PP protocol

Primary: exactly 4,096 tokens from the coding/repository corpus, release binary, resident Q4 group-64, no prompt-cache hit, warm pipelines/model, checkpoint load and tokenization excluded. Measure `model.prefill()` wall time and report TTFT separately.

Run three independent ABBA interleaved candidate/control repetitions. Save all raw times. All three candidate runs must be ≥1,350 tok/s; the median objective is 1,500 tok/s. The stretch result is median ≥1,500. Also collect the context curve at 512, 1,024, 4,096, 8,192, 16,384, 32,768 and 131,072 where feasible; these rates are separate rows, not combined.

### 2.3 Sustained TG protocol

Primary: prefill exactly 131,072 tokens from a real coding/repository corpus; then generate at least 75,000 tokens, reaching at least 206,072 sequence positions. Measured generation must last at least five minutes after warm-up. If 75,000 tokens take longer than five minutes, measure the full 75,000; do not stop at five minutes with fewer tokens.

Run three independent candidate/control interleaved comparisons. One sequence only. Include complete end-to-end speculative overhead. Candidate acceptance requires median TG ≥250 tok/s, no candidate run below 237.5 tok/s, p10 rolling 10-second window ≥225 tok/s, and final-minute mean ≥95% of first-minute mean.

The test cannot run until context/RoPE and dynamic memory planning correctly support the required sequence length. Use official Qwen4 context semantics; never fake the position by allocating a 128K buffer and decoding from a shorter prompt.

## 3. Commands

### 3.1 Existing commands (already present in repository)

```bash
# Current resident PP/greedy decode smoke benchmark (repeated-pattern prompt today).
cargo run --release -p oxide-engine --example qwen4_pp -- <TARGET_CHECKPOINT> 4096 64

# Current low-level block-verify example; check compares its output with sequential greedy.
# Its prompt source is synthetic today; it is not the final release benchmark.
cargo run --release -p oxide-engine --example qwen4_verify -- <TARGET_CHECKPOINT> 128 200 30 check

# Existing target Q4 floor; ignored test requires the real target checkpoint and Metal machine.
cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture

# Workspace quality and Metal/manifest validation.
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask ci
```

### 3.2 Commands that must be added by this update

The final benchmark executable/CLI name is intentionally not prescribed before inspecting the existing benchmark argument conventions. T00 must add a typed, documented interface (no ambient environment-variable mode) that can execute:

```text
oxide qwen4 bench --update 1.0.6 --workload pp --corpus <id> --tokens 4096 --runs 3
oxide qwen4 bench --update 1.0.6 --workload tg --corpus <id> --prompt-tokens 131072 --generation-tokens 75000 --runs 3
```

The spelling above is the desired interface sketch, not a claim that the commands currently exist. The final CLI syntax must be recorded here after implementation. The harness must save raw records and update `tests/bench/1.0.6.json` only through an explicit update/write mode.

## 4. Correctness test matrix

| Area | Required cases | Pass condition |
|---|---|---|
| Q4 floor | Current CPU/reference vs GPU Q4 | Existing thresholds unchanged; zero far flips |
| Batched prefill | 1, 2, 8, 16, 32, 64, 128, 512, 1,024 rows; partial final chunks | Correct row order, no padding leakage, stable logits; reference KL/top-1 within unchanged floor |
| GDN scan | Sequential vs chunked; chunk boundaries; multiple chunks | Required exactness/declared numeric tolerance; recurrent state identical at chunk boundary |
| Grouped MoE | 16/32/64/128 row pads; all experts empty/active; skewed routing; tails | Correct route counts/slots, deterministic fixed-order reduction, no stale padding |
| QSA indexer | 4-token boundaries, partial blocks, ties, empty/short contexts, top-512 limit | Selected IDs and scores match independent reference; deterministic ties |
| QSA attention | 4K, 32K, 128K, >128K; first/last positions and partial current block | Logits and greedy output meet the QSA floor and reference tolerances |
| Context/RoPE | 128K boundary, 131,072 prompt, 206,072+ sequence, max-supported boundary | Correct positions, scaling and checked allocation; no wrap or incorrect RoPE |
| Snapshot/restore | Accept lengths 0, 1, middle, block-1, full; repeated cycles | Recurrent state/position/PLE exact; stale KV rows invisible |
| Block verify | 200+ cycles on code, prose and repository prompts; forced mismatch positions | Token-for-token equality with sequential Q4 greedy; zero top-1 flips |
| GPU accept | Equal logits, tied maxima, first/last mismatch, full acceptance | Same lowest-index argmax and accepted prefix as CPU reference |
| Memory | Multiple block sizes, QSA context sizes, repeated create/destroy | Ledger closes within ±2%; no uncharged scratch or leaked leases |
| Streamed/resident | Resident headline; separate streamed regression | Same semantics; no unexpected SSD reads in resident test |

## 5. Performance exit gates

| ID | Metric | Required result | Current status |
|---|---|---:|---|
| P-01 | PP at 4K coding corpus | all 3 runs ≥1,350 tok/s; median target 1,500 | `[!]` measured 263.2/304.8/276.6 cold, 735 warm; miss recorded |
| P-02 | Sustained TG | median ≥250 tok/s; no run <237.5 | `[!]` blocked: protocol needs 206,072 positions, `MAX_CONTEXT` 131,072 (T03) |
| P-03 | TG rolling tail | p10 of 10s windows ≥225 tok/s | `[ ]` not measured |
| P-04 | TG thermal stability | final minute ≥95% of first minute | `[ ]` not measured |
| P-05 | Greedy exactness | token-identical to sequential Q4 greedy | `[ ]` long-corpus proof open |
| P-06 | Rollback | completed device restore/replay <0.5 ms/cycle target | `[ ]` timing must be corrected and measured |
| P-07 | Verification cost | block verify cheaper than equivalent sequential forwards at measured AL | `[ ]` realistic AL proof open |
| P-08 | QSA | independent reference, context >128K | `[ ]` QSA implementation missing in reviewed tree |
| P-09 | Memory | ledger within ±2%; no untracked scratch; resident benchmark no SSD reads | `[~]` chunk scratch still untracked (T06.6); expert weights page in on the first pass, measured |

A benchmark can be valid and still fail a performance gate. Record the actual value and keep the gate open; do not filter out slow runs without a documented invalid-run reason.

## 6. Required `tests/bench/1.0.6.json` contents

The file must contain structured data, not only a prose summary. At minimum:

```json
{
  "model": "Qwen4-35B-A3B",
  "revision": "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
  "machine": "apple-m3-max-16c-64gb",
  "dtype": "q4-affine-g64",
  "commit": "<measured-commit>",
  "binary_sha256": "<release-binary-sha256>",
  "metallib_digest": "<digest>",
  "environment": {
    "macos_build": "<build>",
    "rust_toolchain": "<toolchain>",
    "cache_state": "<declared-state>",
    "thermal_state": "<recorded-state>"
  },
  "pp": {
    "primary_prompt_tokens": 4096,
    "corpus_id": "<corpus-id>",
    "corpus_sha256": "<hash>",
    "runs": [],
    "median_tps": null,
    "gate_tps": 1350,
    "target_tps": 1500
  },
  "tg": {
    "prompt_tokens": 131072,
    "generation_tokens_min": 75000,
    "runs": [],
    "median_tps": null,
    "gate_tps": 250,
    "rolling_10s_p10_tps": null,
    "first_minute_tps": null,
    "final_minute_tps": null
  },
  "correctness": {
    "sequential_greedy_identical": null,
    "q4_floor_passed": null,
    "qsa_floor_passed": null,
    "rollback_cycles_checked": null
  }
}
```

`null` placeholders are schema examples, not measured results. Actual data must include every individual run, raw timing, acceptance histogram, context position, phase breakdown, bandwidth and memory/thermal metrics. Do not commit the sample above as an actual benchmark record.

## 7. Release decision

1. Run all correctness tests and floors first.
2. Verify QSA semantics and >128K context execution before starting the headline TG run.
3. Run PP and TG acceptance protocols on the same release candidate commit.
4. Review the raw data, diff, memory ledger and thermal traces.
5. Close each task/gate only with evidence and update the implementation index/changelog.
6. If any gate misses, record the miss and do not tag 1.0.6 as complete.
