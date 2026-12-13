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

### 1.6 Late-attempt variants (2026-12-13, second block)

All at 4096 rows, `qwen4_pp <ckpt> 4096 8 profile`, warm pass, same session:

| variant | measurement | verdict |
|---------|-------------|---------|
| `gemm_q4_m64n128_k8d`, 6176 B dynamic tile | 1837.39 ms dense, pass 5264.16, `last_token=220` | rejected, 6% slower than the 32-wide stage |
| `moe_gather_q4_n256_k16d`, 64 fragments per thread | 16250.67 ms MoE, pass 22578.78 | rejected, register pressure |
| assignment row map in threadgroup memory | 1766.73 ms MoE, pass 5113.83 | rejected, inside the 1738-1786 band |
| dense staging split over two threads per row | 7.70 TFLOP/s against 7.72 | rejected, no separation |

The tree is back at digest `4247b5b4dad4bc61` with these kernels deleted, `cargo fmt --all --check` clean, and `qwen4_pp` back to `decode ... last_token=220`. See D-021 for the utilisation ceiling these four results establish.

### 1.7 Half-weight GEMM probe (2026-12-13, third block)

D-021 claimed the staged 4-bit GEMM family tops out at 7.0 TFLOP/s and that PP above 800 tok/s was therefore unreachable. That inference is wrong, because the dequant is a real cost and it can be removed. `metal/gemm/gemm_f16.metal` is the same 64x128 tile, the same 32-wide K stage, the same 24704 B of dynamic threadgroup memory and the same grid as `gemm_q4_m64n128_k32d`, with `device const half *w` staged directly instead of unpacked, scaled and biased:

`./target/release/examples/gemm_simd_bench 4096`, one process, q4 arm then f16 arm at the same shapes:

| shape | 4-bit | half weights | gain |
|-------|-------|--------------|------|
| in_qkv 8192x2048 | 17820.9 us, 7.71 TFLOP/s | 13817.3 us, 9.95 | +29% |
| in_z 4096x2048 | 9083.8 us, 7.57 | 7098.2 us, 9.68 | +28% |
| out_proj 2048x4096 | 9776.1 us, 7.03 | 7209.6 us, 9.53 | +36% |
| hyper_down 260x8192 | 4263.9 us, 4.09 | 2993.4 us, 5.83 | +42% |
| hyper_up 8192x256 | 1920.6 us, 8.94 | 1737.6 us, 9.89 | +11% |
| lm_head 248320x2048 | 525501.0 us, 7.93 | 419514.0 us, 9.93 | +25% |

`simd_peak` on the same run reads 13.34 TFLOP/s at 640 threadgroups, so the half-weight tile runs at 71 to 74% of the pure-MMA pipe where the 4-bit tile runs at 53%. The difference is exactly the nibble extract, scale, bias and store that the packed path does for every staged value.

Model arithmetic at the measured warm profile (30% faster dense): dense 1738 ms becomes about 1254, the pass goes from 5240 to about 4760 ms, which is 860 tok/s warm instead of 786. The routed experts stay 4-bit because their 12 GB of streamed weights would become 48 GB in half precision; only the resident dense weights (about 0.9 GB at 4-bit, 3.6 GB at half) are worth repacking. That is a memory-ledger decision, not a kernel one.

### 1.8 Half-weight dense cache in the model path (2026-12-13, third block)

The kernel probe in 1.7 was wired end to end: `GpuAffine` gained a `w16` half copy, `repack_half` expands a 4-bit matrix on the device with `unpack_q4_half`, `gemm_n` takes the half tile whenever `w16` is present, and `Qwen4Layer::repack_dense` converts the GDN and attention projections, the shared expert and the hyper mixers at load. Experts are `GpuAffine::view`, which never carries `w16`, so the routed gather stays 4-bit by construction.

`qwen4_pp <ckpt> 4096 8 prompt=<corpus> profile` with the cache on:

| kernel | baseline 1.5/1.6 | half cache on |
|--------|------------------|---------------|
| `gemm_f16_m64n128_k32d` | n/a | 1403.36 ms |
| `gemm_q4_m64n128_k32d` (rest) | 1738 total | 310.53 ms |
| dense total | 1738 | 1713.89 |
| `moe_gather_q4_n128_k32d` | 2206.54 | 2242.41 |
| `q4_attn_decode_rows` | 944.43 | 937.09 |
| pass | 5570.08 | 5569.57 |

Output is unchanged (`last_token=309`), so the repack is exact, but the speedup is 1.4%, not the 30% the isolated probe promised. The reason is traffic, not arithmetic: a 64-row output tile re-reads a projection's weights once per 64-row group, so a 4096-row pass touches them 64 times. At 4-bit that is about 58 GB, at half precision about 186 GB, and the extra 128 GB costs roughly 350 ms at the measured 400 GB/s peak, which cancels the dequant saving almost exactly. The probe did not show this because it repeats one matrix three times inside one command buffer and stays L2-resident.

The same arithmetic explains the MoE: 2206 ms for 12.4 TFLOP of padded MMA is 5.6 TFLOP/s, and the padding is pure waste because a 1024-row chunk gives 32 routed rows per expert against a 64-row tile. A 128-row by 64-column tile with 256 threads (eight simdgroups as 4x2, density still 42.7, no 512-thread residency loss) is the untried shape that removes that 2x and halves the dense weight re-reads at the same time. The cache is left wired but dormant behind `HALF_DENSE_WEIGHTS = false` until that tile lands, so the production path does not pay 2.7 GB for 1.4%.

### 1.9 Taller half tile rejected (2026-12-13, third block)

`gemm_f16_m128n64_k32d` (128 rows by 64 columns, 256 threads as eight simdgroups 4x2, same 24704 B of double-buffered threadgroup memory, 16 activation values and 16 weight values per thread) was built to test the traffic model in D-023: halve the row groups and the weight re-reads halve with them.

`qwen4_pp <ckpt> 4096 8 prompt=<corpus> profile`, half cache on, exact output (`last_token=309`):

| tile | dense half part | pass |
|------|-----------------|------|
| `gemm_f16_m64n128_k32d` | 1403.36 ms | 5569.57 |
| `gemm_f16_m128n64_k32d` | 1877.95 ms | 6019.29 |

34% slower, so the traffic model is wrong for this kernel: halving the re-reads does not pay because the narrower N doubles the number of output tiles and the staged bytes per flop. The dense GEMM is staging-instruction bound, not DRAM bound. Kernel deleted, `gemm_half` back to `gemm_f16_m64n128_k32d`, and `HALF_DENSE_WEIGHTS` back to `false` because the 19% dense saving does not survive to the pass level (1713.89 against 1738) while costing 2.7 GB.

### 1.9 Splash comparison and the 8K breakdown (2026-12-13)

Splash on the same machine with `unsloth/Qwen4-35B-A3B-MLX-4bit`, KV int8, weights original,
fresh nonce prompts, greedy, 192 generated tokens: PP **1604.8** tok/s at 8,197 prompt tokens,
**1353.6** at 28,706, **1043.4** at 113,216, with TG **305.1 / 293.3 / 205.3**.

Oxide on the pinned coding corpus reads 191.1 tok/s cold and 478 warm at 8k, and 217.8 cold at
28.7k. A profile must use a row count that is a multiple of `PREFILL_BATCH`, because the example
prints the counters of the last chunk's plan only; at 8,197 rows the last chunk is 5 rows and the
wide-kernel lines disappear.

Warm 8,192-row pass, 13130.25 ms (624 tok/s):

| kernel | ms | share |
|--------|-----|-------|
| `moe_gather_q4_n128_k32d` | 4160.36 | 31.7% |
| `q4_attn_decode_rows` | 3915.43 | 29.8% |
| `gemm_q4_m64n128_k32d` | 3419.66 | 26.0% |
| `q4_gdn_scan_reg` | 505.69 | 3.9% |
| `router_rows` | 364.26 | 2.8% |
| `moe_act_slots` | 314.64 | 2.4% |
| `rmsnorm_rows` | 227.67 | 1.7% |
| `hyper_mix` | 183.40 | 1.4% |
| `moe_reduce` | 177.14 | 1.3% |
| `q4_ple_gate` | 158.91 | 1.2% |

Splash needs 8192 tokens in 5.1 s, so the pass has to fall 2.57x. Attention is the largest single
recoverable term: it does 1.4 TFLOP/s out of a 13.45 TFLOP/s pipe, and a fused MMA kernel that
keeps the key tile in threadgroup memory should reach 5 to 6 TFLOP/s, which takes 3915 ms to
about 900. That lands the pass near 10.1 s (810 tok/s) and still leaves the two GEMM families at
6.3 to 6.5 TFLOP/s.

### 1.10 Eight-row attention (2026-12-13)

`q4_attn_decode_rows` now keeps eight rows of softmax state and accumulators per threadgroup
(`row0 = tgid.x * 8`, grid `[rows.div_ceil(8), heads]`), so one key and value read feeds eight
queries instead of four. Arithmetic per row is untouched, so the result is exact: `last_token=309`
on the 4096-token corpus and `qwen4_verify ... check match=true first_diff=None`.

Warm 8,192-row pass: attention **3915.43 to 3326.47 ms**, pass **13130.25 to 12549.97 ms** (653
tok/s), MoE 4157.04 and dense 3389.27 unchanged. Digest `5751cd9b0bde5ae7`, 21 shaders.

Halving the key and value traffic only bought 15%, so attention is issue bound, not bandwidth
bound: per position each lane now runs eight dots, eight softmax corrections and two `exp` calls.
That is the case for a real MMA kernel, since `simdgroup_matrix` replaces thirty-two scalar FMAs
with one instruction and drops the divergence. More rows per threadgroup will not help: eight is
already at the register limit (64 accumulators plus 16 softmax scalars).

### 1.11 Grid order and the staging verdict (2026-12-13)

Row-major grid order swapped for column-major (`[batch/64, ld/128, slices]` with `n0 = tgid.y * nwidth`, `m0 = tgid.x * mwidth`), measured on the 4096-row coding corpus in the same session:

| arm | dense | MoE | warm pass |
|-----|-------|-----|-----------|
| n-major (original) | 1797.83 ms | 2289.26 ms | 5475.17 ms |
| m-major (swap) | 1896.62 ms | 2531.79 ms | 5652.10 ms |

The MoE line was not touched by this edit, so the 10% MoE move is machine drift and the swap separated nothing. Reverted; `kernels.lock` is back to `5751cd9b0bde5ae7`. See D-024.

Also fixed in this block: `qwen4_pp` now aborts with `resident plan unavailable: shader function not found: <name>` instead of silently running the per-token path when the GPU plan fails to build, and prints `resident gpu_bytes=19402454016` on a healthy load. A missing `shared_logit_rows` in the metallib had been turning every benchmark into a 30x slower per-token pass with no error.

### 1.11 Vectorized staging in both 4-bit tiles (2026-12-13, third block)

Both the dense tile and the gathered expert tile now produce the dequantized stage in MMA
fragment order instead of value order. Weights: four output rows and eight k values per
thread, one word per row and one scale/bias pair per row, so the eight dequantized k values
leave as eight `half4` stores instead of thirty-two scalar stores. Activations: one row and
eight consecutive k per thread, two `float4` loads and two `half4` stores. The tile stride
went from 129 to 136 halves so every row start is 16-byte aligned, which raises the dynamic
threadgroup request to 25600 bytes on those two dispatches only.

| arm | dense ms | MoE ms | pass ms |
|-----|----------|--------|---------|
| base | 1812.83 | 2364.07 | 5481.61 |
| new | 1816.18 | 2157.20 | 5361.75 |
| base | 1692.27 | 2150.20 | 5468.61 |
| new | 1654.00 | 2025.84 | 5187.73 |

Dense mean 1752.55 to 1735.09 is 1%, inside the drift, so the dense win is not separated
this block (an earlier ABBA read 3.8%; the honest reading is "small, sometimes zero"). The
MoE mean 2257.14 to 2091.52 is 7.3% with the same sign in both pairs. Pass mean 5475.11 to
5274.74, 3.7%, which is 776 tok/s warm at 4096 rows.

Correctness unchanged: `qwen4_logits batch 16` still reads `at 220 14.831436` and
`at 95882 3.117294`, `qwen4_verify 512 200 30 check` still reads `last_token=77`,
`check match=true first_diff=None`.

Also rejected this block: swapping the dense grid to m-major so sixty-four consecutive
threadgroups share one weight tile read 1896.62 ms against 1797.83 for n-major, with the
untouched MoE drifting 10% in the same run, so L2 reuse is not what limits the tile.

### 1.12 Two-block dense tile (2026-12-13, fourth block)

`gemm_q4_m128n128_k32s` stages one 128x128 weight tile and multiplies two 64-row activation blocks against it, halving the dequant per output row.

| arm | dense ms | MoE ms | pass ms |
|-----|----------|--------|---------|
| `gemm_q4_m64n128_k32d` | 1753.12 | 2107.83 | 5499.64 |
| `gemm_q4_m128n128_k32s` | 20207.20 | 2272.42 | 23684.25 |
| `gemm_q4_m64n128_k32d` | 1655.81 | 2041.77 | 5189.89 |
| `gemm_q4_m128n128_k32s` | 20002.44 | 2011.48 | 23608.62 |

Exactness held (`qwen4_logits batch 512` -> `at 220 20.548754`, `batch 16` -> `at 220 14.831436`, `qwen4_verify 512 200 30 check` -> `match=true`), so the 12x loss is the dynamic accumulator index pushing fragments into local memory. Kernel and dispatch deleted, digest `726ae70efccde1f5`. See D-025.
