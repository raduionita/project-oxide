# 1.0.6 - Qwen4-35B-A3B: beat Splash at 128K prefill and sustained decode

**Status:** in progress, performance gates open

**Reviewed repository commit:** `df05dde6b2ddbe0237739b143a843e67155b9358` (workspace version string still `1.0.3`; see D-032)

**Previous version:** [1.0.5](../1.0.5/SPECS.md) | [Implementation index](../README.md) | [Cross-version architecture](../../../ARCHITECTURE.md)

## 1. Purpose

Make Oxide faster than Splash on the same Apple M3 Max, using the same unchanged upstream
Qwen4-35B-A3B artifact and equivalent workloads. The two end-to-end goals are:

- **PP:** more than **1,500 prompt tokens/s** on an uncached **131,072-token** prompt.
- **TG:** more than **250 generated tokens/s** sustained on one sequence, starting immediately
  after that prompt.

Both are end-to-end release requirements measured under the protocol in `VALIDATION.md`. A 4K
or 8K prompt, a synthetic repeated-token prompt, an isolated kernel rate, a short speculative
burst or multi-request aggregate throughput does not satisfy either goal.

This update is not complete when the kernels compile or when one benchmark produces a peak row.
It is complete when the gates below are measured, on the pinned artifact, on this device, and
Oxide is ahead of Splash on the same run.

## 2. Scope and target configuration

| Dimension | Required configuration |
|---|---|
| Model | Qwen4-35B-A3B text backbone, vision tensors ignored |
| Artifact | Upstream `mlx-community/Qwen4-35B-A3B-4bit` |
| Revision | `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Quantization | Affine 4-bit, group 64, BF16 scales and biases, codes unchanged |
| Loading | Direct read of the upstream safetensors shards, no conversion, no repack |
| Canonical machine | Apple M3 Max, 40 GPU cores as reported by the hardware, 64 GB unified memory |
| GPU path | Apple9 / Metal, record exact macOS build and metallib digest |
| Runtime path | Resident weights for headline numbers, streamed mode reported separately |
| Sequence count | One active sequence, no request batching |
| Output semantics | Greedy, token-identical to sequential Q4 decoding |

The model is 40 layers as ten repetitions of three GDN layers and one QSA layer, 256 routed
experts with top-8 routing plus a shared expert. QSA uses a four-token indexer block and selects
up to 512 blocks (up to 2,048 source tokens) per query. The checkpoint's actual indexer geometry,
masks and RoPE scaling are what must be implemented and validated; dense full-history attention
is not an acceptable substitute.

### 2.1 Artifact policy for this update

The artifact is read-only. Weight codes, scales, biases, group size and tensor layout are used as
stored. In-memory device buffers, transient BF16-to-F16 side-channel conversion for the kernels,
and threadgroup staging are execution scratch and are allowed. A persistent Oxide slab or any
other repacked copy of the model is **not** an eligible artifact for these gates, even though the
slab path still exists in the tree for other work (D-030).

If a future measurement wants to use an upstream GGUF distribution instead, the comparison must
use that exact GGUF file in both engines and Oxide must gain a direct reader in `oxide-io`. There
is no GGUF reader in the tree today, and conversion is prohibited.

## 3. Performance objectives

### 3.1 Prompt processing (PP)

**Goal:** median PP **>1,500 tok/s** on exactly 131,072 uncached prompt tokens, and ahead of
Splash on the same prompt, artifact and machine.

Primary PP measurement:

- exactly 131,072 tokens from the pinned coding/repository corpus (recipe and hash in
  `VALIDATION.md`), no prefix-cache hit, no prompt reuse from an earlier run;
- resident Q4 weights, release binary, warmed pipelines and warmed expert pages;
- timed inside the engine's prefill path, with tokenization and checkpoint load excluded and
  reported separately;
- at least three paired runs against Splash in ABBA or randomized order;
- report per-run times, median, spread and the Splash row measured in the same session.

Also report a PP curve at 4,096, 8,192, 16,384, 32,768, 65,536 and 131,072 tokens. Those rows are
diagnostic shape evidence; the gate is the 131,072 row.

### 3.2 Sustained token generation (TG)

**Goal:** median TG **>250 tok/s** sustained on one sequence, immediately after the 131,072-token
prompt, and ahead of Splash on the same state.

Primary TG measurement:

- the prefill state from the PP run above, one sequence, no restart, no re-prefill;
- generate at least 16,384 tokens, or 60 s of generation, whichever is longer;
- the generated token count, final absolute position and the sequence length must stay inside the
  validated checkpoint context (D-011). 131,072 prompt tokens plus 16,384 generated ones reaches
  147,456 positions, so this run needs an explicit KV window above the 131,072 default, for example
  `ctx=262144`. Do not fake it with a 128K allocation and a short prompt;
- TG time includes proposer, selector, target verification, acceptance, correction, rollback and
  replay, synchronization and every required host/device transfer;
- no output truncation, no excluded speculative work, no request batching;
- at least three paired runs against Splash under the same protocol.

Sustained means the whole run, not a burst: report the rolling 10-second decode-rate series, its
p10, and the first and last 60-second means. The gate needs the median above 250 tok/s and the
p10 of the rolling windows above 250 tok/s. A run that clears the median and misses p10 is
recorded as a miss with both numbers.

### 3.3 Competitive comparison

Splash is the reference, not a dependency. The comparison is valid only when both engines:

- run on the same physical machine, in comparable thermal and memory state;
- load the **same artifact file and revision** and the same tokenizer;
- process the same prompt token sequence and generate the same token count;
- are fully loaded, prepared, compiled and warmed before steady-state timing;
- report startup, model load, runtime preparation, pipeline compilation and warm-up separately
  from steady-state PP and TG;
- use normal optimizations in both engines, with ANE/GPU mode, KV precision, speculative settings
  and residency recorded.

Splash's startup and preparation cost is reported as an operational metric and is not charged to
steady-state tok/s. Oxide must not be compared cold against a warm Splash.

The historical Splash rows in `VALIDATION.md` used `unsloth/Qwen4-35B-A3B-MLX-4bit` with KV int8
at 8,197 / 28,706 / 113,216 prompt tokens. That is a different repository, a different revision,
a different KV precision and a different prompt length, so those rows are a shape reference only
and cannot decide the current gate (D-031).

## 4. Correctness and quality requirements

1. Preserve Q4 affine group-64 target weights. No lower-bit fallback, no lossy repack, no changed
   scales or biases to reach throughput.
2. Preserve `tests/floors/qwen4-35b-a3b.json`: `min_top1=1.0`, `max_mean_kl=1e-8`,
   `max_p99_kl=1e-7`, `max_far_flips=0`.
3. Any QSA path needs an independent reference and a long-context floor. Dense attention is not a
   reference for sparse QSA semantics.
4. Block verification stays exact greedy verification: every emitted token equals the target's
   sequential greedy argmax. Proposals may be approximate, accepted and correction tokens may not.
5. No `Typical`, `TokenV3`, relaxed acceptance or any other output-changing policy for the gate.
6. Recurrent rollback restores GDN convolution state, GDN recurrent state, PLE state, PLE history
   and segment, the QSA open-block ring and the logical position. KV rows past the restored
   position must be causally invisible.
7. A bitwise claim needs a bitwise test. Matching top-1 or a small max error is not enough.
8. Batch scratch, split-K scratch, QSA indexer and selected-KV buffers, recurrent snapshots, draft
   weights, codebooks and selector buffers are part of the memory ledger.
9. Keep a tested reference path until the replacement passes correctness and the end-to-end
   comparison.

## 5. Functional requirements

### F-01 - QSA prefill at 131,072 rows

The sparse path must be the release path for the 131,072-token prefill, not a fallback to dense
attention. The measured state is that the 16-row selected-KV tile is exact but too wide at long
context: the union of 16 rows' selections covers about 22% of blocks at 128K, which is 14x the
work a per-row gather needs. The per-row gather (`qsa_attn_gather_rows`) already exists and is
wired for chunks of 64 rows or fewer, so it serves the verify and replay legs but not the wide
prefill chunk (`PREFILL_BATCH = 4096`). The remaining step is to run the wide chunk on the gather,
or on a smaller chunk that pays the weight re-reads, and measure both at 131,072 tokens.

### F-02 - Decode and replay on the sparse path

Single-token decode still runs the dense steps plan at about 87 ms/token at 128K, and replay of
1 to 8 accepted rows is the second largest leg of a speculative cycle. Both must use absolute
block pooling and the sparse gather. Absolute-block pooling landed with the `qsa_open` ring; the
gather for the 1-8 row shapes is the remaining work.

### F-03 - Block verification cost

The verify leg is now the largest part of the 128K cycle (about 4.0 s of 6.6 s). It must be
attacked after the gather lands, with the 8-row verify split into indexer, MoE and attention
terms before any kernel is changed.

### F-04 - Device-side acceptance

Per-row target argmax and longest accepted-prefix selection move to the GPU. Copy compact
accept/correction metadata to the host; do not materialize `rows x vocab` float logits on the host
for the greedy block-verify fast path.

### F-05 - Recurrent rollback

Device-side snapshots for conv, GDN, PLE and the QSA open-block ring, with logical position and
PLE history/segment restored from the host mark. Snapshot/restore ordering must be proven, and
rollback latency must be measured on GPU completion, not on host enqueue.

### F-06 - Proposer and selector quality

Keep DFlash2 tap capture on the batch path, remove the seven-row full-vocabulary host readback in
the draft stage, and compare DFlash2 against n-gram and the pinned MTP head by accepted tokens per
wall-clock second, not acceptance length alone.

### F-07 - Memory ledger

Charge the batch scratch, verification buffers, QSA state and snapshots. `model plan` reports the
real per-plan bytes and refuses over-budget plans. The resident 131,072-token run must not fall
back to SSD reads.

### F-08 - Benchmark harness

The release numbers come from a driver that pins artifact, revision, corpus hash, commit, binary
and metallib digest, runs paired ABBA repetitions against Splash, and writes raw records. The
current `qwen4_pp` and `qwen4_verify` examples are smoke and profiling tools, not the gate harness.

## 6. Non-goals

- Changing the target to 6-bit, 8-bit or a lower-quality representation to reach a rate. 1.0.7 and
  1.0.8 are separate quality arms and are not on this critical path.
- Packing, converting or re-quantizing the artifact.
- Weakening a numerical floor or an exactness requirement.
- Synthetic repeated-token input as a headline number.
- Claiming 250 tok/s from a short burst, a best-case drafter or a kernel microbenchmark.
- A second inference runtime, or production code paths taken from MLX or llama.cpp.
- Unrelated model families, serving features, UI work or cleanup.

## 7. Definition of Done

1. Every mandatory task in `TASKS.md` is `[x]` with evidence, or `[S]` where the current direction
   replaced it.
2. Every correctness, QSA, rollback, floor, memory and CI gate in `VALIDATION.md` passes.
3. PP at exactly 131,072 uncached tokens reads median >1,500 tok/s and beats the Splash row from
   the same paired session.
4. TG after that prompt reads median >250 tok/s with p10 of the rolling windows above 250, on one
   sequence, with all speculative work included.
5. The same run is token-identical to sequential Q4 greedy on the correctness corpus.
6. `tests/bench/1.0.6.json` records the raw runs, identity, thermal and cache state, PP/TG curves,
   acceptance statistics and phase breakdowns, appended without rewriting old rows.
7. `cargo xtask ci` is green, kernel signatures and digests are current, and the changelog is
   updated only for what was actually measured.

A missed gate stays open and is reported with the measured value. The threshold is not redefined
after seeing a miss.
