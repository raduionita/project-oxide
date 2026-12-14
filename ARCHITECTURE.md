# Project Oxide - Architecture

**Status:** active architectural contract, single cross-version authority.
**Objective:** surpass the Splash engine at every supported context length on the same Apple Silicon machine, using the same unchanged upstream model artifact and comparable workloads.
**Target:** Qwen4-35B-A3B 4-bit on an M3 Max with 64 GB unified memory, up to a 512K context; the first gate covers 8K, 32K and 128K.
**Gates:** at each of 8,192, 32,768 and 131,072 uncached prompt tokens, median Oxide PP and TG tok/s above the paired Splash median on the same artifact, prompt and session.

This file replaces the older implementation architecture document, which mandated an Oxide slab as the runtime format, prohibited direct GGUF support and defined prefill on a 4K prompt. Those policies are superseded. The parts of that document that still hold (residency, kernel selection, storage hygiene) are folded in here; the file itself is gone.

## 1. Objective and measurement contract

### 1.1 Hard goals

| Metric | Workloads | Goal |
|---|---|---:|
| Prompt processing (PP) | exactly 8,192, 32,768 and 131,072 uncached prompt tokens | median Oxide tok/s above the paired Splash median at each length |
| Token generation (TG) | single sequence after each prompt, at least 16,384 tokens or 60 s | median Oxide tok/s above the paired Splash median at each length |

PP and TG are independent metrics; report TTFT separately. A win at one context length is not a pass. The project goal is every supported context length up to 512K. None of these substitutes count: a 4K-only prompt, a synthetic repeated-token prompt, an isolated kernel rate, a short speculative burst, or aggregate multi-request throughput.

TG includes every cost needed to emit an accepted token: proposal, target verification, selection, acceptance, correction, commit, rollback, state maintenance, synchronization and the host/device transfers that remain. A faster verifier microbenchmark is not a TG result, and a win at 8K does not imply a win at 128K.

A sustained run must show steady-state behavior, thermal effects and context growth. Record generated tokens and final absolute position. Respect the checkpoint's validated context and RoPE semantics rather than stretching the run to hit a token count.

Record the real device identifier and GPU core count instead of inferring them from the product name. Record macOS build, Xcode/Metal and Rust toolchains, power mode, thermal state and memory pressure.

### 1.2 Comparison with Splash

Splash is the performance reference, never a dependency or a substrate. Oxide stays an independent Rust + Metal engine.

A valid comparison needs all of the following:

1. Same physical machine and comparable system state.
2. Same upstream artifact and revision, tokenizer, quantization and prompt token sequence.
3. Same context lengths: 8,192, 32,768 and 131,072 prompt tokens for 1.0.6, with the shorter rows taken from the same corpus prefix. Extend toward 512K as the project goal requires.
4. Same generated-token count at each context.
5. Same cache semantics. Primary PP must actually process the prompt; a prefix-cache hit is not prompt processing.
6. Comparable measurement boundaries. If the API boundaries differ, align them or publish both engine-level and API-level numbers.
7. Both engines ready and warmed before steady-state timing starts.
8. At least three interleaved paired runs per context (ABBA or randomized), with median, spread and raw data reported.
9. No hidden differences in ANE/GPU use, speculative settings, KV precision or residency. Record the mode and settings of each engine.

Splash may spend a long time loading files, preparing runtime layouts, compiling pipelines and warming kernels. Report process startup, model read/load, runtime preparation, pipeline compilation, warm-up, steady-state PP and steady-state TG as separate phases. Do not charge Splash's one-time preparation to steady-state tok/s, do not compare a cold Oxide run against a warmed Splash run, and do not hide startup either.

Do not disable Splash's normal optimizations for the primary run. GPU-only or alternate-mode runs are diagnostics and must be labelled that way.

## 2. Model artifact policy

### 2.1 Upstream artifacts are immutable

Oxide runs existing upstream model files unchanged. Eligible sources are upstream MLX distributions and upstream GGUF distributions, as long as the selected artifact is one the model actually ships and loads without modification.

Prohibited for this objective:

- creating a new model or checkpoint format;
- converting MLX to GGUF or GGUF to MLX;
- converting source weights into an Oxide slab, pack or private runtime container;
- offline or persistent repacking, reordering, transposition or rewriting of weights;
- re-quantization, tier changes, altered group sizes or rewritten scales, zero-points, biases or weight codes;
- writing a second persistent copy of the model in a transformed layout;
- editing the upstream artifact so the loader or kernels get simpler.

Source files are read-only. Pin the upstream repository, revision, file list and hashes for reproducibility.

### 2.2 Loading and execution

Oxide adapts the loader and execution path to the artifact, not the artifact to Oxide.

Permitted: direct parsing of the stored format; source-backed tensor views and Metal mappings that preserve stored values; metadata describing source tensor locations; transient activation, KV, recurrent-state, routing and speculative buffers; threadgroup and register staging, including on-the-fly decode of the original quantization; in-memory scheduling views that create no persistent transformed artifact.

A dequantized tile in threadgroup memory is execution scratch. A persistent full-model dequantized or retiled cache is not permitted. The loader must preserve source quantization semantics exactly.

### 2.3 Format support

Do not assume MLX is faster than GGUF or the reverse. Pick the artifact with measured same-machine evidence, and run the Splash comparison on the exact same artifact.

If Oxide already reads an eligible artifact directly, use it unchanged for the first baseline. If the best comparable artifact is unsupported, implement a direct reader for it. Conversion is not a workaround. Format parsing belongs in `oxide-io` or a narrow format adapter, model semantics in `oxide-models`/`oxide-engine`, and Metal execution in `oxide-ops`/`oxide-kernels` plus the project's shader sources. Format-specific parsing stays out of hot inference loops.

## 3. System architecture

| Component | Responsibility |
|---|---|
| `oxide-metal` | device, buffers, heaps, queues, events, residency, command encoding, pipeline and binary-archive wrappers |
| `oxide-tensor` | dtypes, shapes, strides, views, tensor metadata; no Metal calls |
| `oxide-io` | source-format readers, tokenizer and config loading, tensor index, fingerprints, streamed reads |
| `oxide-kernels` | Metal compilation, kernel signatures, specialization metadata, shader digests |
| `oxide-ops` | operation interfaces, CPU references, Metal dispatch |
| `oxide-quant` | decoders for upstream quantization and KV codecs; never rewrites model artifacts |
| `oxide-models` | architecture definitions, model metadata, reference semantics, registry |
| `oxide-engine` | execution plans, model state, KV, recurrent state, scheduler, sampler, speculative decoding, metrics, resource governance |
| `oxide-serve` | HTTP serving and API compatibility |
| `oxide-cli`, `oxide-tui`, `oxide-gui` | user interfaces and operational tooling |
| `metal/` | project-owned shader sources |
| `xtask/` | build, shader, digest, CI and benchmark orchestration |

```text
oxide-engine        graph · KV · scheduler · spec decode · governor
oxide-models        architectures, reference semantics, registry
oxide-ops           op traits, CPU reference, Metal implementations
oxide-quant         upstream quant decoders, KV codecs
oxide-io            format readers, tensor index, fingerprints, streamed reads
oxide-kernels       metallib build, kernel signatures, digests
oxide-metal         device, queue, buffer, heap, residency set
oxide-tensor        dtypes, shapes, strides, views
```

Each layer depends only on the lines below it. Low-level crates never depend on engine or model crates. No MLX, llama.cpp, C++ or Python inference runtime in production; reference implementations are for validation only.

### 3.1 Data path

```text
upstream shards (mmap, page aligned)
  ├─ dense / attention / embeddings -> one MTLBuffer per shard, views are (buffer, offset, shape, strides)
  └─ routed experts -> ExpertStore, bounded
        ├─ resident: 16 KiB page slots in chunk buffers
        └─ cold: pread(F_NOCACHE) -> staging -> slot table -> slot_of[expert]
```

Invariants:

1. One buffer per safetensors shard, never one per tensor.
2. Streamed expert pages are never mmap'd into a buffer that can be evicted.
3. A buffer lease is released only after every command referencing it completes.
4. Dense weights are members of a `MTLResidencySet`.
5. Eviction drops residency; it never writes back.
6. KV spill is the only state written to disk.

### 3.2 Threading

One `Engine` actor per model owns all GPU state and is the only encoder. A `Scheduler` actor owns queues and slots. Blocking SSD I/O runs on a bounded pool, never on tokio. HTTP talks to the engine over bounded channels. One command queue plus one prefetch queue, ordered by `MTLEvent`.

## 4. Execution architecture

### 4.1 Principles

- One engine actor owns mutable model and GPU state per instance.
- Scheduling, submission, I/O and synchronization are explicit, not implicit in a library.
- Reuse plans and allocations across tokens and requests.
- Keep the token hot path allocation-free or allocation-bounded.
- Avoid unbounded host/GPU round trips and unnecessary synchronization.
- Leave data on the GPU when the next op consumes it there.
- Unified memory is shared physical memory, not permission to ignore ownership, lifetime or residency.
- Charge persistent and transient allocations to a memory ledger; refuse unsafe admission instead of leaning on swap.

### 4.2 Qwen4-35B-A3B

Qwen4-35B-A3B is the immediate target. Checkpoint metadata is authoritative for the layer schedule, dimensions, quantization, tokenizer, RoPE, context, recurrent components and sparse-attention semantics. Do not hard-code assumptions from the model name or from secondary documentation.

Code in the tree (host execution, batched GPU execution, speculative decoding, DFlash2/MTP, QSA) is not proof that a production path has correct semantics or is fast. For every mode, exercise the full path: prefill, single-token decode, batched verification, proposal, accept/reject, commit and rollback, context growth, memory pressure, final logits and sampling.

### 4.3 Sparse attention and long context

QSA is a model semantic, not an optional approximation. Reproduce the checkpoint's indexer, block grouping, scoring, top-block selection, causal handling of the partial current block and the attention itself.

QSA must behave identically across prefill, decode, verification, speculative commit, rollback/replay and any alternate path. A dense path is acceptable only when it is mathematically equivalent and explicitly selected.

Measure long context at 8K, 32K and 128K for the 1.0.6 gate, and extend toward 512K for the project goal. Context extension, RoPE scaling, KV format and max positions come from validated checkpoint semantics. The 524,288-position development cap is a resource policy, not the model's native limit.

### 4.4 Prefill

The PP workload is one uncached prompt at each gate length: 8,192, 32,768 and 131,072 tokens. Measure each end to end, including all QSA/indexer work. Tokenization outside the engine boundary is reported separately.

Maximize weight reuse across rows and cut per-row overhead. Known suspects: dense projection tiling and weight staging, expert routing and grouped MoE, expert-row imbalance and padding, fused norm/elementwise work, QSA indexer and sparse-attention tile geometry, activation traffic, dispatch and command-buffer overhead, host planning and synchronization.

A 4K result does not extrapolate to 128K. A kernel that wins in isolation can lose in a full pass through register pressure, occupancy, staging instructions, memory traffic or dispatch cost.

### 4.5 Decode and speculative generation

Plain decode is the baseline and the correctness reference. Sustained TG above the Splash row will need effective reuse of target weights across candidate rows, or some other measured way to cut target cost per emitted token.

The speculative path covers proposal, tree or candidate selection, target verification, acceptance, accepted-prefix commit, correction-token handling, recurrent-state and KV rollback, and the next cycle's setup and synchronization.

Optimize accepted tokens per wall-clock second, not acceptance length. Record acceptance by prompt class and position. Repeated-token prompts are controlled diagnostics, not headline evidence.

Do not ship `rows x vocab` logits to the host when the GPU can do argmax, acceptance or commit bookkeeping in place; at large vocab that transfer can dominate the cycle.

Snapshot and restore must cover every recurrent component and the logical position. Accepted-prefix commit should avoid replaying work that a correct state materialization already covers. Stale KV or recurrent state past the restored position must never be visible to later rows.

### 4.6 MoE

MoE is a first-class performance path, so profile the routed distribution that actually occurs, not a uniform ideal. Measure and reduce expert-row padding and underfilled tiles, routing/count/prefix/scatter/gather cost, repeated weight staging, synchronization, host round trips, imbalance and tail experts.

Keep routing and reduction deterministic where the contract requires it. Dispatch geometry is part of the kernel contract: check thread bounds before changing grid or threadgroup shape.

## 5. Memory and residency

The ledger covers source residency, Metal buffers, activations, KV, QSA/indexer state, recurrent state, proposer state, speculative snapshots, scratch, command resources and I/O buffers.

1. Source files stay read-only; no persistent transformed copy of weights.
2. Tensor views may reference source storage; lifetimes are explicit.
3. Streamed data stays valid until every command using it completes.
4. Eviction removes residency and never mutates the source.
5. KV, recurrent state and scratch are runtime state, not artifacts.
6. Every allocation is charged to the ledger; admission uses process-available memory and Metal limits.
7. OS swapping is not a memory manager.
8. Every benchmark states whether it ran resident or streamed. Never blend the two into one headline number.

## 6. Numerical correctness

Performance work preserves model semantics and the artifact's quantization. No re-quantization, no touched codes/scales/zero-points/biases, no silent drop in activation, accumulation or KV precision, no approximate shortcut in target acceptance when exact greedy is claimed, and deterministic reduction order where required.

Every precision, layout or fusion change needs a trusted-reference comparison plus the model's quality floor. Claim bitwise equality only with a bitwise test. Top-1 agreement alone does not prove numerical equivalence.

Model fidelity, exact greedy output, stochastic distributional correctness and performance are validated separately.

## 7. Metal kernels

Shaders in `metal/` are authoritative. Build them through the repository build system and keep signature metadata plus `kernels.lock` digests in sync.

- Use SIMD-group operations for reductions and exchange where they fit.
- Prefer FP32 accumulation unless a validated contract allows otherwise.
- Use function constants for a small, justified set of specializations; binary-archive keys include the fingerprint hash so a path change cannot reuse stale code.
- Keep threadgroup memory and register use inside target-GPU occupancy. Static threadgroup memory is capped at 16 KiB (the validation layer double-counts toward 32 KiB); larger scratch uses the dynamic path.
- Dispatch width, grid, threadgroup size and kernel bounds are one contract.
- Avoid nondeterministic float atomics where determinism is required.
- Capability-gate newer Metal features and always keep a tested Apple9/M3 path.
- Do not copy competitor tile geometry on faith; test it here and keep it only if the end-to-end result moves.

GEMV is bandwidth-bound at `M <= 16`: K-split across 2 to 4 SIMD groups, inline dequant, target at least 80% of peak. GEMM at `M >= 32` is compute-bound: `simdgroup_float8x8`, 64x64 and 128x64 tiles, K-step 32, double-buffered. The 16/32 boundary is measured, not assumed.

Quantization maps to kernels like this:

| Bits | Packing (uint32 word) | Decode GEMV | Prefill GEMM |
|---|---|---|---|
| 2 | 16 values/word | wide `uint4` loads, 8 accumulators, inline unpack | dequant into fp16/bf16 threadgroup tiles, then MMA |
| 4 | 8 values/word | `uint4` loads, 4 accumulators | same dequant plus MMA and fusions |
| 6 | 5 values/word plus tail | `uint2`/`ulong` loads, funnel shifts, 6 to 8 accumulators | dequant once per tile, then MMA |
| 8 | 4 values/word | `uchar4` to `half4` conversion | fp16/bf16 MMA; `matmul2d` candidate on Apple10 |
| mixed 2/4 | per-slot descriptor | one slot-table kernel set keyed by slot bits | per-row dequant |

Kernel choice is registered per `(bits, M range, gpu_family)` and ranked by measurement. KV codecs are chosen separately from weight quantization. Metal 4 tensor ops need `Apple10` plus macOS 26.2 and are additive only: `matmul2d` consumes `f16`, `bf16` or `f32`, never a block-scaled type, so a quantized tier dequantizes into the threadgroup tile first.

Layout is part of the payload. A weight block is stored once, in the layout its kernel reads: row-major for the Apple9 `simdgroup` path, and pre-tiled 16x16 or 32x32 with innermost stride 1, B operand transposed, for an optional Apple10 section. Anything that needs a per-load repack is a kernel or loader bug, not something to fix by converting weights at startup.

ANE is out of scope for v1: private APIs and machine-dependent wins (+20% on one part, -25% on another).

## 8. Benchmark evidence

Every record identifies: commit and dirty state; binary and metallib digests; model repository, revision, artifact type, quantization, tokenizer revision and source hashes; device, GPU cores, unified memory, macOS, Xcode/Metal and Rust versions; prompt identity and token count; generated tokens and final position; PP, TTFT and TG boundaries; cache, warm-up and residency mode; KV/recurrent precision and QSA configuration; proposer and verifier settings with acceptance stats; ANE/GPU mode, memory pressure, power/thermal state and run order; raw timing series, repetitions, median and spread.

- Pin the prompt as token IDs, or provide a deterministic tokenizer plus corpus hash.
- Run PP at 8,192, 32,768 and 131,072 tokens with no prefix-cache hit; the shorter rows use the same corpus prefix.
- TG starts from each state, one sequence, at least 16,384 tokens or 60 s, whichever is longer, with the KV window sized for prompt plus output.
- TG includes all speculative work and synchronization.
- Warm each engine first and record warm-up separately.
- Run at least three paired or interleaved passes per context; report median and variation, never just the best run.
- Repeat after thermal stabilization and report throttling.
- Append new evidence with commit and environment identity; never rewrite history or present old numbers as if measured under this protocol.
- Microbenchmarks and per-kernel profiles are labelled as such.

## 9. Planning authority and non-goals

- `ARCHITECTURE.md` (this file): cross-version architecture, constraints, execution contracts, benchmark method.
- `AGENTS.md`: operating contract for contributors and agents.
- `README.md`: product overview, version index and planning policy.
- `plans/UPDATE.x.y.z.md`: the update plan, with `Specs`, `Decisions`, `Tasks` and `Validation` sections holding scope, binding choices, ordered work, commands and evidence.

`plans/` stays the detailed planning and evidence system; this file does not replace it. Update stale update files when they conflict with the artifact policy or the Splash-relative context sweep, and mark superseded gates explicitly instead of deleting them.

Non-goals unless separately approved: a second inference runtime or wrapping MLX/llama.cpp in production; training or fine-tuning; changing the upstream artifact or its quantization; persistent Oxide-specific packing; weakening correctness for throughput; benchmark-only shortcuts on the production path; unrelated platforms or modalities.

## 10. References

- Oxide: <https://github.com/raduionita/project-oxide>
- Splash: <https://github.com/incoai/splash>
- Splash model loading: <https://github.com/incoai/splash/blob/main/docs/models.md>
- Splash performance: <https://github.com/incoai/splash/blob/main/docs/performance.md>
- Splash validation: <https://github.com/incoai/splash/blob/main/docs/validate.md>
- Qwen4: pin the exact revision used by each benchmark.

External docs are reference material, not evidence that Oxide behaves the same. Verify model semantics against the selected checkpoint and an independent reference.
