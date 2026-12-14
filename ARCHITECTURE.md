# Project Oxide — Architecture

**Status:** Active architectural contract  
**Primary objective:** Beat Splash on the same Apple Silicon machine using the same unchanged upstream model artifact and equivalent workloads.  
**Primary target:** Qwen4-35B-A3B on an M3 Max with 64 GB unified memory.  
**Performance goals:** more than **1,500 prompt-processing tokens/s** on a **131,072-token prompt**, and more than **250 sustained generated tokens/s** after that prompt.

This document supersedes older assumptions that made the Oxide slab a mandatory runtime format, prohibited direct GGUF support, or defined PP on a 4K prompt. Those assumptions are obsolete for the current objective.

## 1. Product and engineering objective

Oxide is a high-performance local LLM inference engine for Apple Silicon, implemented in Rust with project-owned Metal kernels. The immediate objective is to outperform Splash on the same physical machine, using the same upstream model artifact, equivalent prompt and generation workloads, and comparable measurement boundaries.

### 1.1 Hard performance goals

| Metric | Workload | Goal |
|---|---|---:|
| Prompt processing (PP) | Process exactly 131,072 prompt tokens from an uncached prompt | >1,500 tok/s |
| Token generation (TG) | Single-sequence sustained generation immediately after that prompt | >250 tok/s |

Record the actual device identifier and GPU core count; do not infer them from the product name. Record macOS build, Xcode/Metal and Rust toolchains, power mode, thermal state, and memory pressure.

PP and TG are independent metrics. Report TTFT separately. Do not substitute a 4K/8K prompt, synthetic repeated-token prompt, isolated kernel rate, short speculative burst, or aggregate multi-request throughput for either primary metric.

TG includes all work required to emit accepted output: proposal, target verification, selection, acceptance, correction, rollback/commit, state maintenance, synchronization, and required host/device transfers. A faster verifier microbenchmark is not a TG result.

A sustained run must expose steady-state behavior, thermal effects, and context growth. Record the generated-token count and final absolute position. Do not exceed validated checkpoint context/RoPE semantics merely to satisfy an arbitrary output-token count.

### 1.2 Competitive comparison with Splash

Splash is the performance reference, not a dependency or implementation substrate. Oxide remains an independent Rust + Metal inference engine.

A valid comparison requires:

1. Same physical machine and comparable system state.
2. Same exact upstream model artifact and revision, tokenizer, quantization, and prompt token sequence.
3. Same prompt length and generated-token count.
4. Same cache semantics. Primary PP must process the prompt; a prefix-cache hit is not prompt processing.
5. Comparable API/measurement boundaries. If boundaries differ, report both or align them.
6. Both engines fully ready and warmed before steady-state timing begins.
7. At least three interleaved paired runs (ABBA or randomized); report median, spread, and raw data.
8. No hidden differences in ANE/GPU use, speculative settings, KV precision, or residency. Record each engine's mode and settings.

Splash may spend substantial time loading files, preparing runtime layouts, compiling pipelines, and warming kernels. Record process startup, model read/load, runtime preparation, pipeline compilation, warm-up, steady-state PP, and steady-state TG as separate phases. Do not charge one-time Splash preparation to steady-state tok/s, and do not compare a cold Oxide run against a warmed Splash run. Do report startup separately as an operational metric.

Do not disable Splash's normal optimizations for the primary comparison. GPU-only or alternate-mode runs are diagnostic and must be labelled separately.

## 2. Non-negotiable model-artifact policy

### 2.1 Upstream artifacts are immutable

Oxide must run existing upstream model files unchanged. Eligible source artifacts include the upstream MLX distribution and upstream GGUF distribution, provided the selected artifact is supported by the model and can be loaded without changing its contents.

Prohibited for this objective:

- creating a new model/checkpoint file format;
- converting MLX to GGUF or GGUF to MLX;
- converting source weights into an Oxide-specific model pack/slab;
- offline or persistent repacking, reordering, transposing, or rewriting of model weights;
- re-quantization, quantization-tier changes, altered group sizes, changed scales/zero-points/biases, or rewritten weight codes;
- generating a second persistent copy of the model in a transformed layout;
- changing the upstream artifact to simplify Oxide's loader or kernels.

Source files are read-only. Pin the upstream repository, revision, file list, and hashes for reproducibility.

### 2.2 Runtime loading and execution

Oxide adapts its loader and execution path to the selected upstream artifact, not the artifact to Oxide.

Permitted: direct parsing/reading of the existing format; source-backed tensor views and Metal buffer mappings that preserve stored values; metadata/index structures describing source tensor locations; transient activation, KV, recurrent-state, routing, and speculative buffers; temporary threadgroup/register staging and on-the-fly decode/dequantization required by the original quantized representation; in-memory scheduling and kernel-specific views that do not create a persistent transformed model artifact or alter represented weights.

A temporary tile staged into threadgroup memory is execution scratch, not a model repack. A persistent full-model dequantized cache or transformed weight store is not permitted unless the user explicitly changes this policy. The loader must preserve source quantization semantics exactly.

### 2.3 Format support strategy

Do not assume MLX is always faster than GGUF, or vice versa. Select the artifact using measured same-machine evidence and ensure the Splash comparison uses the exact same artifact.

If Oxide already supports one eligible upstream artifact directly, use it unchanged for the first controlled baseline. If the best comparable artifact is unsupported, implement direct read support for that existing format. Do not introduce conversion or a private runtime format as a workaround.

Format parsing belongs in `oxide-io` or a narrowly scoped format adapter. Model semantics belong in `oxide-models`/`oxide-engine`; Metal execution belongs in `oxide-ops`/`oxide-kernels` and project-owned shader sources. Keep format-specific parsing out of hot inference loops.

## 3. System architecture and dependency boundaries

Oxide is a Rust workspace with Metal kernels. Maintain an acyclic dependency graph and keep low-level facilities below model and serving layers.

| Component | Responsibility |
|---|---|
| `oxide-metal` | Metal device, buffers, heaps, queues, events, residency, command encoding, pipeline and archive wrappers |
| `oxide-tensor` | Dtypes, shapes, strides, views, tensor metadata; no Metal calls |
| `oxide-io` | Direct source-format readers, tokenizer/config loading, tensor index, checkpoint fingerprints, asynchronous/streamed reads |
| `oxide-kernels` | Metal compilation, kernel signatures, specialization metadata and shader digests |
| `oxide-ops` | Operation interfaces, CPU references, Metal operation dispatch |
| `oxide-quant` | Decoders for upstream quantized encodings and KV codecs; no model-artifact rewriting |
| `oxide-models` | Architecture definitions, model metadata, reference semantics and registry |
| `oxide-engine` | Execution plans, model state, KV, recurrent state, scheduler, sampler, speculative decoding, metrics and resource governance |
| `oxide-serve` | HTTP serving and API compatibility |
| `oxide-cli`, `oxide-tui`, `oxide-gui` | User-facing interfaces and operational tooling |
| `metal/` | Project-owned Metal shader sources |
| `xtask/` | Build, shader, digest, CI and benchmark orchestration |

Conceptual dependency direction:

```text
oxide-metal ─┐
oxide-tensor ├─> oxide-kernels ─> oxide-ops ─> oxide-models ─> oxide-engine ─> serving/interfaces
oxide-io ────┘                    oxide-quant ────────────────┘
```

The exact crate graph may differ; preserve the principle that low-level crates do not depend on engine/model crates. No MLX, llama.cpp, C++, or Python inference runtime is permitted in production. Reference implementations and offline analysis tools may be used for validation, not as runtime dependencies.

## 4. Model execution architecture

### 4.1 Execution principles

- One engine actor owns mutable model/GPU state for a model instance.
- Scheduling, command submission, I/O, and synchronization are explicit.
- Reuse plans and allocations across tokens and requests.
- Keep the token hot path allocation-free or allocation-bounded.
- Avoid unbounded host/GPU round trips and unnecessary synchronization.
- Keep data on the GPU when the next operation can consume it there.
- Treat unified memory as shared physical memory, not as permission to ignore ownership, residency, lifetime, or synchronization.
- Use explicit buffer leases; resources outlive every encoded command that references them.
- Charge persistent and transient allocations to a memory ledger; refuse unsafe admission rather than relying on uncontrolled swapping.

### 4.2 Qwen4-35B-A3B

Qwen4-35B-A3B is the immediate performance target. Checkpoint metadata is authoritative for layer schedule, dimensions, quantization, tokenizer, RoPE, context, recurrent components, and sparse-attention semantics. Do not hard-code architecture assumptions based only on a model name or secondary documentation.

The repository contains Qwen4 host execution, batched GPU execution, speculative decoding, DFlash2/MTP-related code, and QSA-related code. Their presence does not prove that every production path uses correct semantics or that the implementation is optimal.

For every execution mode, establish and test the complete path: prefill; single-token decode; batched target verification; speculative proposal; accept/reject; commit and rollback; context growth; memory pressure/streaming; final-logit/sampler path.

### 4.3 Sparse attention and long context

QSA is a model semantic, not an optional optimization that may be approximated away. Reproduce the checkpoint's indexer, block grouping, scoring, top-block selection, causal treatment of the current partial block, and attention semantics.

QSA must be consistent across prefill, decode, verification, speculative commit, rollback/replay, and alternate execution paths. A dense fallback is valid only when mathematically equivalent and explicitly selected; it must not change model semantics.

Measure long-context performance at the actual 131,072-token prompt length. Context extension, RoPE scaling, KV format, and maximum positions must come from validated checkpoint semantics. A development cap may be a resource policy, but must not be misrepresented as the model's native context limit.

### 4.4 Prefill

The primary PP workload is a single uncached 131,072-token prompt. Measure the complete prefill path, including all required QSA/indexer work. Report tokenization separately if it is outside the engine's PP boundary.

Maximize weight reuse across rows and minimize per-row overhead. Investigate dense projection tiling/weight staging; expert routing and grouped MoE; expert-row imbalance/padding; fused elementwise operations and normalization; QSA indexer/selection and sparse-attention tile geometry; activation/intermediate traffic; launch/command-buffer overhead; host-side planning and synchronization.

Do not optimize only a 4K path and extrapolate to 128K. A kernel that wins in isolation may lose in a full pass due to register pressure, occupancy, staging instructions, memory traffic, or dispatch overhead.

### 4.5 Decode and speculative generation

Plain decode is a baseline and correctness reference. Sustained TG above 250 tok/s is expected to require effective reuse of target-model weights across candidate rows, or another measured strategy that reduces target-model cost per output.

The speculative path includes proposal generation, candidate selection/tree construction, target forward/verification, acceptance decision, accepted-prefix commit, correction-token handling, recurrent-state/KV rollback, and next-cycle setup/synchronization.

Optimize accepted tokens per unit wall-clock time, not acceptance length in isolation. Record acceptance by prompt class and position. Synthetic repeated-token prompts are useful for controlled tests but are not headline evidence.

Avoid transferring `rows × vocabulary` logits to the host when the GPU can compute argmax, acceptance, or accepted-prefix metadata in place. For a large vocabulary, this transfer can dominate speculative throughput and memory traffic.

Snapshot/restore must cover every recurrent component and logical position. Accepted-prefix commit should avoid replaying already-computed work where a correct state-materialization strategy exists. Stale KV or recurrent state beyond the restored logical position must never be visible to subsequent rows.

### 4.6 MoE execution

MoE is a first-class performance path. Profile actual routed token distributions, not idealized uniform expert loads. Measure and reduce expert-row padding/under-filled tiles; routing/count/prefix/scatter/gather overhead; repeated weight staging; synchronization; host round-trips; load imbalance and tail experts.

Preserve deterministic routing/reduction semantics where required. Dispatch geometry is part of the kernel contract: validate thread IDs and bounds before changing grid or threadgroup dimensions.

## 5. Memory, residency, and resource governance

Memory planning accounts for source model residency, Metal buffers, activations, KV, QSA/indexer state, recurrent state, draft/proposer state, speculative snapshots, scratch, command resources, and temporary I/O buffers.

1. Source model files remain read-only.
2. Do not create a persistent transformed copy of model weights.
3. Tensor views may reference source-backed storage; lifetime is explicit.
4. Streamed data remains valid until all commands using it complete.
5. Eviction removes residency; it never mutates or writes back source weights.
6. KV/recurrent state and scratch are runtime state, not model artifacts.
7. All allocations are charged to the memory ledger.
8. Use process-available memory and Metal resource limits for admission.
9. Avoid OS swapping as implicit memory management.
10. Report resident versus streamed operation in every benchmark.

If the model cannot fit fully resident, streaming is an explicit, measured mode. Do not mix resident and streamed results in the same headline number.

## 6. Numerical correctness and model fidelity

Performance changes preserve model semantics and the selected upstream artifact's quantization. No re-quantization or modification of model codes/scales/zero-points/biases; no silent lowering of activation, accumulation, or KV precision; no approximate shortcut in target acceptance for exact-greedy claims; deterministic reduction order where required.

Every precision/layout/fusion change needs a trusted-reference comparison and model-specific quality-floor validation. Bitwise equality may be claimed only when a bitwise test proves it. Top-1 agreement alone is insufficient to establish numerical equivalence.

Maintain separate validation for model fidelity, exact greedy generation, stochastic distributional correctness, and performance.

## 7. Metal kernel architecture and engineering rules

Metal source in this repository is authoritative. Build shaders through the repository kernel build system; keep signature metadata and `kernels.lock` digests synchronized.

- Use SIMD-group operations for reductions and data exchange where appropriate.
- Prefer FP32 accumulation unless a validated numerical contract permits otherwise.
- Use function constants for a bounded set of justified specializations.
- Keep threadgroup memory and register use compatible with target-GPU occupancy.
- Static threadgroup memory follows repository convention; larger scratch uses the declared dynamic path.
- Treat dispatch width, grid shape, threadgroup size, and kernel bounds as one contract.
- Avoid nondeterministic floating-point atomics where deterministic results are required.
- Capability-gate newer Metal features; maintain a tested Apple9/M3 path.
- Do not copy competitor tile geometry blindly. Test the hypothesis in Oxide and retain only when end-to-end measurements support it.

A kernel optimization is not accepted solely because a microbenchmark improves. It must improve or enable complete PP/TG without correctness, memory, or stability regressions.

## 8. Benchmarking and evidence

Every benchmark record identifies repository commit/dirty status; binary and Metal-library digests; exact model repository/revision/artifact/quantization/tokenizer and source-file hashes; device/GPU core count/unified memory/macOS/Xcode/Rust versions; prompt hash and token count; generated-token count and final position; PP/TTFT/TG boundaries; cache/warm-up/residency; KV/recurrent precision and QSA configuration; proposer/verifier settings and acceptance; ANE/GPU mode; memory pressure, power/thermal state and run order; raw timing series, repetitions, median and spread.

Protocol:

- Pin the prompt as token IDs or provide a deterministic tokenizer path and corpus hash.
- PP processes exactly 131,072 tokens without a prefix-cache hit.
- TG begins from the resulting model state and uses one sequence.
- Include all speculative work and synchronization in TG.
- Warm each engine before steady-state timing; record warm-up separately.
- Run at least three paired/interleaved comparisons (ABBA or randomized).
- Report median and variation; never report only the best run.
- Repeat after thermal stabilization and note throttling.
- Preserve historical results; append new evidence with commit/environment identity.
- Synthetic prompts are labelled microbenchmarks or diagnostics only.

Keep separate result categories for startup/model-load; runtime preparation/pipeline compilation; warm-up; uncached 131,072-token PP; sustained single-sequence TG after that prompt; TTFT; correctness/floor results; microbenchmarks/per-kernel profiles. Never combine startup with steady-state throughput or use warm-up to inflate measured work.

## 9. Planning and implementation authority

- `ARCHITECTURE.md`: cross-version architecture, constraints, execution contracts and benchmark methodology.
- `AGENTS.md`: operational contract for contributors and agents.
- `docs/implementation/README.md`: version index and planning policy.
- `docs/implementation/<version>/SPECS.md`: scope and measurable acceptance criteria.
- `TASKS.md`: ordered, atomic implementation work.
- `DECISIONS.md`: binding decisions and rejected alternatives.
- `VALIDATION.md`: commands, protocol, results and evidence.

Keep `docs/implementation/` as the detailed planning/evidence system. Do not replace it with a new root plan. Update stale version documents when they conflict with the new artifact policy or primary 128K PP target. Preserve old benchmark records as historical data and mark superseded gates explicitly; do not rewrite history.

The active Qwen4 plan must define PP on the 131,072-token prompt, TG after that prompt, the exact upstream artifact, and a fair Splash comparison. Old version numbers or gate definitions do not override the current user-approved objective.

## 10. Explicit non-goals

Unless separately approved, the immediate objective does not authorize a second inference runtime or wrapping MLX/llama.cpp as production; model training/fine-tuning; changing the upstream artifact or quantization; persistent Oxide-specific model packing/repacking; weakening correctness for throughput; benchmark-only shortcuts in production; or unrelated modalities/platform targets that do not advance Apple Silicon inference.

## 11. References

- Oxide: <https://github.com/raduionita/project-oxide>
- Splash: <https://github.com/incoai/splash>
- Splash model loading: <https://github.com/incoai/splash/blob/main/docs/models.md>
- Splash performance: <https://github.com/incoai/splash/blob/main/docs/performance.md>
- Splash validation: <https://github.com/incoai/splash/blob/main/docs/validate.md>
- Qwen4 upstream model: pin the exact revision used by each benchmark.

External documentation is reference material, not proof that Oxide implements the same behavior. Verify model semantics against the selected checkpoint and an independent reference.
