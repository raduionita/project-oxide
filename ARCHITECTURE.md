# Oxide — System Architecture

**Status:** Cross-version architectural reference  
**Repository state reviewed:** `raduionita/project-oxide`, commit `215017c4262f7bef7365b66cbf62135637bd7fd9` (2026-12-12)  
**Canonical location:** repository root. Version-specific objectives and execution plans live under `docs/implementation/<version>/`.

This document describes the architecture that is intended to remain stable across releases, records the implementation boundaries visible in the reviewed repository, and identifies important gaps between the current implementation and the supported model architecture. It is not a substitute for source inspection: code is authoritative when this document and the repository disagree.

## 1. System purpose and constraints

Oxide is a native Rust + Metal inference engine for large language models on Apple Silicon. The intended platform family is M3/M4/M5, with M3 Apple9 as the canonical compatibility and performance floor. The primary development machine used by the current Qwen4 performance work is an M3 Max with 64 GB unified memory.

Architectural constraints:

- Rust host implementation; Metal Shading Language kernels owned by this project.
- No MLX, llama.cpp, C++ or Python inference runtime in production.
- Apple Silicon unified memory is treated as one physical memory system, but host and Metal resource ownership, residency and synchronization remain explicit.
- A model is selected by its structural/configuration/quantization fingerprint, not by its repository name.
- Unsupported architecture, quantization or device capability must produce a visible refusal. Never silently fall back to an unqualified slow or semantically different path.
- Correctness and numerical quality are release requirements. Performance claims require reproducible end-to-end measurements.
- The current 1.0.6 Qwen4 release is an explicit exception to the general pre-1.3 performance-reporting policy: its PP and TG performance goals are release gates. See §9.

## 2. Workspace and dependency architecture

The workspace is split by responsibility:

| Crate / directory | Responsibility |
|---|---|
| `oxide-metal` | Metal device, buffers, queues, heaps, residency, events, command encoding, pipeline and archive wrappers |
| `oxide-tensor` | Dtypes, shapes, strides, views and tensor metadata; no Metal calls |
| `oxide-io` | Safetensors, model config, tokenizer, fingerprints, slab/pack support, SSD reads and load estimates |
| `oxide-kernels` | Metal compilation, kernel signature manifest and kernel digests |
| `oxide-ops` | Operation interfaces, CPU references and Metal operation implementations |
| `oxide-quant` | Affine 2/4/6/8-bit quantization, KV codecs and calibration |
| `oxide-models` | Model architecture definitions, reference model and registry-facing model metadata |
| `oxide-engine` | Execution plans, model state, KV, scheduler, sampler, speculative decoding, metrics and resource governance |
| `oxide-serve` | Axum HTTP serving: OpenAI, Anthropic and Ollama-compatible APIs |
| `oxide-cli` | Command-line interface and operational tools |
| `oxide-tui` | Terminal interface |
| `oxide-gui` | Tauri desktop shell |
| `metal/` | Project-owned Metal shader sources, grouped by operation family |
| `xtask/` | Build, shader, digest, CI and benchmark orchestration |

Dependency direction is acyclic:

```text
metal → tensor → kernels → ops → models → engine → {serve, cli, tui, gui}
  io sits beside metal; quant sits beside ops
```

Do not add a dependency back-edge. Shared low-level functionality belongs in the appropriate lower layer, not in a model-specific crate that higher layers must import.

## 3. Model ingest, storage and memory

### 3.1 Source and runtime formats

The source checkpoint format is `config.json` + `*.safetensors` + tokenizer files. Hugging Face cache content is read-only and must never be modified.

The preferred runtime artifact is the Oxide slab under:

```text
~/.oxide/models/<org>/<name>-oxide/
├── manifest.json
├── dense.safetensors
├── experts/layer_NN.slab
└── ple.slab
```

The manifest describes format version, model fingerprint, quantization plan, per-slot bit width, residency classes, capability sections and record digests. Expert records are contiguous, page-aligned and independently checksummed. Streaming reads a bounded expert region; it does not mutate source weights.

The current format policy is one ingest format and one runtime format. GGUF, MXFP4/NVFP4, AQLM/QTIP and Core ML are not runtime inference formats. Foreign formats, if supported in the future, are converted at pack time rather than read in the inference hot path.

### 3.2 Memory and ownership invariants

1. One `MTLBuffer` per safetensors shard; tensors are offset views into that buffer.
2. A streamed expert must not alias a mapping or buffer that can be evicted while an encoded command can still read it.
3. A `BufferLease` is released only after the command buffer that uses it has completed.
4. Expert weights are immutable. Eviction drops a resident slot; it never writes model weights back.
5. KV is the only inference state intended to spill to disk.
6. Every persistent and transient allocation is charged to the memory ledger, including chunk scratch, recurrent snapshots, QSA/indexer buffers and speculative draft state.
7. Admission control refuses an allocation that exceeds the declared budget; it must not rely on uncontrolled OS swapping.
8. `os_proc_available_memory()` is the source of process headroom, not the sum of static `sysctl` memory totals.
9. HF cache paths remain read-only; application state belongs under `~/.oxide`.

### 3.3 Residency

Residency is per weight/state family, not a single global switch. Dense matrices, routed experts, PLE, attention/indexer state, KV, recurrent state, scratch and draft weights have different lifetimes and budgets.

Resident and streamed variants should share the same operation semantics and, where feasible, the same kernel family. A streamed benchmark must be labelled as such; it must not be mixed into the resident Q4 M3 Max headline result.

## 4. Inference execution architecture

### 4.1 General execution model

One engine actor owns the mutable model/GPU state and is the only encoder for that model instance. A scheduler owns request queues and slots. Blocking SSD I/O runs on a bounded pool, not on the async runtime. Queue ordering and cross-queue dependencies use explicit Metal events or equivalent synchronization.

Hot paths should reuse preallocated buffers and plans. Avoid per-token heap allocation, per-token pipeline construction, unbounded CPU/GPU round trips and accidental full-buffer copies.

### 4.2 Qwen4-35B-A3B model shape

The target checkpoint is Qwen4-35B-A3B: 40 decoder layers, hidden width 2048, vocabulary 248,320, 256 routed experts with top-8 routing plus a shared expert, four hyper-connection streams, and PLE. The official layer schedule is ten repetitions of three Gated DeltaNet (GDN) layers followed by one Qwen Sparse Attention (QSA) layer, with the MoE block associated with each mixer.

QSA is not interchangeable with ordinary full-history attention. The published Qwen4 design groups indexer keys in four-token blocks and selects up to 512 blocks (up to 2,048 source tokens) per query, with causal handling of the current partial block. The checkpoint's indexer geometry, weights and scoring semantics are part of the model architecture.

**Current implementation gap at the reviewed commit:** `Qwen4Config` records layer kinds and ordinary attention geometry but has no explicit QSA indexer geometry. `AttnWeights` holds Q/K/V/O and norms, and `qwen4_gpu/batch.rs::plan_attn` dispatches `q4_attn_decode_rows`. That Metal kernel iterates the cached positions in strides across the full sequence. The current target path therefore does not implement the Qwen4 sparse indexer/top-block selection path. Do not claim native QSA behaviour or 128K+ production performance until the indexer is loaded, selected blocks are computed and QSA is validated against an independent implementation.

### 4.3 Prefill path — current implementation

`Qwen4Model::prefill` uses the resident GPU batch path when available and processes input in chunks bounded by `PREFILL_BATCH` (currently 1,024 rows). The batched execution plan is built in `crates/oxide-engine/src/qwen4_gpu/batch.rs` and uses:

- Batched Q4 dense projections via `gemm_q4_simd` family kernels.
- Deterministic split-K partials and fixed-order reduction.
- Row-batched norms, hyper-connection operations, GDN convolution/scan and attention operations.
- GPU router logits, top-k routing, expert count/prefix/scatter, grouped expert gate/up/down and fixed-order reduction.
- Final-row logits for ordinary prefill; per-row logits for block verification.

The streamed prefill path is separate and currently remains token-oriented in the model wrapper. Any claim about resident batched PP must identify that path and must not silently include streamed performance.

### 4.4 Decode path — current implementation

Plain Qwen4 greedy decode uses the single-token target path. The recorded Q4 baseline is approximately 92–101 tok/s on the M3 Max under the 1.0.5 benchmark conditions. The current model path moves roughly 1.89 GB of active Q4 weights per decode token according to the existing plan analysis. The microbenchmark bandwidth is not the same as end-to-end model bandwidth; decode claims must report effective in-plan bytes/s and the dominant operation families.

### 4.5 Speculative and block verification

The speculative framework separates proposal, target verification and acceptance. Proposers may be approximate; accepted output must obey the configured verifier. The Qwen4 block-verification path batches candidate token rows through the target so one Q4 weight read can serve multiple rows.

Current reviewed implementation:

- `Qwen4Gpu::forward_verify` uses the batched chunk plan and returns per-row vocabulary logits.
- The recurrent snapshot includes GDN convolution state, GDN recurrent state and PLE recurrent state. Host-side mark metadata carries position and PLE history/segment.
- KV rows after a restored logical position are expected to be overwritten and excluded by causal lengths; KV is not copied wholesale for rollback.
- `SpecDecoder::run_block` currently compares row argmax values on the host and limits block size to `MAX_BLOCK_ROWS` (64). The standalone `qwen4_verify` example exercises the lower-level model methods directly and can use larger verification blocks. These are not equivalent production interfaces.
- `forward_verify` currently materializes `rows × vocab` float logits on the host. At vocabulary 248,320 this scales to about 0.95 MiB per row (before allocator overhead); a 64-row block is about 60.6 MiB. This readback is a primary target for GPU-side accept reduction.

Snapshot and restore commands are enqueued on the model's cached queue. The current API commits them without waiting for completion. Same-queue ordering may preserve correctness, but benchmark phase timing and cross-command dependencies must be verified explicitly. Do not assume the measured host enqueue time is the GPU snapshot time.

Block verification is a greedy exactness claim in the current throughput benchmark: for every emitted token, the token must equal target Q4 sequential-greedy output. The general stochastic speculative verifier is a separate API and distributional contract; do not conflate these two claims.

## 5. Numerical and quantization contract

The Qwen4 performance work targets the pinned Q4 affine, group-64 checkpoint. It must not improve TPS by changing its target weight codes/scales/biases, changing quant group size, silently using a lower-bit expert tier, or weakening the established Q4 floor.

The existing floor `tests/floors/qwen4-35b-a3b.json` sets:

- `min_top1 = 1.0`
- `max_mean_kl = 1e-8`
- `max_p99_kl = 1e-7`
- zero far top-1 flips

The recorded floor is substantially better than its limits (mean KL `7.953e-11`, p99 KL `5.64e-10`, zero top-1 flips). Preserve those thresholds. Any activation precision, accumulation order, KV codec, kernel layout or approximation change needs a separate reference comparison and must pass the same or stricter model-specific floor.

Use deterministic reduction order where promised. A claim of bitwise equality must have a test that compares bitwise against the declared reference; do not infer equality from a small numerical error or matching top-1 alone.

## 6. Metal implementation rules

- Build Metal sources to AIR/metallib through the kernel build system; checked-in Metal sources are the source of truth.
- Every kernel has a signature/manifest entry and a digest in `kernels.lock`.
- Static threadgroup memory is limited to 16 KiB by repository convention; larger scratch must use the supported dynamic threadgroup-memory path and be declared by the host plan.
- Use SIMD-group operations for lane exchange/reduction where appropriate; use FP32 accumulation unless a precision change has a passing reference floor.
- Function constants carry supported specialization dimensions; do not proliferate near-duplicate kernels without a profile proving the need.
- M5/Metal 4 tensor operations are capability-gated. M3/Apple9 remains the canonical fallback and must not regress due to an M5-only design.
- Avoid nondeterministic floating-point atomics for reductions where deterministic ordering is required.

## 7. Benchmarking and performance evidence

A performance number is meaningful only with its workload and environment attached. Every benchmark record must identify:

- Git commit, release binary hash and Metal library digest.
- Exact model/checkpoint revision, quant bits and group size.
- Device model, GPU core count, unified memory, macOS build and Rust/toolchain version.
- Prompt corpus identity/hash, actual token count, decode token count and context positions reached.
- Resident/streamed path, cache state, warm-up policy and memory pressure.
- Power/thermal state and benchmark ordering.
- Independent repetitions, raw timings and the aggregate statistic.
- PP, TTFT and TG reported separately; TG includes draft, selector, target verification, correction/rollback and synchronization costs.
- Effective model-plan bandwidth and per-kernel or per-family timing where relevant.

Do not use a repeated-token synthetic prompt as the headline performance corpus. It is useful for deterministic kernel smoke tests and best-case acceptance probes, but it overstates n-gram/PLE reuse and is not representative of coding or repository prompts.

Use ABBA interleaving for baseline/candidate comparisons and at least three independent repetitions. Do not compare numbers from different commits unless both arms are rerun under the same protocol. Report median and tail behaviour; do not publish the fastest run alone.

## 8. Implementation-plan authority

- `ARCHITECTURE.md` (this file) is the cross-version architecture and invariant reference.
- `docs/implementation/README.md` is the version index and planning policy.
- `docs/implementation/<version>/SPECS.md` defines version scope, contracts and exit gates.
- `TASKS.md` breaks the specification into ordered, atomic tasks and records verified status.
- `DECISIONS.md` records binding decisions, rejected alternatives and unresolved choices.
- `VALIDATION.md` defines reproducible tests, benchmark procedures and measured evidence.

A roadmap item is not an implementation contract. An implementation task is not complete because code compiles. The relevant exit gates must be executed and their evidence recorded.

## 9. Performance policy and the 1.0.6 exception

The general roadmap reserves cross-model performance regression gates for 1.3.0, after the three target model paths are functionally onboarded. That policy still applies to generic cross-model ranking and regression gates.

**Qwen4 1.0.6 is an explicit model-specific exception:** the user has set hard performance objectives for this update:

- Prompt processing (PP): target **1,500 tokens/s**; the phrase “close to 1,500” is operationalized in the 1.0.6 spec as a release floor of **1,350 tokens/s** (90% of target), with 1,500 as the target/desired median.
- Token generation (TG): **250 generated tokens/s sustained**, single sequence, not a burst and not aggregate multi-request throughput.

These are end-to-end model metrics, not isolated GEMM/GEMV or speculative-verifier microbenchmarks. The 1.0.6 specification fixes the primary prompt/context conditions and the release acceptance protocol. A 250 tok/s result on a synthetic repeated-token prompt or a short block-verify microbenchmark is not sufficient.

The TG proof requires a real 131,072-token coding/repository prompt and at least 75,000 generated tokens, which carries the sequence beyond 128K context. The engine must implement the model's actual QSA semantics and support correct dynamic context/memory planning for this run. The Qwen4 model's published maximum context is 1,048,576 tokens; use the checkpoint's official RoPE/context settings and validate them, not a hard-coded context override.

The 1.3.0 cross-model performance baseline remains a separate gate. It cannot be used to defer or waive the explicit 1.0.6 Qwen4 targets.

## 10. Explicit non-goals

Unless introduced by a version-specific specification, do not add vision, audio, video, VAE/DiT, model training/fine-tuning, x86 builds, M1/M2 tuning, private ANE APIs, or a second inference runtime/container. Do not add a new kernel family solely because a reference project uses it; prove the need with Oxide's own measurements.

## 11. Primary references

- Qwen4-35B-A3B model/config documentation: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Qwen4 overview: <https://huggingface.co/blog/qwen4>
- vLLM Qwen4 architecture/serving notes: <https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html>
- Repository implementation and measurements at the reviewed commit, especially `crates/oxide-engine/src/qwen4.rs`, `qwen4_gpu.rs`, `qwen4_gpu/batch.rs`, `spec/`, `dflash2.rs`, `metal/qwen4/`, `metal/gemm/`, `tests/floors/` and `tests/bench/`.
