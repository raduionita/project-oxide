# Architecture

Oxide is a layered Rust + Metal LLM inference engine for Apple Silicon arm64. This file summarizes the crate graph, execution flows, invariants and known gaps so agents can orient quickly. For code changes, read the nearest crate `README.md` and treat source as the source of truth. See [README.md](README.md) for build and usage.

## Overview

Oxide is a Cargo workspace. Shared tensor and quantization types sit at the bottom, model loading and memory planning stay on the host, Metal kernels and their CPU references sit behind a narrow wrapper, and `oxide-engine` owns runtimes, scheduling, memory governance, speculative decoding and streaming. CLI, HTTP, TUI and GUI surfaces sit on top.

Two executable paths exist:
- Dense CPU reference transformer (`oxide-models`) for correctness gates, graph execution and `oxide run --reference-demo`.
- Qwen4 hybrid attention, gated DeltaNet and PLE runtime (`oxide-engine::qwen4`, `oxide-engine::qwen4_gpu`) with Metal decode, prefill, verification and optional `DFlash2` or MTP speculative decoding.

## Dependency Flow

Dependency edges below match each crate's `Cargo.toml` normal dependencies. Use "Depends on" to see what a crate may call, and "Used by" to judge change blast radius. Rows run bottom-up from foundation to entrypoints.

| Layer | Crate | Depends on | Used by | Role / boundary |
| --- | --- | --- | --- | --- |
| Foundation | `oxide-tensor` | none | `oxide-io`, `oxide-quant`, `oxide-models`, `oxide-ops`, `oxide-engine`, `oxide` | Shared `Bytes`, `DType`, `Shape`, `Layout`, quantization vocabulary |
| Host data | `oxide-io` | `oxide-tensor`, `oxide-quant` | `oxide-models`, `oxide-engine`, `oxide-serve`, `oxide-chats`, `oxide-client`, `oxide-ui`, `oxide`, `xtask` | Config, safetensors and GGUF input, index, slab, tokenizer; never touches GPU |
| Quantization | `oxide-quant` | `oxide-tensor` | `oxide-io`, `oxide-models`, `oxide-ops`, `oxide-engine`, `oxide`, `xtask` | Affine and GGML block reference decoders, KV codecs, quality ladder, plans; no Metal |
| Metal FFI | `oxide-metal` | none | `oxide-ops`, `oxide-engine`, `oxide-serve`, `oxide` | Only crate calling Objective-C and Metal APIs |
| Metal build | `oxide-kernels` | none (build script compiles `metal/**/*.metal`) | `oxide-ops`, `oxide` (dev dependency of `oxide-engine`) | Embeds `default.metallib`, exposes digest and availability |
| Ops | `oxide-ops` | `oxide-tensor`, `oxide-metal`, `oxide-kernels`, `oxide-quant` | `oxide-engine`, `oxide` | Deterministic CPU reference ops and GPU kernel wrappers |
| Models | `oxide-models` | `oxide-tensor`, `oxide-io`, `oxide-quant` | `oxide-engine`, `oxide-serve`, `oxide` | Dense reference transformer; no Metal |
| Engine | `oxide-engine` | `oxide-metal`, `oxide-tensor`, `oxide-io`, `oxide-models`, `oxide-ops`, `oxide-quant` | `oxide-serve`, `oxide` | Runtimes, graph, scheduler, KV, memory, speculative decoding, streaming; no unsafe code |
| Serving | `oxide-serve` | `oxide-engine`, `oxide-io`, `oxide-metal`, `oxide-models` | `oxide` | Loader, engine supervisor, stateless HTTP routes and dialect adapters |
| Client | `oxide-client` | `oxide-io` | `oxide-ui`, `oxide` | Typed HTTP/SSE client, runtime discovery, attach/spawn lifecycle |
| Chats | `oxide-chats` | `oxide-io` | `oxide-ui`, `oxide` | Versioned chat files, recent index, locking, settings |
| UI | `oxide-ui` | `oxide-chats`, `oxide-client`, `oxide-io` | `oxide` | Loopback UI host, token auth, routes, streaming proxy |
| Binary | `oxide` | all workspace crates | none | CLI commands, TUI modules, Tauri desktop shell and headless frame gate |
| Automation | `xtask` | `oxide-io`, `oxide-quant` | none | Digest, floors, benchmarks, fuzzing, packaging and CI checks |

Agent notes:
- `oxide-io` maps safetensors shards without copying weights and parses GGUF headers without reading tensor bodies; `oxide-io`, `oxide-quant`, `oxide-models` and `oxide-tensor` never issue Metal work.
- `oxide-kernels` compiles project-owned Metal sources into an embedded `default.metallib`, and `oxide-ops` exposes deterministic CPU reference kernels plus wrappers around the GPU kernels.
- `oxide-engine` composes host, model and ops crates and contains no unsafe code.
- `oxide` is the single user-facing binary; `oxide-serve` and `oxide-ui` are library surfaces consumed through it. `--no-default-features` builds `oxide` without the Tauri desktop shell.
- When changing crate dependencies, update `Cargo.toml` first and keep this table in sync.

## Workspace Map

| Path | Crate or directory | Responsibility | Documentation |
| --- | --- | --- | --- |
| `crates/oxide-tensor` | library | Shared `Bytes`, `DType`, `Shape`, `Layout`, and quantization vocabulary | [crates/oxide-tensor/README.md](crates/oxide-tensor/README.md) |
| `crates/oxide-io` | library | MLX config, safetensors and GGUF metadata, index, estimates, slab container, cache, tokenizer, fuzzing | [crates/oxide-io/README.md](crates/oxide-io/README.md) |
| `crates/oxide-metal` | library | Rust wrapper over Objective-C and Metal device, buffers, queues, pipelines, heaps, ICBs, residency, events | [crates/oxide-metal/README.md](crates/oxide-metal/README.md) |
| `crates/oxide-kernels` | build script + library | Compiles `metal/**/*.metal`, embeds the metallib, exposes source digest and availability | [crates/oxide-kernels/README.md](crates/oxide-kernels/README.md) |
| `crates/oxide-quant` | library | Affine quantization, KV cache codecs, quality ladder, per-module quantization plans | [crates/oxide-quant/README.md](crates/oxide-quant/README.md) |
| `crates/oxide-models` | library | Host reference transformer with dense attention, GQA, RoPE, RMSNorm, SwiGLU, and flat KV | [crates/oxide-models/README.md](crates/oxide-models/README.md) |
| `crates/oxide-ops` | library | Deterministic CPU reference ops and Metal kernel wrappers plus candidate registry | [crates/oxide-ops/README.md](crates/oxide-ops/README.md) |
| `crates/oxide-engine` | library + soak binary | Graph executor, Qwen4 host and GPU runtimes, speculative decoding, KV cache, scheduler, memory governor, metrics, sampling, reasoning, logging | [crates/oxide-engine/README.md](crates/oxide-engine/README.md) |
| `crates/oxide-serve` | library | Model loader, engine supervisor, stateless inference routes, OpenAI/Anthropic/Ollama compatibility and usage metadata | [crates/oxide-serve/README.md](crates/oxide-serve/README.md) |
| `crates/oxide-chats` | library | Frontend-owned versioned chat files, recent index, locking, recovery and settings | [crates/oxide-chats/README.md](crates/oxide-chats/README.md) |
| `crates/oxide-client` | library | Typed HTTP/SSE client, runtime discovery, attach/spawn lifecycle and ownership tracking | [crates/oxide-client/README.md](crates/oxide-client/README.md) |
| `crates/oxide-ui` | library + embedded assets | Shared loopback UI host, token auth, security headers, chat/settings routes and streaming proxy | [crates/oxide-ui/README.md](crates/oxide-ui/README.md) |
| `crates/oxide` | binary `oxide` | Single user-facing binary with `serve`, `web`, `tui`, `gui`, `download`, `stop`, `version`, `info`, `bench`, `model`, `logit` and `run` commands, TUI modules, Tauri shell and headless frame gate | [crates/oxide/README.md](crates/oxide/README.md) |
| `xtask` | workspace automation | Shader digest, floors, benchmarks, ladder, fuzzing, soak, TUI gate, packaging, CI | [xtask/README.md](xtask/README.md) |
| `metal` | Metal shader sources | Project-owned kernels for GEMV, GEMM, fused ops, Qwen4, QSA, tree verification, DFlash2, spec acceptance, RNG, and benchmarks | [metal/README.md](metal/README.md) |
| `tests` | repository fixtures | Golden logit fixtures and bench output locations | [tests/README.md](tests/README.md) |
| `scripts` | conformance and benchmark helper | `mlx-lm` logit dump script for external reference comparison and the Oxide versus Splash benchmark harness | [scripts/README.md](scripts/README.md) |

Nested subsystem docs:
- [crates/oxide-engine/src/spec/README.md](crates/oxide-engine/src/spec/README.md): speculative decoder, proposal sources, acceptance rules and tree verification.
- [crates/oxide-engine/src/qwen4_gpu/README.md](crates/oxide-engine/src/qwen4_gpu/README.md): pre-encoded Qwen4 GPU plan, decode, prefill, batch, verify and expert staging.
- [crates/oxide-engine/examples/README.md](crates/oxide-engine/examples/README.md): benchmark and diagnostic examples for kernels, Qwen4, verification, trees and drafts.

## Core Execution Flows

### Model inspection and planning

`oxide model inspect` reads either `config.json` plus safetensors headers or a GGUF header and tensor table through `oxide-io`. GGUF inspection reports stored types, split files and metadata without reading weight bodies. MLX planning uses `config.json` and shard headers; `oxide model pack` and `oxide model conform` remain affine MLX tools.

### Reference graph execution

`oxide_models::ReferenceModel` implements the dense reference transformer in host `f32`. `oxide_engine::graphs::dense_attention` builds a static graph matching reference tensor names, `Executor` runs it with CPU ops, and `GraphSession` drives streaming, stopping and timing for the CLI reference demo. Golden tests compare reference logits, graph execution logits and the on-disk `OXL1` logit dump format.

### Qwen4 inference

Qwen4 weights load from an MLX-style 4-bit affine checkpoint or a GGUF file. GGUF tensors stay in supported GGML block formats and project through the native `gemv_ggml` Metal kernel. The host path keeps one weight copy and uses Metal GEMV for linear projections while doing routing, norms, recurrent GDN steps, hyper-connections, PLE and short-context attention on the host. The MLX path also has a pre-encoded GPU plan with decode steps, chunked prefill, batched rows, target and tree verification, KV snapshots and slab-backed expert slots. GGUF weights currently use the host plan. Speculative decoding can drive `NgramProposer`, `DFlash2Proposer` or the Qwen4 MTP head through `SpecDecoder`; every proposal is verified against the target model.

### Serving

`oxide serve` loads one model at a time behind a supervisor with idle, loading, ready and error states. It exposes stateless inference endpoints for the OpenAI, Anthropic and Ollama dialects plus `/oxide/v1/complete`, `/oxide/v1/meta`, `/oxide/v1/models`, `/oxide/v1/models/load` and `/oxide/v1/usage`. Concurrent requests share the loaded model while switching refuses to drain active work; draft and LoRA runs pin the model. Responses stream reasoning and content separately, report PP, TTFT and TG, and sample live RAM and Metal memory. Spawned servers exit on stdin EOF, standalone servers handle Ctrl-C and SIGTERM gracefully, and server files live under `~/.oxide/run`.

### Frontends and local state

The server never stores transcripts. Web, TUI and GUI frontends own chat sessions under `~/.oxide/chats` through `oxide-chats`: versioned JSON files written atomically, checkpointed while streaming, recoverable as interrupted after a crash, and protected by per-chat revisions. Preferences such as the last model and reasoning level live in `~/.oxide/settings.json`. `oxide-client` handles runtime discovery, attach or spawn with explicit ownership, and graceful shutdown of owned children only. `oxide-ui` serves the shared web interface from a token-protected loopback host and proxies only the selected inference server; `oxide web` and the Tauri GUI both use it, while the TUI talks to the client and chat store directly. All three use the same dark-charcoal palette and usage panel. `oxide-engine::metrics` computes memory snapshots, reasoning streaming uses `ReasoningSplitter`, and `RunLog` writes per-session JSONL records.

## Invariants and Boundaries

- Application crates deny `unsafe_code` at the workspace level. Only `oxide-metal` (Objective-C/Metal FFI) and `oxide-io` (mmap) explicitly allow unsafe code.
- `oxide-io`, `oxide-quant`, `oxide-models` and `oxide-tensor` do not issue Metal work. Metal access is isolated to `oxide-metal`, `oxide-ops`, and GPU paths in `oxide-engine` and tests.
- Weight mappings are zero-copy where the format allows it. The reference path avoids duplicating weights and the executor borrows weight sources instead of cloning them.
- GPU kernel names resolve at runtime from the embedded metallib. `kernels.lock` records the FNV-1a digest of sorted `metal/**/*.metal` sources plus the source list; `cargo xtask digest --check` rejects stale lock files.
- `oxide-ops` CPU references use fixed reduction order and no fast math so GPU kernels can be validated against deterministic results.
- Host and GPU SplitMix64 RNG derivations must match, and sampling is deterministic for a fixed seed and configuration. Greedy decoding consumes no RNG.
- Exact speculative verification is the only mode that claims an exact target distribution. Relaxed modes (`Typical`, `TokenV3`) are explicitly named variants. Depth zero must remain byte-identical to plain greedy decoding.
- Cancellation is cooperative and leaves KV state at tokens already produced, returning `EngineError::Cancelled`.
- Scheduler admission happens between turn quanta, not mid-quantum. Prefix cache entries are keyed by content.
- Memory governance applies ordered pressure responses: expert eviction, then KV spill, then refusal. `MemoryLedger` estimates must stay within the RSS tolerance checked by tests.
- Qwen4 numeric drift in a draft model is bounded by target verification; a bad draft proposal can only reduce acceptance, not change accepted output.
- Tree MoE folds the shared expert into the routed expert passes as one extra indirect tile; the shared scalar gate still scales the combined expert output in `moe_reduce`. QSA tree verification skips score selection when all completed history blocks fit the budget.

## Known Gaps and Unresolved Areas

These items are visible in source comments or test/automation references but are not established by files in this checkout:
- `tests/floors/` and its referenced files (`reference-tiny.json`, `kv-codecs.json`, schema) are absent, so `xtask floors`, golden gate test setup and KV floor tests cannot complete until floor fixtures are supplied.
- `tests/bench/0.3.0.json` and `tests/bench/conformance-prompts.json` are absent; `xtask bench check`, the ops benchmark registry test and the MLX conformance script expect them or their output paths.
- GGUF Qwen4 loading and inference currently use the host plan. The pre-encoded GPU plan, draft taps and streamed GGUF expert slots are MLX-only so far. Supported GGUF types are F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS; other block types are refused before allocation.
- Qwen4 loading through the CLI is tied to source checkpoints; slab-based Qwen4 CLI loading is reported as unsupported even though lower-level Qwen4 weight loading methods expose slab and slot variants.
- Cached prompt checkpoints store exact GDN recurrent state by default for repeatable hot outputs; `OXIDE_COMPRESS_STATE=1` opts into int8 state compression at some accuracy cost.
- Heavy Qwen4 correctness and floor tests are ignored by default and require a real large checkpoint plus supported Apple Silicon GPU; their exact pass status is not established here.
- `notes/future-research.md` is explicitly marked `IGNORE THIS FILE` and contains future ideas, not implemented architecture. It is not treated as a source of truth.
- Some example and diagnostic programs require local checkpoints or GPUs not available during documentation generation. Check their expectations against source before use.
