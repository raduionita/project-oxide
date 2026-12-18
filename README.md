# Oxide

Oxide is a maximum performance LLM inference engine for Apple Silicon arm64 (M3,M4,M5), built in Rust + Metal.

## Goal

Achieve the highest sustainable **PP** tok/s, **TG** tok/s and **TTFT** ms at every supported context length.

## Overview

Oxide is a Cargo workspace with a layered inference stack. 
Shared tensor and quantization types sit at the bottom, model loading and memory planning stay on the host, Metal kernels and their CPU references sit behind a narrow wrapper, and the engine crate owns model runtimes, scheduling, memory governance, speculative decoding, and streaming. 
CLI, HTTP serving, TUI, and GUI surfaces sit on top of the engine.

The current implementation centers on two executable paths:
- A dense CPU reference transformer (`oxide-models`) for correctness gates, graph execution, and `oxide run --reference-demo`.
- The Qwen4 hybrid attention, gated DeltaNet, and PLE runtime (`oxide-engine::qwen4` and `oxide-engine::qwen4_gpu`) with Metal decode, prefill, verification, and optional `DFlash2` or MTP speculative decoding.

## Architecture

At a high level the dependency flow is:

```text
CLI / HTTP / TUI / GUI
        |
        v
  oxide-serve (HTTP actor)      oxide-cli (direct orchestration)
        \                         /
         +----> oxide-engine <---+
                    |
      model runtimes, graph, scheduler, KV, memory,
      speculative decoding, streaming, logging
                    |
      +-------------+---------------+----------------+
      v             v               v                v
  oxide-ops     oxide-models     oxide-io        oxide-quant
  CPU refs +    reference        config, mmap,   affine, KV
  Metal         transformer      slab, cache,    codecs, ladder,
  wrappers                       tokenizer       plans
      |                              |                |
      v                              v                v
  oxide-metal                    oxide-tensor <-------+
  ObjC/Metal FFI
      ^
  oxide-kernels (build-time compiled metal/**/*.metal)
```

`oxide-io` never touches the GPU and maps safetensors shards without copying weights. 
`oxide-metal` is the only crate that calls Objective-C or Metal APIs. 
`oxide-kernels` compiles the project-owned Metal sources into an embedded `default.metallib`, and `oxide-ops` exposes both deterministic CPU reference kernels and wrappers around the GPU kernels. 
`oxide-engine` composes those pieces and contains no unsafe code.

## Workspace Map

| Path | Crate or directory | Responsibility | Documentation |
| --- | --- | --- | --- |
| `crates/oxide-tensor` | library | Shared `Bytes`, `DType`, `Shape`, `Layout`, and quantization vocabulary | [crates/oxide-tensor/README.md](crates/oxide-tensor/README.md) |
| `crates/oxide-io` | library | Model config, safetensors mapping, index, estimates, slab container, cache, tokenizer, fuzzing | [crates/oxide-io/README.md](crates/oxide-io/README.md) |
| `crates/oxide-metal` | library | Safe-ish Rust wrapper over Objective-C and Metal device, buffers, queues, pipelines, heaps, ICBs, residency, events | [crates/oxide-metal/README.md](crates/oxide-metal/README.md) |
| `crates/oxide-kernels` | build script + library | Compiles `metal/**/*.metal`, embeds the metallib, exposes source digest and availability | [crates/oxide-kernels/README.md](crates/oxide-kernels/README.md) |
| `crates/oxide-quant` | library | Affine quantization, KV cache codecs, quality ladder, per-module quantization plans | [crates/oxide-quant/README.md](crates/oxide-quant/README.md) |
| `crates/oxide-models` | library | Host reference transformer with dense attention, GQA, RoPE, RMSNorm, SwiGLU, and flat KV | [crates/oxide-models/README.md](crates/oxide-models/README.md) |
| `crates/oxide-ops` | library | Deterministic CPU reference ops and Metal kernel wrappers plus candidate registry | [crates/oxide-ops/README.md](crates/oxide-ops/README.md) |
| `crates/oxide-engine` | library + soak binary | Graph executor, Qwen4 host and GPU runtimes, speculative decoding, KV cache, scheduler, memory governor, metrics, sampling, reasoning, logging | [crates/oxide-engine/README.md](crates/oxide-engine/README.md) |
| `crates/oxide-serve` | library | OpenAI, Anthropic, and Ollama compatible HTTP routes over a single-owner engine actor | [crates/oxide-serve/README.md](crates/oxide-serve/README.md) |
| `crates/oxide-cli` | binary `oxide` | User-facing `info`, `bench`, `model`, `logit`, `run`, and `serve` commands | [crates/oxide-cli/README.md](crates/oxide-cli/README.md) |
| `crates/oxide-tui` | library + binary `oxide-tui` | Terminal state model, fixed-layout renderer, and headless frame cost gate | [crates/oxide-tui/README.md](crates/oxide-tui/README.md) |
| `crates/oxide-gui` | library + binary `oxide-gui` | Typed IPC backend, optional Tauri shell adapter, and static UI | [crates/oxide-gui/README.md](crates/oxide-gui/README.md) |
| `xtask` | workspace automation | Shader digest, floors, benchmarks, ladder, fuzzing, soak, TUI gate, packaging, CI | [xtask/README.md](xtask/README.md) |
| `metal` | Metal shader sources | Project-owned kernels for GEMV, GEMM, fused ops, Qwen4, QSA, tree verification, DFlash2, spec acceptance, RNG, and benchmarks | [metal/README.md](metal/README.md) |
| `tests` | repository fixtures | Golden logit fixtures and bench output locations | [tests/README.md](tests/README.md) |
| `scripts` | conformance helper | `mlx-lm` logit dump script for external reference comparison | [scripts/README.md](scripts/README.md) |

Nested architecture documentation is kept next to substantial subsystems:

- [crates/oxide-engine/src/spec/README.md](crates/oxide-engine/src/spec/README.md): speculative decoder, proposal sources, acceptance rules, and tree verification.
- [crates/oxide-engine/src/qwen4_gpu/README.md](crates/oxide-engine/src/qwen4_gpu/README.md): pre-encoded Qwen4 GPU plan, decode, prefill, batch, verify, and expert staging.
- [crates/oxide-engine/examples/README.md](crates/oxide-engine/examples/README.md): benchmark and diagnostic examples for kernels, Qwen4, verification, trees, and drafts.

## Core Execution Flows

### Model inspection and planning

`oxide model inspect` and `oxide model plan` read `config.json`, map safetensors headers through `oxide-io`, and compute a header-only estimate. No full weight tensor is copied for inspection or planning. `oxide model pack` plans or writes the `OXSLAB01` slab container, and `oxide model conform` uses the reference model path.

### Reference graph execution

`oxide_models::ReferenceModel` implements the dense reference transformer in host `f32`. `oxide_engine::graphs::dense_attention` builds a static graph matching reference tensor names, `Executor` runs it with CPU ops, and `GraphSession` drives streaming, stopping, and timing for the CLI reference demo. Golden tests compare reference logits, graph execution logits, and the on-disk `OXL1` logit dump format.

### Qwen4 inference

Qwen4 weights are loaded from an MLX-style 4-bit affine checkpoint. The host path keeps one weight copy and uses Metal GEMV for linear projections while doing routing, norms, recurrent GDN steps, hyper-connections, PLE, and short-context attention on the host. When a GPU plan is available, `Qwen4Gpu` pre-encodes decode steps into fixed dispatch lists, uses two command buffers per token, supports chunked prefill, batched rows, target verification, tree verification, KV snapshots, and slab-backed expert slots. Speculative decoding can drive `NgramProposer`, `DFlash2Proposer`, or the Qwen4 MTP head through `SpecDecoder`; every proposal is verified against the target model.

### Serving

`oxide-serve` accepts HTTP requests on the OpenAI, Anthropic, and Ollama dialects plus draft, status, and metrics endpoints. Routes parse text into token ids and submit a single `Generate` to a bounded command channel. A dedicated actor thread owns the model, scheduler, KV cache, slot state, and sampler. It emits token, reasoning, and done events on bounded stream channels, which HTTP handlers aggregate or stream as SSE. Admission, prefix reuse, per-turn quantum scheduling, memory pressure handling, and cancellation stay inside the engine.

### Frontends and observability

`oxide-engine::metrics` computes memory snapshots from load estimates plus live Metal headroom. CLI, TUI, and GUI present the same snapshot, acceptance, expert, KV, thermal, and tree views. Reasoning streaming is handled by `ReasoningSplitter` with marker-safe transitions and optional sealed reasoning storage. `RunLog` writes per-session JSONL records.

## Invariants and Boundaries

- Application crates deny `unsafe_code` at the workspace level. Only `oxide-metal` (Objective-C/Metal FFI) and `oxide-io` (mmap) explicitly allow unsafe code.
- `oxide-io`, `oxide-quant`, `oxide-models`, and `oxide-tensor` do not issue Metal work. Metal access is isolated to `oxide-metal`, `oxide-ops`, and GPU paths in `oxide-engine` and tests.
- Weight mappings are zero-copy where the format allows it. The reference path avoids duplicating weights and the executor borrows weight sources instead of cloning them.
- GPU kernel names are resolved at runtime from the embedded metallib. `kernels.lock` records the FNV-1a digest of the bytes of sorted `metal/**/*.metal` sources plus the source list; `cargo xtask digest --check` rejects stale lock files.
- `oxide-ops` CPU references use fixed reduction order and no fast math so GPU kernels can be validated against deterministic results.
- Host and GPU SplitMix64 RNG derivations are expected to match, and sampling is deterministic for a fixed seed and configuration. Greedy decoding consumes no RNG.
- Exact speculative verification is the only mode that claims an exact target distribution. Relaxed modes (`Typical`, `TokenV3`) are explicitly named variants. Depth zero must remain byte-identical to plain greedy decoding.
- Cancellation is cooperative and leaves KV state at tokens already produced, returning `EngineError::Cancelled`.
- Scheduler admission happens between turn quanta, not mid-quantum. Prefix cache entries are keyed by content.
- Memory governance applies ordered pressure responses: expert eviction, then KV spill, then refusal. `MemoryLedger` estimates must stay within the RSS tolerance checked by tests.
- Qwen4 numeric drift in a draft model is bounded by target verification; a bad draft proposal can only reduce acceptance, not change accepted output.

## Build, Test, and Automation

The workspace targets macOS on arm64 with a Rust toolchain that supports edition 2024 and the Metal command line tools (`xcrun metal`, `xcrun metallib`). If Metal tooling is unavailable during build, `oxide-kernels` embeds no metallib and reports unavailability; GPU tests and commands that need kernels then fail or skip as their code specifies.

Common commands:

```sh
cargo build --workspace
cargo test --workspace
cargo run -p oxide-cli -- info
cargo run -p oxide-cli -- model inspect /path/to/checkpoint
cargo run -p oxide-cli -- run /path/to/checkpoint --spec 4 --draft ngram
cargo run -p oxide-cli -- serve /path/to/checkpoint --bind 127.0.0.1:8080
cargo run -p oxide-tui -- --headless
cargo xtask digest --check
cargo xtask ci
```

`cargo xtask ci` runs format checking, clippy with denied warnings, workspace tests, shader digest verification, floor validation, benchmark matrix validation, a 20,000-iteration fuzz pass, and the headless TUI gate. Some repository fixtures referenced by tests and automation are not present in this checkout; see [tests/README.md](tests/README.md) and [xtask/README.md](xtask/README.md).

## Known Gaps and Unresolved Areas

The following items are visible in source comments or test/automation references but are not established by files in this checkout:

- `tests/floors/` and its referenced files (`reference-tiny.json`, `kv-codecs.json`, schema) are absent, so `xtask floors`, golden gate test setup, and KV floor tests cannot complete until floor fixtures are supplied.
- `tests/bench/0.3.0.json` and `tests/bench/conformance-prompts.json` are absent; `xtask bench check`, the ops benchmark registry test, and the MLX conformance script expect them or their output paths.
- No GGUF parser or loader was found in the workspace source. The project constraint names GGUF, MLX, and safetensors, while the implementation currently contains MLX-style config, safetensors mapping, and the `OXSLAB01` container.
- Qwen4 loading through the CLI is tied to source checkpoints; slab-based Qwen4 CLI loading is reported as unsupported even though lower-level Qwen4 weight loading methods expose slab and slot variants.
- Heavy Qwen4 correctness and floor tests are ignored by default and require a real large checkpoint plus supported Apple Silicon GPU; their exact pass status is not established here.
- `notes/future-research.md` is explicitly marked `IGNORE THIS FILE` and contains future ideas, not implemented architecture. It is not treated as a source of truth.
- Some example and diagnostic programs require local checkpoints or GPUs not available during documentation generation. Their internal expectations should be checked against their source before use.

## License

MIT for the engine. Derived algorithms keep their upstream notices.

## Related Documentation

- [AGENTS.md](AGENTS.md): repository goals, constraints, and documentation discovery and maintenance rules.
- [crates/oxide-engine/README.md](crates/oxide-engine/README.md): main engine architecture and subsystem links.
- [metal/README.md](metal/README.md): shader organization and kernel groups.
