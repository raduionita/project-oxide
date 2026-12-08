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
oxide binary (serve / web / tui / gui)
        |
        v
  oxide-serve (HTTP actor)      oxide (direct orchestration)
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
| `crates/oxide-serve` | library | Model loader, engine supervisor, stateless inference routes, OpenAI/Anthropic/Ollama compatibility and usage metadata | [crates/oxide-serve/README.md](crates/oxide-serve/README.md) |
| `crates/oxide-chats` | library | Frontend-owned versioned chat files, recent index, locking, recovery and settings | [crates/oxide-chats/README.md](crates/oxide-chats/README.md) |
| `crates/oxide-client` | library | Typed HTTP/SSE client, runtime discovery, attach/spawn lifecycle and ownership tracking | [crates/oxide-client/README.md](crates/oxide-client/README.md) |
| `crates/oxide-ui` | library + embedded assets | Shared loopback UI host, token auth, security headers, chat/settings routes and streaming proxy | [crates/oxide-ui/README.md](crates/oxide-ui/README.md) |
| `crates/oxide` | binary `oxide` | Single user-facing binary with `serve`, `web`, `tui`, `gui`, `download`, `stop`, `version`, `info`, `bench`, `model`, `logit` and `run` commands, including the TUI modules, Tauri shell and headless frame gate | [crates/oxide/README.md](crates/oxide/README.md) |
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

`oxide serve` loads one model at a time behind a supervisor with idle, loading, ready and error states. It exposes stateless inference endpoints on the OpenAI, Anthropic and Ollama dialects plus `/oxide/v1/complete`, `/oxide/v1/meta`, `/oxide/v1/models`, `/oxide/v1/models/load` and `/oxide/v1/usage`. Concurrent requests share the loaded model while switching refuses to drain active work; draft and LoRA runs pin the model. Responses stream reasoning and content separately, report PP, TTFT and TG, and sample live RAM and Metal memory. Spawned servers exit on stdin EOF, standalone servers handle Ctrl-C and SIGTERM gracefully, and server files live under `~/.oxide/run`.

### Frontends and observability

The server never stores transcripts. The web, TUI and GUI frontends own chat sessions under `~/.oxide/chats` through `oxide-chats`: versioned JSON files written atomically, checkpointed while streaming, recoverable as interrupted after a crash, and protected by per-chat revisions. Preferences such as the last model and reasoning level live in `~/.oxide/settings.json`. `oxide-client` handles runtime discovery, attach or spawn with explicit ownership, and graceful shutdown of owned children only. `oxide-ui` serves the shared web interface from a token-protected loopback host and proxies only the selected inference server; `oxide web` and the Tauri GUI both use it, and the TUI talks to the client and chat store directly. All three use the same dark-charcoal palette and usage panel. `oxide-engine::metrics` computes memory snapshots, reasoning streaming uses `ReasoningSplitter`, and `RunLog` writes per-session JSONL records.

## Using the Server and Frontends

Build the single `oxide` binary with the desktop shell included by default:

```sh
cargo build -p oxide
# compute-only build without the Tauri desktop dependency
cargo build -p oxide --no-default-features
```

The examples below assume `target/debug/oxide` or the equivalent `target/release/oxide`. `cargo run -p oxide -- <command>` works the same way for terminal use.

With no subcommand, `oxide` defaults to `oxide serve`. Running `oxide --model qwen` or `oxide /path/to/checkpoint` is shorthand for the explicit `serve` command below; the serving flags work in both forms.

### Inference server

`oxide serve` resolves a local checkpoint and starts the stateless inference server on `127.0.0.1:1234`:

```sh
oxide serve --model qwen
# shorthand, same as oxide serve --model qwen
oxide --model qwen
# or point at a checkpoint directly
oxide serve /path/to/checkpoint --host 127.0.0.1 --port 1234
# pin the model with Hugging Face draft and LoRA repos
oxide serve --model mlx-community/Qwen4-35B-A3B-4bit \
  --draft incoai/Qwen4-35B-A3B-DFlash2 \
  --lora harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview
```

`--model`, `--draft` and `--lora` accept local paths, names or Hugging Face repo ids from the local cache; draft and adapter repos resolve even without a model `config.json`. When neither `--model` nor a positional path is given, the first discovered local checkpoint is used. `--host` defaults to `127.0.0.1` and `--port` to `1234` (the hidden `--bind host:port` alias is kept for compatibility). Omitting `--max-context` auto-fits an even context length within 90% of RAM, leaving at least 10% headroom and accounting for capacity, memory limits, the model native context and draft/LoRA footprint; explicit values accept suffixes such as `1k`, `4K`, `10k`, `512k` or `1M` and are clamped to the model limit. `--reasoning none|low|medium|high|xhigh|max` sets the server default, otherwise the model metadata or template default is used; `--thinking on|off|auto` defaults to `on`. Runtime tuning flags include `--capacity` (default `4`), `--seed`, `--max-memory`, `--max-metal`, `--log-dir` and `--no-log`; `--allow-reference-fallback` permits the dense reference path. Using `--draft` or `--lora` pins the loaded model and rejects switching requests.

Add `--api-key KEY` (or `OXIDE_API_KEY`) to require `Authorization: Bearer KEY` or `x-api-key: KEY` on every route except health and readiness; keys never appear in logs or runtime files. `--background` starts a detached server (new process group, stdin closed, SIGHUP ignored) that logs to `~/.oxide/logs/server-<port>.log` and returns after `/ready` succeeds; `--foreground` is the default. `oxide stop` stops the most recent verified server and `oxide stop --all` stops every verified server. `oxide download <model-id>` delegates to the `hf` CLI and reports its errors. Global `--quiet` suppresses normal output, operational logs and child download output while fatal errors stay on stderr.

The server exposes the OpenAI and Anthropic APIs alongside Ollama and Oxide-native endpoints:

- OpenAI: `GET /v1/models`, `POST /v1/chat/completions`
- Anthropic: `POST /v1/messages`
- Ollama: `POST /api/chat` and related routes
- Oxide: `GET /oxide/v1/meta`, `GET /oxide/v1/models`, `POST /oxide/v1/models/load`, `GET /oxide/v1/usage`, `POST /oxide/v1/complete`
- Operations: `GET /health`, `GET /ready`, `GET /status`, `GET /metrics`

`/health` is unauthenticated liveness with protocol, version, pid, uptime and state; `/ready` returns 200 only when a model is loaded and ready, otherwise 503 JSON. `/oxide/v1/complete` is stateless and takes a `messages` array. It accepts `reasoning_effort` values `none`, `low`, `medium`, `high`, `xhigh` and `max` (`off` is accepted as an alias for `none`) plus `thinking` or `think` overrides; conflicting thinking and effort settings return 400. Streaming responses emit named SSE events for `reasoning`, `content`, `usage` and `done`, while non-streaming calls return one JSON object. The other dialects keep their usual request and response formats, with Oxide usage and timing fields included where the dialect allows.

```sh
curl http://127.0.0.1:1234/v1/models

curl -N http://127.0.0.1:1234/oxide/v1/complete \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true,"reasoning_effort":"medium"}'
```

Only one model is active at a time. `POST /oxide/v1/models/load` with `{"model":"..."}` (and optional `draft` or `lora`) switches models: the supervisor drains the old model and refuses the switch while requests are in flight. A live server publishes `~/.oxide/run/server-<port>.json` for frontend discovery. The first Ctrl-C or SIGTERM stops admission, drains briefly and shuts down gracefully; a second signal exits immediately. Servers spawned by a frontend also exit gracefully when their stdin pipe closes.

### Web interface

`oxide web` serves the shared web UI through a token-protected loopback host and opens the default browser:

```sh
oxide web --model qwen
oxide web --model qwen --port 1234 --ui-port 4321
oxide web --server http://127.0.0.1:1234 --no-open
```

Without `--server`, it reuses a live local server discovered through `~/.oxide/run` or spawns one on `127.0.0.1:--port` (default `1234`). `--model` resolves the local query and loads that model if the server currently has a different one; switching is refused while the server is busy. The UI host binds an ephemeral port unless `--ui-port` is given, prints the tokenized bootstrap URL and opens it unless `--no-open` is set.

The web UI keeps sessions recent-to-old, supports selection and continuation, and creates chats lazily. The New Chat button and typing the exact `/new` command start a fresh chat. Model and reasoning selectors reflect the server state, with reasoning disabled for models that do not support it. Responses stream reasoning and content separately, and include Stop, collapsible reasoning, sanitized Markdown, code copy buttons, responsive layout and a usage panel with PP, TTFT, TG and live RAM. Enter sends and Shift-Enter inserts a newline. Closing `oxide web` stops the UI host and any server it spawned; servers attached through `--server` or reused from another owner keep running.

### Terminal interface

`oxide tui` connects to the same server and reads and writes `~/.oxide/chats` directly:

```sh
oxide tui
oxide tui --model qwen
oxide tui --server http://127.0.0.1:1234 --no-spawn
```

It discovers or spawns an owned server by default. `--no-spawn` only attaches to a live server and fails if none is found. `--model` loads the requested local model when attaching to a server with a different active model.

Keys:

- `Enter` sends the message, or starts a new chat when the input is exactly `/new`.
- `Shift-Enter` or `Ctrl-J` inserts a newline.
- `Ctrl-N` starts a New Chat; `Ctrl-Up` and `Ctrl-Down` move between recent sessions.
- `Ctrl-M` opens the model selector, `Ctrl-R` opens the reasoning selector, and `Ctrl-T` collapses or expands reasoning rows.
- `Ctrl-C` cancels an active completion; `Esc` also cancels while generating or clears a notice.
- `Ctrl-Q` quits and marks any active reply interrupted.

The TUI shows the session list, transcript, composer and usage panel with PP, TTFT, TG and live RAM, and keeps network and streaming work off the render thread. The reasoning selector offers all six levels and adopts the server default when available. `oxide tui --headless --tokens 20000 --frames 240 --width 160 --height 48 --tps 30` is the hidden deterministic frame-cost gate used by `xtask tui-bench`. All frontends accept `--api-key` for authenticated servers.

### Desktop window

`oxide gui` starts the macOS desktop window around the same loopback web UI host:

```sh
oxide gui --model qwen
oxide gui --server http://127.0.0.1:1234
oxide gui --model qwen --port 1234
```

The Tauri shell runs in-process inside `oxide gui`. Connection, model switching and ownership match `oxide web`: reuse or attach when possible, otherwise spawn an owned server. Window navigation is locked to the local UI origin and external links open in the default browser. Closing the window stops the UI host and any owned server, leaving attached servers running. Startup failures show the bundled dark error page and print details to stderr. The desktop shell is part of the default build; `--no-default-features` builds the compute-only binary without Tauri.

### Shared ownership, chats and settings

All frontends use the same rules for server ownership and local data:

- A server specified with `--server`, or discovered and reused while already running, is attached and never stopped by the frontend.
- A server spawned by a frontend is owned by it, receives a piped stdin lifeline, and is stopped gracefully when the frontend exits, including on crash through EOF.
- Chats are stored by the frontends in `~/.oxide/chats`; the inference server never reads or writes transcripts.
- Last model and reasoning preferences live in `~/.oxide/settings.json`.
- Background servers write operational logs to `~/.oxide/logs/server-<port>.log` and runtime discovery files to `~/.oxide/run/server-<port>.json` without secrets.
- `oxide --version` and `oxide version` report the workspace version; `oxide -h`, `oxide --help`, `oxide help`, `oxide help <command>` and `oxide <command> --help` show help.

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
cargo run -p oxide -- info
cargo run -p oxide -- model inspect /path/to/checkpoint
cargo run -p oxide -- run /path/to/checkpoint --spec 4 --draft ngram
cargo run -p oxide -- serve --model qwen
cargo run -p oxide -- web --model qwen
cargo run -p oxide -- tui
cargo run -p oxide -- gui
cargo run -p oxide -- tui --headless
cargo run -p oxide --no-default-features -- --quiet serve --model qwen
cargo xtask digest --check
cargo xtask ci
```

`cargo xtask ci` runs format checking, clippy with denied warnings, workspace tests, shader digest verification, floor validation, benchmark matrix validation, a 20,000-iteration fuzz pass, the headless TUI gate, web asset checks and a Tauri compile check. Some repository fixtures referenced by tests and automation are not present in this checkout; see [tests/README.md](tests/README.md) and [xtask/README.md](xtask/README.md).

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
