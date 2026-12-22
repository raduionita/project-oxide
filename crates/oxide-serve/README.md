# oxide-serve

## Purpose

`oxide-serve` loads local MLX checkpoints and GGUF files and exposes a stateless inference server over HTTP. It supports the OpenAI, Anthropic, and Ollama wire dialects plus the native `/oxide/v1` metadata, model management, usage, and completion API. The server owns model weights, the inference actor, scheduling, and live metrics, but never stores chat transcripts.

## Responsibilities

- Resolve and load MLX checkpoints or GGUF files through `oxide-serve::loader`: source metadata, code-path selection, tokenizer, chat template, weights, optional DFlash2 draft, and optional LoRA adapter.
- Supervise one active model with `idle`, `loading`, `ready`, and `error` phases.
- Serialize model loading and switching, resolve draft and LoRA repo queries including adapter-only HF snapshots, refuse switching while requests are active, and pin the model when `--draft` or `--lora` is configured.
- Run a single-owner engine actor with speculative decoding, per-request reasoning levels, cancellation, and bounded event channels.
- Serve OpenAI `/v1/chat/completions` and `/v1/models`, Anthropic `/v1/messages`, and Ollama `/api/chat` compatibility routes.
- Serve native stateless `/oxide/v1/complete`, `/oxide/v1/meta`, `/oxide/v1/models`, `/oxide/v1/models/load`, and `/oxide/v1/usage`.
- Report PP, TTFT, TG, token usage, live process RAM, and Metal allocation snapshots.
- Protect every route except `/health` and `/ready` with optional bearer or `x-api-key` authentication using constant-time comparison.
- Emit operational log lines through `oxide_serve::log` unless quiet mode is enabled.
- Write runtime discovery state under `~/.oxide/run` and perform graceful shutdown with drain, cancellation, and cleanup.

## Architecture

`src/loader.rs` centralizes model loading formerly spread across the CLI: path resolution, MLX fingerprint and code-path selection, GGUF metadata and tokenizer loading, Qwen4 shared weights with optional LoRA on MLX checkpoints, DFlash2 draft validation and tap configuration, chat template detection, and tokenizer reasoning markers.

`src/server.rs` implements the supervisor. `Server` is a cloneable handle over `Arc<Inner>` with an async state lock. Active requests hold a lease that increments an in-flight counter; switching checks the phase, pin state, and in-flight count before dropping the old engine and loading the replacement off the async runtime. Methods expose metadata, catalog, usage, counters, runtime files, cancellation, and shutdown.

`src/engine.rs` implements the actor. One OS thread owns the scheduler, slots, sampler, causal KV state, and model. Commands and streams use bounded `flume` channels. The actor supports exact greedy speculative decoding via DFlash2 proposals with target verification, per-request reasoning budgets, prefix reuse (exact prompt/turn checkpoints plus page-aligned 32-token prompt-head and rolling checkpoints for prompts from `prefix_checkpoint_min_tokens`), quantum scheduling, and cancellation. While the actor warms, request handlers prefetch prompt PLE and embedding rows; admission warms the prompt's prefill plans before TTFT timing starts. `SharedModel` shares weights across concurrent slots while giving each slot a fresh cache.

`src/http.rs` holds Axum routing, request validation, reasoning-level parsing, chat templates, SSE dialect formatting, signal and stdin lifelines, and the native stateless completion stream. `src/wire.rs` owns request schema, dialect responses, stream state, and error formats.

## Directory Structure

```text
crates/oxide-serve/
  Cargo.toml
  src/
    lib.rs       public re-exports
    loader.rs    checkpoint resolution, validation and loading
    server.rs    model supervisor, leases, metadata, usage and shutdown
    engine.rs    actor, channel protocol, slot engine, spec decode and counters
    http.rs      routes, templates, stateless completion, SSE and lifecycle
    wire.rs      OpenAI, Anthropic and Ollama schema and frame builders
  tests/
    gates.rs     actor scheduling, reasoning, checkpoint and concurrency gates
    server.rs    supervisor, routes, reasoning levels, usage and switching tests
```

## Public Interfaces

- Loading: `LoadRequest`, `LoadedModel`, `LoadError`, `load_model`, `model_dir`.
- Supervisor: `Server`, `ServerError`, `ModelMeta`, `Phase`, `LoadDefaults`, `ServeConfig`, `serve`, `serve_blocking`, `serve_server`, `serve_server_blocking`.
- Engine: `Engine`, `EngineHandle`, `EngineConfig`, `Generate`, `Event`, `FinishReason`, `Status`, `Counters`, `SharedModel`, `Decoder`, `Encoder`.
- HTTP: `AppState`, `ChatTemplate`, `ReasoningLevel`, `ThinkingMode`, `router`.
- Operations: `log::set_quiet`, `log::line`.
- Wire: `Dialect`, `ChatRequest`, `DraftRequest`, `DraftResponse`, `StreamState`, `WireError`, response and frame builders.

## Native API

- `POST /oxide/v1/complete` accepts a stateless completion request with `messages`, optional `system`, `max_tokens`, sampling fields, `stream`, and reasoning selection. With `stream: true` it emits named SSE events `reasoning`, `content`, `usage`, and `done`. Non-streaming returns JSON with `reasoning`, `content`, `finish_reason`, `usage`, and timing data. Nothing is persisted.
- `GET /oxide/v1/meta` reports protocol version, server phase, active model, loading and error state, pinned state, port, bind address, uptime, capabilities, and endpoints.
- `GET /oxide/v1/models` lists discovered local models with active and availability state.
- `POST /oxide/v1/models/load` accepts `{model, draft?, lora?}` and loads or switches to the target. Pinned, busy, or conflicting load states return structured errors.
- `GET /oxide/v1/usage` returns current model, busy state, last request timing, live usage, aggregate totals, counters, and sampled RAM and Metal bytes.
- `/v1/draft`, `/status`, and Prometheus `/metrics` remain available for diagnostics.

## Reasoning Selection

Requests may select reasoning through `reasoning_effort`, `reasoning.effort`, or the legacy `think` flag. Levels are `none`, `low`, `medium`, `high`, `xhigh`, and `max` (`off` is accepted as an alias for `none`), with budgets none, 512, 1024, 4096, 8192, and the remaining request generation budget for `max`. Models advertise a detected default from metadata or template effort hints, falling back to the highest level; the CLI `--reasoning` override and `--thinking on|off|auto` server default feed request resolution. `thinking` and `think` request overrides are validated against conflicting effort settings before admission. The supervisor exposes `reasoning_supported`, `reasoning_default`, and `thinking`; explicit non-none levels against a model without reasoning markers are rejected.

## Health, Readiness and Auth

`GET /health` is always public and returns protocol, version, pid, uptime, state, and closing status. `GET /ready` is public and returns 200 only when a model is active and the server is not closing, otherwise 503 JSON. All other routes require `Authorization: Bearer KEY` or `x-api-key: KEY` when an API key is configured; missing or invalid credentials return 401 JSON with `WWW-Authenticate`. Empty or omitted keys disable auth, and keys never appear in metadata, logs or runtime discovery files.

## Execution Flow

### Startup and shutdown

1. `oxide serve` resolves the model, draft and adapter queries, sizes context, calls `load_model`, then constructs `Server::from_loaded` with API key and reasoning defaults.
2. `serve_server` binds the listener, writes `~/.oxide/run/server-<port>.json`, installs signal handlers, and starts Axum.
3. Ctrl-C or SIGTERM starts graceful shutdown and cancels active slots after a short drain; a second signal exits immediately. Spawned servers also stop when `OXIDE_STDIN_LIFELINE` stdin reaches EOF.
4. Axum stops admitting requests, the actor drains and exits, runtime files are removed, and `Server::shutdown_engine` drops the active model.

### Request handling

1. The handler resolves the active engine under a read lock, validates model selection and reasoning capability, and submits a `Generate` lease.
2. The actor admits work between quanta, streams reasoning and content chunks, and emits one final `Done` with usage and timings.
3. OpenAI, Anthropic, and Ollama handlers render their dialect-specific JSON or SSE, including usage and Oxide timing metadata where supported.
4. The lease records timing, tokens, and memory snapshots for `/oxide/v1/usage`; dropping the lease releases the in-flight count.

## Testing

- `tests/gates.rs` covers stopping, reasoning budgets, concurrent isolation, checkpoint restore, and two-pass scheduling.
- `tests/server.rs` covers supervisor state, busy and pinned switching refusals, failed loads, metadata and catalog routes, auth/health/readiness, reasoning defaults/overrides/conflicts, usage timings and memory, and OpenAI, Anthropic, and stateless completion streaming dialects.
- Unit tests cover template detection, wire schemas, SSE frames, and request helpers.
- Some HTTP tests reference `tests/fixtures/qwen4-35b-a3b`, absent from this checkout.

## Invariants and Constraints

- The server is stateless: no transcript or session storage exists in `oxide-serve`.
- HTTP handlers never touch model state directly.
- Each accepted or refused request finishes with exactly one `Done` event.
- Switching refuses while requests are active and while a model is pinned by draft or LoRA.
- Speculative proposals are verified by the target model; non-greedy requests fall back to normal decoding.
- Channels are bounded so backpressure reaches producers.
- `force_path` is diagnostics-only and refused in serve mode; the generic reference path requires explicit fallback permission.
- `unsafe_code` is denied.

## Known Gaps

- The Qwen4 fixture used by one template test is absent from this checkout.
- Real-checkpoint speculative and LoRA serving tests require local models and compatible Apple Silicon hardware.
