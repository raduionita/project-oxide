# oxide-serve

## Purpose

`oxide-serve` exposes one engine instance over HTTP in OpenAI, Anthropic, and Ollama wire dialects plus draft, status, and metrics endpoints. It translates protocol requests into engine work and renders engine events without owning model state.

## Responsibilities

- Run a single-owner engine actor thread that owns the model, scheduler, KV cache, slots, and sampler.
- Accept bounded commands and return bounded per-request event streams.
- Parse OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and Ollama `/api/chat` requests.
- Detect and apply plain, Qwen ChatML, or Llama 3 chat templates before tokenization.
- Expose `/v1/draft`, `/status`, and Prometheus-style `/metrics`.
- Aggregate or stream SSE responses per dialect, including reasoning chunks and tool-call detection.
- Enforce serving refusal policy before binding a listener.

## Architecture

`src/engine.rs` implements the actor. One OS thread owns `SlotEngine` state under `Scheduler`; HTTP handlers only submit `Command` messages and read `Event` messages. Commands and streams use bounded `flume` channels (`COMMAND_DEPTH = 64`, `STREAM_DEPTH = 64`) so slow clients apply backpressure instead of growing queues. Decode stays off the Tokio runtime.

`src/http.rs` holds Axum routing and shared `AppState`. It validates request bodies, templates messages into text, tokenizes through the injected `Encoder`, submits exactly one `Generate`, and either awaits `Done` to build a JSON response or forwards frames as SSE. `src/wire.rs` owns dialect-specific request parsing, response JSON, streaming frame spelling, and SSE formatting. `src/lib.rs` re-exports the public engine, HTTP, and wire surface.

The engine uses `oxide_engine::Scheduler`, `SlotEngine`, `Sampler`, `ReasoningSplitter`, `ReferenceModel`, `Qwen4Model`, and `Qwen4Weights` rather than duplicating scheduling or decoding logic. `SharedModel` lets several slots share one model weight set while giving each request a fresh cache.

## Directory Structure

```text
crates/oxide-serve/
  Cargo.toml
  src/
    lib.rs       public re-exports
    engine.rs    actor, channel protocol, slot engine, command loop, counters
    http.rs      Axum routes, templates, encoder, SSE and response handling
    wire.rs      OpenAI, Anthropic, and Ollama schema conversion and SSE frames
  tests/
    gates.rs     end-to-end serving gates over the real actor
```

## Important Files

- `src/engine.rs`: `Engine`, `EngineHandle`, `EngineConfig`, `Generate`, `Event`, `FinishReason`, `Draft`, `Status`, `Counters`, `SharedModel`, `ChatModel`, `Decoder`.
- `src/http.rs`: `ServeConfig`, `AppState`, `ChatTemplate`, `Encoder`, `router`, `serve`, `serve_blocking`, route handlers.
- `src/wire.rs`: `Dialect`, `WireError`, `ChatRequest`, `DraftRequest`, `DraftResponse`, `StreamState`, frame and response builders.
- `tests/gates.rs`: stopping, reasoning budget enforcement, concurrent isolation, checkpoint restore, and two-pass loop gates.

## Core Concepts

### Actor ownership

`Engine::start` validates configuration, builds the model once, spawns a thread named `oxide-engine-actor`, and returns a handle with a command sender and shared counters. `EngineHandle` methods clone the bounded sender and return a stream receiver or a reply channel. Shutdown and drop stop the loop and join the thread.

### Request admission

`admit` refuses an empty prompt, a prompt at or beyond `max_context`, model build failure, or sampler creation failure. Every accepted `Generate` ends with exactly one `Done`; a refusal also emits `Done` with `FinishReason::Cancelled`, zero tokens, no stats, and increments the refused counter. This lets callers distinguish refusal from a dropped channel.

### Scheduler integration

The actor uses `oxide_engine::Scheduler` with the configured turn quantum (`TURN_QUANTUM` by default). Admission and prefix matching happen between quanta, and slot state is owned by the actor. Each slot wraps model state, sampler, stop sequences, reasoning splitter, history, and event sender. Stop tokens end generation without being counted as output. Reasoning tokens are classified by the streaming splitter and budget policy before text reaches events.

### Dialects and templates

`Dialect` selects request/response spelling: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, or Ollama `/api/chat`. `ChatTemplate` is `Plain`, `Qwen`, or `Llama3`. `ChatTemplate::detect` inspects `chat_template.jinja` and `tokenizer_config.json` in a checkpoint directory. Qwen prompts include the ChatML system reasoning-effort turn and assistant thinking markers; Llama3 uses its header tokens; plain mode formats a simple role transcript. All dialects share one `Generate` path.

### Draft and checkpoints

`/v1/draft` accepts either raw token ids or prompt text. The actor prefills, emits the next token, and returns a `Checkpoint` covering `prompt + token` with the checkpoint position. The HTTP layer assigns a `checkpoint_id` and stores the checkpoint in `AppState::drafts`. `Generate` can carry a resumed checkpoint for callers that use that path.

## Execution Flow

### Server startup

1. Call `serve` or `serve_blocking`. `ServeConfig::validate` rejects `force_path` because path forcing is diagnostics-only, and rejects the reference path unless `allow_reference_fallback` is set.
2. `Engine::start` creates the owner thread and loads or shares the model.
3. The router binds the configured socket and starts Axum. `serve_blocking` builds a two-worker Tokio runtime for the synchronous CLI.

### Chat request

1. A route validates the JSON body and rejects empty messages or a prompt that tokenizes to nothing.
2. The handler applies `ChatTemplate`, calls `Encoder`, clamps `max_tokens` to 1 through 8192, copies sampling and stop fields, marks the dialect and streaming flag, and submits one `Generate`.
3. The actor enqueues the request, admits it between scheduler quanta, and streams `Chunk` events followed by one `Done`.
4. Non-streaming handlers collect chunks and return one dialect response. Streaming handlers convert each event through `wire` into dialect frames and send SSE from a bounded Tokio channel.

### Draft, status, and metrics

- `/v1/draft` returns `{token, position, checkpoint_id}` or a wire error.
- `/status` reports engine capacity, active slots, cached prefixes, quantum size, path, reference flag, and context limit. It also surfaces whether a reference fallback is visible.
- `/metrics` renders counters for requests, refusals, tokens, prefix hits, prompt/completion tokens, prefill seconds, and decode seconds in Prometheus text format.

## Public Interfaces

- Engine: `Engine`, `Engine::start`, `shutdown`, `handle`, `EngineHandle::{generate, draft, status, counters}`.
- Configuration: `EngineConfig` fields for capacity, max context, seed, reference config, checkpoint, slab, stop tokens, shared model, quantum, reasoning markers and budget, post-thinking policy, decode callback, path, model name, and run log.
- Events: `Event::{Chunk, Done}` with `Section`, `FinishReason`, token counts, ids, and optional `GenerationStats`.
- Serving config: `ServeConfig`, `ServeConfig::validate`, `router`, `serve`, `serve_blocking`, `AppState`, `ChatTemplate`, `Encoder`, `Dialect`, `WireError`.
- Errors: `WireError` carries HTTP status and message; engine failures surface as `oxide_engine::EngineError`.

## Internal Dependencies

- `oxide-engine` for scheduler, slots, sampler, reasoning, checkpoints, Qwen4 and reference models, stats, and errors.
- `oxide-models` for reference configuration and models used by tests.
- `axum`, `tokio`, `tokio-stream`, and `flume` for HTTP, async runtime, SSE, and bounded channels.
- `serde`, `serde_json`, `thiserror`, and `tracing`.
- Dev dependency `oxide-io` is not listed in this crate; tests use reference models directly.

## Consumers

- `oxide-cli serve` builds `EngineConfig` and `ServeConfig`, detects the chat template, installs tokenizer encoding, selects the code path before binding, and calls `serve_blocking`.
- Tests and external clients use the routes and typed engine API.
- Frontend crates do not call this HTTP server; they consume engine metrics and types directly.

## Invariants and Constraints

- HTTP handlers never touch model state directly; all model work goes through the actor.
- Channels are bounded, so backpressure reaches producers.
- Every accepted or refused request produces exactly one `Done` event.
- Empty prompts and prompts at or above `max_context` are refused.
- Stop tokens do not count as generated output.
- Reasoning splitter enforces the reasoning budget without leaking marker text or hidden reasoning into content.
- Concurrent requests must remain isolated; tests assert independent behavior.
- `force_path` is refused in serve mode, and serving the reference path requires explicit fallback permission.
- `unsafe_code` is denied in this crate.
- Checkpoint restore must reproduce an identical continuation.

## Extension Points

- Add a dialect by extending `Dialect`, `wire` parsing/response/frame builders, and route wiring; keep request meaning routed through `Generate`.
- Add endpoints that submit commands or read counters without touching model state inside handlers.
- Add chat templates in `ChatTemplate` and template detection in `http.rs`.
- Extend `EngineConfig` with explicit typed settings; avoid hidden environment-driven behavior.

## Testing

- `tests/gates.rs` drives the real actor and covers: EOS ends a turn without counting as output, reasoning budget is enforced without content leaks, four concurrent requests stay isolated, draft checkpoint restore yields identical continuation, and a two-pass loop matches manual scheduling bitwise.
- Unit tests in `http.rs` cover chat template detection and request handling helpers.
- Unit tests in `wire.rs` cover dialect schemas, stream state, and SSE frames.
- Some HTTP tests refer to `tests/fixtures/qwen4-35b-a3b`, which is not present in the current checkout.

## Implementation Notes

The actor loop polls the command channel with a short idle timeout (5 ms) so it can make scheduler progress while no command arrives. It drains commands, runs scheduler steps, transitions slots from prefill to decode, finalizes finished slots, and exits when stopping with zero active slots. Counters live in atomics shared with handles; engine state does not.

The HTTP layer defaults `max_tokens` to 256 when a request omits it and clamps to 8192. Streaming completion frames attempt tool-call detection over accumulated content. `/status` and `/metrics` do not acquire model ownership; they query the actor or read atomics.

## Known Gaps and Unresolved Areas

- The Qwen4 fixture directory referenced by an HTTP template detection test is absent from this checkout.
- HTTP-level behavior beyond the source and tests above is not established here; no external interoperability suite was found.

## Related Documentation

- [Root README](../../README.md)
- [oxide-engine](../oxide-engine/README.md)
- [oxide-models](../oxide-models/README.md)
- [oxide-cli](../oxide-cli/README.md)
- [tests](../../tests/README.md)
- [xtask](../../xtask/README.md)
