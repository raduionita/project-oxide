# oxide-client

## Purpose

`oxide-client` is the typed client and process lifecycle layer for Oxide servers. It talks to the loopback HTTP API from `oxide serve`, discovers live servers through `~/.oxide/run/server-<port>.json`, and spawns or attaches to a server with explicit ownership tracking.

## Responsibilities

- Typed metadata, model catalog, load, usage, and stateless completion requests over reqwest.
- Streaming completions over SSE with reasoning, content, usage, and done events.
- Runtime discovery with metadata probing and safe removal of stale files.
- Server spawning through `oxide serve --model <query> --host 127.0.0.1 --port <port>` with a piped stdin lifeline and optional `OXIDE_API_KEY` environment authentication.
- Startup locking with stale pid recovery and bind race fallback to attaching.
- Graceful owner shutdown by closing stdin, waiting, then killing after a timeout.
- Attached clients never signal or stop servers they did not spawn.

## Architecture

`src/types.rs` defines wire structs for metadata, models, usage, completion requests, events, results, and runtime files. `src/http.rs` builds the reqwest client and turns non-success responses into status errors with server messages. `src/sse.rs` is an incremental SSE parser handling comments, multi-line data, CRLF, and chunk boundaries. `src/client.rs` implements HTTP methods and completion streaming via callback, channel, or non-streaming calls. `src/discovery.rs` reads runtime files, validates liveness through unauthenticated `/health`, probes `/oxide/v1/meta` with optional API auth, preserves live runtime files when metadata is unauthorized, and removes stale files only when unchanged. `src/lifecycle.rs` resolves the executable, manages the startup lock, spawns or attaches, and owns child shutdown.

## Directory Structure

```text
crates/oxide-client/
  Cargo.toml
  README.md
  src/
    lib.rs        public exports and crate attributes
    error.rs      ClientError variants
    types.rs      wire and lifecycle types
    http.rs       reqwest setup and error decoding
    sse.rs        incremental SSE parser
    client.rs     Client, completion streaming and channel
    discovery.rs  runtime files and server probing
    lifecycle.rs  config, spawn, lock, shutdown
  tests/
    common/mod.rs local test HTTP server, temp paths, fake binaries
    lifecycle.rs  attach, spawn, crash, race and stale cleanup tests
```

## Public Interfaces

- HTTP: `Client::{new, attach, attach_with_key, server_url, is_owner, meta, models, load_model, load, usage, complete, complete_channel, complete_once, shutdown, close}`.
- Lifecycle: `Client::{connect_or_spawn, connect_or_spawn_with}` and `ClientConfig` builders for paths, host, port, base URL, executable, API key and timeouts.
- Discovery: `list_servers`, `list_servers_with_timeout`, `list_servers_with_options`, `find_server`, `find_server_with_options`, `runtime_file_path`, `DiscoveredServer`.
- SSE: `SseParser::{new, push, finish}` and `SseFrame`.
- Types: `Meta`, `ActiveModel`, `EngineInfo`, `Capabilities`, `ModelInfo`, `ModelsResponse`, `LoadRequest`, `LoadResult`, `LoadedModelInfo`, `Usage`, `UsageSnapshot`, `UsageTotals`, `MemoryUsage`, `LiveUsage`, `UsageCounters`, `Message`, `CompletionRequest`, `CompletionUsage`, `CompletionDone`, `CompletionEvent`, `CompletionResult`, `RuntimeInfo`.
- Errors: `ClientError` with `Io`, `Http`, `HttpStatus`, `Sse`, `Json`, `Paths`, `Model`, `Unavailable`, `Lock`, `Spawn`, `Startup`, and `Cancelled` variants.

## API Summary

```rust
let client = Client::connect_or_spawn("Qwen/Qwen4").await?;
let meta = client.meta().await?;
let models = client.models().await?;
let loaded = client.load_model("Qwen/Qwen4", None, None).await?;
let usage = client.usage().await?;
let events = client.complete(req, |event| { /* Reasoning, Content, Usage, Done */ }).await?;
let result = client.complete_once(req).await?;
let mut channel = client.complete_channel(req);
client.shutdown()?; // owner only; attached clients no-op
```

## Lifecycle Details

`connect_or_spawn` first probes discovered runtime files and attaches to the best live server, preferring the configured port. If none respond, it probes again under `~/.oxide/run/startup.lock`, resolves the model through `OxidePaths::resolve_model`, spawns `oxide serve --model <query> --host 127.0.0.1 --port <port>`, and waits for both a matching runtime file pid and a ready metadata response. A child exit falls back to discovery probing for a short grace window so bind races attach to the winning server.

The server executable resolves from `ClientConfig::with_bin`, then `OXIDE_BIN`, then the current executable when it is named `oxide`, then `oxide` on `PATH`. Client configuration carries an optional API key (`--api-key` or `OXIDE_API_KEY`) that becomes a bearer header and is passed to spawned servers through the environment, never through command-line arguments.

Ownership is recorded only for a child spawned by this process. Owner `shutdown` or `close` drops stdin to trigger the server lifeline, waits up to the close timeout, then kills and reaps the child, and removes the runtime file only when its pid still matches. Dropping the last client clone performs the same shutdown for owned servers only.

## Testing

Unit tests cover SSE framing and stale discovery cleanup. Lifecycle tests use a local `std::net::TcpListener` server and fake `oxide` scripts to verify attach, typed APIs, streaming, channel cancellation, owner graceful exit and drop cleanup, owner crash stale cleanup, concurrent startup ownership, bind race attach, and stale runtime file replacement without requiring Metal or a real model.

## Invariants and Constraints

- `unsafe_code` is denied.
- Stale runtime files are removed only when their bytes still match the probed content.
- Startup lock files use atomic create and reclaim dead pids.
- Attached clients never signal, kill, or remove runtime files for running servers.
- HTTP error messages include status and the server error message when present.
- Completion streams drop the response on error or receiver cancellation.
