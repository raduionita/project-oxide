# oxide-tui

## Purpose

`oxide-tui` is the production terminal chat frontend for Oxide. It talks to a live `oxide serve` process through `oxide-client`, stores conversations and preferences through `oxide-chats`, and includes a deterministic `--headless` frame-cost gate used by `xtask tui-bench`.

## Responsibilities

- Show sessions recent-to-old, continue stored chats, and create chats lazily on the first send from the New Chat action or the exact `/new` command.
- Render only the visible transcript rows with width-aware wrapping, including wide characters, while preserving scroll position during streaming, resizing, and reasoning collapse.
- Run network polling, SSE streaming, and storage checkpoints on a background worker with bounded channels and redraw batching at the 60 fps frame interval.
- Provide a multiline composer with Enter to send, Shift-Enter or Ctrl-J for newlines, cursor editing, and draft restoration on local storage failure.
- Show a model selector backed by `/oxide/v1/models` and `/oxide/v1/models/load` with active, loading, busy, pinned, and unavailable states.
- Show a reasoning selector for Off, Low, Medium, and High, disabled when the active model lacks reasoning support, and keep reasoning and content streams separate with collapsible reasoning rows.
- Show PP, TTFT, TG, and live RAM in the usage panel from `/oxide/v1/usage` and completion usage events.
- Support Stop/cancel, error and interrupted labels, server loss and reconnect banners, and periodic chat checkpoints with final complete, interrupted, or error states.
- Recover interrupted assistant messages on startup, report corrupt or unsupported chat files as warnings, and surface storage conflicts without overwriting newer files.
- Own the server lifecycle when spawning: exiting stops only servers the TUI spawned and leaves attached servers running.
- Use the shared dark-charcoal palette in truecolor with an indexed 256-color fallback.

## Architecture

```text
crates/oxide-tui/
  Cargo.toml
  README.md
  src/
    lib.rs        public exports, frame constants, render/stream cost, tests
    palette.rs    shared RGB tokens, Theme, truecolor/256 fallback
    layout.rs     deterministic geometry shared by wrapping and rendering
    transcript.rs incremental wrapping, visible viewport, sanitized rows
    state.rs      AppState, sessions, selectors, composer, key handling, events
    render.rs     Ratatui drawing, overlays, formatting, render tests
    worker.rs     background Tokio worker, SSE tasks, reconnects, persistence
    headless.rs   local benchmark state and headless gate report
    app.rs        options, connect/spawn selection, terminal loop, panic guard
    main.rs       CLI parsing, headless output, interactive entry
```

`state.rs` is pure UI state with no terminal, network client, or clock. Key handling returns an `Action` describing requested side effects. `app.rs` turns actions into storage writes and bounded worker commands.

`worker.rs` owns a current-thread Tokio runtime on a background thread. The UI sends commands and persistence operations with `try_send`, and drains events once per frame with `try_recv`. The event channel holds streaming deltas, usage updates, model metadata, link state, completion outcomes, and fresh session summaries. Storage writes run through `tokio::task::spawn_blocking` in order so checkpoints, finish operations, and settings saves never block rendering.

`transcript.rs` wraps messages by terminal cell width using `unicode-width`. Rows are cached at the current transcript width; streaming appends only touch the affected tail, and resize or reasoning collapse rebuilds the cache once. Rendering slices only the rows that fit in the transcript rectangle.

## Key Bindings

- `Enter`: send the prompt, or handle exact `/new` by starting a lazy new chat.
- `Shift-Enter` or `Ctrl-J`: insert a newline in the composer.
- `Ctrl-N`: start a lazy New Chat.
- `Ctrl-Up` / `Ctrl-Down`: select the previous or next recent session and load it.
- `Ctrl-M`: open the model selector; `Up`/`Down` move, `Enter` loads, `Esc` closes.
- `Ctrl-R`: open the reasoning selector; arrows move, `Enter` applies, `Esc` closes.
- `Ctrl-T`: expand or collapse reasoning rows.
- `PageUp` / `PageDown`: scroll the transcript; scrolling to the tail resumes follow mode.
- `Ctrl-C`: cancel the active completion. `Esc` also cancels while generating unless it is clearing a notice.
- `Ctrl-Q`: quit. Active replies are marked interrupted before exit.
- `Backspace`, `Delete`, `Left`, `Right`, `Home`, `End`: edit the composer.

## Connection and Lifecycle

`connect_client` chooses one of three startup paths:

1. `--server URL` attaches to an explicit server URL and probes its metadata.
2. `--no-spawn` discovers a live server from `~/.oxide/run/server-<port>.json`, preferring `--port`, and fails when none responds.
3. Default discovery checks live runtime files first, preferring `--port`. If none are live, it spawns through `oxide-client` using `--model` when given, otherwise the saved last model from `~/.oxide/settings.json` when it resolves, otherwise the first locally discovered model. With no local models at all it reports a configuration error.

A spawned server is owned by the client and stopped gracefully when the TUI exits. An attached server is never signalled or stopped. When `--model` is supplied, connecting also resolves the query through `OxidePaths::resolve_model`, compares it with `client.meta().active()` path and status, and calls `/oxide/v1/models/load` when the active model does not match. Model resolution and load errors are returned before raw mode is entered. While running, the worker polls metadata and usage; errors switch the header to `server lost · reconnecting` and trigger discovery retries. An owned server that dies is not respawned mid-session, but the TUI reconnects when the server comes back on the same URL or another discovered server becomes live.

## Persistence

Startup runs `ChatStore::recover_all` to convert stale streaming messages to interrupted, lists recent chats, and loads the most recent chat when present. Sending a message saves the user turn first, creates the assistant streaming message with `begin_assistant`, periodically checkpoints full content and reasoning snapshots, and finishes with `finish_assistant` as complete, interrupted, or error. Storage queue failures and revision conflicts are shown as visible notices.

Model and reasoning selections update `~/.oxide/settings.json` for the next start.

## Palette

Truecolor mode uses these tokens directly; 256-color mode maps each token to the nearest xterm cube or grayscale entry:

- Background `#15171A`
- Surface `#1C1F23`
- Raised `#24282D`
- Border `#343A41`
- Selection `#2E3A48`
- Text `#E6E8EB`
- Muted `#99A1AB`
- Accent `#7FA8D9`
- Success `#7FB58B`
- Warning `#D6A35C`
- Danger `#D97C7C`
- Reasoning `#B39BCB`

`ColorMode::detect` uses truecolor when `COLORTERM` advertises truecolor or 24-bit, and falls back to 256 colors otherwise or when `NO_COLOR` is set.

## Headless Mode

`oxide-tui --headless` builds deterministic local state, including a synthetic 20,000-token transcript, and measures the real renderer and incremental streaming path without contacting a server. Defaults are 20,000 tokens, 240 frames, 160x48, and 30 tokens per second.

It prints one JSON line with keys `tokens`, `frames`, `width`, `height`, `per_frame_ms`, `fps`, `frame_budget`, `tps`, `drawn`, and `overhead`. The command exits nonzero when the mean frame exceeds the 60 fps budget (`FRAME_MS = 1000 / 60`) or streaming redraw overhead exceeds 1% of a core. `xtask tui-bench` runs this path in release with those defaults.

## Public Interfaces

Binary `oxide-tui` flags:

- `--server URL`: attach to an explicit URL.
- `--port PORT`: preferred discovery and spawn port, default 1234.
- `--model MODEL`: model query used when spawning.
- `--no-spawn`: attach only, never spawn.
- `--headless`, `--tokens N`, `--frames N`, `--width N`, `--height N`, `--tps N`: frame-cost gate options.
- `-h`, `--help`: usage text.

Library entry points for `oxide tui` and other frontends:

- `TuiOptions { server, port, model, no_spawn, oxide_bin }` with `TuiOptions::new()` and `Default`.
- `TuiError` with `Display` and `Error`.
- `connect_client(&TuiOptions, &OxidePaths, Option<&str>) -> Result<Client, TuiError>` for explicit connection setup.
- `run(TuiOptions) -> Result<(), TuiError>` uses default Oxide paths, settings, and store.
- `run_with(TuiOptions, OxidePaths, ChatStore, Settings) -> Result<(), TuiError>` connects and runs with explicit storage paths.
- `run_with_client(TuiOptions, OxidePaths, ChatStore, Settings, Client) -> Result<(), TuiError>` runs with an already connected client.
- `local_state`, `HeadlessOptions`, `HeadlessReport`, `run_headless`, `render_cost`, `stream_cost`, `FRAME_MS`, `FRAME_DURATION`.
- `AppState`, `Action`, `Transcript`, `Row`, `RowKind`, `Composer`, `UsagePanel`, `ModelSelector`, `ReasoningSelector`, `ReasoningLevel`, `LinkState`, `Notice`, `Theme`, `ColorMode`, `PALETTE`.
- `render::draw(frame, &AppState, &Theme)` and `render::describe_usage`.

## Invariants and Constraints

- `unsafe_code` is denied.
- Rendering reads only visible transcript rows; frame cost does not scale with transcript length.
- Streaming redraws are batched to the frame interval; streaming updates never block the render thread.
- Transcript text strips control bytes except newlines before wrapping or rendering.
- Terminal raw mode, alternate screen, and cursor are restored on normal exit, errors, and panic through a panic hook and drop guard.
- Only servers spawned by this process are stopped on exit.
- Headless mode is deterministic for fixed options and fails nonzero on a failed gate.

## Testing

`cargo test -p oxide-tui` covers:

- Palette tokens and truecolor/256 fallback mapping.
- Layout breakpoints and narrow terminal geometry.
- Transcript wrapping of wide characters, explicit blank lines, incremental streaming matching rebuild, viewport tail slicing, reasoning collapse, and control byte sanitization.
- Session recent ordering and selection, model selector states and loading, reasoning selector enabling/disabling, composer newline and editing behavior, exact `/new`, completion request construction, usage application, error and interrupted message states, scroll preservation on streaming, and resize rewrapping.
- Renderer output for sessions, transcript, composer, usage panel, selector overlays, errors, server loss banners, interrupted labels, and narrow terminal layouts.
- Spawn model selection order (explicit, resolvable last model, first discovered model), `--model` attach matching and load path, and connection validation.
- 20,000-token transcript memory and frame cost, frame budget, and batched streaming draw count.

Run `cargo clippy -p oxide-tui --all-targets` for lint coverage.

## Known Gaps

- Reconnect probes the same server URL and discovers another live server, but does not spawn a replacement server if an owned server exits mid-session.
- Interactive terminal rendering is covered through Ratatui `TestBackend`; a real TTY smoke test is manual.

## Related Documentation

- [Root README](../../README.md)
- [oxide-client](../oxide-client/README.md)
- [oxide-chats](../oxide-chats/README.md)
- [xtask](../../xtask/README.md)
