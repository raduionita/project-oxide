# oxide-gui

## Purpose

`oxide-gui` hosts the shared Oxide web interface in a native Tauri window. It connects to or spawns the stateless inference server, starts the loopback UI host from `oxide-ui`, and opens the tokenized bootstrap URL. The default library build stays headless for option parsing and lifecycle tests; the desktop binary requires the `tauri-shell` feature.

## Responsibilities

- Parse desktop connection options (`--model`, `--port`, `--server`) and connect through `oxide-client` with explicit ownership.
- Start the shared `oxide-ui` loopback host, including token auth, chat persistence, streaming proxies, and settings.
- Open one Tauri window pointed at the local UI origin and size it for desktop use.
- Shut down the UI host and any owned inference server when the window closes.
- Show a static dark error page when startup fails before the UI is reachable.

## Architecture

`src/lib.rs` contains `GuiError`, `GuiOptions`, and `RunningHost`. `RunningHost::start` mirrors the web command flow: resolve paths, attach to an explicit server, connect or spawn for a model query, reuse a discovered server, or spawn the first local model. It then asks the server to load the requested model when the active model differs and launches `UiHost`.

`src/tauri_shell.rs` is compiled only with `tauri-shell`. A dedicated host thread with its own Tokio runtime starts `RunningHost`, sends the bootstrap URL back to the main thread, and waits on a stop channel. The Tauri builder creates the webview with `WebviewUrl::External` using that URL. A managed `Lifecycle` holds the stop sender and join handle; `CloseRequested` signals shutdown and `RunEvent::Exit` joins the host thread. Startup errors open a bundled static fallback window with a short explanation.

## Directory Structure

```text
crates/oxide-gui/
  Cargo.toml
  build.rs            tauri_build only with tauri-shell
  tauri.conf.json     no default windows, frontendDist ui, bundle app and dmg
  src/
    lib.rs            options, RunningHost, feature-gated run
    main.rs           binary entry point
    tauri_shell.rs    window creation and process lifecycle
  ui/
    error.html        startup failure fallback
    error.css         dark palette fallback styling
  icons/              packaged app icons
  gen/                generated schemas, not architectural code
```

## Important Files

- `src/lib.rs`: public library surface and `#![deny(unsafe_code)]`.
- `src/tauri_shell.rs`: `run`, host thread startup, `Lifecycle`, window and error fallback creation.
- `Cargo.toml`: `[[bin]] oxide-gui` requires `tauri-shell`; default features are empty.
- `tauri.conf.json`: `windows: []` because the window is created in Rust; `frontendDist` points at the error page bundle.
- `build.rs`: invokes `tauri_build::build()` only when `CARGO_FEATURE_TAURI_SHELL` is set.

## Core Concepts

### Connection and ownership

`GuiOptions` matches `oxide gui` flags. With `--server`, the command attaches and never stops that server. Without it, `oxide-client` discovers a live local server or spawns `oxide serve` with `OXIDE_STDIN_LIFELINE=1`; closing the window closes the spawned server's stdin and waits for graceful exit. If `--model` names a loaded model whose path differs, the host requests a switch before opening the UI.

### Shared UI host

All chat behavior comes from `oxide-ui`: the native window is a webview over loopback HTTP, not a separate Tauri command bridge. Chat files under `~/.oxide/chats` are owned by the UI host and its `oxide-chats` store. There is no frontend IPC command protocol and no duplicated engine snapshot projection in this crate.

### Error fallback

If the host thread cannot start or times out, the Tauri setup creates a window loading `ui/error.html` with a short message directing the user to run `oxide gui` from a terminal for details. The error detail is also printed to stderr and used as the window title context.

### Execution flow

1. `oxide gui` finds the sibling `oxide-gui` executable and forwards `--model`, `--port`, and `--server`.
2. `main` parses `GuiOptions` and calls `run`.
3. The host thread creates its own Tokio runtime, starts `RunningHost`, and sends the UI URL over a synchronous channel.
4. The main thread opens the Tauri webview at that URL.
5. On close, the stop channel wakes the host thread, which shuts down the UI host (marking active replies interrupted and draining work) and stops an owned server.
6. The process exits after the host thread joins.

## Public Interfaces

- `GuiError`: I/O, paths, client, UI, model lookup, and usage errors.
- `GuiOptions`: parsed `--model`, `--port`, `--server` flags.
- `RunningHost`: async `start`, `url`, `local_url`, and `shutdown`.
- `run(options)`: available with `tauri-shell`; starts the desktop window.

## Internal Dependencies

- `oxide-client` for inference discovery, spawn ownership, model loading, and shutdown.
- `oxide-ui` for the loopback UI host and bootstrap URL.
- `oxide-io` for paths and model resolution.
- `tokio` for the host runtime and shutdown synchronization.
- Optional `tauri` and build-time `tauri-build` only with `tauri-shell`.

## Consumers

- `oxide gui` launches the desktop binary with forwarded flags.
- `xtask frontends` compiles the crate with `tauri-shell` as a CI gate.

## Invariants and Constraints

- Attached sessions never stop the inference server; only clients that spawned it may signal it.
- Window close always initiates UI host shutdown before the process exits.
- Chat persistence stays in `oxide-chats` through the shared UI host; no chat files are stored by the server or Tauri layer.
- Default features exclude Tauri so workspace builds and tests stay headless.
- `unsafe_code` is denied.
- The window loads only the local bootstrap URL from the UI host; arbitrary remote URLs are not accepted by the UI host state checks.

## Testing

- `cargo test -p oxide-gui` covers option parsing and headless compilation.
- `cargo check -p oxide-gui --features tauri-shell` verifies the desktop shell and embedded context compile.
- `cargo xtask frontends` checks web assets and the Tauri feature build.
- Interactive window behavior requires a macOS desktop session and is verified manually.

## Known Gaps

- There is no automated window-server test for the Tauri shell in this checkout.
- The packaged app requires a valid `oxide` binary beside `oxide-gui` under `Contents/MacOS`; `xtask package` creates that layout.

## Related Documentation

- [Root README](../../README.md)
- [oxide-client](../oxide-client/README.md)
- [oxide-ui](../oxide-ui/README.md)
- [oxide-tui](../oxide-tui/README.md)
- [xtask](../../xtask/README.md)
