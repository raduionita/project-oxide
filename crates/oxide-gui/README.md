# oxide-gui

## Purpose

`oxide-gui` owns the desktop frontend's typed IPC contract and backend state projection. It supports a headless self-test without a window server and an optional thin Tauri shell adapter behind a feature flag.

## Responsibilities

- Define serializable commands and events for model selection, context stops, prompt submission, cancellation, reasoning visibility, spec tree display, refresh, and snapshots.
- Project engine metrics, acceptance rows, expert placement, KV placement, thermal state, memory, and chat messages into display-ready view types.
- Validate commands and maintain backend state without a webview.
- Emit a first-run warning for large model downloads.
- Provide a thin Tauri adapter for commands, snapshots, and model discovery under the optional `tauri-shell` feature.
- Run a scripted headless self-test through the default binary when the Tauri feature is off.

## Architecture

`src/ipc.rs` contains the entire contract: `Command`, `Event`, `Snapshot`, view structs, `IpcError`, and `Backend`. Commands and events are serde tagged JSON with `snake_case` tags. `Backend::dispatch` validates a command against current state, mutates counters or selections, and returns a snapshot event, warning, or rejection. `Backend::handle_json` decodes JSON commands and encodes JSON events.

All view projections come from `oxide_engine::metrics` and shared engine types, including `MemorySnapshot`, `ThermalState`, and `Tree`. The backend does not duplicate byte conversion, context formatting, or rate math. `src/lib.rs` re-exports the IPC types and denies unsafe code.

`src/tauri_shell.rs` is compiled only with the `tauri-shell` feature. It wraps `Backend` in a `Mutex` under `Shell`, exposes Tauri `command` and `snapshot` handlers, discovers models through `OxidePaths::discover().discover_models()`, and starts the Tauri builder. `src/main.rs` either runs the Tauri shell or, without the feature, drives the IPC backend with a scripted session and prints events.

The `ui/` directory holds the static frontend entry, `tauri.conf.json` configures the shell, and `gen/` plus `icons/` contain generated artifacts.

## Directory Structure

```text
crates/oxide-gui/
  Cargo.toml
  build.rs            tauri_build only when tauri-shell is enabled
  tauri.conf.json
  src/
    lib.rs            module exports and re-exports
    ipc.rs            Command, Event, Snapshot, views, Backend, tests
    tauri_shell.rs    feature-gated Tauri adapter
    main.rs           headless self-test or Tauri entry
  ui/                 static frontend
  gen/                generated schemas, not architectural code
  icons/              generated icons, not architectural code
```

## Important Files

- `src/ipc.rs`: IPC contract, `Backend`, `LARGE_DOWNLOAD_BYTES`, `download_warning`, `size_label`, `snap_context`.
- `src/lib.rs`: public surface and `#![deny(unsafe_code)]`.
- `src/tauri_shell.rs`: `Shell::new`, `command`, `snapshot`, `discover_models`, `run`.
- `src/main.rs`: no-feature scripted self-test and feature-enabled shell entry.
- `Cargo.toml`: default features empty; `tauri-shell = ["dep:tauri"]`.
- `build.rs`: runs `tauri_build::build()` only when `CARGO_FEATURE_TAURI_SHELL` is set.

## Core Concepts

### Typed IPC

`Command` variants are `SetContext { tokens }`, `PickModel { path }`, `SendPrompt { text }`, `Cancel`, `ToggleReasoning`, `ShowTree { levels, max_nodes, max_depth }`, and `Refresh`. `Event` variants are `Snapshot { snapshot }`, `Warning { bytes, size, message }`, and `Rejected { reason }`. Decode or rejection failures use `IpcError`.

`Snapshot` includes revision, selected model and model list, running state, context and maximum, memory view, acceptance rows for depths up to `MAX_DEPTH`, expert and KV placement, thermal string, GPU busy fraction, tokens per second, inter-token latency, optional tree view, and chat messages.

### Backend behavior

`Backend::new` starts with the 32K context stop, 128K maximum, reasoning visible, empty metrics, nominal thermal state, and idle running state. `SetContext` snaps to supported stops. `PickModel` rejects unknown paths and emits a large-download warning at or above 20 GB decimal. `SendPrompt` rejects empty or concurrent prompts, appends messages, and marks running. `Cancel` rejects when idle. Context changes while running are rejected where the source requires it. Every mutation increments the revision.

### Views and metrics

View types flatten display-ready values from engine metrics: `MemoryView`, `AcceptanceView`, `ExpertView`, `KvView`, `TreeView`, `TreeNodeView`, `ChatMessage`, `MemoryView`, and `ModelInfo`. `snap_context` snaps context tokens to stops. `size_label` formats bytes for human display. Memory, expert, KV, acceptance, tree, and runtime methods update their corresponding backend fields.

### Optional Tauri shell

The default build has no Tauri dependency compiled in. With `tauri-shell`, the thin adapter exposes the same backend the tests drive. `discover_models` maps Oxide and Hugging Face store kinds to `repacked` and `hf` display labels. This keeps the window behavior identical to the IPC contract.

## Execution Flow

### Default headless build

1. `cargo run -p oxide-gui` compiles without `tauri-shell`.
2. `main` builds a `Backend` over a small model list, dispatches scripted commands such as snapshots and prompts, and prints serialized events.
3. This runs without a window server and validates the IPC path.

### Tauri build

1. Enable `--features tauri-shell`.
2. `build.rs` invokes Tauri build tooling.
3. `run` discovers local models, creates `Backend`, manages `Shell`, registers `command` and `snapshot`, and starts the webview runtime.
4. The UI sends typed commands and receives snapshots or warnings through the IPC contract.

### Command state cycle

1. Decode a command or call `dispatch`.
2. Reject invalid commands or unknown model paths.
3. Apply the mutation and increment revision.
4. Return a full snapshot event, a warning event, or a rejection error.

## Public Interfaces

- Re-exported types: `AcceptanceView`, `Backend`, `ChatMessage`, `Command`, `Event`, `ExpertView`, `IpcError`, `KvView`, `MemoryView`, `ModelInfo`, `Snapshot`, `TreeNodeView`, `TreeView`, `download_warning`, `size_label`, `snap_context`.
- Backend methods: `new`, `reasoning`, `set_memory`, `set_runtime`, `cycle`, `placement`, `set_tree`, `snapshot`, `dispatch`, `handle_json`.
- Feature-gated shell: `tauri_shell::{Shell, discover_models, run}` and Tauri commands `command`, `snapshot`.
- Constant: `LARGE_DOWNLOAD_BYTES = 20 * 1000 * 1000 * 1000`.

## Internal Dependencies

- `oxide-engine` for metrics, memory snapshots, thermal state, tree structures, reasoning section types, and speculative depth limits.
- `oxide-io` for `OxidePaths` model discovery and store kinds.
- `serde` and `serde_json` for IPC encoding.
- `thiserror` for `IpcError`.
- Optional `tauri` and build-time `tauri-build` only with the `tauri-shell` feature.

## Consumers

- The desktop UI consumes the IPC contract and snapshot types.
- `oxide-gui`'s own tests and headless binary exercise `Backend`.
- CLI and TUI share engine metric views but do not depend on this crate.

## Invariants and Constraints

- The IPC contract is the boundary between frontend and engine; views are flattened display-ready projections from shared metrics.
- Backend state does not require a webview, and protocol tests must run without a window server.
- Default features exclude Tauri so normal workspace builds stay headless.
- `unsafe_code` is denied.
- Command validation rejects invalid state transitions rather than silently accepting them.
- Large downloads at or above 20 GB decimal produce a warning without deleting cache contents.
- Context commands snap to supported stops.

## Extension Points

- Add commands and events in `ipc.rs` with serde tags and update `dispatch` and tests; keep the Tauri adapter thin.
- Add view projections from shared engine types without recomputing engine math in the frontend.
- Add TUI/Tauri features behind explicit feature flags so the default build remains lightweight.

## Testing

- Unit tests in `src/ipc.rs` cover the IPC contract, dispatch, warnings, snapshots, context snapping, and state limits without a webview.
- The default binary doubles as a scripted IPC self-test.
- Tauri shell behavior is not covered by headless unit tests and has no window-server test harness in this checkout.

## Implementation Notes

`Backend` uses `revision` to let clients detect snapshot changes. `set_memory`, `set_runtime`, `cycle`, `placement`, and `set_tree` are the hooks for live runtime updates. `Command::ShowTree` builds a `Tree` from candidate levels, limits, and budgets and stores its projection. Unknown model paths and empty prompts are rejected explicitly.

The `gen/` schemas and `icons/` assets are generated artifacts and are not documented as architectural components. `ui/index.html` is the static frontend shell.

## Known Gaps and Unresolved Areas

- The source in this checkout does not show a full live engine event feed wired into `Backend`; update methods exist, but the exact production wiring beyond the Tauri adapter and scripted self-test is not established here.
- Generated `gen/` and `icons/` contents are not reviewed as source architecture.

## Related Documentation

- [Root README](../../README.md)
- [oxide-engine](../oxide-engine/README.md)
- [oxide-io](../oxide-io/README.md)
- [oxide-tui](../oxide-tui/README.md)
- [xtask](../../xtask/README.md)
