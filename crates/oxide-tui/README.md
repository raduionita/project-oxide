# oxide-tui

## Purpose

`oxide-tui` is the terminal frontend for Oxide. It separates a plain-Rust state model from a fixed-layout Ratatui renderer and includes a deterministic headless frame-cost gate.

## Responsibilities

- Maintain transcript, metrics, model picker, prompt editor, context slider, KV tier, acceptance, and reasoning visibility state as plain Rust without terminal or clock dependencies.
- Wrap transcript rows once on append and render only the visible tail so frame cost is bounded by viewport size rather than conversation length.
- Keep fixed-capacity metric rings and derive rates instead of storing repeated computed values.
- Render a status header, stream pane, sidebar, and prompt footer using Ratatui.
- Provide an interactive Crossterm binary plus `--headless` cost measurement used by `xtask tui-bench`.
- Measure render and streaming cost against Ratatui `TestBackend`.

## Architecture

`src/state.rs` defines `AppState` and its substructures: `Transcript`, `Row`, `RowKind`, `Ring`, `Metrics`, `ModelPicker`, `PromptEditor`, `ContextSlider`, `KvTiers`, and `AcceptanceRow`. State mutation is append or counter based, and `visible_len` collapses reasoning rows when reasoning display is off. `AppState::key` maps key events to an `Action` without performing terminal I/O.

`src/render.rs` draws one frame from `AppState`. The layout is fixed: status header, stream pane, metrics sidebar, and prompt footer. The stream pane asks the transcript for only the visible viewport rows, and sidebar widgets read fixed rings or already-derived labels. `render::describe` renders to strings for tests.

`src/lib.rs` exposes both modules, `FRAME_MS`, `RenderCost`, `render_cost`, `StreamCost`, `stream_cost`, `demo_state`, and `wire`. `src/main.rs` parses CLI options, runs either headless measurement or interactive terminal mode, and contains the demo stream driver.

## Directory Structure

```text
crates/oxide-tui/
  Cargo.toml
  src/
    lib.rs       module exports, frame constants, cost measurement, tests
    state.rs     AppState, transcript, rings, widgets, key handling, tests
    render.rs    fixed-layout drawing, formatting, tests
    main.rs      CLI parsing, headless gate, interactive Crossterm loop
```

## Important Files

- `src/lib.rs`: frame budget and render/stream cost measurement.
- `src/state.rs`: transcript wrapping, viewport tail selection, reasoning collapse, sanitization, metric rings, acceptance and KV widgets, model picker, editor, slider, `Action` and key handling.
- `src/render.rs`: frame layout and widget rendering.
- `src/main.rs`: `Options`, argument parsing, `headless` gate, interactive loop, and demo behavior.

## Core Concepts

### Bounded state reads

`Transcript` stores rows already wrapped to `WRAP = 96` characters. Appends never rewrite history. `visible_len` and `viewport` return the tail window needed for drawing, optionally skipping reasoning rows. `Ring` holds fixed capacity values and can produce sparkline bins. `Metrics` derives expert hit rate and best speculative depth from stored counters and rows.

### Frame cost gate

`render_cost(state, width, height, frames)` drives the real renderer against `ratatui::backend::TestBackend` and reports `RenderCost` with per-frame time, overhead relative to a frame budget, and frames per second. `stream_cost` pushes new rows between frames and measures incremental cost. `FRAME_MS = 1000 / 60`.

### Input and actions

`AppState::key` handles editing, scrolling, reasoning toggle, model selection, context adjustment, submit, and cancel keys. It returns an `Action` such as send, cancel, or none; it does not write to a terminal or call an engine. The interactive binary translates actions into UI behavior, and in demo mode streams synthetic output.

### Context stops

The context slider exposes stops at 32K and 128K tokens. `ContextSlider` snaps requested values to a step within range, and `KvTiers` projects tier bytes and hit rate from page counts.

## Execution Flow

### Headless mode

1. Parse options, defaulting to 20,000 tokens, 120 frames, 160x48 viewport, and 30 tokens per second.
2. Build `demo_state(tokens)`, measure `render_cost` over frames and `stream_cost` over incremental updates.
3. Print one JSON line with tokens, frames, dimensions, per-frame milliseconds, fps, frame budget usage, tokens per second, drawn rows, and overhead.
4. Exit nonzero if the render or stream gate fails. `xtask tui-bench` runs this path in release with 20,000 tokens and 240 frames.

### Interactive mode

1. Enter alternate screen and raw mode, install Crossterm backend.
2. Poll key events, dispatch `AppState::key`, and adjust state or actions.
3. Draw frames on a fixed frame interval, applying scrolling, reasoning toggles, prompt editing, and demo streaming.
4. Restore terminal state on exit.

## Public Interfaces

- `FRAME_MS`, `RenderCost`, `StreamCost`, `render_cost`, `stream_cost`, `demo_state`, `wire`.
- `state::{AppState, Action, Row, RowKind, Transcript, Ring, Metrics, AcceptanceRow, KvTiers, ModelPicker, PromptEditor, ContextSlider}`.
- `render::{draw, describe}`.
- Binary `oxide-tui` flags: `--demo`, `--headless`, `--tokens`, `--frames`, `--width`, `--height`, `--tps`.

## Internal Dependencies

- `oxide-engine` for `ThermalState` and shared formatting helpers such as `format_context`.
- `oxide-io` listed as a dependency for state/ui data where needed.
- `ratatui` and `crossterm` for rendering and terminal events.

## Consumers

- Users run `oxide-tui` for a terminal dashboard.
- `xtask tui-bench` runs the release headless gate.
- No other crate links the TUI as a library in this workspace, but its state and cost functions are public for tests and tooling.

## Invariants and Constraints

- State has no terminal dependency and no wall-clock reads.
- Per-frame transcript reads are bounded by visible rows, not total transcript length.
- Transcript rows are wrapped on append and never rewritten.
- Control bytes are stripped from transcript text.
- Derived rates are computed from counts, not stored separately.
- Reasoning content is hidden when toggled off without deleting history.
- `unsafe_code` is denied.
- The headless mode is deterministic for fixed options and exits nonzero on a failed cost gate.

## Extension Points

- Add rows or widgets as new state types with bounded per-frame reads; keep derived values computed.
- Add keys and actions in `state::key` and handle them in the interactive binary.
- Add sidebar or status data from shared engine metrics without duplicating arithmetic.
- Extend render cost checks in tests when adding expensive widgets.

## Testing

- `src/state.rs` unit tests cover wrap-on-append history immutability, viewport tail and reasoning collapse, slider snapping, picker wrap and editor roundtrip, derived metric rates, KV tier placement, key handling for visible text, control byte stripping, and ring capacity and scaling.
- `src/render.rs` tests cover frame description and layout rendering.
- `src/lib.rs` tests cover render and stream cost behavior against `TestBackend`.
- The headless CLI gate is additional runtime validation used by `xtask`.

## Implementation Notes

The interactive binary defaults to a demo without an attached engine when run with `--demo`, and displays an event row when no engine is attached. Demo mode advances a synthetic stream at the configured `--tps` and frame interval. Headless mode is a measurement gate rather than an engine benchmark; it exercises the actual renderer and state updates.

## Known Gaps and Unresolved Areas

- The TUI does not appear to connect to a live engine actor in this checkout; the source shows demo streaming and an unattached event notice. Live integration details beyond that are not established here.

## Related Documentation

- [Root README](../../README.md)
- [oxide-engine](../oxide-engine/README.md)
- [oxide-gui](../oxide-gui/README.md)
- [xtask](../../xtask/README.md)
- [tests](../../tests/README.md)
