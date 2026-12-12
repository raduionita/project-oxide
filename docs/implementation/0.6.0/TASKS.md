# 0.6.0 - Interfaces (4 weeks; notarized distribution deferred)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] TUI: stream pane with collapsible reasoning, tok/s + ITL sparkline, acceptance per depth, MoE hot/cold hit rate, SSD bytes/token, stall ms, memory widget (pre-load verdict + post-load ledger at 2 Hz), context slider, KV tiers, thermal state, GPU busy %, model picker, prompt editor - `crates/oxide-tui`; `every_widget_is_on_screen_and_reasoning_collapses`, `the_viewport_is_the_tail_and_collapsing_skips_reasoning`, `the_context_slider_snaps_and_reaches_both_stops`, `keys_drive_the_editor_and_only_submit_visible_text`
- [x] Tauri 2 GUI: typed IPC from `oxide-engine::metrics`, model manager, chat, spec-tree visualizer, memory/expert dashboard, 32K/128K slider, first-run warning for >20 GB downloads - `crates/oxide-gui/src/ipc.rs` (typed `Command`/`Event`, six serde tests: `commands_and_events_round_trip_as_json`, `the_context_slider_offers_exactly_the_two_stops`, `a_large_download_raises_the_first_run_warning`, `the_spec_tree_visualizer_places_every_node`, `prompt_cancel_and_reasoning_follow_the_session_rules`, `the_snapshot_projects_memory_and_counters`); `cargo build -p oxide-gui --features tauri-shell` succeeds
