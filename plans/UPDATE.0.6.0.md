# Update 0.6.0 - Interfaces: TUI, GUI, packaging

**Status:** done. Notarized distribution deferred.

## Specs

**Goal.** Give the engine a usable face: a TUI that stays at 60 fps on a 20k-token transcript, a Tauri GUI over typed IPC, and a package that installs and produces a first token quickly.

**Scope.** TUI stream pane, reasoning collapse, rate and acceptance sparklines, MoE and memory widgets, context slider, model picker; Tauri 2 IPC with model manager, chat, spec-tree visualizer and memory dashboard; DMG and cask.

## Decisions

**Notarization deferred.** Developer ID signing, notarization/stapling and the published Homebrew cask move to the backlog because no Apple Developer ID is available. The packaging pipeline, ad-hoc DMG and cask generator are implemented; only Apple's leg is outstanding.

## Tasks

All shipped: TUI widgets and keys, GUI IPC and views, package pipeline, ad-hoc signing and cask.

## Validation

- TUI at 20,000 tokens: `per_frame_ms 0.2235`, 4,473.9 fps, 0.67% of one core at 30 tok/s.
- Fresh DMG install to first token: 0.20 s on `tests/fixtures/reference-tiny`.
- `cargo xtask ci` green.

Gates: passed, except the notarized artifact which is deferred on purpose.
