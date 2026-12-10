# Changelog

All notable changes to Oxide are recorded here. The format is intentionally plain: each entry says what changed and, where a gate exists, the measurement that passed it.

## 0.7.0 — 2026-12-10

Hardening release: crash-safe storage, resource accounting, cooperative cancellation, thermal and memory-pressure response, and the fuzz/soak/CI machinery that keeps those guarantees measurable.

### Added

- Crash-safe spill cache in `oxide-io::Cache`: payloads are written to a temporary file, synced, and renamed before the index is replaced; `load` audits the cache and discards missing, short, checksum-mismatched, unsafe-path, orphaned, and stale-temp entries; a corrupt index is quarantined instead of trusted.
- Slab manifest reader/writer in `oxide-io::SlabIndex`, with `OXSLAB01` magic, a 64 MiB manifest cap, per-tensor offsets, and FNV-1a checksums.
- KV spill store and lease table in `oxide-engine::SpillStore` / `LeaseTable`: insert/read/evict with an explicit capacity, generation revocation, double-release detection, leak and stale-lease reporting, page/byte accounting, and recovery-discard counters.
- Thermal and memory-pressure governor in `oxide-engine::Governor`: hotter thermal states are adopted immediately, cooler states step down after `COOL_STREAK = 3`, and the resulting policy is monotone across depth, batch, pause, and background shedding. Pressure buckets drive `JetsamPlan`: warn evicts a slice of experts, critical also spills KV, and jetsam evicts all experts, spills half the KV pages, and refuses admission.
- `MemoryAccount` with commit/release/reconcile and drift reporting, so the ledger can be checked against measured usage rather than trusted by construction.
- Cooperative cancellation via `CancelToken`: checked at speculative-cycle and decode-pass boundaries; cancellation returns `EngineError::Cancelled` with the KV holding exactly the tokens that were produced. `SpecDecoder::history` exposes that prefix.
- Fuzz harness in `oxide-io::fuzz` for `config.json`, safetensors headers, slab manifests, and model fingerprints, with deterministic seeds and structured accepted/rejected accounting.
- Soak harness in `oxide-engine::soak` cycling generations, leases, spill insert/read/evict, ledger reconciliation, and RSS sampling. `cargo xtask soak` drives it.
- `xtask` commands `fuzz`, `soak`, `tui-bench`, `package`, and `bench check`; `package` builds an `.app`, ad-hoc signs it with the hardened runtime, creates a DMG, and generates a Homebrew cask.
- Golden reference and floor enforcement: `golden_reference.rs` requires bitwise-equal graph/reference logits and rejects a deliberate 1% perturbation; `kv_floors.rs` enforces the per-codec ceilings in `tests/floors/kv-codecs.json`.

### Changed

- `cargo xtask ci` now runs formatting, clippy with `-D warnings`, the full workspace test suite, the kernel digest check, floor schema validation, bench-matrix freshness, a 20k-iteration fuzz pass, and the release TUI gate.
- `EngineError` gained `Cancelled`; exhaustive matches need one new arm.
- Model configuration and fingerprint parsing gained slice-based entry points (`ModelConfig::from_slice`, `ModelFingerprint::from_config_slice`) so the parsers can be fuzzed without files.
- The 0.6.0 interfaces are now exercised against the hardening path: cancellation, cache recovery, jetsam, and ledger reconciliation.

### Security

- Cache keys may not escape the cache directory; unsafe names are discarded and reported.
- Payload checksums are verified on read, and truncated or corrupted payloads are removed instead of being served.
- Interrupted writes cannot leave a half-updated index; stale temporary files are cleaned on the next open.

### Verification

- `cargo xtask ci`: exit 0, **306 tests passed**, kernel digest `3b11480adbcf54a3` (14 shaders), both floor files validated, bench matrix matches the digest, 20k fuzz iterations clean, release TUI gate passing.
- Fuzz gate: `cargo xtask fuzz --iterations 1000000 --seed 20261209` produced **2,000,000 parser cases** (40,076 accepted / 1,959,924 rejected) and **1,000,002 fingerprint cases** (70,738 accepted / 929,264 rejected) with zero panics. The release profile uses `panic = "abort"`, so a panic would abort the process and fail the command.
- Short soak proof: a 72 s run completed 2,564 cycles and 160 generations with 2,308 evictions, and a 600 s run completed 17,784 cycles and 1,111 generations with 17,528 evictions. Both report zero leaked leases, zero stale leases, zero ledger drift, zero recovery discards, and a flat RSS profile (about 6.0 to 6.9 MiB).
- The 24 h soak is the release gate. The run is `target/release/soak --hours 24 --interval-ms 1000`, started 2026-12-09 18:06 EET; its final JSON is recorded in `PLAN.md` under Update 0.7.0 before the 0.7.0 commit.

## 0.6.0 — 2026-12-09

Interfaces release: the engine gets a terminal frontend, a Tauri desktop frontend, and a reproducible packaging path.

### Added

- `oxide-tui`, a ratatui/crossterm terminal interface with:
  - a stream pane with collapsible reasoning;
  - tok/s and inter-token-latency sparklines;
  - acceptance per speculative depth;
  - MoE hot/cold expert hit rate and SSD bytes per token;
  - stall time, GPU busy percentage, thermal state, and KV tier placement;
  - a memory widget driven by `oxide_engine::metrics::MemorySnapshot`;
  - a 4K–128K context slider, model picker, and prompt editor.
- Viewport-bounded rendering: transcript rows are wrapped once on append, and a frame reads only the tail rows its rectangle can show, so frame cost does not grow with conversation length.
- `oxide-gui`, a Tauri 2 desktop frontend with typed serde IPC (`Command` / `Event` / `Snapshot`), a chat pane, model manager, memory and expert dashboards, acceptance table, KV tiers, spec-tree visualizer, 32K/128K context slider, and a first-run warning for downloads at or above 20 GB.
- The GUI builds without Tauri by default (`default = []`); the window and native commands live behind the `tauri-shell` feature, so protocol tests run headless.
- `cargo xtask package`: release binary, `.app` bundle with `Info.plist`, icon conversion, ad-hoc codesign with the hardened runtime, DMG creation, SHA-256 calculation, and Homebrew cask generation.

### Changed

- The TUI and GUI both consume the same metrics and planning types as the CLI, so the three frontends cannot disagree about memory, acceptance, or context limits.
- Context requests snap to the supported stops: a machine offering 32K and 128K rounds a request up to the first stop that can hold it, rather than silently shrinking it.

### Deferred

- Developer ID signing, notarization/stapling, and a published Homebrew cask are deferred because no Apple Developer ID is available. The packaging pipeline and ad-hoc DMG remain implemented; the `--notarize --keychain-profile <profile> --team-id <team-id>` path is ready when credentials exist. Tracked in `PLAN.md` §9.

### Verification

- TUI gate: `oxide-tui --headless --tokens 20000 --frames 240 --width 160 --height 48` in release produced **0.2235 ms/frame**, **4,473.9 fps**, and **0.67% of one core** while streaming at 30 tok/s.
- Fresh install to first token: **0.20 s** from a fresh DMG install (attach, copy `Oxide.app`, fresh `HOME`) to the first token on `tests/fixtures/reference-tiny`.
- GUI IPC: six serde round-trip tests cover commands/events, the two context stops, the large-download warning, the spec tree, prompt/cancel/reasoning rules, and snapshot projection. `cargo build -p oxide-gui --features tauri-shell` succeeds.
- Ad-hoc DMG: `target/package/Oxide-0.7.0.dmg`, SHA-256 `1be45f5c87fbed2d36bf894f0d3fc18497d316e9241d512e7a56faa89e5ea6e6`, valid hardened-runtime signature; cask at `target/package/oxide.rb`.

## 0.5.0 — 2026-12-09

Speculative decoding framework, gated on exactness rather than speedup.

### Added

- `Proposer` pipeline with four draft sources:
  - NGram suffix-tree proposals with minimum match, backoff, and bounded capacity;
  - a draft-model proposer that keeps its own checkpoint and prefills only the unseen tail;
  - MTP heads at depths 1–3, quantized separately from the target model;
  - DFlash/DFlash2/DSpark block proposers with per-position and transition scores.
- KFlash-style best-first draft tree with deterministic tie-breaking, ancestor masks, packed tree attention, and a budget controller driven by a measured per-row cost table.
- Device-side speculative accept (`metal/spec/spec_accept.metal`) with greedy and sampled variants and no host synchronization inside a cycle.
- Greedy tail mode, taking the bonus token from logits the verification pass already produced.
- `--spec <depth>` CLI control; `--spec 0` selects the plain decode path.
- Exact verifier as the default and the only mode that claims distributional equality; Typical and TokenV3 acceptance policies are opt-in and validate their parameters.

### Verification

- Exact-mode total-variation distance: **3.89e-4** against the analytic target over **1e6** speculative steps.
- `--spec 0` is byte-identical to plain decoding on `tests/fixtures/reference-tiny`, and the engine test proves depths 1–6 change no token.
- A synthetic MoE tree accepts only verified paths: 0 of 17 paths from the wrong expert, 1 of 17 from the routed expert, with 16 rejected siblings.
- `spec_accept` records exactly one wait per cycle at depths 1–8 and zero waits between an encode and its commit over 500 cycles per depth.
- Kernel digest moved to `3b11480adbcf54a3` (14 shaders); `cargo xtask ci` was green at 261 tests when this release landed.
- Speedup is reported, not gated, on the random tiny fixture: the n-gram arm accepts nothing there because there is no repetition to find, and the repeated-phrase arm reports its own proposal rather than a fabricated rate.

Earlier releases (0.1.0–0.4.0) predate this changelog; their scopes and gates are recorded in `PLAN.md` §4.
