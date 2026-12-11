# Changelog

All notable changes to Oxide are recorded here. The format is intentionally plain: each entry says what changed and, where a gate exists, the measurement that passed it.

## 0.8.3 - 2026-12-10

Pre-1.0 base patch. This closes the gaps the 1.0.0 audit found without changing the slab format or the registered code path.

### Added

- Fingerprint switches for the Qwen4 graph: `hc_count`/`hc_lowrank`, partial rotary, MRoPE section, output gate, MTP layers, indexer geometry, GDN head geometry and the PLE schedule. Extended fields serialize only when present, so existing Qwen3 keys stay stable.
- `ModelConfig` reads `vision_config`, `language_model_only` and `image_token_id`, and unions top-level and `text_config` stop ids. Qwen4 now reports both `248044` and `248046`.
- `is_vision_tensor`, a vision class in the estimator, and vision counters in `TensorCensus` and `PackPlan`. Vision and audio weights are excluded from the text-only engine instead of packing as dense resident weights.
- `SlabReader`: `pread`-backed random access with bounds checks. `SlabIndex::open`, `verify_with`, `read_tensor` and `read_expert` read from the file; `SlabIndex::load` no longer reads the payload twice.
- `ReferenceModel` keeps immutable weights in `Arc<Weights>` and mints fresh caches with `share()`. `oxide serve` loads weights once at startup and shares them with every request, including drafts.
- `oxide serve` accepts a directory containing `model.slab`; `oxide model pack` now bundles `config.json` and the tokenizer files next to the slab so the output directory is self-contained.
- `MemoryLimits { max_process, max_metal }`, `EstimateInput.limits`, `LoadEstimate::refusal`, and `--max-memory`/`--max-metal` on `model plan` and `serve`. A cap that cannot hold the resident state refuses before load with exact byte counts.
- Stop tokens come from the checkpoint config, with the tokenizer's `<|im_end|>` as the fallback.
- `ChatTemplate::detect` reads `chat_template.jinja` first and the `chat_template` string in `tokenizer_config.json` second, and classifies ChatML or Llama 3 by the markers the template emits. `oxide serve` selects this template for a real checkpoint and refuses when neither file provides one; the synthetic reference model keeps the plain template.
- `Event::Done` carries the visible token ids, so `oxide model generate` can keep its raw id dump while running on the shared slot engine.
- `ModelEntry` discovery reads one namespace level, so `model list` finds `~/.oxide/models/qvonyx/<model>/` and reports the name as `qvonyx/model`.
- `docs/qwen4-downloads.md` lists the Hugging Face artifacts 1.0.0 needs and their sizes; the multimodal 4-bit export is the single source and the 6-bit multimodal export is the optional 1.0.1 arm.

### Changed

- `EngineConfig` gained `slab`, `stop_tokens` and `shared`; `eos` is replaced by the `stop_tokens` list.
- `oxide run` and `oxide model generate` now submit to the shared slot engine instead of running their own loops; `model conform` stays on `ReferenceModel` because it inspects every logit row.
- A packed directory also bundles `chat_template.jinja` when the checkpoint ships one.
- The model store mirrors the publisher layout `organization/model`: `model pack` defaults to `~/.oxide/models/qvonyx/<name>-oxide/`, and the publisher is qvonyx.
- `cargo xtask bench check` validates every matrix file in `tests/bench`, not only `0.3.0.json`.
- Workspace version is `0.8.3`. PLAN gains 0.8.1 and 0.8.3 sections, `[DONE]` markers and the patch chain; AGENTS and PLAN no longer claim miri, proptest or insta.

### Measurements

- Qwen4-35B-A3B config now keys graph `b0cd2df66c5701a0` with hc 4, lowrank 256, partial rotary 0.25, sigmoid output gate, MTP 1, indexer `2048/4/4/1/128`, GDN `16/32/128/128/4`, MRoPE `[11,11,10]` and PLE ngram 3.
- Qwen3-0.6B keeps model key `9c8f00d19c95b003` and graph `b789080796db87fe`, so 0.8.0 artifacts still resolve.
- `oxide model plan tests/fixtures/qwen4-35b-a3b --max-memory 24G --max-metal 20G`: 19.9 GiB used, 4.1 GiB headroom, vision exclusion reported. `--max-memory 1G` on Qwen3 refuses: `resident state 3.8 GiB exceeds max_process 1.0 GiB`.
- Packing Qwen3-0.6B to `/tmp/oxide-slab-test` wrote 316,879,833 bytes, verified 704 tensors and bundled 3 metadata files.
- The real multimodal Qwen4 snapshot reports 2,604 tensors with 333 vision tensors / 851.8 MiB excluded, keys graph `b0cd2df66c5701a0`, and plans at 19.0 GiB used of a 24.0 GiB cap with 5.0 GiB headroom.
- Packing that snapshot to `~/.oxide/models/qvonyx/Qwen4-35B-A3B-oxide` wrote 31,261,949,251 bytes, verified 2,271 tensors and 31,261,491,568 payload bytes, and bundled 5 metadata files including `chat_template.jinja`.
- Serving that slab: consecutive requests reported TTFT 3977.5 ms and 3918.0 ms with no reload between them, and both appended to `session-slab-test.jsonl`.
- `oxide model generate --slab` reports stop id `151645` read from the config, emits ids `12095 13 576` for a three-token run, and reports engine PP/TG/TTFT stats.
- `oxide serve /tmp/oxide-slab-test` prints `template chatml (tokenizer_config.json)`; the Qwen4 fixture selects ChatML from `chat_template.jinja`.

### Verification

- `cargo test -p oxide-io`: 74 unit tests plus shard-map and slab-tier suites, including the new config, fingerprint, estimate, reader and store-layout tests.
- `cargo test -p oxide-serve`: 5 wire tests and 6 gate tests pass.
- `cargo clippy --workspace --all-targets -- -D warnings` is clean.
- `cargo xtask ci` is green: 365 workspace tests across 38 suites, kernel digest unchanged at `3b11480adbcf54a3`, both floor files valid, bench matrix `0.3.0.json` (6 candidates), fuzz 40,000 parser and 20,002 fingerprint cases clean, TUI at 4496.8 fps with 0.68% overhead.

## 0.8.2 - 2026-12-10

Stats and run-log patch. Generation output now reports prefill and decode timing next to the content, and every completed turn is appended to a per-session JSONL log.

### Added

- `oxide-engine::stats` with `GenerationStats`, `PhaseTimings`, `RunRecord`, `RunLog`, request and session id helpers, and `hash_tokens`. Rates are zero-safe, and TG TPS counts visible output tokens only, never EOS.
- `GraphSession::stream_with_timing` and `SpecDecoder::timings`, so prefill, decode, time to first token and total time come from the loop that does the work.
- `oxide run`, `oxide run --spec` and `oxide model generate` print `PP TPS`, `TG TPS`, prefill, decode, TTFT, total, finish reason and the log file after the generated text.
- Per-session logs under `~/.oxide/logs/session-<session>.jsonl`. `oxide run` and `model generate` use `cli-<pid>-<counter>` unless `--session` is given; `oxide serve` reads `x-oxide-session` and mints a fallback id when the header is absent.
- `--log-dir` and `--no-log` on `run`, `model generate` and `serve`.
- OpenAI, Anthropic and Ollama responses carry an `oxide` object with `request_id`, `session_id`, `pp_tps`, `tg_tps`, `prefill_ms`, `decode_ms`, `ttft_ms`, `total_ms`, `finish_reason` and `log_file`. OpenAI SSE carries it on the terminal chunk with `usage`; Ollama also gets native nanosecond duration fields.
- `/metrics` counters for prompt tokens, completion tokens, prefill seconds and decode seconds.

### Changed

- `Event::Done` carries optional stats; `EngineConfig` gained `model_name` and `run_log`; `Generate` gained request id, session id, transport and a streamed flag.
- Completion token counts now exclude the EOS token, so streamed and non-streamed usage agree.

### Verification

- `cargo test -p oxide-engine`: 136 unit tests plus integration suites, including `rates_are_zero_safe`, `tg_tps_counts_visible_tokens_only`, `the_input_hash_is_deterministic_and_token_sensitive`, `a_record_has_no_prompt_text` and `a_session_name_is_safe_for_a_file_name`.
- `cargo test -p oxide-serve`: `eos_ends_the_turn_without_counting_as_output`, `stats_ride_next_to_usage_and_never_inside_content`, and the existing routing and isolation gates pass.
- `cargo test -p oxide-cli`: 6 tests, including `a_cli_run_appends_one_log_line` and `no_log_skips_the_run_log`.
- Live SSE on the Qwen3-0.6B fixture with `x-oxide-session: chat-test` ended with `finish_reason: "length"` in the terminal chunk, `oxide.request_id` `14777-000001`, `oxide.session_id` `chat-test`, usage 17 prompt and 8 completion tokens, and wrote `session-chat-test.jsonl`.
- Non-stream OpenAI, Anthropic and Ollama each returned `oxide` and their native usage; Ollama reported `prompt_eval_duration`, `eval_duration` and `total_duration`.
- `oxide model generate` from the packed slab wrote one line to `session-cli-13444-000001.jsonl` with prompt 17 and output 8, and printed the matching stats block.
- No throughput claim is made from the fixture. The Qwen3-0.6B run uses the CPU reference path over dequantized weights, so its rates describe that path only.

## 0.8.1 - 2026-12-10

CLI patch release. Slab v1, the quant ladder and every model path are unchanged.

### Fixed

- `oxide model pack` now defaults to `~/.oxide/models/<name>-oxide/model.slab` instead of writing `model.slab` beside the source checkpoint, which could write into the read-only Hugging Face cache.
- `--out` now behaves as documented: a directory receives `model.slab`, while a path ending in `.slab` is used as the file itself. Missing parent directories are created.
- The resolved output path is printed on dry runs as well as real writes.

### Changed

- The package still builds with `cargo build -p oxide-cli`, but the installed binary is now `oxide`, matching every command in the docs and the app bundle. `cargo run -p oxide-cli -- ...` continues to work.

### Verification

- `cargo test -p oxide-cli`: 4 tests cover the pack target rules.
- `cargo fmt --all --check` and `cargo clippy -p oxide-cli --all-targets -- -D warnings` are clean.
- `cargo xtask ci` passes with the kernel digest unchanged at `3b11480adbcf54a3` and both floor files valid.
- `oxide model pack ~/.omlx/models/Qwen/Qwen3-0.6B-MLX-4bit` wrote `~/.oxide/models/Qwen3-0.6B-MLX-4bit-oxide/model.slab` (316,879,833 bytes), and read-back verified 704 tensors and 316,747,776 payload bytes.
- A slab-loaded generation from that default path runs and ends normally.

## 0.8.0 - 2026-12-10

Format freeze and quant ladder. This is the last generic update and the only `0.x` release
allowed to change the packed slab. The container is proved on a real published checkpoint, not
only on a two-layer fixture.

### Added

- Slab v1 is frozen: `OXSLAB01` magic, `format_version` 1, per-tensor `(dtype, bits, group_size, packing, byte_offset, byte_length, checksum)`, per-slot bits, residency class and a reserved capability map. Unknown versions, sections and packings refuse with a field-level report.
- Expert record layout: one contiguous 16 KiB-aligned record per expert with one checksum over the whole record. Validation refuses a record that starts off a page, holds a tensor outside its bounds, or overlaps another record.
- 6-bit packing with per-tensor tail rules, `Affine::new` group constraints (a multiple of five values per word) and fuzz coverage; 2, 4 and 8-bit stay word-compatible with MLX.
- `oxide model generate --slab <path> --config <dir>`: loads through `ReferenceModel::from_slab`, which parses and verifies the slab before dequantizing, and generates greedily to EOS or a token cap.
- `oxide serve` can load a real checkpoint, tokenize with its `tokenizer.json`, apply the Qwen chat template and stop on `<|im_end|>`. SSE `/v1/chat/completions` streams decoded deltas instead of token ids.
- `oxide_io::Tokenizer` now supports NFC/NFD/NFKC/NFKD normalizers, and a test asserts that a tokenizer with a special BOS token never prepends it.
- `cargo xtask stream` measures a synthetic 256-expert set at 2-bit and 4-bit cold with page-aligned records, skewed top-8 routing and a fixed cache budget.
- `cargo xtask ladder --checkpoint <dir>` runs the same five tiers on a real quantized matrix; the committed file carries fixture and real arms.

### Changed

- `EngineConfig` gained `checkpoint` and `eos`; `decode` is now `Fn(&[u32]) -> String`, and the engine emits the suffix delta, so a byte-level tokenizer can finish a multi-byte character across tokens.
- `ServeConfig` gained `ChatTemplate::{Plain, Qwen}`; the reference model keeps the plain role-prefixed prompt.
- `ReferenceConfig` gained `qk_norm`; `ReferenceModel` loads from safetensors shards or a packed slab through one `Source`, with tied embeddings reusing the embedding matrix as the head.
- `Packing::for_bits` is public so a checkpoint config can describe its fallback tier without duplicating the mapping.

### Measurements

- Pack: `Qwen/Qwen3-0.6B-MLX-4bit` packs to a 316,879,820-byte slab, 704 tensors, 316,747,776 payload bytes at group 128, byte-identical to the source on 704 of 704 tensors.
- Conformance: 192 rows x 3 prompts against `mlx-lm` give top-1 190/192 (0.9896), mean KL 0.000984, p99 KL 0.007803, max KL 0.011292.
- Ladder on the real `down_proj` matrix (1024x3072): 2-bit mean KL 0.0252 and top-1 0.0, 4-bit 0.00060 and 1.0, 6-bit 0.00006, 8-bit 0.000002, mixed 2/4 0.0129. Cold stays 4-bit; the file records the two MoE models that must ship 4-bit cold.
- Streaming on the synthetic set: 2-bit reads 355,200 bytes per token at a 0.5483 hit rate with a 13.9 us p99 stall; 4-bit reads 867,520 bytes per token at 0.3381 with an 11.5 us p99 stall. The 4-bit arm is kept because quality, not I/O, wins the ladder.
- Generation from the packed slab: 17 greedy tokens from a 17-token Qwen chat prompt, ending on EOS 151645, text identical to `mlx-lm`.
- No throughput claim: the checkpoint is 313 MiB and is cache-resident, so the run reports tokens and wall time, never tok/s.

### Verification

- `cargo xtask ci`: exit 0, **340 tests passed**, kernel digest `3b11480adbcf54a3` (14 shaders), both floor files validated, bench matrix matches the digest.
- `tests/bench/0.8.0.json` indexes the format, conformance, ladder, streaming, generation, serve and edge-case evidence.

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
