# Splash parity

## Goal

- implement most important features from Splash into Oxide
- Oxide MUST use Rust + Metal
- Oxide MUST match Splash output correctness (i.e. if Splash finds 8 bugs in a code prompt, Oxide MUST find at least 8 bugs)
- Oxide MUST surpass Splash in prefill/PP, decode/TG, time-to-first-token/TTFT and RAM (within 2% margin difference)

## Resources

- splash source code is available at `/Users/Radu/Workspace/External/splash`
- `splash` cli command
- benchmark prompt: `prompts/review-find-issues-go.md`
- benchmark harness: `scripts/bench-compare.py`, reports go to `tests/bench/`

## Phase 0 - Benchmark harness and baseline [DONE]

- [x] Add `scripts/bench-compare.py`: cold = fresh server per measured request, hot = one warmup request then repeated identical prompts, same prompt/max_tokens/reasoning/temperature for both engines, writes `<out>.json` and `<out>.md`.
- [x] Record methodology and raw runs in `tests/bench/splash-parity.md` and `.json`.
- [ ] Run 3 cold and 3 hot runs per engine on a quiet machine for the official baseline.
- [ ] Investigate the current oxide prefill gap: measured baseline shows oxide PP 687 tok/s cold vs splash 1296 tok/s, while the older `.notes/benchmark-report.md` claimed 1508 vs 1359. Likely a regression in the uncommitted WIP tree or a context-size effect (auto-fit context is 367694 tokens; 32k context lifts oxide PP to ~873).

## Phase 1 - Prompt-boundary prefix caching for all prompt lengths [DONE]

Root cause: default `PostThinking::Prune` caches `state.prompt_checkpoint`, but `Turn::prefill_whole` only captured it for prompts >= 1024 tokens. The 525-token benchmark prompt never cached a prompt boundary, so every hot request re-prefilled. Checkpoint capture was also O(context) because `snapshot_checkpoint_words` copied full QSA key planes, and `reset`/restore zero-filled whole context-sized buffers.

Implemented:

- [x] `Checkpoint` has explicit `draft` and `logits` side fields (`crates/oxide-models/src/lib.rs`) instead of piggybacking layers 1/2, so reference-model layer layouts stay intact.
- [x] `snapshot_checkpoint_words` and `snapshot_buffers` scale QSA key copies to completed blocks at the current position (`crates/oxide-engine/src/qwen4_gpu.rs`); `restore_buffers` leaves position-gated stale tails alone.
- [x] `prefill_whole` captures a prompt-boundary checkpoint (target state, draft rings, stored logits) for every prompt length (`crates/oxide-serve/src/engine.rs`).
- [x] `finalize` caches the prompt-boundary checkpoint for Prune and Keep and the whole-turn checkpoint for Keep.
- [x] `Scheduler::finish` takes multiple checkpoints; `PrefixCache` in `crates/oxide-engine/src/slots.rs` keeps entries under a 256 MiB LRU byte budget and no longer drops freshly cached entries on unrelated releases.
- [x] `Qwen4Gpu::reset_for_reuse` clears recurrent and small state only; serve admission uses it instead of zeroing context-sized KV and indexer planes.
- [x] Tests: slots cache tests, serve gate `a_repeated_short_prompt_restores_from_the_prefix_cache`, real-model content checks for restored repeats and fresh prompts after prior requests.

Measured on the real model (`max_tokens=384`, reasoning xhigh, warm server, repeated prompt):

- oxide hot TTFT: 5.1 ms (restore 1.5-2.4 ms, prefix hit 525/525 tokens, tree spec path stays active)
- splash hot TTFT: 33.1 ms
- restored output hash matches the cold run; fresh prompts after other requests match a fresh server.

## Phase 2 - Trim first-token residual [DONE for hot path]

- Cold first-token overhead is now prefill-bound; the repeated 78 ms admission reset was removed by `reset_for_reuse`.
- Remaining hot residual is restore copy (1.5-2.4 ms) plus admission/sampling/scheduling.

## Phase 3 - Guard the wins [TODO]

- Add PP/TG/TTFT regression floors in `xtask` tied to the `tests/bench/` harness output.
- Keep hot TTFT below Splash (33 ms) and watch the speculative tree path after restore.

## Phase 4 - Recover PP and TG margin [TODO]

- Re-baseline with 3 runs per cell.
- Compare prefill paths: draft tap capture costs about 17 percentage points of PP (32k context, no LoRA: 873 vs 1055 tok/s without draft). Check whether `prefill_taps_window` / `read_taps_range` can avoid copying taps the draft does not need.
- Check decode: tree verify is ~21.7 ms per cycle at tpc ~3.02 (about 122-138 tok/s effective), below the old report's 414 tok/s; profile `verify` kernel cost or tree width if needed.
