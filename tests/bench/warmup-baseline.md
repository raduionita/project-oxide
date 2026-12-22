# Oxide serve warmup baseline

Recorded from the code paths in `crates/oxide-serve/src/engine.rs` and
`crates/oxide-engine/src/qwen4_gpu.rs` (2026-12-22). Heavy runs were skipped
because the concurrent ignored Qwen4 suite exceeds the 64 GB M3 Max.

## Startup

- One 4096-token prefill runs through `prefill_taps_window` (PLE pages prefetch
  on a background thread while it runs) to warm kernels and GPU clocks.
- The DFlash2 draft block and selector stage warm on one synthetic anchor, then
  a tree verify of the resulting proposal runs once.
- `warm_plans(&[32, 128])` builds and caches those small prefill plans.
- `warm_tree_rows(&[2, 3, 4, 5, 6, 7, 8])` builds and caches tree verify plans
  for those row counts.
- Device model construction precompiles the embedded shader library through
  `Device::precache_pipelines` with at most 4 parallel compiles.

## Admission

- Before `admitted_at` is timed, the prompt's chunk sizes
  (`prompt.chunks(4096)`, deduplicated) are warmed through `warm_plans`, so
  cold TTFT does not include a plan rebuild for the benchmark prompt.
- Restored prefixes reuse the exact prompt checkpoint (hot restore ~6 ms);
  `reset_for_reuse` clears only recurrent and small state.

## Observability

- `OXIDE_PREFILL_TIMING=1` prints `chunk rows=... warm=... rebuild=...`,
  `batch plan cache hit rows=...`, PLE miss scans, and per-chunk encode/wait/GPU.
- `profile_batch_steps` and `qwen4_tree_profile` give per-kernel GPU timing;
  `tests/bench/profile-baseline.json` holds a 525-token prefill profile.
