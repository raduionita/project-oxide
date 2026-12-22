# Splash parity

## Goal

- Make Qwen4-35B-A3B text serving through Oxide surpass Splash in prefill/PP tok/s, decode/TG tok/s, TTFT and memory.
- Use Rust and project-owned Metal with the same Qwen4 MLX and GGUF sources, DFlash2 draft, LoRA, prompt, context and sampling settings.
- Keep output correctness and code-review quality blocking gates. Oxide must find at least as many valid issues as Splash without a material false-positive regression.
- RAM and Metal allocations may exceed Splash by at most 10%.

## Resources

- Splash source: `/Users/Radu/Workspace/External/splash`
- Benchmark prompt: `prompts/review-find-issues-go.md`
- Harness: `scripts/bench-compare.py`
- Latest diagnostic run: `tests/bench/splash-parity.{json,md}` (older baseline) and `target/bench-compare/final-check.{json,md}` (current layout)

## Scope and rules

- Completion covers Qwen4-35B-A3B text serving over MLX and GGUF, with the same checkpoint, DFlash2 draft and LoRA on both engines.
- Inspect `git diff` before editing and preserve existing uncommitted work. Do not commit, stage or push.
- Keep bf16 KV and exact recurrent state as correctness references until compressed modes pass numerical, quality and drift gates.
- Never specialize runtime behavior for the 525-token benchmark prompt. General row-count planning, warmup and cache policies are allowed.
- Compare changes with identical settings and save raw results under `tests/bench/` or `target/bench-compare/`.
- Out of scope and pruned from this focused plan: KV int8 compression, continuous batching and per-lane decode, cost-line scheduler replacement, disk cache tiers, multi-proposer benchmarks (n-gram/MTP), 512K memory-pressure soak, and Apple10/11-only feature gating.

## Phase 0 - Benchmark harness and baseline [IN PROGRESS]

- [x] Add matched cold/hot harness in `scripts/bench-compare.py` with identical prompt, model, draft, LoRA, max tokens, reasoning and temperature.
- [x] Add process-tree RSS and Metal memory sampling at 100 ms with current and request-peak records.
- [x] Pin release binaries and matched 32K context for both engines.
- [x] Raise RAM/VRAM tolerance to 10% in `tests/bench/floors.json`.
- [x] Make `/ready` wait for engine warmup completion and make the harness use only `/ready`, avoiding premature idle samples.
- [x] Parallelize PLE row prefetch while keeping the bounded `pread` path. Rejected direct mmap reads because page faults caused unstable latency and RSS.
- [x] Add exact row-count prefill planning above 256 tokens to remove padding waste.
- [x] Add reusable clock warmup passes that do not grow plane or plan memory.
- [x] Add split prefill command: layers before PLE execute on GPU while PLE rows are staged on host; measured about 17 ms saved in the manual cold prefill.
- [x] Defer DFlash prefix-tap ring staging until after the first token is emitted, keeping the same speculative state for the next cycle.
- [ ] Capture raw response text, finish reason, HTTP failures, prompt/completion counts and content hash; reject invalid, mismatched or truncated quality runs.
- [ ] Add reviewed code-review rubric, unique valid-finding and false-positive scoring under `tests/bench/`.
- [ ] Run 3 cold and 3 hot samples per engine and require spread under 5%; current 1x1 diagnostic is not an official matrix.
- [ ] Record engine versions, checkpoint/draft/LoRA revisions, hardware, OS, `kernels.lock` digest, KV/state formats and flags in report metadata.
- [ ] Add shared-prefix/different-suffix and unique-prompt measurements around 525, 2K and 32K tokens.

## Phase 1 - Prompt-boundary prefix caching [DONE]

- [x] Cache prompt-boundary checkpoints for every prompt length, with explicit draft and logits fields.
- [x] Scale QSA key snapshot/restore to completed blocks and restore without zeroing position-gated tails.
- [x] Add `reset_for_reuse` to clear only recurrent and small state for cached prompts.
- [x] Add byte-budgeted LRU prefix cache and serve tests for repeated, restored and fresh prompts.

## Phase 2 - First-token latency [DONE for hot path]

- [x] Remove repeated admission reset cost.
- [x] Keep hot TTFT ahead of Splash. Current diagnostic: 4.8 ms vs 28.3 ms.

## Phase 3 - Regression gates [IN PROGRESS]

- [x] Add speed and memory parity rules in `tests/bench/floors.json` and enforce them with `--gate`.
- [x] Pass Metal memory and RSS gates with the current selective half-weight layout.
- [x] Pass cold TG, hot TG and hot TTFT gates with the current layout.
- [ ] Recover cold PP and cold TTFT gates. Latest robust run: 1132.9 tok/s and 465.2 ms vs Splash 1463.4 tok/s and 358.7 ms.
- [ ] Remove the hot PP zero exemption and add quality/finding gates once raw answer capture exists.

## Phase 4 - Prefill and decode performance [PARTIAL]

- [x] Re-establish 3-run comparison workflow and identify that prefill, not decode, is now the speed blocker.
- [x] Add half copies for the highest-value dense projections within the memory ceiling: GDN `in_qkv`, GDN `in_z`, and attention Q/K/V/O. This enables merged LoRA prefill.
- [x] Keep tiled 4-bit copies for tree verification and the target `lm_head` because DFlash2 requires `lm_head` tiled data and removing layer tiled copies breaks or severely slows tree verification.
- [x] Release DFlash2 packed source copies after tiled-8 repacking; serving uses tiled weights, saving about 280 MiB of Metal memory.
- [x] Merge attention LoRA into half prefill weights per projection (Q/K/V/O), allowing the attention output projection to be traded independently when memory requires it.
- [x] Profile prefill with `qwen4_pp ... steps`: half direct 32x32 GEMM and quantized 64-row GEMM dominate, followed by hyper-up and GDN scan kernels.
- [x] Reject slower or unreliable experiments: 64x128 half GEMM, wider quantized tiles, mapped PLE reads, PLE/embedding overlap, hyper-down half, shared-expert half, and naive tree/batch scratch sharing.
- [x] Remove unused `BatchTiles` MoE buffers (`act`, `upact`) and tighten MoE padded scratch bound.
- [x] Remove eager 4096-row batch plan allocation and retain a compact reusable warm plan.
- [x] Fix half-to-quantized fallback activation selection in `gemm_half_input` and `gemm_split`, plus half-output gating in `hyper_rows`.
- [ ] Close the cold prefill gap with a layout or kernel that does not exceed the 23.55 GiB memory ceiling.
- [ ] Verify full output quality between selective-half and all-half builds; hashes and reasoning text differ, so quality review is required.

## Phase 5 - Correctness and plan cache [IN PROGRESS]

- [x] Fix `builder::resume` pool restoration when a tree plan build fails.
- [x] Add best-fit scratch reuse for same-kind batch plans.
- [x] Bound `max_padded` from assignments and active experts instead of charging all experts the maximum padding.
- [x] Use actual row count as `cpad` for per-row and tree plans while preserving minimum fused partial capacity.
- [ ] Implement true pool reclamation or byte-budgeted LRU across all cached plans. Evicted plan buffers can still remain owned by `Qwen4Gpu::pool`.
- [ ] Do not share tree scratch with the active prefill plan unless zero-initialized tree buffers are reinitialized; naive sharing corrupted tree verification.
- [ ] Audit every position/history value captured by `batch::plan` and add cache tests across row classes, positions and dense/sparse QSA boundaries.
- [ ] Complete padded-row masking and state-identity tests around row-class and QSA block boundaries.
- [ ] Diagnose and fix ignored `qwen4_correctness` failures: `batched_prefill_floor_matches_token_path` at row 502 and `long_context_qsa_floor_and_rollback_matrix` bitmap assertion `(512, 513)`.
- [ ] Run `qwen4_correctness`, `qwen4_floor`, `qsa_floor`, `spec_gates` and `rss_ledger` serially and save results.

## Phase 6 - Format and memory completeness [IN PROGRESS]

- [x] Expose `/oxide/v1/usage` RAM and Metal counters.
- [x] Use the same 32K MLX checkpoint, DFlash2 draft and LoRA for comparisons.
- [x] Keep PLE tables out of process RSS with `pread`; document that mapped direct reads are unstable and rejected.
- [ ] Implement native GGUF GPU plan in `Qwen4Gpu::new_with_context_taps`: decode, padded prefill, DFlash2 taps, verify, snapshot/restore and expert/PLE streaming without requantizing source blocks.
- [ ] Run identical correctness and performance matrix for MLX and GGUF.
- [ ] Add stable physical-footprint measurement alongside RSS and Metal, and gate missing samples.

## Phase 7 - Final validation and documentation [BLOCKED]

- [ ] Supply real missing fixtures under `tests/floors/`, `tests/fixtures/qwen4-35b-a3b` and `tests/bench/conformance-prompts.json`; do not fabricate values.
- [ ] Update `README.md`, `ARCHITECTURE.md`, `crates/oxide-engine/src/qwen4_gpu/README.md` and the relevant kernel documentation for final layouts, cache behavior and measured settings.
- [ ] Run `cargo fmt`, `cargo clippy`, focused tests, `cargo xtask digest --check` and `cargo xtask ci`.
- [ ] Run final 3x3 cold/hot `--gate` matrix for MLX and GGUF with quality, memory and concurrency evidence.
- [ ] Record exact identities and raw reports under `tests/bench/`; do not claim parity while cold PP/TTFT or GGUF remain unresolved.

## Current measured status (1 cold, 1 hot, split-PLE + deferred-draft layout)

- Oxide cold: PP 1114.1 tok/s, TG 166.1 tok/s, TTFT 472.9 ms, Metal 23.23 GiB, RSS 2.16 GiB. Cold host timings remain noisy across runs; prior samples measured 1298.1 tok/s / 406.0 ms and 1332 tok/s / 395.7 ms.
- Oxide hot: TG 202.2 tok/s, TTFT 7.6 ms, Metal 23.23 GiB, RSS 4.04 GiB (transient RSS noise).
- Splash baseline: cold PP 1463.4, TG 151.6, TTFT 358.7 ms, Metal 21.41 GiB, RSS 2.82 GiB; hot TG 171.2, TTFT 28.3 ms.
- Passing now: Metal ceiling with 0.32 GiB headroom, cold TG, hot TG, hot TTFT.
- Failing now: cold PP and cold TTFT, plus unstable RSS samples. The target-only warm prefill is about 350 ms; quantized fallback projections and half GEMM dominate GPU time, while split PLE overlap and deferred draft staging cut host latency.
