# Phase 0 reference notes

Four targeted reads to close gaps left open by the initial survey. Repos were
cloned to `/tmp/ref-repos` (not part of this workspace).

## 1. kapitsa `tools/logit_floors/*.json` → floor schema

Real file: `qwen3.8-27b-4bit-mtp.m5.json`. Structure:

- `measured`: build, machine (`M5 Max 40c / 128 GB`), macOS, date, `records: 192`,
  corpus path, command.
- `sources`: one entry per change being bounded — `repeat` (same build twice,
  bitwise), `batch` (single-stream verify vs 4 concurrent), `chunk` (512-row vs
  2048-row prefill), `ane` (ANE split vs GPU), `step` (`--spec 0` vs 8-row verify),
  `chain` (KFlash tree vs chain).
  Each source carries `prefill` / `step` / `verify` / `batch` records with
  `bitwise`, `top1`, `flips`, `kl_mean`, `kl_median`, `kl_p99`, `kl_max`,
  `margin_change_max`, `tie_margin`, `nll_change_mean`, `max_abs_diff`.
- `floor`: the max across sources, with `set_by` naming which source set each bound.
- `gate`: `min_top1: 0.989583`, `max_mean_kl: 0.000118`, `max_p99_kl: 0.00193`,
  `near_tie: 0.0726`, `max_far_flips: 0`.

**Decision:** our `tests/floors/schema.json` keeps the simple `prefill`/`step`
blocks (we have no verify/batch/ANE arms yet) but adopts `gate.min_top1`,
`gate.max_mean_kl`, `gate.max_p99_kl`, `gate.near_tie`, `gate.max_far_flips`, and
records `set_by`. Floors are derived from the worst arm, never hand-picked.

## 2. splash `runtime/model/ExpertStore.hpp` → slot/lease protocol

- `ExpertStoreOptions { memoryBytes, floorBytes, floorShare, readers, bufferBytes,
  elasticChunkBytes }`. `floorBytes`/`floorShare` give **elastic chunks**: the store
  starts at a floor and `growTowardCap()` takes more when headroom appears.
- Everything the store allocates is bounded by `memoryBytes`: staging + slot tables
  (`fixedBytes`) plus chunk slots. A streamed size must hold at least one block's
  experts and every expert of a single-block size, in at most
  `MOE_EXPERT_MAX_CHUNKS` chunks each ≤ `bufferBytes` (defaults to the device's
  `maxBufferLength`).
- Reads run on the engine's single `SsdReaders` pool, shared with streamed KV and
  other weights — not a per-store thread pool.
- Interface: `bind(block, weights)` maps a block's experts into slot tables;
  `addLoad(graph, parts, block, beside)` appends loads to the **command graph**
  with an optional callback to run beside them; `release()` returns slots.

**Decision:** adopt `floorBytes`/elastic growth, one shared reader pool, and
`addLoad`-style graph-integrated staging. Our `ExpertStore` takes a `SlotTable`
handle per block and a `&mut CommandGraph`.

## 3. Strata `suffix_drafter.cpp` → n-gram proposer

Suffix-automaton drafter over a rolling window of the prompt plus generated
tokens; drafts the longest match that survives a minimum-length rule, with a
window policy deciding how much history participates. Split into
`draft_source` → `draft_policy` (accept/reject a candidate chain) → `controller`
(budget), all testable without a GPU.

**Decision:** `oxide-engine::spec` mirrors that split
(`source`/`policy`/`controller`), and the suffix tree is bounded by a byte budget
so the drafter never becomes a memory leak on 128K contexts.

## 4. mtplx `generation.py` + `mtp_patch.py` → MTP layout

MTP is wired through generation, not the per-family backend stubs: the patch
installs a draft head that consumes the target's final hidden state, produces
`depth` proposals, and the loop verifies them in one batched forward with exact
residual correction. Per-profile `draft_lm_head { bits, group_size, mode }` lets
the draft head be quantized differently from the body.

**Decision:** MTP lives in `oxide-engine::spec::mtp` as a `Proposer`
implementation reading `mtp.*` tensors from the same shard set; the head's
quantization is a separate `Quantization` in the model manifest.
