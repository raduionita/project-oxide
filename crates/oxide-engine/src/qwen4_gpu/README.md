# Qwen4 GPU Runtime

## Purpose

`crates/oxide-engine/src/qwen4_gpu.rs` and its `batch.rs` child implement the pre-encoded Metal execution plan for Qwen4: decode, chunked prefill, batched rows, target verification, tree verification, expert slot streaming, KV spill and replan, snapshots, and instrumentation.

## Responsibilities

- Bind Qwen4 weights, the embedded shader library, pipelines, and persistent buffers once.
- Build fixed dispatch step lists for decode, prefill, batch, token verification, tree verification, and commit prefixes.
- Replay decode steps with one logical submission split across two command buffers per token, keeping host work to embedding and PLE row lookup.
- Batch a chunk over 128-row tiles and perform chunk-wide recurrent scans, routing, expert sort, and reductions.
- Stage expert regions into fixed GPU slots through `ExpertStore`, with host ARC cache, access predictor, and slab chunk reading.
- Defer verification state commits until the accepted row count is known, and commit kept or tree paths deterministically.
- Snapshot and restore GPU state and recurrent state, spill and restore KV, and replan context when limits change.
- Expose memory ledger, byte counts, dense read counts, event timing, step instrumentation, and QSA debug buffers.

## Architecture

The parent file is split between the runtime object `Qwen4Gpu`, step builders, and dispatch helpers. `batch.rs` holds `BatchTiles` and the batched plan used for prefill, multi-row decode, token verify, and tree verify. `expert.rs` (outside this directory) provides `ExpertStore`, `ExpertCache`, `ExpertPredictor`, and `ExpertArena`.

At load time, `Qwen4Gpu` encodes every dispatch as a `Step` in fixed order, referencing persistent `Buffer`s from a pool. Decode uses `steps` and splits commits around `SPLIT_STEPS = 40` across two command buffers. Prefill uses `prefill_steps` and a `PrefillRuntime` with `PREFILL_CHUNK = 128` and `PREFILL_BATCH = 4096`. Batch and verify use separate step lists and `BatchTiles`. Tree verification uses a cached one-path commit plan and per-row-count commit lists.

Constants and limits from source:

- `CTX_LIMIT` follows the maximum context boundary (`MAX_CONTEXT` shared with engine model limits).
- `SPLIT_STEPS = 40`.
- `PREFILL_CHUNK = 128`.
- `PREFILL_BATCH = 4096`.
- `HOST_CACHE_BYTES = 640 MiB`.
- Expert slot size is 16 KiB, matching slab pages.

`StreamMode` selects `Prompt` or `Decode` for streamed forward calls. `Qwen4Gpu` owns pending verification command buffers when state commit is deferred, so state is only advanced when the verifier calls `commit_kept` or `commit_tree`.

## Directory Structure

```text
crates/oxide-engine/src/qwen4_gpu.rs  Qwen4Gpu, step builders, dispatch, planning
crates/oxide-engine/src/qwen4_gpu/
  batch.rs                            BatchTiles and batched step surfaces
```

Related implementation outside this directory:

- `crates/oxide-engine/src/qwen4.rs`: weights, config, host fallback, state types.
- `crates/oxide-engine/src/expert.rs`: expert arena, cache, predictor, store.
- `crates/oxide-engine/src/qwen4_qsa.rs`: QSA CPU reference math.
- `metal/qwen4/`: Qwen4, batch, QSA, tree, argmax, LoRA shaders.

## Important Files

- `src/qwen4_gpu.rs`: `Qwen4Gpu`, `StreamMode`, `Step`, `Temps`, `LayerBuf`, `PrefillRuntime`, `DenseRuntime`, `BatchTiles`, `Pool`, `CommandTiming`, `ReplanStats`.
- `src/qwen4_gpu/batch.rs`: `BatchTiles` allocation and batched plan wiring.
- `src/qwen4.rs`: `Qwen4Config`, `Qwen4Weights`, `Qwen4Model` constructors with context and taps, snapshot/restore, `forward_verify`, `verify`, `commit_kept`, `commit_tree`.
- `src/expert.rs`: `ExpertStore`, `ExpertArena`, `ExpertCache`, `ExpertPredictor`.
- `metal/qwen4/qwen4.metal`, `qwen4_batch.metal`, `qsa.metal`, `tree.metal`, `argmax.metal`, `lora*.metal`.

## Core Concepts

### Pre-encoded fixed plan

Every Qwen4 GPU layer operation is encoded into a `Step` referring to persistent buffer IDs and pipeline functions. Runtime decode only binds the embedding and PLE rows, commits the pre-split command buffers, waits or defers, and reads outputs. The host does not rebuild encoders per projection. This is why plan construction depends on config, context limit, slot count, and weight layout; changes to those require rebuild or `replan_context`.

### Decode, prefill, and batching

Decode is one token at a time with two command buffers split at `SPLIT_STEPS = 40`. Prefill processes chunks through a separate plan. Batch mode processes 128-row tiles with row-major layout and chunk-wide scans for recurrence, routing, expert sorting, and reductions. Token verification writes one logits row per chunk row, while tree verification uses ancestor masks and packed tree attention.

### Expert streaming

Expert records are read from `SlabReader` in bounded chunks and copied into fixed 16 KiB GPU slots allocated by `ExpertArena`. `ExpertCache` is an ARC-style host cache with miss and prefetch statistics. `ExpertPredictor` tracks recently selected experts per layer to prefetch likely regions. The `ExpertStore` maps `(layer, expert)` to the first slot of its record and enforces maximum chunk lengths. When slots or context limits change, the runtime can spill state and replan.

### Verification and deferred commits

`forward_verify` and `verify` produce per-row logits for draft tokens. `forward_verify_taps` and `tree` extend this with activation taps and tree rows. The verification path can leave the command buffer pending; `commit_kept(rows)` or `commit_tree(path)` selects and commits only the accepted prefix by reusing pre-encoded state-commit steps. This avoids rolling back GPU KV by recomputation.

### State snapshots and KV spill

The runtime can snapshot persistent buffers and recurrent state, restore them, spill KV to the engine spill store, and restore on demand. KV is addressed by pages and byte offsets; codecs can change without changing the block table interface. Memory ledger data combines runtime byte counts with estimates.

## Execution Flow

### Load and plan

1. `Qwen4Gpu` builder receives weights, device, config, context limit, and optional expert slot count.
2. It allocates persistent pools and temporary buffers, resolves pipelines from the embedded metallib, and encodes decode and prefill steps.
3. If taps are requested, layers whose attention input must be copied are recorded in tap order for draft models.
4. Batch, verify, and tree plans are built lazily or up front and cached by row count and tree shape.

### Decode token

1. The host looks up the embedding row and PLE row contributions.
2. The first command buffer runs steps `0..SPLIT_STEPS`, the second runs the remainder including output projection/argmax or logits write.
3. If speculative verification is active, the pending command buffer and row logits are handed to the verifier.
4. On acceptance, `commit_kept` or `commit_tree` advances KV and recurrent state; otherwise state is restored or kept at the accepted prefix.

### Prefill and batch

1. Prompt tokens are chunked to `PREFILL_CHUNK`.
2. The prefill plan runs steps with row tiles up to 128 rows.
3. Batch scans and routing operate across the chunk; output logits are produced from the last row or per row as required.
4. Streamed expert slots are filled from `SlabReader` before use, with cache/predictor statistics updated.

### Verification and tree

1. Draft tokens or tree rows are packed into a batch or tree plan.
2. Target forward computes logits per row and optional taps for further drafting.
3. Verifier computes acceptance on device or host.
4. Commit step chosen for kept row count or accepted tree path updates state; deferred buffers are discarded or completed cleanly.

## Public Interfaces

`Qwen4Gpu` exposes methods used by `Qwen4Model`:

- Planning and loading: builder/constructor, `pipeline` setup, `replan_context`, expert slot setup, `upload_expert`.
- Forward: `forward`, `forward_tapped`, `attn_taps`, `forward_streamed`, `forward_streamed_mode`, `prefill_chunk`.
- Batch and verify: `forward_batch`, `forward_verify`, `forward_batch_taps`, `forward_verify_taps`, `verify`, `tree`, pre-encode helpers.
- Commit and state: `commit_kept`, `commit_tree`, deferred verify commit handling, `snapshot`, `restore`, `snapshot_recurrent`, `restore_recurrent`, `spill_kv`, `restore_kv`.
- Memory and diagnostics: `memory_ledger`, byte accounting, dense read counts, events/timings, instrumentation filters/skip/mask, step names, debug buffers/counts, QSA debug.
- Expert state: `expert_slots`, cache statistics, upload/evict helpers.
- `StreamMode`: `Prompt` and `Decode`.

Types from `qwen4_gpu.rs`: `StreamMode`, `Qwen4Gpu`, `CommandTiming`, `ReplanStats`.

## Internal Dependencies

- `oxide-metal` for device, buffers, command buffers, encoders, pipelines, events.
- `oxide-kernels` compiled library loaded through `oxide-metal`.
- `oxide-ops` for GEMV/GEMM/fused projections and packing.
- `oxide-io` for slab reader and expert records.
- `oxide-quant` for quantization constants and plans.
- `qwen4.rs`, `expert.rs`, `qwen4_qsa.rs`, and `batch.rs` within the engine crate.

## Consumers

- `Qwen4Model` facade selects this runtime for GPU forward, prefill, verify, tree, streaming, and state management.
- `spec` uses verification and commit interfaces with target taps.
- `dflash2` consumes target attention taps produced through Qwen4 GPU taps.
- CLI, serving, and examples instantiate `Qwen4Model` and may inspect instrumentation.
- Tests `gpu_rng.rs`, `qsa_floor.rs`, `qwen4_floor.rs`, `qwen4_correctness.rs`, and examples.

## Invariants and Constraints

- Step plans are fixed at load for a given config, context limit, slot count, and tile layout. Changing them requires rebuild/replan, and runtime must not mutate bindings implicitly.
- Persistent buffers referenced by `Step`s must stay alive for the lifetime of the plan. `pending_verify` command buffers similarly retain referenced resources until completion.
- Decode uses one queue per engine; command buffer splitting must preserve strict step order.
- Host work during decode is limited to embedding and PLE lookup plus verifier synchronization and output reads.
- The batch plan over 128-row tiles must keep recurrent scans, routing, expert sorting, and reductions consistent across tile boundaries.
- Expert chunks must not exceed the declared maximum and slots must match the 16 KiB slab page. Cache eviction cannot release slots that are still bound to in-flight work.
- State commit must apply exactly the accepted rows or tree path. Unaccepted rows must leave KV and recurrent state unchanged.
- KV storage is byte-addressed and codec-agnostic; block tables map logical pages to physical page offsets.
- QSA CPU/GPU parity is tested; RNG host/GPU parity is tested.
- Some half-precision and experimental paths are gated by compile-time constants in the implementation and may be disabled by default.

## Extension Points

- Add kernels and step encoders for new Qwen4 operations, keeping fixed-buffer lifetimes and ordering explicit.
- Add plan variants for larger tiles or different context limits via `replan_context` and cached plan keys.
- Extend batch verification with additional tree mask shapes while preserving the `MAX_NODES` cap in `spec`.
- Add instrumentation step names or timing hooks for diagnostics without affecting default execution.
- Add expert prefetch policies through `ExpertPredictor` and `ExpertStore` interfaces.

## Testing

- `tests/gpu_rng.rs`: SplitMix64 host/GPU parity and sampling stability; requires Metal.
- `tests/qsa_floor.rs`: QSA pooling, normalization, partial RoPE, selection ties/tails, gather, and split attention against CPU reference.
- `tests/qwen4_floor.rs` and `tests/qwen4_correctness.rs`: ignored by default and require a real large Qwen4 checkpoint plus supported GPU.
- `tests/spec_gates.rs`: drives model verification and commit paths, including sync audits and cancellation.
- Examples such as `qwen4_verify*`, `qwen4_tree_profile`, `qwen4_replay_cost`, `qwen4_stream`, `qwen4_replan`, `qwen4_upload`, `qwen4_qsa_debug`, and `qwen4_goal` are diagnostic tools for plan behavior and performance.

## Implementation Notes

`qwen4_gpu.rs` encodes steps into fixed dispatch lists and shares pipeline objects across plans. `encode_steps` declares each encoder's touched pool buffers once through `ComputeEncoder::use_resources` (read/write, deduplicated) instead of requesting whole-pool residency; `OXIDE_POOL_RESIDENCY=1` or `OXIDE_ENCODER_RESIDENCY=0` restores the whole-pool request fallback. Model construction precompiles the embedded shader library through `Device::precache_pipelines` with at most four parallel compiles. Prefill plans are parked in `batch_cache`, tree verify plans are cached by row count, and serve startup warms tree verify classes 2..=8 alongside prompt chunk rows. Prefill chunk rows quantize to fixed classes (1, 3, 9, 17, 25, 33, 49, 65, then 32-row steps to 2048); `qsa_pool_keys_masked` and `q4_ple_conv_rows_masked` advance only the live rows from a count buffer while padded rows keep safe positions and zero embeddings. `batch.rs` keeps `BatchTiles` pools separate so repeated verify calls reuse allocations. The batch path avoids per-row host intervention by doing scans and reductions chunk-wide. `Forward` tap capture copies only selected attention layers, matching what DFlash2 or MTP requests. KV cache planes store half precision (`KV_ELEMENT_BYTES = 2`) and pooled QSA indexer keys also store half (`QSA_KEY_ELEMENT_BYTES = 2`); QKV/commit writers convert into half and attention kernels read it back to float (MPP attention consumes the half planes directly). Cached checkpoints keep GDN recurrent state exact by default so restored requests repeat cold output; setting `OXIDE_COMPRESS_STATE=1` compresses it to int8 with one bf16 scale per 32 values (parallel CPU encode/decode, NaN-preserving), cutting the 35B GDN state from about 60 MiB to 16 MiB. QSA tree verification skips indexer scoring when all history blocks fit the selection budget and uses 32 fixed attention chunks for the 512-block top budget. Prefill flash attention splits history across threadgroups through `q4_attn_flash_merge_rows` when the row/head grid is too small to fill the GPU. Tree MoE adds the shared expert as one extra indirect tile inside `moe_q4_gate_up_col_smem_tree` and `moe_q4_down_col4_smem_tree`, avoiding separate shared-expert dense and swiglu dispatches. `snapshot_checkpoint_words` and `snapshot_buffers` copy KV and indexer key planes only up to the current position, and `restore_buffers` leaves position-gated stale tails in place. `reset_for_reuse` clears only recurrent state and small fixed planes, while `reset` still zeroes every plane for diagnostics. Instrumentation filters can skip or time steps for debugging, but skipping steps changes model state and is diagnostic only.

Known gaps: heavy numerical floor acceptance requires local checkpoint fixtures and an A-series GPU not available here. Some constants for half-precision batch paths may be disabled in source. The exact behavior of every example depends on its own checkpoint assumptions; check source before running.

## Related Documentation

- [oxide-engine README](../../README.md)
- [spec subsystem](../spec/README.md)
- [engine examples](../../examples/README.md)
- [metal/README.md](../../../../metal/README.md)
- [oxide-ops README](../../../oxide-ops/README.md)
- [oxide-quant README](../../../oxide-quant/README.md)
