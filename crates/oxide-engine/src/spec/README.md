# Speculative Decoding Subsystem

## Purpose

`crates/oxide-engine/src/spec/` implements the speculative decode driver, proposer interfaces and built-in proposal sources, verifier logic, exact tree proposal, verification and sampled acceptance, and device-side acceptance with a synchronization audit.

## Responsibilities

- Drive draft, verify, accept, sample bonus, and commit cycles over a `LanguageModel`, including exact tree verification with `SpecDecoder::run_tree` and sampled tree verification with `SpecDecoder::run_tree_sampled`.
- Define proposal sources: `Proposer`, draft models, MTP proposals, suffix n-gram proposals, and block proposals.
- Verify drafts with exact rejection sampling or named relaxed variants and produce accepted tokens plus a bonus token.
- Build bounded tree proposals with ancestor masks and packed 64-bit attention masks.
- Run acceptance on device through the `spec_accept` Metal kernels when selected, and audit synchronization counts against depth.
- Guarantee depth-zero decoding is byte-identical to plain greedy and cancellation preserves the accepted prefix.

## Architecture

The subsystem is centered on `SpecDecoder` in `mod.rs`, which composes a `LanguageModel` target model with a `Proposer`. `LanguageModel` exposes reset, prefill, single-token forward, tap access, checkpoint, restore, and truncate. `BlockModel` adapts models that can score a block of rows and mark/rewind state for block verification. `TreeModel` adapts models that can score a whole candidate tree in one pass, read full logits for selected rows and commit one accepted path; the reference model and Qwen4 implement it. `TreeProposer` extends `Proposer` with synchronous or deferred tree proposals.

Proposers live in `propose.rs`. `Draft` carries tokens and `DraftSource`, while `MtpProposer`, `MtpLayout`, `NgramProposer`, `BlockProposer`, and block scoring helpers implement the `Proposer` trait. The driver collects draft statistics and timings in `SpecStats`.

Verification lives in `verify.rs` for token-level exact and relaxed rules. Tree proposals and attention masks live in `tree.rs`. Device acceptance and sync accounting live in `accept.rs`, which calls `metal/spec/spec_accept.metal` through `oxide-ops`/`oxide-metal`.

## Directory Structure

```text
crates/oxide-engine/src/spec/
  mod.rs       SpecDecoder, SpecConfig, SpecStats, Verifier, LanguageModel, BlockModel, TreeModel, TreeProposer
  propose.rs   Proposer, Draft, proposal sources, MTP/block/ngram helpers
  verify.rs    exact rejection sampling, residual, relaxed verifiers
  tree.rs      Tree, TreeNode, TreeBudget, RowCost, TreeProposal, TreeVerifyCosts, best-first proposals
  accept.rs    AcceptBackend, Device/Reference acceptance, SyncAudit
```

## Important Files

- `mod.rs`: driver loop and public traits; constants `MAX_DEPTH = 8` and `MAX_BLOCK_ROWS = 64`; `SpecConfig.depth` defaults to 4 with `exact_greedy_tail`.
- `propose.rs`: `Proposer`, `Draft`, `DraftSource`, `DraftModelProposer`, `MtpProposer`, `MtpHead`, `MtpLayout`, `NgramProposer`, `BlockProposer`, `BlockScores`, `BlockVariant`, `top_candidates`, `ProposalState`.
- `verify.rs`: `Verifier`, `speculative_step`, `plain_step`, `residual`, `softmax`, `draw_index`, and `tv_distance`.
- `tree.rs`: `Tree`, `TreeNode`, `TreeBudget`, `RowCost`, `TreeProposal`, `TreeVerifyCosts`, best-first search with `MAX_NODES = 64`, ancestor masks, packed tree attention, and measured cycle-cost row selection.
- `accept.rs`: `AcceptBackend`, `SyncAudit`, `SyncOp` (`Encode`, `Commit`, `Wait`), device acceptance and host reference acceptance.

## Core Concepts

- Exact acceptance: for proposal probability `q` and target `p`, accept with probability `min(1, p/q)`. On rejection sample from the residual distribution proportional to `max(0, p - q)`. This is the only verifier mode that claims an exact target distribution.
- `Verifier::Exact` is the default exact mode. `Verifier::Typical { delta }` and `Verifier::TokenV3 { delta }` are explicitly relaxed alternatives and must not be described as exact target sampling.
- `SpecConfig`: speculative depth default 4, `exact_greedy_tail` setting for greedy tail behavior, and limits up to `MAX_DEPTH = 8` and block rows `MAX_BLOCK_ROWS = 64`.
- Tree proposals: nodes carry parents, depths, ancestors and per-row draft probability estimates; attention uses ancestor masks and packed `u64` masks to verify branches in batched rows. `TreeBudget` uses measured per-row costs and caps at 64 nodes. `TreeVerifyCosts` blends measured cycle wall time per verified row count and chooses the best-first row prefix maximizing expected accepted tokens over predicted cost.
- Sampled tree acceptance: draft probability `q` is normalized over the sibling children of the current node, target probability `p` is the full row softmax, acceptance uses `min(1, p/q)`, and rejection draws from the full-vocabulary residual `max(0, p - q)`. Greedy tree acceptance only needs row argmax values.
- Block models and taps: `BlockModel` lets a target score multiple rows with `forward_block`, return taps, and mark/rewind state. DFlash2 and MTP rely on target taps or hidden state.
- Device acceptance: `AcceptBackend::Device` encodes the acceptance step through a Metal kernel and performs one host read per cycle. `SyncAudit` records encode/commit/wait operations to prove synchronization does not grow with speculative depth. `AcceptBackend::Reference` runs the same acceptance logic on the host for tests.

## Execution Flow

1. `SpecDecoder::new` validates `SpecConfig` and verifier choice.
2. `reset` or `prefill` advances target state for the prompt.
3. In each cycle, the proposer emits a `Draft`, block, or tree.
4. The target runs batched forward or tree verification and records logits and taps.
5. Acceptance either runs on device through `spec_accept` or on the reference host path, producing accepted token ids and a bonus token, or the verifier applies its relaxed rule. Tree acceptance walks the matching child path greedily or applies sibling-normalized exact acceptance and residual sampling.
6. `commit_kept` or `commit_tree_path` advances target KV/recurrent state only for accepted rows.
7. Sampler draws any bonus token, stats update, and cancellation is checked before the next cycle.

With `depth = 0`, the driver must follow exactly the same greedy token decisions and state transitions as plain decoding.

## Public Interfaces

- `SpecDecoder`: new, reset/prefill, decode cycle helpers, state/stat access.
- `SpecConfig`: depth, verifier settings, exact greedy tail flag.
- `SpecStats`: cycles, drafted, accepted, rejected, bonus, phase timings.
- `LanguageModel`: reset, prefill, forward, taps, checkpoint, restore, truncate.
- `BlockModel`: forward_block, taps, tokens_taps, mark, rewind.
- `TreeModel`: verify_tree, read_tree_logits, mark_tree, commit_tree_path.
- `Proposer` and `Draft` / `DraftSource`, plus `DraftModelProposer`, `MtpProposer`, `MtpHead`, `MtpLayout`, `NgramProposer`, `BlockProposer`, `BlockScores`, `BlockVariant`, `ProposalState`.
- `TreeProposer` and `TreeProposal`.
- `SpecDecoder::run`, `run_tree` and `run_tree_sampled`.
- `Verifier`, `speculative_step`, `plain_step`, `residual`, `softmax`, `draw_index`, `tv_distance`.
- `Tree`, `TreeNode`, `TreeBudget`, `RowCost`, `TreeProposal`, `TreeVerifyCosts`.
- `AcceptBackend`, `SyncAudit`, `SyncOp`.

## Internal Dependencies

- `oxide-ops` and `oxide-metal` for device acceptance and buffer synchronization.
- `oxide-engine::qwen4` and `qwen4_gpu` for target forward, verification, and commit.
- `oxide-engine::mtp`, `dflash2`, `rand`, `sampler` and `cancel` for proposal sources, sampling, RNG, and cooperative cancellation.
- `oxide-models` for the reference model's `BlockModel` implementation in tests.

## Consumers

- `oxide run --spec` drives `NgramProposer` or `Dflash2Proposer` through `SpecDecoder` for Qwen4; DFlash2 uses `run_tree`.
- `oxide-serve` exposes draft checkpoints and runs greedy Qwen4 DFlash2 requests through tree verification in the engine actor.
- Qwen4 example and diagnostic binaries exercise tree, draft, and verification paths.
- Integration tests in `tests/spec_gates.rs`.

## Invariants and Constraints

- Exact acceptance is the only exactness claim. Relaxed verifiers are named and opt-in.
- Depth zero must be byte-identical to plain greedy decoding.
- Tree nodes are capped at `MAX_NODES = 64`, depth at `MAX_DEPTH = 8`, and block rows at `MAX_BLOCK_ROWS = 64`.
- Tree verification must accept all tokens whose ancestors and own rows were verified; committing a tree advances only the single path that was accepted.
- Device acceptance must produce one host-visible read per cycle, and `SyncAudit` must show sync count independent of speculative depth.
- Draft models never bypass target verification; wrong drafts cost acceptance only.
- Cancellation mid-cycle must unwind to a consistent state with exactly the accepted prefix in KV.
- DFlash2 consumes target attention taps and target embedding/LM head, and requires `Qwen4Model::load_with_taps`. Its output is always verified.

## Extension Points

- Implement `Proposer` for another draft source; return tokens and `DraftSource` metadata. Implement `TreeProposer` to propose a candidate tree.
- Implement `LanguageModel` and optionally `BlockModel` or `TreeModel` to support a new target on reference CPU tests.
- Add a verifier variant in `verify.rs` only with an explicit name and tests documenting its distribution difference.
- Add tree scoring or cost models in `tree.rs` while retaining the node cap and ancestor-mask semantics.
- Extend `SpecStats` and acceptance instrumentation while keeping sync audits valid.

## Testing

`crates/oxide-engine/tests/spec_gates.rs` covers:

- Depth zero bitwise equality with plain greedy decoding.
- Exact verification agreement within `1e-3` against reference probabilities.
- Tree verification accepting verified tokens and commit semantics.
- Greedy tree verification matching plain greedy even when every draft is wrong.
- Sampled tree acceptance matching the target distribution over many seeds.
- Device acceptance sync audit requiring bounded host waits.
- N-gram proposer repeating observed text.
- Cancellation mid-cycle leaving an exact prefix.

Qwen4 draft examples and unit tests in `dflash2.rs`, `mtp.rs`, `propose.rs`, `verify.rs`, `tree.rs`, and `accept.rs` cover tree proposal shapes, sampling rules, and acceptance helpers. The reference tree model uses sequential checkpoint replay, while Qwen4 uses the batched GPU tree plan and full-row logit reads for sampled acceptance.

## Implementation Notes

`SpecDecoder` is generic over target model and proposer so CPU tests can use `ReferenceModel` while Qwen4 uses GPU verification plans. Device acceptance in `metal/spec/spec_accept.metal` must stay in lockstep with the reference path in `verify.rs`. The `typical` and `token_v3` verifier modes intentionally trade distribution guarantees for acceptance behavior; callers selecting them should know they are relaxed. Qwen4 MTP consumes a pre-final-mixer hyper stream and predicts one token per pass; DFlash2 is a separate 8-row block draft head with its own checkpoint layout and builds a branching candidate tree with sibling probability estimates.

## Related Documentation

- [oxide-engine README](../../README.md)
- [Qwen4 GPU subsystem](../qwen4_gpu/README.md)
- [metal/README.md](../../../../metal/README.md)
- [tests/README.md](../../../../tests/README.md)
