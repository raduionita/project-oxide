# 0.5.0 - Speculative decoding framework (3 weeks)

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] `Proposer` trait + `Verifier` enum (Exact default; Typical/TokenV3 opt-in) - `oxide-engine::spec::propose::Proposer` / `spec::verify::Verifier`; `Exact` is the default and the only mode that makes a distribution claim, the other two validate their parameters and must be named explicitly (`verifiers_validate_their_parameters`)
- [x] NGram proposer (suffix tree, min-match, backoff) - `NgramProposer` indexes every window ending before a token, carries a window across `observe` calls, walks the most frequent continuation, and backs off order by order; bounded by `with_capacity` (`the_ngram_proposer_finds_a_repeated_suffix_and_backs_off`, `the_ngram_proposer_is_bounded`)
- [x] Draft-model proposer - `DraftModelProposer` keeps its own checkpoint and prefills only the unseen tail; a checkpoint holds KV state and not logits, so resync replays one token (`the_draft_model_proposer_returns_its_own_greedy_continuation`)
- [x] MTP framework: head layout, separately quantized draft LM head, depth 1–3 - `MtpLayout` (depth 1–3 validated), `MtpHead` quantised through `oxide_quant::affine` at its own bit width, `MtpProposer` with a `RollFn` the model bindings supply; measured 4-bit head with a 32-value group lands at 6.0 effective bits, below f32 (`mtp_heads_are_validated_and_quantised_separately`)
- [x] `BlockProposer` (DFlash/DFlash2/DSpark) with per-position top-N + transition scores - `BlockScores { positions, transitions }`, three scoring rules (sum of logs, geometric mean, additive bias) (`block_proposers_build_a_tree_and_rank_paths_by_variant`)
- [x] KFlash-style best-first tree, ancestor mask, tree attention - `spec::tree::Tree::build` expands the best partial path first with deterministic tie-breaking; `ancestor_mask` is the readable form and `tree_attention` packs it one `u64` per query row (`the_mask_admits_ancestors_and_nothing_else`, `paths_reach_every_leaf`)
- [x] Tree budget controller from a measured per-row cost table - `TreeBudget::from_measurement` walks `RowCost { depth, micros }` until the time budget is spent and never assumes an unmeasured level is free (`the_budget_follows_a_measured_cost_table`)
- [x] Device-side accept (`spec_accept`) with no host sync - `metal/spec/spec_accept.metal` (greedy and sampled variants, one threadgroup per cycle) plus the host mirror `spec::accept::SpecAccept`, whose `SyncAudit` records encode/commit/wait
- [x] Greedy tail mode - `SpecConfig::greedy_tail` takes the bonus token from the logits the verification pass already produced instead of one more forward
