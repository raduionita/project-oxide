//! Speculative decoding: propose, verify, accept.
//!
//! The framework is deliberately split along the three questions a speculative
//! decoder has to answer, because each has a different failure mode:
//!
//! - **Propose** ([`propose`]) guesses the next tokens. A bad guess costs time,
//!   never correctness, so this half is free to be heuristic: n-gram, a smaller
//!   draft model, MTP heads, or a block proposer over per-position distributions.
//! - **Verify** ([`verify`]) decides which guesses the target model agrees with.
//!   This is where the exactness claim lives, and [`Verifier::Exact`] is the only
//!   mode that makes one.
//! - **Accept** ([`accept`]) turns the verified rows into tokens. It is written as
//!   a device pass on purpose: the accept loop must not ping-pong to the host per
//!   token, or speculation would cost more than it saves.
//!
//! [`SpecDecoder`] is the driver that ties them together. With `depth == 0` it is
//! a plain greedy decoder, which is what makes `--spec 0` a byte-identical
//! comparison rather than a separate code path with its own bugs.

pub mod accept;
pub mod propose;
pub mod tree;
pub mod verify;

use std::time::Instant;

use crate::error::{EngineError, Result};
use oxide_models::{Checkpoint, ReferenceError, ReferenceModel};

pub use accept::{AcceptBackend, AcceptReport, SpecAccept, SyncAudit, SyncOp};
pub use propose::{
    BlockProposer, BlockScores, BlockVariant, Draft, DraftModelProposer, DraftSource,
    LanguageModel, MtpHead, MtpLayout, MtpProposer, NgramProposer, ProposalState, Proposer,
    top_candidates,
};
pub use tree::{RowCost, Tree, TreeBudget, TreeNode, TreeProposal, TreeVerifyCosts};
pub use verify::{
    Verifier, draw_index, plain_step, residual, softmax, speculative_step, tv_distance,
};

impl LanguageModel for ReferenceModel {
    fn reset(&mut self) {
        Self::reset(self);
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Self::prefill(self, tokens).map_err(|error| reference_error(&error))
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Self::forward(self, token).map_err(|error| reference_error(&error))
    }

    fn forward_with_hidden(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        Self::forward_with_hidden(self, token).map_err(|error| reference_error(&error))
    }

    fn checkpoint(&self) -> Checkpoint {
        Self::checkpoint(self)
    }

    fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        Self::restore(self, checkpoint).map_err(|error| reference_error(&error))
    }

    fn truncate(&mut self, position: usize) -> Result<()> {
        Self::truncate(self, position).map_err(|error| reference_error(&error))
    }

    fn position(&self) -> usize {
        Self::position(self)
    }
}

fn reference_error(error: &ReferenceError) -> EngineError {
    EngineError::Config(format!("reference model: {error}"))
}

/// A target model that can score a whole block of guesses in one pass.
///
/// Speculation only pays when verification reads the weights once for several
/// rows, so `forward_block` is the batched form of `forward` and the per-token
/// default exists to keep the path testable on models that cannot batch.
pub trait BlockModel: LanguageModel {
    /// Position marker that `rewind` returns to.
    type Mark;

    /// Logits for every row of `tokens`, where row `i` predicts the token after `tokens[i]`.
    fn forward_block(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut rows = Vec::with_capacity(tokens.len());
        for &token in tokens {
            rows.push(self.forward(token)?);
        }
        Ok(rows)
    }

    /// Logits and attention taps for every row of `tokens`, one tap set per row.
    ///
    /// # Errors
    /// As [`BlockModel::forward_block`].
    #[allow(clippy::type_complexity)]
    fn forward_block_taps(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let mut rows = Vec::with_capacity(tokens.len());
        let mut taps = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let (logits, set) = self.forward_taps(token)?;
            rows.push(logits);
            taps.push(set);
        }
        Ok((rows, taps))
    }

    /// Greedy tokens and attention taps for every row of `tokens`.
    ///
    /// # Errors
    /// As [`BlockModel::forward_block`].
    #[allow(clippy::type_complexity)]
    fn forward_block_tokens_taps(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let (rows, taps) = self.forward_block_taps(tokens)?;
        Ok((rows.iter().map(|row| argmax(row)).collect(), taps))
    }

    /// Copies whatever state a partial accept has to put back.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the state cannot be copied.
    fn mark(&self) -> Result<Self::Mark>;

    /// Drops everything forwarded after `mark`.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the state cannot be restored.
    fn rewind(&mut self, mark: Self::Mark) -> Result<()>;
}

impl BlockModel for ReferenceModel {
    type Mark = Checkpoint;

    fn mark(&self) -> Result<Self::Mark> {
        Ok(Self::checkpoint(self))
    }

    fn rewind(&mut self, mark: Self::Mark) -> Result<()> {
        Self::restore(self, &mark).map_err(|error| reference_error(&error))
    }
}

/// A target model that can score a whole candidate tree in one pass.
pub trait TreeModel: LanguageModel {
    /// Position marker that a path commit returns to.
    type Mark;

    /// Target argmax and attention taps per row of the candidate tree.
    #[allow(clippy::type_complexity)]
    fn verify_tree(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)>;

    /// Full target logits for selected rows from the last tree verify.
    ///
    /// The default reports unsupported; sampled tree decoding needs it.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the model cannot read tree logits.
    fn read_tree_logits(&self, _rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        Err(EngineError::Config(
            "tree logits are unavailable on this model".into(),
        ))
    }

    /// Copies the state a partial tree accept has to return to.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the state cannot be copied.
    fn mark_tree(&self) -> Result<Self::Mark>;

    /// Commits one accepted tree path into the model state.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the path is invalid or the commit fails.
    fn commit_tree_path(
        &mut self,
        mark: Self::Mark,
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()>;
}

impl TreeModel for ReferenceModel {
    type Mark = Checkpoint;

    fn verify_tree(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let rows = tokens.len();
        if rows == 0 || ancestors.len() != rows || depths.len() != rows {
            return Err(EngineError::Config(
                "tree verify needs matching tokens, ancestors and depths".into(),
            ));
        }
        let base = Self::checkpoint(self);
        let mut marks: Vec<Checkpoint> = Vec::with_capacity(rows);
        let mut row_tokens = Vec::with_capacity(rows);
        // Replays each row from its parent's checkpoint, one branch at a time.
        for row in 0..rows {
            let parents = ancestors[row] & !(1u32 << row);
            if parents == 0 {
                Self::restore(self, &base).map_err(|error| reference_error(&error))?;
            } else {
                let parent = 31 - parents.leading_zeros() as usize;
                let mark = marks.get(parent).ok_or_else(|| {
                    EngineError::Config("tree parent must precede its child".into())
                })?;
                Self::restore(self, mark).map_err(|error| reference_error(&error))?;
            }
            let logits =
                Self::forward(self, tokens[row]).map_err(|error| reference_error(&error))?;
            row_tokens.push(argmax(&logits));
            marks.push(Self::checkpoint(self));
        }
        Ok((row_tokens, vec![Vec::new(); rows]))
    }

    fn mark_tree(&self) -> Result<Self::Mark> {
        Ok(Self::checkpoint(self))
    }

    fn commit_tree_path(
        &mut self,
        mark: Self::Mark,
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()> {
        if path_rows.len() != kept_tokens.len() {
            return Err(EngineError::Config(
                "tree commit path and kept tokens must match".into(),
            ));
        }
        Self::restore(self, &mark).map_err(|error| reference_error(&error))?;
        for &token in kept_tokens {
            Self::forward(self, token).map_err(|error| reference_error(&error))?;
        }
        Ok(())
    }
}

/// A proposer that can hand over a candidate tree for one verify pass.
pub trait TreeProposer: Proposer {
    /// Builds a tree synchronously.
    ///
    /// # Errors
    /// Returns a typed error when drafting fails.
    fn propose_tree(&mut self, state: &ProposalState<'_>) -> Result<TreeProposal>;

    /// Starts drafting a tree without waiting for it.
    ///
    /// # Errors
    /// Returns a typed error when the queued work cannot be encoded.
    fn prepare_tree(&mut self, _state: &ProposalState<'_>) -> Result<()> {
        Ok(())
    }

    /// Finishes a queued tree draft.
    ///
    /// # Errors
    /// Returns a typed error when drafting or selection fails.
    fn finish_tree(&mut self, state: &ProposalState<'_>) -> Result<TreeProposal> {
        self.propose_tree(state)
    }

    /// Queues newly verified tap rows without blocking on the GPU.
    ///
    /// # Errors
    /// Returns a typed error when the taps cannot be queued.
    fn observe_taps_deferred(&mut self, taps: &[Vec<Vec<f32>>]) -> Result<()> {
        self.observe_taps(taps)
    }

    /// Serializes draft state that stands at the current history position.
    ///
    /// # Errors
    /// Returns a typed error when the state cannot be read back.
    fn snapshot_prefix(&mut self) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Restores draft state saved by [`Self::snapshot_prefix`].
    ///
    /// # Errors
    /// Returns a typed error when the snapshot shape does not match.
    fn restore_prefix(&mut self, _state: &[f32]) -> Result<()> {
        Ok(())
    }

    /// Rows of context the draft ring keeps live.
    fn context_window(&self) -> usize {
        0
    }

    /// Records the last rows of a prefix, ending at absolute position `end`.
    ///
    /// # Errors
    /// Returns a typed error when the taps cannot be queued.
    fn observe_prefix_taps(&mut self, end: usize, taps: &[Vec<Vec<f32>>]) -> Result<()> {
        let mut padded = vec![Vec::new(); end.saturating_sub(taps.len())];
        padded.extend_from_slice(taps);
        self.observe_taps_deferred(&padded)
    }
}

/// How a speculative cycle is configured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecConfig {
    /// Tokens drafted per cycle. Zero is plain decoding.
    pub depth: usize,
    /// Which acceptance rule applies.
    pub verifier: Verifier,
    /// Take the token the verifier already predicted as a bonus, instead of
    /// asking the model for one more step. Greedy decoding can do this for free.
    pub greedy_tail: bool,
}

impl SpecConfig {
    /// Plain decoding: no drafts, no speculation.
    #[must_use]
    pub fn off() -> Self {
        Self {
            depth: 0,
            ..Self::default()
        }
    }

    /// Checks the configuration.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for a depth above [`MAX_DEPTH`] or an
    /// invalid verifier.
    pub fn validate(&self) -> Result<()> {
        if self.depth > MAX_DEPTH {
            return Err(EngineError::Config(format!(
                "speculative depth {} exceeds the {} supported",
                self.depth, MAX_DEPTH
            )));
        }
        self.verifier.validate()
    }
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            depth: 4,
            verifier: Verifier::Exact,
            greedy_tail: true,
        }
    }
}

/// Deepest tree the framework builds; the accept kernel's scratch is sized for it.
pub const MAX_DEPTH: usize = 8;

/// Deepest block the batched verify path takes, since its logits buffer is rows times vocab.
pub const MAX_BLOCK_ROWS: usize = 64;

/// What one run of the decoder did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SpecStats {
    /// Cycles run.
    pub cycles: u64,
    /// Tokens drafted.
    pub drafted: u64,
    /// Drafted tokens the target agreed with.
    pub accepted: u64,
    /// Cycles that ended in a rejection.
    pub rejected: u64,
    /// Bonus tokens taken for free from the verification pass.
    pub bonus: u64,
    /// Time spent drafting, in nanoseconds.
    pub draft_ns: u64,
    /// Time spent verifying, in nanoseconds.
    pub verify_ns: u64,
    /// Time spent putting the state back and replaying the kept prefix.
    pub replay_ns: u64,
    /// Time spent taking the recurrent snapshot before verification.
    pub snapshot_ns: u64,
}

impl SpecStats {
    /// Accepted fraction of everything drafted, `0..=1`.
    #[must_use]
    pub fn acceptance(&self) -> f32 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f32 / self.drafted as f32
        }
    }

    /// Tokens produced per cycle, the number speculation is trying to raise.
    #[must_use]
    pub fn tokens_per_cycle(&self) -> f32 {
        if self.cycles == 0 {
            0.0
        } else {
            (self.accepted + self.bonus) as f32 / self.cycles as f32
        }
    }
}

/// A target model plus a proposer, driven cycle by cycle.
pub struct SpecDecoder<M, P> {
    model: M,
    proposer: P,
    config: SpecConfig,
    stats: SpecStats,
    timings: crate::stats::PhaseTimings,
    history: Vec<u32>,
    // Target attention taps, one set per history row.
    taps: Vec<Vec<Vec<f32>>>,
}

impl<M: LanguageModel, P: Proposer> SpecDecoder<M, P> {
    /// Builds a decoder.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the configuration is invalid.
    pub fn new(model: M, proposer: P, config: SpecConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            model,
            proposer,
            config,
            stats: SpecStats::default(),
            timings: crate::stats::PhaseTimings::default(),
            history: Vec::new(),
            taps: Vec::new(),
        })
    }

    /// Forwards one token and keeps its taps aligned with history.
    /// Runs one verifier forward and charges it to the verify bucket.
    fn verify(&mut self, token: u32) -> Result<Vec<f32>> {
        let started = Instant::now();
        let logits = self.forward_tracked(token)?;
        self.stats.verify_ns += started.elapsed().as_nanos() as u64;
        Ok(logits)
    }

    fn forward_tracked(&mut self, token: u32) -> Result<Vec<f32>> {
        let (logits, taps) = self.model.forward_taps(token)?;
        if !taps.is_empty() {
            self.taps.push(taps);
        }
        Ok(logits)
    }

    fn observe_since(&mut self, observed: &mut usize) {
        if *observed < self.history.len() {
            let fresh: Vec<u32> = self.history[*observed..].to_vec();
            self.proposer.observe(&fresh);
            *observed = self.history.len();
        }
    }

    /// Statistics accumulated so far.
    #[must_use]
    pub fn stats(&self) -> SpecStats {
        self.stats
    }

    /// Timing from the most recent run.
    #[must_use]
    pub fn timings(&self) -> crate::stats::PhaseTimings {
        self.timings
    }

    /// The decode configuration.
    #[must_use]
    pub fn config(&self) -> SpecConfig {
        self.config
    }

    /// The prompt followed by every token produced so far.
    ///
    /// After a cancellation this is the exact content of the KV cache, which is
    /// what makes a resumed run equal to an uninterrupted one.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Borrows the target model.
    #[must_use]
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Borrows the proposer, for its counters.
    #[must_use]
    pub fn proposer(&self) -> &P {
        &self.proposer
    }

    /// Runs `max_tokens` greedy tokens after `prompt`.
    ///
    /// With `depth == 0` this is the plain greedy loop: prefill, then one forward
    /// per token. That equivalence is what `--spec 0` asserts.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the model rejects a token.
    pub fn run(&mut self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        self.run_with_cancel(prompt, max_tokens, None)
    }

    /// Runs with a cancellation check at every cycle and every token.
    ///
    /// # Errors
    /// Returns [`EngineError::Cancelled`] as soon as `cancel` is set, with the KV
    /// cache holding exactly the tokens already produced.
    pub fn run_with_cancel(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        cancel: Option<&crate::cancel::CancelToken>,
    ) -> Result<Vec<u32>> {
        self.stats = SpecStats::default();
        let started = Instant::now();
        self.history.clear();
        self.history.extend_from_slice(prompt);
        self.proposer.reset();
        self.model.reset();
        let (mut logits, taps) = self.model.prefill_taps(prompt)?;
        self.taps = taps;
        let prefill = started.elapsed();
        let mut first_token_at = None;
        let mut out: Vec<u32> = Vec::with_capacity(max_tokens);
        self.proposer.observe(prompt);
        // How much of `history` the proposer has already been shown; it is only
        // ever handed the tokens a cycle added, never the whole prefix again.
        let mut observed = prompt.len();

        while out.len() < max_tokens {
            if let Some(cancel) = cancel {
                cancel.check()?;
            }
            if self.config.depth == 0 {
                let token = argmax(&logits);
                first_token_at.get_or_insert_with(Instant::now);
                out.push(token);
                self.history.push(token);
                self.observe_since(&mut observed);
                if out.len() == max_tokens {
                    break;
                }
                // Plain decoding is not verification, so it stays out of verify_ns.
                logits = self.forward_tracked(token)?;
                continue;
            }

            let draft_start = Instant::now();
            // The anchor is the last tapped row, so its own row is not context.
            if let Some(context) = self.taps.get(..self.taps.len().saturating_sub(1)) {
                self.proposer.observe_taps(context)?;
            }
            let drafts = self.proposer.propose(&ProposalState {
                history: &self.history,
                hidden: None,
                depth: self.config.depth,
            });
            self.stats.draft_ns += draft_start.elapsed().as_nanos() as u64;
            self.stats.cycles += 1;
            self.stats.drafted +=
                drafts.iter().map(|draft| draft.tokens.len()).sum::<usize>() as u64;

            let mut rejected = false;
            let mut accepted_here = 0usize;
            for draft in &drafts {
                for &token in &draft.tokens {
                    if out.len() >= max_tokens {
                        break;
                    }
                    if let Some(cancel) = cancel {
                        cancel.check()?;
                    }
                    if argmax(&logits) != token {
                        rejected = true;
                        break;
                    }
                    first_token_at.get_or_insert_with(Instant::now);
                    out.push(token);
                    self.history.push(token);
                    self.stats.accepted += 1;
                    accepted_here += 1;
                    logits = self.verify(token)?;
                }
                if rejected || out.len() >= max_tokens {
                    break;
                }
            }
            self.stats.rejected += u64::from(rejected);
            self.observe_since(&mut observed);

            // The correcting token, and in tail mode the bonus one, both come
            // from the logits the verification pass already produced.
            if !rejected && self.config.greedy_tail && out.len() < max_tokens {
                let token = argmax(&logits);
                first_token_at.get_or_insert_with(Instant::now);
                out.push(token);
                self.history.push(token);
                self.stats.bonus += 1;
                self.observe_since(&mut observed);
                logits = self.verify(token)?;
                continue;
            }
            if rejected && out.len() < max_tokens {
                let token = argmax(&logits);
                first_token_at.get_or_insert_with(Instant::now);
                out.push(token);
                self.history.push(token);
                self.observe_since(&mut observed);
                if out.len() < max_tokens {
                    logits = self.verify(token)?;
                }
            }
            let _ = accepted_here;
        }
        let total = started.elapsed();
        let first = first_token_at.unwrap_or(started);
        self.timings = crate::stats::PhaseTimings {
            prefill,
            decode: first.elapsed(),
            ttft: first - started,
            total,
            prefill_tokens: prompt.len(),
        };
        Ok(out)
    }
}

impl<M: LanguageModel + TreeModel, P: Proposer + TreeProposer> SpecDecoder<M, P> {
    /// Runs greedy decoding over a drafted candidate tree per verify pass.
    ///
    /// The root row carries the pending token; every accepted child adds a token
    /// and the last row's argmax is the next pending token.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the model or proposer fails.
    pub fn run_tree(&mut self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        self.run_tree_inner(prompt, max_tokens, None, None)
    }

    /// Runs sampled decoding over a drafted candidate tree per verify pass.
    ///
    /// Exactness holds because each draft level is a distribution over sibling
    /// children, acceptance uses `min(1, p/q)`, and a rejection draws from the
    /// full-vocabulary residual. The seed fixes the random stream.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the model or proposer fails.
    pub fn run_tree_sampled(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        seed: u64,
    ) -> Result<Vec<u32>> {
        self.run_tree_inner(prompt, max_tokens, None, Some(seed))
    }

    fn run_tree_inner(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        cancel: Option<&crate::cancel::CancelToken>,
        seed: Option<u64>,
    ) -> Result<Vec<u32>> {
        self.stats = SpecStats::default();
        let started = Instant::now();
        self.history.clear();
        self.history.extend_from_slice(prompt);
        self.proposer.reset();
        self.model.reset();
        let (logits, taps) = self.model.prefill_taps(prompt)?;
        self.taps = taps;
        let prefill = started.elapsed();
        let mut rng = crate::rand::Rng64::new(seed.unwrap_or(0));
        let mut first_token_at = None;
        let mut out: Vec<u32> = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            self.timings = crate::stats::PhaseTimings {
                prefill,
                decode: std::time::Duration::ZERO,
                ttft: std::time::Duration::ZERO,
                total: started.elapsed(),
                prefill_tokens: prompt.len(),
            };
            return Ok(out);
        }
        // The pending token comes from the target prefill distribution.
        let pending = if seed.is_some() {
            let probs = softmax(&logits);
            draw_index(&probs, rng.uniform()) as u32
        } else {
            argmax(&logits)
        };
        first_token_at.get_or_insert_with(Instant::now);
        out.push(pending);
        self.history.push(pending);
        self.proposer.observe(prompt);
        let mut observed = prompt.len();

        while out.len() < max_tokens {
            if let Some(cancel) = cancel {
                cancel.check()?;
            }
            if self.taps.len() > 0 {
                self.proposer.observe_taps(&self.taps)?;
            }
            self.observe_since(&mut observed);
            let state = ProposalState {
                history: &self.history,
                hidden: None,
                depth: self.config.depth,
            };
            let draft_start = Instant::now();
            self.proposer.prepare_tree(&state)?;
            let tree = self.proposer.finish_tree(&state)?;
            self.stats.draft_ns += draft_start.elapsed().as_nanos() as u64;
            self.stats.cycles += 1;
            let pending = *self.history.last().unwrap_or(&pending);
            if tree.tokens.is_empty() || tree.tokens[0] != pending {
                // A missing root falls back to a plain target step for the pending token.
                let started_verify = Instant::now();
                let next_logits = self.forward_tracked(pending)?;
                self.stats.verify_ns += started_verify.elapsed().as_nanos() as u64;
                let token = if seed.is_some() {
                    let probs = softmax(&next_logits);
                    draw_index(&probs, rng.uniform()) as u32
                } else {
                    argmax(&next_logits)
                };
                first_token_at.get_or_insert_with(Instant::now);
                out.push(token);
                self.history.push(token);
                continue;
            }
            let rows = tree.tokens.len();
            self.stats.drafted += rows.saturating_sub(1) as u64;
            let snapshot_start = Instant::now();
            let mark = self.model.mark_tree()?;
            self.stats.snapshot_ns += snapshot_start.elapsed().as_nanos() as u64;
            let verify_start = Instant::now();
            let (row_tokens, row_taps) =
                self.model
                    .verify_tree(&tree.tokens, &tree.ancestors, &tree.depths)?;
            self.stats.verify_ns += verify_start.elapsed().as_nanos() as u64;
            let mut path_rows: Vec<u32> = vec![0];
            let mut kept: Vec<u32> = vec![tree.tokens[0]];
            let tail_token;
            let mut rejected = false;
            if seed.is_some() {
                // One read covers every row the accept walk can visit.
                let all_rows: Vec<usize> = (0..rows).collect();
                let tree_logits = self.model.read_tree_logits(&all_rows)?;
                let mut current = 0usize;
                loop {
                    let children: Vec<usize> = (1..rows)
                        .filter(|&r| usize::from(tree.parents[r]) == current)
                        .collect();
                    let row_logits = tree_logits.get(current).ok_or_else(|| {
                        EngineError::Config("tree logits did not cover the accept path".into())
                    })?;
                    let probs = softmax(row_logits);
                    if children.is_empty() {
                        tail_token = draw_index(&probs, rng.uniform()) as u32;
                        break;
                    }
                    let weights: Vec<f32> = children
                        .iter()
                        .map(|&r| tree.estimates.get(r).copied().unwrap_or(1.0).max(1.0e-6))
                        .collect();
                    let total: f32 = weights.iter().sum();
                    let mut pick = rng.uniform() * total;
                    let mut chosen = children.len() - 1;
                    for (at, &r) in children.iter().enumerate() {
                        if pick < weights[at] {
                            chosen = at;
                            break;
                        }
                        pick -= weights[at];
                    }
                    let child = children[chosen];
                    let q = weights[chosen] / total;
                    let p = probs
                        .get(tree.tokens[child] as usize)
                        .copied()
                        .unwrap_or(0.0);
                    if Verifier::Exact.accepts(q, p, rng.uniform()) {
                        path_rows.push(child as u32);
                        kept.push(tree.tokens[child]);
                        current = child;
                        continue;
                    }
                    // Rejection draws from the full-vocabulary residual p - q.
                    let mut draft_probs = vec![0.0f32; probs.len()];
                    for (&r, &weight) in children.iter().zip(&weights) {
                        let token = tree.tokens[r] as usize;
                        if token < draft_probs.len() {
                            draft_probs[token] += weight / total;
                        }
                    }
                    let residual = residual(&probs, &draft_probs);
                    tail_token = draw_index(&residual, rng.uniform()) as u32;
                    rejected = true;
                    break;
                }
            } else {
                // Follow the unique child that matches each row's target argmax.
                let mut current = 0usize;
                loop {
                    let next = (1..rows).find(|&r| {
                        usize::from(tree.parents[r]) == current
                            && tree.tokens[r] == row_tokens[current]
                    });
                    if let Some(child) = next {
                        path_rows.push(child as u32);
                        kept.push(tree.tokens[child]);
                        current = child;
                    } else {
                        break;
                    }
                }
                tail_token = row_tokens[current];
                rejected = (1..rows).any(|r| usize::from(tree.parents[r]) == current);
            }
            let keep_started = Instant::now();
            self.model.commit_tree_path(mark, &path_rows, &kept)?;
            self.stats.replay_ns += keep_started.elapsed().as_nanos() as u64;
            if !row_taps.is_empty() {
                for &row in &path_rows {
                    if let Some(set) = row_taps.get(row as usize) {
                        if !set.is_empty() {
                            self.taps.push(set.clone());
                        }
                    }
                }
            }
            for (at, token) in kept.iter().enumerate() {
                if at == 0 {
                    continue;
                }
                if out.len() >= max_tokens {
                    break;
                }
                out.push(*token);
                self.history.push(*token);
                self.stats.accepted += 1;
            }
            self.stats.rejected += u64::from(rejected);
            if out.len() < max_tokens {
                out.push(tail_token);
                self.history.push(tail_token);
                self.stats.bonus += u64::from(!rejected);
            }
            self.observe_since(&mut observed);
        }
        let total = started.elapsed();
        let first = first_token_at.unwrap_or(started);
        self.timings = crate::stats::PhaseTimings {
            prefill,
            decode: first.elapsed(),
            ttft: first - started,
            total,
            prefill_tokens: prompt.len(),
        };
        Ok(out)
    }
}

impl<M: LanguageModel + BlockModel, P: Proposer> SpecDecoder<M, P> {
    /// Greedy decoding that verifies `block` drafted tokens per pass.
    ///
    /// The point is the weight traffic: one `forward_block` call reads the model
    /// once for `block` rows instead of once per row, and a short accept puts the
    /// recurrent state back with `rewind` instead of replaying the block.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the model or the proposer fails.
    pub fn run_block(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        block: usize,
    ) -> Result<Vec<u32>> {
        if block == 0 {
            return self.run(prompt, max_tokens);
        }
        if block > MAX_BLOCK_ROWS {
            return Err(EngineError::Config(format!(
                "block verify depth {block} exceeds the {MAX_BLOCK_ROWS} supported"
            )));
        }
        self.stats = SpecStats::default();
        let started = Instant::now();
        self.history.clear();
        self.history.extend_from_slice(prompt);
        self.proposer.reset();
        self.model.reset();
        let (mut logits, taps) = self.model.prefill_taps(prompt)?;
        self.taps = taps;
        let prefill = started.elapsed();
        let mut first_token_at = None;
        let mut out: Vec<u32> = Vec::with_capacity(max_tokens);
        self.proposer.observe(prompt);
        // The draft model needs the prompt's tap rows before the first proposal.
        self.proposer.observe_taps(&self.taps)?;
        let mut observed = prompt.len();

        while out.len() < max_tokens {
            // The pending token is accepted by construction, so it lands before the drafts.
            let pending = argmax(&logits);
            first_token_at.get_or_insert_with(Instant::now);
            out.push(pending);
            self.history.push(pending);
            self.observe_since(&mut observed);
            if out.len() >= max_tokens {
                break;
            }
            let draft_start = Instant::now();
            let drafts = self.proposer.propose(&ProposalState {
                history: &self.history,
                hidden: None,
                depth: block,
            });
            self.stats.draft_ns += draft_start.elapsed().as_nanos() as u64;
            let mut guesses: Vec<u32> = drafts
                .iter()
                .flat_map(|draft| draft.tokens.iter().copied())
                .take(block)
                .collect();
            // Short proposals are padded so the verify plan keeps one row count.
            let real = guesses.len();
            guesses.resize(block, 0);
            self.stats.cycles += 1;
            self.stats.drafted += real as u64;
            if real == 0 {
                logits = self.verify(pending)?;
                continue;
            }
            // Row i scores the token that follows seq[i], so the block starts at `pending`.
            let mut seq = Vec::with_capacity(guesses.len() + 1);
            seq.push(pending);
            seq.extend_from_slice(&guesses);
            let snapshot_start = Instant::now();
            let mark = self.model.mark()?;
            self.stats.snapshot_ns += snapshot_start.elapsed().as_nanos() as u64;
            let started_verify = Instant::now();
            let (rows, row_taps) = self.model.forward_block_taps(&seq)?;
            self.stats.verify_ns += started_verify.elapsed().as_nanos() as u64;
            // Longest drafted prefix the target agrees with.
            let mut accepted = 0usize;
            while accepted < real
                && accepted < rows.len()
                && argmax(&rows[accepted]) == guesses[accepted]
            {
                accepted += 1;
            }
            if rows.len() < seq.len() {
                return Err(EngineError::Config(format!(
                    "block verify returned {} rows for {} tokens",
                    rows.len(),
                    seq.len()
                )));
            }
            // Only the rows the accept kept stay in the draft's context.
            if !row_taps.is_empty() {
                self.taps.extend(row_taps.into_iter().take(accepted + 1));
                self.proposer.observe_taps(&self.taps)?;
            }
            // Put the state back only when part of the block has to be dropped.
            if accepted < real {
                self.stats.rejected += 1;
                let replay_start = Instant::now();
                self.model.rewind(mark)?;
                let kept: Vec<u32> = seq[..=accepted].to_vec();
                self.model.prefill(&kept)?;
                self.stats.replay_ns += replay_start.elapsed().as_nanos() as u64;
            }
            for &token in guesses.iter().take(accepted) {
                if out.len() >= max_tokens {
                    break;
                }
                out.push(token);
                self.history.push(token);
                self.stats.accepted += 1;
            }
            self.stats.bonus += u64::from(accepted == real);
            logits.clone_from(&rows[accepted]);
            self.observe_since(&mut observed);
        }
        let total = started.elapsed();
        let first = first_token_at.unwrap_or(started);
        self.timings = crate::stats::PhaseTimings {
            prefill,
            decode: first.elapsed(),
            ttft: first - started,
            total,
            prefill_tokens: prompt.len(),
        };
        Ok(out)
    }
}

/// Index of the largest logit. Ties go to the lower index, deterministically.
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_models::ReferenceConfig;

    fn model() -> ReferenceModel {
        ReferenceModel::random(ReferenceConfig::tiny(), 512, 13).expect("model")
    }

    /// A proposer that repeats the last token; wrong most of the time on purpose.
    struct RepeatProposer;

    impl Proposer for RepeatProposer {
        fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
            let last = state.history.last().copied().unwrap_or(0);
            vec![Draft {
                tokens: vec![last; state.depth],
                score: 0.0,
                source: propose::DraftSource::Ngram,
            }]
        }
    }

    #[test]
    fn depth_zero_matches_plain_greedy_decoding_exactly() {
        let prompt = [3u32, 9, 4, 1];
        let expected = model()
            .generate_greedy(&prompt, 16, None)
            .expect("plain greedy");

        let mut decoder =
            SpecDecoder::new(model(), RepeatProposer, SpecConfig::off()).expect("decoder");
        let produced = decoder.run(&prompt, 16).expect("spec 0");
        assert_eq!(produced, expected, "--spec 0 must equal plain decode");
        assert_eq!(decoder.stats().drafted, 0);
    }

    #[test]
    fn speculative_decoding_matches_plain_greedy_when_the_verifier_is_exact() {
        let prompt = [7u32, 2, 11, 5];
        let expected = model().generate_greedy(&prompt, 24, None).expect("plain");
        let mut decoder = SpecDecoder::new(
            model(),
            NgramProposer::new(2, 1, 4),
            SpecConfig {
                depth: 4,
                ..SpecConfig::default()
            },
        )
        .expect("decoder");
        let produced = decoder.run(&prompt, 24).expect("spec");
        assert_eq!(produced, expected, "speculation may not change the answer");
        assert!(decoder.stats().cycles > 0);
    }

    #[test]
    fn block_verify_matches_plain_greedy_even_when_every_draft_is_wrong() {
        let prompt = [5u32, 1, 8, 3];
        let expected = model().generate_greedy(&prompt, 20, None).expect("plain");
        // The repeat proposer is wrong most of the time, so this exercises rewind.
        let mut decoder =
            SpecDecoder::new(model(), RepeatProposer, SpecConfig::off()).expect("decoder");
        let produced = decoder.run_block(&prompt, 20, 4).expect("block");
        assert_eq!(produced, expected, "block verify may not change the answer");
        assert!(decoder.stats().cycles > 0);
    }

    #[test]
    fn block_verify_accepts_a_whole_block_when_the_drafter_is_right() {
        use std::collections::HashMap;

        // A table built from the target's own stream predicts the next token exactly.
        struct OracleProposer {
            table: HashMap<(u32, u32), u32>,
        }

        impl Proposer for OracleProposer {
            fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
                let mut tokens = Vec::with_capacity(state.depth);
                let mut history = state.history.to_vec();
                while tokens.len() < state.depth {
                    let Some((&a, &b)) = history
                        .len()
                        .checked_sub(2)
                        .map(|start| (&history[start], &history[start + 1]))
                    else {
                        break;
                    };
                    let Some(&next) = self.table.get(&(a, b)) else {
                        break;
                    };
                    tokens.push(next);
                    history.push(next);
                }
                vec![Draft {
                    tokens,
                    score: 0.0,
                    source: propose::DraftSource::Ngram,
                }]
            }
        }

        let prompt = [4u32, 3, 3, 12, 7];
        let stream = model().generate_greedy(&prompt, 24, None).expect("plain");
        let mut table = HashMap::new();
        let mut full: Vec<u32> = prompt.to_vec();
        full.extend_from_slice(&stream);
        for window in full.windows(3) {
            table.insert((window[0], window[1]), window[2]);
        }
        let mut decoder = SpecDecoder::new(model(), OracleProposer { table }, SpecConfig::off())
            .expect("decoder");
        let produced = decoder.run_block(&prompt, 24, 4).expect("block");
        assert_eq!(
            produced, stream,
            "an oracle drafter must not change the answer"
        );
        assert!(
            decoder.stats().accepted > 0,
            "the oracle should land drafts"
        );
        assert!(
            decoder.stats().tokens_per_cycle() > 1.5,
            "a right drafter should clear one token per cycle, got {}",
            decoder.stats().tokens_per_cycle()
        );
    }

    /// A proposer that builds a linear tree ending in wrong tokens on purpose.
    struct TreeRepeatProposer;

    impl Proposer for TreeRepeatProposer {
        fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
            let last = state.history.last().copied().unwrap_or(0);
            vec![Draft {
                tokens: vec![last; state.depth],
                score: 0.0,
                source: propose::DraftSource::Ngram,
            }]
        }

        fn observe(&mut self, _tokens: &[u32]) {}
    }

    impl TreeProposer for TreeRepeatProposer {
        fn propose_tree(&mut self, state: &ProposalState<'_>) -> Result<TreeProposal> {
            let anchor = state.history.last().copied().unwrap_or(0);
            let rows = state.depth.clamp(1, 4) + 1;
            let mut tokens = vec![anchor];
            let mut parents = vec![u16::MAX];
            let mut depths = vec![0u16];
            let mut ancestors = vec![1u32];
            let mut estimates = vec![1.0f32];
            for row in 1..rows {
                tokens.push((anchor + row as u32) % 13);
                parents.push((row - 1) as u16);
                depths.push(row as u16);
                ancestors.push((1u32 << (row + 1)) - 1);
                estimates.push(0.5);
            }
            Ok(TreeProposal {
                tokens,
                parents,
                depths,
                ancestors,
                estimates,
            })
        }
    }

    #[test]
    fn tree_verify_matches_plain_greedy_even_when_every_draft_is_wrong() {
        let prompt = [5u32, 1, 8, 3];
        let expected = model().generate_greedy(&prompt, 20, None).expect("plain");
        let mut decoder = SpecDecoder::new(
            model(),
            TreeRepeatProposer,
            SpecConfig {
                depth: 3,
                ..SpecConfig::default()
            },
        )
        .expect("decoder");
        let produced = decoder.run_tree(&prompt, 20).expect("tree");
        assert_eq!(produced, expected, "tree verify may not change the answer");
        assert!(decoder.stats().cycles > 0);
    }

    /// Target with constant logits so every sampled token has one distribution.
    struct FixedTreeModel {
        logits: Vec<f32>,
    }

    impl LanguageModel for FixedTreeModel {
        fn reset(&mut self) {}

        fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>> {
            Ok(self.logits.clone())
        }

        fn forward(&mut self, _token: u32) -> Result<Vec<f32>> {
            Ok(self.logits.clone())
        }

        fn checkpoint(&self) -> Checkpoint {
            Checkpoint::empty(self.logits.len())
        }

        fn restore(&mut self, _checkpoint: &Checkpoint) -> Result<()> {
            Ok(())
        }

        fn truncate(&mut self, _position: usize) -> Result<()> {
            Ok(())
        }

        fn position(&self) -> usize {
            0
        }
    }

    impl TreeModel for FixedTreeModel {
        type Mark = ();

        fn verify_tree(
            &mut self,
            tokens: &[u32],
            _ancestors: &[u32],
            _depths: &[u16],
        ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
            let best = argmax(&self.logits);
            Ok((vec![best; tokens.len()], vec![Vec::new(); tokens.len()]))
        }

        fn read_tree_logits(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
            Ok(vec![self.logits.clone(); rows.len()])
        }

        fn mark_tree(&self) -> Result<Self::Mark> {
            Ok(())
        }

        fn commit_tree_path(
            &mut self,
            _mark: Self::Mark,
            path_rows: &[u32],
            kept_tokens: &[u32],
        ) -> Result<()> {
            if path_rows.len() != kept_tokens.len() {
                return Err(EngineError::Config("tree commit mismatch".into()));
            }
            Ok(())
        }
    }

    struct FixedTreeProposer;

    impl Proposer for FixedTreeProposer {
        fn propose(&mut self, _state: &ProposalState<'_>) -> Vec<Draft> {
            Vec::new()
        }
    }

    impl TreeProposer for FixedTreeProposer {
        fn propose_tree(&mut self, state: &ProposalState<'_>) -> Result<TreeProposal> {
            let anchor = state.history.last().copied().unwrap_or(0);
            let tokens = vec![anchor, 0, 1, 2, 1, 2, 0];
            let parents = vec![u16::MAX, 0, 0, 0, 1, 2, 3];
            let depths = vec![0, 1, 1, 1, 2, 2, 2];
            let ancestors = vec![1, 0b11, 0b101, 0b1001, 0b10011, 0b100101, 0b1001001];
            let estimates = vec![1.0, 0.5, 0.3, 0.2, 0.6, 0.4, 1.0];
            Ok(TreeProposal {
                tokens,
                parents,
                depths,
                ancestors,
                estimates,
            })
        }
    }

    #[test]
    fn sampled_tree_acceptance_matches_the_target_distribution() {
        let logits = vec![0.7f32, -0.4, 1.4];
        let target = softmax(&logits);
        let runs = 3000usize;
        let per_run = 20usize;
        let mut counts = vec![0.0f64; logits.len()];
        let mut accepted = 0u64;
        let mut rejected = 0u64;
        for seed in 0..runs as u64 {
            let mut decoder = SpecDecoder::new(
                FixedTreeModel {
                    logits: logits.clone(),
                },
                FixedTreeProposer,
                SpecConfig {
                    depth: 3,
                    ..SpecConfig::default()
                },
            )
            .expect("decoder");
            let produced = decoder
                .run_tree_sampled(&[0u32], per_run, seed + 1)
                .expect("tree");
            assert_eq!(produced.len(), per_run);
            for token in produced {
                counts[token as usize] += 1.0;
            }
            accepted += decoder.stats().accepted;
            rejected += decoder.stats().rejected;
        }
        let total: f64 = counts.iter().sum();
        let measured: Vec<f32> = counts.iter().map(|count| (count / total) as f32).collect();
        let distance = tv_distance(&measured, &target);
        assert!(
            distance < 8.0e-3,
            "sampled tree TV vs target {distance}: {measured:?} vs {target:?}"
        );
        assert!(accepted > 0, "no tree draft was accepted");
        assert!(rejected > 0, "no tree draft was ever rejected");
    }

    #[test]
    fn a_block_wider_than_the_logits_scratch_is_refused() {
        let mut decoder =
            SpecDecoder::new(model(), RepeatProposer, SpecConfig::off()).expect("decoder");
        assert!(
            decoder
                .run_block(&[1u32, 2], 4, MAX_BLOCK_ROWS + 1)
                .is_err()
        );
    }

    #[test]
    fn a_decoder_rejects_a_depth_above_the_scratch_limit() {
        let config = SpecConfig {
            depth: MAX_DEPTH + 1,
            ..SpecConfig::default()
        };
        assert!(SpecDecoder::new(model(), RepeatProposer, config).is_err());
    }
}
