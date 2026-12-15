//! Where draft tokens come from.
//!
//! A proposer is allowed to be wrong: verification is what keeps the output
//! exact, so the proposer's only job is to guess cheaply and often. Four sources
//! are provided because they fail differently:
//!
//! - [`NgramProposer`] is free and wins on repetitive text (code, lists, quotes).
//!   It indexes the suffixes it has seen and backs off to shorter matches.
//! - [`DraftModelProposer`] runs a smaller model of the same family. It never
//!   touches the target's state: it keeps its own checkpoint and prefills only
//!   the tokens it has not seen.
//! - [`MtpProposer`] uses separately quantised multi-token-prediction heads,
//!   depth 1–3. The head is quantised on its own so the draft costs a fraction of
//!   the target's per-token bytes.
//! - [`BlockProposer`] turns per-position top-N scores plus transition scores into
//!   a tree, which is what DFlash/DFlash2/DSpark style drafts hand over.

use std::collections::HashMap;

use oxide_models::Checkpoint;
use oxide_quant::affine::{Affine, Quantized};

use crate::error::{EngineError, Result};
use crate::spec::tree::{Tree, TreeBudget};
use crate::spec::verify::softmax;

/// The slice of a model a proposer needs.
///
/// Implemented for [`oxide_models::ReferenceModel`] in the parent module; the
/// Metal-backed models implement it at binding time.
pub trait LanguageModel {
    /// Clears the KV cache.
    fn reset(&mut self);
    /// Feeds every token and returns the last position's logits.
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;

    /// Prefill that also returns the attention taps of every row.
    ///
    /// # Errors
    /// As [`LanguageModel::prefill`].
    #[allow(clippy::type_complexity)]
    fn prefill_taps(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        Ok((self.prefill(tokens)?, Vec::new()))
    }

    /// One token that also returns its attention taps.
    ///
    /// # Errors
    /// As [`LanguageModel::forward`].
    fn forward_taps(&mut self, token: u32) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        Ok((self.forward(token)?, Vec::new()))
    }

    /// Scores one token.
    fn forward(&mut self, token: u32) -> Result<Vec<f32>>;
    /// Scores one token and returns the hidden state the `lm_head` read.
    ///
    /// MTP and block proposers need the hidden state; models that cannot expose
    /// it return an empty vector and those proposers simply decline.
    fn forward_with_hidden(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((Vec::new(), self.forward(token)?))
    }
    /// Copies the KV state.
    fn checkpoint(&self) -> Checkpoint;
    /// Restores a checkpoint.
    fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()>;
    /// Drops every token past `position`.
    fn truncate(&mut self, position: usize) -> Result<()>;
    /// Tokens currently in the KV cache.
    fn position(&self) -> usize;
}

/// Where a guess came from, for statistics and trace rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    /// Suffix match over observed text.
    Ngram,
    /// A smaller model of the same family.
    DraftModel,
    /// A multi-token-prediction head.
    Mtp,
    /// A block proposer's tree.
    Block,
}

/// One guessed continuation.
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    /// Guessed tokens, in order.
    pub tokens: Vec<u32>,
    /// Proposer confidence in `[0, 1]`, used for tree ordering only.
    pub score: f32,
    /// Where the guess came from.
    pub source: DraftSource,
}

/// Everything a proposer is allowed to see.
#[derive(Debug)]
pub struct ProposalState<'a> {
    /// Tokens decoded so far, prompt included.
    pub history: &'a [u32],
    /// Hidden state of the last position, when the model exposes one.
    pub hidden: Option<&'a [f32]>,
    /// How many tokens to guess.
    pub depth: usize,
}

/// A source of draft tokens.
pub trait Proposer {
    /// Guesses a continuation of `state.history`.
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft>;

    /// Records tokens that were actually decoded.
    fn observe(&mut self, _tokens: &[u32]) {}

    /// Records the target's attention taps, one set per history row.
    ///
    /// # Errors
    /// Returns a typed error when the taps cannot be projected or stored.
    fn observe_taps(&mut self, _taps: &[Vec<Vec<f32>>]) -> crate::error::Result<()> {
        Ok(())
    }

    /// Clears per-run proposal state before a fresh prompt.
    fn reset(&mut self) {}
}

impl<P: Proposer + ?Sized> Proposer for Box<P> {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        (**self).propose(state)
    }

    fn observe(&mut self, tokens: &[u32]) {
        (**self).observe(tokens);
    }

    fn observe_taps(&mut self, taps: &[Vec<Vec<f32>>]) -> crate::error::Result<()> {
        (**self).observe_taps(taps)
    }

    fn reset(&mut self) {
        (**self).reset();
    }
}

/// Suffix-matching proposer.
///
/// The index is a flattened suffix trie: every `order`-token window seen so far
/// maps to the token that followed it. A lookup walks the window forward, taking
/// the most frequent continuation each step, and backs off to shorter windows
/// when the longest one has never been seen.
#[derive(Debug)]
pub struct NgramProposer {
    order: usize,
    min_match: usize,
    max_depth: usize,
    capacity: usize,
    table: HashMap<Vec<u32>, Vec<u32>>,
    /// Window carried between `observe` calls, so a suffix that spans two calls
    /// is still indexed.
    pending: Vec<u32>,
}

impl NgramProposer {
    /// Builds a proposer.
    ///
    /// `order` is the longest window it will index, `min_match` the shortest it
    /// will accept before giving up, and `max_depth` the longest draft.
    #[must_use]
    pub fn new(order: usize, min_match: usize, max_depth: usize) -> Self {
        Self {
            order: order.max(1),
            min_match: min_match.max(1),
            max_depth,
            capacity: 1 << 16,
            table: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// Caps the index so a long run cannot grow without bound.
    #[must_use]
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity.max(16);
        self
    }

    /// Number of distinct windows indexed.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.table.len()
    }

    /// Drops the suffix index so a fresh sequence starts empty.
    pub fn reset_state(&mut self) {
        self.table.clear();
        self.pending.clear();
    }

    fn insert(&mut self, window: &[u32], next: u32) {
        if self.table.len() >= self.capacity && !self.table.contains_key(window) {
            // The index is an optimisation, not a cache: dropping it costs a
            // cycle of worse drafts and nothing else.
            self.table.clear();
        }
        let entry = self.table.entry(window.to_vec()).or_default();
        if !entry.contains(&next) {
            entry.push(next);
        }
    }

    /// Indexes every window that ends immediately before a token in `tokens`.
    pub fn index(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.record(token);
        }
    }

    /// Indexes the windows a single token completes, keeping the carried window
    /// at `order - 1` tokens.
    fn record(&mut self, token: u32) {
        for order in self.min_match..=self.order {
            if self.pending.len() >= order {
                let window = self.pending[self.pending.len() - order..].to_vec();
                self.insert(&window, token);
            }
        }
        self.pending.push(token);
        while self.pending.len() > self.order.saturating_sub(1) {
            self.pending.remove(0);
        }
    }

    fn chain(&self, seed: &[u32], depth: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(depth);
        if seed.is_empty() || depth == 0 {
            return out;
        }
        for order in (self.min_match..=self.order.min(seed.len())).rev() {
            let window = &seed[seed.len() - order..];
            let Some(next) = self
                .table
                .get(window)
                .and_then(|list| list.first())
                .copied()
            else {
                continue;
            };
            out.push(next);
            let mut cursor: Vec<u32> = seed.to_vec();
            cursor.push(next);
            while out.len() < depth {
                let take = order.min(cursor.len());
                let key = &cursor[cursor.len() - take..];
                let Some(following) = self.table.get(key).and_then(|list| list.first()).copied()
                else {
                    break;
                };
                out.push(following);
                cursor.push(following);
                cursor.remove(0);
            }
            break;
        }
        out
    }
}

impl Proposer for NgramProposer {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        let tokens = self.chain(state.history, state.depth.min(self.max_depth));
        if tokens.is_empty() {
            return Vec::new();
        }
        vec![Draft {
            tokens,
            score: 1.0,
            source: DraftSource::Ngram,
        }]
    }

    fn observe(&mut self, tokens: &[u32]) {
        self.index(tokens);
    }

    fn reset(&mut self) {
        self.reset_state();
    }
}

/// A smaller model used as a proposer.
///
/// It keeps its own KV state and its own idea of how much of `history` it has
/// seen, so speculation never disturbs the target's cache.
pub struct DraftModelProposer<M> {
    model: M,
    depth: usize,
    checkpoint: Option<Checkpoint>,
    seen: usize,
}

impl<M: LanguageModel> DraftModelProposer<M> {
    /// Wraps a draft model.
    #[must_use]
    pub fn new(model: M, depth: usize) -> Self {
        Self {
            model,
            depth,
            checkpoint: None,
            seen: 0,
        }
    }

    /// The draft model, for byte accounting.
    #[must_use]
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Brings the draft model to the end of `history` and returns the logits for
    /// its last position.
    fn resync(&mut self, history: &[u32]) -> Option<Vec<f32>> {
        let (last, _) = history.split_last()?;
        let usable = match self.checkpoint.as_ref() {
            Some(checkpoint)
                if checkpoint.position() <= history.len()
                    && self.model.restore(checkpoint).is_ok() =>
            {
                checkpoint.position()
            }
            _ => {
                self.model.reset();
                0
            }
        };
        let logits = if usable < history.len() {
            self.model.prefill(&history[usable..]).ok()?
        } else {
            // The checkpoint already covers the history; replaying the last token
            // is the cheapest way to recover its logits, because a checkpoint
            // stores KV state and not the vector the head read.
            self.model.truncate(history.len() - 1).ok()?;
            self.model.forward(*last).ok()?
        };
        self.seen = history.len();
        Some(logits)
    }
}

impl<M: LanguageModel> Proposer for DraftModelProposer<M> {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        let depth = self.depth.min(state.depth);
        if depth == 0 {
            return Vec::new();
        }
        let Some(mut logits) = self.resync(state.history) else {
            return Vec::new();
        };
        let mut tokens = Vec::with_capacity(depth);
        for _ in 0..depth {
            let token = crate::spec::argmax(&logits);
            tokens.push(token);
            match self.model.forward(token) {
                Ok(next) => logits = next,
                Err(_) => break,
            }
        }
        self.checkpoint = Some(self.model.checkpoint());
        self.seen += tokens.len();
        if tokens.is_empty() {
            return Vec::new();
        }
        vec![Draft {
            tokens,
            score: 1.0,
            source: DraftSource::DraftModel,
        }]
    }
}

/// Layout of the multi-token-prediction heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpLayout {
    /// Heads, one per predicted token; 1–3.
    pub depth: usize,
    /// Hidden width the heads read.
    pub hidden: usize,
    /// Vocabulary the heads write.
    pub vocab: usize,
    /// Quantisation of the draft head, independent of the target's.
    pub bits: u8,
    /// Affine group size.
    pub group_size: usize,
}

impl MtpLayout {
    /// Deepest head the framework accepts.
    pub const MAX_DEPTH: usize = 3;

    /// Checks the geometry.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for a depth outside `1..=3`, an empty
    /// dimension, or an unsupported bit width.
    pub fn validate(&self) -> Result<()> {
        if self.depth == 0 || self.depth > Self::MAX_DEPTH {
            return Err(EngineError::Config(format!(
                "MTP depth must be 1..={}, got {}",
                Self::MAX_DEPTH,
                self.depth
            )));
        }
        if self.hidden == 0 || self.vocab == 0 {
            return Err(EngineError::Config(
                "MTP hidden and vocab must be non-zero".to_string(),
            ));
        }
        Affine::new(self.bits, self.group_size)?;
        Ok(())
    }
}

/// One separately quantised draft head per predicted token.
pub struct MtpHead {
    layout: MtpLayout,
    affine: Affine,
    packed: Vec<Quantized>,
}

impl MtpHead {
    /// Quantises `weights`, one `vocab × hidden` matrix per depth.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the layout is invalid, a matrix has
    /// the wrong length, or quantisation fails.
    pub fn new(layout: MtpLayout, weights: Vec<Vec<f32>>) -> Result<Self> {
        layout.validate()?;
        if weights.len() < layout.depth {
            return Err(EngineError::Config(format!(
                "MTP layout wants {} heads, {} supplied",
                layout.depth,
                weights.len()
            )));
        }
        let affine = Affine::new(layout.bits, layout.group_size)?;
        let mut packed = Vec::with_capacity(layout.depth);
        for (level, weight) in weights.into_iter().take(layout.depth).enumerate() {
            if weight.len() != layout.vocab * layout.hidden {
                return Err(EngineError::Config(format!(
                    "MTP head {level} holds {} values, expected {}×{}",
                    weight.len(),
                    layout.vocab,
                    layout.hidden
                )));
            }
            packed.push(affine.quantize(&weight)?);
        }
        Ok(Self {
            layout,
            affine,
            packed,
        })
    }

    /// Bytes the draft heads occupy — the reason they are quantised separately
    /// from the target.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.packed.iter().map(Quantized::bytes).sum()
    }

    /// Effective bits per value across the heads.
    #[must_use]
    pub fn effective_bits(&self) -> f64 {
        let count: usize = self.packed.iter().map(|head| head.count).sum();
        if count == 0 {
            0.0
        } else {
            self.bytes() as f64 * 8.0 / count as f64
        }
    }

    /// Draft logits for one level from a hidden state.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for a level past the layout or a hidden
    /// state of the wrong width.
    pub fn logits(&self, level: usize, hidden: &[f32]) -> Result<Vec<f32>> {
        let Some(head) = self.packed.get(level) else {
            return Err(EngineError::Config(format!(
                "MTP level {level} is past the {} heads",
                self.packed.len()
            )));
        };
        if hidden.len() != self.layout.hidden {
            return Err(EngineError::Config(format!(
                "MTP head reads {} values, hidden state holds {}",
                self.layout.hidden,
                hidden.len()
            )));
        }
        let mut out = vec![0.0f32; self.layout.vocab];
        self.affine.matvec(
            head,
            self.layout.vocab,
            self.layout.hidden,
            hidden,
            &mut out,
        )?;
        Ok(out)
    }
}

/// Advances the hidden state by one predicted token.
pub type RollFn = Box<dyn Fn(&[f32], u32) -> Vec<f32> + Send>;

/// Multi-token-prediction proposer, depth 1–3.
///
/// Each level applies its own head to the hidden state and then rolls the
/// hidden state forward with `roll`, which the model bindings supply (the MTP
/// layer in a real checkpoint). The framework ships [`MtpProposer::identity_roll`]
/// so the head layout and quantisation can be tested without a checkpoint.
pub struct MtpProposer {
    heads: Vec<MtpHead>,
    roll: RollFn,
}

impl MtpProposer {
    /// Builds a proposer over one head per level.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when a level's head is empty.
    pub fn new(heads: Vec<MtpHead>, roll: RollFn) -> Result<Self> {
        if heads.is_empty() || heads.len() > MtpLayout::MAX_DEPTH {
            return Err(EngineError::Config(format!(
                "an MTP proposer needs 1..={} heads, got {}",
                MtpLayout::MAX_DEPTH,
                heads.len()
            )));
        }
        Ok(Self { heads, roll })
    }

    /// A roll function that keeps the hidden state fixed.
    ///
    /// Useful for the layout tests; a real binding replaces it with the MTP
    /// layer's own update.
    pub fn identity_roll() -> RollFn {
        Box::new(|hidden, _token| hidden.to_vec())
    }
}

impl Proposer for MtpProposer {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        let Some(mut hidden) = state.hidden.map(<[f32]>::to_vec) else {
            return Vec::new();
        };
        let mut tokens = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            let Ok(logits) = head.logits(0, &hidden) else {
                break;
            };
            let token = crate::spec::argmax(&logits);
            tokens.push(token);
            hidden = (self.roll)(&hidden, token);
        }
        if tokens.is_empty() {
            return Vec::new();
        }
        vec![Draft {
            tokens,
            score: 1.0,
            source: DraftSource::Mtp,
        }]
    }
}

/// Which block-proposer scoring rule is in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockVariant {
    /// Sum of log-probabilities plus a weighted transition term.
    DFlash,
    /// Geometric mean of the same terms, which punishes long low-probability paths.
    DFlash2,
    /// Additive transition bias in log space.
    DSpark,
}

/// Per-position candidates and the transitions between them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BlockScores {
    /// `positions[p]` is the top candidates at depth `p`, as `(token, probability)`.
    pub positions: Vec<Vec<(u32, f32)>>,
    /// `transitions[p][from_rank][to_rank]` is the probability of moving from the
    /// `from_rank`-th candidate at depth `p` to the `to_rank`-th at depth `p + 1`.
    pub transitions: Vec<Vec<Vec<f32>>>,
}

/// Turns block scores into a tree of continuations.
#[derive(Debug)]
pub struct BlockProposer {
    variant: BlockVariant,
    top_n: usize,
    transition_weight: f32,
    scores: BlockScores,
}

impl BlockProposer {
    /// Builds a proposer.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for `top_n == 0` or a weight outside
    /// `[0, 1]`.
    pub fn new(variant: BlockVariant, top_n: usize, transition_weight: f32) -> Result<Self> {
        if top_n == 0 {
            return Err(EngineError::Config(
                "a block proposer needs at least one candidate per position".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&transition_weight) {
            return Err(EngineError::Config(format!(
                "the transition weight must be in [0, 1], got {transition_weight}"
            )));
        }
        Ok(Self {
            variant,
            top_n,
            transition_weight,
            scores: BlockScores::default(),
        })
    }

    /// Installs the scores the next proposal reads.
    #[must_use]
    pub fn with_scores(mut self, scores: BlockScores) -> Self {
        self.scores = scores;
        self
    }

    /// Replaces the scores in place.
    pub fn set_scores(&mut self, scores: BlockScores) {
        self.scores = scores;
    }

    /// Scores one step, combining the candidate probability with the transition
    /// probability according to the variant.
    fn step_score(
        &self,
        previous: f32,
        candidates: usize,
        probability: f32,
        transition: f32,
    ) -> f32 {
        let log_p = probability.max(1e-9).ln();
        let log_t = transition.max(1e-9).ln();
        match self.variant {
            BlockVariant::DFlash => previous + log_p + self.transition_weight * log_t,
            BlockVariant::DFlash2 => {
                // Geometric mean: each term contributes equally, so depth does
                // not by itself make a path look better.
                (previous * candidates as f32 + log_p + self.transition_weight * log_t)
                    / (candidates + 1) as f32
            }
            BlockVariant::DSpark => previous + log_p + self.transition_weight * transition,
        }
    }

    /// Builds a scored tree from the installed scores.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when a position has no candidates.
    pub fn propose_tree(&self, budget: TreeBudget) -> Result<Tree> {
        if self.scores.positions.is_empty() {
            return Err(EngineError::Config(
                "a tree needs at least one scored position".to_string(),
            ));
        }
        let mut levels: Vec<Vec<(u32, f32)>> = Vec::new();
        for (depth, position) in self.scores.positions.iter().enumerate() {
            if position.is_empty() {
                return Err(EngineError::Config(format!(
                    "block position {depth} has no candidates"
                )));
            }
            let mut sorted: Vec<(u32, f32)> = position.iter().copied().take(self.top_n).collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let previous = levels
                .last()
                .map_or(0.0, |level: &Vec<(u32, f32)>| level[0].1);
            let step = if depth == 0 {
                sorted
                    .iter()
                    .map(|&(token, probability)| (token, probability.max(1e-9).ln()))
                    .collect()
            } else {
                sorted
                    .iter()
                    .enumerate()
                    .map(|(rank, &(token, probability))| {
                        let transition = self
                            .scores
                            .transitions
                            .get(depth - 1)
                            .and_then(|from| from.first())
                            .and_then(|to| to.get(rank).copied())
                            .unwrap_or(probability);
                        (
                            token,
                            self.step_score(previous, rank + 1, probability, transition),
                        )
                    })
                    .collect()
            };
            levels.push(step);
        }
        Ok(Tree::build(&levels, budget))
    }

    /// The single most likely path, for a proposer that only returns paths.
    fn best_path(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for position in &self.scores.positions {
            let Some((_, &(token, _))) = position
                .iter()
                .enumerate()
                .take(self.top_n)
                .max_by(|a, b| a.1.1.total_cmp(&b.1.1).then(b.0.cmp(&a.0)))
            else {
                break;
            };
            out.push(token);
        }
        out
    }
}

impl Proposer for BlockProposer {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        let tokens = self.best_path();
        let tokens: Vec<u32> = tokens.into_iter().take(state.depth).collect();
        if tokens.is_empty() {
            return Vec::new();
        }
        vec![Draft {
            tokens,
            score: 1.0,
            source: DraftSource::Block,
        }]
    }
}

/// Turns a distribution into the `(token, probability)` list a block proposer
/// expects, keeping the `top_n` best.
#[must_use]
pub fn top_candidates(logits: &[f32], top_n: usize) -> Vec<(u32, f32)> {
    let probabilities = softmax(logits);
    let mut order: Vec<u32> = (0..probabilities.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        probabilities[b as usize]
            .total_cmp(&probabilities[a as usize])
            .then(a.cmp(&b))
    });
    order.truncate(top_n.max(1).min(order.len()));
    order
        .into_iter()
        .map(|token| (token, probabilities[token as usize]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_models::{ReferenceConfig, ReferenceModel};

    fn model() -> ReferenceModel {
        ReferenceModel::random(ReferenceConfig::tiny(), 256, 5).expect("model")
    }

    #[test]
    fn the_ngram_proposer_finds_a_repeated_suffix_and_backs_off() {
        let mut proposer = NgramProposer::new(3, 1, 4);
        proposer.observe(&[1, 2, 3, 4, 5, 6]);
        proposer.observe(&[1, 2, 3, 7, 8, 9]);
        // "1 2 3" was followed by 4 and by 7; the first continuation wins, and
        // then the chain continues from "2 3 4".
        let drafts = proposer.propose(&ProposalState {
            history: &[1, 2, 3],
            hidden: None,
            depth: 4,
        });
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].source, DraftSource::Ngram);
        assert_eq!(drafts[0].tokens[0], 4);

        // A window never seen back off to the shortest match that exists.
        proposer.observe(&[41, 42]);
        let drafts = proposer.propose(&ProposalState {
            history: &[41],
            hidden: None,
            depth: 2,
        });
        assert_eq!(drafts[0].tokens[0], 42);
    }

    #[test]
    fn the_ngram_proposer_is_bounded() {
        let mut proposer = NgramProposer::new(2, 1, 2).with_capacity(16);
        for end in 1..200u32 {
            proposer.observe(&[end, end + 1]);
        }
        assert!(proposer.entries() <= 16);
        assert!(proposer.entries() > 0);
    }

    #[test]
    fn the_draft_model_proposer_returns_its_own_greedy_continuation() {
        let mut proposer = DraftModelProposer::new(model(), 3);
        let history = [1u32, 4, 9];
        let drafts = proposer.propose(&ProposalState {
            history: &history,
            hidden: None,
            depth: 3,
        });
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].tokens.len(), 3);
        // It agrees with the model's own greedy answer.
        let expected = model().generate_greedy(&history, 3, None).expect("greedy");
        assert_eq!(drafts[0].tokens, expected);
        // Nothing was appended to the target: the draft model owns its state.
        assert_eq!(proposer.model().position(), history.len() + 3);
    }

    #[test]
    fn mtp_heads_are_validated_and_quantised_separately() {
        let layout = MtpLayout {
            depth: 2,
            hidden: 8,
            vocab: 16,
            bits: 4,
            // A group of 32 amortises the scale and bias to ~6 effective bits.
            group_size: 32,
        };
        assert!(layout.validate().is_ok());
        let weights: Vec<Vec<f32>> = (0..2)
            .map(|level| {
                (0..layout.vocab * layout.hidden)
                    .map(|index| (index + level) as f32 * 0.01)
                    .collect()
            })
            .collect();
        let head = MtpHead::new(layout, weights).expect("head");
        let f32_bytes = 2 * layout.vocab * layout.hidden * 4;
        assert!(head.bytes() < f32_bytes, "{} vs {f32_bytes}", head.bytes());
        assert!(head.effective_bits() > 4.0 && head.effective_bits() < 8.0);
        assert!(head.logits(2, &[0.0; 8]).is_err());
        assert!(head.logits(0, &[0.0; 7]).is_err());

        let bad = MtpLayout { depth: 4, ..layout };
        assert!(bad.validate().is_err());
        let mut proposer = MtpProposer::new(vec![head], MtpProposer::identity_roll()).expect("mtp");
        let hidden = vec![0.1f32; 8];
        let drafts = proposer.propose(&ProposalState {
            history: &[1],
            hidden: Some(&hidden),
            depth: 1,
        });
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].source, DraftSource::Mtp);
        // No hidden state means no draft, never a guess from nothing.
        assert_eq!(
            proposer
                .propose(&ProposalState {
                    history: &[1],
                    hidden: None,
                    depth: 1
                })
                .len(),
            0
        );
    }

    #[test]
    fn block_proposers_build_a_tree_and_rank_paths_by_variant() {
        let scores = BlockScores {
            positions: vec![
                vec![(10, 0.6), (11, 0.3)],
                vec![(20, 0.5), (21, 0.4)],
                vec![(30, 0.7), (31, 0.2)],
            ],
            transitions: vec![vec![vec![0.8, 0.2], vec![0.1, 0.9]]; 2],
        };
        for variant in [
            BlockVariant::DFlash,
            BlockVariant::DFlash2,
            BlockVariant::DSpark,
        ] {
            let proposer = BlockProposer::new(variant, 2, 0.5).expect("proposer");
            let mut with_scores = proposer.with_scores(scores.clone());
            let tree = with_scores
                .propose_tree(TreeBudget::new(8, 3))
                .expect("tree");
            assert!(!tree.nodes().is_empty(), "{variant:?}");
            // The root is the best token of the first position.
            assert_eq!(tree.nodes()[0].token, 10);
            let drafts = with_scores.propose(&ProposalState {
                history: &[],
                hidden: None,
                depth: 3,
            });
            assert_eq!(drafts[0].tokens, vec![10, 20, 30]);
        }
        assert!(BlockProposer::new(BlockVariant::DFlash, 0, 0.5).is_err());
        assert!(BlockProposer::new(BlockVariant::DFlash, 2, 1.5).is_err());
    }

    #[test]
    fn top_candidates_are_sorted_and_truncated() {
        let candidates = top_candidates(&[1.0, 3.0, 2.0, -1.0], 2);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].0, 1);
        assert_eq!(candidates[1].0, 2);
    }
}
