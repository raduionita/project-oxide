//! Reasoning detection, budget enforcement, and post-thinking KV policy.
//!
//! A reasoning model writes its scratch work between two markers and its answer
//! after. Serving that as one stream is wrong: clients render the two differently,
//! and a thinking block that never terminates would leak into the answer. This
//! module turns the decoded token stream into a sequence of
//! [`StreamChunk`]s tagged [`Section::Reasoning`] or [`Section::Content`], and
//! enforces a token budget by *forcing* the transition to content when the
//! allowance runs out.
//!
//! # Streaming, not buffering
//!
//! A marker can be split across tokens — the model may emit `<thi` then `nk>` —
//! so the splitter keeps a tail that might still become a marker and emits
//! everything before it. Nothing is emitted until it is unambiguously one section
//! or the other, which is what makes the output safe to forward immediately.
//!
//! # Budget in tokens
//!
//! [`ReasoningSplitter::push`] is called once per *decoded token*, so the token
//! count is the number of calls made while inside the block. The opening marker's
//! own token is counted, which means a budget of zero closes the block as soon as
//! it opens.

use crate::error::{EngineError, Result};

/// Which stream a chunk belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    /// Scratch work before the answer.
    Reasoning,
    /// The answer itself. Never contains reasoning text or markers.
    Content,
}

impl Section {
    /// Stable name for logs and JSON payloads.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::Content => "content",
        }
    }
}

/// A piece of decoded text, tagged with the stream it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamChunk {
    /// The section this text belongs to.
    pub section: Section,
    /// The text. Never empty: an empty span carries no information and is
    /// dropped rather than forwarded.
    pub text: String,
}

/// What happens to the cached reasoning tokens once thinking ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostThinking {
    /// Keep the reasoning tokens in the KV cache.
    ///
    /// Right for a multi-turn conversation that may refer back to its own
    /// scratch work, and the cheapest choice.
    Keep,
    /// Drop the reasoning tokens, keeping everything before the block.
    ///
    /// The prefix cache stays valid; the next request re-prefills only what was
    /// dropped.
    #[default]
    Prune,
    /// Drop the reasoning tokens and re-prefill from scratch.
    ///
    /// For models whose scratch work actively hurts later turns, or when the
    /// dropped span is large enough that a clean prefix is cheaper than the
    /// fragmented one.
    DropAndReprefill,
}

impl PostThinking {
    /// How many trailing tokens this policy removes after the block closes.
    #[must_use]
    pub fn drop_tokens(self, reasoning_tokens: usize) -> usize {
        match self {
            Self::Keep => 0,
            Self::Prune | Self::DropAndReprefill => reasoning_tokens,
        }
    }

    /// Whether the policy rewinds the whole cache instead of trimming a span.
    #[must_use]
    pub fn reprefills(self) -> bool {
        matches!(self, Self::DropAndReprefill)
    }
}

/// Markers and budget for one reasoning dialect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningConfig {
    /// Marker that opens the reasoning block.
    pub open: String,
    /// Marker that closes it.
    pub close: String,
    /// Maximum tokens of reasoning before the block is force-closed.
    pub budget: usize,
    /// What happens to the reasoning tokens afterwards.
    pub post_thinking: PostThinking,
}

impl Default for ReasoningConfig {
    fn default() -> Self {
        Self {
            open: "<think>".to_owned(),
            close: "</think>".to_owned(),
            budget: 4096,
            post_thinking: PostThinking::default(),
        }
    }
}

impl ReasoningConfig {
    /// Configuration with a fixed budget and the default markers.
    #[must_use]
    pub fn with_budget(budget: usize) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    /// # Errors
    /// Returns [`EngineError::Config`] when a marker is empty. An empty marker
    /// would match at every position and slice the stream into nonsense.
    pub fn validate(&self) -> Result<()> {
        if self.open.is_empty() || self.close.is_empty() {
            return Err(EngineError::Config(
                "reasoning markers must not be empty".to_owned(),
            ));
        }
        if self.open == self.close {
            return Err(EngineError::Config(
                "the reasoning markers must differ".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Where the splitter is in the turn.
///
/// A block opens and closes at most once; after that, a marker in the answer is
/// literal text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// No opening marker yet.
    Before,
    /// Inside the reasoning block.
    Inside,
    /// The block closed, naturally or by force.
    After,
}

/// Splits a decoded token stream into reasoning and content.
///
/// See the module docs for the streaming guarantees. The splitter is
/// single-use per turn: [`Self::finish`] flushes the tail and a new turn needs a
/// new splitter.
pub struct ReasoningSplitter {
    config: ReasoningConfig,
    /// Text held back because it may still become a marker.
    pending: String,
    phase: Phase,
    saw_open: bool,
    forced: bool,
    reasoning_tokens: usize,
}

impl ReasoningSplitter {
    /// Creates a splitter for one turn.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when [`ReasoningConfig::validate`] fails.
    pub fn new(config: ReasoningConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pending: String::new(),
            phase: Phase::Before,
            saw_open: false,
            forced: false,
            reasoning_tokens: 0,
        })
    }

    /// Creates a splitter for a turn whose prompt already opened the block.
    ///
    /// Chat templates that prefill `<|im_start|>assistant\n thinking` leave the
    /// opening marker in the prompt, so the first generated token is already
    /// inside reasoning and only the close marker will arrive.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when [`ReasoningConfig::validate`] fails.
    pub fn new_open(config: ReasoningConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pending: String::new(),
            phase: Phase::Inside,
            saw_open: true,
            forced: false,
            reasoning_tokens: 0,
        })
    }

    /// The configuration in force.
    #[must_use]
    pub fn config(&self) -> &ReasoningConfig {
        &self.config
    }

    /// Whether the stream is currently inside a reasoning block.
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        self.inside()
    }

    /// Internal form of [`Self::in_reasoning`], usable while mutating.
    fn inside(&self) -> bool {
        self.phase == Phase::Inside
    }

    /// Whether an opening marker was ever seen.
    #[must_use]
    pub fn saw_open(&self) -> bool {
        self.saw_open
    }

    /// Whether the budget, rather than the model, closed the block.
    #[must_use]
    pub fn forced(&self) -> bool {
        self.forced
    }

    /// Tokens spent inside the reasoning block, including its opening marker.
    #[must_use]
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Tokens this policy would strip from the cache after the turn.
    #[must_use]
    pub fn tokens_to_drop(&self) -> usize {
        self.config.post_thinking.drop_tokens(self.reasoning_tokens)
    }

    /// Feeds one decoded token and appends whatever became unambiguous.
    ///
    /// Returns `true` when this call force-closed the block by exhausting the
    /// budget. The close is a section transition, never text: a marker this
    /// module invented must not appear in the answer.
    pub fn push(&mut self, text: &str, out: &mut Vec<StreamChunk>) -> bool {
        // The budget is checked before the token is admitted, so a budget of N
        // really allows N tokens and no more. The token that arrives when the
        // allowance is gone becomes the first content token.
        let mut forced_now = false;
        if self.inside() && self.reasoning_tokens >= self.config.budget {
            let tail = std::mem::take(&mut self.pending);
            emit(out, Section::Reasoning, &tail);
            self.phase = Phase::After;
            self.forced = true;
            forced_now = true;
        }
        self.pending.push_str(text);
        loop {
            if self.inside() {
                if let Some(at) = self.pending.find(&self.config.close) {
                    let close_len = self.config.close.len();
                    emit(out, Section::Reasoning, &self.pending[..at]);
                    self.pending.drain(..at + close_len);
                    self.phase = Phase::After;
                    continue;
                }
                hold_partial(
                    out,
                    &mut self.pending,
                    &self.config.close,
                    Section::Reasoning,
                );
                break;
            }
            if self.phase == Phase::Before {
                if let Some(at) = self.pending.find(&self.config.open) {
                    let open_len = self.config.open.len();
                    emit(out, Section::Content, &self.pending[..at]);
                    self.pending.drain(..at + open_len);
                    self.phase = Phase::Inside;
                    self.saw_open = true;
                    continue;
                }
                hold_partial(out, &mut self.pending, &self.config.open, Section::Content);
                break;
            }
            // The block already closed: everything from here is content.
            let tail = std::mem::take(&mut self.pending);
            emit(out, Section::Content, &tail);
            break;
        }
        if self.inside() {
            self.reasoning_tokens += 1;
        }
        forced_now
    }

    /// Flushes whatever is still held back at the end of the turn.
    ///
    /// A block the model never closed is force-closed here, so a truncated
    /// response cannot leave the answer unwritten.
    ///
    /// Returns `true` when the flush had to force the close.
    pub fn finish(&mut self, out: &mut Vec<StreamChunk>) -> bool {
        if self.inside() {
            let tail = std::mem::take(&mut self.pending);
            emit(out, Section::Reasoning, &tail);
            self.phase = Phase::After;
            self.forced = true;
            return true;
        }
        let tail = std::mem::take(&mut self.pending);
        emit(out, Section::Content, &tail);
        false
    }

    /// Joins the reasoning text of a chunk list, for logging and for the
    /// encrypted round-trip.
    #[must_use]
    pub fn join(chunks: &[StreamChunk], section: Section) -> String {
        let mut text = String::new();
        for chunk in chunks.iter().filter(|chunk| chunk.section == section) {
            text.push_str(&chunk.text);
        }
        text
    }
}

/// Appends `text`, merging into the previous chunk when the section matches.
///
/// Merging keeps the chunk list proportional to the number of *transitions*
/// rather than the number of tokens, which is what a client wants to serialize.
fn emit(out: &mut Vec<StreamChunk>, section: Section, text: &str) {
    if text.is_empty() {
        return;
    }
    match out.last_mut() {
        Some(last) if last.section == section => last.text.push_str(text),
        _ => out.push(StreamChunk {
            section,
            text: text.to_owned(),
        }),
    }
}

/// Emits everything except the longest suffix that could still become `marker`.
fn hold_partial(out: &mut Vec<StreamChunk>, pending: &mut String, marker: &str, section: Section) {
    let keep = partial_marker_len(pending, marker);
    let split = pending.len() - keep;
    if split == 0 {
        return;
    }
    let text = pending[..split].to_owned();
    emit(out, section, &text);
    pending.drain(..split);
}

/// Length of the longest suffix of `pending` that is a proper prefix of
/// `marker`, ignoring cut points that would split a UTF-8 character.
fn partial_marker_len(pending: &str, marker: &str) -> usize {
    let longest = marker.len().saturating_sub(1).min(pending.len());
    for keep in (1..=longest).rev() {
        if marker.is_char_boundary(keep) && pending.ends_with(&marker[..keep]) {
            return keep;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ` thinking` with no leading space, so a test can spell it one token at a
    /// time. The default marker keeps the space models actually emit.
    fn plain() -> ReasoningConfig {
        ReasoningConfig {
            open: "<think>".to_owned(),
            close: "</think>".to_owned(),
            ..ReasoningConfig::default()
        }
    }

    fn split(config: ReasoningConfig, tokens: &[&str]) -> (Vec<StreamChunk>, bool) {
        let mut splitter = ReasoningSplitter::new(config).expect("splitter");
        let mut out = Vec::new();
        let mut forced = false;
        for token in tokens {
            forced |= splitter.push(token, &mut out);
        }
        forced |= splitter.finish(&mut out);
        (out, forced)
    }

    #[test]
    fn text_without_a_marker_is_all_content() {
        let (chunks, forced) = split(ReasoningConfig::default(), &["Hello", ", ", "world"]);
        assert!(!forced);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].section, Section::Content);
        assert_eq!(chunks[0].text, "Hello, world");
    }

    #[test]
    fn a_reasoning_block_splits_at_its_markers() {
        let (chunks, forced) = split(
            plain(),
            &["<thi", "nk>", " 1+1=2 ", "</thi", "nk>", "It is ", "2."],
        );
        assert!(!forced);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].section, Section::Reasoning);
        assert_eq!(chunks[0].text, " 1+1=2 ");
        assert_eq!(chunks[1].section, Section::Content);
        assert_eq!(chunks[1].text, "It is 2.");
        // The markers themselves belong to no stream.
        assert!(!chunks[1].text.contains("think"));
    }

    #[test]
    fn a_marker_held_back_across_tokens_never_leaks() {
        // Every prefix of the opening marker arrives on its own, so the
        // splitter has to hold a partial marker at every step.
        let tokens = [
            "<", "t", "h", "i", "n", "k", ">", "why", "<", "/", "think", ">", "42",
        ];
        let (chunks, forced) = split(plain(), &tokens);
        assert!(!forced);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].section, Section::Reasoning);
        assert_eq!(chunks[0].text, "why");
        assert_eq!(chunks[1].text, "42");
    }

    #[test]
    fn the_budget_force_closes_and_leaves_the_answer_intact() {
        let mut splitter = ReasoningSplitter::new(ReasoningConfig {
            budget: 3,
            ..plain()
        })
        .expect("splitter");
        let mut out = Vec::new();
        let mut forced = false;
        for token in ["<", "think>", " a", " b", " c", " d", " e"] {
            forced |= splitter.push(token, &mut out);
        }
        // Budget 3 is spent by the opening token plus " a" and " b"; the
        // next token is what pushes it over.
        assert!(forced, "the budget must have forced the close");
        assert!(splitter.forced());
        assert!(!splitter.in_reasoning());
        assert_eq!(splitter.reasoning_tokens(), 3);
        // Nothing after the close reached the reasoning stream.
        let reasoning = ReasoningSplitter::join(&out, Section::Reasoning);
        assert!(!reasoning.contains(" d"), "{reasoning:?}");
        // The answer starts at the token that exceeded the budget. No marker of
        // ours stands in front of it.
        let content = ReasoningSplitter::join(&out, Section::Content);
        assert!(
            !content.contains("<think>") && !content.contains("</think>"),
            "{content:?}"
        );
        assert_eq!(content, " c d e");
    }

    #[test]
    fn a_zero_budget_closes_the_block_immediately() {
        let (chunks, forced) = split(
            ReasoningConfig::with_budget(0),
            &["<think>", "hmm", "</think>", "yes"],
        );
        assert!(forced);
        let reasoning = ReasoningSplitter::join(&chunks, Section::Reasoning);
        assert!(reasoning.is_empty(), "{reasoning:?}");
        // The forced close is not text. The model's own marker arrives after the
        // block has closed, so it is literal content like any other.
        let content = ReasoningSplitter::join(&chunks, Section::Content);
        assert_eq!(content, "hmm</think>yes");
    }

    #[test]
    fn an_unterminated_block_is_closed_at_finish() {
        let mut splitter = ReasoningSplitter::new(ReasoningConfig::default()).expect("splitter");
        let mut out = Vec::new();
        assert!(!splitter.push("<think>", &mut out));
        assert!(!splitter.push(" still going", &mut out));
        assert!(splitter.in_reasoning());
        assert!(splitter.finish(&mut out));
        assert!(splitter.forced());
        assert_eq!(
            ReasoningSplitter::join(&out, Section::Reasoning),
            " still going"
        );
        // Closing is a transition, not text: an unterminated block yields no
        // answer, and inventing a marker would put words in the model's mouth.
        assert_eq!(ReasoningSplitter::join(&out, Section::Content), "");
    }

    #[test]
    fn a_second_open_marker_after_the_block_is_literal_content() {
        let (chunks, _) = split(
            ReasoningConfig::default(),
            &["<think>", "x", "</think>", "see <think>", " done"],
        );
        assert_eq!(ReasoningSplitter::join(&chunks, Section::Reasoning), "x");
        assert_eq!(
            ReasoningSplitter::join(&chunks, Section::Content),
            "see <think> done"
        );
    }

    #[test]
    fn text_before_the_block_is_content_not_reasoning() {
        let (chunks, _) = split(
            ReasoningConfig::default(),
            &["Sure. <think>", "hm", "</think>", " ok"],
        );
        assert_eq!(chunks[0].section, Section::Content);
        assert_eq!(chunks[0].text, "Sure. ");
        assert_eq!(chunks[1].section, Section::Reasoning);
    }

    #[test]
    fn post_thinking_policies_drop_the_right_span() {
        assert_eq!(PostThinking::Keep.drop_tokens(64), 0);
        assert_eq!(PostThinking::Prune.drop_tokens(64), 64);
        assert_eq!(PostThinking::DropAndReprefill.drop_tokens(64), 64);
        assert!(!PostThinking::Prune.reprefills());
        assert!(PostThinking::DropAndReprefill.reprefills());
        assert_eq!(PostThinking::default(), PostThinking::Prune);
    }

    #[test]
    fn an_invalid_marker_config_is_refused() {
        let mut config = ReasoningConfig::default();
        config.open.clear();
        assert!(ReasoningConfig::validate(&config).is_err());
        assert!(ReasoningSplitter::new(config).is_err());

        let mut config = ReasoningConfig::default();
        config.close = config.open.clone();
        assert!(ReasoningSplitter::new(config).is_err());
    }

    #[test]
    fn a_partial_marker_longer_than_the_text_is_still_found() {
        // The whole of "<think>" minus its last byte arrives first; the tail
        // buffer is exactly `marker.len() - 1`.
        let (chunks, _) = split(plain(), &["<think", ">", "body", "</think>", "done"]);
        assert_eq!(ReasoningSplitter::join(&chunks, Section::Reasoning), "body");
        assert_eq!(ReasoningSplitter::join(&chunks, Section::Content), "done");
    }

    #[test]
    fn multibyte_text_is_held_on_character_boundaries() {
        let (chunks, _) = split(
            plain(),
            &["héllo ", "<thi", "nk>", "réfléchir", "</think>", " voilà"],
        );
        assert_eq!(
            ReasoningSplitter::join(&chunks, Section::Reasoning),
            "réfléchir"
        );
        assert_eq!(
            ReasoningSplitter::join(&chunks, Section::Content),
            "héllo  voilà"
        );
    }
}
