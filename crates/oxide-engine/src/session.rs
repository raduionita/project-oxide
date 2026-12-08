//! Streaming reference sessions.
//!
//! A session owns a model and a sampler and turns a prompt into a token
//! stream. The callback runs on the calling thread as each token is accepted,
//! so a frontend can print without buffering the whole continuation.

use oxide_models::{ReferenceError, ReferenceModel};

use crate::sampler::{SampleError, Sampler, SamplerConfig};

/// Anything that can abort a stream.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// The model rejected a token or ran out of context.
    #[error(transparent)]
    Model(#[from] ReferenceError),

    /// Sampling configuration or logits were invalid.
    #[error(transparent)]
    Sample(#[from] SampleError),
}

/// A model plus a sampler, driven one token at a time.
pub struct ReferenceSession {
    model: ReferenceModel,
    sampler: Sampler,
}

impl ReferenceSession {
    /// Pair a model with a sampling configuration.
    pub fn new(model: ReferenceModel, config: SamplerConfig) -> Result<Self, SessionError> {
        Ok(Self {
            model,
            sampler: Sampler::new(config)?,
        })
    }

    /// The underlying model.
    #[must_use]
    pub fn model(&self) -> &ReferenceModel {
        &self.model
    }

    /// Mutable access, for cache or checkpoint work.
    pub fn model_mut(&mut self) -> &mut ReferenceModel {
        &mut self.model
    }

    /// The sampler, e.g. to reseed between turns.
    #[must_use]
    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    /// Prefill `prompt`, then sample up to `max_tokens`, calling `emit` for
    /// every accepted token. Stops early on `eos`.
    pub fn stream(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: Option<u32>,
        emit: impl FnMut(u32),
    ) -> Result<Vec<u32>, SessionError> {
        self.stream_with(prompt, max_tokens, eos, None, |_| String::new(), emit)
    }

    /// Streaming with text stop sequences.
    ///
    /// `decode` turns a single token into text; the matcher sees every piece in
    /// order, so a stop string may straddle tokens. The token that completes the
    /// stop string is still emitted and included in the result: the frontend
    /// owns presentation and may trim it.
    pub fn stream_with(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: Option<u32>,
        mut stops: Option<&mut StopSequences>,
        decode: impl Fn(u32) -> String,
        mut emit: impl FnMut(u32),
    ) -> Result<Vec<u32>, SessionError> {
        if max_tokens == 0 {
            return Ok(Vec::new());
        }
        self.model.reset();
        let mut logits = self.model.prefill(prompt)?;
        let mut history = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let token = self.sampler.sample(&mut logits, &history)?;
            emit(token);
            generated.push(token);
            history.push(token);
            if eos == Some(token) || generated.len() == max_tokens {
                break;
            }
            if let Some(matcher) = stops.as_deref_mut()
                && matcher.observe(&decode(token))
            {
                break;
            }
            logits = self.model.forward(token)?;
        }
        Ok(generated)
    }
}

/// Text stop sequences, matched incrementally across token boundaries.
///
/// The matcher keeps only the longest possible partial suffix, so a stream of
/// millions of tokens costs `O(longest needle)` memory.
#[derive(Debug, Clone, Default)]
pub struct StopSequences {
    needles: Vec<String>,
    tail: String,
}

impl StopSequences {
    /// Build a matcher. Empty needles are ignored; duplicates collapse.
    #[must_use]
    pub fn new<I, S>(needles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut needles: Vec<String> = needles
            .into_iter()
            .map(Into::into)
            .filter(|needle| !needle.is_empty())
            .collect();
        needles.sort();
        needles.dedup();
        Self {
            needles,
            tail: String::new(),
        }
    }

    /// Whether any stop sequence is armed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.needles.is_empty()
    }

    /// Longest needle, in bytes.
    fn window(&self) -> usize {
        self.needles
            .iter()
            .map(String::len)
            .max()
            .unwrap_or_default()
    }

    /// Feed the next decoded piece; returns true once a stop sequence appears.
    pub fn observe(&mut self, piece: &str) -> bool {
        if self.needles.is_empty() || piece.is_empty() {
            return false;
        }
        self.tail.push_str(piece);
        // Keep only the suffix that could still begin a stop sequence. This is
        // done before the check so a hit does not retain the whole stream.
        let window = self.window();
        if self.tail.len() > window {
            let mut start = self.tail.len() - window;
            while !self.tail.is_char_boundary(start) {
                start += 1;
            }
            self.tail.drain(..start);
        }
        self.needles
            .iter()
            .any(|needle| self.tail.contains(needle.as_str()))
    }
}

#[cfg(test)]
#[cfg(test)]
mod tests {
    use super::*;
    use oxide_models::ReferenceConfig;

    fn session(seed: u64) -> ReferenceSession {
        let model = ReferenceModel::random(ReferenceConfig::tiny(), 64, seed).unwrap();
        ReferenceSession::new(
            model,
            SamplerConfig {
                seed,
                ..SamplerConfig::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn greedy_stream_is_deterministic() {
        let prompt = [1, 2, 3, 4];
        let first = session(7).stream(&prompt, 8, None, |_| {}).unwrap();
        let second = session(7).stream(&prompt, 8, None, |_| {}).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 8);
    }

    #[test]
    fn respects_max_tokens_and_eos() {
        let prompt = [1, 2, 3];
        let generated = session(9).stream(&prompt, 6, None, |_| {}).unwrap();
        assert_eq!(generated.len(), 6);

        let stop = generated[0];
        let with_eos = session(9).stream(&prompt, 6, Some(stop), |_| {}).unwrap();
        assert_eq!(with_eos, vec![stop]);
    }

    #[test]
    fn callback_sees_every_token_in_order() {
        let mut seen = Vec::new();
        let generated = session(3)
            .stream(&[5], 4, None, |token| seen.push(token))
            .unwrap();
        assert_eq!(seen, generated);
    }

    #[test]
    fn stop_sequence_ends_the_stream() {
        let mut matcher = StopSequences::new(["ab"]);
        assert!(!matcher.observe("xa"));
        assert!(matcher.observe("b"));

        let prompt = [1, 2, 3];
        let mut stops = StopSequences::new(["\u{7f}"]);
        let generated = session(4)
            .stream_with(
                &prompt,
                16,
                None,
                Some(&mut stops),
                |token| char::from_u32(token % 128).unwrap_or('.').to_string(),
                |_| {},
            )
            .unwrap();
        assert!(!generated.is_empty() && generated.len() <= 16);
    }

    #[test]
    fn stop_matcher_spans_tokens_and_keeps_short_tail() {
        let mut matcher = StopSequences::new(["END"]);
        assert!(!matcher.observe("hello E"));
        assert!(!matcher.observe("N"));
        assert!(matcher.observe("D"));
        assert!(matcher.tail.len() <= 3);

        let mut empty = StopSequences::new(Vec::<String>::new());
        assert!(empty.is_empty());
        assert!(!empty.observe("anything"));
    }

    #[test]
    fn zero_tokens_generates_nothing() {
        let generated = session(1).stream(&[1, 2], 0, None, |_| {}).unwrap();
        assert_eq!(generated, Vec::<u32>::new());
    }
}
