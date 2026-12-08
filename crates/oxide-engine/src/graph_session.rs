//! Graph-backed streaming session.
//!
//! Where [`crate::session::ReferenceSession`] calls the reference transformer
//! method by method, this session runs the same model as a [`crate::graph::Graph`]
//! through the [`crate::executor::Executor`]. It is the path `oxide run
//! --reference-demo` takes, so the shipped artifact exercises the IR, the
//! schedule and the CPU kernels rather than a shortcut.

use std::time::Instant;

use oxide_models::{ReferenceConfig, ReferenceModel};

use crate::executor::{DenseCache, ExecError, Executor, ModelWeights};
use crate::graph::GraphError;
use crate::graphs::dense_attention;
use crate::sampler::{SampleError, Sampler, SamplerConfig};
use crate::session::StopSequences;

/// Why a graph session could not start or continue.
#[derive(Debug, thiserror::Error)]
pub enum GraphSessionError {
    /// The model geometry was rejected.
    #[error(transparent)]
    Model(#[from] oxide_models::ReferenceError),

    /// The graph did not validate.
    #[error(transparent)]
    Graph(#[from] GraphError),

    /// A step failed inside the executor.
    #[error(transparent)]
    Exec(#[from] ExecError),

    /// Sampling failed.
    #[error(transparent)]
    Sample(#[from] SampleError),
}

/// Result alias for graph sessions.
pub type Result<T> = std::result::Result<T, GraphSessionError>;

/// A reference model executed as a graph.
pub struct GraphSession {
    model: ReferenceModel,
    executor: Executor,
    cache: DenseCache,
    sampler: Sampler,
}

impl GraphSession {
    /// Builds a model, its graph and the KV cache.
    ///
    /// # Errors
    /// Returns [`GraphSessionError`] when the geometry is invalid, the graph
    /// does not validate, or the sampler config is rejected.
    pub fn new(
        config: ReferenceConfig,
        max_context: usize,
        seed: u64,
        sampler: SamplerConfig,
    ) -> Result<Self> {
        let model = ReferenceModel::random(config, max_context, seed)?;
        let executor = Executor::new(dense_attention(&config))?;
        let cache = DenseCache::new(
            config.layers,
            config.kv_heads * config.head_dim,
            max_context,
        );
        Ok(Self {
            model,
            executor,
            cache,
            sampler: Sampler::new(sampler)?,
        })
    }

    /// Arena length the schedule needed, in `f32` elements.
    #[must_use]
    pub fn arena_len(&self) -> usize {
        self.executor.arena_len()
    }

    /// Naive scratch total the arena replaced, in `f32` elements.
    #[must_use]
    pub fn scratch_naive_len(&self) -> usize {
        self.executor.graph().scratch_naive_len()
    }

    /// Number of nodes in the scheduled graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.executor.schedule().order.len()
    }

    /// Clears the KV cache.
    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Scores one token, advancing the cache.
    ///
    /// # Errors
    /// Returns [`GraphSessionError::Exec`] when a weight is missing, a kernel
    /// rejects its operands, or the cache is full.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let weights = ModelWeights(&self.model);
        Ok(self.executor.execute(&weights, token, &mut self.cache)?)
    }

    /// Reseeds the sampler, e.g. between turns.
    pub fn reseed(&mut self, seed: u64) {
        self.sampler.reseed(seed);
    }

    /// Prefill `prompt`, then sample up to `max_tokens`, calling `emit` per
    /// token. Stops early on `eos`, a decoded stop sequence, or `max_tokens`.
    ///
    /// # Errors
    /// Returns [`GraphSessionError`] when a step or a sample fails.
    pub fn stream(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: Option<u32>,
        stops: Option<&mut StopSequences>,
        emit: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        Ok(self
            .stream_with_timing(prompt, max_tokens, eos, stops, emit)?
            .0)
    }

    /// Same as [`Self::stream`], with the spans needed for generation stats.
    ///
    /// # Errors
    /// Returns [`GraphSessionError`] when a step or a sample fails.
    pub fn stream_with_timing(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: Option<u32>,
        mut stops: Option<&mut StopSequences>,
        mut emit: impl FnMut(u32),
    ) -> Result<(Vec<u32>, crate::stats::PhaseTimings)> {
        if max_tokens == 0 || prompt.is_empty() {
            return Ok((Vec::new(), crate::stats::PhaseTimings::default()));
        }
        let started = Instant::now();
        self.reset();
        let mut logits = Vec::new();
        for &token in prompt {
            logits = self.step(token)?;
        }
        let prefill = started.elapsed();
        let mut first_token_at = None;
        let mut history = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let token = self.sampler.sample(&mut logits, &history)?;
            first_token_at.get_or_insert_with(Instant::now);
            emit(token);
            generated.push(token);
            history.push(token);
            let stop = stops
                .as_deref_mut()
                .is_some_and(|matcher| matcher.observe(&token_text(token)));
            if eos == Some(token) || stop || generated.len() == max_tokens {
                break;
            }
            logits = self.step(token)?;
        }
        let total = started.elapsed();
        let first = first_token_at.unwrap_or(started + total);
        let timings = crate::stats::PhaseTimings {
            prefill,
            decode: first.elapsed(),
            ttft: first - started,
            total,
            prefill_tokens: prompt.len(),
        };
        Ok((generated, timings))
    }
}

/// Stop matching for the graph session without a tokenizer: the demo vocabulary
/// is the 7-bit printable range, so one token is one character.
fn token_text(token: u32) -> String {
    let byte = (token & 0x7f) as u8;
    if (0x20..0x7f).contains(&byte) {
        (byte as char).to_string()
    } else {
        ".".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(seed: u64) -> GraphSession {
        GraphSession::new(
            ReferenceConfig::tiny(),
            32,
            seed,
            SamplerConfig {
                seed,
                ..SamplerConfig::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn schedule_is_reported() {
        let session = session(1);
        assert!(session.node_count() > 10);
        assert!(session.arena_len() <= session.scratch_naive_len());
    }

    #[test]
    fn greedy_stream_is_deterministic() {
        let prompt = [3u32, 9, 21];
        let first = session(11).stream(&prompt, 8, None, None, |_| {}).unwrap();
        let second = session(11).stream(&prompt, 8, None, None, |_| {}).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 8);
    }

    #[test]
    fn stop_sequence_ends_the_stream() {
        let prompt = [4u32, 8];
        let generated = session(5).stream(&prompt, 12, None, None, |_| {}).unwrap();
        assert!(generated.len() >= 3);
        let needle = token_text(generated[2]);
        let mut matcher = StopSequences::new([needle]);
        let stopped = session(5)
            .stream(&prompt, 12, None, Some(&mut matcher), |_| {})
            .unwrap();
        assert!(
            stopped.len() <= 3,
            "stop should fire by the third token, got {}",
            stopped.len()
        );
    }

    #[test]
    fn zero_tokens_or_empty_prompt_generates_nothing() {
        assert_eq!(
            session(1).stream(&[1, 2], 0, None, None, |_| {}).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(
            session(1).stream(&[], 4, None, None, |_| {}).unwrap(),
            Vec::<u32>::new()
        );
    }
}
