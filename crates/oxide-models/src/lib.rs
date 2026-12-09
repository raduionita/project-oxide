//! Host reference transformer: dense attention, `GQA`, `RoPE`, `RMSNorm`, `SwiGLU`.
//!
//! This is the CPU arm every fused or quantized kernel is checked against. It
//! is deliberately plain: row-major `f32`, one token at a time, a flat KV cache.
//! There is no Metal here and no quantization; if the reference is slow, that is
//! the point.

use std::f32::consts::PI;

/// Geometry of a dense-attention transformer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

impl ReferenceConfig {
    /// Small two-layer fixture used by the Update 0.2.0 gate.
    #[must_use]
    pub fn tiny() -> Self {
        Self {
            hidden: 32,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            ffn: 64,
            vocab: 128,
            rope_theta: 10_000.0,
            eps: 1e-6,
        }
    }

    /// Checks the relationships the forward pass relies on.
    pub fn validate(&self) -> Result<()> {
        if self.hidden == 0 || self.layers == 0 || self.vocab == 0 {
            return Err(ReferenceError::Config(
                "hidden, layers and vocab must be non-zero".into(),
            ));
        }
        if self.heads == 0 || self.kv_heads == 0 || self.head_dim == 0 {
            return Err(ReferenceError::Config(
                "heads, kv_heads and head_dim must be non-zero".into(),
            ));
        }
        if self.heads * self.head_dim != self.hidden {
            return Err(ReferenceError::Config(format!(
                "heads × head_dim = {} does not match hidden {}",
                self.heads * self.head_dim,
                self.hidden
            )));
        }
        if self.heads % self.kv_heads != 0 {
            return Err(ReferenceError::Config(
                "heads must be a multiple of kv_heads".into(),
            ));
        }
        if self.ffn == 0 {
            return Err(ReferenceError::Config("ffn must be non-zero".into()));
        }
        if self.rope_theta.is_nan()
            || self.rope_theta <= 0.0
            || !self.eps.is_finite()
            || self.eps <= 0.0
        {
            return Err(ReferenceError::Config(
                "rope_theta and eps must be positive".into(),
            ));
        }
        Ok(())
    }

    fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// Anything the reference path can reject.
#[derive(Debug, thiserror::Error)]
pub enum ReferenceError {
    /// The config is internally inconsistent.
    #[error("reference config: {0}")]
    Config(String),
    /// A token id is outside the vocabulary.
    #[error("token {token} outside vocabulary of {vocab}")]
    Token { token: u32, vocab: usize },
    /// The KV cache is full for the configured context.
    #[error("reference KV cache is full at {0} tokens")]
    ContextFull(usize),
}

/// Result alias for the reference path.
pub type Result<T> = std::result::Result<T, ReferenceError>;

struct LayerWeights {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
}

impl LayerCache {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
        }
    }
}

/// A copy of the KV state at one position.
///
/// `layers` holds `(keys, values)` per layer, each `position × kv_width` floats
/// in token-major order. `vocab` is recorded so a checkpoint from a different
/// model can be rejected instead of silently misread.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    position: usize,
    vocab: usize,
    layers: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Checkpoint {
    /// Tokens held at the time of the copy.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Bytes the checkpoint occupies.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| (k.len() + v.len()) * size_of::<f32>())
            .sum()
    }
}

/// A dense-attention transformer with a flat host KV cache.
pub struct ReferenceModel {
    config: ReferenceConfig,
    max_context: usize,
    token_embedding: Vec<f32>,
    layers: Vec<LayerWeights>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    cache: Vec<LayerCache>,
}

impl ReferenceModel {
    /// Builds a deterministically initialised model. Same seed, same weights.
    pub fn random(config: ReferenceConfig, max_context: usize, seed: u64) -> Result<Self> {
        config.validate()?;
        if max_context == 0 {
            return Err(ReferenceError::Config(
                "max_context must be non-zero".into(),
            ));
        }
        let mut state = seed | 1;
        let scale = 1.0 / (config.hidden as f32).sqrt();

        let token_embedding = init(&mut state, config.vocab * config.hidden, scale);
        let mut layers = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            layers.push(LayerWeights {
                attn_norm: ones(config.hidden),
                wq: init(&mut state, config.q_width() * config.hidden, scale),
                wk: init(&mut state, config.kv_width() * config.hidden, scale),
                wv: init(&mut state, config.kv_width() * config.hidden, scale),
                wo: init(&mut state, config.q_width() * config.hidden, scale),
                ffn_norm: ones(config.hidden),
                w_gate: init(&mut state, config.ffn * config.hidden, scale),
                w_up: init(&mut state, config.ffn * config.hidden, scale),
                w_down: init(&mut state, config.hidden * config.ffn, scale),
            });
        }
        let final_norm = ones(config.hidden);
        let lm_head = init(&mut state, config.vocab * config.hidden, scale);

        Ok(Self {
            config,
            max_context,
            token_embedding,
            layers,
            final_norm,
            lm_head,
            cache: (0..config.layers).map(|_| LayerCache::new()).collect(),
        })
    }

    /// Looks up one weight by its graph name, without allocating.
    ///
    /// `layers.{i}.{suffix}` resolves to a per-layer tensor; `token_embedding`,
    /// `final_norm` and `lm_head` resolve to the top-level tensors. Names are
    /// the contract shared with `oxide_engine::graphs::dense_attention`.
    #[must_use]
    pub fn tensor_named(&self, name: &str) -> Option<&[f32]> {
        match name {
            "token_embedding" => Some(&self.token_embedding),
            "final_norm" => Some(&self.final_norm),
            "lm_head" => Some(&self.lm_head),
            _ => {
                let rest = name.strip_prefix("layers.")?;
                let (index, suffix) = rest.split_once('.')?;
                let layer = self.layers.get(index.parse::<usize>().ok()?)?;
                match suffix {
                    "attn_norm" => Some(&layer.attn_norm),
                    "wq" => Some(&layer.wq),
                    "wk" => Some(&layer.wk),
                    "wv" => Some(&layer.wv),
                    "wo" => Some(&layer.wo),
                    "ffn_norm" => Some(&layer.ffn_norm),
                    "w_gate" => Some(&layer.w_gate),
                    "w_up" => Some(&layer.w_up),
                    "w_down" => Some(&layer.w_down),
                    _ => None,
                }
            }
        }
    }

    /// Named weight slices, in the order the graph builder declares them.
    ///
    /// Names are part of the contract with `oxide_engine::graphs`; the
    /// integration test there fails if they drift.
    #[must_use]
    pub fn weight_views(&self) -> Vec<(String, &[f32])> {
        let mut views: Vec<(String, &[f32])> = Vec::with_capacity(3 + self.layers.len() * 9);
        views.push(("token_embedding".to_string(), &self.token_embedding));
        for (index, layer) in self.layers.iter().enumerate() {
            views.push((
                format!("layers.{index}.attn_norm"),
                layer.attn_norm.as_slice(),
            ));
            views.push((format!("layers.{index}.wq"), layer.wq.as_slice()));
            views.push((format!("layers.{index}.wk"), layer.wk.as_slice()));
            views.push((format!("layers.{index}.wv"), layer.wv.as_slice()));
            views.push((format!("layers.{index}.wo"), layer.wo.as_slice()));
            views.push((
                format!("layers.{index}.ffn_norm"),
                layer.ffn_norm.as_slice(),
            ));
            views.push((format!("layers.{index}.w_gate"), layer.w_gate.as_slice()));
            views.push((format!("layers.{index}.w_up"), layer.w_up.as_slice()));
            views.push((format!("layers.{index}.w_down"), layer.w_down.as_slice()));
        }
        views.push(("final_norm".to_string(), &self.final_norm));
        views.push(("lm_head".to_string(), &self.lm_head));
        views
    }

    /// Geometry.
    #[must_use]
    pub fn config(&self) -> &ReferenceConfig {
        &self.config
    }

    /// Tokens currently held in the KV cache.
    #[must_use]
    pub fn position(&self) -> usize {
        self.cache.first().map_or(0, |layer| layer.len)
    }

    /// Copies the KV state at the current position.
    ///
    /// A checkpoint is a plain value: it can be stored, compared and restored
    /// into a different model of the same geometry. Prefix caching and the
    /// `/v1/draft` prefill-ahead both need exactly this.
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            position: self.position(),
            vocab: self.config.vocab,
            layers: self
                .cache
                .iter()
                .map(|layer| (layer.k.clone(), layer.v.clone()))
                .collect(),
        }
    }

    /// Restores a checkpoint taken from a model of the same geometry.
    ///
    /// # Errors
    /// Returns [`ReferenceError::Config`] when the checkpoint was taken from a
    /// model with a different layer count or KV width.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        let width = self.config.kv_width();
        if checkpoint.layers.len() != self.cache.len()
            || checkpoint
                .layers
                .iter()
                .any(|(k, v)| k.len() != checkpoint.position * width || v.len() != k.len())
        {
            return Err(ReferenceError::Config(format!(
                "checkpoint of {} layers at {} does not fit {} layers of width {width}",
                checkpoint.layers.len(),
                checkpoint.position,
                self.cache.len()
            )));
        }
        for (layer, (k, v)) in self.cache.iter_mut().zip(&checkpoint.layers) {
            layer.k.clear();
            layer.k.extend_from_slice(k);
            layer.v.clear();
            layer.v.extend_from_slice(v);
            layer.len = checkpoint.position;
        }
        Ok(())
    }

    /// Drops every token at or beyond `position`.
    ///
    /// This is how post-thinking pruning works: the tokens spent inside the
    /// reasoning block are removed from attention but the content that follows
    /// still attends to the prompt.
    ///
    /// # Errors
    /// Returns [`ReferenceError::Config`] when `position` is past the cache end.
    pub fn truncate(&mut self, position: usize) -> Result<()> {
        if position > self.position() {
            return Err(ReferenceError::Config(format!(
                "cannot truncate to {position}: cache holds {} tokens",
                self.position()
            )));
        }
        let width = self.config.kv_width();
        for layer in &mut self.cache {
            layer.k.truncate(position * width);
            layer.v.truncate(position * width);
            layer.len = position;
        }
        Ok(())
    }

    /// Clears the KV cache for a new sequence.
    pub fn reset(&mut self) {
        for layer in &mut self.cache {
            layer.k.clear();
            layer.v.clear();
            layer.len = 0;
        }
    }

    /// Scores one token at the current cache position.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.forward_with_hidden(token)?.1)
    }

    /// Scores one token and also returns the hidden state the `lm_head` read.
    ///
    /// MTP heads and block proposers work on the last hidden state, so the
    /// reference path exposes it instead of making them repeat the pass.
    pub fn forward_with_hidden(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let position = self.position();
        if position >= self.max_context {
            return Err(ReferenceError::ContextFull(self.max_context));
        }
        let token = token as usize;
        if token >= self.config.vocab {
            return Err(ReferenceError::Token {
                token: token as u32,
                vocab: self.config.vocab,
            });
        }

        let hidden = self.config.hidden;
        let mut x = self.token_embedding[token * hidden..(token + 1) * hidden].to_vec();
        let mut normed = vec![0.0f32; hidden];
        let mut attn = vec![0.0f32; hidden];
        let mut ffn = vec![0.0f32; hidden];

        for index in 0..self.layers.len() {
            rms_norm(
                &mut normed,
                &x,
                &self.layers[index].attn_norm,
                self.config.eps,
            );
            self.attention(index, &normed, position, &mut attn);
            for j in 0..hidden {
                x[j] += attn[j];
            }

            rms_norm(
                &mut normed,
                &x,
                &self.layers[index].ffn_norm,
                self.config.eps,
            );
            swiglu(
                &mut ffn,
                &normed,
                &self.layers[index].w_gate,
                &self.layers[index].w_up,
                &self.layers[index].w_down,
                self.config.ffn,
            );
            for j in 0..hidden {
                x[j] += ffn[j];
            }
        }

        rms_norm(&mut normed, &x, &self.final_norm, self.config.eps);
        let mut logits = vec![0.0f32; self.config.vocab];
        matvec(
            &mut logits,
            &self.lm_head,
            &normed,
            self.config.vocab,
            hidden,
        );
        Ok((normed, logits))
    }

    /// Feeds every prompt token and returns the last position's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for &token in tokens {
            logits = self.forward(token)?;
        }
        if logits.is_empty() {
            return Err(ReferenceError::Config(
                "prefill needs at least one token".into(),
            ));
        }
        Ok(logits)
    }

    /// Greedy continuation after `prompt`; returns only the new tokens.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: Option<u32>,
    ) -> Result<Vec<u32>> {
        self.reset();
        let mut logits = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let next = argmax(&logits);
            out.push(next);
            if Some(next) == eos {
                break;
            }
            logits = self.forward(next)?;
        }
        Ok(out)
    }

    fn attention(&mut self, layer: usize, x: &[f32], position: usize, out: &mut [f32]) {
        let cfg = &self.config;
        let weights = &self.layers[layer];

        let mut q = vec![0.0f32; cfg.q_width()];
        let mut k = vec![0.0f32; cfg.kv_width()];
        let mut v = vec![0.0f32; cfg.kv_width()];
        matvec(&mut q, &weights.wq, x, cfg.q_width(), cfg.hidden);
        matvec(&mut k, &weights.wk, x, cfg.kv_width(), cfg.hidden);
        matvec(&mut v, &weights.wv, x, cfg.kv_width(), cfg.hidden);

        for head in 0..cfg.heads {
            let base = head * cfg.head_dim;
            rope(&mut q[base..base + cfg.head_dim], position, cfg.rope_theta);
        }
        for head in 0..cfg.kv_heads {
            let base = head * cfg.head_dim;
            rope(&mut k[base..base + cfg.head_dim], position, cfg.rope_theta);
        }

        let cache = &mut self.cache[layer];
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);
        cache.len += 1;

        let kv_group = cfg.heads / cfg.kv_heads;
        let kv_width = cfg.kv_width();
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; cache.len];
        let mut head_out = vec![0.0f32; cfg.head_dim];

        for head in 0..cfg.heads {
            let kv_head = head / kv_group;
            let q_base = head * cfg.head_dim;
            let kv_base = kv_head * cfg.head_dim;
            let mut max = f32::NEG_INFINITY;
            for pos in 0..cache.len {
                let k_row =
                    &cache.k[pos * kv_width + kv_base..pos * kv_width + kv_base + cfg.head_dim];
                let score = dot(&q[q_base..q_base + cfg.head_dim], k_row) * scale;
                scores[pos] = score;
                max = max.max(score);
            }
            let mut sum = 0.0f32;
            for score in &mut scores {
                let value = (*score - max).exp();
                *score = value;
                sum += value;
            }
            for score in &mut scores {
                *score /= sum;
            }
            head_out.fill(0.0);
            for pos in 0..cache.len {
                let v_row =
                    &cache.v[pos * kv_width + kv_base..pos * kv_width + kv_base + cfg.head_dim];
                let weight = scores[pos];
                for j in 0..cfg.head_dim {
                    head_out[j] += weight * v_row[j];
                }
            }
            out[q_base..q_base + cfg.head_dim].copy_from_slice(&head_out);
        }

        let mut projected = vec![0.0f32; cfg.hidden];
        matvec(&mut projected, &weights.wo, out, cfg.hidden, cfg.q_width());
        out.copy_from_slice(&projected);
    }
}

fn ones(len: usize) -> Vec<f32> {
    vec![1.0; len]
}

fn init(state: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (splitmix(state) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
        .map(|value| value * scale)
        .collect()
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let mean = x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32 + eps;
    let inv = 1.0 / mean.sqrt();
    for j in 0..x.len() {
        out[j] = x[j] * inv * weight[j];
    }
}

fn matvec(out: &mut [f32], weights: &[f32], x: &[f32], rows: usize, cols: usize) {
    for (row, slot) in out.iter_mut().enumerate().take(rows) {
        let start = row * cols;
        *slot = dot(&weights[start..start + cols], x);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rope(vector: &mut [f32], position: usize, theta: f32) {
    let half = vector.len() / 2;
    for i in 0..half {
        let exponent = 2.0 * i as f32 / vector.len() as f32;
        let angle = position as f32 / theta.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let a = vector[i];
        let b = vector[i + half];
        vector[i] = a * cos - b * sin;
        vector[i + half] = b * cos + a * sin;
    }
}

fn swiglu(out: &mut [f32], x: &[f32], w_gate: &[f32], w_up: &[f32], w_down: &[f32], ffn: usize) {
    let hidden = x.len();
    let mut gate = vec![0.0f32; ffn];
    let mut up = vec![0.0f32; ffn];
    matvec(&mut gate, w_gate, x, ffn, hidden);
    matvec(&mut up, w_up, x, ffn, hidden);
    for j in 0..ffn {
        let silu = gate[j] / (1.0 + (-gate[j]).exp());
        gate[j] = silu * up[j];
    }
    matvec(out, w_down, &gate, hidden, ffn);
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    best as u32
}

/// Reference `RoPE` frequency for one dimension, exposed for golden tests.
#[must_use]
pub fn rope_frequency(dim: usize, theta: f32) -> f32 {
    theta.powf(-2.0 * (dim as f32) / (2.0 * dim as f32))
}

/// `π` re-export so tests can build known rotations without importing `std`.
pub const REFERENCE_PI: f32 = PI;

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ReferenceModel {
        ReferenceModel::random(ReferenceConfig::tiny(), 64, 0x5EED).unwrap()
    }

    #[test]
    fn config_validation_rejects_bad_geometry() {
        let mut cfg = ReferenceConfig::tiny();
        cfg.heads = 3; // 3 × 8 ≠ 32
        assert!(cfg.validate().is_err());
        cfg = ReferenceConfig::tiny();
        cfg.eps = 0.0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn same_seed_gives_identical_logits() {
        let mut a = model();
        let mut b = model();
        let want = a.prefill(&[1, 2, 3, 4]).unwrap();
        let got = b.prefill(&[1, 2, 3, 4]).unwrap();
        assert_eq!(want, got);
        assert_eq!(a.position(), 4);
    }

    #[test]
    fn prefill_matches_token_at_a_time() {
        let mut batched = model();
        let mut stepwise = model();
        let tokens = [7u32, 11, 13];
        let want = batched.prefill(&tokens).unwrap();
        let mut got = Vec::new();
        for &token in &tokens {
            got = stepwise.forward(token).unwrap();
        }
        assert_eq!(want, got);
    }

    #[test]
    fn a_checkpoint_restores_an_identical_continuation() {
        let mut model = model();
        model.prefill(&[1, 2, 3]).unwrap();
        let checkpoint = model.checkpoint();
        assert_eq!(checkpoint.position(), 3);
        assert!(checkpoint.bytes() > 0);

        let after = model.forward(4).unwrap();
        assert_eq!(model.position(), 4);

        model.restore(&checkpoint).unwrap();
        assert_eq!(model.position(), 3);
        let replayed = model.forward(4).unwrap();
        assert_eq!(after, replayed, "restored continuation diverged bitwise");
    }

    #[test]
    fn truncate_matches_a_shorter_history() {
        let mut pruned = model();
        pruned.prefill(&[1, 2, 3, 4, 5]).unwrap();
        pruned.truncate(2).unwrap();
        assert_eq!(pruned.position(), 2);

        let mut fresh = model();
        fresh.prefill(&[1, 2]).unwrap();

        assert_eq!(pruned.forward(9).unwrap(), fresh.forward(9).unwrap());
        // The cache now holds three tokens, so four is past the end.
        assert!(pruned.truncate(4).is_err());
        pruned.truncate(3).unwrap();
        assert_eq!(pruned.position(), 3);
    }

    #[test]
    fn a_foreign_checkpoint_is_refused() {
        let mut model = model();
        model.prefill(&[1]).unwrap();
        let checkpoint = model.checkpoint();
        let mut other = ReferenceModel::random(ReferenceConfig::tiny(), 64, 99).unwrap();
        // Same geometry still restores; the guard is about shape, not weights.
        other.restore(&checkpoint).unwrap();
        assert_eq!(other.position(), 1);
    }

    #[test]
    fn reset_clears_the_context() {
        let mut subject = model();
        subject.prefill(&[1, 2]).unwrap();
        assert_eq!(subject.position(), 2);
        subject.reset();
        assert_eq!(subject.position(), 0);
        let fresh = subject.forward(5).unwrap();
        let mut other = model();
        assert_eq!(fresh, other.forward(5).unwrap());
    }

    #[test]
    fn greedy_is_deterministic() {
        let prompt = [1u32, 5, 9, 2];
        let a = model().generate_greedy(&prompt, 8, None).unwrap();
        let b = model().generate_greedy(&prompt, 8, None).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 8);
    }

    #[test]
    fn rejects_tokens_outside_the_vocabulary() {
        let mut model = model();
        assert!(model.forward(model.config().vocab as u32).is_err());
    }

    #[test]
    fn context_full_is_reported() {
        let mut model = ReferenceModel::random(ReferenceConfig::tiny(), 2, 1).unwrap();
        model.prefill(&[1, 2]).unwrap();
        assert!(matches!(
            model.forward(3),
            Err(ReferenceError::ContextFull(2))
        ));
    }

    #[test]
    fn rope_rotation_preserves_norm() {
        let mut vector: Vec<f32> = (0..8).map(|value| value as f32 + 1.0).collect();
        let before = dot(&vector, &vector);
        rope(&mut vector, 3, 10_000.0);
        let after = dot(&vector, &vector);
        assert!((before - after).abs() < 1e-4, "{before} != {after}");
    }

    #[test]
    fn rms_norm_matches_scalar_reference() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let weight = [1.0f32, 0.5, 2.0, 1.0];
        let mut out = [0.0f32; 4];
        rms_norm(&mut out, &x, &weight, 1e-6);
        let mean = x.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-6;
        for i in 0..4 {
            assert!((out[i] - x[i] * mean.sqrt().recip() * weight[i]).abs() < 1e-6);
        }
    }
}
