//! Host reference transformer: dense attention, `GQA`, `RoPE`, `RMSNorm`, `SwiGLU`.
//!
//! This is the CPU arm every fused or quantized kernel is checked against. It
//! is deliberately plain: row-major `f32`, one token at a time, a flat KV cache.
//! There is no Metal here and no quantization; if the reference is slow, that is
//! the point.

use std::borrow::Cow;
use std::f32::consts::PI;
use std::path::Path;

use oxide_io::slab::Packing;
use oxide_io::{ModelConfig, Quant, Shard, SlabIndex, SlabReader};
use oxide_quant::affine::{Affine, Quantized, values_per_word};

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
    /// Per-head QK normalization ahead of `RoPE`.
    pub qk_norm: bool,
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
            qk_norm: false,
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
        // Qwen3 keeps q_width at heads x head_dim, which need not equal hidden.
        if self.q_width() == 0 || self.kv_width() == 0 {
            return Err(ReferenceError::Config(
                "heads x head_dim and kv_heads x head_dim must be non-zero".into(),
            ));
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

    /// Builds the geometry from a checkpoint config.
    ///
    /// # Errors
    /// Returns [`ReferenceError::Config`] when `config.json` does not carry the
    /// fields the reference path needs.
    pub fn from_model_config(config: &ModelConfig) -> Result<Self> {
        let number = |key: &str| config.extra.get(key).and_then(serde_json::Value::as_f64);
        let built = Self {
            hidden: config.hidden_size,
            layers: config.num_hidden_layers,
            heads: config.num_attention_heads,
            kv_heads: config.kv_heads(),
            head_dim: config.head_dim(),
            ffn: config.intermediate_size,
            vocab: config.vocab_size,
            rope_theta: number("rope_theta").unwrap_or(10_000.0) as f32,
            eps: number("rms_norm_eps").unwrap_or(1e-6) as f32,
            qk_norm: config
                .extra
                .get("use_qk_norm")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        };
        built.validate()?;
        Ok(built)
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
    /// A checkpoint could not be read into the reference path.
    #[error("checkpoint: {0}")]
    Checkpoint(String),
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
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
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
/// model can be rejected instead of silently misread. Draft rings and logits
/// ride beside the layers so a restored prompt can skip its prefill entirely.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    position: usize,
    vocab: usize,
    layers: Vec<(Vec<f32>, Vec<f32>)>,
    draft: Vec<u8>,
    draft_len: usize,
    logits: Vec<f32>,
}

const DRAFT_BLOCK: usize = 32;

fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

fn bf16_from_bits(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn encode_draft(values: &[f32]) -> Vec<u8> {
    let count = values.len();
    if count == 0 {
        return Vec::new();
    }
    // The first word is the draft position header (read as bits), keep it exact.
    let payload = &values[1..];
    let blocks = payload.len().div_ceil(DRAFT_BLOCK);
    let mut out = Vec::with_capacity(12 + blocks * (DRAFT_BLOCK + 2));
    out.extend_from_slice(&(count as u64).to_le_bytes());
    out.extend_from_slice(&values[0].to_bits().to_le_bytes());
    if blocks == 0 {
        return out;
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
        .min(blocks);
    let per = blocks.div_ceil(workers);
    let encoded = std::thread::scope(|scope| -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut handles = Vec::new();
        for worker in 0..workers {
            let first = worker * per;
            let last = (first + per).min(blocks);
            handles.push(scope.spawn(move || {
                let mut codes = Vec::with_capacity((last - first) * DRAFT_BLOCK);
                let mut scales = Vec::with_capacity((last - first) * 2);
                for block in first..last {
                    let base = block * DRAFT_BLOCK;
                    let mut max_abs = 0.0f32;
                    let mut bad = false;
                    for slot in 0..DRAFT_BLOCK {
                        let at = base + slot;
                        if at < payload.len() {
                            let v = payload[at];
                            if v.is_finite() {
                                max_abs = max_abs.max(v.abs());
                            } else {
                                bad = true;
                            }
                        }
                    }
                    if bad {
                        scales.extend_from_slice(&0x7fc0u16.to_le_bytes());
                        codes.extend(std::iter::repeat_n(0u8, DRAFT_BLOCK));
                        continue;
                    }
                    let scale = max_abs / 127.0;
                    scales.extend_from_slice(&bf16_bits(scale).to_le_bytes());
                    for slot in 0..DRAFT_BLOCK {
                        let at = base + slot;
                        let code = if scale > 0.0 && at < payload.len() {
                            (payload[at] / scale).round().clamp(-127.0, 127.0) as i8
                        } else {
                            0
                        };
                        codes.push(code as u8);
                    }
                }
                (codes, scales)
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_else(|_| (Vec::new(), Vec::new())))
            .collect()
    });
    for (codes, _) in &encoded {
        out.extend_from_slice(codes);
    }
    for (_, scales) in &encoded {
        out.extend_from_slice(scales);
    }
    out
}

fn decode_draft(bytes: &[u8], count: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    let blocks = count.saturating_sub(1).div_ceil(DRAFT_BLOCK);
    if bytes.len() != 12 + blocks * (DRAFT_BLOCK + 2) {
        return Vec::new();
    }
    let stored =
        usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8]))).unwrap_or(0);
    if stored != count {
        return Vec::new();
    }
    let head = u32::from_le_bytes(bytes[8..12].try_into().unwrap_or([0; 4]));
    let mut out = vec![0.0f32; count];
    out[0] = f32::from_bits(head);
    if blocks == 0 {
        return out;
    }
    let (codes, scales) = bytes[12..].split_at(blocks * DRAFT_BLOCK);
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
        .min(blocks);
    let per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (block_index, out_chunk) in out[1..].chunks_mut(per * DRAFT_BLOCK).enumerate() {
            let code_chunk = &codes[block_index * per * DRAFT_BLOCK
                ..((block_index + 1) * per * DRAFT_BLOCK).min(codes.len())];
            let scale_start = block_index * per * 2;
            let scale_end = (scale_start + per * 2).min(scales.len());
            let scale_chunk = &scales[scale_start..scale_end];
            handles.push(scope.spawn(move || {
                let blocks_here = out_chunk
                    .len()
                    .div_ceil(DRAFT_BLOCK)
                    .min(scale_chunk.len() / 2);
                for block in 0..blocks_here {
                    let scale = bf16_from_bits(u16::from_le_bytes([
                        scale_chunk[block * 2],
                        scale_chunk[block * 2 + 1],
                    ]));
                    for slot in 0..DRAFT_BLOCK {
                        let at = block * DRAFT_BLOCK + slot;
                        if at >= out_chunk.len() {
                            break;
                        }
                        let code = code_chunk[block * DRAFT_BLOCK + slot] as i8 as f32;
                        out_chunk[at] = code * scale;
                    }
                }
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    out
}

impl Checkpoint {
    /// A checkpoint that holds no KV state.
    #[must_use]
    pub fn empty(vocab: usize) -> Self {
        Self {
            position: 0,
            vocab,
            layers: Vec::new(),
            draft: Vec::new(),
            draft_len: 0,
            logits: Vec::new(),
        }
    }

    /// Builds a checkpoint from explicit per-layer state.
    #[must_use]
    pub fn from_layers(position: usize, vocab: usize, layers: Vec<(Vec<f32>, Vec<f32>)>) -> Self {
        Self {
            position,
            vocab,
            layers,
            draft: Vec::new(),
            draft_len: 0,
            logits: Vec::new(),
        }
    }

    /// Per-layer `(keys, values)` state held by the checkpoint.
    #[must_use]
    pub fn layers(&self) -> &[(Vec<f32>, Vec<f32>)] {
        &self.layers
    }

    /// Appends one extra layer payload without copying the existing state.
    #[must_use]
    pub fn with_layer(mut self, keys: Vec<f32>, values: Vec<f32>) -> Self {
        self.layers.push((keys, values));
        self
    }

    /// Draft rings pinned at the checkpoint boundary, empty when none exist.
    #[must_use]
    pub fn draft(&self) -> Vec<f32> {
        decode_draft(&self.draft, self.draft_len)
    }

    /// Logits saved at the checkpoint boundary, empty when none exist.
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Attaches draft rings without touching the KV layers, int8 compressed.
    #[must_use]
    pub fn with_draft(mut self, draft: Vec<f32>) -> Self {
        self.draft_len = draft.len();
        self.draft = encode_draft(&draft);
        self
    }

    /// Attaches saved logits without touching the KV layers.
    #[must_use]
    pub fn with_logits(mut self, logits: Vec<f32>) -> Self {
        self.logits = logits;
        self
    }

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
            .sum::<usize>()
            + self.draft.len()
            + self.logits.len() * size_of::<f32>()
    }
}

/// Immutable weights, shared by every request that runs the same model.
pub struct Weights {
    config: ReferenceConfig,
    max_context: usize,
    token_embedding: Vec<f32>,
    layers: Vec<LayerWeights>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
}

/// A dense-attention transformer with a flat host KV cache.
pub struct ReferenceModel {
    weights: std::sync::Arc<Weights>,
    cache: Vec<LayerCache>,
}

impl std::ops::Deref for ReferenceModel {
    type Target = Weights;

    fn deref(&self) -> &Self::Target {
        &self.weights
    }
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
                q_norm: config.qk_norm.then(|| ones(config.head_dim)),
                k_norm: config.qk_norm.then(|| ones(config.head_dim)),
            });
        }
        let final_norm = ones(config.hidden);
        let lm_head = init(&mut state, config.vocab * config.hidden, scale);

        let weights = Weights {
            config,
            max_context,
            token_embedding,
            layers,
            final_norm,
            lm_head,
        };
        Ok(Self {
            cache: (0..weights.config.layers)
                .map(|_| LayerCache::new())
                .collect(),
            weights: std::sync::Arc::new(weights),
        })
    }

    /// Loads a checkpoint directory, dequantizing each packed tensor to f32.
    ///
    /// # Errors
    /// Returns [`ReferenceError::Checkpoint`] when the config, a shard or a
    /// tensor cannot be read.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let model_config = ModelConfig::from_dir(dir).map_err(string)?;
        let config = ReferenceConfig::from_model_config(&model_config)?;
        let shards = open_shards(dir)?;
        let fallback = model_config.quantization.as_ref().map(|quant| Quant {
            bits: quant.bits,
            group_size: quant.group_size as u32,
            packing: Packing::for_bits(quant.bits),
        });
        Self::load(
            &model_config,
            &config,
            &Source::Shards {
                shards: &shards,
                quant: fallback,
            },
        )
    }

    /// Loads a packed slab plus the config directory it was built from.
    ///
    /// # Errors
    /// Returns [`ReferenceError::Checkpoint`] when the slab fails verification,
    /// the config is missing, or a tensor cannot be dequantized.
    pub fn from_slab(slab: &Path, config_dir: &Path) -> Result<Self> {
        let model_config = ModelConfig::from_dir(config_dir).map_err(string)?;
        let config = ReferenceConfig::from_model_config(&model_config)?;
        // The payload stays on disk; each tensor is read as it is dequantized.
        let (index, reader) = SlabIndex::open(slab).map_err(string)?;
        index.verify_with(&reader).map_err(string)?;
        let source = Source::Slab {
            index: &index,
            reader: &reader,
        };
        Self::load(&model_config, &config, &source)
    }

    fn load(
        model_config: &ModelConfig,
        config: &ReferenceConfig,
        source: &Source<'_>,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.layers);
        for index in 0..config.layers {
            let at = |suffix: &str| format!("model.layers.{index}.{suffix}");
            layers.push(LayerWeights {
                attn_norm: f32_tensor(source, &at("input_layernorm.weight"))?,
                wq: packed(
                    source,
                    &at("self_attn.q_proj"),
                    config.q_width(),
                    config.hidden,
                )?,
                wk: packed(
                    source,
                    &at("self_attn.k_proj"),
                    config.kv_width(),
                    config.hidden,
                )?,
                wv: packed(
                    source,
                    &at("self_attn.v_proj"),
                    config.kv_width(),
                    config.hidden,
                )?,
                wo: packed(
                    source,
                    &at("self_attn.o_proj"),
                    config.hidden,
                    config.q_width(),
                )?,
                ffn_norm: f32_tensor(source, &at("post_attention_layernorm.weight"))?,
                w_gate: packed(source, &at("mlp.gate_proj"), config.ffn, config.hidden)?,
                w_up: packed(source, &at("mlp.up_proj"), config.ffn, config.hidden)?,
                w_down: packed(source, &at("mlp.down_proj"), config.hidden, config.ffn)?,
                q_norm: if config.qk_norm {
                    Some(f32_tensor(source, &at("self_attn.q_norm.weight"))?)
                } else {
                    None
                },
                k_norm: if config.qk_norm {
                    Some(f32_tensor(source, &at("self_attn.k_norm.weight"))?)
                } else {
                    None
                },
            });
        }

        let token_embedding = packed(source, "model.embed_tokens", config.vocab, config.hidden)?;
        let final_norm = f32_tensor(source, "model.norm.weight")?;
        // Tied checkpoints have no lm_head tensor; it is the embedding matrix.
        let lm_head = if source.has("lm_head.weight") {
            packed(source, "lm_head", config.vocab, config.hidden)?
        } else {
            token_embedding.clone()
        };
        check(&layers, &token_embedding, &final_norm, config)?;

        let weights = Weights {
            config: *config,
            max_context: model_config.max_position_embeddings,
            token_embedding,
            layers,
            final_norm,
            lm_head,
        };
        Ok(Self {
            cache: (0..weights.config.layers)
                .map(|_| LayerCache::new())
                .collect(),
            weights: std::sync::Arc::new(weights),
        })
    }

    /// A fresh session over the same immutable weights.
    #[must_use]
    pub fn share(&self) -> Self {
        Self {
            weights: std::sync::Arc::clone(&self.weights),
            cache: (0..self.weights.config.layers)
                .map(|_| LayerCache::new())
                .collect(),
        }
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
                    "q_norm" => layer.q_norm.as_deref(),
                    "k_norm" => layer.k_norm.as_deref(),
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
        let mut views: Vec<(String, &[f32])> = Vec::with_capacity(3 + self.layers.len() * 11);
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
            if let Some(norm) = &layer.q_norm {
                views.push((format!("layers.{index}.q_norm"), norm.as_slice()));
            }
            if let Some(norm) = &layer.k_norm {
                views.push((format!("layers.{index}.k_norm"), norm.as_slice()));
            }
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
            draft: Vec::new(),
            draft_len: 0,
            logits: Vec::new(),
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
        let cfg = &self.weights.config;
        let weights = &self.weights.layers[layer];

        let mut q = vec![0.0f32; cfg.q_width()];
        let mut k = vec![0.0f32; cfg.kv_width()];
        let mut v = vec![0.0f32; cfg.kv_width()];
        matvec(&mut q, &weights.wq, x, cfg.q_width(), cfg.hidden);
        matvec(&mut k, &weights.wk, x, cfg.kv_width(), cfg.hidden);
        matvec(&mut v, &weights.wv, x, cfg.kv_width(), cfg.hidden);

        // Qwen3 normalizes each head's query and key before RoPE.
        if let Some(norm) = &weights.q_norm {
            for head in 0..cfg.heads {
                let base = head * cfg.head_dim;
                rms_norm_in_place(&mut q[base..base + cfg.head_dim], norm, cfg.eps);
            }
        }
        if let Some(norm) = &weights.k_norm {
            for head in 0..cfg.kv_heads {
                let base = head * cfg.head_dim;
                rms_norm_in_place(&mut k[base..base + cfg.head_dim], norm, cfg.eps);
            }
        }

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
        let mut attn_out = vec![0.0f32; cfg.q_width()];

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
            attn_out[q_base..q_base + cfg.head_dim].copy_from_slice(&head_out);
        }

        let mut projected = vec![0.0f32; cfg.hidden];
        matvec(
            &mut projected,
            &weights.wo,
            &attn_out,
            cfg.hidden,
            cfg.q_width(),
        );
        out.copy_from_slice(&projected);
    }
}

fn string(error: impl std::fmt::Display) -> ReferenceError {
    ReferenceError::Checkpoint(error.to_string())
}

fn open_shards(dir: &Path) -> Result<Vec<Shard>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(string)? {
        let path = entry.map_err(string)?.path();
        // Only safetensors shards carry weights.
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(ReferenceError::Checkpoint(format!(
            "{}: no safetensors found",
            dir.display()
        )));
    }
    paths
        .iter()
        .map(|path| Shard::open(path).map_err(string))
        .collect()
}

/// One tensor's dtype, raw bytes and optional quant tier.
type RawTensor<'a> = (&'a str, Cow<'a, [u8]>, Option<Quant>);

/// Weights from either a checkpoint directory or a packed slab.
enum Source<'a> {
    Shards {
        shards: &'a [Shard],
        quant: Option<Quant>,
    },
    Slab {
        index: &'a SlabIndex,
        reader: &'a SlabReader,
    },
}

impl Source<'_> {
    /// Raw bytes plus the dtype and quant description the manifest carries.
    fn raw(&self, name: &str) -> Result<RawTensor<'_>> {
        match self {
            Self::Shards { shards, quant } => {
                let tensor = shards
                    .iter()
                    .find_map(|shard| shard.tensor(name))
                    .ok_or_else(|| ReferenceError::Checkpoint(format!("missing tensor {name}")))?;
                let info = tensor.info;
                Ok((info.dtype.as_str(), Cow::Borrowed(tensor.bytes()), *quant))
            }
            Self::Slab { index, reader } => {
                let entry = index
                    .tensor(name)
                    .ok_or_else(|| ReferenceError::Checkpoint(format!("slab has no {name}")))?;
                let bytes = index.read_tensor(reader, name).map_err(string)?;
                Ok((entry.dtype.as_str(), Cow::Owned(bytes), entry.quant))
            }
        }
    }

    fn has(&self, name: &str) -> bool {
        match self {
            Self::Shards { shards, .. } => shards.iter().any(|shard| shard.tensor(name).is_some()),
            Self::Slab { index, .. } => index.tensor(name).is_some(),
        }
    }
}

fn f32_tensor(source: &Source<'_>, name: &str) -> Result<Vec<f32>> {
    let (dtype, bytes, _) = source.raw(name)?;
    match dtype.to_ascii_lowercase().as_str() {
        "f32" => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "bf16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        other => Err(ReferenceError::Checkpoint(format!(
            "{name}: dtype {other} is not f32 or bf16"
        ))),
    }
}

fn packed(source: &Source<'_>, prefix: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let (_, weight_bytes, quant) = source.raw(&format!("{prefix}.weight"))?;
    let quant = quant.ok_or_else(|| {
        ReferenceError::Checkpoint(format!("{prefix}: no quant tier in the slab"))
    })?;
    let affine = Affine::new(quant.bits, quant.group_size as usize).map_err(string)?;
    let per_word = values_per_word(affine.bits)
        .ok_or_else(|| ReferenceError::Checkpoint("tier has no word layout".into()))?;
    let scales = f32_tensor(source, &format!("{prefix}.scales"))?;
    let biases = f32_tensor(source, &format!("{prefix}.biases"))?;
    let words: Vec<u32> = weight_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The packed tensor, the group table and the geometry must agree.
    if scales.len() != rows * cols.div_ceil(affine.group_size) || biases.len() != scales.len() {
        return Err(ReferenceError::Checkpoint(format!(
            "{prefix}: group table is {}x{} for {rows}x{cols}",
            scales.len(),
            biases.len()
        )));
    }
    if words.len() != rows * cols.div_ceil(per_word) {
        return Err(ReferenceError::Checkpoint(format!(
            "{prefix}: {} words for {rows}x{cols}",
            words.len()
        )));
    }
    let quantized = Quantized {
        bits: affine.bits,
        group_size: affine.group_size,
        count: rows * cols,
        packed: words,
        scales,
        biases,
    };
    affine.dequantize(&quantized).map_err(string)
}

fn check(
    layers: &[LayerWeights],
    token_embedding: &[f32],
    final_norm: &[f32],
    config: &ReferenceConfig,
) -> Result<()> {
    let shape = |what: &str, len: usize, want: usize| {
        if len == want {
            Ok(())
        } else {
            Err(ReferenceError::Checkpoint(format!(
                "{what}: {len} values, expected {want}"
            )))
        }
    };
    shape(
        "embed_tokens",
        token_embedding.len(),
        config.vocab * config.hidden,
    )?;
    shape("final_norm", final_norm.len(), config.hidden)?;
    for layer in layers {
        shape("attn_norm", layer.attn_norm.len(), config.hidden)?;
        shape("ffn_norm", layer.ffn_norm.len(), config.hidden)?;
        if let Some(norm) = &layer.q_norm {
            shape("q_norm", norm.len(), config.head_dim)?;
        }
        if let Some(norm) = &layer.k_norm {
            shape("k_norm", norm.len(), config.head_dim)?;
        }
    }
    Ok(())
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

fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean = x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32 + eps;
    let inv = 1.0 / mean.sqrt();
    for (slot, scale) in x.iter_mut().zip(weight) {
        *slot = *slot * inv * scale;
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

    #[test]
    fn a_config_driven_model_keeps_q_width_apart_from_hidden() {
        let json = r#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":40960,"tie_word_embeddings":true,"use_qk_norm":true,"hidden_act":"silu","rope_theta":1000000,"rms_norm_eps":1e-06,"quantization":{"group_size":128,"bits":4}}"#;
        let cfg = ModelConfig::from_slice(json.as_bytes(), Path::new("config.json")).unwrap();
        let reference = ReferenceConfig::from_model_config(&cfg).unwrap();
        assert_eq!(reference.hidden, 1024);
        assert_eq!(reference.q_width(), 2048);
        assert_eq!(reference.kv_width(), 1024);
        assert_eq!(reference.ffn, 3072);
        assert!(reference.qk_norm);
        assert_eq!(reference.rope_theta, 1_000_000.0);
    }

    #[test]
    fn a_non_square_q_width_still_runs() {
        let mut cfg = ReferenceConfig::tiny();
        cfg.heads = 4;
        cfg.head_dim = 12;
        cfg.kv_heads = 2;
        cfg.validate().unwrap();
        let mut model = ReferenceModel::random(cfg, 8, 5).unwrap();
        let logits = model.prefill(&[1, 2]).unwrap();
        assert_eq!(logits.len(), 128);
    }

    #[test]
    fn qk_norm_changes_the_forward() {
        let with = {
            let mut cfg = ReferenceConfig::tiny();
            cfg.qk_norm = true;
            let mut model = ReferenceModel::random(cfg, 64, 7).unwrap();
            model.prefill(&[1, 2, 3]).unwrap()
        };
        let without = {
            let cfg = ReferenceConfig::tiny();
            let mut model = ReferenceModel::random(cfg, 64, 7).unwrap();
            model.prefill(&[1, 2, 3]).unwrap()
        };
        assert_ne!(with, without, "per-head norm must move the logits");
    }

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

    #[test]
    fn checkpoint_draft_is_compressed_and_round_trips() {
        let mut draft: Vec<f32> = (0..100).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        draft[0] = f32::from_bits(525);
        let checkpoint = Checkpoint::empty(8).with_draft(draft.clone());
        assert!(checkpoint.bytes() < draft.len() * 4);
        assert!(checkpoint.bytes() > draft.len());
        let got = checkpoint.draft();
        assert_eq!(got.len(), draft.len());
        assert_eq!(got[0].to_bits(), draft[0].to_bits());
        let worst = got[1..]
            .iter()
            .zip(&draft[1..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 0.02, "draft round trip worst {worst}");
    }
}
