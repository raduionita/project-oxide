//! Pre-load memory estimation from checkpoint headers.
//!
//! Reads `config.json` and safetensors headers only: no weight pages are
//! touched, so a 70 GB checkpoint can be sized in milliseconds.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use oxide_tensor::Bytes;

use crate::config::{LayerKind, ModelConfig};
use crate::error::{IoError, Result};
use crate::safetensors::SafetensorsHeader;

/// Where a tensor lives in the memory hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyClass {
    /// Must always be resident: attention, norms, embeddings, LM head.
    Pinned,
    /// Read every token when resident; evictable: routed experts.
    Cacheable,
    /// Never resident: cold experts, PLE tables, spilled KV.
    StreamOnly,
}

impl fmt::Display for ResidencyClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pinned => "pinned",
            Self::Cacheable => "cacheable",
            Self::StreamOnly => "stream-only",
        })
    }
}

/// Weight bytes grouped by role.
#[derive(Debug, Clone, Default)]
pub struct WeightBreakdown {
    /// All dense transformer weights, including the attention and recurrent subsets.
    pub dense: Bytes,
    /// Dense weight bytes in attention layers; a subset of `dense`.
    pub attention: Bytes,
    /// Dense weight bytes in recurrent or GDN layers; a subset of `dense`.
    pub recurrent: Bytes,
    pub experts: Bytes,
    pub ple: Bytes,
    pub embeddings: Bytes,
    pub lm_head: Bytes,
    pub other: Bytes,
    pub tensor_count: usize,
}

impl WeightBreakdown {
    /// All weights, resident or not.
    #[must_use]
    pub fn total(&self) -> Bytes {
        self.dense + self.experts + self.ple + self.embeddings + self.lm_head + self.other
    }

    /// Everything that cannot be evicted.
    #[must_use]
    pub fn pinned(&self) -> Bytes {
        self.dense + self.embeddings + self.lm_head + self.other
    }

    /// Dense bytes outside the attention and recurrent subsets.
    #[must_use]
    pub fn shared(&self) -> Bytes {
        self.dense
            .saturating_sub(self.attention)
            .saturating_sub(self.recurrent)
    }
}

/// Fit verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FitClass {
    /// All weights, KV and scratch fit with headroom.
    Resident,
    /// Non-expert state fits; a fraction of expert bytes is resident.
    Partial { resident_fraction: f32 },
    /// Even the non-expert state does not fit.
    StreamOnly,
}

impl FitClass {
    /// Stable one-word badge for listings.
    #[must_use]
    pub fn badge(self) -> String {
        match self {
            Self::Resident => "RESIDENT".into(),
            Self::Partial { resident_fraction } => {
                format!("PARTIAL {:.0}%", resident_fraction * 100.0)
            }
            Self::StreamOnly => "STREAM-ONLY".into(),
        }
    }
}

impl fmt::Display for FitClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.badge())
    }
}

/// Whether numbers come from a model or from measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// Derived from headers and a bandwidth model.
    Estimate,
    /// Recalibrated from an actual run.
    Calibrated,
}

impl fmt::Display for Confidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Estimate => "estimate",
            Self::Calibrated => "calibrated",
        })
    }
}

/// Hard memory caps the engine must never exceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryLimits {
    /// Whole-process footprint, unified buffers counted once.
    pub max_process: Bytes,
    /// Optional Metal working-set cap.
    pub max_metal: Option<Bytes>,
}

impl MemoryLimits {
    /// Caps for one run.
    #[must_use]
    pub fn new(max_process: Bytes, max_metal: Option<Bytes>) -> Self {
        Self {
            max_process,
            max_metal,
        }
    }
}

/// Inputs to an estimate.
#[derive(Debug, Clone, Copy)]
pub struct EstimateInput {
    /// Physical RAM of the target device.
    pub ram: Bytes,
    /// Explicit caps, when the caller set them.
    pub limits: Option<MemoryLimits>,
    /// Context length to reserve KV for.
    pub context: u32,
    /// Concurrent sequences.
    pub batch: u32,
    /// Fraction of RAM Oxide may use.
    pub reserve_fraction: f32,
    /// Sustained GPU bandwidth in GB/s.
    pub gpu_bandwidth_gbs: f64,
    /// Sustained SSD read bandwidth in GB/s.
    pub ssd_bandwidth_gbs: f64,
    /// Repack experts at this bit width (mixed precision).
    pub bits_override: Option<u8>,
}

impl Default for EstimateInput {
    fn default() -> Self {
        Self {
            ram: Bytes::from_gib(32.0),
            limits: None,
            context: 32_768,
            batch: 1,
            reserve_fraction: 0.85,
            gpu_bandwidth_gbs: 400.0,
            ssd_bandwidth_gbs: 5.5,
            bits_override: None,
        }
    }
}

impl EstimateInput {
    /// Usable budget in bytes: an explicit cap wins over the RAM fraction.
    #[must_use]
    pub fn budget(&self) -> Bytes {
        if let Some(limits) = self.limits {
            return limits.max_process;
        }
        Bytes((self.ram.0 as f64 * f64::from(self.reserve_fraction)) as u64)
    }
}

/// Full pre-load estimate.
#[derive(Debug, Clone)]
pub struct LoadEstimate {
    pub model_name: String,
    pub model_path: PathBuf,
    pub config: ModelConfig,
    pub weights: WeightBreakdown,
    /// Vision or audio tower bytes excluded from the text engine.
    pub vision: Bytes,
    /// Vision or audio tensor count.
    pub vision_tensors: usize,
    /// Caps the caller declared, when any.
    pub limits: Option<MemoryLimits>,
    pub context: u32,
    /// Physical RAM this estimate was computed against.
    pub ram: Bytes,
    pub kv: Bytes,
    pub kv_by_context: BTreeMap<u32, Bytes>,
    pub scratch: Bytes,
    pub ple_resident: Bytes,
    pub budget: Bytes,
    pub resident_required: Bytes,
    pub expert_budget: Bytes,
    pub resident_experts: Bytes,
    pub expert_fraction: f32,
    pub predicted_hit: f32,
    pub predicted_tps: (f32, f32),
    pub predicted_ttft_s: (f32, f32),
    pub fit: FitClass,
    pub confidence: Confidence,
    pub notes: Vec<String>,
}

impl LoadEstimate {
    /// Builds an estimate for a model directory or a single shard.
    ///
    /// # Errors
    /// Returns [`IoError`] when config or headers are unreadable.
    pub fn from_path(path: impl AsRef<Path>, input: EstimateInput) -> Result<Self> {
        let path = path.as_ref();
        let (dir, config) = if path.is_dir() {
            (path.to_path_buf(), ModelConfig::from_dir(path)?)
        } else {
            let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
            (dir.clone(), ModelConfig::from_dir(&dir)?)
        };
        config.validate()?;

        let shards = discover_shards(&dir)?;
        let mut notes = Vec::new();
        let mut vision = Bytes::ZERO;
        let mut vision_tensors = 0_usize;
        let mut weights = if shards.is_empty() {
            // Nothing downloaded yet: this is the "preview before a 70 GB
            // download" path, so the estimate must still work.
            notes.push("no safetensors found: weights estimated from config".into());
            estimate_weights(&config, input.bits_override)
        } else {
            let mut weights = WeightBreakdown::default();
            for shard in &shards {
                let header = SafetensorsHeader::read_from(shard)?;
                for (name, info) in header.tensors() {
                    let class = classify(name);
                    let bytes = Bytes(info.byte_len() as u64);
                    // Vision towers are out of scope and must not inflate the text budget.
                    if class == Class::Vision {
                        vision += bytes;
                        vision_tensors += 1;
                        continue;
                    }
                    match class {
                        Class::Dense => {
                            weights.dense += bytes;
                            match dense_role(name, &config) {
                                DenseRole::Attention => weights.attention += bytes,
                                DenseRole::Recurrent => weights.recurrent += bytes,
                                DenseRole::Shared => {}
                            }
                        }
                        Class::Experts => weights.experts += bytes,
                        Class::Ple => weights.ple += bytes,
                        Class::Embeddings => weights.embeddings += bytes,
                        Class::LmHead => weights.lm_head += bytes,
                        Class::Other => weights.other += bytes,
                        Class::Vision => unreachable!(),
                    }
                    weights.tensor_count += 1;
                }
            }
            weights
        };

        if config.is_multimodal() {
            if vision_tensors == 0 {
                notes.push(format!(
                    "multimodal checkpoint ({}): text engine only, vision tower not present",
                    config.modality()
                ));
            } else {
                notes.push(format!(
                    "multimodal checkpoint ({}): text engine only, {} vision tensor(s) / {} excluded",
                    config.modality(),
                    vision_tensors,
                    vision
                ));
            }
        }

        if weights.ple.0 == 0 && config.has_ple() {
            // Some exporters rename the table; the config still sizes it.
            weights.ple = estimate_ple(&config);
            notes.push("PLE table sized from config".into());
        }

        if let Some(bits) = input.bits_override {
            let stored = config.quantization.as_ref().map_or(16, |q| q.bits);
            if bits != stored {
                let ratio = f64::from(bits) / f64::from(stored);
                let repacked = (weights.experts.0 as f64 * ratio) as u64;
                notes.push(format!(
                    "experts repacked from {stored}-bit to {bits}-bit: {} → {}",
                    weights.experts,
                    Bytes(repacked)
                ));
                weights.experts = Bytes(repacked);
            }
        }

        let kv_by_context = [8_192u32, 32_768, 131_072]
            .into_iter()
            .map(|ctx| (ctx, kv_bytes(&config, ctx, input.batch)))
            .collect::<BTreeMap<_, _>>();
        let kv = kv_bytes(&config, input.context, input.batch);
        let scratch = scratch_bytes(&config, input.batch);
        let budget = input.budget();

        let base = weights.pinned() + kv + scratch;
        // The PLE / n-gram table is indexed by a handful of rows per token, so
        // it always streams through a host row cache instead of displacing the
        // expert cache. splash ships the same policy for both Qwen tables.
        // The row cache holds the PleCachePlan cap of 4096 rows at 128 f32
        // values each, so charge it against the resident budget.
        let ple_resident = if weights.ple.0 > 0 {
            Bytes(4096 * 128 * 4)
        } else {
            Bytes::ZERO
        };
        if weights.ple.0 > 0 {
            notes.push(format!(
                "PLE table {} streamed through a host row cache ({ple_resident} resident)",
                weights.ple
            ));
        }
        let resident_required = base + ple_resident;

        let (fit, expert_budget, resident_experts, fraction) = if resident_required >= budget {
            notes.push("non-expert state alone exceeds the budget".into());
            (FitClass::StreamOnly, Bytes::ZERO, Bytes::ZERO, 0.0)
        } else {
            let expert_budget = budget - resident_required;
            let resident_experts = if weights.experts.0 == 0 {
                Bytes::ZERO
            } else {
                Bytes(weights.experts.0.min(expert_budget.0))
            };
            let fraction = if weights.experts.0 == 0 {
                1.0
            } else {
                resident_experts.0 as f32 / weights.experts.0 as f32
            };
            let fit = if weights.experts.0 == 0 || fraction >= 0.995 {
                FitClass::Resident
            } else {
                FitClass::Partial {
                    resident_fraction: fraction,
                }
            };
            (fit, expert_budget, resident_experts, fraction)
        };

        let hit = if config.is_moe() {
            (fraction.powf(0.35) * 0.95 + 0.05 * fraction).min(0.995)
        } else {
            1.0
        };
        let tps = tps_model(&config, &weights, hit, &input);
        let ttft = ttft_model(&config, &weights, hit, input.context, &input);

        if config.is_moe() && fraction < 0.2 {
            notes.push("expert residency is very low; expect SSD-bound decode".into());
        }
        if input.context > 32_768 && fraction < 0.995 {
            notes.push("long context: KV displaces expert cache".into());
        }

        Ok(Self {
            model_name: dir
                .file_name()
                .map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned()),
            model_path: dir,
            config,
            weights,
            vision,
            vision_tensors,
            limits: input.limits,
            context: input.context,
            ram: input.ram,
            kv,
            kv_by_context,
            scratch,
            ple_resident,
            budget,
            resident_required,
            expert_budget,
            resident_experts,
            expert_fraction: fraction,
            predicted_hit: hit,
            predicted_tps: tps,
            predicted_ttft_s: ttft,
            fit,
            confidence: Confidence::Estimate,
            notes,
        })
    }

    /// Typed reason a run must be refused under the declared caps.
    #[must_use]
    pub fn refusal(&self) -> Option<String> {
        let limits = self.limits?;
        if self.resident_required > limits.max_process {
            return Some(format!(
                "resident state {} exceeds max_process {}",
                self.resident_required, limits.max_process
            ));
        }
        None
    }

    /// One-line badge plus throughput, for `model list`.
    #[must_use]
    pub fn verdict_line(&self) -> String {
        format!(
            "{:<10} {:>5.1}–{:>5.1} tok/s · hit {:>3.0}% · TTFT@{}K {:.1}–{:.1}s",
            self.fit.badge(),
            self.predicted_tps.0,
            self.predicted_tps.1,
            self.predicted_hit * 100.0,
            self.context / 1024,
            self.predicted_ttft_s.0,
            self.predicted_ttft_s.1
        )
    }
}

impl fmt::Display for LoadEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "model        {}", self.model_name)?;
        writeln!(f, "architecture {}", self.config.summary())?;
        writeln!(
            f,
            "parameters   ~{:.1}B (from config)",
            self.config.params_estimate() as f64 / 1e9
        )?;
        writeln!(f, "weights      {}", self.weights.total())?;
        writeln!(f, "  pinned     {}", self.weights.pinned())?;
        writeln!(f, "  experts    {}", self.weights.experts)?;
        writeln!(f, "  ple        {}", self.weights.ple)?;
        if self.vision_tensors > 0 {
            writeln!(
                f,
                "  vision     {} excluded ({} tensors)",
                self.vision, self.vision_tensors
            )?;
        }
        if let Some(limits) = self.limits {
            writeln!(
                f,
                "limits       process {} / metal {}",
                limits.max_process,
                limits
                    .max_metal
                    .map_or_else(|| "auto".to_string(), |metal| metal.to_string())
            )?;
        }
        writeln!(
            f,
            "kv @ {:<6}  {}",
            format!("{}K", self.context / 1024),
            self.kv
        )?;
        writeln!(f, "scratch      {}", self.scratch)?;
        writeln!(f, "budget       {}", self.budget)?;
        writeln!(
            f,
            "resident     {} (required) / {} (experts)",
            self.resident_required, self.resident_experts
        )?;
        if self.weights.ple > Bytes::ZERO {
            writeln!(
                f,
                "ple tier     {} streamed, row cache {} resident",
                self.weights.ple, self.ple_resident
            )?;
        }
        writeln!(
            f,
            "verdict      {} · {} · confidence {}",
            self.fit,
            self.verdict_line(),
            self.confidence
        )?;
        if !self.notes.is_empty() {
            writeln!(f, "notes")?;
            for note in &self.notes {
                writeln!(f, "  - {note}")?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Dense,
    Experts,
    Ple,
    Embeddings,
    LmHead,
    Other,
    Vision,
}

/// Bytes for the PLE / n-gram embedding table, when the config declares one.
fn estimate_ple(config: &ModelConfig) -> Bytes {
    let (Some(rows), Some(cols)) = (config.ngram_vocab_size_base, config.ple_embed_dim) else {
        return Bytes::ZERO;
    };
    let bits = config.quantization.as_ref().map_or(16, |q| q.bits);
    let group = config.quantization.as_ref().map_or(64, |q| q.group_size);
    Bytes(linear_bytes(rows, cols, bits, group) as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseRole {
    Attention,
    Recurrent,
    Shared,
}

/// Layer index from names like `model.layers.7.self_attn.q_proj.weight`.
fn layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        if matches!(*part, "layers" | "layer" | "h") {
            if let Some(next) = parts.get(i + 1) {
                if let Ok(index) = next.parse::<usize>() {
                    return Some(index);
                }
            }
        }
    }
    None
}

fn dense_role(name: &str, config: &ModelConfig) -> DenseRole {
    let Some(index) = layer_index(name) else {
        return DenseRole::Shared;
    };
    if index >= config.num_hidden_layers {
        return DenseRole::Shared;
    }
    match config.layer_kind(index) {
        LayerKind::Attention => DenseRole::Attention,
        LayerKind::Recurrent => DenseRole::Recurrent,
    }
}

fn classify(name: &str) -> Class {
    // Modality towers come first: their names can contain expert-ish words.
    if crate::config::is_vision_tensor(name) {
        return Class::Vision;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("per_layer") || lower.contains("ple") || lower.contains("ngram_embed") {
        Class::Ple
    } else if lower.contains("expert") || lower.contains("switch_mlp") || lower.contains("moe") {
        Class::Experts
    } else if lower.contains("embed_tokens") || lower.contains("wte") {
        Class::Embeddings
    } else if lower.contains("lm_head") || lower.contains("output_layer") {
        Class::LmHead
    } else if lower.contains("norm") || lower.contains("bias") || lower.contains("rotary") {
        Class::Other
    } else {
        Class::Dense
    }
}

/// Bytes for a `rows × cols` linear weight matrix at `bits` per weight.
///
/// MLX affine quantization stores one fp16 scale and one fp16 bias per
/// `group` values along the input dimension, i.e. 4 bytes per group.
fn linear_bytes(rows: usize, cols: usize, bits: u8, group: usize) -> usize {
    if bits >= 16 {
        return rows * cols * 2;
    }
    let packed = rows * cols * usize::from(bits) / 8;
    let groups = cols.div_ceil(group.max(1));
    packed + rows * groups * 4
}

/// Estimate weights from `config.json` alone, for checkpoints that have not
/// been downloaded yet.
///
/// The shapes are exact; only the per-tensor quant metadata is inferred from
/// the checkpoint-wide quantization block, so the result carries an extra
/// note and is never claimed to be header-exact.
pub(crate) fn estimate_weights(config: &ModelConfig, bits_override: Option<u8>) -> WeightBreakdown {
    let stored_bits = config.quantization.as_ref().map_or(16, |q| q.bits);
    let bits = bits_override.unwrap_or(stored_bits);
    let group = config.quantization.as_ref().map_or(64, |q| q.group_size);

    let h = config.hidden_size;
    let heads = config.num_attention_heads * config.head_dim();
    let kv = config.kv_heads() * config.head_dim();
    let inter = config.intermediate_size;

    let linear = |rows: usize, cols: usize| linear_bytes(rows, cols, bits, group);

    let embeddings = Bytes((config.vocab_size * h * 2) as u64);
    let lm_head = if config.tie_word_embeddings {
        Bytes::ZERO
    } else {
        Bytes((config.vocab_size * h * 2) as u64)
    };

    let mut dense = 0usize;
    let mut attention = 0usize;
    let mut recurrent = 0usize;
    let mut experts = 0usize;
    for index in 0..config.num_hidden_layers {
        match config.layer_kind(index) {
            LayerKind::Attention => {
                attention += linear(heads, h) + linear(kv, h) + linear(kv, h) + linear(h, heads);
            }
            // Gated DeltaNet packs q/k/v/gates/beta/output into ~4h².
            LayerKind::Recurrent => recurrent += linear(4 * h, h),
        }
        dense += 4 * h; // two RMSNorm vectors
        if config.is_moe() {
            let moe_ff = config.moe_intermediate_size.unwrap_or(inter);
            experts += config.experts() * (linear(2 * moe_ff, h) + linear(h, moe_ff));
            dense += config
                .shared_expert_intermediate_size
                .map_or(0, |shared| linear(2 * shared, h) + linear(h, shared));
        } else {
            dense += linear(2 * inter, h) + linear(h, inter);
        }
    }

    WeightBreakdown {
        dense: Bytes((dense + attention + recurrent) as u64),
        attention: Bytes(attention as u64),
        recurrent: Bytes(recurrent as u64),
        experts: Bytes(experts as u64),
        ple: estimate_ple(config),
        embeddings,
        lm_head,
        other: Bytes::ZERO,
        tensor_count: 0,
    }
}

fn discover_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    if dir.is_file() {
        return Ok(vec![dir.to_path_buf()]);
    }
    let mut shards = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| IoError::io(dir, e))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    Ok(shards)
}

/// Bytes per KV element, which is fp16 on the reference path and fp32 on Qwen4.
#[must_use]
pub fn kv_element_bytes(config: &ModelConfig) -> u64 {
    if config.model_type.contains("qwen4") {
        4
    } else {
        2
    }
}

/// KV cache bytes for one context length.
#[must_use]
pub fn kv_bytes(config: &ModelConfig, context: u32, batch: u32) -> Bytes {
    let ctx = u64::from(context);
    let batch = u64::from(batch.max(1));
    let mut total = 0u64;
    for index in 0..config.num_hidden_layers {
        match config.layer_kind(index) {
            LayerKind::Attention => {
                let per_elem = kv_element_bytes(config);
                total += 2
                    * config.kv_heads() as u64
                    * config.head_dim() as u64
                    * ctx
                    * per_elem
                    * batch;
            }
            LayerKind::Recurrent => {
                // conv state + delta-rule state, kept in fp32.
                total += (config.hidden_size as u64) * 8 * 4 * batch;
            }
        }
    }
    Bytes(total)
}

/// Activation and logits scratch for a prefill chunk.
pub(crate) fn scratch_bytes(config: &ModelConfig, batch: u32) -> Bytes {
    const CHUNK_TOKENS: u64 = 128;
    let h = config.hidden_size as u64;
    let heads = config.num_attention_heads as u64;
    let batch = u64::from(batch.max(1));
    let activations = CHUNK_TOKENS * batch * h * 4 * 8;
    let attention = CHUNK_TOKENS * CHUNK_TOKENS * heads * 4;
    let logits = config.vocab_size as u64 * 4 * batch;
    let moe = if config.is_moe() {
        config.experts_per_tok() as u64 * CHUNK_TOKENS * h * 4 * 2
    } else {
        0
    };
    Bytes(activations + attention + logits + moe)
}

fn tps_model(
    config: &ModelConfig,
    weights: &WeightBreakdown,
    hit: f32,
    input: &EstimateInput,
) -> (f32, f32) {
    let active_dense = (weights.dense.0 + weights.lm_head.0 + weights.other.0) as f64;
    let active_experts = if config.is_moe() {
        weights.experts.0 as f64 * config.experts_per_tok() as f64 / config.experts() as f64
    } else {
        0.0
    };
    let hit = f64::from(hit);
    let resident = active_dense + active_experts * hit;
    let missed = active_experts * (1.0 - hit);
    let gpu_bw = input.gpu_bandwidth_gbs * 1e9;
    let ssd_bw = input.ssd_bandwidth_gbs * 1e9;
    let seconds = resident / gpu_bw + missed / ssd_bw;
    if seconds <= 0.0 {
        return (0.0, 0.0);
    }
    let tps = 0.65 / seconds;
    ((tps * 0.75) as f32, (tps * 1.2) as f32)
}

fn ttft_model(
    config: &ModelConfig,
    weights: &WeightBreakdown,
    hit: f32,
    context: u32,
    input: &EstimateInput,
) -> (f32, f32) {
    let gpu_bw = input.gpu_bandwidth_gbs * 1e9;
    let ssd_bw = input.ssd_bandwidth_gbs * 1e9;
    let dense = (weights.dense.0 + weights.lm_head.0 + weights.other.0) as f64;

    let touched_bytes = if config.is_moe() {
        let experts = config.experts() as f64;
        // A chunk touches roughly `tokens × top_k` expert slots; assume eight
        // tokens per distinct expert before saturating the whole table.
        let touched = (f64::from(context) * config.experts_per_tok() as f64 / 8.0).min(experts);
        touched * (weights.experts.0 as f64 / experts)
    } else {
        0.0
    };
    let hit = f64::from(hit);

    let io = (dense + touched_bytes * hit) / gpu_bw + touched_bytes * (1.0 - hit) / ssd_bw;
    let compute = f64::from(context) / 900.0;
    let seconds = io.max(compute);
    ((seconds * 0.7) as f32, (seconds * 1.4) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> ModelConfig {
        serde_json::from_str(
            r#"{
                "model_type":"test","hidden_size":256,"intermediate_size":512,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "head_dim":64,"vocab_size":1024,
                "quantization":{"group_size":64,"bits":4,"mode":"affine"}
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn kv_scales_linearly_with_context() {
        let cfg = tiny_config();
        let a = kv_bytes(&cfg, 4096, 1);
        let b = kv_bytes(&cfg, 8192, 1);
        assert_eq!(b.0, a.0 * 2);
    }

    #[test]
    fn qwen4_kv_is_charged_as_fp32() {
        let mut cfg = tiny_config();
        cfg.model_type = "qwen4_moe_text".into();
        cfg.layer_types = vec!["full_attention".into(), "full_attention".into()];
        let half = kv_bytes(&cfg, 4096, 1).0 / 2;
        assert_eq!(kv_element_bytes(&cfg), 4);
        // Two layers, two KV heads, 64 dims, 4096 tokens, four bytes each.
        assert_eq!(half, 2 * 2 * 64 * 4096 * 4);
        assert_eq!(kv_element_bytes(&tiny_config()), 2);
    }

    #[test]
    fn recurrent_layers_do_not_consume_kv() {
        let mut cfg = tiny_config();
        cfg.layer_types = vec!["linear_attention".into(), "linear_attention".into()];
        assert_eq!(kv_bytes(&cfg, 131_072, 1).0, 2 * 256 * 8 * 4);
    }

    #[test]
    fn classification_prefers_ple_over_experts() {
        assert_eq!(classify("model.embed_tokens_per_layer.weight"), Class::Ple);
        assert_eq!(
            classify("model.layers.3.mlp.experts.7.down_proj.weight"),
            Class::Experts
        );
        assert_eq!(classify("model.embed_tokens.weight"), Class::Embeddings);
        assert_eq!(classify("lm_head.weight"), Class::LmHead);
    }

    #[test]
    fn config_only_estimate_has_embeddings_and_dense_weights() {
        let cfg = tiny_config();
        let w = estimate_weights(&cfg, None);
        assert_eq!(w.embeddings.0, 1024 * 256 * 2);
        assert!(w.dense.0 > 0);
        assert_eq!(w.experts.0, 0);
        assert_eq!(w.tensor_count, 0);
    }

    #[test]
    fn config_only_estimate_splits_moe_experts() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "model_type":"test","hidden_size":256,"intermediate_size":512,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "head_dim":64,"vocab_size":1024,"num_experts":8,
                "num_experts_per_tok":2,"moe_intermediate_size":128,
                "quantization":{"group_size":64,"bits":4,"mode":"affine"}
            }"#,
        )
        .unwrap();
        let w = estimate_weights(&cfg, None);
        assert!(w.experts.0 > 0);
        assert!(w.dense.0 > 0);
        // 4-bit experts must be far smaller than 16-bit ones.
        let w16 = estimate_weights(&cfg, Some(16));
        assert!(w16.experts.0 > w.experts.0);
    }

    #[test]
    fn short_linear_is_packed_plus_scales() {
        // 64x64 at 4 bits with group 64: 2048 packed + 64*4 scale/bias.
        assert_eq!(linear_bytes(64, 64, 4, 64), 2048 + 256);
        assert_eq!(linear_bytes(64, 64, 16, 64), 64 * 64 * 2);
    }

    #[test]
    fn budget_is_reserve_fraction() {
        let input = EstimateInput {
            ram: Bytes::from_gib(32.0),
            ..EstimateInput::default()
        };
        assert!((input.budget().gib() - 27.2).abs() < 0.001);
    }

    #[test]
    fn an_explicit_cap_replaces_the_ram_fraction() {
        let input = EstimateInput {
            ram: Bytes::from_gib(64.0),
            limits: Some(MemoryLimits::new(Bytes::from_gib(20.0), None)),
            ..EstimateInput::default()
        };
        assert_eq!(input.budget(), Bytes::from_gib(20.0));
    }

    #[test]
    fn vision_tensors_are_classified_before_experts() {
        assert_eq!(
            classify("model.visual.blocks.0.attn.qkv.weight"),
            Class::Vision
        );
        assert_eq!(
            classify("model.multi_modal_projector.linear_1.weight"),
            Class::Vision
        );
        assert_eq!(
            classify("model.layers.3.mlp.experts.7.down_proj.weight"),
            Class::Experts
        );
    }

    #[test]
    fn a_tight_cap_refuses_a_multimodal_checkpoint() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b");
        let input = EstimateInput {
            ram: Bytes::from_gib(32.0),
            limits: Some(MemoryLimits::new(Bytes::from_gib(2.0), None)),
            ..EstimateInput::default()
        };
        let estimate = LoadEstimate::from_path(&path, input).unwrap();
        assert!(estimate.refusal().is_some());
        assert!(
            estimate
                .notes
                .iter()
                .any(|note| note.contains("multimodal checkpoint"))
        );
        assert_eq!(estimate.limits.unwrap().max_process, Bytes::from_gib(2.0));
    }
}
