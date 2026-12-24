//! `Qwen4-35B-A3B`: hybrid attention, gated `DeltaNet` and PLE.
//!
//! Checkpoints load as 4-bit MLX affine weights or as native GGUF blocks.
//! Linear projections run on Metal GEMV; routing, norms, the GDN recurrence,
//! hyper-connections, PLE and short-context attention run on the host. That
//! keeps one copy of the weights and makes the first operational path small
//! enough to verify.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use oxide_io::{LayerKind, MappedFile, ModelConfig, Shard, SlabIndex};
use oxide_metal::{Buffer, Device};
use oxide_ops::quant_kernels::{GemvJob, GpuAffine, gemv_batch, repack_expert4};
use oxide_quant::GgmlType;

const NGRAM_HEADS: usize = 16;

/// Rows kept per host-side quant table, so a repeated row skips its `pread`.
const HOST_ROW_CACHE_ROWS: usize = 16384;

/// Why Qwen4 could not be built or run.
#[derive(Debug, thiserror::Error)]
pub enum Qwen4Error {
    /// The checkpoint is not the expected family.
    #[error("not a Qwen4 MoE checkpoint: {0}")]
    Family(String),
    /// A required field is absent or has an unsupported value.
    #[error("unsupported Qwen4 config: {0}")]
    Config(String),
    /// A tensor is missing from the checkpoint.
    #[error("missing tensor `{0}`")]
    Tensor(String),
    /// Tensor geometry does not match the kernel contract.
    #[error("bad tensor `{name}`: {reason}")]
    Shape {
        /// Tensor name.
        name: String,
        /// Why it was rejected.
        reason: String,
    },
    /// The IO layer failed.
    #[error(transparent)]
    Io(#[from] oxide_io::IoError),
    /// The expert cache or staging layer failed.
    #[error(transparent)]
    Expert(#[from] crate::expert::ExpertError),
    /// The Metal layer failed.
    #[error(transparent)]
    Metal(#[from] oxide_metal::MetalError),
    /// The disk spill store failed.
    #[error(transparent)]
    Spill(#[from] crate::spill::SpillError),
    /// A file read failed.
    #[error("read {path}: {source}")]
    Read {
        /// File being read.
        path: PathBuf,
        /// OS error.
        source: std::io::Error,
    },
}

/// Result alias for the Qwen4 path.
pub type Result<T> = std::result::Result<T, Qwen4Error>;

/// The subset of the checkpoint config the runtime needs.
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    /// Hidden width.
    pub hidden: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// GDN key heads.
    pub gdn_key_heads: usize,
    /// GDN value heads.
    pub gdn_value_heads: usize,
    /// GDN key head width.
    pub gdn_key_dim: usize,
    /// GDN value head width.
    pub gdn_value_dim: usize,
    /// GDN convolution kernel.
    pub gdn_conv: usize,
    /// Vocabulary.
    pub vocab: usize,
    /// Routed experts.
    pub experts: usize,
    /// Experts selected per token.
    pub top_k: usize,
    /// Routed expert width.
    pub moe_intermediate: usize,
    /// Shared expert width.
    pub shared_intermediate: usize,
    /// Hyper-connection copies.
    pub hc: usize,
    /// Hyper-connection rank.
    pub hc_lowrank: usize,
    /// PLE embedding width.
    pub ple_embed: usize,
    /// N-gram length.
    pub ngram_size: usize,
    /// Heads per n-gram length.
    pub heads_per_ngram: usize,
    /// PLE table base size.
    pub ngram_vocab_base: usize,
    /// PLE layer index, zero based.
    pub ple_layer: Option<usize>,
    /// Position of that layer in the PLE id list, zero based.
    pub ple_index: usize,
    /// Requested rotary width as a fraction of the head.
    pub partial_rotary: f32,
    /// `RoPE` base.
    pub rope_theta: f64,
    /// RMS epsilon.
    pub eps: f32,
    /// Quantization bits.
    pub bits: u8,
    /// Quantization group.
    pub group: usize,
    /// Stop token used by the PLE n-gram shift.
    pub eos: u32,
    /// Layer kinds.
    pub layer_kinds: Vec<LayerKind>,
    /// Maximum context.
    pub max_context: usize,
    /// `QSA` indexer query heads, zero when the checkpoint has no indexer.
    pub qsa_heads: usize,
    /// `QSA` indexer key heads.
    pub qsa_kv_heads: usize,
    /// `QSA` indexer head width.
    pub qsa_head_dim: usize,
    /// `QSA` selection budget in tokens.
    pub qsa_budget: usize,
    /// Tokens one `QSA` block compresses.
    pub qsa_ratio: usize,
}

impl Qwen4Config {
    /// Reads Qwen4 dimensions from a GGUF header.
    ///
    /// # Errors
    /// Returns an error when required metadata is missing or describes a
    /// different architecture.
    pub fn from_gguf(file: &oxide_io::GgufFile) -> Result<Self> {
        let arch = file.string("general.architecture").unwrap_or_default();
        if !arch.contains("qwen4") {
            return Err(Qwen4Error::Family(format!("GGUF architecture `{arch}`")));
        }
        let key = |name: &str| format!("{arch}.{name}");
        let uint = |name: &str| {
            file.uint(&key(name))
                .ok_or_else(|| Qwen4Error::Config(format!("missing `{name}`")))
        };
        let hidden = uint("embedding_length")? as usize;
        let layers = uint("block_count")? as usize;
        let heads = uint("attention.head_count")? as usize;
        let kv_heads = uint("attention.head_count_kv")? as usize;
        let head_dim = uint("attention.key_length")? as usize;
        let gdn_key_heads = uint("ssm.group_count")? as usize;
        let gdn_value_heads = uint("ssm.time_step_rank")? as usize;
        let gdn_inner = uint("ssm.inner_size")? as usize;
        let gdn_key_dim = uint("ssm.state_size")? as usize;
        if gdn_value_heads == 0 || gdn_inner % gdn_value_heads != 0 {
            return Err(Qwen4Error::Config(
                "invalid SSM inner and head geometry".into(),
            ));
        }
        let gdn_value_dim = gdn_inner / gdn_value_heads;
        let gdn_conv = uint("ssm.conv_kernel")? as usize;
        let experts = uint("expert_count")? as usize;
        let top_k = uint("expert_used_count")? as usize;
        let moe_intermediate = uint("expert_feed_forward_length")? as usize;
        let shared_intermediate = uint("expert_shared_feed_forward_length")? as usize;
        let hc = uint("hyper_connection.count")? as usize;
        let hc_lowrank = uint("hyper_connection.low_rank")? as usize;
        let ple_embed = (uint("embedding_length_per_layer_input")? as usize) * NGRAM_HEADS;
        let ngram_size = uint("ple.ngram_size")? as usize;
        let heads_per_ngram = uint("ple.heads_per_ngram")? as usize;
        let ple_layer = file
            .array(&key("ple.layers"))
            .and_then(|layers| layers.first())
            .and_then(oxide_io::GgufValue::as_u64)
            .map(|value| value as usize);
        let rope_dim = file.uint(&key("rope.dimension_count")).unwrap_or(0) as usize;
        let partial_rotary = if rope_dim > 0 && head_dim > 0 {
            rope_dim as f32 / head_dim as f32
        } else {
            1.0
        };
        let rope_theta = file.float(&key("rope.freq_base")).unwrap_or(10_000_000.0);
        let eps = file
            .float(&key("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let max_context = context_policy(uint("context_length")? as usize);
        let qsa_heads = file.uint(&key("attention.indexer.head_count")).unwrap_or(0) as usize;
        let qsa_head_dim = file.uint(&key("attention.indexer.key_length")).unwrap_or(0) as usize;
        let qsa_budget = file.uint(&key("attention.indexer.top_k")).unwrap_or(0) as usize;
        let qsa_kv_heads = if qsa_heads > 0 && qsa_head_dim > 0 {
            file.tensors()
                .iter()
                .find(|tensor| tensor.name.ends_with(".indexer.k_proj.weight"))
                .map_or(1, |tensor| (tensor.rows() / qsa_head_dim).max(1))
        } else {
            0
        };
        let ratios = file.array(&key("attention.compress_ratios"));
        let interval = file.uint(&key("full_attention_interval")).unwrap_or(0) as usize;
        let mut layer_kinds = Vec::with_capacity(layers);
        for index in 0..layers {
            let full = ratios
                .and_then(|ratios| ratios.get(index))
                .and_then(oxide_io::GgufValue::as_u64)
                .map_or_else(
                    || interval > 0 && ((index + 1) % interval == 0 || index + 1 == layers),
                    |ratio| ratio > 0,
                );
            layer_kinds.push(if full {
                LayerKind::Attention
            } else {
                LayerKind::Recurrent
            });
        }
        let qsa_ratio = ratios
            .and_then(|ratios| {
                ratios
                    .iter()
                    .filter_map(oxide_io::GgufValue::as_u64)
                    .find(|r| *r > 0)
            })
            .unwrap_or(4) as usize;
        let vocab = file
            .tensor("token_embd.weight")
            .map_or(0, oxide_io::GgufTensor::rows);
        let eos = file
            .uint("qwen4exp.ple.eos_token_id")
            .or_else(|| file.uint("tokenizer.ggml.eos_token_id"))
            .unwrap_or(0) as u32;
        Ok(Self {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            gdn_key_heads,
            gdn_value_heads,
            gdn_key_dim,
            gdn_value_dim,
            gdn_conv,
            vocab,
            experts,
            top_k,
            moe_intermediate,
            shared_intermediate,
            hc,
            hc_lowrank,
            ple_embed,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_base: file
                .tensor("per_layer_token_embd.weight")
                .map_or(0, |tensor| tensor.rows() / NGRAM_HEADS),
            ple_layer,
            ple_index: 0,
            partial_rotary,
            rope_theta,
            eps,
            bits: 0,
            group: 0,
            eos,
            layer_kinds,
            max_context,
            qsa_heads,
            qsa_kv_heads,
            qsa_head_dim,
            qsa_budget,
            qsa_ratio,
        })
    }

    /// Reads the fields from a normalized model config.
    ///
    /// # Errors
    /// Refuses a checkpoint that is not a 4-bit `Qwen4` `MoE` export.
    pub fn from_model(model: &ModelConfig) -> Result<Self> {
        if !model.model_type.contains("qwen4") {
            return Err(Qwen4Error::Family(format!(
                "model_type `{}`",
                model.model_type
            )));
        }
        if model.hidden_size == 0 || model.num_hidden_layers == 0 {
            return Err(Qwen4Error::Config("empty hidden or layer count".into()));
        }
        let quantization = model
            .quantization
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no quantization block".into()))?;
        if quantization.bits != 4 {
            return Err(Qwen4Error::Config(format!(
                "{} bits; this path implements 4-bit affine",
                quantization.bits
            )));
        }
        let head_dim = model
            .head_dim
            .unwrap_or(model.hidden_size / model.num_attention_heads.max(1));
        let kv_heads = model
            .num_key_value_heads
            .unwrap_or(model.num_attention_heads);
        let gdn_key_heads = int_field_or(model, "linear_num_key_heads", model.num_attention_heads);
        let gdn_value_heads = int_field_or(model, "linear_num_value_heads", kv_heads * 2);
        let gdn_key_dim = int_field_or(model, "linear_key_head_dim", 128);
        let gdn_value_dim = int_field_or(model, "linear_value_head_dim", 128);
        let gdn_conv = int_field_or(model, "linear_conv_kernel_dim", 4);
        let experts = model.experts();
        let top_k = model.experts_per_tok();
        let moe_intermediate = model.moe_intermediate_size.unwrap_or(0);
        let shared_intermediate = model.shared_expert_intermediate_size.unwrap_or(0);
        if experts == 0 || top_k == 0 || moe_intermediate == 0 || shared_intermediate == 0 {
            return Err(Qwen4Error::Config("missing MoE geometry".into()));
        }
        let hc = int_field(model, "hc_count")?;
        let hc_lowrank = int_field(model, "hc_lowrank")?;
        let ple_embed = model.ple_embed_dim.unwrap_or(0);
        let ngram_size = int_field(model, "ngram_size")?;
        let heads_per_ngram = int_field(model, "heads_per_ngram")?;
        let ngram_vocab_base = model.ngram_vocab_size_base.unwrap_or(0);
        let ple_layer = model
            .extra
            .get("ple_layer_ids")
            .and_then(|value| value.as_array())
            .and_then(|ids| ids.first())
            .and_then(serde_json::Value::as_u64)
            .map(|id| id.saturating_sub(1) as usize);
        let partial_rotary = model
            .extra
            .get("partial_rotary_factor")
            .or_else(|| {
                model
                    .rope_scaling
                    .as_ref()
                    .and_then(|value| value.get("partial_rotary_factor"))
            })
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1.0) as f32;
        let rope_theta = model
            .rope_scaling
            .as_ref()
            .and_then(|value| value.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(10_000_000.0);
        let mut layer_kinds = Vec::with_capacity(model.num_hidden_layers);
        for index in 0..model.num_hidden_layers {
            layer_kinds.push(model.layer_kind(index));
        }
        let eos = model.eos_token_ids().first().copied().unwrap_or(0);
        // The indexer geometry is optional; zero heads means a dense-attention checkpoint.
        let qsa_heads = int_field_or(model, "indexer_n_heads", 0);
        let qsa_kv_heads = int_field_or(model, "indexer_kv_heads", 0);
        let qsa_head_dim = int_field_or(model, "indexer_head_dim", 0);
        let qsa_budget = int_field_or(model, "indexer_budget", 0);
        let qsa_ratio = int_field_or(model, "indexer_compress_ratio", 0);
        Ok(Self {
            hidden: model.hidden_size,
            layers: model.num_hidden_layers,
            heads: model.num_attention_heads,
            kv_heads,
            head_dim,
            gdn_key_heads,
            gdn_value_heads,
            gdn_key_dim,
            gdn_value_dim,
            gdn_conv,
            vocab: model.vocab_size,
            experts,
            top_k,
            moe_intermediate,
            shared_intermediate,
            hc,
            hc_lowrank,
            ple_embed,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_base,
            ple_layer,
            ple_index: 0,
            partial_rotary,
            rope_theta,
            eps: 1e-6,
            bits: quantization.bits,
            group: quantization.group_size,
            eos,
            layer_kinds,
            max_context: context_policy(model.max_position_embeddings),
            qsa_heads,
            qsa_kv_heads,
            qsa_head_dim,
            qsa_budget,
            qsa_ratio,
        })
    }

    /// Width of the hyper-connected state.
    #[must_use]
    pub fn hc_width(&self) -> usize {
        self.hidden * self.hc
    }

    /// Complete blocks the indexer keeps per query row.
    #[must_use]
    pub fn qsa_top_blocks(&self) -> usize {
        self.qsa_budget.checked_div(self.qsa_ratio).unwrap_or(0)
    }

    /// Whether the checkpoint carries a usable indexer.
    #[must_use]
    pub fn has_qsa(&self) -> bool {
        self.qsa_heads > 0
            && self.qsa_kv_heads > 0
            && self.qsa_head_dim > 0
            && self.qsa_top_blocks() > 0
    }

    /// Rotary dimensions.
    #[must_use]
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32 * self.partial_rotary) as usize).max(2)
    }

    /// GDN concatenated convolution width.
    #[must_use]
    pub fn gdn_conv_dim(&self) -> usize {
        self.gdn_key_heads * self.gdn_key_dim * 2 + self.gdn_value_heads * self.gdn_value_dim
    }

    /// GDN key width, query and key halves combined.
    #[must_use]
    pub fn gdn_key(&self) -> usize {
        self.gdn_key_heads * self.gdn_key_dim
    }

    /// GDN value width.
    #[must_use]
    pub fn gdn_value(&self) -> usize {
        self.gdn_value_heads * self.gdn_value_dim
    }

    /// GDN convolution history this many scalars wide.
    #[must_use]
    pub fn gdn_conv_history(&self) -> usize {
        (self.gdn_conv - 1) * self.gdn_conv_dim()
    }
}

fn int_field(model: &ModelConfig, name: &str) -> Result<usize> {
    model
        .extra
        .get(name)
        .and_then(serde_json::Value::as_u64)
        .map(|value| value as usize)
        .ok_or_else(|| Qwen4Error::Config(format!("missing `{name}`")))
}

fn int_field_or(model: &ModelConfig, name: &str, fallback: usize) -> usize {
    model
        .extra
        .get(name)
        .and_then(serde_json::Value::as_u64)
        .map_or(fallback, |value| value as usize)
}

/// One quantized matrix as loaded from the checkpoint.
#[derive(Debug)]
struct QuantBuf {
    rows: usize,
    cols: usize,
    packed: Buffer,
    packed_at: usize,
    scales: Buffer,
    scales_at: usize,
    biases: Buffer,
    biases_at: usize,
    ggml: Option<GgmlType>,
}

impl QuantBuf {
    fn gpu(&self, bits: u8, group: usize) -> GpuAffine {
        if let Some(kind) = self.ggml {
            return GpuAffine::gguf_view(kind, self.rows, self.cols, &self.packed, self.packed_at);
        }
        GpuAffine::view(
            bits,
            group,
            self.rows,
            self.cols,
            &self.packed,
            self.packed_at,
            &self.scales,
            self.scales_at,
            &self.biases,
            self.biases_at,
        )
        .with_bf16_sides()
    }

    fn view(&self, bits: u8, group: usize, row: usize, rows: usize) -> GpuAffine {
        if let Some(kind) = self.ggml {
            let row_bytes = kind.row_bytes(self.cols).unwrap_or(0);
            return GpuAffine::gguf_view(
                kind,
                rows,
                self.cols,
                &self.packed,
                self.packed_at + row * row_bytes,
            );
        }
        let per_word = 8;
        let packed_row = self.cols / per_word * 4;
        let scale_row = self.cols / group * 2;
        GpuAffine::view(
            bits,
            group,
            rows,
            self.cols,
            &self.packed,
            self.packed_at + row * packed_row,
            &self.scales,
            self.scales_at + row * scale_row,
            &self.biases,
            self.biases_at + row * scale_row,
        )
        .with_bf16_sides()
    }
}

/// Ways per row cache set, so one collision does not evict a hot row.
const ROW_CACHE_WAYS: usize = 4;

/// One cache set: a few rows that share an index hash.
type RowCacheSet = [Option<(usize, Vec<f32>)>; ROW_CACHE_WAYS];

/// A bounded set-associative row cache with hit and miss counters.
#[derive(Debug)]
struct RowCache {
    sets: Vec<RowCacheSet>,
    hits: u64,
    misses: u64,
    preads: u64,
    bytes: u64,
}

impl RowCache {
    fn new(capacity: usize) -> Self {
        // Capacity counts rows, rounded down to whole sets.
        let sets = (capacity / ROW_CACHE_WAYS).max(1);
        Self {
            sets: vec![[None, None, None, None]; sets],
            hits: 0,
            misses: 0,
            preads: 0,
            bytes: 0,
        }
    }

    // A hit promotes the entry to the front way and copies it into the scratch.
    fn get_into(&mut self, id: usize, out: &mut Vec<f32>) -> bool {
        let index = id % self.sets.len();
        let way = self.sets[index]
            .iter()
            .position(|entry| matches!(entry, Some((cached, _)) if *cached == id));
        let Some(way) = way else {
            self.misses += 1;
            return false;
        };
        self.hits += 1;
        let set = &mut self.sets[index];
        set.swap(0, way);
        if let Some((_, row)) = &set[0] {
            out.clear();
            out.extend_from_slice(row);
        }
        true
    }

    fn contains(&self, id: usize) -> bool {
        let index = id % self.sets.len();
        self.sets[index]
            .iter()
            .any(|entry| matches!(entry, Some((cached, _)) if *cached == id))
    }

    fn peek(&self, id: usize) -> Option<&[f32]> {
        let index = id % self.sets.len();
        self.sets[index].iter().find_map(|entry| match entry {
            Some((cached, row)) if *cached == id => Some(row.as_slice()),
            _ => None,
        })
    }

    fn put(&mut self, id: usize, row: Vec<f32>) {
        let index = id % self.sets.len();
        let set = &mut self.sets[index];
        // An existing entry keeps its way, a fresh row takes the back way.
        if let Some(entry) = set
            .iter_mut()
            .find(|entry| matches!(entry, Some((cached, _)) if *cached == id))
        {
            *entry = Some((id, row));
            return;
        }
        let way = set
            .iter()
            .position(Option::is_none)
            .unwrap_or(ROW_CACHE_WAYS - 1);
        set[way] = Some((id, row));
    }
}

/// Row-packed copy of one table, read with a single pread per row.
#[derive(Debug, Clone)]
struct PackedRows {
    base: u64,
    stride: u64,
    packed_len: usize,
    side_len: usize,
}

/// Packed table bytes kept in host memory so row reads avoid pread.
#[derive(Debug)]
struct HostQuantMemory {
    map: Option<Arc<MappedFile>>,
    owned: Option<Vec<u8>>,
    weight: usize,
    scales: usize,
    biases: usize,
}

impl HostQuantMemory {
    fn bytes(&self) -> &[u8] {
        if let Some(owned) = &self.owned {
            owned
        } else {
            self.map.as_ref().expect("host table backing").as_slice()
        }
    }
}

/// A host-side quantized table addressed by absolute file offset or memory.
#[derive(Debug)]
pub struct HostQuant {
    file: Arc<File>,
    weight: u64,
    scales: u64,
    biases: u64,
    vocab: usize,
    cols: usize,
    group: usize,
    packed: Option<PackedRows>,
    memory: Option<Arc<HostQuantMemory>>,
    ggml: Option<GgmlType>,
    cache: Mutex<RowCache>,
}

impl HostQuant {
    // Reads one row into caller scratch, so a hit copies without allocating.
    pub(crate) fn row_into(&self, id: usize, out: &mut Vec<f32>) -> Result<()> {
        if id >= self.vocab {
            return Err(Qwen4Error::Config(format!(
                "row {id} outside table of {}",
                self.vocab
            )));
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
        if cache.get_into(id, out) {
            return Ok(());
        }
        if let Some(kind) = self.ggml {
            let row_bytes = kind
                .row_bytes(self.cols)
                .map_err(|error| Qwen4Error::Config(error.to_string()))?;
            let mut raw = vec![0u8; row_bytes];
            self.file
                .read_exact_at(&mut raw, self.weight + (id * row_bytes) as u64)
                .map_err(|source| Qwen4Error::Read {
                    path: PathBuf::from("<gguf host quant>"),
                    source,
                })?;
            out.resize(self.cols, 0.0);
            kind.decode_row(&raw, self.cols, out)
                .map_err(|error| Qwen4Error::Config(error.to_string()))?;
            cache.preads += 1;
            cache.bytes += row_bytes as u64;
            cache.put(id, out.clone());
            return Ok(());
        }
        // Resident tables dequantize straight from host bytes, no pread.
        if let Some(mem) = &self.memory {
            let words = self.cols / 8;
            let groups = self.cols / self.group;
            let bytes = mem.bytes();
            let at = mem.weight + id * words * 4;
            let side = mem.scales + id * groups * 2;
            let bias_at = mem.biases + id * groups * 2;
            dequant_row_into(
                &bytes[at..at + words * 4],
                &bytes[side..side + groups * 2],
                &bytes[bias_at..bias_at + groups * 2],
                self.cols,
                self.group,
                out,
            )?;
            cache.put(id, out.clone());
            return Ok(());
        }
        // Packed rows land in one read; the three slices share one buffer.
        if let Some(packed) = &self.packed {
            let mut raw = vec![0u8; packed.stride as usize];
            self.file
                .read_exact_at(&mut raw, packed.base + (id as u64) * packed.stride)
                .map_err(|source| Qwen4Error::Read {
                    path: PathBuf::from("<host quant>"),
                    source,
                })?;
            let words_end = packed.packed_len;
            let scales_end = words_end + packed.side_len;
            let biases_end = scales_end + packed.side_len;
            dequant_row_into(
                &raw[..words_end],
                &raw[words_end..scales_end],
                &raw[scales_end..biases_end],
                self.cols,
                self.group,
                out,
            )?;
            cache.preads += 1;
            cache.bytes += packed.stride;
            cache.put(id, out.clone());
            return Ok(());
        }
        let words = self.cols / 8;
        let groups = self.cols / self.group;
        let mut packed = vec![0u8; words * 4];
        let mut scale = vec![0u8; groups * 2];
        let mut bias = vec![0u8; groups * 2];
        self.file
            .read_exact_at(&mut packed, self.weight + (id * words * 4) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        self.file
            .read_exact_at(&mut scale, self.scales + (id * groups * 2) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        self.file
            .read_exact_at(&mut bias, self.biases + (id * groups * 2) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        dequant_row_into(&packed, &scale, &bias, self.cols, self.group, out)?;
        // Three reads brought this row in; charge them to the table.
        cache.preads += 3;
        cache.bytes += (packed.len() + scale.len() + bias.len()) as u64;
        cache.put(id, out.clone());
        Ok(())
    }

    // Copies cached rows into repeated destination slots in parallel.
    pub(crate) fn rows_into_bytes_copies(
        &self,
        ids: &[usize],
        dst: &mut [u8],
        row_bytes: usize,
        stride: usize,
        copies: usize,
    ) -> Result<bool> {
        // Fetch missing rows once across workers before taking the copy lock.
        let mut missing = Vec::new();
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
            let mut seen = std::collections::HashSet::new();
            for &id in ids {
                if id >= self.vocab {
                    return Err(Qwen4Error::Config(format!(
                        "row {id} outside table of {}",
                        self.vocab
                    )));
                }
                if cache.peek(id).is_none() && seen.insert(id) {
                    missing.push(id);
                }
            }
        }
        if !missing.is_empty() {
            let workers = std::thread::available_parallelism()
                .map_or(4, std::num::NonZeroUsize::get)
                .min(missing.len())
                .min(16)
                .max(1);
            let per = missing.len().div_ceil(workers);
            let fetched =
                std::thread::scope(|scope| -> Result<Vec<(usize, Vec<f32>, u64, u64)>> {
                    let mut handles = Vec::with_capacity(workers);
                    for part in missing.chunks(per) {
                        let ids_part = part;
                        handles.push(scope.spawn(
                            move || -> Result<(Vec<(usize, Vec<f32>)>, u64, u64)> {
                                let mut rows = Vec::with_capacity(ids_part.len());
                                let mut preads = 0u64;
                                let mut bytes = 0u64;
                                for &id in ids_part {
                                    let (row, p, b) = self.fetch_row(id)?;
                                    rows.push((id, row));
                                    preads += p;
                                    bytes += b;
                                }
                                Ok((rows, preads, bytes))
                            },
                        ));
                    }
                    let mut all = Vec::with_capacity(missing.len());
                    let mut preads = 0u64;
                    let mut bytes = 0u64;
                    for handle in handles {
                        match handle.join() {
                            Ok(result) => {
                                let (rows, p, b) = result?;
                                all.extend(rows);
                                preads += p;
                                bytes += b;
                            }
                            Err(_) => return Err(Qwen4Error::Config("row fetch panic".into())),
                        }
                    }
                    let mut cache = self
                        .cache
                        .lock()
                        .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
                    cache.preads += preads;
                    cache.bytes += bytes;
                    for (id, row) in all {
                        cache.put(id, row);
                    }
                    Ok(Vec::new())
                })?;
            let _ = fetched;
        }
        let cache = self
            .cache
            .lock()
            .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
        let mut slices = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(row) = cache.peek(id) else {
                return Ok(false);
            };
            if row.len() * 4 < row_bytes {
                return Err(Qwen4Error::Config("cached row shorter than copy".into()));
            }
            slices.push(&row[..row_bytes / 4]);
        }
        if copies == 0 || ids.is_empty() {
            return Ok(true);
        }
        let row_stride = row_bytes * copies;
        if row_stride > stride || dst.len() < ids.len() * stride {
            return Err(Qwen4Error::Config("embedding destination too small".into()));
        }
        // Small row sets skip thread spawn and copy inline under the same cache lock.
        if ids.len() <= 32 {
            for (row_index, row) in slices.iter().enumerate() {
                let src = bytemuck::cast_slice::<f32, u8>(*row);
                let base = row_index * stride;
                for copy in 0..copies {
                    let at = base + copy * row_bytes;
                    dst[at..at + row_bytes].copy_from_slice(src);
                }
            }
            return Ok(true);
        }
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(ids.len())
            .min(16)
            .max(1);
        let chunk_rows = ids.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut dst_rest = dst;
            for chunk in slices.chunks(chunk_rows) {
                let bytes = chunk.len() * stride;
                let (chunk_dst, rest) = dst_rest.split_at_mut(bytes);
                dst_rest = rest;
                scope.spawn(move || {
                    for (row_index, row) in chunk.iter().enumerate() {
                        let src = bytemuck::cast_slice::<f32, u8>(*row);
                        let base = row_index * stride;
                        for copy in 0..copies {
                            let at = base + copy * row_bytes;
                            chunk_dst[at..at + row_bytes].copy_from_slice(src);
                        }
                    }
                });
            }
        });
        Ok(true)
    }

    // Copies cached rows straight into caller bytes with one lock for the run.
    pub(crate) fn rows_into_bytes(
        &self,
        ids: &[usize],
        dst: &mut [u8],
        row_bytes: usize,
        stride: usize,
    ) -> Result<bool> {
        let cache = self
            .cache
            .lock()
            .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
        let mut slices = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(row) = cache.peek(id) else {
                return Ok(false);
            };
            if row.len() * 4 < row_bytes {
                return Err(Qwen4Error::Config("cached row shorter than copy".into()));
            }
            slices.push(&row[..row_bytes / 4]);
        }
        for (at, row) in slices.into_iter().enumerate() {
            let out = &mut dst[at * stride..at * stride + row_bytes];
            out.copy_from_slice(bytemuck::cast_slice::<f32, u8>(row));
        }
        Ok(true)
    }

    /// Pulls a resident table's mapped ranges into the system file cache.
    pub fn preload_pages(&self) {
        let Some(mem) = &self.memory else {
            return;
        };
        if mem.owned.is_some() {
            return;
        }
        let weight_len = self.vocab * (self.cols / 2);
        let side_len = self.vocab * (self.cols / self.group) * 2;
        let mut scratch = vec![0u8; 4 << 20];
        for (start, mut len) in [
            (mem.weight, weight_len),
            (mem.scales, side_len),
            (mem.biases, side_len),
        ] {
            let mut at = start as u64;
            while len > 0 {
                let take = len.min(scratch.len());
                if self.file.read_exact_at(&mut scratch[..take], at).is_err() {
                    break;
                }
                at += take as u64;
                len -= take;
            }
        }
    }

    /// Warms the row cache for `ids`, reading misses without holding the lock.
    pub(crate) fn prefetch(&self, ids: &[usize]) -> Result<()> {
        let workers = std::env::var("OXIDE_PLE_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        self.prefetch_with_workers(ids, workers.max(1))
    }

    /// Warms the row cache with a bounded number of fetch workers.
    pub(crate) fn prefetch_with_workers(&self, ids: &[usize], max_workers: usize) -> Result<()> {
        let mut unique: Vec<usize> = Vec::new();
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
            let mut seen = std::collections::HashSet::new();
            for &id in ids {
                if id >= self.vocab {
                    return Err(Qwen4Error::Config(format!(
                        "row {id} outside table of {}",
                        self.vocab
                    )));
                }
                if !cache.contains(id) && seen.insert(id) {
                    unique.push(id);
                }
            }
        }
        if unique.is_empty() {
            return Ok(());
        }
        unique.sort_unstable();
        let mut fetched = Vec::with_capacity(unique.len());
        let mut preads = 0u64;
        let mut bytes = 0u64;
        let timing = std::env::var_os("OXIDE_PREFILL_TIMING").is_some();
        let mark = std::time::Instant::now();
        let started = mark;
        let small_mapped = self.memory.is_some() && (2..=32).contains(&unique.len());
        if max_workers > 1 && (unique.len() >= 8 || small_mapped) {
            // Random file rows pay read latency, so fan them out across workers.
            let workers = max_workers.min(unique.len());
            let chunk = unique.len().div_ceil(workers);
            let results =
                std::thread::scope(|scope| -> Result<Vec<(usize, Vec<f32>, u64, u64)>> {
                    let mut handles = Vec::new();
                    for ids in unique.chunks(chunk) {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let (out, rows, read) = self.fetch_row(id)?;
                                local.push((id, out, rows, read));
                            }
                            Ok::<_, Qwen4Error>(local)
                        }));
                    }
                    let mut merged = Vec::with_capacity(unique.len());
                    for handle in handles {
                        match handle.join() {
                            Ok(result) => merged.extend(result?),
                            Err(_) => return Err(Qwen4Error::Config("PLE prefetch panic".into())),
                        }
                    }
                    Ok(merged)
                })?;
            for (id, out, rows, read) in results {
                preads += rows;
                bytes += read;
                fetched.push((id, out));
            }
        } else {
            for &id in &unique {
                let (out, rows, read) = self.fetch_row(id)?;
                preads += rows;
                bytes += read;
                fetched.push((id, out));
            }
        }
        if timing {
            eprintln!(
                "prefetch vocab={} ids={} preads={} fetch={:?}",
                self.vocab,
                unique.len(),
                preads,
                started.elapsed()
            );
        }
        let _ = mark;
        let insert_mark = std::time::Instant::now();
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
        cache.preads += preads;
        cache.bytes += bytes;
        for (id, row) in fetched {
            cache.put(id, row);
        }
        if timing {
            eprintln!("prefetch insert={:?}", insert_mark.elapsed());
        }
        Ok(())
    }

    /// Returns the unique ids in `ids` that are not in the cache yet.
    pub(crate) fn missing_ids(&self, ids: &[usize]) -> Result<Vec<usize>> {
        let mut unique = Vec::new();
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
            let mut seen = std::collections::HashSet::new();
            for &id in ids {
                if id >= self.vocab {
                    return Err(Qwen4Error::Config(format!(
                        "row {id} outside table of {}",
                        self.vocab
                    )));
                }
                if !cache.contains(id) && seen.insert(id) {
                    unique.push(id);
                }
            }
        }
        Ok(unique)
    }

    /// Reads one row from the file without touching the cache.
    pub(crate) fn fetch_row(&self, id: usize) -> Result<(Vec<f32>, u64, u64)> {
        let mut out = Vec::new();
        if let Some(mem) = &self.memory {
            let words = self.cols / 8;
            let groups = self.cols / self.group;
            if mem.owned.is_some() {
                let bytes = mem.bytes();
                let at = mem.weight + id * words * 4;
                let side = mem.scales + id * groups * 2;
                let bias_at = mem.biases + id * groups * 2;
                dequant_row_into(
                    &bytes[at..at + words * 4],
                    &bytes[side..side + groups * 2],
                    &bytes[bias_at..bias_at + groups * 2],
                    self.cols,
                    self.group,
                    &mut out,
                )?;
                return Ok((out, 0, (words * 4 + groups * 4) as u64));
            }
            // Mapped tables read the row bytes directly, with no per-row syscalls.
            let bytes = mem.bytes();
            let w_at = mem.weight + id * words * 4;
            let s_at = mem.scales + id * groups * 2;
            let b_at = mem.biases + id * groups * 2;
            dequant_row_into(
                &bytes[w_at..w_at + words * 4],
                &bytes[s_at..s_at + groups * 2],
                &bytes[b_at..b_at + groups * 2],
                self.cols,
                self.group,
                &mut out,
            )?;
            return Ok((out, 0, (words * 4 + groups * 4) as u64));
        }
        if let Some(packed) = &self.packed {
            let mut raw = vec![0u8; packed.stride as usize];
            self.file
                .read_exact_at(&mut raw, packed.base + (id as u64) * packed.stride)
                .map_err(|source| Qwen4Error::Read {
                    path: PathBuf::from("<host quant>"),
                    source,
                })?;
            let words_end = packed.packed_len;
            let scales_end = words_end + packed.side_len;
            let biases_end = scales_end + packed.side_len;
            dequant_row_into(
                &raw[..words_end],
                &raw[words_end..scales_end],
                &raw[scales_end..biases_end],
                self.cols,
                self.group,
                &mut out,
            )?;
            return Ok((out, 1, packed.stride));
        }
        let words = self.cols / 8;
        let groups = self.cols / self.group;
        let mut packed = vec![0u8; words * 4];
        let mut scale = vec![0u8; groups * 2];
        let mut bias = vec![0u8; groups * 2];
        self.file
            .read_exact_at(&mut packed, self.weight + (id * words * 4) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        self.file
            .read_exact_at(&mut scale, self.scales + (id * groups * 2) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        self.file
            .read_exact_at(&mut bias, self.biases + (id * groups * 2) as u64)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("<host quant>"),
                source,
            })?;
        dequant_row_into(&packed, &scale, &bias, self.cols, self.group, &mut out)?;
        let bytes = (packed.len() + scale.len() + bias.len()) as u64;
        Ok((out, 3, bytes))
    }

    /// Puts rows fetched by `fetch_row` into the cache and accounts the reads.
    pub(crate) fn store_rows(
        &self,
        rows: Vec<(usize, Vec<f32>)>,
        preads: u64,
        bytes: u64,
    ) -> Result<()> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| Qwen4Error::Config("host row cache poisoned".into()))?;
        cache.preads += preads;
        cache.bytes += bytes;
        for (id, row) in rows {
            cache.put(id, row);
        }
        Ok(())
    }

    pub(crate) fn row(&self, id: usize) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.row_into(id, &mut out)?;
        Ok(out)
    }

    /// Row cache hits and misses since this table was opened.
    #[must_use]
    pub fn cache_stats(&self) -> (u64, u64) {
        self.cache
            .lock()
            .map_or((0, 0), |cache| (cache.hits, cache.misses))
    }

    /// `pread` calls and bytes read since this table was opened.
    #[must_use]
    pub fn read_stats(&self) -> (u64, u64) {
        self.cache
            .lock()
            .map_or((0, 0), |cache| (cache.preads, cache.bytes))
    }
}

pub(crate) fn dequant_row_into(
    packed: &[u8],
    scale: &[u8],
    bias: &[u8],
    cols: usize,
    group: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    let words = cols / 8;
    if packed.len() != words * 4 {
        return Err(Qwen4Error::Config("packed row is the wrong length".into()));
    }
    if cols % group != 0 || group % 8 != 0 {
        return Err(Qwen4Error::Config("packed group is not whole words".into()));
    }
    out.clear();
    out.resize(cols, 0.0);
    if group == 64 {
        let groups = cols / 64;
        for g in 0..groups {
            let at = g * 2;
            let s = bf16_to_f32(u16::from_le_bytes([scale[at], scale[at + 1]]));
            let b = bf16_to_f32(u16::from_le_bytes([bias[at], bias[at + 1]]));
            let base_word = g * 8;
            for w in 0..8 {
                let word = base_word + w;
                let base = word * 4;
                let raw = u32::from_le_bytes([
                    packed[base],
                    packed[base + 1],
                    packed[base + 2],
                    packed[base + 3],
                ]);
                let index = word * 8;
                let mut shift = 0u32;
                for nibble in 0..8 {
                    let code = ((raw >> shift) & 0xf) as f32;
                    out[index + nibble] = code * s + b;
                    shift += 4;
                }
            }
        }
        return Ok(());
    }
    let words_per_group = group / 8;
    let groups = cols / group;
    let mut word = 0usize;
    for g in 0..groups {
        let at = g * 2;
        let s = bf16_to_f32(u16::from_le_bytes([scale[at], scale[at + 1]]));
        let b = bf16_to_f32(u16::from_le_bytes([bias[at], bias[at + 1]]));
        for _ in 0..words_per_group {
            let base = word * 4;
            let raw = u32::from_le_bytes([
                packed[base],
                packed[base + 1],
                packed[base + 2],
                packed[base + 3],
            ]);
            let index = word * 8;
            for nibble in 0..8 {
                let code = ((raw >> (nibble * 4)) & 0xf) as f32;
                out[index + nibble] = code * s + b;
            }
            word += 1;
        }
    }
    Ok(())
}

/// Source scales and biases are BF16; widening is the exact bit shift MLX uses.
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn upload_f32_buffer(device: &Device, values: &[f32]) -> Result<Buffer> {
    device.upload(bytemuck::cast_slice(values)).map_err(Into::into)
}

/// Hyper-connection weights for one residual block.
#[derive(Debug)]
pub struct HyperWeights {
    /// Grouped norm over the hyper state.
    pub norm: Vec<f32>,
    /// Low-rank mix-down matrix.
    pub down: GpuAffine,
    /// Per-copy injection matrix, absent on the final mixer.
    pub inject: Option<GpuAffine>,
    /// Mix-up matrix back to the hyper width.
    pub up: GpuAffine,
}

/// Gated `DeltaNet` weights.
#[derive(Debug)]
pub struct GdnWeights {
    /// Depthwise convolution.
    pub conv: Vec<f32>,
    /// Per-head log decay.
    pub a_log: Vec<f32>,
    /// Per-head time step bias.
    pub dt_bias: Vec<f32>,
    /// Output norm.
    pub norm: Vec<f32>,
    /// Packed q, k and v projection.
    pub in_qkv: GpuAffine,
    /// Output gate projection.
    pub in_z: GpuAffine,
    /// Decay projection.
    pub in_a: GpuAffine,
    /// Beta projection.
    pub in_b: GpuAffine,
    /// Output projection.
    pub out_proj: GpuAffine,
}

/// Low-rank adapter for the attention input and output projections.
#[derive(Debug)]
pub struct AttnLora {
    /// Concatenated q, k and v down matrices.
    pub qkv_a: Buffer,
    /// Concatenated q, k and v up matrices.
    pub qkv_b: Buffer,
    /// Output down matrix.
    pub o_a: Buffer,
    /// Output up matrix.
    pub o_b: Buffer,
    /// Adapter rank.
    pub rank: usize,
    /// Alpha over rank.
    pub scale: f32,
    /// Whether the F16 prefill copy already contains the merged update.
    pub prefill_merged: bool,
}

/// Full-attention weights.
#[derive(Debug)]
pub struct AttnWeights {
    /// `QSA` indexer, absent on dense checkpoints.
    pub indexer: Option<IndexerWeights>,
    /// Query and gate projection.
    pub q: GpuAffine,
    /// Key projection.
    pub k: GpuAffine,
    /// Value projection.
    pub v: GpuAffine,
    /// Output projection.
    pub o: GpuAffine,
    /// Query norm.
    pub q_norm: Vec<f32>,
    /// Key norm.
    pub k_norm: Vec<f32>,
    /// Optional attention adapter.
    pub lora: Option<AttnLora>,
}

/// `QSA` indexer weights for one full-attention layer.
#[derive(Debug)]
pub struct IndexerWeights {
    /// Fused query and key projection, `(heads + kv_heads) * head_dim` rows.
    pub index_qk: GpuAffine,
    /// Query norm over one indexer head.
    pub q_norm: Vec<f32>,
    /// Key norm over one indexer head.
    pub k_norm: Vec<f32>,
}

/// Natural-order tiled 4-bit planes for routed and shared experts.
#[derive(Clone, Debug)]
pub struct Tiled4 {
    /// Packed plane buffer.
    pub plane: Buffer,
    /// Per-unit bf16 scale and bias words.
    pub meta: Buffer,
    /// Padded row count of the source matrix.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
}

/// Routed and shared expert weights.
#[derive(Debug)]
pub struct MoeWeights {
    /// Router matrix, unquantized.
    pub router: Vec<f32>,
    /// Router matrix as original BF16 bits for the batched path.
    pub router_bits: Vec<u16>,
    /// Shared gate projection.
    pub shared_gate: GpuAffine,
    /// Shared up projection.
    pub shared_up: GpuAffine,
    /// Shared down projection.
    pub shared_down: GpuAffine,
    /// Scalar gate on the shared expert.
    pub shared_gate_scalar: GpuAffine,
    /// Routed gate projections, one per expert.
    pub experts_gate: Vec<GpuAffine>,
    /// Routed up projections, one per expert.
    pub experts_up: Vec<GpuAffine>,
    /// Routed down projections, one per expert.
    pub experts_down: Vec<GpuAffine>,
    /// Natural tiled routed gate planes.
    pub gate_tiled: Option<Tiled4>,
    /// Natural tiled routed up planes.
    pub up_tiled: Option<Tiled4>,
    /// Natural tiled routed down planes.
    pub down_tiled: Option<Tiled4>,
    /// Natural tiled shared gate planes.
    pub shared_gate_tiled: Option<Tiled4>,
    /// Natural tiled shared up planes.
    pub shared_up_tiled: Option<Tiled4>,
    /// Natural tiled shared down planes.
    pub shared_down_tiled: Option<Tiled4>,
}

/// One n-gram table, addressed by file offset.
#[derive(Debug)]
pub struct NgramTable {
    /// Row lookup.
    pub rows: HostQuant,
    /// Head vocabulary.
    pub vocab: usize,
}

/// PLE weights for a single decoder layer.
#[derive(Debug)]
pub struct PleWeights {
    /// Key projection.
    pub key: GpuAffine,
    /// Value projection.
    pub value: GpuAffine,
    /// Key norm.
    pub norm_key: Vec<f32>,
    /// Query norm.
    pub norm_query: Vec<f32>,
    /// Convolution norm.
    pub norm_conv: Vec<f32>,
    /// Depthwise short convolution.
    pub conv: Vec<f32>,
    /// Sixteen n-gram tables.
    pub tables: Vec<NgramTable>,
}

/// One decoder layer.
#[derive(Debug)]
pub struct Qwen4Layer {
    /// Mixer kind.
    pub kind: LayerKind,
    /// Attention residual mixer.
    pub attn_hc: HyperWeights,
    /// MLP residual mixer.
    pub mlp_hc: HyperWeights,
    /// GDN branch, present on recurrent layers.
    pub gdn: Option<GdnWeights>,
    /// Attention branch, present on full-attention layers.
    pub attn: Option<AttnWeights>,
    /// Routed and shared experts.
    pub moe: MoeWeights,
    /// PLE branch, present on the configured layer.
    pub ple: Option<PleWeights>,
}

/// Repack the dense projections into half precision, which measures neutral until the tile grows.
const HALF_DENSE_WEIGHTS: bool = false;
/// Keep the largest GDN projection in half while the rest stays quantized.
const HALF_GDN_QKV: bool = true;
/// Keep the GDN Z projection in half while the rest stays quantized.
const HALF_GDN_Z: bool = true;
/// Keep GDN projections in half only as budget allows.
const HALF_GDN_OUT: bool = false;
/// Keep attention Q/K/V/O in half so LoRA can merge into prefill weights.
const HALF_ATTN_WEIGHTS: bool = true;
/// Keep the attention output projection in half when budget allows.
const HALF_ATTN_O: bool = true;
/// Keep the fused hyper up projection in half; its quantized kernel is prefill-bound.
const HALF_HYPER_UP: bool = false;
/// Keep the hyper down projection in half; it shares the same prefill GEMM.
const HALF_HYPER_DOWN: bool = false;
/// Keep shared-expert projections in half after the higher-impact copies.
const HALF_SHARED: bool = false;
/// Dense projections keep a tiled 4-bit copy for short verify blocks.
const TILED_DENSE_WEIGHTS: bool = true;

fn repack_one(w: &mut GpuAffine, device: &Device, half: bool) -> Result<()> {
    let mut repacked = if half { w.with_half(device)? } else { w.clone() };
    if TILED_DENSE_WEIGHTS {
        repacked = repacked.with_tiled(device)?;
    }
    *w = repacked;
    Ok(())
}

impl Qwen4Layer {
    /// Repacks the dense projections into half, because their dequant is a third of the tile.
    fn repack_dense(&mut self, device: &Device, hidden: usize) -> Result<()> {
        if let Some(gdn) = &mut self.gdn {
            repack_one(&mut gdn.in_qkv, device, HALF_DENSE_WEIGHTS || HALF_GDN_QKV)?;
            repack_one(&mut gdn.in_z, device, HALF_DENSE_WEIGHTS || HALF_GDN_Z)?;
            repack_one(&mut gdn.in_a, device, HALF_DENSE_WEIGHTS)?;
            repack_one(&mut gdn.in_b, device, HALF_DENSE_WEIGHTS)?;
            repack_one(&mut gdn.out_proj, device, HALF_DENSE_WEIGHTS || HALF_GDN_OUT)?;
        }
        if let Some(attn) = &mut self.attn {
            for w in [&mut attn.q, &mut attn.k, &mut attn.v] {
                repack_one(w, device, HALF_DENSE_WEIGHTS || HALF_ATTN_WEIGHTS)?;
            }
            repack_one(
                &mut attn.o,
                device,
                HALF_DENSE_WEIGHTS || HALF_ATTN_O,
            )?;
            if let Some(indexer) = &mut attn.indexer {
                repack_one(&mut indexer.index_qk, device, HALF_DENSE_WEIGHTS)?;
            }
        }
        if let Some(ple) = &mut self.ple {
            for w in [&mut ple.key, &mut ple.value] {
                repack_one(w, device, HALF_DENSE_WEIGHTS)?;
            }
        }
        // Shared expert and hyper down mixers run through the same dense tile.
        for w in [
            &mut self.moe.shared_gate,
            &mut self.moe.shared_up,
            &mut self.moe.shared_down,
        ] {
            repack_one(w, device, HALF_DENSE_WEIGHTS || HALF_SHARED)?;
        }
        // Hyper up weights repack into interleaved 16-column tiles.
        for hc in [&mut self.attn_hc, &mut self.mlp_hc] {
            if HALF_DENSE_WEIGHTS || HALF_HYPER_UP {
                let half = oxide_ops::quant_kernels::repack_half_hyper(device, &hc.up, hidden)?;
                hc.up.w16 = Some(half);
                hc.up.w16_rows = hc.up.rows;
            }
            if TILED_DENSE_WEIGHTS {
                hc.up = hc.up.with_tiled(device)?;
            }
        }
        // Hyper down includes the inject rows in the same base tensor.
        for hc in [&mut self.attn_hc, &mut self.mlp_hc] {
            let inject_rows = hc.inject.as_ref().map_or(0, |inject| inject.rows);
            if inject_rows == 0 {
                continue;
            }
            let d = &hc.down;
            let full = GpuAffine::view(
                d.bits,
                d.group,
                d.rows + inject_rows,
                d.cols,
                &d.packed,
                d.packed_offset,
                &d.scales,
                d.scales_offset,
                &d.biases,
                d.biases_offset,
            )
            .with_bf16_sides();
            if HALF_DENSE_WEIGHTS || HALF_HYPER_DOWN {
                let half = full.with_half(device)?;
                hc.down.w16 = half.w16;
                hc.down.w16_rows = half.w16_rows;
            }
            if TILED_DENSE_WEIGHTS {
                let tiled = full.with_tiled(device)?;
                hc.down.tiled = tiled.tiled;
                hc.down.tiled_meta = tiled.tiled_meta;
                hc.down.tiled_rows = tiled.tiled_rows;
            }
        }
        Ok(())
    }
}

/// Buffers one dense layer group streams into.
#[derive(Clone, Debug)]
pub struct DenseSlot {
    /// Packed 4-bit codes.
    pub packed: Buffer,
    /// Per-group scales.
    pub scales: Buffer,
    /// Per-group biases.
    pub biases: Buffer,
}

/// One slab read that fills part of a dense arena slot.
#[derive(Clone, Debug)]
pub struct DenseFill {
    /// Tensor name in the slab manifest.
    pub name: String,
    /// Byte offset of the payload.
    pub start: u64,
    /// Payload length.
    pub span: u64,
    /// 0 packed, 1 scales, 2 biases.
    pub role: u8,
    /// Destination offset inside the slot buffer.
    pub at: usize,
}

/// Dense groups that stream from a slab, one group per layer plus the tail.
#[derive(Clone, Debug)]
pub struct DenseStream {
    /// Fills for each group, in pack order.
    pub groups: Vec<Vec<DenseFill>>,
    /// Group holding the final mixer and the output head.
    pub final_group: usize,
    /// Arena slots, reused round-robin.
    pub slots: Vec<DenseSlot>,
}

/// Completion flag for a background PLE row prefetch.
#[derive(Debug, Default)]
struct PlePrefetchDone {
    done: Mutex<bool>,
    ready: Condvar,
}

impl PlePrefetchDone {
    fn finish(&self) {
        if let Ok(mut done) = self.done.lock() {
            *done = true;
            self.ready.notify_all();
        }
    }

    fn wait(&self) {
        if let Ok(mut done) = self.done.lock() {
            while !*done {
                match self.ready.wait(done) {
                    Ok(next) => done = next,
                    Err(_) => return,
                }
            }
        }
    }
}

/// Tracks one pending prompt prefetch so prefill can join it.
#[derive(Debug, Default)]
struct PlePrefetchGate {
    embed: Mutex<Option<(u64, Arc<PlePrefetchDone>)>>,
    ple: Mutex<Option<(u64, Arc<PlePrefetchDone>)>>,
}

fn register_prefetch(
    slot: &Mutex<Option<(u64, Arc<PlePrefetchDone>)>>,
    hash: u64,
) -> Arc<PlePrefetchDone> {
    let done = Arc::new(PlePrefetchDone::default());
    if let Ok(mut pending) = slot.lock() {
        *pending = Some((hash, Arc::clone(&done)));
    }
    done
}

fn wait_prefetch(slot: &Mutex<Option<(u64, Arc<PlePrefetchDone>)>>, tokens: &[u32]) {
    let hash = ple_prompt_hash(tokens);
    let done = slot.lock().ok().and_then(|pending| {
        pending
            .as_ref()
            .filter(|(at, _)| *at == hash)
            .map(|(_, done)| Arc::clone(done))
    });
    let Some(done) = done else {
        return;
    };
    done.wait();
    if let Ok(mut pending) = slot.lock() {
        let clear = pending
            .as_ref()
            .is_some_and(|(at, current)| *at == hash && Arc::ptr_eq(current, &done));
        if clear {
            *pending = None;
        }
    }
}

fn ple_prompt_hash(tokens: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// All resident Qwen4 weights.
#[derive(Debug)]
pub struct Qwen4Weights {
    /// Runtime config.
    pub config: Qwen4Config,
    /// Metal device.
    pub device: Arc<Device>,
    /// Token embedding table.
    pub embed: HostQuant,
    /// Output head.
    pub lm_head: GpuAffine,
    /// Final hyper-connection mixer.
    pub final_mixer: HyperWeights,
    /// Dense layer groups streamed from a slab, absent when they stay eager.
    pub dense: Option<DenseStream>,
    /// Decoder layers.
    pub layers: Vec<Qwen4Layer>,
    /// Pending prompt prefetch coordination.
    prefetch_gate: Arc<PlePrefetchGate>,
}

fn release_affine(affine: &GpuAffine) {
    affine.packed.release_pages();
    affine.scales.release_pages();
    affine.biases.release_pages();
}

fn release_hyper(hyper: &HyperWeights) {
    release_affine(&hyper.down);
    release_affine(&hyper.up);
    if let Some(inject) = &hyper.inject {
        release_affine(inject);
    }
}

impl Qwen4Weights {
    /// Whether any attention layer carries a PEFT adapter.
    #[must_use]
    pub fn has_lora(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.attn.as_ref().is_some_and(|attn| attn.lora.is_some()))
    }

    /// Bytes held by one affine weight.
    fn affine_amount(weight: &GpuAffine) -> usize {
        if weight.is_gguf() {
            return weight.packed_bytes();
        }
        let packed = weight.rows * (weight.cols * usize::from(weight.bits)).div_ceil(8);
        let side = weight.rows * weight.cols.div_ceil(weight.group) * 2;
        packed + side * 2
    }

    /// Whether any resident weight uses native GGUF blocks.
    #[must_use]
    pub fn has_gguf(&self) -> bool {
        self.lm_head.is_gguf()
            || self.layers.iter().any(|layer| {
                layer.moe.shared_gate.is_gguf()
                    || layer.moe.experts_gate.iter().any(GpuAffine::is_gguf)
                    || layer.attn.as_ref().is_some_and(|attn| attn.q.is_gguf())
            })
    }

    /// Bytes held by every Metal weight buffer in the model.
    #[must_use]
    pub fn gpu_bytes(&self) -> usize {
        let mut bytes = Self::affine_amount(&self.lm_head);
        bytes += Self::affine_amount(&self.final_mixer.down);
        if let Some(inject) = &self.final_mixer.inject {
            bytes += Self::affine_amount(inject);
        }
        bytes += Self::affine_amount(&self.final_mixer.up);
        for layer in &self.layers {
            for hyper in [&layer.attn_hc, &layer.mlp_hc] {
                bytes += Self::affine_amount(&hyper.down);
                if let Some(inject) = &hyper.inject {
                    bytes += Self::affine_amount(inject);
                }
                bytes += Self::affine_amount(&hyper.up);
            }
            if let Some(gdn) = &layer.gdn {
                for weight in [&gdn.in_qkv, &gdn.in_z, &gdn.in_a, &gdn.in_b, &gdn.out_proj] {
                    bytes += Self::affine_amount(weight);
                }
            }
            if let Some(attn) = &layer.attn {
                for weight in [&attn.q, &attn.k, &attn.v, &attn.o] {
                    bytes += Self::affine_amount(weight);
                }
            }
            for weight in [
                &layer.moe.shared_gate,
                &layer.moe.shared_up,
                &layer.moe.shared_down,
                &layer.moe.shared_gate_scalar,
            ] {
                bytes += Self::affine_amount(weight);
            }
            for weight in layer
                .moe
                .experts_gate
                .iter()
                .chain(&layer.moe.experts_up)
                .chain(&layer.moe.experts_down)
            {
                bytes += Self::affine_amount(weight);
            }
            if let Some(ple) = &layer.ple {
                bytes += Self::affine_amount(&ple.key) + Self::affine_amount(&ple.value);
            }
        }
        bytes
    }

    /// Pages the PLE tables into the file cache across one worker per table.
    pub fn preload_ple_pages(&self) {
        self.embed.preload_pages();
        std::thread::scope(|scope| {
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    for table in &ple.tables {
                        let rows = &table.rows;
                        scope.spawn(move || rows.preload_pages());
                    }
                }
            }
        });
    }

    /// Starts prompt embedding and PLE prefetches in the background.
    pub fn spawn_prefetch_ple_prompt(self: &Arc<Self>, tokens: Vec<u32>) {
        let hash = ple_prompt_hash(&tokens);
        let embed_done = register_prefetch(&self.prefetch_gate.embed, hash);
        let ple_done = register_prefetch(&self.prefetch_gate.ple, hash);
        let weights = Arc::clone(self);
        let embed_tokens = tokens.clone();
        let embed_worker = Arc::clone(&embed_done);
        let embed = std::thread::Builder::new()
            .name("oxide-embed-prefetch".to_string())
            .spawn(move || {
                weights.prefetch_embed_prompt(&embed_tokens);
                embed_worker.finish();
            });
        if embed.is_err() {
            embed_done.finish();
        }
        let weights = Arc::clone(self);
        let ple_worker = Arc::clone(&ple_done);
        let ple = std::thread::Builder::new()
            .name("oxide-ple-prefetch".to_string())
            .spawn(move || {
                weights.prefetch_ple_tables_prompt(&tokens);
                ple_worker.finish();
            });
        if ple.is_err() {
            ple_done.finish();
        }
    }

    /// Waits for a matching embedding prefetch so row copies hit the cache.
    pub(crate) fn wait_embed_prefetch(&self, tokens: &[u32]) {
        wait_prefetch(&self.prefetch_gate.embed, tokens);
    }

    /// Waits for a matching PLE prefetch so its row cache is ready.
    pub(crate) fn wait_ple_prefetch(&self, tokens: &[u32]) {
        wait_prefetch(&self.prefetch_gate.ple, tokens);
    }

    /// Warms the token embedding rows for a prompt chunk.
    pub fn prefetch_embed_prompt(&self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let limit = tokens.len().min(crate::qwen4_gpu::PREFILL_BATCH);
        let embed_ids: Vec<usize> = tokens[..limit]
            .iter()
            .map(|&token| token as usize)
            .collect();
        let _ = self.embed.prefetch_with_workers(&embed_ids, 16);
    }

    /// Warms the host PLE row cache for a prompt's first prefill chunk.
    ///
    /// Safe to call concurrently with the engine: it only reads immutable tables
    /// and locks each table's row cache briefly.
    pub fn prefetch_ple_tables_prompt(&self, tokens: &[u32]) {
        let Some(layer) = self.config.ple_layer else {
            return;
        };
        let Some(ple) = self.layers.get(layer).and_then(|layer| layer.ple.as_ref()) else {
            return;
        };
        if tokens.is_empty() || ple.tables.iter().any(|table| table.rows.ggml.is_some()) {
            return;
        }
        let limit = tokens.len().min(crate::qwen4_gpu::PREFILL_BATCH);
        let config = &self.config;
        let mults: Vec<Vec<u64>> = (0..NGRAM_HEADS)
            .map(|head| multipliers(config, head / config.heads_per_ngram + 2))
            .collect();
        let mut picks: Vec<Vec<usize>> = (0..ple.tables.len())
            .map(|_| Vec::with_capacity(limit))
            .collect();
        let eos = config.eos;
        let mut history = [eos; 3];
        let mut segment = 0u32;
        for &token in &tokens[..limit] {
            let mut shifted = [eos; 4];
            shifted[0] = token;
            shifted[1] = history[0];
            if segment >= 1 {
                shifted[2] = history[1];
            }
            if segment >= 2 {
                shifted[3] = history[2];
            }
            for (head, table) in ple.tables.iter().enumerate() {
                let ngram = head / config.heads_per_ngram + 2;
                let mut mixed = 0u64;
                for shift in 0..ngram {
                    mixed ^= u64::from(shifted[shift]).wrapping_mul(mults[head][shift]);
                }
                picks[head].push((mixed % table.vocab as u64) as usize);
            }
            history[2] = history[1];
            history[1] = history[0];
            history[0] = token;
            segment = if token == eos {
                0
            } else {
                (segment + 1).min(3)
            };
        }
        std::thread::scope(|scope| {
            for (head, table) in ple.tables.iter().enumerate() {
                let mut ids = std::mem::take(&mut picks[head]);
                ids.sort_unstable();
                ids.dedup();
                let rows = &table.rows;
                scope.spawn(move || {
                    let _ = rows.prefetch(&ids);
                });
            }
        });
    }

    /// Warms the host PLE and embedding row caches for a prompt chunk.
    pub fn prefetch_ple_prompt(&self, tokens: &[u32]) {
        self.prefetch_embed_prompt(tokens);
        self.prefetch_ple_tables_prompt(tokens);
    }

    /// Marks every resident weight buffer empty so the driver can reclaim it.
    pub fn release_pages(&self) {
        release_affine(&self.lm_head);
        release_hyper(&self.final_mixer);
        for layer in &self.layers {
            release_hyper(&layer.attn_hc);
            release_hyper(&layer.mlp_hc);
            if let Some(gdn) = &layer.gdn {
                release_affine(&gdn.in_qkv);
                release_affine(&gdn.in_z);
                release_affine(&gdn.in_a);
                release_affine(&gdn.in_b);
                release_affine(&gdn.out_proj);
            }
            if let Some(attn) = &layer.attn {
                release_affine(&attn.q);
                release_affine(&attn.k);
                release_affine(&attn.v);
                release_affine(&attn.o);
            }
            release_affine(&layer.moe.shared_gate);
            release_affine(&layer.moe.shared_up);
            release_affine(&layer.moe.shared_down);
            release_affine(&layer.moe.shared_gate_scalar);
            for tiled in [
                layer.moe.gate_tiled.as_ref(),
                layer.moe.up_tiled.as_ref(),
                layer.moe.down_tiled.as_ref(),
                layer.moe.shared_gate_tiled.as_ref(),
                layer.moe.shared_up_tiled.as_ref(),
                layer.moe.shared_down_tiled.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                tiled.plane.release_pages();
                tiled.meta.release_pages();
            }
            for expert in &layer.moe.experts_gate {
                release_affine(expert);
            }
            for expert in &layer.moe.experts_up {
                release_affine(expert);
            }
            for expert in &layer.moe.experts_down {
                release_affine(expert);
            }
            if let Some(ple) = &layer.ple {
                release_affine(&ple.key);
                release_affine(&ple.value);
            }
        }
    }

    /// Loads every text tensor and skips the vision tower.
    ///
    /// # Errors
    /// Returns a typed error when the checkpoint is incomplete or a tensor
    /// violates the 4-bit geometry.
    pub fn load(dir: &Path) -> Result<Self> {
        if is_gguf_source(dir) {
            return Self::load_gguf(dir);
        }
        Self::load_inner(dir, None, None, None)
    }

    /// Loads a GGUF checkpoint, its metadata and native block weights.
    ///
    /// # Errors
    /// Returns an error for unsupported tensors, missing roles or malformed
    /// GGUF metadata.
    pub fn load_gguf(path: &Path) -> Result<Self> {
        let file = oxide_io::GgufFile::open(path)?;
        let config = Qwen4Config::from_gguf(&file)?;
        let device = Arc::new(Device::system_default()?);
        let mut quant = HashMap::new();
        let mut host = HashMap::new();
        let mut ngram = HashMap::new();

        let embed_tensor = file.require("token_embd.weight")?;
        let embed = gguf_host_quant(&file, embed_tensor, embed_tensor.rows(), 0)?;

        if let Some(ple_layer) = config.ple_layer {
            let table = file.require("per_layer_token_embd.weight")?;
            let rows = table.rows() / NGRAM_HEADS;
            if rows == 0 {
                return Err(Qwen4Error::Shape {
                    name: table.name.clone(),
                    reason: "PLE table has fewer rows than heads".into(),
                });
            }
            for head in 0..NGRAM_HEADS {
                let key =
                    format!("model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.{head}");
                ngram.insert(key, (gguf_host_quant(&file, table, rows, head)?, rows));
            }
        }

        let head_name = if file.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = gguf_quant(&file, &device, head_name)?.gpu(0, 0);
        {
            let prefix = "model.hyper_connection_mixer";
            host.insert(
                format!("{prefix}.hc_norm"),
                gguf_vector(&file, "output_hc_norm.weight")?,
            );
            quant.insert(
                format!("{prefix}.input_mix_weight_down"),
                gguf_quant(&file, &device, "output_hc_down.weight")?,
            );
            quant.insert(
                format!("{prefix}.input_mix_weight_up"),
                gguf_quant(&file, &device, "output_hc_up.weight")?,
            );
        }
        let final_mixer = hyper(
            &mut quant,
            &mut host,
            "model.hyper_connection_mixer",
            &config,
            false,
        )?;

        let mut layers = Vec::with_capacity(config.layers);
        for index in 0..config.layers {
            let prefix = format!("model.layers.{index}");
            let blk = format!("blk.{index}");
            let kind = config.layer_kinds[index];
            for (name, gguf) in [
                ("attn_hyper_connection", "hc_attn"),
                ("mlp_hyper_connection", "hc_ffn"),
            ] {
                let p = format!("{prefix}.{name}");
                host.insert(
                    format!("{p}.hc_norm"),
                    gguf_vector(&file, &format!("{blk}.{gguf}_norm.weight"))?,
                );
                let fused = format!("{blk}.{gguf}_down_inject.weight");
                let down = if file.tensor(&fused).is_some() {
                    gguf_quant(&file, &device, &fused)?
                } else {
                    let down_name = format!("{blk}.{gguf}_down.weight");
                    let inject_name = format!("{blk}.{gguf}_inject.weight");
                    gguf_combined(&file, &device, &[&down_name, &inject_name])?
                };
                quant.insert(format!("{p}.input_mix_weight_down"), down);
                quant.insert(
                    format!("{p}.input_mix_weight_up"),
                    gguf_quant(&file, &device, &format!("{blk}.{gguf}_up.weight"))?,
                );
            }
            let attn_hc = hyper(
                &mut quant,
                &mut host,
                &format!("{prefix}.attn_hyper_connection"),
                &config,
                true,
            )?;
            let mlp_hc = hyper(
                &mut quant,
                &mut host,
                &format!("{prefix}.mlp_hyper_connection"),
                &config,
                true,
            )?;

            let gdn = if kind == LayerKind::Recurrent {
                let p = format!("{prefix}.linear_attn");
                let qkv_rows = config.gdn_conv_dim();
                let fused_qkv = format!("{blk}.attn_qkv_gate.weight");
                if file.tensor(&fused_qkv).is_some() {
                    let qkv_gate = gguf_quant(&file, &device, &fused_qkv)?;
                    if qkv_gate.rows != qkv_rows + config.gdn_value() {
                        return Err(Qwen4Error::Shape {
                            name: fused_qkv,
                            reason: format!(
                                "rows {} do not match qkv {} plus gate {}",
                                qkv_gate.rows,
                                qkv_rows,
                                config.gdn_value()
                            ),
                        });
                    }
                    quant.insert(
                        format!("{p}.in_proj_qkv"),
                        gguf_slice(&qkv_gate, 0, qkv_rows),
                    );
                    quant.insert(
                        format!("{p}.in_proj_z"),
                        gguf_slice(&qkv_gate, qkv_rows, config.gdn_value()),
                    );
                } else {
                    quant.insert(
                        format!("{p}.in_proj_qkv"),
                        gguf_quant(&file, &device, &format!("{blk}.attn_qkv.weight"))?,
                    );
                    quant.insert(
                        format!("{p}.in_proj_z"),
                        gguf_quant(&file, &device, &format!("{blk}.attn_gate.weight"))?,
                    );
                }
                let fused_beta = format!("{blk}.ssm_beta_alpha.weight");
                if file.tensor(&fused_beta).is_some() {
                    let beta_alpha = gguf_quant(&file, &device, &fused_beta)?;
                    if beta_alpha.rows != config.gdn_value_heads * 2 {
                        return Err(Qwen4Error::Shape {
                            name: fused_beta,
                            reason: "rows do not match beta and alpha heads".into(),
                        });
                    }
                    quant.insert(
                        format!("{p}.in_proj_b"),
                        gguf_slice(&beta_alpha, 0, config.gdn_value_heads),
                    );
                    quant.insert(
                        format!("{p}.in_proj_a"),
                        gguf_slice(&beta_alpha, config.gdn_value_heads, config.gdn_value_heads),
                    );
                } else {
                    quant.insert(
                        format!("{p}.in_proj_b"),
                        gguf_quant(&file, &device, &format!("{blk}.ssm_beta.weight"))?,
                    );
                    quant.insert(
                        format!("{p}.in_proj_a"),
                        gguf_quant(&file, &device, &format!("{blk}.ssm_alpha.weight"))?,
                    );
                }
                quant.insert(
                    format!("{p}.out_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.ssm_out.weight"))?,
                );
                host.insert(
                    format!("{p}.conv1d"),
                    gguf_vector(&file, &format!("{blk}.ssm_conv1d.weight"))?,
                );
                host.insert(
                    format!("{p}.A_log"),
                    gguf_vector(&file, &format!("{blk}.ssm_a"))?,
                );
                host.insert(
                    format!("{p}.dt_bias"),
                    gguf_vector(&file, &format!("{blk}.ssm_dt.bias"))?,
                );
                host.insert(
                    format!("{p}.norm"),
                    gguf_vector(&file, &format!("{blk}.ssm_norm.weight"))?,
                );
                Some(gdn(
                    &mut quant,
                    &mut host,
                    &format!("{prefix}.linear_attn"),
                    &config,
                )?)
            } else {
                None
            };

            let attn = if kind == LayerKind::Attention {
                let p = format!("{prefix}.self_attn");
                quant.insert(
                    format!("{p}.q_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.attn_q.weight"))?,
                );
                quant.insert(
                    format!("{p}.k_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.attn_k.weight"))?,
                );
                quant.insert(
                    format!("{p}.v_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.attn_v.weight"))?,
                );
                quant.insert(
                    format!("{p}.o_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.attn_output.weight"))?,
                );
                host.insert(
                    format!("{p}.q_norm"),
                    gguf_vector(&file, &format!("{blk}.attn_q_norm.weight"))?,
                );
                host.insert(
                    format!("{p}.k_norm"),
                    gguf_vector(&file, &format!("{blk}.attn_k_norm.weight"))?,
                );
                if config.has_qsa() {
                    let q = file.require(&format!("{blk}.indexer.q_proj.weight"))?;
                    let k = file.require(&format!("{blk}.indexer.k_proj.weight"))?;
                    if q.kind != k.kind || q.cols() != k.cols() {
                        return Err(Qwen4Error::Shape {
                            name: format!("{blk}.indexer.q_proj.weight"),
                            reason: "Q and K indexer projections need one format and width".into(),
                        });
                    }
                    let kind = q.kind.ok_or_else(|| {
                        Qwen4Error::Config(format!("unsupported indexer type {}", q.type_id))
                    })?;
                    let mut bytes = file.read_tensor(&q.name)?;
                    bytes.extend_from_slice(&file.read_tensor(&k.name)?);
                    let rows = q.rows() + k.rows();
                    let packed = copy_buffer(&device, &bytes, "index_qk")?;
                    quant.insert(
                        format!("{p}.indexer.index_qk_proj"),
                        QuantBuf {
                            rows,
                            cols: q.cols(),
                            packed: packed.clone(),
                            packed_at: 0,
                            scales: packed.clone(),
                            scales_at: 0,
                            biases: packed.clone(),
                            biases_at: 0,
                            ggml: Some(kind),
                        },
                    );
                    host.insert(
                        format!("{p}.indexer.q_layernorm"),
                        gguf_vector(&file, &format!("{blk}.indexer.q_norm.weight"))?,
                    );
                    host.insert(
                        format!("{p}.indexer.k_layernorm"),
                        gguf_vector(&file, &format!("{blk}.indexer.k_norm.weight"))?,
                    );
                }
                Some(attn(
                    &mut quant,
                    &mut host,
                    &format!("{prefix}.self_attn"),
                    &config,
                )?)
            } else {
                None
            };

            let mp = format!("{prefix}.mlp");
            quant.insert(
                format!("{mp}.shared_expert.gate_proj"),
                gguf_quant(&file, &device, &format!("{blk}.ffn_gate_shexp.weight"))?,
            );
            quant.insert(
                format!("{mp}.shared_expert.up_proj"),
                gguf_quant(&file, &device, &format!("{blk}.ffn_up_shexp.weight"))?,
            );
            quant.insert(
                format!("{mp}.shared_expert.down_proj"),
                gguf_quant(&file, &device, &format!("{blk}.ffn_down_shexp.weight"))?,
            );
            quant.insert(
                format!("{mp}.shared_expert_gate"),
                gguf_quant(&file, &device, &format!("{blk}.ffn_gate_inp_shexp.weight"))?,
            );
            for (target, source) in [
                ("switch_mlp.gate_proj", "ffn_gate_exps.weight"),
                ("switch_mlp.up_proj", "ffn_up_exps.weight"),
                ("switch_mlp.down_proj", "ffn_down_exps.weight"),
            ] {
                quant.insert(
                    format!("{mp}.{target}"),
                    gguf_quant(&file, &device, &format!("{blk}.{source}"))?,
                );
            }
            host.insert(
                format!("{mp}.gate"),
                gguf_vector(&file, &format!("{blk}.ffn_gate_inp.weight"))?,
            );
            let moe_weights = moe(
                &mut quant,
                &mut host,
                &device,
                &format!("{prefix}.mlp"),
                &config,
                None,
            )?;

            let ple = if config.ple_layer == Some(index) {
                let p = format!("{prefix}.ple");
                quant.insert(
                    format!("{p}.key_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.ple_key.weight"))?,
                );
                quant.insert(
                    format!("{p}.value_proj"),
                    gguf_quant(&file, &device, &format!("{blk}.ple_value.weight"))?,
                );
                host.insert(
                    format!("{p}.norm_key"),
                    gguf_vector(&file, &format!("{blk}.ple_norm_key.weight"))?,
                );
                host.insert(
                    format!("{p}.norm_query"),
                    gguf_vector(&file, &format!("{blk}.ple_norm_query.weight"))?,
                );
                host.insert(
                    format!("{p}.norm_conv"),
                    gguf_vector(&file, &format!("{blk}.ple_norm_conv.weight"))?,
                );
                host.insert(
                    format!("{p}.conv1d"),
                    gguf_vector(&file, &format!("{blk}.ple_conv1d.weight"))?,
                );
                Some(ple(
                    &mut quant,
                    &mut host,
                    &ngram,
                    &format!("{prefix}.ple"),
                    &config,
                    HOST_ROW_CACHE_ROWS,
                )?)
            } else {
                None
            };
            layers.push(Qwen4Layer {
                kind,
                attn_hc,
                mlp_hc,
                gdn,
                attn,
                moe: moe_weights,
                ple,
            });
        }
        Ok(Self {
            config,
            device,
            embed,
            lm_head,
            final_mixer,
            dense: None,
            layers,
            prefetch_gate: Arc::new(PlePrefetchGate::default()),
        })
    }

    /// Loads the checkpoint together with a PEFT LoRA attention adapter.
    ///
    /// # Errors
    /// Returns a typed error when the adapter config or tensors are unsupported.
    pub fn load_with_lora(dir: &Path, lora_dir: &Path) -> Result<Self> {
        Self::load_inner(dir, None, None, Some(lora_dir))
    }

    /// Loads the checkpoint with a streamed expert arena of `expert_slots` slots.
    ///
    /// Resident expert tensors are skipped; each layer allocates its own arena.
    ///
    /// # Errors
    /// Returns a typed error when the checkpoint is incomplete or a tensor
    /// violates the 4-bit geometry.
    pub fn load_with_slots(dir: &Path, expert_slots: Option<usize>) -> Result<Self> {
        Self::load_inner(dir, expert_slots, None, None)
    }

    /// Loads the checkpoint with dense layer groups streamed from `slab`.
    ///
    /// # Errors
    /// Returns a typed error when no expert arena is requested, the slab is
    /// missing a dense tensor, or the checkpoint is otherwise incomplete.
    pub fn load_with_dense_slab(
        dir: &Path,
        slab: &Path,
        expert_slots: Option<usize>,
    ) -> Result<Self> {
        if expert_slots.is_none() {
            return Err(Qwen4Error::Config(
                "dense streaming needs a streamed expert arena".into(),
            ));
        }
        Self::load_inner(dir, expert_slots, Some(slab), None)
    }

    fn load_inner(
        dir: &Path,
        expert_slots: Option<usize>,
        dense_slab: Option<&Path>,
        lora_dir: Option<&Path>,
    ) -> Result<Self> {
        let model = ModelConfig::from_dir(dir)?;
        let config = Qwen4Config::from_model(&model)?;
        let device = Arc::new(Device::system_default()?);
        let shards = shard_paths(dir)?;
        if shards.is_empty() && dense_slab.is_none() {
            return Err(Qwen4Error::Family("no safetensors shards".into()));
        }
        // The dense plan needs the slab manifest before any tensor is read.
        let slab = match dense_slab {
            Some(path) => Some(SlabIndex::open(path)?),
            None => None,
        };
        // The slab plan caps rows across heads; split the cap per table.
        let ple_cache_rows = slab
            .as_ref()
            .and_then(|(index, _)| index.ple_cache)
            .map_or(HOST_ROW_CACHE_ROWS, |plan| {
                (plan.cap_rows as usize / NGRAM_HEADS).max(1)
            });
        let mut dense_meta = Vec::new();
        let mut quant = HashMap::new();
        let mut host = HashMap::new();
        let mut embed = None;
        let mut ngram = HashMap::new();
        if shards.is_empty() {
            // A slab on its own carries every tensor the shard loop would read.
            if let (Some((index, reader)), Some(path)) = (&slab, dense_slab) {
                slab_only_tables(
                    index,
                    reader,
                    path,
                    config.group,
                    &mut dense_meta,
                    &mut host,
                    &mut embed,
                )?;
            }
        }
        for path in &shards {
            let shard = Shard::open(path)?;
            for tensor in shard.tensors() {
                let name = tensor.name.to_string();
                if name.contains("vision") {
                    continue;
                }
                if name.starts_with("model.embed_tokens.") {
                    if name.ends_with(".weight") {
                        embed = Some(host_quant(&shard, "model.embed_tokens", config.group)?);
                    }
                    continue;
                }
                if slab.is_none()
                    && name.contains(".ple.ple_embedding.ngram_embedding.")
                    && name.ends_with(".weight")
                {
                    let prefix = name.trim_end_matches(".weight").to_string();
                    if let Some((table, vocab)) = host_ngram(&shard, &prefix, config.group)? {
                        ngram.insert(prefix, (table, vocab));
                    }
                    continue;
                }
                if name.contains(".mlp.switch_mlp.") && expert_slots.is_some() {
                    continue;
                }
                if name.ends_with(".scales") || name.ends_with(".biases") {
                    continue;
                }
                if name.ends_with(".weight") && tensor.info.dtype == "U32" {
                    let prefix = name.trim_end_matches(".weight").to_string();
                    if slab.is_some() {
                        // Dense weights move into the arena, so only the shape is needed here.
                        let words = tensor.info.shape.last().copied().unwrap_or(0);
                        if words == 0 {
                            return Err(Qwen4Error::Shape {
                                name: prefix,
                                reason: "zero columns".into(),
                            });
                        }
                        let rows = tensor.info.numel() / words;
                        dense_meta.push((prefix, rows, words * 8));
                    } else {
                        quant.insert(
                            prefix.clone(),
                            quant_buf(&shard, &prefix, &device, config.group)?,
                        );
                    }
                    continue;
                }
                if name.ends_with(".weight")
                    || name.ends_with(".A_log")
                    || name.ends_with(".dt_bias")
                {
                    let prefix = name.trim_end_matches(".weight").to_string();
                    let values = if tensor.info.dtype == "BF16" {
                        decode_bf16(tensor.bytes())
                    } else if tensor.info.dtype == "F32" {
                        decode_f32(tensor.bytes())
                    } else {
                        continue;
                    };
                    host.insert(prefix, values);
                }
            }
        }
        // PLE tables come from the slab when one is open, packed rows first.
        if let (Some((index, reader)), Some(path)) = (&slab, dense_slab) {
            slab_ngram_tables(index, reader, path, config.group, &mut ngram)?;
        }
        let dense = match (&slab, dense_meta.is_empty()) {
            (Some((index, _)), false) => {
                let (bufs, stream) = dense_stream(&device, index, &dense_meta, &config)?;
                quant.extend(bufs);
                Some(stream)
            }
            _ => None,
        };
        let embed = embed.ok_or_else(|| Qwen4Error::Tensor("model.embed_tokens".into()))?;
        let mut lm_head = quant
            .remove("lm_head")
            .ok_or_else(|| Qwen4Error::Tensor("lm_head".into()))?
            .gpu(config.bits, config.group);
        let mut final_mixer = hyper(
            &mut quant,
            &mut host,
            "model.hyper_connection_mixer",
            &config,
            false,
        )?;
        let mut layers = Vec::with_capacity(config.layers);
        for index in 0..config.layers {
            let prefix = format!("model.layers.{index}");
            let kind = config.layer_kinds[index];
            let attn_hc = hyper(
                &mut quant,
                &mut host,
                &format!("{prefix}.attn_hyper_connection"),
                &config,
                true,
            )?;
            let mlp_hc = hyper(
                &mut quant,
                &mut host,
                &format!("{prefix}.mlp_hyper_connection"),
                &config,
                true,
            )?;
            let gdn = if kind == LayerKind::Recurrent {
                Some(gdn(
                    &mut quant,
                    &mut host,
                    &format!("{prefix}.linear_attn"),
                    &config,
                )?)
            } else {
                None
            };
            let attn = if kind == LayerKind::Attention {
                Some(attn(
                    &mut quant,
                    &mut host,
                    &format!("{prefix}.self_attn"),
                    &config,
                )?)
            } else {
                None
            };
            let moe = moe(
                &mut quant,
                &mut host,
                &device,
                &format!("{prefix}.mlp"),
                &config,
                expert_slots,
            )?;
            let ple = if config.ple_layer == Some(index) {
                Some(ple(
                    &mut quant,
                    &mut host,
                    &ngram,
                    &format!("{prefix}.ple"),
                    &config,
                    ple_cache_rows,
                )?)
            } else {
                None
            };
            layers.push(Qwen4Layer {
                kind,
                attn_hc,
                mlp_hc,
                gdn,
                attn,
                moe,
                ple,
            });
        }
        // Dormant until the dense tile covers more rows: a 64-row tile re-reads each weight
        // 64 times per pass, so the wider half copy loses its ALU gain to that traffic.
        for layer in &mut layers {
            layer.repack_dense(&device, config.hidden)?;
        }
        if HALF_DENSE_WEIGHTS {
            let half = oxide_ops::quant_kernels::repack_half_hyper(
                &device,
                &final_mixer.up,
                config.hidden,
            )?;
            final_mixer.up.w16 = Some(half);
            final_mixer.up.w16_rows = final_mixer.up.rows;
            final_mixer.down = final_mixer.down.with_half(&device)?;
        }
        if TILED_DENSE_WEIGHTS {
            final_mixer.up = final_mixer.up.with_tiled(&device)?;
            final_mixer.down = final_mixer.down.with_tiled(&device)?;
        }
        // DFlash2's selector reads the target output head through the tiled kernel.
        lm_head = lm_head.with_tiled(&device)?;
        if let Some(lora_dir) = lora_dir {
            let loras = load_attention_lora(&device, &config, lora_dir)?;
            let merge_mask = std::env::var("OXIDE_LORA_MERGE_LAYERS")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(u64::MAX);
            for (i, lora) in loras.into_iter().enumerate() {
                if let Some(mut lora) = lora {
                    let attn = layers[i].attn.as_mut().ok_or_else(|| {
                        Qwen4Error::Config("LoRA tensors target a non-attention layer".into())
                    })?;
                    if (merge_mask & (1u64 << i)) != 0 {
                        lora.prefill_merged = merge_attention_lora(&device, attn, &lora)?;
                    }
                    attn.lora = Some(lora);
                }
            }
        }
        Ok(Self {
            config,
            device,
            embed,
            lm_head,
            final_mixer,
            dense,
            layers,
            prefetch_gate: Arc::new(PlePrefetchGate::default()),
        })
    }
}

fn is_gguf_source(path: &Path) -> bool {
    oxide_io::is_gguf_path(path)
}

fn gguf_quant(file: &oxide_io::GgufFile, device: &Device, name: &str) -> Result<QuantBuf> {
    let tensor = file
        .tensor(name)
        .ok_or_else(|| Qwen4Error::Tensor(name.to_string()))?;
    let kind = tensor.kind.ok_or_else(|| {
        Qwen4Error::Config(format!(
            "tensor `{name}` uses unsupported GGUF type {}",
            tensor.type_id
        ))
    })?;
    let cols = tensor.cols();
    let rows = tensor.rows();
    if kind.row_bytes(cols).is_err() {
        return Err(Qwen4Error::Shape {
            name: name.to_string(),
            reason: format!("row width {cols} is not whole {} blocks", kind.name()),
        });
    }
    let bytes = file.read_tensor(name)?;
    let packed = copy_buffer(device, &bytes, name)?;
    Ok(QuantBuf {
        rows,
        cols,
        packed: packed.clone(),
        packed_at: 0,
        scales: packed.clone(),
        scales_at: 0,
        biases: packed,
        biases_at: 0,
        ggml: Some(kind),
    })
}

fn gguf_combined(file: &oxide_io::GgufFile, device: &Device, names: &[&str]) -> Result<QuantBuf> {
    let mut kind = None;
    let mut cols = 0usize;
    let mut rows = 0usize;
    let mut bytes = Vec::new();
    for name in names {
        let tensor = file
            .tensor(name)
            .ok_or_else(|| Qwen4Error::Tensor((*name).to_string()))?;
        let current = tensor.kind.ok_or_else(|| {
            Qwen4Error::Config(format!(
                "tensor `{name}` uses unsupported GGUF type {}",
                tensor.type_id
            ))
        })?;
        if let Some(expected) = kind {
            if current != expected || cols != tensor.cols() {
                return Err(Qwen4Error::Shape {
                    name: (*name).to_string(),
                    reason: "fused GGUF tensors need the same type and width".into(),
                });
            }
        } else {
            kind = Some(current);
            cols = tensor.cols();
        }
        rows += tensor.rows();
        bytes.extend_from_slice(&file.read_tensor(name)?);
    }
    let kind = kind.ok_or_else(|| Qwen4Error::Config("empty GGUF fusion".into()))?;
    let packed = copy_buffer(device, &bytes, names.first().copied().unwrap_or("gguf"))?;
    Ok(QuantBuf {
        rows,
        cols,
        packed: packed.clone(),
        packed_at: 0,
        scales: packed.clone(),
        scales_at: 0,
        biases: packed,
        biases_at: 0,
        ggml: Some(kind),
    })
}

fn gguf_slice(buffer: &QuantBuf, row: usize, rows: usize) -> QuantBuf {
    let kind = buffer.ggml.expect("GGUF slice needs a GGUF source");
    let row_bytes = kind.row_bytes(buffer.cols).unwrap_or(0);
    QuantBuf {
        rows,
        cols: buffer.cols,
        packed: buffer.packed.clone(),
        packed_at: buffer.packed_at + row * row_bytes,
        scales: buffer.packed.clone(),
        scales_at: 0,
        biases: buffer.packed.clone(),
        biases_at: 0,
        ggml: Some(kind),
    }
}

fn gguf_vector(file: &oxide_io::GgufFile, name: &str) -> Result<Vec<f32>> {
    let tensor = file
        .tensor(name)
        .ok_or_else(|| Qwen4Error::Tensor(name.to_string()))?;
    let kind = tensor.kind.ok_or_else(|| {
        Qwen4Error::Config(format!(
            "tensor `{name}` uses unsupported GGUF type {}",
            tensor.type_id
        ))
    })?;
    let bytes = file.read_tensor(name)?;
    kind.dequantize(&bytes, tensor.rows(), tensor.cols())
        .map_err(|error| Qwen4Error::Shape {
            name: name.to_string(),
            reason: error.to_string(),
        })
}

fn gguf_host_quant(
    file: &oxide_io::GgufFile,
    tensor: &oxide_io::GgufTensor,
    vocab: usize,
    head: usize,
) -> Result<HostQuant> {
    let kind = tensor.kind.ok_or_else(|| {
        Qwen4Error::Config(format!(
            "tensor `{}` uses unsupported GGUF type {}",
            tensor.name, tensor.type_id
        ))
    })?;
    let row_bytes = kind
        .row_bytes(tensor.cols())
        .map_err(|error| Qwen4Error::Shape {
            name: tensor.name.clone(),
            reason: error.to_string(),
        })?;
    let path = file
        .paths()
        .get(tensor.file)
        .ok_or_else(|| Qwen4Error::Config("GGUF tensor file is absent".into()))?;
    let source = Arc::new(File::open(path).map_err(|source| Qwen4Error::Read {
        path: path.clone(),
        source,
    })?);
    let per_head_rows = tensor.rows() / NGRAM_HEADS;
    let row_start = if per_head_rows == 0 {
        0
    } else {
        head * per_head_rows
    };
    Ok(HostQuant {
        file: source,
        weight: tensor.data_offset + (row_start * row_bytes) as u64,
        scales: 0,
        biases: 0,
        vocab,
        cols: tensor.cols(),
        group: 0,
        packed: None,
        memory: None,
        ggml: Some(kind),
        cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
    })
}

fn merge_attention_lora(device: &Device, attn: &AttnWeights, lora: &AttnLora) -> Result<bool> {
    let (Some(q), Some(k), Some(v)) = (&attn.q.w16, &attn.k.w16, &attn.v.w16) else {
        return Ok(false);
    };
    oxide_ops::quant_kernels::merge_lora_half(
        device,
        q,
        attn.q.rows,
        attn.q.cols,
        &lora.qkv_a,
        0,
        &lora.qkv_b,
        0,
        lora.scale,
    )?;
    oxide_ops::quant_kernels::merge_lora_half(
        device,
        k,
        attn.k.rows,
        attn.k.cols,
        &lora.qkv_a,
        32 * attn.k.cols * 4,
        &lora.qkv_b,
        attn.q.rows * 32 * 4,
        lora.scale,
    )?;
    oxide_ops::quant_kernels::merge_lora_half(
        device,
        v,
        attn.v.rows,
        attn.v.cols,
        &lora.qkv_a,
        64 * attn.v.cols * 4,
        &lora.qkv_b,
        (attn.q.rows + attn.k.rows) * 32 * 4,
        lora.scale,
    )?;
    if let Some(o) = &attn.o.w16 {
        oxide_ops::quant_kernels::merge_lora_half(
            device,
            o,
            attn.o.rows,
            attn.o.cols,
            &lora.o_a,
            0,
            &lora.o_b,
            0,
            lora.scale,
        )?;
    }
    Ok(true)
}

fn load_attention_lora(
    device: &Device,
    config: &Qwen4Config,
    lora_dir: &Path,
) -> Result<Vec<Option<AttnLora>>> {
    let cfg_text = std::fs::read_to_string(lora_dir.join("adapter_config.json"))
        .map_err(|err| Qwen4Error::Config(format!("adapter config read: {err}")))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
        .map_err(|err| Qwen4Error::Config(format!("adapter config: {err}")))?;
    let rank = cfg
        .get("r")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| Qwen4Error::Config("adapter rank missing".into()))? as usize;
    let alpha = cfg
        .get("lora_alpha")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| Qwen4Error::Config("adapter alpha missing".into()))?;
    if rank != 32 || alpha != 64.0 {
        return Err(Qwen4Error::Config(
            "only rank 32 alpha 64 attention adapters are supported".into(),
        ));
    }
    let mut targets = cfg
        .get("target_modules")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| Qwen4Error::Config("adapter targets missing".into()))?
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    targets.sort_unstable();
    if targets != ["k_proj", "o_proj", "q_proj", "v_proj"] {
        return Err(Qwen4Error::Config(
            "only q, k, v and o attention adapters are supported".into(),
        ));
    }
    for key in ["rank_pattern", "alpha_pattern"] {
        if let Some(value) = cfg.get(key) {
            if !value.as_object().is_some_and(serde_json::Map::is_empty) {
                return Err(Qwen4Error::Config(
                    "adapter patterns are unsupported".into(),
                ));
            }
        }
    }
    if cfg.get("bias").and_then(serde_json::Value::as_str) != Some("none")
        || cfg.get("use_dora").and_then(serde_json::Value::as_bool) == Some(true)
        || cfg.get("use_rslora").and_then(serde_json::Value::as_bool) == Some(true)
    {
        return Err(Qwen4Error::Config("unsupported adapter variant".into()));
    }
    let scale = (alpha / rank as f64) as f32;
    let hidden = config.hidden;
    let q_width = config.heads * config.head_dim;
    let q_full = q_width * 2;
    let kv = config.kv_heads * config.head_dim;
    let shard = Shard::open(lora_dir.join("adapter_model.safetensors"))?;
    let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
        let tensor = shard
            .tensor(name)
            .ok_or_else(|| Qwen4Error::Tensor(format!("missing LoRA tensor {name}")))?;
        if tensor.info.dtype != "F32" || tensor.info.shape != shape {
            return Err(Qwen4Error::Config(format!(
                "LoRA tensor {name} has {:?} {:?}",
                tensor.info.dtype, tensor.info.shape
            )));
        }
        let bytes = tensor.bytes();
        if bytes.len() != shape.iter().product::<usize>() * 4 {
            return Err(Qwen4Error::Config(format!("truncated LoRA tensor {name}")));
        }
        Ok(decode_f32(bytes))
    };
    let mut out: Vec<Option<AttnLora>> = (0..config.layers).map(|_| None).collect();
    for layer in 0..config.layers {
        let prefix = format!("base_model.model.model.language_model.layers.{layer}.self_attn");
        let has_any = ["q_proj", "k_proj", "v_proj", "o_proj"]
            .iter()
            .any(|module| {
                shard
                    .tensor(&format!("{prefix}.{module}.lora_A.weight"))
                    .is_some()
            });
        if !has_any {
            continue;
        }
        let q_a = get(&format!("{prefix}.q_proj.lora_A.weight"), &[32, hidden])?;
        let q_b = get(&format!("{prefix}.q_proj.lora_B.weight"), &[q_full, 32])?;
        let k_a = get(&format!("{prefix}.k_proj.lora_A.weight"), &[32, hidden])?;
        let k_b = get(&format!("{prefix}.k_proj.lora_B.weight"), &[kv, 32])?;
        let v_a = get(&format!("{prefix}.v_proj.lora_A.weight"), &[32, hidden])?;
        let v_b = get(&format!("{prefix}.v_proj.lora_B.weight"), &[kv, 32])?;
        let o_a = get(&format!("{prefix}.o_proj.lora_A.weight"), &[32, q_width])?;
        let o_b = get(&format!("{prefix}.o_proj.lora_B.weight"), &[hidden, 32])?;
        let mut qkv_a = Vec::with_capacity(3 * 32 * hidden);
        qkv_a.extend_from_slice(&q_a);
        qkv_a.extend_from_slice(&k_a);
        qkv_a.extend_from_slice(&v_a);
        let mut qkv_b = Vec::with_capacity((q_full + 2 * kv) * 32);
        qkv_b.extend_from_slice(&q_b);
        qkv_b.extend_from_slice(&k_b);
        qkv_b.extend_from_slice(&v_b);
        out[layer] = Some(AttnLora {
            qkv_a: upload_f32_buffer(device, &qkv_a)?,
            qkv_b: upload_f32_buffer(device, &qkv_b)?,
            o_a: upload_f32_buffer(device, &o_a)?,
            o_b: upload_f32_buffer(device, &o_b)?,
            rank,
            scale,
            prefill_merged: false,
        });
    }
    Ok(out)
}

fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|source| Qwen4Error::Read {
        path: dir.to_path_buf(),
        source,
    })? {
        let entry = entry.map_err(|source| Qwen4Error::Read {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn host_quant(shard: &Shard, prefix: &str, group: usize) -> Result<HostQuant> {
    let weight = shard
        .tensor(&format!("{prefix}.weight"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.weight")))?;
    let scales = shard
        .tensor(&format!("{prefix}.scales"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.scales")))?;
    let biases = shard
        .tensor(&format!("{prefix}.biases"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.biases")))?;
    let shape = &weight.info.shape;
    if shape.len() != 2 {
        return Err(Qwen4Error::Shape {
            name: prefix.to_string(),
            reason: "host quant must be two dimensional".into(),
        });
    }
    let file = Arc::new(File::open(shard.path()).map_err(|source| Qwen4Error::Read {
        path: shard.path().to_path_buf(),
        source,
    })?);
    let weight_at = weight.file_offset;
    let scales_at = scales.file_offset;
    let biases_at = biases.file_offset;
    let weight_len = weight.info.byte_len();
    let scales_len = scales.info.byte_len();
    let biases_len = biases.info.byte_len();
    let mut owned = Vec::with_capacity(weight_len + scales_len + biases_len);
    owned.extend_from_slice(weight.bytes());
    owned.extend_from_slice(scales.bytes());
    owned.extend_from_slice(biases.bytes());
    let resident = Arc::new(HostQuantMemory {
        map: None,
        owned: Some(owned),
        weight: 0,
        scales: weight_len,
        biases: weight_len + scales_len,
    });
    Ok(HostQuant {
        file,
        weight: weight_at as u64,
        scales: scales_at as u64,
        biases: biases_at as u64,
        vocab: shape[0],
        cols: shape[1] * 8,
        group,
        packed: None,
        memory: Some(resident),
        ggml: None,
        cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
    })
}

fn host_ngram(shard: &Shard, prefix: &str, group: usize) -> Result<Option<(HostQuant, usize)>> {
    let Some(weight) = shard.tensor(&format!("{prefix}.weight")) else {
        return Ok(None);
    };
    let Some(scales) = shard.tensor(&format!("{prefix}.scales")) else {
        return Ok(None);
    };
    let Some(biases) = shard.tensor(&format!("{prefix}.biases")) else {
        return Ok(None);
    };
    let vocab = weight.info.shape[0];
    let file = Arc::new(File::open(shard.path()).map_err(|source| Qwen4Error::Read {
        path: shard.path().to_path_buf(),
        source,
    })?);
    let map = Arc::new(MappedFile::open(shard.path())?);
    let resident = Arc::new(HostQuantMemory {
        map: Some(map),
        owned: None,
        weight: weight.file_offset,
        scales: scales.file_offset,
        biases: biases.file_offset,
    });
    Ok(Some((
        HostQuant {
            file,
            weight: weight.file_offset as u64,
            scales: scales.file_offset as u64,
            biases: biases.file_offset as u64,
            vocab,
            cols: 128,
            group,
            packed: None,
            memory: Some(resident),
            ggml: None,
            cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
        },
        vocab,
    )))
}

// PLE tables from a slab: packed records first, verbatim records as fallback.
fn slab_ngram_tables(
    index: &SlabIndex,
    reader: &oxide_io::SlabReader,
    slab_path: &Path,
    group: usize,
    out: &mut HashMap<String, (HostQuant, usize)>,
) -> Result<()> {
    let file = Arc::new(File::open(slab_path).map_err(|source| Qwen4Error::Read {
        path: slab_path.to_path_buf(),
        source,
    })?);
    let base = reader.payload_start();
    // Packed records carry the whole table in one pread per row.
    for record in &index.ple_packed {
        let vocab = record.rows as usize;
        out.insert(
            record.name.clone(),
            (
                HostQuant {
                    file: file.clone(),
                    weight: 0,
                    scales: 0,
                    biases: 0,
                    vocab,
                    cols: record.cols as usize,
                    group: record.group as usize,
                    packed: Some(PackedRows {
                        base: base + record.offset,
                        stride: record.stride,
                        packed_len: record.packed_len as usize,
                        side_len: record.side_len as usize,
                    }),
                    memory: None,
                    ggml: None,
                    cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
                },
                vocab,
            ),
        );
    }
    // Slabs without packed copies fall back to the verbatim tensor records.
    for tensor in &index.tensors {
        if !tensor.name.contains(".ple.ple_embedding.ngram_embedding.")
            || !tensor.name.ends_with(".weight")
        {
            continue;
        }
        let prefix = tensor.name.trim_end_matches(".weight");
        if out.contains_key(prefix) {
            continue;
        }
        let find = |suffix: &str| {
            index
                .tensors
                .iter()
                .find(|candidate| candidate.name == format!("{prefix}.{suffix}"))
        };
        let (Some(weight), Some(scales), Some(biases)) =
            (find("weight"), find("scales"), find("biases"))
        else {
            continue;
        };
        let vocab = weight
            .shape
            .first()
            .map_or((weight.len / 64) as usize, |dim| *dim as usize);
        let cols = weight.shape.get(1).map_or(128, |dim| *dim as usize * 8);
        out.insert(
            prefix.to_string(),
            (
                HostQuant {
                    file: file.clone(),
                    weight: base + weight.offset,
                    scales: base + scales.offset,
                    biases: base + biases.offset,
                    vocab,
                    cols,
                    group,
                    packed: None,
                    memory: None,
                    ggml: None,
                    cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
                },
                vocab,
            ),
        );
    }
    Ok(())
}

// Fills the load maps from slab records when no shards are present.
fn slab_only_tables(
    index: &SlabIndex,
    reader: &oxide_io::SlabReader,
    slab_path: &Path,
    group: usize,
    dense_meta: &mut Vec<(String, usize, usize)>,
    host: &mut HashMap<String, Vec<f32>>,
    embed: &mut Option<HostQuant>,
) -> Result<()> {
    let base = reader.payload_start();
    let file = Arc::new(File::open(slab_path).map_err(|source| Qwen4Error::Read {
        path: slab_path.to_path_buf(),
        source,
    })?);
    let find = |name: &str| index.tensors.iter().find(|tensor| tensor.name == name);
    for tensor in &index.tensors {
        let name = tensor.name.clone();
        if name.contains("vision") {
            continue;
        }
        if name.starts_with("model.embed_tokens.") {
            if name.ends_with(".weight") {
                let found = (
                    find(&name),
                    find("model.embed_tokens.scales"),
                    find("model.embed_tokens.biases"),
                );
                let (Some(weight), Some(scales), Some(biases)) = found else {
                    continue;
                };
                if weight.shape.len() < 2 {
                    return Err(Qwen4Error::Shape {
                        name,
                        reason: "embed tensor carries no shape in the slab".into(),
                    });
                }
                *embed = Some(HostQuant {
                    file: file.clone(),
                    weight: base + weight.offset,
                    scales: base + scales.offset,
                    biases: base + biases.offset,
                    vocab: weight.shape[0] as usize,
                    cols: weight.shape[1] as usize * 8,
                    group,
                    packed: None,
                    memory: None,
                    ggml: None,
                    cache: Mutex::new(RowCache::new(HOST_ROW_CACHE_ROWS)),
                });
            }
            continue;
        }
        // PLE tables are filled from packed records when the slab is open.
        if name.contains(".ple.ple_embedding.ngram_embedding.") {
            continue;
        }
        // Routed experts stream from the slab, so their records stay out.
        if name.contains(".mlp.switch_mlp.") {
            continue;
        }
        if name.ends_with(".scales") || name.ends_with(".biases") {
            continue;
        }
        if name.ends_with(".weight") && matches!(tensor.dtype, oxide_io::slab::SlabDType::U32) {
            let prefix = name.trim_end_matches(".weight").to_string();
            let words = tensor.shape.last().copied().unwrap_or(0) as usize;
            if words == 0 {
                return Err(Qwen4Error::Shape {
                    name: prefix,
                    reason: "slab tensor carries no shape".into(),
                });
            }
            dense_meta.push((prefix, (tensor.len as usize) / (words * 4), words * 8));
            continue;
        }
        if name.ends_with(".weight") || name.ends_with(".A_log") || name.ends_with(".dt_bias") {
            let prefix = name.trim_end_matches(".weight").to_string();
            let mut bytes = vec![0u8; tensor.len as usize];
            file.read_exact_at(&mut bytes, base + tensor.offset)
                .map_err(|source| Qwen4Error::Read {
                    path: slab_path.to_path_buf(),
                    source,
                })?;
            let values = match tensor.dtype {
                oxide_io::slab::SlabDType::Bf16 => decode_bf16(&bytes),
                oxide_io::slab::SlabDType::F32 => decode_f32(&bytes),
                _ => continue,
            };
            host.insert(prefix, values);
        }
    }
    Ok(())
}

fn quant_buf(shard: &Shard, prefix: &str, device: &Device, group: usize) -> Result<QuantBuf> {
    let weight = shard
        .tensor(&format!("{prefix}.weight"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.weight")))?;
    let scales = shard
        .tensor(&format!("{prefix}.scales"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.scales")))?;
    let biases = shard
        .tensor(&format!("{prefix}.biases"))
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.biases")))?;
    let shape = &weight.info.shape;
    if shape.len() < 2 {
        return Err(Qwen4Error::Shape {
            name: prefix.to_string(),
            reason: "packed weight needs at least two dimensions".into(),
        });
    }
    let words = *shape.last().unwrap_or(&0);
    if words == 0 {
        return Err(Qwen4Error::Shape {
            name: prefix.to_string(),
            reason: "zero columns".into(),
        });
    }
    let cols = words * 8;
    let rows = weight.info.numel() / words;
    if scales.info.dtype != "BF16" || biases.info.dtype != "BF16" {
        return Err(Qwen4Error::Shape {
            name: prefix.to_string(),
            reason: format!(
                "side channels must be BF16, found {} and {}",
                scales.info.dtype, biases.info.dtype
            ),
        });
    }
    let packed = copy_buffer(device, weight.bytes(), &format!("{prefix}.weight"))?;
    // Side channels are copied byte for byte; kernels decode the source BF16 values.
    let scales = copy_buffer(device, scales.bytes(), &format!("{prefix}.scales"))?;
    let biases = copy_buffer(device, biases.bytes(), &format!("{prefix}.biases"))?;
    let side = rows * (cols / group) * 2;
    if scales.len() < side || biases.len() < side {
        return Err(Qwen4Error::Shape {
            name: prefix.to_string(),
            reason: "side channel is shorter than the packed rows".into(),
        });
    }
    Ok(QuantBuf {
        rows,
        cols,
        packed,
        packed_at: 0,
        scales,
        scales_at: 0,
        biases,
        biases_at: 0,
        ggml: None,
    })
}

fn slot_quant(
    device: &Device,
    rows: usize,
    cols: usize,
    group: usize,
    name: &str,
) -> Result<QuantBuf> {
    let packed_bytes = rows * (cols / 8) * 4;
    let side_bytes = rows * (cols / group) * 2;
    let allocate = |len: usize, suffix: &str| {
        device.allocate(len).map_err(|error| Qwen4Error::Shape {
            name: format!("{name}.{suffix}"),
            reason: error.to_string(),
        })
    };
    Ok(QuantBuf {
        rows,
        cols,
        packed: allocate(packed_bytes, "weight")?,
        packed_at: 0,
        scales: allocate(side_bytes, "scales")?,
        scales_at: 0,
        biases: allocate(side_bytes, "biases")?,
        biases_at: 0,
        ggml: None,
    })
}

fn copy_buffer(device: &Device, bytes: &[u8], name: &str) -> Result<Buffer> {
    device
        .upload(bytes)
        .map_err(|error| Qwen4Error::Shape {
            name: name.to_string(),
            reason: error.to_string(),
        })
}

/// Arena slots reused for dense layer groups; three let the next group load while two are live.
const DENSE_RING: usize = 3;

/// Byte alignment for each role inside a dense slot.
const DENSE_ALIGN: usize = 256;

/// Group index of a dense tensor: its layer, or the tail group.
fn dense_group(name: &str, layers: usize) -> usize {
    name.split_once("model.layers.")
        .and_then(|(_, rest)| rest.split('.').next())
        .and_then(|layer| layer.parse::<usize>().ok())
        .filter(|layer| *layer < layers)
        .unwrap_or(layers)
}

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

/// Lays dense matrices into a small ring of shared arena slots.
fn dense_stream(
    device: &Device,
    index: &SlabIndex,
    meta: &[(String, usize, usize)],
    config: &Qwen4Config,
) -> Result<(Vec<(String, QuantBuf)>, DenseStream)> {
    let groups = config.layers + 1;
    // Packed, scales and biases bytes for one matrix.
    let sizes = |rows: usize, cols: usize| {
        [
            rows * (cols / 8) * 4,
            rows * (cols / config.group) * 2,
            rows * (cols / config.group) * 2,
        ]
    };
    let mut offsets: HashMap<&str, [usize; 3]> = HashMap::new();
    let mut cursor = vec![[0usize; 3]; groups];
    // Each group packs its roles from zero, so slots can be shared by index.
    for (prefix, rows, cols) in meta {
        let group = dense_group(prefix, config.layers);
        let size = sizes(*rows, *cols);
        let mut at = [0usize; 3];
        for (role, offset) in at.iter_mut().enumerate() {
            *offset = align_up(cursor[group][role], DENSE_ALIGN);
            cursor[group][role] = *offset + size[role];
        }
        offsets.insert(prefix.as_str(), at);
    }
    // Each ring slot is sized for the widest group that maps to it.
    let mut widest = [[0usize; 3]; DENSE_RING];
    for (group, sizes) in cursor.iter().enumerate() {
        let ring = group % DENSE_RING;
        for (role, value) in sizes.iter().enumerate() {
            widest[ring][role] = widest[ring][role].max(*value);
        }
    }
    let allocate = |len: usize, name: &str| {
        device
            .allocate(len.max(1))
            .map_err(|error| Qwen4Error::Shape {
                name: name.to_string(),
                reason: error.to_string(),
            })
    };
    let mut slots = Vec::with_capacity(DENSE_RING);
    for (ring, sizes) in widest.iter().enumerate() {
        slots.push(DenseSlot {
            packed: allocate(sizes[0], &format!("dense.{ring}.weight"))?,
            scales: allocate(sizes[1], &format!("dense.{ring}.scales"))?,
            biases: allocate(sizes[2], &format!("dense.{ring}.biases"))?,
        });
    }
    let mut fills = vec![Vec::new(); groups];
    let mut bufs = Vec::with_capacity(meta.len());
    for (prefix, rows, cols) in meta {
        let group = dense_group(prefix, config.layers);
        let at = offsets[prefix.as_str()];
        let slot = &slots[group % DENSE_RING];
        bufs.push((
            prefix.clone(),
            QuantBuf {
                rows: *rows,
                cols: *cols,
                packed: slot.packed.clone(),
                packed_at: at[0],
                scales: slot.scales.clone(),
                scales_at: at[1],
                biases: slot.biases.clone(),
                biases_at: at[2],
                ggml: None,
            },
        ));
        for (role, suffix) in [".weight", ".scales", ".biases"].iter().enumerate() {
            let name = format!("{prefix}{suffix}");
            let tensor = index
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .ok_or_else(|| Qwen4Error::Tensor(name.clone()))?;
            let span = sizes(*rows, *cols)[role];
            if tensor.len < span as u64 {
                return Err(Qwen4Error::Shape {
                    name,
                    reason: format!("slab holds {} bytes, needs {span}", tensor.len),
                });
            }
            fills[group].push(DenseFill {
                name,
                start: tensor.offset,
                span: span as u64,
                role: role as u8,
                at: at[role],
            });
        }
    }
    Ok((
        bufs,
        DenseStream {
            groups: fills,
            final_group: config.layers,
            slots,
        },
    ))
}

fn take_quant(quant: &mut HashMap<String, QuantBuf>, prefix: &str) -> Result<QuantBuf> {
    quant
        .remove(prefix)
        .ok_or_else(|| Qwen4Error::Tensor(format!("{prefix}.weight")))
}

fn take_host(host: &mut HashMap<String, Vec<f32>>, prefix: &str) -> Result<Vec<f32>> {
    host.remove(prefix)
        .ok_or_else(|| Qwen4Error::Tensor(prefix.to_string()))
}

fn hyper(
    quant: &mut HashMap<String, QuantBuf>,
    host: &mut HashMap<String, Vec<f32>>,
    prefix: &str,
    config: &Qwen4Config,
    inject: bool,
) -> Result<HyperWeights> {
    let norm = take_host(host, &format!("{prefix}.hc_norm"))?;
    let down_base = take_quant(quant, &format!("{prefix}.input_mix_weight_down"))?;
    let down = down_base.view(config.bits, config.group, 0, config.hc_lowrank);
    let inject =
        inject.then(|| down_base.view(config.bits, config.group, config.hc_lowrank, config.hc));
    let up_base = take_quant(quant, &format!("{prefix}.input_mix_weight_up"))?;
    let up = up_base.view(config.bits, config.group, 0, config.hc_width());
    Ok(HyperWeights {
        norm,
        down,
        inject,
        up,
    })
}

fn gdn(
    quant: &mut HashMap<String, QuantBuf>,
    host: &mut HashMap<String, Vec<f32>>,
    prefix: &str,
    config: &Qwen4Config,
) -> Result<GdnWeights> {
    let qkv = take_quant(quant, &format!("{prefix}.in_proj_qkv"))?;
    let z = take_quant(quant, &format!("{prefix}.in_proj_z"))?;
    let a = take_quant(quant, &format!("{prefix}.in_proj_a"))?;
    let b = take_quant(quant, &format!("{prefix}.in_proj_b"))?;
    let out = take_quant(quant, &format!("{prefix}.out_proj"))?;
    Ok(GdnWeights {
        conv: take_host(host, &format!("{prefix}.conv1d"))?,
        a_log: take_host(host, &format!("{prefix}.A_log"))?,
        dt_bias: take_host(host, &format!("{prefix}.dt_bias"))?,
        norm: take_host(host, &format!("{prefix}.norm"))?,
        in_qkv: qkv.gpu(config.bits, config.group),
        in_z: z.gpu(config.bits, config.group),
        in_a: a.gpu(config.bits, config.group),
        in_b: b.gpu(config.bits, config.group),
        out_proj: out.gpu(config.bits, config.group),
    })
}

fn attn(
    quant: &mut HashMap<String, QuantBuf>,
    host: &mut HashMap<String, Vec<f32>>,
    prefix: &str,
    config: &Qwen4Config,
) -> Result<AttnWeights> {
    let q = take_quant(quant, &format!("{prefix}.q_proj"))?;
    let k = take_quant(quant, &format!("{prefix}.k_proj"))?;
    let v = take_quant(quant, &format!("{prefix}.v_proj"))?;
    let o = take_quant(quant, &format!("{prefix}.o_proj"))?;
    // Full-attention layers carry the indexer when the checkpoint was trained with QSA.
    let indexer = if config.has_qsa() {
        let index_qk = take_quant(quant, &format!("{prefix}.indexer.index_qk_proj"))?;
        Some(IndexerWeights {
            index_qk: index_qk.gpu(config.bits, config.group),
            q_norm: take_host(host, &format!("{prefix}.indexer.q_layernorm"))?,
            k_norm: take_host(host, &format!("{prefix}.indexer.k_layernorm"))?,
        })
    } else {
        None
    };
    Ok(AttnWeights {
        indexer,
        q_norm: take_host(host, &format!("{prefix}.q_norm"))?,
        k_norm: take_host(host, &format!("{prefix}.k_norm"))?,
        q: q.gpu(config.bits, config.group),
        k: k.gpu(config.bits, config.group),
        v: v.gpu(config.bits, config.group),
        o: o.gpu(config.bits, config.group),
        lora: None,
    })
}

fn moe(
    quant: &mut HashMap<String, QuantBuf>,
    host: &mut HashMap<String, Vec<f32>>,
    device: &Device,
    prefix: &str,
    config: &Qwen4Config,
    expert_slots: Option<usize>,
) -> Result<MoeWeights> {
    let shared_gate_q = take_quant(quant, &format!("{prefix}.shared_expert.gate_proj"))?;
    let shared_up_q = take_quant(quant, &format!("{prefix}.shared_expert.up_proj"))?;
    let shared_down_q = take_quant(quant, &format!("{prefix}.shared_expert.down_proj"))?;
    let gate_scalar = take_quant(quant, &format!("{prefix}.shared_expert_gate"))?;
    let shared_gate = shared_gate_q.gpu(config.bits, config.group);
    let shared_up = shared_up_q.gpu(config.bits, config.group);
    let shared_down = shared_down_q.gpu(config.bits, config.group);
    // Streamed layers allocate a slot arena instead of one view per expert.
    let (gate_base, up_base, down_base, expert_count) = if let Some(slots) = expert_slots {
        let rows = slots * config.moe_intermediate;
        (
            slot_quant(device, rows, config.hidden, config.group, prefix)?,
            slot_quant(device, rows, config.hidden, config.group, prefix)?,
            slot_quant(
                device,
                slots * config.hidden,
                config.moe_intermediate,
                config.group,
                prefix,
            )?,
            slots,
        )
    } else {
        (
            take_quant(quant, &format!("{prefix}.switch_mlp.gate_proj"))?,
            take_quant(quant, &format!("{prefix}.switch_mlp.up_proj"))?,
            take_quant(quant, &format!("{prefix}.switch_mlp.down_proj"))?,
            config.experts,
        )
    };
    let tiled_ok = expert_slots.is_none()
        && std::env::var_os("OXIDE_FORCE_OLD_EXPERT").is_none()
        && config.bits == 4
        && config.group == 64
        && config.moe_intermediate % 64 == 0
        && config.hidden % 64 == 0;
    let mut experts_gate = Vec::with_capacity(expert_count);
    let mut experts_up = Vec::with_capacity(expert_count);
    let mut experts_down = Vec::with_capacity(expert_count);
    let mut gate_tiled = None;
    let mut up_tiled = None;
    let mut down_tiled = None;
    let mut shared_gate_tiled = None;
    let mut shared_up_tiled = None;
    let mut shared_down_tiled = None;
    if tiled_ok {
        let (gp, gm, gr) = repack_expert4(device, &gate_base.gpu(config.bits, config.group))?;
        let (up_p, um, ur) = repack_expert4(device, &up_base.gpu(config.bits, config.group))?;
        let (dp, dm, dr) = repack_expert4(device, &down_base.gpu(config.bits, config.group))?;
        gate_tiled = Some(Tiled4 { plane: gp, meta: gm, rows: gr, cols: config.hidden });
        up_tiled = Some(Tiled4 { plane: up_p, meta: um, rows: ur, cols: config.hidden });
        down_tiled = Some(Tiled4 { plane: dp, meta: dm, rows: dr, cols: config.moe_intermediate });
        let (sgp, sgm, sgr) = repack_expert4(device, &shared_gate)?;
        let (sup, sum, sur) = repack_expert4(device, &shared_up)?;
        let (sdp, sdm, sdr) = repack_expert4(device, &shared_down)?;
        shared_gate_tiled = Some(Tiled4 { plane: sgp, meta: sgm, rows: sgr, cols: config.hidden });
        shared_up_tiled = Some(Tiled4 { plane: sup, meta: sum, rows: sur, cols: config.hidden });
        shared_down_tiled = Some(Tiled4 { plane: sdp, meta: sdm, rows: sdr, cols: config.moe_intermediate });
        let dummy = device.allocate(4)?;
        for _ in 0..expert_count {
            experts_gate.push(
                GpuAffine::view(
                    config.bits,
                    config.group,
                    config.moe_intermediate,
                    config.hidden,
                    &dummy,
                    0,
                    &dummy,
                    0,
                    &dummy,
                    0,
                )
                .with_bf16_sides(),
            );
            experts_up.push(
                GpuAffine::view(
                    config.bits,
                    config.group,
                    config.moe_intermediate,
                    config.hidden,
                    &dummy,
                    0,
                    &dummy,
                    0,
                    &dummy,
                    0,
                )
                .with_bf16_sides(),
            );
            experts_down.push(
                GpuAffine::view(
                    config.bits,
                    config.group,
                    config.hidden,
                    config.moe_intermediate,
                    &dummy,
                    0,
                    &dummy,
                    0,
                    &dummy,
                    0,
                )
                .with_bf16_sides(),
            );
        }
        drop(gate_base);
        drop(up_base);
        drop(down_base);
    } else {
        for expert in 0..expert_count {
            experts_gate.push(gate_base.view(
                config.bits,
                config.group,
                expert * config.moe_intermediate,
                config.moe_intermediate,
            ));
            experts_up.push(up_base.view(
                config.bits,
                config.group,
                expert * config.moe_intermediate,
                config.moe_intermediate,
            ));
            experts_down.push(down_base.view(
                config.bits,
                config.group,
                expert * config.hidden,
                config.hidden,
            ));
        }
    }
    let router = take_host(host, &format!("{prefix}.gate"))?;
    let router_bits = router
        .iter()
        .map(|value| {
            ((value.to_bits() + 0x7fffu32 + ((value.to_bits() >> 16u32) & 1u32)) >> 16u32) as u16
        })
        .collect();
    Ok(MoeWeights {
        router,
        router_bits,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_scalar: gate_scalar.gpu(config.bits, config.group),
        experts_gate,
        experts_up,
        experts_down,
        gate_tiled,
        up_tiled,
        down_tiled,
        shared_gate_tiled,
        shared_up_tiled,
        shared_down_tiled,
    })
}

fn ple(
    quant: &mut HashMap<String, QuantBuf>,
    host: &mut HashMap<String, Vec<f32>>,
    ngram: &HashMap<String, (HostQuant, usize)>,
    prefix: &str,
    config: &Qwen4Config,
    cache_rows: usize,
) -> Result<PleWeights> {
    let key = take_quant(quant, &format!("{prefix}.key_proj"))?;
    let value = take_quant(quant, &format!("{prefix}.value_proj"))?;
    let mut tables = Vec::with_capacity(NGRAM_HEADS);
    for head in 0..NGRAM_HEADS {
        let name = format!("{prefix}.ple_embedding.ngram_embedding.{head}");
        let (rows, vocab) = ngram
            .get(&name)
            .ok_or_else(|| Qwen4Error::Tensor(name.clone()))?;
        let table = HostQuant {
            file: rows.file.clone(),
            weight: rows.weight,
            scales: rows.scales,
            biases: rows.biases,
            vocab: *vocab,
            cols: rows.cols,
            group: rows.group,
            packed: rows.packed.clone(),
            memory: rows.memory.clone(),
            ggml: rows.ggml,
            cache: Mutex::new(RowCache::new(cache_rows)),
        };
        tables.push(NgramTable {
            rows: table,
            vocab: *vocab,
        });
    }
    Ok(PleWeights {
        norm_key: take_host(host, &format!("{prefix}.norm_key"))?,
        norm_query: take_host(host, &format!("{prefix}.norm_query"))?,
        norm_conv: take_host(host, &format!("{prefix}.norm_conv"))?,
        conv: take_host(host, &format!("{prefix}.conv1d"))?,
        key: key.gpu(config.bits, config.group),
        value: value.gpu(config.bits, config.group),
        tables,
    })
}

thread_local! {
    static GEMV_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GEMV_NANOS: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
}

/// Number of GEMV batches and nanoseconds spent in them since the last reset.
pub fn take_gemv_profile() -> (u64, u128) {
    let calls = GEMV_CALLS.with(|value| value.replace(0));
    let nanos = GEMV_NANOS.with(|value| value.replace(0));
    (calls, nanos)
}

fn timed_batch(device: &Device, jobs: &[GemvJob<'_>]) -> Result<Vec<Vec<f32>>> {
    let start = std::time::Instant::now();
    let out = gemv_batch(device, jobs)?;
    GEMV_CALLS.with(|value| value.set(value.get() + 1));
    GEMV_NANOS.with(|value| value.set(value.get() + start.elapsed().as_nanos()));
    Ok(out)
}

pub(crate) fn linear(device: &Device, tensor: &GpuAffine, x: &[f32]) -> Result<Vec<f32>> {
    let mut out = timed_batch(device, &[GemvJob { tensor, x }])?;
    out.pop()
        .ok_or_else(|| Qwen4Error::Config("empty GEMV result".into()))
}

pub(crate) fn batch(device: &Device, jobs: &[GemvJob<'_>]) -> Result<Vec<Vec<f32>>> {
    timed_batch(device, jobs)
}

pub(crate) fn grouped_rms(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for base in (0..x.len()).step_by(group) {
        let end = (base + group).min(x.len());
        let mut sum = 0.0f32;
        for value in &x[base..end] {
            sum += value * value;
        }
        let scale = 1.0 / (sum / (end - base) as f32 + eps).sqrt();
        for index in base..end {
            let w = weight.get(index).copied().unwrap_or(1.0);
            out[index] = x[index] * scale * w;
        }
    }
    out
}

fn check(values: &[f32], where_: &str) -> Result<()> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(Qwen4Error::Shape {
            name: where_.to_string(),
            reason: format!("non-finite value at index {index}: {}", values[index]),
        });
    }
    Ok(())
}

pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub(crate) fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

fn l2_norm(values: &mut [f32]) {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (sum + 1e-6).sqrt();
    for value in values.iter_mut() {
        *value *= scale;
    }
}

fn rope(values: &mut [f32], position: usize, dim: usize, theta: f64) {
    let half = dim / 2;
    for index in 0..half {
        let exponent = (2 * index) as f64 / dim as f64;
        let angle = position as f64 / theta.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let first = values[index];
        let second = values[index + half];
        values[index] = first * cos as f32 - second * sin as f32;
        values[index + half] = second * cos as f32 + first * sin as f32;
    }
}

/// Per-layer recurrent state, KV cache and PLE history.
#[derive(Clone, Debug)]
pub struct LayerState {
    /// GDN convolution and recurrence.
    pub gdn: Option<GdnState>,
    /// Attention cache.
    pub attn: Option<AttnState>,
    /// PLE convolution and n-gram history.
    pub ple: Option<PleState>,
}

/// Gated `DeltaNet` state.
#[derive(Clone, Debug)]
pub struct GdnState {
    /// Last three convolution inputs per channel.
    pub conv: Vec<f32>,
    /// Per-head recurrent matrix.
    pub state: Vec<f32>,
}

/// Cached keys and values.
#[derive(Clone, Debug)]
pub struct AttnState {
    /// Flattened keys.
    pub keys: Vec<f32>,
    /// Flattened values.
    pub values: Vec<f32>,
    /// Cached positions.
    pub len: usize,
}

/// PLE state.
#[derive(Clone, Debug)]
pub struct PleState {
    /// Nine previous convolution inputs.
    pub conv: Vec<f32>,
    /// Previous three token ids.
    pub history: [u32; 3],
    /// Non-stop tokens since the last segment boundary, capped at three.
    pub segment: usize,
}

/// Default context the runtime sizes for, which the policy may raise to the model's limit.
pub const DEFAULT_CONTEXT: usize = 131_072;

/// Largest context this build runs on the 64 GiB development machine.
///
/// The checkpoint advertises 1,048,576 positions, but fp32 KV at 1M is about
/// 40 GiB beside the 19.4 GiB resident weights, past the process headroom here.
/// 512K keeps KV near 20 GiB and is the tested ceiling; raise it on a larger box.
pub const MAX_CONTEXT: usize = 524_288;

/// Context policy: 128K by default, never past what the checkpoint was trained for.
fn context_policy(trained: usize) -> usize {
    if trained == 0 {
        DEFAULT_CONTEXT
    } else {
        trained.min(MAX_CONTEXT)
    }
}

/// Running state for one conversation.
#[derive(Clone, Debug)]
pub struct Qwen4State {
    /// Next position.
    pub position: usize,
    /// One state per decoder layer.
    pub layers: Vec<LayerState>,
}

impl Qwen4State {
    /// Fresh state for a checkpoint.
    #[must_use]
    pub fn new(config: &Qwen4Config) -> Self {
        let mut layers = Vec::with_capacity(config.layers);
        for kind in &config.layer_kinds {
            let gdn = (*kind == LayerKind::Recurrent).then(|| GdnState {
                conv: vec![0.0; config.gdn_conv_dim() * (config.gdn_conv - 1)],
                state: vec![
                    0.0;
                    config.gdn_value_heads * config.gdn_value_dim * config.gdn_value_dim
                ],
            });
            let attn = (*kind == LayerKind::Attention).then(|| AttnState {
                keys: Vec::new(),
                values: Vec::new(),
                len: 0,
            });
            layers.push(LayerState {
                gdn,
                attn,
                ple: None,
            });
        }
        if let Some(index) = config.ple_layer {
            layers[index].ple = Some(PleState {
                conv: vec![0.0; config.hc_width() * 9],
                history: [config.eos; 3],
                segment: 0,
            });
        }
        Self {
            position: 0,
            layers,
        }
    }
}

/// A loaded Qwen4 model with per-conversation state.
#[derive(Debug)]
pub struct Qwen4Model {
    weights: Arc<Qwen4Weights>,
    state: Qwen4State,
    gpu: std::result::Result<crate::qwen4_gpu::Qwen4Gpu, String>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

impl Qwen4Model {
    /// Loads a checkpoint from a directory.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load`].
    pub fn load(dir: &Path) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load(dir)?);
        Ok(Self::from_weights(weights))
    }

    /// Waits for the prompt's embedding and PLE row prefetches to finish.
    pub fn wait_prompt_prefetch(&self, tokens: &[u32]) {
        self.weights.wait_embed_prefetch(tokens);
        self.weights.wait_ple_prefetch(tokens);
    }

    /// Loads a checkpoint with KV sized for `context` tokens.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load`].
    pub fn load_with_context(dir: &Path, context: usize) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load(dir)?);
        Ok(Self::from_weights_with_context(weights, context))
    }

    /// Loads a checkpoint that copies the attention input of `tap_layers`.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load`], plus a typed error for a tap layer that the
    /// checkpoint does not have.
    pub fn load_with_taps(dir: &Path, tap_layers: &[usize]) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load(dir)?);
        // The plain load keeps the default window; a caller asks for more by context.
        let context = weights.config.max_context.min(DEFAULT_CONTEXT);
        Ok(Self::from_weights_with_context_taps(
            weights, context, tap_layers,
        ))
    }

    /// Loads a checkpoint with a streamed expert arena of `expert_slots` slots.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load_with_slots`].
    pub fn load_with_slots(dir: &Path, expert_slots: usize) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load_with_slots(dir, Some(expert_slots))?);
        Ok(Self::from_weights(weights))
    }

    /// Loads a streamed checkpoint with KV sized for `context` tokens.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load_with_slots`].
    pub fn load_with_slots_context(
        dir: &Path,
        expert_slots: usize,
        context: usize,
    ) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load_with_slots(dir, Some(expert_slots))?);
        Ok(Self::from_weights_with_context(weights, context))
    }

    /// Loads a checkpoint with dense layer groups streamed from `slab`.
    ///
    /// # Errors
    /// As [`Qwen4Weights::load_with_dense_slab`].
    pub fn load_with_dense_slab(
        dir: &Path,
        slab: &Path,
        expert_slots: usize,
        context: usize,
    ) -> Result<Self> {
        let weights = Arc::new(Qwen4Weights::load_with_dense_slab(
            dir,
            slab,
            Some(expert_slots),
        )?);
        Ok(Self::from_weights_with_context(weights, context))
    }

    /// Bytes read for dense layer groups since the last release.
    #[must_use]
    pub fn dense_reads(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::dense_reads)
    }

    /// Staging-to-slot uploads ordered by the shared event.
    #[must_use]
    pub fn dense_events(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::dense_events)
    }

    /// Value the shared upload event last signalled.
    #[must_use]
    pub fn dense_event_value(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::dense_event_value)
    }

    /// A fresh model over weights that are already loaded.
    #[must_use]
    pub fn from_weights(weights: Arc<Qwen4Weights>) -> Self {
        let context = weights.config.max_context.min(DEFAULT_CONTEXT);
        Self::from_weights_with_context(weights, context)
    }

    /// A fresh model whose KV cache is sized for `context` tokens.
    #[must_use]
    pub fn from_weights_with_context(weights: Arc<Qwen4Weights>, context: usize) -> Self {
        Self::from_weights_with_context_taps(weights, context, &[])
    }

    /// A fresh model that also copies the attention input of `tap_layers`.
    ///
    /// # Errors
    /// As [`Qwen4Gpu::new_with_context_taps`]; a failed plan keeps the model on
    /// the host reference path.
    #[must_use]
    pub fn from_weights_with_context_taps(
        weights: Arc<Qwen4Weights>,
        context: usize,
        tap_layers: &[usize],
    ) -> Self {
        let state = Qwen4State::new(&weights.config);
        let gpu = crate::qwen4_gpu::Qwen4Gpu::new_with_context_taps(
            Arc::clone(&weights),
            context,
            tap_layers,
        )
        .map_err(|e| e.to_string());
        Self {
            weights,
            state,
            gpu,
            logits: Vec::new(),
            hidden: Vec::new(),
        }
    }

    /// Resident weights, KV, scratch and host cache bytes.
    #[must_use]
    pub fn memory_ledger(&self) -> (usize, usize, usize, usize) {
        self.gpu
            .as_ref()
            .map_or((0, 0, 0, 0), crate::qwen4_gpu::Qwen4Gpu::memory_ledger)
    }

    /// Context length the plan allocated KV for.
    #[must_use]
    pub fn context(&self) -> usize {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::context)
    }

    /// Grows or shrinks KV in place, spilling the live prefix first.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable or the re-plan fails.
    pub fn replan_context(
        &mut self,
        store: &mut crate::spill::SpillStore,
        new_context: usize,
    ) -> Result<crate::qwen4_gpu::ReplanStats> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        gpu.replan_context(store, new_context)
    }

    /// Multi stream the last host forward produced, before the final mixer.
    #[must_use]
    pub fn last_hidden(&self) -> &[f32] {
        &self.hidden
    }

    /// Device the resident weights live on.
    pub fn device(&self) -> &Arc<Device> {
        &self.weights.device
    }

    /// Embedding row for one token.
    pub(crate) fn embed_row(&self, token: u32) -> Result<Vec<f32>> {
        let row = self.weights.embed.row(token as usize)?;
        Ok(row)
    }

    /// Projects one hidden vector through the output head.
    pub(crate) fn head_logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        linear(&self.weights.device, &self.weights.lm_head, hidden)
    }

    /// A fresh model over the same weights.
    #[must_use]
    pub fn share(&self) -> Self {
        Self::from_weights(self.weights.clone())
    }

    /// The loaded weight set, so an auxiliary draft can reuse the head and table.
    #[must_use]
    pub fn weights(&self) -> Arc<Qwen4Weights> {
        Arc::clone(&self.weights)
    }

    /// Config of the loaded checkpoint.
    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.weights.config
    }

    /// Bytes held by every Metal weight buffer in the model.
    #[must_use]
    pub fn gpu_bytes(&self) -> usize {
        self.weights.gpu_bytes()
    }

    /// Number of expert slots allocated per layer, resident or streamed.
    #[must_use]
    pub fn expert_slots(&self) -> usize {
        self.weights
            .layers
            .first()
            .map_or(0, |layer| layer.moe.experts_gate.len())
    }

    /// Copies one expert from a slab into a resident GPU expert slot.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable or the slab region
    /// does not match the model's expert geometry.
    pub fn upload_expert(
        &mut self,
        index: &oxide_io::SlabIndex,
        reader: &oxide_io::SlabReader,
        layer: usize,
        source: usize,
        slot: usize,
    ) -> Result<usize> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        gpu.upload_expert(index, reader, layer, source, slot)
    }

    /// Replaces one layer's expert-to-slot table.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable or the table does not
    /// match the expert count.
    pub fn set_expert_slots(&mut self, layer: usize, slots: &[u32]) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        gpu.set_expert_slots(layer, slots)
    }

    /// Next position.
    #[must_use]
    pub fn position(&self) -> usize {
        match &self.gpu {
            Ok(gpu) => gpu.position(),
            Err(_) => self.state.position,
        }
    }

    /// Runs the host reference path instead of the GPU plan, for comparison.
    pub fn force_cpu(&mut self) {
        self.gpu = Err("forced cpu".to_string());
    }

    /// Restricts GPU execution to one dispatch kind, for profiling.
    pub fn set_mask(&mut self, mask: u32) {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.set_mask(mask);
        }
    }

    /// Builds and caches prefill plans for the requested row classes.
    pub fn warm_batch_plans(&mut self, rows: &[usize]) -> Result<()> {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.warm_batch_plans(rows)?;
        }
        Ok(())
    }

    /// Builds and caches tree verify plans for fixed row classes.
    pub fn warm_tree_verify_rows(&mut self, rows: &[usize]) -> Result<()> {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.warm_tree_verify_rows(rows)?;
        }
        Ok(())
    }

    /// Diagnostic per-step GPU timing over a chunk.
    pub fn profile_batch_steps(&mut self, tokens: &[u32]) -> Result<Vec<(String, f64, u64)>> {
        self.gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?
            .profile_batch_steps(tokens)
    }

    /// Restricts GPU execution to one pipeline name, for profiling.
    pub fn set_filter(&mut self, filter: Option<&'static str>) {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.set_filter(filter);
        }
    }

    /// Skips one pipeline name for dependency-preserving profiling.
    pub fn set_skip(&mut self, skip: Option<&'static str>) {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.set_skip(skip);
        }
    }

    /// Every pipeline name in the GPU plan with its dispatch count.
    #[must_use]
    pub fn gpu_names(&self) -> Vec<(&'static str, usize)> {
        self.gpu
            .as_ref()
            .map(super::qwen4_gpu::Qwen4Gpu::names)
            .unwrap_or_default()
    }

    /// Every pipeline name in the verify plan with its dispatch count.
    #[must_use]
    pub fn verify_names(&self) -> Vec<(&'static str, usize)> {
        self.gpu
            .as_ref()
            .map(super::qwen4_gpu::Qwen4Gpu::verify_names)
            .unwrap_or_default()
    }

    /// Every pipeline name in the chunk plan with its dispatch count.
    #[must_use]
    pub fn batch_names(&self) -> Vec<(&'static str, usize)> {
        self.gpu
            .as_ref()
            .map(super::qwen4_gpu::Qwen4Gpu::batch_names)
            .unwrap_or_default()
    }

    /// Every pipeline name in the tree verify plan with its dispatch count.
    #[must_use]
    pub fn verify_tree_names(&self) -> Vec<(&'static str, usize)> {
        self.gpu
            .as_ref()
            .map(super::qwen4_gpu::Qwen4Gpu::verify_tree_names)
            .unwrap_or_default()
    }

    /// Last tree verify's routed expert counts and padded bases.
    #[must_use]
    pub fn tree_counts(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        self.gpu.as_ref().ok()?.debug_tree_counts()
    }

    /// GEMV and elementwise dispatch counts of the GPU plan.
    #[must_use]
    pub fn step_counts(&self) -> Option<(usize, usize)> {
        self.gpu
            .as_ref()
            .ok()
            .map(super::qwen4_gpu::Qwen4Gpu::step_counts)
    }

    /// Last chunk's routed expert counts and padded bases, for debugging.
    #[must_use]
    pub fn batch_counts(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        self.gpu.as_ref().ok()?.debug_batch_counts()
    }

    /// Reads one GPU scratch buffer by name, for debugging.
    #[must_use]
    pub fn gpu_buffer(&self, name: &str) -> Option<Vec<f32>> {
        self.gpu.as_ref().ok().and_then(|gpu| gpu.read(name))
    }

    /// Reads one verify-tree GPU scratch buffer by name, for debugging.
    #[must_use]
    pub fn gpu_tree_buffer(&self, name: &str) -> Option<Vec<f32>> {
        self.gpu.as_ref().ok().and_then(|gpu| gpu.read_tree(name))
    }

    /// Encode, wait and GPU seconds per token, if the GPU path runs.
    #[must_use]
    pub fn timing(&self) -> Option<(f64, f64, f64)> {
        self.gpu
            .as_ref()
            .ok()
            .map(crate::qwen4_gpu::Qwen4Gpu::timing)
    }

    /// Completed encode/device/wait/wall split of the last GPU command buffer.
    #[must_use]
    pub fn last_timing(&self) -> Option<super::qwen4_gpu::CommandTiming> {
        self.gpu
            .as_ref()
            .ok()
            .map(super::qwen4_gpu::Qwen4Gpu::last_timing)
    }

    /// Completed timing of the last recurrent snapshot.
    #[must_use]
    pub fn snapshot_timing(&self) -> Option<super::qwen4_gpu::CommandTiming> {
        self.gpu
            .as_ref()
            .ok()
            .map(super::qwen4_gpu::Qwen4Gpu::snapshot_timing)
    }

    /// Completed timing of the last recurrent restore.
    #[must_use]
    pub fn restore_timing(&self) -> Option<super::qwen4_gpu::CommandTiming> {
        self.gpu
            .as_ref()
            .ok()
            .map(super::qwen4_gpu::Qwen4Gpu::restore_timing)
    }

    /// Whether the reset cleared every KV plane, indexer state and recurrent state.
    #[must_use]
    pub fn cache_is_reset(&self) -> bool {
        self.gpu
            .as_ref()
            .is_ok_and(super::qwen4_gpu::Qwen4Gpu::cache_is_reset)
    }

    /// Why the GPU plan could not be built, if it failed.
    #[must_use]
    pub fn gpu_error(&self) -> Option<&str> {
        self.gpu.as_ref().err().map(String::as_str)
    }

    /// Last logits.
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Clears the conversation state.
    pub fn reset(&mut self) {
        self.state = Qwen4State::new(&self.weights.config);
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.reset();
        }
        self.logits.clear();
    }

    /// Clears what the next request reads, leaving position-gated planes alone.
    pub fn reset_for_reuse(&mut self) {
        self.state = Qwen4State::new(&self.weights.config);
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.reset_for_reuse();
        }
        self.logits.clear();
    }

    /// Runs one token and returns the logits.
    ///
    /// # Errors
    /// Returns a typed error when a tensor or kernel fails.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        if let Ok(gpu) = self.gpu.as_mut() {
            let logits = gpu.forward(token)?;
            self.logits.clone_from(&logits);
            return Ok(logits);
        }
        self.forward_inner(token, None)
    }

    /// Runs one token on the host reference path, which records `last_hidden`.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward`].
    pub fn forward_host(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_inner(token, None)
    }

    /// Runs one token, capturing the hidden stream after the tapped layers.
    ///
    /// # Errors
    /// Returns a typed error when the GPU plan is unavailable (taps are GPU-only)
    /// or a kernel fails.
    pub fn forward_tapped(
        &mut self,
        token: u32,
        tapped_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        if let Ok(gpu) = self.gpu.as_mut() {
            let (logits, taps) = gpu.forward_tapped(token, tapped_layers)?;
            self.logits.clone_from(&logits);
            return Ok((logits, taps));
        }
        Err(Qwen4Error::Config("draft taps need the GPU plan".into()))
    }

    /// Runs one token and returns the attention inputs of the plan's tap layers.
    ///
    /// The taps come from the plan built by [`Qwen4Model::load_with_taps`], so
    /// they cost one copy per tapped layer and no extra pass.
    ///
    /// # Errors
    /// Returns a typed error when the GPU plan is unavailable or a kernel fails.
    pub fn forward_attn_taps(&mut self, token: u32) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        if let Ok(gpu) = self.gpu.as_mut() {
            let logits = gpu.forward(token)?;
            let taps = gpu.attn_taps();
            self.logits.clone_from(&logits);
            return Ok((logits, taps));
        }
        Err(Qwen4Error::Config("draft taps need the GPU plan".into()))
    }

    /// Prefills and returns only the last `keep` rows of attention taps.
    ///
    /// # Errors
    /// As [`Qwen4Model::prefill`].
    #[allow(clippy::type_complexity)]
    pub fn prefill_taps_window(
        &mut self,
        tokens: &[u32],
        keep: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        if self.tap_layers().is_empty() {
            let logits = self.prefill(tokens)?;
            return Ok((logits, Vec::new()));
        }
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        let total = tokens.len();
        let keep_start = total.saturating_sub(keep);
        let mut taps = Vec::new();
        let mut logits = Vec::new();
        let mut base = 0usize;
        for chunk in tokens.chunks(crate::qwen4_gpu::PREFILL_BATCH) {
            let chunk_end = base + chunk.len();
            let local_start = keep_start.saturating_sub(base).min(chunk.len());
            let (next, set) = if local_start < chunk.len() {
                gpu.forward_batch_taps_tail(chunk, chunk.len() - local_start)?
            } else {
                (gpu.forward_batch(chunk)?, Vec::new())
            };
            logits = next;
            taps.extend(set);
            base = chunk_end;
        }
        self.logits.clone_from(&logits);
        Ok((logits, taps))
    }

    /// Layers whose attention input the plan copies.
    #[must_use]
    pub fn tap_layers(&self) -> Vec<usize> {
        self.gpu
            .as_ref()
            .map_or_else(|_| Vec::new(), |gpu| gpu.tap_layers().to_vec())
    }

    /// Drops the model's GPU pages before teardown; the model is unusable after.
    pub fn release_memory(&mut self) {
        self.weights.release_pages();
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.release_pages();
        }
    }

    /// Replaces the host expert cache with one at the given byte budget.
    pub fn set_expert_cache_bytes(&mut self, bytes: usize) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|_| Qwen4Error::Config("streamed GPU plan is unavailable".into()))?;
        gpu.set_expert_cache_bytes(bytes);
        Ok(())
    }

    /// GPU slot hits, misses, evictions and host prefetch requests.
    #[must_use]
    pub fn expert_slot_stats(&self) -> (u64, u64, u64, u64) {
        self.gpu
            .as_ref()
            .map_or((0, 0, 0, 0), crate::qwen4_gpu::Qwen4Gpu::expert_slot_stats)
    }

    /// Predictor checks, hits and prefetched regions.
    #[must_use]
    pub fn predictor_stats(&self) -> (u64, u64, u64) {
        self.gpu
            .as_ref()
            .map_or((0, 0, 0), crate::qwen4_gpu::Qwen4Gpu::predictor_stats)
    }

    /// Expert cache hits, misses, evictions and used bytes.
    #[must_use]
    pub fn expert_cache_stats(&self) -> (u64, u64, u64, usize) {
        self.gpu
            .as_ref()
            .map_or((0, 0, 0, 0), crate::qwen4_gpu::Qwen4Gpu::expert_cache_stats)
    }

    /// PLE n-gram row cache hits and misses, summed over every table.
    #[must_use]
    pub fn ple_cache_stats(&self) -> (u64, u64) {
        let mut hits = 0u64;
        let mut misses = 0u64;
        for layer in &self.weights.layers {
            if let Some(ple) = &layer.ple {
                for table in &ple.tables {
                    let (table_hits, table_misses) = table.rows.cache_stats();
                    hits += table_hits;
                    misses += table_misses;
                }
            }
        }
        (hits, misses)
    }

    /// Per-table PLE row hits, misses, preads and bytes read.
    #[must_use]
    pub fn ple_table_stats(&self) -> Vec<(u64, u64, u64, u64)> {
        let mut stats = Vec::new();
        for layer in &self.weights.layers {
            if let Some(ple) = &layer.ple {
                for table in &ple.tables {
                    let (hits, misses) = table.rows.cache_stats();
                    let (preads, bytes) = table.rows.read_stats();
                    stats.push((hits, misses, preads, bytes));
                }
            }
        }
        stats
    }

    /// Unique PLE rows the last prefill chunk needed, zero without a GPU.
    #[must_use]
    pub fn ple_chunk_unique_rows(&self) -> usize {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::ple_chunk_unique_rows)
    }

    /// Timing ablation toggle for the PLE add; the CPU reference ignores it.
    pub fn set_ple_bypass(&mut self, bypass: bool) {
        if let Ok(gpu) = &mut self.gpu {
            gpu.set_ple_bypass(bypass);
        }
    }

    /// Runs one token against a streamed arena, staging routed experts per layer.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable, the arena holds fewer
    /// slots than top-k, or a slab read fails.
    pub fn forward_streamed(
        &mut self,
        token: u32,
        index: &oxide_io::SlabIndex,
        reader: &oxide_io::SlabReader,
    ) -> Result<Vec<f32>> {
        self.forward_streamed_mode(token, index, reader, crate::qwen4_gpu::StreamMode::Decode)
    }

    /// Runs one token with an explicit streamed cache policy.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward_streamed`].
    pub fn forward_streamed_mode(
        &mut self,
        token: u32,
        index: &oxide_io::SlabIndex,
        reader: &oxide_io::SlabReader,
        mode: crate::qwen4_gpu::StreamMode,
    ) -> Result<Vec<f32>> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        let logits = gpu.forward_streamed_mode(token, index, reader, mode)?;
        self.logits.clone_from(&logits);
        Ok(logits)
    }

    /// Runs a prompt through the streamed path without warming the host cache.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward_streamed`].
    pub fn prefill_streamed(
        &mut self,
        tokens: &[u32],
        index: &oxide_io::SlabIndex,
        reader: &oxide_io::SlabReader,
    ) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for token in tokens {
            logits = self.forward_streamed_mode(
                *token,
                index,
                reader,
                crate::qwen4_gpu::StreamMode::Prompt,
            )?;
        }
        Ok(logits)
    }

    /// Runs a prompt layer by layer in one chunk, staging each layer's expert union.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable, the chunk is too
    /// large, or a slab read fails.
    pub fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        index: &oxide_io::SlabIndex,
        reader: &oxide_io::SlabReader,
    ) -> Result<Vec<f32>> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(error.clone()))?;
        let logits = gpu.prefill_chunk(tokens, index, reader)?;
        self.logits.clone_from(&logits);
        Ok(logits)
    }

    /// Prefill groups staged, experts covered and slab regions read for them.
    #[must_use]
    pub fn prefill_union_stats(&self) -> (u64, u64, u64) {
        self.gpu
            .as_ref()
            .map_or((0, 0, 0), crate::qwen4_gpu::Qwen4Gpu::prefill_union_stats)
    }

    /// Plans rebuilt since load, a replay fixed-cost proxy.
    #[must_use]
    pub fn rebuild_count(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::rebuild_count)
    }

    /// Limits the batch encoder to the first `steps` steps, for stage bisects.
    pub fn set_debug_step_limit(&mut self, steps: Option<usize>) {
        if let Ok(gpu) = self.gpu.as_mut() {
            gpu.set_debug_step_limit(steps);
        }
    }

    /// Names of the batch steps in execution order.
    #[must_use]
    pub fn debug_batch_steps(&self) -> Vec<&'static str> {
        self.gpu.as_ref().map_or_else(
            |_| Vec::new(),
            crate::qwen4_gpu::Qwen4Gpu::debug_batch_steps,
        )
    }

    /// Names of the tree verify steps in execution order, for bisects.
    #[must_use]
    pub fn debug_layer_ends(&self) -> Vec<usize> {
        self.gpu
            .as_ref()
            .map(|gpu| gpu.debug_layer_ends())
            .unwrap_or_default()
    }

    pub fn debug_verify_steps(&self) -> Vec<&'static str> {
        self.gpu.as_ref().map_or_else(
            |_| Vec::new(),
            crate::qwen4_gpu::Qwen4Gpu::debug_verify_steps,
        )
    }

    /// Guard/run buffer indices and their first bytes, for plan-execution probes.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn debug_qsa_indices(&self) -> Option<(usize, usize, usize, [u8; 16], [u8; 16])> {
        self.gpu.as_ref().ok()?.debug_qsa_indices()
    }

    /// Rows the sparse attention marked non-finite, as (row, head, dim, kind).
    #[must_use]
    pub fn debug_guard(&self) -> Option<Vec<u32>> {
        self.gpu.as_ref().ok()?.debug_guard()
    }

    /// Debug: the gather's verify output beside the union tile's.
    #[must_use]
    pub fn debug_verify_gather_pair(&self, rows: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        self.gpu
            .as_ref()
            .ok()
            .and_then(|gpu| gpu.debug_verify_gather_pair(rows))
    }

    /// Debug: the gather's attention output beside the union tile's.
    #[must_use]
    pub fn debug_gather_pair(&self, rows: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        self.gpu
            .as_ref()
            .ok()
            .and_then(|gpu| gpu.debug_gather_pair(rows))
    }

    /// First block scores and bitmap of the last batch, for QSA diagnostics.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn debug_qsa(
        &self,
    ) -> Option<(
        Vec<f32>,
        Vec<u32>,
        usize,
        (usize, usize, usize),
        (usize, usize, usize),
        (usize, usize, usize),
        usize,
        f32,
        f32,
    )> {
        self.gpu.as_ref().ok()?.debug_qsa()
    }

    /// Longest chunk the prefill plan accepts.
    #[must_use]
    pub fn prefill_chunk_size(&self) -> usize {
        self.gpu
            .as_ref()
            .map_or(0, crate::qwen4_gpu::Qwen4Gpu::prefill_chunk_size)
    }

    /// Runs one token and returns the hidden state after the embedding and each layer.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward`].
    pub fn forward_traced(&mut self, token: u32) -> Result<Vec<(String, Vec<f32>)>> {
        let mut trace = Vec::new();
        self.forward_inner(token, Some(&mut trace))?;
        Ok(trace)
    }

    fn forward_inner(
        &mut self,
        token: u32,
        mut trace: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> Result<Vec<f32>> {
        let config = &self.weights.config;
        if token as usize >= config.vocab {
            return Err(Qwen4Error::Config(format!(
                "token {token} outside vocabulary {}",
                config.vocab
            )));
        }
        let position = self.state.position;
        if position >= config.max_context {
            return Err(Qwen4Error::Config(format!(
                "context {} reached limit {}",
                position, config.max_context
            )));
        }
        let embedded = self.weights.embed.row(token as usize)?;
        check(&embedded, "embedding")?;
        let mut hidden = vec![0.0; config.hc_width()];
        for copy in 0..config.hc {
            hidden[copy * config.hidden..(copy + 1) * config.hidden].copy_from_slice(&embedded);
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace.push(("embed".to_string(), hidden.clone()));
        }
        for index in 0..config.layers {
            let layer = &self.weights.layers[index];
            let state = &mut self.state.layers[index];
            hidden = layer_forward(
                &self.weights.device,
                config,
                layer,
                state,
                hidden,
                token,
                position,
                index,
                trace.as_deref_mut(),
            )?;
            check(&hidden, &format!("layer {index}"))?;
        }
        // Keep the pre-final-mixer multi stream for MTP drafting.
        self.hidden.clear();
        self.hidden.extend_from_slice(&hidden);
        let final_hidden = final_mix(
            &self.weights.device,
            config,
            &self.weights.final_mixer,
            &hidden,
        )?;
        self.logits = linear(&self.weights.device, &self.weights.lm_head, &final_hidden)?;
        self.state.position += 1;
        Ok(self.logits.clone())
    }

    /// Runs every token and returns the last logits.
    ///
    /// # Errors
    /// As [`Qwen4Model::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if std::env::var_os("OXIDE_TOKEN_PREFILL").is_some() {
            let mut logits = Vec::new();
            for token in tokens {
                logits = self.forward(*token)?;
            }
            self.logits.clone_from(&logits);
            return Ok(logits);
        }
        // The GPU path takes a whole chunk per dispatch; the host path stays per token.
        if let Ok(gpu) = self.gpu.as_mut() {
            let mut logits = Vec::new();
            for chunk in tokens.chunks(crate::qwen4_gpu::PREFILL_BATCH) {
                logits = gpu.forward_batch(chunk)?;
            }
            self.logits.clone_from(&logits);
            return Ok(logits);
        }
        let mut logits = Vec::new();
        for token in tokens {
            logits = self.forward(*token)?;
        }
        Ok(logits)
    }

    /// Runs a chunk and returns one logits row per token, for block verify.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable or the chunk is bad.
    pub fn forward_verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(format!("verify needs the GPU plan: {error}")))?;
        let logits = gpu.forward_verify(tokens)?;
        // Keep the last row in the shared slot, so callers can reuse it.
        self.logits.clear();
        self.logits
            .extend_from_slice(&logits[logits.len().saturating_sub(self.weights.config.vocab)..]);
        Ok(logits)
    }

    /// Runs a verify block and returns each row's greedy token plus taps.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_verify`].
    #[allow(clippy::type_complexity)]
    pub fn forward_verify_tokens_taps(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(format!("verify needs the GPU plan: {error}")))?;
        gpu.forward_verify_tokens_taps(tokens)
    }

    /// Copies the recurrent state on the device and returns the host-side mark.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable.
    /// Runs a tree verify block and returns greedy rows plus taps.
    ///
    /// Returns an error when the GPU plan is unavailable.
    pub fn forward_verify_tree_tokens_taps(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let gpu = self.gpu.as_mut().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        gpu.forward_verify_tree_tokens_taps(tokens, ancestors, depths)
    }

    /// Runs a tree verify block and returns only its greedy row tokens.
    pub fn forward_verify_tree_tokens_only(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<Vec<u32>> {
        let gpu = self.gpu.as_mut().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        gpu.forward_verify_tree_tokens_only(tokens, ancestors, depths)
    }

    /// Encodes the next tree verify command ahead of the wait.
    pub fn pre_encode_tree_verify(&mut self) -> Result<()> {
        let gpu = self.gpu.as_mut().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        gpu.pre_encode_tree_verify()
    }

    /// Reads selected rows' tap sets from the last tree verify.
    pub fn read_tree_taps_rows(&self, rows: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        let gpu = self.gpu.as_ref().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        gpu.read_tree_taps_rows(rows)
    }

    /// Reads full logits of selected rows from the last tree verify.
    pub fn read_tree_logits_rows(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let gpu = self.gpu.as_ref().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        gpu.read_tree_logits_rows(rows)
    }

    /// Host-only mark for a tree verify cycle.
    ///
    /// Returns an error when the GPU plan is unavailable.
    pub fn tree_mark(&self) -> Result<(usize, [u32; 3], u32)> {
        let gpu = self.gpu.as_ref().map_err(|error| {
            Qwen4Error::Config(format!("tree verify needs the GPU plan: {error}"))
        })?;
        Ok(gpu.tree_mark())
    }

    /// Commits an accepted tree path, updating state and PLE history.
    ///
    /// Returns an error when the GPU plan is unavailable or a commit fails.
    pub fn commit_tree(
        &mut self,
        mark: (usize, [u32; 3], u32),
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()> {
        let gpu = self.gpu.as_mut().map_err(|error| {
            Qwen4Error::Config(format!("tree commit needs the GPU plan: {error}"))
        })?;
        gpu.commit_tree(mark.0, mark.1, mark.2, path_rows, kept_tokens)
    }

    /// Queues a tree path commit without waiting for the GPU to finish.
    ///
    /// Returns an error when the GPU plan is unavailable or a commit fails to encode.
    pub fn commit_tree_deferred(
        &mut self,
        mark: (usize, [u32; 3], u32),
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()> {
        let gpu = self.gpu.as_mut().map_err(|error| {
            Qwen4Error::Config(format!("tree commit needs the GPU plan: {error}"))
        })?;
        gpu.commit_tree_deferred(mark.0, mark.1, mark.2, path_rows, kept_tokens)
    }

    /// Waits for queued GPU work on this model to finish.
    pub fn sync(&self) -> Result<()> {
        if let Ok(gpu) = self.gpu.as_ref() {
            gpu.sync()?;
        }
        Ok(())
    }

    pub fn snapshot_recurrent(&self) -> Result<(usize, [u32; 3], u32)> {
        let gpu = self
            .gpu
            .as_ref()
            .map_err(|error| Qwen4Error::Config(format!("verify needs the GPU plan: {error}")))?;
        gpu.snapshot_recurrent()?;
        let (history, segment) = gpu.ple_snapshot();
        Ok((gpu.position(), history, segment))
    }

    /// Restores a mark written by [`Self::snapshot_recurrent`].
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable.
    pub fn restore_recurrent(&mut self, mark: (usize, [u32; 3], u32)) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(format!("verify needs the GPU plan: {error}")))?;
        gpu.restore_recurrent()?;
        gpu.set_ple_snapshot(mark.1, mark.2);
        gpu.set_position(mark.0);
        Ok(())
    }

    /// Restores a verify snapshot and commits only the kept prefix rows.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable or a commit fails.
    pub fn commit_kept(&mut self, mark: (usize, [u32; 3], u32), kept: &[u32]) -> Result<()> {
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(format!("verify needs the GPU plan: {error}")))?;
        gpu.commit_kept(mark.0, mark.1, mark.2, kept)?;
        Ok(())
    }

    /// Serializes the running state so a draft can restart from it.
    ///
    /// # Errors
    /// Returns an error when the GPU plan is unavailable.
    pub fn snapshot_state(&self) -> Result<Vec<u8>> {
        let gpu = self
            .gpu
            .as_ref()
            .map_err(|error| Qwen4Error::Config(format!("snapshot needs the GPU plan: {error}")))?;
        let mut blob = Vec::new();
        blob.extend_from_slice(&(self.position() as u64).to_le_bytes());
        let (history, segment) = gpu.ple_snapshot();
        for token in history {
            blob.extend_from_slice(&token.to_le_bytes());
        }
        blob.extend_from_slice(&segment.to_le_bytes());
        blob.extend_from_slice(&gpu.snapshot_buffers());
        Ok(blob)
    }

    /// Restores a snapshot written by `snapshot_state`.
    ///
    /// # Errors
    /// Returns an error when the blob is malformed or the plan is unavailable.
    pub fn restore_state(&mut self, blob: &[u8]) -> Result<()> {
        // Header: position, three PLE history tokens, segment.
        let header = blob
            .get(..24)
            .ok_or_else(|| Qwen4Error::Config("state snapshot truncated".into()))?;
        let position =
            usize::try_from(u64::from_le_bytes(header[..8].try_into().unwrap_or([0; 8])))
                .map_err(|_| Qwen4Error::Config("state snapshot position overflow".into()))?;
        let mut history = [0u32; 3];
        for (slot, chunk) in history.iter_mut().zip(header[8..20].chunks_exact(4)) {
            *slot = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
        }
        let segment = u32::from_le_bytes(header[20..24].try_into().unwrap_or([0; 4]));
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| Qwen4Error::Config(format!("restore needs the GPU plan: {error}")))?;
        gpu.restore_buffers(&blob[24..])?;
        gpu.set_ple_snapshot(history, segment);
        gpu.set_position(position);
        self.state.position = position;
        Ok(())
    }
}

/// Maps a Qwen4 error onto the engine error the spec driver expects.
fn spec_error(error: &Qwen4Error) -> crate::error::EngineError {
    crate::error::EngineError::Config(error.to_string())
}

impl crate::spec::BlockModel for Qwen4Model {
    type Mark = (usize, [u32; 3], u32);

    fn forward_block(&mut self, tokens: &[u32]) -> crate::error::Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        // One pass over the weights serves every row, which is the whole point.
        let flat = Qwen4Model::forward_verify(self, tokens).map_err(|error| spec_error(&error))?;
        if flat.len() % tokens.len() != 0 {
            return Err(crate::EngineError::Config(format!(
                "block verify returned {} logits for {} rows",
                flat.len(),
                tokens.len()
            )));
        }
        let vocab = flat.len() / tokens.len();
        Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    fn forward_block_taps(
        &mut self,
        tokens: &[u32],
    ) -> crate::error::Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        // The verify plan captures the tapped rows beside the logits.
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| spec_error(&Qwen4Error::Config(error.clone())))?;
        let (flat, taps) = gpu
            .forward_verify_taps(tokens)
            .map_err(|error| spec_error(&error))?;
        if flat.len() % tokens.len() != 0 {
            return Err(crate::EngineError::Config(format!(
                "block verify returned {} logits for {} rows",
                flat.len(),
                tokens.len()
            )));
        }
        let vocab = flat.len() / tokens.len();
        Ok((flat.chunks(vocab).map(<[f32]>::to_vec).collect(), taps))
    }

    fn forward_block_tokens_taps(
        &mut self,
        tokens: &[u32],
    ) -> crate::error::Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.forward_verify_tokens_taps(tokens)
            .map_err(|error| spec_error(&error))
    }

    fn mark(&self) -> crate::error::Result<Self::Mark> {
        Qwen4Model::snapshot_recurrent(self).map_err(|error| spec_error(&error))
    }

    fn rewind(&mut self, mark: Self::Mark) -> crate::error::Result<()> {
        Qwen4Model::restore_recurrent(self, mark).map_err(|error| spec_error(&error))
    }
}

impl crate::spec::TreeModel for Qwen4Model {
    type Mark = (usize, [u32; 3], u32);

    fn verify_tree(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> crate::error::Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        Qwen4Model::forward_verify_tree_tokens_taps(self, tokens, ancestors, depths)
            .map_err(|error| spec_error(&error))
    }

    fn read_tree_logits(&self, rows: &[usize]) -> crate::error::Result<Vec<Vec<f32>>> {
        Qwen4Model::read_tree_logits_rows(self, rows).map_err(|error| spec_error(&error))
    }

    fn mark_tree(&self) -> crate::error::Result<Self::Mark> {
        Qwen4Model::tree_mark(self).map_err(|error| spec_error(&error))
    }

    fn commit_tree_path(
        &mut self,
        mark: Self::Mark,
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> crate::error::Result<()> {
        Qwen4Model::commit_tree(self, mark, path_rows, kept_tokens)
            .map_err(|error| spec_error(&error))
    }
}

impl crate::spec::LanguageModel for Qwen4Model {
    fn reset(&mut self) {
        Qwen4Model::reset(self);
    }

    fn prefill(&mut self, tokens: &[u32]) -> crate::error::Result<Vec<f32>> {
        Qwen4Model::prefill(self, tokens).map_err(|error| spec_error(&error))
    }

    fn forward(&mut self, token: u32) -> crate::error::Result<Vec<f32>> {
        Qwen4Model::forward(self, token).map_err(|error| spec_error(&error))
    }

    fn prefill_taps(
        &mut self,
        tokens: &[u32],
    ) -> crate::error::Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        // A plan without taps does not need the per-token path; the batched chunk is far faster.
        if Qwen4Model::tap_layers(self).is_empty() {
            let logits = Qwen4Model::prefill(self, tokens).map_err(|error| spec_error(&error))?;
            return Ok((logits, Vec::new()));
        }
        // A tap plan also runs batched and reads the captured rows back per chunk.
        let gpu = self
            .gpu
            .as_mut()
            .map_err(|error| spec_error(&Qwen4Error::Config(error.clone())))?;
        let mut taps = Vec::new();
        let mut logits = Vec::new();
        for chunk in tokens.chunks(crate::qwen4_gpu::PREFILL_BATCH) {
            let (next, set) = gpu
                .forward_batch_taps(chunk)
                .map_err(|error| spec_error(&error))?;
            logits = next;
            taps.extend(set);
        }
        self.logits.clone_from(&logits);
        Ok((logits, taps))
    }

    fn forward_taps(&mut self, token: u32) -> crate::error::Result<(Vec<f32>, Vec<Vec<f32>>)> {
        Qwen4Model::forward_attn_taps(self, token).map_err(|error| spec_error(&error))
    }

    fn checkpoint(&self) -> oxide_models::Checkpoint {
        match self.gpu.as_ref() {
            Ok(gpu) => {
                let words = gpu.snapshot_checkpoint_words();
                oxide_models::Checkpoint::from_layers(
                    self.position(),
                    self.weights.config.vocab,
                    vec![(words, Vec::new())],
                )
            }
            // No GPU plan means no state to save; restore treats this as reset.
            Err(_) => oxide_models::Checkpoint::empty(self.weights.config.vocab),
        }
    }

    fn restore(&mut self, checkpoint: &oxide_models::Checkpoint) -> crate::error::Result<()> {
        let Some((words, _)) = checkpoint.layers().first() else {
            Qwen4Model::reset(self);
            return Ok(());
        };
        // The words already are the little-endian snapshot bytes, read them in place.
        let bytes: &[u8] = bytemuck::cast_slice(words);
        let len = usize::try_from(u64::from_le_bytes(
            bytes
                .get(..8)
                .unwrap_or(&[0; 8])
                .try_into()
                .unwrap_or([0; 8]),
        ))
        .map_err(|_| crate::error::EngineError::Config("checkpoint length overflow".into()))?;
        let blob = bytes
            .get(8..8 + len)
            .ok_or_else(|| crate::error::EngineError::Config("checkpoint truncated".into()))?;
        self.restore_state(blob).map_err(|error| spec_error(&error))
    }

    fn truncate(&mut self, _position: usize) -> crate::error::Result<()> {
        Err(crate::error::EngineError::Config(
            "qwen4 recurrent state cannot truncate; restore a checkpoint instead".into(),
        ))
    }

    fn position(&self) -> usize {
        Qwen4Model::position(self)
    }
}

#[allow(clippy::too_many_arguments)]
fn layer_forward(
    device: &Device,
    config: &Qwen4Config,
    layer: &Qwen4Layer,
    state: &mut LayerState,
    hidden: Vec<f32>,
    token: u32,
    position: usize,
    index: usize,
    mut trace: Option<&mut Vec<(String, Vec<f32>)>>,
) -> Result<Vec<f32>> {
    let mut hidden = hidden;
    if let (Some(ple), Some(ple_state)) = (layer.ple.as_ref(), state.ple.as_mut()) {
        let add = ple_forward(device, config, ple, ple_state, &hidden, token)?;
        for (value, add) in hidden.iter_mut().zip(add) {
            *value += add;
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace.push((format!("L{index}_ple_add"), hidden.clone()));
        }
    }
    let (mixed, injection) = hyper_mix(device, config, &layer.attn_hc, &hidden)?;
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_attn_mix"), mixed.clone()));
    }
    let sub = if let (Some(gdn), Some(gdn_state)) = (layer.gdn.as_ref(), state.gdn.as_mut()) {
        gdn_forward(
            device,
            config,
            gdn,
            gdn_state,
            &mixed,
            index,
            trace.as_deref_mut(),
        )?
    } else if let (Some(attn), Some(attn_state)) = (layer.attn.as_ref(), state.attn.as_mut()) {
        attn_forward(device, config, attn, attn_state, &mixed, position)?
    } else {
        return Err(Qwen4Error::Config("layer has no mixer".into()));
    };
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_attn_sub"), sub.clone()));
    }
    residual(&mut hidden, &sub, &injection, config.hidden);
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_attn_res"), hidden.clone()));
    }

    let (mixed, injection) = hyper_mix(device, config, &layer.mlp_hc, &hidden)?;
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_mlp_mix"), mixed.clone()));
    }
    let sub = moe_forward(device, config, &layer.moe, &mixed)?;
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_mlp_sub"), sub.clone()));
    }
    residual(&mut hidden, &sub, &injection, config.hidden);
    if let Some(trace) = trace.as_mut() {
        trace.push((format!("L{index}_mlp_res"), hidden.clone()));
    }
    Ok(hidden)
}

pub(crate) fn residual(hidden: &mut [f32], sub: &[f32], injection: &[f32], width: usize) {
    for (copy, scale) in injection.iter().enumerate() {
        let base = copy * width;
        for index in 0..width {
            hidden[base + index] += sub[index] * scale;
        }
    }
}

pub(crate) fn hyper_mix(
    device: &Device,
    config: &Qwen4Config,
    weights: &HyperWeights,
    hidden: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let normed = grouped_rms(hidden, &weights.norm, config.hidden, config.eps);
    let down = linear(device, &weights.down, &normed)?;
    let injection = match weights.inject.as_ref() {
        Some(inject) => linear(device, inject, &normed)?,
        None => vec![0.0; config.hc],
    };
    let mut mix_input = down;
    for value in &mut mix_input {
        *value = silu(*value / config.hc as f32);
    }
    let up = linear(device, &weights.up, &mix_input)?;
    let mut mixed = vec![0.0; config.hidden];
    for copy in 0..config.hc {
        for index in 0..config.hidden {
            mixed[index] += sigmoid(up[copy * config.hidden + index])
                * normed[copy * config.hidden + index]
                / config.hc as f32;
        }
    }
    let injection: Vec<f32> = injection
        .into_iter()
        .map(|value| 2.0 * sigmoid(value / config.hc as f32))
        .collect();
    Ok((mixed, injection))
}

pub(crate) fn final_mix(
    device: &Device,
    config: &Qwen4Config,
    weights: &HyperWeights,
    hidden: &[f32],
) -> Result<Vec<f32>> {
    let normed = grouped_rms(hidden, &weights.norm, config.hidden, config.eps);
    let down = linear(device, &weights.down, &normed)?;
    let mut mix_input = down;
    for value in &mut mix_input {
        *value = silu(*value / config.hc as f32);
    }
    let up = linear(device, &weights.up, &mix_input)?;
    let mut mixed = vec![0.0; config.hidden];
    for copy in 0..config.hc {
        for index in 0..config.hidden {
            mixed[index] += sigmoid(up[copy * config.hidden + index])
                * normed[copy * config.hidden + index]
                / config.hc as f32;
        }
    }
    Ok(mixed)
}

#[allow(clippy::many_single_char_names)]
fn gdn_forward(
    device: &Device,
    config: &Qwen4Config,
    weights: &GdnWeights,
    state: &mut GdnState,
    x: &[f32],
    index: usize,
    mut trace: Option<&mut Vec<(String, Vec<f32>)>>,
) -> Result<Vec<f32>> {
    let key_heads = config.gdn_key_heads;
    let value_heads = config.gdn_value_heads;
    let key_head = config.gdn_key_dim;
    let value_head = config.gdn_value_dim;
    let key_dim = key_heads * key_head;
    let value_dim = value_heads * value_head;
    let conv_dim = key_dim * 2 + value_dim;
    let taps = config.gdn_conv;
    let jobs = [
        GemvJob {
            tensor: &weights.in_qkv,
            x,
        },
        GemvJob {
            tensor: &weights.in_z,
            x,
        },
        GemvJob {
            tensor: &weights.in_a,
            x,
        },
        GemvJob {
            tensor: &weights.in_b,
            x,
        },
    ];
    let mut out = batch(device, &jobs)?;
    let b = out.pop().unwrap_or_default();
    let a = out.pop().unwrap_or_default();
    let z = out.pop().unwrap_or_default();
    let qkv = out.pop().unwrap_or_default();
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_gdn_qkv"), qkv.clone()));
        trace.push((format!("L{index}_gdn_z"), z.clone()));
        trace.push((format!("L{index}_gdn_a"), a.clone()));
        trace.push((format!("L{index}_gdn_b"), b.clone()));
    }

    // The depthwise convolution keeps the last taps-1 inputs per channel.
    let mut convolved = vec![0.0; conv_dim];
    let history = taps.saturating_sub(1);
    for channel in 0..conv_dim {
        let base = channel * history;
        let mut sum = weights.conv[channel * taps + taps - 1] * qkv[channel];
        for tap in 0..taps - 1 {
            sum += weights.conv[channel * taps + tap] * state.conv[base + tap];
        }
        convolved[channel] = silu(sum);
        for index in 0..history.saturating_sub(1) {
            state.conv[base + index] = state.conv[base + index + 1];
        }
        if history > 0 {
            state.conv[base + history - 1] = qkv[channel];
        }
    }
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_gdn_conv"), convolved.clone()));
    }
    let q = &convolved[..key_dim];
    let k = &convolved[key_dim..key_dim * 2];
    let v = &convolved[key_dim * 2..];
    let mut q_heads = vec![0.0f32; key_dim];
    let mut k_heads = vec![0.0f32; key_dim];
    for head in 0..key_heads {
        let base = head * key_head;
        q_heads[base..base + key_head].copy_from_slice(&q[base..base + key_head]);
        k_heads[base..base + key_head].copy_from_slice(&k[base..base + key_head]);
        l2_norm(&mut q_heads[base..base + key_head]);
        l2_norm(&mut k_heads[base..base + key_head]);
        let scale = 1.0 / (key_head as f32).sqrt();
        for value in &mut q_heads[base..base + key_head] {
            *value *= scale;
        }
    }
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_gdn_q2"), q_heads.clone()));
        trace.push((format!("L{index}_gdn_k2"), k_heads.clone()));
    }
    let group = value_heads / key_heads.max(1);
    let mut output = vec![0.0f32; value_dim];
    for head in 0..value_heads {
        let key_head_index = head / group.max(1);
        let k_off = key_head_index * key_head;
        let q_off = key_head_index * key_head;
        let v_off = head * value_head;
        let beta = sigmoid(b[head]);
        let decay = (-weights.a_log[head].exp() * softplus(a[head] + weights.dt_bias[head])).exp();
        let base = head * value_head * value_head;
        for index in 0..value_head * value_head {
            state.state[base + index] *= decay;
        }
        for value in 0..value_head {
            let mut kv_mem = 0.0f32;
            for key in 0..key_head {
                kv_mem += state.state[base + key * value_head + value] * k_heads[k_off + key];
            }
            let delta = (v[v_off + value] - kv_mem) * beta;
            for key in 0..key_head {
                state.state[base + key * value_head + value] += k_heads[k_off + key] * delta;
            }
        }
        for value in 0..value_head {
            let mut sum = 0.0f32;
            for key in 0..key_head {
                sum += state.state[base + key * value_head + value] * q_heads[q_off + key];
            }
            output[v_off + value] = sum;
        }
    }
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((format!("L{index}_gdn_out"), output.clone()));
    }
    let mut gated = vec![0.0f32; value_dim];
    for head in 0..value_heads {
        let offset = head * value_head;
        let normed = grouped_rms(
            &output[offset..offset + value_head],
            &weights.norm,
            value_head,
            config.eps,
        );
        for index in 0..value_head {
            gated[offset + index] = normed[index] * sigmoid(z[offset + index]);
        }
    }
    if let Some(trace) = trace.as_mut() {
        trace.push((format!("L{index}_gdn_gated"), gated.clone()));
    }
    linear(device, &weights.out_proj, &gated)
}

pub(crate) fn attn_forward(
    device: &Device,
    config: &Qwen4Config,
    weights: &AttnWeights,
    state: &mut AttnState,
    x: &[f32],
    position: usize,
) -> Result<Vec<f32>> {
    let jobs = [
        GemvJob {
            tensor: &weights.q,
            x,
        },
        GemvJob {
            tensor: &weights.k,
            x,
        },
        GemvJob {
            tensor: &weights.v,
            x,
        },
    ];
    let mut projected = batch(device, &jobs)?;
    let v = projected.pop().unwrap_or_default();
    let k = projected.pop().unwrap_or_default();
    let q = projected.pop().unwrap_or_default();

    let kv_dim = config.kv_heads * config.head_dim;
    let mut key_row = vec![0.0f32; kv_dim];
    let mut value_row = vec![0.0f32; kv_dim];
    for head in 0..config.kv_heads {
        let base = head * config.head_dim;
        let mut key = k[base..base + config.head_dim].to_vec();
        key = grouped_rms(&key, &weights.k_norm, config.head_dim, config.eps);
        rope(&mut key, position, config.rotary_dim(), config.rope_theta);
        key_row[base..base + config.head_dim].copy_from_slice(&key);
        value_row[base..base + config.head_dim].copy_from_slice(&v[base..base + config.head_dim]);
    }
    state.keys.extend_from_slice(&key_row);
    state.values.extend_from_slice(&value_row);
    state.len += 1;

    let mut merged = vec![0.0f32; config.heads * config.head_dim];
    let group = config.heads / config.kv_heads.max(1);
    for head in 0..config.heads {
        let q_base = head * config.head_dim * 2;
        let mut query = q[q_base..q_base + config.head_dim].to_vec();
        let gate = &q[q_base + config.head_dim..q_base + config.head_dim * 2];
        query = grouped_rms(&query, &weights.q_norm, config.head_dim, config.eps);
        rope(&mut query, position, config.rotary_dim(), config.rope_theta);
        let kv_head = head / group.max(1);
        let kv_base = kv_head * config.head_dim;
        let mut scores = vec![0.0f32; state.len];
        let scale = 1.0 / (config.head_dim as f32).sqrt();
        for (cached, score) in scores.iter_mut().enumerate() {
            let key_base = cached * kv_dim + kv_base;
            let mut dot = 0.0f32;
            for index in 0..config.head_dim {
                dot += query[index] * state.keys[key_base + index];
            }
            *score = dot * scale;
        }
        softmax(&mut scores);
        let out_base = head * config.head_dim;
        for (cached, weight) in scores.iter().enumerate() {
            let value_base = cached * kv_dim + kv_base;
            for index in 0..config.head_dim {
                merged[out_base + index] += weight * state.values[value_base + index];
            }
        }
        for index in 0..config.head_dim {
            merged[out_base + index] *= sigmoid(gate[index]);
        }
    }
    linear(device, &weights.o, &merged)
}

pub(crate) fn moe_forward(
    device: &Device,
    config: &Qwen4Config,
    weights: &MoeWeights,
    x: &[f32],
) -> Result<Vec<f32>> {
    let mut logits = vec![0.0f32; config.experts];
    for (expert, logit) in logits.iter_mut().enumerate() {
        let base = expert * config.hidden;
        let mut sum = 0.0f32;
        for index in 0..config.hidden {
            sum += weights.router[base + index] * x[index];
        }
        *logit = sum;
    }
    let mut order: Vec<usize> = (0..config.experts).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let chosen = &order[..config.top_k];
    // The reference renormalizes over the selected experts only.
    let mut expert_weights: Vec<f32> = chosen.iter().map(|&expert| logits[expert]).collect();
    softmax(&mut expert_weights);

    let shared_jobs = [
        GemvJob {
            tensor: &weights.shared_gate,
            x,
        },
        GemvJob {
            tensor: &weights.shared_up,
            x,
        },
    ];
    let mut shared = batch(device, &shared_jobs)?;
    let up = shared.pop().unwrap_or_default();
    let gate = shared.pop().unwrap_or_default();
    let mut activated = vec![0.0f32; config.shared_intermediate];
    for index in 0..config.shared_intermediate {
        activated[index] = silu(gate[index]) * up[index];
    }
    let mut shared_out = linear(device, &weights.shared_down, &activated)?;
    let scalar = linear(device, &weights.shared_gate_scalar, x)?;
    let scale = sigmoid(scalar.first().copied().unwrap_or(0.0));
    for value in &mut shared_out {
        *value *= scale;
    }

    let mut jobs = Vec::with_capacity(config.top_k * 2);
    for &expert in chosen {
        jobs.push(GemvJob {
            tensor: &weights.experts_gate[expert],
            x,
        });
        jobs.push(GemvJob {
            tensor: &weights.experts_up[expert],
            x,
        });
    }
    let mut projected = batch(device, &jobs)?;
    let mut activated = Vec::with_capacity(config.top_k);
    for _ in 0..config.top_k {
        let gate = projected.remove(0);
        let up = projected.remove(0);
        let mut values = vec![0.0f32; config.moe_intermediate];
        for index in 0..config.moe_intermediate {
            values[index] = silu(gate[index]) * up[index];
        }
        activated.push(values);
    }
    let down_jobs: Vec<GemvJob<'_>> = chosen
        .iter()
        .zip(activated.iter())
        .map(|(&expert, x)| GemvJob {
            tensor: &weights.experts_down[expert],
            x,
        })
        .collect();
    let down = batch(device, &down_jobs)?;
    let mut routed = vec![0.0f32; config.hidden];
    for (values, weight) in down.iter().zip(expert_weights.iter()) {
        for index in 0..config.hidden {
            routed[index] += values[index] * weight;
        }
    }
    for index in 0..config.hidden {
        routed[index] += shared_out[index];
    }
    Ok(routed)
}

fn ple_forward(
    device: &Device,
    config: &Qwen4Config,
    weights: &PleWeights,
    state: &mut PleState,
    hidden: &[f32],
    token: u32,
) -> Result<Vec<f32>> {
    // The hash reads the current token plus the tokens before it, stopping at a stop token.
    let mut shifted = [config.eos; 4];
    shifted[0] = token;
    shifted[1] = state.history[0];
    if state.segment >= 1 {
        shifted[2] = state.history[1];
    }
    if state.segment >= 2 {
        shifted[3] = state.history[2];
    }
    let mut embedding = vec![0.0f32; config.ple_embed];
    for (head, table) in weights.tables.iter().enumerate() {
        let ngram = head / config.heads_per_ngram + 2;
        let mults = multipliers(config, ngram);
        let mut mixed = 0u64;
        for shift in 0..ngram {
            mixed ^= u64::from(shifted[shift]).wrapping_mul(mults[shift]);
        }
        let id = (mixed % table.vocab as u64) as usize;
        let row = table.rows.row(id)?;
        let width = config.ple_embed / NGRAM_HEADS;
        if row.len() != width {
            return Err(Qwen4Error::Config(format!(
                "PLE table row has {} values, expected {width}",
                row.len()
            )));
        }
        let base = head * width;
        embedding[base..base + width].copy_from_slice(&row);
    }
    state.history[2] = state.history[1];
    state.history[1] = state.history[0];
    state.history[0] = token;
    let segment = if token == config.eos {
        0
    } else {
        (state.segment + 1).min(3)
    };
    state.segment = segment;

    let jobs = [
        GemvJob {
            tensor: &weights.key,
            x: &embedding,
        },
        GemvJob {
            tensor: &weights.value,
            x: &embedding,
        },
    ];
    let mut projected = batch(device, &jobs)?;
    let value = projected.pop().unwrap_or_default();
    let key = projected.pop().unwrap_or_default();
    let key = grouped_rms(&key, &weights.norm_key, config.hidden, config.eps);
    let query = grouped_rms(hidden, &weights.norm_query, config.hidden, config.eps);
    let mut gated = vec![0.0f32; config.hc_width()];
    let scale = (config.hidden as f32).sqrt();
    for copy in 0..config.hc {
        let base = copy * config.hidden;
        let mut dot = 0.0f32;
        for index in 0..config.hidden {
            dot += key[base + index] * query[base + index];
        }
        let mut gate = dot / scale;
        gate = gate.signum() * gate.abs().max(1e-6).sqrt();
        gate = sigmoid(gate);
        for index in 0..config.hidden {
            gated[base + index] = gate * value[index];
        }
    }
    let normed = grouped_rms(&gated, &weights.norm_conv, config.hidden, config.eps);
    let width = config.hc_width();
    let taps = 4;
    let dilation = config.ngram_size;
    let history_width = (taps - 1) * dilation;
    let mut convolved = vec![0.0f32; width];
    for channel in 0..width {
        let base = channel * history_width;
        // The correlation puts the newest input on the last tap.
        let mut sum = weights.conv[channel * taps + taps - 1] * normed[channel];
        for tap in 0..taps - 1 {
            sum += weights.conv[channel * taps + tap] * state.conv[base + tap * dilation];
        }
        convolved[channel] = silu(sum);
    }
    for channel in 0..width {
        for slot in 0..history_width - 1 {
            state.conv[channel * history_width + slot] =
                state.conv[channel * history_width + slot + 1];
        }
        state.conv[channel * history_width + history_width - 1] = normed[channel];
    }
    for (value, add) in gated.iter_mut().zip(convolved) {
        *value += add;
    }
    Ok(gated)
}

fn multipliers(config: &Qwen4Config, ngram: usize) -> Vec<u64> {
    // Odd multipliers from splitmix64, bounded so a token times one stays in int64.
    let seed = 1234u64.wrapping_add(10_007u64.wrapping_mul(config.ple_index as u64));
    let half = (((1u64 << 63) - 1) / config.vocab as u64 / 2).max(1);
    let mut out = Vec::with_capacity(ngram);
    for index in 0..ngram {
        let value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index as u64 + 1));
        out.push(2 * (splitmix64(value) % half) + 1);
    }
    out
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal Qwen4 config, shaped like the 35B-A3B checkpoint.
    fn config() -> Qwen4Config {
        let json = r#"{
            "model_type": "qwen4_exp",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 1048576,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ple_embed_dim": 2048,
            "ngram_vocab_size_base": 7744,
            "quantization": { "bits": 4, "group_size": 64 },
            "hc_count": 4,
            "hc_lowrank": 256,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_layer_ids": [2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "eos_token_id": 248044
        }"#;
        let model: ModelConfig = serde_json::from_str(json).expect("config parses");
        Qwen4Config::from_model(&model).expect("qwen4 config")
    }

    #[test]
    fn qsa_geometry_reads_the_fixture() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b");
        let model = ModelConfig::from_dir(&dir).expect("fixture config");
        let parsed = Qwen4Config::from_model(&model).expect("qwen4 config");
        assert_eq!(parsed.qsa_heads, 4);
        assert_eq!(parsed.qsa_kv_heads, 1);
        assert_eq!(parsed.qsa_head_dim, 128);
        assert_eq!(parsed.qsa_budget, 2048);
        assert_eq!(parsed.qsa_ratio, 4);
        assert_eq!(parsed.qsa_top_blocks(), 512);
        assert!(parsed.has_qsa());
        assert!(!config().has_qsa());
    }

    fn bf16_bytes(value: f32) -> [u8; 2] {
        ((value.to_bits() >> 16) as u16).to_le_bytes()
    }

    #[test]
    fn geometry_matches_the_checkpoint() {
        let config = config();
        assert_eq!(config.hc_width(), 8192);
        assert_eq!(config.rotary_dim(), 64);
        assert_eq!(config.gdn_conv_dim(), 6144);
        assert_eq!(config.gdn_key(), 2048);
        assert_eq!(config.gdn_value(), 2048);
        assert_eq!(config.gdn_conv_history(), 18_432);
        assert_eq!(config.ple_layer, Some(1));
        assert_eq!((config.bits, config.group), (4, 64));
        assert_eq!(config.eos, 248_044);
    }

    #[test]
    fn context_policy_defaults_to_128k_and_caps() {
        assert_eq!(context_policy(0), DEFAULT_CONTEXT);
        assert_eq!(context_policy(32_768), 32_768);
        assert_eq!(context_policy(1_048_576), MAX_CONTEXT);
        let config = config();
        assert_eq!(config.max_context, MAX_CONTEXT);
    }

    #[test]
    fn refuses_other_families() {
        let json = r#"{ "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 1 }"#;
        let model: ModelConfig = serde_json::from_str(json).expect("config parses");
        assert!(Qwen4Config::from_model(&model).is_err());
    }

    #[test]
    fn dequant_row_unpacks_nibbles_in_order() {
        // Two words, two groups, so the scale and bias swap mid row.
        let mut packed = Vec::new();
        packed.extend_from_slice(&0x7654_3210u32.to_le_bytes());
        packed.extend_from_slice(&0xeca8_6420u32.to_le_bytes());
        let mut scale = Vec::new();
        let mut bias = Vec::new();
        for (s, b) in [(0.5f32, 0.25f32), (2.0, -1.0)] {
            scale.extend_from_slice(&bf16_bytes(s));
            bias.extend_from_slice(&bf16_bytes(b));
        }
        let mut row = Vec::new();
        dequant_row_into(&packed, &scale, &bias, 16, 8, &mut row).expect("row decodes");
        for index in 0..8 {
            assert_eq!(row[index], index as f32 * 0.5 + 0.25, "first group {index}");
            assert_eq!(
                row[index + 8],
                (index as f32 * 2.0) * 2.0 - 1.0,
                "second group {index}"
            );
        }
    }

    #[test]
    fn dequant_row_rejects_short_rows() {
        let mut row = Vec::new();
        assert!(dequant_row_into(&[0u8; 3], &[0u8; 2], &[0u8; 2], 16, 8, &mut row).is_err());
    }

    #[test]
    fn bf16_side_values_decode_exactly() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        // A tiny BF16 value that F16 rounding would shift; the source value stays exact.
        let tiny = 0x35b7u16;
        let exact = bf16_to_f32(tiny);
        assert_eq!(exact, 1.363_456_2e-6);
        assert_ne!(
            exact,
            oxide_ops::half::from_f16(oxide_ops::half::to_f16(exact))
        );
        let mut scale = Vec::new();
        let mut zero_bias = Vec::new();
        for _ in 0..2 {
            scale.extend_from_slice(&tiny.to_le_bytes());
            zero_bias.extend_from_slice(&0u16.to_le_bytes());
        }
        let mut packed = Vec::new();
        for _ in 0..2 {
            packed.extend_from_slice(&0x0000_0001u32.to_le_bytes());
        }
        let mut row = Vec::new();
        dequant_row_into(&packed, &scale, &zero_bias, 16, 8, &mut row).expect("row decodes");
        assert_eq!(row[0], exact);
        assert_eq!(row[8], exact);
        assert_eq!(decode_bf16(&scale).len(), 2);
        assert_eq!(decode_f32(&[]).len(), 0);
    }

    fn cached_row(cache: &mut RowCache, id: usize) -> Option<Vec<f32>> {
        let mut row = Vec::new();
        cache.get_into(id, &mut row).then_some(row)
    }

    #[test]
    fn row_cache_hits_and_evicts_on_collision() {
        // One set of four ways, so ids 0 and 2 share a set but not a slot.
        let mut cache = RowCache::new(4);
        assert!(cached_row(&mut cache, 0).is_none());
        cache.put(0, vec![1.0, 2.0]);
        assert_eq!(cached_row(&mut cache, 0).unwrap(), vec![1.0, 2.0]);
        cache.put(2, vec![3.0]);
        assert_eq!(cached_row(&mut cache, 0).unwrap(), vec![1.0, 2.0]);
        assert_eq!(cached_row(&mut cache, 2).unwrap(), vec![3.0]);
        let mut scratch = Vec::new();
        assert!(cache.get_into(0, &mut scratch));
        assert_eq!(scratch, vec![1.0, 2.0]);
        assert_eq!(cache.hits, 4);
        assert_eq!(cache.misses, 1);
    }

    #[test]
    fn row_cache_evicts_back_way_when_set_fills() {
        let mut cache = RowCache::new(4);
        for id in 0..4 {
            cache.put(id, vec![id as f32]);
        }
        cache.put(4, vec![4.0]);
        // Id 3 held the back way, so it is the one that goes.
        assert!(cached_row(&mut cache, 3).is_none());
        assert_eq!(cached_row(&mut cache, 4).unwrap(), vec![4.0]);
    }

    // Packed rows must dequantize bitwise like the three verbatim regions.
    #[test]
    fn packed_row_matches_verbatim_row() {
        use std::sync::Mutex;
        // cols 16 at group 8 is 8 packed bytes and 4+4 side bytes per row.
        let packed = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF];
        let scales = [0x00u8, 0x3C, 0x00, 0x3C];
        let biases = [0x00u8, 0xBC, 0x00, 0xBC];
        let mut bytes = vec![0u8; 80];
        bytes[0..8].copy_from_slice(&packed);
        bytes[16..20].copy_from_slice(&scales);
        bytes[32..36].copy_from_slice(&biases);
        bytes[64..72].copy_from_slice(&packed);
        bytes[72..76].copy_from_slice(&scales);
        bytes[76..80].copy_from_slice(&biases);
        let path =
            std::env::temp_dir().join(format!("oxide-hostquant-test-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let make = |packed_rows: Option<PackedRows>| HostQuant {
            file: Arc::clone(&file),
            weight: 0,
            scales: 16,
            biases: 32,
            vocab: 2,
            cols: 16,
            group: 8,
            packed: packed_rows,
            memory: None,
            ggml: None,
            cache: Mutex::new(RowCache::new(4)),
        };
        let verbatim = make(None);
        let packed_table = make(Some(PackedRows {
            base: 64,
            stride: 16,
            packed_len: 8,
            side_len: 4,
        }));
        let mut want = Vec::new();
        let mut got = Vec::new();
        verbatim.row_into(0, &mut want).unwrap();
        packed_table.row_into(0, &mut got).unwrap();
        assert_eq!(got.len(), 16);
        assert_eq!(got, want);
        // One pread for the packed row, three for the verbatim regions.
        assert_eq!(verbatim.read_stats(), (3, 16));
        assert_eq!(packed_table.read_stats(), (1, 16));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn multipliers_are_odd_and_bounded() {
        let config = config();
        let values = multipliers(&config, config.ngram_size);
        assert_eq!(values.len(), 3);
        for &value in &values {
            assert_eq!(value % 2, 1, "multiplier must be odd");
            assert!(value > 0 && value < (1u64 << 62));
        }
        // The seed depends on the PLE index, so the table must not repeat.
        assert_ne!(values[0], values[1]);
    }

    #[test]
    fn dense_groups_follow_layers_and_put_the_head_last() {
        assert_eq!(dense_group("model.layers.7.self_attn.q_proj", 40), 7);
        assert_eq!(dense_group("model.layers.39.mlp.shared_gate", 40), 39);
        assert_eq!(dense_group("lm_head", 40), 40);
        assert_eq!(
            dense_group("model.hyper_connection_mixer.down_proj", 40),
            40
        );
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
    }

    fn hex_bytes(text: &str) -> Vec<u8> {
        let bytes = text.as_bytes();
        assert_eq!(bytes.len() % 2, 0);
        bytes
            .chunks_exact(2)
            .map(|pair| {
                let digit = |byte: u8| match byte {
                    b'0'..=b'9' => byte - b'0',
                    b'a'..=b'f' => byte - b'a' + 10,
                    other => panic!("bad hex digit {other}"),
                };
                digit(pair[0]) * 16 + digit(pair[1])
            })
            .collect()
    }

    fn round_bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
        (rounded >> 16) as u16
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn source_dequant_matches_the_mlx_reference_row() {
        use sha2::{Digest, Sha256};
        let text = include_str!("../../../tests/golden/qwen4_source_dequant.json");
        let fixture: serde_json::Value = serde_json::from_str(text).expect("fixture json");
        let packed = hex_bytes(fixture["weight_hex"].as_str().expect("weight"));
        let scales = hex_bytes(fixture["scales_hex"].as_str().expect("scales"));
        let biases = hex_bytes(fixture["biases_hex"].as_str().expect("biases"));
        let cols = fixture["cols"].as_u64().expect("cols") as usize;
        let group = fixture["group"].as_u64().expect("group") as usize;
        let mut row = Vec::new();
        dequant_row_into(&packed, &scales, &biases, cols, group, &mut row).expect("row decodes");
        let exact: Vec<u8> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
        let exact_sha = format!("{:x}", Sha256::digest(&exact));
        assert_eq!(exact_sha, fixture["exact_f32_sha256"]);
        let bf16: Vec<u8> = row
            .iter()
            .flat_map(|value| round_bf16(*value).to_le_bytes())
            .collect();
        let bf16_sha = format!("{:x}", Sha256::digest(&bf16));
        assert_eq!(bf16_sha, fixture["mlx_bf16_sha256"]);
        // The fixture row is chosen so F16-rounded sides would decode differently.
        let side_f16 = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    oxide_ops::half::from_f16(oxide_ops::half::to_f16(bf16_to_f32(bits)))
                })
                .collect()
        };
        let scales_f16 = side_f16(&scales);
        let biases_f16 = side_f16(&biases);
        let mut any_diff = false;
        for index in 0..cols {
            let group_index = index / group;
            let raw = u32::from_le_bytes([
                packed[index / 8 * 4],
                packed[index / 8 * 4 + 1],
                packed[index / 8 * 4 + 2],
                packed[index / 8 * 4 + 3],
            ]);
            let code = ((raw >> ((index % 8) * 4)) & 0xf) as f32;
            if code * scales_f16[group_index] + biases_f16[group_index] != row[index] {
                any_diff = true;
                break;
            }
        }
        assert!(any_diff, "fixture row must expose F16 side rounding");
    }

    #[test]
    fn gpu_bf16_gemv_uses_the_exact_source_sides() {
        let text = include_str!("../../../tests/golden/qwen4_source_dequant.json");
        let fixture: serde_json::Value = serde_json::from_str(text).expect("fixture json");
        let Ok(device) = oxide_metal::Device::system_default() else {
            return;
        };
        let packed = hex_bytes(fixture["weight_hex"].as_str().expect("weight"));
        let scales = hex_bytes(fixture["scales_hex"].as_str().expect("scales"));
        let biases = hex_bytes(fixture["biases_hex"].as_str().expect("biases"));
        let cols = fixture["cols"].as_u64().expect("cols") as usize;
        let group = fixture["group"].as_u64().expect("group") as usize;
        let mut packed_buf = device.allocate(packed.len()).expect("packed");
        packed_buf.as_mut_slice().copy_from_slice(&packed);
        let mut scale_buf = device.allocate(scales.len()).expect("scales");
        scale_buf.as_mut_slice().copy_from_slice(&scales);
        let mut bias_buf = device.allocate(biases.len()).expect("biases");
        bias_buf.as_mut_slice().copy_from_slice(&biases);
        let gpu = GpuAffine::view(
            4,
            group,
            1,
            cols,
            &packed_buf,
            0,
            &scale_buf,
            0,
            &bias_buf,
            0,
        )
        .with_bf16_sides();
        let mut x = vec![0.0f32; cols];
        for (index, value) in x.iter_mut().enumerate() {
            *value = ((index * 37) % 101) as f32 / 101.0 - 0.5;
        }
        let got = linear(&device, &gpu, &x).expect("gpu gemv");
        let mut row = Vec::new();
        dequant_row_into(&packed, &scales, &biases, cols, group, &mut row).expect("cpu row");
        let want: f32 = row.iter().zip(&x).map(|(w, x)| w * x).sum();
        let side_f16 = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    oxide_ops::half::from_f16(oxide_ops::half::to_f16(bf16_to_f32(bits)))
                })
                .collect()
        };
        let scales_f16 = side_f16(&scales);
        let biases_f16 = side_f16(&biases);
        let wrong: f32 = (0..cols)
            .map(|index| {
                let raw = u32::from_le_bytes([
                    packed[index / 8 * 4],
                    packed[index / 8 * 4 + 1],
                    packed[index / 8 * 4 + 2],
                    packed[index / 8 * 4 + 3],
                ]);
                let code = ((raw >> ((index % 8) * 4)) & 0xf) as f32;
                let group_index = index / group;
                (code * scales_f16[group_index] + biases_f16[group_index]) * x[index]
            })
            .sum();
        assert!(
            (got[0] - want).abs() <= 1e-4 * (1.0 + want.abs()),
            "gpu {} vs exact {want}",
            got[0]
        );
        assert!(
            (wrong - want).abs() > 1e-6,
            "fixture must distinguish exact BF16 from F16-rounded sides"
        );
    }
}
