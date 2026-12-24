//! `DFlash2` block draft: a 5-layer head that turns the target's attention taps
//! into seven guesses per cycle.
//!
//! The draft has no embedding and no head of its own. It reads the target's
//! embedding rows for its block inputs and reuses the target's `lm_head` to
//! score candidates, so only the 395M transformer parameters live here. Every
//! guess is verified by the target, so a numeric slip in this path can only cost
//! acceptance, never change the output.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use oxide_io::Shard;
use oxide_metal::{Buffer, ComputeEncoder, ComputePipeline, Device, Library};
use oxide_ops::quant_kernels::{GpuAffine, shader_library};
use oxide_quant::affine::Affine;

use crate::qwen4::{Qwen4Error, Qwen4Weights, Result};
use crate::spec::TreeProposer;
use crate::spec::propose::{Draft, DraftSource, ProposalState, Proposer};

/// Rows per block: the anchor plus seven guesses.
pub const BLOCK: usize = 8;

/// Shards of the GPU top-K selector per block row.
const TOP_SHARDS: usize = 16;

/// Bytes the checkpoint's 81 tensors occupy, checked at load.
pub const CHECKPOINT_BYTES: u64 = 790_317_568;

/// Draft head columns: tokens below the leading boundary and from trailing on.
const DRAFT_NARROW_LEADING: usize = 95_744;
const DRAFT_LEADING: usize = 148_288;
const DRAFT_TRAILING: usize = 248_000;
const DRAFT_VOCAB: usize = 248_320;
const DRAFT_NARROW_COLUMNS: usize = DRAFT_NARROW_LEADING + DRAFT_VOCAB - DRAFT_TRAILING;
const DRAFT_COLUMNS: usize = DRAFT_LEADING + DRAFT_VOCAB - DRAFT_TRAILING;

/// Taps per block position, `[2, 2, 2048]` per convolution.
const CONV_SIDES: usize = 2;

/// Draft attention key chunks and keys per chunk.
const ATTN_CHUNKS: usize = 33;
const ATTN_KEYS: usize = 64;

pub use crate::spec::tree::TreeProposal;

/// Everything the checkpoint's `config.json` says about the draft.
#[derive(Debug, Clone)]
pub struct Dflash2Config {
    /// Hidden width.
    pub hidden: usize,
    /// Draft layers.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// MLP width.
    pub intermediate: usize,
    /// RMS norm epsilon.
    pub eps: f32,
    /// `RoPE` theta.
    pub rope_theta: f32,
    /// Sliding window, also the KV ring length.
    pub window: usize,
    /// Block width.
    pub block: usize,
    /// Token that fills the guess slots.
    pub mask: u32,
    /// Target layers whose attention input feeds the projection.
    pub taps: Vec<usize>,
    /// Taps of the dynamic convolution.
    pub conv_taps: usize,
    /// Channels per convolution group.
    pub conv_group: usize,
    /// Selector projection rank.
    pub selector_rank: usize,
    /// Candidates kept per block position.
    pub selector_top_k: usize,
}

impl Dflash2Config {
    /// Reads `config.json` next to the weights.
    ///
    /// # Errors
    /// Returns a typed error when the file is missing, malformed, or names a
    /// width the kernels do not cover.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Qwen4Error::Read {
            path: path.clone(),
            source,
        })?;
        let root: serde_json::Value = serde_json::from_str(&text)
            .map_err(|error| Qwen4Error::Config(format!("config.json: {error}")))?;
        let number = |value: &serde_json::Value, key: &str| -> Result<usize> {
            value
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|found| usize::try_from(found).ok())
                .ok_or_else(|| Qwen4Error::Config(format!("config.json lacks {key}")))
        };
        let draft = root
            .get("dflash_config")
            .ok_or_else(|| Qwen4Error::Config("config.json lacks dflash_config".into()))?;
        let taps = draft
            .get("target_layer_ids")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| Qwen4Error::Config("dflash_config lacks target_layer_ids".into()))?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|found| usize::try_from(found).ok())
                    .ok_or_else(|| Qwen4Error::Config("bad target layer id".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let eps = root
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Qwen4Error::Config("config.json lacks rms_norm_eps".into()))?;
        let theta = root
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Qwen4Error::Config("config.json lacks rope_theta".into()))?;
        let window = root
            .get("sliding_window")
            .and_then(serde_json::Value::as_u64)
            .and_then(|found| usize::try_from(found).ok())
            .unwrap_or(2048);
        Ok(Self {
            hidden: number(&root, "hidden_size")?,
            layers: number(&root, "num_hidden_layers")?,
            heads: number(&root, "num_attention_heads")?,
            kv_heads: number(&root, "num_key_value_heads")?,
            head_dim: number(&root, "head_dim")?,
            intermediate: number(&root, "intermediate_size")?,
            eps: eps as f32,
            rope_theta: theta as f32,
            window,
            block: number(draft, "block_size")?,
            mask: u32::try_from(number(draft, "mask_token_id")?)
                .map_err(|_| Qwen4Error::Config("mask token exceeds u32".into()))?,
            taps,
            conv_taps: number(draft, "conv_kernel_size")?,
            conv_group: number(draft, "conv_group_size")?,
            selector_rank: number(draft, "selector_rank")?,
            selector_top_k: number(draft, "selector_top_k")?,
        })
    }

    /// Values the convolution writes per side, `taps x groups`.
    fn conv_rows(&self) -> usize {
        CONV_SIDES * self.conv_taps * (self.hidden / self.conv_group)
    }

    /// Modeled resident bytes of a loaded draft, rings and scratch included.
    ///
    /// Mirrors [`Dflash2Draft::bytes`] without a device so `model plan` can charge it.
    #[must_use]
    pub fn resident_bytes(&self, vocab: usize) -> u64 {
        let hidden = self.hidden as u64;
        let inter = self.intermediate as u64;
        let kv = (self.kv_heads * self.head_dim) as u64;
        let qkv = (self.heads * self.head_dim) as u64;
        let conv = self.conv_rows() as u64;
        let block = BLOCK as u64;
        let ctx = CTX_BATCH as u64;
        let layers = self.layers as u64;
        // 8-bit codes plus two half side channels per 64-value group.
        let affine = |rows: u64, cols: u64| rows * cols + rows * cols.div_ceil(64) * 4;
        let mut weights = affine(hidden, hidden * self.taps.len() as u64);
        weights += 2 * hidden * 4;
        weights += layers
            * (2 * affine(hidden, hidden)
                + 2 * affine(kv, hidden)
                + 2 * affine(inter, hidden)
                + affine(hidden, inter)
                + 2 * affine(conv, hidden)
                + 2 * hidden * 4
                + 4 * self.conv_taps as u64 * hidden * 4);
        weights += affine(self.selector_rank as u64, hidden);
        // Block and context staging, plus the head rows the selector reads back.
        let arena = block * hidden * 4 * 7
            + block * qkv * 4 * 3
            + block * kv * 4 * 3
            + block * inter * 4 * 3
            + block * conv * 4
            + (block - 1) * vocab as u64 * 4
            + (block - 1) * self.selector_rank as u64 * 4
            + 2 * ctx * hidden * self.taps.len() as u64 * 4
            + 2 * ctx * hidden * 4
            + ctx * kv * 4 * 3
            + 2 * ctx * 4;
        let ring = layers * 2 * self.window as u64 * kv * 4;
        weights + arena + ring
    }
}

/// Where one tensor lives across the shards.
#[derive(Debug, Clone)]
struct Entry {
    path: PathBuf,
    offset: u64,
    shape: Vec<usize>,
    dtype: String,
}

/// Index of every tensor in a checkpoint directory.
fn index(dir: &Path) -> Result<HashMap<String, Entry>> {
    let mut found = HashMap::new();
    let entries = std::fs::read_dir(dir).map_err(|source| Qwen4Error::Read {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let path = entry
            .map_err(|source| Qwen4Error::Read {
                path: dir.to_path_buf(),
                source,
            })?
            .path();
        if path.extension().and_then(|value| value.to_str()) != Some("safetensors") {
            continue;
        }
        let shard = Shard::open(&path)?;
        for tensor in shard.tensors() {
            found.insert(
                tensor.name.to_string(),
                Entry {
                    path: path.clone(),
                    offset: tensor.file_offset as u64,
                    shape: tensor.info.shape.clone(),
                    dtype: tensor.info.dtype.clone(),
                },
            );
        }
    }
    Ok(found)
}

/// Bytes of one tensor read back from its shard.
fn read(entry: &Entry) -> Result<Vec<u8>> {
    let bytes: usize = entry.shape.iter().product::<usize>()
        * match entry.dtype.as_str() {
            "BF16" | "F16" => 2,
            "U32" | "F32" => 4,
            other => {
                return Err(Qwen4Error::Shape {
                    name: entry.path.display().to_string(),
                    reason: format!("unexpected dtype {other}"),
                });
            }
        };
    let file = File::open(&entry.path).map_err(|source| Qwen4Error::Read {
        path: entry.path.clone(),
        source,
    })?;
    let mut buffer = vec![0u8; bytes];
    file.read_exact_at(&mut buffer, entry.offset)
        .map_err(|source| Qwen4Error::Read {
            path: entry.path.clone(),
            source,
        })?;
    Ok(buffer)
}

/// Decodes BF16 or F16 to `f32`.
fn decode_half(bytes: &[u8], dtype: &str) -> Vec<f32> {
    if dtype == "BF16" {
        bytes
            .chunks_exact(2)
            .map(|chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
            .collect()
    } else {
        // Scales sit in the f16 subnormal range, so the conversion has to be exact.
        oxide_ops::half::decode(bytes)
    }
}

/// Host-side loader that quantizes every 2D tensor to 8-bit affine.
struct Loader<'a> {
    entries: &'a HashMap<String, Entry>,
    device: &'a Arc<Device>,
}

impl Loader<'_> {
    fn host(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| Qwen4Error::Tensor(name.to_string()))?;
        if entry.shape != shape {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("expected {shape:?}, found {:?}", entry.shape),
            });
        }
        if !matches!(entry.dtype.as_str(), "BF16" | "F16") {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("expected BF16 or F16, got {}", entry.dtype),
            });
        }
        Ok(decode_half(&read(entry)?, &entry.dtype))
    }

    /// Reads a small vector and keeps it on the device as f32.
    fn device_f32(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let values = self.host(name, shape)?;
        let mut buffer = self
            .device
            .allocate(values.len() * 4)
            .map_err(|error| Qwen4Error::Config(format!("upload {name}: {error}")))?;
        let bytes = buffer.as_mut_slice();
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(&values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        Ok(buffer)
    }

    fn upload(&self, bytes: &[u8], name: &str) -> Result<Buffer> {
        let mut buffer = self
            .device
            .allocate(bytes.len())
            .map_err(|error| Qwen4Error::Config(format!("upload {name}: {error}")))?;
        buffer.as_mut_slice().copy_from_slice(bytes);
        Ok(buffer)
    }

    /// Reads a BF16 matrix and quantizes it to 4-bit affine with group 64.
    fn affine(&self, name: &str, rows: usize, cols: usize) -> Result<GpuAffine> {
        let values = self.host(name, &[rows, cols])?;
        let scheme = Affine::new(4, 64)
            .map_err(|error| Qwen4Error::Config(format!("4-bit scheme: {error}")))?;
        let quantized = scheme
            .quantize(&values)
            .map_err(|error| Qwen4Error::Config(format!("quantize {name}: {error}")))?;
        let packed: Vec<u8> = quantized
            .packed
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let scales: Vec<u8> = quantized
            .scales
            .iter()
            .flat_map(|value| Self::bf16_bits(*value).to_le_bytes())
            .collect();
        let biases: Vec<u8> = quantized
            .biases
            .iter()
            .flat_map(|value| Self::bf16_bits(*value).to_le_bytes())
            .collect();
        let packed = self.upload(&packed, name)?;
        let scales = self.upload(&scales, name)?;
        let biases = self.upload(&biases, name)?;
        let gpu = GpuAffine::view(
            4, 64, rows, cols, &packed, 0, &scales, 0, &biases, 0,
        )
        .with_bf16_sides();
        if cols % 256 == 0 && cols >= 256 {
            gpu.with_tiled4_only(self.device)
                .map_err(|error| Qwen4Error::Config(format!("tile {name}: {error}")))
        } else {
            gpu.with_tiled(self.device)
                .map_err(|error| Qwen4Error::Config(format!("tile {name}: {error}")))
        }
    }

    fn bf16_bits(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7fc0;
        }
        let bits = value.to_bits();
        (((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) & 0xffff) as u16
    }
}

/// Per-layer draft weights.
struct DraftLayer {
    attn_norm: Buffer,
    mlp_norm: Buffer,
    attn_conv: ConvWeights,
    mlp_conv: ConvWeights,
    q: GpuAffine,
    k: GpuAffine,
    v: GpuAffine,
    o: GpuAffine,
    q_norm: Buffer,
    k_norm: Buffer,
    gate: GpuAffine,
    up: GpuAffine,
    down: GpuAffine,
}

/// The dynamic convolution's static half.
struct ConvWeights {
    base: Buffer,
    proj: GpuAffine,
}

/// A BF16 codebook held in memory so tree walks never hit the disk.
struct Codebook {
    data: Vec<u8>,
    rows: usize,
    cols: usize,
}

impl Codebook {
    fn open(entry: &Entry) -> Result<Self> {
        let rows = entry.shape.first().copied().unwrap_or(0);
        let cols = entry.shape.get(1).copied().unwrap_or(0);
        let bytes = rows
            .checked_mul(cols)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| Qwen4Error::Config("codebook size overflow".into()))?;
        let mut file = File::open(&entry.path).map_err(|source| Qwen4Error::Read {
            path: entry.path.clone(),
            source,
        })?;
        let mut data = vec![0u8; bytes];
        file.read_exact_at(&mut data, entry.offset)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("dflash2 codebook"),
                source,
            })?;
        Ok(Self { data, rows, cols })
    }

    fn row(&self, id: usize) -> Result<Vec<f32>> {
        if id >= self.rows {
            return Err(Qwen4Error::Config(format!(
                "codebook row {id} outside {}",
                self.rows
            )));
        }
        let at = id * self.cols * 2;
        Ok(decode_half(&self.data[at..at + self.cols * 2], "BF16"))
    }
}

/// Every draft weight, resident on the GPU at 8-bit.
pub struct Dflash2Weights {
    config: Dflash2Config,
    device: Arc<Device>,
    fc: GpuAffine,
    hidden_norm: Buffer,
    final_norm: Buffer,
    layers: Vec<DraftLayer>,
    hidden_projection: GpuAffine,
    predecessor: Codebook,
    successor: Codebook,
    device_bytes: usize,
}

impl Dflash2Weights {
    /// Loads the checkpoint at `dir` and quantizes it to 8-bit.
    ///
    /// # Errors
    /// Returns a typed error when a tensor is missing, has an unexpected shape,
    /// or the byte total does not match the published manifest.
    pub fn load(dir: &Path) -> Result<Self> {
        let config = Dflash2Config::from_dir(dir)?;
        let entries = index(dir)?;
        let total: u64 = entries
            .values()
            .map(|entry| {
                let width = match entry.dtype.as_str() {
                    "BF16" | "F16" => 2,
                    _ => 4,
                };
                entry.shape.iter().product::<usize>() as u64 * width
            })
            .sum();
        if total != CHECKPOINT_BYTES {
            return Err(Qwen4Error::Shape {
                name: dir.display().to_string(),
                reason: format!("{total} bytes, expected {CHECKPOINT_BYTES}"),
            });
        }
        let device = Arc::new(Device::system_default()?);
        let loader = Loader {
            entries: &entries,
            device: &device,
        };
        let hidden = config.hidden;
        let inter = config.intermediate;
        let fc = loader.affine("fc.weight", hidden, hidden * config.taps.len())?;
        let hidden_norm = loader.device_f32("hidden_norm.weight", &[hidden])?;
        let final_norm = loader.device_f32("norm.weight", &[hidden])?;
        let mut layers = Vec::with_capacity(config.layers);
        let conv_rows = config.conv_rows();
        for index in 0..config.layers {
            let at = |suffix: &str| format!("layers.{index}.{suffix}");
            layers.push(DraftLayer {
                attn_norm: loader.device_f32(&at("input_layernorm.weight"), &[hidden])?,
                mlp_norm: loader.device_f32(&at("post_attention_layernorm.weight"), &[hidden])?,
                attn_conv: ConvWeights {
                    base: loader.device_f32(
                        &at("attention_conv.base_kernel"),
                        &[CONV_SIDES, config.conv_taps, hidden],
                    )?,
                    proj: loader.affine(
                        &at("attention_conv.kernel_projection.weight"),
                        conv_rows,
                        hidden,
                    )?,
                },
                mlp_conv: ConvWeights {
                    base: loader.device_f32(
                        &at("mlp_conv.base_kernel"),
                        &[CONV_SIDES, config.conv_taps, hidden],
                    )?,
                    proj: loader.affine(
                        &at("mlp_conv.kernel_projection.weight"),
                        conv_rows,
                        hidden,
                    )?,
                },
                q: loader.affine(
                    &at("self_attn.q_proj.weight"),
                    config.heads * config.head_dim,
                    hidden,
                )?,
                k: loader.affine(
                    &at("self_attn.k_proj.weight"),
                    config.kv_heads * config.head_dim,
                    hidden,
                )?,
                v: loader.affine(
                    &at("self_attn.v_proj.weight"),
                    config.kv_heads * config.head_dim,
                    hidden,
                )?,
                o: loader.affine(
                    &at("self_attn.o_proj.weight"),
                    hidden,
                    config.heads * config.head_dim,
                )?,
                q_norm: loader.device_f32(&at("self_attn.q_norm.weight"), &[config.head_dim])?,
                k_norm: loader.device_f32(&at("self_attn.k_norm.weight"), &[config.head_dim])?,
                gate: loader.affine(&at("mlp.gate_proj.weight"), inter, hidden)?,
                up: loader.affine(&at("mlp.up_proj.weight"), inter, hidden)?,
                down: loader.affine(&at("mlp.down_proj.weight"), hidden, inter)?,
            });
        }
        let hidden_projection = loader.affine(
            "candidate_selector.hidden_projection.weight",
            config.selector_rank,
            hidden,
        )?;
        let predecessor = Codebook::open(
            entries
                .get("candidate_selector.predecessor_codebook")
                .ok_or_else(|| Qwen4Error::Tensor("predecessor_codebook".into()))?,
        )?;
        let successor = Codebook::open(
            entries
                .get("candidate_selector.successor_codebook")
                .ok_or_else(|| Qwen4Error::Tensor("successor_codebook".into()))?,
        )?;
        let device_bytes = fc.bytes()
            + hidden_projection.bytes()
            + layers
                .iter()
                .map(|layer| {
                    layer.q.bytes()
                        + layer.k.bytes()
                        + layer.v.bytes()
                        + layer.o.bytes()
                        + layer.gate.bytes()
                        + layer.up.bytes()
                        + layer.down.bytes()
                        + layer.attn_conv.proj.bytes()
                        + layer.mlp_conv.proj.bytes()
                })
                .sum::<usize>();
        Ok(Self {
            config,
            device,
            fc,
            hidden_norm,
            final_norm,
            layers,
            hidden_projection,
            predecessor,
            successor,
            device_bytes,
        })
    }

    /// Resident draft bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.device_bytes
    }

    /// Draft geometry.
    #[must_use]
    pub fn config(&self) -> &Dflash2Config {
        &self.config
    }
}

/// Splits for the tiled register GEMM: fill the GPU with whole 256-input units.
fn tiled_splits(grid: usize, cols: usize) -> usize {
    const TIERS: [(usize, usize, usize); 3] = [(4, 256, 8), (32, 1024, 8), (3, 512, 16)];
    let cores = 40usize;
    let mut splits = 1usize;
    while (cols / 32) % (2 * splits) == 0
        && TIERS.iter().any(|&(per_core, inputs, cap)| {
            splits < cap && grid * splits < per_core * cores && cols / (2 * splits) >= inputs
        })
    {
        splits *= 2;
    }
    splits
}

/// Optional split override for draft context updates, for tuning.
fn ctx_split_override(cols: usize, default: usize) -> usize {
    let Some(value) = std::env::var("OXIDE_CTX_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()) else {
        return default;
    };
    let units = cols / 256;
    if value > 0 && units % value == 0 {
        value
    } else {
        default
    }
}

/// Pipelines the draft dispatches, resolved once at load.
struct Plan {
    copy: ComputePipeline,
    rmsnorm: ComputePipeline,
    norm_rope: ComputePipeline,
    kv_write: ComputePipeline,
    qkv_finish: ComputePipeline,
    kv_finish: ComputePipeline,
    conv: ComputePipeline,
    attn: ComputePipeline,
    attn_split: ComputePipeline,
    attn_merge: ComputePipeline,
    swiglu: ComputePipeline,
    gemm_q4: ComputePipeline,
    gemm_q4_bf16: ComputePipeline,
    gemm_q8: ComputePipeline,
    rows_q4: ComputePipeline,
    rows_q4_bf16: ComputePipeline,
    rows_q8: ComputePipeline,
    rows_q8_b8: ComputePipeline,
    top16: ComputePipeline,
    head_q4: ComputePipeline,
    prepare16: ComputePipeline,
    prepare16_batch: ComputePipeline,
    gemm_q8_tiled: ComputePipeline,
    gemm_q8_fused: ComputePipeline,
    gemm_q8_group4: ComputePipeline,
    gemm_q4_tiled: ComputePipeline,
    gemm_q4_x2: ComputePipeline,
    gemm_q4_fused: ComputePipeline,
}

impl Plan {
    fn new(device: &Device, library: &Library) -> Result<Self> {
        let resolve = |name: &str| -> Result<ComputePipeline> {
            device
                .cached_pipeline(library, name)
                .map_err(|error| Qwen4Error::Config(format!("pipeline {name}: {error}")))
        };
        Ok(Self {
            copy: resolve("dflash2_copy")?,
            rmsnorm: resolve("dflash2_rmsnorm")?,
            norm_rope: resolve("dflash2_norm_rope")?,
            kv_write: resolve("dflash2_kv_write")?,
            qkv_finish: resolve("dflash2_qkv_finish")?,
            kv_finish: resolve("dflash2_kv_finish")?,
            conv: resolve("dflash2_conv")?,
            attn: resolve("dflash2_attn")?,
            attn_split: resolve("dflash2_attn_split")?,
            attn_merge: resolve("dflash2_attn_merge")?,
            swiglu: resolve("dflash2_swiglu")?,
            gemm_q4: resolve("gemm_q4")?,
            gemm_q4_bf16: resolve("gemm_q4_bf16")?,
            gemm_q8: resolve("gemm_q8")?,
            rows_q4: resolve("gemm_rows_q4")?,
            rows_q4_bf16: resolve("gemm_rows_q4_bf16")?,
            rows_q8: resolve("gemm_rows_q8")?,
            rows_q8_b8: resolve("gemm_rows_q8_b8")?,
            top16: resolve("dflash2_select_top16")?,
            head_q4: resolve("gemm_q4_small")?,
            prepare16: resolve("dense_prepare16")?,
            prepare16_batch: resolve("dense_prepare16_batch")?,
            gemm_q8_tiled: resolve("dense_gemm_r8_q8")?,
            gemm_q8_fused: resolve("dense_gemm_r8_q8_fused")?,
            gemm_q8_group4: resolve("dense_gemm_r8_q8_g4")?,
            gemm_q4_tiled: resolve("dense_gemm_r8")?,
            gemm_q4_x2: resolve("dense_gemm_r8_x2")?,
            gemm_q4_fused: resolve("dense_gemm_r8_fused")?,
        })
    }
}

/// Block-scratch and context buffers, allocated once.
struct Arena {
    emb: Buffer,
    res: Buffer,
    normed: Buffer,
    conv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qn: Buffer,
    kn: Buffer,
    attn: Buffer,
    attn_part: Buffer,
    attn_stats: Buffer,
    proj: Buffer,
    sub: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    hidden: Buffer,
    delta: Buffer,
    positions: Buffer,
    head_y: Buffer,
    proj_y: Buffer,
    select_ids: Buffer,
    select_vals: Buffer,
    tiled_table: Buffer,
    tiled_sums: Buffer,
    tiled_partials: Buffer,
    tiled_counters: Buffer,
    ctx_x: [Buffer; 2],
    ctx_y: [Buffer; 2],
    ctx_k: Buffer,
    ctx_v: Buffer,
    ctx_kn: Buffer,
    ctx_positions: [Buffer; 2],
}

/// Context rows staged per append command; wide batches reuse draft weights.
const CTX_BATCH: usize = 256;

impl Arena {
    fn new(device: &Device, config: &Dflash2Config, vocab: usize) -> Result<Self> {
        let hidden = config.hidden;
        let qkv = config.heads * config.head_dim;
        let kv = config.kv_heads * config.head_dim;
        let conv_rows = config.conv_rows();
        let alloc = |len: usize| -> Result<Buffer> {
            device
                .allocate(len.max(4))
                .map_err(|error| Qwen4Error::Config(format!("draft buffer: {error}")))
        };
        let mut tiled_counters = alloc(512 * 4)?;
        tiled_counters.as_mut_slice().fill(0);
        // Context GEMMs prepare up to one table per eight rows.
        let groups = CTX_BATCH.div_ceil(8);
        let max_width = hidden * config.taps.len().max(1);
        let table_bytes = groups * max_width * 8 * 4 + 1024;
        let sums_per_group = (max_width / 16 * 8) + (max_width / 32 * 8);
        let sums_bytes = groups * sums_per_group * 4 + 1024;
        Ok(Self {
            emb: alloc(BLOCK * hidden * 4)?,
            res: alloc(BLOCK * hidden * 4)?,
            normed: alloc(BLOCK * hidden * 4)?,
            conv: alloc(BLOCK * hidden * 4)?,
            q: alloc(BLOCK * qkv * 4)?,
            k: alloc(BLOCK * kv * 4)?,
            v: alloc(BLOCK * kv * 4)?,
            qn: alloc(BLOCK * qkv * 4)?,
            kn: alloc(BLOCK * kv * 4)?,
            attn: alloc(BLOCK * qkv * 4)?,
            attn_part: alloc(ATTN_CHUNKS * BLOCK * config.heads * config.head_dim * 4)?,
            attn_stats: alloc(ATTN_CHUNKS * BLOCK * config.heads * 8)?,
            proj: alloc(BLOCK * hidden * 4)?,
            sub: alloc(BLOCK * hidden * 4)?,
            gate: alloc(BLOCK * config.intermediate * 4)?,
            up: alloc(BLOCK * config.intermediate * 4)?,
            act: alloc(BLOCK * config.intermediate * 4)?,
            hidden: alloc(BLOCK * hidden * 4)?,
            delta: alloc(BLOCK * conv_rows * 4)?,
            positions: alloc(BLOCK * 4)?,
            head_y: alloc((BLOCK - 1) * vocab * 4)?,
            proj_y: alloc((BLOCK - 1) * config.selector_rank * 4)?,
            select_ids: alloc(TOP_SHARDS * (BLOCK - 1) * config.selector_top_k * 4)?,
            select_vals: alloc(TOP_SHARDS * (BLOCK - 1) * config.selector_top_k * 4)?,
            tiled_table: alloc(table_bytes)?,
            tiled_sums: alloc(sums_bytes)?,
            tiled_partials: alloc(1 << 20)?,
            tiled_counters,
            ctx_x: [
                alloc(CTX_BATCH * hidden * config.taps.len() * 4)?,
                alloc(CTX_BATCH * hidden * config.taps.len() * 4)?,
            ],
            ctx_y: [
                alloc(CTX_BATCH * hidden * 4)?,
                alloc(CTX_BATCH * hidden * 4)?,
            ],
            ctx_k: alloc(CTX_BATCH * kv * 4)?,
            ctx_v: alloc(CTX_BATCH * kv * 4)?,
            ctx_kn: alloc(CTX_BATCH * kv * 4)?,
            ctx_positions: [alloc(CTX_BATCH * 4)?, alloc(CTX_BATCH * 4)?],
        })
    }
}

/// Writes `values` into a buffer at a byte offset.
fn write_f32(buffer: &mut Buffer, offset: usize, values: &[f32]) {
    let bytes = buffer.as_mut_slice();
    for (chunk, value) in bytes[offset..offset + values.len() * 4]
        .chunks_exact_mut(4)
        .zip(values)
    {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

/// Writes `values` into a buffer at a byte offset.
fn write_u32(buffer: &mut Buffer, offset: usize, values: &[u32]) {
    let bytes = buffer.as_mut_slice();
    for (chunk, value) in bytes[offset..offset + values.len() * 4]
        .chunks_exact_mut(4)
        .zip(values)
    {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

/// Reads `count` floats starting at a byte offset.
fn read_f32(buffer: &Buffer, offset: usize, count: usize) -> Vec<f32> {
    buffer.as_slice()[offset..offset + count * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Sum, max, and a cheap bit hash of a buffer, for drift hunting.
fn checksum(values: &[f32]) -> (f64, f32, u64) {
    let mut sum = 0.0f64;
    let mut max = 0.0f32;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        sum += f64::from(*value);
        max = max.max(value.abs());
        hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
    }
    (sum, max, hash)
}

/// The top `k` logits as `(value, index)`, largest first, ties to the lower id.
fn top_candidates(logits: &[f32], k: usize) -> Vec<(f32, u32)> {
    // A tiny sorted list beats sorting the whole vocabulary every cycle.
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        if best.len() == k && *value <= best[0].0 {
            continue;
        }
        let at = best.partition_point(|(held, _)| *held < *value);
        best.insert(at, (*value, index as u32));
        if best.len() > k {
            best.remove(0);
        }
    }
    best.reverse();
    best
}

/// Reads one codebook row once per cycle.
fn cached_codebook_row<'a>(
    cache: &'a mut HashMap<u32, Vec<f32>>,
    book: &Codebook,
    token: u32,
) -> Result<&'a Vec<f32>> {
    if !cache.contains_key(&token) {
        let row = book.row(token as usize)?;
        cache.insert(token, row);
    }
    Ok(cache.get(&token).expect("cached row"))
}

/// Walks the selector lattice over precomputed codes, one greedy step per slot.
#[allow(clippy::too_many_arguments)]
fn walk_lattice<F, G>(
    unary: &[f32],
    projected: &[f32],
    vocab: usize,
    rank: usize,
    top_k: usize,
    anchor: u32,
    predecessor: F,
    successor: G,
) -> Result<Vec<u32>>
where
    F: Fn(usize) -> Result<Vec<f32>>,
    G: Fn(usize) -> Result<Vec<f32>>,
{
    let rows = BLOCK - 1;
    let mut chosen = Vec::with_capacity(rows);
    // The first slot's predecessor is the anchor token itself.
    let mut context = predecessor(anchor as usize)?;
    for row in 0..rows {
        let candidates = top_candidates(&unary[row * vocab..(row + 1) * vocab], top_k);
        let rank_row = &projected[row * rank..(row + 1) * rank];
        // The edge is the predecessor row gated by this slot's projection.
        let blended: Vec<f32> = context.iter().zip(rank_row).map(|(a, b)| a * b).collect();
        let mut best = (f32::NEG_INFINITY, 0u32);
        for (value, id) in candidates {
            let edge = successor(id as usize)?;
            let dot: f32 = blended.iter().zip(&edge).map(|(a, b)| a * b).sum();
            let score = value + dot;
            if score > best.0 {
                best = (score, id);
            }
        }
        chosen.push(best.1);
        context = predecessor(best.1 as usize)?;
    }
    Ok(chosen)
}

/// Walks the selector lattice from precomputed per-position candidates.
#[allow(clippy::too_many_arguments)]
fn walk_lattice_candidates<F, G>(
    candidates: &[Vec<(f32, u32)>],
    projected: &[f32],
    rank: usize,
    anchor: u32,
    predecessor: F,
    successor: G,
) -> Result<Vec<u32>>
where
    F: Fn(usize) -> Result<Vec<f32>>,
    G: Fn(usize) -> Result<Vec<f32>>,
{
    let mut chosen = Vec::with_capacity(candidates.len());
    let mut context = predecessor(anchor as usize)?;
    for (row, cands) in candidates.iter().enumerate() {
        let rank_row = &projected[row * rank..(row + 1) * rank];
        let blended: Vec<f32> = context.iter().zip(rank_row).map(|(a, b)| a * b).collect();
        let mut best = (f32::NEG_INFINITY, 0u32);
        for &(value, id) in cands {
            let edge = successor(id as usize)?;
            let dot: f32 = blended.iter().zip(&edge).map(|(a, b)| a * b).sum();
            let score = value + dot;
            if score > best.0 {
                best = (score, id);
            }
        }
        chosen.push(best.1);
        context = predecessor(best.1 as usize)?;
    }
    Ok(chosen)
}

/// The draft model plus its context ring and block scratch.
pub struct Dflash2Draft {
    weights: Arc<Dflash2Weights>,
    target: Arc<Qwen4Weights>,
    plan: Plan,
    device: Arc<Device>,
    queue: oxide_metal::CommandQueue,
    tree_children: usize,
    arena: Arena,
    keys: Vec<Buffer>,
    values: Vec<Buffer>,
    /// Context rows currently sitting in the rings.
    ctx_rows: usize,
    ctx_slot: usize,
    /// Seconds spent drafting, for the stats line.
    pub draft_seconds: f64,
    /// Seconds spent in the block forward.
    pub block_seconds: f64,
    /// Seconds spent in the selector stage.
    pub select_seconds: f64,
    /// Block timing split.
    pub block_encode_seconds: f64,
    pub block_wait_seconds: f64,
    pub block_gpu_seconds: f64,
    stage_leading: usize,
    stage_columns: usize,
    pending_stage: Option<oxide_metal::CommandBuffer>,
    pending_commands: Vec<oxide_metal::CommandBuffer>,
    queued_ctx: Option<(usize, usize)>,
    pred_cache: HashMap<u32, Vec<f32>>,
    succ_cache: HashMap<u32, Vec<f32>>,
}

impl Dflash2Draft {
    /// Loads the draft and allocates its rings.
    ///
    /// # Errors
    /// As [`Dflash2Weights::load`], plus a typed error for a failed allocation.
    pub fn load(dir: &Path, target: Arc<Qwen4Weights>) -> Result<Self> {
        let weights = Arc::new(Dflash2Weights::load(dir)?);
        let device = Arc::clone(&weights.device);
        let library = shader_library(&device)
            .map_err(|error| Qwen4Error::Config(format!("shader library: {error}")))?;
        let config = weights.config.clone();
        let plan = Plan::new(&device, &library)?;
        let queue = device
            .command_queue()
            .map_err(|error| Qwen4Error::Config(format!("draft queue: {error}")))?;
        let arena = Arena::new(&device, &config, target.config.vocab)?;
        let kv = config.kv_heads * config.head_dim;
        let mut keys = Vec::with_capacity(config.layers);
        let mut values = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            keys.push(
                device
                    .allocate(config.window * kv * 4)
                    .map_err(|error| Qwen4Error::Config(format!("draft kv: {error}")))?,
            );
            values.push(
                device
                    .allocate(config.window * kv * 4)
                    .map_err(|error| Qwen4Error::Config(format!("draft kv: {error}")))?,
            );
        }
        Ok(Self {
            tree_children: 4,
            weights,
            target,
            plan,
            device,
            queue,
            arena,
            keys,
            values,
            ctx_rows: 0,
            ctx_slot: 0,
            draft_seconds: 0.0,
            block_seconds: 0.0,
            select_seconds: 0.0,
            block_encode_seconds: 0.0,
            block_wait_seconds: 0.0,
            block_gpu_seconds: 0.0,
            stage_leading: DRAFT_LEADING,
            stage_columns: DRAFT_COLUMNS,
            pending_stage: None,
            pending_commands: Vec::new(),
            queued_ctx: None,
            pred_cache: HashMap::new(),
            succ_cache: HashMap::new(),
        })
    }

    /// Draft bytes, rings and scratch included.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let config = &self.weights.config;
        let kv = config.kv_heads * config.head_dim;
        let scratch = BLOCK * config.hidden * 4 * 8
            + BLOCK * config.intermediate * 4 * 3
            + BLOCK * config.conv_rows() * 4
            + (BLOCK - 1) * self.target.config.vocab * 4
            + 2 * CTX_BATCH * config.hidden * config.taps.len() * 4
            + 2 * CTX_BATCH * config.hidden * 4
            + CTX_BATCH * kv * 4 * 3
            + 2 * CTX_BATCH * 4;
        self.weights.bytes() + config.layers * 2 * config.window * kv * 4 + scratch
    }

    /// Draft geometry.
    #[must_use]
    pub fn config(&self) -> &Dflash2Config {
        &self.weights.config
    }

    /// Starts a command buffer on the device's queue.
    fn command(&self) -> Result<oxide_metal::CommandBuffer> {
        self.queue
            .command_buffer()
            .map_err(|error| Qwen4Error::Config(format!("command buffer: {error}")))
    }

    /// One 4-bit or 8-bit GEMM over `batch` activation rows.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        encoder: &ComputeEncoder<'_>,
        weight: &GpuAffine,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        batch: usize,
    ) -> Result<()> {
        self.gemm_maybe_prepared(encoder, weight, x, x_off, y, y_off, batch, true, None)
    }

    /// Tiled GEMM that can reuse a prepared input table from the caller.
    #[allow(clippy::too_many_arguments)]
    fn gemm_maybe_prepared(
        &self,
        encoder: &ComputeEncoder<'_>,
        weight: &GpuAffine,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        batch: usize,
        prepare: bool,
        splits_override: Option<usize>,
    ) -> Result<()> {
        if batch <= 8 && weight.cols % 256 == 0 {
            if let (Some(plane), Some(meta)) = (&weight.tiled, &weight.tiled_meta) {
                if prepare {
                    let params = [
                        weight.cols as u32,
                        weight.cols as u32,
                        x_off as u32,
                        batch as u32,
                    ];
                    let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
                    encoder.set_pipeline(&self.plan.prepare16);
                    encoder
                        .set_buffer(x, 0, 0)
                        .and_then(|()| encoder.set_buffer(&self.arena.tiled_table, 0, 1))
                        .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 2))
                        .map_err(|error| Qwen4Error::Config(format!("prepare bind: {error}")))?;
                    encoder
                        .set_bytes(&bytes, 3)
                        .map_err(|error| Qwen4Error::Config(format!("prepare params: {error}")))?;
                    encoder.dispatch([weight.cols.div_ceil(32), 1, 1], [128, 1, 1]);
                }
                let grid = weight.tiled_rows / 64;
                let splits = splits_override.unwrap_or_else(|| tiled_splits(grid, weight.cols));
                let params = [
                    weight.cols as u32,
                    batch as u32,
                    weight.rows as u32,
                    splits as u32,
                    grid as u32,
                    0u32,
                ];
                let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
                encoder.set_pipeline(if weight.bits == 8 {
                    &self.plan.gemm_q8_tiled
                } else {
                    &self.plan.gemm_q4_tiled
                });
                encoder
                    .set_buffer(&self.arena.tiled_table, 0, 0)
                    .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 1))
                    .and_then(|()| encoder.set_buffer(plane, 0, 2))
                    .and_then(|()| encoder.set_buffer(meta, 0, 3))
                    .and_then(|()| encoder.set_buffer(y, y_off, 4))
                    .and_then(|()| encoder.set_buffer(&self.arena.tiled_partials, 0, 5))
                    .and_then(|()| encoder.set_buffer(&self.arena.tiled_counters, 0, 6))
                    .map_err(|error| Qwen4Error::Config(format!("gemm bind: {error}")))?;
                encoder
                    .set_bytes(&bytes, 7)
                    .map_err(|error| Qwen4Error::Config(format!("gemm params: {error}")))?;
                encoder.dispatch([grid, splits, 1], [128, 1, 1]);
                return Ok(());
            }
        }
        let wide = batch > 8;
        let pipeline = match (weight.bits, wide, weight.side_bf16) {
            (4, false, true) => &self.plan.rows_q4_bf16,
            (4, true, true) => &self.plan.gemm_q4_bf16,
            (4, false, false) => &self.plan.rows_q4,
            (4, true, false) => &self.plan.gemm_q4,
            (8, false, _) if batch == 8 => &self.plan.rows_q8_b8,
            (_, false, _) => &self.plan.rows_q8,
            (_, true, _) => &self.plan.gemm_q8,
        };
        let bind = |slot: usize, buffer: &Buffer, offset: usize| -> Result<()> {
            encoder
                .set_buffer(buffer, offset, slot)
                .map_err(|error| Qwen4Error::Config(format!("bind {slot}: {error}")))
        };
        encoder.set_pipeline(pipeline);
        bind(0, &weight.packed, weight.packed_offset)?;
        bind(1, &weight.scales, weight.scales_offset)?;
        bind(2, &weight.biases, weight.biases_offset)?;
        bind(3, x, x_off)?;
        bind(4, y, y_off)?;
        let set = |slot: usize, value: u32| -> Result<()> {
            encoder
                .set_bytes(&value.to_le_bytes(), slot)
                .map_err(|error| Qwen4Error::Config(format!("param {slot}: {error}")))
        };
        set(5, weight.cols as u32)?;
        set(6, weight.group as u32)?;
        set(7, weight.rows as u32)?;
        set(8, batch as u32)?;
        if wide {
            encoder.dispatch(
                [weight.rows.div_ceil(32), batch.div_ceil(32), 1],
                [1024, 1, 1],
            );
        } else {
            // Four simdgroups, four weight rows each, all sharing one x read.
            encoder.dispatch([weight.rows.div_ceil(16), 1, 1], [128, 1, 1]);
        }
        Ok(())
    }

    /// Batched 8-bit GEMM over prepared tables, four eight-row groups per tile.
    #[allow(clippy::too_many_arguments)]
    fn gemm_q8_batch(
        &self,
        encoder: &ComputeEncoder<'_>,
        weight: &GpuAffine,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        rows: usize,
    ) -> Result<()> {
        let (Some(plane), Some(meta)) = (&weight.tiled, &weight.tiled_meta) else {
            return Err(Qwen4Error::Config(
                "batched gemm needs tiled weights".into(),
            ));
        };
        if weight.bits != 8 || weight.cols % 256 != 0 {
            return Err(Qwen4Error::Config(
                "batched gemm needs 8-bit wide weights".into(),
            ));
        }
        let groups = rows.div_ceil(8);
        let row_blocks = groups.div_ceil(4);
        let grid = weight.tiled_rows / 64;
        // Split K only when the row blocks leave the GPU underfilled.
        let mut splits = 1usize;
        loop {
            let next = splits * 2;
            if grid * row_blocks * splits >= 40 {
                break;
            }
            if (weight.cols / 32) % (2 * next) != 0 || weight.cols / (2 * next) < 512 {
                break;
            }
            if next * rows * weight.rows * 4 > (1 << 20) {
                break;
            }
            splits = next;
        }
        let prep = [
            weight.cols as u32,
            weight.cols as u32,
            x_off as u32,
            rows as u32,
        ];
        let prep_bytes: Vec<u8> = prep.iter().flat_map(|v| v.to_le_bytes()).collect();
        encoder.set_pipeline(&self.plan.prepare16_batch);
        encoder
            .set_buffer(x, 0, 0)
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_table, 0, 1))
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 2))
            .map_err(|error| Qwen4Error::Config(format!("batch prep bind: {error}")))?;
        encoder
            .set_bytes(&prep_bytes, 3)
            .map_err(|error| Qwen4Error::Config(format!("batch prep params: {error}")))?;
        encoder.dispatch([weight.cols.div_ceil(32), groups, 1], [128, 1, 1]);
        let params = [
            weight.cols as u32,
            rows as u32,
            weight.rows as u32,
            splits as u32,
            grid as u32,
            0u32,
        ];
        let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        encoder.set_pipeline(&self.plan.gemm_q8_group4);
        encoder
            .set_buffer(&self.arena.tiled_table, 0, 0)
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 1))
            .and_then(|()| encoder.set_buffer(plane, 0, 2))
            .and_then(|()| encoder.set_buffer(meta, 0, 3))
            .and_then(|()| encoder.set_buffer(y, y_off, 4))
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_partials, 0, 5))
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_counters, 0, 6))
            .map_err(|error| Qwen4Error::Config(format!("batch gemm bind: {error}")))?;
        encoder
            .set_bytes(&bytes, 7)
            .map_err(|error| Qwen4Error::Config(format!("batch gemm params: {error}")))?;
        encoder.dispatch([grid, splits, row_blocks], [128, 1, 1]);
        Ok(())
    }

    /// Wide context projection, chunked into eight-row tiles for 4-bit weights.
    fn gemm_wide(
        &self,
        encoder: &ComputeEncoder<'_>,
        weight: &GpuAffine,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        rows: usize,
    ) -> Result<()> {
        if weight.bits == 8 {
            return self.gemm_q8_batch(encoder, weight, x, x_off, y, y_off, rows);
        }
        for start in (0..rows).step_by(8) {
            let take = (rows - start).min(8);
            self.gemm_maybe_prepared(
                encoder,
                weight,
                x,
                x_off + start * weight.cols * 4,
                y,
                y_off + start * weight.rows * 4,
                take,
                true,
                None,
            )?;
        }
        Ok(())
    }

    /// Fused multi-projection GEMM sharing one prepared input table.
    fn gemm_fused(
        &self,
        encoder: &ComputeEncoder<'_>,
        segments: &[(&GpuAffine, &Buffer, usize)],
        x: &Buffer,
        x_off: usize,
    ) -> Result<()> {
        self.gemm_fused_rows(encoder, segments, x, x_off, BLOCK, true, None)
    }

    /// Fused multi-projection 8-bit GEMM over a prepared table.
    fn gemm_fused_rows(
        &self,
        encoder: &ComputeEncoder<'_>,
        segments: &[(&GpuAffine, &Buffer, usize)],
        x: &Buffer,
        x_off: usize,
        batch: usize,
        prepare: bool,
        splits_override: Option<usize>,
    ) -> Result<()> {
        if segments.is_empty() || segments.len() > 4 {
            return Err(Qwen4Error::Config(
                "draft fused gemm needs one to four segments".into(),
            ));
        }
        let cols = segments[0].0.cols;
        let bits = segments[0].0.bits;
        let mut tile_counts = [0usize; 4];
        let mut strides = [0usize; 4];
        let mut offsets = [0u32; 4];
        let mut out_offsets = [0usize; 4];
        let mut total = 0usize;
        for (i, (weight, _, y_off)) in segments.iter().enumerate() {
            if weight.bits != bits
                || (bits != 4 && bits != 8)
                || weight.cols != cols
                || weight.tiled.is_none()
                || weight.tiled_meta.is_none()
            {
                return Err(Qwen4Error::Config("draft fused segment mismatch".into()));
            }
            let grid = weight.tiled_rows / 64;
            tile_counts[i] = grid;
            strides[i] = weight.rows;
            out_offsets[i] = *y_off;
            total += grid;
        }
        let splits = splits_override.unwrap_or_else(|| tiled_splits(total, cols));
        let mut offset = 0usize;
        for (i, (weight, _, _)) in segments.iter().enumerate() {
            offsets[i] = offset as u32;
            offset += splits * 8 * weight.rows;
        }
        if prepare {
            let prep = [cols as u32, cols as u32, x_off as u32, batch as u32];
            let prep_bytes: Vec<u8> = prep.iter().flat_map(|v| v.to_le_bytes()).collect();
            encoder.set_pipeline(&self.plan.prepare16);
            encoder
                .set_buffer(x, 0, 0)
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_table, 0, 1))
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 2))
                .map_err(|error| Qwen4Error::Config(format!("fused prep bind: {error}")))?;
            encoder
                .set_bytes(&prep_bytes, 3)
                .map_err(|error| Qwen4Error::Config(format!("fused prep params: {error}")))?;
            encoder.dispatch([cols.div_ceil(32), 1, 1], [128, 1, 1]);
        }
        encoder.set_pipeline(if bits == 8 {
            &self.plan.gemm_q8_fused
        } else {
            &self.plan.gemm_q4_fused
        });
        encoder
            .set_buffer(&self.arena.tiled_table, 0, 0)
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 1))
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_partials, 0, 2))
            .and_then(|()| encoder.set_buffer(&self.arena.tiled_counters, 0, 3))
            .map_err(|error| Qwen4Error::Config(format!("fused gemm bind: {error}")))?;
        let first = segments[0].0;
        let first_plane = first.tiled.as_ref().expect("tiled plane");
        let first_meta = first.tiled_meta.as_ref().expect("tiled meta");
        let first_out = segments[0].1;
        for i in 0..4usize {
            let (plane, meta, out, out_off) = if i < segments.len() {
                let (weight, out, _) = segments[i];
                (
                    weight.tiled.as_ref().unwrap(),
                    weight.tiled_meta.as_ref().unwrap(),
                    out,
                    out_offsets[i],
                )
            } else {
                (first_plane, first_meta, first_out, 0)
            };
            encoder
                .set_buffer(plane, 0, 5 + i * 3)
                .and_then(|()| encoder.set_buffer(meta, 0, 6 + i * 3))
                .and_then(|()| encoder.set_buffer(out, out_off, 7 + i * 3))
                .map_err(|error| Qwen4Error::Config(format!("fused gemm segment bind: {error}")))?;
        }
        let values = [
            cols as u32,
            batch as u32,
            splits as u32,
            tile_counts[0] as u32,
            tile_counts[1] as u32,
            tile_counts[2] as u32,
            tile_counts[3] as u32,
            strides[0] as u32,
            strides[1] as u32,
            strides[2] as u32,
            strides[3] as u32,
            offsets[0],
            offsets[1],
            offsets[2],
            offsets[3],
        ];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        encoder
            .set_bytes(&bytes, 4)
            .map_err(|error| Qwen4Error::Config(format!("fused gemm params: {error}")))?;
        encoder.dispatch([total, splits, 1], [128, 1, 1]);
        Ok(())
    }

    /// One draft kernel with a trailing constant parameter block.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::unused_self)]
    fn run(
        &self,
        encoder: &ComputeEncoder<'_>,
        pipeline: &ComputePipeline,
        binds: &[(&Buffer, usize, usize)],
        params: &[u32],
        param_slot: usize,
        grid: [usize; 3],
        threads: [usize; 3],
    ) -> Result<()> {
        encoder.set_pipeline(pipeline);
        for (buffer, offset, slot) in binds {
            encoder
                .set_buffer(buffer, *offset, *slot)
                .map_err(|error| Qwen4Error::Config(format!("bind {slot}: {error}")))?;
        }
        let bytes: Vec<u8> = params
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        encoder
            .set_bytes(&bytes, param_slot)
            .map_err(|error| Qwen4Error::Config(format!("params: {error}")))?;
        encoder.dispatch(grid, threads);
        Ok(())
    }

    /// Batched RMS norm, optionally summing a residual first.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        encoder: &ComputeEncoder<'_>,
        x: &Buffer,
        residual: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        res_out: &Buffer,
        rows: usize,
        do_add: bool,
    ) -> Result<()> {
        let width = self.weights.config.hidden as u32;
        let eps = self.weights.config.eps.to_bits();
        self.run(
            encoder,
            &self.plan.rmsnorm,
            &[
                (x, 0, 0),
                (residual, 0, 1),
                (weight, 0, 2),
                (out, 0, 3),
                (res_out, 0, 4),
            ],
            &[width, eps, u32::from(do_add)],
            5,
            [rows, 1, 1],
            [256, 1, 1],
        )
    }

    /// Per-head norm plus `RoPE` over `rows` rows of `heads` heads.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(
        &self,
        encoder: &ComputeEncoder<'_>,
        x: &Buffer,
        weight: &Buffer,
        positions: &Buffer,
        out: &Buffer,
        rows: usize,
        heads: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        self.run(
            encoder,
            &self.plan.norm_rope,
            &[(x, 0, 0), (weight, 0, 1), (positions, 0, 2), (out, 0, 3)],
            &[
                rows as u32,
                heads as u32,
                config.head_dim as u32,
                config.head_dim as u32,
                config.rope_theta.to_bits(),
                config.eps.to_bits(),
            ],
            4,
            [rows * heads, 1, 1],
            [32, 1, 1],
        )
    }

    /// Grouped dynamic convolution for one side of a sublayer.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        encoder: &ComputeEncoder<'_>,
        hidden: &Buffer,
        weights: &ConvWeights,
        delta: &Buffer,
        out: &Buffer,
        rows: usize,
        side: u32,
        block_start: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        let width = config.hidden;
        self.run(
            encoder,
            &self.plan.conv,
            &[
                (hidden, 0, 0),
                (&weights.base, 0, 1),
                (delta, 0, 2),
                (out, 0, 3),
            ],
            &[
                rows as u32,
                width as u32,
                config.conv_taps as u32,
                (width / config.conv_group) as u32,
                config.conv_group as u32,
                config.block as u32,
                side,
                block_start as u32,
            ],
            4,
            [(rows * width).div_ceil(256), 1, 1],
            [256, 1, 1],
        )
    }

    /// Writes `rows` rows of normalized, rotated keys and raw values into the rings.
    fn write_kv(
        &self,
        encoder: &ComputeEncoder<'_>,
        layer: usize,
        k: &Buffer,
        v: &Buffer,
        positions: &Buffer,
        rows: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        self.run(
            encoder,
            &self.plan.kv_write,
            &[
                (k, 0, 0),
                (v, 0, 1),
                (&self.keys[layer], 0, 2),
                (&self.values[layer], 0, 3),
                (positions, 0, 4),
            ],
            &[
                rows as u32,
                config.kv_heads as u32,
                config.head_dim as u32,
                config.window as u32,
            ],
            5,
            [
                (rows * config.kv_heads * config.head_dim).div_ceil(256),
                1,
                1,
            ],
            [256, 1, 1],
        )
    }

    /// Waits for queued draft commands before host reads the rings.
    fn wait_pending(&mut self) -> Result<()> {
        self.flush_queued_context()?;
        if let Some(command) = self.pending_stage.take() {
            command.wait_until_completed();
            command.check()?;
        }
        for pending in self.pending_commands.drain(..) {
            pending.wait_until_completed();
            pending.check()?;
        }
        Ok(())
    }

    /// Appends every ring buffer as float words, layer by layer.
    fn snapshot_rings(&self, out: &mut Vec<f32>) -> Result<()> {
        let kv = self.weights.config.kv_heads * self.weights.config.head_dim;
        let count = self.weights.config.window * kv;
        let expected = count * 4;
        for buffer in self.keys.iter().chain(&self.values) {
            let bytes = buffer.as_slice();
            if bytes.len() != expected {
                return Err(Qwen4Error::Config("draft ring size mismatch".into()));
            }
            let words: &[f32] = bytemuck::cast_slice(bytes);
            out.extend_from_slice(words);
        }
        Ok(())
    }

    /// Writes saved ring words back into every layer's key and value ring.
    fn restore_rings(&mut self, words: &[f32]) -> Result<()> {
        let kv = self.weights.config.kv_heads * self.weights.config.head_dim;
        let count = self.weights.config.window * kv;
        let buffers = self.keys.len() + self.values.len();
        if words.len() != buffers * count {
            return Err(Qwen4Error::Config(format!(
                "draft ring snapshot holds {} words, expected {}",
                words.len(),
                buffers * count
            )));
        }
        let mut cursor = 0usize;
        for buffer in self.keys.iter_mut().chain(self.values.iter_mut()) {
            let bytes: &[u8] = bytemuck::cast_slice(&words[cursor..cursor + count]);
            buffer.as_mut_slice().copy_from_slice(bytes);
            cursor += count;
        }
        Ok(())
    }

    /// Clears the draft rings and context rows for a fresh sequence.
    pub fn clear_context(&mut self) {
        self.queued_ctx = None;
        for buffer in self.keys.iter().chain(&self.values) {
            let mut buffer = buffer.clone();
            buffer.as_mut_slice().fill(0);
        }
        self.ctx_rows = 0;
    }

    /// Appends the projected target hidden of committed rows to every ring.
    ///
    /// # Errors
    /// Returns a typed error when the batch is empty or a tap set does not
    /// match the draft projection.
    pub fn append_context(&mut self, positions: &[usize], taps: &[Vec<Vec<f32>>]) -> Result<()> {
        if positions.len() != taps.len() {
            return Err(Qwen4Error::Config(format!(
                "context append holds {} positions and {} taps",
                positions.len(),
                taps.len()
            )));
        }
        // Rings take absolute positions, so the staging plan can run in chunks.
        for (at, set) in positions.chunks(CTX_BATCH).zip(taps.chunks(CTX_BATCH)) {
            self.append_rows(at, set)?;
        }
        Ok(())
    }

    fn prepare_append(
        &mut self,
        positions: &[usize],
        taps: &[Vec<Vec<f32>>],
        slot: usize,
    ) -> Result<usize> {
        if positions.is_empty() {
            return Ok(0);
        }
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        let width = hidden * config.taps.len();
        let rows = positions.len();
        let bytes = self.arena.ctx_x[slot].as_mut_slice();
        for (row, set) in taps.iter().enumerate() {
            if set.len() != config.taps.len() || set.iter().any(|tap| tap.len() != hidden) {
                return Err(Qwen4Error::Config(
                    "tap set does not match the draft projection".into(),
                ));
            }
            for (slot, tap) in set.iter().enumerate() {
                let at = (row * width + slot * hidden) * 4;
                bytes[at..at + tap.len() * 4].copy_from_slice(bytemuck::cast_slice(tap));
            }
        }
        let pos_bytes = self.arena.ctx_positions[slot].as_mut_slice();
        for (chunk, value) in pos_bytes.chunks_exact_mut(4).zip(positions) {
            chunk.copy_from_slice(&(*value as u32).to_le_bytes());
        }
        self.ctx_rows = rows;
        self.ctx_slot = slot;
        Ok(rows)
    }

    fn encode_append_rows(
        &self,
        encoder: &ComputeEncoder<'_>,
        rows: usize,
        slot: usize,
    ) -> Result<()> {
        let config = self.weights.config.clone();
        let wide = rows > 8;
        if wide {
            self.gemm_wide(
                encoder,
                &self.weights.fc,
                &self.arena.ctx_x[slot],
                0,
                &self.arena.ctx_y[slot],
                0,
                rows,
            )?;
        } else {
            let grid = self.weights.fc.tiled_rows / 64;
            let base_splits = tiled_splits(grid, self.weights.fc.cols);
            let splits = ctx_split_override(self.weights.fc.cols, base_splits);
            self.gemm_maybe_prepared(
                encoder,
                &self.weights.fc,
                &self.arena.ctx_x[slot],
                0,
                &self.arena.ctx_y[slot],
                0,
                rows,
                true,
                Some(splits),
            )?;
        }
        self.norm(
            encoder,
            &self.arena.ctx_y[slot],
            &self.arena.ctx_y[slot],
            &self.weights.hidden_norm,
            &self.arena.ctx_y[slot],
            &self.arena.ctx_y[slot],
            rows,
            false,
        )?;
        // Small updates share one prepared table; wide batches use grouped tiles.
        if !wide {
            let prep = [
                config.hidden as u32,
                config.hidden as u32,
                0u32,
                rows as u32,
            ];
            let prep_bytes: Vec<u8> = prep.iter().flat_map(|v| v.to_le_bytes()).collect();
            encoder.set_pipeline(&self.plan.prepare16);
            encoder
                .set_buffer(&self.arena.ctx_y[slot], 0, 0)
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_table, 0, 1))
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 2))
                .map_err(|error| Qwen4Error::Config(format!("ctx prep bind: {error}")))?;
            encoder
                .set_bytes(&prep_bytes, 3)
                .map_err(|error| Qwen4Error::Config(format!("ctx prep params: {error}")))?;
            encoder.dispatch([config.hidden.div_ceil(32), 1, 1], [128, 1, 1]);
        }
        for (index, layer) in self.weights.layers.iter().enumerate() {
            if wide && layer.k.bits == 8 {
                self.gemm_q8_batch(
                    encoder,
                    &layer.k,
                    &self.arena.ctx_y[slot],
                    0,
                    &self.arena.ctx_k,
                    0,
                    rows,
                )?;
                self.gemm_q8_batch(
                    encoder,
                    &layer.v,
                    &self.arena.ctx_y[slot],
                    0,
                    &self.arena.ctx_v,
                    0,
                    rows,
                )?;
            } else if wide {
                // 4-bit wide updates reuse the eight-row fused tile per chunk.
                for start in (0..rows).step_by(8) {
                    let take = (rows - start).min(8);
                    self.gemm_fused_rows(
                        encoder,
                        &[
                            (&layer.k, &self.arena.ctx_k, start * layer.k.rows * 4),
                            (&layer.v, &self.arena.ctx_v, start * layer.v.rows * 4),
                        ],
                        &self.arena.ctx_y[slot],
                        start * config.hidden * 4,
                        take,
                        true,
                        None,
                    )?;
                }
            } else {
                let grid = (layer.k.tiled_rows / 64) + (layer.v.tiled_rows / 64);
                let base_splits = tiled_splits(grid, config.hidden);
                let splits = ctx_split_override(config.hidden, base_splits);
                self.gemm_fused_rows(
                    &encoder,
                    &[
                        (&layer.k, &self.arena.ctx_k, 0),
                        (&layer.v, &self.arena.ctx_v, 0),
                    ],
                    &self.arena.ctx_y[slot],
                    0,
                    rows,
                    false,
                    Some(splits),
                )?;
            }
            self.run(
                &encoder,
                &self.plan.kv_finish,
                &[
                    (&self.arena.ctx_k, 0, 0),
                    (&layer.k_norm, 0, 1),
                    (&self.arena.ctx_v, 0, 2),
                    (&self.keys[index], 0, 3),
                    (&self.values[index], 0, 4),
                    (&self.arena.ctx_positions[slot], 0, 5),
                ],
                &[
                    rows as u32,
                    config.kv_heads as u32,
                    config.head_dim as u32,
                    config.head_dim as u32,
                    (config.rope_theta as f32).to_bits(),
                    config.eps.to_bits(),
                    config.window as u32,
                ],
                6,
                [rows * config.kv_heads, 1, 1],
                [32, 1, 1],
            )?;
        }
        Ok(())
    }

    fn append_rows(&mut self, positions: &[usize], taps: &[Vec<Vec<f32>>]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        let rows = self.prepare_append(positions, taps, 0)?;
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.encode_append_rows(&encoder, rows, 0)?;
        }
        command.commit();
        command.wait_until_completed();
        command.check()?;
        Ok(())
    }

    /// Encodes a context update waiting for the next draft block command.
    fn flush_queued_context(&mut self) -> Result<()> {
        let Some((slot, rows)) = self.queued_ctx.take() else {
            return Ok(());
        };
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.encode_append_rows(&encoder, rows, slot)?;
        }
        command.commit();
        self.pending_commands.push(command);
        Ok(())
    }

    /// Prepares context rows to encode inside the next draft block command.
    pub fn queue_context_rows(
        &mut self,
        positions: &[usize],
        taps: &[Vec<Vec<f32>>],
    ) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        if positions.len() > CTX_BATCH {
            self.flush_queued_context()?;
            return self.append_context_deferred(positions, taps);
        }
        if self.queued_ctx.is_some()
            || !self.pending_commands.is_empty()
            || self.pending_stage.is_some()
        {
            self.wait_pending()?;
        }
        let slot = 0usize;
        let rows = self.prepare_append(positions, taps, slot)?;
        self.queued_ctx = Some((slot, rows));
        Ok(())
    }

    /// Queues context rows without waiting, so later GPU work can follow them.
    pub fn append_context_deferred(
        &mut self,
        positions: &[usize],
        taps: &[Vec<Vec<f32>>],
    ) -> Result<()> {
        if positions.len() != taps.len() {
            return Err(Qwen4Error::Config(format!(
                "context append holds {} positions and {} taps",
                positions.len(),
                taps.len()
            )));
        }
        self.flush_queued_context()?;
        if !self.pending_commands.is_empty() {
            let timing = std::env::var_os("OXIDE_DRAFT_TIMING").is_some();
            for pending in self.pending_commands.drain(..) {
                pending.wait_until_completed();
                pending.check()?;
                if timing {
                    eprintln!("draft timing old_ctx_gpu={:.3}ms", pending.gpu_seconds() * 1e3);
                }
            }
        }
        let mut chunk = 0usize;
        for (at, set) in positions.chunks(CTX_BATCH).zip(taps.chunks(CTX_BATCH)) {
            if at.is_empty() {
                continue;
            }
            if chunk >= 2 {
                for pending in self.pending_commands.drain(..) {
                    pending.wait_until_completed();
                    pending.check()?;
                }
            }
            let slot = chunk & 1;
            let rows = self.prepare_append(at, set, slot)?;
            let command = self.command()?;
            {
                let encoder = command
                    .compute()
                    .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
                self.encode_append_rows(&encoder, rows, slot)?;
            }
            command.commit();
            self.pending_commands.push(command);
            chunk += 1;
        }
        Ok(())
    }

    /// Runs one block: the anchor plus seven slots, layer by layer.
    ///
    /// # Errors
    /// Returns a typed error when the block width or a dispatch is wrong.
    pub fn block(&mut self, ids: &[u32], start: usize) -> Result<Vec<f32>> {
        self.run_block(ids, start, usize::MAX)
    }

    fn encode_block(&self, encoder: &ComputeEncoder<'_>, start: usize, limit: usize) -> Result<()> {
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        let _ = hidden;
        let active_chunks = ((start + BLOCK - 1) / ATTN_KEYS + 1).min(ATTN_CHUNKS);
        // First residual is the block embedding itself.
        self.run(
            &encoder,
            &self.plan.copy,
            &[(&self.arena.emb, 0, 0), (&self.arena.res, 0, 1)],
            &[(BLOCK * hidden) as u32],
            2,
            [(BLOCK * hidden).div_ceil(256), 1, 1],
            [256, 1, 1],
        )?;
        for (index, layer) in self.weights.layers.iter().enumerate().take(limit) {
            let x = if index == 0 {
                &self.arena.emb
            } else {
                &self.arena.proj
            };
            // Attention half: norm, conv prepare, projections, attention, conv finish.
            self.norm(
                &encoder,
                x,
                &self.arena.res,
                &layer.attn_norm,
                &self.arena.normed,
                &self.arena.res,
                BLOCK,
                index != 0,
            )?;
            self.gemm(
                &encoder,
                &layer.attn_conv.proj,
                &self.arena.normed,
                0,
                &self.arena.delta,
                0,
                BLOCK,
            )?;
            self.conv(
                &encoder,
                &self.arena.normed,
                &layer.attn_conv,
                &self.arena.delta,
                &self.arena.conv,
                BLOCK,
                0,
                start,
            )?;
            self.gemm_fused(
                &encoder,
                &[
                    (&layer.q, &self.arena.q, 0),
                    (&layer.k, &self.arena.k, 0),
                    (&layer.v, &self.arena.v, 0),
                ],
                &self.arena.conv,
                0,
            )?;
            self.run(
                &encoder,
                &self.plan.qkv_finish,
                &[
                    (&self.arena.q, 0, 0),
                    (&layer.q_norm, 0, 1),
                    (&self.arena.qn, 0, 2),
                    (&self.arena.k, 0, 3),
                    (&layer.k_norm, 0, 4),
                    (&self.arena.v, 0, 5),
                    (&self.keys[index], 0, 6),
                    (&self.values[index], 0, 7),
                    (&self.arena.positions, 0, 8),
                ],
                &[
                    BLOCK as u32,
                    config.heads as u32,
                    config.kv_heads as u32,
                    config.head_dim as u32,
                    config.head_dim as u32,
                    (config.rope_theta as f32).to_bits(),
                    config.eps.to_bits(),
                    config.window as u32,
                ],
                9,
                [BLOCK * (config.heads + config.kv_heads), 1, 1],
                [32, 1, 1],
            )?;
            if config.head_dim == 128 && config.heads == config.kv_heads * 8 {
                self.run(
                    &encoder,
                    &self.plan.attn_split,
                    &[
                        (&self.arena.qn, 0, 0),
                        (&self.keys[index], 0, 1),
                        (&self.values[index], 0, 2),
                        (&self.arena.positions, 0, 3),
                        (&self.arena.attn_part, 0, 4),
                        (&self.arena.attn_stats, 0, 5),
                    ],
                    &[
                        BLOCK as u32,
                        config.heads as u32,
                        config.kv_heads as u32,
                        config.head_dim as u32,
                        config.window as u32,
                        config.window as u32,
                        active_chunks as u32,
                        ATTN_KEYS as u32,
                    ],
                    6,
                    [active_chunks, BLOCK, config.kv_heads],
                    [64, 1, 1],
                )?;
                self.run(
                    &encoder,
                    &self.plan.attn_merge,
                    &[
                        (&self.arena.attn_part, 0, 0),
                        (&self.arena.attn_stats, 0, 1),
                        (&self.arena.attn, 0, 2),
                    ],
                    &[
                        BLOCK as u32,
                        config.heads as u32,
                        config.head_dim as u32,
                        active_chunks as u32,
                    ],
                    3,
                    [BLOCK * config.heads, 1, 1],
                    [32, 1, 1],
                )?;
            } else {
                self.run(
                    &encoder,
                    &self.plan.attn,
                    &[
                        (&self.arena.qn, 0, 0),
                        (&self.keys[index], 0, 1),
                        (&self.values[index], 0, 2),
                        (&self.arena.positions, 0, 3),
                        (&self.arena.attn, 0, 4),
                    ],
                    &[
                        BLOCK as u32,
                        config.heads as u32,
                        config.kv_heads as u32,
                        config.head_dim as u32,
                        config.window as u32,
                        config.window as u32,
                    ],
                    5,
                    [BLOCK * config.heads, 1, 1],
                    [32, 1, 1],
                )?;
            }
            self.gemm(
                &encoder,
                &layer.o,
                &self.arena.attn,
                0,
                &self.arena.sub,
                0,
                BLOCK,
            )?;
            self.conv(
                &encoder,
                &self.arena.sub,
                &layer.attn_conv,
                &self.arena.delta,
                &self.arena.proj,
                BLOCK,
                1,
                start,
            )?;

            // MLP half: norm with the updated residual, conv prepare, gate/up, down.
            self.norm(
                &encoder,
                &self.arena.proj,
                &self.arena.res,
                &layer.mlp_norm,
                &self.arena.normed,
                &self.arena.res,
                BLOCK,
                true,
            )?;
            self.gemm(
                &encoder,
                &layer.mlp_conv.proj,
                &self.arena.normed,
                0,
                &self.arena.delta,
                0,
                BLOCK,
            )?;
            self.conv(
                &encoder,
                &self.arena.normed,
                &layer.mlp_conv,
                &self.arena.delta,
                &self.arena.conv,
                BLOCK,
                0,
                start,
            )?;
            self.gemm_fused(
                &encoder,
                &[
                    (&layer.gate, &self.arena.gate, 0),
                    (&layer.up, &self.arena.up, 0),
                ],
                &self.arena.conv,
                0,
            )?;
            self.run(
                &encoder,
                &self.plan.swiglu,
                &[
                    (&self.arena.gate, 0, 0),
                    (&self.arena.up, 0, 1),
                    (&self.arena.act, 0, 2),
                ],
                &[(BLOCK * config.intermediate) as u32],
                3,
                [(BLOCK * config.intermediate).div_ceil(256), 1, 1],
                [256, 1, 1],
            )?;
            self.gemm(
                &encoder,
                &layer.down,
                &self.arena.act,
                0,
                &self.arena.sub,
                0,
                BLOCK,
            )?;
            self.conv(
                &encoder,
                &self.arena.sub,
                &layer.mlp_conv,
                &self.arena.delta,
                &self.arena.proj,
                BLOCK,
                1,
                start,
            )?;
        }
        self.norm(
            &encoder,
            &self.arena.proj,
            &self.arena.res,
            &self.weights.final_norm,
            &self.arena.hidden,
            &self.arena.res,
            BLOCK,
            true,
        )?;
        Ok(())
    }

    fn prepare_block(&mut self, ids: &[u32], start: usize) -> Result<()> {
        let config = self.weights.config.clone();
        if ids.len() != config.block || config.block != BLOCK {
            return Err(Qwen4Error::Config(format!(
                "block holds {} ids, the draft expects {}",
                ids.len(),
                config.block
            )));
        }
        let hidden = config.hidden;

        // Block inputs are target embedding rows; the draft has no table.
        {
            let bytes = self.arena.emb.as_mut_slice();
            let mut row = Vec::new();
            for (at, id) in ids.iter().enumerate() {
                if at > 0 && ids[at - 1] == *id {
                    let from = (at - 1) * hidden * 4;
                    let to = at * hidden * 4;
                    bytes.copy_within(from..from + hidden * 4, to);
                    continue;
                }
                self.target.embed.row_into(*id as usize, &mut row)?;
                bytes[at * hidden * 4..(at + 1) * hidden * 4]
                    .copy_from_slice(bytemuck::cast_slice(&row));
            }
        }
        let positions: Vec<u32> = (0..BLOCK).map(|row| (start + row) as u32).collect();
        write_u32(&mut self.arena.positions, 0, &positions);

        Ok(())
    }

    /// Queues a block forward without waiting for it to finish.
    pub fn block_deferred(&mut self, ids: &[u32], start: usize) -> Result<()> {
        self.prepare_block(ids, start)?;
        let queued = self.queued_ctx.take();
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            if let Some((slot, rows)) = queued {
                self.encode_append_rows(&encoder, rows, slot)?;
            }
            self.encode_block(&encoder, start, usize::MAX)?;
        }
        command.commit();
        self.pending_commands.push(command);
        Ok(())
    }

    fn run_block(&mut self, ids: &[u32], start: usize, limit: usize) -> Result<Vec<f32>> {
        self.prepare_block(ids, start)?;
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        let command = self.command()?;
        let encode_started = Instant::now();
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.encode_block(&encoder, start, limit)?;
        }
        let encode_s = encode_started.elapsed().as_secs_f64();
        let wait_started = Instant::now();
        command.commit();
        command.wait_until_completed();
        let wait_s = wait_started.elapsed().as_secs_f64();
        command.check()?;
        self.block_encode_seconds += encode_s;
        self.block_wait_seconds += wait_s;
        self.block_gpu_seconds += command.gpu_seconds();
        Ok(read_f32(&self.arena.hidden, 0, BLOCK * hidden))
    }

    /// Encodes the block and selector stage into one command buffer.
    pub fn block_stage_deferred(
        &mut self,
        ids: &[u32],
        start: usize,
        hidden_row_base: usize,
    ) -> Result<()> {
        self.prepare_block(ids, start)?;
        let queued = self.queued_ctx.take();
        if std::env::var_os("OXIDE_DRAFT_SPLIT").is_some() {
            let command = self.command()?;
            {
                let encoder = command
                    .compute()
                    .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
                if let Some((slot, rows)) = queued {
                    self.encode_append_rows(&encoder, rows, slot)?;
                }
                self.encode_block(&encoder, start, usize::MAX)?;
            }
            command.commit();
            self.pending_commands.push(command);
            let stage = self.command()?;
            {
                let encoder = stage
                    .compute()
                    .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
                self.encode_stage(&encoder, hidden_row_base)?;
            }
            stage.commit();
            self.pending_stage = Some(stage);
            return Ok(());
        }
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            if let Some((slot, rows)) = queued {
                self.encode_append_rows(&encoder, rows, slot)?;
            }
            self.encode_block(&encoder, start, usize::MAX)?;
            self.encode_stage(&encoder, hidden_row_base)?;
        }
        command.commit();
        self.pending_stage = Some(command);
        Ok(())
    }

    /// Runs the block and selector stage in one command, skipping hidden readback.
    pub fn block_stage(
        &mut self,
        ids: &[u32],
        start: usize,
        hidden_row_base: usize,
    ) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        self.prepare_block(ids, start)?;
        let queued = self.queued_ctx.take();
        let command = self.command()?;
        let encode_started = Instant::now();
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            if let Some((slot, rows)) = queued {
                self.encode_append_rows(&encoder, rows, slot)?;
            }
            self.encode_block(&encoder, start, usize::MAX)?;
            self.encode_stage(&encoder, hidden_row_base)?;
        }
        let encode_s = encode_started.elapsed().as_secs_f64();
        let wait_started = Instant::now();
        command.commit();
        command.wait_until_completed();
        let wait_s = wait_started.elapsed().as_secs_f64();
        command.check()?;
        self.block_encode_seconds += encode_s;
        self.block_wait_seconds += wait_s;
        self.block_gpu_seconds += command.gpu_seconds();
        self.read_stage()
    }

    /// Scores the seven block rows and walks one greedy candidate path.
    ///
    /// # Errors
    /// Returns a typed error when a codebook row is out of range or a dispatch
    /// fails.
    pub fn select(&mut self, anchor: u32, hidden_row_base: usize) -> Result<Vec<u32>> {
        let rank = self.weights.config.selector_rank;
        let (candidates, projected) = self.stage(hidden_row_base)?;
        let predecessors = &self.weights.predecessor;
        let successors = &self.weights.successor;
        walk_lattice_candidates(
            &candidates,
            &projected,
            rank,
            anchor,
            |id| predecessors.row(id),
            |id| successors.row(id),
        )
    }

    /// Builds a best-first draft tree from the block stage.
    ///
    /// Errors are returned when a codebook row is out of range or a dispatch fails.
    pub fn select_tree(&mut self, anchor: u32, hidden_row_base: usize) -> Result<TreeProposal> {
        self.select_tree_chain(anchor, hidden_row_base, &[], 0)
    }

    /// Builds a best-first tree with a host lookup chain beside the draft's candidates.
    pub fn select_tree_chain(
        &mut self,
        anchor: u32,
        hidden_row_base: usize,
        chain_tokens: &[u32],
        match_len: u32,
    ) -> Result<TreeProposal> {
        let staged = self.stage(hidden_row_base)?;
        self.select_tree_chain_staged_limited(
            anchor,
            chain_tokens,
            match_len,
            staged,
            BLOCK,
            BLOCK - 1,
        )
    }

    fn select_tree_chain_staged(
        &mut self,
        anchor: u32,
        chain_tokens: &[u32],
        match_len: u32,
        staged: (Vec<Vec<(f32, u32)>>, Vec<f32>),
    ) -> Result<TreeProposal> {
        self.select_tree_chain_staged_limited(
            anchor,
            chain_tokens,
            match_len,
            staged,
            BLOCK,
            BLOCK - 1,
        )
    }

    fn select_tree_chain_staged_limited(
        &mut self,
        anchor: u32,
        chain_tokens: &[u32],
        match_len: u32,
        staged: (Vec<Vec<(f32, u32)>>, Vec<f32>),
        max_rows: usize,
        max_depth: usize,
    ) -> Result<TreeProposal> {
        const POSITIONS: usize = BLOCK - 1;
        const MAX_ROWS: usize = 16;
        const MAX_DEPTH: usize = MAX_ROWS - 1;
        let slope: f32 = 0.7;
        let children: usize = self.tree_children;
        let intercepts: [f32; POSITIONS] = [0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45];
        let rows_limit = max_rows.clamp(1, MAX_ROWS);
        let depth_limit = max_depth.min(MAX_DEPTH);
        let rank = self.weights.config.selector_rank;
        let (cand, projected) = staged;
        let top = self.weights.config.selector_top_k;
        let mut tokens = vec![0u32; rows_limit];
        let mut parents = vec![0u16; rows_limit];
        let mut depths = vec![0u16; rows_limit];
        let mut ancestors = vec![0u32; rows_limit];
        let mut estimates = vec![0f32; rows_limit];
        let mut made = 1usize;
        tokens[0] = anchor;
        parents[0] = u16::MAX;
        ancestors[0] = 1;
        estimates[0] = 1.0;
        let predecessors = &self.weights.predecessor;
        let successors = &self.weights.successor;
        // Candidate token ids and unary scores at each proposal position.
        let ids: Vec<Vec<u32>> = cand
            .iter()
            .map(|row| row.iter().take(top).map(|item| item.1).collect())
            .collect();
        let unary: Vec<Vec<f32>> = cand
            .iter()
            .map(|row| row.iter().take(top).map(|item| item.0).collect())
            .collect();
        let chain: Vec<u32> = chain_tokens.iter().copied().take(depth_limit).collect();
        let chained = !chain.is_empty();
        let tree_agreement = |token: u32, depth: usize| -> usize {
            if depth >= ids.len() {
                return 3;
            }
            let row = &ids[depth];
            if row.first() == Some(&token) {
                0
            } else if row.iter().any(|&id| id == token) {
                1
            } else {
                2
            }
        };
        let chain_rate = |depth: usize| -> f32 {
            if !chained || depth >= chain.len() {
                0.0
            } else {
                lookup_rate(match_len, depth, tree_agreement(chain[depth], depth))
            }
        };
        struct Entry {
            score: f32,
            parent: usize,
            position: usize,
            index: usize,
            from_chain: bool,
        }
        let mut entries: Vec<Entry> = Vec::new();
        let mut on_chain_rows = vec![false; rows_limit];
        on_chain_rows[0] = true;
        let mut expand = |parent: usize,
                          position: usize,
                          pred_token: u32,
                          parent_score: f32,
                          chain_token: Option<u32>,
                          reserve: f32,
                          entries: &mut Vec<Entry>,
                          pred_cache: &mut HashMap<u32, Vec<f32>>,
                          succ_cache: &mut HashMap<u32, Vec<f32>>|
         -> Result<()> {
            if position >= POSITIONS || position >= depth_limit {
                return Ok(());
            }
            let row_cand = &ids[position];
            let row_unary = &unary[position];
            let mut scores = vec![f32::NEG_INFINITY; row_cand.len()];
            let pred_row = cached_codebook_row(pred_cache, predecessors, pred_token)?;
            let mut context = vec![0f32; rank];
            let proj = &projected[position * rank..(position + 1) * rank];
            for dim in 0..rank {
                context[dim] = pred_row[dim] * proj[dim];
            }
            for (j, &token) in row_cand.iter().enumerate() {
                let succ_row = cached_codebook_row(succ_cache, successors, token)?;
                let mut dot = 0f32;
                for dim in 0..rank {
                    dot += context[dim] * succ_row[dim];
                }
                scores[j] = row_unary[j] + dot;
            }
            let mut best = f32::NEG_INFINITY;
            for &score in &scores {
                best = best.max(score);
            }
            let mut weight = vec![0f32; scores.len()];
            let mut mass = 0f32;
            for (j, &score) in scores.iter().enumerate() {
                let w = (score - best).exp();
                weight[j] = w;
                mass += w;
            }
            if mass > 0.0 {
                for w in &mut weight {
                    *w /= mass;
                }
            }
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let mut bound = parent_score;
            let mut left = 1.0f32 - reserve;
            let mut reserved = reserve;
            for &child in order.iter().take(children) {
                let q = weight[child].clamp(1.0e-6, 1.0 - 1.0e-6);
                let logit = (q / (1.0 - q)).ln();
                let z = slope * logit + intercepts[position];
                let est = 1.0 / (1.0 + (-z).exp());
                let joins_chain = chain_token == Some(row_cand[child]);
                let cap = if joins_chain { left + reserved } else { left };
                let own = est.min(cap);
                if joins_chain {
                    left = cap - own.max(reserved);
                    reserved = 0.0;
                } else {
                    left -= own;
                }
                bound = bound.min(parent_score * own);
                if own <= 0.0 {
                    continue;
                }
                entries.push(Entry {
                    score: bound,
                    parent,
                    position,
                    index: child,
                    from_chain: false,
                });
            }
            Ok(())
        };
        let reserve0 = if chained { chain_rate(0) } else { 0.0 };
        expand(
            0,
            0,
            anchor,
            estimates[0],
            if chained { Some(chain[0]) } else { None },
            reserve0,
            &mut entries,
            &mut self.pred_cache,
            &mut self.succ_cache,
        )?;
        if chained {
            entries.push(Entry {
                score: reserve0,
                parent: 0,
                position: 0,
                index: 0,
                from_chain: true,
            });
        }
        while made < rows_limit && !entries.is_empty() {
            let mut pick = 0usize;
            for i in 1..entries.len() {
                if entries[i].score > entries[pick].score {
                    pick = i;
                }
            }
            let entry = entries.remove(pick);
            let position = entry.position;
            if position >= depth_limit {
                continue;
            }
            let token = if entry.from_chain {
                chain[position]
            } else {
                ids[position][entry.index]
            };
            // A path the tree already holds gains no row.
            let mut existing = None;
            for row in 1..made {
                if usize::from(parents[row]) == entry.parent && tokens[row] == token {
                    existing = Some(row);
                    break;
                }
            }
            let row = if let Some(row) = existing {
                row
            } else {
                let row = made;
                made += 1;
                tokens[row] = token;
                parents[row] = entry.parent as u16;
                depths[row] = (position + 1) as u16;
                ancestors[row] = ancestors[entry.parent] | (1u32 << row);
                estimates[row] = entry.score;
                on_chain_rows[row] = on_chain_rows[entry.parent]
                    && position < chain.len()
                    && token == chain[position];
                row
            };
            if !entry.from_chain {
                if position + 1 < POSITIONS && position + 1 < depth_limit {
                    let next_chain = if on_chain_rows[row] && position + 1 < chain.len() {
                        Some(chain[position + 1])
                    } else {
                        None
                    };
                    let reserve = if next_chain.is_some() {
                        chain_rate(position + 1)
                    } else {
                        0.0
                    };
                    expand(
                        row,
                        position + 1,
                        token,
                        estimates[row],
                        next_chain,
                        reserve,
                        &mut entries,
                        &mut self.pred_cache,
                        &mut self.succ_cache,
                    )?;
                }
            } else if position + 1 < chain.len() && position + 1 < depth_limit {
                let next_score = estimates[row] * chain_rate(position + 1);
                entries.push(Entry {
                    score: next_score,
                    parent: row,
                    position: position + 1,
                    index: 0,
                    from_chain: true,
                });
            }
        }
        tokens.truncate(made);
        parents.truncate(made);
        depths.truncate(made);
        ancestors.truncate(made);
        estimates.truncate(made);
        Ok(TreeProposal {
            tokens,
            parents,
            depths,
            ancestors,
            estimates,
        })
    }

    /// Selects the draft vocabulary rows for the next selector stage.
    pub fn set_stage_vocab(&mut self, leading: usize, columns: usize) {
        self.stage_leading = leading;
        self.stage_columns = columns;
    }

    /// Turns the last block's hidden rows into per-position top candidates.
    fn encode_stage(&self, encoder: &ComputeEncoder<'_>, hidden_row_base: usize) -> Result<()> {
        let config = self.weights.config.clone();
        let rank = config.selector_rank;
        let top = config.selector_top_k;
        let rows = BLOCK - 1;
        let x_off = hidden_row_base * config.hidden * 4;
        let leading = self.stage_leading;
        let columns = self.stage_columns;
        let trailing = DRAFT_TRAILING;
        let leading_tiles = leading / 64;
        let trailing_tile = trailing / 64;
        let _ = (rank, top);
        {
            let weight = &self.target.lm_head;
            let plane = weight
                .tiled
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("head lacks tiled weights".into()))?;
            let meta = weight
                .tiled_meta
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("head lacks tiled meta".into()))?;
            let prep = [
                config.hidden as u32,
                config.hidden as u32,
                x_off as u32,
                rows as u32,
            ];
            let bytes: Vec<u8> = prep.iter().flat_map(|v| v.to_le_bytes()).collect();
            encoder.set_pipeline(&self.plan.prepare16);
            encoder
                .set_buffer(&self.arena.hidden, 0, 0)
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_table, 0, 1))
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 2))
                .map_err(|error| Qwen4Error::Config(format!("head prep bind: {error}")))?;
            encoder
                .set_bytes(&bytes, 3)
                .map_err(|error| Qwen4Error::Config(format!("head prep params: {error}")))?;
            encoder.dispatch([config.hidden.div_ceil(32), 1, 1], [128, 1, 1]);
            let x2 = columns >= 128;
            encoder.set_pipeline(if x2 { &self.plan.gemm_q4_x2 } else { &self.plan.gemm_q4_tiled });
            encoder
                .set_buffer(&self.arena.tiled_table, 0, 0)
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_sums, 0, 1))
                .and_then(|()| encoder.set_buffer(plane, 0, 2))
                .and_then(|()| encoder.set_buffer(meta, 0, 3))
                .and_then(|()| encoder.set_buffer(&self.arena.head_y, 0, 4))
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_partials, 0, 5))
                .and_then(|()| encoder.set_buffer(&self.arena.tiled_counters, 0, 6))
                .map_err(|error| Qwen4Error::Config(format!("head bind: {error}")))?;
            let tiles64 = (weight.tiled_rows / 64) as u32;
            let params = if x2 {
                vec![
                    config.hidden as u32,
                    rows as u32,
                    columns as u32,
                    1u32,
                    tiles64,
                    leading_tiles as u32,
                    trailing_tile as u32,
                ]
            } else {
                vec![
                    config.hidden as u32,
                    rows as u32,
                    columns as u32,
                    1u32,
                    leading_tiles as u32,
                    trailing_tile as u32,
                ]
            };
            let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
            encoder
                .set_bytes(&bytes, 7)
                .map_err(|error| Qwen4Error::Config(format!("head params: {error}")))?;
            encoder.dispatch([if x2 { columns.div_ceil(128) } else { columns / 64 }, 1, 1], [128, 1, 1]);
        }
        self.gemm_maybe_prepared(
            &encoder,
            &self.weights.hidden_projection,
            &self.arena.hidden,
            x_off,
            &self.arena.proj_y,
            0,
            rows,
            false,
            None,
        )?;
        self.run(
            &encoder,
            &self.plan.top16,
            &[
                (&self.arena.head_y, 0, 0),
                (&self.arena.select_ids, 0, 1),
                (&self.arena.select_vals, 0, 2),
            ],
            &[
                rows as u32,
                columns as u32,
                TOP_SHARDS as u32,
                top as u32,
                leading as u32,
                trailing as u32,
            ],
            3,
            [rows * TOP_SHARDS, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn read_stage(&self) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        let rank = self.weights.config.selector_rank;
        let top = self.weights.config.selector_top_k;
        let rows = BLOCK - 1;
        let count = rows * TOP_SHARDS * top;
        let ids_bytes = self.arena.select_ids.as_slice();
        let ids: Vec<u32> = ids_bytes[..count * 4]
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let vals = read_f32(&self.arena.select_vals, 0, count);
        let mut candidates = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut items: Vec<(f32, u32)> = Vec::with_capacity(TOP_SHARDS * top);
            for at in 0..TOP_SHARDS * top {
                let index = (row * TOP_SHARDS * top) + at;
                items.push((vals[index], ids[index]));
            }
            items.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            items.truncate(top);
            candidates.push(items);
        }
        let projected = read_f32(&self.arena.proj_y, 0, rows * rank);
        Ok((candidates, projected))
    }

    /// Queues the selector stage without waiting.
    fn stage_deferred(&mut self, hidden_row_base: usize) -> Result<()> {
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.encode_stage(&encoder, hidden_row_base)?;
        }
        command.commit();
        self.pending_stage = Some(command);
        Ok(())
    }

    /// Waits for the queued selector stage and reads its candidates.
    fn finish_stage(&mut self) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        let timing = std::env::var_os("OXIDE_DRAFT_TIMING").is_some();
        let started = std::time::Instant::now();
        let command = self
            .pending_stage
            .take()
            .ok_or_else(|| Qwen4Error::Config("no pending draft stage".into()))?;
        command.wait_until_completed();
        command.check()?;
        let mut ctx_gpu = 0.0f64;
        let mut ctx_n = 0usize;
        for pending in self.pending_commands.drain(..) {
            pending.wait_until_completed();
            pending.check()?;
            ctx_n += 1;
            ctx_gpu += pending.gpu_seconds();
        }
        if timing {
            eprintln!(
                "draft timing stage_gpu={:.3}ms ctx_gpu={:.3}ms ctx_n={} wait_total={:.3}ms",
                command.gpu_seconds() * 1e3,
                ctx_gpu * 1e3,
                ctx_n,
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        self.read_stage()
    }

    fn stage(&mut self, hidden_row_base: usize) -> Result<(Vec<Vec<(f32, u32)>>, Vec<f32>)> {
        self.stage_deferred(hidden_row_base)?;
        self.finish_stage()
    }

    /// Rebuilds a device matrix on the host so the reference runs the same weights.
    fn host_quantized(gpu: &GpuAffine) -> oxide_quant::affine::Quantized {
        let words = (gpu.rows * gpu.cols).div_ceil(4);
        let packed: Vec<u32> = gpu.packed.as_slice()[gpu.packed_offset..]
            .chunks_exact(4)
            .take(words)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let side = (gpu.rows * gpu.cols).div_ceil(gpu.group);
        let side_dtype = if gpu.side_bf16 { "BF16" } else { "F16" };
        let scales = decode_half(&gpu.scales.as_slice()[gpu.scales_offset..], side_dtype)
            .into_iter()
            .take(side)
            .collect();
        let biases = decode_half(&gpu.biases.as_slice()[gpu.biases_offset..], side_dtype)
            .into_iter()
            .take(side)
            .collect();
        oxide_quant::affine::Quantized {
            bits: gpu.bits,
            group_size: gpu.group,
            count: gpu.rows * gpu.cols,
            packed,
            scales,
            biases,
        }
    }

    /// A pure-f32 reference of [`Dflash2Draft::block`] on the same weights.
    #[doc(hidden)]
    pub fn host_block(&mut self, ids: &[u32], start: usize) -> Result<Vec<f32>> {
        self.host_block_limit(ids, start, usize::MAX)
    }

    /// The host reference, stopped after `limit` layers.
    #[doc(hidden)]
    pub fn host_block_limit(
        &mut self,
        ids: &[u32],
        start: usize,
        limit: usize,
    ) -> Result<Vec<f32>> {
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        // Block inputs come from the target's embedding table.
        let mut emb = vec![0.0f32; BLOCK * hidden];
        let mut row_values = Vec::new();
        for (at, id) in ids.iter().enumerate() {
            row_values.clear();
            self.target.embed.row_into(*id as usize, &mut row_values)?;
            emb[at * hidden..(at + 1) * hidden].copy_from_slice(&row_values);
        }
        let positions: Vec<f32> = (0..BLOCK).map(|row| (start + row) as f32).collect();
        self.host_forward(emb, &positions, limit, &mut Vec::new())
    }

    /// The same reference from a synthetic embedding, with every stage kept.
    #[doc(hidden)]
    pub fn host_trace(&mut self) -> Result<Vec<(String, f64, f32, u64)>> {
        let config = self.weights.config.clone();
        let emb: Vec<f32> = (0..BLOCK * config.hidden)
            .map(|at| ((at % 97) as f32 - 48.0) * 0.01 + 0.1)
            .collect();
        let positions: Vec<f32> = (0..BLOCK).map(|row| row as f32).collect();
        let mut stages = Vec::new();
        self.host_forward(emb, &positions, 1, &mut stages)?;
        Ok(stages
            .into_iter()
            .map(|(name, values)| {
                let (sum, max, hash) = checksum(&values);
                (name, sum, max, hash)
            })
            .collect())
    }

    #[allow(clippy::too_many_lines)]
    fn host_forward(
        &mut self,
        emb: Vec<f32>,
        positions: &[f32],
        limit: usize,
        stages: &mut Vec<(String, Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        let rows = BLOCK;
        let eps = config.eps;
        let block = config.block;
        let taps = config.conv_taps;
        let groups = hidden / config.conv_group;
        let group_size = config.conv_group;
        let head_dim = config.head_dim;
        let heads = config.heads;
        let kv_heads = config.kv_heads;
        let rotary = head_dim;
        let theta = config.rope_theta;

        // One batched matvec over the dequantized matrix, row by row.
        let mv = |gpu: &GpuAffine, x: &[f32], batch: usize| -> Result<Vec<f32>> {
            let quantized = Self::host_quantized(gpu);
            let affine = Affine::new(gpu.bits, gpu.group)
                .map_err(|error| Qwen4Error::Config(format!("affine: {error}")))?;
            let mut out = vec![0.0f32; batch * gpu.rows];
            for row in 0..batch {
                let input = &x[row * gpu.cols..(row + 1) * gpu.cols];
                affine
                    .matvec(
                        &quantized,
                        gpu.rows,
                        gpu.cols,
                        input,
                        &mut out[row * gpu.rows..(row + 1) * gpu.rows],
                    )
                    .map_err(|error| Qwen4Error::Config(format!("matvec: {error}")))?;
            }
            Ok(out)
        };
        // Fused residual RMS norm, matching the kernel's two writes.
        let norm =
            |x: &[f32], res: Option<&[f32]>, w: &[f32], batch: usize| -> (Vec<f32>, Vec<f32>) {
                let mut out = vec![0.0f32; batch * hidden];
                let mut kept = vec![0.0f32; batch * hidden];
                for row in 0..batch {
                    let mut v = vec![0.0f32; hidden];
                    for at in 0..hidden {
                        let base = x[row * hidden + at];
                        v[at] = match res {
                            Some(add) => base + add[row * hidden + at],
                            None => base,
                        };
                    }
                    let mean = v.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
                    let scale = 1.0 / (mean + eps).sqrt();
                    for at in 0..hidden {
                        out[row * hidden + at] = w[at] * v[at] * scale;
                        kept[row * hidden + at] = v[at];
                    }
                }
                (out, kept)
            };
        // Grouped 2-tap block-local convolution for one side.
        let conv =
            |input: &[f32], base: &[f32], delta: &[f32], side: usize, batch: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; batch * hidden];
                for row in 0..batch {
                    let local = row % block;
                    for ch in 0..hidden {
                        let group = ch / group_size;
                        let mut acc = 0.0f32;
                        for tap in 0..taps {
                            if local < tap {
                                continue;
                            }
                            let coefficient = base[(side * taps + tap) * hidden + ch]
                                + delta[row * 2 * taps * groups
                                    + side * taps * groups
                                    + tap * groups
                                    + group];
                            acc += coefficient * input[(row - tap) * hidden + ch];
                        }
                        out[row * hidden + ch] = acc;
                    }
                }
                out
            };
        // Per-head RMS norm followed by the neox rotation.
        let norm_rope =
            |x: &[f32], w: &[f32], positions: &[f32], count: usize, batch: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; batch * count * head_dim];
                let pairs = rotary / 2;
                for (row, &pos) in positions.iter().take(batch).enumerate() {
                    for head in 0..count {
                        let at = (row * count + head) * head_dim;
                        let src = &x[at..at + head_dim];
                        let mean =
                            src.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
                        let scale = 1.0 / (mean + eps).sqrt();
                        let dst = &mut out[at..at + head_dim];
                        for i in 0..head_dim {
                            dst[i] = w[i] * src[i] * scale;
                        }
                        for i in 0..pairs {
                            let angle = pos * theta.powf(-2.0 * i as f32 / rotary as f32);
                            let (sin, cos) = angle.sin_cos();
                            let a = dst[i];
                            let b = dst[i + pairs];
                            dst[i] = a * cos - b * sin;
                            dst[i + pairs] = b * cos + a * sin;
                        }
                    }
                }
                out
            };

        // Context rows are already projected and normed by `append_context`.
        let ctx_rows = self.ctx_rows;
        let ctx = read_f32(&self.arena.ctx_y[self.ctx_slot], 0, ctx_rows * hidden);
        let ctx_at: Vec<f32> = read_f32(&self.arena.ctx_positions[self.ctx_slot], 0, ctx_rows)
            .iter()
            .map(|value| value.to_bits() as f32)
            .collect();

        stages.push(("copy".into(), emb.clone()));
        let mut res = emb.clone();
        let mut proj = emb;
        for (index, layer) in self.weights.layers.iter().enumerate().take(limit) {
            // Attention half, mirrored step for step; the first layer has no residual yet.
            let attn_norm = read_f32(&layer.attn_norm, 0, hidden);
            let (normed, kept) = norm(&proj, (index != 0).then_some(&res[..]), &attn_norm, rows);
            res = kept;
            stages.push(("norm_attn".into(), normed.clone()));
            let delta = mv(&layer.attn_conv.proj, &normed, rows)?;
            stages.push(("gemm_conv".into(), delta.clone()));
            let base = read_f32(&layer.attn_conv.base, 0, 2 * taps * hidden);
            let conv0 = conv(&normed, &base, &delta, 0, rows);
            stages.push(("conv0".into(), conv0.clone()));
            let q = mv(&layer.q, &conv0, rows)?;
            stages.push(("q".into(), q.clone()));
            let k = mv(&layer.k, &conv0, rows)?;
            stages.push(("k".into(), k.clone()));
            let v = mv(&layer.v, &conv0, rows)?;
            stages.push(("v".into(), v.clone()));
            let qn = norm_rope(
                &q,
                &read_f32(&layer.q_norm, 0, head_dim),
                positions,
                heads,
                rows,
            );
            let kn = norm_rope(
                &k,
                &read_f32(&layer.k_norm, 0, head_dim),
                positions,
                kv_heads,
                rows,
            );
            stages.push(("qn".into(), qn.clone()));
            stages.push(("kn".into(), kn.clone()));
            // Context keys and values, the same projection the rings hold.
            let ctx_k = mv(&layer.k, &ctx, ctx_rows)?;
            let ctx_v = mv(&layer.v, &ctx, ctx_rows)?;
            let ctx_kn = norm_rope(
                &ctx_k,
                &read_f32(&layer.k_norm, 0, head_dim),
                &ctx_at,
                kv_heads,
                ctx_rows,
            );
            let mut attn = vec![0.0f32; rows * hidden];
            let scale = 1.0 / (head_dim as f32).sqrt();
            for (row, &pos) in positions.iter().take(rows).enumerate() {
                // Causal keys: the context rows plus the block rows up to this one.
                let key_slots: Vec<usize> = (0..ctx_rows)
                    .filter(|at| ctx_at[*at] <= pos && pos - ctx_at[*at] < config.window as f32)
                    .chain(0..=row)
                    .collect();
                for head in 0..heads {
                    let kv_head = head / (heads / kv_heads);
                    let qat = (row * heads + head) * head_dim;
                    let query = &qn[qat..qat + head_dim];
                    let mut scores = Vec::with_capacity(key_slots.len());
                    for slot in &key_slots {
                        let (keys, kat) = if *slot < ctx_rows {
                            (&ctx_kn, (slot * kv_heads + kv_head) * head_dim)
                        } else {
                            (&kn, (slot * kv_heads + kv_head) * head_dim)
                        };
                        let key = &keys[kat..kat + head_dim];
                        let dot: f32 = query.iter().zip(key).map(|(a, b)| a * b).sum();
                        scores.push(dot * scale);
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut weights: Vec<f32> =
                        scores.iter().map(|score| (score - max).exp()).collect();
                    let total: f32 = weights.iter().sum();
                    for weight in &mut weights {
                        *weight /= total;
                    }
                    let out_at = (row * heads + head) * head_dim;
                    for (slot, weight) in key_slots.iter().zip(&weights) {
                        let (values, vat) = if *slot < ctx_rows {
                            (&ctx_v, (slot * kv_heads + kv_head) * head_dim)
                        } else {
                            (&v, (slot * kv_heads + kv_head) * head_dim)
                        };
                        for i in 0..head_dim {
                            attn[out_at + i] += weight * values[vat + i];
                        }
                    }
                }
            }
            stages.push(("attn".into(), attn.clone()));
            let sub = mv(&layer.o, &attn, rows)?;
            stages.push(("o".into(), sub.clone()));
            let attn_out = conv(&sub, &base, &delta, 1, rows);
            stages.push(("conv1".into(), attn_out.clone()));
            // MLP half with the updated residual.
            let mlp_norm = read_f32(&layer.mlp_norm, 0, hidden);
            let (normed, kept) = norm(&attn_out, Some(&res), &mlp_norm, rows);
            res = kept;
            stages.push(("norm_mlp".into(), normed.clone()));
            let delta = mv(&layer.mlp_conv.proj, &normed, rows)?;
            stages.push(("mlp_gemm_conv".into(), delta.clone()));
            let base = read_f32(&layer.mlp_conv.base, 0, 2 * taps * hidden);
            let conv0 = conv(&normed, &base, &delta, 0, rows);
            stages.push(("mlp_conv0".into(), conv0.clone()));
            let gate = mv(&layer.gate, &conv0, rows)?;
            stages.push(("gate".into(), gate.clone()));
            let up = mv(&layer.up, &conv0, rows)?;
            stages.push(("up".into(), up.clone()));
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            stages.push(("swiglu".into(), act.clone()));
            let sub = mv(&layer.down, &act, rows)?;
            stages.push(("down".into(), sub.clone()));
            proj = conv(&sub, &base, &delta, 1, rows);
            stages.push(("mlp_conv1".into(), proj.clone()));
        }
        let final_norm = read_f32(&self.weights.final_norm, 0, hidden);
        let out = norm(&proj, Some(&res), &final_norm, rows).0;
        stages.push(("final_norm".into(), out.clone()));
        Ok(out)
    }
}

/// Suffix automaton over a request's tokens for lookup proposals, ported from
/// Splash's LookupIndex.
struct LookupIndex {
    tokens: Vec<u32>,
    states: Vec<LookupState>,
    edges: Vec<LookupEdge>,
    slots: Vec<u32>,
    last: u32,
    capped: u32,
    match_len: u32,
    match_end: u32,
}

const LOOKUP_NONE: u32 = u32::MAX;
const LOOKUP_MIN_MATCH: u32 = 3;
const LOOKUP_LONGEST: u32 = 64;

#[derive(Clone, Copy, Default)]
struct LookupState {
    length: u32,
    link: u32,
    edges: u32,
    recent: u32,
}

#[derive(Clone, Copy, Default)]
struct LookupEdge {
    from: u32,
    token: u32,
    to: u32,
    next: u32,
}

impl LookupIndex {
    fn new() -> Self {
        let mut states = Vec::with_capacity(1024);
        states.push(LookupState {
            length: 0,
            link: LOOKUP_NONE,
            edges: LOOKUP_NONE,
            recent: 0,
        });
        Self {
            tokens: Vec::new(),
            states,
            edges: Vec::new(),
            slots: vec![0u32; 1024],
            last: 0,
            capped: 0,
            match_len: 0,
            match_end: 0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn clear_tokens(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(LookupState {
            length: 0,
            link: LOOKUP_NONE,
            edges: LOOKUP_NONE,
            recent: 0,
        });
        self.edges.clear();
        self.slots.clear();
        self.slots.resize(1024, 0);
        self.last = 0;
        self.capped = 0;
        self.match_len = 0;
        self.match_end = 0;
    }

    fn append(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.extend(token);
        }
    }

    fn proposals(&self, count: usize) -> Vec<u32> {
        if self.match_len == 0 {
            return Vec::new();
        }
        let begin = self.match_end as usize + 1;
        let end = (begin + count).min(self.tokens.len());
        if begin >= end {
            Vec::new()
        } else {
            self.tokens[begin..end].to_vec()
        }
    }

    fn hash(from: u32, token: u32) -> u64 {
        let mut key = (u64::from(from) << 32) | u64::from(token);
        key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        key ^ (key >> 31)
    }

    fn find(&self, state: u32, token: u32) -> u32 {
        let mask = self.slots.len() as u64 - 1;
        let mut slot = Self::hash(state, token) & mask;
        loop {
            let entry = self.slots[slot as usize];
            if entry == 0 {
                return LOOKUP_NONE;
            }
            let edge = self.edges[(entry - 1) as usize];
            if edge.from == state && edge.token == token {
                return entry - 1;
            }
            slot = (slot + 1) & mask;
        }
    }

    fn place(&mut self, edge_index: u32) {
        let mask = self.slots.len() as u64 - 1;
        let edge = self.edges[edge_index as usize];
        let mut slot = Self::hash(edge.from, edge.token) & mask;
        while self.slots[slot as usize] != 0 {
            slot = (slot + 1) & mask;
        }
        self.slots[slot as usize] = edge_index + 1;
    }

    fn connect(&mut self, from: u32, token: u32, to: u32) {
        let index = self.edges.len() as u32;
        let next = self.states[from as usize].edges;
        self.edges.push(LookupEdge {
            from,
            token,
            to,
            next,
        });
        self.states[from as usize].edges = index;
        if 2 * self.edges.len() > self.slots.len() {
            let old = std::mem::take(&mut self.slots);
            self.slots = vec![0u32; old.len() * 2];
            for edge in 0..self.edges.len() as u32 {
                self.place(edge);
            }
        } else {
            self.place(index);
        }
    }

    fn extend(&mut self, token: u32) {
        let position = self.tokens.len() as u32;
        self.tokens.push(token);
        let current = self.states.len() as u32;
        let last_len = self.states[self.last as usize].length;
        self.states.push(LookupState {
            length: last_len + 1,
            link: 0,
            edges: LOOKUP_NONE,
            recent: position,
        });
        let mut state = self.last;
        while state != LOOKUP_NONE && self.find(state, token) == LOOKUP_NONE {
            self.connect(state, token, current);
            state = self.states[state as usize].link;
        }
        if state != LOOKUP_NONE {
            let next = self.edges[self.find(state, token) as usize].to;
            if self.states[state as usize].length + 1 == self.states[next as usize].length {
                self.states[current as usize].link = next;
            } else {
                let clone = self.states.len() as u32;
                let link = self.states[next as usize].link;
                let recent = self.states[next as usize].recent;
                self.states.push(LookupState {
                    length: self.states[state as usize].length + 1,
                    link,
                    edges: LOOKUP_NONE,
                    recent,
                });
                let mut edge = self.states[next as usize].edges;
                while edge != LOOKUP_NONE {
                    let e = self.edges[edge as usize];
                    self.connect(clone, e.token, e.to);
                    edge = e.next;
                }
                while state != LOOKUP_NONE {
                    let edge_index = self.find(state, token);
                    let edge = self.edges[edge_index as usize];
                    if edge.to != next {
                        break;
                    }
                    self.edges[edge_index as usize].to = clone;
                    state = self.states[state as usize].link;
                }
                self.states[next as usize].link = clone;
                self.states[current as usize].link = clone;
            }
        }
        self.last = current;
        if position < LOOKUP_LONGEST {
            self.capped = current;
        } else {
            let mut held = self.capped;
            while self.states[self.states[held as usize].link as usize].length >= LOOKUP_LONGEST {
                held = self.states[held as usize].link;
            }
            if self.states[self.states[held as usize].link as usize].length == LOOKUP_LONGEST - 1 {
                held = self.states[held as usize].link;
            }
            self.capped = self.edges[self.find(held, token) as usize].to;
        }
        let repeated = self.states[current as usize].link;
        let length = self.states[repeated as usize].length;
        if length < LOOKUP_MIN_MATCH {
            self.match_len = 0;
            self.match_end = 0;
        } else {
            self.match_len = length.min(LOOKUP_LONGEST);
            let class = if length > LOOKUP_LONGEST {
                self.capped
            } else {
                repeated
            };
            self.match_end = self.states[class as usize].recent;
        }
        let mut state = self.capped;
        while self.states[state as usize].length >= LOOKUP_MIN_MATCH {
            self.states[state as usize].recent = position;
            state = self.states[state as usize].link;
        }
    }
}

// Static lookup acceptance priors from Splash, indexed [length bucket][depth bucket][agreement].
const LOOKUP_PRIOR: [[[f32; 4]; 6]; 6] = [
    [
        [0.966, 0.214, 0.125, 0.648],
        [0.973, 0.307, 0.232, 0.709],
        [0.980, 0.516, 0.559, 0.787],
        [0.979, 0.652, 0.732, 0.830],
        [0.973, 0.569, 0.551, 0.856],
        [0.979, 0.634, 0.617, 0.911],
    ],
    [
        [0.975, 0.249, 0.153, 0.749],
        [0.980, 0.349, 0.276, 0.798],
        [0.985, 0.564, 0.614, 0.857],
        [0.984, 0.694, 0.775, 0.888],
        [0.980, 0.616, 0.607, 0.906],
        [0.984, 0.678, 0.670, 0.943],
    ],
    [
        [0.981, 0.307, 0.163, 0.812],
        [0.985, 0.419, 0.292, 0.851],
        [0.989, 0.634, 0.633, 0.897],
        [0.988, 0.753, 0.789, 0.920],
        [0.985, 0.682, 0.626, 0.933],
        [0.989, 0.738, 0.688, 0.960],
    ],
    [
        [0.987, 0.327, 0.220, 0.867],
        [0.990, 0.441, 0.374, 0.896],
        [0.992, 0.655, 0.714, 0.929],
        [0.992, 0.770, 0.844, 0.946],
        [0.990, 0.702, 0.708, 0.955],
        [0.992, 0.756, 0.761, 0.973],
    ],
    [
        [0.995, 0.648, 0.439, 0.935],
        [0.996, 0.750, 0.624, 0.950],
        [0.997, 0.878, 0.874, 0.967],
        [0.997, 0.927, 0.937, 0.975],
        [0.996, 0.899, 0.871, 0.979],
        [0.997, 0.921, 0.898, 0.988],
    ],
    [
        [0.999, 0.955, 0.859, 0.993],
        [1.000, 0.972, 0.928, 0.995],
        [1.000, 0.988, 0.982, 0.997],
        [1.000, 0.993, 0.992, 0.997],
        [1.000, 0.990, 0.981, 0.998],
        [1.000, 0.993, 0.986, 0.999],
    ],
];

fn lookup_rate(length: u32, depth: usize, agreement: usize) -> f32 {
    let length = length.max(LOOKUP_MIN_MATCH);
    let lb = ((32 - length.leading_zeros()) as usize)
        .saturating_sub(2)
        .min(5);
    let db = ((32 - (depth as u32).leading_zeros()) as usize).min(5);
    LOOKUP_PRIOR[lb][db][agreement.min(3)]
}

/// A `DFlash2` proposer over a loaded target.
pub struct Dflash2Proposer {
    draft: Dflash2Draft,
    adapted: bool,
    /// History rows already written into the draft context.
    appended: usize,
    lookup: LookupIndex,
    lookup_seen: usize,
    pending_anchor: u32,
    pending_chain: Vec<u32>,
    pending_match_len: u32,
    pending_depth: usize,
    pending_fast: Option<Vec<u32>>,
}

fn draft_vocab(history: &[u32]) -> (usize, usize) {
    let last = &history[history.len().saturating_sub(64)..];
    let narrow = last
        .iter()
        .all(|&token| token < DRAFT_NARROW_LEADING as u32 || token >= DRAFT_TRAILING as u32);
    if narrow {
        return (DRAFT_NARROW_LEADING, DRAFT_NARROW_COLUMNS);
    }
    let wide = last
        .iter()
        .all(|&token| token < DRAFT_LEADING as u32 || token >= DRAFT_TRAILING as u32);
    if wide {
        return (DRAFT_LEADING, DRAFT_COLUMNS);
    }
    (DRAFT_VOCAB, DRAFT_VOCAB)
}

impl Dflash2Proposer {
    /// Loads the draft checkpoint and keeps the target weights for the head.
    ///
    /// # Errors
    /// As [`Dflash2Draft::load`].
    pub fn load(dir: &Path, target: Arc<Qwen4Weights>) -> Result<Self> {
        let adapted = target.has_lora();
        let mut draft = Dflash2Draft::load(dir, target)?;
        draft.tree_children = std::env::var("OXIDE_TREE_CHILDREN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if adapted { 7 } else { 4 });
        Ok(Self {
            draft,
            adapted,
            appended: 0,
            lookup: LookupIndex::new(),
            lookup_seen: 0,
            pending_anchor: 0,
            pending_chain: Vec::new(),
            pending_match_len: 0,
            pending_depth: BLOCK - 1,
            pending_fast: None,
        })
    }

    fn sync_lookup(&mut self, history: &[u32]) {
        if history.len() < self.lookup_seen {
            self.lookup.clear_tokens();
            self.lookup_seen = 0;
        }
        if self.lookup_seen < history.len() {
            self.lookup.append(&history[self.lookup_seen..]);
            self.lookup_seen = history.len();
        }
    }

    /// Draft bytes, reportable to the memory ledger by the caller.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.draft.bytes()
    }

    /// Rows the draft has in its context.
    #[must_use]
    pub fn ctx_rows(&self) -> usize {
        self.appended
    }

    /// Milliseconds spent drafting since load.
    #[must_use]
    pub fn draft_ms(&self) -> f64 {
        self.draft.draft_seconds * 1e3
    }

    /// Milliseconds spent in the block forward since load.
    #[must_use]
    pub fn block_ms(&self) -> f64 {
        self.draft.block_seconds * 1e3
    }

    /// Milliseconds spent in the selector stage since load.
    #[must_use]
    pub fn select_ms(&self) -> f64 {
        self.draft.select_seconds * 1e3
    }

    /// Debug: runs the draft block up to `limit` layers.
    pub fn debug_block_limit(&mut self, ids: &[u32], start: usize, limit: usize) -> Result<()> {
        self.draft.run_block(ids, start, limit).map(|_| ())
    }

    /// Block encode, wait and GPU milliseconds since load.
    #[must_use]
    pub fn block_split_ms(&self) -> (f64, f64, f64) {
        (
            self.draft.block_encode_seconds * 1e3,
            self.draft.block_wait_seconds * 1e3,
            self.draft.block_gpu_seconds * 1e3,
        )
    }
}

impl Dflash2Proposer {
    /// Builds a draft tree for one verify block.
    ///
    /// Returns an error when the block forward or selector fails.
    pub fn propose_tree(&mut self, state: &ProposalState<'_>) -> Result<TreeProposal> {
        let anchor = *state
            .history
            .last()
            .ok_or_else(|| Qwen4Error::Config("tree draft needs an anchor".into()))?;
        let start = state.history.len() - 1;
        let mask = self.draft.weights.config.mask;
        let mut ids = vec![anchor; BLOCK];
        ids[1..].fill(mask);
        self.sync_lookup(state.history);
        let depth = state.depth.clamp(1, 15);
        let chain = self.lookup.proposals(depth);
        let match_len = self.lookup.match_len;
        let (leading, columns) = draft_vocab(state.history);
        self.draft.set_stage_vocab(leading, columns);
        let block_started = Instant::now();
        let staged = self.draft.block_stage(&ids, start, 1)?;
        let block_wall = block_started.elapsed().as_secs_f64();
        self.draft.block_seconds += block_wall;
        let select_started = Instant::now();
        let tree = self.draft.select_tree_chain_staged_limited(
            anchor,
            &chain,
            match_len,
            staged.clone(),
            (depth + 1).min(16),
            depth,
        )?;
        let tree = if tree.tokens.is_empty() {
            let rows = if self.adapted { 14 } else { 12 };
            self.draft
                .select_tree_chain_staged_limited(anchor, &chain, match_len, staged, rows, depth)?
        } else {
            tree
        };
        let select_tree = select_started.elapsed().as_secs_f64();
        self.draft.select_seconds += select_tree;
        Ok(tree)
    }

    /// Queues the block forward and selector stage for a tree without waiting.
    pub fn prepare_tree_deferred(&mut self, state: &ProposalState<'_>) -> Result<()> {
        let anchor = *state
            .history
            .last()
            .ok_or_else(|| Qwen4Error::Config("tree draft needs an anchor".into()))?;
        let start = state.history.len() - 1;
        let mask = self.draft.weights.config.mask;
        let mut ids = vec![anchor; BLOCK];
        ids[1..].fill(mask);
        self.sync_lookup(state.history);
        let depth = state.depth.clamp(1, 15);
        let chain = self.lookup.proposals(depth);
        self.pending_anchor = anchor;
        self.pending_chain = chain;
        self.pending_match_len = self.lookup.match_len;
        self.pending_depth = state.depth.clamp(1, 15);
        // Long exact lookup chains win selection on steady loops, so skip the draft forward.
        if self.lookup.match_len == LOOKUP_LONGEST && self.pending_chain.len() >= self.pending_depth
        {
            self.draft.flush_queued_context()?;
            self.pending_fast = Some(self.pending_chain.clone());
            return Ok(());
        }
        self.pending_fast = None;
        let (leading, columns) = draft_vocab(state.history);
        self.draft.set_stage_vocab(leading, columns);
        self.draft.block_stage_deferred(&ids, start, 1)?;
        Ok(())
    }

    /// Waits for the queued stage and builds the tree from its candidates.
    pub fn finish_tree_deferred(&mut self) -> Result<TreeProposal> {
        if let Some(chain) = self.pending_fast.take() {
            let anchor = self.pending_anchor;
            let depth = self.pending_depth.min(chain.len());
            let rows = depth + 1;
            let mut tokens = Vec::with_capacity(rows);
            tokens.push(anchor);
            tokens.extend_from_slice(&chain[..depth]);
            let mut parents = vec![0u16; rows];
            parents[0] = u16::MAX;
            for r in 1..rows {
                parents[r] = (r - 1) as u16;
            }
            let depths: Vec<u16> = (0..rows as u16).collect();
            let ancestors: Vec<u32> = (0..rows).map(|r| (1u32 << (r + 1)) - 1).collect();
            // The fast path only fires on a longest match, so each chain row keeps the prior rate.
            let estimates: Vec<f32> = (0..rows)
                .map(|r| {
                    if r == 0 {
                        1.0
                    } else {
                        lookup_rate(LOOKUP_LONGEST, r - 1, 0)
                    }
                })
                .collect();
            self.pending_chain.clear();
            return Ok(TreeProposal {
                tokens,
                parents,
                depths,
                ancestors,
                estimates,
            });
        }
        let stage_started = Instant::now();
        let staged = self.draft.finish_stage()?;
        let stage_wall = stage_started.elapsed().as_secs_f64() * 1e3;
        let anchor = self.pending_anchor;
        let chain = std::mem::take(&mut self.pending_chain);
        let match_len = self.pending_match_len;
        let depth = self.pending_depth;
        let sel_start = Instant::now();
        let out = self.draft.select_tree_chain_staged_limited(
            anchor,
            &chain,
            match_len,
            staged.clone(),
            (depth + 1).min(16),
            depth,
        )?;
        let out = if out.tokens.is_empty() {
            let rows = if self.adapted { 14 } else { 12 };
            self.draft
                .select_tree_chain_staged_limited(anchor, &chain, match_len, staged, rows, depth)?
        } else {
            out
        };
        let sel_s = sel_start.elapsed().as_secs_f64();
        if std::env::var_os("OXIDE_DRAFT_TIMING").is_some() {
            eprintln!(
                "finish timing stage_wall={:.3}ms select_wall={:.3}ms",
                stage_wall,
                sel_s * 1e3
            );
        }
        self.draft.select_seconds += sel_s;
        Ok(out)
    }

    /// Temporary diagnostics for deferred tree proposal.
    #[must_use]

    /// Queues appended context rows without waiting for the GPU.
    pub fn observe_taps_deferred(&mut self, taps: &[Vec<Vec<f32>>]) -> crate::error::Result<()> {
        let want = taps.len();
        if self.appended >= want {
            return Ok(());
        }
        // Rows older than the draft window can never be read again.
        let window = self.draft.config().window;
        let start = self.appended.max(want.saturating_sub(window));
        let positions: Vec<usize> = (start..want).collect();
        self.draft
            .queue_context_rows(&positions, &taps[start..want])
            .map_err(|error| crate::error::EngineError::Config(error.to_string()))?;
        self.appended = want;
        Ok(())
    }
}

impl Dflash2Proposer {
    fn snapshot_prefix_state(&mut self) -> Result<Vec<f32>> {
        self.draft.wait_pending()?;
        let mut out = Vec::new();
        out.push(f32::from_bits(self.appended as u32));
        self.draft.snapshot_rings(&mut out)?;
        Ok(out)
    }

    fn restore_prefix_state(&mut self, state: &[f32]) -> Result<()> {
        let Some(&header) = state.first() else {
            return Err(Qwen4Error::Config("empty draft snapshot".into()));
        };
        let position = f32::to_bits(header) as usize;
        self.draft.wait_pending()?;
        self.draft.restore_rings(&state[1..])?;
        self.appended = position;
        self.pending_chain.clear();
        self.pending_fast = None;
        self.lookup.reset();
        self.lookup_seen = 0;
        Ok(())
    }
}

impl Proposer for Dflash2Proposer {
    fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
        let Some(&anchor) = state.history.last() else {
            return Vec::new();
        };
        // The block starts on the anchor, so its first position is the last one.
        let start = state.history.len() - 1;
        let mask = self.draft.weights.config.mask;
        let mut ids = vec![anchor; BLOCK];
        ids[1..].fill(mask);
        let started = Instant::now();
        let depth = state.depth.clamp(1, BLOCK - 1);
        let result = (|| -> Result<Vec<u32>> {
            let block_started = Instant::now();
            self.draft.block(&ids, start)?;
            self.draft.block_seconds += block_started.elapsed().as_secs_f64();
            let select_started = Instant::now();
            // Row 0 predicts the token right after the anchor, so the walk starts there.
            let mut path = self.draft.select(anchor, 1)?;
            self.draft.select_seconds += select_started.elapsed().as_secs_f64();
            path.truncate(depth);
            Ok(path)
        })();
        self.draft.draft_seconds += started.elapsed().as_secs_f64();
        match result {
            // One path, so there is no tree for the score to order.
            Ok(tokens) => vec![Draft {
                tokens,
                score: 0.5,
                source: DraftSource::Block,
            }],
            Err(error) => {
                tracing::warn!("dflash2 draft failed: {error}");
                Vec::new()
            }
        }
    }

    fn observe_taps(&mut self, taps: &[Vec<Vec<f32>>]) -> crate::error::Result<()> {
        // Every tap row is a verified position; only the last window stays live.
        let want = taps.len();
        if self.appended >= want {
            return Ok(());
        }
        let window = self.draft.config().window;
        let start = self.appended.max(want.saturating_sub(window));
        let positions: Vec<usize> = (start..want).collect();
        self.draft
            .append_context(&positions, &taps[start..want])
            .map_err(|error| crate::error::EngineError::Config(error.to_string()))?;
        self.appended = want;
        Ok(())
    }

    fn reset(&mut self) {
        let _ = self.draft.wait_pending();
        self.draft.clear_context();
        self.appended = 0;
        self.lookup.reset();
        self.lookup_seen = 0;
        self.pending_chain.clear();
        self.pending_match_len = 0;
        self.pending_fast = None;
    }
}

impl TreeProposer for Dflash2Proposer {
    fn propose_tree(&mut self, state: &ProposalState<'_>) -> crate::error::Result<TreeProposal> {
        Dflash2Proposer::propose_tree(self, state)
            .map_err(|error| crate::EngineError::Config(error.to_string()))
    }

    fn prepare_tree(&mut self, state: &ProposalState<'_>) -> crate::error::Result<()> {
        Dflash2Proposer::prepare_tree_deferred(self, state)
            .map_err(|error| crate::EngineError::Config(error.to_string()))
    }

    fn finish_tree(&mut self, _state: &ProposalState<'_>) -> crate::error::Result<TreeProposal> {
        Dflash2Proposer::finish_tree_deferred(self)
            .map_err(|error| crate::EngineError::Config(error.to_string()))
    }

    fn observe_taps_deferred(&mut self, taps: &[Vec<Vec<f32>>]) -> crate::error::Result<()> {
        Dflash2Proposer::observe_taps_deferred(self, taps)
    }

    fn snapshot_prefix(&mut self) -> crate::error::Result<Option<Vec<f32>>> {
        Dflash2Proposer::snapshot_prefix_state(self)
            .map(Some)
            .map_err(|error| crate::EngineError::Config(error.to_string()))
    }

    fn restore_prefix(&mut self, state: &[f32]) -> crate::error::Result<()> {
        Dflash2Proposer::restore_prefix_state(self, state)
            .map_err(|error| crate::EngineError::Config(error.to_string()))
    }

    fn context_window(&self) -> usize {
        self.draft.config().window
    }

    fn observe_prefix_taps(
        &mut self,
        end: usize,
        taps: &[Vec<Vec<f32>>],
    ) -> crate::error::Result<()> {
        let start = end.saturating_sub(taps.len());
        let positions: Vec<usize> = (start..end).collect();
        self.draft
            .append_context_deferred(&positions, taps)
            .map_err(|error| crate::EngineError::Config(error.to_string()))?;
        self.appended = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{top_candidates, walk_lattice};

    /// With a zero projection the unary decides every slot.
    #[test]
    fn walk_takes_the_unary_winner_without_edges() {
        let (vocab, rank) = (8, 4);
        let winners = [3u32, 5, 1, 7, 0, 2, 6];
        let mut unary = vec![0.0f32; 7 * vocab];
        for (row, id) in winners.iter().enumerate() {
            unary[row * vocab + *id as usize] = 9.0;
        }
        let projected = vec![0.0f32; 7 * rank];
        let chosen = walk_lattice(
            &unary,
            &projected,
            vocab,
            rank,
            4,
            0,
            |_| Ok(vec![0.0f32; rank]),
            |_| Ok(vec![0.0f32; rank]),
        )
        .expect("walk");
        assert_eq!(chosen, winners.to_vec());
    }

    /// A zeroed codebook still returns seven ids, each inside its row's top-k.
    #[test]
    fn walk_stays_inside_the_candidate_set() {
        let (vocab, rank, top_k) = (16, 4, 3);
        let mut unary = vec![0.0f32; 7 * vocab];
        for row in 0..7 {
            // Give every row a distinct podium so the top-k is unambiguous.
            for (place, base) in [11.0f32, 7.0, 3.0].iter().enumerate() {
                let id = (row * 2 + place) % vocab;
                unary[row * vocab + id] = *base;
            }
        }
        let projected: Vec<f32> = (0..7 * rank).map(|at| at as f32 * 0.01).collect();
        let chosen = walk_lattice(
            &unary,
            &projected,
            vocab,
            rank,
            top_k,
            0,
            |_| Ok(vec![0.0f32; rank]),
            |_| Ok(vec![0.0f32; rank]),
        )
        .expect("walk");
        assert_eq!(chosen.len(), 7);
        for (row, id) in chosen.iter().enumerate() {
            let row_unary = &unary[row * vocab..(row + 1) * vocab];
            let allowed: Vec<u32> = top_candidates(row_unary, top_k)
                .into_iter()
                .map(|(_, id)| id)
                .collect();
            assert!(
                allowed.contains(id),
                "row {row} picked {id} outside {allowed:?}"
            );
        }
    }
}
