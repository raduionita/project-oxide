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
use crate::spec::propose::{Draft, DraftSource, ProposalState, Proposer};

/// Rows per block: the anchor plus seven guesses.
pub const BLOCK: usize = 8;

/// Bytes the checkpoint's 81 tensors occupy, checked at load.
pub const CHECKPOINT_BYTES: u64 = 790_317_568;

/// Taps per block position, `[2, 2, 2048]` per convolution.
const CONV_SIDES: usize = 2;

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
        let ctx = CTX_ROWS as u64;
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
            + ctx * hidden * self.taps.len() as u64 * 4
            + ctx * hidden * 4
            + ctx * kv * 4 * 3
            + ctx * 4;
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

    /// Reads a BF16 matrix and quantizes it to 8-bit affine with group 64.
    fn affine(&self, name: &str, rows: usize, cols: usize) -> Result<GpuAffine> {
        let values = self.host(name, &[rows, cols])?;
        let scheme = Affine::new(8, 64)
            .map_err(|error| Qwen4Error::Config(format!("8-bit scheme: {error}")))?;
        let quantized = scheme
            .quantize(&values)
            .map_err(|error| Qwen4Error::Config(format!("quantize {name}: {error}")))?;
        GpuAffine::upload(self.device, &quantized, rows, cols)
            .map_err(|error| Qwen4Error::Config(format!("upload {name}: {error}")))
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

/// A BF16 codebook read one row at a time, so the table never sits in RAM.
struct Codebook {
    file: Arc<File>,
    start: u64,
    rows: usize,
    cols: usize,
}

impl Codebook {
    fn open(entry: &Entry) -> Result<Self> {
        let file = File::open(&entry.path).map_err(|source| Qwen4Error::Read {
            path: entry.path.clone(),
            source,
        })?;
        Ok(Self {
            file: Arc::new(file),
            start: entry.offset,
            rows: entry.shape.first().copied().unwrap_or(0),
            cols: entry.shape.get(1).copied().unwrap_or(0),
        })
    }

    fn row(&self, id: usize) -> Result<Vec<f32>> {
        if id >= self.rows {
            return Err(Qwen4Error::Config(format!(
                "codebook row {id} outside {}",
                self.rows
            )));
        }
        let mut bytes = vec![0u8; self.cols * 2];
        let at = self.start + (id * self.cols * 2) as u64;
        self.file
            .read_exact_at(&mut bytes, at)
            .map_err(|source| Qwen4Error::Read {
                path: PathBuf::from("dflash2 codebook"),
                source,
            })?;
        Ok(decode_half(&bytes, "BF16"))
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

/// Pipelines the draft dispatches, resolved once at load.
struct Plan {
    copy: ComputePipeline,
    rmsnorm: ComputePipeline,
    norm_rope: ComputePipeline,
    kv_write: ComputePipeline,
    conv: ComputePipeline,
    attn: ComputePipeline,
    swiglu: ComputePipeline,
    gemm_q4: ComputePipeline,
    gemm_q4_bf16: ComputePipeline,
    gemm_q8: ComputePipeline,
    rows_q4: ComputePipeline,
    rows_q4_bf16: ComputePipeline,
    rows_q8: ComputePipeline,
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
            conv: resolve("dflash2_conv")?,
            attn: resolve("dflash2_attn")?,
            swiglu: resolve("dflash2_swiglu")?,
            gemm_q4: resolve("gemm_q4")?,
            gemm_q4_bf16: resolve("gemm_q4_bf16")?,
            gemm_q8: resolve("gemm_q8")?,
            rows_q4: resolve("gemm_rows_q4")?,
            rows_q4_bf16: resolve("gemm_rows_q4_bf16")?,
            rows_q8: resolve("gemm_rows_q8")?,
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
    ctx_x: Buffer,
    ctx_y: Buffer,
    ctx_k: Buffer,
    ctx_v: Buffer,
    ctx_kn: Buffer,
    ctx_positions: Buffer,
}

/// One row of block scratch.
const CTX_ROWS: usize = 32;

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
            ctx_x: alloc(CTX_ROWS * hidden * config.taps.len() * 4)?,
            ctx_y: alloc(CTX_ROWS * hidden * 4)?,
            ctx_k: alloc(CTX_ROWS * kv * 4)?,
            ctx_v: alloc(CTX_ROWS * kv * 4)?,
            ctx_kn: alloc(CTX_ROWS * kv * 4)?,
            ctx_positions: alloc(CTX_ROWS * 4)?,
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

/// The draft model plus its context ring and block scratch.
pub struct Dflash2Draft {
    weights: Arc<Dflash2Weights>,
    target: Arc<Qwen4Weights>,
    plan: Plan,
    device: Arc<Device>,
    arena: Arena,
    keys: Vec<Buffer>,
    values: Vec<Buffer>,
    /// Context rows currently sitting in the rings.
    ctx_rows: usize,
    /// Seconds spent drafting, for the stats line.
    pub draft_seconds: f64,
    /// Seconds spent in the block forward.
    pub block_seconds: f64,
    /// Seconds spent in the selector stage.
    pub select_seconds: f64,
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
            weights,
            target,
            plan,
            device,
            arena,
            keys,
            values,
            ctx_rows: 0,
            draft_seconds: 0.0,
            block_seconds: 0.0,
            select_seconds: 0.0,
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
            + CTX_ROWS * config.hidden * 4 * 3;
        self.weights.bytes() + config.layers * 2 * config.window * kv * 4 + scratch
    }

    /// Draft geometry.
    #[must_use]
    pub fn config(&self) -> &Dflash2Config {
        &self.weights.config
    }

    /// Starts a command buffer on the device's queue.
    fn command(&self) -> Result<oxide_metal::CommandBuffer> {
        self.device
            .cached_queue()
            .map_err(|error| Qwen4Error::Config(format!("queue: {error}")))?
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
        let wide = batch > 8;
        let pipeline = match (weight.bits, wide, weight.side_bf16) {
            (4, false, true) => &self.plan.rows_q4_bf16,
            (4, true, true) => &self.plan.gemm_q4_bf16,
            (4, false, false) => &self.plan.rows_q4,
            (4, true, false) => &self.plan.gemm_q4,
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
            [rows * width, 1, 1],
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
            [rows * config.kv_heads * config.head_dim, 1, 1],
            [256, 1, 1],
        )
    }

    /// Clears the draft rings and context rows for a fresh sequence.
    pub fn clear_context(&mut self) {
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
        for (at, set) in positions.chunks(CTX_ROWS).zip(taps.chunks(CTX_ROWS)) {
            self.append_rows(at, set)?;
        }
        Ok(())
    }

    fn append_rows(&mut self, positions: &[usize], taps: &[Vec<Vec<f32>>]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        let config = self.weights.config.clone();
        let hidden = config.hidden;
        let width = hidden * config.taps.len();
        let rows = positions.len();
        // Flatten each row's tap set into one [5 * hidden] projection input.
        let mut joined = vec![0.0f32; rows * width];
        for (row, set) in taps.iter().enumerate() {
            if set.len() != config.taps.len() || set.iter().any(|tap| tap.len() != hidden) {
                return Err(Qwen4Error::Config(
                    "tap set does not match the draft projection".into(),
                ));
            }
            for (slot, tap) in set.iter().enumerate() {
                let at = row * width + slot * hidden;
                joined[at..at + hidden].copy_from_slice(tap);
            }
        }
        write_f32(&mut self.arena.ctx_x, 0, &joined);
        self.ctx_rows = rows;
        let at: Vec<u32> = positions.iter().map(|value| *value as u32).collect();
        write_u32(&mut self.arena.ctx_positions, 0, &at);

        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.gemm(
                &encoder,
                &self.weights.fc,
                &self.arena.ctx_x,
                0,
                &self.arena.ctx_y,
                0,
                rows,
            )?;
            self.norm(
                &encoder,
                &self.arena.ctx_y,
                &self.arena.ctx_y,
                &self.weights.hidden_norm,
                &self.arena.ctx_y,
                &self.arena.ctx_y,
                rows,
                false,
            )?;
            // Every layer projects the same context hidden with its own K/V.
            for (index, layer) in self.weights.layers.iter().enumerate() {
                self.gemm(
                    &encoder,
                    &layer.k,
                    &self.arena.ctx_y,
                    0,
                    &self.arena.ctx_k,
                    0,
                    rows,
                )?;
                self.gemm(
                    &encoder,
                    &layer.v,
                    &self.arena.ctx_y,
                    0,
                    &self.arena.ctx_v,
                    0,
                    rows,
                )?;
                self.norm_rope(
                    &encoder,
                    &self.arena.ctx_k,
                    &layer.k_norm,
                    &self.arena.ctx_positions,
                    &self.arena.ctx_kn,
                    rows,
                    config.kv_heads,
                )?;
                self.write_kv(
                    &encoder,
                    index,
                    &self.arena.ctx_kn,
                    &self.arena.ctx_v,
                    &self.arena.ctx_positions,
                    rows,
                )?;
            }
        }
        command.commit();
        command.wait_until_completed();
        command.check()?;
        Ok(())
    }

    /// Runs one block: the anchor plus seven slots, layer by layer.
    ///
    /// # Errors
    /// Returns a typed error when the block width or a dispatch is wrong.
    pub fn block(&mut self, ids: &[u32], start: usize) -> Result<Vec<f32>> {
        self.run_block(ids, start, usize::MAX)
    }

    fn run_block(&mut self, ids: &[u32], start: usize, limit: usize) -> Result<Vec<f32>> {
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
                self.target.embed.row_into(*id as usize, &mut row)?;
                for (chunk, value) in bytes[at * hidden * 4..(at + 1) * hidden * 4]
                    .chunks_exact_mut(4)
                    .zip(&row)
                {
                    chunk.copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        let positions: Vec<u32> = (0..BLOCK).map(|row| (start + row) as u32).collect();
        write_u32(&mut self.arena.positions, 0, &positions);

        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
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
                self.gemm(
                    &encoder,
                    &layer.q,
                    &self.arena.conv,
                    0,
                    &self.arena.q,
                    0,
                    BLOCK,
                )?;
                self.gemm(
                    &encoder,
                    &layer.k,
                    &self.arena.conv,
                    0,
                    &self.arena.k,
                    0,
                    BLOCK,
                )?;
                self.gemm(
                    &encoder,
                    &layer.v,
                    &self.arena.conv,
                    0,
                    &self.arena.v,
                    0,
                    BLOCK,
                )?;
                self.norm_rope(
                    &encoder,
                    &self.arena.q,
                    &layer.q_norm,
                    &self.arena.positions,
                    &self.arena.qn,
                    BLOCK,
                    config.heads,
                )?;
                self.norm_rope(
                    &encoder,
                    &self.arena.k,
                    &layer.k_norm,
                    &self.arena.positions,
                    &self.arena.kn,
                    BLOCK,
                    config.kv_heads,
                )?;
                self.write_kv(
                    &encoder,
                    index,
                    &self.arena.kn,
                    &self.arena.v,
                    &self.arena.positions,
                    BLOCK,
                )?;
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
                self.gemm(
                    &encoder,
                    &layer.gate,
                    &self.arena.conv,
                    0,
                    &self.arena.gate,
                    0,
                    BLOCK,
                )?;
                self.gemm(
                    &encoder,
                    &layer.up,
                    &self.arena.conv,
                    0,
                    &self.arena.up,
                    0,
                    BLOCK,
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
        }
        command.commit();
        command.wait_until_completed();
        command.check()?;
        Ok(read_f32(&self.arena.hidden, 0, BLOCK * hidden))
    }

    /// Scores the seven block rows and walks one greedy candidate path.
    ///
    /// # Errors
    /// Returns a typed error when a codebook row is out of range or a dispatch
    /// fails.
    pub fn select(&mut self, anchor: u32, hidden_row_base: usize) -> Result<Vec<u32>> {
        let vocab = self.target.config.vocab;
        let rank = self.weights.config.selector_rank;
        let top_k = self.weights.config.selector_top_k;
        let (unary, projected) = self.stage(hidden_row_base)?;
        let predecessors = &self.weights.predecessor;
        let successors = &self.weights.successor;
        walk_lattice(
            &unary,
            &projected,
            vocab,
            rank,
            top_k,
            anchor,
            |id| predecessors.row(id),
            |id| successors.row(id),
        )
    }

    /// Turns the last block's hidden rows into selector logits.
    fn stage(&mut self, hidden_row_base: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let config = self.weights.config.clone();
        let vocab = self.target.config.vocab;
        let rank = config.selector_rank;
        let rows = BLOCK - 1;
        // Row `base` is the first slot the selector scores.
        let x_off = hidden_row_base * config.hidden * 4;
        let command = self.command()?;
        {
            let encoder = command
                .compute()
                .map_err(|error| Qwen4Error::Config(format!("encoder: {error}")))?;
            self.gemm(
                &encoder,
                &self.target.lm_head,
                &self.arena.hidden,
                x_off,
                &self.arena.head_y,
                0,
                rows,
            )?;
            self.gemm(
                &encoder,
                &self.weights.hidden_projection,
                &self.arena.hidden,
                x_off,
                &self.arena.proj_y,
                0,
                rows,
            )?;
        }
        command.commit();
        command.wait_until_completed();
        command.check()?;

        let unary = read_f32(&self.arena.head_y, 0, rows * vocab);
        let projected = read_f32(&self.arena.proj_y, 0, rows * rank);
        Ok((unary, projected))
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
        let ctx = read_f32(&self.arena.ctx_y, 0, ctx_rows * hidden);
        let ctx_at: Vec<f32> = read_f32(&self.arena.ctx_positions, 0, ctx_rows)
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

/// A `DFlash2` proposer over a loaded target.
pub struct Dflash2Proposer {
    draft: Dflash2Draft,
    /// History rows already written into the draft context.
    appended: usize,
}

impl Dflash2Proposer {
    /// Loads the draft checkpoint and keeps the target weights for the head.
    ///
    /// # Errors
    /// As [`Dflash2Draft::load`].
    pub fn load(dir: &Path, target: Arc<Qwen4Weights>) -> Result<Self> {
        Ok(Self {
            draft: Dflash2Draft::load(dir, target)?,
            appended: 0,
        })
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
        // Every tap row is a verified position, so all of them enter the context.
        let want = taps.len();
        if self.appended >= want {
            return Ok(());
        }
        let positions: Vec<usize> = (self.appended..want).collect();
        self.draft
            .append_context(&positions, &taps[self.appended..want])
            .map_err(|error| crate::error::EngineError::Config(error.to_string()))?;
        self.appended = want;
        Ok(())
    }

    fn reset(&mut self) {
        self.draft.clear_context();
        self.appended = 0;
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
