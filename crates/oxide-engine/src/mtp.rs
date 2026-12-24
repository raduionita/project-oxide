//! Qwen4 multi-token-prediction head.
//!
//! The head is a single indexed-attention decoder layer that reads the target
//! model's pre-final-mixer hyper stream, merges the next token's embedding into
//! every copy, and predicts one token per pass. Drafts are always verified by
//! the target, so this path only has to be cheap and often right.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use oxide_io::Shard;
use oxide_metal::Device;
use oxide_ops::quant_kernels::GpuAffine;
use oxide_quant::affine::Quantized;

use crate::qwen4::{
    AttnState, AttnWeights, HyperWeights, MoeWeights, Qwen4Config, Qwen4Error, Qwen4Model, Result,
    attn_forward, linear, moe_forward, residual,
};

/// One MTP head plus its draft-only attention state.
#[derive(Debug)]
pub struct MtpHead {
    config: Qwen4Config,
    fc_embedding: GpuAffine,
    fc_hidden: GpuAffine,
    pre_norm_embedding: Vec<f32>,
    pre_norm_hidden: Vec<f32>,
    attn_hc: HyperWeights,
    mlp_hc: HyperWeights,
    final_mixer: HyperWeights,
    attn_inject: GpuAffine,
    mlp_inject: GpuAffine,
    attn: AttnWeights,
    moe: MoeWeights,
    state: AttnState,
    position: usize,
}

impl MtpHead {
    /// Loads the `mtp.*` tensors from a checkpoint directory.
    ///
    /// # Errors
    /// Refuses a directory without the head, a tensor whose packed layout does
    /// not divide into the expected geometry, or a width the kernels lack.
    pub fn load(dir: &Path, device: &Arc<Device>, config: &Qwen4Config) -> Result<Self> {
        let tensors = read_mtp_tensors(dir)?;
        let loader = Loader {
            tensors: &tensors,
            device,
        };
        let hidden = config.hidden;
        let hc_width = config.hc_width();

        let fc_embedding = loader.affine("mtp.fc_embedding", hidden, hidden)?;
        let fc_hidden = loader.affine("mtp.fc_hidden", hidden, hidden)?;
        let pre_norm_embedding = loader.host("mtp.pre_fc_norm_embedding.weight")?;
        let pre_norm_hidden = loader.host("mtp.pre_fc_norm_hidden.weight")?;

        let attn_hc = loader.hyper("mtp.layers.0.attn_hyper_connection", hc_width)?;
        let mlp_hc = loader.hyper("mtp.layers.0.mlp_hyper_connection", hc_width)?;
        let final_mixer = loader.hyper("mtp.hyper_connection_mixer", hc_width)?;
        let attn_inject = loader.affine(
            "mtp.layers.0.attn_hyper_connection.block_inject_weight",
            config.hc,
            hc_width,
        )?;
        let mlp_inject = loader.affine(
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
            config.hc,
            hc_width,
        )?;

        let attn = AttnWeights {
            indexer: None,
            lora: None,
            q_norm: loader.host("mtp.layers.0.self_attn.q_norm.weight")?,
            k_norm: loader.host("mtp.layers.0.self_attn.k_norm.weight")?,
            q: loader.affine(
                "mtp.layers.0.self_attn.q_proj",
                config.heads * config.head_dim * 2,
                hidden,
            )?,
            k: loader.affine(
                "mtp.layers.0.self_attn.k_proj",
                config.kv_heads * config.head_dim,
                hidden,
            )?,
            v: loader.affine(
                "mtp.layers.0.self_attn.v_proj",
                config.kv_heads * config.head_dim,
                hidden,
            )?,
            o: loader.affine(
                "mtp.layers.0.self_attn.o_proj",
                hidden,
                config.heads * config.head_dim,
            )?,
        };

        let router = loader.host("mtp.layers.0.mlp.gate.weight")?;
        let router_bits = router
            .iter()
            .map(|value| {
                ((value.to_bits() + 0x7fffu32 + ((value.to_bits() >> 16u32) & 1u32)) >> 16u32)
                    as u16
            })
            .collect();
        let moe = MoeWeights {
            router,
            router_bits,
            shared_gate: loader.affine(
                "mtp.layers.0.mlp.shared_expert.gate_proj",
                config.shared_intermediate,
                hidden,
            )?,
            shared_up: loader.affine(
                "mtp.layers.0.mlp.shared_expert.up_proj",
                config.shared_intermediate,
                hidden,
            )?,
            shared_down: loader.affine(
                "mtp.layers.0.mlp.shared_expert.down_proj",
                hidden,
                config.shared_intermediate,
            )?,
            shared_gate_scalar: loader.affine("mtp.layers.0.mlp.shared_expert_gate", 1, hidden)?,
            experts_gate: loader.experts(
                "mtp.layers.0.mlp.switch_mlp.gate_proj",
                config.experts,
                config.moe_intermediate,
                hidden,
            )?,
            experts_up: loader.experts(
                "mtp.layers.0.mlp.switch_mlp.up_proj",
                config.experts,
                config.moe_intermediate,
                hidden,
            )?,
            experts_down: loader.experts(
                "mtp.layers.0.mlp.switch_mlp.down_proj",
                config.experts,
                hidden,
                config.moe_intermediate,
            )?,
            gate_tiled: None,
            up_tiled: None,
            down_tiled: None,
            shared_gate_tiled: None,
            shared_up_tiled: None,
            shared_down_tiled: None,
        };

        Ok(Self {
            config: config.clone(),
            fc_embedding,
            fc_hidden,
            pre_norm_embedding,
            pre_norm_hidden,
            attn_hc,
            mlp_hc,
            final_mixer,
            attn_inject,
            mlp_inject,
            attn,
            moe,
            state: AttnState {
                keys: Vec::new(),
                values: Vec::new(),
                len: 0,
            },
            position: 0,
        })
    }

    /// Values held by every head matrix.
    #[must_use]
    pub fn values(&self) -> usize {
        let config = &self.config;
        let h = config.hidden;
        let hyper = config.hc_width();
        let attn_rows = config.heads * config.head_dim;
        let kv = config.kv_heads * config.head_dim;
        let mut values = 2 * h * h;
        values += 3 * 2 * 256 * hyper;
        values += 2 * config.hc * hyper;
        values += 2 * attn_rows * h + 2 * kv * h + h * attn_rows;
        values += 3 * config.shared_intermediate * h + h;
        values += 3 * config.experts * config.moe_intermediate * h;
        values
    }

    /// Effective bits per value across the head.
    #[must_use]
    pub fn bits(&self) -> f64 {
        self.bytes() as f64 * 8.0 / self.values().max(1) as f64
    }

    /// Bytes held by every head matrix.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let mut bytes = self.fc_embedding.bytes() + self.fc_hidden.bytes();
        for hyper in [&self.attn_hc, &self.mlp_hc, &self.final_mixer] {
            bytes += hyper.down.bytes() + hyper.up.bytes();
        }
        bytes += self.attn_inject.bytes() + self.mlp_inject.bytes();
        for weight in [&self.attn.q, &self.attn.k, &self.attn.v, &self.attn.o] {
            bytes += weight.bytes();
        }
        for weight in [
            &self.moe.shared_gate,
            &self.moe.shared_up,
            &self.moe.shared_down,
            &self.moe.shared_gate_scalar,
        ] {
            bytes += weight.bytes();
        }
        for weight in self
            .moe
            .experts_gate
            .iter()
            .chain(&self.moe.experts_up)
            .chain(&self.moe.experts_down)
        {
            bytes += weight.bytes();
        }
        bytes
    }

    /// Clears the draft KV so a new sequence starts at position zero.
    pub fn reset(&mut self) {
        self.state.keys.clear();
        self.state.values.clear();
        self.state.len = 0;
        self.position = 0;
    }

    /// Positions the head has consumed.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Runs one verified position and returns the next-token guess plus the
    /// multi stream the next draft step needs.
    ///
    /// # Errors
    /// Propagates a Metal failure from any projection.
    pub fn advance(
        &mut self,
        model: &Qwen4Model,
        hidden: &[f32],
        token: u32,
    ) -> Result<(u32, Vec<f32>)> {
        let (next, stream, _) = self.step(model, hidden, token)?;
        Ok((next, stream))
    }

    /// Rolls the KV back to `position`, dropping rejected draft steps.
    pub fn truncate(&mut self, position: usize) {
        let kv_dim = self.config.kv_heads * self.config.head_dim;
        self.state.keys.truncate(position * kv_dim);
        self.state.values.truncate(position * kv_dim);
        self.state.len = position;
        self.position = position;
    }

    /// Drafts up to `depth` tokens from a verified position, then rolls back.
    ///
    /// # Errors
    /// Propagates a Metal failure from any projection.
    pub fn draft(
        &mut self,
        model: &Qwen4Model,
        hidden: &[f32],
        token: u32,
        depth: usize,
    ) -> Result<Vec<u32>> {
        if depth == 0 {
            return Ok(Vec::new());
        }
        let start = self.position;
        let mut hidden = hidden.to_vec();
        let mut next = token;
        let mut out = Vec::with_capacity(depth);
        for _ in 0..depth {
            let (pred, stream) = self.advance(model, &hidden, next)?;
            out.push(pred);
            hidden = stream;
            next = pred;
        }
        self.truncate(start);
        Ok(out)
    }

    fn step(
        &mut self,
        model: &Qwen4Model,
        hidden: &[f32],
        token: u32,
    ) -> Result<(u32, Vec<f32>, Vec<f32>)> {
        let config = &self.config;
        let device = model.device();
        let width = config.hidden;

        // The new token embedding is projected and added into every copy.
        let embed = model.embed_row(token)?;
        let embed = rms(&embed, &self.pre_norm_embedding, width, config.eps);
        let block = linear(device, &self.fc_embedding, &embed)?;

        // The target multi stream is normed once and projected per copy.
        let normed = rms(hidden, &self.pre_norm_hidden, hidden.len(), config.eps);
        let mut stream = vec![0.0f32; config.hc_width()];
        for copy in 0..config.hc {
            let base = copy * width;
            let branch = linear(device, &self.fc_hidden, &normed[base..base + width])?;
            for index in 0..width {
                stream[base + index] = branch[index] + block[index];
            }
        }

        let position = self.position;
        self.position += 1;
        let (mixed, injection) =
            mtp_mix(device, config, &self.attn_hc, &self.attn_inject, &stream)?;
        let sub = attn_forward(
            device,
            config,
            &self.attn,
            &mut self.state,
            &mixed,
            position,
        )?;
        residual(&mut stream, &sub, &injection, width);

        let (mixed, injection) = mtp_mix(device, config, &self.mlp_hc, &self.mlp_inject, &stream)?;
        let sub = moe_forward(device, config, &self.moe, &mixed)?;
        residual(&mut stream, &sub, &injection, width);

        let sample = mtp_final_mix(device, config, &self.final_mixer, &stream)?;
        let logits = model.head_logits(&sample)?;
        let next = argmax(&logits);
        Ok((next, stream, logits))
    }
}

/// RMS over `group`-sized slices with the Gemma `(1 + weight)` scale.
fn rms(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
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
            out[index] = x[index] * scale * (1.0 + w);
        }
    }
    out
}

/// Hyper mix where the injection comes from the embedding branch.
fn mtp_mix(
    device: &Device,
    config: &Qwen4Config,
    weights: &HyperWeights,
    inject: &GpuAffine,
    hidden: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = config.hidden;
    let normed = rms(hidden, &weights.norm, width, config.eps);
    let down = linear(device, &weights.down, &normed)?;
    let mut mix_input = down;
    for value in &mut mix_input {
        *value = crate::qwen4::silu(*value / config.hc as f32);
    }
    let up = linear(device, &weights.up, &mix_input)?;
    let mut mixed = vec![0.0f32; width];
    for copy in 0..config.hc {
        for index in 0..width {
            mixed[index] += crate::qwen4::sigmoid(up[copy * width + index])
                * normed[copy * width + index]
                / config.hc as f32;
        }
    }
    let raw = linear(device, inject, &normed)?;
    let injection = raw
        .into_iter()
        .map(|value| 2.0 * crate::qwen4::sigmoid(value / config.hc as f32))
        .collect();
    Ok((mixed, injection))
}

/// Collapses the multi stream for the shared output head.
fn mtp_final_mix(
    device: &Device,
    config: &Qwen4Config,
    weights: &HyperWeights,
    hidden: &[f32],
) -> Result<Vec<f32>> {
    let width = config.hidden;
    let normed = rms(hidden, &weights.norm, width, config.eps);
    let down = linear(device, &weights.down, &normed)?;
    let mut mix_input = down;
    for value in &mut mix_input {
        *value = crate::qwen4::silu(*value / config.hc as f32);
    }
    let up = linear(device, &weights.up, &mix_input)?;
    let mut out = vec![0.0f32; width];
    for copy in 0..config.hc {
        for index in 0..width {
            out[index] += crate::qwen4::sigmoid(up[copy * width + index])
                * normed[copy * width + index]
                / config.hc as f32;
        }
    }
    Ok(out)
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

struct Loader<'a> {
    tensors: &'a HashMap<String, Tensor>,
    device: &'a Arc<Device>,
}

impl Loader<'_> {
    fn raw(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| Qwen4Error::Tensor(name.to_string()))
    }

    fn host(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.raw(name)?;
        if !matches!(tensor.dtype.as_str(), "BF16" | "F16") {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("expected BF16 or F16, got {}", tensor.dtype),
            });
        }
        Ok(decode_half(&tensor.bytes, &tensor.dtype))
    }

    fn affine(&self, name: &str, rows: usize, cols: usize) -> Result<GpuAffine> {
        let weight = self.raw(&format!("{name}.weight"))?;
        let scales = self.raw(&format!("{name}.scales"))?;
        let biases = self.raw(&format!("{name}.biases"))?;
        if weight.dtype != "U32" {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("expected U32 codes, got {}", weight.dtype),
            });
        }
        let packed_rows: usize = weight
            .shape
            .iter()
            .take(weight.shape.len().saturating_sub(1))
            .product();
        if packed_rows != rows {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("expected {rows} rows, found {packed_rows}"),
            });
        }
        let packed_cols: usize = weight.shape.last().copied().unwrap_or(0);
        let bits = (packed_cols * 32).checked_div(cols).unwrap_or(0);
        if !matches!(bits, 2 | 4 | 6 | 8) || packed_cols * 32 != cols * bits {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!(
                    "cannot infer a width for {packed_cols} packed columns over {cols}"
                ),
            });
        }
        let groups: usize = scales.shape.last().copied().unwrap_or(0);
        if groups == 0 || cols % groups != 0 {
            return Err(Qwen4Error::Shape {
                name: name.to_string(),
                reason: format!("bad scales shape {:?}", scales.shape),
            });
        }
        let group = cols / groups;
        let count = rows * cols;
        let quantized = Quantized {
            bits: bits as u8,
            group_size: group,
            count,
            packed: decode_u32(&weight.bytes),
            scales: decode_half(&scales.bytes, &scales.dtype),
            biases: decode_half(&biases.bytes, &biases.dtype),
        };
        GpuAffine::upload(self.device, &quantized, rows, cols)
            .map_err(|error| Qwen4Error::Config(format!("upload {name}: {error}")))
    }

    fn hyper(&self, prefix: &str, hc_width: usize) -> Result<HyperWeights> {
        let down = self.affine(&format!("{prefix}.input_mix_weight_down"), 256, hc_width)?;
        let up = self.affine(&format!("{prefix}.input_mix_weight_up"), hc_width, 256)?;
        Ok(HyperWeights {
            norm: self.host(&format!("{prefix}.hc_norm.weight"))?,
            inject: None,
            down,
            up,
        })
    }

    fn experts(
        &self,
        name: &str,
        count: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<GpuAffine>> {
        let packed = self.affine(name, count * rows, cols)?;
        let per_word = 32 / usize::from(packed.bits);
        let packed_row = cols / per_word * 4;
        let scale_row = cols / packed.group * 2;
        let mut experts = Vec::with_capacity(count);
        for expert in 0..count {
            experts.push(GpuAffine::view(
                packed.bits,
                packed.group,
                rows,
                cols,
                &packed.packed,
                expert * rows * packed_row,
                &packed.scales,
                expert * rows * scale_row,
                &packed.biases,
                expert * rows * scale_row,
            ));
        }
        Ok(experts)
    }
}

struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn read_mtp_tensors(dir: &Path) -> Result<HashMap<String, Tensor>> {
    let mut tensors = HashMap::new();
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
            if !tensor.name.starts_with("mtp.") {
                continue;
            }
            tensors.insert(
                tensor.name.to_string(),
                Tensor {
                    dtype: tensor.info.dtype.clone(),
                    shape: tensor.info.shape.clone(),
                    bytes: tensor.bytes().to_vec(),
                },
            );
        }
    }
    if tensors.is_empty() {
        return Err(Qwen4Error::Tensor("mtp.*".into()));
    }
    Ok(tensors)
}

fn decode_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn decode_half(bytes: &[u8], dtype: &str) -> Vec<f32> {
    if dtype == "BF16" {
        return bytes
            .chunks_exact(2)
            .map(|chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
            .collect();
    }
    bytes
        .chunks_exact(2)
        .map(|chunk| {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
            let exp = (bits >> 10) & 0x1f;
            let frac = f32::from(bits & 0x03ff) / 1024.0;
            match exp {
                0 => sign * frac * 2.0f32.powi(-14),
                31 if frac == 0.0 => sign * f32::INFINITY,
                31 => f32::NAN,
                _ => sign * (1.0 + frac) * 2.0f32.powi(i32::from(exp) - 15),
            }
        })
        .collect()
}
