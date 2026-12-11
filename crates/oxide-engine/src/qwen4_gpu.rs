//! Qwen4 decode on the GPU: one submission per token, split across two buffers.
//!
//! Every projection, norm, recurrence and routing step is encoded once at load
//! time as a fixed dispatch list, and each token replays that list against
//! persistent buffers. The host touches the checkpoint only to look up the
//! embedding row and the PLE n-gram rows. The first chunk is committed before
//! the rest is encoded, so the GPU runs while the CPU is still binding steps.

use std::collections::HashMap;
use std::sync::Arc;

use oxide_metal::{Buffer, ComputeEncoder, ComputePipeline, Device, Library};
use oxide_ops::quant_kernels::{GpuAffine, shader_library};

use crate::qwen4::{HyperWeights, Qwen4Config, Qwen4Error, Qwen4Weights, Result};

const NGRAM_HEADS: usize = 16;
/// Context the KV cache is sized for; the policy in `qwen4` picks it.
const CTX_LIMIT: usize = crate::qwen4::MAX_CONTEXT;

/// One encoded dispatch: pipeline, buffer bindings, grid.
/// Steps encoded into the first command buffer, which runs while the rest is encoded.
const SPLIT_STEPS: usize = 40;

struct Step {
    pipeline: usize,
    name: &'static str,
    gemv: bool,
    binds: Vec<(usize, usize, usize)>,
    grid: [usize; 3],
    threads: [usize; 3],
    exact: bool,
}

/// Persistent buffers owned by the decode path.
struct Temps {
    hidden: usize,
    normed: usize,
    normed_h: usize,
    down: usize,
    up: usize,
    mixed: usize,
    mixed_h: usize,
    inject: usize,
    sub: usize,
    qkv: usize,
    conv_out: usize,
    z: usize,
    a: usize,
    b: usize,
    qn: usize,
    q2: usize,
    k2: usize,
    delta: usize,
    gated: usize,
    gated_h: usize,
    q: usize,
    k: usize,
    v: usize,
    merged: usize,
    merged_h: usize,
    router_logits: usize,
    chosen: usize,
    weights: usize,
    shared_logit: usize,
    shared_scale: usize,
    act: usize,
    routed: usize,
    emb: usize,
    emb_h: usize,
    ple_key: usize,
    ple_value: usize,
    ple_gated: usize,
    ple_gated_h: usize,
    ple_rms: usize,
    logits: usize,
    position: usize,
    length: usize,
}

/// Per-layer state that must survive across tokens.
struct LayerBuf {
    conv_state: usize,
    gdn_state: usize,
    keys: usize,
    values: usize,
    ple_state: usize,
    router: usize,
}

/// PLE history, kept on the host because it is 16 random row reads.
struct PleRuntime {
    layer: usize,
    multipliers: Vec<Vec<u64>>,
    history: [u32; 3],
    segment: u32,
}

/// All dispatch state for one resident Qwen4 model.
pub struct Qwen4Gpu {
    weights: Arc<Qwen4Weights>,
    device: Arc<Device>,
    config: Qwen4Config,
    pool: Vec<Buffer>,
    steps: Vec<Step>,
    pipelines: Vec<ComputePipeline>,
    temps: Temps,
    layers: Vec<LayerBuf>,
    ple: Option<PleRuntime>,
    position: usize,
    context: usize,
    mean_encode: f64,
    mean_wait: f64,
    mean_gpu: f64,
    mask: u32,
    filter: Option<&'static str>,
}

/// Collects buffers and dispatches while the plan is built.
struct Builder<'a> {
    device: &'a Device,
    library: &'a Library,
    pool: Vec<Buffer>,
    params: Buffer,
    cursor: usize,
    steps: Vec<Step>,
    pipelines: Vec<ComputePipeline>,
    names: HashMap<String, usize>,
}

impl<'a> Builder<'a> {
    fn new(device: &'a Device, library: &'a Library) -> Result<Self> {
        let params = device.allocate(256 * 2048)?;
        let pool = vec![params.clone()];
        Ok(Self {
            device,
            library,
            pool,
            params,
            cursor: 0,
            steps: Vec::new(),
            pipelines: Vec::new(),
            names: HashMap::new(),
        })
    }

    /// Allocates a scratch buffer and returns its pool index.
    fn alloc(&mut self, bytes: usize) -> Result<usize> {
        let buffer = self.device.allocate(bytes.max(16))?;
        self.pool.push(buffer);
        Ok(self.pool.len() - 1)
    }

    /// Allocates a zeroed buffer, used for every recurrent state.
    fn zeroed(&mut self, bytes: usize) -> Result<usize> {
        let index = self.alloc(bytes)?;
        self.pool[index].as_mut_slice().fill(0);
        Ok(index)
    }

    fn upload(&mut self, bytes: &[u8]) -> Result<usize> {
        let index = self.alloc(bytes.len())?;
        self.pool[index].as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        Ok(index)
    }

    fn upload_f32(&mut self, values: &[f32]) -> Result<usize> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.upload(&bytes)
    }

    /// Registers a weight buffer once and returns its pool index.
    fn weight(&mut self, buffer: &Buffer) -> usize {
        let pointer = buffer.as_slice().as_ptr() as usize;
        for (index, existing) in self.pool.iter().enumerate() {
            if existing.as_slice().as_ptr() as usize == pointer && existing.len() == buffer.len() {
                return index;
            }
        }
        self.pool.push(buffer.clone());
        self.pool.len() - 1
    }

    /// Writes one constant block and returns its byte offset.
    fn param(&mut self, values: &[u32]) -> usize {
        let offset = self.cursor * 256;
        self.cursor += 1;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.params.as_mut_slice()[offset..offset + bytes.len()].copy_from_slice(&bytes);
        offset
    }

    fn pipeline(&mut self, name: &str) -> Result<usize> {
        if let Some(index) = self.names.get(name) {
            return Ok(*index);
        }
        let pipeline = self.device.cached_pipeline(self.library, name)?;
        self.pipelines.push(pipeline);
        let index = self.pipelines.len() - 1;
        self.names.insert(name.to_string(), index);
        Ok(index)
    }

    /// Appends one dispatch. Binds are `(pool index, buffer slot, byte offset)`.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        name: &'static str,
        param_slot: Option<usize>,
        values: &[u32],
        mut binds: Vec<(usize, usize, usize)>,
        grid: [usize; 3],
        threads: [usize; 3],
        exact: bool,
    ) -> Result<()> {
        let pipeline = self.pipeline(name)?;
        let gemv = matches!(
            name,
            "q4_gemv"
                | "q4_gemv_batch"
                | "q4_hyper_down"
                | "q4_hyper_up_mix"
                | "q4_router_gemv"
                | "q4_moe_gateup_act"
                | "q4_moe_down"
        );
        if let Some(slot) = param_slot {
            let offset = self.param(values);
            binds.push((0, slot, offset));
        }
        // One contiguous run per step, so the encoder binds them in a single call.
        binds.sort_unstable_by_key(|bind| bind.1);
        self.steps.push(Step {
            pipeline,
            name,
            gemv,
            binds,
            grid,
            threads,
            exact,
        });
        Ok(())
    }

    /// Six matrices sharing one input vector, emitted as a single dispatch.
    fn gemv_batch(&mut self, x: usize, items: &[(&GpuAffine, usize, usize, usize)]) -> Result<()> {
        let cols = items[0].0.cols;
        let group = items[0].0.group;
        let mut binds: Vec<(usize, usize, usize)> = Vec::new();
        let mut segs: Vec<u32> = Vec::new();
        let mut plan: Vec<u32> = Vec::new();
        for (index, (tensor, y, y_off, rows)) in items.iter().enumerate() {
            // Offsets ride in the table so each matrix keeps its own allocation.
            let packed = self.weight(&tensor.packed);
            let scales = self.weight(&tensor.scales);
            let biases = self.weight(&tensor.biases);
            binds.push((packed, index, 0));
            binds.push((scales, 6 + index, 0));
            binds.push((biases, 12 + index, 0));
            binds.push((*y, 18 + index, 0));
            segs.push(*rows as u32);
            segs.push((tensor.packed_offset / 4) as u32);
            segs.push((tensor.scales_offset / 2) as u32);
            segs.push((tensor.biases_offset / 2) as u32);
            segs.push((*y_off / 4) as u32);
            for block in 0..rows.div_ceil(8) {
                plan.push(((index as u32) << 16) | block as u32);
            }
        }
        // Every declared argument needs a binding, so repeat the first slots.
        for slot in items.len()..6 {
            let packed = self.weight(&items[0].0.packed);
            let scales = self.weight(&items[0].0.scales);
            let biases = self.weight(&items[0].0.biases);
            binds.push((packed, slot, 0));
            binds.push((scales, 6 + slot, 0));
            binds.push((biases, 12 + slot, 0));
            binds.push((items[0].1, 18 + slot, 0));
        }
        let seg_bytes: Vec<u8> = segs.iter().flat_map(|value| value.to_le_bytes()).collect();
        let plan_bytes: Vec<u8> = plan.iter().flat_map(|value| value.to_le_bytes()).collect();
        let segs_off = self.upload(&seg_bytes)?;
        let plan_off = self.upload(&plan_bytes)?;
        binds.push((x, 24, 0));
        binds.push((segs_off, 25, 0));
        binds.push((plan_off, 26, 0));
        let blocks = plan.len();
        self.emit(
            "q4_gemv_batch",
            Some(27),
            &[cols as u32, group as u32],
            binds,
            [blocks, 1, 1],
            [256, 1, 1],
            false,
        )
    }

    /// A 4-bit matrix times the vector at `x`, written to `y + offset`.
    fn gemv(
        &mut self,
        tensor: &GpuAffine,
        x: usize,
        y: usize,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let packed = self.weight(&tensor.packed);
        let scales = self.weight(&tensor.scales);
        let biases = self.weight(&tensor.biases);
        let values = [tensor.cols as u32, tensor.group as u32, rows as u32];
        self.emit(
            "q4_gemv",
            Some(5),
            &values,
            vec![
                (packed, 0, tensor.packed_offset),
                (scales, 1, tensor.scales_offset),
                (biases, 2, tensor.biases_offset),
                (x, 3, 0),
                (y, 4, offset),
            ],
            [rows.div_ceil(16), 1, 1],
            [128, 1, 1],
            false,
        )
    }
}

impl Qwen4Gpu {
    /// Builds every persistent buffer and encodes the per-token dispatch list.
    ///
    /// # Errors
    /// Returns a typed error when a shader is missing or a tensor geometry does
    /// not match the kernel contract.
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        let config = weights.config.clone();
        let device = Arc::clone(&weights.device);
        let metallib = shader_library(&device)?;
        let mut builder = Builder::new(&device, &metallib)?;
        let hidden_width = config.hc_width();
        let context = config.max_context.min(CTX_LIMIT);
        let kv_dim = config.kv_heads * config.head_dim;
        let temps = Temps {
            hidden: builder.zeroed(hidden_width * 4)?,
            normed: builder.alloc(hidden_width * 4)?,
            normed_h: builder.alloc(hidden_width * 2)?,
            down: builder.alloc((config.hc_lowrank + config.hc) * 4)?,
            up: builder.alloc(hidden_width * 4)?,
            mixed: builder.alloc(config.hidden * 4)?,
            mixed_h: builder.alloc(config.hidden * 2)?,
            inject: builder.alloc(config.hc * 4)?,
            sub: builder.alloc(config.hidden * 4)?,
            qkv: builder.alloc(config.gdn_conv_dim() * 4)?,
            conv_out: builder.alloc(config.gdn_conv_dim() * 4)?,
            z: builder.alloc(config.gdn_value() * 4)?,
            a: builder.alloc(config.gdn_value_heads * 4)?,
            b: builder.alloc(config.gdn_value_heads * 4)?,
            qn: builder.alloc(config.heads * config.head_dim * 4)?,
            q2: builder.alloc(config.gdn_key() * 4)?,
            k2: builder.alloc(config.gdn_key() * 4)?,
            delta: builder.alloc(config.gdn_value() * 4)?,
            gated: builder.alloc(config.gdn_value() * 4)?,
            gated_h: builder.alloc(config.gdn_value() * 2)?,
            q: builder.alloc(config.heads * config.head_dim * 2 * 4)?,
            k: builder.alloc(kv_dim * 4)?,
            v: builder.alloc(kv_dim * 4)?,
            merged: builder.alloc(config.heads * config.head_dim * 4)?,
            merged_h: builder.alloc(config.heads * config.head_dim * 2)?,
            router_logits: builder.alloc(config.experts * 4)?,
            chosen: builder.alloc(config.top_k * 4)?,
            weights: builder.alloc(config.top_k * 4)?,
            shared_logit: builder.alloc(4)?,
            shared_scale: builder.alloc(4)?,
            act: builder.alloc((config.top_k + 1) * config.moe_intermediate * 4)?,
            routed: builder.alloc(config.hidden * 4)?,
            emb: builder.alloc(config.ple_embed * 4)?,
            emb_h: builder.alloc(config.ple_embed * 2)?,
            ple_key: builder.alloc(config.hc_width() * 4)?,
            ple_value: builder.alloc(config.ple_embed * 4)?,
            ple_gated: builder.alloc(hidden_width * 4)?,
            ple_gated_h: builder.alloc(hidden_width * 2)?,
            ple_rms: builder.alloc(config.hc * 4)?,
            logits: builder.alloc(config.vocab * 4)?,
            position: builder.alloc(4)?,
            length: builder.alloc(4)?,
        };
        let mut layers = Vec::with_capacity(config.layers);
        for layer in &weights.layers {
            let conv_state = match &layer.gdn {
                Some(_) => builder.zeroed(config.gdn_conv_history() * 4)?,
                None => builder.alloc(16)?,
            };
            let gdn_state = match &layer.gdn {
                Some(_) => builder.zeroed(
                    config.gdn_value_heads * config.gdn_key_dim * config.gdn_value_dim * 4,
                )?,
                None => builder.alloc(16)?,
            };
            let (keys, values) = match &layer.attn {
                Some(_) => (
                    builder.zeroed(context * kv_dim * 4)?,
                    builder.zeroed(context * kv_dim * 4)?,
                ),
                None => (builder.alloc(16)?, builder.alloc(16)?),
            };
            let ple_state = match &layer.ple {
                Some(_) => builder.zeroed(config.hc_width() * 9 * 4)?,
                None => builder.alloc(16)?,
            };
            let router = builder.upload_f32(&layer.moe.router)?;
            layers.push(LayerBuf {
                conv_state,
                gdn_state,
                keys,
                values,
                ple_state,
                router,
            });
        }
        let eps = config.eps.to_bits();
        let rotary = config.rotary_dim();
        let theta = (config.rope_theta as f32).to_bits();
        let scale_q = (1.0f32 / (config.gdn_key_dim as f32).sqrt()).to_bits();
        let one = 1.0f32.to_bits();
        for (index, layer) in weights.layers.iter().enumerate() {
            let state = &layers[index];
            // PLE adds into the hyper state before anything reads it.
            if let Some(ple) = &layer.ple {
                plan_ple(&mut builder, &config, ple, &temps, state, eps)?;
            }
            let norm = builder.upload_f32(&layer.attn_hc.norm)?;
            plan_hyper(&mut builder, &layer.attn_hc, &temps, norm, eps, true, None)?;
            // The mixer consumes the mixed hyper state, then injects its result.
            if let Some(gdn) = &layer.gdn {
                plan_gdn(&mut builder, &config, gdn, &temps, state, eps, scale_q, one)?;
            } else if let Some(attn) = &layer.attn {
                plan_attn(&mut builder, &config, attn, &temps, state, rotary, theta)?;
            }
            let norm = builder.upload_f32(&layer.mlp_hc.norm)?;
            plan_hyper(
                &mut builder,
                &layer.mlp_hc,
                &temps,
                norm,
                eps,
                true,
                Some(temps.sub),
            )?;
            plan_moe(&mut builder, &config, &layer.moe, &temps, state)?;
        }
        let norm = builder.upload_f32(&weights.final_mixer.norm)?;
        plan_hyper(
            &mut builder,
            &weights.final_mixer,
            &temps,
            norm,
            eps,
            false,
            None,
        )?;
        builder.gemv(&weights.lm_head, temps.mixed, temps.logits, 0, config.vocab)?;
        let Builder {
            pool,
            steps,
            pipelines,
            ..
        } = builder;
        let ple = config
            .ple_layer
            .filter(|layer| *layer < weights.layers.len())
            .map(|layer| PleRuntime {
                layer,
                multipliers: (0..NGRAM_HEADS)
                    .map(|head| multipliers(&config, head / config.heads_per_ngram + 2))
                    .collect(),
                history: [config.eos; 3],
                segment: 0,
            });
        Ok(Self {
            weights,
            device,
            config,
            pool,
            steps,
            pipelines,
            temps,
            layers,
            ple,
            position: 0,
            context,
            mean_encode: 0.0,
            mean_wait: 0.0,
            mean_gpu: 0.0,
            mask: 0,
            filter: None,
        })
    }

    /// Clears every recurrent state and the KV cache.
    pub fn reset(&mut self) {
        self.position = 0;
        for layer in &self.layers {
            self.pool[layer.conv_state].as_mut_slice().fill(0);
            self.pool[layer.gdn_state].as_mut_slice().fill(0);
            self.pool[layer.ple_state].as_mut_slice().fill(0);
        }
        if let Some(ple) = self.ple.as_mut() {
            ple.history = [self.config.eos; 3];
            ple.segment = 0;
        }
    }

    /// Restricts execution to one dispatch kind for profiling: 0 all, 1 gemv, 2 elementwise.
    pub fn set_mask(&mut self, mask: u32) {
        self.mask = mask;
    }

    /// Restricts execution to one pipeline name, for profiling.
    pub fn set_filter(&mut self, filter: Option<&'static str>) {
        self.filter = filter;
    }

    /// Every distinct pipeline name in the plan, with its dispatch count.
    #[must_use]
    pub fn names(&self) -> Vec<(&'static str, usize)> {
        let mut names: Vec<(&'static str, usize)> = Vec::new();
        for step in &self.steps {
            match names.iter_mut().find(|(name, _)| *name == step.name) {
                Some((_, count)) => *count += 1,
                None => names.push((step.name, 1)),
            }
        }
        names
    }

    /// Number of GEMV and elementwise dispatches in the plan.
    #[must_use]
    pub fn step_counts(&self) -> (usize, usize) {
        let gemv = self.steps.iter().filter(|step| step.gemv).count();
        (gemv, self.steps.len() - gemv)
    }

    /// Tokens decoded so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Context this cache can hold.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }

    /// Reads one scratch buffer by name, for debugging.
    #[must_use]
    pub fn read(&self, name: &str) -> Option<Vec<f32>> {
        let index = match name {
            "hidden" => self.temps.hidden,
            "normed" => self.temps.normed,
            "down" => self.temps.down,
            "up" => self.temps.up,
            "mixed" => self.temps.mixed,
            "inject" => self.temps.inject,
            "routed" => self.temps.routed,
            "act" => self.temps.act,
            "sub" => self.temps.sub,
            "qkv" => self.temps.qkv,
            "conv_out" => self.temps.conv_out,
            "q2" => self.temps.q2,
            "k2" => self.temps.k2,
            "delta" => self.temps.delta,
            "z" => self.temps.z,
            "a" => self.temps.a,
            "b" => self.temps.b,
            "gated" => self.temps.gated,
            "merged" => self.temps.merged,
            "emb" => self.temps.emb,
            "ple_key" => self.temps.ple_key,
            "ple_gated" => self.temps.ple_gated,
            "logits" => self.temps.logits,
            _ => return None,
        };
        let bytes = self.pool[index].as_slice();
        Some(
            bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        )
    }

    /// Encode, wait and GPU time per token, in seconds, smoothed.
    #[must_use]
    pub fn timing(&self) -> (f64, f64, f64) {
        (self.mean_encode, self.mean_wait, self.mean_gpu)
    }

    /// Bytes the persistent decode buffers occupy.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.pool.iter().map(Buffer::len).sum()
    }

    /// Runs one token through the whole graph and returns the logits.
    ///
    /// # Errors
    /// Returns a typed error when the token is out of range, the context is
    /// full, or the GPU reports a failure.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let config = self.config.clone();
        if token as usize >= config.vocab {
            return Err(Qwen4Error::Config(format!(
                "token {token} outside vocabulary {}",
                config.vocab
            )));
        }
        if self.position >= self.context {
            return Err(Qwen4Error::Config(format!(
                "context {} reached limit {}",
                self.position, self.context
            )));
        }
        let row = self.weights.embed.row(token as usize)?;
        let hidden = self.temps.hidden;
        let mut bytes = Vec::with_capacity(config.hc_width() * 4);
        for _ in 0..config.hc {
            for value in &row {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.pool[hidden].as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
        if self.ple.is_some() {
            self.embed_ple(token)?;
        }
        let offset = self.position as u32;
        self.pool[self.temps.position].as_mut_slice()[..4].copy_from_slice(&offset.to_le_bytes());
        self.pool[self.temps.length].as_mut_slice()[..4]
            .copy_from_slice(&(offset + 1).to_le_bytes());
        let queue = self.device.cached_queue()?;
        // Two buffers, so the GPU wakes and runs the first chunk while the rest is encoded.
        let head = queue.command_buffer()?;
        let command = queue.command_buffer()?;
        let split = SPLIT_STEPS.min(self.steps.len());
        let encode_start = std::time::Instant::now();
        {
            let encoder = head.compute()?;
            self.encode_steps(&encoder, &self.steps[..split])?;
        }
        head.commit();
        {
            let encoder = command.compute()?;
            self.encode_steps(&encoder, &self.steps[split..])?;
        }
        let encode = encode_start.elapsed().as_secs_f64();
        let wait_start = std::time::Instant::now();
        command.commit();
        command.wait_until_completed();
        let wait = wait_start.elapsed().as_secs_f64();
        command.check()?;
        head.check()?;
        let gpu = head.gpu_seconds() + command.gpu_seconds();
        self.mean_encode = encode;
        self.mean_wait = wait;
        self.mean_gpu = gpu;
        self.position += 1;
        let bytes = self.pool[self.temps.logits].as_slice();
        let logits = bytes[..config.vocab * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        Ok(logits)
    }

    /// Encodes one run of steps, honouring the profiling mask and filter.
    fn encode_steps(&self, encoder: &ComputeEncoder<'_>, steps: &[Step]) -> Result<()> {
        for step in steps {
            if (self.mask == 1 && !step.gemv) || (self.mask == 2 && step.gemv) {
                continue;
            }
            if let Some(filter) = self.filter {
                if step.name != filter {
                    continue;
                }
            }
            encoder.set_pipeline(&self.pipelines[step.pipeline]);
            encoder.set_buffers(&self.pool, &step.binds)?;
            if step.exact {
                encoder.dispatch_threads(step.grid, step.threads);
            } else {
                encoder.dispatch(step.grid, step.threads);
            }
        }
        Ok(())
    }

    /// Gathers the PLE n-gram rows for this token and writes them to the GPU.
    fn embed_ple(&mut self, token: u32) -> Result<()> {
        let config = self.config.clone();
        let ple = self
            .ple
            .as_mut()
            .ok_or_else(|| Qwen4Error::Config("no ple layer".into()))?;
        let weights = &self.weights.layers[ple.layer]
            .ple
            .as_ref()
            .ok_or_else(|| Qwen4Error::Tensor("ple".into()))?;
        let mut shifted = [config.eos; 4];
        shifted[0] = token;
        shifted[1] = ple.history[0];
        if ple.segment >= 1 {
            shifted[2] = ple.history[1];
        }
        if ple.segment >= 2 {
            shifted[3] = ple.history[2];
        }
        let mut embedding = vec![0.0f32; config.ple_embed];
        for head in 0..NGRAM_HEADS {
            let ngram = head / config.heads_per_ngram + 2;
            let mults = &ple.multipliers[head];
            let mut mixed = 0u64;
            for shift in 0..ngram {
                mixed ^= u64::from(shifted[shift]).wrapping_mul(mults[shift]);
            }
            let id = (mixed % weights.tables[head].vocab as u64) as usize;
            let row = weights.tables[head].rows.row(id)?;
            let base = head * (config.ple_embed / NGRAM_HEADS);
            embedding[base..base + row.len()].copy_from_slice(&row);
        }
        ple.history[2] = ple.history[1];
        ple.history[1] = ple.history[0];
        ple.history[0] = token;
        ple.segment = if token == config.eos {
            0
        } else {
            (ple.segment + 1).min(3)
        };
        let bytes: Vec<u8> = embedding
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let target = self.temps.emb;
        self.pool[target].as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
        let target = self.temps.emb_h;
        let half = oxide_ops::half::encode(&embedding);
        self.pool[target].as_mut_slice()[..half.len()].copy_from_slice(&half);
        Ok(())
    }
}

/// Hyper-connection mixer: norm, low-rank down, gate, up, mean over copies.
fn plan_hyper(
    builder: &mut Builder<'_>,
    weights: &HyperWeights,
    temps: &Temps,
    norm: usize,
    eps: u32,
    inject: bool,
    fold: Option<usize>,
) -> Result<()> {
    let hidden = temps.hidden;
    let mut binds = vec![
        (hidden, 0, 0),
        (norm, 1, 0),
        (temps.normed, 2, 0),
        (temps.normed_h, 3, 0),
    ];
    // A branch output lands in `fold`, so the norm folds it into the residual.
    if fold.is_some() {
        binds.push((temps.sub, 4, 0));
        binds.push((temps.inject, 6, 0));
    }
    let do_add = u32::from(fold.is_some());
    builder.emit(
        "q4_rmsnorm",
        Some(7),
        &[2048, eps, 1, 0, do_add, 4],
        binds,
        [4, 1, 1],
        [256, 1, 1],
        false,
    )?;
    let rows: usize = if inject { 260 } else { 256 };
    let down = &weights.down;
    let packed = builder.weight(&down.packed);
    let scales = builder.weight(&down.scales);
    let biases = builder.weight(&down.biases);
    builder.emit(
        "q4_hyper_down",
        Some(6),
        &[down.cols as u32, down.group as u32, rows as u32, 256, 4],
        vec![
            (packed, 0, down.packed_offset),
            (scales, 1, down.scales_offset),
            (biases, 2, down.biases_offset),
            (temps.normed, 3, 0),
            (temps.up, 4, 0),
            (temps.inject, 5, 0),
        ],
        [rows.div_ceil(2), 1, 1],
        [256, 1, 1],
        false,
    )?;
    let up = &weights.up;
    let up_packed = builder.weight(&up.packed);
    let up_scales = builder.weight(&up.scales);
    let up_biases = builder.weight(&up.biases);
    builder.emit(
        "q4_hyper_up_mix",
        Some(7),
        &[up.cols as u32, up.group as u32, 2048, 4],
        vec![
            (up_packed, 0, up.packed_offset),
            (up_scales, 1, up.scales_offset),
            (up_biases, 2, up.biases_offset),
            (temps.up, 3, 0),
            (temps.normed, 4, 0),
            (temps.mixed, 5, 0),
            (temps.mixed_h, 6, 0),
        ],
        [2048 / 32, 1, 1],
        [512, 1, 1],
        false,
    )
}

/// Gated `DeltaNet` branch.
#[allow(clippy::too_many_arguments)]
fn plan_gdn(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::GdnWeights,
    temps: &Temps,
    state: &LayerBuf,
    eps: u32,
    scale_q: u32,
    one: u32,
) -> Result<()> {
    let conv_dim = config.gdn_conv_dim();
    let value_dim = config.gdn_value();
    let key_dim = config.gdn_key();
    let norm = builder.upload_f32(&weights.norm)?;
    let conv = builder.upload_f32(&weights.conv)?;
    let a_log = builder.upload_f32(&weights.a_log)?;
    let dt_bias = builder.upload_f32(&weights.dt_bias)?;
    builder.gemv_batch(
        temps.mixed,
        &[
            (&weights.in_qkv, temps.qkv, 0, conv_dim),
            (&weights.in_z, temps.z, 0, value_dim),
            (&weights.in_a, temps.a, 0, config.gdn_value_heads),
            (&weights.in_b, temps.b, 0, config.gdn_value_heads),
        ],
    )?;
    // Conv, silu and both l2 norms in one pass, one threadgroup per head row.
    builder.emit(
        "q4_gdn_conv_norm",
        Some(7),
        &[
            conv_dim as u32,
            config.gdn_conv as u32,
            (config.gdn_conv - 1) as u32,
            config.gdn_key_dim as u32,
            config.gdn_key_heads as u32,
            config.gdn_value_heads as u32,
            scale_q,
            one,
        ],
        vec![
            (temps.qkv, 0, 0),
            (conv, 1, 0),
            (state.conv_state, 2, 0),
            (temps.conv_out, 3, 0),
            (temps.q2, 4, 0),
            (temps.k2, 5, 0),
        ],
        [config.gdn_key_heads * 2 + config.gdn_value_heads, 1, 1],
        [config.gdn_key_dim, 1, 1],
        false,
    )?;
    builder.emit(
        "q4_gdn_delta",
        Some(9),
        &[
            config.gdn_key_dim as u32,
            config.gdn_value_dim as u32,
            (config.gdn_value_heads / config.gdn_key_heads) as u32,
        ],
        vec![
            (temps.q2, 0, 0),
            (temps.k2, 1, 0),
            (temps.conv_out, 2, 2 * key_dim * 4),
            (temps.a, 3, 0),
            (temps.b, 4, 0),
            (a_log, 5, 0),
            (dt_bias, 6, 0),
            (state.gdn_state, 7, 0),
            (temps.delta, 8, 0),
        ],
        [config.gdn_value_heads, 1, 1],
        [config.gdn_value_dim * 4, 1, 1],
        false,
    )?;
    builder.emit(
        "q4_gated_norm",
        Some(7),
        &[config.gdn_value_dim as u32, eps],
        vec![
            (temps.delta, 0, 0),
            (temps.z, 1, 0),
            (norm, 2, 0),
            (temps.gated, 3, 0),
            (temps.gated_h, 4, 0),
        ],
        [config.gdn_value_heads, 1, 1],
        [config.gdn_value_dim, 1, 1],
        false,
    )?;
    builder.gemv(&weights.out_proj, temps.gated, temps.sub, 0, config.hidden)
}

/// Full-attention branch, short-context path only.
fn plan_attn(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::AttnWeights,
    temps: &Temps,
    state: &LayerBuf,
    rotary: usize,
    theta: u32,
) -> Result<()> {
    let head_dim = config.head_dim;
    let kv_dim = config.kv_heads * head_dim;
    let q_norm = builder.upload_f32(&weights.q_norm)?;
    let k_norm = builder.upload_f32(&weights.k_norm)?;
    builder.gemv_batch(
        temps.mixed,
        &[
            (&weights.q, temps.q, 0, config.heads * head_dim * 2),
            (&weights.k, temps.k, 0, kv_dim),
            (&weights.v, temps.v, 0, kv_dim),
        ],
    )?;
    builder.emit(
        "q4_attn_qkv",
        Some(8),
        &[
            head_dim as u32,
            rotary as u32,
            theta,
            kv_dim as u32,
            config.heads as u32,
        ],
        vec![
            (temps.q, 0, 0),
            (q_norm, 1, 0),
            (temps.qn, 2, 0),
            (temps.k, 3, 0),
            (temps.v, 4, 0),
            (k_norm, 5, 0),
            (state.keys, 6, 0),
            (state.values, 7, 0),
            (temps.position, 9, 0),
        ],
        [config.heads + config.kv_heads, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "q4_attn_decode",
        Some(6),
        &[
            head_dim as u32,
            config.heads as u32,
            config.kv_heads as u32,
            kv_dim as u32,
        ],
        vec![
            (temps.qn, 0, 0),
            (temps.q, 1, 0),
            (state.keys, 2, 0),
            (state.values, 3, 0),
            (temps.merged, 4, 0),
            (temps.merged_h, 5, 0),
            (temps.length, 7, 0),
        ],
        [config.heads, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.gemv(&weights.o, temps.merged, temps.sub, 0, config.hidden)
}

/// Router, shared expert and the eight routed experts.
fn plan_moe(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::MoeWeights,
    temps: &Temps,
    state: &LayerBuf,
) -> Result<()> {
    let inter = config.moe_intermediate;
    let hidden = config.hidden;
    let scalar = &weights.shared_gate_scalar;
    let scalar_packed = builder.weight(&scalar.packed);
    let scalar_scales = builder.weight(&scalar.scales);
    let scalar_biases = builder.weight(&scalar.biases);
    builder.emit(
        "q4_router_gemv",
        Some(3),
        &[hidden as u32, config.experts as u32, config.group as u32],
        vec![
            (state.router, 0, 0),
            (temps.mixed, 1, 0),
            (temps.router_logits, 2, 0),
            (scalar_packed, 4, scalar.packed_offset),
            (scalar_scales, 5, scalar.scales_offset),
            (scalar_biases, 6, scalar.biases_offset),
            (temps.shared_logit, 7, 0),
        ],
        [config.experts.div_ceil(4) + 1, 1, 1],
        [128, 1, 1],
        false,
    )?;
    let gate = &weights.experts_gate[0];
    let up = &weights.experts_up[0];
    let named = [
        builder.weight(&gate.packed),
        builder.weight(&gate.scales),
        builder.weight(&gate.biases),
        builder.weight(&up.packed),
        builder.weight(&up.scales),
        builder.weight(&up.biases),
        builder.weight(&weights.shared_gate.packed),
        builder.weight(&weights.shared_gate.scales),
        builder.weight(&weights.shared_gate.biases),
        builder.weight(&weights.shared_up.packed),
        builder.weight(&weights.shared_up.scales),
        builder.weight(&weights.shared_up.biases),
    ];
    builder.emit(
        "q4_moe_gateup_act",
        Some(8),
        &[
            inter as u32,
            hidden as u32,
            config.group as u32,
            inter as u32,
            config.top_k as u32,
            config.experts as u32,
        ],
        vec![
            (named[0], 0, gate.packed_offset),
            (named[1], 1, gate.scales_offset),
            (named[2], 2, gate.biases_offset),
            (named[3], 3, up.packed_offset),
            (named[4], 4, up.scales_offset),
            (named[5], 5, up.biases_offset),
            (temps.mixed, 6, 0),
            (temps.act, 7, 0),
            (temps.chosen, 9, 0),
            (named[6], 10, weights.shared_gate.packed_offset),
            (named[7], 11, weights.shared_gate.scales_offset),
            (named[8], 12, weights.shared_gate.biases_offset),
            (named[9], 13, weights.shared_up.packed_offset),
            (named[10], 14, weights.shared_up.scales_offset),
            (named[11], 15, weights.shared_up.biases_offset),
            (temps.router_logits, 16, 0),
            (temps.shared_logit, 17, 0),
            (temps.weights, 18, 0),
            (temps.shared_scale, 19, 0),
        ],
        [(config.top_k + 1) * (inter / 4), 1, 1],
        [128, 1, 1],
        false,
    )?;
    let down = &weights.experts_down[0];
    let shared_down = &weights.shared_down;
    let packed = builder.weight(&down.packed);
    let scales = builder.weight(&down.scales);
    let biases = builder.weight(&down.biases);
    let shared_packed = builder.weight(&shared_down.packed);
    let shared_scales = builder.weight(&shared_down.scales);
    let shared_biases = builder.weight(&shared_down.biases);
    builder.emit(
        "q4_moe_down",
        Some(7),
        &[
            hidden as u32,
            inter as u32,
            config.group as u32,
            inter as u32,
            config.top_k as u32,
            config.hc as u32,
        ],
        vec![
            (packed, 0, down.packed_offset),
            (scales, 1, down.scales_offset),
            (biases, 2, down.biases_offset),
            (temps.act, 3, 0),
            (temps.chosen, 4, 0),
            (temps.weights, 5, 0),
            (temps.routed, 6, 0),
            (shared_packed, 8, shared_down.packed_offset),
            (shared_scales, 9, shared_down.scales_offset),
            (shared_biases, 10, shared_down.biases_offset),
            (temps.shared_scale, 11, 0),
            (temps.hidden, 12, 0),
            (temps.inject, 13, 0),
        ],
        [hidden.div_ceil(4), 1, 1],
        [128, 1, 1],
        false,
    )
}

/// PLE projections and the gated convolution.
fn plan_ple(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::PleWeights,
    temps: &Temps,
    state: &LayerBuf,
    eps: u32,
) -> Result<()> {
    let width = config.hidden;
    let norm_key = builder.upload_f32(&weights.norm_key)?;
    let norm_query = builder.upload_f32(&weights.norm_query)?;
    let norm_conv = builder.upload_f32(&weights.norm_conv)?;
    let conv = builder.upload_f32(&weights.conv)?;
    builder.gemv_batch(
        temps.emb,
        &[
            (&weights.key, temps.ple_key, 0, config.hc_width()),
            (&weights.value, temps.ple_value, 0, config.ple_embed),
        ],
    )?;
    builder.emit(
        "q4_ple_gate",
        Some(7),
        &[width as u32, eps],
        vec![
            (temps.ple_key, 0, 0),
            (temps.hidden, 1, 0),
            (norm_key, 2, 0),
            (norm_query, 3, 0),
            (temps.ple_value, 4, 0),
            (temps.ple_gated, 5, 0),
            (temps.ple_gated_h, 6, 0),
            (temps.ple_rms, 8, 0),
        ],
        [config.hc, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "q4_ple_conv",
        Some(7),
        &[
            config.hc_width() as u32,
            width as u32,
            4,
            config.ngram_size as u32,
            (3 * config.ngram_size) as u32,
        ],
        vec![
            (temps.ple_gated, 0, 0),
            (temps.ple_rms, 1, 0),
            (norm_conv, 2, 0),
            (conv, 3, 0),
            (state.ple_state, 4, 0),
            (temps.hidden, 5, 0),
        ],
        [config.hc_width().div_ceil(256), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Odd n-gram multipliers derived from splitmix64, same as the reference.
fn multipliers(config: &Qwen4Config, ngram: usize) -> Vec<u64> {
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

impl std::fmt::Debug for Qwen4Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Gpu")
            .field("steps", &self.steps.len())
            .field("context", &self.context)
            .field("position", &self.position)
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}
