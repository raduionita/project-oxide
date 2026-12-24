//! Qwen4 decode on the GPU: one submission per token, split across two buffers.
//!
//! Every projection, norm, recurrence and routing step is encoded once at load
//! time as a fixed dispatch list, and each token replays that list against
//! persistent buffers. The host touches the checkpoint only to look up the
//! embedding row and the PLE n-gram rows. The first chunk is committed before
//! the rest is encoded, so the GPU runs while the CPU is still binding steps.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use oxide_io::{SlabIndex, SlabReader};
use oxide_metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeEncoder, ComputePipeline, Device, Library,
    SharedEvent,
};
use oxide_ops::quant_kernels::{GpuAffine, shader_library};

use crate::expert::{ExpertCache, ExpertPredictor};
use crate::qwen4::{
    DenseFill, DenseSlot, HyperWeights, Qwen4Config, Qwen4Error, Qwen4Weights, Result,
};
use crate::spill::{SpillStore, kv_key};

mod batch;

const NGRAM_HEADS: usize = 16;
/// Host cache budget for streamed expert regions.
const HOST_CACHE_BYTES: usize = 640 << 20;
/// Context the KV cache is sized for; the policy in `qwen4` picks it.
const CTX_LIMIT: usize = crate::qwen4::MAX_CONTEXT;

/// One encoded dispatch: pipeline, buffer bindings, grid.
/// Steps encoded into the first command buffer, which runs while the rest is encoded.
const SPLIT_STEPS: usize = 40;
/// Tokens one layer-major prefill chunk can hold.
const PREFILL_CHUNK: usize = 128;

/// Fixed prefill row classes: small odd classes, then 32-row steps to 2048.
fn prefill_row_class(rows: usize) -> usize {
    if std::env::var_os("OXIDE_PREFILL_ROWS_EXACT").is_some() {
        return rows;
    }
    if rows >= PREFILL_BATCH {
        return PREFILL_BATCH;
    }
    if rows > 256 {
        return rows;
    }
    for class in [1usize, 3, 9, 17, 25, 33, 49, 65] {
        if rows <= class {
            return class;
        }
    }
    rows.div_ceil(32) * 32
}

/// Rows one batched prefill plan covers.
pub(crate) const PREFILL_BATCH: usize = 4096;
/// Bytes per KV cache element: half-precision storage.
pub(crate) const KV_ELEMENT_BYTES: usize = 2;
/// Bytes per pooled QSA indexer key: half-precision storage.
const QSA_KEY_ELEMENT_BYTES: usize = 2;
/// Fixed split count for QSA tree verify attention, enough for every selected block.
const TREE_VERIFY_CHUNKS: usize = 32;
const TREE_VERIFY_CHUNKS_SHORT: usize = 16;

/// Chunk count whose per-chunk key cap covers every row of a tree at `position`.
fn tree_verify_chunks(config: &Qwen4Config, position: usize, depths: &[u16]) -> usize {
    let max_depth = depths.iter().copied().max().unwrap_or(0) as usize;
    let ratio = config.qsa_ratio.max(1);
    let avail = (position + max_depth + 1 + ratio - 1) / ratio;
    let blocks = avail.min(config.qsa_top_blocks()) + 2;
    let per_chunk = (72 / ratio).max(1);
    let needed = blocks.div_ceil(per_chunk);
    if needed <= TREE_VERIFY_CHUNKS_SHORT {
        TREE_VERIFY_CHUNKS_SHORT
    } else {
        TREE_VERIFY_CHUNKS
    }
}
/// Values per int8 quantization block in cached GDN state.
const GDN_STATE_BLOCK: usize = 32;

fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

fn bf16_from_bits(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn gdn_compress_states() -> bool {
    static COMPRESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COMPRESS.get_or_init(|| std::env::var_os("OXIDE_COMPRESS_STATE").is_some())
}

fn gdn_compressed_len(len: usize) -> usize {
    if len >= 128 && len / 4 % GDN_STATE_BLOCK == 0 {
        let values = len / 4;
        values + (values / GDN_STATE_BLOCK) * 2
    } else {
        len
    }
}

fn gdn_stored_len(len: usize) -> usize {
    if gdn_compress_states() {
        gdn_compressed_len(len)
    } else {
        len
    }
}

fn encode_gdn_section(src: &[u8]) -> Vec<u8> {
    let values = src.len() / 4;
    let blocks = values / GDN_STATE_BLOCK;
    if blocks == 0 {
        return src.to_vec();
    }
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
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
                let mut codes = Vec::with_capacity((last - first) * GDN_STATE_BLOCK);
                let mut scales = Vec::with_capacity((last - first) * 2);
                let mut vals = [0.0f32; GDN_STATE_BLOCK];
                for block in first..last {
                    let base = block * GDN_STATE_BLOCK * 4;
                    let mut max_abs = 0.0f32;
                    let mut bad = false;
                    for (slot, value) in vals.iter_mut().enumerate() {
                        let at = base + slot * 4;
                        let v =
                            f32::from_le_bytes([src[at], src[at + 1], src[at + 2], src[at + 3]]);
                        *value = v;
                        if v.is_finite() {
                            max_abs = max_abs.max(v.abs());
                        } else {
                            bad = true;
                        }
                    }
                    if bad {
                        scales.extend_from_slice(&0x7fc0u16.to_le_bytes());
                        codes.extend(std::iter::repeat_n(0u8, GDN_STATE_BLOCK));
                    } else {
                        let scale = max_abs / 127.0;
                        scales.extend_from_slice(&bf16_bits(scale).to_le_bytes());
                        if scale > 0.0 {
                            let inv = 1.0 / scale;
                            for value in vals {
                                let q = (value * inv).round().clamp(-127.0, 127.0) as i8;
                                codes.push(q as u8);
                            }
                        } else {
                            codes.extend(std::iter::repeat_n(0u8, GDN_STATE_BLOCK));
                        }
                    }
                }
                (codes, scales)
            }));
        }
        let mut chunks = Vec::with_capacity(workers);
        for handle in handles {
            chunks.push(handle.join().unwrap_or_else(|_| (Vec::new(), Vec::new())));
        }
        chunks
    });
    let mut out = Vec::with_capacity(values + blocks * 2);
    for (codes, _) in &encoded {
        out.extend_from_slice(codes);
    }
    for (_, scales) in &encoded {
        out.extend_from_slice(scales);
    }
    out
}

fn decode_gdn_section(src: &[u8], out: &mut [u8]) -> Result<()> {
    let values = out.len() / 4;
    let blocks = values / GDN_STATE_BLOCK;
    if src.len() != values + blocks * 2 || out.len() != values * 4 {
        return Err(Qwen4Error::Config(
            "compressed GDN state has the wrong length".into(),
        ));
    }
    let (codes, scales) = src.split_at(values);
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(1, 16)
        .min(blocks.max(1));
    let per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (block_index, (out_chunk, code_chunk)) in out
            .chunks_mut(per * GDN_STATE_BLOCK * 4)
            .zip(codes.chunks(per * GDN_STATE_BLOCK))
            .enumerate()
        {
            let scale_start = block_index * per * 2;
            let scale_end = (scale_start + per * 2).min(scales.len());
            let scale_chunk = &scales[scale_start..scale_end];
            handles.push(scope.spawn(move || {
                let blocks_here = out_chunk.len() / (GDN_STATE_BLOCK * 4);
                for block in 0..blocks_here {
                    let scale = bf16_from_bits(u16::from_le_bytes([
                        scale_chunk[block * 2],
                        scale_chunk[block * 2 + 1],
                    ]));
                    for slot in 0..GDN_STATE_BLOCK {
                        let code = code_chunk[block * GDN_STATE_BLOCK + slot] as i8 as f32;
                        let value = code * scale;
                        let at = (block * GDN_STATE_BLOCK + slot) * 4;
                        out_chunk[at..at + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    Ok(())
}

/// How a streamed forward uses the host cache and slot arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// Prompt tokens read straight into slots and leave the host cache cold.
    Prompt,
    /// Decode admits expert bytes to the host cache and keeps resident slots.
    Decode,
}

struct RegionUploader<'a> {
    cache: &'a mut ExpertCache,
    index: &'a SlabIndex,
    reader: &'a SlabReader,
    experts: usize,
    layer: u16,
    source: u16,
    direct: bool,
}

/// Resolves one expert's slice of a stacked tensor to a payload span.
fn expert_span(
    index: &SlabIndex,
    experts: usize,
    name: &str,
    source: usize,
) -> Result<(u64, usize)> {
    let tensor = index
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| Qwen4Error::Tensor(name.to_owned()))?;
    let experts = experts as u64;
    if tensor.len % experts != 0 {
        return Err(Qwen4Error::Shape {
            name: name.to_owned(),
            reason: format!(
                "{} bytes do not split across {} experts",
                tensor.len, experts
            ),
        });
    }
    let span = usize::try_from(tensor.len / experts).map_err(|_| Qwen4Error::Shape {
        name: name.to_owned(),
        reason: "expert span does not fit usize".to_owned(),
    })?;
    Ok((tensor.offset + source as u64 * span as u64, span))
}

impl RegionUploader<'_> {
    /// Loads one region into host memory, through the cache unless it is a prompt read.
    fn load(&mut self, name: &str, region: u8) -> Result<Vec<u8>> {
        let (start, span) = expert_span(self.index, self.experts, name, usize::from(self.source))?;
        // A prompt read skips the cache so one-shot experts do not evict hot decode ones.
        if self.direct {
            return Ok(self.reader.read(start, span as u64)?);
        }
        self.cache
            .load_region(
                self.reader,
                self.layer,
                self.source,
                region,
                start,
                span as u64,
            )
            .map_err(Qwen4Error::from)
    }

    fn copy(&mut self, name: &str, region: u8, buffer: &Buffer, offset: usize) -> Result<usize> {
        // Source bytes land unchanged; kernels decode BF16 side channels directly.
        let bytes = self.load(name, region)?;
        let span = bytes.len();
        let end = offset + span;
        let mut buffer = buffer.clone();
        let target = buffer.as_mut_slice();
        if end > target.len() {
            return Err(Qwen4Error::Shape {
                name: name.to_owned(),
                reason: format!("slot region {offset}..{end} overruns {}", target.len()),
            });
        }
        target[offset..end].copy_from_slice(&bytes);
        Ok(span)
    }
}

/// One staging region that still has to land in its arena slot.
struct DenseWrite {
    role: u8,
    at: usize,
    len: usize,
}

/// Bytes a page-aligned read actually pulls for one span.
fn aligned_span(start: u64, span: u64) -> u64 {
    const PAGE: u64 = 4096;
    let begin = start / PAGE * PAGE;
    let end = (start + span).div_ceil(PAGE) * PAGE;
    end - begin
}

/// Reads one dense group into its staging slot and lists the blits that follow.
fn fill_dense(
    dense: &mut DenseRuntime,
    group: usize,
    reader: &SlabReader,
) -> Result<(usize, Vec<DenseWrite>)> {
    let Some(fills) = dense.groups.get(group) else {
        return Err(Qwen4Error::Config(format!("no dense group {group}")));
    };
    if fills.is_empty() || dense.slots.is_empty() {
        return Ok((0, Vec::new()));
    }
    let ring = group % dense.slots.len();
    let budget = reader.budget().max(1);
    // One tensor can be bigger than the budget, so split fills into bounded chunks.
    let chunk = budget.saturating_sub(3 * 4096).max(4096);
    let mut requests = Vec::new();
    for fill in fills {
        let mut offset = 0u64;
        while offset < fill.span {
            let span = (fill.span - offset).min(chunk);
            requests.push((
                fill.start + offset,
                span,
                fill.at + offset as usize,
                fill.role,
            ));
            offset += span;
        }
    }
    let mut bytes = 0;
    let mut writes: Vec<DenseWrite> = Vec::new();
    let mut start = 0;
    while start < requests.len() {
        // Pack reads into waves that fit the budget, same as expert prefetch.
        let mut end = start;
        let mut wave = 0u64;
        while end < requests.len() {
            let next = wave.saturating_add(aligned_span(requests[end].0, requests[end].1));
            if end > start && next > budget {
                break;
            }
            wave = next;
            end += 1;
        }
        let spans = requests[start..end]
            .iter()
            .map(|request| (request.0, request.1))
            .collect::<Vec<_>>();
        let rows = reader.read_batch(&spans)?;
        for (request, row) in requests[start..end].iter().zip(rows) {
            bytes += row.len();
            let role = request.3;
            let target = match role {
                0 => &mut dense.staging[ring].packed,
                1 => &mut dense.staging[ring].scales,
                2 => &mut dense.staging[ring].biases,
                _ => return Err(Qwen4Error::Config(format!("dense role {role}"))),
            };
            // Side channels keep their source BF16 bytes on the way into the slot.
            let stop = request.2 + row.len();
            if stop > target.len() {
                return Err(Qwen4Error::Shape {
                    name: format!("dense group {group}"),
                    reason: format!("staging holds {} bytes, write needs {stop}", target.len()),
                });
            }
            target.as_mut_slice()[request.2..stop].copy_from_slice(&row);
            // Contiguous pieces merge so a tiny read budget does not explode the blit count.
            if let Some(last) = writes.last_mut() {
                if last.role == role && last.at + last.len == request.2 {
                    last.len += row.len();
                    continue;
                }
            }
            writes.push(DenseWrite {
                role,
                at: request.2,
                len: row.len(),
            });
        }
        start = end;
    }
    Ok((bytes, writes))
}

/// Splits a routed set into resident slots and (expert, victim slot) uploads.
fn assign_slots(
    held: &[Option<u16>],
    last: &[u64],
    chosen: &[usize],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut kept = Vec::new();
    let mut needed = Vec::new();
    // An expert already in a slot costs nothing; the rest need an upload.
    for &expert in chosen {
        match held
            .iter()
            .position(|occupant| *occupant == Some(expert as u16))
        {
            Some(slot) => kept.push(slot),
            None => needed.push(expert),
        }
    }
    // Every other slot is a victim; evict the least recently touched first.
    let mut victims = (0..held.len())
        .filter(|slot| !kept.contains(slot))
        .collect::<Vec<_>>();
    victims.sort_by_key(|slot| last[*slot]);
    (kept, needed.into_iter().zip(victims).collect())
}

fn top_k_experts(bytes: &[u8], experts: usize, top_k: usize) -> Vec<usize> {
    let mut ids = (0..experts).collect::<Vec<_>>();
    ids.sort_by(|&left, &right| {
        let value = |index: usize| {
            let start = index * 4;
            f32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ])
        };
        value(right).total_cmp(&value(left)).then(left.cmp(&right))
    });
    ids.truncate(top_k);
    ids
}

/// Greedy contiguous split so each prefill group's expert union fits the arena.
fn union_groups(chosen: &[Vec<usize>], slots: usize) -> Result<Vec<Range<usize>>> {
    if slots == 0 {
        return Err(Qwen4Error::Config("prefill needs expert slots".into()));
    }
    let mut groups = Vec::new();
    let mut start = 0;
    while start < chosen.len() {
        let mut union: Vec<usize> = Vec::new();
        let mut end = start;
        while end < chosen.len() {
            let mut next = union.clone();
            for &expert in &chosen[end] {
                if !next.contains(&expert) {
                    next.push(expert);
                }
            }
            // A single token that cannot fit fails before any work is staged.
            if next.len() > slots {
                break;
            }
            union = next;
            end += 1;
        }
        if end == start {
            return Err(Qwen4Error::Config(format!(
                "a token routes {} experts into {slots} slots",
                chosen[start].len()
            )));
        }
        groups.push(start..end);
        start = end;
    }
    Ok(groups)
}

fn encode_slots(slots: &[u32]) -> Vec<u8> {
    slots.iter().flat_map(|slot| slot.to_le_bytes()).collect()
}

fn decode_slots(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[derive(Clone)]
struct Step {
    pipeline: usize,
    name: &'static str,
    gemv: bool,
    binds: Vec<(usize, usize, usize)>,
    grid: [usize; 3],
    threads: [usize; 3],
    exact: bool,
    tgmem: usize,
    indirect: Option<(usize, usize)>,
}

/// Persistent buffers owned by the decode path.
#[derive(Clone)]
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
    lora_t: usize,
    router_logits: usize,
    chosen: usize,
    slot_tables: Vec<usize>,
    weights: usize,
    shared_logit: usize,
    shared_scale: usize,
    act: usize,
    routed: usize,
    emb: usize,
    ple_key: usize,
    ple_value: usize,
    ple_gated: usize,
    ple_rms: usize,
    logits: usize,
    position: usize,
    length: usize,
    // Single-token QSA scratch; the key and open-ring state lives per layer.
    idx_qk: usize,
    idx_q: usize,
    idx_scores: usize,
    idx_bitmap: usize,
    idx_words: usize,
    idx_partial_out: usize,
    idx_partial_stats: usize,
    // Copied attention inputs for draft layers, in tap order.
    taps: usize,
}

/// Per-layer state that must survive across tokens.
struct LayerBuf {
    conv_state: usize,
    conv_state_off: usize,
    conv_state_len: usize,
    gdn_state: usize,
    gdn_state_off: usize,
    gdn_state_len: usize,
    keys: usize,
    values: usize,
    // Absolute four-token block keys for the QSA indexer, zero when unused.
    qsa_keys: usize,
    // Indexer keys of the tokens waiting for their block to complete.
    qsa_open: usize,
    ple_state: usize,
    router: usize,
    // Device-side copies of the recurrent states, for a verify rollback.
    qsa_open_snap: usize,
    conv_snap: usize,
    gdn_snap: usize,
    ple_snap: usize,
}

/// PLE history, kept on the host because it is 16 random row reads.
struct PleRuntime {
    layer: usize,
    multipliers: Vec<Vec<u64>>,
    history: [u32; 3],
    segment: u32,
    // Scratch reused across tokens, so gathering the rows allocates nothing.
    embedding: Vec<f32>,
    row: Vec<f32>,
}

/// Dense layer groups refilled from the slab each token.
struct DenseRuntime {
    groups: Vec<Vec<DenseFill>>,
    slots: Vec<DenseSlot>,
    staging: Vec<DenseSlot>,
    ready: Vec<u64>,
}

/// One layer of the chunked prefill plan.
struct PrefillLayer {
    phase: PrefillPhase,
    moe: Vec<Range<usize>>,
}

/// Token blocks a layer runs before the routing union is known.
enum PrefillPhase {
    /// Attention layers keep each token in one contiguous block.
    Block(Vec<Range<usize>>),
    /// GDN layers split into head blocks, one chunk-wide scan and tail blocks.
    Gdn {
        heads: Vec<Range<usize>>,
        scan: Range<usize>,
        tails: Vec<Range<usize>>,
    },
}

/// Layer-major prefill plan and the per-token buffers it runs over.
struct PrefillRuntime {
    chunk: usize,
    count: usize,
    tokens: Vec<Temps>,
    layers: Vec<PrefillLayer>,
    finals: Vec<Range<usize>>,
}

struct CachedTreeVerify {
    rows: usize,
    chunks: usize,
    tiles: batch::BatchTiles,
    steps: Vec<Step>,
    commits: Vec<Step>,
}

/// Key for a cached batched-prefill plan: row class plus QSA selection path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BatchPlanKey {
    rows: usize,
    dense_qsa: bool,
}

/// A cached batched-prefill plan with its scratch reuse list.
struct CachedBatch {
    key: BatchPlanKey,
    tiles: batch::BatchTiles,
    steps: Vec<Step>,
    scratch: Vec<(usize, Buffer)>,
}

/// All dispatch state for one resident Qwen4 model.
pub struct Qwen4Gpu {
    weights: Arc<Qwen4Weights>,
    device: Arc<Device>,
    config: Qwen4Config,
    pool: Vec<Buffer>,
    steps: Vec<Step>,
    // Step count at the end of each decoder layer, for draft taps.
    layer_ends: Vec<usize>,
    // Layers whose attention input is copied out, in tap order.
    tap_layers: Arc<[usize]>,
    prefill_steps: Vec<Step>,
    pipelines: Vec<ComputePipeline>,
    temps: Temps,
    prefill: Option<PrefillRuntime>,
    // Chunk plan for the batched path, rebuilt when the chunk size changes.
    batch_steps: Vec<Step>,
    batch: Option<batch::BatchTiles>,
    batch_key: Option<BatchPlanKey>,
    batch_scratch: Vec<(usize, Buffer)>,
    // The full prefill plan is kept beside the small-chunk plan.
    batch_big: Option<CachedBatch>,
    batch_small_scratch: Vec<(usize, Buffer)>,
    // Recently used small-chunk plans, keyed by row class and QSA path.
    batch_cache: HashMap<BatchPlanKey, CachedBatch>,
    // Same plan shape, but the head writes one logits row per chunk row.
    verify_steps: Vec<Step>,
    verify: Option<batch::BatchTiles>,
    verify_rows: Option<usize>,
    // State-only commit steps for each kept prefix row count of a verify block.
    verify_commit: Vec<Vec<Step>>,
    // Tree verify plan and its single path-commit plan.
    verify_tree_steps: Vec<Step>,
    verify_tree: Option<batch::BatchTiles>,
    verify_tree_rows: Option<usize>,
    verify_tree_chunks: Option<usize>,
    verify_tree_commit: Vec<Step>,
    verify_tree_cache: HashMap<usize, CachedTreeVerify>,
    pending_verify: Option<CommandBuffer>,
    pending_verify_rows: Option<usize>,
    // Encoded during the last verify's GPU wait, ready for the next cycle.
    speculative_verify: Option<(usize, u64, CommandBuffer)>,
    // Debug: encode only the first N batch steps, for stage bisects.
    debug_step_limit: Option<usize>,
    // Plans rebuilt during this process, a proxy for replay fixed costs.
    rebuilds: u64,
    param_cursor: usize,
    union_experts: u64,
    union_groups: u64,
    union_regions: u64,
    layers: Vec<LayerBuf>,
    ple: Option<PleRuntime>,
    // Scratch for the token embedding row, reused every token.
    embed_row: Vec<f32>,
    // Timing ablation: skip PLE row reads but keep the history advance.
    ple_bypass: bool,
    // Rows pre-read for the chunk being prepared, keyed by (head, row id).
    ple_chunk: Option<HashMap<(usize, usize), Vec<f32>>>,
    // Unique rows the last prefill chunk needed, for the savings report.
    ple_chunk_unique: usize,
    position: usize,
    context: usize,
    mean_encode: f64,
    mean_wait: f64,
    mean_gpu: f64,
    last_timing: std::cell::Cell<CommandTiming>,
    snapshot_timing: std::cell::Cell<CommandTiming>,
    restore_timing: std::cell::Cell<CommandTiming>,
    mask: u32,
    filter: Option<&'static str>,
    skip: Option<&'static str>,
    expert_cache: ExpertCache,
    predictor: ExpertPredictor,
    dense: Option<DenseRuntime>,
    dense_reads: u64,
    dense_events: u64,
    upload_queue: CommandQueue,
    upload_event: SharedEvent,
    upload_seq: u64,
    expert_slots: Vec<Vec<Option<u16>>>,
    expert_last: Vec<Vec<u64>>,
    slot_token: u64,
    slot_hits: u64,
    slot_misses: u64,
    slot_evictions: u64,
    prefetched_regions: u64,
    weight_bytes: usize,
    scratch_bytes: usize,
    kv_bytes: usize,
    encoder_residency: bool,
    residency: Option<oxide_metal::ResidencySet>,
    residency_added: usize,
}

/// Completed phase timing for one encoded command buffer.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandTiming {
    /// Host encode time in seconds.
    pub encode_s: f64,
    /// Host wait for completion in seconds.
    pub wait_s: f64,
    /// Driver-reported GPU execution time in seconds.
    pub device_s: f64,
    /// Wall time from encode start through completion check, in seconds.
    pub wall_s: f64,
}

/// What one live context re-plan moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplanStats {
    /// Context before the re-plan.
    pub before_context: usize,
    /// Context after the re-plan.
    pub after_context: usize,
    /// Rows that were live in both caches.
    pub rows: usize,
    /// Bytes written to the spill store.
    pub spilled_bytes: usize,
    /// Bytes read back from the spill store.
    pub restored_bytes: usize,
    /// Host expert bytes dropped before the KV move.
    pub evicted_experts: usize,
}

/// Collects buffers and dispatches while the plan is built.
struct Builder<'a> {
    device: &'a Device,
    library: &'a Library,
    pool: Vec<Buffer>,
    params: Buffer,
    cursor: usize,
    scratch_bytes: usize,
    weight_bytes: usize,
    steps: Vec<Step>,
    prefill: Vec<Step>,
    batch: Vec<Step>,
    prefill_on: bool,
    batch_on: bool,
    // Step count at the end of each decoder layer, ends the decode plan loops.
    layer_ends: Vec<usize>,
    pipelines: Vec<ComputePipeline>,
    names: HashMap<String, usize>,
    weight_ids: HashMap<(usize, usize), usize>,
    param_ids: HashMap<Vec<u32>, usize>,
    reuse: Vec<(usize, Buffer)>,
    allocated: Vec<(usize, Buffer)>,
}

impl<'a> Builder<'a> {
    fn new(device: &'a Device, library: &'a Library) -> Result<Self> {
        let params = device.allocate(256 * 2048)?;
        let scratch_bytes = params.len();
        let pool = vec![params.clone()];
        Ok(Self {
            device,
            library,
            pool,
            params,
            cursor: 0,
            scratch_bytes,
            weight_bytes: 0,
            steps: Vec::new(),
            prefill: Vec::new(),
            batch: Vec::new(),
            prefill_on: false,
            batch_on: false,
            pipelines: Vec::new(),
            names: HashMap::new(),
            weight_ids: HashMap::new(),
            param_ids: HashMap::new(),
            layer_ends: Vec::new(),
            reuse: Vec::new(),
            allocated: Vec::new(),
        })
    }

    /// Allocates a scratch buffer and returns its pool index.
    fn alloc(&mut self, bytes: usize) -> Result<usize> {
        let want = bytes.max(16);
        let fit = self
            .reuse
            .iter()
            .enumerate()
            .filter(|(_, (_, buffer))| buffer.len() >= want)
            .min_by_key(|(_, (_, buffer))| buffer.len())
            .map(|(at, _)| at);
        if let Some(at) = fit {
            let (index, buffer) = self.reuse.swap_remove(at);
            self.allocated.push((index, buffer.clone()));
            return Ok(index);
        }
        let buffer = self.device.allocate(want)?;
        self.scratch_bytes += buffer.len();
        let index = self.pool.len();
        self.pool.push(buffer.clone());
        self.allocated.push((index, buffer));
        Ok(index)
    }

    /// Byte length of a buffer already in the pool.
    fn len_of(&self, index: usize) -> usize {
        self.pool[index].len()
    }

    /// Allocates a zeroed buffer, used for every recurrent state.
    fn zeroed(&mut self, bytes: usize) -> Result<usize> {
        let index = self.alloc(bytes)?;
        let len = bytes.min(self.pool[index].len());
        self.pool[index].as_mut_slice()[..len].fill(0);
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

    fn upload_u16(&mut self, values: &[u16]) -> Result<usize> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.upload(&bytes)
    }

    /// Registers a weight buffer once and returns its pool index.
    fn weight(&mut self, buffer: &Buffer) -> usize {
        let key = (buffer.as_slice().as_ptr() as usize, buffer.len());
        if let Some(index) = self.weight_ids.get(&key) {
            return *index;
        }
        self.weight_bytes += buffer.len();
        self.pool.push(buffer.clone());
        let index = self.pool.len() - 1;
        self.weight_ids.insert(key, index);
        index
    }

    /// Writes one constant block and returns its byte offset.
    fn param(&mut self, values: &[u32]) -> Result<usize> {
        if let Some(offset) = self.param_ids.get(values) {
            return Ok(*offset);
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let offset = self.cursor * 256;
        let need = offset + bytes.len();
        // Chunked prefill adds many constants, so the block grows instead of overflowing.
        if need > self.params.len() {
            let size = (self.params.len() * 2).max(need);
            let mut next = self.device.allocate(size)?;
            next.as_mut_slice()[..self.params.len()].copy_from_slice(self.params.as_slice());
            self.scratch_bytes += next.len() - self.params.len();
            self.params = next.clone();
            self.pool[0] = next;
        }
        self.params.as_mut_slice()[offset..need].copy_from_slice(&bytes);
        self.cursor += 1;
        self.param_ids.insert(values.to_vec(), offset);
        Ok(offset)
    }

    /// Sends every later dispatch to the prefill list instead of the decode list.
    fn begin_prefill(&mut self) {
        self.prefill_on = true;
    }

    /// Sends every later dispatch to the chunk list instead of the decode list.
    fn begin_batch(&mut self) {
        self.batch_on = true;
    }

    fn end_batch(&mut self) {
        self.batch_on = false;
    }

    /// Registers a buffer the caller already owns and returns its pool index.
    fn handle(&mut self, index: usize) -> usize {
        let buffer = self.pool[index].clone();
        let key = (buffer.as_slice().as_ptr() as usize, buffer.len());
        if let Some(found) = self.weight_ids.get(&key) {
            return *found;
        }
        self.pool.push(buffer);
        let at = self.pool.len() - 1;
        self.weight_ids.insert(key, at);
        at
    }

    /// Reopens a builder over an existing pool, so a chunk plan can be rebuilt.
    fn resume(
        device: &'a Device,
        library: &'a Library,
        pool: Vec<Buffer>,
        cursor: usize,
        scratch_bytes: usize,
        weight_bytes: usize,
        reuse: Vec<(usize, Buffer)>,
    ) -> Self {
        let params = pool[0].clone();
        let mut weight_ids = HashMap::new();
        for (index, buffer) in pool.iter().enumerate() {
            let key = (buffer.as_slice().as_ptr() as usize, buffer.len());
            weight_ids.entry(key).or_insert(index);
        }
        Self {
            device,
            library,
            pool,
            params,
            cursor,
            scratch_bytes,
            weight_bytes,
            steps: Vec::new(),
            prefill: Vec::new(),
            batch: Vec::new(),
            prefill_on: false,
            batch_on: false,
            pipelines: Vec::new(),
            names: HashMap::new(),
            weight_ids,
            param_ids: HashMap::new(),
            layer_ends: Vec::new(),
            reuse,
            allocated: Vec::new(),
        }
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
            let offset = self.param(values)?;
            binds.push((0, slot, offset));
        }
        // One contiguous run per step, so the encoder binds them in a single call.
        binds.sort_unstable_by_key(|bind| bind.1);
        let step = Step {
            pipeline,
            name,
            gemv,
            binds,
            grid,
            threads,
            exact,
            tgmem: 0,
            indirect: None,
        };
        if self.batch_on {
            self.batch.push(step);
        } else if self.prefill_on {
            self.prefill.push(step);
        } else {
            self.steps.push(step);
        }
        Ok(())
    }
    /// Gives the step just emitted a dynamic threadgroup memory request.
    fn tgmem(&mut self, bytes: usize) {
        let last = if self.batch_on {
            self.batch.last_mut()
        } else if self.prefill_on {
            self.prefill.last_mut()
        } else {
            self.steps.last_mut()
        };
        if let Some(step) = last {
            step.tgmem = bytes;
        }
    }
    /// Makes the last emitted step read its threadgroup grid from a buffer.
    fn indirect(&mut self, buffer: usize, offset: usize) {
        let last = if self.batch_on {
            self.batch.last_mut()
        } else if self.prefill_on {
            self.prefill.last_mut()
        } else {
            self.steps.last_mut()
        };
        if let Some(step) = last {
            step.indirect = Some((buffer, offset));
        }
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
            for block in 0..rows.div_ceil(16) {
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
        self.gemv_at(tensor, x, 0, y, offset, rows)
    }

    /// Same call but the input vector starts at `x_offset`.
    fn gemv_at(
        &mut self,
        tensor: &GpuAffine,
        x: usize,
        x_offset: usize,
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
                (x, 3, x_offset),
                (y, 4, offset),
            ],
            [rows.div_ceil(16), 1, 1],
            [256, 1, 1],
            false,
        )
    }
}

/// Copies little-endian f32 bytes from one mapped Metal buffer into a Vec.
fn copy_f32(bytes: &[u8]) -> Vec<f32> {
    bytemuck::try_cast_slice::<u8, f32>(bytes).map_or_else(
        |_| {
            bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        },
        <[f32]>::to_vec,
    )
}

// Counts dispatches per pipeline so a profile reads like a plan summary.
fn plan_names(steps: &[Step]) -> Vec<(&'static str, usize)> {
    let mut names: Vec<(&'static str, usize)> = Vec::new();
    for step in steps {
        match names.iter_mut().find(|(name, _)| *name == step.name) {
            Some((_, count)) => *count += 1,
            None => names.push((step.name, 1)),
        }
    }
    names
}

impl Qwen4Gpu {
    /// Builds every persistent buffer and encodes the per-token dispatch list.
    ///
    /// # Errors
    /// Returns a typed error when a shader is missing or a tensor geometry does
    /// not match the kernel contract.
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        let context = weights.config.max_context.min(CTX_LIMIT);
        Self::new_with_context(weights, context)
    }

    /// Builds a plan that allocates KV for the requested context only.
    ///
    /// # Errors
    /// As [`Qwen4Gpu::new`].
    pub fn new_with_context(weights: Arc<Qwen4Weights>, context: usize) -> Result<Self> {
        Self::new_with_context_taps(weights, context, &[])
    }

    /// Builds a plan that also copies the attention input of `tap_layers`.
    ///
    /// The tap is the 2048-wide stage input the mixers hand to attention, not
    /// the wide hyper stream, because that is what a `DFlash2` draft projects.
    ///
    /// # Errors
    /// As [`Qwen4Gpu::new`], plus a typed error for a tap layer out of range.
    pub fn new_with_context_taps(
        weights: Arc<Qwen4Weights>,
        context: usize,
        tap_layers: &[usize],
    ) -> Result<Self> {
        let config = weights.config.clone();
        if weights.has_gguf() {
            return Err(Qwen4Error::Config(
                "GGUF weights use the host plan for now".into(),
            ));
        }
        for layer in tap_layers {
            if *layer >= config.layers {
                return Err(Qwen4Error::Config(format!(
                    "tap layer {layer} outside {} layers",
                    config.layers
                )));
            }
        }
        let taps = Arc::<[usize]>::from(tap_layers.to_vec());
        let tap_len = taps.len() * config.hidden * 4;
        let device = Arc::clone(&weights.device);
        let metallib = shader_library(&device)?;
        device.precache_pipelines(&metallib, &metallib.function_names())?;
        let mut builder = Builder::new(&device, &metallib)?;
        let hidden_width = config.hc_width();
        let context = context.clamp(1, config.max_context.min(CTX_LIMIT));
        let kv_dim = config.kv_heads * config.head_dim;
        let kv_bytes = weights
            .layers
            .iter()
            .filter(|layer| layer.attn.is_some())
            .count()
            * 2
            * context
            * kv_dim
            * KV_ELEMENT_BYTES;
        let idx_words = if config.has_qsa() {
            context.div_ceil(config.qsa_ratio.max(1)).div_ceil(32)
        } else {
            1
        };
        let idx_blocks = idx_words * 32;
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
            lora_t: builder.alloc(96 * 4)?,
            router_logits: builder.alloc(config.experts * 4)?,
            chosen: builder.alloc(config.top_k * 4)?,
            slot_tables: (0..config.layers)
                .map(|_| {
                    builder.upload(&encode_slots(
                        &(0..config.experts as u32).collect::<Vec<_>>(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
            weights: builder.alloc(config.top_k * 4)?,
            shared_logit: builder.alloc(4)?,
            shared_scale: builder.alloc(4)?,
            act: builder.alloc((config.top_k + 1) * config.moe_intermediate * 4)?,
            routed: builder.alloc(config.hidden * 4)?,
            emb: builder.alloc(config.ple_embed * 4)?,
            ple_key: builder.alloc(config.hc_width() * 4)?,
            ple_value: builder.alloc(config.ple_embed * 4)?,
            ple_gated: builder.alloc(hidden_width * 4)?,
            ple_rms: builder.alloc(config.hc * 4)?,
            logits: builder.alloc(config.vocab * 4)?,
            position: builder.alloc(4)?,
            length: builder.alloc(4)?,
            idx_qk: builder.alloc(if config.has_qsa() {
                (config.qsa_heads + config.qsa_kv_heads) * config.qsa_head_dim * 4
            } else {
                16
            })?,
            idx_q: builder.zeroed(if config.has_qsa() {
                32 * config.qsa_heads * config.qsa_head_dim * 4
            } else {
                16
            })?,
            idx_scores: builder.alloc(if config.has_qsa() { idx_blocks * 4 } else { 16 })?,
            idx_bitmap: builder.alloc(if config.has_qsa() { idx_words * 4 } else { 16 })?,
            idx_words,
            idx_partial_out: builder.alloc(if config.has_qsa() {
                32 * config.heads * config.head_dim * 4
            } else {
                16
            })?,
            idx_partial_stats: builder.alloc(if config.has_qsa() {
                32 * config.heads * 2 * 4
            } else {
                16
            })?,
            taps: builder.alloc(tap_len.max(16))?,
        };
        let mut layers = Vec::with_capacity(config.layers);
        let conv_bytes = config.gdn_conv_history() * 4;
        let gdn_bytes = config.gdn_value_heads * config.gdn_key_dim * config.gdn_value_dim * 4;
        let gdn_count = weights
            .layers
            .iter()
            .filter(|layer| layer.gdn.is_some())
            .count();
        let conv_arena = if gdn_count > 0 {
            Some(builder.zeroed(gdn_count * conv_bytes)?)
        } else {
            None
        };
        let gdn_arena = if gdn_count > 0 {
            Some(builder.zeroed(gdn_count * gdn_bytes)?)
        } else {
            None
        };
        let zero_conv = builder.alloc(16)?;
        let zero_gdn = builder.alloc(16)?;
        let mut gdn_ord = 0usize;
        for layer in &weights.layers {
            let (
                conv_state,
                conv_state_off,
                conv_state_len,
                gdn_state,
                gdn_state_off,
                gdn_state_len,
            ) = match &layer.gdn {
                Some(_) => {
                    let ord = gdn_ord;
                    gdn_ord += 1;
                    (
                        conv_arena.unwrap_or(zero_conv),
                        ord * conv_bytes,
                        conv_bytes,
                        gdn_arena.unwrap_or(zero_gdn),
                        ord * gdn_bytes,
                        gdn_bytes,
                    )
                }
                None => (zero_conv, 0, 16, zero_gdn, 0, 16),
            };
            let (keys, values) = match &layer.attn {
                Some(_) => (
                    builder.zeroed(context * kv_dim * KV_ELEMENT_BYTES)?,
                    builder.zeroed(context * kv_dim * KV_ELEMENT_BYTES)?,
                ),
                None => (builder.alloc(16)?, builder.alloc(16)?),
            };
            // The indexer keeps one normalized key per four-token block of the context.
            let qsa_keys = match (&layer.attn, config.has_qsa()) {
                (Some(_), true) => builder.zeroed(
                    context.div_ceil(config.qsa_ratio)
                        * config.qsa_head_dim
                        * QSA_KEY_ELEMENT_BYTES,
                )?,
                _ => builder.alloc(16)?,
            };
            let ple_state = match &layer.ple {
                Some(_) => builder.zeroed(config.hc_width() * 9 * 4)?,
                None => builder.alloc(16)?,
            };
            let qsa_open = match (&layer.attn, config.has_qsa()) {
                (Some(_), true) => {
                    let open = config.qsa_ratio.max(1);
                    builder.zeroed(open * config.qsa_head_dim * 4)?
                }
                _ => builder.alloc(16)?,
            };
            // Snapshots mirror the states, so a rollback is a straight blit copy.
            let qsa_open_snap = builder.alloc(builder.len_of(qsa_open))?;
            let conv_snap = builder.alloc(conv_state_len)?;
            let gdn_snap = builder.alloc(gdn_state_len)?;
            let ple_snap = builder.alloc(builder.len_of(ple_state))?;
            let router = builder.upload_f32(&layer.moe.router)?;
            layers.push(LayerBuf {
                conv_state,
                conv_state_off,
                conv_state_len,
                gdn_state,
                gdn_state_off,
                gdn_state_len,
                keys,
                values,
                qsa_keys,
                qsa_open,
                ple_state,
                router,
                qsa_open_snap,
                conv_snap,
                gdn_snap,
                ple_snap,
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
            // DFlash2 target layer t reads the mix written by layer t + 1's mixer.
            if let Some(slot) = index
                .checked_sub(1)
                .and_then(|prev| taps.iter().position(|tap| *tap == prev))
            {
                plan_tap(
                    &mut builder,
                    temps.mixed,
                    0,
                    temps.taps,
                    slot,
                    config.hidden,
                )?;
            }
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
            plan_moe(&mut builder, &config, &layer.moe, &temps, state, index)?;
            // Remember where this layer ends so draft taps can stop here.
            builder.layer_ends.push(builder.steps.len());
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
        // Chunked prefill lives beside the decode list, with its own per-token buffers.
        let chunk = PREFILL_CHUNK;
        let mut views = Vec::with_capacity(chunk);
        for _ in 0..chunk {
            let mut view = temps.clone();
            view.hidden = builder.alloc(hidden_width * 4)?;
            view.mixed = builder.alloc(config.hidden * 4)?;
            view.mixed_h = builder.alloc(config.hidden * 2)?;
            view.inject = builder.alloc(config.hc * 4)?;
            view.router_logits = builder.alloc(config.experts * 4)?;
            view.shared_logit = builder.alloc(4)?;
            view.emb = builder.alloc(config.ple_embed * 4)?;
            view.position = builder.alloc(4)?;
            view.length = builder.alloc(4)?;
            views.push(view);
        }
        // The scans walk one contiguous row per token instead of separate buffers.
        let mut scan = temps.clone();
        scan.qkv = builder.alloc(chunk * config.gdn_conv_dim() * 4)?;
        scan.conv_out = builder.alloc(chunk * config.gdn_conv_dim() * 4)?;
        scan.z = builder.alloc(chunk * config.gdn_value() * 4)?;
        scan.a = builder.alloc(chunk * config.gdn_value_heads * 4)?;
        scan.b = builder.alloc(chunk * config.gdn_value_heads * 4)?;
        scan.q2 = builder.alloc(chunk * config.gdn_key() * 4)?;
        scan.k2 = builder.alloc(chunk * config.gdn_key() * 4)?;
        scan.delta = builder.alloc(chunk * config.gdn_value() * 4)?;
        scan.gated = builder.alloc(chunk * config.gdn_value() * 4)?;
        scan.gated_h = builder.alloc(chunk * config.gdn_value() * 2)?;
        let count = builder.alloc(4)?;
        let (prefill_layers, prefill_finals) = plan_prefill(
            &mut builder,
            &config,
            &weights,
            &views,
            &layers,
            &scan,
            count,
            eps,
            scale_q,
            one,
            rotary,
            theta,
        )?;
        builder.allocated.clear();
        let param_cursor = builder.cursor;
        let Builder {
            pool,
            steps,
            layer_ends,
            prefill,
            batch,
            pipelines,
            scratch_bytes,
            weight_bytes,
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
                embedding: vec![0.0; config.ple_embed],
                row: Vec::new(),
            });
        let expert_slots = weights
            .layers
            .first()
            .map_or(0, |layer| layer.moe.experts_gate.len());
        let layer_count = config.layers;
        // Clone the arena handles so the forward path owns them.
        let mut dense = weights.dense.as_ref().map(|plan| DenseRuntime {
            groups: plan.groups.clone(),
            slots: plan.slots.clone(),
            staging: Vec::new(),
            ready: vec![0; plan.groups.len()],
        });
        if let Some(runtime) = dense.as_mut() {
            // Staging mirrors each slot so blits are straight offset copies.
            for slot in &runtime.slots {
                runtime.staging.push(DenseSlot {
                    packed: device.allocate(slot.packed.len().max(1))?,
                    scales: device.allocate(slot.scales.len().max(1))?,
                    biases: device.allocate(slot.biases.len().max(1))?,
                });
            }
        }
        let upload_queue = device.command_queue()?;
        let upload_event = device.shared_event()?;
        let encoder_residency =
            std::env::var("OXIDE_ENCODER_RESIDENCY").map_or(true, |value| value != "0");
        // Keep the whole-pool request only as an explicit fallback.
        let pool_residency =
            !encoder_residency || std::env::var_os("OXIDE_POOL_RESIDENCY").is_some();
        let mut residency = None;
        if pool_residency {
            if let Ok(set) = device.residency_set(pool.len()) {
                for buffer in &pool {
                    set.add(buffer);
                }
                set.commit();
                set.request();
                residency = Some(set);
            }
        }
        let residency_added = pool.len();
        Ok(Self {
            weights,
            device,
            predictor: ExpertPredictor::new(config.layers, config.experts),
            dense,
            dense_reads: 0,
            dense_events: 0,
            upload_queue,
            upload_event,
            upload_seq: 0,
            config,
            pool,
            steps,
            prefill_steps: prefill,
            batch_steps: batch,
            batch: None,
            batch_key: None,
            batch_scratch: Vec::new(),
            batch_big: None,
            batch_small_scratch: Vec::new(),
            batch_cache: HashMap::new(),
            verify_steps: Vec::new(),
            verify: None,
            verify_rows: None,
            verify_commit: Vec::new(),
            verify_tree_steps: Vec::new(),
            verify_tree: None,
            verify_tree_rows: None,
            verify_tree_chunks: None,
            verify_tree_commit: Vec::new(),
            verify_tree_cache: HashMap::new(),
            pending_verify: None,
            pending_verify_rows: None,
            speculative_verify: None,
            debug_step_limit: None,
            rebuilds: 0,
            param_cursor,
            prefill: Some(PrefillRuntime {
                chunk,
                count,
                tokens: views,
                layers: prefill_layers,
                finals: prefill_finals,
            }),
            union_experts: 0,
            union_groups: 0,
            union_regions: 0,
            pipelines,
            temps,
            layers,
            ple,
            embed_row: Vec::new(),
            ple_bypass: false,
            ple_chunk: None,
            ple_chunk_unique: 0,
            layer_ends,
            tap_layers: taps,
            position: 0,
            context,
            mean_encode: 0.0,
            mean_wait: 0.0,
            mean_gpu: 0.0,
            last_timing: std::cell::Cell::new(CommandTiming::default()),
            snapshot_timing: std::cell::Cell::new(CommandTiming::default()),
            restore_timing: std::cell::Cell::new(CommandTiming::default()),
            mask: 0,
            filter: None,
            skip: None,
            expert_cache: ExpertCache::new(HOST_CACHE_BYTES),
            expert_slots: vec![vec![None; expert_slots]; layer_count],
            expert_last: vec![vec![0; expert_slots]; layer_count],
            slot_token: 0,
            slot_hits: 0,
            slot_misses: 0,
            slot_evictions: 0,
            prefetched_regions: 0,
            weight_bytes,
            // KV buffers are tracked separately, so keep them out of scratch.
            scratch_bytes: scratch_bytes.saturating_sub(kv_bytes),
            kv_bytes,
            encoder_residency,
            residency,
            residency_added,
        })
    }

    /// Timing ablation toggle for the PLE add; history still advances.
    pub fn set_ple_bypass(&mut self, bypass: bool) {
        self.ple_bypass = bypass;
    }

    /// Bytes of an indexer key plane a snapshot needs at the current position.
    fn qsa_key_take(&self, index: usize) -> usize {
        let slice_len = self.pool[index].len();
        let ratio = self.config.qsa_ratio.max(1);
        let total = self.context.div_ceil(ratio);
        if self.context > 0 && slice_len > 16 && total > 0 {
            let blocks = (self.position.min(self.context) / ratio).min(total);
            slice_len * blocks / total
        } else {
            slice_len
        }
    }

    /// Serializes recurrent state: full small states, KV up to the position.
    #[must_use]
    pub fn snapshot_buffers(&self) -> Vec<u8> {
        let mut blob = Vec::new();
        let rows = self.position.min(self.context);
        for layer in &self.layers {
            let ple_len = self.pool[layer.ple_state].len();
            for (index, off, len) in [
                (layer.conv_state, layer.conv_state_off, layer.conv_state_len),
                (layer.gdn_state, layer.gdn_state_off, layer.gdn_state_len),
                (layer.ple_state, 0, ple_len),
            ] {
                let bytes = &self.pool[index].as_slice()[off..off + len];
                blob.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                blob.extend_from_slice(bytes);
            }
            // KV past the current position is unreachable, so skip copying it.
            for index in [layer.keys, layer.values] {
                let slice = self.pool[index].as_slice();
                let take = if self.context > 0 && slice.len() > 16 {
                    slice.len() * rows / self.context
                } else {
                    slice.len()
                };
                blob.extend_from_slice(&(take as u64).to_le_bytes());
                blob.extend_from_slice(&slice[..take]);
            }
            // Indexer keys stay flat past the position; the open block is small.
            let qsa_take = self.qsa_key_take(layer.qsa_keys);
            let qsa_keys = self.pool[layer.qsa_keys].as_slice();
            blob.extend_from_slice(&(qsa_take as u64).to_le_bytes());
            blob.extend_from_slice(&qsa_keys[..qsa_take]);
            let open = self.pool[layer.qsa_open].as_slice();
            blob.extend_from_slice(&(open.len() as u64).to_le_bytes());
            blob.extend_from_slice(open);
        }
        blob
    }

    /// Packs a full checkpoint into float words with the snapshot header.
    pub fn snapshot_checkpoint_words(&self) -> Vec<f32> {
        let (history, segment) = self.ple_snapshot();
        let rows = self.position.min(self.context);
        let kv_take = |index: usize| -> usize {
            let slice_len = self.pool[index].len();
            if self.context > 0 && slice_len > 16 {
                slice_len * rows / self.context
            } else {
                slice_len
            }
        };
        let mut blob_len = 24usize;
        for layer in &self.layers {
            let ple_len = self.pool[layer.ple_state].len();
            blob_len += 8 + layer.conv_state_len;
            blob_len += 8 + gdn_stored_len(layer.gdn_state_len);
            blob_len += 8 + ple_len;
            for index in [layer.keys, layer.values] {
                blob_len += 8 + kv_take(index);
            }
            let qsa_take = self.qsa_key_take(layer.qsa_keys);
            blob_len += 8 + qsa_take;
            blob_len += 8 + self.pool[layer.qsa_open].len();
        }
        let total = 8 + blob_len;
        let padded = total.div_ceil(4) * 4;
        let mut words = vec![0f32; padded / 4];
        let bytes = bytemuck::cast_slice_mut::<f32, u8>(&mut words[..]);
        bytes[..8].copy_from_slice(&(blob_len as u64).to_le_bytes());
        let mut cursor = 8usize;
        bytes[cursor..cursor + 8].copy_from_slice(&(self.position as u64).to_le_bytes());
        cursor += 8;
        for token in history {
            bytes[cursor..cursor + 4].copy_from_slice(&token.to_le_bytes());
            cursor += 4;
        }
        bytes[cursor..cursor + 4].copy_from_slice(&segment.to_le_bytes());
        cursor += 4;
        for layer in &self.layers {
            let ple_len = self.pool[layer.ple_state].len();
            let conv = &self.pool[layer.conv_state].as_slice()
                [layer.conv_state_off..layer.conv_state_off + layer.conv_state_len];
            bytes[cursor..cursor + 8].copy_from_slice(&(conv.len() as u64).to_le_bytes());
            cursor += 8;
            bytes[cursor..cursor + conv.len()].copy_from_slice(conv);
            cursor += conv.len();
            // Cached GDN state rides int8 with one bf16 scale per 32 values.
            let src = &self.pool[layer.gdn_state].as_slice()
                [layer.gdn_state_off..layer.gdn_state_off + layer.gdn_state_len];
            let encoded;
            let payload: &[u8] = if gdn_stored_len(layer.gdn_state_len) < layer.gdn_state_len {
                encoded = encode_gdn_section(src);
                &encoded
            } else {
                src
            };
            bytes[cursor..cursor + 8].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            cursor += 8;
            bytes[cursor..cursor + payload.len()].copy_from_slice(payload);
            cursor += payload.len();
            let ple = &self.pool[layer.ple_state].as_slice()[..ple_len];
            bytes[cursor..cursor + 8].copy_from_slice(&(ple_len as u64).to_le_bytes());
            cursor += 8;
            bytes[cursor..cursor + ple_len].copy_from_slice(ple);
            cursor += ple_len;
            for index in [layer.keys, layer.values] {
                let take = kv_take(index);
                let src = &self.pool[index].as_slice()[..take];
                bytes[cursor..cursor + 8].copy_from_slice(&(take as u64).to_le_bytes());
                cursor += 8;
                bytes[cursor..cursor + take].copy_from_slice(src);
                cursor += take;
            }
            for (index, take) in [
                (layer.qsa_keys, self.qsa_key_take(layer.qsa_keys)),
                (layer.qsa_open, self.pool[layer.qsa_open].len()),
            ] {
                let src = &self.pool[index].as_slice()[..take];
                bytes[cursor..cursor + 8].copy_from_slice(&(take as u64).to_le_bytes());
                cursor += 8;
                bytes[cursor..cursor + take].copy_from_slice(src);
                cursor += take;
            }
        }
        debug_assert_eq!(cursor, total);
        words
    }

    /// Restores a blob written by `snapshot_buffers`.
    ///
    /// # Errors
    /// Returns an error when the blob is truncated or longer than a buffer.
    pub fn restore_buffers(&mut self, blob: &[u8]) -> Result<()> {
        let take = |cursor: &mut usize| -> Result<&[u8]> {
            let header = blob
                .get(*cursor..*cursor + 8)
                .ok_or_else(|| Qwen4Error::Config("state snapshot truncated".into()))?;
            let len = usize::try_from(u64::from_le_bytes(header.try_into().unwrap_or([0; 8])))
                .map_err(|_| Qwen4Error::Config("state snapshot length overflow".into()))?;
            *cursor += 8;
            let bytes = blob
                .get(*cursor..*cursor + len)
                .ok_or_else(|| Qwen4Error::Config("state snapshot truncated".into()))?;
            *cursor += len;
            Ok(bytes)
        };
        // Copy offsets first so the pool stays borrowable while restoring.
        let specs: Vec<[(usize, usize, usize); 7]> = self
            .layers
            .iter()
            .map(|layer| {
                [
                    (layer.conv_state, layer.conv_state_off, layer.conv_state_len),
                    (layer.gdn_state, layer.gdn_state_off, layer.gdn_state_len),
                    (layer.ple_state, 0, self.pool[layer.ple_state].len()),
                    (layer.keys, 0, self.pool[layer.keys].len()),
                    (layer.values, 0, self.pool[layer.values].len()),
                    (layer.qsa_keys, 0, self.pool[layer.qsa_keys].len()),
                    (layer.qsa_open, 0, self.pool[layer.qsa_open].len()),
                ]
            })
            .collect();
        let mut cursor = 0usize;
        for layer in &specs {
            for (slot, &(index, off, len)) in layer.iter().enumerate() {
                let bytes = take(&mut cursor)?;
                let slice = self.pool[index].as_mut_slice();
                if slot == 1 && bytes.len() != len {
                    if gdn_stored_len(len) >= len || bytes.len() != gdn_stored_len(len) {
                        return Err(Qwen4Error::Config(
                            "state snapshot buffer length mismatch".into(),
                        ));
                    }
                    decode_gdn_section(bytes, &mut slice[off..off + len])?;
                    continue;
                }
                if slot < 3 || slot == 6 {
                    if bytes.len() != len {
                        return Err(Qwen4Error::Config(
                            "state snapshot buffer length mismatch".into(),
                        ));
                    }
                    slice[off..off + len].copy_from_slice(bytes);
                } else {
                    // KV and indexer keys are position-gated, so a stale tail is never read.
                    if bytes.len() > slice.len() {
                        return Err(Qwen4Error::Config(
                            "state snapshot buffer length mismatch".into(),
                        ));
                    }
                    slice[..bytes.len()].copy_from_slice(bytes);
                }
            }
        }
        if cursor != blob.len() {
            return Err(Qwen4Error::Config(
                "state snapshot has trailing bytes".into(),
            ));
        }
        Ok(())
    }

    /// PLE history kept beside the GPU state.
    #[must_use]
    pub fn ple_snapshot(&self) -> ([u32; 3], u32) {
        self.ple
            .as_ref()
            .map_or(([0; 3], 0), |ple| (ple.history, ple.segment))
    }

    /// Restores the PLE history from a snapshot.
    pub fn set_ple_snapshot(&mut self, history: [u32; 3], segment: u32) {
        if let Some(ple) = self.ple.as_mut() {
            ple.history = history;
            ple.segment = segment;
        }
    }

    /// Unique PLE rows the last prefill chunk needed.
    #[must_use]
    pub fn ple_chunk_unique_rows(&self) -> usize {
        self.ple_chunk_unique
    }

    /// Resident weight bytes, KV bytes, scratch bytes and host cache bytes.
    #[must_use]
    pub fn memory_ledger(&self) -> (usize, usize, usize, usize) {
        (
            self.weight_bytes,
            self.kv_bytes,
            self.scratch_bytes,
            self.expert_cache.used(),
        )
    }

    /// Requests new pool allocations resident in the backend's residency set.
    fn refresh_residency(
        residency: &Option<oxide_metal::ResidencySet>,
        pool: &[Buffer],
        added: &mut usize,
    ) {
        if let Some(set) = residency {
            for buffer in &pool[*added..] {
                set.add(buffer);
            }
            if pool.len() > *added {
                set.commit();
                *added = pool.len();
            }
        }
    }

    /// Clears every recurrent state and the KV cache.
    pub fn reset(&mut self) {
        self.clear_state(true);
    }

    /// Clears the state a fresh request reads; KV and indexer keys are position-gated.
    pub fn reset_for_reuse(&mut self) {
        self.clear_state(false);
    }

    fn clear_state(&mut self, planes: bool) {
        self.position = 0;
        for layer in &self.layers {
            self.pool[layer.conv_state].as_mut_slice()
                [layer.conv_state_off..layer.conv_state_off + layer.conv_state_len]
                .fill(0);
            self.pool[layer.gdn_state].as_mut_slice()
                [layer.gdn_state_off..layer.gdn_state_off + layer.gdn_state_len]
                .fill(0);
            for index in [layer.ple_state, layer.qsa_open] {
                self.pool[index].as_mut_slice().fill(0);
            }
            if planes {
                for index in [layer.keys, layer.values, layer.qsa_keys] {
                    self.pool[index].as_mut_slice().fill(0);
                }
            }
        }
        if let Some(ple) = self.ple.as_mut() {
            ple.history = [self.config.eos; 3];
            ple.segment = 0;
        }
    }

    /// Whether every cache plane, indexer state and recurrent state is zero.
    #[must_use]
    pub fn cache_is_reset(&self) -> bool {
        if self.position != 0 {
            return false;
        }
        self.layers.iter().all(|layer| {
            let conv_ok = self.pool[layer.conv_state].as_slice()
                [layer.conv_state_off..layer.conv_state_off + layer.conv_state_len]
                .iter()
                .all(|byte| *byte == 0);
            let gdn_ok = self.pool[layer.gdn_state].as_slice()
                [layer.gdn_state_off..layer.gdn_state_off + layer.gdn_state_len]
                .iter()
                .all(|byte| *byte == 0);
            conv_ok
                && gdn_ok
                && [
                    layer.ple_state,
                    layer.keys,
                    layer.values,
                    layer.qsa_keys,
                    layer.qsa_open,
                ]
                .iter()
                .all(|index| self.pool[*index].as_slice().iter().all(|byte| *byte == 0))
        })
    }

    /// Pool index of one KV plane, or `None` for a layer without attention.
    fn kv_plane(&self, layer: usize, plane: usize) -> Option<usize> {
        let state = self.layers.get(layer)?;
        let index = if plane == 0 { state.keys } else { state.values };
        (self.pool[index].len() > 16).then_some(index)
    }

    /// Number of KV planes across every attention layer.
    fn kv_planes(&self) -> usize {
        (0..self.layers.len())
            .filter(|layer| self.kv_plane(*layer, 0).is_some())
            .count()
            * 2
    }

    /// Rows that currently hold KV data.
    fn kv_rows(&self) -> usize {
        self.position.min(self.context)
    }

    /// Writes the live KV prefix of every attention layer to `store`.
    ///
    /// # Errors
    /// Propagates a spill store failure.
    pub fn spill_kv(&mut self, store: &mut SpillStore) -> Result<usize> {
        let rows = self.kv_rows();
        let bytes = rows * self.config.kv_heads * self.config.head_dim * KV_ELEMENT_BYTES;
        if bytes == 0 {
            return Ok(0);
        }
        let mut total = 0usize;
        for layer in 0..self.layers.len() {
            for plane in 0..2 {
                let Some(index) = self.kv_plane(layer, plane) else {
                    continue;
                };
                let key = kv_key(layer as u64 * 2 + plane as u64, 0);
                // Only the filled prefix is live, so the unused tail stays home.
                store.insert(&key, &self.pool[index].as_slice()[..bytes])?;
                total += bytes;
            }
        }
        Ok(total)
    }

    /// Copies a spilled KV prefix back into the live planes.
    ///
    /// # Errors
    /// Returns an error when a plane is missing or its payload does not match
    /// the live row count, or when the spill store fails.
    pub fn restore_kv(&mut self, store: &mut SpillStore) -> Result<usize> {
        let rows = self.kv_rows();
        let bytes = rows * self.config.kv_heads * self.config.head_dim * KV_ELEMENT_BYTES;
        if bytes == 0 {
            return Ok(0);
        }
        let mut total = 0usize;
        for layer in 0..self.layers.len() {
            for plane in 0..2 {
                let Some(index) = self.kv_plane(layer, plane) else {
                    continue;
                };
                let key = kv_key(layer as u64 * 2 + plane as u64, 0);
                let payload = store
                    .read(&key)?
                    .ok_or_else(|| Qwen4Error::Config(format!("spill has no payload for {key}")))?;
                if payload.len() != bytes {
                    return Err(Qwen4Error::Config(format!(
                        "spill payload {key} is {} bytes, expected {bytes}",
                        payload.len()
                    )));
                }
                self.pool[index].as_mut_slice()[..bytes].copy_from_slice(&payload);
                total += bytes;
            }
        }
        Ok(total)
    }

    /// Grows or shrinks KV in place, spilling the live prefix first.
    ///
    /// Experts go first, KV is only ever moved through the spill store, and the
    /// encoded steps keep their pool slots so no plan is rebuilt.
    ///
    /// # Errors
    /// Returns an error when the new context cannot hold the live tokens, the
    /// spill cache is too small, or an allocation or store op fails.
    pub fn replan_context(
        &mut self,
        store: &mut SpillStore,
        new_context: usize,
    ) -> Result<ReplanStats> {
        let before_context = self.context;
        let new_context = new_context.clamp(1, self.config.max_context.min(CTX_LIMIT));
        if self.position > new_context {
            return Err(Qwen4Error::Config(format!(
                "cannot shrink to {new_context} with {} tokens live",
                self.position
            )));
        }
        let rows = self.kv_rows();
        let kv_dim = self.config.kv_heads * self.config.head_dim;
        let live = rows * kv_dim * KV_ELEMENT_BYTES * self.kv_planes();
        if live as u64 > store.capacity() {
            return Err(Qwen4Error::Config(format!(
                "spill cache holds {} bytes but {live} are live",
                store.capacity()
            )));
        }
        let mut stats = ReplanStats {
            before_context,
            after_context: new_context,
            rows,
            spilled_bytes: 0,
            restored_bytes: 0,
            evicted_experts: 0,
        };
        if new_context == before_context {
            return Ok(stats);
        }
        // Reclaim host experts before touching KV, so the cheaper tier goes first.
        stats.evicted_experts = self.expert_cache.clear();
        for slots in &mut self.expert_slots {
            slots.fill(None);
        }
        for last in &mut self.expert_last {
            last.fill(0);
        }
        stats.spilled_bytes = self.spill_kv(store)?;
        // Allocate every replacement first so a failure leaves the old cache intact.
        let mut fresh = Vec::new();
        for layer in &self.layers {
            for index in [layer.keys, layer.values] {
                if self.pool[index].len() <= 16 {
                    continue;
                }
                fresh.push((
                    index,
                    self.device
                        .allocate(new_context * kv_dim * KV_ELEMENT_BYTES)?,
                ));
            }
        }
        for (index, buffer) in fresh {
            self.pool[index] = buffer;
        }
        self.context = new_context;
        self.speculative_verify = None;
        self.pending_verify = None;
        self.pending_verify_rows = None;
        self.kv_bytes = self.kv_planes() * new_context * kv_dim * KV_ELEMENT_BYTES;
        stats.restored_bytes = self.restore_kv(store)?;
        Ok(stats)
    }

    /// Restricts execution to one dispatch kind for profiling: 0 all, 1 gemv, 2 elementwise.
    pub fn set_mask(&mut self, mask: u32) {
        self.mask = mask;
    }

    /// Restricts execution to one pipeline name, for profiling.
    pub fn set_filter(&mut self, filter: Option<&'static str>) {
        self.filter = filter;
    }

    /// Skips one pipeline name, for dependency-preserving profiling.
    pub fn set_skip(&mut self, skip: Option<&'static str>) {
        self.skip = skip;
    }

    /// Every distinct pipeline name in the plan, with its dispatch count.
    #[must_use]
    pub fn names(&self) -> Vec<(&'static str, usize)> {
        plan_names(&self.steps)
    }

    /// Every distinct pipeline name in the verify plan, with its dispatch count.
    #[must_use]
    pub fn verify_names(&self) -> Vec<(&'static str, usize)> {
        plan_names(&self.verify_steps)
    }

    /// Every distinct pipeline name in the chunk plan, with its dispatch count.
    #[must_use]
    pub fn batch_names(&self) -> Vec<(&'static str, usize)> {
        plan_names(&self.batch_steps)
    }

    /// Every distinct pipeline name in the tree verify plan, with its dispatch count.
    #[must_use]
    pub fn verify_tree_names(&self) -> Vec<(&'static str, usize)> {
        plan_names(&self.verify_tree_steps)
    }

    /// Last tree verify's routed expert counts and padded bases.
    #[must_use]
    pub fn debug_layer_ends(&self) -> Vec<usize> {
        self.layer_ends.clone()
    }

    pub fn debug_tree_counts(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        let tiles = self.verify_tree.as_ref()?;
        let read = |index: usize, count: usize| -> Vec<u32> {
            self.pool[index].as_slice()[..count * 4]
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        };
        Some((
            read(tiles.counts, self.config.experts),
            read(tiles.padded, self.config.experts + 1),
        ))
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

    /// Moves the write cursor without touching state (paired with a restore).
    pub fn set_position(&mut self, position: usize) {
        self.position = position;
    }

    /// Context this cache can hold.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }

    /// Plans rebuilt since load, a replay fixed-cost proxy.
    #[must_use]
    pub fn rebuild_count(&self) -> u64 {
        self.rebuilds
    }

    /// Limits the batch encoder to the first `steps` steps, for stage bisects.
    pub fn set_debug_step_limit(&mut self, steps: Option<usize>) {
        self.debug_step_limit = steps;
    }

    /// Names of the batch steps in execution order.
    #[must_use]
    pub fn debug_batch_steps(&self) -> Vec<&'static str> {
        self.batch_steps.iter().map(|step| step.name).collect()
    }

    /// Names of the tree verify steps in execution order, for bisects.
    #[must_use]
    pub fn debug_verify_steps(&self) -> Vec<&'static str> {
        self.verify_tree_steps
            .iter()
            .map(|step| step.name)
            .collect()
    }

    /// Guard/run buffer indices and their first bytes, for plan-execution probes.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn debug_qsa_indices(&self) -> Option<(usize, usize, usize, [u8; 16], [u8; 16])> {
        let tiles = self.batch.as_ref()?;
        let mut guard = [0u8; 16];
        guard.copy_from_slice(&self.pool[tiles.idx_guard].as_slice()[..16]);
        let mut run = [0u8; 16];
        run.copy_from_slice(&self.pool[tiles.idx_run].as_slice()[..16]);
        Some((tiles.idx_guard, tiles.idx_run, self.pool.len(), guard, run))
    }

    /// Rows the sparse attention marked non-finite, as (row, head, dim, kind).
    #[must_use]
    pub fn debug_guard(&self) -> Option<Vec<u32>> {
        let tiles = self.batch.as_ref()?;
        let run = u32::from_le_bytes([
            self.pool[tiles.idx_run].as_slice()[0],
            self.pool[tiles.idx_run].as_slice()[1],
            self.pool[tiles.idx_run].as_slice()[2],
            self.pool[tiles.idx_run].as_slice()[3],
        ]);
        if run != 0x51A7E {
            return Some(vec![run]);
        }
        let bytes = self.pool[tiles.idx_guard].as_slice();
        let rows = tiles.rows;
        let mut out = Vec::new();
        for row in 0..rows {
            let kind = u32::from_le_bytes([
                bytes[row * 16 + 8],
                bytes[row * 16 + 9],
                bytes[row * 16 + 10],
                bytes[row * 16 + 11],
            ]);
            if kind != 0 {
                for slot in 0..4 {
                    out.push(u32::from_le_bytes([
                        bytes[row * 16 + slot * 4],
                        bytes[row * 16 + slot * 4 + 1],
                        bytes[row * 16 + slot * 4 + 2],
                        bytes[row * 16 + slot * 4 + 3],
                    ]));
                }
                out.push(row as u32);
                if out.len() >= 20 {
                    break;
                }
            }
        }
        Some(out)
    }

    /// First block scores and the bitmap of the last 128-row batch, for QSA diagnostics.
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
        let tiles = self.batch.as_ref()?;
        let words = tiles.idx_words;
        let blocks = words * 32;
        let score_bytes = self.pool[tiles.idx_scores].as_slice();
        let bit_bytes = self.pool[tiles.idx_bitmap].as_slice();
        let mut scores = Vec::with_capacity(128 * blocks.min(4096));
        let keep = blocks.min(4096);
        for row in 0..128 {
            for b in 0..keep {
                let at = (row * blocks + b) * 4;
                scores.push(f32::from_le_bytes([
                    score_bytes[at],
                    score_bytes[at + 1],
                    score_bytes[at + 2],
                    score_bytes[at + 3],
                ]));
            }
        }
        let mut bitmap = vec![0u32; 128 * words];
        for (i, chunk) in bit_bytes.chunks_exact(4).take(128 * words).enumerate() {
            bitmap[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        // The attention output, to locate the first non-finite row and head.
        let merged_bytes = self.pool[tiles.merged].as_slice();
        let rows = tiles.rows;
        let width = self.config.heads * self.config.head_dim;
        let mut bad = (0usize, 0usize, 0usize);
        for at in 0..rows * width {
            let v = f32::from_le_bytes([
                merged_bytes[at * 4],
                merged_bytes[at * 4 + 1],
                merged_bytes[at * 4 + 2],
                merged_bytes[at * 4 + 3],
            ]);
            if !v.is_finite() {
                bad = (1, at / width, at % width);
                break;
            }
        }
        // The final multi-stream hidden, before the final mixer and head.
        let wide = self.config.hc_width();
        let hidden_bytes = self.pool[tiles.hidden_buf].as_slice();
        let mut hbad = (0usize, 0usize, 0usize);
        let mut max_hidden = 0.0f32;
        for at in 0..rows * wide {
            let v = f32::from_le_bytes([
                hidden_bytes[at * 4],
                hidden_bytes[at * 4 + 1],
                hidden_bytes[at * 4 + 2],
                hidden_bytes[at * 4 + 3],
            ]);
            if !v.is_finite() {
                hbad = (1, at / wide, at % wide);
                break;
            }
            max_hidden = max_hidden.max(v.abs());
        }
        // The final mixer output the head reads, and the head's logits.
        let hidden = self.config.hidden;
        let mut bad_mixed = (0usize, 0usize, 0usize);
        let mut max_mixed = 0.0f32;
        let mixed_bytes = self.pool[tiles.mixed].as_slice();
        for at in 0..rows * hidden {
            let v = f32::from_le_bytes([
                mixed_bytes[at * 4],
                mixed_bytes[at * 4 + 1],
                mixed_bytes[at * 4 + 2],
                mixed_bytes[at * 4 + 3],
            ]);
            if !v.is_finite() {
                bad_mixed = (1, at / hidden, at % hidden);
                break;
            }
            max_mixed = max_mixed.max(v.abs());
        }
        let logit_bytes = self.pool[tiles.logits].as_slice();
        let mut nan_logits = 0usize;
        for at in 0..self.config.vocab {
            let v = f32::from_le_bytes([
                logit_bytes[at * 4],
                logit_bytes[at * 4 + 1],
                logit_bytes[at * 4 + 2],
                logit_bytes[at * 4 + 3],
            ]);
            if !v.is_finite() {
                nan_logits += 1;
            }
        }
        Some((
            scores, bitmap, words, bad, hbad, bad_mixed, nan_logits, max_hidden, max_mixed,
        ))
    }

    /// Replaces one layer's expert-to-slot table, for a streamed arena.
    ///
    /// # Errors
    /// Returns an error when the layer is out of range or the table length
    /// does not match the expert count.
    pub fn set_expert_slots(&mut self, layer: usize, slots: &[u32]) -> Result<()> {
        if layer >= self.temps.slot_tables.len() || slots.len() != self.config.experts {
            return Err(Qwen4Error::Config(format!(
                "expert slot table needs {} entries for layer {layer}",
                self.config.experts
            )));
        }
        let bytes = encode_slots(slots);
        let index = self.temps.slot_tables[layer];
        self.pool[index].as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }

    /// Marks every scratch and staging buffer empty so the driver can reclaim it.
    pub fn release_pages(&mut self) {
        for buffer in &self.pool {
            buffer.release_pages();
        }
        self.expert_cache = ExpertCache::new(self.expert_cache.max_bytes());
        for held in &mut self.expert_slots {
            held.fill(None);
        }
        for last in &mut self.expert_last {
            last.fill(0);
        }
        self.slot_token = 0;
        self.slot_hits = 0;
        self.slot_misses = 0;
        self.slot_evictions = 0;
        self.prefetched_regions = 0;
        self.dense_reads = 0;
        self.dense_events = 0;
        self.union_experts = 0;
        self.union_groups = 0;
        self.union_regions = 0;
        self.predictor = ExpertPredictor::new(self.config.layers, self.config.experts);
    }

    /// Refills one dense group and queues its staging-to-slot blit.
    fn fill_group(&mut self, group: usize, reader: &SlabReader) -> Result<()> {
        let Some(mut dense) = self.dense.take() else {
            return Ok(());
        };
        let filled = fill_dense(&mut dense, group, reader);
        let (bytes, writes) = match filled {
            Ok(filled) => filled,
            Err(error) => {
                self.dense = Some(dense);
                return Err(error);
            }
        };
        self.dense_reads += bytes as u64;
        if writes.is_empty() || dense.slots.is_empty() {
            self.dense = Some(dense);
            return Ok(());
        }
        let ring = group % dense.slots.len();
        let staging = dense.staging[ring].clone();
        let target = dense.slots[ring].clone();
        self.upload_seq += 1;
        let seq = self.upload_seq;
        let queued = (|| -> Result<()> {
            let command = self.upload_queue.command_buffer()?;
            {
                let encoder = command.blit()?;
                for write in &writes {
                    let (from, to) = match write.role {
                        0 => (&staging.packed, &target.packed),
                        1 => (&staging.scales, &target.scales),
                        2 => (&staging.biases, &target.biases),
                        _ => {
                            return Err(Qwen4Error::Config(format!("dense role {}", write.role)));
                        }
                    };
                    encoder.copy(from, write.at, to, write.at, write.len)?;
                }
            }
            command.encode_signal(&self.upload_event, seq);
            command.commit();
            Ok(())
        })();
        if let Err(error) = queued {
            self.dense = Some(dense);
            return Err(error);
        }
        dense.ready[group] = seq;
        self.dense_events += 1;
        self.dense = Some(dense);
        Ok(())
    }

    /// Event value that publishes one dense group, zero when it is not staged.
    fn ready(&self, group: usize) -> u64 {
        self.dense
            .as_ref()
            .and_then(|dense| dense.ready.get(group).copied())
            .unwrap_or(0)
    }

    /// Bytes read for dense layer groups since the last release.
    #[must_use]
    pub fn dense_reads(&self) -> u64 {
        self.dense_reads
    }

    /// Staging-to-slot uploads ordered by the shared event.
    #[must_use]
    pub fn dense_events(&self) -> u64 {
        self.dense_events
    }

    /// Value the shared upload event last signalled.
    #[must_use]
    pub fn dense_event_value(&self) -> u64 {
        self.upload_event.value()
    }

    /// Replaces the host cache with one at the given byte budget.
    pub fn set_expert_cache_bytes(&mut self, bytes: usize) {
        self.expert_cache = ExpertCache::new(bytes.max(64 << 20));
    }

    /// Expert cache hits, misses, evictions and used bytes.
    #[must_use]
    pub fn expert_cache_stats(&self) -> (u64, u64, u64, usize) {
        let (hits, misses, evictions) = self.expert_cache.stats();
        (hits, misses, evictions, self.expert_cache.used())
    }

    pub fn expert_slots(&self, layer: usize) -> Option<Vec<u32>> {
        let index = *self.temps.slot_tables.get(layer)?;
        Some(decode_slots(self.pool[index].as_slice()))
    }

    /// Copies one expert from the slab into a resident expert slot on the GPU.
    ///
    /// The stacked `switch_mlp` tensors are split evenly by the expert count, so
    /// `source` selects the byte span and `slot` selects the destination region.
    ///
    /// # Errors
    /// Returns an error for a bad layer, expert or slot, a missing tensor, a
    /// tensor that does not divide evenly, or a region that overruns its buffer.
    pub fn upload_expert(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: usize,
        source: usize,
        slot: usize,
    ) -> Result<usize> {
        self.upload_expert_mode(index, reader, layer, source, slot, false)
    }

    /// Uploads one expert, optionally bypassing the host cache.
    fn upload_expert_mode(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: usize,
        source: usize,
        slot: usize,
        direct: bool,
    ) -> Result<usize> {
        let meta = self
            .weights
            .layers
            .get(layer)
            .ok_or_else(|| Qwen4Error::Config(format!("no layer {layer}")))?;
        let experts = self.config.experts;
        if source >= experts || slot >= experts {
            return Err(Qwen4Error::Config(format!(
                "expert {source} or slot {slot} is outside 0..{experts}"
            )));
        }
        let mut uploader = RegionUploader {
            cache: &mut self.expert_cache,
            index,
            reader,
            experts,
            layer: layer as u16,
            source: source as u16,
            direct,
        };
        let mut total = 0;
        for (projection, (proj, views)) in [
            ("gate_proj", &meta.moe.experts_gate),
            ("up_proj", &meta.moe.experts_up),
            ("down_proj", &meta.moe.experts_down),
        ]
        .into_iter()
        .enumerate()
        {
            let target = &views[slot];
            let base = format!("model.layers.{layer}.mlp.switch_mlp.{proj}");
            let region = (projection * 3) as u8;
            total += uploader.copy(
                &format!("{base}.weight"),
                region,
                &target.packed,
                target.packed_offset,
            )?;
            total += uploader.copy(
                &format!("{base}.scales"),
                region + 1,
                &target.scales,
                target.scales_offset,
            )?;
            total += uploader.copy(
                &format!("{base}.biases"),
                region + 2,
                &target.biases,
                target.biases_offset,
            )?;
        }
        Ok(total)
    }

    /// Pulls every missing region of the routed experts through one batched read.
    fn prefetch_missing(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: usize,
        experts: &[usize],
    ) -> Result<(usize, u64)> {
        if self.weights.layers.get(layer).is_none() {
            return Err(Qwen4Error::Config(format!("no layer {layer}")));
        }
        let mut requests = Vec::new();
        for &expert in experts {
            for (projection, proj) in ["gate_proj", "up_proj", "down_proj"]
                .into_iter()
                .enumerate()
            {
                let base = format!("model.layers.{layer}.mlp.switch_mlp.{proj}");
                for (slot, suffix) in [".weight", ".scales", ".biases"].into_iter().enumerate() {
                    let region = (projection * 3 + slot) as u8;
                    if self
                        .expert_cache
                        .contains(layer as u16, expert as u16, region)
                    {
                        continue;
                    }
                    let name = format!("{base}{suffix}");
                    let (start, span) = expert_span(index, self.config.experts, &name, expert)?;
                    requests.push((expert, region, start, span as u64));
                }
            }
        }
        if requests.is_empty() {
            return Ok((0, 0));
        }
        // Pack requests into waves that fit the reader budget, so pressure sheds to smaller batches.
        let budget = reader.budget().max(1);
        let mut bytes = 0;
        let mut start = 0;
        while start < requests.len() {
            let mut end = start;
            let mut wave = 0u64;
            while end < requests.len() {
                let next = wave.saturating_add(aligned_span(requests[end].2, requests[end].3));
                if end > start && next > budget {
                    break;
                }
                wave = next;
                end += 1;
            }
            let spans = requests[start..end]
                .iter()
                .map(|row| (row.2, row.3))
                .collect::<Vec<_>>();
            let rows = reader.read_batch(&spans)?;
            for (request, region) in requests[start..end].iter().zip(rows) {
                bytes += region.len();
                self.expert_cache.record_miss();
                self.expert_cache
                    .insert_region(layer as u16, request.0 as u16, request.1, region);
            }
            start = end;
        }
        Ok((bytes, requests.len() as u64))
    }

    /// Keeps routed experts that already own a slot and stages the rest.
    fn stage_routed(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: usize,
        chosen: &[usize],
        mode: StreamMode,
    ) -> Result<()> {
        let slots = self.expert_slots[layer].len();
        if chosen.len() > slots {
            return Err(Qwen4Error::Config(format!(
                "layer {layer} routed {} experts into {slots} slots",
                chosen.len()
            )));
        }
        // Score last token's guess before folding this routing into the model.
        self.predictor.observe(layer, chosen);
        self.slot_token += 1;
        let token = self.slot_token;
        let (kept, uploads) =
            assign_slots(&self.expert_slots[layer], &self.expert_last[layer], chosen);
        let needed = chosen.len() - kept.len();
        if uploads.len() != needed {
            return Err(Qwen4Error::Config(format!(
                "layer {layer} needs {needed} uploads for {} free slots",
                uploads.len()
            )));
        }
        // Resident experts record the touch and count as slot hits.
        for &slot in &kept {
            self.expert_last[layer][slot] = token;
            self.slot_hits += 1;
        }
        // A miss reuses the oldest victim slot and drops its current expert.
        for &(_, slot) in &uploads {
            if self.expert_slots[layer][slot].take().is_some() {
                self.slot_evictions += 1;
            }
            self.slot_misses += 1;
        }
        // Decode warms the host cache first; prompt reads pass straight through.
        if mode == StreamMode::Decode {
            let missing = uploads
                .iter()
                .map(|&(expert, _)| expert)
                .collect::<Vec<_>>();
            let (_, regions) = self.prefetch_missing(index, reader, layer, &missing)?;
            self.prefetched_regions += regions;
        }
        for (expert, slot) in uploads {
            let direct = mode == StreamMode::Prompt;
            self.upload_expert_mode(index, reader, layer, expert, slot, direct)?;
            self.expert_slots[layer][slot] = Some(expert as u16);
            self.expert_last[layer][slot] = token;
        }
        // Warm the next token's likely experts once this layer has settled.
        if mode == StreamMode::Decode {
            let predicted = self.predictor.predict(layer, chosen, 1);
            let missing = predicted
                .into_iter()
                .map(|expert| expert as usize)
                .filter(|expert| !self.expert_slots[layer].contains(&Some(*expert as u16)))
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                let (_, regions) = self.prefetch_missing(index, reader, layer, &missing)?;
                self.predictor.record_prefetch(regions);
            }
        }
        // Publish the expert-to-slot table the MoE kernels read.
        let mut table = vec![0u32; self.config.experts];
        for (slot, held) in self.expert_slots[layer].iter().enumerate() {
            if let Some(expert) = held {
                table[*expert as usize] = slot as u32;
            }
        }
        self.set_expert_slots(layer, &table)
    }

    /// Makes one routed union resident, keeping any expert already in a slot.
    fn stage_union(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: usize,
        selected: &[usize],
    ) -> Result<usize> {
        let slots = self.expert_slots[layer].len();
        if selected.len() > slots {
            return Err(Qwen4Error::Config(format!(
                "layer {layer} union holds {} experts in {slots} slots",
                selected.len()
            )));
        }
        let mut keep: Vec<Option<u16>> = vec![None; slots];
        // Residents in the union survive, everything else is evicted.
        for (slot, held) in self.expert_slots[layer].iter().enumerate() {
            if let Some(expert) = held {
                if selected.contains(&(*expert as usize)) {
                    keep[slot] = Some(*expert);
                    self.slot_hits += 1;
                } else {
                    self.slot_evictions += 1;
                }
            }
        }
        let mut free = (0..slots)
            .filter(|slot| keep[*slot].is_none())
            .collect::<Vec<_>>();
        let mut uploads = Vec::new();
        for &expert in selected {
            if keep.contains(&Some(expert as u16)) {
                continue;
            }
            let slot = free.pop().ok_or_else(|| {
                Qwen4Error::Config(format!(
                    "layer {layer} ran out of slots for expert {expert}"
                ))
            })?;
            keep[slot] = Some(expert as u16);
            uploads.push((expert, slot));
            self.slot_misses += 1;
        }
        let count = uploads.len();
        self.slot_token += 1;
        let token = self.slot_token;
        for (expert, slot) in uploads {
            // Prompt chunks read through the host cache, never straight into a slot.
            self.upload_expert_mode(index, reader, layer, expert, slot, false)?;
            self.expert_last[layer][slot] = token;
        }
        self.expert_slots[layer] = keep;
        // Publish every union member at once so a whole group shares one table.
        let mut table = vec![0u32; self.config.experts];
        for (slot, held) in self.expert_slots[layer].iter().enumerate() {
            if let Some(expert) = held {
                table[*expert as usize] = slot as u32;
            }
        }
        self.set_expert_slots(layer, &table)?;
        Ok(count)
    }

    /// Predictor checks, hits and prefetched regions.
    #[must_use]
    pub fn predictor_stats(&self) -> (u64, u64, u64) {
        self.predictor.stats()
    }

    /// GPU slot hits, misses, evictions and host prefetch requests.
    #[must_use]
    pub fn expert_slot_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.slot_hits,
            self.slot_misses,
            self.slot_evictions,
            self.prefetched_regions,
        )
    }

    /// Last chunk's routed expert counts and padded bases, for debugging.
    #[must_use]
    pub fn debug_batch_counts(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        let tiles = self.verify.as_ref().or(self.batch.as_ref())?;
        let read = |index: usize, count: usize| -> Vec<u32> {
            self.pool[index].as_slice()[..count * 4]
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        };
        Some((
            read(tiles.counts, self.config.experts),
            read(tiles.padded, self.config.experts + 1),
        ))
    }

    /// Reads one verify-tree scratch buffer by name, for debugging.
    #[must_use]
    pub fn read_tree(&self, name: &str) -> Option<Vec<f32>> {
        let tiles = self.verify_tree.as_ref()?;
        let index = match name {
            "router" => tiles.router,
            "chosen" => tiles.chosen,
            "wts" => tiles.wts,
            "mixed" => tiles.mixed,
            "hidden_buf" => tiles.hidden_buf,
            "partial" => tiles.partial,
            "sub" => tiles.sub,
            "routed" => tiles.hidden_buf,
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
            "router_logits" => self.temps.router_logits,
            "chosen" => self.temps.chosen,
            "weights" => self.temps.weights,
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

    /// Completed encode/device/wait/wall split of the last command buffer.
    #[must_use]
    pub fn last_timing(&self) -> CommandTiming {
        self.last_timing.get()
    }

    /// Completed timing of the last recurrent snapshot command buffer.
    #[must_use]
    pub fn snapshot_timing(&self) -> CommandTiming {
        self.snapshot_timing.get()
    }

    /// Completed timing of the last recurrent restore command buffer.
    #[must_use]
    pub fn restore_timing(&self) -> CommandTiming {
        self.restore_timing.get()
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
    /// Runs a whole chunk through the batched plan and returns the last row's logits.
    ///
    /// # Errors
    /// Returns a typed error when the chunk is empty, past the context, or the
    /// rebuilt plan cannot be built.
    pub fn forward_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_chunk(tokens, false)
    }

    /// Runs a chunk and returns one logits row per token, for block verify.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_batch`].
    pub fn forward_verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_chunk(tokens, true)
    }

    /// One batch chunk plus the tapped layer inputs, one set per token.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_batch`].
    #[allow(clippy::type_complexity)]
    pub fn forward_batch_taps(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        let logits = self.forward_chunk(tokens, false)?;
        let taps = self.read_taps(false, tokens.len())?;
        Ok((logits, taps))
    }

    /// One batch chunk plus only its last `keep` tapped rows.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_batch`].
    #[allow(clippy::type_complexity)]
    pub fn forward_batch_taps_tail(
        &mut self,
        tokens: &[u32],
        keep: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        let logits = self.forward_chunk(tokens, false)?;
        let start = tokens.len().saturating_sub(keep);
        let mark = std::time::Instant::now();
        let taps = self.read_taps_range(false, tokens.len(), start, tokens.len())?;
        if std::env::var_os("OXIDE_PREFILL_TIMING").is_some() {
            eprintln!(
                "read taps rows={} keep={} took={:?}",
                tokens.len(),
                keep,
                mark.elapsed()
            );
        }
        Ok((logits, taps))
    }

    /// One verify chunk plus its tapped layer inputs, one set per row.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_verify`].
    #[allow(clippy::type_complexity)]
    pub fn forward_verify_taps(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        let logits = self.forward_chunk(tokens, true)?;
        let taps = self.read_taps(true, tokens.len())?;
        Ok((logits, taps))
    }

    /// Copies the captured tap rows of the plan that just ran.
    fn read_taps(&self, per_row: bool, rows: usize) -> Result<Vec<Vec<Vec<f32>>>> {
        self.read_taps_range(per_row, rows, 0, rows)
    }

    /// Copies taps for rows `start..end` of the plan that just ran.
    fn read_taps_range(
        &self,
        per_row: bool,
        rows: usize,
        start: usize,
        end: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let (taps_buf, cpad) = if per_row {
            let t = self
                .verify
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no chunk plan".into()))?;
            (t.taps, t.cpad)
        } else {
            let t = self
                .batch
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no chunk plan".into()))?;
            (t.taps, t.cpad)
        };
        let slots = self.tap_layers.len();
        if slots == 0 {
            return Ok(Vec::new());
        }
        let _ = rows;
        let count = end.saturating_sub(start).min(end);
        let hidden = self.config.hidden;
        let bytes = self.pool[taps_buf].as_slice();
        let stride = cpad * hidden * 4;
        let workers = 16usize.min(count.max(1));
        if workers <= 1 {
            let mut taps: Vec<Vec<Vec<f32>>> =
                (0..count).map(|_| Vec::with_capacity(slots)).collect();
            for slot in 0..slots {
                let plane = slot * stride;
                for (row, per) in (start..end).zip(taps.iter_mut()) {
                    let base = plane + row * hidden * 4;
                    per.push(copy_f32(&bytes[base..base + hidden * 4]));
                }
            }
            return Ok(taps);
        }
        let chunk = count.div_ceil(workers);
        let taps = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for worker in 0..workers {
                let local_start = worker * chunk;
                let local_end = (local_start + chunk).min(count);
                if local_start >= local_end {
                    continue;
                }
                let row_start = start + local_start;
                let row_end = start + local_end;
                handles.push(scope.spawn(move || {
                    let mut out: Vec<Vec<Vec<f32>>> = (row_start..row_end)
                        .map(|_| Vec::with_capacity(slots))
                        .collect();
                    for slot in 0..slots {
                        let plane = slot * stride;
                        for (row, per) in (row_start..row_end).zip(out.iter_mut()) {
                            let base = plane + row * hidden * 4;
                            per.push(copy_f32(&bytes[base..base + hidden * 4]));
                        }
                    }
                    out
                }));
            }
            let mut taps = Vec::with_capacity(count);
            for handle in handles {
                taps.extend(handle.join().unwrap_or_default());
            }
            taps
        });
        Ok(taps)
    }

    /// Debug: the gather's attention output beside the union tile's, row by row.
    ///
    /// Returns `None` until a chunk plan with taps ran; both buffers hold
    /// `rows * heads * head_dim` floats.
    #[must_use]
    pub fn debug_gather_pair(&self, rows: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let tiles = self.batch.as_ref()?;
        let count = rows * self.config.heads * self.config.head_dim;
        let read = |offset: usize| -> Vec<f32> {
            self.pool[offset].as_slice()[..count * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        };
        Some((read(tiles.merged), read(tiles.delta)))
    }

    /// Debug: the gather's verify output beside the union tile's.
    #[must_use]
    pub fn debug_verify_gather_pair(&self, rows: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let tiles = self.verify.as_ref()?;
        let count = rows * self.config.heads * self.config.head_dim;
        let read = |offset: usize| -> Vec<f32> {
            self.pool[offset].as_slice()[..count * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        };
        Some((read(tiles.merged), read(tiles.delta)))
    }

    /// Shared chunk path; `per_row` picks the plan whose head writes every row.
    fn forward_chunk(&mut self, tokens: &[u32], per_row: bool) -> Result<Vec<f32>> {
        Ok(self.forward_chunk_impl(tokens, per_row, false)?.0)
    }

    /// One verify chunk returning each row's greedy token and taps.
    ///
    /// # Errors
    /// Same conditions as [`Self::forward_verify`].
    #[allow(clippy::type_complexity)]
    pub fn forward_verify_tokens_taps(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        if tokens.len() > 16 {
            return Err(Qwen4Error::Config(
                "token argmax needs at most 16 rows".into(),
            ));
        }
        let (_, row) = self.forward_chunk_impl(tokens, true, true)?;
        let taps = self.read_taps(true, tokens.len())?;
        Ok((row, taps))
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        per_row: bool,
        tokens_only: bool,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        if tokens.is_empty() {
            return Err(Qwen4Error::Config("empty chunk".into()));
        }
        if self.position + tokens.len() > self.context {
            return Err(Qwen4Error::Config(format!(
                "chunk needs {} tokens at position {}, context {}",
                tokens.len(),
                self.position,
                self.context
            )));
        }
        let live_rows = tokens.len();
        let plan_rows = if per_row {
            live_rows
        } else {
            prefill_row_class(live_rows)
        };
        let warm = if per_row {
            self.verify_rows == Some(live_rows)
        } else {
            self.batch_key
                == Some(BatchPlanKey {
                    rows: plan_rows,
                    dense_qsa: self.batch_dense_qsa(plan_rows),
                })
        };
        let timing = std::env::var_os("OXIDE_PREFILL_TIMING").is_some();
        let rebuild_start = std::time::Instant::now();
        // Only the plan for this row count gets rebuilt.
        if !warm {
            if per_row {
                self.rebuild_verify(tokens.len())?;
            } else {
                self.rebuild_batch(tokens.len())?;
            }
        }
        if timing {
            eprintln!(
                "chunk rows={} warm={} rebuild={:?}",
                tokens.len(),
                warm,
                rebuild_start.elapsed()
            );
        }
        let (count, positions, lengths, hidden_buf, emb, row_tokens, logits) = if per_row {
            let t = self
                .verify
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no verify plan".into()))?;
            (
                t.count,
                t.positions,
                t.lengths,
                t.hidden_buf,
                t.emb,
                t.row_tokens,
                t.logits,
            )
        } else {
            let t = self
                .batch
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no chunk plan".into()))?;
            (
                t.count,
                t.positions,
                t.lengths,
                t.hidden_buf,
                t.emb,
                t.row_tokens,
                t.logits,
            )
        };
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
            eprintln!("gpu trace: tiles read");
        }
        let config = self.config.clone();
        let hidden = config.hidden;
        let base = self.position;
        let rows = tokens.len();
        let plan_rows = if per_row {
            self.verify_rows.unwrap_or(rows)
        } else {
            self.batch_key.map_or(rows, |key| key.rows)
        };
        // The chunk scans read their live length from this slot.
        self.pool[count].as_mut_slice()[..4].copy_from_slice(&(rows as u32).to_le_bytes());
        let mut marks = Vec::with_capacity(plan_rows * 8);
        // Padded rows clamp to the last live position; their length matches the tail row.
        let last_live = rows - 1;
        for row in 0..plan_rows {
            marks.extend_from_slice(&((base + row.min(last_live)) as u32).to_le_bytes());
        }
        self.pool[positions].as_mut_slice()[..marks.len()].copy_from_slice(&marks);
        for (row, chunk) in marks.chunks_exact_mut(4).enumerate() {
            let at = (base + row.min(last_live) + 1) as u32;
            chunk.copy_from_slice(&at.to_le_bytes());
        }
        self.pool[lengths].as_mut_slice()[..marks.len()].copy_from_slice(&marks);
        // Every row carries its embedding in all four hyper copies.
        let hc = config.hc;
        let row_stride = hidden * 4;
        let weights_embed = &self.weights.embed;
        for &token in tokens {
            if token as usize >= config.vocab {
                return Err(Qwen4Error::Config(format!(
                    "token {token} outside vocabulary {}",
                    config.vocab
                )));
            }
        }
        let ids = tokens
            .iter()
            .map(|&token| token as usize)
            .collect::<Vec<_>>();
        let embed_wait_mark = std::time::Instant::now();
        self.weights.wait_embed_prefetch(tokens);
        if timing {
            eprintln!("embed wait prefetch={:?}", embed_wait_mark.elapsed());
        }
        let mark = std::time::Instant::now();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
            eprintln!("gpu trace: fields copied");
        }
        let hidden_bytes = self.pool[hidden_buf].as_mut_slice();
        let cached = weights_embed.rows_into_bytes_copies(
            &ids,
            &mut hidden_bytes[..],
            row_stride,
            hc * row_stride,
            hc,
        )?;
        if !cached {
            let embed_row = &mut self.embed_row;
            for (row, &token) in tokens.iter().enumerate() {
                weights_embed.row_into(token as usize, embed_row)?;
                let src = bytemuck::cast_slice::<f32, u8>(embed_row.as_slice());
                let at = row * hc * row_stride;
                for copy in 0..hc {
                    let start = at + copy * row_stride;
                    hidden_bytes[start..start + src.len()].copy_from_slice(src);
                }
            }
        }
        if plan_rows > rows {
            let bytes = self.pool[hidden_buf].as_mut_slice();
            let start = rows * hc * row_stride;
            bytes[start..plan_rows * hc * row_stride].fill(0);
            let emb_bytes = self.pool[emb].as_mut_slice();
            emb_bytes[rows * config.ple_embed * 4..plan_rows * config.ple_embed * 4].fill(0);
        }
        let embed_time = mark.elapsed();
        let split = if !per_row
            && self.ple.is_some()
            && self.debug_step_limit.is_none()
            && self.filter.is_none()
            && self.skip.is_none()
        {
            self.batch
                .as_ref()
                .and_then(|tiles| tiles.ple_start)
                .filter(|&split| split > 0 && split < self.batch_steps.len())
        } else {
            None
        };
        let mark = std::time::Instant::now();
        if split.is_none() && self.ple.is_some() {
            self.prepare_ple_rows(tokens, emb, config.ple_embed)?;
        }
        let mut ple_time = mark.elapsed();
        let encode_start = std::time::Instant::now();
        let device = Arc::clone(&self.device);
        let queue = device.cached_queue()?;
        let mut encode;
        let wait;
        let device_s;
        if let Some(split) = split {
            let first = queue.command_buffer()?;
            {
                let encoder = first.compute()?;
                self.encode_steps(&encoder, &self.batch_steps[..split])?;
            }
            encode = encode_start.elapsed().as_secs_f64();
            let wait_start = std::time::Instant::now();
            first.commit();
            let commit1 = wait_start.elapsed();
            let ple_mark = std::time::Instant::now();
            if self.ple.is_some() {
                self.prepare_ple_rows(tokens, emb, config.ple_embed)?;
            }
            ple_time = ple_mark.elapsed();
            let second = queue.command_buffer()?;
            let second_start = std::time::Instant::now();
            {
                let encoder = second.compute()?;
                self.encode_steps(&encoder, &self.batch_steps[split..])?;
            }
            encode += second_start.elapsed().as_secs_f64();
            second.commit();
            let commit2 = wait_start.elapsed();
            second.wait_until_completed();
            let wait_second = wait_start.elapsed();
            wait = wait_start.elapsed().as_secs_f64();
            first.wait_until_completed();
            first.check()?;
            second.check()?;
            let first_gpu = first.gpu_seconds();
            let second_gpu = second.gpu_seconds();
            if timing {
                eprintln!(
                    "split steps={}+{} encode_total={:.3}ms commit1={:.3}ms ple={:.3}ms gap_after_ple={:.3}ms commit2={:.3}ms wait_done={:.3}ms first_gpu={:.3}ms second_gpu={:.3}ms",
                    split,
                    self.batch_steps.len() - split,
                    encode * 1e3,
                    commit1.as_secs_f64() * 1e3,
                    ple_time.as_secs_f64() * 1e3,
                    (commit2.as_secs_f64() - commit1.as_secs_f64() - ple_time.as_secs_f64()) * 1e3,
                    commit2.as_secs_f64() * 1e3,
                    wait_second.as_secs_f64() * 1e3,
                    first_gpu * 1e3,
                    second_gpu * 1e3,
                );
            }
            device_s = first_gpu + second_gpu;
        } else {
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                let steps = if per_row {
                    &self.verify_steps
                } else {
                    &self.batch_steps
                };
                let steps = if let Some(limit) = self.debug_step_limit {
                    &steps[..limit.min(steps.len())]
                } else {
                    steps
                };
                if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
                    eprintln!("gpu trace: encode steps start count={}", steps.len());
                }
                self.encode_steps(&encoder, steps)?;
                if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
                    eprintln!("gpu trace: encode steps done");
                }
            }
            encode = encode_start.elapsed().as_secs_f64();
            let wait_start = std::time::Instant::now();
            command.commit();
            command.wait_until_completed();
            wait = wait_start.elapsed().as_secs_f64();
            command.check()?;
            device_s = command.gpu_seconds();
        }
        self.last_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s,
            wall_s: encode + wait,
        });
        if timing {
            eprintln!(
                "chunk done rows={} embed={:?} ple={:?} encode={:?} wait={:?} gpu={:?}",
                tokens.len(),
                embed_time,
                ple_time,
                encode,
                wait,
                device_s,
            );
        }
        self.position += rows;
        if tokens_only {
            let bytes = self.pool[row_tokens].as_slice();
            let out = bytes[..rows * 4]
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            return Ok((Vec::new(), out));
        }
        let vocab = config.vocab;
        let count = if per_row { rows * vocab } else { vocab };
        let bytes = self.pool[logits].as_slice();
        let logits = copy_f32(&bytes[..count * 4]);
        Ok((logits, Vec::new()))
    }

    /// Diagnostic: runs one chunk step by step and sums GPU time per pipeline name.
    pub fn profile_batch_steps(&mut self, tokens: &[u32]) -> Result<Vec<(String, f64, u64)>> {
        if tokens.is_empty() {
            return Err(Qwen4Error::Config("empty chunk".into()));
        }
        if self.position + tokens.len() > self.context {
            return Err(Qwen4Error::Config("chunk past context".into()));
        }
        let plan_rows = prefill_row_class(tokens.len());
        if self.batch_key
            != Some(BatchPlanKey {
                rows: plan_rows,
                dense_qsa: self.batch_dense_qsa(plan_rows),
            })
        {
            self.rebuild_batch(tokens.len())?;
        }
        let tiles = self
            .batch
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no chunk plan".into()))?
            .clone();
        let config = self.config.clone();
        let hidden = config.hidden;
        let base = self.position;
        let rows = tokens.len();
        self.pool[tiles.count].as_mut_slice()[..4].copy_from_slice(&(rows as u32).to_le_bytes());
        let mut marks = Vec::with_capacity(rows * 8);
        for row in 0..rows {
            marks.extend_from_slice(&((base + row) as u32).to_le_bytes());
        }
        self.pool[tiles.positions].as_mut_slice()[..marks.len()].copy_from_slice(&marks);
        for (row, chunk) in marks.chunks_exact_mut(4).enumerate() {
            let at = (base + row + 1) as u32;
            chunk.copy_from_slice(&at.to_le_bytes());
        }
        self.pool[tiles.lengths].as_mut_slice()[..marks.len()].copy_from_slice(&marks);
        let mut row_bytes = vec![0u8; hidden * 4];
        let mut chunk_bytes = vec![0u8; rows * config.hc * hidden * 4];
        for (row, &token) in tokens.iter().enumerate() {
            self.weights
                .embed
                .row_into(token as usize, &mut self.embed_row)?;
            for (chunk, value) in row_bytes.chunks_exact_mut(4).zip(&self.embed_row) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
            for copy in 0..config.hc {
                let at = (row * config.hc + copy) * hidden * 4;
                chunk_bytes[at..at + row_bytes.len()].copy_from_slice(&row_bytes);
            }
        }
        self.pool[tiles.hidden_buf].as_mut_slice()[..chunk_bytes.len()]
            .copy_from_slice(&chunk_bytes);
        if self.ple.is_some() {
            self.prepare_ple_rows(tokens, tiles.emb, config.ple_embed)?;
        }
        let queue = self.device.cached_queue()?;
        let steps = std::mem::take(&mut self.batch_steps);
        let mut commands = Vec::with_capacity(steps.len());
        for step in &steps {
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                let single = std::slice::from_ref(step);
                self.encode_steps(&encoder, single)?;
            }
            command.commit();
            commands.push((step.name, command));
        }
        if let Some((_, last)) = commands.last() {
            last.wait_until_completed();
        }
        let mut out: Vec<(String, f64, u64)> = Vec::new();
        for (name, command) in &commands {
            command.check()?;
            let seconds = command.gpu_seconds();
            if let Some(entry) = out.iter_mut().find(|(entry, _, _)| entry == name) {
                entry.1 += seconds;
                entry.2 += 1;
            } else {
                out.push(((*name).to_string(), seconds, 1));
            }
        }
        self.position += rows;
        self.batch_steps = steps;
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }

    /// Copies every recurrent state into its device-side snapshot buffer.
    ///
    /// # Errors
    /// Returns a typed error when the queue or a blit copy fails.
    pub fn snapshot_recurrent(&self) -> Result<()> {
        let started = std::time::Instant::now();
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        {
            let blit = command.blit()?;
            for layer in &self.layers {
                for (state, snap, off, len) in [
                    (
                        layer.conv_state,
                        layer.conv_snap,
                        layer.conv_state_off,
                        layer.conv_state_len,
                    ),
                    (
                        layer.gdn_state,
                        layer.gdn_snap,
                        layer.gdn_state_off,
                        layer.gdn_state_len,
                    ),
                    (
                        layer.ple_state,
                        layer.ple_snap,
                        0,
                        self.pool[layer.ple_state].len(),
                    ),
                    (
                        layer.qsa_open,
                        layer.qsa_open_snap,
                        0,
                        self.pool[layer.qsa_open].len(),
                    ),
                ] {
                    blit.copy(&self.pool[state], off, &self.pool[snap], 0, len)?;
                }
            }
        }
        let encode = started.elapsed().as_secs_f64();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: commit verify steps={}", self.verify_tree_steps.len()); }
        let wait_start = std::time::Instant::now();
        command.commit();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: wait verify"); }
        command.wait_until_completed();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: waited verify"); }
        let wait = wait_start.elapsed().as_secs_f64();
        command.check()?;
        self.snapshot_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s: command.gpu_seconds(),
            wall_s: encode + wait,
        });
        Ok(())
    }

    /// Copies the snapshots back over the live state, undoing a rejected tail.
    ///
    /// # Errors
    /// Returns a typed error when the queue or a blit copy fails.
    pub fn restore_recurrent(&self) -> Result<()> {
        let started = std::time::Instant::now();
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        {
            let blit = command.blit()?;
            for layer in &self.layers {
                for (state, snap, off, len) in [
                    (
                        layer.conv_state,
                        layer.conv_snap,
                        layer.conv_state_off,
                        layer.conv_state_len,
                    ),
                    (
                        layer.gdn_state,
                        layer.gdn_snap,
                        layer.gdn_state_off,
                        layer.gdn_state_len,
                    ),
                    (
                        layer.ple_state,
                        layer.ple_snap,
                        0,
                        self.pool[layer.ple_state].len(),
                    ),
                    (
                        layer.qsa_open,
                        layer.qsa_open_snap,
                        0,
                        self.pool[layer.qsa_open].len(),
                    ),
                ] {
                    blit.copy(&self.pool[snap], 0, &self.pool[state], off, len)?;
                }
            }
        }
        let encode = started.elapsed().as_secs_f64();
        let wait_start = std::time::Instant::now();
        command.commit();
        command.wait_until_completed();
        let wait = wait_start.elapsed().as_secs_f64();
        command.check()?;
        self.restore_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s: command.gpu_seconds(),
            wall_s: encode + wait,
        });
        Ok(())
    }

    /// Restores the pre-verify snapshot and commits only the kept prefix rows.
    ///
    /// # Errors
    /// Returns a typed error when the verify plan is absent or a dispatch fails.
    pub fn commit_kept(
        &mut self,
        base: usize,
        history: [u32; 3],
        segment: u32,
        kept: &[u32],
    ) -> Result<()> {
        let rows = kept.len();
        if rows == 0 || rows >= self.verify_commit.len() {
            return Err(Qwen4Error::Config(format!(
                "verify commit cannot keep {rows} rows"
            )));
        }
        self.restore_recurrent()?;
        self.set_ple_snapshot(history, segment);
        let count = self
            .verify
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no verify plan".into()))?
            .count;
        self.pool[count].as_mut_slice()[..4].copy_from_slice(&(rows as u32).to_le_bytes());
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            let steps = self.verify_commit[rows].clone();
            self.encode_steps(&encoder, &steps)?;
        }
        let encode_start = std::time::Instant::now();
        let _ = encode_start;
        let wait_start = std::time::Instant::now();
        command.commit();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: waiting"); }
        command.wait_until_completed();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: waited"); }
        let wait = wait_start.elapsed().as_secs_f64();
        command.check()?;
        self.last_timing.set(CommandTiming {
            encode_s: 0.0,
            wait_s: wait,
            device_s: command.gpu_seconds(),
            wall_s: wait,
        });
        self.position = base + rows;
        if let Some(ple) = self.ple.as_mut() {
            let eos = self.config.eos;
            for &token in kept {
                ple_advance(&mut ple.history, &mut ple.segment, token, eos);
            }
        }
        Ok(())
    }

    /// Whether a chunk plan for `rows` takes the dense QSA path.
    fn batch_dense_qsa(&self, rows: usize) -> bool {
        if !self.config.has_qsa() {
            return false;
        }
        let ratio = self.config.qsa_ratio.max(1);
        let top = self.config.qsa_top_blocks();
        self.position + rows <= top * ratio && rows / ratio <= top
    }

    /// Builds and caches prefill plans for the requested row classes.
    pub fn warm_batch_plans(&mut self, rows: &[usize]) -> Result<()> {
        for &count in rows {
            let class = prefill_row_class(count);
            let key = BatchPlanKey {
                rows: class,
                dense_qsa: self.batch_dense_qsa(class),
            };
            if count > 0
                && count <= PREFILL_BATCH
                && self.batch_key != Some(key)
                && !self.batch_cache.contains_key(&key)
                && !(class == PREFILL_BATCH
                    && self.batch_big.as_ref().is_some_and(|big| big.key == key))
            {
                self.rebuild_batch(count)?;
            }
        }
        Ok(())
    }

    /// Builds and caches tree verify plans for fixed row classes.
    pub fn warm_tree_verify_rows(&mut self, rows: &[usize]) -> Result<()> {
        for &count in rows {
            if count == 0 || count > 16 {
                continue;
            }
            let chunks = TREE_VERIFY_CHUNKS_SHORT;
            let key = count | (chunks << 8);
            if self.verify_tree_rows == Some(count) || self.verify_tree_cache.contains_key(&key) {
                continue;
            }
            self.rebuild_verify_tree(count, chunks)?;
        }
        Ok(())
    }

    /// Parks the active batch plan in its slot or the bounded small-plan cache.
    fn park_active_batch(&mut self) {
        let Some(key) = self.batch_key.take() else {
            return;
        };
        let Some(tiles) = self.batch.take() else {
            return;
        };
        let steps = std::mem::take(&mut self.batch_steps);
        let scratch = if key.rows == PREFILL_BATCH {
            std::mem::take(&mut self.batch_scratch)
        } else {
            self.batch_scratch.clone()
        };
        let cached = CachedBatch {
            key,
            tiles,
            steps,
            scratch,
        };
        if key.rows == PREFILL_BATCH {
            self.batch_big = Some(cached);
            return;
        }
        if self.batch_cache.len() >= 4 && !self.batch_cache.contains_key(&key) {
            if let Some(&victim) = self.batch_cache.keys().find(|&&entry| entry != key) {
                self.batch_cache.remove(&victim);
            }
        }
        self.batch_cache.insert(key, cached);
    }

    /// Makes a parked batch plan active.
    fn activate_batch(&mut self, cached: CachedBatch) {
        let key = cached.key;
        self.batch_steps = cached.steps;
        self.batch = Some(cached.tiles);
        self.batch_key = Some(key);
        if key.rows == PREFILL_BATCH {
            self.batch_scratch = cached.scratch;
        } else {
            self.batch_scratch = cached.scratch.clone();
            self.batch_small_scratch = cached.scratch;
        }
        self.rebuilds += 1;
    }

    /// Rebuilds the chunk plan for a different row count over the same pool.
    fn rebuild_batch(&mut self, rows: usize) -> Result<()> {
        let rows = prefill_row_class(rows);
        let key = BatchPlanKey {
            rows,
            dense_qsa: self.batch_dense_qsa(rows),
        };
        if self.batch_key == Some(key) {
            return Ok(());
        }
        // Restore a parked full plan before parking another one.
        if rows == PREFILL_BATCH && self.batch_big.as_ref().is_some_and(|big| big.key == key) {
            self.park_active_batch();
            if let Some(big) = self.batch_big.take() {
                self.activate_batch(big);
            }
            return Ok(());
        }
        self.park_active_batch();
        if let Some(cached) = self.batch_cache.remove(&key) {
            self.activate_batch(cached);
            if std::env::var_os("OXIDE_PREFILL_TIMING").is_some() {
                eprintln!(
                    "batch plan cache hit rows={} dense_qsa={}",
                    key.rows, key.dense_qsa
                );
            }
            return Ok(());
        }
        self.rebuilds += 1;
        let timing = std::env::var_os("OXIDE_PREFILL_TIMING").is_some();
        let metal_before = self.device.allocated_memory();
        let t_setup = std::time::Instant::now();
        let metallib = shader_library(&self.device)?;
        let pool = std::mem::take(&mut self.pool);
        let reuse = if rows == PREFILL_BATCH {
            std::mem::take(&mut self.batch_scratch)
        } else {
            std::mem::take(&mut self.batch_small_scratch)
        };
        let mut builder = Builder::resume(
            &self.device,
            &metallib,
            pool,
            self.param_cursor,
            self.scratch_bytes,
            self.weight_bytes,
            reuse,
        );
        let setup = t_setup.elapsed();
        let t_plan = std::time::Instant::now();
        let dense_qsa = key.dense_qsa;
        let context = self.context;
        let tiles = batch::plan(
            &mut builder,
            &self.config,
            &self.weights,
            &self.layers,
            rows,
            false,
            &self.tap_layers,
            context,
            dense_qsa,
            false,
            0,
        )?;
        let params_before = self.param_cursor;
        let plan_time = t_plan.elapsed();
        let params_added = builder.cursor.saturating_sub(params_before);
        let t_tail = std::time::Instant::now();
        let mut steps = std::mem::take(&mut builder.batch);
        // Pipeline indices restart per builder, so shift them onto the live list.
        let offset = self.pipelines.len();
        for step in &mut steps {
            step.pipeline += offset;
        }
        self.pipelines.extend(builder.pipelines);
        self.pool = builder.pool;
        Self::refresh_residency(&self.residency, &self.pool, &mut self.residency_added);
        self.param_cursor = builder.cursor;
        self.scratch_bytes = builder.scratch_bytes;
        self.weight_bytes = builder.weight_bytes;
        let scratch = std::mem::take(&mut builder.allocated);
        let scratch_total: usize = scratch.iter().map(|(_, buffer)| buffer.len()).sum();
        if rows != PREFILL_BATCH {
            self.batch_small_scratch = scratch.clone();
        }
        self.batch_scratch = scratch;
        self.batch_steps = steps;
        self.batch = Some(tiles);
        self.batch_key = Some(key);
        if timing {
            eprintln!(
                "rebuild rows={} dense_qsa={} setup={:?} plan={:?} tail={:?} steps={} params={} scratch={} metal_added={}",
                rows,
                dense_qsa,
                setup,
                plan_time,
                t_tail.elapsed(),
                self.batch_steps.len(),
                params_added,
                scratch_total,
                self.device.allocated_memory().saturating_sub(metal_before)
            );
        }
        Ok(())
    }

    /// Builds the per-row-logits plan, kept apart from the prefill one.
    fn rebuild_verify(&mut self, rows: usize) -> Result<()> {
        self.rebuilds += 1;
        let metallib = shader_library(&self.device)?;
        let pool = std::mem::take(&mut self.pool);
        let mut builder = Builder::resume(
            &self.device,
            &metallib,
            pool,
            self.param_cursor,
            self.scratch_bytes,
            self.weight_bytes,
            Vec::new(),
        );
        let context = self.context;
        let tiles = batch::plan(
            &mut builder,
            &self.config,
            &self.weights,
            &self.layers,
            rows,
            true,
            &self.tap_layers,
            context,
            false,
            false,
            0,
        )?;
        let mut steps = std::mem::take(&mut builder.batch);
        let offset = self.pipelines.len();
        for step in &mut steps {
            step.pipeline += offset;
        }
        let config = self.config.clone();
        let weights = Arc::clone(&self.weights);
        let mut commits = Vec::with_capacity(rows + 1);
        commits.push(Vec::new());
        for kept in 1..=rows {
            builder.begin_batch();
            batch::plan_commit(&mut builder, &config, &weights, &self.layers, &tiles, kept)?;
            let mut list = std::mem::take(&mut builder.batch);
            for step in &mut list {
                step.pipeline += offset;
            }
            commits.push(list);
        }
        self.pipelines.extend(builder.pipelines);
        self.pool = builder.pool;
        Self::refresh_residency(&self.residency, &self.pool, &mut self.residency_added);
        self.param_cursor = builder.cursor;
        self.scratch_bytes = builder.scratch_bytes;
        self.weight_bytes = builder.weight_bytes;
        self.verify_steps = steps;
        self.verify = Some(tiles);
        self.verify_rows = Some(rows);
        self.verify_commit = commits;
        Ok(())
    }

    /// Builds the tree verify plan and its single path commit plan.
    fn rebuild_verify_tree(&mut self, rows: usize, chunks: usize) -> Result<()> {
        let key = rows | (chunks << 8);
        let timing = std::env::var_os("OXIDE_PREFILL_TIMING").is_some();
        let metal_before = self.device.allocated_memory();
        // Reuse a cached tree plan when switching between likely layouts.
        if let Some(cached) = self.verify_tree_cache.remove(&key) {
            if let (Some(old_rows), Some(old_chunks), Some(old_tiles)) = (
                self.verify_tree_rows,
                self.verify_tree_chunks,
                self.verify_tree.take(),
            ) {
                self.verify_tree_cache.insert(
                    old_rows | (old_chunks << 8),
                    CachedTreeVerify {
                        rows: old_rows,
                        chunks: old_chunks,
                        tiles: old_tiles,
                        steps: std::mem::take(&mut self.verify_tree_steps),
                        commits: std::mem::take(&mut self.verify_tree_commit),
                    },
                );
            }
            self.verify_tree_steps = cached.steps;
            self.verify_tree = Some(cached.tiles);
            self.verify_tree_rows = Some(cached.rows);
            self.verify_tree_chunks = Some(cached.chunks);
            self.verify_tree_commit = cached.commits;
            self.rebuilds += 1;
            if timing {
                eprintln!(
                    "tree rebuild rows={rows} chunks={chunks} cached=true metal_added={}",
                    self.device.allocated_memory().saturating_sub(metal_before)
                );
            }
            return Ok(());
        }
        if let (Some(old_rows), Some(old_chunks), Some(old_tiles)) = (
            self.verify_tree_rows,
            self.verify_tree_chunks,
            self.verify_tree.take(),
        ) {
            self.verify_tree_cache.insert(
                old_rows | (old_chunks << 8),
                CachedTreeVerify {
                    rows: old_rows,
                    chunks: old_chunks,
                    tiles: old_tiles,
                    steps: std::mem::take(&mut self.verify_tree_steps),
                    commits: std::mem::take(&mut self.verify_tree_commit),
                },
            );
        }
        self.rebuilds += 1;
        let metallib = shader_library(&self.device)?;
        let pool = std::mem::take(&mut self.pool);
        let mut builder = Builder::resume(
            &self.device,
            &metallib,
            pool,
            self.param_cursor,
            self.scratch_bytes,
            self.weight_bytes,
            Vec::new(),
        );
        let context = self.context;
        let tiles = match batch::plan(
            &mut builder,
            &self.config,
            &self.weights,
            &self.layers,
            rows,
            true,
            &self.tap_layers,
            context,
            false,
            true,
            chunks,
        ) {
            Ok(tiles) => tiles,
            Err(error) => {
                eprintln!("tree plan failed rows={rows}: {error}");
                self.pool = builder.pool;
                return Err(error);
            }
        };
        let mut steps = std::mem::take(&mut builder.batch);
        let offset = self.pipelines.len();
        for step in &mut steps {
            step.pipeline += offset;
        }
        let config = self.config.clone();
        let weights = Arc::clone(&self.weights);
        builder.begin_batch();
        batch::plan_tree_commit(&mut builder, &config, &weights, &self.layers, &tiles)?;
        let mut commits = std::mem::take(&mut builder.batch);
        for step in &mut commits {
            step.pipeline += offset;
        }
        builder.end_batch();
        self.pipelines.extend(builder.pipelines);
        self.pool = builder.pool;
        Self::refresh_residency(&self.residency, &self.pool, &mut self.residency_added);
        self.param_cursor = builder.cursor;
        self.scratch_bytes = builder.scratch_bytes;
        self.weight_bytes = builder.weight_bytes;
        self.verify_tree_steps = steps;
        self.verify_tree = Some(tiles);
        self.verify_tree_rows = Some(rows);
        self.verify_tree_chunks = Some(chunks);
        self.verify_tree_commit = commits;
        if timing {
            eprintln!(
                "tree rebuild rows={rows} chunks={chunks} cached=false metal_added={}",
                self.device.allocated_memory().saturating_sub(metal_before)
            );
        }
        Ok(())
    }

    /// Host mark for a tree verify step, without copying device state.
    pub fn tree_mark(&self) -> (usize, [u32; 3], u32) {
        let (history, segment) = self.ple_snapshot();
        (self.position, history, segment)
    }

    /// PLE rows for a tree: each row hashes its own path from the anchor.
    fn prepare_ple_rows_tree(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
        target: usize,
        embed: usize,
    ) -> Result<()> {
        let config = self.config.clone();
        let (layer, history, segment, multipliers) = {
            let ple = self
                .ple
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no ple layer".into()))?;
            (ple.layer, ple.history, ple.segment, ple.multipliers.clone())
        };
        let weights = self.weights.layers[layer]
            .ple
            .as_ref()
            .ok_or_else(|| Qwen4Error::Tensor("ple".into()))?;
        let vocabs: Vec<usize> = weights.tables.iter().map(|table| table.vocab).collect();
        let mut ids = Vec::with_capacity(tokens.len());
        for row in 0..tokens.len() {
            let mut hist = history;
            let mut seg = segment;
            let mut mask = ancestors[row];
            for _ in 0..depths[row] as usize {
                let at = mask.trailing_zeros() as usize;
                ple_advance(&mut hist, &mut seg, tokens[at], config.eos);
                mask &= mask - 1;
            }
            ids.push(ple_ids(
                tokens[row],
                hist,
                seg,
                config.eos,
                config.heads_per_ngram,
                &multipliers,
                &vocabs,
            ));
        }
        if !self.ple_bypass {
            let tables = &weights.tables;
            let head_floats = embed / NGRAM_HEADS;
            let head_bytes = head_floats * 4;
            let hidden_bytes = self.pool[target].as_mut_slice();
            let mut row = Vec::new();
            let mut misses = Vec::new();
            for (head, table) in tables.iter().enumerate() {
                let picks: Vec<usize> = ids.iter().map(|list| list[head]).collect();
                let dst = &mut hidden_bytes[head * head_bytes..];
                // Hits copy in one lock; only tables with misses pay prefetchion.
                if !table
                    .rows
                    .rows_into_bytes(&picks, dst, head_bytes, embed * 4)?
                {
                    misses.push(head);
                }
            }
            if !misses.is_empty() {
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::with_capacity(misses.len());
                    for &head in &misses {
                        let table = &tables[head];
                        let picks: Vec<usize> = ids.iter().map(|list| list[head]).collect();
                        workers.push(scope.spawn(move || table.rows.prefetch_with_workers(&picks, 1)));
                    }
                    for worker in workers {
                        match worker.join() {
                            Ok(result) => result?,
                            Err(_) => return Err(Qwen4Error::Config("PLE prefetch panic".into())),
                        }
                    }
                    Ok(())
                })?;
                for head in misses {
                    let table = &tables[head];
                    let picks: Vec<usize> = ids.iter().map(|list| list[head]).collect();
                    let dst = &mut hidden_bytes[head * head_bytes..];
                    if !table
                        .rows
                        .rows_into_bytes(&picks, dst, head_bytes, embed * 4)?
                    {
                        for (at, &id) in picks.iter().enumerate() {
                            table.rows.row_into(id, &mut row)?;
                            let out = &mut dst[at * embed * 4..at * embed * 4 + head_bytes];
                            out.copy_from_slice(bytemuck::cast_slice::<f32, u8>(
                                &row[..head_bytes / 4],
                            ));
                        }
                    }
                }
            }
        } else {
            self.pool[target].as_mut_slice()[..tokens.len() * embed * 4].fill(0);
        }
        Ok(())
    }

    /// Runs a tree verify block over up to sixteen rows and returns greedy rows and taps.
    /// Encodes the next tree verify command early so host work overlaps draft GPU work.
    pub fn pre_encode_tree_verify(&mut self) -> Result<()> {
        if self.pending_verify.is_some() {
            return Ok(());
        }
        let rows = match (self.verify_tree_rows, self.verify_tree.is_some()) {
            (Some(rows), true) => rows,
            _ => return Ok(()),
        };
        if let Some((spec_rows, rebuilds, command)) = self.speculative_verify.take() {
            if spec_rows == rows && rebuilds == self.rebuilds {
                self.pending_verify = Some(command);
                self.pending_verify_rows = Some(rows);
                return Ok(());
            }
        }
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            let steps = if let Some(limit) = self.debug_step_limit {
                &self.verify_tree_steps[..limit.min(self.verify_tree_steps.len())]
            } else {
                &self.verify_tree_steps
            };
            self.encode_steps(&encoder, steps)?;
        }
        self.pending_verify = Some(command);
        self.pending_verify_rows = Some(rows);
        Ok(())
    }

    fn run_tree_verify_command(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<Vec<u32>> {
        let rows = tokens.len();
        if rows == 0 || rows > 16 || ancestors.len() != rows || depths.len() != rows {
            return Err(Qwen4Error::Config(
                "tree verify needs one to sixteen rows with matching metadata".into(),
            ));
        }
        if depths[0] != 0 || ancestors[0] != 1 {
            return Err(Qwen4Error::Config(
                "tree verify root must be row zero".into(),
            ));
        }
        for row in 0..rows {
            if (ancestors[row] >> row) & 1 == 0 || ancestors[row] >> rows != 0 {
                return Err(Qwen4Error::Config(
                    "tree verify ancestors must be in range".into(),
                ));
            }
        }
        if self.position + rows > self.context {
            return Err(Qwen4Error::Config(format!(
                "tree verify needs {rows} rows at {}, context {}",
                self.position, self.context
            )));
        }
        let chunks = tree_verify_chunks(&self.config, self.position, depths);
        if self.verify_tree_rows != Some(rows)
            || self.verify_tree_chunks != Some(chunks)
        {
            if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: rebuild start rows={rows} chunks={chunks} old={:?}", self.verify_tree_rows); }
            self.pending_verify = None;
            self.pending_verify_rows = None;
            self.speculative_verify = None;
            self.rebuild_verify_tree(rows, chunks)?;
            if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: rebuild done"); }
        }
        let (
            count,
            positions,
            lengths,
            row_slots,
            tree_anc,
            tree_depth,
            hidden_buf,
            emb,
            row_tokens,
        ) = {
            let t = self
                .verify_tree
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no tree verify plan".into()))?;
            (
                t.count,
                t.positions,
                t.lengths,
                t.row_slots,
                t.tree_anc,
                t.tree_depth,
                t.hidden_buf,
                t.emb,
                t.row_tokens,
            )
        };
        let config = self.config.clone();
        let hidden = config.hidden;
        let base = self.position;
        self.pool[count].as_mut_slice()[..4].copy_from_slice(&(rows as u32).to_le_bytes());
        for row in 0..rows {
            let pos = (base + depths[row] as usize) as u32;
            self.pool[positions].as_mut_slice()[row * 4..row * 4 + 4]
                .copy_from_slice(&pos.to_le_bytes());
            let length = pos + 1;
            self.pool[lengths].as_mut_slice()[row * 4..row * 4 + 4]
                .copy_from_slice(&length.to_le_bytes());
            let slot = (base + row) as u32;
            self.pool[row_slots].as_mut_slice()[row * 4..row * 4 + 4]
                .copy_from_slice(&slot.to_le_bytes());
            self.pool[tree_anc].as_mut_slice()[row * 4..row * 4 + 4]
                .copy_from_slice(&ancestors[row].to_le_bytes());
            self.pool[tree_depth].as_mut_slice()[row * 4..row * 4 + 4]
                .copy_from_slice(&(depths[row] as u32).to_le_bytes());
        }
        let hidden_bytes = self.pool[hidden_buf].as_mut_slice();
        let mut embed_ids = Vec::with_capacity(rows);
        for &token in tokens {
            if token as usize >= config.vocab {
                return Err(Qwen4Error::Config(format!(
                    "tree token {token} outside vocabulary {}",
                    config.vocab
                )));
            }
            embed_ids.push(token as usize);
        }
        let row_bytes = hidden * 4;
        let stride = config.hc * row_bytes;
        let cached = self.weights.embed.rows_into_bytes_copies(
            &embed_ids,
            hidden_bytes,
            row_bytes,
            stride,
            config.hc,
        )?;
        if !cached {
            for (row, &token) in tokens.iter().enumerate() {
                self.weights
                    .embed
                    .row_into(token as usize, &mut self.embed_row)?;
                let src = bytemuck::cast_slice::<f32, u8>(self.embed_row.as_slice());
                for copy in 0..config.hc {
                    let at = (row * config.hc + copy) * hidden * 4;
                    hidden_bytes[at..at + src.len()].copy_from_slice(src);
                }
            }
        }
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
            eprintln!("gpu trace: embed copied");
        }
        if self.ple.is_some() {
            self.prepare_ple_rows_tree(tokens, ancestors, depths, emb, config.ple_embed)?;
        }
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
            eprintln!("gpu trace: ple prepared");
        }
        if std::env::var_os("OXIDE_VERIFY_SPLIT").is_some() {
            self.pending_verify_rows = None;
            self.pending_verify = None;
            self.speculative_verify = None;
            let queue = self.device.cached_queue()?;
            let steps = std::mem::take(&mut self.verify_tree_steps);
            let mut commands = Vec::with_capacity(steps.len());
            for step in &steps {
                let command = queue.command_buffer()?;
                {
                    let encoder = command.compute()?;
                    self.encode_steps(&encoder, std::slice::from_ref(step))?;
                }
                eprintln!("split step {}", step.name);
                command.commit();
                if std::env::var_os("OXIDE_VERIFY_SPLIT_WAIT").is_some() {
                    command.wait_until_completed();
                    if let Err(error) = command.check() {
                        eprintln!("split error {}: {error}", step.name);
                    }
                    if step.name == "moe_prefix_scatter" {
                        if let Some(tiles) = self.verify_tree.as_ref() {
                            let experts = self.config.experts;
                            let bytes = self.pool[tiles.padded].as_slice();
                            let at = experts * 4;
                            let padded_end = u32::from_le_bytes([bytes[at], bytes[at+1], bytes[at+2], bytes[at+3]]);
                            let cbytes = self.pool[tiles.counts].as_slice();
                            let mut maxc = 0u32;
                            for e in 0..experts {
                                let v = u32::from_le_bytes([cbytes[e*4], cbytes[e*4+1], cbytes[e*4+2], cbytes[e*4+3]]);
                                maxc = maxc.max(v);
                            }
                            eprintln!("split padded_end={padded_end} maxc={maxc} moe_x_h_bytes={} act_h={} partial={} tiles={}", self.pool[tiles.moe_x_h].len(), self.pool[tiles.act_h].len(), self.pool[tiles.partial].len(), self.pool[tiles.moe_tiles].len());
                        }
                    }
                    eprintln!("split done {}", step.name);
                }
                commands.push((step.name, command));
            }
            if let Some((_, last)) = commands.last() {
                last.wait_until_completed();
            }
            let mut totals: Vec<(&'static str, f64, u64)> = Vec::new();
            for (name, command) in &commands {
                command.check()?;
                let seconds = command.gpu_seconds();
                if let Some(entry) = totals.iter_mut().find(|(entry, _, _)| entry == name) {
                    entry.1 += seconds;
                    entry.2 += 1;
                } else {
                    totals.push((*name, seconds, 1));
                }
            }
            self.verify_tree_steps = steps;
            totals.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut total = 0.0;
            for (name, seconds, count) in &totals {
                total += seconds;
                eprintln!("tree step {name:28} count={count:4} ms={:.2}", seconds * 1e3);
            }
            eprintln!("tree step total ms={:.2}", total * 1e3);
            let bytes = self.pool[row_tokens].as_slice();
            let row_tokens = bytes[..rows * 4]
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            return Ok(row_tokens);
        }
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() {
            eprintln!("gpu trace: choose command pending={:?}", self.pending_verify_rows);
        }
        let mut encode = 0.0f64;
        let command = if self.pending_verify_rows == Some(rows) {
            self.pending_verify_rows = None;
            self.pending_verify.take().expect("pending verify command")
        } else {
            self.pending_verify_rows = None;
            self.pending_verify = None;
            let encode_start = std::time::Instant::now();
            let queue = self.device.cached_queue()?;
            if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: queue got"); }
            let command = queue.command_buffer()?;
            if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: cmd buffer got"); }
            {
                let encoder = command.compute()?;
                if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: encoder got"); }
                let steps = if let Some(limit) = self.debug_step_limit {
                    &self.verify_tree_steps[..limit.min(self.verify_tree_steps.len())]
                } else {
                    &self.verify_tree_steps
                };
                self.encode_steps(&encoder, steps)?;
                if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: encoded"); }
            }
            encode = encode_start.elapsed().as_secs_f64();
            command
        };
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: command chosen"); }
        let wait_start = std::time::Instant::now();
        command.commit();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: committed"); }
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: spec start"); }
        let speculative = if self.mask == 0
            && self.filter.is_none()
            && self.skip.is_none()
            && self.debug_step_limit.is_none()
        {
            let queue = self.device.cached_queue()?;
            let encoded = queue.command_buffer()?;
            {
                let encoder = encoded.compute()?;
                self.encode_steps(&encoder, &self.verify_tree_steps)?;
            }
            Some((rows, self.rebuilds, encoded))
        } else {
            None
        };
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: spec done"); }
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: waiting"); }
        command.wait_until_completed();
        if std::env::var_os("OXIDE_TRACE_TREE").is_some() { eprintln!("gpu trace: waited"); }
        let wait = wait_start.elapsed().as_secs_f64();
        command.check()?;
        self.last_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s: command.gpu_seconds(),
            wall_s: encode + wait,
        });
        self.speculative_verify = speculative;
        if std::env::var_os("OXIDE_VERIFY_TIMING").is_some() {
            eprintln!(
                "verify gpu={:.3}ms wall={:.3}ms encode={:.3}ms wait={:.3}ms",
                command.gpu_seconds() * 1e3,
                (encode + wait) * 1e3,
                encode * 1e3,
                wait * 1e3
            );
        }
        let bytes = self.pool[row_tokens].as_slice();
        let row_tokens = bytes[..rows * 4]
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        Ok(row_tokens)
    }

    /// Runs tree verification and reads only the selected rows' taps.
    pub fn forward_verify_tree_tokens_only(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<Vec<u32>> {
        self.run_tree_verify_command(tokens, ancestors, depths)
    }

    /// Reads tap sets of selected verified rows from the last tree verify.
    pub fn read_tree_taps_rows(&self, rows: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        let tiles = self
            .verify_tree
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no tree verify plan".into()))?;
        let hidden = self.config.hidden;
        let slots = self.tap_layers.len();
        let mut taps = Vec::with_capacity(rows.len());
        if slots > 0 {
            let tap_bytes = self.pool[tiles.taps].as_slice();
            for &row in rows {
                let mut per = Vec::with_capacity(slots);
                for slot in 0..slots {
                    let at = slot * tiles.cpad * hidden * 4 + row * hidden * 4;
                    per.push(copy_f32(&tap_bytes[at..at + hidden * 4]));
                }
                taps.push(per);
            }
        }
        Ok(taps)
    }

    /// Reads the full logit row of every selected verified tree row.
    pub fn read_tree_logits_rows(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let tiles = self
            .verify_tree
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no tree verify plan".into()))?;
        let vocab = self.config.vocab;
        let bytes = self.pool[tiles.logits].as_slice();
        let mut out = Vec::with_capacity(rows.len());
        // Each row's logits sit contiguously at row times vocab.
        for &row in rows {
            let at = row * vocab * 4;
            let end = at + vocab * 4;
            if end > bytes.len() {
                return Err(Qwen4Error::Config(
                    "tree logit row outside the verify plan".into(),
                ));
            }
            out.push(copy_f32(&bytes[at..end]));
        }
        Ok(out)
    }

    /// Runs tree verification and returns every row's tokens and taps.
    pub fn forward_verify_tree_tokens_taps(
        &mut self,
        tokens: &[u32],
        ancestors: &[u32],
        depths: &[u16],
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let row_tokens = self.run_tree_verify_command(tokens, ancestors, depths)?;
        let rows: Vec<usize> = (0..row_tokens.len()).collect();
        let taps = self.read_tree_taps_rows(&rows)?;
        Ok((row_tokens, taps))
    }

    /// Waits for queued GPU work on this device to finish.
    pub fn sync(&self) -> Result<()> {
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        command.commit();
        command.wait_until_completed();
        command.check()?;
        Ok(())
    }

    /// Commits an accepted tree path into KV, GDN, PLE and QSA state.
    pub fn commit_tree(
        &mut self,
        base: usize,
        history: [u32; 3],
        segment: u32,
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()> {
        let tiles = self
            .verify_tree
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("no tree verify plan".into()))?
            .clone();
        let len = path_rows.len();
        if len == 0 || len > tiles.rows || kept_tokens.len() != len {
            return Err(Qwen4Error::Config(
                "tree commit path length does not match the verify block".into(),
            ));
        }
        let mut path_bytes = Vec::with_capacity(32 * 4);
        path_bytes.extend_from_slice(&(len as u32).to_le_bytes());
        for &row in path_rows {
            path_bytes.extend_from_slice(&row.to_le_bytes());
        }
        self.pool[tiles.tree_path].as_mut_slice()[..path_bytes.len()].copy_from_slice(&path_bytes);
        self.pool[tiles.tree_commit_positions].as_mut_slice()[..4]
            .copy_from_slice(&(base as u32).to_le_bytes());
        if !self.weights.has_lora() {
            self.pool[tiles.positions].as_mut_slice()[..4]
                .copy_from_slice(&(base as u32).to_le_bytes());
        }
        let command = {
            let queue = self.device.cached_queue()?;
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                self.encode_steps(&encoder, &self.verify_tree_commit)?;
            }
            command.commit();
            command.wait_until_completed();
            command.check()?;
            command
        };
        self.last_timing.set(CommandTiming {
            encode_s: 0.0,
            wait_s: 0.0,
            device_s: command.gpu_seconds(),
            wall_s: 0.0,
        });
        self.position = base + len;
        if let Some(ple) = self.ple.as_mut() {
            let eos = self.config.eos;
            let mut h = history;
            let mut seg = segment;
            for &token in kept_tokens {
                ple_advance(&mut h, &mut seg, token, eos);
            }
            ple.history = h;
            ple.segment = seg;
        }
        Ok(())
    }

    /// Encodes and queues a tree path commit without waiting for it.
    pub fn commit_tree_deferred(
        &mut self,
        base: usize,
        history: [u32; 3],
        segment: u32,
        path_rows: &[u32],
        kept_tokens: &[u32],
    ) -> Result<()> {
        let (tree_path, positions, legacy_positions, rows) = {
            let t = self
                .verify_tree
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no tree verify plan".into()))?;
            (t.tree_path, t.tree_commit_positions, t.positions, t.rows)
        };
        let len = path_rows.len();
        if len == 0 || len > rows || kept_tokens.len() != len {
            return Err(Qwen4Error::Config(
                "tree commit path length does not match the verify block".into(),
            ));
        }
        let mut path_bytes = Vec::with_capacity(32 * 4);
        path_bytes.extend_from_slice(&(len as u32).to_le_bytes());
        for &row in path_rows {
            path_bytes.extend_from_slice(&row.to_le_bytes());
        }
        self.pool[tree_path].as_mut_slice()[..path_bytes.len()].copy_from_slice(&path_bytes);
        self.pool[positions].as_mut_slice()[..4].copy_from_slice(&(base as u32).to_le_bytes());
        if !self.weights.has_lora() {
            self.pool[legacy_positions].as_mut_slice()[..4]
                .copy_from_slice(&(base as u32).to_le_bytes());
        }
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            self.encode_steps(&encoder, &self.verify_tree_commit)?;
        }
        command.commit();
        if std::env::var_os("OXIDE_COMMIT_TIMING").is_some() {
            command.wait_until_completed();
            command.check()?;
            eprintln!("commit gpu={:.3}ms", command.gpu_seconds() * 1e3);
        }
        self.position = base + len;
        if let Some(ple) = self.ple.as_mut() {
            let eos = self.config.eos;
            let mut h = history;
            let mut seg = segment;
            for &token in kept_tokens {
                ple_advance(&mut h, &mut seg, token, eos);
            }
            ple.history = h;
            ple.segment = seg;
        }
        Ok(())
    }

    /// Writes the PLE rows for a whole chunk and advances the history once.
    fn prepare_ple_rows(&mut self, tokens: &[u32], target: usize, embed: usize) -> Result<()> {
        let config = self.config.clone();
        let (layer, history, segment, multipliers) = {
            let ple = self
                .ple
                .as_ref()
                .ok_or_else(|| Qwen4Error::Config("no ple layer".into()))?;
            (ple.layer, ple.history, ple.segment, ple.multipliers.clone())
        };
        let weights = self.weights.layers[layer]
            .ple
            .as_ref()
            .ok_or_else(|| Qwen4Error::Tensor("ple".into()))?;
        let vocabs: Vec<usize> = weights.tables.iter().map(|table| table.vocab).collect();
        let ids = ple_chunk_ids(
            tokens,
            history,
            segment,
            config.eos,
            config.heads_per_ngram,
            &multipliers,
            &vocabs,
        );
        let tables = &weights.tables;
        let slice_len = tokens.len() * embed * 4;
        if self.ple_bypass {
            self.pool[target].as_mut_slice()[..slice_len].fill(0);
        } else {
            // Join any prompt prefetch started by the HTTP layer before the GPU work.
            let wait_mark = std::time::Instant::now();
            self.weights.wait_ple_prefetch(tokens);
            if std::env::var_os("OXIDE_PREFILL_TIMING").is_some() {
                eprintln!("ple wait prefetch={:?}", wait_mark.elapsed());
            }
            let mut cache = self.ple_chunk.take().unwrap_or_default();
            if cache.len() > 32_768 {
                cache.clear();
            }
            let timing = std::env::var_os("OXIDE_PREFILL_TIMING").is_some();
            let mark = std::time::Instant::now();
            let mut missing: Vec<Vec<usize>> = vec![Vec::new(); NGRAM_HEADS];
            let mut seen: Vec<std::collections::HashSet<usize>> = (0..NGRAM_HEADS)
                .map(|_| std::collections::HashSet::new())
                .collect();
            for list in &ids {
                for head in 0..NGRAM_HEADS {
                    let id = list[head];
                    let key = (head, id);
                    if !cache.contains_key(&key) && seen[head].insert(id) {
                        missing[head].push(id);
                    }
                }
            }
            let scan = mark.elapsed();
            if timing {
                eprintln!(
                    "ple missing scan={:?} counts={:?}",
                    scan,
                    missing.iter().map(Vec::len).collect::<Vec<_>>()
                );
            }
            if missing.iter().any(|ids| !ids.is_empty()) {
                let mark = std::time::Instant::now();
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::with_capacity(NGRAM_HEADS);
                    for (head, table) in tables.iter().enumerate() {
                        if missing[head].is_empty() {
                            continue;
                        }
                        let picks = &missing[head];
                        workers.push(scope.spawn(move || table.rows.prefetch(picks)));
                    }
                    for worker in workers {
                        match worker.join() {
                            Ok(result) => result?,
                            Err(_) => {
                                return Err(Qwen4Error::Config("PLE prefetch panic".into()));
                            }
                        }
                    }
                    Ok(())
                })?;
                if timing {
                    eprintln!("ple prefetch={:?}", mark.elapsed());
                }
                let mark = std::time::Instant::now();
                let mut row = Vec::new();
                for head in 0..NGRAM_HEADS {
                    for &id in &missing[head] {
                        tables[head].rows.row_into(id, &mut row)?;
                        cache.insert((head, id), row.clone());
                    }
                }
                if timing {
                    eprintln!("ple insert={:?}", mark.elapsed());
                }
            }
            let mark = std::time::Instant::now();
            let mut rows: Vec<&[f32]> = Vec::with_capacity(ids.len() * NGRAM_HEADS);
            for list in &ids {
                for head in 0..NGRAM_HEADS {
                    rows.push(
                        cache
                            .get(&(head, list[head]))
                            .expect("cached PLE row")
                            .as_slice(),
                    );
                }
            }
            let hidden_bytes = self.pool[target].as_mut_slice();
            let dst = &mut hidden_bytes[..slice_len];
            let workers = std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(4)
                .min(ids.len().max(1))
                .min(16);
            let copy_rows = |dst_chunk: &mut [u8], row_chunk: &[&[f32]]| {
                for (token, token_rows) in row_chunk.chunks_exact(NGRAM_HEADS).enumerate() {
                    let token_dst = &mut dst_chunk[token * embed * 4..(token + 1) * embed * 4];
                    let mut off = 0usize;
                    for row in token_rows {
                        let src = bytemuck::cast_slice::<f32, u8>(*row);
                        token_dst[off..off + src.len()].copy_from_slice(src);
                        off += src.len();
                    }
                }
            };
            if workers > 1 && ids.len() >= workers {
                let rows_per = ids.len().div_ceil(workers);
                let token_bytes = embed * 4;
                std::thread::scope(|scope| {
                    let mut dst_rest = dst;
                    let mut row_rest = rows.as_slice();
                    for worker in 0..workers {
                        let start = worker * rows_per;
                        if start >= ids.len() {
                            break;
                        }
                        let count = (start + rows_per).min(ids.len()) - start;
                        let (dst_chunk, next_dst) = dst_rest.split_at_mut(count * token_bytes);
                        let (row_chunk, next_rows) = row_rest.split_at(count * NGRAM_HEADS);
                        dst_rest = next_dst;
                        row_rest = next_rows;
                        let copy_rows = &copy_rows;
                        scope.spawn(move || copy_rows(dst_chunk, row_chunk));
                    }
                });
            } else {
                copy_rows(dst, rows.as_slice());
            }
            drop(rows);
            if timing {
                eprintln!("ple copy={:?}", mark.elapsed());
            }
            self.ple_chunk = Some(cache);
        }
        let mut history = history;
        let mut segment = segment;
        for &token in tokens {
            ple_advance(&mut history, &mut segment, token, config.eos);
        }
        if let Some(ple) = self.ple.as_mut() {
            ple.history = history;
            ple.segment = segment;
        }
        Ok(())
    }

    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        if self.dense.is_some() {
            return Err(Qwen4Error::Config(
                "dense arena models must decode through the streamed path".into(),
            ));
        }
        self.prepare(token)?;
        let queue = self.device.cached_queue()?;
        // Two buffers, so the GPU wakes and runs the first chunk while the rest is encoded.
        let head = queue.command_buffer()?;
        let command = queue.command_buffer()?;
        let steps = if let Some(limit) = self.debug_step_limit {
            &self.steps[..limit.min(self.steps.len())]
        } else {
            &self.steps[..]
        };
        let split = SPLIT_STEPS.min(steps.len());
        let encode_start = std::time::Instant::now();
        {
            let encoder = head.compute()?;
            self.encode_steps(&encoder, &steps[..split])?;
        }
        head.commit();
        {
            let encoder = command.compute()?;
            self.encode_steps(&encoder, &steps[split..])?;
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
        self.last_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s: gpu,
            wall_s: encode + wait,
        });
        Ok(self.finish_token())
    }

    /// Runs one token and copies the hyper stream after the tapped layers.
    ///
    /// # Errors
    /// As `forward`, plus a typed error for a tapped layer out of range.
    pub fn forward_tapped(
        &mut self,
        token: u32,
        tapped_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        if self.dense.is_some() {
            return Err(Qwen4Error::Config(
                "dense arena models must decode through the streamed path".into(),
            ));
        }
        for layer in tapped_layers {
            if *layer >= self.layer_ends.len() {
                return Err(Qwen4Error::Config(format!(
                    "tap layer {layer} outside {} layers",
                    self.layer_ends.len()
                )));
            }
        }
        self.prepare(token)?;
        let queue = self.device.cached_queue()?;
        // Stop after each tapped layer so its stream can be copied out.
        let mut stops: Vec<usize> = tapped_layers
            .iter()
            .map(|layer| self.layer_ends[*layer])
            .filter(|stop| *stop > 0 && *stop <= self.steps.len())
            .collect();
        stops.sort_unstable();
        stops.dedup();
        let tapped = stops.clone();
        if !stops.contains(&self.steps.len()) {
            stops.push(self.steps.len());
        }
        let mut taps = Vec::with_capacity(tapped.len());
        let encode_start = std::time::Instant::now();
        let mut from = 0usize;
        let mut gpu = 0.0f64;
        let mut wait = 0.0f64;
        for stop in &stops {
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                self.encode_steps(&encoder, &self.steps[from..*stop])?;
            }
            let wait_start = std::time::Instant::now();
            command.commit();
            command.wait_until_completed();
            wait += wait_start.elapsed().as_secs_f64();
            command.check()?;
            gpu += command.gpu_seconds();
            if tapped.contains(stop) {
                // Copy the full hyper stream while this layer output is live.
                let bytes = self.pool[self.temps.hidden].as_slice();
                taps.push(
                    bytes
                        .chunks_exact(4)
                        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                        .collect(),
                );
            }
            from = *stop;
        }
        let encode = encode_start.elapsed().as_secs_f64();
        self.mean_encode = encode;
        self.mean_wait = wait;
        self.mean_gpu = gpu;
        self.last_timing.set(CommandTiming {
            encode_s: encode,
            wait_s: wait,
            device_s: gpu,
            wall_s: encode + wait,
        });
        Ok((self.finish_token(), taps))
    }

    /// Returns the attention inputs copied during the last forward.
    ///
    /// Empty when the plan was built without tap layers.
    #[must_use]
    pub fn attn_taps(&self) -> Vec<Vec<f32>> {
        let bytes = self.pool[self.temps.taps].as_slice();
        let width = self.config.hidden;
        self.tap_layers
            .iter()
            .enumerate()
            .map(|(slot, _)| {
                let from = slot * width * 4;
                bytes[from..from + width * 4]
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect()
            })
            .collect()
    }

    /// Whether the plan copies attention taps, and for which layers.
    #[must_use]
    pub fn tap_layers(&self) -> &[usize] {
        &self.tap_layers
    }

    /// Runs one token with router-aware expert staging into the slot arena.
    ///
    /// # Errors
    /// Returns a typed error when the arena cannot hold the top-k routes, a
    /// routed expert is out of range, or the GPU reports a failure.
    pub fn forward_streamed(
        &mut self,
        token: u32,
        index: &SlabIndex,
        reader: &SlabReader,
    ) -> Result<Vec<f32>> {
        self.forward_streamed_mode(token, index, reader, StreamMode::Decode)
    }

    /// Runs one token with an explicit host-cache policy.
    ///
    /// # Errors
    /// As [`Qwen4Gpu::forward_streamed`].
    pub fn forward_streamed_mode(
        &mut self,
        token: u32,
        index: &SlabIndex,
        reader: &SlabReader,
        mode: StreamMode,
    ) -> Result<Vec<f32>> {
        let config = self.config.clone();
        let slots = self
            .weights
            .layers
            .first()
            .map_or(0, |layer| layer.moe.experts_gate.len());
        if slots < config.top_k {
            return Err(Qwen4Error::Config(format!(
                "streamed arena has {slots} slots, top-k needs {}",
                config.top_k
            )));
        }
        self.prepare(token)?;
        let routers = self
            .steps
            .iter()
            .enumerate()
            .filter(|(_, step)| step.name == "q4_router_gemv")
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        if routers.len() != config.layers {
            return Err(Qwen4Error::Config(format!(
                "found {} router steps for {} layers",
                routers.len(),
                config.layers
            )));
        }
        // Layer 0 has to be in its slot before the first chunk starts.
        self.fill_group(0, reader)?;
        let mut start = 0;
        // Each chunk ends at a router, so the chosen experts can be staged before MoE.
        for (layer, &router) in routers.iter().enumerate() {
            let queue = self.device.cached_queue()?;
            let command = queue.command_buffer()?;
            // This chunk reads the previous layer's MoE and this layer's head.
            if layer > 0 {
                let previous = self.ready(layer - 1);
                if previous > 0 {
                    command.encode_wait(&self.upload_event, previous);
                }
            }
            let current = self.ready(layer);
            if current > 0 {
                command.encode_wait(&self.upload_event, current);
            }
            {
                let encoder = command.compute()?;
                self.encode_steps(&encoder, &self.steps[start..=router])?;
            }
            command.commit();
            // Double buffering: the next group lands while this chunk runs.
            self.fill_group(layer + 1, reader)?;
            command.wait_until_completed();
            command.check()?;
            // The router step only writes logits; gateup derives chosen later.
            let chosen = top_k_experts(
                self.pool[self.temps.router_logits].as_slice(),
                config.experts,
                config.top_k,
            );
            for &expert in &chosen {
                if expert >= config.experts {
                    return Err(Qwen4Error::Config(format!(
                        "router chose expert {expert} of {}",
                        config.experts
                    )));
                }
            }
            self.stage_routed(index, reader, layer, &chosen, mode)?;
            start = router + 1;
        }
        if start < self.steps.len() {
            // The tail holds the last MoE plus the final mixer and the head.
            let queue = self.device.cached_queue()?;
            let command = queue.command_buffer()?;
            if let Some(dense) = self.dense.as_ref() {
                let last = dense.groups.len().saturating_sub(1);
                for group in [last.saturating_sub(1), last] {
                    let ready = self.ready(group);
                    if ready > 0 {
                        command.encode_wait(&self.upload_event, ready);
                    }
                }
            }
            {
                let encoder = command.compute()?;
                self.encode_steps(&encoder, &self.steps[start..])?;
            }
            command.commit();
            command.wait_until_completed();
            command.check()?;
        }
        Ok(self.finish_token())
    }

    /// Runs a token chunk layer by layer, staging each layer's routed expert union.
    ///
    /// # Errors
    /// Returns a typed error when the chunk is empty, larger than the plan, runs
    /// past the context, or the GPU reports a failure.
    pub fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        index: &SlabIndex,
        reader: &SlabReader,
    ) -> Result<Vec<f32>> {
        let runtime = self
            .prefill
            .take()
            .ok_or_else(|| Qwen4Error::Config("no chunked prefill plan".into()))?;
        let result = self.prefill_inner(&runtime, tokens, index, reader);
        self.prefill = Some(runtime);
        result
    }

    fn prefill_inner(
        &mut self,
        runtime: &PrefillRuntime,
        tokens: &[u32],
        index: &SlabIndex,
        reader: &SlabReader,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > runtime.chunk {
            return Err(Qwen4Error::Config(format!(
                "chunk holds {} tokens, plan holds {}",
                tokens.len(),
                runtime.chunk
            )));
        }
        if self.position + tokens.len() > self.context {
            return Err(Qwen4Error::Config(format!(
                "chunk needs {} tokens at position {}, context {}",
                tokens.len(),
                self.position,
                self.context
            )));
        }
        let base = self.position;
        // The scan kernels read the live chunk length from this slot.
        self.pool[runtime.count].as_mut_slice()[..4]
            .copy_from_slice(&(tokens.len() as u32).to_le_bytes());
        // Pre-read each unique PLE row once, then share it across the chunk.
        self.ple_chunk_unique = 0;
        if !self.ple_bypass {
            let mut chunk_rows: Option<HashMap<(usize, usize), Vec<f32>>> = None;
            if let Some(ple) = &self.ple {
                if let Some(weights) = self.weights.layers[ple.layer].ple.as_ref() {
                    chunk_rows = Some(HashMap::new());
                    let rows = chunk_rows.as_mut();
                    if let Some(rows) = rows {
                        let config = &self.config;
                        let vocabs: Vec<usize> =
                            weights.tables.iter().map(|table| table.vocab).collect();
                        let simulated = ple_chunk_ids(
                            tokens,
                            ple.history,
                            ple.segment,
                            config.eos,
                            config.heads_per_ngram,
                            &ple.multipliers,
                            &vocabs,
                        );
                        for ids in &simulated {
                            for head in 0..NGRAM_HEADS {
                                let key = (head, ids[head]);
                                if let std::collections::hash_map::Entry::Vacant(entry) =
                                    rows.entry(key)
                                {
                                    let mut row = Vec::new();
                                    weights.tables[head].rows.row_into(key.1, &mut row)?;
                                    entry.insert(row);
                                }
                            }
                        }
                        self.ple_chunk_unique = rows.len();
                    }
                }
            }
            self.ple_chunk = chunk_rows;
        }
        // Every embedding lands before layer zero, so PLE history advances in order.
        let mut chunk_result = Ok(());
        for (at, &token) in tokens.iter().enumerate() {
            let view = &runtime.tokens[at];
            chunk_result = self.prepare_view(view, token, base + at);
            if chunk_result.is_err() {
                break;
            }
        }
        self.ple_chunk = None;
        chunk_result?;
        self.fill_group(0, reader)?;
        for (layer, plan) in runtime.layers.iter().enumerate() {
            let queue = self.device.cached_queue()?;
            let command = queue.command_buffer()?;
            // The chunk reads last layer's MoE and this layer's dense head.
            if layer > 0 {
                let previous = self.ready(layer - 1);
                if previous > 0 {
                    command.encode_wait(&self.upload_event, previous);
                }
            }
            let current = self.ready(layer);
            if current > 0 {
                command.encode_wait(&self.upload_event, current);
            }
            {
                let encoder = command.compute()?;
                // Only the first `tokens.len()` slots of the plan are live.
                match &plan.phase {
                    PrefillPhase::Block(blocks) => {
                        let end = blocks[tokens.len() - 1].end;
                        self.encode_steps(&encoder, &self.prefill_steps[blocks[0].start..end])?;
                    }
                    PrefillPhase::Gdn { heads, scan, tails } => {
                        let head_end = heads[tokens.len() - 1].end;
                        self.encode_steps(&encoder, &self.prefill_steps[heads[0].start..head_end])?;
                        self.encode_steps(&encoder, &self.prefill_steps[scan.clone()])?;
                        let tail_end = tails[tokens.len() - 1].end;
                        self.encode_steps(&encoder, &self.prefill_steps[tails[0].start..tail_end])?;
                    }
                }
            }
            command.commit();
            self.fill_group(layer + 1, reader)?;
            command.wait_until_completed();
            command.check()?;
            // Routers only write logits, so the host picks every token's union now.
            let routed = runtime.tokens[..tokens.len()]
                .iter()
                .map(|view| {
                    top_k_experts(
                        self.pool[view.router_logits].as_slice(),
                        self.config.experts,
                        self.config.top_k,
                    )
                })
                .collect::<Vec<_>>();
            let slots = self.expert_slots[layer].len();
            for group in union_groups(&routed, slots)? {
                let mut union: Vec<usize> = Vec::new();
                for token in &routed[group.clone()] {
                    for &expert in token {
                        if !union.contains(&expert) {
                            union.push(expert);
                        }
                    }
                }
                union.sort_unstable();
                // One wave of reads covers every expert this group can touch.
                let (_, regions) = self.prefetch_missing(index, reader, layer, &union)?;
                self.union_regions += regions;
                self.union_groups += 1;
                self.union_experts += union.len() as u64;
                self.stage_union(index, reader, layer, &union)?;
                let command = self.device.cached_queue()?.command_buffer()?;
                {
                    let encoder = command.compute()?;
                    for token in group {
                        self.encode_steps(&encoder, &self.prefill_steps[plan.moe[token].clone()])?;
                    }
                }
                command.commit();
                command.wait_until_completed();
                command.check()?;
            }
        }
        // The tail mixer and head need the last dense group before they run.
        let queue = self.device.cached_queue()?;
        let command = queue.command_buffer()?;
        if let Some(dense) = self.dense.as_ref() {
            let last = dense.groups.len().saturating_sub(1);
            for group in [last.saturating_sub(1), last] {
                let ready = self.ready(group);
                if ready > 0 {
                    command.encode_wait(&self.upload_event, ready);
                }
            }
        }
        {
            let encoder = command.compute()?;
            self.encode_steps(
                &encoder,
                &self.prefill_steps[runtime.finals[tokens.len() - 1].clone()],
            )?;
        }
        command.commit();
        command.wait_until_completed();
        command.check()?;
        self.position += tokens.len();
        let vocab = self.config.vocab;
        let bytes = self.pool[self.temps.logits].as_slice();
        Ok(bytes[..vocab * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    /// Prefill groups staged, experts covered and slab regions read for them.
    #[must_use]
    pub fn prefill_union_stats(&self) -> (u64, u64, u64) {
        (self.union_groups, self.union_experts, self.union_regions)
    }

    /// Longest chunk the prefill plan accepts.
    #[must_use]
    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill.as_ref().map_or(0, |plan| plan.chunk)
    }

    /// Validates the token, writes the embedding and advances no state yet.
    fn prepare(&mut self, token: u32) -> Result<()> {
        let view = self.temps.clone();
        let position = self.position;
        self.prepare_view(&view, token, position)
    }

    /// Same as [`Qwen4Gpu::prepare`] but writes into one chunk slot.
    fn prepare_view(&mut self, view: &Temps, token: u32, position: usize) -> Result<()> {
        let config = self.config.clone();
        if token as usize >= config.vocab {
            return Err(Qwen4Error::Config(format!(
                "token {token} outside vocabulary {}",
                config.vocab
            )));
        }
        if position >= self.context {
            return Err(Qwen4Error::Config(format!(
                "context {position} reached limit {}",
                self.context
            )));
        }
        self.weights
            .embed
            .row_into(token as usize, &mut self.embed_row)?;
        // Write the row into each hyper-connection copy, no staging Vec per token.
        let row_len = self.embed_row.len();
        let target = &mut self.pool[view.hidden].as_mut_slice();
        for copy in 0..config.hc {
            let slice = &mut target[copy * row_len * 4..(copy + 1) * row_len * 4];
            for (chunk, value) in slice.chunks_exact_mut(4).zip(&self.embed_row) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
        }
        if self.ple.is_some() {
            self.embed_ple_at(view.emb, token)?;
        }
        let offset = position as u32;
        self.pool[view.position].as_mut_slice()[..4].copy_from_slice(&offset.to_le_bytes());
        self.pool[view.length].as_mut_slice()[..4].copy_from_slice(&(offset + 1).to_le_bytes());
        Ok(())
    }

    /// Advances the position and returns the logits of the finished token.
    fn finish_token(&mut self) -> Vec<f32> {
        let vocab = self.config.vocab;
        self.position += 1;
        copy_f32(&self.pool[self.temps.logits].as_slice()[..vocab * 4])
    }

    /// Encodes one run of steps, honouring the profiling mask and filter.
    fn encode_steps(&self, encoder: &ComputeEncoder<'_>, steps: &[Step]) -> Result<()> {
        if self.encoder_residency {
            let mut used = Vec::new();
            for step in steps {
                if let Some((buffer, _)) = step.indirect {
                    used.push(buffer);
                }
                for &(index, _, _) in &step.binds {
                    used.push(index);
                }
            }
            used.sort_unstable();
            used.dedup();
            let refs: Vec<&oxide_metal::Buffer> = used
                .into_iter()
                .filter_map(|index| self.pool.get(index))
                .collect();
            encoder.use_resources(&refs);
        }
        let mut last_tgmem = 0usize;
        for step in steps {
            if (self.mask == 1 && !step.gemv) || (self.mask == 2 && step.gemv) {
                continue;
            }
            if let Some(filter) = self.filter {
                if !filter.split(',').any(|name| name == step.name) {
                    continue;
                }
            }
            if self.skip == Some(step.name) {
                continue;
            }
            encoder.set_pipeline(&self.pipelines[step.pipeline]);
            encoder.set_buffers(&self.pool, &step.binds)?;
            // Only kernels that declare dynamic threadgroup memory ask for it.
            if step.tgmem != last_tgmem {
                encoder.set_threadgroup_memory(step.tgmem, 0);
                last_tgmem = step.tgmem;
            }
            if let Some((buffer, offset)) = step.indirect {
                encoder.dispatch_indirect(&self.pool[buffer], offset, step.threads)?;
            } else if step.exact {
                encoder.dispatch_threads(step.grid, step.threads);
            } else {
                encoder.dispatch(step.grid, step.threads);
            }
        }
        Ok(())
    }

    /// Gathers the PLE n-gram rows for this token and writes them to the GPU.
    fn embed_ple_at(&mut self, target: usize, token: u32) -> Result<()> {
        let config = self.config.clone();
        let ple = self
            .ple
            .as_mut()
            .ok_or_else(|| Qwen4Error::Config("no ple layer".into()))?;
        let weights = &self.weights.layers[ple.layer]
            .ple
            .as_ref()
            .ok_or_else(|| Qwen4Error::Tensor("ple".into()))?;
        let vocabs: Vec<usize> = weights.tables.iter().map(|table| table.vocab).collect();
        let ids = ple_ids(
            token,
            ple.history,
            ple.segment,
            config.eos,
            config.heads_per_ngram,
            &ple.multipliers,
            &vocabs,
        );
        ple.embedding.fill(0.0);
        // The bypass keeps the history advance below but skips every row read.
        if !self.ple_bypass {
            for head in 0..NGRAM_HEADS {
                let id = ids[head];
                // A prefill chunk pre-reads its unique rows into this map.
                let cached = self
                    .ple_chunk
                    .as_ref()
                    .and_then(|rows| rows.get(&(head, id)));
                if let Some(row) = cached {
                    let base = head * (config.ple_embed / NGRAM_HEADS);
                    ple.embedding[base..base + row.len()].copy_from_slice(row);
                    continue;
                }
                weights.tables[head].rows.row_into(id, &mut ple.row)?;
                let base = head * (config.ple_embed / NGRAM_HEADS);
                let row_len = ple.row.len();
                ple.embedding[base..base + row_len].copy_from_slice(&ple.row);
            }
        }
        ple_advance(&mut ple.history, &mut ple.segment, token, config.eos);
        // Write the f32 rows straight into the pool, no staging Vec per token.
        let target_bytes = &mut self.pool[target].as_mut_slice()[..ple.embedding.len() * 4];
        for (chunk, value) in target_bytes.chunks_exact_mut(4).zip(&ple.embedding) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

/// N-gram row ids for one token, pure so prefill can simulate a whole chunk.
fn ple_ids(
    token: u32,
    history: [u32; 3],
    segment: u32,
    eos: u32,
    heads_per_ngram: usize,
    multipliers: &[Vec<u64>],
    vocabs: &[usize],
) -> [usize; NGRAM_HEADS] {
    let mut shifted = [eos; 4];
    shifted[0] = token;
    shifted[1] = history[0];
    if segment >= 1 {
        shifted[2] = history[1];
    }
    if segment >= 2 {
        shifted[3] = history[2];
    }
    let mut ids = [0usize; NGRAM_HEADS];
    for head in 0..NGRAM_HEADS {
        let ngram = head / heads_per_ngram + 2;
        let mut mixed = 0u64;
        for shift in 0..ngram {
            mixed ^= u64::from(shifted[shift]).wrapping_mul(multipliers[head][shift]);
        }
        ids[head] = (mixed % vocabs[head] as u64) as usize;
    }
    ids
}

/// History advance after a token is embedded, shared by decode and simulation.
fn ple_advance(history: &mut [u32; 3], segment: &mut u32, token: u32, eos: u32) {
    history[2] = history[1];
    history[1] = history[0];
    history[0] = token;
    *segment = if token == eos {
        0
    } else {
        (*segment + 1).min(3)
    };
}

/// Ids for a token sequence starting from the given PLE state.
fn ple_chunk_ids(
    tokens: &[u32],
    history: [u32; 3],
    segment: u32,
    eos: u32,
    heads_per_ngram: usize,
    multipliers: &[Vec<u64>],
    vocabs: &[usize],
) -> Vec<[usize; NGRAM_HEADS]> {
    let mut history = history;
    let mut segment = segment;
    let mut out = Vec::with_capacity(tokens.len());
    for &token in tokens {
        out.push(ple_ids(
            token,
            history,
            segment,
            eos,
            heads_per_ngram,
            multipliers,
            vocabs,
        ));
        ple_advance(&mut history, &mut segment, token, eos);
    }
    out
}

/// Copies one 2048-wide stage buffer into a draft tap slot.
fn plan_tap(
    builder: &mut Builder<'_>,
    source: usize,
    offset: usize,
    taps: usize,
    slot: usize,
    hidden: usize,
) -> Result<()> {
    builder.emit(
        "dflash2_copy",
        Some(2),
        &[hidden as u32],
        vec![(source, 0, offset), (taps, 1, slot * hidden * 4)],
        [hidden.div_ceil(256), 1, 1],
        [256, 1, 1],
        false,
    )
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
            (state.conv_state, 2, state.conv_state_off),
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
            (state.gdn_state, 7, state.gdn_state_off),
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
    if let Some(lora) = &weights.lora {
        batch::emit_lora_qkv(
            builder,
            lora,
            temps.mixed,
            config.hidden,
            1,
            temps.q,
            temps.k,
            temps.v,
            config.heads * head_dim * 2,
            kv_dim,
            temps.lora_t,
        )?;
    }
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
    if config.has_qsa() {
        let indexer = weights
            .indexer
            .as_ref()
            .ok_or_else(|| Qwen4Error::Tensor("indexer".into()))?;
        let dim = config.qsa_head_dim;
        let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
        let k_offset = config.qsa_heads * dim;
        let pairs = config.rotary_dim() / 2;
        let eps = config.eps.to_bits();
        let blocks = temps.idx_words * 32;
        let top = config.qsa_top_blocks() as u32;
        let query_norm_weight = builder.upload_f32(&indexer.q_norm)?;
        let key_norm_weight = builder.upload_f32(&indexer.k_norm)?;
        builder.gemv(&indexer.index_qk, temps.mixed, temps.idx_qk, 0, idx_width)?;
        builder.emit(
            "qsa_prepare_queries",
            Some(3),
            &[
                1,
                config.qsa_heads as u32,
                dim as u32,
                idx_width as u32,
                pairs as u32,
                theta,
                eps,
            ],
            vec![
                (temps.idx_qk, 0, 0),
                (query_norm_weight, 1, 0),
                (temps.idx_q, 2, 0),
                (temps.position, 4, 0),
            ],
            [1, 1, 1],
            [config.qsa_heads * dim, 1, 1],
            false,
        )?;
        builder.emit(
            "qsa_pool_keys",
            Some(3),
            &[
                1,
                idx_width as u32,
                k_offset as u32,
                dim as u32,
                config.qsa_ratio as u32,
                pairs as u32,
                theta,
                eps,
            ],
            vec![
                (temps.idx_qk, 0, 0),
                (key_norm_weight, 1, 0),
                (state.qsa_keys, 2, 0),
                (temps.position, 4, 0),
                (state.qsa_open, 5, 0),
            ],
            [2, 1, 1],
            [dim, 1, 1],
            false,
        )?;
        builder.emit(
            "qsa_score_rows",
            Some(3),
            &[
                0,
                1,
                blocks as u32,
                1,
                config.qsa_heads as u32,
                dim as u32,
                config.qsa_ratio as u32,
            ],
            vec![
                (temps.idx_q, 0, 0),
                (state.qsa_keys, 1, 0),
                (temps.idx_scores, 2, 0),
                (temps.length, 4, 0),
            ],
            [blocks.div_ceil(64), 1, 1],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(16384);
        builder.emit(
            "qsa_select_rows",
            Some(3),
            &[
                1,
                blocks as u32,
                top,
                temps.idx_words as u32,
                config.qsa_ratio as u32,
                0,
            ],
            vec![
                (temps.idx_scores, 0, 0),
                (temps.length, 1, 0),
                (temps.idx_bitmap, 2, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.tgmem(1024);
        let q_width = config.heads * head_dim;
        let full = q_width * 2;
        let split_qsa =
            head_dim == 256 && config.qsa_ratio == 4 && config.heads == config.kv_heads * 8;
        if split_qsa {
            let words = temps.idx_bitmap;
            builder.emit(
                "qsa_attn_gather_split",
                Some(7),
                &[
                    head_dim as u32,
                    config.heads as u32,
                    config.kv_heads as u32,
                    kv_dim as u32,
                    q_width as u32,
                    full as u32,
                    1,
                    config.qsa_ratio as u32,
                    temps.idx_words as u32,
                    0,
                    32,
                ],
                vec![
                    (temps.qn, 0, 0),
                    (state.keys, 1, 0),
                    (state.values, 2, 0),
                    (temps.length, 3, 0),
                    (words, 4, 0),
                    (temps.idx_partial_out, 5, 0),
                    (temps.idx_partial_stats, 6, 0),
                ],
                [32, config.kv_heads, 1],
                [256, 1, 1],
                false,
            )?;
            builder.tgmem(4640);
            builder.emit(
                "qsa_attn_merge_rows",
                Some(4),
                &[
                    head_dim as u32,
                    config.heads as u32,
                    config.kv_heads as u32,
                    q_width as u32,
                    full as u32,
                    1,
                    32,
                    config.qsa_ratio as u32,
                    temps.idx_words as u32,
                    0,
                ],
                vec![
                    (temps.q, 0, 0),
                    (temps.idx_partial_out, 1, 0),
                    (temps.idx_partial_stats, 2, 0),
                    (temps.merged, 3, 0),
                ],
                [1, config.heads, 1],
                [256, 1, 1],
                false,
            )?;
        } else {
            builder.emit(
                "qsa_attn_gather_rows",
                Some(7),
                &[
                    head_dim as u32,
                    config.heads as u32,
                    config.kv_heads as u32,
                    kv_dim as u32,
                    q_width as u32,
                    full as u32,
                    1,
                    config.qsa_ratio as u32,
                    temps.idx_words as u32,
                    0,
                ],
                vec![
                    (temps.qn, 0, 0),
                    (state.keys, 1, 0),
                    (state.values, 2, 0),
                    (temps.length, 3, 0),
                    (temps.idx_bitmap, 4, 0),
                    (temps.q, 5, 0),
                    (temps.merged, 6, 0),
                ],
                [1, config.heads, 1],
                [256, 1, 1],
                false,
            )?;
            builder.tgmem(8256);
        }
    } else {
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
    }
    builder.gemv(&weights.o, temps.merged, temps.sub, 0, config.hidden)?;
    if let Some(lora) = &weights.lora {
        batch::emit_lora_o(
            builder,
            lora,
            temps.merged,
            config.heads * head_dim,
            1,
            temps.sub,
            config.hidden,
            temps.lora_t,
        )?;
    }
    Ok(())
}

/// Router, shared expert and the eight routed experts.
fn plan_moe(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::MoeWeights,
    temps: &Temps,
    state: &LayerBuf,
    layer: usize,
) -> Result<()> {
    plan_router(builder, config, weights, temps, state)?;
    plan_moe_experts(builder, config, weights, temps, layer)
}

/// Router logits and the shared-expert logit, one dispatch.
fn plan_router(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::MoeWeights,
    temps: &Temps,
    state: &LayerBuf,
) -> Result<()> {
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
    builder.emit(
        "q4_moe_route",
        Some(5),
        &[config.experts as u32, config.top_k as u32],
        vec![
            (temps.router_logits, 0, 0),
            (temps.shared_logit, 1, 0),
            (temps.chosen, 2, 0),
            (temps.weights, 3, 0),
            (temps.shared_scale, 4, 0),
        ],
        [1, 1, 1],
        [32, 1, 1],
        false,
    )
}

/// Gate-up activation and the down projection for the chosen experts.
fn plan_moe_experts(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::MoeWeights,
    temps: &Temps,
    layer: usize,
) -> Result<()> {
    let inter = config.moe_intermediate;
    let hidden = config.hidden;
    if let (Some(gt), Some(ut), Some(dt), Some(sgt), Some(sut), Some(sdt)) = (
        weights.gate_tiled.as_ref(),
        weights.up_tiled.as_ref(),
        weights.down_tiled.as_ref(),
        weights.shared_gate_tiled.as_ref(),
        weights.shared_up_tiled.as_ref(),
        weights.shared_down_tiled.as_ref(),
    ) {
        let gp = builder.weight(&gt.plane);
        let gm = builder.weight(&gt.meta);
        let up = builder.weight(&ut.plane);
        let um = builder.weight(&ut.meta);
        let sgp = builder.weight(&sgt.plane);
        let sgm = builder.weight(&sgt.meta);
        let sup = builder.weight(&sut.plane);
        let sum = builder.weight(&sut.meta);
        builder.emit(
            "q4_moe_gateup_act_tiled",
            Some(6),
            &[
                inter as u32,
                hidden as u32,
                config.group as u32,
                inter as u32,
                config.top_k as u32,
                config.experts as u32,
            ],
            vec![
                (gp, 0, 0),
                (gm, 1, 0),
                (up, 2, 0),
                (um, 3, 0),
                (temps.mixed, 4, 0),
                (temps.act, 5, 0),
                (temps.chosen, 7, 0),
                (sgp, 8, 0),
                (sgm, 9, 0),
                (sup, 10, 0),
                (sum, 11, 0),
                (temps.router_logits, 12, 0),
                (temps.shared_logit, 13, 0),
                (temps.weights, 14, 0),
                (temps.shared_scale, 15, 0),
                (temps.slot_tables[layer], 16, 0),
            ],
            [(config.top_k + 1) * (inter / 8), 1, 1],
            [128, 1, 1],
            false,
        )?;
        let dp = builder.weight(&dt.plane);
        let dm = builder.weight(&dt.meta);
        let sdp = builder.weight(&sdt.plane);
        let sdm = builder.weight(&sdt.meta);
        builder.emit(
            "q4_moe_down_tiled",
            Some(6),
            &[
                hidden as u32,
                inter as u32,
                config.group as u32,
                inter as u32,
                config.top_k as u32,
                config.hc as u32,
                config.experts as u32,
            ],
            vec![
                (dp, 0, 0),
                (dm, 1, 0),
                (temps.act, 2, 0),
                (temps.chosen, 3, 0),
                (temps.weights, 4, 0),
                (temps.routed, 5, 0),
                (sdp, 7, 0),
                (sdm, 8, 0),
                (temps.shared_scale, 9, 0),
                (temps.hidden, 10, 0),
                (temps.inject, 11, 0),
                (temps.slot_tables[layer], 12, 0),
            ],
            [hidden.div_ceil(16), 1, 1],
            [128, 1, 1],
            false,
        )?;
        return Ok(());
    }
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
            (temps.slot_tables[layer], 20, 0),
        ],
        [(config.top_k + 1) * (inter / 8), 1, 1],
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
            config.experts as u32,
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
            (temps.slot_tables[layer], 14, 0),
        ],
        [hidden.div_ceil(16), 1, 1],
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
            (temps.ple_rms, 6, 0),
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

/// Builds the layer-major chunk plan over the per-token buffers.
#[allow(clippy::too_many_arguments)]
fn plan_prefill(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &Qwen4Weights,
    tokens: &[Temps],
    layers: &[LayerBuf],
    scan: &Temps,
    count: usize,
    eps: u32,
    scale_q: u32,
    one: u32,
    rotary: usize,
    theta: u32,
) -> Result<(Vec<PrefillLayer>, Vec<Range<usize>>)> {
    let chunk = tokens.len();
    let conv_dim = config.gdn_conv_dim();
    let value_dim = config.gdn_value();
    let key_dim = config.gdn_key();
    let value_heads = config.gdn_value_heads;
    let group = (value_heads / config.gdn_key_heads) as u32;
    builder.begin_prefill();
    let mut plans = Vec::with_capacity(config.layers);
    for (index, layer) in weights.layers.iter().enumerate() {
        let state = &layers[index];
        let phase = if let Some(gdn) = &layer.gdn {
            let conv = builder.upload_f32(&gdn.conv)?;
            let a_log = builder.upload_f32(&gdn.a_log)?;
            let dt_bias = builder.upload_f32(&gdn.dt_bias)?;
            let norm = builder.upload_f32(&gdn.norm)?;
            let norm_attn = builder.upload_f32(&layer.attn_hc.norm)?;
            let norm_mlp = builder.upload_f32(&layer.mlp_hc.norm)?;
            // One pass per token writes the chunk-wide projection buffers.
            let mut heads = Vec::with_capacity(chunk);
            for (at, view) in tokens.iter().enumerate() {
                let at_step = builder.prefill.len();
                if let Some(ple) = &layer.ple {
                    plan_ple(builder, config, ple, view, state, eps)?;
                }
                plan_hyper(builder, &layer.attn_hc, view, norm_attn, eps, true, None)?;
                builder.gemv_batch(
                    view.mixed,
                    &[
                        (&gdn.in_qkv, scan.qkv, at * conv_dim * 4, conv_dim),
                        (&gdn.in_z, scan.z, at * value_dim * 4, value_dim),
                        (&gdn.in_a, scan.a, at * value_heads * 4, value_heads),
                        (&gdn.in_b, scan.b, at * value_heads * 4, value_heads),
                    ],
                )?;
                heads.push(at_step..builder.prefill.len());
            }
            // The conv and delta scans hold one state across the whole chunk.
            let scan_start = builder.prefill.len();
            builder.emit(
                "q4_gdn_conv_scan",
                Some(7),
                &[
                    conv_dim as u32,
                    config.gdn_conv as u32,
                    (config.gdn_conv - 1) as u32,
                    config.gdn_key_dim as u32,
                    config.gdn_key_heads as u32,
                    value_heads as u32,
                    chunk as u32,
                    scale_q,
                    one,
                ],
                vec![
                    (scan.qkv, 0, 0),
                    (conv, 1, 0),
                    (state.conv_state, 2, state.conv_state_off),
                    (scan.conv_out, 3, 0),
                    (scan.q2, 4, 0),
                    (scan.k2, 5, 0),
                    (count, 8, 0),
                ],
                [chunk * (config.gdn_key_heads * 2 + value_heads), 1, 1],
                [config.gdn_key_dim, 1, 1],
                false,
            )?;
            builder.emit(
                "q4_gdn_conv_advance",
                Some(2),
                &[conv_dim as u32, (config.gdn_conv - 1) as u32, chunk as u32],
                vec![
                    (scan.qkv, 0, 0),
                    (state.conv_state, 1, state.conv_state_off),
                    (count, 3, 0),
                ],
                [conv_dim, 1, 1],
                [256, 1, 1],
                true,
            )?;
            builder.emit(
                "q4_gdn_scan",
                Some(9),
                &[
                    key_dim as u32,
                    config.gdn_value_dim as u32,
                    group,
                    chunk as u32,
                    conv_dim as u32,
                    value_heads as u32,
                    value_heads as u32,
                ],
                vec![
                    (scan.q2, 0, 0),
                    (scan.k2, 1, 0),
                    (scan.conv_out, 2, 0),
                    (scan.a, 3, 0),
                    (scan.b, 4, 0),
                    (a_log, 5, 0),
                    (dt_bias, 6, 0),
                    (state.gdn_state, 7, state.gdn_state_off),
                    (scan.delta, 8, 0),
                    (count, 10, 0),
                ],
                [value_heads, 1, 1],
                [config.gdn_value_dim * 4, 1, 1],
                false,
            )?;
            let scan_range = scan_start..builder.prefill.len();
            let mut tails = Vec::with_capacity(chunk);
            for (at, view) in tokens.iter().enumerate() {
                let at_step = builder.prefill.len();
                builder.emit(
                    "q4_gated_norm",
                    Some(7),
                    &[config.gdn_value_dim as u32, eps],
                    vec![
                        (scan.delta, 0, at * value_dim * 4),
                        (scan.z, 1, at * value_dim * 4),
                        (norm, 2, 0),
                        (scan.gated, 3, at * value_dim * 4),
                        (scan.gated_h, 4, at * value_dim * 2),
                    ],
                    [value_heads, 1, 1],
                    [config.gdn_value_dim, 1, 1],
                    false,
                )?;
                builder.gemv_at(
                    &gdn.out_proj,
                    scan.gated,
                    at * value_dim * 4,
                    view.sub,
                    0,
                    config.hidden,
                )?;
                plan_hyper(
                    builder,
                    &layer.mlp_hc,
                    view,
                    norm_mlp,
                    eps,
                    true,
                    Some(view.sub),
                )?;
                plan_router(builder, config, &layer.moe, view, state)?;
                tails.push(at_step..builder.prefill.len());
            }
            PrefillPhase::Gdn {
                heads,
                scan: scan_range,
                tails,
            }
        } else if let Some(attn) = &layer.attn {
            let norm_attn = builder.upload_f32(&layer.attn_hc.norm)?;
            let norm_mlp = builder.upload_f32(&layer.mlp_hc.norm)?;
            // Attention has no shared recurrence, so each token stays one block.
            let mut blocks = Vec::with_capacity(chunk);
            for view in tokens {
                let at_step = builder.prefill.len();
                if let Some(ple) = &layer.ple {
                    plan_ple(builder, config, ple, view, state, eps)?;
                }
                plan_hyper(builder, &layer.attn_hc, view, norm_attn, eps, true, None)?;
                plan_attn(builder, config, attn, view, state, rotary, theta)?;
                plan_hyper(
                    builder,
                    &layer.mlp_hc,
                    view,
                    norm_mlp,
                    eps,
                    true,
                    Some(view.sub),
                )?;
                plan_router(builder, config, &layer.moe, view, state)?;
                blocks.push(at_step..builder.prefill.len());
            }
            PrefillPhase::Block(blocks)
        } else {
            return Err(Qwen4Error::Config(format!("layer {index} has no mixer")));
        };
        // MoE runs after the routed union is known, one block per token.
        let mut moe = Vec::with_capacity(chunk);
        for view in tokens {
            let at = builder.prefill.len();
            plan_moe_experts(builder, config, &layer.moe, view, index)?;
            moe.push(at..builder.prefill.len());
        }
        plans.push(PrefillLayer { phase, moe });
    }
    // Every slot gets its own tail so runtime can pick whichever token finishes last.
    let mut finals = Vec::with_capacity(chunk);
    let norm = builder.upload_f32(&weights.final_mixer.norm)?;
    for view in tokens {
        let at = builder.prefill.len();
        plan_hyper(builder, &weights.final_mixer, view, norm, eps, false, None)?;
        builder.gemv(&weights.lm_head, view.mixed, view.logits, 0, config.vocab)?;
        finals.push(at..builder.prefill.len());
    }
    builder.prefill_on = false;
    Ok((plans, finals))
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

impl Drop for Qwen4Gpu {
    fn drop(&mut self) {
        // End the pool's residency request before its buffers drop.
        if let Some(set) = self.residency.take() {
            set.end();
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    // Chunk simulation must match applying the id rule token by token.
    #[test]
    fn ple_chunk_ids_match_sequential_application() {
        let multipliers: Vec<Vec<u64>> = (0..NGRAM_HEADS)
            .map(|head| {
                (0..4)
                    .map(|shift| 0x9E37_79B9_7F4A_7C15u64 ^ ((head * 31 + shift * 7) as u64))
                    .collect()
            })
            .collect();
        let vocabs: Vec<usize> = (0..NGRAM_HEADS).map(|head| 97 + head * 13).collect();
        let tokens = [11u32, 42, 7, 99, 2, 11, 42, 7, 2, 5];
        let eos = 2u32;
        let simulated = ple_chunk_ids(
            tokens.as_slice(),
            [3, 4, 5],
            1,
            eos,
            8,
            &multipliers,
            &vocabs,
        );
        let mut history = [3u32, 4, 5];
        let mut segment = 1u32;
        for (at, &token) in tokens.iter().enumerate() {
            // Independent re-derivation of the mixing rule for this token.
            let mut shifted = [eos; 4];
            shifted[0] = token;
            shifted[1] = history[0];
            if segment >= 1 {
                shifted[2] = history[1];
            }
            if segment >= 2 {
                shifted[3] = history[2];
            }
            for head in 0..NGRAM_HEADS {
                let ngram = head / 8 + 2;
                let mut mixed = 0u64;
                for shift in 0..ngram {
                    mixed ^= u64::from(shifted[shift]).wrapping_mul(multipliers[head][shift]);
                }
                assert_eq!(simulated[at][head], (mixed % vocabs[head] as u64) as usize);
            }
            ple_advance(&mut history, &mut segment, token, eos);
        }
        // An eos token resets the segment, so the next token sees padding again.
        assert_eq!(segment, 1);
    }

    fn jitter(len: usize, seed: u32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let value = (index as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(seed.wrapping_mul(1_013_904_223));
                (value % 199) as f32 / 199.0 - 0.5
            })
            .collect()
    }

    fn put(buffer: &mut Buffer, values: &[f32]) {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        buffer.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    }

    fn put_u32(buffer: &mut Buffer, values: &[u32]) {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        buffer.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    }

    fn bytes(buffer: &Buffer, len: usize) -> Vec<u8> {
        buffer.as_slice()[..len].to_vec()
    }

    fn run(
        queue: &CommandQueue,
        pipeline: &ComputePipeline,
        binds: &[(&Buffer, usize, usize)],
        grid: [usize; 3],
        threads: [usize; 3],
        exact: bool,
    ) {
        let command = queue.command_buffer().unwrap();
        {
            let encoder = command.compute().unwrap();
            encoder.set_pipeline(pipeline);
            for (buffer, offset, index) in binds {
                encoder.set_buffer(buffer, *offset, *index).unwrap();
            }
            if exact {
                encoder.dispatch_threads(grid, threads);
            } else {
                encoder.dispatch(grid, threads);
            }
        }
        command.commit();
        command.wait_until_completed();
        command.check().unwrap();
    }

    #[test]
    #[allow(clippy::similar_names)]
    fn chunked_gdn_kernels_match_sequential_dispatches() {
        let Some(device) = Device::system_default().ok() else {
            return;
        };
        let library = shader_library(&device).unwrap();
        let queue = device.cached_queue().unwrap();
        let conv_norm = device
            .cached_pipeline(&library, "q4_gdn_conv_norm")
            .unwrap();
        let conv_scan = device
            .cached_pipeline(&library, "q4_gdn_conv_scan")
            .unwrap();
        let advance = device
            .cached_pipeline(&library, "q4_gdn_conv_advance")
            .unwrap();
        let delta = device.cached_pipeline(&library, "q4_gdn_delta").unwrap();
        let scan = device.cached_pipeline(&library, "q4_gdn_scan").unwrap();
        let key_heads = 1usize;
        let value_heads = 2usize;
        let key_dim = 32usize;
        let value_dim = 32usize;
        let history = 3usize;
        let taps = 4usize;
        let tokens = 3usize;
        let channels = key_heads * key_dim * 2 + value_heads * value_dim;
        let groups = key_heads * 2 + value_heads;
        let scale = (1.0f32 / (key_dim as f32).sqrt()).to_bits();
        let one = 1.0f32.to_bits();
        let mut qkv = device.allocate(tokens * channels * 4).unwrap();
        put(&mut qkv, &jitter(tokens * channels, 3));
        let mut weight = device.allocate(channels * taps * 4).unwrap();
        put(&mut weight, &jitter(channels * taps, 5));
        let mut conv = device.allocate(history * channels * 4).unwrap();
        let init = jitter(history * channels, 7);
        put(&mut conv, &init);
        let mut seq_state = device.allocate(history * channels * 4).unwrap();
        put(&mut seq_state, &init);
        let mut chunk_state = device.allocate(history * channels * 4).unwrap();
        put(&mut chunk_state, &init);
        let seq_out = device.allocate(tokens * channels * 4).unwrap();
        let chunk_out = device.allocate(tokens * channels * 4).unwrap();
        let seq_q2 = device.allocate(tokens * key_dim * 4).unwrap();
        let chunk_q2 = device.allocate(tokens * key_dim * 4).unwrap();
        let seq_k2 = device.allocate(tokens * key_dim * 4).unwrap();
        let chunk_k2 = device.allocate(tokens * key_dim * 4).unwrap();
        let mut params = device.allocate(256 * 8).unwrap();
        let mut count = device.allocate(4).unwrap();
        // Sequential conv, one token and one state advance at a time.
        for token in 0..tokens {
            put_u32(
                &mut params,
                &[
                    channels as u32,
                    taps as u32,
                    history as u32,
                    key_dim as u32,
                    key_heads as u32,
                    value_heads as u32,
                    scale,
                    one,
                ],
            );
            run(
                queue,
                &conv_norm,
                &[
                    (&qkv, token * channels * 4, 0),
                    (&weight, 0, 1),
                    (&seq_state, 0, 2),
                    (&seq_out, token * channels * 4, 3),
                    (&seq_q2, token * key_dim * 4, 4),
                    (&seq_k2, token * key_dim * 4, 5),
                    (&params, 0, 7),
                ],
                [groups, 1, 1],
                [key_dim, 1, 1],
                false,
            );
        }
        // Chunked conv holds the state still, then advances it once.
        put_u32(
            &mut params,
            &[
                channels as u32,
                taps as u32,
                history as u32,
                key_dim as u32,
                key_heads as u32,
                value_heads as u32,
                tokens as u32,
                scale,
                one,
            ],
        );
        put_u32(&mut count, &[tokens as u32]);
        run(
            queue,
            &conv_scan,
            &[
                (&qkv, 0, 0),
                (&weight, 0, 1),
                (&chunk_state, 0, 2),
                (&chunk_out, 0, 3),
                (&chunk_q2, 0, 4),
                (&chunk_k2, 0, 5),
                (&params, 0, 7),
                (&count, 0, 8),
            ],
            [tokens * groups, 1, 1],
            [key_dim, 1, 1],
            false,
        );
        put_u32(
            &mut params,
            &[channels as u32, history as u32, tokens as u32],
        );
        run(
            queue,
            &advance,
            &[
                (&qkv, 0, 0),
                (&chunk_state, 0, 1),
                (&params, 0, 2),
                (&count, 0, 3),
            ],
            [channels, 1, 1],
            [256, 1, 1],
            true,
        );
        assert_eq!(
            bytes(&seq_out, tokens * channels * 4),
            bytes(&chunk_out, tokens * channels * 4)
        );
        assert_eq!(
            bytes(&seq_q2, tokens * key_dim * 4),
            bytes(&chunk_q2, tokens * key_dim * 4)
        );
        assert_eq!(
            bytes(&seq_k2, tokens * key_dim * 4),
            bytes(&chunk_k2, tokens * key_dim * 4)
        );
        assert_eq!(
            bytes(&seq_state, history * channels * 4),
            bytes(&chunk_state, history * channels * 4)
        );
        // Delta scan over inputs both paths can share.
        let mut q = device.allocate(tokens * key_dim * 4).unwrap();
        put(&mut q, &jitter(tokens * key_dim, 11));
        let mut k = device.allocate(tokens * key_dim * 4).unwrap();
        put(&mut k, &jitter(tokens * key_dim, 13));
        let mut a = device.allocate(tokens * value_heads * 4).unwrap();
        put(&mut a, &jitter(tokens * value_heads, 17));
        let mut b = device.allocate(tokens * value_heads * 4).unwrap();
        put(&mut b, &jitter(tokens * value_heads, 19));
        let mut a_log = device.allocate(value_heads * 4).unwrap();
        put(&mut a_log, &jitter(value_heads, 23));
        let mut dt_bias = device.allocate(value_heads * 4).unwrap();
        put(&mut dt_bias, &jitter(value_heads, 29));
        let matrix = value_heads * 128 * value_dim;
        let mut seq_matrix = device.allocate(matrix * 4).unwrap();
        let mut chunk_matrix = device.allocate(matrix * 4).unwrap();
        let init_state = jitter(matrix, 31);
        put(&mut seq_matrix, &init_state);
        put(&mut chunk_matrix, &init_state);
        let seq_delta = device
            .allocate(tokens * value_heads * value_dim * 4)
            .unwrap();
        let chunk_delta = device
            .allocate(tokens * value_heads * value_dim * 4)
            .unwrap();
        let group = (value_heads / key_heads) as u32;
        let v_offset = 2 * key_heads * key_dim;
        for token in 0..tokens {
            put_u32(&mut params, &[key_dim as u32, value_dim as u32, group]);
            run(
                queue,
                &delta,
                &[
                    (&q, token * key_dim * 4, 0),
                    (&k, token * key_dim * 4, 1),
                    (&seq_out, (token * channels + v_offset) * 4, 2),
                    (&a, token * value_heads * 4, 3),
                    (&b, token * value_heads * 4, 4),
                    (&a_log, 0, 5),
                    (&dt_bias, 0, 6),
                    (&seq_matrix, 0, 7),
                    (&seq_delta, token * value_heads * value_dim * 4, 8),
                    (&params, 0, 9),
                ],
                [value_heads, 1, 1],
                [value_dim * 4, 1, 1],
                false,
            );
        }
        put_u32(
            &mut params,
            &[
                key_dim as u32,
                value_dim as u32,
                group,
                tokens as u32,
                channels as u32,
                value_heads as u32,
                value_heads as u32,
            ],
        );
        run(
            queue,
            &scan,
            &[
                (&q, 0, 0),
                (&k, 0, 1),
                (&chunk_out, 0, 2),
                (&a, 0, 3),
                (&b, 0, 4),
                (&a_log, 0, 5),
                (&dt_bias, 0, 6),
                (&chunk_matrix, 0, 7),
                (&chunk_delta, 0, 8),
                (&params, 0, 9),
                (&count, 0, 10),
            ],
            [value_heads, 1, 1],
            [value_dim * 4, 1, 1],
            false,
        );
        assert_eq!(
            bytes(&seq_delta, tokens * value_heads * value_dim * 4),
            bytes(&chunk_delta, tokens * value_heads * value_dim * 4)
        );
        assert_eq!(
            bytes(&seq_matrix, matrix * 4),
            bytes(&chunk_matrix, matrix * 4)
        );
    }

    #[test]
    fn top_k_breaks_ties_by_low_index() {
        let logits = [0.5f32, 2.0, 2.0, -1.0];
        let bytes = logits
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(super::top_k_experts(&bytes, 4, 2), vec![1, 2]);
        assert_eq!(super::top_k_experts(&bytes, 4, 3), vec![1, 2, 0]);
    }

    #[test]
    fn slot_policy_keeps_residents_and_evicts_oldest() {
        let held = [Some(1), Some(2), Some(3), Some(4)];
        let last = [10, 4, 7, 1];
        let (kept, uploads) = super::assign_slots(&held, &last, &[1, 2, 5, 6]);
        assert_eq!(kept, vec![0, 1]);
        assert_eq!(uploads, vec![(5, 3), (6, 2)]);
    }

    #[test]
    fn slot_tables_round_trip_non_identity_placements() {
        let slots = [7u32, 0, 255, 12];
        let bytes = encode_slots(&slots);
        assert_eq!(bytes.len(), slots.len() * 4);
        assert_eq!(decode_slots(&bytes), slots);
    }

    #[test]
    fn gdn_state_codec_round_trips_with_small_error_and_preserves_nan() {
        let values = 64usize;
        let mut raw = Vec::with_capacity(values * 4);
        for index in 0..32 {
            let value = (index as f32 - 16.0) * 0.0625;
            raw.extend_from_slice(&value.to_le_bytes());
        }
        for index in 0..32 {
            let value = if index == 5 {
                f32::NAN
            } else {
                (index as f32).sin() * 3.0
            };
            raw.extend_from_slice(&value.to_le_bytes());
        }
        let encoded = encode_gdn_section(&raw);
        assert_eq!(encoded.len(), gdn_compressed_len(raw.len()));
        assert!(encoded.len() < raw.len());
        let mut decoded = vec![0u8; raw.len()];
        decode_gdn_section(&encoded, &mut decoded).expect("decode");
        for index in 0..32 {
            let at = index * 4;
            let want = f32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
            let got = f32::from_le_bytes(decoded[at..at + 4].try_into().unwrap());
            assert!(
                (want - got).abs() < 0.02,
                "block 0 value {index}: {want} vs {got}"
            );
        }
        for index in 0..32 {
            let at = (32 + index) * 4;
            let got = f32::from_le_bytes(decoded[at..at + 4].try_into().unwrap());
            assert!(got.is_nan(), "nan block value {index} came back as {got}");
        }
        let mut wrong = vec![0u8; raw.len()];
        assert!(decode_gdn_section(&encoded[..encoded.len() - 1], &mut wrong).is_err());
    }
}
