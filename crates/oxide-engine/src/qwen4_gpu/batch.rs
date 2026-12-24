//! One-chunk batched plan: every dense projection runs over 128-row tiles.
//!
//! The decode plan rewrites the same dispatch list per token; this one walks a
//! chunk row-major so one weight read feeds a whole tile. The recurrent scans,
//! the router, the expert sort and the reduce all stay chunk-wide.

use oxide_ops::quant_kernels::GpuAffine;

use super::{Builder, LayerBuf};
use crate::qwen4::{AttnLora, HyperWeights, Qwen4Config, Qwen4Weights, Result};

const HALF_HYPER_DOWN: bool = true;
const HALF_GDN: bool = true;
const HALF_GDN_AB: bool = true;
const HALF_GDN_OUT: bool = true;
const HALF_ATTN: bool = true;
const HALF_SHARED: bool = true;
const HALF_PLE: bool = true;

/// Scratch a chunk owns, by pool index.
#[derive(Clone)]
pub(super) struct BatchTiles {
    pub rows: usize,
    pub cpad: usize,
    pub lora_merged: bool,
    pub moe_tiled: bool,
    /// First PLE step, so earlier layers can run while PLE rows are staged.
    pub ple_start: Option<usize>,
    /// Step index after each plan block, so a profile can cut the list.
    pub hidden: usize,
    pub wide: usize,
    pub hc: usize,
    pub down_ld: usize,
    pub hidden_buf: usize,
    pub normed: usize,
    pub normed_h: usize,
    pub down: usize,
    pub up: usize,
    pub up_h: usize,
    pub inject: usize,
    pub mixed: usize,
    pub mixed_h: usize,
    pub sub: usize,
    pub qkv: usize,
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub gdn_den: usize,
    pub gdn_decay: usize,
    pub ab_ld: usize,
    pub conv_out: usize,
    pub q2: usize,
    pub k2: usize,
    pub delta: usize,
    pub gated: usize,
    pub gated_h: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub qn: usize,
    pub merged: usize,
    pub merged_h: usize,
    pub lora_t: usize,
    pub router: usize,
    pub shared_logit: usize,
    pub chosen: usize,
    pub wts: usize,
    pub shared_scale: usize,
    pub counts: usize,
    pub offsets: usize,
    pub padded: usize,
    pub cursor: usize,
    pub assign: usize,
    pub slot: usize,
    pub pw: usize,
    pub gate: usize,
    pub act_h: usize,
    pub act_sums: usize,
    pub partial: usize,
    pub shared_gate: usize,
    pub shared_up: usize,
    pub shared_act: usize,
    pub shared_act_h: usize,
    pub shared_down: usize,
    pub logits: usize,
    pub count: usize,
    pub positions: usize,
    pub lengths: usize,
    pub emb: usize,
    pub emb_h: usize,
    pub ple_key: usize,
    pub ple_value: usize,
    pub ple_gated: usize,
    pub ple_rms: usize,
    pub gemm_partial: usize,
    pub split_room: usize,
    pub idx_qk: usize,
    pub idx_q: usize,
    pub idx_scores: usize,
    pub idx_bitmap: usize,
    pub idx_group: usize,
    pub idx_guard: usize,
    pub idx_run: usize,
    pub taps: usize,
    /// Blocks one bitmap word covers, and the word count for the full context.
    pub idx_words: usize,
    pub moe_x_h: usize,
    pub moe_x_f: usize,
    pub act_f: usize,
    pub moe_x_sums: usize,
    pub moe_tiles: usize,
    pub moe_args: usize,
    pub moe_chain: usize,
    pub tiled_table: usize,
    pub tiled_sums: usize,
    pub tiled_counters: usize,
    pub hyper_gate: usize,
    pub row_tokens: usize,
    pub argmax_vals: usize,
    pub argmax_idx: usize,
    /// Per-layer tapes kept to commit an accepted verify prefix.
    pub tape_qkv: Vec<usize>,
    pub tape_a: Vec<usize>,
    pub tape_b: Vec<usize>,
    pub tape_idx_qk: Vec<usize>,
    pub tape_tree_bkey: Vec<usize>,
    pub tape_qkv_off: Vec<usize>,
    pub tape_a_off: Vec<usize>,
    pub tape_b_off: Vec<usize>,
    pub tape_gdn_q2: Vec<usize>,
    pub tape_gdn_k2: Vec<usize>,
    pub tape_gdn_conv: Vec<usize>,
    pub tape_gdn_q2_off: Vec<usize>,
    pub tape_gdn_k2_off: Vec<usize>,
    pub tape_gdn_conv_off: Vec<usize>,
    pub gdn_ngdn: usize,
    pub tape_ple_gated: usize,
    pub tape_ple_rms: usize,
    /// Tree verify scratch and metadata.
    pub tree: bool,
    pub tree_anc: usize,
    pub tree_depth: usize,
    pub tree_attended: usize,
    pub tree_path: usize,
    pub tree_commit_positions: usize,
    pub idx_blocks: usize,
    pub idx_row_counts: usize,
    pub row_slots: usize,
    pub gdn_tz: usize,
    pub gdn_tc: usize,
    pub gdn_conv_w: Vec<usize>,
    pub gdn_a_log: Vec<usize>,
    pub gdn_dt_bias: Vec<usize>,
    pub gdn_a_log_off: Vec<usize>,
    pub gdn_dt_bias_off: Vec<usize>,
    pub qsa_k_norm: Vec<usize>,
    pub ple_norm_conv: usize,
    pub ple_conv_w: usize,
}

impl BatchTiles {
    /// Output rows the split-K scratch can hold, which caps the slice count.
    fn split_room(&self) -> usize {
        self.down_ld * SMALL_SLICES
    }
}

/// Emits a tensor-core GEMM over `batch` rows.
#[allow(clippy::too_many_arguments)]
fn gemm(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    gemm_n(
        builder,
        tiles,
        tensor,
        tensor.rows,
        x,
        x_off,
        x_ld,
        y,
        ld,
        batch,
    )
}

/// Row tile of the small-batch GEMM, matching `gemm_q4_row8`.
const SMALL_TILE: usize = 8;

/// Whether a starved small-batch GEMM splits K.
const GEMM8_SPLIT: bool = true;

/// Batches at or under this many rows skip the 128-row tile.
const SMALL_BATCH: usize = 64;

// Rows at or under this use the grouped expert tiles; wider chunks go fused.
const MOE_MID_ROWS: usize = 2048;

/// Rows per expert pad, kept small while the block fits the 16-row gather.
const MOE_SMALL_ROWS: usize = 32;

/// Small-batch GEMM: eight rows per threadgroup, 128 columns, one dispatch.
#[allow(clippy::too_many_arguments)]
fn gemm8(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    let mut binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, x_off),
        (y, 4, 0),
    ];
    for (slot, value) in [
        (5usize, tensor.cols as u32),
        (6, tensor.group as u32),
        (7, n as u32),
        (8, batch as u32),
        (9, ld as u32),
        (10, x_ld as u32),
        (11, 0),
        (12, 0),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    builder.emit(
        "gemm_q4_row8",
        None,
        &[],
        binds,
        [ld.div_ceil(128), batch.div_ceil(SMALL_TILE), 1],
        [128, 1, 1],
        false,
    )
}

/// Small-batch split-K: the eight-row tile over K slices, summed in slice order.
///
/// The row8 kernel always stores a whole 8-row tile, so a slice's partials are
/// packed at that width and the reduce walks rows inside each slice.
#[allow(clippy::too_many_arguments)]
fn gemm8_split(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    partial: usize,
    room: usize,
) -> Result<()> {
    let padded = batch.div_ceil(SMALL_TILE) * SMALL_TILE;
    let stride = padded * ld;
    let x_tiles = ld.div_ceil(128);
    let base = x_tiles * batch.div_ceil(SMALL_TILE);
    let max_slices = (room / ld.max(1)).clamp(1, SMALL_SLICES);
    let mut slices = 1usize;
    while slices * 2 <= max_slices && base * slices < 256 {
        slices *= 2;
    }
    if slices == 1 {
        return gemm8(builder, tensor, n, x, x_off, x_ld, y, ld, batch);
    }
    let span = tensor.cols.div_ceil(slices * 32) * 32;
    let mut binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, x_off),
        (partial, 4, 0),
    ];
    for (slot, value) in [
        (5usize, tensor.cols as u32),
        (6, tensor.group as u32),
        (7, n as u32),
        (8, batch as u32),
        (9, ld as u32),
        (10, x_ld as u32),
        (11, span as u32),
        (12, stride as u32),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    builder.emit(
        "gemm_q4_row8",
        None,
        &[],
        binds,
        [ld.div_ceil(128), batch.div_ceil(SMALL_TILE), slices],
        [128, 1, 1],
        false,
    )?;
    builder.emit(
        "gemm_q4_reduce_rows",
        Some(0),
        &[slices as u32, batch as u32, ld as u32, stride as u32],
        vec![(partial, 1, 0), (y, 2, 0)],
        [(batch * ld).div_ceil(256), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Whether a dense tensor takes the small-M 4-bit MPP tile.
fn small_dense_ok(tensor: &GpuAffine, n: usize) -> bool {
    n >= 32 && tensor.bits == 4 && tensor.group == 64 && tensor.side_bf16 && tensor.cols % 64 == 0
}

/// Picks split-K slices so narrow small-M projections fill the GPU.
fn small_dense_slices(tiles: &BatchTiles, n: usize, ld: usize, batch: usize, cols: usize) -> usize {
    let ntiles = n.div_ceil(64).max(1);
    let stride = batch * ld;
    let cap_mem = (tiles.cpad * tiles.split_room) / stride.max(1);
    let cap = cap_mem.min(cols / 32).clamp(1, 64);
    let mut slices = 1usize;
    while slices * 2 <= cap && ntiles * slices < 128 {
        slices *= 2;
    }
    slices
}

/// Small-M dense GEMM over 4-bit weights, with optional fixed-order K slices.
#[allow(clippy::too_many_arguments)]
fn gemm_q4_small_sliced(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    slices: usize,
    partial: usize,
) -> Result<()> {
    let span = if slices > 1 {
        tensor.cols.div_ceil(slices * 32) * 32
    } else {
        0
    };
    let stride = batch * ld;
    let packed = builder.weight(&tensor.packed);
    let scales = builder.weight(&tensor.scales);
    let biases = builder.weight(&tensor.biases);
    let binds = vec![
        (x, 0, x_off),
        (packed, 1, tensor.packed_offset),
        (scales, 2, tensor.scales_offset),
        (biases, 3, tensor.biases_offset),
        (if slices > 1 { partial } else { y }, 4, 0),
    ];
    builder.emit(
        "gemm_q4_small",
        Some(5),
        &[
            tensor.cols as u32,
            n as u32,
            batch as u32,
            ld as u32,
            x_ld as u32,
            span as u32,
            if slices > 1 { stride as u32 } else { 0 },
        ],
        binds,
        [n.div_ceil(64), 1, slices],
        [64, 1, 1],
        false,
    )?;
    builder.tgmem(8192);
    if slices > 1 {
        builder.emit(
            "gemm_q4_reduce_rows",
            Some(0),
            &[slices as u32, batch as u32, ld as u32, stride as u32],
            vec![(partial, 1, 0), (y, 2, 0)],
            [(batch * ld).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    let _ = tiles;
    Ok(())
}

/// Emits the Table16 preparation for an eight-row input.
fn prepare_tiled(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    x: usize,
    x_off: usize,
    x_ld: usize,
    rows: usize,
    width: usize,
) -> Result<()> {
    if rows > 8 {
        builder.emit(
            "dense_prepare16_dual",
            Some(3),
            &[width as u32, x_ld as u32, x_off as u32, rows as u32],
            vec![
                (x, 0, 0),
                (tiles.tiled_table, 1, 0),
                (tiles.tiled_sums, 2, 0),
            ],
            [width.div_ceil(32), 2, 1],
            [128, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "dense_prepare16",
            Some(3),
            &[width as u32, x_ld as u32, x_off as u32, rows as u32],
            vec![
                (x, 0, 0),
                (tiles.tiled_table, 1, 0),
                (tiles.tiled_sums, 2, 0),
            ],
            [width.div_ceil(32), 1, 1],
            [128, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// Converts a float activation run to half for the half-input dense path.
fn cast_half(builder: &mut Builder<'_>, src: usize, dst: usize, count: usize) -> Result<()> {
    builder.emit(
        "f32_to_half_rows",
        Some(2),
        &[count as u32],
        vec![(src, 0, 0), (dst, 1, 0)],
        [count.div_ceil(256).max(1), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Attention output projection, half input for prefill chunks and tiled float for verify.
fn attn_out_gemm(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    attn: &crate::qwen4::AttnWeights,
    rows: usize,
    q_width: usize,
    hidden: usize,
) -> Result<()> {
    let base = if rows > 16 {
        if HALF_ATTN && rows > SMALL_BATCH && !pref_inputs_fp32() {
            cast_half(builder, tiles.merged, tiles.merged_h, rows * q_width)?;
            gemm_half_input(
                builder,
                tiles,
                &attn.o,
                tiles.merged_h,
                tiles.merged,
                0,
                q_width,
                tiles.sub,
                tiles.hidden,
                rows,
            )
        } else {
            gemm(
                builder,
                tiles,
                &attn.o,
                tiles.merged,
                0,
                q_width,
                tiles.sub,
                tiles.hidden,
                rows,
            )
        }
    } else {
        prepare_tiled(builder, tiles, tiles.merged, 0, q_width, rows, q_width)?;
        gemm(
            builder,
            tiles,
            &attn.o,
            tiles.merged,
            0,
            q_width,
            tiles.sub,
            hidden,
            rows,
        )
    };
    base?;
    if let Some(lora) = &attn.lora {
        if !(lora.prefill_merged && rows > SMALL_BATCH && attn.o.w16.is_some()) {
            emit_lora_o(
                builder,
                lora,
                tiles.merged,
                q_width,
                rows,
                tiles.sub,
                tiles.hidden,
                tiles.lora_t,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_lora_qkv(
    builder: &mut Builder<'_>,
    lora: &AttnLora,
    x: usize,
    x_ld: usize,
    rows: usize,
    q: usize,
    k: usize,
    v: usize,
    q_ld: usize,
    kv_ld: usize,
    t: usize,
) -> Result<()> {
    let a = builder.weight(&lora.qkv_a);
    let b = builder.weight(&lora.qkv_b);

    let down_x4 = lora.rank % 4 == 0;
    if down_x4 && rows <= 8 && x_ld <= 2048 {
        builder.emit(
            "lora_down_x1",
            Some(3),
            &[x_ld as u32, rows as u32, x_ld as u32, 96u32],
            vec![(x, 0, 0), (a, 1, 0), (t, 2, 0)],
            [lora.rank * 3, rows.div_ceil(8), 1],
            [256, 1, 1],
            false,
        )?;
    } else if down_x4 {
        builder.emit(
            "lora_down_x4",
            Some(3),
            &[x_ld as u32, rows as u32, x_ld as u32, 96u32],
            vec![(x, 0, 0), (a, 1, 0), (t, 2, 0)],
            [lora.rank * 3 / 4, rows.div_ceil(8), 1],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(512);
    } else {
        builder.emit(
            "lora_down",
            Some(3),
            &[x_ld as u32, rows as u32, x_ld as u32, 96u32],
            vec![(x, 0, 0), (a, 1, 0), (t, 2, 0)],
            [lora.rank * 3, rows.div_ceil(8), 1],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(128);
    }
    let big_up = rows > SMALL_BATCH;
    builder.emit(
        if big_up {
            "lora_up_qkv_add_big"
        } else {
            "lora_up_qkv_add"
        },
        Some(5),
        &[
            rows as u32,
            96u32,
            lora.scale.to_bits(),
            q_ld as u32,
            kv_ld as u32,
            q_ld as u32,
            kv_ld as u32,
        ],
        vec![(t, 0, 0), (b, 1, 0), (q, 2, 0), (k, 3, 0), (v, 4, 0)],
        [
            (q_ld + 2 * kv_ld).div_ceil(64),
            if big_up {
                rows.div_ceil(64)
            } else {
                rows.div_ceil(16)
            },
            1,
        ],
        [256, 1, 1],
        false,
    )?;
    builder.tgmem(if big_up { 16384 } else { 10240 });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_lora_o(
    builder: &mut Builder<'_>,
    lora: &AttnLora,
    x: usize,
    x_ld: usize,
    rows: usize,
    y: usize,
    y_ld: usize,
    t: usize,
) -> Result<()> {
    let a = builder.weight(&lora.o_a);
    let b = builder.weight(&lora.o_b);

    let down_x4 = lora.rank % 4 == 0;
    if down_x4 {
        builder.emit(
            "lora_down_x4",
            Some(3),
            &[x_ld as u32, rows as u32, x_ld as u32, 96u32],
            vec![(x, 0, 0), (a, 1, 0), (t, 2, 0)],
            [lora.rank / 4, rows.div_ceil(8), 1],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(512);
    } else {
        builder.emit(
            "lora_down",
            Some(3),
            &[x_ld as u32, rows as u32, x_ld as u32, 96u32],
            vec![(x, 0, 0), (a, 1, 0), (t, 2, 0)],
            [lora.rank, rows.div_ceil(8), 1],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(128);
    }
    let big_up = rows > SMALL_BATCH;
    builder.emit(
        if big_up {
            "lora_up_o_add_big"
        } else {
            "lora_up_o_add"
        },
        Some(3),
        &[
            rows as u32,
            96u32,
            lora.scale.to_bits(),
            y_ld as u32,
            y_ld as u32,
        ],
        vec![(t, 0, 0), (b, 1, 0), (y, 2, 0)],
        [
            y_ld.div_ceil(64),
            if big_up {
                rows.div_ceil(64)
            } else {
                rows.div_ceil(16)
            },
            1,
        ],
        [256, 1, 1],
        false,
    )?;
    builder.tgmem(if big_up { 16384 } else { 10240 });
    Ok(())
}

/// Picks the half-input dense path when enabled and otherwise keeps the float path.
#[allow(clippy::too_many_arguments)]
fn maybe_gemm_half(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    x_half: usize,
    x_float: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    use_half: bool,
) -> Result<()> {
    if use_half && batch > SMALL_BATCH && !pref_inputs_fp32() {
        gemm_half_input(
            builder, tiles, tensor, x_half, x_float, x_off, x_ld, y, ld, batch,
        )
    } else {
        gemm(builder, tiles, tensor, x_float, x_off, x_ld, y, ld, batch)
    }
}

/// Splits for the register tile: fill the GPU with whole 256-input units.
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

const TILED_VERIFY: bool = true;

fn pref_weights_fp32() -> bool {
    std::env::var_os("OXIDE_PREFILL_FP32_WEIGHTS").is_some()
        || std::env::var_os("OXIDE_PREFILL_FP32_ALL").is_some()
}

fn pref_inputs_fp32() -> bool {
    std::env::var_os("OXIDE_PREFILL_FP32_INPUTS").is_some()
        || std::env::var_os("OXIDE_PREFILL_FP32_ALL").is_some()
}

fn pref_hyper_fp32() -> bool {
    std::env::var_os("OXIDE_PREFILL_FP32_HYPER").is_some()
        || std::env::var_os("OXIDE_PREFILL_FP32_ALL").is_some()
}

fn wide_half_norm_allowed() -> bool {
    !pref_hyper_fp32() && !pref_inputs_fp32()
}

/// Tiled 4-bit register GEMM over eight rows.
#[allow(clippy::too_many_arguments)]
fn gemm_tiled_r8(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    x: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    let Some(plane0) = &tensor.tiled else {
        return Err(crate::qwen4::Qwen4Error::Config(
            "missing tiled copy".into(),
        ));
    };
    let Some(meta) = &tensor.tiled_meta else {
        return Err(crate::qwen4::Qwen4Error::Config(
            "missing tiled meta".into(),
        ));
    };
    let tiles64 = tensor.tiled_rows / 64;
    let plane = builder.weight(plane0);
    let meta_buf = builder.weight(meta);
    if batch > 8 {
        let splits = tiled_splits(tiles64, tensor.cols);
        let threshold: usize = std::env::var("OXIDE_R16_BOTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let split_kernel = tiles64 < threshold;
        builder.emit(
            if split_kernel {
                "dense_gemm_r16"
            } else {
                "dense_gemm_r16_both"
            },
            Some(7),
            &[
                tensor.cols as u32,
                batch as u32,
                ld as u32,
                splits as u32,
                tiles64 as u32,
                0u32,
            ],
            vec![
                (tiles.tiled_table, 0, 0),
                (tiles.tiled_sums, 1, 0),
                (plane, 2, 0),
                (meta_buf, 3, 0),
                (y, 4, 0),
                (tiles.gemm_partial, 5, 0),
                (tiles.tiled_counters, 6, 0),
            ],
            [tiles64, splits, if split_kernel { 2 } else { 1 }],
            [128, 1, 1],
            false,
        )?;
        let _ = x;
        return Ok(());
    }
    let grid = tiles64.div_ceil(2);
    let mut splits = tiled_splits(grid, tensor.cols);
    let plane = builder.weight(plane0);
    let meta = builder.weight(meta);
    let small_n = tiles64 <= 8 && tensor.cols >= 2048;
    if (small_n || std::env::var_os("OXIDE_DENSE_N8").is_some()) && tensor.rows <= 100_000 {
        let grid8 = tiles64 * 2;
        let splits8 = std::env::var("OXIDE_DENSE_SPLITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| tiled_splits(grid8, tensor.cols))
            .clamp(1, (tensor.cols / 256).max(1).min(64));
        builder.emit(
            "dense_gemm_r8_n8",
            Some(7),
            &[
                tensor.cols as u32,
                batch as u32,
                ld as u32,
                splits8 as u32,
                grid8 as u32,
                0u32,
            ],
            vec![
                (tiles.tiled_table, 0, 0),
                (tiles.tiled_sums, 1, 0),
                (plane, 2, 0),
                (meta, 3, 0),
                (y, 4, 0),
                (tiles.gemm_partial, 5, 0),
                (tiles.tiled_counters, 6, 0),
            ],
            [grid8, splits8, 1],
            [128, 1, 1],
            false,
        )?;
        let _ = x;
        return Ok(());
    }
    if let Some(cap) = std::env::var("OXIDE_SMALL_SPLITS").ok().and_then(|v| v.parse::<usize>().ok()) {
        if tensor.rows <= 512 {
            splits = splits.min(cap.max(1));
        }
    }
    if tiles64 >= 2 && grid * splits >= 64 && tensor.rows > 100_000 {
        builder.emit(
            "dense_gemm_r8_x2",
            Some(7),
            &[
                tensor.cols as u32,
                batch as u32,
                ld as u32,
                splits as u32,
                tiles64 as u32,
                0u32,
                0u32,
            ],
            vec![
                (tiles.tiled_table, 0, 0),
                (tiles.tiled_sums, 1, 0),
                (plane, 2, 0),
                (meta, 3, 0),
                (y, 4, 0),
                (tiles.gemm_partial, 5, 0),
                (tiles.tiled_counters, 6, 0),
            ],
            [grid, splits, 1],
            [128, 1, 1],
            false,
        )?;
    } else {
        let old_grid = tiles64;
        let mut old_splits = tiled_splits(old_grid, tensor.cols);
        if let Some(cap) = std::env::var("OXIDE_SMALL_SPLITS").ok().and_then(|v| v.parse::<usize>().ok()) {
            if tensor.rows <= 512 {
                old_splits = old_splits.min(cap.max(1));
            }
        }
        builder.emit(
            "dense_gemm_r8",
            Some(7),
            &[
                tensor.cols as u32,
                batch as u32,
                ld as u32,
                old_splits as u32,
                old_grid as u32,
                0u32,
            ],
            vec![
                (tiles.tiled_table, 0, 0),
                (tiles.tiled_sums, 1, 0),
                (plane, 2, 0),
                (meta, 3, 0),
                (y, 4, 0),
                (tiles.gemm_partial, 5, 0),
                (tiles.tiled_counters, 6, 0),
            ],
            [old_grid, old_splits, 1],
            [128, 1, 1],
            false,
        )?;
    }
    let _ = x;
    Ok(())
}

/// Fused multi-segment tiled GEMM sharing one prepared input table.
fn gemm_tiled_fused(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    segments: &[(&GpuAffine, usize, usize, usize)],
    batch: usize,
) -> Result<()> {
    if segments.is_empty() || segments.len() > 4 {
        return Err(crate::qwen4::Qwen4Error::Config(
            "fused dense needs one to four segments".into(),
        ));
    }
    let cols = segments[0].0.cols;
    let mut tile_counts = [0usize; 4];
    let mut strides = [0usize; 4];
    let mut offsets = [0u32; 4];
    let mut total = 0usize;
    for (i, (tensor, _, ld, _)) in segments.iter().enumerate() {
        if tensor.cols != cols || tensor.tiled.is_none() || tensor.tiled_meta.is_none() {
            return Err(crate::qwen4::Qwen4Error::Config(
                "fused dense segment shape or tiling mismatch".into(),
            ));
        }
        let grid = tensor.tiled_rows.div_ceil(64);
        tile_counts[i] = grid;
        strides[i] = *ld;
        total += grid;
    }
    let splits = tiled_splits(total, cols);
    let wide = batch > 8;
    // Reserve each segment's partial region for the chosen split count.
    let mut offset_floats = 0usize;
    for (i, (_, _, ld, _)) in segments.iter().enumerate() {
        offsets[i] = offset_floats as u32;
        offset_floats += splits * if wide { 16 } else { 8 } * (*ld).max(1);
    }
    if offset_floats > tiles.cpad.max(128) * tiles.split_room() {
        return Err(crate::qwen4::Qwen4Error::Config(
            "fused dense partials exceed scratch".into(),
        ));
    }
    let first = segments[0].0;
    let mut binds = vec![
        (tiles.tiled_table, 0, 0),
        (tiles.tiled_sums, 1, 0),
        (tiles.gemm_partial, 2, 0),
        (tiles.tiled_counters, 3, 0),
    ];
    for i in 0..4 {
        let (plane, meta, out, out_off) = if i < segments.len() {
            let (tensor, out, _, out_off) = segments[i];
            (
                builder.weight(tensor.tiled.as_ref().unwrap()),
                builder.weight(tensor.tiled_meta.as_ref().unwrap()),
                out,
                out_off,
            )
        } else {
            (
                builder.weight(first.tiled.as_ref().unwrap()),
                builder.weight(first.tiled_meta.as_ref().unwrap()),
                segments[0].1,
                segments[0].3,
            )
        };
        binds.push((plane, 5 + i * 3, 0));
        binds.push((meta, 6 + i * 3, 0));
        binds.push((out, 7 + i * 3, out_off));
    }
    let mut values = vec![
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
    values.truncate(15);
    let split = wide && total <= 32;
    builder.emit(
        if split {
            "dense_gemm_r16_fused_split"
        } else if wide {
            "dense_gemm_r16_fused"
        } else {
            "dense_gemm_r8_fused"
        },
        Some(4),
        &values,
        binds,
        [total, splits, if split { 2 } else { 1 }],
        [128, 1, 1],
        false,
    )
}

// Half-weight tile: direct device-half weights from the repacked dense copy.
#[allow(clippy::too_many_arguments)]
fn gemm_half(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    half: &oxide_metal::Buffer,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    gemm_half_sliced(
        builder,
        tensor,
        half,
        x,
        x_off,
        x_ld,
        y,
        batch,
        ld,
        batch,
        1,
        0,
        batch.div_ceil(128) * 128,
        false,
        false,
    )
}

/// Half-weight tile over `slices` K spans, summed in fixed slice order.
#[allow(clippy::too_many_arguments)]
fn gemm_half_sliced(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    half: &oxide_metal::Buffer,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    n: usize,
    ld: usize,
    batch: usize,
    slices: usize,
    partial: usize,
    cpad: usize,
    x_is_half: bool,
    lora_merged: bool,
) -> Result<()> {
    let span = if slices > 1 {
        tensor.cols.div_ceil(slices * 32) * 32
    } else {
        0
    };
    let grid_tiles = n.div_ceil(32).max(1);
    let mut binds = vec![
        (x, 0, x_off),
        (builder.weight(half), 1, 0),
        (if slices > 1 { partial } else { y }, 2, 0),
    ];
    for (slot, value) in [
        (3usize, tensor.cols as u32),
        (4, tensor.w16_rows as u32),
        (5, batch as u32),
        (6, ld as u32),
        (7, x_ld as u32),
        (8, span as u32),
        (9, (cpad * ld) as u32),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    builder.emit(
        if x_is_half {
            "gemm_q4_half_direct32_h"
        } else {
            "gemm_q4_half_direct32"
        },
        None,
        &[],
        binds,
        [batch.div_ceil(32).max(1), grid_tiles, slices],
        [32, 1, 1],
        false,
    )?;
    if slices > 1 {
        let stride = cpad * ld;
        let count = batch * ld;
        if lora_merged {
            let reduce_name = match slices {
                2 => "lora_reduce_rows_v4_s2",
                4 => "lora_reduce_rows_v4_s4",
                _ => "lora_reduce_rows_v4",
            };
            builder.emit(
                reduce_name,
                Some(0),
                &[slices as u32, count as u32, stride as u32],
                vec![(partial, 1, 0), (y, 2, 0)],
                [count.div_ceil(2048), 1, 1],
                [256, 1, 1],
                false,
            )?;
        } else {
            builder.emit(
                "gemm_q4_reduce_rows",
                Some(0),
                &[slices as u32, batch as u32, ld as u32, stride as u32],
                vec![(partial, 1, 0), (y, 2, 0)],
                [(batch * ld).div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
        }
    }
    Ok(())
}

// The dense GEMM emit, so both the plain and the sliced path pick the same tile.
#[allow(clippy::too_many_arguments)]
fn emit_dense(
    builder: &mut Builder<'_>,
    binds: Vec<(usize, usize, usize)>,
    ld: usize,
    batch: usize,
    x_ld: usize,
    slices: usize,
    cols: usize,
) -> Result<()> {
    // Four simdgroups share one 64-column weight stage over 128 rows.
    if batch >= 128 && cols % 64 == 0 {
        let full = batch / 128 * 128;
        let tail = batch - full;
        builder.emit(
            "gemm_q4_splash_m128n64_k64",
            None,
            &[],
            binds.clone(),
            [ld.div_ceil(64), full.div_ceil(128), slices],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(16384);
        if tail == 0 {
            return Ok(());
        }
        // The tail runs a 64-row tile from the row after the last whole tile.
        let tail_batch = builder.param(&[tail as u32])?;
        let tail_binds: Vec<(usize, usize, usize)> = binds
            .into_iter()
            .map(|(index, slot, offset)| match slot {
                3 => (index, slot, offset + full * x_ld * 4),
                4 => (index, slot, offset + full * ld * 4),
                8 => (index, slot, tail_batch),
                _ => (index, slot, offset),
            })
            .collect();
        builder.emit(
            "gemm_q4_m64n128_k32d",
            None,
            &[],
            tail_binds,
            [ld.div_ceil(128), tail.div_ceil(64), slices],
            [256, 1, 1],
            false,
        )?;
        builder.tgmem(25600);
        return Ok(());
    }
    // 24704 bytes of threadgroup tile, over the static cap, so it is requested per dispatch.
    builder.emit(
        "gemm_q4_m64n128_k32d",
        None,
        &[],
        binds,
        [ld.div_ceil(128), batch.div_ceil(64), slices],
        [256, 1, 1],
        false,
    )?;
    builder.tgmem(25600);
    Ok(())
}

/// Dense 4-bit GEMM on the 32x32 single-simdgroup tile, with float or half input.
#[allow(clippy::too_many_arguments)]
fn gemm_m64(
    builder: &mut Builder<'_>,
    tile: &BatchTiles,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    slices: usize,
    x_is_half: bool,
) -> Result<()> {
    let span = tensor.cols.div_ceil(slices * 32) * 32;
    let mut binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, x_off),
        (y, 4, 0),
    ];
    if slices > 1 {
        binds[4] = (tile.gemm_partial, 4, 0);
    }
    for (slot, value) in [
        (5usize, tensor.cols as u32),
        (6, tensor.group as u32),
        (7, n as u32),
        (8, batch as u32),
        (9, ld as u32),
        (10, x_ld as u32),
        (11, if slices > 1 { span as u32 } else { 0 }),
        (
            12,
            if slices > 1 {
                (tile.cpad * ld) as u32
            } else {
                0
            },
        ),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    builder.emit(
        if x_is_half {
            "gemm_q4_m32n32_k32_h"
        } else {
            "gemm_q4_m32n32_k32"
        },
        None,
        &[],
        binds,
        [batch.div_ceil(32), ld.min(n).div_ceil(32).max(1), slices],
        [32, 1, 1],
        false,
    )?;
    builder.tgmem(8192);
    if slices > 1 {
        builder.emit(
            "gemm_q4_reduce",
            Some(0),
            &[slices as u32, (tile.cpad * ld) as u32],
            vec![(tile.gemm_partial, 1, 0), (y, 2, 0)],
            [(tile.cpad * ld).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// Gathers routed assignment rows into the padded half layout and writes group sums.
fn moe_gather_half_sums(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    src: usize,
    cols: usize,
    rows: usize,
    top_k: usize,
) -> Result<()> {
    builder.emit(
        "moe_gather_half_sums",
        Some(4),
        &[cols as u32, top_k as u32, rows as u32],
        vec![
            (src, 0, 0),
            (tiles.slot, 1, 0),
            (tiles.moe_x_h, 2, 0),
            (tiles.moe_x_sums, 3, 0),
        ],
        [(rows * top_k).div_ceil(8), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Sums 32-value blocks of routed rows into their padded slot rows.
fn moe_slot_sums_f(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    src: usize,
    sums: usize,
    cols: usize,
    top_k: usize,
    rows: usize,
    from_wide: bool,
) -> Result<()> {
    builder.emit(
        "moe_slot_sums_f",
        Some(3),
        &[cols as u32, top_k as u32, u32::from(from_wide)],
        vec![(src, 0, 0), (tiles.slot, 1, 0), (sums, 2, 0)],
        [rows * top_k, 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Gathers routed float rows into the padded expert layout.
fn moe_gather_float_copy(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    src: usize,
    cols: usize,
    rows: usize,
    top_k: usize,
) -> Result<()> {
    builder.emit(
        "moe_gather_float",
        Some(3),
        &[cols as u32, top_k as u32, rows as u32],
        vec![(src, 0, 0), (tiles.slot, 1, 0), (tiles.moe_x_f, 2, 0)],
        [rows * 2, 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Gathers routed half rows into the padded expert layout.
fn moe_gather_half_copy(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    src: usize,
    cols: usize,
    rows: usize,
    top_k: usize,
) -> Result<()> {
    builder.emit(
        "moe_gather_half",
        Some(3),
        &[cols as u32, top_k as u32, rows as u32],
        vec![(src, 0, 0), (tiles.slot, 1, 0), (tiles.moe_x_h, 2, 0)],
        [rows * 2, 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Fused gate/up MoE prefill over the grouped expert tiles.
#[allow(clippy::too_many_arguments)]
fn moe_q4_gate_up(
    builder: &mut Builder<'_>,
    gate: &GpuAffine,
    up: &GpuAffine,
    gate_tiled: Option<&crate::qwen4::Tiled4>,
    up_tiled: Option<&crate::qwen4::Tiled4>,
    shared_gate: Option<&crate::qwen4::Tiled4>,
    shared_up: Option<&crate::qwen4::Tiled4>,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let tiled_tree = tiles.tree
        && rows <= 8
        && std::env::var_os("OXIDE_MOE_TC_TREE").is_some();
    if !(tiles.tree && rows <= 8) || tiled_tree {
    if let (Some(gt), Some(ut)) = (gate_tiled, up_tiled) {
        let gp = builder.weight(&gt.plane);
        let gm = builder.weight(&gt.meta);
        let up_p = builder.weight(&ut.plane);
        let up_m = builder.weight(&ut.meta);
        let fused_shared = shared_gate.is_some() && shared_up.is_some();
        let (sgp, sgm, sup, sum) = match (shared_gate, shared_up) {
            (Some(sg), Some(su)) => (
                builder.weight(&sg.plane),
                builder.weight(&sg.meta),
                builder.weight(&su.plane),
                builder.weight(&su.meta),
            ),
            _ => (gp, gm, up_p, up_m),
        };
        builder.emit(
            "moe_q4_gate_up_tiled",
            Some(10),
            &[
                hidden as u32,
                inter as u32,
                experts as u32,
                if tiled_tree { moe_tree_pad(rows) as u32 } else { moe_pad(rows) as u32 },
                inter.div_ceil(32) as u32,
                if fused_shared { rows as u32 } else { 0u32 },
            ],
            vec![
                (gp, 0, 0),
                (gm, 1, 0),
                (up_p, 2, 0),
                (up_m, 3, 0),
                (tiles.moe_x_h, 4, 0),
                (tiles.padded, 5, 0),
                (tiles.moe_tiles, 6, 0),
                (tiles.pw, 7, 0),
                (tiles.act_h, 8, 0),
                (tiles.counts, 9, 0),
                (sgp, 11, 0),
                (sgm, 12, 0),
                (sup, 13, 0),
                (sum, 14, 0),
                (tiles.mixed_h, 15, 0),
                (tiles.shared_act_h, 16, 0),
                (tiles.moe_args, 17, 0),
            ],
            [1, 1, 1],
            [64, 1, 1],
            false,
        )?;
        
        builder.indirect(tiles.moe_args, 0);
        return Ok(());
    }
    }
    let gp = builder.weight(&gate.packed);
    let gs = builder.weight(&gate.scales);
    let gb = builder.weight(&gate.biases);
    let ucomp = builder.weight(&up.packed);
    let uscale = builder.weight(&up.scales);
    let ubias = builder.weight(&up.biases);
    builder.emit(
        "moe_q4_gate_up",
        Some(12),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            moe_pad(rows) as u32,
            inter.div_ceil(32) as u32,
            u32::from(rows <= 16),
        ],
        vec![
            (gp, 0, gate.packed_offset),
            (gs, 1, gate.scales_offset),
            (gb, 2, gate.biases_offset),
            (ucomp, 3, up.packed_offset),
            (uscale, 4, up.scales_offset),
            (ubias, 5, up.biases_offset),
            (tiles.moe_x_h, 6, 0),
            (tiles.padded, 7, 0),
            (tiles.moe_tiles, 8, 0),
            (tiles.pw, 9, 0),
            (tiles.act_h, 10, 0),
            (tiles.counts, 11, 0),
        ],
        [1, 1, 1],
        [64, 1, 1],
        false,
    )?;
    builder.tgmem(1024);
    builder.indirect(tiles.moe_args, 0);
    Ok(())
}

/// Down MoE prefill over the grouped expert tiles.
#[allow(clippy::too_many_arguments)]
fn moe_q4_down(
    builder: &mut Builder<'_>,
    down: &GpuAffine,
    down_tiled: Option<&crate::qwen4::Tiled4>,
    shared_down: Option<&crate::qwen4::Tiled4>,
    tiles: &BatchTiles,
    inter: usize,
    hidden: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    if !(tiles.tree && rows <= 8) {
    if let Some(dt) = down_tiled {
        let dp = builder.weight(&dt.plane);
        let dm = builder.weight(&dt.meta);
        let fused_shared = shared_down.is_some();
        let (sdp, sdm) = match shared_down {
            Some(sd) => (builder.weight(&sd.plane), builder.weight(&sd.meta)),
            None => (dp, dm),
        };
        builder.emit(
            "moe_q4_down_tiled",
            Some(7),
            &[
                inter as u32,
                hidden as u32,
                experts as u32,
                moe_pad(rows) as u32,
                hidden.div_ceil(64) as u32,
                if fused_shared { rows as u32 } else { 0u32 },
            ],
            vec![
                (dp, 0, 0),
                (dm, 1, 0),
                (tiles.act_h, 2, 0),
                (tiles.padded, 3, 0),
                (tiles.moe_tiles, 4, 0),
                (tiles.counts, 5, 0),
                (tiles.partial, 6, 0),
                (sdp, 8, 0),
                (sdm, 9, 0),
                (tiles.shared_act_h, 10, 0),
                (tiles.shared_down, 11, 0),
                (tiles.moe_args, 12, 0),
            ],
            [1, 1, 1],
            [64, 1, 1],
            false,
        )?;
        
        builder.indirect(tiles.moe_args, 16);
        return Ok(());
    }
    }
    let dp = builder.weight(&down.packed);
    let ds = builder.weight(&down.scales);
    let db = builder.weight(&down.biases);
    let col2 = rows <= 8 && inter == 512 && hidden == 2048;
    let nosmem = std::env::var_os("OXIDE_MOE_NOSMEM").is_some();
    builder.emit(
        if col2 && nosmem {
            "moe_q4_down_col4"
        } else if col2 {
            "moe_q4_down_col4_smem"
        } else {
            "moe_q4_down"
        },
        Some(8),
        &[
            inter as u32,
            hidden as u32,
            experts as u32,
            moe_pad(rows) as u32,
            hidden.div_ceil(64) as u32,
            u32::from(rows <= 16),
        ],
        vec![
            (dp, 0, down.packed_offset),
            (ds, 1, down.scales_offset),
            (db, 2, down.biases_offset),
            (tiles.act_h, 3, 0),
            (tiles.padded, 4, 0),
            (tiles.moe_tiles, 5, 0),
            (tiles.counts, 6, 0),
            (tiles.partial, 7, 0),
        ],
        [1, 1, 1],
        [if col2 { 256 } else { 64 }, 1, 1],
        false,
    )?;
    if !(col2 && nosmem) {
        builder.tgmem(8192);
    }
    builder.indirect(tiles.moe_args, 16);
    Ok(())
}

/// Chained gate/up plus down MoE over the grouped expert tiles.
#[allow(clippy::too_many_arguments)]
fn moe_q4_chain(
    builder: &mut Builder<'_>,
    gate: &GpuAffine,
    up: &GpuAffine,
    down: &GpuAffine,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let gp = builder.weight(&gate.packed);
    let gs = builder.weight(&gate.scales);
    let gb = builder.weight(&gate.biases);
    let ucomp = builder.weight(&up.packed);
    let uscale = builder.weight(&up.scales);
    let ubias = builder.weight(&up.biases);
    let dp = builder.weight(&down.packed);
    let ds = builder.weight(&down.scales);
    let db = builder.weight(&down.biases);
    builder.emit(
        "moe_q4_chain",
        Some(17),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            if rows > 8 && rows <= 16 {
                8
            } else {
                moe_pad(rows)
            } as u32,
            inter.div_ceil(32) as u32,
            hidden.div_ceil(64) as u32,
            u32::from(rows <= 16),
        ],
        vec![
            (gp, 0, gate.packed_offset),
            (gs, 1, gate.scales_offset),
            (gb, 2, gate.biases_offset),
            (ucomp, 3, up.packed_offset),
            (uscale, 4, up.scales_offset),
            (ubias, 5, up.biases_offset),
            (dp, 6, down.packed_offset),
            (ds, 7, down.scales_offset),
            (db, 8, down.biases_offset),
            (tiles.moe_x_h, 9, 0),
            (tiles.padded, 10, 0),
            (tiles.moe_tiles, 11, 0),
            (tiles.pw, 12, 0),
            (tiles.act_h, 13, 0),
            (tiles.counts, 14, 0),
            (tiles.partial, 15, 0),
            (tiles.moe_chain, 16, 0),
            (tiles.moe_args, 18, 0),
        ],
        [1, 1, 1],
        [64, 1, 1],
        false,
    )?;
    builder.tgmem(8192);
    builder.indirect(tiles.moe_args, 32);
    Ok(())
}

/// Warp-per-column gate/up prefill for short tree blocks with float activations.
#[allow(clippy::too_many_arguments)]
fn moe_q4_gate_up_col_f(
    builder: &mut Builder<'_>,
    gate: &GpuAffine,
    up: &GpuAffine,
    gate_tiled: Option<&crate::qwen4::Tiled4>,
    up_tiled: Option<&crate::qwen4::Tiled4>,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    if let (Some(gt), Some(ut)) = (gate_tiled, up_tiled) {
        let pad = if tiles.tree && rows > 8 && rows <= 16 {
            8
        } else {
            moe_pad(rows)
        };
        let gp = builder.weight(&gt.plane);
        let gm = builder.weight(&gt.meta);
        let up_p = builder.weight(&ut.plane);
        let up_m = builder.weight(&ut.meta);
        builder.emit(
            "moe_q4_gate_up_col_f_tiled",
            Some(10),
            &[
                hidden as u32,
                inter as u32,
                experts as u32,
                pad as u32,
                inter.div_ceil(16) as u32,
            ],
            vec![
                (gp, 0, 0),
                (gm, 1, 0),
                (up_p, 2, 0),
                (up_m, 3, 0),
                (tiles.moe_x_f, 4, 0),
                (tiles.padded, 5, 0),
                (tiles.moe_tiles, 6, 0),
                (tiles.pw, 7, 0),
                (tiles.act_f, 8, 0),
                (tiles.counts, 9, 0),
                (tiles.moe_x_sums, 11, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.indirect(tiles.moe_args, 0);
        return Ok(());
    }
    let gp = builder.weight(&gate.packed);
    let gs = builder.weight(&gate.scales);
    let gb = builder.weight(&gate.biases);
    let ucomp = builder.weight(&up.packed);
    let uscale = builder.weight(&up.scales);
    let ubias = builder.weight(&up.biases);
    let pad = if tiles.tree && rows > 8 && rows <= 16 {
        8
    } else {
        moe_pad(rows)
    };
    builder.emit(
        "moe_q4_gate_up_col_f",
        Some(12),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            pad as u32,
            inter.div_ceil(16) as u32,
        ],
        vec![
            (gp, 0, gate.packed_offset),
            (gs, 1, gate.scales_offset),
            (gb, 2, gate.biases_offset),
            (ucomp, 3, up.packed_offset),
            (uscale, 4, up.scales_offset),
            (ubias, 5, up.biases_offset),
            (tiles.moe_x_f, 6, 0),
            (tiles.padded, 7, 0),
            (tiles.moe_tiles, 8, 0),
            (tiles.pw, 9, 0),
            (tiles.act_f, 10, 0),
            (tiles.counts, 11, 0),
            (tiles.moe_x_sums, 13, 0),
        ],
        [1, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.indirect(tiles.moe_args, 0);
    Ok(())
}

/// Warp-per-column gate/up prefill for short blocks.
#[allow(clippy::too_many_arguments)]
fn moe_q4_gate_up_col(
    builder: &mut Builder<'_>,
    gate: &GpuAffine,
    up: &GpuAffine,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let gp = builder.weight(&gate.packed);
    let gs = builder.weight(&gate.scales);
    let gb = builder.weight(&gate.biases);
    let ucomp = builder.weight(&up.packed);
    let uscale = builder.weight(&up.scales);
    let ubias = builder.weight(&up.biases);
    let nosmem = std::env::var_os("OXIDE_MOE_NOSMEM").is_some();
    builder.emit(
        if nosmem { "moe_q4_gate_up_col" } else { "moe_q4_gate_up_col_smem" },
        Some(12),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            moe_pad(rows) as u32,
            inter.div_ceil(8) as u32,
        ],
        vec![
            (gp, 0, gate.packed_offset),
            (gs, 1, gate.scales_offset),
            (gb, 2, gate.biases_offset),
            (ucomp, 3, up.packed_offset),
            (uscale, 4, up.scales_offset),
            (ubias, 5, up.biases_offset),
            (tiles.moe_x_h, 6, 0),
            (tiles.padded, 7, 0),
            (tiles.moe_tiles, 8, 0),
            (tiles.pw, 9, 0),
            (tiles.act_h, 10, 0),
            (tiles.counts, 11, 0),
        ],
        [1, 1, 1],
        [256, 1, 1],
        false,
    )?;
    if !nosmem {
        builder.tgmem(16384);
    }
    builder.indirect(tiles.moe_args, 0);
    Ok(())
}

/// Tree gate/up pass with the shared expert as one extra indirect tile.
#[allow(clippy::too_many_arguments)]
fn moe_q4_gate_up_col_tree(
    builder: &mut Builder<'_>,
    gate: &GpuAffine,
    up: &GpuAffine,
    shared_gate: &GpuAffine,
    shared_up: &GpuAffine,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let gp = builder.weight(&gate.packed);
    let gs = builder.weight(&gate.scales);
    let gb = builder.weight(&gate.biases);
    let ucomp = builder.weight(&up.packed);
    let uscale = builder.weight(&up.scales);
    let ubias = builder.weight(&up.biases);
    let sgp = builder.weight(&shared_gate.packed);
    let sgs = builder.weight(&shared_gate.scales);
    let sgb = builder.weight(&shared_gate.biases);
    let sup = builder.weight(&shared_up.packed);
    let sus = builder.weight(&shared_up.scales);
    let sub = builder.weight(&shared_up.biases);
    let pad = moe_tree_pad(rows);
    let colnew = moe_tree_col_new(tiles.tree, rows);
    let old_tree = std::env::var_os("OXIDE_OLD_TREE").is_some() || std::env::var_os("OXIDE_OLD_PAD").is_some();
    builder.emit(
        if colnew {
            "moe_q4_gate_up_col_tree_col"
        } else if tiles.tree && rows <= 8 && !old_tree {
            "moe_q4_gate_up_col_smem_tree4"
        } else {
            "moe_q4_gate_up_col_smem_tree"
        },
        Some(12),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            pad as u32,
            if colnew { inter.div_ceil(32) } else { inter.div_ceil(8) } as u32,
            rows as u32,
        ],
        vec![
            (gp, 0, gate.packed_offset),
            (gs, 1, gate.scales_offset),
            (gb, 2, gate.biases_offset),
            (ucomp, 3, up.packed_offset),
            (uscale, 4, up.scales_offset),
            (ubias, 5, up.biases_offset),
            (tiles.moe_x_h, 6, 0),
            (tiles.padded, 7, 0),
            (tiles.moe_tiles, 8, 0),
            (tiles.pw, 9, 0),
            (tiles.act_h, 10, 0),
            (tiles.counts, 11, 0),
            (sgp, 13, shared_gate.packed_offset),
            (sgs, 14, shared_gate.scales_offset),
            (sgb, 15, shared_gate.biases_offset),
            (sup, 16, shared_up.packed_offset),
            (sus, 17, shared_up.scales_offset),
            (sub, 18, shared_up.biases_offset),
            (tiles.mixed_h, 19, 0),
            (tiles.shared_act_h, 20, 0),
            (tiles.moe_args, 21, 0),
        ],
        [1, 1, 1],
        if colnew { [64, 1, 1] } else { [256, 1, 1] },
        false,
    )?;
    if !colnew {
        builder.tgmem(if old_tree { 16384 } else { pad * 2048 });
    }
    builder.indirect(tiles.moe_args, 0);
    Ok(())
}

/// Tree down pass with the shared expert as one extra indirect tile.
#[allow(clippy::too_many_arguments)]
fn moe_q4_down_col_tree(
    builder: &mut Builder<'_>,
    down: &GpuAffine,
    shared_down: &GpuAffine,
    tiles: &BatchTiles,
    inter: usize,
    hidden: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let dp = builder.weight(&down.packed);
    let ds = builder.weight(&down.scales);
    let db = builder.weight(&down.biases);
    let sdp = builder.weight(&shared_down.packed);
    let sds = builder.weight(&shared_down.scales);
    let sdb = builder.weight(&shared_down.biases);
    let pad = moe_tree_pad(rows);
    let colnew = moe_tree_col_new(tiles.tree, rows);
    let old_tree = std::env::var_os("OXIDE_OLD_TREE").is_some() || std::env::var_os("OXIDE_OLD_PAD").is_some();
    builder.emit(
        if colnew {
            "moe_q4_down_col4_tree_col"
        } else if tiles.tree && rows <= 8 && !old_tree {
            "moe_q4_down_col4_smem_tree4"
        } else {
            "moe_q4_down_col4_smem_tree"
        },
        Some(8),
        &[
            inter as u32,
            hidden as u32,
            experts as u32,
            pad as u32,
            hidden.div_ceil(64) as u32,
            rows as u32,
        ],
        vec![
            (dp, 0, down.packed_offset),
            (ds, 1, down.scales_offset),
            (db, 2, down.biases_offset),
            (tiles.act_h, 3, 0),
            (tiles.padded, 4, 0),
            (tiles.moe_tiles, 5, 0),
            (tiles.counts, 6, 0),
            (tiles.partial, 7, 0),
            (sdp, 9, shared_down.packed_offset),
            (sds, 10, shared_down.scales_offset),
            (sdb, 11, shared_down.biases_offset),
            (tiles.shared_act_h, 12, 0),
            (tiles.shared_down, 13, 0),
            (tiles.moe_args, 14, 0),
        ],
        [1, 1, 1],
        if colnew { [64, 1, 1] } else { [256, 1, 1] },
        false,
    )?;
    if !colnew {
        builder.tgmem(if old_tree { 8192 } else { pad * 1024 });
    }
    builder.indirect(tiles.moe_args, 16);
    Ok(())
}

/// Tree gate/up MPP pass over natural tiled experts with the shared tile folded in.
#[allow(clippy::too_many_arguments)]
fn moe_q4_gate_up_mp_tiled_tree(
    builder: &mut Builder<'_>,
    gate: &crate::qwen4::Tiled4,
    up: &crate::qwen4::Tiled4,
    shared_gate: &crate::qwen4::Tiled4,
    shared_up: &crate::qwen4::Tiled4,
    tiles: &BatchTiles,
    hidden: usize,
    inter: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let gp = builder.weight(&gate.plane);
    let gm = builder.weight(&gate.meta);
    let up_p = builder.weight(&up.plane);
    let up_m = builder.weight(&up.meta);
    let sgp = builder.weight(&shared_gate.plane);
    let sgm = builder.weight(&shared_gate.meta);
    let sup = builder.weight(&shared_up.plane);
    let sum = builder.weight(&shared_up.meta);
    let pad = moe_tree_pad(rows);
    builder.emit(
        "moe_q4_gate_up_mp_tiled_tree",
        Some(17),
        &[
            hidden as u32,
            inter as u32,
            experts as u32,
            pad as u32,
            inter.div_ceil(32) as u32,
            rows as u32,
            moe_shared_extra(rows, true),
        ],
        vec![
            (gp, 0, 0),
            (gm, 1, 0),
            (up_p, 2, 0),
            (up_m, 3, 0),
            (sgp, 4, 0),
            (sgm, 5, 0),
            (sup, 6, 0),
            (sum, 7, 0),
            (tiles.moe_x_h, 8, 0),
            (tiles.padded, 9, 0),
            (tiles.moe_tiles, 10, 0),
            (tiles.pw, 11, 0),
            (tiles.act_h, 12, 0),
            (tiles.counts, 13, 0),
            (tiles.mixed_h, 14, 0),
            (tiles.shared_act_h, 15, 0),
            (tiles.moe_args, 16, 0),
        ],
        [1, 1, 1],
        [64, 1, 1],
        false,
    )?;
    builder.tgmem(8192);
    builder.indirect(tiles.moe_args, 0);
    Ok(())
}

/// Tree down MPP pass over natural tiled experts with the shared tile folded in.
#[allow(clippy::too_many_arguments)]
fn moe_q4_down_mp_tiled_tree(
    builder: &mut Builder<'_>,
    down: &crate::qwen4::Tiled4,
    shared_down: &crate::qwen4::Tiled4,
    tiles: &BatchTiles,
    inter: usize,
    hidden: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let dp = builder.weight(&down.plane);
    let dm = builder.weight(&down.meta);
    let sdp = builder.weight(&shared_down.plane);
    let sdm = builder.weight(&shared_down.meta);
    let pad = moe_tree_pad(rows);
    builder.emit(
        "moe_q4_down_mp_tiled_tree",
        Some(12),
        &[
            inter as u32,
            hidden as u32,
            experts as u32,
            pad as u32,
            hidden.div_ceil(64) as u32,
            rows as u32,
            moe_shared_extra(rows, true),
        ],
        vec![
            (dp, 0, 0),
            (dm, 1, 0),
            (sdp, 2, 0),
            (sdm, 3, 0),
            (tiles.act_h, 4, 0),
            (tiles.padded, 5, 0),
            (tiles.moe_tiles, 6, 0),
            (tiles.counts, 7, 0),
            (tiles.partial, 8, 0),
            (tiles.shared_act_h, 9, 0),
            (tiles.shared_down, 10, 0),
            (tiles.moe_args, 11, 0),
        ],
        [1, 1, 1],
        [64, 1, 1],
        false,
    )?;
    builder.tgmem(1024);
    builder.indirect(tiles.moe_args, 16);
    Ok(())
}

/// Warp-per-column down prefill for short tree blocks with float activations.
#[allow(clippy::too_many_arguments)]
fn moe_q4_down_col_f(
    builder: &mut Builder<'_>,
    down: &GpuAffine,
    down_tiled: Option<&crate::qwen4::Tiled4>,
    tiles: &BatchTiles,
    inter: usize,
    hidden: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    if let Some(dt) = down_tiled {
        let pad = if tiles.tree && rows > 8 && rows <= 16 {
            8
        } else {
            moe_pad(rows)
        };
        let dp = builder.weight(&dt.plane);
        let dm = builder.weight(&dt.meta);
        builder.emit(
            "moe_q4_down_col4_f_tiled",
            Some(7),
            &[
                inter as u32,
                hidden as u32,
                experts as u32,
                pad as u32,
                hidden.div_ceil(64) as u32,
            ],
            vec![
                (dp, 0, 0),
                (dm, 1, 0),
                (tiles.act_f, 2, 0),
                (tiles.padded, 3, 0),
                (tiles.moe_tiles, 4, 0),
                (tiles.counts, 5, 0),
                (tiles.partial, 6, 0),
                (tiles.act_sums, 8, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.tgmem(rows.min(8) * 512 * 4);
        builder.indirect(tiles.moe_args, 16);
        return Ok(());
    }
    let dp = builder.weight(&down.packed);
    let ds = builder.weight(&down.scales);
    let db = builder.weight(&down.biases);
    let pad = if tiles.tree && rows > 8 && rows <= 16 {
        8
    } else {
        moe_pad(rows)
    };
    builder.emit(
        "moe_q4_down_col4_f",
        Some(8),
        &[
            inter as u32,
            hidden as u32,
            experts as u32,
            pad as u32,
            hidden.div_ceil(64) as u32,
        ],
        vec![
            (dp, 0, down.packed_offset),
            (ds, 1, down.scales_offset),
            (db, 2, down.biases_offset),
            (tiles.act_f, 3, 0),
            (tiles.padded, 4, 0),
            (tiles.moe_tiles, 5, 0),
            (tiles.counts, 6, 0),
            (tiles.partial, 7, 0),
            (tiles.act_sums, 9, 0),
        ],
        [1, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.tgmem(rows.min(8) * 512 * 4);
    builder.indirect(tiles.moe_args, 16);
    Ok(())
}

/// Warp-per-column down prefill for short blocks.
#[allow(clippy::too_many_arguments)]
fn moe_q4_down_col(
    builder: &mut Builder<'_>,
    down: &GpuAffine,
    tiles: &BatchTiles,
    inter: usize,
    hidden: usize,
    rows: usize,
    experts: usize,
) -> Result<()> {
    let dp = builder.weight(&down.packed);
    let ds = builder.weight(&down.scales);
    let db = builder.weight(&down.biases);
    builder.emit(
        "moe_q4_down_col",
        Some(8),
        &[
            inter as u32,
            hidden as u32,
            experts as u32,
            moe_pad(rows) as u32,
            hidden.div_ceil(8) as u32,
        ],
        vec![
            (dp, 0, down.packed_offset),
            (ds, 1, down.scales_offset),
            (db, 2, down.biases_offset),
            (tiles.act_h, 3, 0),
            (tiles.padded, 4, 0),
            (tiles.moe_tiles, 5, 0),
            (tiles.counts, 6, 0),
            (tiles.partial, 7, 0),
        ],
        [1, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.indirect(tiles.moe_args, 16);
    Ok(())
}

/// Writes the 64-group sums of half rows.
fn half_rows_sums(
    builder: &mut Builder<'_>,
    x: usize,
    sums: usize,
    cols: usize,
    rows: usize,
) -> Result<()> {
    builder.emit(
        "half_rows_sums",
        Some(2),
        &[cols as u32, rows as u32],
        vec![(x, 0, 0), (sums, 1, 0)],
        [rows.div_ceil(8), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Grouped expert GEMM with staged source codes and group coefficients.
#[allow(clippy::too_many_arguments)]
fn moe_gather_u4b(
    builder: &mut Builder<'_>,
    base: &GpuAffine,
    tiles: &BatchTiles,
    x_half: usize,
    sums: usize,
    y: usize,
    out_rows: usize,
    cols: usize,
    config: &Qwen4Config,
) -> Result<()> {
    let packed = builder.weight(&base.packed);
    let scales = builder.weight(&base.scales);
    let biases = builder.weight(&base.biases);
    let xtiles = out_rows.div_ceil(256);
    builder.emit(
        "moe_gemm_q4_staged_m16n64",
        Some(8),
        &[
            cols as u32,
            base.group as u32,
            out_rows as u32,
            xtiles as u32,
        ],
        vec![
            (packed, 0, base.packed_offset),
            (scales, 1, base.scales_offset),
            (biases, 2, base.biases_offset),
            (x_half, 3, 0),
            (sums, 4, 0),
            (y, 5, 0),
            (tiles.padded, 6, 0),
            (tiles.counts, 7, 0),
            (tiles.moe_tiles, 9, 0),
        ],
        [1, 1, 1],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(18432);
    let offset = if out_rows == config.moe_intermediate {
        0
    } else {
        16
    };
    builder.indirect(tiles.moe_args, offset);
    Ok(())
}

// The shape arguments stay flat so every call site reads as one row of numbers.
#[allow(clippy::too_many_arguments)]
fn gemm_n(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    // The cooperative 64x64 tile is the dense fast path for wide chunks.
    if batch > SMALL_BATCH && tensor.group == 64 && tensor.cols % 64 == 0 {
        let base = ld.div_ceil(64) * batch.div_ceil(128);
        let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
        let mut slices = 1usize;
        while slices * 2 <= cap && base * slices < 128 {
            slices *= 2;
        }
        // A repacked matrix reads half weights directly when its rows fill whole tiles.
        if !pref_weights_fp32() {
        if let Some(half) = &tensor.w16 {
            if n <= tensor.w16_rows && ld <= tensor.w16_rows {
                return gemm_half_sliced(
                    builder,
                    tensor,
                    half,
                    x,
                    x_off,
                    x_ld,
                    y,
                    n,
                    ld,
                    batch,
                    slices,
                    tiles.gemm_partial,
                    tiles.cpad,
                    false,
                    tiles.lora_merged,
                );
            }
        }
        }
        return gemm_m64(
            builder, tiles, tensor, n, x, x_off, x_ld, y, ld, batch, slices, false,
        );
    }
    // Short blocks use the eight-row tile instead of padding up to 128 rows.
    if batch <= SMALL_BATCH {
        if TILED_VERIFY && batch <= 16 && tensor.tiled.is_some() && tensor.cols % 256 == 0 {
            return gemm_tiled_r8(builder, tiles, tensor, x, y, ld, batch);
        }
        if !pref_weights_fp32() {
        if let Some(half) = &tensor.w16 {
            if n <= tensor.w16_rows && ld <= tensor.w16_rows {
                let slices = half_grid_slices(tiles, n, ld, batch);
                return gemm_half_sliced(
                    builder,
                    tensor,
                    half,
                    x,
                    x_off,
                    x_ld,
                    y,
                    n,
                    ld,
                    batch,
                    slices,
                    tiles.gemm_partial,
                    tiles.cpad,
                    false,
                    tiles.lora_merged,
                );
            }
        }
        }
        // Wide enough projections take the small-M MPP tile on up to 32 rows.
        if batch <= 32 && small_dense_ok(tensor, n) {
            let slices = small_dense_slices(tiles, n, ld, batch, tensor.cols);
            return gemm_q4_small_sliced(
                builder,
                tiles,
                tensor,
                n,
                x,
                x_off,
                x_ld,
                y,
                ld,
                batch,
                slices,
                tiles.gemm_partial,
            );
        }
        let base = ld.div_ceil(128) * batch.div_ceil(SMALL_TILE);
        if GEMM8_SPLIT && base < 256 && tiles.split_room > ld {
            return gemm8_split(
                builder,
                tensor,
                n,
                x,
                x_off,
                x_ld,
                y,
                ld,
                batch,
                tiles.gemm_partial,
                tiles.split_room,
            );
        }
        return gemm8(builder, tensor, n, x, x_off, x_ld, y, ld, batch);
    }
    // Narrow output tiles leave the GPU half idle, so buy threadgroups with K splits.
    let base = ld.div_ceil(64) * batch.div_ceil(128);
    let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
    let mut slices = 1usize;
    while slices * 2 <= cap && base * slices < 128 {
        slices *= 2;
    }
    if slices > 1 {
        return gemm_sliced(
            builder,
            tensor,
            n,
            x,
            x_off,
            x_ld,
            y,
            ld,
            batch,
            tiles.cpad,
            tiles.gemm_partial,
            slices,
        );
    }
    let mut binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, x_off),
        (y, 4, 0),
    ];
    // Constants ride as separate four-byte slots, matching the host helper.
    for (slot, value) in [
        (5usize, tensor.cols as u32),
        (6, tensor.group as u32),
        (7, n as u32),
        (8, batch as u32),
        (9, ld as u32),
        (10, x_ld as u32),
        (11, 0),
        (12, 0),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    emit_dense(builder, binds, ld, batch, x_ld, 1, tensor.cols)
}

/// One logits row per chunk row with a warp per vocab row.
#[allow(clippy::too_many_arguments)]
fn head_rows(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    x: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    let binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, 0),
        (y, 4, 0),
    ];
    let vgroups = tensor.rows.div_ceil(8);
    // Eight token rows ride one threadgroup, so the weights are read once for all.
    let mblocks = batch.div_ceil(8);
    // The kernel reads one contiguous record, so the constants share a record.
    builder.emit(
        "head_rows8",
        Some(5),
        &[
            tensor.cols as u32,
            tensor.group as u32,
            tensor.rows as u32,
            batch as u32,
            x_ld as u32,
            ld as u32,
            vgroups as u32,
        ],
        binds,
        [vgroups * mblocks, 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Dense projection over a half activation buffer for wide prefill chunks.
fn gemm_half_input(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    x_half: usize,
    x_float: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
) -> Result<()> {
    if pref_inputs_fp32() {
        return gemm(builder, tiles, tensor, x_float, x_off, x_ld, y, ld, batch);
    }
    if batch > SMALL_BATCH && tensor.group == 64 && tensor.cols % 64 == 0 {
        if !pref_weights_fp32() {
        if let Some(half) = &tensor.w16 {
            if tensor.rows <= tensor.w16_rows && ld <= tensor.w16_rows {
                let n = tensor.rows;
                let slices = half_grid_slices(tiles, n, ld, batch);
                return gemm_half_sliced(
                    builder,
                    tensor,
                    half,
                    x_half,
                    x_off,
                    x_ld,
                    y,
                    n,
                    ld,
                    batch,
                    slices,
                    tiles.gemm_partial,
                    tiles.cpad,
                    true,
                    tiles.lora_merged,
                );
            }
        }
        }
    }
    if batch > SMALL_BATCH && tensor.group == 64 && tensor.cols % 32 == 0 {
        let n = tensor.rows;
        let base = ld.div_ceil(32) * batch.div_ceil(32);
        let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
        let mut slices = 1usize;
        while slices * 2 <= cap && base * slices < 512 {
            slices *= 2;
        }
        return gemm_m64(
            builder, tiles, tensor, n, x_half, x_off, x_ld, y, ld, batch, slices, true,
        );
    }
    gemm(builder, tiles, tensor, x_float, x_off, x_ld, y, ld, batch)
}

/// Number of K slices used when a GEMM has too few output tiles to fill the GPU.
const K_SLICES: usize = 8;
const SMALL_SLICES: usize = 32;

/// Picks K slices for the 32x32 half tile so small grids fill the GPU.
fn half_grid_slices(tiles: &BatchTiles, n: usize, ld: usize, batch: usize) -> usize {
    let grid = batch.div_ceil(32) * n.div_ceil(32).max(1);
    let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
    let mut slices = 1usize;
    while slices * 2 <= cap && grid * slices < 128 {
        slices *= 2;
    }
    slices
}

/// Split-K GEMM: fixed-order slices over K, then a reduction lands the row in `y`.
#[allow(clippy::too_many_arguments)]
fn gemm_split(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_float: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    cpad: usize,
    partial: usize,
    x_is_half: bool,
) -> Result<()> {
    // Short blocks take the eight-row tile unsplit, so the verify plan sums K once.
    if batch <= SMALL_BATCH {
        if TILED_VERIFY && batch <= 16 && tensor.tiled.is_some() && tensor.cols % 256 == 0 {
            return gemm_tiled_r8(builder, tiles, tensor, x_float, y, ld, batch);
        }
        if !pref_weights_fp32() {
        if let Some(half) = &tensor.w16 {
            if n <= tensor.w16_rows && ld <= tensor.w16_rows {
                let slices = half_grid_slices(tiles, n, ld, batch);
                return gemm_half_sliced(
                    builder,
                    tensor,
                    half,
                    x_float,
                    x_off,
                    x_ld,
                    y,
                    n,
                    ld,
                    batch,
                    slices,
                    tiles.gemm_partial,
                    tiles.cpad,
                    false,
                    tiles.lora_merged,
                );
            }
        }
        }
        if batch <= 32 && small_dense_ok(tensor, n) {
            let slices = small_dense_slices(tiles, n, ld, batch, tensor.cols);
            return gemm_q4_small_sliced(
                builder, tiles, tensor, n, x_float, x_off, x_ld, y, ld, batch, slices, partial,
            );
        }
        return gemm8(builder, tensor, n, x_float, x_off, x_ld, y, ld, batch);
    }
    if !pref_weights_fp32() {
    if let Some(half) = &tensor.w16 {
        if n <= tensor.w16_rows && ld <= tensor.w16_rows {
            let slices = half_grid_slices(tiles, n, ld, batch);
            return gemm_half_sliced(
                builder,
                tensor,
                half,
                x,
                x_off,
                x_ld,
                y,
                n,
                ld,
                batch,
                slices,
                partial,
                tiles.cpad,
                x_is_half,
                tiles.lora_merged,
            );
        }
    }
    }
    if tensor.group == 64 && tensor.cols % 32 == 0 {
        let base = ld.div_ceil(32) * batch.div_ceil(32);
        let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
        let mut slices = 1usize;
        while slices * 2 <= cap && base * slices < 512 {
            slices *= 2;
        }
        let (source, half_input) = if x_is_half && !pref_inputs_fp32() {
            (x, true)
        } else {
            (x_float, false)
        };
        return gemm_m64(
            builder, tiles, tensor, n, source, x_off, x_ld, y, ld, batch, slices, half_input,
        );
    }
    gemm_sliced(
        builder, tensor, n, x_float, x_off, x_ld, y, ld, batch, cpad, partial, K_SLICES,
    )
}

/// Split-K GEMM with an explicit slice count.
#[allow(clippy::too_many_arguments)]
fn gemm_sliced(
    builder: &mut Builder<'_>,
    tensor: &GpuAffine,
    n: usize,
    x: usize,
    x_off: usize,
    x_ld: usize,
    y: usize,
    ld: usize,
    batch: usize,
    cpad: usize,
    partial: usize,
    slices: usize,
) -> Result<()> {
    let span = tensor.cols.div_ceil(slices * 32) * 32;
    let mut binds = vec![
        (builder.weight(&tensor.packed), 0, tensor.packed_offset),
        (builder.weight(&tensor.scales), 1, tensor.scales_offset),
        (builder.weight(&tensor.biases), 2, tensor.biases_offset),
        (x, 3, x_off),
        (partial, 4, 0),
    ];
    // The slice index rides the grid, so one dispatch fills the GPU.
    for (slot, value) in [
        (5usize, tensor.cols as u32),
        (6, tensor.group as u32),
        (7, n as u32),
        (8, batch as u32),
        (9, ld as u32),
        (10, x_ld as u32),
        (11, span as u32),
        (12, (cpad * ld) as u32),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    emit_dense(builder, binds, ld, batch, x_ld, slices, tensor.cols)?;
    // Fixed slice order keeps the reduction deterministic.
    builder.emit(
        "gemm_q4_reduce",
        Some(0),
        &[slices as u32, (cpad * ld) as u32],
        vec![(partial, 1, 0), (y, 2, 0)],
        [(cpad * ld).div_ceil(256), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Norm, low-rank mix-down, post and mix-up over every row of the chunk.
#[allow(clippy::too_many_arguments)]
fn hyper_rows(
    builder: &mut Builder<'_>,
    weights: &HyperWeights,
    tiles: &BatchTiles,
    norm: usize,
    rows: usize,
    eps: u32,
    lowrank: usize,
    inject_hc: usize,
    fold: bool,
    tap: Option<usize>,
) -> Result<()> {
    let do_add = u32::from(fold);
    // Wide chunks normalize once into half and feed both hyper projections from it.
    let half_norm = rows > SMALL_BATCH && wide_half_norm_allowed();
    if rows <= 16 {
        builder.emit(
            "rmsnorm_rows_prepare_dual",
            Some(7),
            &[
                tiles.hidden as u32,
                eps,
                tiles.hc as u32,
                rows as u32,
                do_add,
                u32::from(half_norm),
            ],
            vec![
                (tiles.hidden_buf, 0, 0),
                (norm, 1, 0),
                (tiles.normed, 2, 0),
                (tiles.sub, 3, 0),
                (tiles.tiled_table, 4, 0),
                (tiles.tiled_sums, 5, 0),
                (tiles.inject, 6, 0),
            ],
            [
                if rows <= 8 {
                    8 * tiles.hc
                } else {
                    rows * tiles.hc
                },
                1,
                1,
            ],
            [256, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "rmsnorm_rows",
            Some(7),
            &[
                tiles.hidden as u32,
                eps,
                tiles.hc as u32,
                rows as u32,
                do_add,
                u32::from(half_norm),
            ],
            vec![
                (tiles.hidden_buf, 0, 0),
                (norm, 1, 0),
                (tiles.normed, 2, 0),
                (tiles.normed_h, 3, 0),
                (tiles.sub, 4, 0),
                (tiles.inject, 6, 0),
            ],
            [rows, 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    // The inject rows sit right after the low-rank rows inside the same buffer.
    let down_ld = if inject_hc == 0 {
        lowrank
    } else {
        tiles.down_ld
    };
    let (down_x, down_half) = if half_norm {
        (tiles.normed_h, true)
    } else {
        (tiles.normed, false)
    };
    gemm_split(
        builder,
        tiles,
        &weights.down,
        lowrank + inject_hc,
        down_x,
        tiles.normed,
        0,
        tiles.wide,
        tiles.down,
        down_ld,
        rows,
        tiles.cpad,
        tiles.gemm_partial,
        down_half,
    )?;
    let up = &weights.up;
    if tiles.tree && rows <= 8 && up.tiled.is_some() {
        builder.emit(
            "hyper_post_prepare",
            Some(4),
            &[
                rows as u32,
                down_ld as u32,
                lowrank as u32,
                tiles.hc as u32,
                inject_hc as u32,
            ],
            vec![
                (tiles.down, 0, 0),
                (tiles.inject, 1, 0),
                (tiles.tiled_table, 2, 0),
                (tiles.tiled_sums, 3, 0),
            ],
            [lowrank.div_ceil(32), if rows <= 8 { 1 } else { 2 }, 1],
            [128, 1, 1],
            false,
        )?;
        gemm_tiled_r8(
            builder,
            tiles,
            &weights.up,
            tiles.up,
            tiles.hyper_gate,
            up.rows,
            rows,
        )?;
        builder.emit(
            "hyper_mix_prepare",
            Some(6),
            &[rows as u32, tiles.hidden as u32, tiles.hc as u32],
            vec![
                (tiles.hyper_gate, 0, 0),
                (tiles.normed, 1, 0),
                (tiles.mixed, 2, 0),
                (tiles.mixed_h, 3, 0),
                (tiles.tiled_table, 4, 0),
                (tiles.tiled_sums, 5, 0),
            ],
            [tiles.hidden.div_ceil(32), if rows <= 8 { 1 } else { 2 }, 1],
            [128, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "hyper_post",
            Some(3),
            &[
                rows as u32,
                down_ld as u32,
                lowrank as u32,
                tiles.hc as u32,
                inject_hc as u32,
                u32::from(half_norm),
            ],
            vec![
                (tiles.down, 0, 0),
                (tiles.up, 1, 0),
                (tiles.inject, 2, 0),
                (tiles.up_h, 4, 0),
            ],
            [rows * (lowrank + inject_hc).div_ceil(128), 1, 1],
            [128, 1, 1],
            false,
        )?;
        if rows <= 8 && up.tiled.is_some() {
            prepare_tiled(builder, tiles, tiles.up, 0, lowrank, rows, lowrank)?;
            gemm_tiled_r8(
                builder,
                tiles,
                &weights.up,
                tiles.up,
                tiles.hyper_gate,
                up.rows,
                rows,
            )?;
            builder.emit(
                "hyper_mix",
                Some(4),
                &[rows as u32, tiles.hidden as u32, tiles.hc as u32],
                vec![
                    (tiles.hyper_gate, 0, 0),
                    (tiles.normed, 1, 0),
                    (tiles.mixed, 2, 0),
                    (tiles.mixed_h, 3, 0),
                ],
                [(rows * tiles.hidden).div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
        } else if let Some(half) = &up.w16 {
            let half_w = builder.weight(half);
            builder.emit(
                if rows <= 16 {
                    "gemm_half_hyper_up_mix2_f16"
                } else if half_norm {
                    "gemm_half_hyper_up_mix2"
                } else {
                    "gemm_half_hyper_up_mix2_f"
                },
                Some(5),
                &[
                    up.cols as u32,
                    up.rows as u32,
                    rows as u32,
                    lowrank as u32,
                    tiles.hidden as u32,
                    tiles.wide as u32,
                    tiles.hc as u32,
                ],
                vec![
                    (half_w, 0, 0),
                    (if half_norm { tiles.up_h } else { tiles.up }, 1, 0),
                    (
                        if half_norm {
                            tiles.normed_h
                        } else {
                            tiles.normed
                        },
                        2,
                        0,
                    ),
                    (tiles.mixed, 3, 0),
                    (tiles.mixed_h, 4, 0),
                ],
                [
                    tiles.hidden.div_ceil(16),
                    if rows <= 16 {
                        rows.div_ceil(16)
                    } else {
                        rows.div_ceil(32)
                    },
                    1,
                ],
                [64, 1, 1],
                false,
            )?;
            builder.tgmem(8192);
        } else {
            let up_packed = builder.weight(&up.packed);
            let up_scales = builder.weight(&up.scales);
            let up_biases = builder.weight(&up.biases);
            builder.emit(
                if half_norm {
                    "gemm_q4_hyper_up_mix_h"
                } else {
                    "gemm_q4_hyper_up_mix"
                },
                Some(7),
                &[
                    up.cols as u32,
                    up.group as u32,
                    up.rows as u32,
                    rows as u32,
                    lowrank as u32,
                    tiles.hidden as u32,
                    tiles.wide as u32,
                    tiles.hc as u32,
                ],
                vec![
                    (up_packed, 0, up.packed_offset),
                    (up_scales, 1, up.scales_offset),
                    (up_biases, 2, up.biases_offset),
                    (if half_norm { tiles.up_h } else { tiles.up }, 3, 0),
                    (if half_norm { tiles.normed_h } else { tiles.normed }, 4, 0),
                    (tiles.mixed, 5, 0),
                    (tiles.mixed_h, 6, 0),
                ],
                if half_norm {
                    [tiles.hidden.div_ceil(32), rows.div_ceil(32), 1]
                } else {
                    [tiles.hidden.div_ceil(64), rows.div_ceil(64), 1]
                },
                [128, 1, 1],
                false,
            )?;
            builder.tgmem(16384);
        }
    }
    // DFlash2 reads the next layer's mixer output, not the stream mean.
    if let Some(slot) = tap {
        builder.emit(
            "dflash2_copy",
            Some(2),
            &[(rows * tiles.hidden) as u32],
            vec![
                (tiles.mixed, 0, 0),
                (tiles.taps, 1, slot * tiles.cpad * tiles.hidden * 4),
            ],
            [(rows * tiles.hidden).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// Chunk-wide expert routing: count, prefix, scatter.
fn moe_sort(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    config: &Qwen4Config,
    rows: usize,
    tree: bool,
    extra_tiles: u32,
) -> Result<()> {
    let top_k = config.top_k;
    let experts = config.experts;
    let pad = if tree && rows <= 8 { moe_tree_pad(rows) } else { moe_pad(rows) };
    if !tree {
        let count = builder.param(&[experts as u32])?;
        builder.emit(
            "zero_u32",
            None,
            &[],
            vec![(tiles.counts, 0, 0), (0, 1, count)],
            [experts.div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.emit(
            "moe_count",
            Some(2),
            &[rows as u32, top_k as u32],
            vec![(tiles.chosen, 0, 0), (tiles.counts, 1, 0)],
            [(rows * top_k).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    let xtiles_gate =
        if tree
            && rows <= 8
            && tiles.moe_tiled
            && config.moe_intermediate == 512
            && config.hidden == 2048
        {
            config.moe_intermediate.div_ceil(32)
        } else if !tree && rows <= 8 && config.moe_intermediate == 512 && config.hidden == 2048 {
            config.moe_intermediate.div_ceil(16)
        } else if tree && moe_tree_col_new(tree, rows) {
            config.moe_intermediate.div_ceil(32)
        } else if rows <= 8 {
            config.moe_intermediate.div_ceil(8)
        } else {
            config.moe_intermediate.div_ceil(32)
        } as u32;
    let xtiles_down = config.hidden.div_ceil(64) as u32;
    let chain_zero = 0u32;
    if tree && rows <= 8 && rows * top_k <= 256 {
        builder.emit(
            "moe_prefix_scatter",
            Some(4),
            &[
                experts as u32,
                pad as u32,
                xtiles_gate,
                xtiles_down,
                chain_zero,
                rows as u32,
                top_k as u32,
                if tree && rows <= 8 && config.moe_intermediate == 512 && config.hidden == 2048 {
                    moe_shared_extra(rows, tiles.moe_tiled)
                } else {
                    0
                },
            ],
            vec![
                (tiles.counts, 0, 0),
                (tiles.offsets, 1, 0),
                (tiles.padded, 2, 0),
                (tiles.cursor, 3, 0),
                (tiles.moe_tiles, 5, 0),
                (tiles.moe_args, 6, 0),
                (tiles.moe_chain, 7, 0),
                (tiles.chosen, 8, 0),
                (tiles.wts, 9, 0),
                (tiles.slot, 10, 0),
                (tiles.assign, 11, 0),
                (tiles.pw, 12, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "moe_prefix",
            Some(4),
            &[
                experts as u32,
                pad as u32,
                xtiles_gate,
                xtiles_down,
                chain_zero,
                extra_tiles,
            ],
            vec![
                (tiles.counts, 0, 0),
                (tiles.offsets, 1, 0),
                (tiles.padded, 2, 0),
                (tiles.cursor, 3, 0),
                (tiles.moe_tiles, 5, 0),
                (tiles.moe_args, 6, 0),
                (tiles.moe_chain, 7, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.emit(
            "moe_scatter",
            Some(8),
            &[rows as u32, top_k as u32],
            vec![
                (tiles.chosen, 0, 0),
                (tiles.wts, 1, 0),
                (tiles.offsets, 2, 0),
                (tiles.padded, 3, 0),
                (tiles.cursor, 4, 0),
                (tiles.slot, 5, 0),
                (tiles.slot, 6, 0),
                (tiles.assign, 7, 0),
                (tiles.pw, 9, 0),
            ],
            [(rows * top_k).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// Threadgroups that split one expert's rows; two keeps the grid data-independent.
const MOE_Z_TILES: u32 = 2;

/// Prefill QSA is wired and validated but not yet profitable with 32-row tiles:
/// the union of 32 rows' 512 selections covers 100% of 1024 blocks at 4K, 100%
/// at 2048 blocks and 87% at 8192, so the masked tile costs more than it saves.
/// Splash uses 8-row sparse tiles; enable this once that geometry lands.
pub(super) const QSA_PREFILL_ENABLED: bool = true;

/// Debug: run the union tile beside the gather so the two can be compared.
pub(super) const QSA_GATHER_AUDIT: bool = false;

/// Chunks at or under this row count take the per-row gather instead of the union tile.
pub(super) const QSA_GATHER_ROWS: usize = 64;

/// Rows each expert pads to; short blocks pad to 16 so they stop paying for 64.
fn moe_pad(rows: usize) -> usize {
    // Small blocks keep 16-row tiles; wider chunks pack 32-row tiles per expert.
    if rows <= MOE_SMALL_ROWS { 16 } else { 32 }
}

fn moe_tree_col_new(tree: bool, rows: usize) -> bool {
    tree && rows <= 8 && std::env::var_os("OXIDE_MOE_COLNEW").is_some()
}

fn moe_shared_extra(rows: usize, tiled: bool) -> u32 {
    if !tiled {
        return 1;
    }
    if rows > 1 { 2 } else { 1 }
}

fn moe_tree_pad(rows: usize) -> usize {
    if std::env::var_os("OXIDE_OLD_PAD").is_some() {
        8
    } else {
        rows.clamp(1, 4)
    }
}

/// Wide routed MoE projection on slot-major half rows through the MPP tile.
#[allow(clippy::too_many_arguments)]
fn moe_gather_mpp(
    builder: &mut Builder<'_>,
    base: &GpuAffine,
    tiles: &BatchTiles,
    x: usize,
    x_cols: usize,
    y: usize,
    y_half: usize,
    gate: usize,
    slot_scale: usize,
    out_rows: usize,
    experts: usize,
    mode: u32,
    max_tiles: usize,
    half_out: bool,
) -> Result<()> {
    let packed = builder.weight(&base.packed);
    let scales = builder.weight(&base.scales);
    let biases = builder.weight(&base.biases);
    builder.emit(
        "moe_gather_q4_mpp32",
        Some(10),
        &[
            x_cols as u32,
            base.group as u32,
            out_rows as u32,
            mode,
            u32::from(half_out),
        ],
        vec![
            (packed, 0, base.packed_offset),
            (scales, 1, base.scales_offset),
            (biases, 2, base.biases_offset),
            (x, 3, 0),
            (y, 4, 0),
            (y_half, 5, 0),
            (gate, 6, 0),
            (slot_scale, 7, 0),
            (tiles.padded, 8, 0),
            (tiles.counts, 9, 0),
            (tiles.moe_tiles, 11, 0),
            (tiles.moe_args, 12, 0),
        ],
        [out_rows.div_ceil(128), max_tiles, 1],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(16384);
    Ok(())
}

/// One grouped expert projection over every routed pair.
#[allow(clippy::too_many_arguments)]
fn moe_gather(
    builder: &mut Builder<'_>,
    base: &GpuAffine,
    tiles: &BatchTiles,
    x: usize,
    x_cols: usize,
    y: usize,
    out_rows: usize,
    x_is_pad: bool,
    config: &Qwen4Config,
    fused: bool,
) -> Result<()> {
    let packed = builder.weight(&base.packed);
    let scales = builder.weight(&base.scales);
    let biases = builder.weight(&base.biases);
    // Short blocks use the 16-row tile, mid chunks the 32-row one, wide ones the double-buffered 64-row pad.
    let small = tiles.rows <= MOE_SMALL_ROWS;
    let mid = tiles.rows <= 512;
    let wide = !small && !mid;
    let mut params = vec![
        x_cols as u32,
        base.group as u32,
        out_rows as u32,
        u32::from(x_is_pad),
        MOE_Z_TILES,
    ];
    // The wide tile can fuse the expert activation into the down gather's stage.
    if wide {
        params.push(u32::from(fused));
    }
    let mut binds = vec![
        (packed, 0, base.packed_offset),
        (scales, 1, base.scales_offset),
        (biases, 2, base.biases_offset),
        (x, 3, 0),
        (y, 4, 0),
        (tiles.padded, 5, 0),
        (tiles.counts, 6, 0),
        (tiles.assign, 7, 0),
    ];
    if wide {
        binds.push((tiles.gate, 9, 0));
        binds.push((tiles.pw, 10, 0));
    }
    builder.emit(
        if small && tiles.rows <= 8 {
            "moe_gather_q4_8"
        } else if small {
            "moe_gather_q4_16_bf16"
        } else if mid {
            "moe_gather_q4_m16d"
        } else {
            "moe_gather_q4_n128_k32d"
        },
        Some(8),
        &params,
        binds,
        [
            out_rows.div_ceil(if small { 64 } else { 128 }),
            config.experts,
            MOE_Z_TILES as usize,
        ],
        [
            if small {
                64
            } else if mid {
                128
            } else {
                256
            },
            1,
            1,
        ],
        false,
    )?;
    // Both double-buffered tiles stage two K blocks of weights and activations.
    if mid && !small {
        builder.tgmem(19456);
    } else if wide {
        builder.tgmem(25600);
    }
    Ok(())
}

/// Builds the whole chunk plan for `rows` tokens.
pub(super) fn plan(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &Qwen4Weights,
    layers: &[LayerBuf],
    rows: usize,
    per_row: bool,
    taps: &[usize],
    context: usize,
    dense_qsa: bool,
    tree: bool,
    qsa_tree_chunks: usize,
) -> Result<BatchTiles> {
    if tree {
        let missing = weights.layers.iter().any(|layer| {
            layer.attn.is_some()
                && layer
                    .attn
                    .as_ref()
                    .is_some_and(|attn| attn.indexer.is_none())
        });
        if missing || !config.has_qsa() {
            return Err(crate::qwen4::Qwen4Error::Config(
                "tree verify requires QSA on every attention layer".into(),
            ));
        }
    }
    let hidden = config.hidden;
    let hc = config.hc;
    let wide = config.hc_width();
    let conv_dim = config.gdn_conv_dim();
    let value_dim = config.gdn_value();
    let key_width = config.gdn_key();
    let head_dim = config.head_dim;
    let kv_dim = config.kv_heads * head_dim;
    let q_width = config.heads * head_dim;
    let q_full = q_width * 2;
    let inter = config.moe_intermediate;
    let top_k = config.top_k;
    let experts = config.experts;
    let eps = config.eps.to_bits();
    let theta = (config.rope_theta as f32).to_bits();
    let scale_q = (1.0f32 / (config.gdn_key_dim as f32).sqrt()).to_bits();
    let one = 1.0f32.to_bits();
    let cpad = if per_row {
        rows
    } else {
        rows.div_ceil(128) * 128
    };
    let down_ld = (config.hc_lowrank + hc).div_ceil(64) * 64;
    let ab_ld = 64;
    let assignments = rows * top_k;
    let tree_pad = if tree && rows <= 8 { moe_tree_pad(rows) } else { moe_pad(rows) };
    let max_padded = assignments + experts.min(assignments) * (tree_pad - 1);
    let max_padded_big = assignments + experts.min(assignments) * (moe_pad(rows) - 1);
    let small_only = std::env::var("OXIDE_SMALL_ONLY").ok();
    let mp = |name: &str| -> usize {
        match &small_only {
            None => max_padded,
            Some(list) => {
                if list.split(',').any(|entry| entry == name) { max_padded } else { max_padded_big }
            }
        }
    };
    // A narrow plan splits K over wide projections; a wide plan keeps the low-rank room.
    let split_room = if rows <= SMALL_BATCH {
        4096 * 8
    } else {
        down_ld * SMALL_SLICES
    };
    // One bitmap word covers 32 four-token blocks; capacity is the context's blocks.
    let qsa_alloc = QSA_PREFILL_ENABLED && config.has_qsa();
    let idx_words = if qsa_alloc {
        context.div_ceil(config.qsa_ratio.max(1)).div_ceil(32)
    } else {
        1
    };
    let mut gdn_ord = vec![0usize; config.layers];
    let mut ngdn = 0usize;
    for (idx, layer) in weights.layers.iter().enumerate() {
        if layer.gdn.is_some() {
            gdn_ord[idx] = ngdn;
            ngdn += 1;
        }
    }
    let mut tape_qkv = vec![0usize; config.layers];
    let mut tape_a = vec![0usize; config.layers];
    let mut tape_b = vec![0usize; config.layers];
    let mut tape_idx_qk = vec![0usize; config.layers];
    let mut tape_tree_bkey = vec![0usize; config.layers];
    let mut tape_gdn_q2 = vec![0usize; config.layers];
    let mut tape_gdn_k2 = vec![0usize; config.layers];
    let mut tape_gdn_conv = vec![0usize; config.layers];
    let mut tape_qkv_off = vec![0usize; config.layers];
    let mut tape_a_off = vec![0usize; config.layers];
    let mut tape_b_off = vec![0usize; config.layers];
    let mut tape_gdn_q2_off = vec![0usize; config.layers];
    let mut tape_gdn_k2_off = vec![0usize; config.layers];
    let mut tape_gdn_conv_off = vec![0usize; config.layers];
    if tree {
        let key_stride = rows * config.gdn_key() * 4;
        let conv_stride = rows * conv_dim * 4;
        let ab_stride = rows * ab_ld * 4;
        let (q2_arena, k2_arena, conv_arena) = if ngdn > 0 {
            (
                builder.alloc(ngdn * key_stride)?,
                builder.alloc(ngdn * key_stride)?,
                builder.alloc(ngdn * conv_stride)?,
            )
        } else {
            (0, 0, 0)
        };
        let (qkv_arena, a_arena, b_arena) = if ngdn > 0 && per_row {
            (
                builder.alloc(ngdn * conv_stride)?,
                builder.alloc(ngdn * ab_stride)?,
                builder.alloc(ngdn * ab_stride)?,
            )
        } else {
            (0, 0, 0)
        };
        for (idx, layer) in weights.layers.iter().enumerate() {
            if layer.attn.is_some() {
                tape_tree_bkey[idx] = builder.alloc(rows * config.qsa_head_dim * 4)?;
            }
            if layer.gdn.is_some() {
                let ord = gdn_ord[idx];
                tape_gdn_q2[idx] = q2_arena;
                tape_gdn_q2_off[idx] = ord * key_stride;
                tape_gdn_k2[idx] = k2_arena;
                tape_gdn_k2_off[idx] = ord * key_stride;
                tape_gdn_conv[idx] = conv_arena;
                tape_gdn_conv_off[idx] = ord * conv_stride;
                if per_row {
                    tape_qkv[idx] = qkv_arena;
                    tape_qkv_off[idx] = ord * conv_stride;
                    tape_a[idx] = a_arena;
                    tape_a_off[idx] = ord * ab_stride;
                    tape_b[idx] = b_arena;
                    tape_b_off[idx] = ord * ab_stride;
                }
            }
        }
    }
    let gdn_conv_w = vec![0usize; config.layers];
    let mut gdn_a_log = vec![0usize; config.layers];
    let mut gdn_dt_bias = vec![0usize; config.layers];
    let mut gdn_a_log_off = vec![0usize; config.layers];
    let mut gdn_dt_bias_off = vec![0usize; config.layers];
    if tree && ngdn > 0 {
        let mut a_logs = Vec::with_capacity(ngdn * config.gdn_value_heads);
        let mut dts = Vec::with_capacity(ngdn * config.gdn_value_heads);
        for layer in &weights.layers {
            if let Some(gdn) = &layer.gdn {
                a_logs.extend_from_slice(&gdn.a_log);
                dts.extend_from_slice(&gdn.dt_bias);
            }
        }
        let a_arena = builder.upload_f32(&a_logs)?;
        let d_arena = builder.upload_f32(&dts)?;
        for (idx, layer) in weights.layers.iter().enumerate() {
            if layer.gdn.is_some() {
                let ord = gdn_ord[idx];
                gdn_a_log[idx] = a_arena;
                gdn_dt_bias[idx] = d_arena;
                gdn_a_log_off[idx] = ord * config.gdn_value_heads * 4;
                gdn_dt_bias_off[idx] = ord * config.gdn_value_heads * 4;
            }
        }
    }
    let qsa_k_norm = vec![0usize; config.layers];
    let mut tape_ple_gated = 0usize;
    let mut tape_ple_rms = 0usize;
    if per_row {
        let idx_width = (config.qsa_heads + config.qsa_kv_heads) * config.qsa_head_dim;
        for (idx, layer) in weights.layers.iter().enumerate() {
            if layer.gdn.is_some() {
                if !tree {
                    tape_qkv[idx] = builder.alloc(rows * conv_dim * 4)?;
                    tape_a[idx] = builder.alloc(rows * ab_ld * 4)?;
                    tape_b[idx] = builder.alloc(rows * ab_ld * 4)?;
                }
            } else if layer.attn.is_some() && config.has_qsa() {
                tape_idx_qk[idx] = builder.alloc(rows * idx_width * 4)?;
            }
            if layer.ple.is_some() {
                tape_ple_gated = builder.alloc(rows * wide * 4)?;
                tape_ple_rms = builder.alloc(rows * hc * 4)?;
            }
        }
    }
    let lora_merged = weights.layers.iter().any(|layer| {
        layer
            .attn
            .as_ref()
            .and_then(|attn| attn.lora.as_ref())
            .is_some()
    });
    let moe_tiled = !weights.layers.is_empty()
        && weights.layers.iter().all(|layer| {
            layer.moe.gate_tiled.is_some()
                && layer.moe.up_tiled.is_some()
                && layer.moe.down_tiled.is_some()
                && layer.moe.shared_gate_tiled.is_some()
                && layer.moe.shared_up_tiled.is_some()
                && layer.moe.shared_down_tiled.is_some()
        });
    let mut tiles = BatchTiles {
        rows,
        cpad,
        lora_merged,
        moe_tiled,
        ple_start: None,
        hidden,
        wide,
        hc,
        down_ld,
        hidden_buf: builder.alloc(cpad * wide * 4)?,
        normed: builder.alloc(if rows > SMALL_BATCH && wide_half_norm_allowed() { wide * 4 } else { cpad * wide * 4 })?,
        normed_h: builder.alloc(cpad * wide * 2)?,
        down: builder.alloc(cpad * down_ld * 4)?,
        up: builder.alloc(cpad * config.hc_lowrank * 4)?,
        up_h: builder.alloc(cpad * config.hc_lowrank * 2)?,
        inject: builder.alloc(cpad * hc * 4)?,
        mixed: builder.alloc(cpad * hidden * 4)?,
        mixed_h: builder.zeroed((cpad + 8) * hidden * 2)?,
        sub: builder.alloc(cpad * hidden * 4)?,
        qkv: builder.alloc(cpad * conv_dim * 4)?,
        z: builder.alloc(cpad * value_dim * 4)?,
        a: builder.alloc(cpad * ab_ld * 4)?,
        b: builder.alloc(cpad * ab_ld * 4)?,
        gdn_den: builder.alloc(cpad * ab_ld * 4)?,
        gdn_decay: builder.alloc(cpad * ab_ld * 4)?,
        ab_ld,
        conv_out: builder.alloc(cpad * conv_dim * 4)?,
        q2: builder.alloc(cpad * key_width * 4)?,
        k2: builder.alloc(cpad * key_width * 4)?,
        delta: builder.alloc(cpad * value_dim * 4)?,
        gated: builder.alloc(cpad * value_dim * 4)?,
        gated_h: builder.alloc(cpad * value_dim * 2)?,
        q: builder.alloc(cpad * q_full * 4)?,
        k: builder.alloc(cpad * kv_dim * 4)?,
        v: builder.alloc(cpad * kv_dim * 4)?,
        qn: builder.alloc(cpad * q_width * 4)?,
        merged: builder.alloc(cpad * q_width * 4)?,
        merged_h: builder.alloc(cpad * q_width * 2)?,
        lora_t: builder.alloc(cpad * 96 * 4)?,
        router: builder.alloc(cpad * experts * 4)?,
        shared_logit: builder.alloc(cpad * 4)?,
        chosen: builder.alloc(cpad * top_k * 4)?,
        wts: builder.alloc(cpad * top_k * 4)?,
        shared_scale: builder.alloc(cpad * 4)?,
        counts: builder.zeroed(experts * 4)?,
        offsets: builder.alloc((experts + 1) * 4)?,
        padded: builder.alloc((experts + 1) * 4)?,
        cursor: builder.alloc((experts + 1) * 4)?,
        assign: builder.alloc(mp("assign") * 4)?,
        slot: builder.alloc(cpad * top_k * 4)?,
        pw: builder.alloc(mp("pw") * 4)?,
        gate: builder.alloc(mp("gate") * inter * 4)?,
        act_h: builder.zeroed((mp("act_h") + 8) * inter * 2)?,
        act_sums: builder.zeroed(mp("act_sums") * (inter / 32) * 4)?,
        partial: builder.alloc(
            (mp("partial") * hidden * if rows > MOE_MID_ROWS && !tree { 2 } else { 4 })
                .max(if tree && rows <= 16 { qsa_tree_chunks * rows * q_width * 4 } else { 0 }),
        )?,
        shared_gate: builder.alloc(cpad * inter * 4)?,
        shared_up: builder.alloc(cpad * inter * 4)?,
        shared_act: builder.alloc(cpad * inter * 4)?,
        shared_act_h: builder.alloc((cpad + 8) * inter * 2)?,
        shared_down: builder.alloc(cpad * hidden * 4)?,
        logits: builder.alloc(if per_row {
            rows * config.vocab * 4
        } else {
            config.vocab * 4
        })?,
        count: builder.alloc(4)?,
        positions: builder.alloc(cpad * 4)?,
        lengths: builder.alloc(cpad * 4)?,
        emb: builder.alloc(cpad * config.ple_embed * 4)?,
        emb_h: builder.alloc(cpad * config.ple_embed * 2)?,
        ple_key: builder.alloc(cpad * wide * 4)?,
        ple_value: builder.alloc(cpad * config.ple_embed * 4)?,
        ple_gated: builder.alloc(cpad * wide * 4)?,
        ple_rms: builder.alloc(cpad * hc * 4)?,
        gemm_partial: builder.alloc(cpad.max(128) * split_room * 4)?,
        split_room,
        idx_qk: builder.alloc(if config.has_qsa() {
            cpad * (config.qsa_heads + config.qsa_kv_heads) * config.qsa_head_dim * 4
        } else {
            16
        })?,
        idx_q: builder.alloc(if config.has_qsa() {
            cpad * config.qsa_heads * config.qsa_head_dim * 4
        } else {
            16
        })?,
        idx_scores: builder.alloc(if config.has_qsa() {
            128 * idx_words * 32 * 4
        } else {
            16
        })?,
        idx_bitmap: builder.alloc(if config.has_qsa() {
            cpad * idx_words * 4
        } else {
            16
        })?,
        idx_group: builder.alloc(if config.has_qsa() {
            cpad.div_ceil(32) * idx_words * 4
        } else {
            16
        })?,
        idx_guard: builder.zeroed(if config.has_qsa() { cpad * 16 } else { 16 })?,
        idx_run: builder.alloc(16)?,
        taps: builder.alloc(if taps.is_empty() {
            16
        } else {
            cpad * taps.len() * hidden * 4
        })?,
        idx_words,
        moe_x_h: builder.zeroed((mp("moe_x_h") + 8) * hidden * 2)?,
        moe_x_f: builder.alloc(if rows <= 16 {
            mp("moe_x_f") * hidden * 4
        } else {
            top_k * moe_pad(1) * hidden * 4
        })?,
        act_f: builder.alloc(if rows <= 16 {
            mp("act_f") * inter * 4
        } else {
            top_k * moe_pad(1) * inter * 4
        })?,
        moe_x_sums: builder.zeroed(mp("moe_x_sums") * (hidden / 32) * 4)?,
        moe_tiles: builder.alloc(assignments.max(1) * 4)?,
        moe_args: builder.alloc(64)?,
        moe_chain: builder.zeroed((mp("moe_chain") / 8 + 2) * (1 + config.hidden.div_ceil(64)) * 4)?,
        tiled_table: builder
            .alloc(wide.max(q_width).max(value_dim).max(config.ple_embed) * 16 * 4 + 1024)?,
        tiled_sums: builder.alloc(
            (wide.max(q_width).max(value_dim).max(config.ple_embed) / 16 * 8
                + wide.max(q_width).max(value_dim).max(config.ple_embed) / 32 * 8)
                * 8
                + 2048,
        )?,
        tiled_counters: builder.zeroed(512 * 4)?,
        hyper_gate: builder.alloc(if rows <= 8 { cpad * wide * 4 } else { wide * 4 })?,
        row_tokens: builder.alloc(cpad * 4)?,
        argmax_vals: builder.alloc(cpad * 8 * 4)?,
        argmax_idx: builder.alloc(cpad * 8 * 4)?,
        tape_qkv,
        tape_a,
        tape_b,
        tape_qkv_off,
        tape_a_off,
        tape_b_off,
        tape_idx_qk,
        tape_tree_bkey,
        tape_gdn_q2,
        tape_gdn_k2,
        tape_gdn_conv,
        tape_gdn_q2_off,
        tape_gdn_k2_off,
        tape_gdn_conv_off,
        gdn_ngdn: ngdn,
        tape_ple_gated,
        tape_ple_rms,
        tree,
        tree_anc: builder.alloc(rows.max(1) * 4)?,
        tree_depth: builder.alloc(rows.max(1) * 4)?,
        tree_attended: builder.alloc(rows.max(1) * 4)?,
        tree_path: builder.alloc(32 * 4)?,
        tree_commit_positions: builder.alloc(4)?,
        idx_blocks: builder.alloc(if tree { rows * 1024 * 4 } else { 16 })?,
        idx_row_counts: builder.alloc(if tree { rows * 4 } else { 16 })?,
        row_slots: builder.alloc(rows.max(1) * 4)?,
        gdn_tz: builder.alloc(if tree {
            rows * config.gdn_value_heads * config.gdn_key_dim * 4
        } else {
            16
        })?,
        gdn_tc: builder.alloc(if tree {
            rows * rows * config.gdn_value_heads * 4
        } else {
            16
        })?,
        gdn_conv_w,
        gdn_a_log,
        gdn_dt_bias,
        gdn_a_log_off,
        gdn_dt_bias_off,
        qsa_k_norm,
        ple_norm_conv: 0,
        ple_conv_w: 0,
    };

    builder.begin_batch();
    for (index, layer) in weights.layers.iter().enumerate() {
        let state = &layers[index];
        let norm_attn = builder.upload_f32(&layer.attn_hc.norm)?;
        let norm_mlp = builder.upload_f32(&layer.mlp_hc.norm)?;
        if let Some(ple) = &layer.ple {
            if tiles.ple_start.is_none() {
                tiles.ple_start = Some(builder.batch.len());
            }
            plan_ple(builder, config, ple, state, &mut tiles, tree)?;
        }
        // The draft reads a layer's output, which this layer's mix normalizes.
        let tap = index
            .checked_sub(1)
            .and_then(|prev| taps.iter().position(|layer| *layer == prev));
        hyper_rows(
            builder,
            &layer.attn_hc,
            &tiles,
            norm_attn,
            rows,
            eps,
            config.hc_lowrank,
            config.hc,
            false,
            tap,
        )?;
        if let Some(gdn) = &layer.gdn {
            plan_gdn(
                builder, config, gdn, state, &mut tiles, index, eps, scale_q, one,
            )?;
        } else if let Some(attn) = &layer.attn {
            let prune_attn = !per_row
                && !tree
                && rows > 1
                && index + 1 == weights.layers.len()
                && attn.indexer.is_some()
                && dense_qsa
                && rows / config.qsa_ratio <= config.qsa_top_blocks()
                && config.head_dim == 256
                && config.has_qsa();
            plan_attn(
                builder,
                config,
                attn,
                state,
                &mut tiles,
                index,
                theta,
                dense_qsa,
                tree,
                prune_attn,
                qsa_tree_chunks,
            )?;
        }
        let prune_tail = !per_row && !tree && rows > 1 && index + 1 == weights.layers.len();
        if prune_tail {
            // Only the last row reaches the head, so move its streams to row zero.
            let prune_attn = layer.attn.as_ref().is_some_and(|attn| {
                attn.indexer.is_some()
                    && dense_qsa
                    && rows / config.qsa_ratio <= config.qsa_top_blocks()
                    && config.head_dim == 256
                    && config.has_qsa()
            });
            capture_last_row(builder, &tiles, tiles.hidden_buf, tiles.hidden_buf, wide, wide)?;
            if !prune_attn {
                capture_last_row(builder, &tiles, tiles.sub, tiles.sub, hidden, hidden)?;
            }
            capture_last_row(builder, &tiles, tiles.inject, tiles.inject, hc, hc)?;
            plan_mlp_moe(builder, config, layer, &tiles, norm_mlp, 1, eps, false)?;
        } else {
            plan_mlp_moe(builder, config, layer, &tiles, norm_mlp, rows, eps, false)?;
        }
    }
    // The head only needs the last row, so one GEMV closes the chunk.
    let norm = builder.upload_f32(&weights.final_mixer.norm)?;
    let tail_pruned = !per_row && !tree && rows > 1 && !weights.layers.is_empty();
    let head_rows = if tail_pruned { 1 } else { rows };
    hyper_rows(
        builder,
        &weights.final_mixer,
        &tiles,
        norm,
        head_rows,
        eps,
        config.hc_lowrank,
        0,
        false,
        None,
    )?;
    if per_row {
        if rows <= 16 && (!tiles.tree || rows > 8) {
            prepare_tiled(builder, &tiles, tiles.mixed, 0, hidden, rows, hidden)?;
        }
        // Verification needs every row's logits; the small MPP tile shares weights.
        gemm(
            builder,
            &tiles,
            &weights.lm_head,
            tiles.mixed,
            0,
            hidden,
            tiles.logits,
            config.vocab,
            rows,
        )?;
        if rows <= 16 {
            let vocab = config.vocab;
            builder.emit(
                "argmax_partial",
                Some(3),
                &[vocab as u32, rows as u32, 8],
                vec![
                    (tiles.logits, 0, 0),
                    (tiles.argmax_vals, 1, 0),
                    (tiles.argmax_idx, 2, 0),
                ],
                [rows * 8, 1, 1],
                [256, 1, 1],
                false,
            )?;
            builder.emit(
                "argmax_merge",
                Some(3),
                &[vocab as u32, rows as u32, 8],
                vec![
                    (tiles.argmax_vals, 0, 0),
                    (tiles.argmax_idx, 1, 0),
                    (tiles.row_tokens, 2, 0),
                ],
                [rows, 1, 1],
                [32, 1, 1],
                false,
            )?;
        }
    } else {
        let at = if tail_pruned {
            0
        } else {
            (rows - 1) * hidden * 4
        };
        builder.gemv_at(
            &weights.lm_head,
            tiles.mixed,
            at,
            tiles.logits,
            0,
            config.vocab,
        )?;
    }
    builder.end_batch();
    Ok(tiles)
}

/// Copies one float run into a tape slot for a later verify commit.
fn capture_f32(
    builder: &mut Builder<'_>,
    src: usize,
    src_off: usize,
    dst: usize,
    dst_off: usize,
    count: usize,
) -> Result<()> {
    builder.emit(
        "dflash2_copy",
        Some(2),
        &[count as u32],
        vec![(src, 0, src_off), (dst, 1, dst_off)],
        [count.div_ceil(256).max(1), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Copies the last live row of a padded chunk plan into row zero.
fn capture_last_row(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    src: usize,
    dst: usize,
    width: usize,
    src_stride: usize,
) -> Result<()> {
    builder.emit(
        "q4_copy_last_row",
        Some(3),
        &[width as u32, src_stride as u32],
        vec![
            (src, 0, 0),
            (dst, 1, 0),
            (tiles.count, 2, 0),
        ],
        [width.div_ceil(256).max(1), 1, 1],
        [256, 1, 1],
        false,
    )
}

/// Folds the previous branch and runs the MLP/mixer/MoE block for `rows` rows.
#[allow(clippy::too_many_arguments)]
fn plan_mlp_moe(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    layer: &crate::qwen4::Qwen4Layer,
    tiles: &BatchTiles,
    norm_mlp: usize,
    rows: usize,
    eps: u32,
    force_half_short: bool,
) -> Result<()> {
    let hidden = tiles.hidden;
    let hc = tiles.hc;
    let inter = config.moe_intermediate;
    let top_k = config.top_k;
    let experts = config.experts;
    let fuse_shared_tiles = !tiles.tree
        && rows > 16
        && rows <= MOE_MID_ROWS
        && tiles.moe_tiled
        && inter == 512
        && hidden == 2048
        && std::env::var_os("OXIDE_NO_FUSED_SHARED").is_none();
    let shared_tiles = if fuse_shared_tiles {
        rows.div_ceil(moe_pad(rows)) as u32
    } else {
        0
    };
    hyper_rows(
        builder,
        &layer.mlp_hc,
        &tiles,
        norm_mlp,
        rows,
        eps,
        config.hc_lowrank,
        config.hc,
        true,
        None,
    )?;
    let grouped = tiles.tree && rows > 1 && rows <= 16 && hidden == 2048 && experts % 4 == 0;
    let router = if grouped {
        builder.upload_u16(&layer.moe.router_bits)?
    } else {
        builder.upload_f32(&layer.moe.router)?
    };
    let scalar = &layer.moe.shared_gate_scalar;
    let sp = builder.weight(&scalar.packed);
    let ss = builder.weight(&scalar.scales);
    let sb = builder.weight(&scalar.biases);
    // Wide chunks batch the router dot on the tensor pipe; short ones keep the per-row dot.
    if rows > 16 || (rows > 8 && !tiles.tree) {
        builder.emit(
            "router_mpp_rows",
            Some(3),
            &[hidden as u32, experts as u32, rows as u32, hidden as u32],
            vec![(router, 0, 0), (tiles.mixed, 1, 0), (tiles.router, 2, 0)],
            [experts.div_ceil(16), rows.div_ceil(32), 1],
            [32, 1, 1],
            false,
        )?;
    } else if rows > 1 && !tiles.tree {
        builder.emit(
            "router_rows_multi",
            Some(3),
            &[hidden as u32, experts as u32, rows as u32, hidden as u32],
            vec![(router, 0, 0), (tiles.mixed, 1, 0), (tiles.router, 2, 0)],
            [experts.div_ceil(2), 1, 1],
            [256, 1, 1],
            false,
        )?;
    } else if rows > 1 && hidden == 2048 && experts % 4 == 0 && rows <= 16 {
        let warps = rows.div_ceil(2) * (experts / 2);
        let router_tgs = warps.div_ceil(4);
        builder.emit(
            "router_rows_grouped",
            Some(3),
            &[
                hidden as u32,
                experts as u32,
                rows as u32,
                hidden as u32,
                router_tgs as u32,
                config.group as u32,
            ],
            vec![
                (router, 0, 0),
                (tiles.mixed, 1, 0),
                (tiles.router, 2, 0),
                (tiles.counts, 4, 0),
                (sp, 5, scalar.packed_offset),
                (ss, 6, scalar.scales_offset),
                (sb, 7, scalar.biases_offset),
                (tiles.shared_scale, 8, 0),
            ],
            [router_tgs + rows, 1, 1],
            [128, 1, 1],
            false,
        )?;
    } else if rows > 1 {
        builder.emit(
            "router_rows_exact_shared",
            Some(3),
            &[hidden as u32, experts as u32, rows as u32, hidden as u32],
            vec![(router, 0, 0), (tiles.mixed, 1, 0), (tiles.router, 2, 0)],
            [experts.div_ceil(4), 1, 1],
            [128, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "router_rows",
            Some(3),
            &[hidden as u32, experts as u32, rows as u32, hidden as u32],
            vec![(router, 0, 0), (tiles.mixed, 1, 0), (tiles.router, 2, 0)],
            [rows, 1, 1],
            [128, 1, 1],
            false,
        )?;
    }
    let fused_route = tiles.tree
        && rows > 1
        && rows <= 8
        && tiles.moe_tiled
        && hidden == 2048
        && config.moe_intermediate == 512
        && rows * top_k <= 256
        && top_k <= 8
        && experts <= 256;
    if fused_route {
        let pad = moe_tree_pad(rows);
        let xtiles_gate = config.moe_intermediate.div_ceil(32);
        let xtiles_down = config.hidden.div_ceil(64);
        builder.emit(
            "router_tree_fused",
            Some(18),
            &[
                experts as u32,
                top_k as u32,
                rows as u32,
                hidden as u32,
                config.group as u32,
                pad as u32,
                xtiles_gate as u32,
                xtiles_down as u32,
                0u32,
                moe_shared_extra(rows, true),
            ],
            vec![
                (tiles.router, 0, 0),
                (tiles.chosen, 1, 0),
                (tiles.wts, 2, 0),
                (tiles.counts, 3, 0),
                (sp, 4, scalar.packed_offset),
                (ss, 5, scalar.scales_offset),
                (sb, 6, scalar.biases_offset),
                (tiles.mixed, 7, 0),
                (tiles.shared_scale, 8, 0),
                (tiles.offsets, 9, 0),
                (tiles.padded, 10, 0),
                (tiles.cursor, 11, 0),
                (tiles.moe_tiles, 12, 0),
                (tiles.moe_args, 13, 0),
                (tiles.moe_chain, 14, 0),
                (tiles.slot, 15, 0),
                (tiles.assign, 16, 0),
                (tiles.pw, 17, 0),
            ],
            [1, 1, 1],
            [256, 1, 1],
            false,
        )?;
    } else if tiles.tree && rows <= 16 {
        builder.emit(
            "router_topk_tree",
            Some(9),
            &[
                experts as u32,
                top_k as u32,
                rows as u32,
                hidden as u32,
                config.group as u32,
            ],
            vec![
                (tiles.router, 0, 0),
                (tiles.chosen, 1, 0),
                (tiles.wts, 2, 0),
                (tiles.counts, 3, 0),
                (sp, 4, scalar.packed_offset),
                (ss, 5, scalar.scales_offset),
                (sb, 6, scalar.biases_offset),
                (tiles.mixed, 7, 0),
                (tiles.shared_scale, 8, 0),
            ],
            [rows, 1, 1],
            [32, 1, 1],
            false,
        )?;
        moe_sort(builder, &tiles, config, rows, true, 0)?;
    } else {
        builder.emit(
            "shared_logit_rows",
            Some(5),
            &[
                hidden as u32,
                config.group as u32,
                rows as u32,
                hidden as u32,
            ],
            vec![
                (sp, 0, scalar.packed_offset),
                (ss, 1, scalar.scales_offset),
                (sb, 2, scalar.biases_offset),
                (tiles.mixed, 3, 0),
                (tiles.shared_logit, 4, 0),
            ],
            [rows, 1, 1],
            [32, 1, 1],
            false,
        )?;
        builder.emit(
            "router_topk",
            Some(5),
            &[experts as u32, top_k as u32, rows as u32],
            vec![
                (tiles.router, 0, 0),
                (tiles.chosen, 1, 0),
                (tiles.wts, 2, 0),
                (tiles.shared_logit, 3, 0),
                (tiles.shared_scale, 4, 0),
            ],
            [rows, 1, 1],
            [32, 1, 1],
            false,
        )?;
        moe_sort(builder, &tiles, config, rows, false, shared_tiles)?;
    }
    let moe_mid = rows <= MOE_MID_ROWS;
    let moe_fused = rows > MOE_MID_ROWS;
    let gather_tree = std::env::var_os("OXIDE_MOE_GATHER_TREE").is_some() && tiles.tree && rows <= 8;
    let mpp_tree = std::env::var_os("OXIDE_MOE_MPP_TREE").is_some() && tiles.tree && rows <= 8;
    let fused_shared = fuse_shared_tiles
        || (!(mpp_tree || gather_tree || std::env::var_os("OXIDE_MOE_COL_ONLY").is_some())
            && tiles.tree
            && rows <= 8
            && inter == 512
            && hidden == 2048);
    if moe_mid {
        if (rows <= 8 && !tiles.tree) && inter == 512 && hidden == 2048 && !force_half_short {
            moe_gather_float_copy(builder, &tiles, tiles.mixed, hidden, rows, top_k)?;
            moe_slot_sums_f(
                builder,
                &tiles,
                tiles.mixed,
                tiles.moe_x_sums,
                hidden,
                top_k,
                rows,
                false,
            )?;
            moe_q4_gate_up_col_f(
                builder,
                &layer.moe.experts_gate[0],
                &layer.moe.experts_up[0],
                layer.moe.gate_tiled.as_ref(),
                layer.moe.up_tiled.as_ref(),
                &tiles,
                hidden,
                inter,
                rows,
                experts,
            )?;
            moe_slot_sums_f(
                builder,
                &tiles,
                tiles.act_f,
                tiles.act_sums,
                inter,
                top_k,
                rows,
                true,
            )?;
            moe_q4_down_col_f(
                builder,
                &layer.moe.experts_down[0],
                layer.moe.down_tiled.as_ref(),
                &tiles,
                inter,
                hidden,
                rows,
                experts,
            )?;
        } else if gather_tree {
            moe_gather(
                builder,
                &layer.moe.experts_gate[0],
                &tiles,
                tiles.mixed,
                hidden,
                tiles.gate,
                inter,
                false,
                config,
                false,
            )?;
            moe_gather(
                builder,
                &layer.moe.experts_up[0],
                &tiles,
                tiles.mixed,
                hidden,
                tiles.act_f,
                inter,
                false,
                config,
                false,
            )?;
            builder.emit(
                "moe_act_slots",
                Some(6),
                &[rows as u32, top_k as u32, inter as u32],
                vec![
                    (tiles.gate, 0, 0),
                    (tiles.act_f, 1, 0),
                    (tiles.pw, 2, 0),
                    (tiles.act_f, 3, 0),
                    (tiles.slot, 4, 0),
                    (tiles.act_h, 6, 0),
                ],
                [rows, top_k, inter.div_ceil(256)],
                [256, 1, 1],
                false,
            )?;
            moe_gather(
                builder,
                &layer.moe.experts_down[0],
                &tiles,
                tiles.act_f,
                inter,
                tiles.partial,
                hidden,
                true,
                config,
                false,
            )?;
        } else if mpp_tree {
            moe_gather_half_copy(builder, &tiles, tiles.mixed_h, hidden, rows, top_k)?;
            let max_tiles = rows * top_k;
            moe_gather_mpp(
                builder,
                &layer.moe.experts_gate[0],
                &tiles,
                tiles.moe_x_h,
                hidden,
                tiles.gate,
                tiles.gate,
                tiles.gate,
                tiles.pw,
                inter,
                experts,
                0,
                max_tiles,
                false,
            )?;
            moe_gather_mpp(
                builder,
                &layer.moe.experts_up[0],
                &tiles,
                tiles.moe_x_h,
                hidden,
                tiles.gate,
                tiles.act_h,
                tiles.gate,
                tiles.pw,
                inter,
                experts,
                1,
                max_tiles,
                false,
            )?;
            moe_gather_mpp(
                builder,
                &layer.moe.experts_down[0],
                &tiles,
                tiles.act_h,
                inter,
                tiles.partial,
                tiles.act_h,
                tiles.gate,
                tiles.pw,
                hidden,
                experts,
                2,
                max_tiles,
                false,
            )?;
        } else {
            moe_gather_half_copy(builder, &tiles, tiles.mixed_h, hidden, rows, top_k)?;
            let use_tiled_tree = tiles.tree
                && rows <= 8
                && tiles.moe_tiled
                && inter == 512
                && hidden == 2048
                && !(mpp_tree || gather_tree || std::env::var_os("OXIDE_MOE_COL_ONLY").is_some());
            if use_tiled_tree {
                let moe = &layer.moe;
                if std::env::var_os("OXIDE_MOE_TC_TREE").is_some() {
                    moe_q4_gate_up(
                        builder,
                        &moe.experts_gate[0],
                        &moe.experts_up[0],
                        moe.gate_tiled.as_ref(),
                        moe.up_tiled.as_ref(),
                        moe.shared_gate_tiled.as_ref(),
                        moe.shared_up_tiled.as_ref(),
                        &tiles,
                        hidden,
                        inter,
                        rows,
                        experts,
                    )?;
                } else {
                moe_q4_gate_up_mp_tiled_tree(
                    builder,
                    moe.gate_tiled.as_ref().unwrap(),
                    moe.up_tiled.as_ref().unwrap(),
                    moe.shared_gate_tiled.as_ref().unwrap(),
                    moe.shared_up_tiled.as_ref().unwrap(),
                    &tiles,
                    hidden,
                    inter,
                    rows,
                    experts,
                )?;
                }
                moe_q4_down_mp_tiled_tree(
                    builder,
                    moe.down_tiled.as_ref().unwrap(),
                    moe.shared_down_tiled.as_ref().unwrap(),
                    &tiles,
                    inter,
                    hidden,
                    rows,
                    experts,
                )?;
            } else if rows <= 8 && fused_shared {
                moe_q4_gate_up_col_tree(
                    builder,
                    &layer.moe.experts_gate[0],
                    &layer.moe.experts_up[0],
                    &layer.moe.shared_gate,
                    &layer.moe.shared_up,
                    &tiles,
                    hidden,
                    inter,
                    rows,
                    experts,
                )?;
                moe_q4_down_col_tree(
                    builder,
                    &layer.moe.experts_down[0],
                    &layer.moe.shared_down,
                    &tiles,
                    inter,
                    hidden,
                    rows,
                    experts,
                )?;
            } else if rows <= 8 {
                moe_q4_gate_up_col(
                    builder,
                    &layer.moe.experts_gate[0],
                    &layer.moe.experts_up[0],
                    &tiles,
                    hidden,
                    inter,
                    rows,
                    experts,
                )?;
                moe_q4_down(
                    builder,
                    &layer.moe.experts_down[0],
                    None,
                    None,
                    &tiles,
                    inter,
                    hidden,
                    rows,
                    experts,
                )?;
            } else if false && tiles.tree && rows <= 16 {
                moe_q4_chain(
                    builder,
                    &layer.moe.experts_gate[0],
                    &layer.moe.experts_up[0],
                    &layer.moe.experts_down[0],
                    &tiles,
                    hidden,
                    inter,
                    rows,
                    experts,
                )?;
            } else {
                let shared_gate_tiled = if fuse_shared_tiles {
                    layer.moe.shared_gate_tiled.as_ref()
                } else {
                    None
                };
                let shared_up_tiled = if fuse_shared_tiles {
                    layer.moe.shared_up_tiled.as_ref()
                } else {
                    None
                };
                let shared_down_tiled = if fuse_shared_tiles {
                    layer.moe.shared_down_tiled.as_ref()
                } else {
                    None
                };
                moe_q4_gate_up(
                    builder,
                    &layer.moe.experts_gate[0],
                    &layer.moe.experts_up[0],
                    layer.moe.gate_tiled.as_ref(),
                    layer.moe.up_tiled.as_ref(),
                    shared_gate_tiled,
                    shared_up_tiled,
                    &tiles,
                    hidden,
                    inter,
                    rows,
                    experts,
                )?;
                moe_q4_down(
                    builder,
                    &layer.moe.experts_down[0],
                    layer.moe.down_tiled.as_ref(),
                    shared_down_tiled,
                    &tiles,
                    inter,
                    hidden,
                    rows,
                    experts,
                )?;
            }
        }
    } else {
        let max_tiles = rows * top_k / moe_pad(rows) + experts;
        moe_gather_half_copy(builder, &tiles, tiles.mixed_h, hidden, rows, top_k)?;
        moe_gather_mpp(
            builder,
            &layer.moe.experts_gate[0],
            &tiles,
            tiles.moe_x_h,
            hidden,
            tiles.gate,
            tiles.gate,
            tiles.gate,
            tiles.pw,
            inter,
            experts,
            0,
            max_tiles,
            false,
        )?;
        moe_gather_mpp(
            builder,
            &layer.moe.experts_up[0],
            &tiles,
            tiles.moe_x_h,
            hidden,
            tiles.gate,
            tiles.act_h,
            tiles.gate,
            tiles.pw,
            inter,
            experts,
            1,
            max_tiles,
            false,
        )?;
        let half_partial = moe_fused && !tiles.tree;
        moe_gather_mpp(
            builder,
            &layer.moe.experts_down[0],
            &tiles,
            tiles.act_h,
            inter,
            tiles.partial,
            if half_partial {
                tiles.partial
            } else {
                tiles.act_h
            },
            tiles.gate,
            tiles.pw,
            hidden,
            experts,
            2,
            max_tiles,
            half_partial,
        )?;
    }
    let moe = &layer.moe;
    if !fused_shared {
        let moe = &layer.moe;
        if rows <= 16 && (!tiles.tree || rows > 8) {
            prepare_tiled(builder, &tiles, tiles.mixed, 0, hidden, rows, hidden)?;
        }
        if (rows <= 8 || (rows <= 16 && !HALF_SHARED)) && moe.shared_gate.tiled.is_some() {
            gemm_tiled_fused(
                builder,
                &tiles,
                &[
                    (&moe.shared_gate, tiles.shared_gate, inter, 0),
                    (&moe.shared_up, tiles.shared_up, inter, 0),
                ],
                rows,
            )?;
        } else if rows <= 16 {
            gemm(
                builder,
                &tiles,
                &moe.shared_gate,
                tiles.mixed,
                0,
                hidden,
                tiles.shared_gate,
                inter,
                rows,
            )?;
            gemm(
                builder,
                &tiles,
                &moe.shared_up,
                tiles.mixed,
                0,
                hidden,
                tiles.shared_up,
                inter,
                rows,
            )?;
        } else {
            maybe_gemm_half(
                builder,
                &tiles,
                &moe.shared_gate,
                tiles.mixed_h,
                tiles.mixed,
                0,
                hidden,
                tiles.shared_gate,
                inter,
                rows,
                HALF_SHARED,
            )?;
            maybe_gemm_half(
                builder,
                &tiles,
                &moe.shared_up,
                tiles.mixed_h,
                tiles.mixed,
                0,
                hidden,
                tiles.shared_up,
                inter,
                rows,
                HALF_SHARED,
            )?;
        }
        if tiles.tree && rows <= 8 {
            builder.emit(
                "swiglu_prepare",
                Some(4),
                &[rows as u32, inter as u32],
                vec![
                    (tiles.shared_gate, 0, 0),
                    (tiles.shared_up, 1, 0),
                    (tiles.tiled_table, 2, 0),
                    (tiles.tiled_sums, 3, 0),
                ],
                [inter.div_ceil(32), 1, 1],
                [128, 1, 1],
                false,
            )?;
        } else if tiles.tree && rows <= 8 {
            builder.emit(
                "swiglu_prepare_dual",
                Some(4),
                &[rows as u32, inter as u32],
                vec![
                    (tiles.shared_gate, 0, 0),
                    (tiles.shared_up, 1, 0),
                    (tiles.tiled_table, 2, 0),
                    (tiles.tiled_sums, 3, 0),
                ],
                [inter.div_ceil(32), 2, 1],
                [128, 1, 1],
                false,
            )?;
        } else {
            builder.emit(
                "swiglu_rows",
                Some(4),
                &[rows as u32, inter as u32, 0],
                vec![
                    (tiles.shared_gate, 0, 0),
                    (tiles.shared_up, 1, 0),
                    (tiles.shared_gate, 2, 0),
                    (tiles.shared_act, 3, 0),
                ],
                [(rows * inter).div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
            if rows <= 16 {
                prepare_tiled(builder, &tiles, tiles.shared_act, 0, inter, rows, inter)?;
            }
        }
        if rows > 16 || (rows > 8 && HALF_SHARED) {
            if HALF_SHARED {
                cast_half(builder, tiles.shared_act, tiles.shared_act_h, rows * inter)?;
            }
            maybe_gemm_half(
                builder,
                &tiles,
                &moe.shared_down,
                tiles.shared_act_h,
                tiles.shared_act,
                0,
                inter,
                tiles.shared_down,
                hidden,
                rows,
                HALF_SHARED,
            )?;
        } else {
            gemm(
                builder,
                &tiles,
                &moe.shared_down,
                tiles.shared_act,
                0,
                inter,
                tiles.shared_down,
                hidden,
                rows,
            )?;
        }
    }
    let reduce_splits = if rows <= 16 && hidden >= 512 { 2 } else { 1 };
    let half_partial = !tiles.tree
        && (rows > MOE_MID_ROWS
            || (rows > 8 && tiles.moe_tiled && inter == 512 && hidden == 2048));
    builder.emit(
        if half_partial {
            "moe_reduce_half"
        } else {
            "moe_reduce"
        },
        Some(7),
        &[
            rows as u32,
            hidden as u32,
            hc as u32,
            top_k as u32,
            reduce_splits as u32,
        ],
        vec![
            (tiles.partial, 0, 0),
            (tiles.slot, 1, 0),
            (tiles.shared_down, 2, 0),
            (tiles.shared_scale, 3, 0),
            (tiles.inject, 4, 0),
            (tiles.sub, 5, 0),
            (tiles.hidden_buf, 6, 0),
        ],
        [rows * reduce_splits, 1, 1],
        [512, 1, 1],
        false,
    )?;
    Ok(())
}

/// PLE: two batched projections, then the gate and conv walk the rows in order.
fn plan_ple(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::PleWeights,
    state: &LayerBuf,
    tiles: &mut BatchTiles,
    tree: bool,
) -> Result<()> {
    let rows = tiles.rows;
    let wide = tiles.wide;
    let embed = config.ple_embed;
    let norm_key = builder.upload_f32(&weights.norm_key)?;
    let norm_query = builder.upload_f32(&weights.norm_query)?;
    let norm_conv = builder.upload_f32(&weights.norm_conv)?;
    let conv = builder.upload_f32(&weights.conv)?;
    tiles.ple_norm_conv = norm_conv;
    tiles.ple_conv_w = conv;
    if rows > 16 {
        if HALF_PLE {
            cast_half(builder, tiles.emb, tiles.emb_h, rows * embed)?;
        }
        maybe_gemm_half(
            builder,
            tiles,
            &weights.key,
            tiles.emb_h,
            tiles.emb,
            0,
            embed,
            tiles.ple_key,
            wide,
            rows,
            HALF_PLE,
        )?;
        maybe_gemm_half(
            builder,
            tiles,
            &weights.value,
            tiles.emb_h,
            tiles.emb,
            0,
            embed,
            tiles.ple_value,
            embed,
            rows,
            HALF_PLE,
        )?;
    } else {
        prepare_tiled(builder, tiles, tiles.emb, 0, embed, rows, embed)?;
        gemm(
            builder,
            tiles,
            &weights.key,
            tiles.emb,
            0,
            embed,
            tiles.ple_key,
            wide,
            rows,
        )?;
        gemm(
            builder,
            tiles,
            &weights.value,
            tiles.emb,
            0,
            embed,
            tiles.ple_value,
            embed,
            rows,
        )?;
    }
    let state_row = builder.handle(state.ple_state);
    let use_tape = tiles.tree && tiles.tape_ple_gated != 0;
    let gated_buf = if use_tape {
        tiles.tape_ple_gated
    } else {
        tiles.ple_gated
    };
    let rms_buf = if use_tape {
        tiles.tape_ple_rms
    } else {
        tiles.ple_rms
    };
    builder.emit(
        "q4_ple_gate_rows",
        Some(7),
        &[
            config.hidden as u32,
            config.eps.to_bits(),
            config.hc as u32,
            embed as u32,
        ],
        vec![
            (tiles.ple_key, 0, 0),
            (tiles.hidden_buf, 1, 0),
            (norm_key, 2, 0),
            (norm_query, 3, 0),
            (tiles.ple_value, 4, 0),
            (gated_buf, 5, 0),
            (rms_buf, 6, 0),
        ],
        [rows, config.hc, 1],
        [256, 1, 1],
        false,
    )?;
    if tiles.tape_ple_gated != 0 && !tiles.tree {
        capture_f32(
            builder,
            tiles.ple_gated,
            0,
            tiles.tape_ple_gated,
            0,
            rows * wide,
        )?;
        capture_f32(
            builder,
            tiles.ple_rms,
            0,
            tiles.tape_ple_rms,
            0,
            rows * config.hc,
        )?;
    }
    if tree {
        builder.emit(
            "q4_ple_conv_tree_rows",
            Some(8),
            &[
                wide as u32,
                config.hidden as u32,
                4,
                config.ngram_size as u32,
                (3 * config.ngram_size) as u32,
                rows as u32,
            ],
            vec![
                (gated_buf, 0, 0),
                (rms_buf, 1, 0),
                (norm_conv, 2, 0),
                (conv, 3, 0),
                (state_row, 4, 0),
                (tiles.hidden_buf, 5, 0),
                (tiles.tree_anc, 6, 0),
                (tiles.tree_depth, 7, 0),
            ],
            [wide.div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "q4_ple_conv_rows_masked",
            Some(7),
            &[
                wide as u32,
                config.hidden as u32,
                4,
                config.ngram_size as u32,
                (3 * config.ngram_size) as u32,
                rows as u32,
            ],
            vec![
                (tiles.ple_gated, 0, 0),
                (tiles.ple_rms, 1, 0),
                (norm_conv, 2, 0),
                (conv, 3, 0),
                (state_row, 4, 0),
                (tiles.hidden_buf, 5, 0),
                (tiles.count, 6, 0),
            ],
            [wide.div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// GDN layer: four batched projections, the chunk scans, then norm and out projection.
#[allow(clippy::too_many_arguments)]
fn plan_gdn(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    gdn: &crate::qwen4::GdnWeights,
    state: &LayerBuf,
    tiles: &mut BatchTiles,
    layer_index: usize,
    eps: u32,
    scale_q: u32,
    one: u32,
) -> Result<()> {
    let rows = tiles.rows;
    let conv_dim = config.gdn_conv_dim();
    let value_dim = config.gdn_value();
    let value_heads = config.gdn_value_heads;
    let conv = builder.upload_f32(&gdn.conv)?;
    let (a_log, dt_bias) = if tiles.tree {
        (tiles.gdn_a_log[layer_index], tiles.gdn_dt_bias[layer_index])
    } else {
        let a_log = builder.upload_f32(&gdn.a_log)?;
        let dt_bias = builder.upload_f32(&gdn.dt_bias)?;
        tiles.gdn_a_log[layer_index] = a_log;
        tiles.gdn_dt_bias[layer_index] = dt_bias;
        (a_log, dt_bias)
    };
    let a_log_off = tiles.gdn_a_log_off[layer_index];
    let dt_bias_off = tiles.gdn_dt_bias_off[layer_index];
    let norm = builder.upload_f32(&gdn.norm)?;
    tiles.gdn_conv_w[layer_index] = conv;
    if rows <= 16 && (!tiles.tree || rows > 8) {
        prepare_tiled(
            builder,
            tiles,
            tiles.mixed,
            0,
            tiles.hidden,
            rows,
            tiles.hidden,
        )?;
    }
    let use_tape = tiles.tree && tiles.tape_qkv[layer_index] != 0;
    let qkv_buf = if use_tape {
        tiles.tape_qkv[layer_index]
    } else {
        tiles.qkv
    };
    let a_buf = if use_tape {
        tiles.tape_a[layer_index]
    } else {
        tiles.a
    };
    let b_buf = if use_tape {
        tiles.tape_b[layer_index]
    } else {
        tiles.b
    };
    let qkv_off = if use_tape {
        tiles.tape_qkv_off[layer_index]
    } else {
        0
    };
    let a_off = if use_tape {
        tiles.tape_a_off[layer_index]
    } else {
        0
    };
    let b_off = if use_tape {
        tiles.tape_b_off[layer_index]
    } else {
        0
    };
    if (rows <= 8 || (rows <= 16 && !HALF_GDN && !HALF_GDN_AB))
        && gdn.in_qkv.tiled.is_some()
    {
        gemm_tiled_fused(
            builder,
            tiles,
            &[
                (&gdn.in_qkv, qkv_buf, conv_dim, qkv_off),
                (&gdn.in_z, tiles.z, value_dim, 0),
                (&gdn.in_a, a_buf, tiles.ab_ld, a_off),
                (&gdn.in_b, b_buf, tiles.ab_ld, b_off),
            ],
            rows,
        )?;
    } else {
        maybe_gemm_half(
            builder,
            tiles,
            &gdn.in_qkv,
            tiles.mixed_h,
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.qkv,
            conv_dim,
            rows,
            HALF_GDN,
        )?;
        maybe_gemm_half(
            builder,
            tiles,
            &gdn.in_z,
            tiles.mixed_h,
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.z,
            value_dim,
            rows,
            HALF_GDN,
        )?;
        let half_ab = HALF_GDN_AB && rows > SMALL_BATCH && !pref_inputs_fp32();
        gemm_split(
            builder,
            tiles,
            &gdn.in_a,
            gdn.in_a.rows,
            if half_ab { tiles.mixed_h } else { tiles.mixed },
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.a,
            tiles.ab_ld,
            rows,
            tiles.cpad,
            tiles.gemm_partial,
            half_ab,
        )?;
        gemm_split(
            builder,
            tiles,
            &gdn.in_b,
            gdn.in_b.rows,
            if half_ab { tiles.mixed_h } else { tiles.mixed },
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.b,
            tiles.ab_ld,
            rows,
            tiles.cpad,
            tiles.gemm_partial,
            half_ab,
        )?;
    }
    if tiles.tape_qkv[layer_index] != 0 {
        if !tiles.tree || rows > 8 {
            capture_f32(builder, tiles.qkv, 0, qkv_buf, qkv_off, rows * conv_dim)?;
            capture_f32(builder, tiles.a, 0, a_buf, a_off, rows * tiles.ab_ld)?;
            capture_f32(builder, tiles.b, 0, b_buf, b_off, rows * tiles.ab_ld)?;
        }
    }
    let conv_state = builder.handle(state.conv_state);
    let gdn_state = builder.handle(state.gdn_state);
    let conv_state_off = state.conv_state_off;
    let gdn_state_off = state.gdn_state_off;
    let group = (value_heads / config.gdn_key_heads) as u32;
    let scan_chunk = 32usize;
    if tiles.tree {
        builder.emit(
            "q4_gdn_conv_scan_tree",
            Some(8),
            &[
                conv_dim as u32,
                config.gdn_conv as u32,
                (config.gdn_conv - 1) as u32,
                config.gdn_key_dim as u32,
                config.gdn_key_heads as u32,
                value_heads as u32,
                rows as u32,
                scale_q,
                one,
            ],
            vec![
                (qkv_buf, 0, qkv_off),
                (conv, 1, 0),
                (conv_state, 2, conv_state_off),
                (
                    tiles.tape_gdn_conv[layer_index],
                    3,
                    tiles.tape_gdn_conv_off[layer_index],
                ),
                (
                    tiles.tape_gdn_q2[layer_index],
                    4,
                    tiles.tape_gdn_q2_off[layer_index],
                ),
                (
                    tiles.tape_gdn_k2[layer_index],
                    5,
                    tiles.tape_gdn_k2_off[layer_index],
                ),
                (tiles.tree_anc, 6, 0),
                (tiles.tree_depth, 7, 0),
            ],
            [rows * (config.gdn_key_heads * 2 + value_heads), 1, 1],
            [config.gdn_key_dim, 1, 1],
            false,
        )?;
        builder.emit(
            "q4_gdn_transform_tree",
            Some(9),
            &[
                config.gdn_key_heads as u32,
                value_heads as u32,
                config.gdn_key_dim as u32,
                group,
                tiles.ab_ld as u32,
                rows as u32,
            ],
            vec![
                (
                    tiles.tape_gdn_q2[layer_index],
                    0,
                    tiles.tape_gdn_q2_off[layer_index],
                ),
                (
                    tiles.tape_gdn_k2[layer_index],
                    1,
                    tiles.tape_gdn_k2_off[layer_index],
                ),
                (a_buf, 2, a_off),
                (b_buf, 3, b_off),
                (a_log, 4, a_log_off),
                (dt_bias, 5, dt_bias_off),
                (tiles.tree_anc, 6, 0),
                (tiles.gdn_tz, 7, 0),
                (tiles.gdn_tc, 8, 0),
            ],
            [rows * value_heads, 1, 1],
            [32, 1, 1],
            false,
        )?;
        builder.emit(
            "q4_gdn_scan_tree",
            Some(6),
            &[
                config.gdn_key_dim as u32,
                config.gdn_value_dim as u32,
                config.gdn_key_heads as u32,
                value_heads as u32,
                config.gdn_key() as u32,
                rows as u32,
                scan_chunk as u32,
                8u32,
            ],
            vec![
                (tiles.gdn_tz, 0, 0),
                (tiles.gdn_tc, 1, 0),
                (
                    tiles.tape_gdn_conv[layer_index],
                    2,
                    tiles.tape_gdn_conv_off[layer_index],
                ),
                (gdn_state, 3, gdn_state_off),
                (tiles.delta, 4, 0),
                (tiles.tree_anc, 5, 0),
            ],
            [
                value_heads * (config.gdn_value_dim / scan_chunk),
                rows.div_ceil(8),
                1,
            ],
            [scan_chunk * 4, 1, 1],
            false,
        )?;
    } else {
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
                rows as u32,
                scale_q,
                one,
            ],
            vec![
                (tiles.qkv, 0, 0),
                (conv, 1, 0),
                (conv_state, 2, conv_state_off),
                (tiles.conv_out, 3, 0),
                (tiles.q2, 4, 0),
                (tiles.k2, 5, 0),
                (tiles.count, 8, 0),
            ],
            [rows * (config.gdn_key_heads * 2 + value_heads), 1, 1],
            [config.gdn_key_dim, 1, 1],
            false,
        )?;
        builder.emit(
            "q4_gdn_conv_advance",
            Some(2),
            &[conv_dim as u32, (config.gdn_conv - 1) as u32, rows as u32],
            vec![
                (tiles.qkv, 0, 0),
                (conv_state, 1, conv_state_off),
                (tiles.count, 3, 0),
            ],
            [conv_dim, 1, 1],
            [256, 1, 1],
            true,
        )?;
        builder.emit(
            "gdn_prep_rows",
            Some(7),
            &[tiles.ab_ld as u32, value_heads as u32],
            vec![
                (tiles.a, 0, 0),
                (tiles.b, 1, 0),
                (a_log, 2, a_log_off),
                (dt_bias, 3, dt_bias_off),
                (tiles.gdn_decay, 4, 0),
                (tiles.gdn_den, 5, 0),
                (tiles.count, 6, 0),
            ],
            [(tiles.rows * value_heads).div_ceil(256), 1, 1],
            [256, 1, 1],
            false,
        )?;
        builder.emit(
            if std::env::var_os("OXIDE_GDN_OLD").is_some() {
                "q4_gdn_scan_chunk"
            } else {
                "q4_gdn_scan_lane"
            },
            Some(9),
            &[
                config.gdn_key() as u32,
                config.gdn_value_dim as u32,
                group,
                rows as u32,
                conv_dim as u32,
                value_heads as u32,
                tiles.ab_ld as u32,
                scan_chunk as u32,
            ],
            vec![
                (tiles.q2, 0, 0),
                (tiles.k2, 1, 0),
                (tiles.conv_out, 2, 0),
                (tiles.gdn_den, 4, 0),
                (tiles.gdn_decay, 5, 0),
                (gdn_state, 7, gdn_state_off),
                (tiles.delta, 8, 0),
                (tiles.count, 10, 0),
            ],
            [value_heads * (config.gdn_value_dim / scan_chunk), 1, 1],
            [scan_chunk * 4, 1, 1],
            false,
        )?;
    }
    let fused_prepare = tiles.tree
        && rows <= 8
        && config.gdn_value_dim == 128
        && value_dim % 64 == 0
        && gdn.out_proj.tiled.is_some();
    if fused_prepare {
        builder.emit(
            "gated_norm_prepare_rows",
            Some(5),
            &[
                config.gdn_value_dim as u32,
                eps,
                rows as u32,
                value_dim as u32,
                value_heads as u32,
            ],
            vec![
                (tiles.delta, 0, 0),
                (tiles.z, 1, 0),
                (norm, 2, 0),
                (tiles.tiled_table, 3, 0),
                (tiles.tiled_sums, 4, 0),
            ],
            [rows * value_heads, 1, 1],
            [128, 1, 1],
            false,
        )?;
        gemm_tiled_r8(
            builder,
            tiles,
            &gdn.out_proj,
            tiles.gated,
            tiles.sub,
            tiles.hidden,
            rows,
        )?;
        return Ok(());
    }
    builder.emit(
        "gated_norm_rows",
        Some(7),
        &[config.gdn_value_dim as u32, eps],
        vec![
            (tiles.delta, 0, 0),
            (tiles.z, 1, 0),
            (norm, 2, 0),
            (tiles.gated, 3, 0),
            (tiles.gated_h, 4, 0),
        ],
        [rows * value_heads, 1, 1],
        [config.gdn_value_dim, 1, 1],
        false,
    )?;
    if rows > 16 {
        maybe_gemm_half(
            builder,
            tiles,
            &gdn.out_proj,
            tiles.gated_h,
            tiles.gated,
            0,
            value_dim,
            tiles.sub,
            tiles.hidden,
            rows,
            HALF_GDN_OUT,
        )?;
    } else {
        prepare_tiled(builder, tiles, tiles.gated, 0, value_dim, rows, value_dim)?;
        gemm(
            builder,
            tiles,
            &gdn.out_proj,
            tiles.gated,
            0,
            value_dim,
            tiles.sub,
            tiles.hidden,
            rows,
        )?;
    }
    Ok(())
}

/// Emits prefill flash attention, splitting history when the row/head grid is small.
#[allow(clippy::too_many_arguments)]
fn emit_flash_rows(
    builder: &mut Builder<'_>,
    tiles: &BatchTiles,
    config: &Qwen4Config,
    keys: usize,
    values: usize,
    head_dim: usize,
    kv_dim: usize,
    rows: usize,
    lengths_offset: usize,
) -> Result<()> {
    let q_width = config.heads * head_dim;
    let full = q_width * 2;
    let grid = rows.div_ceil(32) * config.heads;
    // Split history when the row/head grid would leave the GPU underfilled.
    let splits = if grid < 160 {
        (160usize.div_ceil(grid.max(1)))
            .next_power_of_two()
            .clamp(2, 8)
    } else {
        1
    };
    let stats_offset = splits * rows * q_width * 4;
    let params = [
        head_dim as u32,
        config.heads as u32,
        config.kv_heads as u32,
        kv_dim as u32,
        q_width as u32,
        q_width as u32,
        full as u32,
        rows as u32,
        splits as u32,
    ];
    builder.emit(
        "q4_attn_flash_rows",
        Some(5),
        &params,
        vec![
            (tiles.qn, 0, 0),
            (tiles.q, 1, 0),
            (keys, 2, 0),
            (values, 3, 0),
            (tiles.merged, 4, 0),
            (tiles.lengths, 6, lengths_offset),
            (tiles.partial, 7, 0),
            (tiles.partial, 8, stats_offset),
        ],
        [rows.div_ceil(32), config.heads, splits],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(16896);
    if splits > 1 {
        builder.emit(
            "q4_attn_flash_merge_rows",
            Some(4),
            &params,
            vec![
                (tiles.partial, 0, 0),
                (tiles.partial, 1, stats_offset),
                (tiles.q, 2, 0),
                (tiles.merged, 3, 0),
            ],
            [rows, config.heads, 1],
            [256, 1, 1],
            false,
        )?;
    }
    Ok(())
}

/// Attention layer: batched q/k/v/o, per-row rope and softmax over the cache.
fn plan_attn(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    attn: &crate::qwen4::AttnWeights,
    state: &LayerBuf,
    tiles: &mut BatchTiles,
    layer_index: usize,
    theta: u32,
    dense_qsa: bool,
    tree: bool,
    prune_tail: bool,
    qsa_tree_chunks: usize,
) -> Result<()> {
    let rows = tiles.rows;
    let head_dim = config.head_dim;
    let kv_dim = config.kv_heads * head_dim;
    let q_width = config.heads * head_dim;
    let full = q_width * 2;
    let side_lora = attn
        .lora
        .as_ref()
        .is_some_and(|lora| !lora.prefill_merged || rows <= SMALL_BATCH);
    let q_norm = builder.upload_f32(&attn.q_norm)?;
    let k_norm = builder.upload_f32(&attn.k_norm)?;
    if rows <= 16 && (!tree || rows > 8) {
        prepare_tiled(
            builder,
            tiles,
            tiles.mixed,
            0,
            tiles.hidden,
            rows,
            tiles.hidden,
        )?;
    }
    if (rows <= 8 || (rows <= 16 && !HALF_ATTN && !prune_tail)) && attn.q.tiled.is_some() {
        gemm_tiled_fused(
            builder,
            tiles,
            &[
                (&attn.q, tiles.q, full, 0),
                (&attn.k, tiles.k, kv_dim, 0),
                (&attn.v, tiles.v, kv_dim, 0),
            ],
            rows,
        )?;
    } else {
        maybe_gemm_half(
            builder,
            tiles,
            &attn.q,
            tiles.mixed_h,
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.q,
            full,
            rows,
            HALF_ATTN,
        )?;
        maybe_gemm_half(
            builder,
            tiles,
            &attn.k,
            tiles.mixed_h,
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.k,
            kv_dim,
            rows,
            HALF_ATTN,
        )?;
        maybe_gemm_half(
            builder,
            tiles,
            &attn.v,
            tiles.mixed_h,
            tiles.mixed,
            0,
            tiles.hidden,
            tiles.v,
            kv_dim,
            rows,
            HALF_ATTN,
        )?;
    }
    if side_lora {
        if let Some(lora) = &attn.lora {
            emit_lora_qkv(
                builder,
                lora,
                tiles.mixed,
                tiles.hidden,
                rows,
                tiles.q,
                tiles.k,
                tiles.v,
                full,
                kv_dim,
                tiles.lora_t,
            )?;
        }
    }
    // The pruned query norm reads row zero, so move the live tail there first.
    if prune_tail {
        capture_last_row(builder, tiles, tiles.q, tiles.q, full, full)?;
    }
    let keys = builder.handle(state.keys);
    let values = builder.handle(state.values);
    // One threadgroup per row and head, so the whole chunk is two dispatches.
    if tree {
        builder.emit(
            "q4_attn_qkv_tree_rows",
            Some(8),
            &[
                head_dim as u32,
                config.rotary_dim() as u32,
                theta,
                kv_dim as u32,
                config.heads as u32,
                full as u32,
            ],
            vec![
                (tiles.q, 0, 0),
                (q_norm, 1, 0),
                (tiles.qn, 2, 0),
                (tiles.k, 3, 0),
                (tiles.v, 4, 0),
                (k_norm, 5, 0),
                (keys, 6, 0),
                (values, 7, 0),
                (tiles.positions, 9, 0),
                (tiles.row_slots, 10, 0),
            ],
            [rows, config.heads + config.kv_heads, 1],
            [256, 1, 1],
            false,
        )?;
    } else {
        builder.emit(
            "q4_attn_qkv_rows",
            Some(8),
            &[
                head_dim as u32,
                config.rotary_dim() as u32,
                theta,
                kv_dim as u32,
                config.heads as u32,
                full as u32,
                u32::from(prune_tail),
                (rows - 1) as u32,
            ],
            vec![
                (tiles.q, 0, 0),
                (q_norm, 1, 0),
                (tiles.qn, 2, 0),
                (tiles.k, 3, 0),
                (tiles.v, 4, 0),
                (k_norm, 5, 0),
                (keys, 6, 0),
                (values, 7, 0),
                (tiles.positions, 9, 0),
                (tiles.count, 10, 0),
            ],
            [
                rows,
                if prune_tail {
                    config.kv_heads + 1
                } else {
                    config.heads + config.kv_heads
                },
                1,
            ],
            [256, 1, 1],
            false,
        )?;
    }
    // QSA selects 512 four-token blocks per row and attends only those plus the tail.
    if let Some(indexer) = &attn.indexer {
        if tree {
            plan_attn_tree_indexer(
                builder,
                config,
                attn,
                indexer,
                state,
                tiles,
                layer_index,
                theta,
                qsa_tree_chunks,
            )?;
            return Ok(());
        }
        // Every complete block fits the budget on short prompts, so plain causal
        // attention matches dense selection while keys still pool for later tokens.
        if dense_qsa
            && rows / config.qsa_ratio <= config.qsa_top_blocks()
            && head_dim == 256
            && config.has_qsa()
        {
            let dim = config.qsa_head_dim;
            let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
            let k_offset = config.qsa_heads * dim;
            let pairs = config.rotary_dim() / 2;
            let eps = config.eps.to_bits();
            let k_norm = builder.upload_f32(&indexer.k_norm)?;
            tiles.qsa_k_norm[layer_index] = k_norm;
            maybe_gemm_half(
                builder,
                tiles,
                &indexer.index_qk,
                tiles.mixed_h,
                tiles.mixed,
                0,
                tiles.hidden,
                tiles.idx_qk,
                idx_width,
                rows,
                HALF_ATTN,
            )?;
            if tiles.tape_idx_qk[layer_index] != 0 {
                capture_f32(
                    builder,
                    tiles.idx_qk,
                    0,
                    tiles.tape_idx_qk[layer_index],
                    0,
                    rows * idx_width,
                )?;
            }
            builder.emit(
                "qsa_pool_keys_masked",
                Some(3),
                &[
                    rows as u32,
                    idx_width as u32,
                    k_offset as u32,
                    dim as u32,
                    config.qsa_ratio as u32,
                    pairs as u32,
                    theta,
                    eps,
                ],
                vec![
                    (tiles.idx_qk, 0, 0),
                    (k_norm, 1, 0),
                    (state.qsa_keys, 2, 0),
                    (tiles.positions, 4, 0),
                    (state.qsa_open, 5, 0),
                    (tiles.count, 6, 0),
                ],
                [rows.div_ceil(config.qsa_ratio) + 1, 1, 1],
                [dim, 1, 1],
                false,
            )?;
            let flash_rows = if prune_tail { 1 } else { rows };
            emit_flash_rows(
                builder,
                tiles,
                config,
                keys,
                values,
                head_dim,
                kv_dim,
                flash_rows,
                if prune_tail { (rows - 1) * 4 } else { 0 },
            )?;
            // The last row alone runs the head projection, matching single-token decode.
            if prune_tail {
                attn_out_gemm(builder, tiles, attn, 1, q_width, tiles.hidden)?;
            } else {
                attn_out_gemm(builder, tiles, attn, rows, q_width, tiles.hidden)?;
            }
            return Ok(());
        }
        // Every chunk size takes the sparse path, so a replayed row sees the same
        // selection as a verified one.
        if QSA_PREFILL_ENABLED && rows >= 1 && head_dim == 256 && config.has_qsa() {
            let dim = config.qsa_head_dim;
            let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
            let k_offset = config.qsa_heads * dim;
            let pairs = config.rotary_dim() / 2;
            let eps = config.eps.to_bits();
            let blocks = tiles.idx_words * 32;
            let top = config.qsa_top_blocks() as u32;
            let q_norm = builder.upload_f32(&indexer.q_norm)?;
            let k_norm = builder.upload_f32(&indexer.k_norm)?;
            tiles.qsa_k_norm[layer_index] = k_norm;
            // Every complete block fits the budget on short prompts, so plain causal
            // attention gives the same result without scoring or selecting blocks.
            let short = blocks <= top as usize;
            // One projection feeds both the query heads and the pooled block keys.
            maybe_gemm_half(
                builder,
                tiles,
                &indexer.index_qk,
                tiles.mixed_h,
                tiles.mixed,
                0,
                tiles.hidden,
                tiles.idx_qk,
                idx_width,
                rows,
                HALF_ATTN,
            )?;
            if tiles.tape_idx_qk[layer_index] != 0 {
                capture_f32(
                    builder,
                    tiles.idx_qk,
                    0,
                    tiles.tape_idx_qk[layer_index],
                    0,
                    rows * idx_width,
                )?;
            }
            if !short {
                builder.emit(
                    "qsa_prepare_queries",
                    Some(3),
                    &[
                        rows as u32,
                        config.qsa_heads as u32,
                        dim as u32,
                        idx_width as u32,
                        pairs as u32,
                        theta,
                        eps,
                    ],
                    vec![
                        (tiles.idx_qk, 0, 0),
                        (q_norm, 1, 0),
                        (tiles.idx_q, 2, 0),
                        (tiles.positions, 4, 0),
                    ],
                    [rows, 1, 1],
                    [config.qsa_heads * dim, 1, 1],
                    false,
                )?;
            }
            builder.emit(
                "qsa_pool_keys_masked",
                Some(3),
                &[
                    rows as u32,
                    idx_width as u32,
                    k_offset as u32,
                    dim as u32,
                    config.qsa_ratio as u32,
                    pairs as u32,
                    theta,
                    eps,
                ],
                vec![
                    (tiles.idx_qk, 0, 0),
                    (k_norm, 1, 0),
                    (state.qsa_keys, 2, 0),
                    (tiles.positions, 4, 0),
                    (state.qsa_open, 5, 0),
                    (tiles.count, 6, 0),
                ],
                [rows.div_ceil(config.qsa_ratio) + 1, 1, 1],
                [dim, 1, 1],
                false,
            )?;
            if short {
                emit_flash_rows(
                    builder, tiles, config, keys, values, head_dim, kv_dim, rows, 0,
                )?;
                attn_out_gemm(builder, tiles, attn, rows, q_width, tiles.hidden)?;
                return Ok(());
            }
            // Mark the plan and clear the guard in the same command buffer.
            let run = builder.param(&[0x51A7Eu32])?;
            builder.emit(
                "mark_u32",
                None,
                &[],
                vec![(tiles.idx_run, 0, 0), (0, 1, run)],
                [1, 1, 1],
                [32, 1, 1],
                false,
            )?;
            let guard_words = builder.param(&[(tiles.cpad * 4) as u32])?;
            builder.emit(
                "zero_u32",
                None,
                &[],
                vec![(tiles.idx_guard, 0, 0), (0, 1, guard_words)],
                [(tiles.cpad * 4).div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
            // Score and select in 128-row batches so the score scratch stays small.
            let batch_cap = 128usize;
            let sparse_large = !QSA_GATHER_AUDIT && rows > QSA_GATHER_ROWS;
            let mut at = 0usize;
            while at < rows {
                let batch = (rows - at).min(batch_cap);
                builder.emit(
                    "qsa_score_rows",
                    Some(3),
                    &[
                        at as u32,
                        rows as u32,
                        blocks as u32,
                        batch as u32,
                        config.qsa_heads as u32,
                        dim as u32,
                        config.qsa_ratio as u32,
                    ],
                    vec![
                        (tiles.idx_q, 0, 0),
                        (state.qsa_keys, 1, 0),
                        (tiles.idx_scores, 2, 0),
                        (tiles.lengths, 4, 0),
                    ],
                    [blocks.div_ceil(64), batch.div_ceil(32), 1],
                    [128, 1, 1],
                    false,
                )?;
                builder.tgmem(16384);
                builder.emit(
                    "qsa_select_rows",
                    Some(3),
                    &[
                        batch as u32,
                        blocks as u32,
                        top,
                        tiles.idx_words as u32,
                        config.qsa_ratio as u32,
                        at as u32,
                    ],
                    vec![
                        (tiles.idx_scores, 0, 0),
                        (tiles.lengths, 1, 0),
                        (
                            tiles.idx_bitmap,
                            2,
                            if sparse_large {
                                at * tiles.idx_words * 4
                            } else {
                                0
                            },
                        ),
                    ],
                    [batch, 1, 1],
                    [256, 1, 1],
                    false,
                )?;
                builder.tgmem(1024);
                if sparse_large {
                    at += batch;
                    continue;
                }
                // Small chunks pay the union tile's padding and union; wide ones want its tensor cores.
                if QSA_GATHER_AUDIT {
                    {
                        let groups = batch.div_ceil(16);
                        builder.emit(
                            "qsa_group_masks",
                            Some(2),
                            &[
                                groups as u32,
                                batch as u32,
                                tiles.idx_words as u32,
                                batch as u32,
                                16,
                                at as u32,
                            ],
                            vec![
                                (tiles.idx_bitmap, 0, 0),
                                (tiles.idx_group, 1, 0),
                                (tiles.lengths, 3, 0),
                            ],
                            [groups, 1, 1],
                            [256, 1, 1],
                            false,
                        )?;
                        builder.emit(
                            "qsa_attn_sparse16_rows",
                            Some(5),
                            &[
                                head_dim as u32,
                                config.heads as u32,
                                config.kv_heads as u32,
                                kv_dim as u32,
                                q_width as u32,
                                q_width as u32,
                                full as u32,
                                rows as u32,
                                config.qsa_ratio as u32,
                                tiles.idx_words as u32,
                                at as u32,
                                0,
                            ],
                            vec![
                                (tiles.qn, 0, 0),
                                (tiles.q, 1, 0),
                                (keys, 2, 0),
                                (values, 3, 0),
                                (tiles.delta, 4, 0),
                                (tiles.lengths, 6, 0),
                                (tiles.idx_bitmap, 7, 0),
                                (tiles.idx_group, 8, 0),
                            ],
                            [batch.div_ceil(16), config.heads, 1],
                            [64, 1, 1],
                            false,
                        )?;
                        builder.tgmem(8448);
                    }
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
                            rows as u32,
                            config.qsa_ratio as u32,
                            tiles.idx_words as u32,
                            at as u32,
                        ],
                        vec![
                            (tiles.qn, 0, 0),
                            (keys, 1, 0),
                            (values, 2, 0),
                            (tiles.lengths, 3, 0),
                            (tiles.idx_bitmap, 4, 0),
                            (tiles.q, 5, 0),
                            (tiles.merged, 6, 0),
                        ],
                        [batch, config.heads, 1],
                        [256, 1, 1],
                        false,
                    )?;
                    builder.tgmem(8256);
                } else if rows <= 16 && head_dim == 256 && config.heads == config.kv_heads * 8 {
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
                            batch as u32,
                            config.qsa_ratio as u32,
                            tiles.idx_words as u32,
                            at as u32,
                            32,
                        ],
                        vec![
                            (tiles.qn, 0, 0),
                            (keys, 1, 0),
                            (values, 2, 0),
                            (tiles.lengths, 3, 0),
                            (tiles.idx_bitmap, 4, 0),
                            (tiles.partial, 5, 0),
                            (tiles.gate, 6, 0),
                        ],
                        [32, config.kv_heads, batch],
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
                            batch as u32,
                            32,
                            config.qsa_ratio as u32,
                            tiles.idx_words as u32,
                            at as u32,
                        ],
                        vec![
                            (tiles.q, 0, 0),
                            (tiles.partial, 1, 0),
                            (tiles.gate, 2, 0),
                            (tiles.merged, 3, 0),
                        ],
                        [batch, config.heads, 1],
                        [256, 1, 1],
                        false,
                    )?;
                } else if rows <= QSA_GATHER_ROWS {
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
                            rows as u32,
                            config.qsa_ratio as u32,
                            tiles.idx_words as u32,
                            at as u32,
                        ],
                        vec![
                            (tiles.qn, 0, 0),
                            (keys, 1, 0),
                            (values, 2, 0),
                            (tiles.lengths, 3, 0),
                            (tiles.idx_bitmap, 4, 0),
                            (tiles.q, 5, 0),
                            (tiles.merged, 6, 0),
                        ],
                        [batch, config.heads, 1],
                        [256, 1, 1],
                        false,
                    )?;
                    builder.tgmem(8256);
                } else {
                    let groups = batch.div_ceil(32);
                    builder.emit(
                        "qsa_group_masks",
                        Some(2),
                        &[
                            groups as u32,
                            batch as u32,
                            tiles.idx_words as u32,
                            batch as u32,
                            32,
                            at as u32,
                        ],
                        vec![
                            (tiles.idx_bitmap, 0, 0),
                            (tiles.idx_group, 1, 0),
                            (tiles.lengths, 3, 0),
                        ],
                        [groups, 1, 1],
                        [256, 1, 1],
                        false,
                    )?;
                    builder.emit(
                        "qsa_attn_sparse_rows",
                        Some(5),
                        &[
                            head_dim as u32,
                            config.heads as u32,
                            config.kv_heads as u32,
                            kv_dim as u32,
                            q_width as u32,
                            q_width as u32,
                            full as u32,
                            rows as u32,
                            config.qsa_ratio as u32,
                            tiles.idx_words as u32,
                            at as u32,
                            0,
                        ],
                        vec![
                            (tiles.qn, 0, 0),
                            (tiles.q, 1, 0),
                            (keys, 2, 0),
                            (values, 3, 0),
                            (tiles.merged, 4, 0),
                            (tiles.lengths, 6, 0),
                            (tiles.idx_bitmap, 7, 0),
                            (tiles.idx_group, 8, 0),
                        ],
                        [groups, config.heads, 1],
                        [128, 1, 1],
                        false,
                    )?;
                    builder.tgmem(16896);
                }
                at += batch;
            }
            if sparse_large {
                let groups = rows.div_ceil(32);
                builder.emit(
                    "qsa_group_masks",
                    Some(2),
                    &[
                        groups as u32,
                        rows as u32,
                        tiles.idx_words as u32,
                        rows as u32,
                        32,
                        0,
                    ],
                    vec![
                        (tiles.idx_bitmap, 0, 0),
                        (tiles.idx_group, 1, 0),
                        (tiles.lengths, 3, 0),
                    ],
                    [groups, 1, 1],
                    [256, 1, 1],
                    false,
                )?;
                builder.emit(
                    "qsa_attn_sparse_rows",
                    Some(5),
                    &[
                        head_dim as u32,
                        config.heads as u32,
                        config.kv_heads as u32,
                        kv_dim as u32,
                        q_width as u32,
                        q_width as u32,
                        full as u32,
                        rows as u32,
                        config.qsa_ratio as u32,
                        tiles.idx_words as u32,
                        0,
                        0,
                    ],
                    vec![
                        (tiles.qn, 0, 0),
                        (tiles.q, 1, 0),
                        (keys, 2, 0),
                        (values, 3, 0),
                        (tiles.merged, 4, 0),
                        (tiles.lengths, 6, 0),
                        (tiles.idx_bitmap, 7, 0),
                        (tiles.idx_group, 8, 0),
                    ],
                    [groups, config.heads, 1],
                    [128, 1, 1],
                    false,
                )?;
                builder.tgmem(16896);
            }
            attn_out_gemm(builder, tiles, attn, rows, q_width, tiles.hidden)?;
            return Ok(());
        }
    }
    // A verify block of 16+ rows also shares one key read across the tile.
    if rows >= 8 && head_dim == 256 {
        emit_flash_rows(
            builder, tiles, config, keys, values, head_dim, kv_dim, rows, 0,
        )?;
    } else {
        builder.emit(
            "q4_attn_decode_rows",
            Some(5),
            &[
                head_dim as u32,
                config.heads as u32,
                config.kv_heads as u32,
                kv_dim as u32,
                q_width as u32,
                q_width as u32,
                full as u32,
                rows as u32,
            ],
            vec![
                (tiles.qn, 0, 0),
                (tiles.q, 1, 0),
                (keys, 2, 0),
                (values, 3, 0),
                (tiles.merged, 4, 0),
                (tiles.lengths, 6, 0),
            ],
            [rows.div_ceil(8), config.heads, 1],
            [256, 1, 1],
            false,
        )?;
    }
    attn_out_gemm(builder, tiles, attn, rows, q_width, tiles.hidden)?;
    Ok(())
}

/// Tree verify attention: sparse QSA selection and masked gather attention.
#[allow(clippy::too_many_arguments)]
fn plan_attn_tree_indexer(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    attn: &crate::qwen4::AttnWeights,
    indexer: &crate::qwen4::IndexerWeights,
    state: &LayerBuf,
    tiles: &mut BatchTiles,
    layer_index: usize,
    theta: u32,
    tree_chunks: usize,
) -> Result<()> {
    let rows = tiles.rows;
    let head_dim = config.head_dim;
    let kv_dim = config.kv_heads * head_dim;
    let q_width = config.heads * head_dim;
    let full = q_width * 2;
    let dim = config.qsa_head_dim;
    let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
    let k_offset = config.qsa_heads * dim;
    let pairs = config.rotary_dim() / 2;
    let eps = config.eps.to_bits();
    let q_norm = builder.upload_f32(&indexer.q_norm)?;
    let k_norm = builder.upload_f32(&indexer.k_norm)?;
    tiles.qsa_k_norm[layer_index] = k_norm;
    let keys = builder.handle(state.keys);
    let values = builder.handle(state.values);
    let idx_qk = if tiles.tape_idx_qk[layer_index] != 0 {
        tiles.tape_idx_qk[layer_index]
    } else {
        tiles.idx_qk
    };
    gemm(
        builder,
        tiles,
        &indexer.index_qk,
        tiles.mixed,
        0,
        tiles.hidden,
        idx_qk,
        idx_width,
        rows,
    )?;
    builder.emit(
        "qsa_prepare_queries",
        Some(3),
        &[
            rows as u32,
            config.qsa_heads as u32,
            dim as u32,
            idx_width as u32,
            pairs as u32,
            theta,
            eps,
        ],
        vec![
            (idx_qk, 0, 0),
            (q_norm, 1, 0),
            (tiles.idx_q, 2, 0),
            (tiles.positions, 4, 0),
        ],
        [rows, 1, 1],
        [config.qsa_heads * dim, 1, 1],
        false,
    )?;
    builder.emit(
        "qsa_pool_tree",
        Some(7),
        &[
            rows as u32,
            idx_width as u32,
            k_offset as u32,
            dim as u32,
            config.qsa_ratio as u32,
            pairs as u32,
            theta,
            eps,
        ],
        vec![
            (idx_qk, 0, 0),
            (k_norm, 1, 0),
            (state.qsa_open, 2, 0),
            (tiles.tape_tree_bkey[layer_index], 3, 0),
            (tiles.tree_anc, 4, 0),
            (tiles.tree_depth, 5, 0),
            (tiles.positions, 6, 0),
        ],
        [rows, 1, 1],
        [dim, 1, 1],
        false,
    )?;
    let blocks = tiles.idx_words * 32;
    builder.emit(
        "qsa_score_tree_hist",
        Some(4),
        &[
            rows as u32,
            blocks as u32,
            config.qsa_heads as u32,
            dim as u32,
            config.qsa_ratio as u32,
            config.qsa_top_blocks() as u32,
        ],
        vec![
            (tiles.idx_q, 0, 0),
            (state.qsa_keys, 1, 0),
            (tiles.idx_scores, 2, 0),
            (tiles.positions, 3, 0),
        ],
        [blocks.div_ceil(64), 1, 1],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(16384);
    builder.emit(
        "qsa_score_tree_own",
        Some(6),
        &[
            rows as u32,
            blocks as u32,
            config.qsa_heads as u32,
            dim as u32,
            config.qsa_ratio as u32,
            config.qsa_top_blocks() as u32,
        ],
        vec![
            (tiles.idx_q, 0, 0),
            (tiles.tape_tree_bkey[layer_index], 1, 0),
            (tiles.tree_anc, 2, 0),
            (tiles.tree_depth, 3, 0),
            (tiles.positions, 4, 0),
            (tiles.idx_scores, 5, 0),
        ],
        [rows, 1, 1],
        [32, 1, 1],
        false,
    )?;
    builder.emit(
        "qsa_select_rows",
        Some(3),
        &[
            rows as u32,
            blocks as u32,
            config.qsa_top_blocks() as u32,
            tiles.idx_words as u32,
            config.qsa_ratio as u32,
            0,
        ],
        vec![
            (tiles.idx_scores, 0, 0),
            (tiles.lengths, 1, 0),
            (tiles.idx_bitmap, 2, 0),
        ],
        [rows, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "qsa_tree_remap_compact",
        Some(7),
        &[rows as u32, tiles.idx_words as u32, config.qsa_ratio as u32],
        vec![
            (tiles.idx_bitmap, 0, 0),
            (tiles.tree_attended, 1, 0),
            (tiles.tree_anc, 2, 0),
            (tiles.tree_depth, 3, 0),
            (tiles.positions, 4, 0),
            (tiles.idx_blocks, 5, 0),
            (tiles.idx_row_counts, 6, 0),
        ],
        [rows, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "qsa_attn_gather_split_tree",
        Some(10),
        &[
            head_dim as u32,
            config.heads as u32,
            config.kv_heads as u32,
            kv_dim as u32,
            q_width as u32,
            full as u32,
            rows as u32,
            config.qsa_ratio as u32,
            tiles.idx_words as u32,
            0u32,
            tree_chunks as u32,
        ],
        vec![
            (tiles.qn, 0, 0),
            (keys, 1, 0),
            (values, 2, 0),
            (tiles.idx_blocks, 3, 0),
            (tiles.idx_row_counts, 4, 0),
            (tiles.partial, 5, 0),
            (tiles.gate, 6, 0),
            (tiles.tree_anc, 7, 0),
            (tiles.tree_attended, 8, 0),
            (tiles.positions, 9, 0),
        ],
        [tree_chunks, config.kv_heads, rows],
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
            rows as u32,
            tree_chunks as u32,
            config.qsa_ratio as u32,
            tiles.idx_words as u32,
            0u32,
        ],
        vec![
            (tiles.q, 0, 0),
            (tiles.partial, 1, 0),
            (tiles.gate, 2, 0),
            (tiles.merged, 3, 0),
        ],
        [rows, config.heads, 1],
        [256, 1, 1],
        false,
    )?;
    attn_out_gemm(builder, tiles, attn, rows, q_width, tiles.hidden)?;
    Ok(())
}

/// Emits the state-only commit steps for a kept verify prefix of `kept` rows.
pub(super) fn plan_commit(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &Qwen4Weights,
    layers: &[LayerBuf],
    tiles: &BatchTiles,
    kept: usize,
) -> Result<()> {
    let rows_k = kept as u32;
    let conv_dim = config.gdn_conv_dim();
    let value_heads = config.gdn_value_heads;
    let scale_q = (1.0f32 / (config.gdn_key_dim as f32).sqrt()).to_bits();
    let one = 1.0f32.to_bits();
    let theta = (config.rope_theta as f32).to_bits();
    let eps = config.eps.to_bits();
    let dim = config.qsa_head_dim;
    let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
    let k_offset = config.qsa_heads * dim;
    let pairs = config.rotary_dim() / 2;
    for (index, layer) in weights.layers.iter().enumerate() {
        let state = &layers[index];
        if layer.gdn.is_some() {
            let conv_state = builder.handle(state.conv_state);
            let gdn_state = builder.handle(state.gdn_state);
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
                    rows_k,
                    scale_q,
                    one,
                ],
                vec![
                    (tiles.tape_qkv[index], 0, tiles.tape_qkv_off[index]),
                    (tiles.gdn_conv_w[index], 1, 0),
                    (conv_state, 2, state.conv_state_off),
                    (tiles.conv_out, 3, 0),
                    (tiles.q2, 4, 0),
                    (tiles.k2, 5, 0),
                    (tiles.count, 8, 0),
                ],
                [tiles.rows * (config.gdn_key_heads * 2 + value_heads), 1, 1],
                [config.gdn_key_dim, 1, 1],
                false,
            )?;
            builder.emit(
                "q4_gdn_conv_advance",
                Some(2),
                &[conv_dim as u32, (config.gdn_conv - 1) as u32, rows_k],
                vec![
                    (tiles.tape_qkv[index], 0, tiles.tape_qkv_off[index]),
                    (conv_state, 1, state.conv_state_off),
                    (tiles.count, 3, 0),
                ],
                [conv_dim, 1, 1],
                [256, 1, 1],
                true,
            )?;
            let group = (value_heads / config.gdn_key_heads) as u32;
            let scan_chunk = 32usize;
            builder.emit(
                "gdn_prep_rows",
                Some(7),
                &[tiles.ab_ld as u32, value_heads as u32],
                vec![
                    (tiles.tape_a[index], 0, tiles.tape_a_off[index]),
                    (tiles.tape_b[index], 1, tiles.tape_b_off[index]),
                    (tiles.gdn_a_log[index], 2, tiles.gdn_a_log_off[index]),
                    (tiles.gdn_dt_bias[index], 3, tiles.gdn_dt_bias_off[index]),
                    (tiles.gdn_decay, 4, 0),
                    (tiles.gdn_den, 5, 0),
                    (tiles.count, 6, 0),
                ],
                [(tiles.rows * value_heads).div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
            builder.emit(
                "q4_gdn_scan_chunk",
                Some(9),
                &[
                    config.gdn_key() as u32,
                    config.gdn_value_dim as u32,
                    group,
                    rows_k,
                    conv_dim as u32,
                    value_heads as u32,
                    tiles.ab_ld as u32,
                    scan_chunk as u32,
                ],
                vec![
                    (tiles.q2, 0, 0),
                    (tiles.k2, 1, 0),
                    (tiles.conv_out, 2, 0),
                    (tiles.gdn_den, 4, 0),
                    (tiles.gdn_decay, 5, 0),
                    (gdn_state, 7, state.gdn_state_off),
                    (tiles.delta, 8, 0),
                    (tiles.count, 10, 0),
                ],
                [value_heads * (config.gdn_value_dim / scan_chunk), 1, 1],
                [scan_chunk * 4, 1, 1],
                false,
            )?;
        }
        if layer.attn.is_some() && config.has_qsa() {
            let qsa_keys = builder.handle(state.qsa_keys);
            let qsa_open = builder.handle(state.qsa_open);
            builder.emit(
                "qsa_pool_keys",
                Some(3),
                &[
                    rows_k,
                    idx_width as u32,
                    k_offset as u32,
                    dim as u32,
                    config.qsa_ratio as u32,
                    pairs as u32,
                    theta,
                    eps,
                ],
                vec![
                    (tiles.tape_idx_qk[index], 0, 0),
                    (tiles.qsa_k_norm[index], 1, 0),
                    (qsa_keys, 2, 0),
                    (tiles.positions, 4, 0),
                    (qsa_open, 5, 0),
                ],
                [kept.div_ceil(config.qsa_ratio) + 1, 1, 1],
                [dim, 1, 1],
                false,
            )?;
        }
        if layer.ple.is_some() {
            let ple_state = builder.handle(state.ple_state);
            builder.emit(
                "q4_ple_conv_rows",
                Some(7),
                &[
                    tiles.wide as u32,
                    config.hidden as u32,
                    4,
                    config.ngram_size as u32,
                    (3 * config.ngram_size) as u32,
                    rows_k,
                ],
                vec![
                    (tiles.tape_ple_gated, 0, 0),
                    (tiles.tape_ple_rms, 1, 0),
                    (tiles.ple_norm_conv, 2, 0),
                    (tiles.ple_conv_w, 3, 0),
                    (ple_state, 4, 0),
                    (tiles.hidden_buf, 5, 0),
                ],
                [tiles.wide.div_ceil(256), 1, 1],
                [256, 1, 1],
                false,
            )?;
        }
    }
    Ok(())
}

/// Emits the single path-commit plan for a tree verify block.
pub(super) fn plan_tree_commit(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &Qwen4Weights,
    layers: &[LayerBuf],
    tiles: &BatchTiles,
) -> Result<()> {
    let rows = tiles.rows;
    let commit_positions = if weights.has_lora() {
        tiles.tree_commit_positions
    } else {
        tiles.positions
    };
    let conv_dim = config.gdn_conv_dim();
    let value_heads = config.gdn_value_heads;
    let scale_q = (1.0f32 / (config.gdn_key_dim as f32).sqrt()).to_bits();
    let one = 1.0f32.to_bits();
    let group = (value_heads / config.gdn_key_heads) as u32;
    let dim = config.qsa_head_dim;
    let idx_width = (config.qsa_heads + config.qsa_kv_heads) * dim;
    let k_offset = config.qsa_heads * dim;
    let kv_dim = config.kv_heads * config.head_dim;
    let wide = tiles.wide;
    let history = 3 * config.ngram_size;
    if tiles.gdn_ngdn > 0 {
        let first = weights
            .layers
            .iter()
            .position(|layer| layer.gdn.is_some())
            .ok_or_else(|| crate::qwen4::Qwen4Error::Config("no GDN layer".into()))?;
        let conv_state = builder.handle(layers[first].conv_state);
        let gdn_state = builder.handle(layers[first].gdn_state);
        builder.emit(
            "q4_gdn_commit_path_layers",
            Some(9),
            &[
                config.gdn_key() as u32,
                config.gdn_value_dim as u32,
                group,
                0u32,
                conv_dim as u32,
                value_heads as u32,
                tiles.ab_ld as u32,
                32u32,
                conv_dim as u32,
                (config.gdn_conv - 1) as u32,
                (tiles.rows * config.gdn_key()) as u32,
                (tiles.rows * tiles.ab_ld) as u32,
                (tiles.rows * conv_dim) as u32,
                value_heads as u32,
                (value_heads * config.gdn_key_dim * config.gdn_value_dim) as u32,
                config.gdn_conv_history() as u32,
            ],
            vec![
                (tiles.tape_gdn_q2[first], 0, 0),
                (tiles.tape_gdn_k2[first], 1, 0),
                (tiles.tape_gdn_conv[first], 2, 0),
                (tiles.tape_a[first], 3, 0),
                (tiles.tape_b[first], 4, 0),
                (tiles.gdn_a_log[first], 5, 0),
                (tiles.gdn_dt_bias[first], 6, 0),
                (gdn_state, 7, 0),
                (tiles.tree_path, 8, 0),
                (tiles.tape_qkv[first], 10, 0),
                (conv_state, 11, 0),
            ],
            [
                value_heads * (config.gdn_value_dim / 32) * tiles.gdn_ngdn,
                1,
                1,
            ],
            [128, 1, 1],
            false,
        )?;
    }
    for (index, layer) in weights.layers.iter().enumerate() {
        let state = &layers[index];
        if layer.attn.is_some() {
            builder.emit(
                "q4_attn_commit_tree",
                Some(8),
                &[
                    kv_dim as u32,
                    dim as u32,
                    idx_width as u32,
                    k_offset as u32,
                    config.qsa_ratio as u32,
                ],
                vec![
                    (state.keys, 0, 0),
                    (state.values, 1, 0),
                    (tiles.tape_idx_qk[index], 2, 0),
                    (tiles.tape_tree_bkey[index], 3, 0),
                    (state.qsa_keys, 4, 0),
                    (state.qsa_open, 5, 0),
                    (tiles.tree_path, 6, 0),
                    (commit_positions, 7, 0),
                ],
                [kv_dim, 1, 1],
                [128, 1, 1],
                true,
            )?;
        }
        if layer.ple.is_some() {
            builder.emit(
                "q4_ple_conv_commit_path",
                Some(5),
                &[
                    wide as u32,
                    history as u32,
                    config.hc as u32,
                    config.hidden as u32,
                ],
                vec![
                    (tiles.tape_ple_gated, 0, 0),
                    (tiles.tape_ple_rms, 1, 0),
                    (tiles.ple_norm_conv, 2, 0),
                    (state.ple_state, 3, 0),
                    (tiles.tree_path, 4, 0),
                ],
                [wide, 1, 1],
                [256, 1, 1],
                true,
            )?;
        }
    }
    Ok(())
}
