//! One-chunk batched plan: every dense projection runs over 128-row tiles.
//!
//! The decode plan rewrites the same dispatch list per token; this one walks a
//! chunk row-major so one weight read feeds a whole tile. The recurrent scans,
//! the router, the expert sort and the reduce all stay chunk-wide.

use oxide_ops::quant_kernels::GpuAffine;

use super::{Builder, LayerBuf};
use crate::qwen4::{HyperWeights, Qwen4Config, Qwen4Weights, Result};

/// Scratch a chunk owns, by pool index.
#[derive(Clone)]
pub(super) struct BatchTiles {
    pub rows: usize,
    pub cpad: usize,
    /// Step index after each plan block, so a profile can cut the list.
    pub hidden: usize,
    pub wide: usize,
    pub hc: usize,
    pub down_ld: usize,
    pub hidden_buf: usize,
    pub normed: usize,
    pub down: usize,
    pub up: usize,
    pub inject: usize,
    pub mixed: usize,
    pub mixed_h: usize,
    pub sub: usize,
    pub qkv: usize,
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub ab_ld: usize,
    pub conv_out: usize,
    pub q2: usize,
    pub k2: usize,
    pub delta: usize,
    pub gated: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub qn: usize,
    pub merged: usize,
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
    pub upact: usize,
    pub act: usize,
    pub act_h: usize,
    pub act_sums: usize,
    pub partial: usize,
    pub shared_gate: usize,
    pub shared_up: usize,
    pub shared_act: usize,
    pub shared_down: usize,
    pub logits: usize,
    pub count: usize,
    pub positions: usize,
    pub lengths: usize,
    pub emb: usize,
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
    pub moe_x_sums: usize,
    pub moe_tiles: usize,
    pub moe_args: usize,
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

// Half-weight tile: the same geometry, so a repacked matrix takes this path unchanged.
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
    let mut binds = vec![(builder.weight(half), 0, 0), (x, 1, x_off), (y, 2, 0)];
    for (slot, value) in [
        (3usize, tensor.cols as u32),
        (4, tensor.rows as u32),
        (5, batch as u32),
        (6, ld as u32),
        (7, x_ld as u32),
        (8, 0),
        (9, 0),
    ] {
        let offset = builder.param(&[value])?;
        binds.push((0, slot, offset));
    }
    builder.emit(
        "gemm_f16_m64n128_k32d",
        None,
        &[],
        binds,
        [ld.div_ceil(128), batch.div_ceil(64), 1],
        [256, 1, 1],
        false,
    )?;
    builder.tgmem(24704);
    Ok(())
}

// The dense GEMM emit, so both the plain and the sliced path pick the same tile.
#[allow(clippy::too_many_arguments)]
fn emit_dense(
    builder: &mut Builder<'_>,
    binds: Vec<(usize, usize, usize)>,
    ld: usize,
    batch: usize,
    slices: usize,
    cols: usize,
) -> Result<()> {
    // Four simdgroups share one 64-column weight stage over 128 rows.
    if batch >= 128 && cols % 64 == 0 {
        builder.emit(
            "gemm_q4_splash_m128n64_k64",
            None,
            &[],
            binds,
            [ld.div_ceil(64), batch.div_ceil(128), slices],
            [128, 1, 1],
            false,
        )?;
        builder.tgmem(16384);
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

/// Dense 4-bit GEMM on the 64x64 cooperative tile with a float input view.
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
        "gemm_q4_splash_m64n64_k64",
        None,
        &[],
        binds,
        [ld.div_ceil(64), batch.div_ceil(64), slices],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(16384);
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
    // A repacked matrix skips the dequant entirely, which is worth about a third of the time.
    if let Some(half) = &tensor.w16 {
        return gemm_half(builder, tensor, half, x, x_off, x_ld, y, ld, batch);
    }
    // The cooperative 64x64 tile is the dense fast path for wide chunks.
    if batch > SMALL_BATCH && tensor.group == 64 && tensor.cols % 64 == 0 {
        let base = ld.div_ceil(64) * batch.div_ceil(128);
        let cap = (tiles.split_room() / ld.max(1)).min(K_SLICES);
        let mut slices = 1usize;
        while slices * 2 <= cap && base * slices < 128 {
            slices *= 2;
        }
        return gemm_m64(
            builder, tiles, tensor, n, x, x_off, x_ld, y, ld, batch, slices,
        );
    }
    // Short blocks use the eight-row tile instead of padding up to 128 rows.
    if batch <= SMALL_BATCH {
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
    emit_dense(builder, binds, ld, batch, 1, tensor.cols)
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

/// Number of K slices used when a GEMM has too few output tiles to fill the GPU.
const K_SLICES: usize = 8;
const SMALL_SLICES: usize = 32;

/// Split-K GEMM: `K_SLICES` threadgroup sets each reduce a K slice, then a
/// fixed-order sum lands the row in `y`.
#[allow(clippy::too_many_arguments)]
fn gemm_split(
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
    cpad: usize,
    partial: usize,
) -> Result<()> {
    // Short blocks take the eight-row tile unsplit, so the verify plan sums K once.
    if batch <= SMALL_BATCH {
        return gemm8(builder, tensor, n, x, x_off, x_ld, y, ld, batch);
    }
    if tensor.group == 64 && tensor.cols % 64 == 0 {
        return gemm_m64(
            builder, tiles, tensor, n, x, x_off, x_ld, y, ld, batch, K_SLICES,
        );
    }
    gemm_sliced(
        builder, tensor, n, x, x_off, x_ld, y, ld, batch, cpad, partial, K_SLICES,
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
    emit_dense(builder, binds, ld, batch, slices, tensor.cols)?;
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
    builder.emit(
        "rmsnorm_rows",
        Some(7),
        &[
            tiles.hidden as u32,
            eps,
            tiles.hc as u32,
            rows as u32,
            do_add,
        ],
        vec![
            (tiles.hidden_buf, 0, 0),
            (norm, 1, 0),
            (tiles.normed, 2, 0),
            (tiles.sub, 4, 0),
            (tiles.inject, 6, 0),
        ],
        [rows * tiles.hc, 1, 1],
        [256, 1, 1],
        false,
    )?;
    // The inject rows sit right after the low-rank rows inside the same buffer.
    gemm_split(
        builder,
        tiles,
        &weights.down,
        lowrank + inject_hc,
        tiles.normed,
        0,
        tiles.wide,
        tiles.down,
        tiles.down_ld,
        rows,
        tiles.cpad,
        tiles.gemm_partial,
    )?;
    builder.emit(
        "hyper_post",
        Some(3),
        &[
            rows as u32,
            tiles.down_ld as u32,
            lowrank as u32,
            tiles.hc as u32,
            inject_hc as u32,
        ],
        vec![(tiles.down, 0, 0), (tiles.up, 1, 0), (tiles.inject, 2, 0)],
        [rows, 1, 1],
        [128, 1, 1],
        false,
    )?;
    let up = &weights.up;
    let up_packed = builder.weight(&up.packed);
    let up_scales = builder.weight(&up.scales);
    let up_biases = builder.weight(&up.biases);
    builder.emit(
        "gemm_q4_hyper_up_mix",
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
            (tiles.up, 3, 0),
            (tiles.normed, 4, 0),
            (tiles.mixed, 5, 0),
            (tiles.mixed_h, 6, 0),
        ],
        [tiles.hidden.div_ceil(32), rows.div_ceil(64), 1],
        [128, 1, 1],
        false,
    )?;
    builder.tgmem(8192);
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
fn moe_sort(builder: &mut Builder<'_>, tiles: &BatchTiles, config: &Qwen4Config) -> Result<()> {
    let rows = tiles.rows;
    let top_k = config.top_k;
    let experts = config.experts;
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
        [rows * top_k, 1, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "moe_prefix",
        Some(4),
        &[
            experts as u32,
            moe_pad(rows) as u32,
            config.moe_intermediate.div_ceil(256) as u32,
            (config.hidden).div_ceil(256) as u32,
        ],
        vec![
            (tiles.counts, 0, 0),
            (tiles.offsets, 1, 0),
            (tiles.padded, 2, 0),
            (tiles.cursor, 3, 0),
            (tiles.moe_tiles, 5, 0),
            (tiles.moe_args, 6, 0),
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
        [rows * top_k, 1, 1],
        [256, 1, 1],
        false,
    )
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
    // The 32-row tile wins up to 512 rows, and wide chunks want the 64-row pad back.
    if rows <= 512 { 16 } else { 64 }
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
) -> Result<BatchTiles> {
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
    let cpad = rows.div_ceil(128) * 128;
    let down_ld = (config.hc_lowrank + hc).div_ceil(64) * 64;
    let ab_ld = 64;
    let max_padded = cpad * top_k + experts * moe_pad(rows);
    // A narrow plan splits K over wide projections; a wide plan keeps the low-rank room.
    let split_room = if rows <= SMALL_BATCH {
        4096 * 8
    } else {
        down_ld * SMALL_SLICES
    };
    // One bitmap word covers 32 four-token blocks; capacity is the context's blocks.
    let qsa_alloc = QSA_PREFILL_ENABLED && config.has_qsa();
    let idx_words = if qsa_alloc {
        config
            .max_context
            .div_ceil(config.qsa_ratio.max(1))
            .div_ceil(32)
    } else {
        1
    };
    let mut tiles = BatchTiles {
        rows,
        cpad,
        hidden,
        wide,
        hc,
        down_ld,
        hidden_buf: builder.alloc(cpad * wide * 4)?,
        normed: builder.alloc(cpad * wide * 4)?,
        down: builder.alloc(cpad * down_ld * 4)?,
        up: builder.alloc(cpad * config.hc_lowrank * 4)?,
        inject: builder.alloc(cpad * hc * 4)?,
        mixed: builder.alloc(cpad * hidden * 4)?,
        mixed_h: builder.zeroed(cpad * hidden * 2)?,
        sub: builder.alloc(cpad * hidden * 4)?,
        qkv: builder.alloc(cpad * conv_dim * 4)?,
        z: builder.alloc(cpad * value_dim * 4)?,
        a: builder.alloc(cpad * ab_ld * 4)?,
        b: builder.alloc(cpad * ab_ld * 4)?,
        ab_ld,
        conv_out: builder.alloc(cpad * conv_dim * 4)?,
        q2: builder.alloc(cpad * key_width * 4)?,
        k2: builder.alloc(cpad * key_width * 4)?,
        delta: builder.alloc(cpad * value_dim * 4)?,
        gated: builder.alloc(cpad * value_dim * 4)?,
        q: builder.alloc(cpad * q_full * 4)?,
        k: builder.alloc(cpad * kv_dim * 4)?,
        v: builder.alloc(cpad * kv_dim * 4)?,
        qn: builder.alloc(cpad * q_width * 4)?,
        merged: builder.alloc(cpad * q_width * 4)?,
        router: builder.alloc(cpad * experts * 4)?,
        shared_logit: builder.alloc(cpad * 4)?,
        chosen: builder.alloc(cpad * top_k * 4)?,
        wts: builder.alloc(cpad * top_k * 4)?,
        shared_scale: builder.alloc(cpad * 4)?,
        counts: builder.zeroed(experts * 4)?,
        offsets: builder.alloc((experts + 1) * 4)?,
        padded: builder.alloc((experts + 1) * 4)?,
        cursor: builder.alloc((experts + 1) * 4)?,
        assign: builder.alloc(max_padded * 4)?,
        slot: builder.alloc(cpad * top_k * 4)?,
        pw: builder.alloc(max_padded * 4)?,
        gate: builder.alloc(max_padded * inter * 4)?,
        upact: builder.alloc(max_padded * inter * 4)?,
        act: builder.alloc(max_padded * inter * 4)?,
        act_h: builder.zeroed(max_padded * inter * 2)?,
        act_sums: builder.zeroed(max_padded * (inter / 64) * 4)?,
        partial: builder.alloc(max_padded * hidden * 4)?,
        shared_gate: builder.alloc(cpad * inter * 4)?,
        shared_up: builder.alloc(cpad * inter * 4)?,
        shared_act: builder.alloc(cpad * inter * 4)?,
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
        ple_key: builder.alloc(cpad * wide * 4)?,
        ple_value: builder.alloc(cpad * config.ple_embed * 4)?,
        ple_gated: builder.alloc(cpad * wide * 4)?,
        ple_rms: builder.alloc(cpad * hc * 4)?,
        gemm_partial: builder.alloc(cpad * split_room * 4)?,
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
            128 * idx_words * 4
        } else {
            16
        })?,
        // A 128-row batch needs 8 sixteen-row groups, so size for 16 with slack.
        idx_group: builder.alloc(if config.has_qsa() {
            16 * idx_words * 4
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
        moe_x_h: builder.zeroed(max_padded * hidden * 2)?,
        moe_x_sums: builder.zeroed(max_padded * (hidden / 64) * 4)?,
        moe_tiles: builder.alloc((max_padded / 16 + 1) * 4)?,
        moe_args: builder.alloc(64)?,
    };

    builder.begin_batch();
    for (index, layer) in weights.layers.iter().enumerate() {
        let state = &layers[index];
        let norm_attn = builder.upload_f32(&layer.attn_hc.norm)?;
        let norm_mlp = builder.upload_f32(&layer.mlp_hc.norm)?;
        if let Some(ple) = &layer.ple {
            plan_ple(builder, config, ple, state, &tiles)?;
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
            plan_gdn(builder, config, gdn, state, &mut tiles, eps, scale_q, one)?;
        } else if let Some(attn) = &layer.attn {
            plan_attn(builder, config, attn, state, &mut tiles, theta)?;
        }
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
        let router = builder.upload_f32(&layer.moe.router)?;
        // Wide chunks batch the router dot on the tensor pipe; short ones keep the per-row dot.
        if rows >= 128 {
            builder.emit(
                "router_mpp_rows",
                Some(3),
                &[hidden as u32, experts as u32, rows as u32, hidden as u32],
                vec![(router, 0, 0), (tiles.mixed, 1, 0), (tiles.router, 2, 0)],
                [experts.div_ceil(64), rows.div_ceil(32), 1],
                [32, 1, 1],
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
        let scalar = &layer.moe.shared_gate_scalar;
        let sp = builder.weight(&scalar.packed);
        let ss = builder.weight(&scalar.scales);
        let sb = builder.weight(&scalar.biases);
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
        moe_sort(builder, &tiles, config)?;
        let moe_mid = rows > MOE_SMALL_ROWS && rows <= 512;
        if moe_mid {
            moe_gather_half_sums(builder, &tiles, tiles.mixed_h, hidden, rows, top_k)?;
            moe_gather_u4b(
                builder,
                &layer.moe.experts_gate[0],
                &tiles,
                tiles.moe_x_h,
                tiles.moe_x_sums,
                tiles.gate,
                inter,
                hidden,
                config,
            )?;
            moe_gather_u4b(
                builder,
                &layer.moe.experts_up[0],
                &tiles,
                tiles.moe_x_h,
                tiles.moe_x_sums,
                tiles.upact,
                inter,
                hidden,
                config,
            )?;
        } else {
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
                tiles.upact,
                inter,
                false,
                config,
                false,
            )?;
        }
        // Wide chunks fold the activation into the down gather, short ones keep the pass.
        let moe_fused = rows > 512;
        if !moe_fused {
            builder.emit(
                "moe_act_slots",
                Some(5),
                &[rows as u32, top_k as u32, inter as u32],
                vec![
                    (tiles.gate, 0, 0),
                    (tiles.upact, 1, 0),
                    (tiles.pw, 2, 0),
                    (tiles.act, 3, 0),
                    (tiles.slot, 4, 0),
                    (tiles.act_h, 6, 0),
                ],
                [rows, top_k, inter.div_ceil(256)],
                [256, 1, 1],
                false,
            )?;
            if moe_mid {
                half_rows_sums(builder, tiles.act_h, tiles.act_sums, inter, max_padded)?;
            }
        }
        if moe_mid {
            moe_gather_u4b(
                builder,
                &layer.moe.experts_down[0],
                &tiles,
                tiles.act_h,
                tiles.act_sums,
                tiles.partial,
                hidden,
                inter,
                config,
            )?;
        } else {
            moe_gather(
                builder,
                &layer.moe.experts_down[0],
                &tiles,
                if moe_fused { tiles.upact } else { tiles.act },
                inter,
                tiles.partial,
                hidden,
                true,
                config,
                moe_fused,
            )?;
        }
        let moe = &layer.moe;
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
        builder.emit(
            "moe_reduce",
            Some(7),
            &[rows as u32, hidden as u32, hc as u32, top_k as u32],
            vec![
                (tiles.partial, 0, 0),
                (tiles.slot, 1, 0),
                (tiles.shared_down, 2, 0),
                (tiles.shared_scale, 3, 0),
                (tiles.inject, 4, 0),
                (tiles.sub, 5, 0),
                (tiles.hidden_buf, 6, 0),
            ],
            [rows, 1, 1],
            [512, 1, 1],
            false,
        )?;
    }
    // The head only needs the last row, so one GEMV closes the chunk.
    let norm = builder.upload_f32(&weights.final_mixer.norm)?;
    hyper_rows(
        builder,
        &weights.final_mixer,
        &tiles,
        norm,
        rows,
        eps,
        config.hc_lowrank,
        0,
        false,
        None,
    )?;
    if per_row {
        // Verification needs every row's logits, so the head reads lm_head once.
        head_rows(
            builder,
            &weights.lm_head,
            tiles.mixed,
            hidden,
            tiles.logits,
            config.vocab,
            rows,
        )?;
    } else {
        let at = (rows - 1) * hidden * 4;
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

/// PLE: two batched projections, then the gate and conv walk the rows in order.
fn plan_ple(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    weights: &crate::qwen4::PleWeights,
    state: &LayerBuf,
    tiles: &BatchTiles,
) -> Result<()> {
    let rows = tiles.rows;
    let wide = tiles.wide;
    let embed = config.ple_embed;
    let norm_key = builder.upload_f32(&weights.norm_key)?;
    let norm_query = builder.upload_f32(&weights.norm_query)?;
    let norm_conv = builder.upload_f32(&weights.norm_conv)?;
    let conv = builder.upload_f32(&weights.conv)?;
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
    let state_row = builder.handle(state.ple_state);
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
            (tiles.ple_gated, 5, 0),
            (tiles.ple_rms, 6, 0),
        ],
        [rows, config.hc, 1],
        [256, 1, 1],
        false,
    )?;
    builder.emit(
        "q4_ple_conv_rows",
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
        ],
        [wide.div_ceil(256), 1, 1],
        [256, 1, 1],
        false,
    )?;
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
    eps: u32,
    scale_q: u32,
    one: u32,
) -> Result<()> {
    let rows = tiles.rows;
    let conv_dim = config.gdn_conv_dim();
    let value_dim = config.gdn_value();
    let value_heads = config.gdn_value_heads;
    let conv = builder.upload_f32(&gdn.conv)?;
    let a_log = builder.upload_f32(&gdn.a_log)?;
    let dt_bias = builder.upload_f32(&gdn.dt_bias)?;
    let norm = builder.upload_f32(&gdn.norm)?;
    gemm(
        builder,
        tiles,
        &gdn.in_qkv,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.qkv,
        conv_dim,
        rows,
    )?;
    gemm(
        builder,
        tiles,
        &gdn.in_z,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.z,
        value_dim,
        rows,
    )?;
    // A and B are one output tile wide, so split-K is the only way to fill the GPU.
    gemm_split(
        builder,
        tiles,
        &gdn.in_a,
        gdn.in_a.rows,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.a,
        tiles.ab_ld,
        rows,
        tiles.cpad,
        tiles.gemm_partial,
    )?;
    gemm_split(
        builder,
        tiles,
        &gdn.in_b,
        gdn.in_b.rows,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.b,
        tiles.ab_ld,
        rows,
        tiles.cpad,
        tiles.gemm_partial,
    )?;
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
            rows as u32,
            scale_q,
            one,
        ],
        vec![
            (tiles.qkv, 0, 0),
            (conv, 1, 0),
            (conv_state, 2, 0),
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
        vec![(tiles.qkv, 0, 0), (conv_state, 1, 0), (tiles.count, 3, 0)],
        [conv_dim, 1, 1],
        [256, 1, 1],
        true,
    )?;
    let group = (value_heads / config.gdn_key_heads) as u32;
    let scan_chunk = 32usize;
    builder.emit(
        "q4_gdn_scan_chunk",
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
            (tiles.a, 3, 0),
            (tiles.b, 4, 0),
            (a_log, 5, 0),
            (dt_bias, 6, 0),
            (gdn_state, 7, 0),
            (tiles.delta, 8, 0),
            (tiles.count, 10, 0),
        ],
        [value_heads * (config.gdn_value_dim / scan_chunk), 1, 1],
        [scan_chunk * 4, 1, 1],
        false,
    )?;
    builder.emit(
        "gated_norm_rows",
        Some(7),
        &[config.gdn_value_dim as u32, eps],
        vec![
            (tiles.delta, 0, 0),
            (tiles.z, 1, 0),
            (norm, 2, 0),
            (tiles.gated, 3, 0),
        ],
        [rows * value_heads, 1, 1],
        [config.gdn_value_dim, 1, 1],
        false,
    )?;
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
    Ok(())
}

/// Attention layer: batched q/k/v/o, per-row rope and softmax over the cache.
fn plan_attn(
    builder: &mut Builder<'_>,
    config: &Qwen4Config,
    attn: &crate::qwen4::AttnWeights,
    state: &LayerBuf,
    tiles: &mut BatchTiles,
    theta: u32,
) -> Result<()> {
    let rows = tiles.rows;
    let head_dim = config.head_dim;
    let kv_dim = config.kv_heads * head_dim;
    let q_width = config.heads * head_dim;
    let full = q_width * 2;
    let q_norm = builder.upload_f32(&attn.q_norm)?;
    let k_norm = builder.upload_f32(&attn.k_norm)?;
    gemm(
        builder,
        tiles,
        &attn.q,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.q,
        full,
        rows,
    )?;
    gemm(
        builder,
        tiles,
        &attn.k,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.k,
        kv_dim,
        rows,
    )?;
    gemm(
        builder,
        tiles,
        &attn.v,
        tiles.mixed,
        0,
        tiles.hidden,
        tiles.v,
        kv_dim,
        rows,
    )?;
    let keys = builder.handle(state.keys);
    let values = builder.handle(state.values);
    // One threadgroup per row and head, so the whole chunk is two dispatches.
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
        ],
        [rows, config.heads + config.kv_heads, 1],
        [256, 1, 1],
        false,
    )?;
    // QSA selects 512 four-token blocks per row and attends only those plus the tail.
    if let Some(indexer) = &attn.indexer {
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
            // One projection feeds both the query heads and the pooled block keys.
            gemm(
                builder,
                tiles,
                &indexer.index_qk,
                tiles.mixed,
                0,
                tiles.hidden,
                tiles.idx_qk,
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
                    (tiles.idx_qk, 0, 0),
                    (q_norm, 1, 0),
                    (tiles.idx_q, 2, 0),
                    (tiles.positions, 4, 0),
                ],
                [rows, 1, 1],
                [config.qsa_heads * dim, 1, 1],
                false,
            )?;
            builder.emit(
                "qsa_pool_keys",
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
                ],
                [rows.div_ceil(config.qsa_ratio) + 1, 1, 1],
                [dim, 1, 1],
                false,
            )?;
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
            // Score, select and attend in 128-row batches so the scratch stays small.
            let batch_cap = 128usize;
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
                        (tiles.idx_bitmap, 2, 0),
                    ],
                    [batch, 1, 1],
                    [256, 1, 1],
                    false,
                )?;
                builder.tgmem(1024);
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
                            ],
                            vec![(tiles.idx_bitmap, 0, 0), (tiles.idx_group, 1, 0)],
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
                        ],
                        vec![(tiles.idx_bitmap, 0, 0), (tiles.idx_group, 1, 0)],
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
                            (tiles.merged, 4, 0),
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
                at += batch;
            }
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
            )?;
            return Ok(());
        }
    }
    // A verify block of 16+ rows also shares one key read across the tile.
    let attention = if rows >= 8 && head_dim == 256 {
        "q4_attn_flash_rows"
    } else {
        "q4_attn_decode_rows"
    };
    let threads = if attention == "q4_attn_flash_rows" {
        32
    } else {
        8
    };
    builder.emit(
        attention,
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
        [rows.div_ceil(threads), config.heads, 1],
        [
            if attention == "q4_attn_flash_rows" {
                128
            } else {
                256
            },
            1,
            1,
        ],
        false,
    )?;
    if attention == "q4_attn_flash_rows" {
        builder.tgmem(16896);
    }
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
    )?;
    Ok(())
}
