#![allow(clippy::many_single_char_names)]
//! Compares the uint4b dense tile with the staged float-x tile on one weight.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = args()?;
    let weights = Qwen4Weights::load(Path::new(&dir))?;
    let w = &weights.layers[0].gdn.as_ref().unwrap().in_qkv;
    println!(
        "shape rows={} cols={} group={} offsets {} {} {} bf16={}",
        w.rows, w.cols, w.group, w.packed_offset, w.scales_offset, w.biases_offset, w.side_bf16
    );
    let cols = w.cols;
    let rows = w.rows;
    let batch = 32usize;
    let mut x = vec![0.0f32; batch * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 257) as f32 - 128.0) / 257.0;
    }
    let mut x_half = vec![0u8; batch * cols * 2];
    let mut xh = vec![0.0f32; batch * cols];
    for (at, v) in x.iter().enumerate() {
        let bits = oxide_ops::half::to_f16(*v);
        x_half[at * 2..at * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        xh[at] = oxide_ops::half::from_f16(bits);
    }
    let groups = cols / w.group;
    let mut sums = vec![0.0f32; batch * groups];
    for m in 0..batch {
        for g in 0..groups {
            let s: f32 = xh[m * cols + g * 64..m * cols + (g + 1) * 64].iter().sum();
            sums[m * groups + g] = s;
        }
    }
    let device = &weights.device;
    let library = shader_library(device)?;
    let ld = rows;
    let mut xb = device.allocate(x.len() * 4)?;
    for (chunk, v) in xb.as_mut_slice().chunks_exact_mut(4).zip(&x) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let mut xhb = device.allocate(x_half.len())?;
    xhb.as_mut_slice().copy_from_slice(&x_half);
    let mut sumsb = device.allocate(sums.len() * 4)?;
    for (chunk, v) in sumsb.as_mut_slice().chunks_exact_mut(4).zip(&sums) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let y_old = device.allocate(batch * ld * 4)?;
    let y_new = device.allocate(batch * ld * 4)?;
    let mut params = device.allocate(64)?;
    let mut on = [0u8; 24];
    for (i, v) in [
        cols as u32,
        w.group as u32,
        rows as u32,
        batch as u32,
        ld as u32,
        cols as u32,
    ]
    .iter()
    .enumerate()
    {
        on[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    params.as_mut_slice()[..24].copy_from_slice(&on);

    let queue = device.cached_queue()?;
    let old_pipe = device.cached_pipeline(&library, "gemm_q4_splash_m128n64_k64")?;
    let new_pipe = device.cached_pipeline(&library, "gemm_q4_u4b_m32n32")?;
    let command = queue.command_buffer()?;
    {
        let e = command.compute()?;
        e.set_pipeline(&old_pipe);
        e.set_buffer(&w.packed, w.packed_offset, 0)?;
        e.set_buffer(&w.scales, w.scales_offset, 1)?;
        e.set_buffer(&w.biases, w.biases_offset, 2)?;
        e.set_buffer(&xb, 0, 3)?;
        e.set_buffer(&y_old, 0, 4)?;
        for (slot, v) in [
            (5usize, cols as u32),
            (6, w.group as u32),
            (7, rows as u32),
            (8, batch as u32),
            (9, ld as u32),
            (10, cols as u32),
            (11, 0),
            (12, 0),
        ] {
            e.set_bytes(&v.to_le_bytes(), slot)?;
        }
        e.set_threadgroup_memory(16384, 0);
        e.dispatch([ld.div_ceil(64), batch.div_ceil(128), 1], [128, 1, 1]);
        e.set_pipeline(&new_pipe);
        e.set_buffer(&w.packed, w.packed_offset, 0)?;
        e.set_buffer(&w.scales, w.scales_offset, 1)?;
        e.set_buffer(&w.biases, w.biases_offset, 2)?;
        e.set_buffer(&xhb, 0, 3)?;
        e.set_buffer(&sumsb, 0, 4)?;
        e.set_buffer(&y_new, 0, 5)?;
        e.set_buffer(&params, 0, 6)?;
        e.dispatch([ld.div_ceil(128), batch.div_ceil(32), 1], [128, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check()?;
    let read = |b: &oxide_metal::Buffer| -> Vec<f32> {
        b.as_slice()[..batch * ld * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let old = read(&y_old);
    let new = read(&y_new);
    let mut worst = 0.0f32;
    let mut maxabs = 0.0f32;
    let mut at = (0usize, 0usize);
    for m in 0..batch {
        for n in 0..rows {
            let a = old[m * ld + n];
            let b = new[m * ld + n];
            let d = (a - b).abs();
            maxabs = maxabs.max(a.abs());
            if d > worst {
                worst = d;
                at = (m, n);
            }
        }
    }
    println!(
        "worst {worst:e} at {at:?} maxabs {maxabs:e} old0 {} new0 {}",
        old[0], new[0]
    );
    Ok(())
}

fn args() -> Result<String, Box<dyn std::error::Error>> {
    std::env::args()
        .nth(1)
        .ok_or_else(|| "usage: debug_gemm <ckpt>".into())
}
