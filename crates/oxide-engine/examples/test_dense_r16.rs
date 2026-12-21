use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let t = &w.layers[0].gdn.as_ref().unwrap().in_qkv;
    let k = t.cols;
    let n = t.rows;
    let ld = n;
    let tiles64 = t.tiled_rows / 64;
    let dev = &w.device;
    let lib = shader_library(dev)?;
    let q = dev.cached_queue()?;
    let builder = oxide_ops::quant_kernels::shader_library(dev)?;
    let _ = builder;
    let mut x = dev.allocate(16 * k * 4)?;
    let mut seed = 12345u32;
    for i in 0..16 * k {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = ((seed >> 8) as f32 / 16777216.0) - 0.5;
        x.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let table = dev.allocate(2 * k * 8 * 4 + 1024)?;
    let sums = dev.allocate(2 * ((k / 16) * 8 + (k / 32) * 8) * 4 + 1024)?;
    let out16 = dev.allocate(16 * ld * 4)?;
    let out8a = dev.allocate(8 * ld * 4)?;
    let out8b = dev.allocate(8 * ld * 4)?;
    let partials = dev.allocate(64 * 8192 * 4 * 4)?;
    let counters = dev.allocate(4096 * 4)?;
    let prep_dual = dev.cached_pipeline(&lib, "dense_prepare16_dual")?;
    let prep_one = dev.cached_pipeline(&lib, "dense_prepare16")?;
    let gemm16 = dev.cached_pipeline(&lib, "dense_gemm_r16_both")?;
    let gemm8 = dev.cached_pipeline(&lib, "dense_gemm_r8")?;
    let plane = t.tiled.as_ref().unwrap();
    let meta = t.tiled_meta.as_ref().unwrap();
    // r16
    let cb = q.command_buffer()?;
    {
        let e = cb.compute()?;
        e.set_pipeline(&prep_dual);
        e.set_buffer(&x, 0, 0)?;
        e.set_buffer(&table, 0, 1)?;
        e.set_buffer(&sums, 0, 2)?;
        let p = [k as u32, k as u32, 0u32, 16u32];
        let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
        e.set_bytes(&bytes, 3)?;
        e.dispatch([k.div_ceil(32), 2, 1], [128, 1, 1]);
        e.set_pipeline(&gemm16);
        e.set_buffer(&table, 0, 0)?;
        e.set_buffer(&sums, 0, 1)?;
        e.set_buffer(plane, 0, 2)?;
        e.set_buffer(meta, 0, 3)?;
        e.set_buffer(&out16, 0, 4)?;
        e.set_buffer(&partials, 0, 5)?;
        e.set_buffer(&counters, 0, 6)?;
        let splits = 2u32;
        let p = [k as u32, 16u32, ld as u32, splits, tiles64 as u32, 0u32];
        let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
        e.set_bytes(&bytes, 7)?;
        e.dispatch([tiles64, splits as usize, 1], [128, 1, 1]);
    }
    cb.commit();
    cb.wait_until_completed();
    cb.check()?;
    // r8 rows 0..7 and 8..15
    for (off_rows, out8) in [(0usize, &out8a), (8, &out8b)] {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&prep_one);
            e.set_buffer(&x, 0, 0)?;
            e.set_buffer(&table, 0, 1)?;
            e.set_buffer(&sums, 0, 2)?;
            let p = [k as u32, k as u32, (off_rows * k * 4) as u32, 8u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 3)?;
            e.dispatch([k.div_ceil(32), 1, 1], [128, 1, 1]);
            e.set_pipeline(&gemm8);
            e.set_buffer(&table, 0, 0)?;
            e.set_buffer(&sums, 0, 1)?;
            e.set_buffer(plane, 0, 2)?;
            e.set_buffer(meta, 0, 3)?;
            e.set_buffer(out8, 0, 4)?;
            e.set_buffer(&partials, 0, 5)?;
            e.set_buffer(&counters, 0, 6)?;
            let splits = 2u32;
            let p = [k as u32, 8u32, ld as u32, splits, tiles64 as u32, 0u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 6 - 6 + 7)?;
            e.dispatch([tiles64, splits as usize, 1], [128, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
    }
    let a16 = out16.as_slice();
    let a8 = out8a.as_slice();
    let b8 = out8b.as_slice();
    let read = |buf: &[u8], row: usize, col: usize| -> f32 {
        let at = (row * ld + col) * 4;
        f32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
    };
    for half in 0..2 {
        let mut maxd = 0.0f32;
        let mut bad = 0usize;
        for r in 0..8 {
            for c in 0..ld {
                let v16 = read(a16, half * 8 + r, c);
                let v8 = read(if half == 0 { a8 } else { b8 }, r, c);
                let d = (v16 - v8).abs();
                if d > maxd {
                    maxd = d;
                }
                if d > 0.05 {
                    bad += 1;
                }
            }
        }
        println!("half {half} maxdiff {maxd:.5} bad {bad}");
    }
    Ok(())
}
