use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;
use std::path::Path;

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let t = &w.layers[0].attn_hc.down;
    let dev = &w.device;
    let lib = shader_library(dev)?;
    let q = dev.cached_queue()?;
    let pipe = dev.cached_pipeline(&lib, "hyper_down_rows_q4")?;
    let cols = t.cols;
    let nrows = 260usize;
    let rows = 8usize;
    let ld = 320usize;
    let mut x = dev.allocate(rows * cols * 4)?;
    let mut xv = vec![0f32; rows * cols];
    let mut seed = 1u32;
    for v in xv.iter_mut() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((seed >> 8) as f32 / 16777216.0) - 0.5;
    }
    for (i, v) in xv.iter().enumerate() {
        x.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let out = dev.allocate(rows * ld * 4)?;
    let p = [
        cols as u32,
        nrows as u32,
        rows as u32,
        ld as u32,
        cols as u32,
        t.group as u32,
    ];
    let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cb = q.command_buffer()?;
    {
        let e = cb.compute()?;
        for _ in 0..100 {
            e.set_pipeline(&pipe);
            e.set_buffer(&t.packed, 0, 0)?;
            e.set_buffer(&t.scales, 0, 1)?;
            e.set_buffer(&t.biases, 0, 2)?;
            e.set_buffer(&x, 0, 3)?;
            e.set_buffer(&out, 0, 4)?;
            e.set_bytes(&bytes, 5)?;
            e.set_threadgroup_memory(16384, 0);
            e.dispatch([nrows.div_ceil(8), 1, 1], [256, 1, 1]);
        }
    }
    cb.commit();
    cb.wait_until_completed();
    cb.check()?;
    println!("new kernel gpu {:.3}ms", cb.gpu_seconds() * 1000.0 / 100.0);
    let ob = out.as_slice();
    let words = cols / 8;
    let groups = cols / t.group;
    let pb = t.packed.as_slice();
    let sb = t.scales.as_slice();
    let bb = t.biases.as_slice();
    for n in [0usize, 17, 255, 256, 259] {
        let mut maxd = 0.0f32;
        for r in 0..rows {
            let mut refv = 0.0f32;
            for k in 0..cols {
                let word_idx = t.packed_offset + (n * words + k / 8) * 4;
                let raw = u32::from_le_bytes([
                    pb[word_idx],
                    pb[word_idx + 1],
                    pb[word_idx + 2],
                    pb[word_idx + 3],
                ]);
                let code = ((raw >> ((k % 8) * 4)) & 0xf) as f32;
                let g = k / t.group;
                let sa = t.scales_offset + (n * groups + g) * 2;
                let ba = t.biases_offset + (n * groups + g) * 2;
                let s = bf16(u16::from_le_bytes([sb[sa], sb[sa + 1]]));
                let b = bf16(u16::from_le_bytes([bb[ba], bb[ba + 1]]));
                refv += (code * s + b) * xv[r * cols + k];
            }
            let at = (r * ld + n) * 4;
            let got = f32::from_le_bytes([ob[at], ob[at + 1], ob[at + 2], ob[at + 3]]);
            maxd = maxd.max((got - refv).abs());
        }
        println!("row {n} maxdiff {maxd:.6}");
    }
    Ok(())
}
