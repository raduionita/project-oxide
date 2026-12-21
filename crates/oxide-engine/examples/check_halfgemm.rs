use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let dev = &w.device;
    let lib = shader_library(dev)?;
    let p32 = dev.cached_pipeline(&lib, "gemm_q4_half_direct32")?;
    let p32h = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let tensor = &w.layers[0].gdn.as_ref().unwrap().in_qkv;
    let half = tensor.w16.as_ref().unwrap();
    let batch = 502usize;
    let ld = tensor.rows;
    let k = tensor.cols;
    let mut x_f = dev.allocate(batch * k * 4)?;
    let mut x_h = dev.allocate(batch * k * 2)?;
    let fxvec: Vec<f32> = (0..batch * k)
        .map(|i| ((i % 97) as f32 - 48.0) / 64.0)
        .collect();
    {
        let b = x_f.as_mut_slice();
        for (i, v) in fxvec.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let hb = x_h.as_mut_slice();
        for (i, v) in fxvec.iter().take(batch * k).enumerate() {
            hb[i * 2..i * 2 + 2].copy_from_slice(&half_f32(*v).to_le_bytes());
        }
    }
    let y_f = dev.allocate(batch * ld * 4)?;
    let y_h = dev.allocate(batch * ld * 4)?;
    let q = dev.cached_queue()?;
    let run = |pipe: &oxide_metal::ComputePipeline,
               x: &oxide_metal::Buffer,
               y: &oxide_metal::Buffer|
     -> Result<(), Box<dyn std::error::Error>> {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(pipe);
            e.set_buffer(x, 0, 0)?;
            e.set_buffer(half, 0, 1)?;
            e.set_buffer(y, 0, 2)?;
            let vals = [
                k as u32,
                tensor.rows as u32,
                batch as u32,
                ld as u32,
                k as u32,
                0u32,
                0u32,
            ];
            for (i, v) in vals.iter().enumerate() {
                e.set_bytes(&v.to_le_bytes(), 3 + i)?;
            }
            e.dispatch([batch.div_ceil(32), ld.div_ceil(32), 1], [32, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        Ok(())
    };
    run(&p32, &x_f, &y_f)?;
    run(&p32h, &x_h, &y_h)?;
    let a = y_f.as_slice();
    let b = y_h.as_slice();
    let mut max = 0.0f32;
    let mut at = (0, 0);
    let mut sum = 0.0f64;
    for r in 0..batch {
        for c in 0..ld {
            let av = f32::from_le_bytes(
                a[(r * ld + c) * 4..(r * ld + c) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let bv = f32::from_le_bytes(
                b[(r * ld + c) * 4..(r * ld + c) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let d = (av - bv).abs();
            if d > max {
                max = d;
                at = (r, c);
            }
            sum += av.abs() as f64;
        }
    }
    println!(
        "max diff {max} at {at:?} meanabs {:.4}",
        sum / (batch * ld) as f64
    );
    let (r, c) = at;
    let av = f32::from_le_bytes(
        a[(r * ld + c) * 4..(r * ld + c) * 4 + 4]
            .try_into()
            .unwrap(),
    );
    let bv = f32::from_le_bytes(
        b[(r * ld + c) * 4..(r * ld + c) * 4 + 4]
            .try_into()
            .unwrap(),
    );
    println!("got f={av} h={bv}");
    Ok(())
}
fn half_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}
