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
    let p32b = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_bf")?;
    let p64 = dev.cached_pipeline(&lib, "gemm_q4_half_direct")?;
    let p64h = dev.cached_pipeline(&lib, "gemm_q4_half_direct_h")?;
    let tensor = &w.layers[0].gdn.as_ref().unwrap().in_qkv;
    let half = tensor.w16.as_ref().unwrap();
    let batch = 502usize;
    let ld = tensor.rows;
    let k = tensor.cols;
    let slices = 1usize;
    let span = 0usize;
    let x_f = dev.allocate(batch * k * 4)?;
    let x_h = dev.allocate(batch * k * 2)?;
    let x_b = dev.allocate(batch * k * 2)?;
    let y = dev.allocate(batch * ld * 4)?;
    let partial = dev.allocate(16)?;
    let q = dev.cached_queue()?;
    let run = |name: &str,
               pipe: &oxide_metal::ComputePipeline,
               x: &oxide_metal::Buffer,
               m_tile: usize|
     -> Result<(), Box<dyn std::error::Error>> {
        let reps = 10;
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(pipe);
                e.set_buffer(x, 0, 0)?;
                e.set_buffer(half, 0, 1)?;
                e.set_buffer(&y, 0, 2)?;
                let vals = [
                    k as u32,
                    tensor.rows as u32,
                    batch as u32,
                    ld as u32,
                    k as u32,
                    span as u32,
                    (batch * ld) as u32,
                ];
                // bind scalar slots 3..9 one by one from bytes
                for (i, v) in vals.iter().enumerate() {
                    e.set_bytes(&v.to_le_bytes(), 3 + i)?;
                }
                e.dispatch(
                    [batch.div_ceil(m_tile), ld.div_ceil(m_tile), slices],
                    [if m_tile == 64 { 128 } else { 32 }, 1, 1],
                );
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        println!("{name} {:.3}ms", cb.gpu_seconds() * 1e3 / reps as f64);
        let _ = &partial;
        Ok(())
    };
    let _ = (&p32, &p32h, &p32b, &p64, &p64h);
    run("float32x32", &p32, &x_f, 32)?;
    run("half32x32", &p32h, &x_h, 32)?;
    run("bf16_32x32", &p32b, &x_b, 32)?;
    run("float64x64", &p64, &x_f, 64)?;
    run("half64x64", &p64h, &x_h, 64)?;
    Ok(())
}
