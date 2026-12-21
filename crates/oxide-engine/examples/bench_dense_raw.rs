use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let k = 2048usize;
    let n = 8192usize;
    let batch = 4096usize;
    let w = dev.allocate(n * k * 2)?;
    let x_f = dev.allocate(batch * k * 4)?;
    let x_h = dev.allocate(batch * k * 2)?;
    let x_b = dev.allocate(batch * k * 2)?;
    let y = dev.allocate(batch * n * 4)?;
    let run = |name: &str,
               pipe: &oxide_metal::ComputePipeline,
               x: &oxide_metal::Buffer,
               m_tile: usize,
               threads: usize,
               xh: bool|
     -> Result<(), Box<dyn std::error::Error>> {
        let reps = 3usize;
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(pipe);
                e.set_buffer(x, 0, 0)?;
                e.set_buffer(&w, 0, 1)?;
                e.set_buffer(&y, 0, 2)?;
                let vals = [
                    k as u32,
                    n as u32,
                    batch as u32,
                    n as u32,
                    k as u32,
                    0u32,
                    0u32,
                ];
                for (i, v) in vals.iter().enumerate() {
                    e.set_bytes(&v.to_le_bytes(), 3 + i)?;
                }
                let _ = xh;
                e.dispatch(
                    [batch.div_ceil(m_tile), n.div_ceil(m_tile), 1],
                    [threads, 1, 1],
                );
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let ms = cb.gpu_seconds() * 1e3 / reps as f64;
        let tf = (batch * n * k * 2) as f64 / (ms * 1e-3) / 1e12;
        println!("{name:14} {ms:7.2}ms {tf:5.2} TFLOPS");
        Ok(())
    };
    let p32 = dev.cached_pipeline(&lib, "gemm_q4_half_direct32")?;
    let p32h = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let p32b = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_bf")?;
    let p64 = dev.cached_pipeline(&lib, "gemm_q4_half_direct")?;
    let p64h = dev.cached_pipeline(&lib, "gemm_q4_half_direct_h")?;
    run("float32x32", &p32, &x_f, 32, 32, false)?;
    run("half32x32", &p32h, &x_h, 32, 32, true)?;
    run("bf32x32", &p32b, &x_b, 32, 32, false)?;
    run("float64x64", &p64, &x_f, 64, 128, false)?;
    run("half64x64", &p64h, &x_h, 64, 128, true)?;
    Ok(())
}
