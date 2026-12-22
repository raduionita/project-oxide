use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let w = dev.allocate(32 * 32 * 2 + 64)?;
    let x = dev.allocate(32 * 32 * 2 + 64)?;
    let y = dev.allocate(32 * 32 * 4 + 64)?;
    let packed = dev.allocate(64 * 64 / 2 + 64)?;
    let scales = dev.allocate(64 * 16 + 64)?;
    let biases = dev.allocate(64 * 16 + 64)?;
    let xf = dev.allocate(32 * 64 * 4 + 64)?;
    let yf = dev.allocate(32 * 64 * 4 + 64)?;
    let p_half = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let p_q = dev.cached_pipeline(&lib, "gemm_q4_splash_m64n64_k64")?;
    let reps = 2000usize;
    let half = |e: &oxide_metal::ComputeEncoder<'_>| -> Result<(), oxide_metal::MetalError> {
        e.set_pipeline(&p_half);
        e.set_buffer(&x, 0, 0)?;
        e.set_buffer(&w, 0, 1)?;
        e.set_buffer(&y, 0, 2)?;
        for (i, v) in [32u32, 32, 32, 32, 32, 0, 0].iter().enumerate() {
            e.set_bytes(&v.to_le_bytes(), 3 + i)?;
        }
        e.dispatch([1, 1, 1], [32, 1, 1]);
        Ok(())
    };
    let quant = |e: &oxide_metal::ComputeEncoder<'_>| -> Result<(), oxide_metal::MetalError> {
        e.set_pipeline(&p_q);
        e.set_buffer(&packed, 0, 0)?;
        e.set_buffer(&scales, 0, 1)?;
        e.set_buffer(&biases, 0, 2)?;
        e.set_buffer(&xf, 0, 3)?;
        e.set_buffer(&yf, 0, 4)?;
        for (i, v) in [64u32, 64, 64, 32, 64, 64, 0, 0].iter().enumerate() {
            e.set_bytes(&v.to_le_bytes(), 5 + i)?;
        }
        e.set_threadgroup_memory(16384, 0);
        e.dispatch([1, 1, 1], [128, 1, 1]);
        Ok(())
    };
    for (label, mode) in [("half-only", 0), ("quant-only", 1), ("alternate", 2), ("alt-same-tg", 3)] {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for i in 0..reps {
                match mode {
                    0 => half(&e)?,
                    1 => quant(&e)?,
                    2 => {
                        if i & 1 == 0 { half(&e)?; } else { quant(&e)?; }
                    }
                    _ => quant(&e)?,
                }
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let total = cb.gpu_seconds();
        println!(
            "{label:12} total={:.2}ms per={:.2}us",
            total * 1e3,
            total * 1e6 / reps as f64
        );
    }
    Ok(())
}
