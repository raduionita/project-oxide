use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let batch = 525usize;
    let w_half = dev.allocate(8192 * 4096 * 2)?;
    let x_half = dev.allocate(batch * 4096 * 2 + 4096)?;
    let y = dev.allocate(batch * 8192 * 4 + 4096)?;
    let flush_a = dev.allocate(64 << 20)?;
    let flush_b = dev.allocate(64 << 20)?;
    let p32 = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let p32nm = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_nm")?;
    let p64 = dev.cached_pipeline(&lib, "gemm_q4_half_direct_h")?;
    let p64mn = dev.cached_pipeline(&lib, "gemm_q4_half_direct64_mn")?;
    // Warm the GPU clocks before timing any variant.
    for _ in 0..80 {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&p32);
            e.set_buffer(&x_half, 0, 0)?;
            e.set_buffer(&w_half, 0, 1)?;
            e.set_buffer(&y, 0, 2)?;
            for (i, v) in [2048u32, 8192, batch as u32, 8192, 2048, 0, 0].iter().enumerate() {
                e.set_bytes(&v.to_le_bytes(), 3 + i)?;
            }
            e.dispatch([batch.div_ceil(32), 8192usize.div_ceil(32), 1], [32, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
    }
    let shapes = [("qkv", 8192usize, 2048usize), ("in_z", 4096, 2048), ("attn_o", 2048, 4096)];
    for (name, n, k) in shapes {
        print!("cold {name:7}");
        for (label, pipe, tile, mode) in [
            ("d32", &p32, 32usize, 0),
            ("d32nm", &p32nm, 32, 1),
            ("d64", &p64, 64, 2),
            ("d64mn", &p64mn, 64, 3),
        ] {
            let mut total = 0.0f64;
            let reps = 5usize;
            for _ in 0..reps {
                let f = q.command_buffer()?;
                {
                    let b = f.blit()?;
                    b.copy(&flush_a, 0, &flush_b, 0, flush_a.len())?;
                }
                f.commit();
                f.wait_until_completed();
                f.check()?;
                let cb = q.command_buffer()?;
                {
                    let e = cb.compute()?;
                    e.set_pipeline(pipe);
                    e.set_buffer(&x_half, 0, 0)?;
                    e.set_buffer(&w_half, 0, 1)?;
                    e.set_buffer(&y, 0, 2)?;
                    for (i, v) in [
                        k as u32,
                        n as u32,
                        batch as u32,
                        n as u32,
                        k as u32,
                        0u32,
                        0u32,
                    ]
                    .iter()
                    .enumerate()
                    {
                        e.set_bytes(&v.to_le_bytes(), 3 + i)?;
                    }
                    let grid = match mode {
                        0 => [batch.div_ceil(tile), n.div_ceil(tile), 1],
                        1 => [n.div_ceil(tile), batch.div_ceil(tile), 1],
                        2 => [n.div_ceil(tile), batch.div_ceil(tile), 1],
                        _ => [batch.div_ceil(tile), n.div_ceil(tile), 1],
                    };
                    let threads = if tile == 32 { 32 } else { 128 };
                    e.dispatch(grid, [threads, 1, 1]);
                }
                cb.commit();
                cb.wait_until_completed();
                cb.check()?;
                total += cb.gpu_seconds() * 1e3;
            }
            print!(" {label}={:6.2}", total / reps as f64);
        }
        println!();
    }
    Ok(())
}
