use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let batch = 4096usize;
    let w = dev.allocate(8192 * 4096 * 2)?;
    let x_f = dev.allocate(batch * 4096 * 4)?;
    let x_h = dev.allocate(batch * 4096 * 2)?;
    let y = dev.allocate(batch * 8192 * 4)?;
    let cases: Vec<(&str, usize, usize, usize, usize)> = vec![
        ("shared_gate", 512, 512, 2048, 2048),
        ("shared_down", 2048, 2048, 512, 512),
        ("gdn_out", 2048, 2048, 4096, 4096),
        ("hyper_down", 260, 320, 8192, 8192),
        ("ple_key", 8192, 8192, 2048, 2048),
        ("qkv", 8192, 8192, 2048, 2048),
    ];
    let p32 = dev.cached_pipeline(&lib, "gemm_q4_half_direct32")?;
    let p32h = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let p64 = dev.cached_pipeline(&lib, "gemm_q4_half_direct")?;
    let p64h = dev.cached_pipeline(&lib, "gemm_q4_half_direct_h")?;
    for (name, n, ld, k, xld) in cases {
        for (label, pipe, x, m, threads) in [
            ("f32", &p32, &x_f, 32, 32),
            ("h32", &p32h, &x_h, 32, 32),
            ("f64", &p64, &x_f, 64, 128),
            ("h64", &p64h, &x_h, 64, 128),
        ] {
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
                        ld as u32,
                        xld as u32,
                        0u32,
                        0u32,
                    ];
                    for (i, v) in vals.iter().enumerate() {
                        e.set_bytes(&v.to_le_bytes(), 3 + i)?;
                    }
                    if m == 32 {
                        e.dispatch([batch.div_ceil(32), ld.div_ceil(32), 1], [32, 1, 1]);
                    } else {
                        e.dispatch([ld.div_ceil(64), batch.div_ceil(64), 1], [128, 1, 1]);
                    }
                }
            }
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            let ms = cb.gpu_seconds() * 1e3 / reps as f64;
            print!("{label}={ms:6.2} ");
        }
        println!("  {name}");
    }
    let _ = (n_dummy(),);
    Ok(())
}
fn n_dummy() -> usize {
    0
}
