use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let batch = 525usize;
    let w_half = dev.allocate(8192 * 4096 * 2)?;
    let x_half = dev.allocate(batch * 4096 * 2 + 4096)?;
    let y = dev.allocate(64 << 20)?;
    let packed = dev.allocate(2048 * 4096 / 2 + 4096)?;
    let scales = dev.allocate(2048 * 64 * 2 + 4096)?;
    let biases = dev.allocate(2048 * 64 * 2 + 4096)?;
    let x = dev.allocate(batch * 8192 * 4 + 4096)?;

    let p32 = dev.cached_pipeline(&lib, "gemm_q4_half_direct32_h")?;
    let p64 = dev.cached_pipeline(&lib, "gemm_q4_half_direct_h")?;
    let p64mn = dev.cached_pipeline(&lib, "gemm_q4_half_direct64_mn")?;
    let q64 = dev.cached_pipeline(&lib, "gemm_q4_splash_m64n64_k64")?;
    let q64mn = dev.cached_pipeline(&lib, "gemm_q4_splash_m64n64_k64_mn")?;
    let q128 = dev.cached_pipeline(&lib, "gemm_q4_splash_m64n64_k128")?;
    let qonly = dev.cached_pipeline(&lib, "gemm_q4_m64_mpp_only")?;
    let qonlyh = dev.cached_pipeline(&lib, "gemm_q4_m64_mpp_only_h")?;
    let qm32 = dev.cached_pipeline(&lib, "gemm_q4_m32n32_k32")?;
    let qm32h = dev.cached_pipeline(&lib, "gemm_q4_m32n32_k32_h")?;
    let half_x = dev.allocate(batch * 8192 * 2 + 4096)?;

    let shapes = [
        ("qkv", 8192usize, 2048usize),
        ("in_z", 4096, 2048),
        ("attn_q", 8192, 2048),
        ("attn_o", 2048, 4096),
        ("attn_k", 512, 2048),
    ];
    for (name, n, k) in shapes {
        print!("half {name:8} n={n:5} k={k:4}");
        for (label, pipe, tile, mn) in [
            ("d32", &p32, 32usize, false),
            ("d64", &p64, 64, false),
            ("d64mn", &p64mn, 64, true),
        ] {
            let reps = 8usize;
            let cb = q.command_buffer()?;
            {
                let e = cb.compute()?;
                for _ in 0..reps {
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
                    let grid = match (label, mn) {
                        ("d32", _) => vec![batch.div_ceil(tile), n.div_ceil(tile), 1],
                        (_, false) => vec![n.div_ceil(tile), batch.div_ceil(tile), 1],
                        (_, true) => vec![batch.div_ceil(tile), n.div_ceil(tile), 1],
                    };
                    let threads = if tile == 32 { 32 } else { 128 };
                    e.dispatch([grid[0], grid[1], 1], [threads, 1, 1]);
                }
            }
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            let ms = cb.gpu_seconds() * 1e3 / reps as f64;
            print!(" {label}={ms:7.2}");
        }
        println!();
    }

    let qcases: &[(&str, usize, usize, usize, &[usize])] = &[
        ("gdn_out", 2048, 4096, 2048, &[1, 2, 4]),
        ("hyper_dn", 260, 8192, 320, &[1, 2, 4, 8]),
        ("shared_gt", 512, 2048, 512, &[1, 2, 4]),
        ("shared_dn", 2048, 512, 2048, &[1, 2]),
    ];
    for &(name, n, k, ld, slices_list) in qcases {
        for &slices in slices_list {
            print!("quant {name:9} n={n:5} k={k:4} sl={slices}");
            let span = if slices > 1 {
                k.div_ceil(slices * 32) * 32
            } else {
                0
            };
            let kstride = if slices > 1 { 640 * ld } else { 0 };
            for (label, pipe, tgmem) in [("q64", &q64, 16384usize), ("m32", &qm32, 4096usize), ("m32h", &qm32h, 4096usize)] {
                let reps = 8usize;
                let cb = q.command_buffer()?;
                {
                    let e = cb.compute()?;
                    for _ in 0..reps {
                        e.set_pipeline(pipe);
                        e.set_buffer(&packed, 0, 0)?;
                        e.set_buffer(&scales, 0, 1)?;
                        e.set_buffer(&biases, 0, 2)?;
                        e.set_buffer(if label.contains("h") { &half_x } else { &x }, 0, 3)?;
                        e.set_buffer(&y, 0, 4)?;
                        for (i, v) in [
                            k as u32,
                            64u32,
                            n as u32,
                            batch as u32,
                            ld as u32,
                            k as u32,
                            span as u32,
                            kstride as u32,
                        ]
                        .iter()
                        .enumerate()
                        {
                            e.set_bytes(&v.to_le_bytes(), 5 + i)?;
                        }
                        e.set_threadgroup_memory(tgmem, 0);
                        if label.starts_with("m32") {
                            e.dispatch(
                                [batch.div_ceil(32), ld.div_ceil(32), slices],
                                [32, 1, 1],
                            );
                        } else {
                            e.dispatch(
                                [ld.div_ceil(64), batch.div_ceil(64), slices],
                                [128, 1, 1],
                            );
                        }
                    }
                }
                cb.commit();
                cb.wait_until_completed();
                cb.check()?;
                let ms = cb.gpu_seconds() * 1e3 / reps as f64;
                print!(" {label}={ms:7.3}");
            }
            println!();
        }
    }
    Ok(())
}
