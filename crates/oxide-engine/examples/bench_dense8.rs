use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;
use std::path::Path;

fn tiled_splits(grid: usize, cols: usize) -> usize {
    const TIERS: [(usize, usize, usize); 3] = [(4, 256, 8), (32, 1024, 8), (3, 512, 16)];
    let cores = 40usize;
    let mut splits = 1usize;
    while (cols / 32) % (2 * splits) == 0
        && TIERS.iter().any(|&(per_core, inputs, cap)| {
            splits < cap && grid * splits < per_core * cores && cols / (2 * splits) >= inputs
        })
    {
        splits *= 2;
    }
    splits
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let dev = &w.device;
    let lib = shader_library(dev)?;
    let q = dev.cached_queue()?;
    let prep = dev.cached_pipeline(&lib, "dense_prepare16")?;
    let r8 = dev.cached_pipeline(&lib, "dense_gemm_r8")?;
    let x2 = dev.cached_pipeline(&lib, "dense_gemm_r8_x2")?;
    let cases: Vec<(
        &str,
        &oxide_ops::quant_kernels::GpuAffine,
        usize,
        usize,
        usize,
    )> = vec![
        (
            "in_qkv",
            &w.layers[0].gdn.as_ref().unwrap().in_qkv,
            8192,
            8192,
            2048,
        ),
        (
            "in_z",
            &w.layers[0].gdn.as_ref().unwrap().in_z,
            4096,
            4096,
            2048,
        ),
        (
            "out",
            &w.layers[0].gdn.as_ref().unwrap().out_proj,
            2048,
            2048,
            4096,
        ),
        ("shared_down", &w.layers[0].moe.shared_down, 2048, 2048, 512),
        ("shared_gate", &w.layers[0].moe.shared_gate, 512, 512, 2048),
        ("hyper_down", &w.layers[0].attn_hc.down, 260, 320, 8192),
        ("hyper_up", &w.layers[0].attn_hc.up, 8192, 8192, 256),
        (
            "attn_q",
            &w.layers[3].attn.as_ref().unwrap().q,
            8192,
            8192,
            2048,
        ),
        (
            "attn_o",
            &w.layers[3].attn.as_ref().unwrap().o,
            2048,
            2048,
            4096,
        ),
        ("lm_head", &w.lm_head, 248320, 248320, 2048),
    ];
    let batch = 8usize;
    for (name, t, n, ld, k) in cases {
        let mut x = dev.allocate(batch * k * 4 + 4096)?;
        x.as_mut_slice().fill(0);
        let table = dev.allocate(k * 8 * 4 + 4096)?;
        let sums = dev.allocate(((k / 16) * 8 + (k / 32) * 8) * 4 * 4 + 4096)?;
        let y = dev.allocate(batch * ld * 4)?;
        let partial = dev.allocate(64 * ld * 8 * 4)?;
        let mut counters = dev.allocate(4096 * 4)?;
        counters.as_mut_slice().fill(0);
        let tiles64 = t.tiled_rows / 64;
        let plane = t.tiled.as_ref().unwrap();
        let meta = t.tiled_meta.as_ref().unwrap();
        let p = [k as u32, k as u32, 0u32, batch as u32];
        let pbytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
        let grid_x2 = tiles64.div_ceil(2);
        let splits8 = tiled_splits(tiles64, k);
        let splits_x2 = tiled_splits(grid_x2, k);
        let p8 = [
            k as u32,
            batch as u32,
            ld as u32,
            splits8 as u32,
            tiles64 as u32,
            0u32,
        ];
        let b8: Vec<u8> = p8.iter().flat_map(|v| v.to_le_bytes()).collect();
        let px = [
            k as u32,
            batch as u32,
            ld as u32,
            splits_x2 as u32,
            tiles64 as u32,
        ];
        let bx: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
        print!("{name:12} t={tiles64} s8={splits8} sx={splits_x2}");
        for (label, pipe, grid, splits, bytes, z) in [
            ("r8", &r8, tiles64, splits8, &b8, 1usize),
            ("x2", &x2, grid_x2, splits_x2, &bx, 1usize),
        ] {
            let reps = 10usize;
            let cb = q.command_buffer()?;
            {
                let e = cb.compute()?;
                e.set_pipeline(&prep);
                e.set_buffer(&x, 0, 0)?;
                e.set_buffer(&table, 0, 1)?;
                e.set_buffer(&sums, 0, 2)?;
                e.set_bytes(&pbytes, 3)?;
                e.dispatch([k.div_ceil(32), 1, 1], [128, 1, 1]);
                for _ in 0..reps {
                    e.set_pipeline(pipe);
                    e.set_buffer(&table, 0, 0)?;
                    e.set_buffer(&sums, 0, 1)?;
                    e.set_buffer(plane, 0, 2)?;
                    e.set_buffer(meta, 0, 3)?;
                    e.set_buffer(&y, 0, 4)?;
                    e.set_buffer(&partial, 0, 5)?;
                    e.set_buffer(&counters, 0, 6)?;
                    e.set_bytes(bytes, 7)?;
                    e.dispatch([grid, splits, z], [128, 1, 1]);
                }
            }
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            print!(" {label}={:.3}", cb.gpu_seconds() * 1e3 / reps as f64);
        }
        if tiles64 <= 8 {
            for sp in [8usize, 16, 32, 64] {
                if (k / 32) % (2 * sp) != 0 {
                    continue;
                }
                let pv = [
                    k as u32,
                    batch as u32,
                    ld as u32,
                    sp as u32,
                    tiles64 as u32,
                    0u32,
                ];
                let bv: Vec<u8> = pv.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut c2 = dev.allocate(4096 * 4)?;
                c2.as_mut_slice().fill(0);
                let cb = q.command_buffer()?;
                {
                    let e = cb.compute()?;
                    for _ in 0..10 {
                        e.set_pipeline(&r8);
                        e.set_buffer(&table, 0, 0)?;
                        e.set_buffer(&sums, 0, 1)?;
                        e.set_buffer(plane, 0, 2)?;
                        e.set_buffer(meta, 0, 3)?;
                        e.set_buffer(&y, 0, 4)?;
                        e.set_buffer(&partial, 0, 5)?;
                        e.set_buffer(&c2, 0, 6)?;
                        e.set_bytes(&bv, 7)?;
                        e.dispatch([tiles64, sp, 1], [128, 1, 1]);
                    }
                }
                cb.commit();
                cb.wait_until_completed();
                cb.check()?;
                print!(" sp{sp}={:.3}", cb.gpu_seconds() * 1e3 / 10.0);
            }
        }
        println!();
    }
    Ok(())
}
