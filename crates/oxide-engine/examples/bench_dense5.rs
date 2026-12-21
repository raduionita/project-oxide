use oxide_engine::qwen4::Qwen4Weights;
use oxide_metal::Device;
use oxide_ops::quant_kernels::{GpuAffine, shader_library};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let device: &Device = &w.device;
    let lib = shader_library(device)?;
    let prep_f = device.cached_pipeline(&lib, "dense_prepare16")?;
    let prep_b = device.cached_pipeline(&lib, "dense_prepare16_bf")?;
    let r_f = device.cached_pipeline(&lib, "dense_gemm_r8")?;
    let r_b = device.cached_pipeline(&lib, "dense_gemm_r8_bf")?;
    let table_f = device.allocate(10240 * 8 * 4 + 1024)?;
    let table_b = device.allocate(10240 * 8 * 2 + 1024)?;
    let sums = device.allocate((10240 / 16 * 8 + 10240 / 32 * 8) * 4 + 1024)?;
    let partials = device.allocate(16 * 8 * 8192 * 4 + 1024)?;
    let mut counters = device.allocate(512 * 4)?;
    counters.as_mut_slice().fill(0);
    let mut input = device.allocate(8192 * 8 * 4)?;
    input.as_mut_slice().fill(0);
    let out = device.allocate(8 * 248320 * 4)?;
    let q = device.cached_queue()?;
    let cases: Vec<(&str, &GpuAffine, usize, usize, usize)> = vec![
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
        ("lm_head", &w.lm_head, 248320, 248320, 2048),
    ];
    for (name, t, n, ld, k) in cases {
        let grid = t.tiled_rows / 64;
        let plane = t.tiled.as_ref().unwrap();
        let meta = t.tiled_meta.as_ref().unwrap();
        print!("{name:12} grid={grid:4} ");
        for (kind, prep, gemm, table) in [
            ("f", &prep_f, &r_f, &table_f),
            ("b", &prep_b, &r_b, &table_b),
        ] {
            let cb = q.command_buffer()?;
            {
                let e = cb.compute()?;
                e.set_pipeline(prep);
                e.set_buffer(&input, 0, 0)?;
                e.set_buffer(table, 0, 1)?;
                e.set_buffer(&sums, 0, 2)?;
                let p = [k as u32, k as u32, 0u32, 8u32];
                let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
                e.set_bytes(&bytes, 3)?;
                e.dispatch([k.div_ceil(32), 1, 1], [128, 1, 1]);
            }
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            for splits in [1usize, 2, 4, 8, 16] {
                let reps = 10usize;
                let cb = q.command_buffer()?;
                {
                    let e = cb.compute()?;
                    for _ in 0..reps {
                        let cs = counters.clone();
                        e.set_pipeline(gemm);
                        e.set_buffer(table, 0, 0)?;
                        e.set_buffer(&sums, 0, 1)?;
                        e.set_buffer(plane, 0, 2)?;
                        e.set_buffer(meta, 0, 3)?;
                        e.set_buffer(&out, 0, 4)?;
                        e.set_buffer(&partials, 0, 5)?;
                        e.set_buffer(&cs, 0, 6)?;
                        let p = [k as u32, 8u32, ld as u32, splits as u32, grid as u32, 0u32];
                        let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
                        e.set_bytes(&bytes, 7)?;
                        e.dispatch([grid, splits, 1], [128, 1, 1]);
                    }
                }
                cb.commit();
                cb.wait_until_completed();
                cb.check()?;
                let ms = cb.gpu_seconds() * 1e3 / reps as f64;
                print!(" {kind}s{splits}={ms:.3}");
            }
        }
        println!();
    }
    Ok(())
}
