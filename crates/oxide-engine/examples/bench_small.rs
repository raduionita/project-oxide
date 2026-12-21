use oxide_engine::qwen4::Qwen4Weights;
use oxide_ops::quant_kernels::shader_library;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let w = Qwen4Weights::load(Path::new(&dir))?;
    let dev = &w.device;
    let lib = shader_library(dev)?;
    let q = dev.cached_queue()?;
    let small = dev.cached_pipeline(&lib, "gemm_q4_small")?;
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
        ("lm_head", &w.lm_head, 248320, 248320, 2048),
    ];
    for batch in [8usize, 16] {
        println!("batch {batch}");
        for (name, t, n, ld, k) in &cases {
            let n = *n;
            let ld = *ld;
            let k = *k;
            let batch = batch;
            let x = dev.allocate(batch * k * 4)?;
            let y = dev.allocate(batch * ld * 4)?;
            let partial = dev.allocate(batch * ld * 64 * 4)?;
            let tile = n.div_ceil(64).max(1);
            for slices in [1usize, 2, 4, 8, 16] {
                let span = if slices > 1 {
                    k.div_ceil(slices * 32) * 32
                } else {
                    0
                };
                let stride = batch * ld;
                let p = [
                    k as u32,
                    n as u32,
                    batch as u32,
                    ld as u32,
                    k as u32,
                    span as u32,
                    if slices > 1 { stride as u32 } else { 0 },
                ];
                let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
                let reps = 10usize;
                let cb = q.command_buffer()?;
                {
                    let e = cb.compute()?;
                    for _ in 0..reps {
                        e.set_pipeline(&small);
                        e.set_buffer(&x, 0, 0)?;
                        e.set_buffer(&t.packed, 0, 1)?;
                        e.set_buffer(&t.scales, 0, 2)?;
                        e.set_buffer(&t.biases, 0, 3)?;
                        e.set_buffer(&y, 0, 4)?;
                        e.set_bytes(&bytes, 5)?;
                        e.set_threadgroup_memory(8192, 0);
                        e.dispatch([tile, 1, slices], [64, 1, 1]);
                    }
                }
                cb.commit();
                cb.wait_until_completed();
                cb.check()?;
                let ms = cb.gpu_seconds() * 1e3 / reps as f64;
                print!(" s{slices}={ms:.3}");
                let _ = &partial;
            }
            println!("  {name}");
        }
    }
    Ok(())
}
