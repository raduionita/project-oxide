use oxide_engine::qwen4::Qwen4Weights;
use oxide_metal::Device;
use oxide_ops::quant_kernels::{GpuAffine, shader_library};
use std::path::Path;

fn upload(device: &Device, bytes: &[u8]) -> oxide_metal::Buffer {
    let mut b = device.allocate(bytes.len().max(16)).unwrap();
    b.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    b
}

fn splits_for(grid: usize, cols: usize) -> usize {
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
    let device: &Device = &w.device;
    let lib = shader_library(device)?;
    let prep = device.cached_pipeline(&lib, "dense_prepare16")?;
    let k16 = device.cached_pipeline(&lib, "dense_gemm_r8")?;
    let k8 = device.cached_pipeline(&lib, "dense_gemm_r8_n8")?;
    let table = device.allocate(10240 * 8 * 4 + 1024)?;
    let sums = device.allocate((10240 / 16 * 8 + 10240 / 32 * 8) * 4 + 1024)?;
    let partials = device.allocate(1 << 22)?;
    let mut counters = device.allocate(1024 * 4)?;
    counters.as_mut_slice().fill(0);
    let mut state = 99u32;
    let mut rnd = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 8) as f32 / 65536.0 - 0.5) * 1.0
    };
    let input: Vec<f32> = (0..10240 * 8).map(|_| rnd()).collect();
    let xb = upload(
        device,
        &input
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let out16 = device.allocate(8 * 248320 * 4)?;
    let out8 = device.allocate(8 * 248320 * 4)?;
    let q = device.cached_queue()?;
    let cases: Vec<(&str, &GpuAffine, usize, usize, usize, usize)> = vec![
        (
            "gdn.out",
            &w.layers[0].gdn.as_ref().unwrap().out_proj,
            4096,
            2048,
            2048,
            2048,
        ),
        (
            "attn.idx",
            &w.layers[3]
                .attn
                .as_ref()
                .unwrap()
                .indexer
                .as_ref()
                .unwrap()
                .index_qk,
            2048,
            640,
            640,
            640,
        ),
        ("hyper_down", &w.layers[0].attn_hc.down, 8192, 260, 320, 320),
        (
            "shared_down",
            &w.layers[0].moe.shared_down,
            512,
            2048,
            2048,
            2048,
        ),
        ("hyper_up", &w.layers[0].attn_hc.up, 256, 8192, 8192, 8192),
        ("lm_head", &w.lm_head, 2048, 248320, 248320, 248320),
    ];
    for (name, t, k, n, ld, out_rows) in cases {
        // prepare
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&prep);
            e.set_buffer(&xb, 0, 0)?;
            e.set_buffer(&table, 0, 1)?;
            e.set_buffer(&sums, 0, 2)?;
            let p = [k as u32, k as u32, 0u32, 8u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 3)?;
            e.dispatch([k.div_ceil(32), 1, 1], [128, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let g16 = t.tiled_rows / 64;
        let s16 = splits_for(g16, k);
        let g8 = t.tiled_rows / 32;
        let s8 = splits_for(g8, k);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&k16);
            e.set_buffer(&table, 0, 0)?;
            e.set_buffer(&sums, 0, 1)?;
            e.set_buffer(t.tiled.as_ref().unwrap(), 0, 2)?;
            e.set_buffer(t.tiled_meta.as_ref().unwrap(), 0, 3)?;
            e.set_buffer(&out16, 0, 4)?;
            e.set_buffer(&partials, 0, 5)?;
            e.set_buffer(&counters, 0, 6)?;
            let p = [k as u32, 8u32, ld as u32, s16 as u32, g16 as u32, 0u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 7)?;
            e.dispatch([g16, s16, 1], [128, 1, 1]);
            e.set_pipeline(&k8);
            e.set_buffer(&table, 0, 0)?;
            e.set_buffer(&sums, 0, 1)?;
            e.set_buffer(t.tiled.as_ref().unwrap(), 0, 2)?;
            e.set_buffer(t.tiled_meta.as_ref().unwrap(), 0, 3)?;
            e.set_buffer(&out8, 0, 4)?;
            e.set_buffer(&partials, 0, 5)?;
            e.set_buffer(&counters, 0, 6)?;
            let p = [k as u32, 8u32, ld as u32, s8 as u32, g8 as u32, 0u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 7)?;
            e.dispatch([g8, s8, 1], [128, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let a = out16.as_slice();
        let b = out8.as_slice();
        let len = 8 * out_rows * 4;
        let mut max = 0.0f32;
        let mut at = 0usize;
        for i in (0..len).step_by(4) {
            let x = f32::from_le_bytes([a[i], a[i + 1], a[i + 2], a[i + 3]]);
            let y = f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
            let d = (x - y).abs();
            if d > max {
                max = d;
                at = i / 4;
            }
        }
        println!(
            "{name:12} g16={g16} s16={s16} g8={g8} s8={s8} max {max} at row {} col {}",
            at / ld,
            at % ld
        );
    }
    Ok(())
}
