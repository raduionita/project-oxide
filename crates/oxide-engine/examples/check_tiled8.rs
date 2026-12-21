use oxide_metal::Device;
use oxide_ops::quant_kernels::{GpuAffine, shader_library};
use oxide_quant::affine::Affine;

fn upload(device: &Device, bytes: &[u8]) -> oxide_metal::Buffer {
    let mut b = device.allocate(bytes.len().max(16)).unwrap();
    b.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    b
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::system_default()?;
    let (rows, cols) = (64usize, 512usize);
    let mut state = 7u32;
    let mut rnd = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) & 0xFFFF
    };
    let vals: Vec<f32> = (0..rows * cols)
        .map(|_| ((rnd() as f32) / 65536.0 - 0.5) * 2.0)
        .collect();
    let scheme = Affine::new(8, 64)?;
    let q = scheme.quantize(&vals)?;
    let deq = scheme.dequantize(&q)?;
    let x: Vec<f32> = (0..8 * cols)
        .map(|_| ((rnd() as f32) / 65536.0 - 0.5) * 2.0)
        .collect();
    let mut want = vec![0.0f32; 8 * rows];
    for r in 0..rows {
        for m in 0..8 {
            let mut acc = 0.0f32;
            for k in 0..cols {
                acc += deq[r * cols + k] * x[m * cols + k];
            }
            want[m * rows + r] = acc;
        }
    }
    let affine = GpuAffine::upload(&device, &q, rows, cols)?.with_tiled8(&device)?;
    let lib = shader_library(&device)?;
    let prep = device.cached_pipeline(&lib, "dense_prepare16")?;
    let gemm = device.cached_pipeline(&lib, "dense_gemm_r8_q8")?;
    let xb = upload(
        &device,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    );
    let table = device.allocate(cols * 8 * 4 + 1024)?;
    let sums = device.allocate((cols * 8 / 16 + cols * 8 / 32) * 4 + 1024)?;
    let out = device.allocate(8 * rows * 4)?;
    let partials = device.allocate(1 << 20)?;
    let mut counters = device.allocate(512 * 4)?;
    counters.as_mut_slice().fill(0);
    let queue = device.cached_queue()?;
    for splits in [1usize, 2] {
        let cb = queue.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&prep);
            e.set_buffer(&xb, 0, 0)?;
            e.set_buffer(&table, 0, 1)?;
            e.set_buffer(&sums, 0, 2)?;
            let p = [cols as u32, cols as u32, 0u32, 8u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 3)?;
            e.dispatch([cols.div_ceil(32), 1, 1], [128, 1, 1]);
            e.set_pipeline(&gemm);
            e.set_buffer(&table, 0, 0)?;
            e.set_buffer(&sums, 0, 1)?;
            e.set_buffer(affine.tiled.as_ref().unwrap(), 0, 2)?;
            e.set_buffer(affine.tiled_meta.as_ref().unwrap(), 0, 3)?;
            e.set_buffer(&out, 0, 4)?;
            e.set_buffer(&partials, 0, 5)?;
            e.set_buffer(&counters, 0, 6)?;
            let p = [cols as u32, 8u32, rows as u32, splits as u32, 1u32, 0u32];
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            e.set_bytes(&bytes, 7)?;
            e.dispatch([1, splits, 1], [128, 1, 1]);
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let got: Vec<f32> = out.as_slice()[..8 * rows * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut max = 0.0f32;
        let mut at = (0, 0);
        for m in 0..8 {
            for r in 0..rows {
                let d = (got[m * rows + r] - want[m * rows + r]).abs();
                if d > max {
                    max = d;
                    at = (m, r);
                }
            }
        }
        println!(
            "splits {splits} max diff {max} at {at:?} got {} want {}",
            got[at.0 * rows + at.1],
            want[at.0 * rows + at.1]
        );
    }
    Ok(())
}
