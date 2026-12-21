use oxide_metal::{Buffer, Device};
use oxide_ops::quant_kernels::{GpuAffine, shader_library};

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    let mut b = device.allocate(bytes.len().max(16)).unwrap();
    b.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    b
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::system_default()?;
    let (rows, cols) = (64usize, 512usize);
    let mut state = 12345u32;
    let mut rnd = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) & 0xFFFF
    };
    let mut packed = vec![0u8; rows * cols / 2];
    for b in &mut packed {
        *b = (rnd() & 0xFF) as u8;
    }
    let mut scales = vec![0u8; rows * (cols / 64) * 2];
    let mut biases = vec![0u8; rows * (cols / 64) * 2];
    let mut sc_v = vec![0.0f32; rows * cols / 64];
    let mut bi_v = vec![0.0f32; rows * cols / 64];
    let mut code_v = vec![0u32; rows * cols];
    for r in 0..rows {
        for g in 0..cols / 64 {
            let s = 0.01f32 * (1.0 + (rnd() % 8) as f32);
            let bi = -0.05f32 + 0.01 * (rnd() % 10) as f32;
            let idx = r * (cols / 64) + g;
            // bf16 bits of s and bi, decoded back for the reference
            let sb = (s.to_bits() >> 16) as u16;
            let bb = (bi.to_bits() >> 16) as u16;
            sc_v[idx] = f32::from_bits((sb as u32) << 16);
            bi_v[idx] = f32::from_bits((bb as u32) << 16);
            scales[idx * 2..idx * 2 + 2].copy_from_slice(&sb.to_le_bytes());
            biases[idx * 2..idx * 2 + 2].copy_from_slice(&bb.to_le_bytes());
        }
        for k in 0..cols {
            let byte = r * (cols / 2) + k / 2;
            let nib = if k % 2 == 0 {
                packed[byte] & 15
            } else {
                packed[byte] >> 4
            };
            code_v[r * cols + k] = nib as u32;
        }
    }
    let x: Vec<f32> = (0..8 * cols)
        .map(|_| ((rnd() as f32) / 65536.0 - 0.5) * 2.0)
        .collect();
    let mut want = vec![0.0f32; 8 * rows];
    for r in 0..rows {
        for m in 0..8 {
            let mut acc = 0.0f32;
            for k in 0..cols {
                let g = r * (cols / 64) + k / 64;
                let w = sc_v[g] * code_v[r * cols + k] as f32 + bi_v[g];
                acc += w * x[m * cols + k];
            }
            want[m * rows + r] = acc;
        }
    }
    let affine = GpuAffine::view(
        4,
        64,
        rows,
        cols,
        &upload(&device, &packed),
        0,
        &upload(&device, &scales),
        0,
        &upload(&device, &biases),
        0,
    )
    .with_bf16_sides();
    let tiled = affine.with_tiled(&device)?;
    let lib = shader_library(&device)?;
    let prep = device.cached_pipeline(&lib, "dense_prepare16")?;
    let gemm = device.cached_pipeline(&lib, "dense_gemm_r8")?;
    let xb = upload(
        &device,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    );
    let table = device.allocate(cols * 8 * 4 + 1024)?;
    let sums = device.allocate((cols * 8 / 16 + cols * 8 / 32) * 4 + 1024)?;
    let out = device.allocate(8 * rows * 4)?;
    let partials = device.allocate(64 * 8 * rows * 4)?;
    let mut counters = device.allocate(512 * 4)?;
    counters.as_mut_slice().fill(0);
    let q = device.cached_queue()?;
    {
        let cb = q.command_buffer()?;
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
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
    }
    for splits in [1usize, 2] {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            e.set_pipeline(&gemm);
            e.set_buffer(&table, 0, 0)?;
            e.set_buffer(&sums, 0, 1)?;
            e.set_buffer(tiled.tiled.as_ref().unwrap(), 0, 2)?;
            e.set_buffer(tiled.tiled_meta.as_ref().unwrap(), 0, 3)?;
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
