use oxide_ops::quant_kernels::shader_library;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let pipes = [
        ("old", dev.cached_pipeline(&lib, "q4_gdn_scan_chunk")?),
        ("stage4", dev.cached_pipeline(&lib, "q4_gdn_scan_chunk4")?),
    ];
    let rows = 4096usize;
    let key_row = 2048usize;
    let conv_dim = 8192usize;
    let value_dim = 128usize;
    let value_heads = 32usize;
    let beta_stride = 64usize;
    let chunk = 32usize;
    let qb = dev.allocate(rows * key_row * 4)?;
    let k = dev.allocate(rows * key_row * 4)?;
    let v = dev.allocate(rows * conv_dim * 4)?;
    let mut den = dev.allocate(rows * beta_stride * 4)?;
    let mut decay = dev.allocate(rows * beta_stride * 4)?;
    for i in 0..rows * beta_stride {
        den.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        decay.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&0.9f32.to_le_bytes());
    }
    let state = dev.allocate(value_heads * 128 * value_dim * 4)?;
    let out = dev.allocate(rows * value_heads * value_dim * 4)?;
    let mut count = dev.allocate(4)?;
    count.as_mut_slice()[..4].copy_from_slice(&(rows as u32).to_le_bytes());
    let p = [
        key_row as u32,
        value_dim as u32,
        2u32,
        0u32,
        conv_dim as u32,
        value_heads as u32,
        beta_stride as u32,
        chunk as u32,
    ];
    let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
    let q = dev.cached_queue()?;
    let reps = 30usize;
    for (name, pipe) in &pipes {
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(pipe);
                e.set_buffer(&qb, 0, 0)?;
                e.set_buffer(&k, 0, 1)?;
                e.set_buffer(&v, 0, 2)?;
                e.set_buffer(&den, 0, 4)?;
                e.set_buffer(&decay, 0, 5)?;
                e.set_buffer(&state, 0, 7)?;
                e.set_buffer(&out, 0, 8)?;
                e.set_bytes(&bytes, 9)?;
                e.set_buffer(&count, 0, 10)?;
                if *name == "old" {
                    e.dispatch([value_heads * (value_dim / chunk), 1, 1], [128, 1, 1]);
                } else {
                    e.dispatch([value_heads * (value_dim / 32), 1, 1], [128, 1, 1]);
                }
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        println!("gdn {name} scan 30 layers {:.2}ms", cb.gpu_seconds() * 1e3);
    }

    Ok(())
}
