use oxide_ops::quant_kernels::shader_library;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let pipe = dev.cached_pipeline(&lib, "moe_gather_half")?;
    let rows = 502usize;
    let cols = 2048usize;
    let top_k = 8usize;
    let src = dev.allocate(rows * cols * 2)?;
    let dst = dev.allocate(12888 * cols * 2)?;
    let mut slot = dev.allocate(rows * top_k * 4)?;
    let bs = slot.as_mut_slice();
    for i in 0..rows * top_k {
        let v = (i * 17) % (12888) as usize;
        bs[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_le_bytes());
    }
    let q = dev.cached_queue()?;
    let p = [cols as u32, top_k as u32, rows as u32];
    let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cb = q.command_buffer()?;
    {
        let e = cb.compute()?;
        for _ in 0..40 {
            e.set_pipeline(&pipe);
            e.set_buffer(&src, 0, 0)?;
            e.set_buffer(&slot, 0, 1)?;
            e.set_buffer(&dst, 0, 2)?;
            e.set_bytes(&bytes, 3)?;
            e.dispatch([rows * 2, 1, 1], [256, 1, 1]);
        }
    }
    let t = std::time::Instant::now();
    cb.commit();
    cb.wait_until_completed();
    cb.check()?;
    println!(
        "gather40 gpu={:.2}ms wall={:.2}ms",
        cb.gpu_seconds() * 1e3,
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
