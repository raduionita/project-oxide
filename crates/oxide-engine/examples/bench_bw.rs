use oxide_ops::quant_kernels::shader_library;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = oxide_metal::Device::system_default()?;
    let lib = shader_library(&device)?;
    let pipe = device.cached_pipeline(&lib, "bw_read")?;
    let n_floats = 512usize << 20; // 2 GiB
    let buf = device.allocate(n_floats * 4)?;
    let sink = device.allocate(65536 * 4)?;
    let q = device.cached_queue()?;
    for &tgs in &[128usize, 256, 512, 1024, 2048] {
        let p = [(n_floats / 4) as u32, tgs as u32];
        let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut gpu = 0.0;
        let mut wall = 0.0;
        for rep in 0..5 {
            let cb = q.command_buffer()?;
            {
                let e = cb.compute()?;
                e.set_pipeline(&pipe);
                e.set_buffer(&buf, 0, 0)?;
                e.set_buffer(&sink, 0, 1)?;
                e.set_bytes(&bytes, 2)?;
                e.dispatch([tgs, 1, 1], [256, 1, 1]);
            }
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            if rep >= 1 {
                wall += t0.elapsed().as_secs_f64();
                gpu += cb.gpu_seconds();
            }
        }
        let bytes_read = (n_floats * 4) as f64;
        println!(
            "tgs={tgs} gpu {:.3}ms {:.1} GB/s wall {:.3}ms {:.1} GB/s",
            gpu / 4.0 * 1e3,
            bytes_read / (gpu / 4.0) / 1e9,
            wall / 4.0 * 1e3,
            bytes_read / (wall / 4.0) / 1e9
        );
    }
    Ok(())
}
