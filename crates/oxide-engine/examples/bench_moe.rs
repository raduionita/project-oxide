use oxide_ops::quant_kernels::shader_library;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let pipe = dev.cached_pipeline(&lib, "moe_gather_q4_mpp")?;
    let experts = 256usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let group = 64usize;
    let top_k = 8usize;
    let rows = 4096usize;
    let routes = rows * top_k;
    let pad = 64usize;
    let mut counts = vec![0u32; experts];
    let mut seed = 123456789u64;
    for _ in 0..routes {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let e = ((seed >> 33) as usize) % experts;
        counts[e] += 1;
    }
    let mut padded = vec![0u32; experts + 1];
    let mut cursor = 0u32;
    for e in 0..experts {
        padded[e] = cursor;
        let own = ((counts[e] + pad as u32 - 1) / pad as u32) * pad as u32;
        cursor += own;
    }
    padded[experts] = cursor;
    let total_rows = cursor as usize;
    println!(
        "routes={routes} padded={total_rows} tiles={}",
        cursor / pad as u32
    );
    let max_rows = total_rows + pad;
    // Biggest projection shape (gate/up: 512 cols of hidden; down: 2048 cols of inter).
    let w_rows = experts * inter;
    let packed = dev.allocate(w_rows * hidden / 2)?;
    let scales = dev.allocate(w_rows * (hidden / group) * 2)?;
    let biases = dev.allocate(w_rows * (hidden / group) * 2)?;
    let x_hidden = dev.allocate(max_rows * hidden * 2)?;
    let x_inter = dev.allocate(max_rows * inter * 2)?;
    let y_inter = dev.allocate(max_rows * inter * 4)?;
    let y_inter_h = dev.allocate(max_rows * inter * 2)?;
    let y_hidden = dev.allocate(max_rows * hidden * 4)?;
    let w_half = dev.allocate(experts * inter * hidden * 2)?;
    let mut counts_b = dev.allocate(experts * 4)?;
    let mut padded_b = dev.allocate((experts + 1) * 4)?;
    for (i, v) in counts.iter().enumerate() {
        counts_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in padded.iter().enumerate() {
        padded_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut tiles = Vec::new();
    for e in 0..experts {
        let mine = (counts[e] as usize).div_ceil(pad);
        for k in 0..mine {
            tiles.push(e as u32 | ((k * pad) as u32) << 8);
        }
    }
    let max_tiles = routes / pad + experts;
    let mut tiles_b = dev.allocate(max_tiles.max(tiles.len()) * 4)?;
    for (i, v) in tiles.iter().enumerate() {
        tiles_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut args_b = dev.allocate(64)?;
    let mut args = [0u32; 16];
    args[11] = tiles.len() as u32;
    for (i, v) in args.iter().enumerate() {
        args_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut params = dev.allocate(64)?;
    let set_p = |buf: &mut oxide_metal::Buffer, vals: &[u32]| {
        for (i, v) in vals.iter().enumerate() {
            buf.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    };
    let q = dev.cached_queue()?;
    let run = |name: &str,
               vals: [u32; 5],
               x: &oxide_metal::Buffer,
               x_cols: usize,
               out_rows: usize,
               y: &oxide_metal::Buffer,
               yh: &oxide_metal::Buffer,
               reps: usize,
               mode: u32|
     -> Result<f64, Box<dyn std::error::Error>> {
        let mut params = dev.allocate(64)?;
        set_p(&mut params, &vals);
        let pipe2 = dev.cached_pipeline(&lib, "moe_gather_q4_mpp")?;
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&pipe2);
                e.set_buffer(&packed, 0, 0)?;
                e.set_buffer(&scales, 0, 1)?;
                e.set_buffer(&biases, 0, 2)?;
                e.set_buffer(x, 0, 3)?;
                e.set_buffer(y, 0, 4)?;
                e.set_buffer(yh, 0, 5)?;
                e.set_buffer(&y_inter, 0, 6)?;
                e.set_buffer(&counts_b, 0, 7)?;
                e.set_buffer(&padded_b, 0, 8)?;
                e.set_buffer(&counts_b, 0, 9)?;
                e.set_bytes(&params.as_slice()[..24], 10)?;
                e.set_buffer(&tiles_b, 0, 11)?;
                e.set_buffer(&args_b, 0, 12)?;
                e.set_threadgroup_memory(16384, 0);
                e.dispatch([out_rows.div_ceil(128), max_tiles, 1], [256, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let ms = cb.gpu_seconds() * 1e3 / reps as f64;
        println!("{mode} {name} {ms:.3}ms");
        let _ = (x_cols, mode);
        Ok(ms)
    };
    // Bindings differ: use gate buffer positions carefully below.
    let _ = run;
    // Gate: p=[cols, group, out_rows, mode, z], x=hidden, y=gate
    let bench = |mode: u32,
                 cols: usize,
                 out_rows: usize,
                 x: &oxide_metal::Buffer,
                 y: &oxide_metal::Buffer,
                 yh: &oxide_metal::Buffer,
                 reps: usize|
     -> Result<f64, Box<dyn std::error::Error>> {
        let p = [cols as u32, group as u32, out_rows as u32, mode, 2u32];
        let mut params = dev.allocate(64)?;
        set_p(&mut params, &p);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&pipe);
                e.set_buffer(&packed, 0, 0)?;
                e.set_buffer(&scales, 0, 1)?;
                e.set_buffer(&biases, 0, 2)?;
                e.set_buffer(x, 0, 3)?;
                e.set_buffer(y, 0, 4)?;
                e.set_buffer(yh, 0, 5)?;
                e.set_buffer(&y_inter, 0, 6)?;
                e.set_buffer(&y_inter, 0, 7)?;
                e.set_buffer(&padded_b, 0, 8)?;
                e.set_buffer(&counts_b, 0, 9)?;
                e.set_bytes(&params.as_slice()[..24], 10)?;
                e.set_buffer(&tiles_b, 0, 11)?;
                e.set_buffer(&args_b, 0, 12)?;
                e.set_threadgroup_memory(16384, 0);
                e.dispatch([out_rows.div_ceil(128), max_tiles, 1], [256, 1, 1]);
            }
        }
        let t = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let ms = cb.gpu_seconds() * 1e3 / reps as f64;
        println!(
            "mode {mode} cols {cols} out {out_rows} {ms:.3}ms wall {:.3}ms",
            t.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
        Ok(ms)
    };
    let g = bench(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let u = bench(1, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let d = bench(2, inter, hidden, &x_inter, &y_hidden, &y_inter_h, 10)?;
    let gs = bench(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 100)?;
    let _ = gs;
    println!(
        "layer {:.3}ms 40 layers {:.1}ms",
        g + u + d,
        (g + u + d) * 40.0
    );
    let _ = y_inter_h;
    // 32-row worklist variant
    let mut padded32 = vec![0u32; experts + 1];
    let mut cursor32 = 0u32;
    for e in 0..experts {
        padded32[e] = cursor32;
        cursor32 += ((counts[e] + 31) / 32) * 32;
    }
    padded32[experts] = cursor32;
    let mut tiles32 = Vec::new();
    for e in 0..experts {
        let mine = (counts[e] as usize).div_ceil(32);
        for k in 0..mine {
            tiles32.push(e as u32 | ((k * 32) as u32) << 8);
        }
    }
    let max_tiles32 = routes / 32 + experts;
    let mut padded_b32 = dev.allocate((experts + 1) * 4)?;
    for (i, v) in padded32.iter().enumerate() {
        padded_b32.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut tiles_b32 = dev.allocate(max_tiles32 * 4)?;
    for (i, v) in tiles32.iter().enumerate() {
        tiles_b32.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut args_b32 = dev.allocate(64)?;
    let mut args32 = [0u32; 16];
    args32[11] = tiles32.len() as u32;
    for (i, v) in args32.iter().enumerate() {
        args_b32.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let pipe32 = dev.cached_pipeline(&lib, "moe_gather_q4_mpp32")?;
    let bench32 = |mode: u32,
                   cols: usize,
                   out_rows: usize,
                   x: &oxide_metal::Buffer,
                   y: &oxide_metal::Buffer,
                   yh: &oxide_metal::Buffer,
                   reps: usize|
     -> Result<f64, Box<dyn std::error::Error>> {
        let p = [cols as u32, group as u32, out_rows as u32, mode];
        let mut params = dev.allocate(32)?;
        set_p(&mut params, &p);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&pipe32);
                e.set_buffer(&packed, 0, 0)?;
                e.set_buffer(&scales, 0, 1)?;
                e.set_buffer(&biases, 0, 2)?;
                e.set_buffer(x, 0, 3)?;
                e.set_buffer(y, 0, 4)?;
                e.set_buffer(yh, 0, 5)?;
                e.set_buffer(&y_inter, 0, 6)?;
                e.set_buffer(&y_inter, 0, 7)?;
                e.set_buffer(&padded_b32, 0, 8)?;
                e.set_buffer(&counts_b, 0, 9)?;
                e.set_bytes(&params.as_slice()[..16], 10)?;
                e.set_buffer(&tiles_b32, 0, 11)?;
                e.set_buffer(&args_b32, 0, 12)?;
                e.set_threadgroup_memory(16384, 0);
                e.dispatch([out_rows.div_ceil(128), max_tiles32, 1], [128, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        Ok(cb.gpu_seconds() * 1e3 / reps as f64)
    };
    let g32 = bench32(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let u32m = bench32(1, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let d32 = bench32(2, inter, hidden, &x_inter, &y_hidden, &y_inter_h, 10)?;
    println!(
        "mpp32 gate {g32:.3} up {u32m:.3} down {d32:.3} layer {:.3}ms 40 {:.1}ms",
        g32 + u32m + d32,
        (g32 + u32m + d32) * 40.0
    );
    let mut padded16 = vec![0u32; experts + 1];
    let mut cursor16 = 0u32;
    for e in 0..experts {
        padded16[e] = cursor16;
        cursor16 += ((counts[e] + 15) / 16) * 16;
    }
    padded16[experts] = cursor16;
    let mut tiles16 = Vec::new();
    for e in 0..experts {
        let mine = (counts[e] as usize).div_ceil(16);
        for k in 0..mine {
            tiles16.push(e as u32 | ((k * 16) as u32) << 8);
        }
    }
    let max_tiles16 = routes / 16 + experts;
    let mut padded_b16 = dev.allocate((experts + 1) * 4)?;
    for (i, v) in padded16.iter().enumerate() {
        padded_b16.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut tiles_b16 = dev.allocate(max_tiles16 * 4)?;
    for (i, v) in tiles16.iter().enumerate() {
        tiles_b16.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut args_b16 = dev.allocate(64)?;
    let mut args16 = [0u32; 16];
    args16[11] = tiles16.len() as u32;
    for (i, v) in args16.iter().enumerate() {
        args_b16.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    println!(
        "pad16 padded={cursor16} tiles={} pad32 padded={} tiles={}",
        tiles16.len(),
        padded32[experts],
        tiles32.len()
    );
    let pipe16 = dev.cached_pipeline(&lib, "moe_gather_q4_mpp16")?;
    let bench16 = |mode: u32,
                   cols: usize,
                   out_rows: usize,
                   x: &oxide_metal::Buffer,
                   y: &oxide_metal::Buffer,
                   yh: &oxide_metal::Buffer,
                   reps: usize|
     -> Result<f64, Box<dyn std::error::Error>> {
        let p = [cols as u32, group as u32, out_rows as u32, mode];
        let mut params = dev.allocate(32)?;
        set_p(&mut params, &p);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&pipe16);
                e.set_buffer(&packed, 0, 0)?;
                e.set_buffer(&scales, 0, 1)?;
                e.set_buffer(&biases, 0, 2)?;
                e.set_buffer(x, 0, 3)?;
                e.set_buffer(y, 0, 4)?;
                e.set_buffer(yh, 0, 5)?;
                e.set_buffer(&y_inter, 0, 6)?;
                e.set_buffer(&y_inter, 0, 7)?;
                e.set_buffer(&padded_b16, 0, 8)?;
                e.set_buffer(&counts_b, 0, 9)?;
                e.set_bytes(&params.as_slice()[..16], 10)?;
                e.set_buffer(&tiles_b16, 0, 11)?;
                e.set_buffer(&args_b16, 0, 12)?;
                e.set_threadgroup_memory(16384, 0);
                e.dispatch([out_rows.div_ceil(128), max_tiles16, 1], [128, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        Ok(cb.gpu_seconds() * 1e3 / reps as f64)
    };
    let g16 = bench16(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let u16m = bench16(1, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let d16 = bench16(2, inter, hidden, &x_inter, &y_hidden, &y_inter_h, 10)?;
    println!(
        "mpp16 gate {g16:.3} up {u16m:.3} down {d16:.3} layer {:.3}ms 40 {:.1}ms",
        g16 + u16m + d16,
        (g16 + u16m + d16) * 40.0
    );
    let pipe64 = dev.cached_pipeline(&lib, "moe_gather_q4_mpp64")?;
    let bench64 = |mode: u32,
                   cols: usize,
                   out_rows: usize,
                   x: &oxide_metal::Buffer,
                   y: &oxide_metal::Buffer,
                   yh: &oxide_metal::Buffer,
                   reps: usize|
     -> Result<f64, Box<dyn std::error::Error>> {
        let p = [cols as u32, group as u32, out_rows as u32, mode];
        let mut params = dev.allocate(32)?;
        set_p(&mut params, &p);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&pipe64);
                e.set_buffer(&packed, 0, 0)?;
                e.set_buffer(&scales, 0, 1)?;
                e.set_buffer(&biases, 0, 2)?;
                e.set_buffer(x, 0, 3)?;
                e.set_buffer(y, 0, 4)?;
                e.set_buffer(yh, 0, 5)?;
                e.set_buffer(&y_inter, 0, 6)?;
                e.set_buffer(&y_inter, 0, 7)?;
                e.set_buffer(&padded_b, 0, 8)?;
                e.set_buffer(&counts_b, 0, 9)?;
                e.set_bytes(&params.as_slice()[..16], 10)?;
                e.set_buffer(&tiles_b, 0, 11)?;
                e.set_buffer(&args_b, 0, 12)?;
                e.set_threadgroup_memory(16384, 0);
                e.dispatch([out_rows.div_ceil(128), max_tiles, 1], [128, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        Ok(cb.gpu_seconds() * 1e3 / reps as f64)
    };
    let g64 = bench64(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let u64m = bench64(1, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let d64 = bench64(2, inter, hidden, &x_inter, &y_hidden, &y_inter_h, 10)?;
    println!(
        "mpp64 gate {g64:.3} up {u64m:.3} down {d64:.3} layer {:.3}ms 40 {:.1}ms",
        g64 + u64m + d64,
        (g64 + u64m + d64) * 40.0
    );
    // half-weight path
    let dq_pipe = dev.cached_pipeline(&lib, "moe_dequant_half")?;
    let tile_pipe = dev.cached_pipeline(&lib, "moe_tile_half")?;
    let mut dq_params = dev.allocate(32)?;
    let mut bench_dq =
        |cols: usize, total: usize, reps: usize| -> Result<f64, Box<dyn std::error::Error>> {
            set_p(
                &mut dq_params,
                &[cols as u32, group as u32, total as u32, 0],
            );
            let chunks = total * (cols / 32);
            let cb = q.command_buffer()?;
            {
                let e = cb.compute()?;
                for _ in 0..reps {
                    e.set_pipeline(&dq_pipe);
                    e.set_buffer(&packed, 0, 0)?;
                    e.set_buffer(&scales, 0, 1)?;
                    e.set_buffer(&biases, 0, 2)?;
                    e.set_buffer(&w_half, 0, 3)?;
                    e.set_bytes(&dq_params.as_slice()[..12], 4)?;
                    e.dispatch_threads([chunks.div_ceil(256) * 256, 1, 1], [256, 1, 1]);
                }
            }
            cb.commit();
            cb.wait_until_completed();
            cb.check()?;
            Ok(cb.gpu_seconds() * 1e3 / reps as f64)
        };
    let mut tile_params = dev.allocate(32)?;
    let mut bench_tile = |mode: u32,
                          cols: usize,
                          out_rows: usize,
                          x: &oxide_metal::Buffer,
                          y: &oxide_metal::Buffer,
                          yh: &oxide_metal::Buffer,
                          reps: usize|
     -> Result<f64, Box<dyn std::error::Error>> {
        set_p(&mut tile_params, &[cols as u32, out_rows as u32, mode, 0]);
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                e.set_pipeline(&tile_pipe);
                e.set_buffer(&w_half, 0, 0)?;
                e.set_buffer(x, 0, 1)?;
                e.set_buffer(y, 0, 2)?;
                e.set_buffer(yh, 0, 3)?;
                e.set_buffer(&y_inter, 0, 4)?;
                e.set_buffer(&y_inter, 0, 5)?;
                e.set_buffer(&padded_b, 0, 6)?;
                e.set_buffer(&counts_b, 0, 7)?;
                e.set_buffer(&tiles_b, 0, 8)?;
                e.set_buffer(&args_b, 0, 9)?;
                e.set_bytes(&tile_params.as_slice()[..16], 10)?;
                e.dispatch([out_rows.div_ceil(32), max_tiles, 2], [32, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        Ok(cb.gpu_seconds() * 1e3 / reps as f64)
    };
    let dq_gate = bench_dq(hidden, experts * inter, 10)?;
    let t_gate = bench_tile(0, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let t_up = bench_tile(1, hidden, inter, &x_hidden, &y_inter, &y_inter_h, 10)?;
    let dq_down = bench_dq(inter, experts * hidden, 10)?;
    let t_down = bench_tile(2, inter, hidden, &x_inter, &y_hidden, &y_inter_h, 10)?;
    println!(
        "half dq gate {dq_gate:.3} tile gate {t_gate:.3} up {t_up:.3} dq down {dq_down:.3} tile down {t_down:.3}"
    );
    let total_half = dq_gate + dq_gate + dq_down + t_gate + t_up + t_down;
    println!(
        "half layer {:.3}ms 40 layers {:.1}ms",
        total_half,
        total_half * 40.0
    );
    Ok(())
}
