use oxide_ops::quant_kernels::shader_library;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = oxide_metal::Device::system_default()?;
    let lib = shader_library(&dev)?;
    let q = dev.cached_queue()?;
    let experts = 256usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let top_k = 8usize;
    let packed_rows = experts * inter.max(hidden);
    let packed_bytes = packed_rows * hidden.max(inter) / 2;
    let side_bytes = packed_rows * (hidden.max(inter) / 64) * 2;
    let gate_packed = dev.allocate(packed_bytes)?;
    let gate_scales = dev.allocate(side_bytes)?;
    let gate_biases = dev.allocate(side_bytes)?;
    let up_packed = dev.allocate(packed_bytes)?;
    let up_scales = dev.allocate(side_bytes)?;
    let up_biases = dev.allocate(side_bytes)?;
    let down_packed = dev.allocate(packed_bytes)?;
    let down_scales = dev.allocate(side_bytes)?;
    let down_biases = dev.allocate(side_bytes)?;

    // Tree-like routing: 44 active experts over 64 routes, counts 1..3.
    let mut counts = vec![0u32; experts];
    let mut active = Vec::new();
    for e in 0..28 {
        counts[e] = 1;
        active.push(e);
    }
    for e in 28..40 {
        counts[e] = 2;
        active.push(e);
    }
    for e in 40..44 {
        counts[e] = 3;
        active.push(e);
    }
    let pad = 16u32;
    let mut padded = vec![0u32; experts + 1];
    let mut cursor = 0u32;
    let mut tiles = Vec::new();
    for e in 0..experts {
        padded[e] = cursor;
        let mine = counts[e].div_ceil(pad);
        for k in 0..mine {
            tiles.push(e as u32 | ((k * pad) << 8));
        }
        cursor += mine * pad;
    }
    padded[experts] = cursor;
    let total_rows = cursor as usize;
    let total_tiles = tiles.len();
    println!(
        "active={} total_routes={} padded_rows={} tiles={}",
        active.len(),
        counts.iter().sum::<u32>(),
        total_rows,
        total_tiles
    );

    let mut counts_b = dev.allocate(experts * 4)?;
    for (i, v) in counts.iter().enumerate() {
        counts_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut padded_b = dev.allocate((experts + 1) * 4)?;
    for (i, v) in padded.iter().enumerate() {
        padded_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut tiles_b = dev.allocate(total_tiles.max(1) * 4)?;
    for (i, v) in tiles.iter().enumerate() {
        tiles_b.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let x_hidden = dev.allocate(total_rows * hidden * 2)?;
    let x_act = dev.allocate(total_rows * inter * 2)?;
    let act_h = dev.allocate(total_rows * inter * 2)?;
    let partial = dev.allocate(total_rows * hidden * 4)?;
    let mut pw = dev.allocate(total_rows * 4)?;
    for i in 0..total_rows {
        pw.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }

    let gate_up = dev.cached_pipeline(&lib, "moe_q4_gate_up_col")?;
    let gate_up_smem = dev.cached_pipeline(&lib, "moe_q4_gate_up_col_smem")?;
    let down = dev.cached_pipeline(&lib, "moe_q4_down_col4")?;
    let down_smem = dev.cached_pipeline(&lib, "moe_q4_down_col4_smem")?;
    let xtiles_gate = (inter / 8) as u32;
    let xtiles_down = (hidden / 64) as u32;
    let mut p_up = dev.allocate(32)?;
    let vals_up = [
        hidden as u32,
        inter as u32,
        experts as u32,
        pad,
        xtiles_gate,
    ];
    for (i, v) in vals_up.iter().enumerate() {
        p_up.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut p_down = dev.allocate(32)?;
    let vals_down = [
        inter as u32,
        hidden as u32,
        experts as u32,
        pad,
        xtiles_down,
    ];
    for (i, v) in vals_down.iter().enumerate() {
        p_down.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    let grid_up = [total_tiles * xtiles_gate as usize, 1, 1];
    let grid_down = [total_tiles * xtiles_down as usize, 1, 1];
    let run = |what: u32, layers: usize| -> Result<(f64, f64), Box<dyn std::error::Error>> {
        let reps = 5usize;
        let cb = q.command_buffer()?;
        {
            let e = cb.compute()?;
            for _ in 0..reps {
                for _ in 0..layers {
                    if what != 1 && what != 4 && what != 5 {
                        e.set_pipeline(if what == 2 { &gate_up_smem } else { &gate_up });
                        e.set_buffer(&gate_packed, 0, 0)?;
                        e.set_buffer(&gate_scales, 0, 1)?;
                        e.set_buffer(&gate_biases, 0, 2)?;
                        e.set_buffer(&up_packed, 0, 3)?;
                        e.set_buffer(&up_scales, 0, 4)?;
                        e.set_buffer(&up_biases, 0, 5)?;
                        e.set_buffer(&x_hidden, 0, 6)?;
                        e.set_buffer(&padded_b, 0, 7)?;
                        e.set_buffer(&tiles_b, 0, 8)?;
                        e.set_buffer(&pw, 0, 9)?;
                        e.set_buffer(&act_h, 0, 10)?;
                        e.set_buffer(&counts_b, 0, 11)?;
                        e.set_buffer(&p_up, 0, 12)?;
                        if what == 2 {
                            e.set_threadgroup_memory(16384, 0);
                        }
                        e.dispatch(grid_up, [256, 1, 1]);
                    }
                    if what == 4 || what == 5 {
                        e.set_pipeline(if what == 5 { &down_smem } else { &down });
                        e.set_buffer(&down_packed, 0, 0)?;
                        e.set_buffer(&down_scales, 0, 1)?;
                        e.set_buffer(&down_biases, 0, 2)?;
                        e.set_buffer(&act_h, 0, 3)?;
                        e.set_buffer(&padded_b, 0, 4)?;
                        e.set_buffer(&tiles_b, 0, 5)?;
                        e.set_buffer(&counts_b, 0, 6)?;
                        e.set_buffer(&partial, 0, 7)?;
                        e.set_buffer(&p_down, 0, 8)?;
                        if what == 5 {
                            e.set_threadgroup_memory(8192, 0);
                        }
                        e.dispatch(grid_down, [256, 1, 1]);
                    }
                }
            }
        }
        let t = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        cb.check()?;
        let wall = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let gpu = cb.gpu_seconds() * 1e3 / reps as f64;
        Ok((gpu, wall))
    };
    for (label, which) in [
        ("gate_up", 0u32),
        ("gate_smem", 2u32),
        ("down", 4u32),
        ("down_smem", 5u32),
    ] {
        let (gpu, wall) = run(which, 40)?;
        println!(
            "{label:10} 40 layers gpu={gpu:.2}ms wall={wall:.2}ms per_layer={:.3}ms",
            gpu / 40.0
        );
    }
    // Test fewer/more active experts to see scaling.
    let _ = x_act;
    Ok(())
}
