//! Times the 4-bit tensor-core GEMM at the shapes prefill actually uses.

use std::time::Instant;

use oxide_metal::Device;
use oxide_ops::quant_kernels::{
    GpuAffine, MoeGroups, gemm_f16_repeat, gemm_simd_repeat, moe_gather_repeat, upload_f16_matrix,
};
use oxide_quant::{Quantized, values_per_word};

fn synthetic(rows: usize, cols: usize, group: usize) -> Quantized {
    let per_word = values_per_word(4).unwrap_or(8);
    let words = (rows * cols).div_ceil(per_word);
    let groups = rows * (cols / group);
    let mut state = 0x5EED_1234u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    let packed = (0..words).map(|_| next()).collect();
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for index in 0..groups {
        scales.push(0.001 + (index % 17) as f32 * 1e-5);
        biases.push(-0.5 + (index % 29) as f32 * 1e-4);
    }
    Quantized {
        bits: 4,
        group_size: group,
        count: rows * cols,
        packed,
        scales,
        biases,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::system_default()?;
    let batch = std::env::args()
        .nth(1)
        .map_or(Ok(512usize), |v| v.parse())?;
    let iterations = 3u32;
    // One row per shape that the prefill plan needs.
    for (rows, cols, label) in [
        (8192usize, 2048usize, "in_qkv"),
        (4096, 2048, "in_z"),
        (2048, 4096, "out_proj"),
        (260, 8192, "hyper_down"),
        (8192, 256, "hyper_up"),
        (248_320, 2048, "lm_head"),
    ] {
        let quantized = synthetic(rows, cols, 64);
        let tensor = GpuAffine::upload(&device, &quantized, rows, cols)?;
        drop(quantized);
        let x: Vec<f32> = (0..batch * cols)
            .map(|index| (index % 251) as f32 * 1e-3 - 0.1)
            .collect();
        // One row per shape, timed three times so a cold first pass cannot win.
        let flops = 2.0 * (rows * cols * batch) as f64 * f64::from(iterations);
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            let (_, seconds) = gemm_simd_repeat(&device, &tensor, &x, batch, iterations)?;
            best = best.min(seconds.min(started.elapsed().as_secs_f64()));
        }
        println!(
            "{label:<11} {rows:>6} x {cols:<5} batch {batch:>4}  {:>7.1} us  {:>6.2} TFLOP/s",
            best * 1e6 / f64::from(iterations),
            flops / best / 1e12
        );
        // Same tile with half weights, which is the same GEMM minus the dequant.
        let weights: Vec<f32> = (0..rows * cols)
            .map(|index| (index % 17) as f32 * 1e-3 - 0.008)
            .collect();
        let halves = upload_f16_matrix(&device, &weights, rows, cols)?;
        drop(weights);
        let _ = gemm_f16_repeat(&device, &halves, rows, cols, &x, batch, 1)?;
        let mut best16 = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            let (_, seconds) =
                gemm_f16_repeat(&device, &halves, rows, cols, &x, batch, iterations)?;
            best16 = best16.min(seconds.min(started.elapsed().as_secs_f64()));
        }
        println!(
            "{:<11} {rows:>6} x {cols:<5} batch {batch:>4}  {:>7.1} us  {:>6.2} TFLOP/s  f16 weights",
            format!("{label}/f16"),
            best16 * 1e6 / f64::from(iterations),
            flops / best16 / 1e12
        );
    }
    // The matrix-unit ceiling, measured with no memory traffic at all.
    for groups in [40usize, 160, 640] {
        let _ = oxide_ops::quant_kernels::simd_peak(&device, groups, 10)?;
        let mut best = f64::MAX;
        let mut flops = 0.0;
        for _ in 0..3 {
            let (seconds, counted) = oxide_ops::quant_kernels::simd_peak(&device, groups, 2000)?;
            best = best.min(seconds);
            flops = counted;
        }
        println!(
            "simd_peak  {groups:>4} threadgroups        {:>7.1} us  {:>6.2} TFLOP/s",
            best * 1e6,
            flops / best / 1e12
        );
    }
    // Grouped MoE at prefill width: 256 experts, 16 assignments each, both tile heights.
    let experts: usize = std::env::args()
        .nth(2)
        .map_or(Ok(256usize), |v| v.parse())?;
    let inter = 512usize;
    let hidden = 2048usize;
    let per_expert = 16usize;
    // The second argument picks an uneven routing, which is what the model sees.
    let uneven = std::env::args().nth(3).is_some_and(|v| v == "uneven");
    let pairs: Vec<(u32, u32)> = (0..per_expert * experts)
        .map(|index| {
            let expert = if uneven {
                // Half the experts take two shares, so counts land between 8 and 32.
                let half = index % 128;
                if index % 2 == 0 { half } else { 128 + half }
            } else {
                index % experts
            };
            ((index % batch) as u32, expert as u32)
        })
        .collect();
    let moe_x: Vec<f32> = (0..batch * hidden)
        .map(|index| (index % 251) as f32 * 1e-3 - 0.1)
        .collect();
    for pad in [16u32, 64u32] {
        let groups = MoeGroups::build_padded(experts, &pairs, pad)?;
        for (rows, cols, label) in [
            (inter, hidden, "moe_gate"),
            (inter, hidden, "moe_up"),
            (hidden, inter, "moe_down"),
        ] {
            let quantized = synthetic(rows * experts, cols, 64);
            let tensor = GpuAffine::upload(&device, &quantized, rows * experts, cols)?;
            drop(quantized);
            // The grouped kernel needs one expert's row span, not the whole stack.
            let expert = GpuAffine::view(
                4,
                64,
                rows,
                cols,
                &tensor.packed,
                tensor.packed_offset,
                &tensor.scales,
                tensor.scales_offset,
                &tensor.biases,
                tensor.biases_offset,
            );
            let _ = moe_gather_repeat(&device, &expert, &moe_x, &groups, 1)?;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let started = Instant::now();
                let (_, seconds) =
                    moe_gather_repeat(&device, &expert, &moe_x, &groups, iterations)?;
                best = best.min(seconds.min(started.elapsed().as_secs_f64()));
            }
            let padded = f64::from(groups.padded.last().copied().unwrap_or(0));
            let useful = (per_expert * experts) as f64;
            let flops = 2.0 * (rows * cols) as f64 * padded * f64::from(iterations);
            println!(
                "{label:<11} {rows:>6} x {cols:<5} pad {pad:>2} padded {padded:>6} useful {useful:>5}  {:>8.1} us  {:>6.2} TFLOP/s",
                best * 1e6 / f64::from(iterations),
                flops / best / 1e12
            );
        }
    }
    Ok(())
}
