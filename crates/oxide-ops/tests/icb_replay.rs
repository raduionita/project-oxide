//! Indirect command buffer replay, checked against a direct dispatch.
//!
//! An ICB is only useful if replaying it computes exactly what dispatching the
//! kernel by hand computes. The test encodes `gemv_q4` into four slots that
//! differ only in which output buffer they write, replays all four from one
//! encoder call, and compares every result with a normal `gemv` and with each
//! other. A binding that landed at the wrong index or offset would show up as a
//! mismatch, which a "the command buffer completed" assertion would not catch.

use oxide_metal::{Device, IndirectCommandBuffer};
use oxide_ops::quant_kernels::{self, GpuAffine};
use oxide_quant::Affine;

fn device() -> Option<Device> {
    if oxide_kernels::METALLIB.is_none() {
        eprintln!("no metallib (Metal toolchain missing); skipping");
        return None;
    }
    match Device::system_default() {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("no Metal device ({err}); skipping");
            None
        }
    }
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}

#[test]
fn replayed_indirect_dispatches_match_a_direct_dispatch() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = (64usize, 128usize, 32usize);
    let scheme = Affine::new(4, group).expect("scheme");
    let quantized = scheme.quantize(&values(rows * cols, 7)).expect("quantize");
    let tensor = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    let x = values(cols, 11);
    let want = quant_kernels::gemv_block(&device, &tensor, &x).expect("gemv");

    let library = device
        .library(oxide_kernels::METALLIB.expect("metallib"))
        .expect("library");
    let pipeline = device
        .compute_pipeline_indirect(&library.function("gemv_q4").expect("gemv_q4"))
        .expect("pipeline");

    // The kernel's three scalar arguments have to be staged in a buffer: an
    // indirect command has no `setBytes`, so the same buffer is bound three
    // times at three offsets.
    let mut constants = device.allocate(12).expect("constants");
    constants.as_mut_slice()[..4].copy_from_slice(&u32::try_from(cols).unwrap().to_le_bytes());
    constants.as_mut_slice()[4..8].copy_from_slice(&u32::try_from(group).unwrap().to_le_bytes());
    constants.as_mut_slice()[8..12].copy_from_slice(&u32::try_from(rows).unwrap().to_le_bytes());

    // The GEMV family reads f32 activations, so the staged x matches the direct call.
    let mut x_buffer = device.allocate(x.len() * 4).expect("x");
    for (chunk, value) in x_buffer.as_mut_slice().chunks_exact_mut(4).zip(&x) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }

    let slots = 4usize;
    // Each slot gets its own output buffer, so a slot writing to the wrong one
    // leaves a zero somewhere instead of silently duplicating a neighbour.
    let outputs: Vec<_> = (0..slots)
        .map(|_| device.allocate(rows * 4).expect("output"))
        .collect();

    let icb: IndirectCommandBuffer = device
        .new_indirect_command_buffer(slots, 8)
        .expect("indirect command buffer");
    for (slot, output) in outputs.iter().enumerate() {
        icb.reset(slot).expect("reset");
        icb.set_pipeline(slot, &pipeline).expect("pipeline");
        icb.set_buffer(slot, 0, &tensor.packed, 0).expect("packed");
        icb.set_buffer(slot, 1, &tensor.scales, 0).expect("scales");
        icb.set_buffer(slot, 2, &tensor.biases, 0).expect("biases");
        icb.set_buffer(slot, 3, &x_buffer, 0).expect("x");
        icb.set_buffer(slot, 4, output, 0).expect("y");
        icb.set_buffer(slot, 5, &constants, 0).expect("cols");
        icb.set_buffer(slot, 6, &constants, 4).expect("group");
        icb.set_buffer(slot, 7, &constants, 8).expect("rows");
        icb.dispatch(slot, [rows.div_ceil(4), 1, 1], [128, 1, 1])
            .expect("dispatch");
    }

    let queue = device.command_queue().expect("queue");
    let command = queue.command_buffer().expect("command buffer");
    {
        let encoder = command.compute().expect("encoder");
        encoder.execute_commands(&icb, 0, slots).expect("execute");
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("completed");

    for (slot, output) in outputs.iter().enumerate() {
        let got: Vec<f32> = output.as_slice()[..rows * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        for row in 0..rows {
            assert_eq!(
                got[row], want[row],
                "slot {slot} row {row} diverged from the direct dispatch"
            );
        }
    }

    // A range that does not fit the buffer is refused before the GPU sees it.
    let command = queue.command_buffer().expect("command buffer");
    {
        let encoder = command.compute().expect("encoder");
        assert!(encoder.execute_commands(&icb, 0, 0).is_err());
        assert!(encoder.execute_commands(&icb, 3, 2).is_err());
        assert!(encoder.execute_commands(&icb, slots, 1).is_err());
    }
}
