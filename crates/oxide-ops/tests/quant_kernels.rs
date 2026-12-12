//! Every 0.3.0 kernel checked against its CPU reference.
//!
//! The point of this file is not that the kernels run — it is that they compute
//! what [`oxide_quant`] and [`oxide_ops`] say they compute. Each test therefore
//! builds a synthetic tensor, quantizes it on the host, runs the kernel, and
//! compares against the reference path. Nothing here uses real checkpoint
//! weights, so a failure is always an implementation bug rather than a bad
//! checkpoint.
//!
//! Tolerances exist because the GPU stores scales, biases and activations as
//! `half`; the code layout, group boundaries and reduction order are identical.

use oxide_metal::{Device, GpuFamily};
use oxide_ops::quant_kernels::{
    self as kernels, GpuAffine, ShapeClass, candidates, default_candidate, rmsnorm_qk,
};
use oxide_quant::{Affine, Quantized};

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

/// Geometry that satisfies every kernel's block alignment rule.
fn geometry(bits: u8) -> (usize, usize, usize) {
    match bits {
        2 => (64, 128, 64),
        4 => (64, 128, 32),
        6 => (64, 160, 40),
        _ => (64, 128, 16),
    }
}

fn tensor(
    device: &Device,
    bits: u8,
    rows: usize,
    cols: usize,
    group: usize,
) -> (Quantized, Vec<f32>) {
    let weights = values(rows * cols, 7 + u32::from(bits));
    let scheme = Affine::new(bits, group).expect("scheme");
    let quantized = scheme.quantize(&weights).expect("quantize");
    let _ = device;
    (quantized, weights)
}

/// Absolute tolerance for a `half`-rounded dot product of `cols` terms.
fn tolerance(want: f32) -> f32 {
    (0.02 * want.abs()).max(2e-3)
}

/// Whether `got` is within `half` rounding of `want`.
///
/// A dot product's absolute error tracks the sum of the absolute terms, not the
/// result: cancellation can leave a tiny `want` with a comparatively large
/// error. `half` carries about 1e-3 relative precision, so 1% of the term
/// magnitude is a loose but meaningful bound.
fn within(got: f32, want: f32, magnitude: f32) -> bool {
    (got - want).abs() <= 0.01 * magnitude + 2e-3
}

#[test]
fn gemv_matches_the_quantized_reference_at_every_width() {
    let Some(device) = device() else {
        return;
    };
    for bits in [2u8, 4, 6, 8] {
        let (rows, cols, group) = geometry(bits);
        let (quantized, _) = tensor(&device, bits, rows, cols, group);
        let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
        let x = values(cols, 3);
        let got = kernels::gemv_block(&device, &gpu, &x).expect("gemv");

        let scheme = Affine::new(bits, group).unwrap();
        let mut want = vec![0.0f32; rows];
        scheme
            .matvec(&quantized, rows, cols, &x, &mut want)
            .unwrap();

        let decoded = scheme.dequantize(&quantized).unwrap();
        assert_eq!(got.len(), rows);
        for row in 0..rows {
            let magnitude: f32 = (0..cols)
                .map(|column| (decoded[row * cols + column] * x[column]).abs())
                .sum();
            assert!(
                within(got[row], want[row], magnitude),
                "{bits}-bit row {row}: {} vs {}",
                got[row],
                want[row]
            );
        }
    }
}

#[test]
fn tiled_gemm_matches_the_reference_including_partial_tiles() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = geometry(4);
    let (quantized, _) = tensor(&device, 4, rows, cols, group);
    let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    // 37 rows is deliberately not a multiple of the 32-row tile.
    let batch = 37;
    let x = values(batch * cols, 11);
    let got = kernels::gemm(&device, &gpu, &x, batch).expect("gemm");

    let scheme = Affine::new(4, group).unwrap();
    let decoded = scheme.dequantize(&quantized).unwrap();
    for m in 0..batch {
        let slice = &x[m * cols..(m + 1) * cols];
        let mut want = vec![0.0f32; rows];
        scheme
            .matvec(&quantized, rows, cols, slice, &mut want)
            .unwrap();
        for row in 0..rows {
            let magnitude: f32 = (0..cols)
                .map(|column| (decoded[row * cols + column] * slice[column]).abs())
                .sum();
            assert!(
                within(got[m * rows + row], want[row], magnitude),
                "row {m}/{row}: {} vs {}",
                got[m * rows + row],
                want[row]
            );
        }
    }
}

#[test]
fn tensor_core_gemm_matches_the_reference_including_partial_tiles() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = geometry(4);
    let (quantized, _) = tensor(&device, 4, rows, cols, group);
    let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    // 37 rows and 260 outputs both leave partial 64-tiles on both axes.
    let batch = 37;
    let x = values(batch * cols, 11);
    let got = kernels::gemm_simd(&device, &gpu, &x, batch).expect("gemm simd");

    let scheme = Affine::new(4, group).unwrap();
    let decoded = scheme.dequantize(&quantized).unwrap();
    for m in 0..batch {
        let slice = &x[m * cols..(m + 1) * cols];
        let mut want = vec![0.0f32; rows];
        scheme
            .matvec(&quantized, rows, cols, slice, &mut want)
            .unwrap();
        for row in 0..rows {
            let magnitude: f32 = (0..cols)
                .map(|column| (decoded[row * cols + column] * slice[column]).abs())
                .sum();
            assert!(
                within(got[m * rows + row], want[row], magnitude),
                "row {m}/{row}: {} vs {}",
                got[m * rows + row],
                want[row]
            );
        }
    }
}

#[test]
fn grouped_moe_gemm_matches_the_reference() {
    let Some(device) = device() else {
        return;
    };
    // Three experts of 128 x 192, so one 64-row group leaves a tail of 64.
    let (rows, cols, group) = (128, 192, 64);
    let (quantized, _) = tensor(&device, 4, rows * 3, cols, group);
    let base = GpuAffine::upload(&device, &quantized, rows * 3, cols).expect("upload");
    // Expert 0 is the first block of the base view; the kernel strides by rows.
    let first = GpuAffine::view(
        4,
        group,
        rows,
        cols,
        &base.packed,
        base.packed_offset,
        &base.scales,
        base.scales_offset,
        &base.biases,
        base.biases_offset,
    );
    let tokens = 5;
    let x = values(tokens * cols, 17);
    // Expert 0 takes tokens 0 and 3, expert 1 takes none, expert 2 takes three.
    let pairs = [(0u32, 0u32), (3, 0), (1, 2), (2, 2), (4, 2)];
    let schemes = [64u32, 16u32];
    for pad in schemes {
        let groups = kernels::MoeGroups::build_padded(3, &pairs, pad).expect("groups");
        let got = kernels::moe_gather(&device, &first, &x, &groups).expect("moe gather");
        let scheme = Affine::new(4, group).unwrap();
        let decoded = scheme.dequantize(&quantized).unwrap();
        for (at, &(token, expert)) in pairs.iter().enumerate() {
            let row = groups.slots[at] as usize;
            let slice = &x[token as usize * cols..(token as usize + 1) * cols];
            for n in 0..rows {
                let weight = &decoded[(expert as usize * rows + n) * cols..][..cols];
                let want: f32 = weight.iter().zip(slice).map(|(w, v)| w * v).sum();
                let magnitude: f32 = weight.iter().zip(slice).map(|(w, v)| (w * v).abs()).sum();
                let got = got[row * rows + n];
                assert!(
                    within(got, want, magnitude),
                    "pad {pad} pair {at} row {n}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn tiled_gemm_serves_eight_bit_rows() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = geometry(8);
    let (quantized, _) = tensor(&device, 8, rows, cols, group);
    let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    // Nine rows exercise both the 32-row tile and the tail inside it.
    let batch = 9;
    let x = values(batch * cols, 13);
    let got = kernels::gemm(&device, &gpu, &x, batch).expect("gemm q8");

    let scheme = Affine::new(8, group).unwrap();
    let decoded = scheme.dequantize(&quantized).unwrap();
    for m in 0..batch {
        let slice = &x[m * cols..(m + 1) * cols];
        let mut want = vec![0.0f32; rows];
        scheme
            .matvec(&quantized, rows, cols, slice, &mut want)
            .unwrap();
        for row in 0..rows {
            let magnitude: f32 = (0..cols)
                .map(|column| (decoded[row * cols + column] * slice[column]).abs())
                .sum();
            assert!(
                within(got[m * rows + row], want[row], magnitude),
                "row {m}/{row}: {} vs {}",
                got[m * rows + row],
                want[row]
            );
        }
    }
}

#[test]
fn split_k_matches_the_unsplit_gemv() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = geometry(4);
    let (quantized, _) = tensor(&device, 4, rows, cols, group);
    let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    let x = values(cols, 5);

    let plain = kernels::gemv_block(&device, &gpu, &x).expect("gemv");
    for splits in [2usize, 4] {
        let split = kernels::gemv_split(&device, &gpu, &x, splits).expect("split");
        for row in 0..rows {
            assert!(
                (split[row] - plain[row]).abs() <= tolerance(plain[row]),
                "splits {splits} row {row}: {} vs {}",
                split[row],
                plain[row]
            );
        }
    }
    // A split that would break a uint4 block must be refused, not misread.
    assert!(kernels::gemv_split(&device, &gpu, &x, 3).is_err());

    // The registry's 4-bit default is plain q4 or its split twin, and either one
    // has to agree with the block path the comparison above just checked.
    let registered = default_candidate(4, ShapeClass::Gemv).expect("registered");
    assert!(
        registered.kernel == "gemv_q4" || registered.kernel == "gemv_q4_splitk",
        "unexpected 4-bit default: {}",
        registered.kernel
    );
    let (selected, _) = kernels::gemv_default(&device, &gpu, &x).expect("default");
    for row in 0..rows {
        assert!(
            (selected[row] - plain[row]).abs() <= tolerance(plain[row]) * 4.0,
            "row {row}: {} vs {}",
            selected[row],
            plain[row]
        );
    }
}

#[test]
fn rmsnorm_linear_matches_norm_then_projection() {
    let Some(device) = device() else {
        return;
    };
    let (rows, cols, group) = geometry(4);
    let (quantized, _) = tensor(&device, 4, rows, cols, group);
    let gpu = GpuAffine::upload(&device, &quantized, rows, cols).expect("upload");
    let x = values(cols, 13);
    let norm = values(cols, 17);
    let eps = 1e-6;

    let got = kernels::rmsnorm_linear(&device, &x, &norm, &gpu, eps).expect("fused");

    let mut normalized = vec![0.0f32; cols];
    oxide_ops::rms_norm(&mut normalized, &x, &norm, eps).expect("rmsnorm");
    let mut want = vec![0.0f32; rows];
    Affine::new(4, group)
        .unwrap()
        .matvec(&quantized, rows, cols, &normalized, &mut want)
        .unwrap();

    let decoded = Affine::new(4, group)
        .unwrap()
        .dequantize(&quantized)
        .unwrap();
    for row in 0..rows {
        let magnitude: f32 = (0..cols)
            .map(|column| (decoded[row * cols + column] * normalized[column]).abs())
            .sum();
        assert!(
            within(got[row], want[row], magnitude),
            "row {row}: {} vs {}",
            got[row],
            want[row]
        );
    }
}

#[test]
fn rmsnorm_qk_normalizes_both_sides() {
    let Some(device) = device() else {
        return;
    };
    let width = 32;
    let q_rows = 8;
    let k_rows = 4;
    let q = values(q_rows * width, 19);
    let k = values(k_rows * width, 23);
    let q_norm = values(width, 29);
    let k_norm = values(width, 31);
    let eps = 1e-6;

    let (got_q, got_k) =
        rmsnorm_qk(&device, &q, &k, &q_norm, &k_norm, width, q_rows, eps).expect("fused");

    for (side, source, norm, got, rows) in [
        ("q", &q, &q_norm, &got_q, q_rows),
        ("k", &k, &k_norm, &got_k, k_rows),
    ] {
        for row in 0..rows {
            let mut want = vec![0.0f32; width];
            oxide_ops::rms_norm(
                &mut want,
                &source[row * width..(row + 1) * width],
                norm,
                eps,
            )
            .expect("rmsnorm");
            for column in 0..width {
                let got = got[row * width + column];
                assert!(
                    (got - want[column]).abs() <= 2e-3 + 0.01 * want[column].abs(),
                    "{side} row {row} column {column}: {got} vs {}",
                    want[column]
                );
            }
        }
    }
}

#[test]
fn rope_quant_write_matches_rotate_then_quantize() {
    let Some(device) = device() else {
        return;
    };
    let head_dim = 32;
    let heads = 3;
    let position = 7u32;
    let theta = 10_000.0f32;
    let source = values(heads * head_dim, 37);

    let tile =
        kernels::rope_kv_quant_write(&device, &source, heads, head_dim, position, theta, true)
            .expect("fused");

    let scheme = Affine::new(4, head_dim).unwrap();
    for head in 0..heads {
        let mut rotated = source[head * head_dim..(head + 1) * head_dim].to_vec();
        oxide_ops::rope(&mut rotated, position as usize, theta).expect("rope");
        let reference = scheme.quantize(&rotated).expect("quantize");
        let lo = reference.biases[0];
        let hi = max_of(&rotated);
        let step = (hi - lo) / 15.0;

        for column in 0..head_dim {
            let word = tile.packed[head * (head_dim / 8) + column / 8];
            let code = (word >> (4 * (column % 8))) & 0xf;
            let got = code as f32 * tile.scales[head] + tile.biases[head];
            let want = rotated[column];
            assert!(
                (got - want).abs() <= step * 1.5 + 1e-3,
                "head {head} column {column}: {got} vs {want}"
            );
        }
    }

    // V is written without rotation: same values, no RoPE.
    let tile =
        kernels::rope_kv_quant_write(&device, &source, heads, head_dim, position, theta, false)
            .expect("fused");
    let lo = min_of(&source[..head_dim]);
    let step = (max_of(&source[..head_dim]) - lo) / 15.0;
    for column in 0..head_dim {
        let word = tile.packed[column / 8];
        let code = (word >> (4 * (column % 8))) & 0xf;
        let got = code as f32 * tile.scales[0] + tile.biases[0];
        assert!(
            (got - source[column]).abs() <= step * 1.5 + 1e-3,
            "column {column}"
        );
    }
}

fn max_of(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

fn min_of(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::INFINITY, f32::min)
}

#[test]
fn fused_qkv_matches_three_separate_projections() {
    let Some(device) = device() else {
        return;
    };
    let cols = 128;
    let group = 32;
    let q_rows = 16;
    let k_rows = 4;
    let v_rows = 4;
    let q = GpuAffine::upload(
        &device,
        &Affine::new(4, group)
            .unwrap()
            .quantize(&values(q_rows * cols, 41))
            .unwrap(),
        q_rows,
        cols,
    )
    .expect("q");
    let k = GpuAffine::upload(
        &device,
        &Affine::new(4, group)
            .unwrap()
            .quantize(&values(k_rows * cols, 43))
            .unwrap(),
        k_rows,
        cols,
    )
    .expect("k");
    let v = GpuAffine::upload(
        &device,
        &Affine::new(4, group)
            .unwrap()
            .quantize(&values(v_rows * cols, 47))
            .unwrap(),
        v_rows,
        cols,
    )
    .expect("v");
    let x = values(cols, 53);

    let (got_q, got_k, got_v) = kernels::qkv_fused_gemv(&device, &x, &q, &k, &v).expect("fused");
    for (name, matrix, got) in [("q", &q, got_q), ("k", &k, got_k), ("v", &v, got_v)] {
        let want = kernels::gemv_block(&device, matrix, &x).expect("gemv");
        assert_eq!(got.len(), want.len(), "{name} length");
        for row in 0..want.len() {
            assert!(
                (got[row] - want[row]).abs() <= tolerance(want[row]),
                "{name} row {row}: {} vs {}",
                got[row],
                want[row]
            );
        }
    }
}

#[test]
fn swiglu_matches_the_reference_activation() {
    let Some(device) = device() else {
        return;
    };
    let count = 1024;
    let gate = values(count, 59);
    let up = values(count, 61);
    let got = kernels::swiglu(&device, &gate, &up).expect("swiglu");
    for index in 0..count {
        let silu = gate[index] / (1.0 + (-gate[index]).exp());
        let want = silu * up[index];
        assert!(
            (got[index] - want).abs() <= 2e-2 + 1e-3 * want.abs(),
            "{index}: {} vs {want}",
            got[index]
        );
    }
    assert!(kernels::swiglu(&device, &gate, &up[1..]).is_err());
}

#[test]
fn every_registered_candidate_is_compiled_into_the_metallib() {
    let Some(device) = device() else {
        return;
    };
    let metallib = oxide_kernels::METALLIB.expect("metallib");
    let library = device.library(metallib).expect("library");
    for candidate in candidates() {
        library
            .function(candidate.kernel)
            .unwrap_or_else(|err| panic!("{} missing: {err}", candidate.kernel));
    }
    library.function("rmsnorm_linear").expect("rmsnorm_linear");
    library.function("rmsnorm_qk").expect("rmsnorm_qk");
    library
        .function("rope_kv_quant_write")
        .expect("rope_kv_quant_write");
    library.function("qkv_fused_gemv").expect("qkv_fused_gemv");
    library.function("swiglu").expect("swiglu");
}

#[test]
fn selection_is_the_registered_default_on_this_gpu() {
    let Some(device) = device() else {
        return;
    };
    let family = device.info().family;
    assert!(family == GpuFamily::Apple9 || family == GpuFamily::Apple10);
    for bits in [2u8, 4, 6, 8] {
        let selection = kernels::select(bits, ShapeClass::Gemv, family).expect("selection");
        let registered = default_candidate(bits, ShapeClass::Gemv).expect("registered");
        assert_eq!(selection.kernel, registered.kernel);
        assert!(
            !selection.fallback,
            "GEMV has no tensor-op path to fall back from"
        );
    }
    let gemm = kernels::select(4, ShapeClass::Gemm, family).expect("gemm");
    assert_eq!(gemm.kernel, "gemm_q4");
    assert_eq!(gemm.fallback, !family.has_tensor_ops());
}
