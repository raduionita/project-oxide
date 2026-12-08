//! Quantisation quality ladder: measures what each tier costs in bytes and in logits.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::affine::{Affine, Result};
use std::fmt::Write as _;
use std::time::Instant;

/// Rows in the pinned reference layer.
pub const ROWS: usize = 512;
/// Columns in the pinned reference layer, divisible by 60 so 6-bit groups divide.
pub const COLS: usize = 960;

/// A 2-bit cold tier is only offered when it stays inside these limits.
const KL_LIMIT: f64 = 0.01;
const TOP1_LIMIT: f64 = 0.01;

/// One measured tier.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// Tier name as it appears in the ladder file.
    pub tier: String,
    pub bits: u8,
    pub group_size: usize,
    pub bytes_per_weight: f64,
    pub unpack_ns_per_element: f64,
    pub top1: f64,
    pub mean_kl: f64,
    pub nll_delta: f64,
}

/// Cold-tier decision derived from the ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    pub cold_bits: u8,
    pub reason: String,
}

impl Policy {
    /// Decides the cold tier from the 2-bit measurements.
    pub fn decide(mean_kl: f64, top1_loss: f64) -> Self {
        let pass = mean_kl <= KL_LIMIT && top1_loss <= TOP1_LIMIT;
        if pass {
            Self {
                cold_bits: 2,
                reason: format!(
                    "2-bit cold: mean KL {mean_kl:.4} <= {KL_LIMIT}, top-1 loss {top1_loss:.4} <= {TOP1_LIMIT}"
                ),
            }
        } else {
            Self {
                cold_bits: 4,
                reason: format!(
                    "4-bit cold: 2-bit failed, mean KL {mean_kl:.4}, top-1 loss {top1_loss:.4}"
                ),
            }
        }
    }
}

/// The whole ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct Ladder {
    /// Where the measured weights came from.
    pub source: String,
    pub rows: usize,
    pub cols: usize,
    pub entries: Vec<Entry>,
    pub policy: Policy,
}

impl Ladder {
    /// Deterministic view of everything except the timings, for regression checks.
    pub fn fingerprint(&self) -> String {
        let mut text = format!("{} {}x{}\n", self.source, self.rows, self.cols);
        for entry in &self.entries {
            let _ = writeln!(
                text,
                "{} {} {} {:.6} {:.6} {:.6} {:.6}",
                entry.tier,
                entry.bits,
                entry.group_size,
                entry.bytes_per_weight,
                entry.top1,
                entry.mean_kl,
                entry.nll_delta
            );
        }
        text.push_str(&self.policy.reason);
        text
    }
}

/// Runs every tier against the same pinned layer and returns the ladder.
pub fn run() -> Result<Ladder> {
    run_on("iid-gaussian", &weights(), ROWS, COLS)
}

/// Runs every tier against one real weight matrix.
///
/// # Errors
/// Refuses a weight count that does not match `rows * cols`.
pub fn run_on(
    source: impl Into<String>,
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Ladder> {
    if rows == 0 || cols == 0 || weights.len() != rows * cols {
        return Err(crate::affine::QuantError::Shape {
            what: "ladder weights",
            expected: rows * cols,
            actual: weights.len(),
        });
    }
    let x = input_for(cols);
    let reference = logits(weights, &x, rows, cols);
    let mut entries = Vec::new();
    // Fixed tiers, in increasing quality.
    for (tier, bits, group) in [
        ("affine2-g64", 2u8, 64usize),
        ("affine4-g64", 4, 64),
        ("affine6-g60", 6, 60),
        ("affine8-g64", 8, 64),
    ] {
        entries.push(measure(
            tier,
            bits,
            group,
            weights,
            &x,
            &reference,
            Geometry { rows, cols },
        )?);
    }
    entries.push(mixed(weights, &x, &reference, rows, cols)?);
    let coldest = entries
        .iter()
        .find(|entry| entry.tier == "affine2-g64")
        .expect("2-bit entry");
    let policy = Policy::decide(coldest.mean_kl, 1.0 - coldest.top1);
    Ok(Ladder {
        source: source.into(),
        rows,
        cols,
        entries,
        policy,
    })
}

/// Matrix shape the ladder measures against.
#[derive(Clone, Copy)]
struct Geometry {
    rows: usize,
    cols: usize,
}

/// Quantises one uniform tier and measures it.
fn measure(
    tier: &str,
    bits: u8,
    group: usize,
    weights: &[f32],
    x: &[f32],
    reference: &[f64],
    shape: Geometry,
) -> Result<Entry> {
    let Geometry { rows, cols } = shape;
    let affine = Affine::new(bits, group)?;
    let quantized = affine.quantize(weights)?;
    let restored = affine.dequantize(&quantized)?;
    let scores = Scores::compare(reference, &logits(&restored, x, rows, cols));
    Ok(Entry {
        tier: tier.to_string(),
        bits,
        group_size: group,
        bytes_per_weight: quantized.bytes() as f64 / quantized.count as f64,
        unpack_ns_per_element: unpack_ns(&affine, &quantized)?,
        top1: scores.top1,
        mean_kl: scores.mean_kl,
        nll_delta: scores.nll_delta,
    })
}

/// Splits rows by norm: heavy rows hot at 4-bit, light rows cold at 2-bit.
fn mixed(weights: &[f32], x: &[f32], reference: &[f64], rows: usize, cols: usize) -> Result<Entry> {
    let mut order: Vec<usize> = (0..rows).collect();
    let mut norm: Vec<f64> = Vec::with_capacity(rows);
    // Row norms decide which half stays hot.
    for row in 0..rows {
        let start = row * cols;
        let sum: f64 = weights[start..start + cols]
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum();
        norm.push(sum.sqrt());
    }
    order.sort_by(|a, b| norm[*b].partial_cmp(&norm[*a]).expect("finite"));
    let hot_rows = rows / 2;
    let (hot_slice, cold_slice) = order.split_at(hot_rows);

    let hot_weights = gather(weights, hot_slice, cols);
    let cold_weights = gather(weights, cold_slice, cols);
    let hot_affine = Affine::new(4, 64)?;
    let cold_affine = Affine::new(2, 64)?;
    let hot_quantized = hot_affine.quantize(&hot_weights)?;
    let cold_quantized = cold_affine.quantize(&cold_weights)?;
    let hot_restored = hot_affine.dequantize(&hot_quantized)?;
    let cold_restored = cold_affine.dequantize(&cold_quantized)?;

    // Scatter the two halves back into one weight matrix.
    let mut restored = vec![0.0f32; rows * cols];
    for (slot, row) in hot_slice.iter().enumerate() {
        let from = slot * cols;
        let to = row * cols;
        restored[to..to + cols].copy_from_slice(&hot_restored[from..from + cols]);
    }
    for (slot, row) in cold_slice.iter().enumerate() {
        let from = slot * cols;
        let to = row * cols;
        restored[to..to + cols].copy_from_slice(&cold_restored[from..from + cols]);
    }

    let bytes = hot_quantized.bytes() + cold_quantized.bytes();
    let scores = Scores::compare(reference, &logits(&restored, x, rows, cols));
    Ok(Entry {
        tier: "mixed-2-4".to_string(),
        bits: 2,
        group_size: 64,
        bytes_per_weight: bytes as f64 / (rows * cols) as f64,
        unpack_ns_per_element: unpack_ns(&hot_affine, &hot_quantized)?,
        top1: scores.top1,
        mean_kl: scores.mean_kl,
        nll_delta: scores.nll_delta,
    })
}

/// Copies the listed rows into a flat buffer.
fn gather(weights: &[f32], rows: &[usize], cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * cols);
    for row in rows {
        out.extend_from_slice(&weights[row * cols..row * cols + cols]);
    }
    out
}

/// Logits for every row: weight row dot input.
fn logits(weights: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let start = row * cols;
        let mut sum = 0.0f64;
        for col in 0..cols {
            sum += f64::from(weights[start + col]) * f64::from(x[col]);
        }
        out.push(sum);
    }
    out
}

/// How far a quantised layer moved from the reference.
struct Scores {
    top1: f64,
    mean_kl: f64,
    nll_delta: f64,
}

impl Scores {
    /// Compares two logit vectors as categorical distributions over rows.
    fn compare(reference: &[f64], candidate: &[f64]) -> Self {
        let p = softmax(reference);
        let q = softmax(candidate);
        let winner = argmax(reference);
        let mut kl = 0.0f64;
        for (p_i, q_i) in p.iter().zip(&q) {
            if *p_i > 0.0 && *q_i > 0.0 {
                kl += p_i * (p_i / q_i).ln();
            }
        }
        let agree = argmax(candidate) == winner;
        Self {
            top1: if agree { 1.0 } else { 0.0 },
            mean_kl: kl,
            nll_delta: p[winner].ln() - q[winner].ln(),
        }
    }
}

/// Numerically stable softmax.
fn softmax(values: &[f64]) -> Vec<f64> {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = values.iter().map(|v| (v - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.into_iter().map(|v| v / total).collect()
}

/// Index of the largest value.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

/// Median unpack cost per element over five passes.
fn unpack_ns(affine: &Affine, quantized: &crate::affine::Quantized) -> Result<f64> {
    let mut samples = Vec::with_capacity(5);
    // Five passes, median, so one scheduler hiccup does not set the number.
    for _ in 0..5 {
        let start = Instant::now();
        let values = affine.dequantize(quantized)?;
        let elapsed = start.elapsed().as_nanos() as f64 / values.len() as f64;
        samples.push(elapsed);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    Ok(samples[2])
}

/// Deterministic weight matrix, gaussian with a sparse outlier tail.
fn weights() -> Vec<f32> {
    let mut rng = Rng::new(0x0005_EED2_026D_EC10);
    let mut out = Vec::with_capacity(ROWS * COLS);
    for index in 0..ROWS * COLS {
        let mut value = rng.normal() * 0.02;
        // One heavy element per 4096 keeps outlier groups honest.
        if index % 4096 == 0 {
            value *= 8.0;
        }
        out.push(value as f32);
    }
    out
}

/// Deterministic input vector, uniform in [-1, 1].
fn input_for(cols: usize) -> Vec<f32> {
    let mut rng = Rng::new(0x0D1E_5EED_2026);
    (0..cols)
        .map(|_| (rng.uniform() * 2.0 - 1.0) as f32)
        .collect()
}

/// Small xorshift generator so the ladder never depends on an external crate.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ladder_is_deterministic() {
        let first = run().expect("first");
        let second = run().expect("second");
        assert_eq!(first.fingerprint(), second.fingerprint());
    }

    #[test]
    fn every_tier_is_present_and_priced() {
        let ladder = run().expect("ladder");
        let tiers: Vec<&str> = ladder.entries.iter().map(|e| e.tier.as_str()).collect();
        assert_eq!(
            tiers,
            [
                "affine2-g64",
                "affine4-g64",
                "affine6-g60",
                "affine8-g64",
                "mixed-2-4"
            ]
        );
        for entry in &ladder.entries {
            assert!(
                entry.bytes_per_weight >= 0.2 && entry.bytes_per_weight <= 1.2,
                "{} priced at {}",
                entry.tier,
                entry.bytes_per_weight
            );
        }
        let two = &ladder.entries[0];
        let eight = &ladder.entries[3];
        assert!(two.bytes_per_weight < eight.bytes_per_weight);
    }

    #[test]
    fn mixed_sits_between_the_uniform_tiers() {
        let ladder = run().expect("ladder");
        let two = ladder.entries[0].bytes_per_weight;
        let four = ladder.entries[1].bytes_per_weight;
        let mixed = ladder.entries[4].bytes_per_weight;
        assert!(
            mixed > two && mixed < four,
            "{mixed} not in ({two}, {four})"
        );
    }

    #[test]
    fn the_policy_refuses_two_bit_when_it_fails() {
        assert_eq!(Policy::decide(0.001, 0.0).cold_bits, 2);
        assert_eq!(Policy::decide(0.2, 0.0).cold_bits, 4);
        assert_eq!(Policy::decide(0.0, 0.3).cold_bits, 4);
    }
}
