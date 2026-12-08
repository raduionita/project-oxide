//! Logit dumps and numerical comparison.
//!
//! A dump is the engine's contract with the numerical floors: one file holds
//! the raw logits for a fixed set of (prompt, position) records, and a second
//! dump from a candidate build is compared against it. Format is deliberately
//! dumb — a JSON header followed by little-endian `f32` rows — so the dump can
//! be written by any arm (Oxide, `mlx-lm`, a CPU reference) and diffed without
//! a dependency on the engine's internals.
//!
//! Floors compare softmax distributions, not logits: `mean_kl`, `p99_kl`, NLL
//! delta at the reference argmax, and top-1 agreement. Flips inside the
//! reference's near-tie band are expected and reported separately.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

const MAGIC: &[u8; 4] = b"OXL1";

/// Provenance for a dump. Written into the file so a comparison can never
/// silently mix models or revisions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogitHeader {
    /// Repository id or model name.
    pub model: String,
    /// Checkpoint commit hash.
    pub revision: String,
    /// Machine class, e.g. `m3-max-40c`.
    pub machine: String,
    /// Compute dtype of the arm, e.g. `bf16`.
    pub dtype: String,
    /// Engine that produced the logits, e.g. `mlx-lm` or `oxide`.
    pub engine: String,
    /// Vocabulary width of every record.
    pub vocab: usize,
    /// Number of records that follow.
    pub records: usize,
}

/// One scoring position in the fixed prompt set.
#[derive(Debug, Clone)]
pub struct LogitRecord {
    /// Index into the prompt set.
    pub prompt: u32,
    /// Token position within that prompt.
    pub position: u32,
    /// Raw logits, `header.vocab` wide.
    pub logits: Vec<f32>,
}

/// A complete dump: header plus records.
#[derive(Debug, Clone)]
pub struct LogitDump {
    /// Provenance.
    pub header: LogitHeader,
    /// Scored positions, in prompt order.
    pub records: Vec<LogitRecord>,
}

impl LogitDump {
    /// Write the dump to `path`.
    pub fn write(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let header = serde_json::to_vec(&self.header)?;
        let header_len = u32::try_from(header.len())
            .map_err(|_| EngineError::Logits("header too large".into()))?;

        let file = std::fs::File::create(path)?;
        let mut out = BufWriter::new(file);
        out.write_all(MAGIC)?;
        out.write_all(&header_len.to_le_bytes())?;
        out.write_all(&header)?;

        let mut row = Vec::with_capacity(self.header.vocab * 4);
        for record in &self.records {
            out.write_all(&record.prompt.to_le_bytes())?;
            out.write_all(&record.position.to_le_bytes())?;
            row.clear();
            for logit in &record.logits {
                row.extend_from_slice(&logit.to_le_bytes());
            }
            out.write_all(&row)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Read a dump written by [`write`](Self::write).
    pub fn read(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let mut input = BufReader::new(file);

        let mut magic = [0u8; 4];
        input.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(EngineError::Logits(format!(
                "{}: bad magic, expected OXL1",
                path.display()
            )));
        }
        let header_len = read_u32(&mut input)? as usize;
        let mut header_bytes = vec![0u8; header_len];
        input.read_exact(&mut header_bytes)?;
        let header: LogitHeader = serde_json::from_slice(&header_bytes)?;

        if header.vocab == 0 {
            return Err(EngineError::Logits("dump has zero vocabulary".into()));
        }
        let mut records = Vec::with_capacity(header.records);
        for _ in 0..header.records {
            let prompt = read_u32(&mut input)?;
            let position = read_u32(&mut input)?;
            let mut logits = vec![0f32; header.vocab];
            let mut raw = vec![0u8; header.vocab * 4];
            input.read_exact(&mut raw)?;
            for (logit, chunk) in logits.iter_mut().zip(raw.chunks_exact(4)) {
                *logit = f32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
            }
            records.push(LogitRecord {
                prompt,
                position,
                logits,
            });
        }

        let dump = Self { header, records };
        dump.validate()?;
        Ok(dump)
    }

    /// Structural checks shared by the writer and the comparison.
    fn validate(&self) -> Result<()> {
        if self.header.vocab == 0 {
            return Err(EngineError::Logits("dump has zero vocabulary".into()));
        }
        if self.header.records != self.records.len() {
            return Err(EngineError::Logits(format!(
                "header claims {} records, found {}",
                self.header.records,
                self.records.len()
            )));
        }
        for (index, record) in self.records.iter().enumerate() {
            if record.logits.len() != self.header.vocab {
                return Err(EngineError::Logits(format!(
                    "record {index} has {} logits, header says {}",
                    record.logits.len(),
                    self.header.vocab
                )));
            }
        }
        Ok(())
    }
}

fn read_u32(input: &mut impl Read) -> Result<u32> {
    let mut buf = [0u8; 4];
    input.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

/// Aggregate numerical distance between two dumps.
#[derive(Debug, Clone, Copy)]
pub struct Comparison {
    /// Records compared.
    pub records: usize,
    /// Mean symmetric-in-spirit KL(reference ‖ candidate).
    pub mean_kl: f64,
    /// 99th percentile of the per-record KL.
    pub p99_kl: f64,
    /// Mean NLL(candidate) − NLL(reference) at the reference argmax.
    pub nll_delta: f64,
    /// Records whose argmax differs from the reference.
    pub top1_flips: usize,
    /// `1 − flips / records`.
    pub top1_agreement: f64,
    /// Flips where the reference top-1/top-2 gap was below `near_tie`.
    pub near_tie_flips: usize,
    /// Flips outside the near-tie band. These are real divergences.
    pub far_flips: usize,
}

/// Compare `candidate` against `reference`.
///
/// `near_tie` is the reference logit gap below which a flip is tolerated
/// (the `gate.near_tie` value in a floor file).
pub fn compare(reference: &LogitDump, candidate: &LogitDump, near_tie: f32) -> Result<Comparison> {
    if reference.header.vocab != candidate.header.vocab {
        return Err(EngineError::Logits(format!(
            "vocab mismatch: reference {}, candidate {}",
            reference.header.vocab, candidate.header.vocab
        )));
    }
    if reference.records.len() != candidate.records.len() {
        return Err(EngineError::Logits(format!(
            "record count mismatch: reference {}, candidate {}",
            reference.records.len(),
            candidate.records.len()
        )));
    }

    let mut kls = Vec::with_capacity(reference.records.len());
    let mut nll_delta = 0f64;
    let mut top1_flips = 0usize;
    let mut near_tie_flips = 0usize;

    for (index, (want, got)) in reference.records.iter().zip(&candidate.records).enumerate() {
        if (want.prompt, want.position) != (got.prompt, got.position) {
            return Err(EngineError::Logits(format!(
                "record {index}: reference is ({}, {}), candidate is ({}, {})",
                want.prompt, want.position, got.prompt, got.position
            )));
        }
        let (want_top1, _want_top2, want_max, want_second) = top_two(&want.logits, index)?;
        let (got_top1, _, _, _) = top_two(&got.logits, index)?;
        let lse_want = log_sum_exp(&want.logits, index)?;
        let lse_got = log_sum_exp(&got.logits, index)?;

        let mut kl = 0f64;
        for (&want_logit, &got_logit) in want.logits.iter().zip(&got.logits) {
            let logp_want = f64::from(want_logit) - lse_want;
            let logp_got = f64::from(got_logit) - lse_got;
            kl += logp_want.exp() * (logp_want - logp_got);
        }
        kls.push(kl.max(0.0));

        let want_nll = lse_want - f64::from(want.logits[want_top1]);
        let got_nll = lse_got - f64::from(got.logits[want_top1]);
        nll_delta += got_nll - want_nll;

        if want_top1 != got_top1 {
            top1_flips += 1;
            if want_max - want_second < near_tie {
                near_tie_flips += 1;
            }
        }
    }

    let records = kls.len();
    let mean_kl = kls.iter().sum::<f64>() / records as f64;
    kls.sort_by(f64::total_cmp);
    let p99_index = if records == 0 {
        0
    } else {
        (records * 99).div_ceil(100) - 1
    };
    let p99_kl = kls.get(p99_index).copied().unwrap_or(0.0);

    Ok(Comparison {
        records,
        mean_kl,
        p99_kl,
        nll_delta: nll_delta / records as f64,
        top1_flips,
        top1_agreement: 1.0 - top1_flips as f64 / records as f64,
        near_tie_flips,
        far_flips: top1_flips - near_tie_flips,
    })
}

/// Reference argmax, runner-up index, and their logit values.
fn top_two(logits: &[f32], record: usize) -> Result<(usize, usize, f32, f32)> {
    let mut top1 = 0usize;
    let mut top2 = 0usize;
    let mut first = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(EngineError::Logits(format!(
                "record {record}: non-finite logit at {index}"
            )));
        }
        if value > first {
            second = first;
            top2 = top1;
            first = value;
            top1 = index;
        } else if value > second {
            second = value;
            top2 = index;
        }
    }
    Ok((top1, top2, first, second))
}

fn log_sum_exp(logits: &[f32], record: usize) -> Result<f64> {
    let (_, _, max, _) = top_two(logits, record)?;
    let mut sum = 0f64;
    for &value in logits {
        sum += f64::from(value - max).exp();
    }
    Ok(f64::from(max) + sum.ln())
}

/// Acceptance bounds read from `tests/floors/<model>.json`'s `gate` block.
#[derive(Debug, Clone, Deserialize)]
pub struct Gate {
    /// Minimum top-1 agreement, as a fraction.
    pub min_top1: f64,
    /// Maximum mean KL.
    pub max_mean_kl: f64,
    /// Maximum p99 KL.
    pub max_p99_kl: f64,
    /// Reference gap below which a top-1 flip is tolerated.
    #[serde(default)]
    pub near_tie: f32,
    /// Maximum number of flips outside the near-tie band.
    #[serde(default)]
    pub max_far_flips: usize,
}

#[derive(Deserialize)]
struct FloorFile {
    gate: Gate,
}

impl Gate {
    /// Load the `gate` block of a floor file, ignoring the surrounding schema.
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let floor: FloorFile = serde_json::from_str(&text)?;
        Ok(floor.gate)
    }

    /// Check a comparison, returning one message per violated bound.
    pub fn violations(&self, result: &Comparison) -> Vec<String> {
        let mut failures = Vec::new();
        if result.top1_agreement < self.min_top1 {
            failures.push(format!(
                "top-1 {:.6} < {:.6}",
                result.top1_agreement, self.min_top1
            ));
        }
        if result.mean_kl > self.max_mean_kl {
            failures.push(format!(
                "mean kl {:.6e} > {:.6e}",
                result.mean_kl, self.max_mean_kl
            ));
        }
        if result.p99_kl > self.max_p99_kl {
            failures.push(format!(
                "p99 kl {:.6e} > {:.6e}",
                result.p99_kl, self.max_p99_kl
            ));
        }
        if result.far_flips > self.max_far_flips {
            failures.push(format!(
                "far flips {} > {}",
                result.far_flips, self.max_far_flips
            ));
        }
        failures
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump(logits: &[&[f32]]) -> LogitDump {
        LogitDump {
            header: LogitHeader {
                model: "test/model".into(),
                revision: "deadbeef".into(),
                machine: "m3-max-40c".into(),
                dtype: "fp32".into(),
                engine: "test".into(),
                vocab: logits[0].len(),
                records: logits.len(),
            },
            records: logits
                .iter()
                .enumerate()
                .map(|(index, row)| LogitRecord {
                    prompt: 0,
                    position: index as u32,
                    logits: row.to_vec(),
                })
                .collect(),
        }
    }

    #[test]
    fn round_trips_through_disk() {
        let path = std::env::temp_dir().join(format!("oxide-logits-{}.bin", std::process::id()));
        let want = dump(&[&[1.0, 2.0, 3.0], &[0.5, -1.0, 4.0]]);
        want.write(&path).unwrap();
        let got = LogitDump::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(got.header.records, 2);
        assert_eq!(got.records[1].logits, vec![0.5, -1.0, 4.0]);
    }

    #[test]
    fn identical_logits_have_zero_distance() {
        let reference = dump(&[&[0.1, 0.2, 0.3]]);
        let result = compare(&reference, &reference, 0.0).unwrap();
        assert!(result.mean_kl.abs() < 1e-12);
        assert_eq!(result.top1_flips, 0);
        assert!(result.nll_delta.abs() < 1e-12);
    }

    #[test]
    fn kl_matches_hand_computation() {
        // Uniform reference vs p = [0.75, 0.25] candidate.
        // KL = 0.5 ln(2/3) + 0.5 ln 2 = 0.5 ln(4/3).
        let reference = dump(&[&[0.0, 0.0]]);
        let candidate = dump(&[&[3f32.ln(), 0.0]]);
        let result = compare(&reference, &candidate, 0.0).unwrap();
        let want = 0.5 * (4.0f64 / 3.0).ln();
        assert!((result.mean_kl - want).abs() < 1e-6, "{result:?}");
    }

    #[test]
    fn splits_flips_into_near_and_far() {
        let reference = dump(&[&[5.0, 4.99, 0.0], &[5.0, 0.0, 0.0]]);
        let candidate = dump(&[&[4.90, 5.0, 0.0], &[0.0, 5.0, 0.0]]);
        let result = compare(&reference, &candidate, 0.05).unwrap();
        assert_eq!(result.top1_flips, 2);
        assert_eq!(result.near_tie_flips, 1);
        assert_eq!(result.far_flips, 1);
    }

    #[test]
    fn gate_reports_each_violation() {
        let gate = Gate {
            min_top1: 0.99,
            max_mean_kl: 1e-6,
            max_p99_kl: 1e-6,
            near_tie: 0.0,
            max_far_flips: 0,
        };
        let reference = dump(&[&[5.0, 0.0]]);
        let candidate = dump(&[&[0.0, 5.0]]);
        let result = compare(&reference, &candidate, 0.0).unwrap();
        let failures = gate.violations(&result);
        assert_eq!(failures.len(), 4, "{failures:?}");
    }

    #[test]
    fn rejects_vocab_mismatch() {
        let reference = dump(&[&[0.0, 1.0]]);
        let candidate = dump(&[&[0.0, 1.0, 2.0]]);
        assert!(compare(&reference, &candidate, 0.0).is_err());
    }
}
