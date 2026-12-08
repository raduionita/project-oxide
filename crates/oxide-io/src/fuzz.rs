//! Deterministic, in-process fuzzing for the file-format parsers.
//!
//! The parsers that accept bytes from disk — `config.json`, a safetensors
//! header, a slab manifest, and the config schema through the fingerprint — are
//! the ones that see attacker-controlled input, and they are the ones a fuzzer
//! must hammer. The harness is deterministic from a seed, so a failure is
//! reproducible from `(seed, iteration)` alone, and it lives in the library
//! rather than in `cargo-fuzz` so it runs on stable Rust with no extra toolchain.
//!
//! The contract is narrow and absolute: **no input may panic**. Every case is
//! parsed and the result dropped; a panic aborts the process (release builds use
//! `panic = "abort"`), which is what makes the gate meaningful.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::config::ModelConfig;
use crate::fingerprint::ModelFingerprint;
use crate::safetensors::SafetensorsHeader;
use crate::slab::SlabIndex;

/// Largest mutated input the harness will build, in bytes.
pub const MAX_INPUT: usize = 8 * 1024;

/// Largest header length the harness pretends a file has.
pub const MAX_FILE_LEN: u64 = 1 << 32;

/// Bytes that change a parse outcome more often than a random byte does.
const ALPHABET: &[u8] = b"{}[]\":,0123456789-+eE.tf\0\xff";

/// What one fuzz run did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FuzzReport {
    /// Iterations requested.
    pub iterations: u64,
    /// Inputs parsed (two per iteration: a structured case and raw noise).
    pub cases: u64,
    /// Parses that accepted the input.
    pub accepted: u64,
    /// Parses that rejected the input.
    pub rejected: u64,
    /// Wall time.
    pub elapsed: Duration,
}

impl FuzzReport {
    /// Cases per second.
    #[must_use]
    pub fn per_second(&self) -> f64 {
        let seconds = self.elapsed.as_secs_f64();
        if seconds == 0.0 {
            0.0
        } else {
            self.cases as f64 / seconds
        }
    }
}

/// Deterministic xorshift64* generator; no dependency, identical on every host.
#[derive(Debug, Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() % bound as u64) as usize
        }
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
}

/// Runs `iterations` deterministic cases against every parser.
///
/// # Panics
/// Panics only if a parser panics, which is exactly the failure this exists to
/// detect.
#[must_use]
pub fn run(iterations: u64, seed: u64) -> FuzzReport {
    let mut report = FuzzReport {
        iterations,
        ..FuzzReport::default()
    };
    let started = Instant::now();
    let mut rng = Rng::new(seed);
    let origin = Path::new("<fuzz>");

    let config_seed = br#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":32768,"torch_dtype":"bfloat16","tie_word_embeddings":false,"num_experts":8,"num_experts_per_tok":2}"#.to_vec();
    let safetensors_seed = br#"{"weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]},"__metadata__":{"format":"pt"}}"#.to_vec();
    let slab_seed =
        SlabIndex::from_payload("fuzz-model", &[("weight", &[0u8; 16]), ("bias", &[1u8; 4])])
            .encode()
            .unwrap_or_default();

    for iteration in 0..iterations {
        // Every fourth iteration is pure noise; the rest mutate a valid document
        // so the fuzzer spends its time inside the parser rather than at the
        // first JSON token.
        let target = iteration % 4;
        let input = if target == 3 {
            noise(&mut rng)
        } else {
            let seed_bytes = match target {
                0 => &config_seed,
                1 => &safetensors_seed,
                _ => &slab_seed,
            };
            mutate(seed_bytes, &mut rng)
        };
        let file_len = match rng.next() % 4 {
            0 => input.len() as u64,
            1 => rng.next() % MAX_FILE_LEN,
            2 => (input.len() as u64).saturating_add(rng.next() % 4096),
            _ => u64::MAX,
        };

        // Structured case.
        record(
            &mut report,
            &parse_structured(target, &input, file_len, origin),
        );
        // The same bytes through every other parser: a slab manifest is also
        // JSON-ish input to the config parser, and a valid header is not.
        let other = (target + 1) % 3;
        record(
            &mut report,
            &parse_structured(other, &input, file_len, origin),
        );
        report.cases += 2;
    }

    report.elapsed = started.elapsed();
    report
}

fn parse_structured(
    target: u64,
    input: &[u8],
    file_len: u64,
    origin: &Path,
) -> std::result::Result<(), crate::error::IoError> {
    match target {
        0 => ModelConfig::from_slice(input, origin).map(|_| ()),
        1 => SafetensorsHeader::parse(input, file_len, origin).map(|_| ()),
        _ => SlabIndex::parse(input, file_len).map(|_| ()),
    }
}

fn record(report: &mut FuzzReport, outcome: &std::result::Result<(), crate::error::IoError>) {
    match outcome {
        Ok(()) => report.accepted += 1,
        Err(_) => report.rejected += 1,
    }
}

/// Random bytes with a length drawn from a distribution that favours small
/// inputs but still reaches the cap.
fn noise(rng: &mut Rng) -> Vec<u8> {
    let len = match rng.next() % 8 {
        0 => rng.below(64),
        1 | 2 => rng.below(512),
        3 | 4 => rng.below(2048),
        5 | 6 => rng.below(4096),
        _ => rng.below(MAX_INPUT + 1),
    };
    (0..len).map(|_| rng.byte()).collect()
}

/// Applies one to eight random mutations to a valid document.
fn mutate(seed: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    if bytes.is_empty() {
        return noise(rng);
    }
    // Bias towards structural bytes; a random byte inside a long run of the same
    // value rarely changes a parse outcome.
    let mutations = 1 + rng.below(8);
    for _ in 0..mutations {
        if bytes.is_empty() {
            bytes.push(rng.byte());
            continue;
        }
        match rng.next() % 6 {
            0 => {
                let at = rng.below(bytes.len());
                bytes[at] = rng.byte();
            }
            1 => {
                let at = rng.below(bytes.len());
                bytes[at] = ALPHABET[rng.below(ALPHABET.len())];
            }
            2 => {
                let at = rng.below(bytes.len());
                bytes.insert(at, rng.byte());
            }
            3 => {
                let at = rng.below(bytes.len());
                bytes.remove(at);
            }
            4 => {
                let at = rng.below(bytes.len());
                bytes[at] = bytes[at].wrapping_add(1);
            }
            _ => {
                let at = rng.below(bytes.len());
                let take = rng.below(bytes.len() - at + 1);
                let copy = bytes[at..at + take].to_vec();
                let into = rng.below(bytes.len() + 1);
                bytes.splice(into..into, copy);
            }
        }
        if bytes.len() > MAX_INPUT {
            bytes.truncate(MAX_INPUT);
        }
    }
    bytes
}

/// Fuzzes the fingerprint parser, which wraps the config parser plus a hash.
///
/// Kept separate because it is a second entry point with its own bounds checks.
#[must_use]
pub fn fingerprint_run(iterations: u64, seed: u64) -> FuzzReport {
    let mut report = FuzzReport {
        iterations: iterations.saturating_mul(2),
        ..FuzzReport::default()
    };
    let started = Instant::now();
    let mut rng = Rng::new(seed);
    let origin = Path::new("<fuzz-fingerprint>");
    let seed_config = br#"{"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"vocab_size":151936,"num_experts":8,"num_experts_per_tok":2}"#.to_vec();
    for _ in 0..iterations {
        let input = mutate(&seed_config, &mut rng);
        match ModelFingerprint::from_config_slice(&input, origin) {
            Ok(_) => report.accepted += 1,
            Err(_) => report.rejected += 1,
        }
        let noise = noise(&mut rng);
        match ModelFingerprint::from_config_slice(&noise, origin) {
            Ok(_) => report.accepted += 1,
            Err(_) => report.rejected += 1,
        }
        report.cases += 2;
    }
    report.elapsed = started.elapsed();
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thousand_cases_parse_without_panicking() {
        let report = run(1_000, 0x5eed);
        assert_eq!(report.iterations, 1_000);
        assert_eq!(report.cases, 2_000);
        assert_eq!(report.accepted + report.rejected, report.cases);
        assert!(
            report.accepted > 0,
            "the seeds must produce some valid parses"
        );
        let again = run(1_000, 0x5eed);
        assert_eq!(
            (report.accepted, report.rejected),
            (again.accepted, again.rejected),
            "the harness is deterministic"
        );
        let other = run(1_000, 0x0d15_ea5e);
        assert_ne!(
            (report.accepted, report.rejected),
            (other.accepted, other.rejected),
            "a different seed explores different inputs"
        );
        assert!(report.per_second() > 0.0);
    }

    #[test]
    fn the_fingerprint_entry_point_is_covered_too() {
        let report = fingerprint_run(500, 7);
        assert_eq!(report.cases, 1_000);
        assert_eq!(report.accepted + report.rejected, report.cases);
        assert!(report.accepted > 0);
    }

    #[test]
    fn a_mutation_changes_the_seed_and_stays_bounded() {
        let mut rng = Rng::new(3);
        let seed = vec![b'a'; 64];
        let mutated = mutate(&seed, &mut rng);
        assert!(mutated.len() <= MAX_INPUT);
        assert_ne!(mutated, seed);
        assert!(noise(&mut rng).len() <= MAX_INPUT);
        assert!(mutate(&[], &mut rng).len() <= MAX_INPUT);
        assert_eq!(Rng::new(0).below(0), 0);
    }
}
