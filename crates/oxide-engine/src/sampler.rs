//! Token sampling.
//!
//! Order of operations is fixed: repetition penalty over the history, then
//! temperature, then top-k, top-p and min-p in descending-logit order. The
//! final draw consumes exactly one uniform value, so a seed and a token history
//! determine the output. `temperature == 0` is greedy and consumes no RNG.

use crate::rand::Rng64;

/// Sampling parameters. `temperature == 0` means greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    /// Softmax temperature; zero selects argmax.
    pub temperature: f32,
    /// Keep the best `k` candidates; zero disables the cut.
    pub top_k: usize,
    /// Nucleus probability in `(0, 1]`.
    pub top_p: f32,
    /// Minimum probability relative to the best candidate, in `[0, 1]`.
    pub min_p: f32,
    /// Repetition penalty applied to tokens already in the history (≥ 1).
    pub repetition_penalty: f32,
    /// Seed for the deterministic draw.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

/// Why a sample could not be produced.
#[derive(Debug, thiserror::Error)]
pub enum SampleError {
    /// No logits were supplied.
    #[error("cannot sample from empty logits")]
    Empty,

    /// A configuration value is outside its permitted range.
    #[error("invalid sampler config: {0}")]
    Config(String),

    /// A non-finite logit reached the sampler.
    #[error("logit at index {0} is not finite")]
    NonFinite(usize),
}

/// Stateful sampler; the RNG advances only on non-greedy draws.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: Rng64,
}

impl Sampler {
    /// Validate the configuration and seed the stream.
    pub fn new(config: SamplerConfig) -> Result<Self, SampleError> {
        if !config.temperature.is_finite() || config.temperature < 0.0 {
            return Err(SampleError::Config(format!(
                "temperature {} is not a finite non-negative value",
                config.temperature
            )));
        }
        if !(0.0 < config.top_p && config.top_p <= 1.0) {
            return Err(SampleError::Config(format!(
                "top_p {} is outside (0, 1]",
                config.top_p
            )));
        }
        if !(0.0..=1.0).contains(&config.min_p) {
            return Err(SampleError::Config(format!(
                "min_p {} is outside [0, 1]",
                config.min_p
            )));
        }
        if !config.repetition_penalty.is_finite() || config.repetition_penalty <= 0.0 {
            return Err(SampleError::Config(format!(
                "repetition_penalty {} must be finite and positive",
                config.repetition_penalty
            )));
        }
        Ok(Self {
            config,
            rng: Rng64::new(config.seed),
        })
    }

    /// Current configuration.
    #[must_use]
    pub fn config(&self) -> SamplerConfig {
        self.config
    }

    /// Rewind the stream with a new seed.
    pub fn reseed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = Rng64::new(seed);
    }

    /// Pick one token. `history` is the full token history used for the penalty.
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> Result<u32, SampleError> {
        if logits.is_empty() {
            return Err(SampleError::Empty);
        }
        for (index, value) in logits.iter().enumerate() {
            if !value.is_finite() {
                return Err(SampleError::NonFinite(index));
            }
        }

        if (self.config.repetition_penalty - 1.0).abs() > f32::EPSILON {
            for &token in history {
                let index = token as usize;
                if let Some(value) = logits.get_mut(index) {
                    *value = if *value > 0.0 {
                        *value / self.config.repetition_penalty
                    } else {
                        *value * self.config.repetition_penalty
                    };
                }
            }
        }

        if self.config.temperature == 0.0 {
            return Ok(argmax(logits));
        }

        let scale = 1.0 / self.config.temperature;
        for value in logits.iter_mut() {
            *value *= scale;
        }

        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        if self.config.top_k > 0 && self.config.top_k < order.len() {
            order.truncate(self.config.top_k);
        }

        let max = logits[order[0] as usize];
        let mut weights: Vec<f32> = order
            .iter()
            .map(|&index| (logits[index as usize] - max).exp())
            .collect();
        let sum: f32 = weights.iter().sum();

        if self.config.top_p < 1.0 {
            let mut cumulative = 0.0;
            let mut keep = weights.len();
            for (index, weight) in weights.iter().enumerate() {
                cumulative += weight / sum;
                if cumulative >= self.config.top_p {
                    keep = index + 1;
                    break;
                }
            }
            order.truncate(keep);
            weights.truncate(keep);
        }

        if self.config.min_p > 0.0 {
            let threshold = self.config.min_p * weights[0];
            let keep = weights
                .iter()
                .position(|weight| *weight < threshold)
                .unwrap_or(weights.len());
            order.truncate(keep.max(1));
            weights.truncate(keep.max(1));
        }

        let total: f32 = weights.iter().sum();
        let mut draw = self.rng.uniform() * total;
        for (position, weight) in weights.iter().enumerate() {
            if draw < *weight {
                return Ok(order[position]);
            }
            draw -= *weight;
        }
        order.last().copied().ok_or(SampleError::Empty)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greedy() -> Sampler {
        Sampler::new(SamplerConfig::default()).unwrap()
    }

    #[test]
    fn greedy_takes_argmax_without_rng() {
        let mut sampler = greedy();
        let mut logits = [0.1, 0.9, 0.2];
        assert_eq!(sampler.sample(&mut logits, &[]).unwrap(), 1);
        assert_eq!(sampler.sample(&mut logits, &[]).unwrap(), 1);
    }

    #[test]
    fn temperature_sampling_is_deterministic_per_seed() {
        let config = SamplerConfig {
            temperature: 1.0,
            seed: 11,
            ..SamplerConfig::default()
        };
        let mut a = Sampler::new(config).unwrap();
        let mut b = Sampler::new(config).unwrap();
        let mut logits_a = [1.0, 0.8, 0.5, 0.1];
        let mut logits_b = logits_a;
        for _ in 0..32 {
            assert_eq!(
                a.sample(&mut logits_a, &[]).unwrap(),
                b.sample(&mut logits_b, &[]).unwrap()
            );
            logits_a = [1.0, 0.8, 0.5, 0.1];
            logits_b = logits_a;
        }
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            seed: 5,
            ..SamplerConfig::default()
        })
        .unwrap();
        let mut logits = [0.2, 0.5, 0.1];
        for _ in 0..16 {
            assert_eq!(sampler.sample(&mut logits, &[]).unwrap(), 1);
        }
    }

    #[test]
    fn top_p_keeps_the_nucleus() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_p: 0.5,
            seed: 3,
            ..SamplerConfig::default()
        })
        .unwrap();
        // First token has p ≈ 0.73, so the nucleus is just that token.
        let mut logits = [10.0, 9.0, 0.0];
        for _ in 0..16 {
            assert_eq!(sampler.sample(&mut logits, &[]).unwrap(), 0);
        }
    }

    #[test]
    fn min_p_cuts_the_tail() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            min_p: 0.5,
            seed: 3,
            ..SamplerConfig::default()
        })
        .unwrap();
        // Second candidate is ~0.27× the best, below the 0.5 cutoff.
        let mut logits = [10.0, 9.0, 0.0];
        for _ in 0..16 {
            assert_eq!(sampler.sample(&mut logits, &[]).unwrap(), 0);
        }
    }

    #[test]
    fn repetition_penalty_shifts_greedy_choice() {
        let mut sampler = Sampler::new(SamplerConfig {
            repetition_penalty: 10.0,
            ..SamplerConfig::default()
        })
        .unwrap();
        let mut logits = [1.0, 1.0, 0.0];
        assert_eq!(sampler.sample(&mut logits, &[0]).unwrap(), 1);
    }

    #[test]
    fn rejects_empty_and_non_finite_logits() {
        let mut sampler = greedy();
        assert!(matches!(
            sampler.sample(&mut [], &[]),
            Err(SampleError::Empty)
        ));
        let mut logits = [0.0, f32::NAN];
        assert!(matches!(
            sampler.sample(&mut logits, &[]),
            Err(SampleError::NonFinite(1))
        ));
    }

    #[test]
    fn rejects_invalid_config() {
        assert!(
            Sampler::new(SamplerConfig {
                top_p: 0.0,
                ..SamplerConfig::default()
            })
            .is_err()
        );
        assert!(
            Sampler::new(SamplerConfig {
                temperature: -1.0,
                ..SamplerConfig::default()
            })
            .is_err()
        );
        assert!(
            Sampler::new(SamplerConfig {
                repetition_penalty: 0.0,
                ..SamplerConfig::default()
            })
            .is_err()
        );
    }
}
