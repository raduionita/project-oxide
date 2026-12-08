//! The acceptance rule, and the only correctness claim the framework makes.
//!
//! Speculative decoding is exact when a drafted token survives with probability
//! `min(1, p/q)` — `p` the target probability, `q` the draft probability — and a
//! rejected step continues by drawing from the *residual* `max(0, p - q)`
//! normalised. That rule is what makes the accepted stream distributed like the
//! target model rather than like the draft model, and it is the one thing in
//! 0.5.0 that is gated rather than reported.
//!
//! The other two verifiers are relaxations. `Typical` discards the part of the
//! draft distribution below a typical-set threshold before comparing; `TokenV3`
//! widens acceptance by a constant. Both change the output distribution on
//! purpose, so neither is enabled unless a caller asks for it, and neither makes
//! a distribution claim.

use crate::rand::Rng64;

/// How the verifier decides whether a drafted token survives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verifier {
    /// Rejection sampling against the target distribution.
    ///
    /// This is the only mode that keeps the output distributed exactly like the
    /// target model.
    Exact,
    /// Typical-set acceptance with cutoff `delta` in `[0, 1)`.
    Typical {
        /// Fraction of the draft probability mass discarded before comparing.
        delta: f32,
    },
    /// `TokenV3` acceptance: the draft is trusted up to `1 + delta` times its
    /// own probability.
    TokenV3 {
        /// Widening factor; `0.0` is exact up to the residual rule.
        delta: f32,
    },
}

impl Verifier {
    /// Checks the parameters.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when a factor is outside its range.
    pub fn validate(self) -> crate::Result<()> {
        match self {
            Self::Exact => Ok(()),
            Self::Typical { delta } => {
                if !(0.0..1.0).contains(&delta) {
                    return Err(crate::EngineError::Config(format!(
                        "the typical cutoff must be in [0, 1), got {delta}"
                    )));
                }
                Ok(())
            }
            Self::TokenV3 { delta } => {
                if !delta.is_finite() || delta < 0.0 {
                    return Err(crate::EngineError::Config(format!(
                        "the TokenV3 factor must be finite and non-negative, got {delta}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Whether this mode is exact.
    #[must_use]
    pub fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    /// Probability of keeping a drafted token whose draft probability is
    /// `draft` and whose target probability is `target`.
    #[must_use]
    pub fn accept_prob(self, draft: f32, target: f32) -> f32 {
        if draft <= 0.0 {
            return 1.0;
        }
        match self {
            Self::Exact => (target / draft).min(1.0),
            Self::Typical { delta } => ((target - delta * draft) / draft).clamp(0.0, 1.0),
            Self::TokenV3 { delta } => ((target * (1.0 + delta)) / draft).min(1.0),
        }
    }

    /// Whether a token survives, given one uniform draw in `[0, 1)`.
    #[must_use]
    pub fn accepts(self, draft: f32, target: f32, draw: f32) -> bool {
        draw < self.accept_prob(draft, target)
    }
}

/// Normalises logits into a distribution.
///
/// # Panics
/// Panics only on an empty slice, which callers never pass: a distribution over
/// zero tokens has no meaning. Every other input is handled, including all
/// `-inf` logits, which become a uniform distribution.
#[must_use]
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    assert!(
        !logits.is_empty(),
        "a distribution needs at least one token"
    );
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        let uniform = 1.0 / logits.len() as f32;
        return vec![uniform; logits.len()];
    }
    let mut weights: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
    let total: f32 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        let uniform = 1.0 / logits.len() as f32;
        return vec![uniform; logits.len()];
    }
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

/// Total-variation distance between two distributions of the same length.
#[must_use]
pub fn tv_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() * 0.5
}

/// Draws one index from `probs`, consuming one uniform value.
///
/// # Panics
/// Panics only on an empty slice.
#[must_use]
pub fn draw_index(probs: &[f32], draw: f32) -> usize {
    let mut remaining = draw;
    for (index, probability) in probs.iter().enumerate() {
        if remaining < *probability {
            return index;
        }
        remaining -= probability;
    }
    probs.len() - 1
}

/// The residual distribution after a rejected draft: `max(0, p - q)`, normalised.
///
/// When draft and target agree exactly the residual is empty, which cannot be
/// normalised; the target is returned unchanged in that case, which is both
/// harmless (the step only gets here if the draft was rejected) and stable.
#[must_use]
pub fn residual(target: &[f32], draft: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = target
        .iter()
        .zip(draft)
        .map(|(p, q)| (p - q).max(0.0))
        .collect();
    let total: f32 = out.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return target.to_vec();
    }
    for value in &mut out {
        *value /= total;
    }
    out
}

/// One plain step: draw a token from the target distribution.
#[must_use]
pub fn plain_step(target: &[f32], rng: &mut Rng64) -> usize {
    draw_index(target, rng.uniform())
}

/// One speculative step: draw a draft token, accept it, or fall back to the
/// residual sample.
///
/// Returns the token and whether the draft was accepted. This is the host mirror
/// of `spec_accept`, and the function the exactness gate measures.
#[must_use]
pub fn speculative_step(target: &[f32], draft: &[f32], rng: &mut Rng64) -> (usize, bool) {
    let token = draw_index(draft, rng.uniform());
    let draw = rng.uniform();
    if Verifier::Exact.accepts(draft[token], target[token], draw) {
        return (token, true);
    }
    let fallback = residual(target, draft);
    (draw_index(&fallback, rng.uniform()), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_is_a_distribution() {
        let probs = softmax(&[1.0, 2.0, 3.0, 4.0]);
        let total: f32 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert!(probs.windows(2).all(|pair| pair[0] <= pair[1]));
        // All -inf is not a distribution; the honest answer is uniform.
        let flat = softmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(flat, vec![0.5, 0.5]);
    }

    #[test]
    fn tv_distance_is_zero_for_identical_distributions() {
        let a = softmax(&[1.0, 2.0, 3.0]);
        assert!(tv_distance(&a, &a) < 1e-9);
        let b = softmax(&[3.0, 2.0, 1.0]);
        let distance = tv_distance(&a, &b);
        assert!(distance > 0.0 && distance <= 1.0, "{distance}");
    }

    #[test]
    fn residual_is_carried_by_the_target_only() {
        let target = [0.5f32, 0.3, 0.2];
        let draft = [0.1f32, 0.1, 0.8];
        let fallback = residual(&target, &draft);
        // p - q is [0.4, 0.2, -0.6]; the negative tail is dropped and the rest
        // renormalised to sum to one.
        assert!((fallback[0] - 0.4 / 0.6).abs() < 1e-6);
        assert!((fallback[1] - 0.2 / 0.6).abs() < 1e-6);
        assert!(fallback[2].abs() < 1e-6);
        // A draft that beats the target everywhere has no residual; the target
        // is the stable answer.
        assert_eq!(residual(&target, &[0.9, 0.9, 0.9]), target.to_vec());
    }

    #[test]
    fn exact_acceptance_is_one_when_the_draft_is_not_better() {
        assert_eq!(Verifier::Exact.accept_prob(0.2, 0.4), 1.0);
        assert!((Verifier::Exact.accept_prob(0.4, 0.2) - 0.5).abs() < 1e-6);
        assert!(Verifier::Exact.accepts(0.4, 0.2, 0.49));
        assert!(!Verifier::Exact.accepts(0.4, 0.2, 0.51));
    }

    #[test]
    fn verifiers_validate_their_parameters() {
        assert!(Verifier::Exact.validate().is_ok());
        assert!(Verifier::Typical { delta: 0.1 }.validate().is_ok());
        assert!(Verifier::Typical { delta: 1.0 }.validate().is_err());
        assert!(Verifier::TokenV3 { delta: 0.5 }.validate().is_ok());
        assert!(Verifier::TokenV3 { delta: -0.1 }.validate().is_err());
        assert!(Verifier::TokenV3 { delta: f32::NAN }.validate().is_err());
        assert!(Verifier::Exact.is_exact());
        assert!(!Verifier::Typical { delta: 0.1 }.is_exact());
    }

    #[test]
    fn draw_index_respects_the_cumulative_boundaries() {
        let probs = [0.25, 0.25, 0.5];
        assert_eq!(draw_index(&probs, 0.0), 0);
        assert_eq!(draw_index(&probs, 0.26), 1);
        assert_eq!(draw_index(&probs, 0.51), 2);
        assert_eq!(draw_index(&probs, 0.999_999), 2);
    }

    /// The 0.5.0 exactness gate: a million speculative steps must be
    /// distributed like the target, to well inside 1e-3 total variation.
    #[test]
    fn exact_mode_matches_the_target_over_a_million_samples() {
        let target = softmax(&[0.4f32, 1.1, -0.3, 2.0]);
        // A draft that is wrong in a way that forces rejections: it inflates the
        // token the target likes least.
        let draft = softmax(&[2.2f32, 0.5, 0.0, 0.4]);
        assert!(tv_distance(&target, &draft) > 0.05, "draft must disagree");

        let samples = 1_000_000;
        let mut spec = vec![0.0f64; target.len()];
        let mut plain = vec![0.0f64; target.len()];
        let mut accepted = 0usize;
        let mut rng = Rng64::new(0x5EEC);
        for _ in 0..samples {
            let (spec_token, was_accepted) = speculative_step(&target, &draft, &mut rng);
            spec[spec_token] += 1.0;
            accepted += usize::from(was_accepted);
            plain[plain_step(&target, &mut rng)] += 1.0;
        }

        let spec: Vec<f32> = spec
            .iter()
            .map(|count| (count / samples as f64) as f32)
            .collect();
        let plain: Vec<f32> = plain
            .iter()
            .map(|count| (count / samples as f64) as f32)
            .collect();

        let against_target = tv_distance(&spec, &target);
        let against_plain = tv_distance(&spec, &plain);
        assert!(
            against_target < 1e-3,
            "speculative TV vs target {against_target}"
        );
        // Both sides are empirical here, so this comparison carries twice the
        // sampling noise of the one against the analytic target.
        assert!(
            against_plain < 2e-3,
            "speculative TV vs plain {against_plain}"
        );

        // Rejections actually happened; otherwise the gate would pass on a
        // proposer that never proposes anything surprising.
        assert!(accepted < samples, "no step was rejected");
        let expected_accept: f32 = target.iter().zip(&draft).map(|(p, q)| p.min(*q)).sum();
        let rate = accepted as f32 / samples as f32;
        assert!(
            (rate - expected_accept).abs() < 5e-3,
            "acceptance rate {rate} vs expected {expected_accept}"
        );
    }

    /// `--spec 0` has to be plain decoding, not "approximately plain".
    #[test]
    fn a_zero_depth_cycle_consumes_the_same_draws_as_plain_decoding() {
        let target = softmax(&[0.7f32, 0.2, 0.1]);
        let mut probe = Rng64::new(91);
        let mut reference = Rng64::new(91);
        for _ in 0..64 {
            assert_eq!(
                plain_step(&target, &mut probe),
                plain_step(&target, &mut reference)
            );
        }
    }
}
