//! The layer-schedule executor for looped layer blocks.
//!
//! Some architectures run a contiguous range of layers more than once. Rather
//! than duplicating two hundred layers in the graph, the checkpoint declares a
//! range that is visited `passes` times, with the state mixed between visits and
//! a separate KV index per pass so that the attention cache of pass `p` is never
//! confused with the one written by pass `p - 1`.
//!
//! This module is the **mechanism**, not the binding. It owns:
//!
//! - the layer range and how many times it is visited,
//! - the per-pass KV offset arithmetic,
//! - the mixer applied to the state between passes,
//! - early exit when the model's confidence is high enough.
//!
//! It does not own weights, shapes, or Metal. A model update binds a real layer
//! range and a real KV plane by supplying a *stage* closure that runs one pass
//! and, when halting is enabled, reports that pass's logits. Keeping the stage a
//! closure rather than a trait means the loop can be exercised with a synthetic
//! state in a unit test, which is exactly how its correctness gate is measured:
//! a two-pass loop must be bitwise identical to writing the passes out by hand.

use crate::error::{EngineError, Result};

/// What one visit to a looped layer range looks like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassSchedule {
    /// Zero-based pass number.
    pub pass: usize,
    /// Total passes this loop makes, so a stage can tell it is on the last one.
    pub pass_count: usize,
    /// First layer of the range, inclusive.
    pub start_layer: usize,
    /// Last layer of the range, exclusive.
    pub end_layer: usize,
    /// Base of this pass's KV indices: `pass * layer_count`.
    ///
    /// The absolute index of layer `l` in pass `p` is `base + (l - start_layer)`,
    /// which [`PassSchedule::kv_index`] computes. Adding the model's own KV base
    /// to it is the binding's job.
    pub kv_offset: usize,
}

impl PassSchedule {
    /// Number of layers in the range.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.end_layer.saturating_sub(self.start_layer)
    }

    /// Whether this is the final pass.
    #[must_use]
    pub fn is_last(&self) -> bool {
        self.pass + 1 == self.pass_count
    }

    /// KV index of `layer` within this pass, relative to the loop's KV base.
    ///
    /// # Panics
    /// Panics when `layer` is outside the range. This is an index arithmetic
    /// helper used by stages that already iterate the range; a scheduler bug
    /// that calls it with a foreign layer should fail loudly rather than write
    /// another layer's cache.
    #[must_use]
    pub fn kv_index(&self, layer: usize) -> usize {
        assert!(
            (self.start_layer..self.end_layer).contains(&layer),
            "layer {layer} is outside the looped range {}..{}",
            self.start_layer,
            self.end_layer
        );
        self.kv_offset + (layer - self.start_layer)
    }
}

/// How the state is mixed when a pass hands over to the next.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Mixer {
    /// Pass the state through unchanged.
    #[default]
    None,
    /// Blend the finished pass with the state it started from:
    /// `state = weight * state + (1 - weight) * before`.
    ///
    /// A model binds this to whatever gate it learned; the executor only needs
    /// to know that mixing is a convex combination, which is what keeps loop
    /// adapters stable over many passes.
    Convex { weight: f32 },
}

impl Mixer {
    /// The weight applied to the finished pass. [`Mixer::None`] reports `0.0`
    /// and is skipped entirely by the executor.
    #[must_use]
    pub fn weight(self) -> f32 {
        match self {
            Mixer::None => 0.0,
            Mixer::Convex { weight } => weight,
        }
    }

    fn validate(self) -> Result<()> {
        match self {
            Mixer::None => Ok(()),
            Mixer::Convex { weight } => {
                if (0.0..=1.0).contains(&weight) {
                    Ok(())
                } else {
                    Err(EngineError::Config(format!(
                        "loop mixer weight {weight} is outside 0..=1"
                    )))
                }
            }
        }
    }
}

/// When the loop may stop before its last pass.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum HaltPolicy {
    /// Always run every pass. No logits are needed.
    #[default]
    Fixed,
    /// Stop once the top token's probability reaches `threshold`.
    Confidence { threshold: f32, min_passes: usize },
    /// Stop once the distribution's normalized entropy drops to `threshold`.
    Entropy { threshold: f32, min_passes: usize },
}

impl HaltPolicy {
    /// Passes that must always run before halting is considered.
    #[must_use]
    pub fn min_passes(self) -> usize {
        match self {
            HaltPolicy::Fixed => usize::MAX,
            HaltPolicy::Confidence { min_passes, .. } | HaltPolicy::Entropy { min_passes, .. } => {
                min_passes
            }
        }
    }

    /// Whether this policy needs the stage to return logits.
    #[must_use]
    pub fn needs_logits(self) -> bool {
        !matches!(self, HaltPolicy::Fixed)
    }

    fn validate(self) -> Result<()> {
        match self {
            HaltPolicy::Fixed => Ok(()),
            HaltPolicy::Confidence {
                threshold,
                min_passes,
            }
            | HaltPolicy::Entropy {
                threshold,
                min_passes,
            } => {
                if !threshold.is_finite() {
                    return Err(EngineError::Config(
                        "loop halt threshold must be finite".to_string(),
                    ));
                }
                if min_passes == 0 {
                    return Err(EngineError::Config(
                        "loop halting needs at least one pass".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// The loop a checkpoint declares over a contiguous layer range.
///
/// `mixers[i]` is applied after pass `i`, so a `passes`-pass loop has at most
/// `passes - 1` mixers; a missing tail simply means "no mixing".
#[derive(Debug, Clone, PartialEq)]
pub struct LoopSpec {
    /// First layer of the range, inclusive.
    pub start_layer: usize,
    /// Last layer of the range, exclusive.
    pub end_layer: usize,
    /// How many times the range is visited.
    pub passes: usize,
    /// Mixer applied after each pass but the last.
    pub mixers: Vec<Mixer>,
    /// Early-exit rule.
    pub halt_policy: HaltPolicy,
}

impl LoopSpec {
    /// A loop over `start_layer..end_layer` visited `passes` times, with no
    /// mixing and no early exit.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the range is empty or the pass count
    /// is zero.
    pub fn new(start_layer: usize, end_layer: usize, passes: usize) -> Result<Self> {
        let spec = Self {
            start_layer,
            end_layer,
            passes,
            mixers: Vec::new(),
            halt_policy: HaltPolicy::Fixed,
        };
        spec.validate(end_layer)?;
        Ok(spec)
    }

    /// Sets the per-pass mixers.
    #[must_use]
    pub fn with_mixers(mut self, mixers: Vec<Mixer>) -> Self {
        self.mixers = mixers;
        self
    }

    /// Sets the early-exit rule.
    #[must_use]
    pub fn with_halt_policy(mut self, halt_policy: HaltPolicy) -> Self {
        self.halt_policy = halt_policy;
        self
    }

    /// Layers visited per pass.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.end_layer.saturating_sub(self.start_layer)
    }

    /// Size of the KV plane the loop needs: layers times passes.
    #[must_use]
    pub fn kv_span(&self) -> usize {
        self.layer_count().saturating_mul(self.passes)
    }

    /// Checks the spec against the model's layer count.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the range is empty or runs past the
    /// model, the pass count is zero, more mixers are given than there are
    /// hand-overs, or a mixer or halt threshold is out of range.
    pub fn validate(&self, total_layers: usize) -> Result<()> {
        if self.start_layer >= self.end_layer {
            return Err(EngineError::Config(format!(
                "loop range {}..{} is empty",
                self.start_layer, self.end_layer
            )));
        }
        if self.end_layer > total_layers {
            return Err(EngineError::Config(format!(
                "loop range {}..{} exceeds the model's {total_layers} layers",
                self.start_layer, self.end_layer
            )));
        }
        if self.passes == 0 {
            return Err(EngineError::Config(
                "a layer loop must run at least one pass".to_string(),
            ));
        }
        if self.mixers.len() > self.passes - 1 {
            return Err(EngineError::Config(format!(
                "{} mixers for {} passes; at most {} are applied",
                self.mixers.len(),
                self.passes,
                self.passes - 1
            )));
        }
        for mixer in &self.mixers {
            mixer.validate()?;
        }
        self.halt_policy.validate()?;
        if self.halt_policy.needs_logits() && self.halt_policy.min_passes() > self.passes {
            return Err(EngineError::Config(format!(
                "halting needs {} passes but the loop makes {}",
                self.halt_policy.min_passes(),
                self.passes
            )));
        }
        Ok(())
    }

    /// Every pass, in order, with its layer range and KV offset.
    pub fn iter_passes(&self) -> impl Iterator<Item = PassSchedule> + '_ {
        let layers = self.layer_count();
        (0..self.passes).map(move |pass| PassSchedule {
            pass,
            pass_count: self.passes,
            start_layer: self.start_layer,
            end_layer: self.end_layer,
            kv_offset: pass * layers,
        })
    }

    /// KV index of `layer` in `pass`, relative to the loop's KV base.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the pass or layer is outside the
    /// loop.
    pub fn kv_index(&self, pass: usize, layer: usize) -> Result<usize> {
        if pass >= self.passes {
            return Err(EngineError::Config(format!(
                "pass {pass} is outside a {}-pass loop",
                self.passes
            )));
        }
        if layer < self.start_layer || layer >= self.end_layer {
            return Err(EngineError::Config(format!(
                "layer {layer} is outside the looped range {}..{}",
                self.start_layer, self.end_layer
            )));
        }
        Ok(pass * self.layer_count() + (layer - self.start_layer))
    }
}

/// What the loop did.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopOutcome {
    /// Passes actually executed, which is less than `passes` after early exit.
    pub passes_run: usize,
    /// Whether early exit stopped the loop.
    pub halted: bool,
    /// Logits from the last executed pass, when the stage reported them.
    pub logits: Option<Vec<f32>>,
}

/// Drives a [`LoopSpec`] over a caller-supplied state.
#[derive(Debug, Clone)]
pub struct LoopExecutor {
    spec: LoopSpec,
}

impl LoopExecutor {
    /// Creates an executor after checking the spec against the model.
    ///
    /// # Errors
    /// As [`LoopSpec::validate`].
    pub fn new(spec: LoopSpec, total_layers: usize) -> Result<Self> {
        spec.validate(total_layers)?;
        Ok(Self { spec })
    }

    /// The spec being driven.
    #[must_use]
    pub fn spec(&self) -> &LoopSpec {
        &self.spec
    }

    /// Runs the loop.
    ///
    /// `stage` runs one pass over its layer range, mutating the state, and
    /// returns that pass's logits when the model can produce them (mandatory
    /// when halting is enabled). `blend` applies a mixer: it receives the state,
    /// the snapshot taken before the pass, and the mixer weight, and is called
    /// between passes only — never after the last one, because there is no next
    /// pass to carry the result into.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when halting is enabled and a pass
    /// reports no logits, or whatever the stage and blend closures return.
    pub fn run<S: Clone>(
        &self,
        state: &mut S,
        run_pass: impl FnMut(&mut S, &PassSchedule) -> Result<Option<Vec<f32>>>,
        blend: impl FnMut(&mut S, &S, f32) -> Result<()>,
    ) -> Result<LoopOutcome> {
        self.run_with_cancel(state, None, run_pass, blend)
    }

    /// Runs the pass schedule, checking `cancel` before every pass.
    ///
    /// # Errors
    /// Returns [`EngineError::Cancelled`] when the token is set, and otherwise
    /// the same errors as [`Self::run`].
    pub fn run_with_cancel<S: Clone>(
        &self,
        state: &mut S,
        cancel: Option<&crate::cancel::CancelToken>,
        mut run_pass: impl FnMut(&mut S, &PassSchedule) -> Result<Option<Vec<f32>>>,
        mut blend: impl FnMut(&mut S, &S, f32) -> Result<()>,
    ) -> Result<LoopOutcome> {
        let spec = &self.spec;
        let mut passes_run = 0usize;
        let mut halt = false;
        let mut logits: Option<Vec<f32>> = None;

        for schedule in spec.iter_passes() {
            if let Some(cancel) = cancel {
                cancel.check()?;
            }
            // The snapshot exists so a mixer can reach the state this pass began
            // with; cloning is cheap relative to a layer, and it keeps the stage
            // free of bookkeeping.
            let before = state.clone();
            let reported = run_pass(state, &schedule)?;
            passes_run += 1;
            if spec.halt_policy.needs_logits() && reported.is_none() {
                return Err(EngineError::Config(format!(
                    "pass {} reported no logits while halting is enabled",
                    schedule.pass
                )));
            }
            if let Some(reported) = reported {
                logits = Some(reported);
            }

            if schedule.is_last() {
                break;
            }
            if let Some(mixer) = spec.mixers.get(schedule.pass) {
                if *mixer != Mixer::None {
                    blend(state, &before, mixer.weight())?;
                }
            }
            if should_halt(spec.halt_policy, passes_run, logits.as_deref()) {
                halt = true;
                break;
            }
        }

        Ok(LoopOutcome {
            passes_run,
            halted: halt,
            logits,
        })
    }
}

fn should_halt(policy: HaltPolicy, passes_run: usize, logits: Option<&[f32]>) -> bool {
    match policy {
        HaltPolicy::Fixed => false,
        HaltPolicy::Confidence {
            threshold,
            min_passes,
        } => passes_run >= min_passes && logits.is_some_and(|l| confidence(l) >= threshold),
        HaltPolicy::Entropy {
            threshold,
            min_passes,
        } => passes_run >= min_passes && logits.is_some_and(|l| normalized_entropy(l) <= threshold),
    }
}

/// Probability of the top token.
///
/// Returns `0.0` for an empty, non-finite or degenerate distribution, which
/// makes "the model is not confident" the safe default.
#[must_use]
pub fn confidence(logits: &[f32]) -> f32 {
    probabilities(logits).map_or(0.0, |(top, _)| top)
}

/// Shannon entropy of the distribution divided by `ln(vocab)`, in `0..=1`.
///
/// A uniform distribution returns `1.0` and a one-hot distribution returns
/// `0.0`. Returns `0.0` when the distribution is degenerate or has fewer than
/// two entries.
#[must_use]
pub fn normalized_entropy(logits: &[f32]) -> f32 {
    let Some((_, entropy)) = probabilities(logits) else {
        return 0.0;
    };
    let vocab = logits.len();
    if vocab < 2 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)] // vocab is a vocabulary size
    let ceiling = (vocab as f64).ln();
    if ceiling <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)] // the ratio is in 0..=1
    let normalized = (entropy / ceiling) as f32;
    normalized.clamp(0.0, 1.0)
}

/// Top probability and entropy, or `None` when the distribution is unusable.
fn probabilities(logits: &[f32]) -> Option<(f32, f64)> {
    if logits.is_empty() {
        return None;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return None;
    }
    let mut total = 0.0f32;
    let mut top = 0.0f32;
    for &value in logits {
        let weight = (value - max).exp();
        total += weight;
        if weight > top {
            top = weight;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let mut entropy = 0.0f64;
    for &value in logits {
        let weight = f64::from((value - max).exp() / total);
        if weight > 0.0 {
            entropy -= weight * weight.ln();
        }
    }
    Some((top / total, entropy))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One deterministic layer step, shared by the executor and the manual
    /// unroll so the comparison is a test of scheduling, not of arithmetic.
    fn apply_layer(state: &mut [f32], layer: usize) {
        for (index, value) in state.iter_mut().enumerate() {
            let drive = layer as f32 * 0.031_25 + index as f32 * 1.0e-4;
            *value = (*value * 1.5 + drive).sin();
        }
    }

    fn initial() -> Vec<f32> {
        (0..8).map(|index| index as f32 * 0.125 - 0.5).collect()
    }

    // The signature is dictated by `LoopExecutor::run`, which hands the stage a
    // `&mut Vec<f32>` state and expects a `Result` it can propagate.
    #[allow(clippy::unnecessary_wraps, clippy::ptr_arg)]
    fn stage_all(state: &mut Vec<f32>, schedule: &PassSchedule) -> Result<Option<Vec<f32>>> {
        for layer in schedule.start_layer..schedule.end_layer {
            apply_layer(state, layer);
        }
        Ok(None)
    }

    #[test]
    fn two_passes_match_a_manually_unrolled_loop() {
        let spec = LoopSpec::new(2, 5, 2).expect("spec");
        let executor = LoopExecutor::new(spec, 8).expect("executor");

        let mut got = initial();
        let outcome = executor
            .run(&mut got, stage_all, |_, _, _| Ok(()))
            .expect("run");

        let mut want = initial();
        for _ in 0..2 {
            for layer in 2..5 {
                apply_layer(&mut want, layer);
            }
        }

        assert_eq!(outcome.passes_run, 2);
        assert!(!outcome.halted);
        assert!(outcome.logits.is_none());
        // Bitwise, not approximate: the loop must not reorder or reassociate.
        assert_eq!(got, want, "loop diverged from the unrolled passes");
    }

    #[test]
    fn kv_offsets_are_distinct_per_pass() {
        let spec = LoopSpec::new(2, 5, 3).expect("spec");
        let offsets: Vec<usize> = spec.iter_passes().map(|pass| pass.kv_offset).collect();
        assert_eq!(offsets, vec![0, 3, 6]);
        assert_eq!(spec.kv_span(), 9);

        let mut seen = Vec::new();
        for pass in 0..3 {
            for layer in 2..5 {
                seen.push(spec.kv_index(pass, layer).expect("kv index"));
            }
        }
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        // Out-of-range arguments are refused rather than wrapped.
        assert!(spec.kv_index(3, 2).is_err());
        assert!(spec.kv_index(0, 5).is_err());
        assert!(spec.kv_index(0, 1).is_err());
    }

    #[test]
    fn mixers_apply_between_passes_only() {
        let spec = LoopSpec::new(2, 5, 2)
            .expect("spec")
            .with_mixers(vec![Mixer::Convex { weight: 0.25 }]);
        let executor = LoopExecutor::new(spec, 8).expect("executor");

        let mut got = initial();
        let mut blends = 0usize;
        let outcome = executor
            .run(&mut got, stage_all, |state, before, weight| {
                blends += 1;
                for (value, original) in state.iter_mut().zip(before) {
                    *value = weight * *value + (1.0 - weight) * *original;
                }
                Ok(())
            })
            .expect("run");
        assert_eq!(blends, 1, "a two-pass loop mixes once, after pass one");
        assert_eq!(outcome.passes_run, 2);

        // The mixer runs between the passes, so the hand-written version mixes
        // the first pass's output with the initial state before running the
        // second pass, not after it.
        let mut want = initial();
        for layer in 2..5 {
            apply_layer(&mut want, layer);
        }
        let first = want.clone();
        let start = initial();
        for (value, original) in want.iter_mut().zip(&start) {
            *value = 0.25 * *value + 0.75 * *original;
        }
        for layer in 2..5 {
            apply_layer(&mut want, layer);
        }
        assert_eq!(got, want);
        assert_ne!(got, first, "the mixer must change the state");
    }

    #[test]
    fn halting_stops_on_confidence_but_respects_min_passes() {
        let peaked = vec![8.0, 0.0, 0.0, 0.0];
        let flat = vec![0.0; 4];

        let eager =
            LoopSpec::new(0, 2, 4)
                .expect("spec")
                .with_halt_policy(HaltPolicy::Confidence {
                    threshold: 0.9,
                    min_passes: 1,
                });
        let eager = LoopExecutor::new(eager, 4).expect("executor");
        let mut state = initial();
        let outcome = eager
            .run(
                &mut state,
                |_, _| Ok(Some(peaked.clone())),
                |_, _, _| Ok(()),
            )
            .expect("run");
        assert_eq!(outcome.passes_run, 1);
        assert!(outcome.halted);
        assert!(confidence(outcome.logits.as_deref().expect("logits")) >= 0.9);

        // The same distribution cannot halt before the second pass.
        let patient =
            LoopSpec::new(0, 2, 4)
                .expect("spec")
                .with_halt_policy(HaltPolicy::Confidence {
                    threshold: 0.9,
                    min_passes: 2,
                });
        let patient = LoopExecutor::new(patient, 4).expect("executor");
        let mut state = initial();
        let outcome = patient
            .run(
                &mut state,
                |_, _| Ok(Some(peaked.clone())),
                |_, _, _| Ok(()),
            )
            .expect("run");
        assert_eq!(outcome.passes_run, 2);
        assert!(outcome.halted);

        // An unconvinced model runs every pass.
        let mut state = initial();
        let outcome = eager
            .run(&mut state, |_, _| Ok(Some(flat.clone())), |_, _, _| Ok(()))
            .expect("run");
        assert_eq!(outcome.passes_run, 4);
        assert!(!outcome.halted);
    }

    #[test]
    fn halting_stops_on_a_low_entropy_distribution() {
        let policy = HaltPolicy::Entropy {
            threshold: 0.1,
            min_passes: 1,
        };
        let spec = LoopSpec::new(0, 1, 3)
            .expect("spec")
            .with_halt_policy(policy);
        let executor = LoopExecutor::new(spec, 4).expect("executor");
        let mut state = initial();
        let outcome = executor
            .run(
                &mut state,
                |_, _| Ok(Some(vec![12.0, 0.0, 0.0])),
                |_, _, _| Ok(()),
            )
            .expect("run");
        assert_eq!(outcome.passes_run, 1);
        assert!(outcome.halted);

        let mut state = initial();
        let outcome = executor
            .run(&mut state, |_, _| Ok(Some(vec![0.0; 4])), |_, _, _| Ok(()))
            .expect("run");
        assert_eq!(outcome.passes_run, 3);
        assert!(!outcome.halted);
    }

    #[test]
    fn halting_without_logits_is_an_error() {
        let spec = LoopSpec::new(0, 1, 2)
            .expect("spec")
            .with_halt_policy(HaltPolicy::Confidence {
                threshold: 0.5,
                min_passes: 1,
            });
        let executor = LoopExecutor::new(spec, 4).expect("executor");
        let mut state = initial();
        let error = executor
            .run(&mut state, stage_all, |_, _, _| Ok(()))
            .expect_err("halting without logits must fail");
        assert!(matches!(error, EngineError::Config(_)), "{error}");
    }

    #[test]
    fn invalid_specs_are_refused() {
        // Empty range.
        assert!(LoopSpec::new(3, 3, 2).is_err());
        // Past the model.
        assert!(LoopSpec::new(0, 9, 2).expect("spec").validate(8).is_err());
        // No passes.
        assert!(LoopSpec::new(0, 2, 0).is_err());
        // More mixers than hand-overs.
        let too_many = LoopSpec::new(0, 2, 2)
            .expect("spec")
            .with_mixers(vec![Mixer::None, Mixer::None]);
        assert!(too_many.validate(4).is_err());
        // Out-of-range mixer weight and a non-finite threshold.
        let bad_weight = LoopSpec::new(0, 2, 3)
            .expect("spec")
            .with_mixers(vec![Mixer::Convex { weight: 1.5 }, Mixer::None]);
        assert!(bad_weight.validate(4).is_err());
        let bad_threshold =
            LoopSpec::new(0, 2, 2)
                .expect("spec")
                .with_halt_policy(HaltPolicy::Confidence {
                    threshold: f32::NAN,
                    min_passes: 1,
                });
        assert!(bad_threshold.validate(4).is_err());
        // Halting that can never trigger because the loop is too short.
        let unreachable =
            LoopSpec::new(0, 2, 2)
                .expect("spec")
                .with_halt_policy(HaltPolicy::Entropy {
                    threshold: 0.5,
                    min_passes: 3,
                });
        assert!(unreachable.validate(4).is_err());
        // And a valid one passes.
        assert!(LoopSpec::new(0, 2, 2).expect("spec").validate(4).is_ok());
    }

    #[test]
    fn confidence_and_entropy_measure_what_they_claim() {
        let uniform = vec![0.0f32; 4];
        assert!((confidence(&uniform) - 0.25).abs() < 1.0e-6);
        assert!((normalized_entropy(&uniform) - 1.0).abs() < 1.0e-6);

        let peaked = vec![20.0f32, 0.0, 0.0, 0.0];
        assert!(confidence(&peaked) > 0.999);
        assert!(normalized_entropy(&peaked) < 0.01);

        // Degenerate inputs never claim confidence.
        assert_eq!(confidence(&[]), 0.0);
        assert_eq!(confidence(&[f32::NAN]), 0.0);
        assert_eq!(normalized_entropy(&[0.0]), 0.0);
        assert_eq!(normalized_entropy(&[f32::INFINITY, 0.0]), 0.0);
    }
}
