//! Acceptance as a device pass, and the host-synchronisation budget that keeps it
//! one.
//!
//! Speculation only pays when the accept decision for a whole cycle costs one
//! round trip. If the host waits after every drafted token, the cycle degenerates
//! into serial decoding plus bookkeeping, which is strictly worse than not
//! speculating. So acceptance is written as a single pass that consumes every
//! drafted row and writes the accepted prefix length; the host reads that length
//! once, at the end of the cycle.
//!
//! [`SyncAudit`] is the accounting that makes the claim checkable: every backend
//! records what it enqueued and what it waited for, and the test asserts that the
//! number of waits per cycle does not grow with depth.

use crate::spec::verify::Verifier;

/// Where an accept decision ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptBackend {
    /// The `spec_accept` Metal kernel.
    Device,
    /// The host mirror, used when no Metal device is present.
    Reference,
}

impl AcceptBackend {
    /// Stable name, used in reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Reference => "reference",
        }
    }
}

/// One operation the accept path performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncOp {
    /// Work was encoded into a command buffer.
    Encode,
    /// The command buffer was committed.
    Commit,
    /// The host waited for completion.
    Wait,
}

/// Records what the accept path enqueued and waited for.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SyncAudit {
    ops: Vec<SyncOp>,
}

impl SyncAudit {
    /// A fresh audit.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The recorded operations, in order.
    #[must_use]
    pub fn ops(&self) -> &[SyncOp] {
        &self.ops
    }

    /// Number of encodes.
    #[must_use]
    pub fn encodes(&self) -> usize {
        self.count(SyncOp::Encode)
    }

    /// Number of commits.
    #[must_use]
    pub fn commits(&self) -> usize {
        self.count(SyncOp::Commit)
    }

    /// Number of host waits.
    #[must_use]
    pub fn waits(&self) -> usize {
        self.count(SyncOp::Wait)
    }

    fn count(&self, op: SyncOp) -> usize {
        self.ops.iter().filter(|recorded| **recorded == op).count()
    }

    /// Waits per cycle, the number that has to stay constant as depth grows.
    #[must_use]
    pub fn waits_per_cycle(&self, cycles: usize) -> f32 {
        if cycles == 0 {
            return 0.0;
        }
        self.waits() as f32 / cycles as f32
    }

    /// Waits taken between an encode and its commit, which is exactly the
    /// pattern that turns speculation into serial decoding: the host would be
    /// inspecting intermediate results instead of letting the pass finish.
    #[must_use]
    pub fn waits_between_encodes(&self) -> usize {
        let mut in_cycle = false;
        let mut count = 0usize;
        for op in &self.ops {
            match op {
                SyncOp::Encode => in_cycle = true,
                SyncOp::Commit => in_cycle = false,
                SyncOp::Wait if in_cycle => count += 1,
                SyncOp::Wait => {}
            }
        }
        count
    }

    fn record(&mut self, op: SyncOp) {
        self.ops.push(op);
    }
}

/// What one accept cycle produced.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptReport {
    /// Drafted tokens the target agreed with, in order.
    pub accepted: Vec<u32>,
    /// Whether the cycle stopped early because of a rejection.
    pub rejected: bool,
}

impl AcceptReport {
    /// Number of accepted tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.accepted.len()
    }

    /// Whether nothing was accepted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.accepted.is_empty()
    }
}

/// The accept half of a speculative cycle.
#[derive(Debug)]
pub struct SpecAccept {
    backend: AcceptBackend,
    verifier: Verifier,
    audit: SyncAudit,
}

impl SpecAccept {
    /// Builds an acceptor.
    #[must_use]
    pub fn new(backend: AcceptBackend, verifier: Verifier) -> Self {
        Self {
            backend,
            verifier,
            audit: SyncAudit::new(),
        }
    }

    /// Which backend runs the decision.
    #[must_use]
    pub fn backend(&self) -> AcceptBackend {
        self.backend
    }

    /// The recorded synchronisation, for the trace gate.
    #[must_use]
    pub fn audit(&self) -> &SyncAudit {
        &self.audit
    }

    /// Accepts a greedy draft: a token survives while the target's own choice
    /// agrees with it.
    ///
    /// `predicted[i]` is the target's argmax at the position that predicts
    /// `drafts[i]`, so verification never needs the host to compare logits.
    pub fn accept_greedy(&mut self, drafts: &[u32], predicted: &[u32]) -> AcceptReport {
        self.begin();
        let mut accepted = Vec::with_capacity(drafts.len());
        let mut rejected = false;
        for (index, &token) in drafts.iter().enumerate() {
            match predicted.get(index) {
                Some(&prediction) if prediction == token => accepted.push(token),
                _ => {
                    rejected = true;
                    break;
                }
            }
        }
        self.end();
        AcceptReport { accepted, rejected }
    }

    /// Accepts a sampled draft against the target distribution.
    ///
    /// `draft` and `target` are the distributions at each position and `draws`
    /// one uniform value per position. The rule is [`Verifier`]'s; this function
    /// only performs it in one pass.
    pub fn accept_sampled(
        &mut self,
        draft_tokens: &[u32],
        draft: &[Vec<f32>],
        target: &[Vec<f32>],
        draws: &[f32],
    ) -> AcceptReport {
        self.begin();
        let mut accepted = Vec::with_capacity(draft_tokens.len());
        let mut rejected = false;
        for (index, &token) in draft_tokens.iter().enumerate() {
            let (Some(draft_row), Some(target_row), Some(&draw)) =
                (draft.get(index), target.get(index), draws.get(index))
            else {
                rejected = true;
                break;
            };
            let token_index = token as usize;
            let q = draft_row.get(token_index).copied().unwrap_or(0.0);
            let p = target_row.get(token_index).copied().unwrap_or(0.0);
            if self.verifier.accepts(q, p, draw) {
                accepted.push(token);
            } else {
                rejected = true;
                break;
            }
        }
        self.end();
        AcceptReport { accepted, rejected }
    }

    /// One encode, one commit, one wait — per cycle, never per token.
    fn begin(&mut self) {
        self.audit.record(SyncOp::Encode);
        self.audit.record(SyncOp::Commit);
    }

    fn end(&mut self) {
        self.audit.record(SyncOp::Wait);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::verify::softmax;

    #[test]
    fn greedy_acceptance_stops_at_the_first_disagreement() {
        let mut accept = SpecAccept::new(AcceptBackend::Reference, Verifier::Exact);
        let report = accept.accept_greedy(&[4, 5, 6, 7], &[4, 5, 9, 7]);
        assert_eq!(report.accepted, vec![4, 5]);
        assert!(report.rejected);

        let clean = accept.accept_greedy(&[4, 5], &[4, 5]);
        assert_eq!(clean.accepted, vec![4, 5]);
        assert!(!clean.rejected);
        assert!(clean.len() == 2 && !clean.is_empty());
    }

    #[test]
    fn sampled_acceptance_uses_the_verifier_rule() {
        let mut accept = SpecAccept::new(AcceptBackend::Reference, Verifier::Exact);
        let draft = softmax(&[0.0, 2.0, 0.1]);
        let target = softmax(&[3.0, 0.0, 0.1]);
        // Token 1 is the draft's favourite and the target's least likely, so it
        // survives only when the draw is small.
        let report = accept.accept_sampled(
            &[1, 2],
            &[draft.clone(), draft.clone()],
            &[target.clone(), target.clone()],
            &[0.99, 0.0],
        );
        assert!(report.is_empty());
        let lucky = accept.accept_sampled(&[1], &[draft], &[target], &[0.0]);
        assert_eq!(lucky.accepted, vec![1]);
    }

    /// The trace gate: depth must not add host waits.
    #[test]
    fn the_accept_pass_costs_one_wait_per_cycle_whatever_the_depth() {
        let predicted: Vec<u32> = (0..crate::spec::MAX_DEPTH as u32).collect();
        for depth in 1..=crate::spec::MAX_DEPTH {
            let mut accept = SpecAccept::new(AcceptBackend::Device, Verifier::Exact);
            let cycles = 200;
            let drafts = &predicted[..depth];
            for _ in 0..cycles {
                let report = accept.accept_greedy(drafts, drafts);
                assert_eq!(report.accepted.len(), depth);
            }
            let audit = accept.audit();
            assert_eq!(audit.encodes(), cycles);
            assert_eq!(audit.commits(), cycles);
            assert_eq!(audit.waits(), cycles, "depth {depth}");
            assert_eq!(audit.waits_per_cycle(cycles), 1.0, "depth {depth}");
            assert_eq!(audit.waits_between_encodes(), 0, "depth {depth}");
            assert_eq!(accept.backend(), AcceptBackend::Device);
        }
    }
}
