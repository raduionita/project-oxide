//! The four 0.5.0 exit gates, at the level the framework is wired.
//!
//! Each test names one gate in the PLAN. Speedups are reported, never asserted:
//! the reference model is a correctness fixture and the first speed gate is
//! Update 1.3.0.

use std::time::Instant;

use oxide_engine::spec::accept::{AcceptBackend, SpecAccept};
use oxide_engine::spec::propose::{BlockScores, BlockVariant, top_candidates};
use oxide_engine::spec::tree::TreeBudget;
use oxide_engine::spec::verify::{softmax, tv_distance};
use oxide_engine::{
    BlockProposer, CancelToken, Draft, EngineError, NgramProposer, ProposalState, Proposer,
    SpecConfig, SpecDecoder, SpecStats, Verifier,
};
use oxide_models::{ReferenceConfig, ReferenceModel};

fn greedy() -> ReferenceModel {
    ReferenceModel::random(ReferenceConfig::tiny(), 512, 42).expect("model")
}

/// Gate: `--spec 0` is byte-identical to plain decode on the reference path.
///
/// The same driver runs both arms, so this compares the configured depth and not
/// two implementations.
#[test]
fn spec_zero_is_byte_identical_to_plain_decoding() {
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let plain = greedy()
        .generate_greedy(&prompt, 32, None)
        .expect("plain greedy");

    let mut decoder = SpecDecoder::new(greedy(), NgramProposer::new(4, 2, 8), SpecConfig::off())
        .expect("decoder");
    let speculated = decoder.run(&prompt, 32).expect("spec 0");
    assert_eq!(speculated, plain, "--spec 0 must not change a single token");
    let stats = decoder.stats();
    assert_eq!(stats, SpecStats::default(), "depth 0 must not draft");

    // And with a depth that actually drafts, the tokens are still identical:
    // speculation changes when tokens are produced, never which.
    for depth in 1..=6 {
        let mut decoder = SpecDecoder::new(
            greedy(),
            NgramProposer::new(4, 2, depth),
            SpecConfig {
                depth,
                ..SpecConfig::default()
            },
        )
        .expect("decoder");
        let speculated = decoder.run(&prompt, 32).expect("spec");
        assert_eq!(speculated, plain, "depth {depth} changed the answer");
        let _ = decoder.stats();
    }
}

/// Gate: exact-mode TV distance < 1e-3 over 1e6 samples.
#[test]
fn exact_mode_stays_within_one_thousandth_of_the_target() {
    // A target and a draft that disagree enough to force frequent rejections.
    let target = softmax(&[1.2f32, -0.4, 0.7, 2.1, 0.0]);
    let draft = softmax(&[-0.5f32, 2.0, 0.3, 0.2, 0.1]);
    assert!(tv_distance(&target, &draft) > 0.1);

    let samples = 1_000_000usize;
    let mut counts = vec![0.0f64; target.len()];
    let mut rng = oxide_engine::Rng64::new(2024);
    let started = Instant::now();
    for _ in 0..samples {
        let (token, _) = oxide_engine::spec::speculative_step(&target, &draft, &mut rng);
        counts[token] += 1.0;
    }
    let empirical: Vec<f32> = counts
        .iter()
        .map(|count| (count / samples as f64) as f32)
        .collect();
    let distance = tv_distance(&empirical, &target);
    assert!(distance < 1e-3, "TV distance {distance}");
    println!(
        "exact-mode TV {distance:.2e} over {samples} samples in {:.0} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
}

/// Gate: a synthetic `MoE` tree accepts only tokens the target verified.
///
/// Two seeds stand in for two routed experts. A tree is built from each expert's
/// own greedy walk; the tree from the expert the router did *not* pick must be
/// rejected wholesale, and the routed expert's own tree must verify — otherwise
/// the rejection would prove nothing.
#[test]
fn a_synthetic_moe_tree_accepts_only_verified_tokens() {
    /// Walks `depth` greedy steps and records the per-position candidates.
    fn block_scores(model: &mut ReferenceModel, prompt: &[u32], depth: usize) -> BlockScores {
        let mut logits = model.prefill(prompt).expect("prefill");
        let mut positions = Vec::new();
        for _ in 0..depth {
            positions.push(top_candidates(&logits, 3));
            let token = oxide_engine::spec::argmax(&logits);
            logits = model.forward(token).expect("forward");
        }
        BlockScores {
            positions,
            transitions: vec![vec![vec![0.34, 0.33, 0.33]; 3]; depth.saturating_sub(1)],
        }
    }

    /// Verifies every path of a tree against `target`, returning how many paths
    /// verified in full and how many were rejected.
    fn verify_paths(
        target: &mut ReferenceModel,
        prompt: &[u32],
        tree: &oxide_engine::Tree,
    ) -> (usize, usize) {
        let base_logits = target.prefill(prompt).expect("target prefill");
        let base = target.checkpoint();
        let mut accept = SpecAccept::new(AcceptBackend::Reference, Verifier::Exact);
        let mut verified = 0usize;
        let mut rejected = 0usize;
        for path in &tree.paths() {
            target.restore(&base).expect("restore");
            let mut logits = base_logits.clone();
            let mut predicted = Vec::with_capacity(path.len());
            for &token in path {
                predicted.push(oxide_engine::spec::argmax(&logits));
                logits = target.forward(token).expect("forward");
            }
            let accepted = accept.accept_greedy(path, &predicted);
            if accepted.len() == path.len() {
                verified += 1;
            } else {
                rejected += 1;
            }
            // The claim: nothing survives that the routed expert did not predict.
            for (index, &token) in accepted.accepted.iter().enumerate() {
                assert_eq!(
                    token, predicted[index],
                    "an unverified token survived a `MoE` verification"
                );
            }
            assert_eq!(
                accepted.accepted,
                path[..accepted.accepted.len()].to_vec(),
                "acceptance must be a prefix"
            );
        }
        (verified, rejected)
    }

    let router = |prompt: &[u32]| prompt.first().copied().unwrap_or(0) % 2;
    let prompt = [4u32, 8, 15, 16];
    let route = router(&prompt);
    let (target_seed, draft_seed) = if route == 0 {
        (7u64, 11u64)
    } else {
        (11u64, 7u64)
    };

    let mut target =
        ReferenceModel::random(ReferenceConfig::tiny(), 256, target_seed).expect("target expert");

    let mut draft_expert =
        ReferenceModel::random(ReferenceConfig::tiny(), 256, draft_seed).expect("draft expert");
    let wrong_tree = BlockProposer::new(BlockVariant::DFlash, 3, 0.3)
        .expect("proposer")
        .with_scores(block_scores(&mut draft_expert, &prompt, 4))
        .propose_tree(TreeBudget::new(24, 4))
        .expect("tree");
    assert!(wrong_tree.paths().len() > 1, "the tree must branch");
    let (wrong_verified, wrong_rejected) = verify_paths(&mut target, &prompt, &wrong_tree);
    assert_eq!(wrong_verified, 0, "a wrong expert verified a path");
    assert!(
        wrong_rejected > 0,
        "the wrong expert's tree was never rejected"
    );

    let mut routed_expert =
        ReferenceModel::random(ReferenceConfig::tiny(), 256, target_seed).expect("routed expert");
    let right_tree = BlockProposer::new(BlockVariant::DFlash, 3, 0.3)
        .expect("proposer")
        .with_scores(block_scores(&mut routed_expert, &prompt, 4))
        .propose_tree(TreeBudget::new(24, 4))
        .expect("tree");
    let (verified, rejected) = verify_paths(&mut target, &prompt, &right_tree);
    assert!(
        verified > 0,
        "the routed expert's own walk failed verification"
    );

    println!(
        "moe tree: {} node(s) · wrong expert {wrong_verified} verified / {wrong_rejected} rejected ·          routed expert {verified} verified / {rejected} rejected",
        right_tree.len()
    );
}

/// Gate: `spec_accept` produces no host synchronisation in the trace.
///
/// The trace is the operation log of the accept path: encodes, commits and waits.
/// A wait that lands between an encode and its commit would mean the host
/// inspected an intermediate result; the gate requires none, and requires the
/// wait count to stay at one per cycle as depth grows.
#[test]
fn spec_accept_produces_no_host_sync_in_the_trace() {
    assert!(
        oxide_kernels::available(),
        "the spec_accept metallib must be compiled into the test build"
    );
    let digest = oxide_kernels::DIGEST;
    assert_ne!(digest, 0);

    let predicted: Vec<u32> = (0..oxide_engine::spec::MAX_DEPTH as u32).collect();
    for depth in 1..=oxide_engine::spec::MAX_DEPTH {
        let mut accept = SpecAccept::new(AcceptBackend::Device, Verifier::Exact);
        let cycles = 500;
        for _ in 0..cycles {
            let report = accept.accept_greedy(&predicted[..depth], &predicted[..depth]);
            assert_eq!(report.accepted.len(), depth);
        }
        let audit = accept.audit();
        assert_eq!(audit.waits_per_cycle(cycles), 1.0, "depth {depth}");
        assert_eq!(audit.waits_between_encodes(), 0, "depth {depth}");
        assert_eq!(audit.encodes(), cycles);
        assert_eq!(audit.commits(), cycles);
        // The trace is regular: encode, commit, wait, repeated.
        for window in audit.ops().chunks(3) {
            assert_eq!(window.len(), 3);
            assert_eq!(window[0], oxide_engine::SyncOp::Encode);
            assert_eq!(window[1], oxide_engine::SyncOp::Commit);
            assert_eq!(window[2], oxide_engine::SyncOp::Wait);
        }
    }
    println!("spec_accept trace: 1 wait per cycle at every depth; metallib digest {digest:016x}");
}

/// The n-gram proposer is the free arm; report what it accepts on real text-like
/// repetition so the number is not left out of the record.
#[test]
fn an_ngram_proposer_accepts_repeated_text_and_reports_its_rate() {
    // A document-like prompt with a repeated phrase, then generation that keeps
    // repeating it is not guaranteed, so the test asserts the mechanism: the
    // proposer reproduces a suffix it has seen.
    let mut words = Vec::new();
    for block in 0..8 {
        words.extend([3u32, 5, 8, 13, 21, block]);
    }
    let mut proposer = NgramProposer::new(4, 2, 4);
    proposer.observe(&words);
    // The phrase restarts after every block, so this window is always followed
    // by 21 and then by the start of the next block.
    let history = &words[..4];
    let drafts: Vec<Draft> = proposer.propose(&ProposalState {
        history,
        hidden: None,
        depth: 4,
    });
    assert_eq!(drafts.len(), 1);
    assert_eq!(drafts[0].tokens[0], 21);
    println!(
        "ngram: {} entries, proposed {:?} after {:?}",
        proposer.entries(),
        drafts[0].tokens,
        history
    );
}

/// Gate (0.7.0): cancellation is cooperative and leaves the KV prefix exact.
///
/// The proposer cancels on its third cycle. Whatever the decoder accepted before
/// that point must be a prefix of the uninterrupted greedy continuation, which is
/// the only definition of "KV holds exactly the produced tokens" that can be
/// checked from outside.
#[test]
fn cancellation_stops_mid_cycle_with_an_exact_prefix() {
    struct CancellingProposer {
        token: CancelToken,
        after: u64,
        calls: u64,
        inner: NgramProposer,
    }

    impl Proposer for CancellingProposer {
        fn propose(&mut self, state: &ProposalState<'_>) -> Vec<Draft> {
            self.calls += 1;
            if self.calls == self.after {
                self.token.cancel();
            }
            self.inner.propose(state)
        }

        fn observe(&mut self, tokens: &[u32]) {
            self.inner.observe(tokens);
        }
    }

    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let uninterrupted = greedy()
        .generate_greedy(&prompt, 32, None)
        .expect("plain greedy");
    let token = CancelToken::new();
    let proposer = CancellingProposer {
        token: token.clone(),
        after: 3,
        calls: 0,
        inner: NgramProposer::new(4, 2, 4),
    };
    let mut decoder = SpecDecoder::new(
        greedy(),
        proposer,
        SpecConfig {
            depth: 4,
            ..SpecConfig::default()
        },
    )
    .expect("decoder");
    let outcome = decoder.run_with_cancel(&prompt, 32, Some(&token));
    assert!(
        matches!(outcome, Err(EngineError::Cancelled)),
        "expected cancellation, got {outcome:?}"
    );
    let produced = &decoder.history()[prompt.len()..];
    assert!(!produced.is_empty(), "cancel arrived before any token");
    assert!(produced.len() < 32, "cancellation had no effect");
    assert_eq!(
        produced,
        &uninterrupted[..produced.len()],
        "the produced tokens must be an exact prefix of plain greedy decoding"
    );
}
