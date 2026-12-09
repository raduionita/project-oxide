//! The golden harness, wired into a test.
//!
//! Update 0.2.0's exit gate is "every op matches the CPU reference". This test
//! proves the machinery that will police every later update actually works on
//! the one model that exists today: it dumps logits from the reference
//! transformer and from the graph executor, writes both through the on-disk
//! format, reads them back, and checks the result against
//! `tests/floors/reference-tiny.json`.
//!
//! The second test perturbs a dump on purpose. A harness that cannot fail is
//! not evidence, so the gate must reject a 1% logit perturbation.

use std::path::{Path, PathBuf};

use oxide_engine::{
    DenseCache, Executor, Gate, LogitDump, LogitHeader, LogitRecord, ModelWeights, compare,
};
use oxide_models::{ReferenceConfig, ReferenceModel};

/// Prompt set: three short sequences, every position scored.
fn prompts() -> Vec<Vec<u32>> {
    vec![vec![1, 7, 11, 3], vec![2, 4, 6, 8, 10], vec![120, 12, 33]]
}

fn header(engine: &str, vocab: usize, records: usize) -> LogitHeader {
    LogitHeader {
        model: "reference-tiny".into(),
        revision: "fixture".into(),
        machine: "cpu".into(),
        dtype: "f32".into(),
        engine: engine.into(),
        vocab,
        records,
    }
}

fn reference_dump(config: ReferenceConfig, seed: u64) -> LogitDump {
    let mut model = ReferenceModel::random(config, 64, seed).expect("model");
    let mut records = Vec::new();
    for (prompt, tokens) in prompts().iter().enumerate() {
        model.reset();
        for (position, &token) in tokens.iter().enumerate() {
            records.push(LogitRecord {
                prompt: prompt as u32,
                position: position as u32,
                logits: model.forward(token).expect("forward"),
            });
        }
    }
    LogitDump {
        header: header("oxide-reference-cpu", config.vocab, records.len()),
        records,
    }
}

fn graph_dump(config: ReferenceConfig, seed: u64) -> LogitDump {
    let model = ReferenceModel::random(config, 64, seed).expect("model");
    let views = ModelWeights(&model);
    let mut executor = Executor::new(oxide_engine::dense_attention(&config)).expect("graph");
    let mut cache = DenseCache::new(config.layers, config.kv_heads * config.head_dim, 64);
    let mut records = Vec::new();
    for (prompt, tokens) in prompts().iter().enumerate() {
        cache.reset();
        for (position, &token) in tokens.iter().enumerate() {
            records.push(LogitRecord {
                prompt: prompt as u32,
                position: position as u32,
                logits: executor.execute(&views, token, &mut cache).expect("step"),
            });
        }
    }
    LogitDump {
        header: header("oxide-graph-cpu", config.vocab, records.len()),
        records,
    }
}

fn temp_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxide-golden-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir.join("logits.oxl")
}

fn floor() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/floors/reference-tiny.json")
}

#[test]
fn graph_logits_match_the_reference_and_survive_the_disk_format() {
    let config = ReferenceConfig::tiny();
    let seed = 0x5EED;
    let reference = reference_dump(config, seed);
    let graph = graph_dump(config, seed);
    assert_eq!(reference.records.len(), graph.records.len());

    // Both dumps go through the real file format, so a broken header or row
    // width fails here rather than inside a comparison.
    let reference_path = temp_path("reference");
    let graph_path = temp_path("graph");
    reference.write(&reference_path).expect("write reference");
    graph.write(&graph_path).expect("write graph");
    let reference = LogitDump::read(&reference_path).expect("read reference");
    let graph = LogitDump::read(&graph_path).expect("read graph");

    // Byte-identical logits: the graph runs the same arithmetic in the same
    // order, so the harness should see zero distance.
    for (want, got) in reference.records.iter().zip(&graph.records) {
        assert_eq!(want.prompt, got.prompt);
        assert_eq!(want.position, got.position);
        assert_eq!(
            want.logits, got.logits,
            "record ({}, {})",
            want.prompt, want.position
        );
    }

    let gate = Gate::read(&floor()).expect("floor file");
    let comparison = compare(&reference, &graph, gate.near_tie).expect("compare");
    assert_eq!(comparison.records, reference.records.len());
    assert_eq!(comparison.top1_flips, 0);
    assert_eq!(comparison.mean_kl, 0.0);
    assert_eq!(comparison.p99_kl, 0.0);
    assert!(
        gate.violations(&comparison).is_empty(),
        "floor violations: {:?}",
        gate.violations(&comparison)
    );

    std::fs::remove_file(&reference_path).ok();
    std::fs::remove_file(&graph_path).ok();
}

#[test]
fn the_gate_rejects_a_perturbed_dump() {
    let config = ReferenceConfig::tiny();
    let reference = reference_dump(config, 0x5EED);
    let mut candidate = reference.clone();
    candidate.header.engine = "perturbed".into();
    for record in &mut candidate.records {
        for logit in &mut record.logits {
            *logit *= 1.01;
        }
    }

    let gate = Gate::read(&floor()).expect("floor file");
    let comparison = compare(&reference, &candidate, gate.near_tie).expect("compare");
    let violations = gate.violations(&comparison);
    assert!(
        !violations.is_empty(),
        "a 1% perturbation must not pass the floor: {comparison:?}"
    );
    assert!(comparison.mean_kl > 0.0);
}

#[test]
fn a_dump_from_a_different_seed_fails_the_floor() {
    let config = ReferenceConfig::tiny();
    let reference = reference_dump(config, 0x5EED);
    let wrong = graph_dump(config, 0x5EED + 1);
    let gate = Gate::read(&floor()).expect("floor file");
    let comparison = compare(&reference, &wrong, gate.near_tie).expect("compare");
    assert!(
        !gate.violations(&comparison).is_empty(),
        "a different seed must not satisfy the floor"
    );
}
