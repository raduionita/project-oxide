//! The ledger's ±2% RSS gate.
//!
//! `MemoryLedger` is only useful if its prediction is the number the kernel
//! actually charges us. This test builds a model of known weight volume, reads
//! the process's resident set before and after, and compares the growth with the
//! ledger's `dense` term. The tolerance is ±2%, per Update 0.2.0's exit gate.
//!
//! The model is sized at roughly a quarter of a gibibyte so the 2% band is tens
//! of megabytes of page noise wide rather than a single 16 KiB page.

use std::collections::BTreeMap;
use std::path::PathBuf;

use oxide_engine::MemorySnapshot;
use oxide_io::{Bytes, Confidence, FitClass, LoadEstimate, ModelConfig, WeightBreakdown};
use oxide_metal::{physical_memory, resident_memory};
use oxide_models::{ReferenceConfig, ReferenceModel};

const TOLERANCE: f64 = 0.02;

fn config() -> ReferenceConfig {
    ReferenceConfig {
        hidden: 1024,
        layers: 2,
        heads: 16,
        kv_heads: 4,
        head_dim: 64,
        ffn: 4096,
        vocab: 16_384,
        rope_theta: 10_000.0,
        eps: 1e-6,
        qk_norm: false,
    }
}

/// The ledger entry a real load would produce: every byte of this model is
/// dense (no experts, no PLE), and the KV/scratch terms are separate.
fn estimate(weights: Bytes, tensors: usize) -> LoadEstimate {
    LoadEstimate {
        model_name: "rss-probe".into(),
        model_path: PathBuf::from("synthetic/reference"),
        config: ModelConfig::default(),
        weights: WeightBreakdown {
            dense: weights,
            attention: Bytes::ZERO,
            recurrent: Bytes::ZERO,
            experts: Bytes::ZERO,
            ple: Bytes::ZERO,
            embeddings: Bytes::ZERO,
            lm_head: Bytes::ZERO,
            other: Bytes::ZERO,
            tensor_count: tensors,
        },
        context: 256,
        ram: Bytes(physical_memory().unwrap_or(64 << 30)),
        limits: None,
        vision: Bytes::ZERO,
        vision_tensors: 0,
        kv: Bytes::ZERO,
        kv_by_context: BTreeMap::new(),
        scratch: Bytes::ZERO,
        ple_resident: Bytes::ZERO,
        budget: Bytes(weights.0 * 2),
        resident_required: weights,
        expert_budget: Bytes::ZERO,
        resident_experts: Bytes::ZERO,
        expert_fraction: 0.0,
        predicted_hit: 0.0,
        predicted_tps: (0.0, 0.0),
        predicted_ttft_s: (0.0, 0.0),
        fit: FitClass::Resident,
        confidence: Confidence::Estimate,
        notes: Vec::new(),
    }
}

/// Weight bytes a full load of `config` materialises, computed analytically.
///
/// This is the same sum the loader performs: the embedding and head tables plus
/// two norms and seven projections per layer, one `f32` each.
fn weight_bytes(config: &ReferenceConfig) -> u64 {
    let hidden = config.hidden as u64;
    let q = (config.heads * config.head_dim) as u64;
    let kv = (config.kv_heads * config.head_dim) as u64;
    let ffn = config.ffn as u64;
    let vocab = config.vocab as u64;
    let per_layer = 2 * hidden + 2 * q * hidden + 2 * kv * hidden + 3 * ffn * hidden;
    // Two tables plus the final norm, then the per-layer blocks.
    let total = 2 * vocab * hidden + hidden + per_layer * config.layers as u64;
    total * 4
}

#[test]
fn resident_set_matches_the_ledger_within_two_percent() {
    let config = config();
    let predicted = weight_bytes(&config);
    let tensors = 3 + config.layers * 9;
    let estimate = estimate(Bytes(predicted), tensors);
    let ledger = MemorySnapshot::from_estimate(&estimate);
    assert_eq!(
        ledger.used().0,
        predicted,
        "the ledger must charge exactly the weight bytes for a dense model"
    );

    // Read RSS *before* materialising anything of this size, so the growth is
    // attributable to the weights rather than to reused pages.
    let before = resident_memory();
    let model = ReferenceModel::random(config, 256, 7).expect("model");
    let after = resident_memory();

    // The model must actually hold the bytes the ledger was told about.
    let materialised: u64 = model
        .weight_views()
        .iter()
        .map(|(_, data)| data.len() as u64 * 4)
        .sum();
    assert_eq!(
        materialised, predicted,
        "tensor sum drifted from the ledger"
    );
    assert!(after >= before, "RSS shrank: {before} -> {after}");
    let actual = after - before;
    std::hint::black_box(&model);

    let error = (actual as f64 - predicted as f64).abs() / predicted as f64;
    eprintln!(
        "ledger {:.1} MiB · RSS growth {:.1} MiB · error {:.3}%",
        predicted as f64 / (1024.0 * 1024.0),
        actual as f64 / (1024.0 * 1024.0),
        error * 100.0
    );
    assert!(
        error <= TOLERANCE,
        "RSS growth {actual} vs ledger {predicted} is {:.3}% off, over the {:.0}% gate",
        error * 100.0,
        TOLERANCE * 100.0
    );
}
