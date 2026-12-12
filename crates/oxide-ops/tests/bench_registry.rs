//! The registry and the bench artifact must agree.
//!
//! `candidates()` carries the throughput recorded by `cargo xtask bench matrix`.
//! A number in source that no longer matches `tests/bench/0.3.0.json` means
//! either the registry was edited by hand or the artifact is stale, and in both
//! cases the engine would be selecting a path on evidence that does not exist.
//!
//! Re-running the matrix on different hardware legitimately changes these
//! numbers: refresh both the artifact and the registry together.

use std::path::Path;

use oxide_ops::quant_kernels::{ShapeClass, candidates, default_candidate, ranking};

const TOLERANCE: f64 = 0.05;

fn artifact() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/bench/0.3.0.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    serde_json::from_str(&text).expect("bench artifact is valid JSON")
}

fn measured(document: &serde_json::Value, kernel: &str, shape: &str) -> f64 {
    document["candidates"]
        .as_array()
        .expect("candidates")
        .iter()
        .find(|record| record["kernel"] == kernel && record["shape"] == shape)
        .unwrap_or_else(|| panic!("{kernel}/{shape} missing from the artifact"))["gbps"]
        .as_f64()
        .expect("gbps")
}

#[test]
fn every_registered_measurement_matches_the_artifact() {
    let document = artifact();
    assert_eq!(document["update"], "0.3.0");
    let mut checked = 0;
    for candidate in candidates() {
        let Some(recorded) = candidate.measured_bandwidth else {
            continue;
        };
        let shape = match candidate.shape {
            ShapeClass::Gemv => "gemv",
            ShapeClass::Gemm => "gemm",
        };
        let artifact_gbps = measured(&document, candidate.kernel, shape) * 1e9;
        let delta = (recorded - artifact_gbps).abs() / artifact_gbps;
        assert!(
            delta <= TOLERANCE,
            "{}: registry says {:.1} GB/s, artifact says {:.1} GB/s ({:.1}% apart)",
            candidate.kernel,
            recorded / 1e9,
            artifact_gbps / 1e9,
            delta * 100.0
        );
        checked += 1;
    }
    assert_eq!(checked, candidates().len(), "every candidate is measured");
}

#[test]
fn the_artifact_defaults_are_the_registry_defaults() {
    let document = artifact();
    for bits in [2u8, 4, 6, 8] {
        let registered = default_candidate(bits, ShapeClass::Gemv).expect("default");
        let flagged: Vec<&serde_json::Value> = document["candidates"]
            .as_array()
            .expect("candidates")
            .iter()
            .filter(|record| record["bits"] == bits && record["shape"] == "gemv")
            .filter(|record| record["default"] == true)
            .collect();
        assert_eq!(flagged.len(), 1, "{bits}-bit must have exactly one default");
        assert_eq!(
            flagged[0]["kernel"], registered.kernel,
            "{bits}-bit default disagrees with the artifact"
        );
    }
    // Each tiled width carries exactly one default, and it matches the registry.
    for bits in [4u8, 8u8] {
        let gemm = default_candidate(bits, ShapeClass::Gemm).expect("gemm");
        let flagged: Vec<&serde_json::Value> = document["candidates"]
            .as_array()
            .expect("candidates")
            .iter()
            .filter(|record| {
                record["shape"] == "gemm" && record["bits"] == bits && record["default"] == true
            })
            .collect();
        assert_eq!(flagged.len(), 1, "{bits}-bit gemm default");
        assert_eq!(flagged[0]["kernel"], gemm.kernel);
    }
}

#[test]
fn the_default_is_within_noise_of_the_fastest_measured_candidate() {
    let document = artifact();
    for bits in [2u8, 4, 6, 8] {
        let ranked = ranking(bits, ShapeClass::Gemv);
        let fastest = ranked[0].measured_bandwidth.expect("measured");
        for candidate in &ranked[1..] {
            let other = candidate.measured_bandwidth.expect("measured");
            assert!(fastest >= other, "{bits}-bit ranking is not ordered");
        }
        // The default has to be within the noise margin of the leader and need no more splits.
        let chosen = default_candidate(bits, ShapeClass::Gemv).expect("default");
        let chosen_bandwidth = chosen.measured_bandwidth.expect("measured");
        assert!(
            chosen_bandwidth >= fastest * 0.95,
            "{bits}-bit default is more than five percent off the leader"
        );
        assert!(
            chosen.splits <= ranked[0].splits,
            "{bits}-bit default splits more than the leader"
        );
        let artifact_fastest = measured(&document, ranked[0].kernel, "gemv");
        assert!(artifact_fastest > 0.0);
    }
}
