//! KL floors for the KV codecs at 16K, 32K and 128K context.
//!
//! Update 0.3.0's gate is that a codec's cache produces the same attention
//! distribution as an `f32` cache. The test builds a long key stream, scores a
//! fixed query against the reference keys and against the decoded keys, and
//! measures `KL(reference ‖ codec)` over the softmax.
//!
//! The ceilings live in `tests/floors/kv-codecs.json`, not in this file: a floor
//! is a quality contract like any other, and it belongs somewhere it can be
//! reviewed and diffed on its own. Floors widen with context because a longer
//! stream gives the tail more room to accumulate error.

use std::collections::BTreeMap;

use oxide_quant::{AffineKv, Int8Kv, KvCodec, KvStream, TurboKv, TurboVariant};

/// One codec under test.
struct Case {
    name: &'static str,
    make: fn() -> Box<dyn KvCodec>,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "affine4",
            make: || Box::new(AffineKv::new(4, 32).unwrap()),
        },
        Case {
            name: "affine8",
            make: || Box::new(AffineKv::new(8, 32).unwrap()),
        },
        Case {
            name: "int8",
            make: || Box::new(Int8Kv),
        },
        Case {
            name: "turbo-mse-4",
            make: || Box::new(TurboKv::new(4, 0, TurboVariant::Mse).unwrap()),
        },
        Case {
            name: "turbo-prod-4",
            make: || Box::new(TurboKv::new(4, 8, TurboVariant::Prod).unwrap()),
        },
        Case {
            name: "turbo-polar-4",
            make: || Box::new(TurboKv::new(4, 0, TurboVariant::Polar).unwrap()),
        },
    ]
}

/// The floor file, parsed into per-codec ceilings over the declared contexts.
struct Floors {
    head_dim: usize,
    contexts: Vec<usize>,
    ceilings: BTreeMap<String, Vec<f64>>,
}

fn load_floors() -> Floors {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/floors/kv-codecs.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let document: serde_json::Value =
        serde_json::from_str(&text).expect("floor file is valid JSON");
    let head_dim = document["head_dim"].as_u64().expect("head_dim") as usize;
    let contexts: Vec<usize> = document["contexts"]
        .as_array()
        .expect("contexts")
        .iter()
        .map(|value| value.as_u64().expect("context") as usize)
        .collect();
    let mut ceilings = BTreeMap::new();
    for (name, floors) in document["codecs"].as_object().expect("codecs") {
        let values: Vec<f64> = floors
            .as_array()
            .unwrap_or_else(|| panic!("{name}: floors must be an array"))
            .iter()
            .map(|value| value.as_f64().expect("floor"))
            .collect();
        assert_eq!(
            values.len(),
            contexts.len(),
            "{name}: one floor per context"
        );
        ceilings.insert(name.clone(), values);
    }
    Floors {
        head_dim,
        contexts,
        ceilings,
    }
}

/// Deterministic pseudo-Gaussian vector, in the range K vectors actually have.
fn sample(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            let mut value = 0.0f32;
            for _ in 0..4 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                value += (state >> 8) as f32 / (1u32 << 24) as f32;
            }
            // Mean 0, standard deviation 1.
            (value / 4.0 - 0.5) * 12.0_f32.sqrt()
        })
        .collect()
}

/// Sharpness of the synthetic attention. Real long-context attention is close
/// to uniform, which makes every codec look perfect; a peaked distribution is
/// the stress case where a codec's error actually moves probability mass.
const SHARPNESS: f32 = 8.0;

fn scores(query: &[f32], keys: &[f32], head_dim: usize) -> Vec<f32> {
    let scale = SHARPNESS / (head_dim as f32).sqrt();
    keys.chunks_exact(head_dim)
        .map(|key| {
            let dot: f32 = key.iter().zip(query).map(|(k, q)| k * q).sum();
            dot * scale
        })
        .collect()
}

fn softmax(scores: &[f32]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f64> = scores
        .iter()
        .map(|score| f64::from((score - max).exp()))
        .collect();
    let total: f64 = out.iter().sum();
    for value in &mut out {
        *value /= total;
    }
    out
}

fn kl(reference: &[f64], candidate: &[f64]) -> f64 {
    reference
        .iter()
        .zip(candidate)
        .map(|(p, q)| {
            if *p <= 0.0 {
                0.0
            } else {
                p * (p / q.max(1e-300)).ln()
            }
        })
        .sum()
}

/// Encodes `keys` through `codec` and returns the decoded values.
fn encode_decode(codec: Box<dyn KvCodec>, keys: &[f32], head_dim: usize) -> Vec<f32> {
    let mut stream = KvStream::new(codec, 1, head_dim).expect("stream");
    stream.reserve(keys.len() / head_dim);
    for key in keys.chunks_exact(head_dim) {
        stream.push(key).expect("push");
    }
    let mut out = vec![0.0f32; keys.len()];
    for token in 0..stream.tokens() {
        let mut tile = vec![0.0f32; head_dim];
        stream.decode_token(token, &mut tile).expect("decode");
        out[token * head_dim..(token + 1) * head_dim].copy_from_slice(&tile);
    }
    out
}

#[test]
fn codecs_hold_their_kl_floor_at_every_context() {
    let floors = load_floors();
    let head_dim = floors.head_dim;
    let cases = cases();

    // Every codec must have a floor and every floor a codec, so a new codec
    // cannot ship without a ceiling written down for it.
    assert_eq!(
        cases.len(),
        floors.ceilings.len(),
        "floor file lists {:?} but the test covers {:?}",
        floors.ceilings.keys().collect::<Vec<_>>(),
        cases.iter().map(|case| case.name).collect::<Vec<_>>()
    );

    // Two queries: the floor is a property of the codec's error distribution,
    // and a second query catches an unlucky direction.
    let queries: Vec<Vec<f32>> = (0..2).map(|seed| sample(900 + seed, head_dim)).collect();

    for (index, context) in floors.contexts.iter().copied().enumerate() {
        let keys = sample(17, context * head_dim);
        // The reference distribution does not depend on the codec, so softmax
        // it once per query.
        let reference: Vec<Vec<f64>> = queries
            .iter()
            .map(|query| softmax(&scores(query, &keys, head_dim)))
            .collect();

        for case in &cases {
            let ceiling = floors
                .ceilings
                .get(case.name)
                .unwrap_or_else(|| panic!("no floor for {}", case.name))[index];
            let decoded = encode_decode((case.make)(), &keys, head_dim);
            let mut worst = 0.0f64;
            for (query, want) in queries.iter().zip(&reference) {
                let got = softmax(&scores(query, &decoded, head_dim));
                worst = worst.max(kl(want, &got));
            }
            eprintln!(
                "context {context:>6} · {:<14} KL {worst:.5} (floor {ceiling:.5})",
                case.name
            );
            assert!(
                worst <= ceiling,
                "{} at {context}: KL {worst:.6} exceeds floor {ceiling:.6}",
                case.name
            );
        }
    }
}

#[test]
fn every_codec_is_smaller_than_f32() {
    let floors = load_floors();
    // The point of a codec is bytes saved. f32 is 4 bytes per value.
    for case in cases() {
        let codec = (case.make)();
        let per_token = codec.token_bytes(1, floors.head_dim);
        assert!(
            per_token < floors.head_dim * 4,
            "{}: {per_token} bytes/token is not smaller than f32's {}",
            case.name,
            floors.head_dim * 4
        );
        if !matches!(case.name, "affine8" | "int8") {
            assert!(
                per_token <= floors.head_dim * 2,
                "{}: {per_token} bytes/token should be at most 2 bytes/value",
                case.name
            );
        }
    }
}
