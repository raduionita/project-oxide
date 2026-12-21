//! Long-context QSA, block-verify rollback and batched-prefill floors on the
//! real Qwen4 Q4 checkpoint. Heavy, so ignored by default:
//!
//! ```text
//! cargo test --release -p oxide-engine --test qwen4_correctness -- --ignored --nocapture
//! ```
//!
//! Needs the pinned snapshot in the HF cache and an A-series GPU.

use std::path::{Path, PathBuf};

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::argmax;

const REPO: &str = "models--mlx-community--Qwen4-35B-A3B-4bit";

fn snapshot_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let root = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(REPO)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    entries.pop()
}

fn model(dir: &Path, context: usize) -> Qwen4Model {
    let weights = std::sync::Arc::new(Qwen4Weights::load(dir).expect("weights load"));
    let model = Qwen4Model::from_weights_with_context(weights, context);
    assert!(
        model.gpu_error().is_none(),
        "gpu plan unavailable: {:?}",
        model.gpu_error()
    );
    model
}

fn long_prompt(dir: &Path, len: usize) -> Vec<u32> {
    let prompt_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/review-find-issues-go.md");
    let tokenizer = oxide_io::Tokenizer::from_dir(dir).expect("tokenizer loads");
    let ids = tokenizer
        .encode(&std::fs::read_to_string(prompt_path).expect("prompt readable"))
        .expect("prompt encodes");
    assert!(!ids.is_empty(), "prompt encodes to no tokens");
    ids.iter().copied().cycle().take(len).collect()
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let softmax = |values: &[f32]| -> Vec<f64> {
        let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let exp: Vec<f64> = values
            .iter()
            .map(|value| (f64::from(*value) - max).exp())
            .collect();
        let sum: f64 = exp.iter().sum();
        exp.into_iter().map(|value| value / sum).collect()
    };
    let p = softmax(p);
    let q = softmax(q);
    p.iter()
        .zip(&q)
        .map(|(p, q)| if *p > 0.0 { p * (p / q).ln() } else { 0.0 })
        .sum()
}

#[test]
#[ignore = "needs the 32 GB Qwen4 snapshot in the HF cache"]
fn long_context_qsa_floor_and_rollback_matrix() {
    let Some(dir) = snapshot_dir() else {
        eprintln!("no Qwen4 snapshot in the HF cache, skipping");
        return;
    };
    let prompt = long_prompt(&dir, 2304);
    let mut model = model(&dir, 8192);
    let names = model.gpu_names();
    for want in [
        "qsa_prepare_queries",
        "qsa_pool_keys",
        "qsa_score_rows",
        "qsa_select_rows",
        "qsa_attn_gather_split",
        "qsa_attn_merge_rows",
    ] {
        assert!(
            names.iter().any(|(name, _)| *name == want),
            "single-token plan lacks {want}: {names:?}"
        );
    }

    // QSA sparse selection at a context past the 2048-token budget.
    model.reset();
    let logits = model.prefill(&prompt).expect("prefill");
    assert!(logits.iter().all(|value| value.is_finite()));
    assert_eq!(
        model.debug_guard().unwrap_or_default(),
        Vec::<u32>::new(),
        "QSA guard flagged a non-finite row"
    );
    let (scores, bitmap, words, ..) = model.debug_qsa().expect("batch QSA plan");
    let blocks_per_row = words * 32;
    let complete = prompt.len() / 4;
    let mut nonfinite = 0usize;
    for row in 0..128 {
        for block in 0..complete.min(blocks_per_row) {
            if !scores[row * blocks_per_row + block].is_finite() {
                nonfinite += 1;
            }
        }
    }
    assert_eq!(nonfinite, 0, "non-finite indexer scores in the last batch");
    let mut min_bits = usize::MAX;
    let mut max_bits = 0usize;
    for row in 0..128 {
        let mut bits = 0usize;
        for word in 0..words.min(blocks_per_row / 32) {
            bits += bitmap[row * words + word].count_ones() as usize;
        }
        min_bits = min_bits.min(bits);
        max_bits = max_bits.max(bits);
    }
    assert_eq!(
        (min_bits, max_bits),
        (512, 513),
        "sparse rows must keep 512 complete blocks plus one partial tail"
    );
    println!(
        "qsa long context: scores_finite rows=128 blocks={complete} bitmap_bits={min_bits}..{max_bits}"
    );

    // Sequential greedy reference from the same post-prefill state.
    let mut greedy = Vec::new();
    let mut walk = logits.clone();
    for _ in 0..16 {
        let token = argmax(&walk);
        greedy.push(token);
        walk = model.forward(token).expect("token path");
    }
    let vocab = logits.len();
    let block = 7usize;
    let wrong = |want: u32| (want + 1) % vocab as u32;

    for accept in [0usize, 1, 4, 6, 7] {
        model.reset();
        let base = model.prefill(&prompt).expect("prefill");
        let pending = argmax(&base);
        assert_eq!(
            pending, greedy[0],
            "pending token mismatch at accept {accept}"
        );
        let mut seq = vec![pending];
        for slot in 0..block {
            seq.push(if slot < accept {
                greedy[1 + slot]
            } else {
                wrong(greedy[1 + slot])
            });
        }
        let mark = model.snapshot_recurrent().expect("snapshot");
        let rows = model.forward_verify(&seq).expect("verify");
        assert_eq!(rows.len(), seq.len() * vocab);
        let row = |at: usize| &rows[at * vocab..(at + 1) * vocab];
        for slot in 0..accept {
            assert_eq!(
                argmax(row(slot)),
                seq[1 + slot],
                "accept {accept} slot {slot} mismatch"
            );
        }
        if accept < block {
            assert_ne!(
                argmax(row(accept)),
                seq[1 + accept],
                "wrong draft at accept {accept} was accepted"
            );
        } else {
            assert_eq!(argmax(row(block)), greedy[1 + block]);
        }
        if accept < block {
            model.restore_recurrent(mark).expect("restore");
            let replayed = model.prefill(&seq[..=accept]).expect("replay");
            assert_eq!(
                argmax(&replayed),
                greedy[1 + accept],
                "replayed state diverged at accept {accept}"
            );
            let mut token = argmax(&replayed);
            for slot in 0..4 {
                let want = greedy[1 + accept + slot];
                assert_eq!(token, want, "post-rollback token {slot} at accept {accept}");
                if slot < 3 {
                    token = argmax(&model.forward(token).expect("forward"));
                }
            }
        } else {
            let mut token = argmax(row(block));
            for slot in 0..4 {
                let want = greedy[1 + block + slot];
                assert_eq!(token, want, "post-full-accept token {slot}");
                if slot < 3 {
                    token = argmax(&model.forward(token).expect("forward"));
                }
            }
        }
        println!("rollback accept={accept} ok");
    }
}

#[test]
#[ignore = "needs the 32 GB Qwen4 snapshot in the HF cache"]
fn batched_prefill_floor_matches_token_path() {
    let Some(dir) = snapshot_dir() else {
        eprintln!("no Qwen4 snapshot in the HF cache, skipping");
        return;
    };
    let prompt = long_prompt(&dir, 502);
    let mut model = model(&dir, 8192);
    let batch = model.prefill(&prompt).expect("batch prefill");
    let mut batch_tokens = Vec::new();
    let mut logits = batch.clone();
    for _ in 0..16 {
        let next = argmax(&logits);
        batch_tokens.push(next);
        logits = model.forward(next).expect("batch continuation");
    }
    model.reset();
    let mut token = Vec::new();
    for &id in &prompt {
        token = model.forward(id).expect("token forward");
    }
    let mut token_tokens = Vec::new();
    let mut logits = token.clone();
    for _ in 0..16 {
        let next = argmax(&logits);
        token_tokens.push(next);
        logits = model.forward(next).expect("token continuation");
    }
    assert!(batch.iter().all(|value| value.is_finite()));
    assert!(token.iter().all(|value| value.is_finite()));
    assert_eq!(
        argmax(&batch),
        argmax(&token),
        "batch/token top-1 differ at 502"
    );
    assert_eq!(
        batch_tokens, token_tokens,
        "batch and token paths disagree on greedy continuation"
    );
    let distance = kl(&token, &batch);
    println!(
        "batched floor len=502 top={} kl={distance:.6e} continuation=16/16",
        argmax(&batch)
    );
    // The batched path stages FP16 MMA tiles against the token path's FP32 GEMV;
    // keep a bounded drift while exact greedy continuation stays identical.
    assert!(distance < 5e-2, "batched prefill KL {distance} too large");
}

#[test]
#[ignore]
fn tree_verify_rows_and_sparse_branches_match_sequential() {
    let Some(dir) = snapshot_dir() else {
        return;
    };
    let mut model = model(&dir, 8192);
    let prompt = long_prompt(&dir, 2304);
    let logits0 = model.prefill(&prompt).expect("prefill");
    let base = model.snapshot_state().expect("snapshot");
    let mut seq = vec![logits0.clone()];
    let mut plain = Vec::new();
    let mut next = logits0.clone();
    for _ in 0..16 {
        let token = argmax(&next);
        plain.push(token);
        next = model.forward(token).expect("forward");
        seq.push(next.clone());
    }
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    for rows in [4usize, 8, 9, 16] {
        model.restore_state(&base).expect("restore");
        let tokens = plain[..rows].to_vec();
        let mut ancestors = vec![0u32; rows];
        let mut mask = 0u32;
        for (row, slot) in ancestors.iter_mut().enumerate() {
            mask |= 1u32 << row;
            *slot = mask;
        }
        let depths: Vec<u16> = (0..rows).map(|row| row as u16).collect();
        model
            .forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)
            .expect("verify chain");
        let logs = model
            .read_tree_logits_rows(&(0..rows).collect::<Vec<_>>())
            .expect("chain logits");
        for (row, logits) in logs.iter().enumerate() {
            let reference = &seq[row + 1];
            let diff = max_diff(logits, reference);
            println!(
                "chain rows={rows} row={row} diff={diff:.6} arg={} vs {}",
                argmax(logits),
                argmax(reference)
            );
            assert_eq!(
                argmax(logits),
                argmax(reference),
                "chain rows {rows} row {row} argmax drift {diff}"
            );
        }
    }
    let vocab = logits0.len() as u32;
    let mut tokens = vec![0u32; 16];
    let mut ancestors = vec![0u32; 16];
    let mut depths = vec![0u16; 16];
    tokens[0] = plain[0];
    ancestors[0] = 1;
    let mut parent = 0usize;
    for depth in 1..=7 {
        let main = 2 * depth - 1;
        let side = 2 * depth;
        tokens[main] = plain[depth];
        ancestors[main] = ancestors[parent] | (1u32 << main);
        depths[main] = depth as u16;
        tokens[side] = plain[depth].wrapping_add(7 + depth as u32) % vocab;
        ancestors[side] = ancestors[parent] | (1u32 << side);
        depths[side] = depth as u16;
        parent = main;
    }
    tokens[15] = plain[8].wrapping_add(31) % vocab;
    ancestors[15] = ancestors[parent] | (1u32 << 15);
    depths[15] = 8;
    let path_rows: Vec<u32> = vec![0, 1, 3, 5, 7, 9, 11, 13];
    let path_idx: Vec<usize> = path_rows.iter().map(|&row| row as usize).collect();
    model.restore_state(&base).expect("restore");
    model
        .forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)
        .expect("verify branched");
    let path_logits = model
        .read_tree_logits_rows(&path_idx)
        .expect("branched logits");
    let mut side_variant = tokens.clone();
    for &row in &[2usize, 4, 6, 8, 10, 12, 14, 15] {
        side_variant[row] = side_variant[row].wrapping_add(101 + row as u32) % vocab;
    }
    model.restore_state(&base).expect("restore");
    model
        .forward_verify_tree_tokens_taps(&side_variant, &ancestors, &depths)
        .expect("verify side variant");
    let side_logits = model
        .read_tree_logits_rows(&path_idx)
        .expect("side variant logits");
    for (depth, (logits, reference)) in path_logits.iter().zip(seq.iter().skip(1)).enumerate() {
        let diff = max_diff(logits, reference);
        assert_eq!(
            argmax(logits),
            argmax(reference),
            "branched depth {depth} argmax drift {diff}"
        );
        println!(
            "branched depth={depth} diff={diff:.6} arg={} vs {}",
            argmax(logits),
            argmax(reference)
        );
    }
    for (depth, (first, second)) in path_logits.iter().zip(&side_logits).enumerate() {
        let diff = max_diff(first, second);
        assert_eq!(argmax(first), argmax(second), "side depth {depth} argmax");
        println!("side depth={depth} diff={diff:.6}");
    }
    model.restore_state(&base).expect("restore");
    let mark = model.tree_mark().expect("mark");
    model
        .forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)
        .expect("verify commit");
    let kept: Vec<u32> = path_rows.iter().map(|&row| tokens[row as usize]).collect();
    model
        .commit_tree(mark, &path_rows, &kept)
        .expect("commit tree");
    let after = model.forward(plain[8]).expect("post commit");
    assert_eq!(
        argmax(&after),
        argmax(&seq[9]),
        "post-commit argmax mismatch"
    );
    let drift = kl(&after, &seq[9]);
    println!("post-commit KL {drift:.6e}");
}
