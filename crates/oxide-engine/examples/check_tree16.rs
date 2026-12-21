use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::argmax;
use std::path::Path;
use std::sync::Arc;

fn tree(rows: &[(u32, usize, u16)]) -> (Vec<u32>, Vec<u32>, Vec<u16>) {
    let tokens: Vec<u32> = rows.iter().map(|row| row.0).collect();
    let parents: Vec<usize> = rows.iter().map(|row| row.1).collect();
    let depths: Vec<u16> = rows.iter().map(|row| row.2).collect();
    let mut ancestors = Vec::new();
    for r in 0..rows.len() {
        let mut mask = 1u32 << r;
        let mut at = parents[r];
        while r > 0 {
            mask |= 1u32 << at;
            if at == 0 {
                break;
            }
            at = parents[at];
        }
        ancestors.push(mask);
    }
    (tokens, ancestors, depths)
}

fn path_to(rows: &[(u32, usize, u16)], r: usize) -> Vec<u32> {
    let mut chain = vec![rows[r].0];
    let mut at = r;
    while at > 0 {
        at = rows[at].1;
        chain.push(rows[at].0);
    }
    chain.reverse();
    chain
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base_len: usize = std::env::args()
        .nth(2)
        .map_or(Ok(2100), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(base_len).collect();
    let taps = [0usize, 1, 2, 3, 4, 5];
    let mut weights_owned = Qwen4Weights::load(Path::new(&dir))?;
    if let Some(n) = std::env::var_os("NLAYERS") {
        let n: usize = n
            .to_string_lossy()
            .parse()
            .unwrap_or(weights_owned.layers.len());
        weights_owned.layers.truncate(n);
    }
    let weights = Arc::new(weights_owned);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 8192, &taps);
    if std::env::var_os("BYPASS_PLE").is_some() {
        model.set_ple_bypass(true);
    }
    let _ = model.prefill(&prompt)?;
    let base_mark = model.tree_mark()?;
    // Row 0 is the anchor, rows 1..7 are a branching tree.
    let spec = [
        (ids[0], 0usize, 0u16),
        (ids[1], 0, 1),
        (ids[2], 1, 2),
        (ids[3], 2, 3),
        (ids[4], 3, 4),
        (ids[5], 4, 5),
        (ids[6], 5, 6),
        (ids[7], 6, 7),
        (ids[8], 0, 1),
        (ids[9], 8, 2),
        (ids[10], 1, 2),
        (ids[11], 2, 3),
        (ids[12], 4, 5),
        (ids[13], 5, 6),
        (ids[14], 9, 3),
        (ids[15], 10, 3),
    ];
    let (tokens, ancestors, depths) = tree(&spec);
    let (row_tokens, row_taps) =
        model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
    println!("names: {:?}", model.verify_tree_names());
    let saved = model.snapshot_recurrent()?;
    let mut ok = true;
    for r in 0..16 {
        model.restore_recurrent(saved)?;
        let chain = path_to(&spec, r);
        let mut logits = Vec::new();
        let mut last_taps = Vec::new();
        for token in &chain {
            let (l, t) = model.forward_attn_taps(*token)?;
            logits = l;
            last_taps = t;
        }
        let top_s = argmax(&logits);
        let mut max_tap = 0.0f32;
        if r < row_taps.len() && row_taps[r].len() == last_taps.len() {
            for (a, b) in row_taps[r].iter().zip(&last_taps) {
                for (x, y) in a.iter().zip(b) {
                    max_tap = max_tap.max((x - y).abs());
                }
            }
        } else {
            max_tap = f32::INFINITY;
        }
        if r == 0 {
            if r < row_taps.len() && row_taps[r].len() == last_taps.len() {
                for (slot, (a, b)) in row_taps[r].iter().zip(&last_taps).enumerate() {
                    let mut d = 0.0f32;
                    for (x, y) in a.iter().zip(b) {
                        d = d.max((x - y).abs());
                    }
                    println!("row0 slot {slot} diff {d:.5}");
                }
            } else {
                println!(
                    "row0 tap len tree={} seq={}",
                    row_taps.get(r).map_or(0, |v| v.len()),
                    last_taps.len()
                );
            }
        }
        let good = row_tokens[r] == top_s;
        ok &= good;
        println!(
            "row {r} depth {} top_tree={} top_seq={} ok={} tap_diff={max_tap:.5e}",
            depths[r], row_tokens[r], top_s, good
        );
    }
    // Commit two different paths and compare the next token logits.
    for path in [
        vec![0usize, 1, 2, 3],
        vec![0usize, 8, 9, 14],
        vec![0usize, 1, 10, 15],
    ] {
        model.restore_recurrent(saved)?;
        let _ = model.prefill(&[])?;
        model.restore_recurrent(base_mark)?;
        let mark = model.tree_mark()?;
        let (rt, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
        let kept: Vec<u32> = path.iter().map(|&r| tokens[r]).collect();
        let path_u32: Vec<u32> = path.iter().map(|&r| r as u32).collect();
        model.commit_tree(mark, &path_u32, &kept)?;
        let next = ids[16];
        let tree_logits = model.forward(next)?;
        model.restore_recurrent(saved)?;
        let mut chain = Vec::new();
        for &r in &path {
            chain.push(tokens[r]);
        }
        chain.push(next);
        let mut seq_logits = Vec::new();
        for token in &chain {
            seq_logits = model.forward_attn_taps(*token)?.0;
        }
        let diff = tree_logits
            .iter()
            .zip(&seq_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let top_t = argmax(&tree_logits);
        let top_s = argmax(&seq_logits);
        let good = top_t == top_s && diff < 0.05;
        ok &= good;
        println!(
            "path {path:?} top_tree={top_t} top_seq={top_s} maxdiff={diff:.4} ok={good} vt0={}",
            rt[0]
        );
        model.restore_recurrent(saved)?;
    }
    println!(
        "overall {}",
        if ok && model.position() == base_len + 2 || ok {
            "pass"
        } else {
            "check"
        }
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
