use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::argmax;
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let seq: Vec<u32> = std::fs::read_to_string("/tmp/seq_tokens.txt")?
        .lines()
        .map(|l| l.parse::<u32>().unwrap())
        .collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(
        Arc::clone(&weights),
        16384,
        &[19, 23, 27, 31, 35],
    );
    let _ = model.prefill(&ids)?;
    let mark0 = model.snapshot_recurrent()?;
    let total = 288usize;
    // Sequential reference over seq[..=total] (289 tokens).
    let mut ref_logits = Vec::new();
    for &t in &seq[..=total] {
        ref_logits = model.forward(t)?;
    }
    model.restore_recurrent(mark0)?;
    println!("position after restore {}", model.position());
    let mut pos = 0usize;
    while pos < total {
        let chunk = 8usize.min(total - pos);
        let tokens: Vec<u32> = seq[pos..pos + chunk].to_vec();
        // Linear tree rows.
        let ancestors: Vec<u32> = (0..chunk).map(|r| (1u32 << (r + 1)) - 1).collect();
        let depths: Vec<u16> = (0..chunk).map(|r| r as u16).collect();
        let (rows, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
        for r in 0..chunk {
            if r + 1 < chunk && rows[r] != tokens[r + 1] {
                println!(
                    "cycle pos={pos} row={r}: tree next={} seq={}",
                    rows[r],
                    tokens[r + 1]
                );
            }
        }
        let mark = model.tree_mark()?;
        let path: Vec<u32> = (0..chunk as u32).collect();
        model.commit_tree(mark, &path, &tokens)?;
        pos += chunk;
    }
    let tree_logits = model.forward(seq[total])?;
    let top_t = argmax(&tree_logits);
    let top_s = argmax(&ref_logits);
    let md = tree_logits
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "after {total} tree-committed tokens + {}: top_tree={top_t} top_seq={top_s} maxdiff={md:.5e}",
        seq[total]
    );
    let mut idx_t: Vec<usize> = (0..tree_logits.len()).collect();
    let mut idx_s: Vec<usize> = (0..ref_logits.len()).collect();
    idx_t.sort_by(|&a, &b| tree_logits[b].partial_cmp(&tree_logits[a]).unwrap());
    idx_s.sort_by(|&a, &b| ref_logits[b].partial_cmp(&ref_logits[a]).unwrap());
    println!(
        "tree top5 {:?}",
        idx_t[..5]
            .iter()
            .map(|&i| (i, tree_logits[i]))
            .collect::<Vec<_>>()
    );
    println!(
        "seq  top5 {:?}",
        idx_s[..5]
            .iter()
            .map(|&i| (i, ref_logits[i]))
            .collect::<Vec<_>>()
    );
    Ok(())
}
