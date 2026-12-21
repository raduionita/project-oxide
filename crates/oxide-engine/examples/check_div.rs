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
    let mut logits = Vec::new();
    // Process seq[0..=288] (289 tokens).
    for &t in &seq[..=288] {
        logits = model.forward(t)?;
    }
    let top = argmax(&logits);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    println!("after seq[..=288] argmax={} seq[289]={}", top, seq[289]);
    println!(
        "top6 {:?}",
        idx[..6].iter().map(|&i| (i, logits[i])).collect::<Vec<_>>()
    );
    println!("scores 380={} 36373={}", logits[380], logits[36373]);
    let mark = model.snapshot_recurrent()?;
    // sequential forward token seq[289] predicts seq[290]
    let next_logits = model.forward(seq[289])?;
    let top2 = argmax(&next_logits);
    let mut idx2: Vec<usize> = (0..next_logits.len()).collect();
    idx2.sort_by(|&a, &b| next_logits[b].partial_cmp(&next_logits[a]).unwrap());
    println!(
        "after seq[289] argmax={} seq[290]={} tree[290]={}",
        top2, seq[290], 380
    );
    println!(
        "top6 {:?}",
        idx2[..6]
            .iter()
            .map(|&i| (i, next_logits[i]))
            .collect::<Vec<_>>()
    );
    println!(
        "scores 380={} 36373={}",
        next_logits[380], next_logits[36373]
    );
    // Old verify from the same saved state over one token.
    model.restore_recurrent(mark)?;
    let v = model.forward_verify(&[seq[289]])?;
    let vtop = argmax(&v);
    let md = v
        .iter()
        .zip(&next_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "oldverify argmax={vtop} maxdiff={md:.5e} score380={} score36373={}",
        v[380], v[36373]
    );
    // Tree verify from the same saved state over one token.
    model.restore_recurrent(mark)?;
    let (rt, _) = model.forward_verify_tree_tokens_taps(&[seq[289]], &[1u32], &[0u16])?;
    println!("treeverify argmax={}", rt[0]);
    // Compare sequential forward after restore to ensure snapshot exact.
    model.restore_recurrent(mark)?;
    let s2 = model.forward(seq[289])?;
    let md2 = s2
        .iter()
        .zip(&next_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("restore seq maxdiff={md2:.5e}");
    Ok(())
}
