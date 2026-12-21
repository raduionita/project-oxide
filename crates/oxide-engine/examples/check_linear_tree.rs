use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::argmax;
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base: usize = std::env::args()
        .nth(2)
        .map_or(Ok(282), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let seq: Vec<u32> = std::fs::read_to_string("/tmp/seq_tokens.txt")?
        .lines()
        .map(|l| l.parse::<u32>().unwrap())
        .collect();
    let taps = [19usize, 23, 27, 31, 35];
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps);
    let _ = model.prefill(&ids)?;
    for &t in &seq[..base] {
        let _ = model.forward(t)?;
    }
    let mark = model.snapshot_recurrent()?;
    let tokens: Vec<u32> = seq[base..base + 8].to_vec();
    let ancestors: Vec<u32> = (0..8).map(|r| (1u32 << (r + 1)) - 1).collect();
    let depths: Vec<u16> = (0..8).map(|r| r as u16).collect();
    let (rows, ttaps) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
    // Sequential chain from restored state.
    model.restore_recurrent(mark)?;
    let mut seq_taps = Vec::new();
    let mut seq_rows = Vec::new();
    for &t in &tokens {
        let (l, tp) = model.forward_attn_taps(t)?;
        seq_taps.push(tp);
        seq_rows.push(argmax(&l));
    }
    println!("base={base} tokens={tokens:?}");
    for r in 0..8 {
        let mut md = [0.0f32; 5];
        for s in 0..5 {
            for (a, b) in ttaps[r][s].iter().zip(&seq_taps[r][s]) {
                md[s] = md[s].max((a - b).abs());
            }
        }
        println!(
            "row {r} tree={} seq={} ok={} tapdiffs={:?}",
            rows[r],
            seq_rows[r],
            rows[r] == seq_rows[r],
            md
        );
    }
    Ok(())
}
