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
    // Reference: sequential logits after processing seq[0..=289].
    let mut ref_logits = Vec::new();
    for &t in &seq[..=289] {
        ref_logits = model.forward(t)?;
    }
    model.restore_recurrent(mark0)?;
    let total = 282usize;
    let mut pos = 0usize;
    while pos < total {
        let take = (total - pos).min(5);
        let mut tokens = vec![0u32; 8];
        let mut depths = vec![0u16; 8];
        let mut ancestors = vec![0u32; 8];
        if take == 5 {
            tokens[0] = seq[pos];
            depths[0] = 0;
            ancestors[0] = 1;
            tokens[1] = seq[pos + 1];
            depths[1] = 1;
            ancestors[1] = 0b11;
            tokens[2] = seq[pos + 2];
            depths[2] = 2;
            ancestors[2] = 0b111;
            tokens[3] = seq[pos + 3].wrapping_add(1);
            depths[3] = 3;
            ancestors[3] = 0b1111;
            tokens[4] = seq[pos + 1].wrapping_add(1);
            depths[4] = 1;
            ancestors[4] = 0b10001;
            tokens[5] = seq[pos + 3];
            depths[5] = 3;
            ancestors[5] = 0b100111;
            tokens[6] = seq[pos + 4];
            depths[6] = 4;
            ancestors[6] = 0b1100111;
            tokens[7] = seq[pos + 2].wrapping_add(1);
            depths[7] = 2;
            ancestors[7] = 0b10010001;
            let (rows, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
            if rows[0] != seq[pos + 1]
                || rows[1] != seq[pos + 2]
                || rows[2] != seq[pos + 3]
                || rows[5] != seq[pos + 4]
            {
                println!("mismatch pos={pos} rows={rows:?}");
            }
            let mark = model.tree_mark()?;
            let path = [0u32, 1, 2, 5, 6];
            let kept: Vec<u32> = path.iter().map(|&r| tokens[r as usize]).collect();
            model.commit_tree(mark, &path, &kept)?;
        } else {
            for r in 0..take {
                tokens[r] = seq[pos + r];
                depths[r] = r as u16;
                ancestors[r] = (1u32 << (r + 1)) - 1;
            }
            let (_, _) = model.forward_verify_tree_tokens_taps(
                &tokens[..take],
                &ancestors[..take],
                &depths[..take],
            )?;
            let mark = model.tree_mark()?;
            let path: Vec<u32> = (0..take as u32).collect();
            model.commit_tree(mark, &path, &tokens[..take])?;
        }
        pos += take;
    }
    let mut logits = Vec::new();
    for &t in &seq[282..=289] {
        logits = model.forward(t)?;
    }
    let top_t = argmax(&logits);
    let top_s = argmax(&ref_logits);
    let md = logits
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "branch drift after 282: top_tree={top_t} top_seq={top_s} maxdiff={md:.5e} score380={} score36373={}",
        logits[380], logits[36373]
    );
    Ok(())
}
