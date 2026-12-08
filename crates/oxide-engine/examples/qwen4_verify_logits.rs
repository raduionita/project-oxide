//! Prints one verify chunk's logits, to compare two builds on the same rows.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_verify_logits <ckpt> <corpus> [prompt] [rows]")?;
    let corpus = std::env::args()
        .nth(2)
        .ok_or("usage: qwen4_verify_logits <ckpt> <corpus> [prompt] [rows]")?;
    let prompt: usize = std::env::args()
        .nth(3)
        .map_or(Ok(4096usize), |v| v.parse())?;
    let rows: usize = std::env::args().nth(4).map_or(Ok(8usize), |v| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?
        .encode(&std::fs::read_to_string(&corpus)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let chunk: Vec<u32> = ids
        .iter()
        .copied()
        .cycle()
        .skip(prompt)
        .take(rows)
        .collect();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 262_144)?;
    let _ = model.prefill(&tokens)?;
    let logits = model.forward_verify(&chunk)?;
    let vocab = logits.len() / rows;
    for row in 0..rows {
        let slice = &logits[row * vocab..(row + 1) * vocab];
        let top = oxide_engine::spec::argmax(slice) as usize;
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_unstable_by(|a, b| {
            slice[*b]
                .partial_cmp(&slice[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        println!(
            "row {row} top={top} logit={:.6} second={}/{} third={}/{}",
            slice[top], order[1], slice[order[1]], order[2], slice[order[2]]
        );
    }
    Ok(())
}
