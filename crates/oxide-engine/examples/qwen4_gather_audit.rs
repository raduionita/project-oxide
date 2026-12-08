//! Compares the per-row gather against the 16-row union tile on one chunk.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_gather_audit <ckpt> <corpus> [rows]")?;
    let corpus = std::env::args()
        .nth(2)
        .ok_or("usage: qwen4_gather_audit <ckpt> <corpus> [rows]")?;
    let rows: usize = std::env::args()
        .nth(3)
        .map_or(Ok(4096usize), |v| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?
        .encode(&std::fs::read_to_string(&corpus)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(rows).collect();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 262_144)?;
    let logits = model.prefill(&tokens)?;
    println!(
        "logits finite={} top={}",
        logits.iter().all(|value| value.is_finite()),
        oxide_engine::spec::argmax(&logits)
    );
    // The chunk plan's own rows first, where the row count is large.
    let chunk_rows = rows.min(4096);
    if let Some((gather, union)) = model.debug_gather_pair(chunk_rows) {
        let mut worst = 0.0f32;
        for at in 0..chunk_rows * 4096 {
            worst = worst.max((gather[at] - union[at]).abs());
        }
        println!("batch plan rows={chunk_rows} worst={worst:e}");
    }
    // A verify chunk at the prompt's end runs the top-k selection.
    let verify: usize = std::env::args().nth(4).map_or(Ok(8usize), |v| v.parse())?;
    let chunk: Vec<u32> = ids
        .iter()
        .copied()
        .cycle()
        .skip(rows)
        .take(verify)
        .collect();
    let _ = model.forward_verify(&chunk)?;
    let (gather, union) = model
        .debug_verify_gather_pair(verify)
        .ok_or("no verify audit buffers")?;
    let rows = verify;
    let hidden = 16 * 256;
    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize, 0usize);
    let mut over = 0usize;
    let mut sum = 0.0f64;
    for row in 0..rows {
        for at in 0..hidden {
            let a = gather[row * hidden + at];
            let b = union[row * hidden + at];
            let diff = (a - b).abs();
            sum += f64::from(diff);
            if diff > 0.01 {
                over += 1;
            }
            if diff > worst {
                worst = diff;
                worst_at = (row, at / 256, at % 256);
            }
        }
    }
    println!(
        "gather vs union: worst={worst:e} at row/head/dim={worst_at:?} mean={:.3e} over0.01={over}",
        sum / (rows * hidden) as f64
    );
    for row in 0..rows.min(6) {
        let mut row_worst = 0.0f32;
        for at in 0..hidden {
            row_worst = row_worst.max((gather[row * hidden + at] - union[row * hidden + at]).abs());
        }
        println!(
            "row {row} worst={row_worst:e} gather0={:?} union0={:?}",
            &gather[row * hidden..row * hidden + 3],
            &union[row * hidden..row * hidden + 3]
        );
    }
    let (row, head, dim) = worst_at;
    println!(
        "gather={} union={}",
        gather[row * hidden + head * 256 + dim],
        union[row * hidden + head * 256 + dim]
    );
    Ok(())
}
