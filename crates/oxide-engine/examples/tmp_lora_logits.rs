use std::path::Path;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("usage: tmp_lora_logits <checkpoint> <lora> <out>")?;
    let lora = args.next().ok_or("missing lora")?;
    let out = args.next().ok_or("missing out")?;
    let dir = Path::new(&dir);
    let tokenizer = oxide_io::Tokenizer::from_dir(dir)?;
    let prompt_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/review-find-issues-go.md");
    let ids = tokenizer.encode(&std::fs::read_to_string(prompt_path)?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(525).collect();
    if std::env::var_os("TMP_TREE").is_some() {
        let tokens: Vec<u32> = vec![2716, 1546, 1248, 2526, 4778, 9522, 9990, 13, 11, 6103, 3841, 16338, 13280, 8153, 14, 99];
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let argmax = |values: &[f32]| -> u32 {
            values
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i as u32)
        };
        let weights_path = Path::new(&dir);
        let lora_path = if lora == "none" {
            None
        } else {
            Some(Path::new(&lora))
        };
        let weights = std::sync::Arc::new(match lora_path {
            Some(path) => Qwen4Weights::load_with_lora(weights_path, path)?,
            None => Qwen4Weights::load(weights_path)?,
        });
        let mut model = Qwen4Model::from_weights_with_context(weights, 8192);
        for rows in [1usize, 2, 4, 8, 9] {
            model.reset();
            let mut ancestors = vec![0u32; rows];
            let depths: Vec<u16> = (0..rows).map(|row| row as u16).collect();
            let mut mask = 0u32;
            for row in 0..rows {
                mask |= 1 << row;
                ancestors[row] = mask;
            }
            let toks = &tokens[..rows];
            let _ = model.forward_verify_tree_tokens_taps(toks, &ancestors, &depths)?;
            let tree_logits = model.read_tree_logits_rows(&(0..rows).collect::<Vec<_>>())?;
            model.reset();
            let mut seq = Vec::new();
            for &token in toks {
                seq.push(model.forward(token)?);
            }
            for row in 0..rows {
                println!(
                    "tree rows={rows} row={row} diff={:.4} arg={} vs {}",
                    max_diff(&tree_logits[row], &seq[row]),
                    argmax(&tree_logits[row]),
                    argmax(&seq[row])
                );
            }
        }
        return Ok(());
    }
    let weights = std::sync::Arc::new(Qwen4Weights::load_with_lora(dir, Path::new(&lora))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, 32768);
    if let Some(error) = model.gpu_error() {
        return Err(format!("gpu plan unavailable: {error}").into());
    }
    if std::env::var_os("TMP_PROFILE").is_some() {
        let profile = model.profile_batch_steps(&prompt)?;
        let mut total = 0.0f64;
        for (name, seconds, count) in &profile {
            total += seconds;
            println!("{name:28} count={count:4} ms={:.2}", seconds * 1e3);
        }
        println!("total ms={:.2}", total * 1e3);
        return Ok(());
    }
    let logits = model.prefill(&prompt)?;
    if std::env::var_os("TMP_COMPARE").is_some() {
        model.reset();
        let mut token_logits = Vec::new();
        for &id in &prompt {
            token_logits = model.forward(id)?;
        }
        let max_diff = logits
            .iter()
            .zip(&token_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let argmax = |values: &[f32]| -> usize {
            values
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i)
        };
        println!(
            "compare batch_top={} token_top={} max_diff={max_diff}",
            argmax(&logits),
            argmax(&token_logits)
        );
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|value| value.to_le_bytes()).collect();
    std::fs::write(out, bytes)?;
    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("top {:?}", &ranked[..8.min(ranked.len())]);
    Ok(())
}
