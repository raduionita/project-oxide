//! Prints the top logits for a prompt through the batched or per-token path.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_logits <checkpoint> <batch|token> [len]")?;
    let mode = args.next().unwrap_or_else(|| "batch".into());
    let len = args
        .next()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(16);
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    let tokens: Vec<u32> = pattern.iter().copied().cycle().take(len).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let logits = if mode == "verify" {
        // One verify row has to match the last token step of the token path.
        model.prefill(&tokens[..tokens.len() - 1])?;
        model.forward_verify(&tokens[tokens.len() - 1..])?
    } else if mode == "batch" {
        model.prefill(&tokens)?
    } else if mode == "host" {
        let mut out = Vec::new();
        for token in &tokens {
            out = model.forward_host(*token)?;
        }
        out
    } else {
        let mut out = Vec::new();
        for token in &tokens {
            out = model.forward(*token)?;
        }
        out
    };
    // Rank every logit so two runs can be compared by index and value.
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (index, value) in top.iter().take(8) {
        println!("{index} {value:.6}");
    }
    println!("sum {:.6}", logits.iter().sum::<f32>());
    // Fixed indices make three runs easy to line up.
    for at in [0usize, 353, 95882, 220] {
        println!("at {at} {:.6}", logits[at]);
    }
    Ok(())
}
