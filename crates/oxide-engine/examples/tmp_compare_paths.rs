use std::path::Path;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| value.is_finite())
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(index, _)| index as u32)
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: tmp_compare_paths <checkpoint>")?;
    let dir = Path::new(&dir);
    let tokenizer = oxide_io::Tokenizer::from_dir(dir)?;
    let prompt_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/review-find-issues-go.md");
    let text = std::fs::read_to_string(prompt_path)?;
    let ids = tokenizer.encode(&text)?;
    let max_len = std::env::var("TMP_MAX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(502);
    let prompt: Vec<u32> = if std::env::var_os("TMP_SYNTH").is_some() {
        let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
        pattern.iter().copied().cycle().take(max_len).collect()
    } else {
        ids.iter().copied().cycle().take(max_len).collect()
    };
    let context = std::env::var("TMP_CTX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(8192);
    let weights = std::sync::Arc::new(Qwen4Weights::load(dir)?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
    if let Some(error) = model.gpu_error() {
        return Err(format!("gpu plan unavailable: {error}").into());
    }
    if std::env::var_os("TMP_SERVER").is_some() {
        let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
        let tokens: Vec<u32> = pattern.iter().copied().cycle().take(640).collect();
        let warm = model.prefill_taps_window(&tokens, 2048);
        println!("server warm ok={}", warm.is_ok());
        for _ in 0..2 {
            model.reset_for_reuse();
            let again = model.prefill(&tokens);
            println!("server again ok={}", again.is_ok());
        }
        return Ok(());
    }
    {
        let weights = model.weights();
        for index in [3usize, 39] {
            let layer = &weights.layers[index];
            if let Some(attn) = &layer.attn {
                println!(
                    "layer {index} attn indexer={} q16={} o16={} o_tiled={} lora={} merged={:?} q_rows={} o_rows={}",
                    attn.indexer.is_some(),
                    attn.q.w16.is_some(),
                    attn.o.w16.is_some(),
                    attn.o.tiled.is_some(),
                    attn.lora.is_some(),
                    attn.lora.as_ref().map(|lora| lora.prefill_merged),
                    attn.q.rows,
                    attn.o.rows,
                );
            } else {
                println!("layer {index} gdn={}", layer.gdn.is_some());
            }
        }
    }
    let ends: Vec<usize> = if let Ok(only) = std::env::var("TMP_ONLY") {
        only.split(',')
            .filter_map(|value| value.trim().parse::<usize>().ok())
            .collect()
    } else {
        [1usize, 2, 3, 9, 17, 33, 65, 127, 128, 129, 255, 256, 257, 502, 640]
            .into_iter()
            .filter(|&len| len <= max_len)
            .collect()
    };
    let mut token_at = std::collections::HashMap::new();
    let mut next = None;
    for (at, &id) in prompt.iter().enumerate() {
        next = Some(model.forward(id)?);
        let len = at + 1;
        if ends.contains(&len) {
            token_at.insert(len, next.clone().unwrap());
        }
    }
    for len in ends {
        model.reset();
        let batch = model.prefill(&prompt[..len])?;
        let token = token_at.get(&len).unwrap();
        let bt = argmax(&batch);
        let tt = argmax(token);
        let max_diff = batch
            .iter()
            .zip(token)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "len={len:3} batch={bt:6} token={tt:6} same={} kl={:.3e} max={max_diff:.3}",
            bt == tt,
            kl(token, &batch)
        );
    }
    if std::env::var_os("TMP_QUICK").is_some() {
        return Ok(());
    }
    // Greedy continuation from both paths at 502.
    model.reset();
    let mut logits = model.prefill(&prompt)?;
    let mut batch_tokens = Vec::new();
    for _ in 0..64 {
        let next = argmax(&logits);
        batch_tokens.push(next);
        logits = model.forward(next)?;
    }
    println!("batch continuation {batch_tokens:?}");
    model.reset();
    let mut logits = None;
    for &id in &prompt {
        logits = Some(model.forward(id)?);
    }
    let mut logits = logits.unwrap();
    let mut token_tokens = Vec::new();
    for _ in 0..64 {
        let next = argmax(&logits);
        token_tokens.push(next);
        logits = model.forward(next)?;
    }
    println!("token continuation {token_tokens:?}");
    Ok(())
}
