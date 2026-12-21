use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::argmax;
use std::path::Path;

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let sm = |v: &[f32]| -> Vec<f64> {
        let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = v
            .iter()
            .map(|x| (f64::from(*x) - f64::from(mx)).exp())
            .collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let p = sm(p);
    let q = sm(q);
    p.iter()
        .zip(&q)
        .map(|(a, b)| if *a > 0.0 { a * (a / b).ln() } else { 0.0 })
        .sum()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(64).collect();
    let chunk: Vec<u32> = ids.iter().copied().skip(64).take(8).collect();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 8192)?;
    let _ = model.prefill(&prompt)?;
    let verify = model.forward_verify(&chunk)?;
    let vocab = verify.len() / chunk.len();
    model.reset();
    let _ = model.prefill(&prompt)?;
    let mut seq_logits = Vec::new();
    for t in &chunk {
        seq_logits.push(model.forward(*t)?);
    }
    for r in 0..chunk.len() {
        let v = &verify[r * vocab..(r + 1) * vocab];
        let s = &seq_logits[r];
        let diff = v
            .iter()
            .zip(s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "row {r} top_v={} top_s={} maxdiff={diff:.4} kl={:.4e}",
            argmax(v),
            argmax(s),
            kl(s, v)
        );
    }
    Ok(())
}
