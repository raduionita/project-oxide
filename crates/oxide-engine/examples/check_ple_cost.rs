use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 40_000)?;
    let logits = model.prefill(&ids)?;
    let mut tok = oxide_engine::spec::argmax(&logits);
    for bypass in [false, true] {
        model.set_ple_bypass(bypass);
        let mut times = Vec::new();
        for rep in 0..40 {
            let mut seq = vec![tok];
            let mut t = tok.wrapping_mul(1664525).wrapping_add(rep * 7919);
            for j in 0..7 {
                seq.push((t % 248320) as u32);
                t = t.wrapping_mul(1664525).wrapping_add(1013904223);
            }
            let at = Instant::now();
            let rows = model.forward_verify(&seq)?;
            let ms = at.elapsed().as_secs_f64() * 1e3;
            times.push(ms);
            tok = oxide_engine::spec::argmax(&rows[..248320]);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let (h, m) = model.ple_cache_stats();
        let preads: u64 = model.ple_table_stats().iter().map(|t| t.2).sum();
        let bytes: u64 = model.ple_table_stats().iter().map(|t| t.3).sum();
        println!(
            "bypass={bypass} median {:.2}ms p10 {:.2} max {:.2} hits {h} misses {m} preads {preads} bytes {bytes}",
            times[20], times[4], times[39]
        );
    }
    Ok(())
}
