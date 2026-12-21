use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let file = std::env::args().nth(2).ok_or("prompt")?;
    let text = std::fs::read_to_string(file)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(4096).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let names = model.debug_batch_steps();
    let targets = [10usize, 30, 60];
    for want in targets {
        let mut seen = 0usize;
        let mut idx = 0usize;
        for (i, n) in names.iter().enumerate() {
            if *n == "moe_gather_q4_mpp" {
                seen += 1;
                if seen == want {
                    idx = i;
                    break;
                }
            }
        }
        if idx == 0 {
            continue;
        }
        model.reset();
        model.set_debug_step_limit(Some(idx + 1));
        let _ = model.prefill(&tokens);
        model.set_debug_step_limit(None);
        if let Some((counts, padded)) = model.batch_counts() {
            let total: u32 = counts.iter().sum();
            let lastp = padded[padded.len() - 1];
            let maxc = *counts.iter().max().unwrap();
            let minc = *counts.iter().min().unwrap();
            let active = counts.iter().filter(|&&c| c > 0).count();
            let t64: u32 = counts.iter().map(|c| c.div_ceil(64)).sum();
            let t32: u32 = counts.iter().map(|c| c.div_ceil(32)).sum();
            let p32: u32 = counts.iter().map(|c| c.div_ceil(32) * 32).sum();
            println!(
                "want {want} idx {idx} name {} total {total} min {minc} max {maxc} active {active} padded_end {lastp} tiles64 {t64} tiles32 {t32} p32 {p32}",
                names[idx]
            );
            let mut top = counts.clone();
            top.sort_by(|a, b| b.cmp(a));
            println!("top10 {:?}", &top[..10]);
        }
    }
    Ok(())
}
