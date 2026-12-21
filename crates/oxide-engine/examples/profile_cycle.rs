use oxide_engine::dflash2::Dflash2Config;
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let draft = args.next().ok_or("draft")?;
    let prompt: usize = args.next().map_or(Ok(502), |v| v.parse())?;
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let tok = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids = tok.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 12288, &taps);
    let t0 = Instant::now();
    let _ = model.prefill(&tokens)?;
    println!(
        "prefill {} in {:.1}ms",
        prompt,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let seq: Vec<u32> = tokens.iter().copied().take(8).collect();
    for rep in 0..8 {
        let mark = model.snapshot_recurrent()?;
        let snap_t = model.snapshot_timing().unwrap_or_default();
        let t1 = Instant::now();
        let (rows, rt) = model.forward_verify_tokens_taps(&seq)?;
        let wall = t1.elapsed().as_secs_f64() * 1e3;
        let vt = model.last_timing().unwrap_or_default();
        // commit full or prefix 3
        let t2 = Instant::now();
        let kept = seq[..=if rep % 2 == 0 { 7 } else { 3 }].to_vec();
        model.commit_kept(mark, &kept)?;
        let cwall = t2.elapsed().as_secs_f64() * 1e3;
        let ct = model.last_timing().unwrap_or_default();
        if rep >= 2 {
            println!(
                "rep {rep}: verify wall {wall:.2} gpu {:.2} enc {:.2} wait {:.2}; taps {} rows {}; snap wall {:.2} gpu {:.2}; commit wall {cwall:.2} gpu {:.2} wait {:.2}",
                vt.device_s * 1e3,
                vt.encode_s * 1e3,
                vt.wait_s * 1e3,
                rt.len(),
                rows.len(),
                snap_t.wall_s * 1e3,
                snap_t.device_s * 1e3,
                ct.device_s * 1e3,
                ct.wait_s * 1e3
            );
        }
        model.restore_recurrent(mark)?;
    }
    Ok(())
}
