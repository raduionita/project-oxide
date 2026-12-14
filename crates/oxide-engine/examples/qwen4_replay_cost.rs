//! Times a small kept-prefix prefill warm and cold, to price a plan rebuild.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_replay_cost <ckpt> <corpus> [prompt]")?;
    let corpus = std::env::args()
        .nth(2)
        .ok_or("usage: qwen4_replay_cost <ckpt> <corpus> [prompt]")?;
    let prompt: usize = std::env::args()
        .nth(3)
        .map_or(Ok(4096usize), |v| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?
        .encode(&std::fs::read_to_string(&corpus)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 262_144)?;
    let started = Instant::now();
    let _ = model.prefill(&tokens)?;
    println!(
        "prefill {prompt} rows in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    for k in [4usize, 4, 3, 3, 1, 1, 7, 7] {
        let at = Instant::now();
        let _ = model.prefill(&tokens[..k])?;
        println!("kept {k} rows {:.1}ms", at.elapsed().as_secs_f64() * 1e3);
    }
    // Where a one-row batch pass spends its time.
    let mut names = model.batch_names();
    names.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for (name, count) in names.iter().take(14) {
        model.set_filter(Some(name));
        let at = Instant::now();
        let _ = model.prefill(&tokens[..1])?;
        let ms = at.elapsed().as_secs_f64() * 1e3;
        model.set_filter(None);
        println!("profile {name} {ms:.1}ms count={count}");
    }
    Ok(())
}
