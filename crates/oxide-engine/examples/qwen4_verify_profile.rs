//! Times one verify chunk whole and then once per kernel name.
//!
//! The per-name rows skip every other dispatch, so they show where a step's time
//! sits rather than a state-correct pass.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_io::Tokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_verify_profile <checkpoint> <corpus> [prompt] [rows] [top]")?;
    let corpus = args
        .next()
        .ok_or("usage: qwen4_verify_profile <checkpoint> <corpus> [prompt] [rows] [top]")?;
    let prompt: usize = args.next().map_or(Ok(4096), |v| v.parse())?;
    let rows: usize = args.next().map_or(Ok(8), |v| v.parse())?;
    let top: usize = args.next().map_or(Ok(40), |v| v.parse())?;
    let tokenizer = Tokenizer::from_dir(Path::new(&dir))?;
    let ids = tokenizer.encode(&std::fs::read_to_string(&corpus)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let chunk: Vec<u32> = tokens[..rows].to_vec();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 262_144)?;
    let started = Instant::now();
    let _ = model.prefill(&tokens)?;
    println!(
        "prefill {} rows in {:.2}s",
        prompt,
        started.elapsed().as_secs_f64()
    );
    // Warm the verify plan for this row count.
    let _ = model.forward_verify(&chunk)?;
    let time = |model: &mut Qwen4Model, reps: usize| -> Result<f64, Box<dyn std::error::Error>> {
        let started = Instant::now();
        for _ in 0..reps {
            let logits = model.forward_verify(&chunk)?;
            if !logits.iter().all(|value| value.is_finite()) {
                return Err("verify produced non-finite logits".into());
            }
        }
        Ok(started.elapsed().as_secs_f64() * 1e3 / reps as f64)
    };
    let full = time(&mut model, 5)?;
    println!("profile all {full:.2}ms per {rows}-row verify");
    let mut names = model.verify_names();
    if names.is_empty() {
        names = model.batch_names();
    }
    names.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for (name, count) in names.iter().take(top) {
        model.set_filter(Some(name));
        let seconds = time(&mut model, 3);
        model.set_filter(None);
        match seconds {
            Ok(ms) => println!("profile {name} {ms:.2}ms count={count}"),
            Err(error) => println!("profile {name} error={error}"),
        }
    }
    Ok(())
}
