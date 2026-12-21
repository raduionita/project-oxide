//! Measures verify wall time with each pipeline name skipped in turn.
use oxide_engine::qwen4::Qwen4Model;
use oxide_io::Tokenizer;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let prompt: usize = args.next().map_or(Ok(758), |v| v.parse())?;
    let rows: usize = args.next().map_or(Ok(8), |v| v.parse())?;
    let tokenizer = Tokenizer::from_dir(Path::new(&dir))?;
    let ids = tokenizer.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let chunk: Vec<u32> = tokens[prompt - rows..].to_vec();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 16_384)?;
    let _ = model.prefill(&tokens)?;
    let _ = model.forward_verify(&chunk)?;
    let mut time =
        |model: &mut Qwen4Model, reps: usize| -> Result<f64, Box<dyn std::error::Error>> {
            let t0 = Instant::now();
            for _ in 0..reps {
                let logits = model.forward_verify(&chunk)?;
                if !logits.iter().all(|v| v.is_finite()) {
                    return Err("non-finite".into());
                }
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
        };
    let full = time(&mut model, 8)?;
    println!("full {full:.2}ms");
    let mut names = model.verify_names();
    names.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
    for (name, count) in names {
        if std::env::args().nth(4).is_some()
            && !std::env::args()
                .nth(4)
                .unwrap()
                .split(',')
                .any(|p| name.contains(p))
        {
            continue;
        }
        model.set_skip(Some(name));
        let ms = time(&mut model, 5);
        model.set_skip(None);
        match ms {
            Ok(ms) => println!(
                "skip {name:34} {:6.2}ms delta {:6.2}ms count={count}",
                ms,
                full - ms
            ),
            Err(e) => println!("skip {name:34} error={e}"),
        }
    }
    Ok(())
}
