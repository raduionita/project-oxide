use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string("prompts/review-find-issues-go.md")?;
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids: Vec<u32> = tokenizer.encode(&text)?;
    let tokens = ids.iter().copied().cycle().take(525).collect::<Vec<_>>();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 32768)?;
    for _ in 0..3 {
        model.reset();
        let _ = model.prefill(&tokens)?;
    }
    for limit in [10usize, 40, 100, 200, 400, 800, 1200, 1593] {
        model.set_debug_step_limit(Some(limit));
        model.reset();
        let t = std::time::Instant::now();
        let _ = model.prefill(&tokens);
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let tim = model.last_timing().map(|t| t.device_s * 1e3).unwrap_or(0.0);
        println!("limit {limit:4} wall={wall:7.2} gpu={tim:7.2}");
    }
    model.set_debug_step_limit(None);
    model.reset();
    let t0 = std::time::Instant::now();
    let _ = model.prefill(&tokens)?;
    println!("prefill wall={:.2}ms timing={:?}", t0.elapsed().as_secs_f64()*1e3, model.last_timing().map(|t| (t.encode_s*1e3, t.wait_s*1e3, t.device_s*1e3)));
    model.reset();
    let t1 = std::time::Instant::now();
    let profile = model.profile_batch_steps(&tokens)?;
    println!("profile wall={:.2}ms", t1.elapsed().as_secs_f64()*1e3);
    let mut total = 0.0;
    for (name, seconds, count) in profile {
        total += seconds;
        println!("step {name:28} count={count:4} ms={:.2}", seconds * 1e3);
    }
    println!("total {:.2}ms", total * 1e3);
    Ok(())
}
