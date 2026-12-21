use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let mut token = 220u32;
    for _ in 0..8 {
        let l = model.forward(token)?;
        token = oxide_engine::spec::argmax(&l);
    }
    let time = |model: &mut Qwen4Model,
                token: u32,
                reps: usize|
     -> Result<(f64, f64, f64), Box<dyn std::error::Error>> {
        let mut sum_wall = 0.0;
        let mut sum_gpu = 0.0;
        let mut sum_wait = 0.0;
        let mut tok = token;
        for _ in 0..reps {
            let t0 = Instant::now();
            let l = model.forward(tok)?;
            tok = oxide_engine::spec::argmax(&l);
            sum_wall += t0.elapsed().as_secs_f64();
            if let Some((e, w, g)) = model.timing() {
                let _ = e;
                sum_wait += w;
                sum_gpu += g;
            }
        }
        Ok((
            sum_wall / reps as f64 * 1e3,
            sum_wait / reps as f64 * 1e3,
            sum_gpu / reps as f64 * 1e3,
        ))
    };
    let (w, wa, g) = time(&mut model, token, 16)?;
    println!("all wall={w:.3} wait={wa:.3} gpu={g:.3}");
    let mut names = model.gpu_names();
    names.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
    for (name, count) in names {
        model.set_filter(Some(name));
        let t = time(&mut model, token, 3);
        model.set_filter(None);
        if let Ok((w, _, g)) = t {
            println!("filter {name:32} wall={w:7.3} gpu={g:7.3} count={count}");
        }
    }
    Ok(())
}
