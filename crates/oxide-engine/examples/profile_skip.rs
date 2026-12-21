use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string("prompts/review-find-issues-go.md")?;
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids: Vec<u32> = tokenizer.encode(&text)?;
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    for name in [
        "",
        "moe_q4_gate_up",
        "moe_q4_down",
        "gemm_q4_splash_m64n64_k64",
        "q4_gdn_scan_chunk",
        "qsa_attn_sparse_rows",
        "rmsnorm_rows",
        "moe_reduce",
        "gemm_q4_hyper_up_mix",
        "router_mpp_rows",
        "moe_gather_half",
    ] {
        model.reset();
        model.set_skip(if name.is_empty() { None } else { Some(name) });
        let _ = model.prefill(&ids)?;
        model.reset();
        let t0 = std::time::Instant::now();
        let out = model.prefill(&ids)?;
        let wall = t0.elapsed().as_secs_f64();
        let gpu = model.last_timing().map_or(0.0, |t| t.device_s);
        println!(
            "skip {:32} wall {:7.2}ms gpu {:7.2}ms finite {}",
            if name.is_empty() { "<none>" } else { name },
            wall * 1e3,
            gpu * 1e3,
            out.iter().all(|v| v.is_finite())
        );
    }
    model.set_skip(None);
    Ok(())
}
