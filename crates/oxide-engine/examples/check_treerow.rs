use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base: usize = match std::env::args().nth(2) {
        Some(v) => v.parse()?,
        None => 502,
    };
    let rows_req: usize = match std::env::args().nth(3) {
        Some(v) => v.parse()?,
        None => 1,
    };
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(base).collect();
    let seq_skip: usize = match std::env::args().nth(4) {
        Some(v) => v.parse()?,
        None => base,
    };
    let seq: Vec<u32> = ids
        .iter()
        .copied()
        .cycle()
        .skip(seq_skip)
        .take(16)
        .collect();
    eprintln!(
        "ids0={} ids501={} seq0={}",
        ids[0],
        ids[ids.len() - 1],
        seq[0]
    );
    let weights = std::sync::Arc::new(oxide_engine::qwen4::Qwen4Weights::load(Path::new(&dir))?);
    let mut model =
        Qwen4Model::from_weights_with_context_taps(weights, 8192, &[19, 23, 27, 31, 35]);
    let _ = model.prefill(&prompt)?;
    let mut expect = Vec::new();
    let mut staps = Vec::new();
    for &t in &seq[..rows_req] {
        let (l, tp) = model.forward_attn_taps(t)?;
        expect.push((oxide_engine::spec::argmax(&l), l));
        staps.push(tp);
    }
    model.reset();
    let _ = model.prefill(&prompt)?;
    let tokens: Vec<u32> = seq[..rows_req].to_vec();
    let ancestors: Vec<u32> = (0..rows_req).map(|r| (1u32 << (r + 1)) - 1).collect();
    let depths: Vec<u16> = (0..rows_req).map(|r| r as u16).collect();
    let (rows, tapt) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
    let vt = model.last_timing();
    for r in 0..rows_req {
        let mut md = 0.0f32;
        for (a, b) in tapt[r].iter().zip(&staps[r]) {
            for (x, y) in a.iter().zip(b) {
                md = md.max((x - y).abs());
            }
        }
        println!(
            "row {r} tree={} expect={} tapdiff={md:.4e}",
            rows[r], expect[r].0
        );
    }
    println!(
        "tree ms wall {:.2} gpu {:.2}",
        vt.map(|t| t.wall_s * 1e3).unwrap_or(0.0),
        vt.map(|t| t.device_s * 1e3).unwrap_or(0.0)
    );
    model.reset();
    let _ = model.prefill(&prompt)?;
    let (vrows, vtaps) = model.forward_verify_tokens_taps(&seq[..rows_req])?;
    let vlog = model.forward_verify(&seq[..rows_req])?;
    let vocab = vlog.len() / rows_req;
    for r in 0..rows_req {
        let md = vlog[r * vocab..(r + 1) * vocab]
            .iter()
            .zip(&expect[r].1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("logits row {r} diff={md:.4e}");
    }
    for r in 0..rows_req {
        let mut md = 0.0f32;
        for (a, b) in vtaps[r].iter().zip(&staps[r]) {
            for (x, y) in a.iter().zip(b) {
                md = md.max((x - y).abs());
            }
        }
        println!(
            "oldverify row {r} top={} expect={} vs_seq={md:.4e}",
            vrows[r], expect[r].0
        );
    }
    model.reset();
    let mut full = prompt.clone();
    full.extend_from_slice(&seq[..rows_req]);
    let (_l, ptaps) =
        <Qwen4Model as oxide_engine::spec::LanguageModel>::prefill_taps(&mut model, &full)?;
    let last = &ptaps[ptaps.len() - 1];
    for r in 0..rows_req {
        let mut mt = 0.0f32;
        for (a, b) in tapt[r].iter().zip(last) {
            for (x, y) in a.iter().zip(b) {
                mt = mt.max((x - y).abs());
            }
        }
        let mut ms = 0.0f32;
        for (a, b) in staps[r].iter().zip(last) {
            for (x, y) in a.iter().zip(b) {
                ms = ms.max((x - y).abs());
            }
        }
        let mut mv = 0.0f32;
        for (a, b) in vtaps[r].iter().zip(last) {
            for (x, y) in a.iter().zip(b) {
                mv = mv.max((x - y).abs());
            }
        }
        println!(
            "row {r} tree_vs_prefill={mt:.4e} seq_vs_prefill={ms:.4e} oldverify_vs_prefill={mv:.4e} oldverify_vs_seq={:.4e}",
            {
                let mut md = 0.0f32;
                for (a, b) in vtaps[r].iter().zip(&staps[r]) {
                    for (x, y) in a.iter().zip(b) {
                        md = md.max((x - y).abs());
                    }
                }
                md
            }
        );
    }
    Ok(())
}
