use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::argmax;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base_len: usize = std::env::args()
        .nth(2)
        .map_or(Ok(64), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(base_len).collect();
    let seq: Vec<u32> = ids
        .iter()
        .copied()
        .cycle()
        .skip(base_len)
        .take(32)
        .collect();
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 8192)?;
    let _ = model.prefill(&prompt)?;
    let mut expect = Vec::new();
    for &t in &seq {
        let logits = model.forward(t)?;
        expect.push(argmax(&logits));
    }
    model.reset();
    let _ = model.prefill(&prompt)?;
    let mut ok = true;
    for cycle in 0..6 {
        let pos = cycle * 4;
        let tokens: Vec<u32> = seq[pos..pos + 8].to_vec();
        let ancestors: Vec<u32> = (0..8).map(|r| (1u32 << (r + 1)) - 1).collect();
        let depths: Vec<u16> = (0..8).map(|r| r as u16).collect();
        let (rows, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
        for r in 0..8 {
            if rows[r] != expect[pos + r] {
                println!(
                    "cycle {cycle} row {r} pos {} tree={} expect={}",
                    pos + r,
                    rows[r],
                    expect[pos + r]
                );
                ok = false;
            }
        }
        let mark = model.tree_mark()?;
        let path = [0u32, 1, 2, 3];
        let kept = tokens[..4].to_vec();
        model.commit_tree(mark, &path, &kept)?;
    }
    println!(
        "ok={ok} position={} expected={}",
        model.position(),
        base_len + 24
    );
    if !ok || model.position() != base_len + 24 {
        std::process::exit(1);
    }
    Ok(())
}
