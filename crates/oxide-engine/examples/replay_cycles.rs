use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;

fn parse_array(s: &str) -> Vec<u32> {
    let t = s.trim().trim_start_matches('[').trim_end_matches(']');
    if t.is_empty() {
        Vec::new()
    } else {
        t.split(',')
            .map(|x| x.trim().parse::<u32>().unwrap())
            .collect()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let limit_pos: usize = std::env::args()
        .nth(2)
        .map_or(Ok(784), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let log = std::fs::read_to_string("/tmp/cycles.txt")?;
    // Use only the timed run: skip the warm-up cycles before the last fresh start.
    let timed_start = log.rfind("CYCLE outlen=1 pos=502 ").unwrap_or(0);
    let log = &log[timed_start..];
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(
        Arc::clone(&weights),
        16384,
        &[19, 23, 27, 31, 35],
    );
    let _ = model.prefill(&ids)?;
    let mut count = 0usize;
    let mut total_wall = 0.0f64;
    let mut total_cmd = 0.0f64;
    let mut total_enc = 0.0f64;
    let mut total_wait = 0.0f64;
    let mut total_gpu = 0.0f64;
    for line in log.lines() {
        if !line.starts_with("CYCLE ") {
            continue;
        }
        let mut fields = std::collections::HashMap::new();
        // Parse key=value with arrays containing spaces: split at "} " or key boundaries manually.
        let rest = &line["CYCLE ".len()..];
        for key in [
            "outlen", "pos", "pending", "tokens", "parents", "depths", "rows", "path", "bonus",
        ] {
            let pat = format!("{key}=");
            if let Some(i) = rest.find(&pat) {
                let start = i + pat.len();
                fields.insert(key, start);
            }
        }
        let val = |key: &str| -> String {
            let start = fields[key];
            let end = rest[start..]
                .find(" ")
                .map(|x| start + x)
                .unwrap_or(rest.len());
            rest[start..end].to_string()
        };
        // arrays contain spaces after commas; parse using bracket matching
        let arr = |key: &str| -> Vec<u32> {
            let start = fields[key];
            if rest[start..].starts_with('[') {
                let mut depth = 0i32;
                let mut end = start;
                for (j, ch) in rest[start..].char_indices() {
                    if ch == '[' {
                        depth += 1;
                    }
                    if ch == ']' {
                        depth -= 1;
                        if depth == 0 {
                            end = start + j + 1;
                            break;
                        }
                    }
                }
                parse_array(&rest[start..end])
            } else {
                vec![val(key).parse().unwrap()]
            }
        };
        let pos: usize = val("pos").parse()?;
        if pos >= limit_pos {
            break;
        }
        let tokens = arr("tokens");
        let parents = arr("parents");
        let depths_u32 = arr("depths");
        let path_u32 = arr("path");
        let depths: Vec<u16> = depths_u32.iter().map(|&d| d as u16).collect();
        let mut ancestors = vec![0u32; tokens.len()];
        for r in 0..tokens.len() {
            if r == 0 {
                ancestors[r] = 1;
                continue;
            }
            let p = parents[r] as usize;
            ancestors[r] = ancestors[p] | (1u32 << r);
        }
        let tw = std::time::Instant::now();
        let (rows, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
        total_wall += tw.elapsed().as_secs_f64();
        if let Some(t) = model.last_timing() {
            total_cmd += t.wall_s;
            total_enc += t.encode_s;
            total_wait += t.wait_s;
            total_gpu += t.device_s;
        }
        let _ = rows;
        let mark = model.tree_mark()?;
        let kept: Vec<u32> = path_u32.iter().map(|&r| tokens[r as usize]).collect();
        model.commit_tree(mark, &path_u32, &kept)?;
        count += 1;
    }
    println!(
        "replayed {count} cycles pos={} verify avg wall={:.2}ms cmd={:.2} enc={:.2} wait={:.2} gpu={:.2} host={:.2}",
        model.position(),
        total_wall * 1e3 / count as f64,
        total_cmd * 1e3 / count as f64,
        total_enc * 1e3 / count as f64,
        total_wait * 1e3 / count as f64,
        total_gpu * 1e3 / count as f64,
        (total_wall - total_cmd) * 1e3 / count as f64
    );
    // Test linear tree at base 282 (seq[282..290] from file).
    let seq: Vec<u32> = std::fs::read_to_string("/tmp/seq_tokens.txt")?
        .lines()
        .map(|l| l.parse::<u32>().unwrap())
        .collect();
    let tokens: Vec<u32> = seq[282..290].to_vec();
    let ancestors: Vec<u32> = (0..8).map(|r| (1u32 << (r + 1)) - 1).collect();
    let depths: Vec<u16> = (0..8).map(|r| r as u16).collect();
    let (rows, _) = model.forward_verify_tree_tokens_taps(&tokens, &ancestors, &depths)?;
    println!("replay rows at 784: {rows:?}");
    Ok(())
}
