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

struct Cycle {
    pos: usize,
    tokens: Vec<u32>,
    ancestors: Vec<u32>,
    depths: Vec<u16>,
    path: Vec<u32>,
}

fn parse_cycles(path: &str) -> Result<Vec<Cycle>, Box<dyn std::error::Error>> {
    let log = std::fs::read_to_string(path)?;
    let start = log.rfind("CYCLE outlen=1 pos=502 ").unwrap_or(0);
    let mut out = Vec::new();
    for line in log[start..].lines() {
        if !line.starts_with("CYCLE ") {
            continue;
        }
        let rest = &line["CYCLE ".len()..];
        let find = |key: &str| -> usize {
            let pat = format!("{key}=");
            rest.find(&pat).unwrap() + pat.len()
        };
        let val = |key: &str| -> String {
            let s = find(key);
            let end = rest[s..].find(' ').map(|x| s + x).unwrap_or(rest.len());
            rest[s..end].to_string()
        };
        let arr = |key: &str| -> Vec<u32> {
            let s = find(key);
            let mut depth = 0i32;
            let mut end = s;
            for (j, ch) in rest[s..].char_indices() {
                if ch == '[' {
                    depth += 1;
                }
                if ch == ']' {
                    depth -= 1;
                    if depth == 0 {
                        end = s + j + 1;
                        break;
                    }
                }
            }
            parse_array(&rest[s..end])
        };
        let tokens = arr("tokens");
        let parents = arr("parents");
        let depths: Vec<u16> = arr("depths").into_iter().map(|d| d as u16).collect();
        let path = arr("path");
        let mut ancestors = vec![0u32; tokens.len()];
        for r in 0..tokens.len() {
            if r == 0 {
                ancestors[r] = 1;
                continue;
            }
            let p = parents[r] as usize;
            ancestors[r] = ancestors[p] | (1u32 << r);
        }
        out.push(Cycle {
            pos: val("pos").parse()?,
            tokens,
            ancestors,
            depths,
            path,
        });
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let limit_pos: usize = std::env::args()
        .nth(2)
        .map_or(Ok(790), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let cycles = parse_cycles("/tmp/cycles.txt")?;
    let taps = [2usize, 3, 7, 19, 23, 27, 31, 35];
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut tree = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps);
    let mut seq = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps);
    let _ = tree.prefill(&ids)?;
    let _ = seq.prefill(&ids)?;
    println!(
        "loaded both, pos tree={} seq={}",
        tree.position(),
        seq.position()
    );
    let mut worst = 0.0f32;
    for (ci, c) in cycles.iter().enumerate() {
        if c.pos >= limit_pos {
            break;
        }
        // Probe both states with the cycle's tree (tree verify is read-only).
        let (rows_t, taps_t) =
            tree.forward_verify_tree_tokens_taps(&c.tokens, &c.ancestors, &c.depths)?;
        let (rows_s, taps_s) =
            seq.forward_verify_tree_tokens_taps(&c.tokens, &c.ancestors, &c.depths)?;
        let mut md = 0.0f32;
        let mut md_at = (0usize, 0usize);
        for r in 0..c.tokens.len() {
            for s in 0..taps.len() {
                for (a, b) in taps_t[r][s].iter().zip(&taps_s[r][s]) {
                    let d = (a - b).abs();
                    if d > md {
                        md = d;
                        md_at = (r, s);
                    }
                }
            }
        }
        if md > 1e-4 || rows_t != rows_s || md > worst {
            if md > 1e-4 || rows_t != rows_s {
                let mut per = vec![0.0f32; taps.len()];
                for r in 0..c.tokens.len() {
                    for s in 0..taps.len() {
                        for (a, b) in taps_t[r][s].iter().zip(&taps_s[r][s]) {
                            per[s] = per[s].max((a - b).abs());
                        }
                    }
                }
                println!(
                    "cycle {ci} pos={} md={md:.4e} at row{} tap{} per={:?}",
                    c.pos,
                    md_at.0,
                    taps[md_at.1],
                    per.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>()
                );
            }
            worst = worst.max(md);
        }
        // Advance tree by commit and seq by sequential forwards of kept tokens.
        let mark = tree.tree_mark()?;
        let kept: Vec<u32> = c.path.iter().map(|&r| c.tokens[r as usize]).collect();
        tree.commit_tree(mark, &c.path, &kept)?;
        for &t in &kept {
            let _ = seq.forward(t)?;
        }
    }
    println!("done worst probe tap diff {worst:.4e}");
    Ok(())
}

fn val_out(_c: Option<&Cycle>) -> usize {
    0
}
