use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;
fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}
fn maxdiff(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut md = 0.0f32;
    let mut at = 0;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        if d > md {
            md = d;
            at = i;
        }
    }
    (md, at)
}
fn make_tree(root: u32, chain: &[u32], mode: usize) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<usize>) {
    let mut tokens = vec![root];
    let mut depths: Vec<u16> = vec![0];
    let mut ancestors: Vec<u32> = vec![1];
    let mut path: Vec<usize> = vec![0];
    let mut cur = 0usize;
    let mut fake = 100u32;
    let mut push_side = |tokens: &mut Vec<u32>,
                         depths: &mut Vec<u16>,
                         ancestors: &mut Vec<u32>,
                         parent: usize,
                         fake: &mut u32|
     -> bool {
        if tokens.len() >= 16 {
            return false;
        }
        let row = tokens.len();
        while tokens.iter().any(|&t| t == *fake) {
            *fake += 1;
        }
        tokens.push(*fake);
        *fake += 1;
        depths.push(depths[parent] + 1);
        ancestors.push(ancestors[parent] | (1u32 << row));
        true
    };
    for (i, &tok) in chain.iter().enumerate() {
        if tokens.len() >= 16 {
            break;
        }
        let sides = match mode {
            0 => 0,
            1 => {
                if i % 2 == 0 {
                    2
                } else {
                    1
                }
            }
            2 => {
                if i == 0 {
                    1
                } else {
                    0
                }
            }
            _ => 0,
        };
        for _ in 0..sides {
            if !push_side(&mut tokens, &mut depths, &mut ancestors, cur, &mut fake) {
                break;
            }
        }
        if tokens.len() >= 16 {
            break;
        }
        let row = tokens.len();
        tokens.push(tok);
        depths.push(depths[cur] + 1);
        ancestors.push(ancestors[cur] | (1u32 << row));
        path.push(row);
        cur = row;
    }
    let mut idx = 0usize;
    while tokens.len() < 16 {
        let parent = (idx * 5 + 1) % tokens.len();
        let _ = push_side(&mut tokens, &mut depths, &mut ancestors, parent, &mut fake);
        idx += 1;
    }
    (tokens, depths, ancestors, path)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = 1900;
    let context = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut tokens = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        tokens.push(1000 + ((s >> 33) as u32) % 20000);
    }
    let logits0 = model.prefill(&tokens)?;
    let base_snap = model.snapshot_state()?;
    let steps = 24usize;
    let mut plain = Vec::new();
    let mut seq = Vec::new();
    seq.push(logits0.clone());
    let mut lg = logits0.clone();
    for _ in 0..steps + 1 {
        let t = argmax(&lg);
        plain.push(t);
        lg = model.forward(t)?;
        seq.push(lg.clone());
    }
    // Plain state after 9 tokens for reference.
    model.restore_state(&base_snap)?;
    for k in 0..9 {
        let _ = model.forward(plain[k])?;
    }
    std::fs::write(
        "/private/var/folders/_g/3f9f5b4d6r32q86ccnf0lk3r0000gn/T/opencode/snap_plain.bin",
        model.snapshot_state()?,
    )?;
    if std::env::var("SNAP_ONLY").is_ok() {
        return Ok(());
    }
    for mode in [3usize, 0, 2, 0, 0, 2] {
        model.restore_state(&base_snap)?;
        if mode == 3 {
            for k in 0..9 {
                let _ = model.forward(plain[k])?;
            }
            println!("mode 3 plain9");
            for k in 9..steps.min(20) {
                let lg = model.forward(plain[k])?;
                let (md, at) = maxdiff(&lg, &seq[k + 1]);
                println!(
                    "  seq after token{} pos{} md {:.6} at {} arg {} vs {}",
                    k,
                    len + k,
                    md,
                    at,
                    argmax(&lg),
                    argmax(&seq[k + 1])
                );
            }
            continue;
        }
        let root = plain[0];
        let chain = &plain[1..9];
        let (tt, depths, anc, path) = make_tree(root, chain, mode);
        let rows = tt.len();
        let mark = model.tree_mark()?;
        let (rt, _) = model.forward_verify_tree_tokens_taps(&tt, &anc, &depths)?;
        let parent_of: Vec<usize> = {
            let mut p = vec![0usize; rows];
            for r in 1..rows {
                p[r] = (31 - (anc[r] & !(1u32 << r)).leading_zeros()) as usize;
            }
            p
        };
        let mut path_rows = vec![0u32];
        let mut kept = vec![tt[0]];
        let mut cur = 0usize;
        loop {
            let child = (1..rows).find(|&r| parent_of[r] == cur && tt[r] == rt[cur]);
            if let Some(c) = child {
                if path_rows.len() < path.len() && path[path_rows.len()] == c {
                    path_rows.push(c as u32);
                    kept.push(tt[c]);
                    cur = c;
                    continue;
                }
            }
            break;
        }
        println!(
            "mode {} path {:?} keptlen {} best {:?}",
            mode,
            path_rows,
            kept.len(),
            path
        );
        model.commit_tree(mark, &path_rows, &kept)?;
        std::fs::write(
            format!(
                "/private/var/folders/_g/3f9f5b4d6r32q86ccnf0lk3r0000gn/T/opencode/snap_m{}.bin",
                mode
            ),
            model.snapshot_state()?,
        )?;
        for k in 9..steps.min(20) {
            let lg = model.forward(plain[k])?;
            let (md, at) = maxdiff(&lg, &seq[k + 1]);
            println!(
                "  seq after token{} pos{} md {:.6} at {} arg {} vs {}",
                k,
                len + k,
                md,
                at,
                argmax(&lg),
                argmax(&seq[k + 1])
            );
        }
    }
    Ok(())
}
