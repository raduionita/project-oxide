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
    let mut at = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > md {
            md = d;
            at = i;
        }
    }
    (md, at)
}

// mode: 0 = contiguous chain, 1 = side branches before chain (current branched), 2 = one side at depth 0 then chain
fn make_tree(root: u32, chain: &[u32], mode: usize) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<usize>) {
    let mut tokens = vec![root];
    let mut depths: Vec<u16> = vec![0];
    let mut ancestors: Vec<u32> = vec![1];
    let mut parents: Vec<usize> = vec![0];
    let mut path: Vec<usize> = vec![0];
    let mut cur = 0usize;
    let mut fake = 100u32;
    let mut push_side = |tokens: &mut Vec<u32>,
                         depths: &mut Vec<u16>,
                         ancestors: &mut Vec<u32>,
                         parents: &mut Vec<usize>,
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
        parents.push(parent);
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
            if !push_side(
                &mut tokens,
                &mut depths,
                &mut ancestors,
                &mut parents,
                cur,
                &mut fake,
            ) {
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
        parents.push(cur);
        path.push(row);
        cur = row;
    }
    // Fill remaining rows with side branches under existing nodes.
    let mut idx = 0usize;
    while tokens.len() < 16 {
        let parent = (idx * 5 + 1) % tokens.len();
        let _ = push_side(
            &mut tokens,
            &mut depths,
            &mut ancestors,
            &mut parents,
            parent,
            &mut fake,
        );
        idx += 1;
    }
    (tokens, depths, ancestors, path)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(2100);
    let steps: usize = std::env::args()
        .nth(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or(32);
    let mode: usize = std::env::args()
        .nth(4)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1);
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
    // Sequential greedy tokens and logits for each processed prefix.
    let mut plain = Vec::with_capacity(steps + 2);
    let mut seq_logits = Vec::with_capacity(steps + 2);
    seq_logits.push(logits0.clone());
    let mut lg = logits0.clone();
    for _ in 0..steps + 1 {
        let tok = argmax(&lg);
        plain.push(tok);
        lg = model.forward(tok)?;
        seq_logits.push(lg.clone());
    }
    println!("plain: {:?}", &plain[..steps.min(20)]);
    model.restore_state(&base_snap)?;
    let mut emitted: Vec<u32> = Vec::new();
    emitted.push(plain[0]);
    let mut processed = 0usize; // number of completion tokens forwarded into state
    let mut root_index = 0usize; // index into plain of root token
    let mut cycle = 0usize;
    while emitted.len() < steps {
        // root is last emitted token, unprocessed
        let root = *emitted.last().unwrap();
        let chain = &plain[root_index + 1..plain.len().min(root_index + 1 + 8)];
        let (tree_tokens, depths, ancestors, path) = make_tree(root, chain, mode);
        let rows = tree_tokens.len();
        let mark = model.tree_mark()?;
        let (row_tokens, _taps) =
            model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
        let logits = model.read_tree_logits_rows(&path)?;
        // Compare every path row against sequential expected logits.
        let mut worst = 0.0f32;
        let mut detail = String::new();
        for (d, &row) in path.iter().enumerate() {
            let want_idx = root_index + d + 1;
            if want_idx >= seq_logits.len() {
                break;
            }
            let (md, at) = maxdiff(&logits[d], &seq_logits[want_idx]);
            let a = argmax(&logits[d]);
            let b = argmax(&seq_logits[want_idx]);
            if md > worst {
                worst = md;
            }
            if a != b || md > 1e-3 {
                detail.push_str(&format!(
                    " [d{} row{} pos{} arg {} vs {} md {:.5} at {}]",
                    d,
                    row,
                    len + processed + d,
                    a,
                    b,
                    md,
                    at
                ));
            }
        }
        if !detail.is_empty() || cycle < 2 {
            println!(
                "cycle {} base {} root_idx {} mode {} worst {:.6}{}",
                cycle,
                len + processed,
                root_index,
                mode,
                worst,
                detail
            );
        }
        // Accept along chain while row_tokens of current matches next chain token.
        let mut path_rows = vec![0u32];
        let mut kept = vec![tree_tokens[0]];
        let mut current = 0usize;
        let parent_of: Vec<usize> = {
            let mut p = vec![0usize; rows];
            for r in 1..rows {
                p[r] = (31 - (ancestors[r] & !(1u32 << r)).leading_zeros()) as usize;
            }
            p
        };
        let mut d = 0usize;
        loop {
            let child = (1..rows)
                .find(|&r| parent_of[r] == current && tree_tokens[r] == row_tokens[current]);
            if let Some(c) = child {
                // Only accept if it is the chain row for the next depth.
                if d + 1 < path.len() && path[d + 1] == c {
                    path_rows.push(c as u32);
                    kept.push(tree_tokens[c]);
                    current = c;
                    d += 1;
                    continue;
                }
                // off-chain acceptance would diverge; ignore for diagnostic
                break;
            } else {
                break;
            }
        }
        let tail = row_tokens[current];
        let consumed_kept = path_rows.len();
        model.commit_tree(mark, &path_rows, &kept)?;
        processed += consumed_kept;
        root_index += consumed_kept;
        for &t in &kept[1..] {
            emitted.push(t);
        }
        emitted.push(tail);
        // root_index points at tail's index? emitted count = root_index + 1 after tail.
        cycle += 1;
        if emitted.last() != Some(&plain[emitted.len() - 1]) {
            println!(
                "TOKEN MISMATCH cycle {} at {} tree {} plain {}",
                cycle,
                emitted.len() - 1,
                emitted.last().unwrap(),
                plain[emitted.len() - 1]
            );
            break;
        }
        if emitted.len() >= steps {
            break;
        }
    }
    let n = emitted.len().min(steps);
    println!(
        "mode {} emitted {} ok {}",
        mode,
        n,
        emitted[..n] == plain[..n]
    );
    Ok(())
}
