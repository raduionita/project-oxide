use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn make_tree(root: u32, chain: &[u32]) -> (Vec<u32>, Vec<u16>, Vec<u32>) {
    let mut tokens = vec![root];
    let mut depths: Vec<u16> = vec![0];
    let mut ancestors: Vec<u32> = vec![1];
    let mut cur = 0usize;
    let mut fake = 100u32;
    for i in 0..chain.len().min(7) {
        // Put one or two fake side children under the current chain node before the chain step.
        let sides = if i % 2 == 0 { 2 } else { 1 };
        for _ in 0..sides {
            if tokens.len() >= 16 {
                break;
            }
            let row = tokens.len();
            while tokens.iter().any(|&t| t == fake) {
                fake += 1;
            }
            tokens.push(fake);
            fake += 1;
            depths.push(depths[cur] + 1);
            ancestors.push(ancestors[cur] | (1u32 << row));
        }
        if tokens.len() >= 16 {
            break;
        }
        let row = tokens.len();
        tokens.push(chain[i]);
        depths.push(depths[cur] + 1);
        ancestors.push(ancestors[cur] | (1u32 << row));
        cur = row;
    }
    while tokens.len() < 16 {
        let mut p = (tokens.len() * 5) % tokens.len();
        while depths[p] >= 7 {
            p = (p + 1) % tokens.len();
        }
        let row = tokens.len();
        while tokens.iter().any(|&t| t == fake) {
            fake += 1;
        }
        tokens.push(fake);
        fake += 1;
        depths.push(depths[p] + 1);
        ancestors.push(ancestors[p] | (1u32 << row));
    }
    (tokens, depths, ancestors)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(5792);
    let steps: usize = std::env::args()
        .nth(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or(40);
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
    let t0 = std::time::Instant::now();
    let logits = model.prefill(&tokens)?;
    println!(
        "prefill {} took {:?} argmax {}",
        len,
        t0.elapsed(),
        argmax(&logits)
    );
    let base_snap = model.snapshot_state()?;
    // Plain greedy reference.
    let mut plain = Vec::with_capacity(steps);
    let mut lg = logits.clone();
    for i in 0..steps {
        let tok = argmax(&lg);
        plain.push(tok);
        lg = model.forward(tok)?;
        if i + 1 == steps {
            break;
        }
    }
    println!("plain: {:?}", &plain[..steps.min(30)]);
    // Tree loop from snapshot: first token is plain[0] sampled from prefill logits, unprocessed.
    model.restore_state(&base_snap)?;
    let mut emitted = Vec::with_capacity(steps);
    emitted.push(plain[0]);
    let mut base_pos = len;
    let mut step = 1usize;
    let mut cycle = 0usize;
    while emitted.len() < steps {
        let root = *emitted.last().unwrap();
        let chain = &plain[step..plain.len().min(step + 7)];
        let (tree_tokens, depths, ancestors) = make_tree(root, chain);
        let rows = tree_tokens.len();
        let mark = model.tree_mark()?;
        let (row_tokens, taps) =
            model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
        let _ = taps;
        // Server acceptance.
        let mut path_rows: Vec<u32> = vec![0];
        let mut kept: Vec<u32> = vec![tree_tokens[0]];
        let mut current = 0usize;
        let mut parents = vec![0u16; rows];
        for r in 1..rows {
            let anc = ancestors[r] & !(1u32 << r);
            let best = if anc == 0 {
                0
            } else {
                (31 - anc.leading_zeros()) as usize
            };
            parents[r] = best as u16;
        }
        loop {
            let next = (1..rows).find(|&r| {
                usize::from(parents[r]) == current && tree_tokens[r] == row_tokens[current]
            });
            if let Some(child) = next {
                path_rows.push(child as u32);
                kept.push(tree_tokens[child]);
                current = child;
            } else {
                break;
            }
        }
        let tail = row_tokens[current];
        // Report first mismatch vs plain at this step.
        if kept.len() > 1 || tail != plain[step] {
            // verify each kept prefix token equals plain
            for (k, &t) in kept.iter().enumerate().skip(1) {
                if step + k - 1 < plain.len() && t != plain[step + k - 1] {
                    println!(
                        "MISMATCH cycle {} base {} step {} kept[{}]={} plain={} row={} current {}",
                        cycle,
                        base_pos,
                        step,
                        k,
                        t,
                        plain[step + k - 1],
                        path_rows[k],
                        current
                    );
                    break;
                }
            }
            if tail
                != plain[step..]
                    .get(kept.len() - 1)
                    .copied()
                    .unwrap_or(u32::MAX)
            {
                println!(
                    "TAIL MISMATCH cycle {} base {} step {} tail={} expected={}",
                    cycle,
                    base_pos,
                    step,
                    tail,
                    plain[step..]
                        .get(kept.len() - 1)
                        .copied()
                        .unwrap_or(u32::MAX)
                );
            }
        }
        println!(
            "cycle {} base {} rows {} path {:?} keptlen {} tail {} expected {} row0 {} rowexp {}",
            cycle,
            base_pos,
            rows,
            &path_rows,
            kept.len(),
            tail,
            plain.get(step).copied().unwrap_or(0),
            row_tokens[0],
            plain.get(step).copied().unwrap_or(0)
        );
        model.commit_tree(mark, &path_rows, &kept)?;
        base_pos += kept.len();
        for &t in &kept[1..] {
            emitted.push(t);
            step += 1;
        }
        emitted.push(tail);
        step += 1;
        cycle += 1;
        if emitted.len() >= steps {
            break;
        }
        if emitted.last() != Some(&tail) {
            break;
        }
    }
    let n = emitted.len().min(steps);
    let ok = emitted[..n] == plain[..n];
    println!("cycles {} emitted {} ok {}", cycle, emitted.len(), ok);
    if !ok {
        let mut at = 0;
        while at < n && emitted[at] == plain[at] {
            at += 1;
        }
        println!(
            "first mismatch at {}: tree {} plain {}",
            at, emitted[at], plain[at]
        );
        println!("tree: {:?}", &emitted[..n.min(40)]);
        println!("plain: {:?}", &plain[..n.min(40)]);
    }
    Ok(())
}
