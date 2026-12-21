use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;
fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}
fn md(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut m = 0.0;
    let mut at = 0;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        if d > m {
            m = d;
            at = i;
        }
    }
    (m, at)
}
fn make(root: u32, chain: &[u32], mode: usize) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<usize>) {
    let mut tt = vec![root];
    let mut dep = vec![0u16];
    let mut anc = vec![1u32];
    let mut path = vec![0usize];
    let mut cur = 0usize;
    let mut fake = 500u32;
    let mut side = |tt: &mut Vec<u32>,
                    dep: &mut Vec<u16>,
                    anc: &mut Vec<u32>,
                    parent: usize,
                    fake: &mut u32| {
        if tt.len() >= 16 {
            return false;
        }
        let r = tt.len();
        while tt.contains(fake) {
            *fake += 1;
        }
        tt.push(*fake);
        *fake += 1;
        dep.push(dep[parent] + 1);
        anc.push(anc[parent] | (1u32 << r));
        true
    };
    for (i, &tok) in chain.iter().enumerate() {
        if tt.len() >= 16 {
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
            if !side(&mut tt, &mut dep, &mut anc, cur, &mut fake) {
                break;
            }
        }
        if tt.len() >= 16 {
            break;
        }
        let r = tt.len();
        tt.push(tok);
        dep.push(dep[cur] + 1);
        anc.push(anc[cur] | (1u32 << r));
        path.push(r);
        cur = r;
    }
    let mut idx = 0usize;
    while tt.len() < 16 {
        let p = (idx * 5 + 1) % tt.len();
        let _ = side(&mut tt, &mut dep, &mut anc, p, &mut fake);
        idx += 1;
    }
    (tt, dep, anc, path)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(2100);
    let context = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
    let prompt = vec![198u32; len];
    let logits0 = model.prefill(&prompt)?;
    let base = model.snapshot_state()?;
    let mut plain = Vec::new();
    let mut seq = Vec::new();
    seq.push(logits0.clone());
    let mut lg = logits0.clone();
    for _ in 0..17 {
        let t = argmax(&lg);
        plain.push(t);
        lg = model.forward(t)?;
        seq.push(lg.clone());
    }
    println!("plain {:?}", plain);
    for mode in [0usize, 1, 2] {
        model.restore_state(&base)?;
        let chain = &plain[1..9];
        let (tt, dep, anc, path) = make(plain[0], chain, mode);
        let mark = model.tree_mark()?;
        let (rt, _) = model.forward_verify_tree_tokens_taps(&tt, &anc, &dep)?;
        let logs = model.read_tree_logits_rows(&path)?;
        let mut worst = 0.0;
        let mut mis = 0;
        for (d, &r) in path.iter().enumerate() {
            let (m, at) = md(&logs[d], &seq[d + 1]);
            if m > worst {
                worst = m;
            }
            if d > 0 && m > 0.01 {
                println!("  big d{} md {:.5} at {}", d, m, at);
            }
            if argmax(&logs[d]) != argmax(&seq[d + 1]) {
                mis += 1;
                println!(
                    " mode{} d{} row{} pos{} arg {} vs {} md {:.5} at {}",
                    mode,
                    d,
                    r,
                    len + d,
                    argmax(&logs[d]),
                    argmax(&seq[d + 1]),
                    m,
                    at
                );
            }
        }
        println!(
            "mode {} path {:?} row0 arg {} vs {} worst md {:.6} argmis {}",
            mode, path, rt[0], plain[1], worst, mis
        );
        model.commit_tree(
            mark,
            &path.iter().map(|&r| r as u32).collect::<Vec<_>>(),
            &tt.iter()
                .enumerate()
                .filter(|(i, _)| path.contains(i))
                .map(|(_, &t)| t)
                .collect::<Vec<_>>(),
        )?;
    }
    // Determinism and side-token sensitivity.
    let chain = &plain[1..9];
    let (tt, dep, anc, path) = make(plain[0], chain, 2);
    let mut snaps = Vec::new();
    for f in [0u32, 0, 400, 900] {
        model.restore_state(&base)?;
        let mut tt2 = tt.clone();
        let mut fake = f.max(400);
        for r in 1..tt2.len() {
            if !path.contains(&r) {
                while tt2[..r].contains(&fake) || path.iter().any(|&p| tt[p] == fake) {
                    fake += 1;
                }
                tt2[r] = fake;
                fake += 1;
            }
        }
        let _ = model.forward_verify_tree_tokens_taps(&tt2, &anc, &dep)?;
        let logs = model.read_tree_logits_rows(&path)?;
        snaps.push((path.clone(), logs, tt2));
    }
    for j in 1..snaps.len() {
        let mut w = 0.0f32;
        for d in 0..snaps[0].0.len() {
            let (m, at) = md(&snaps[0].1[d], &snaps[j].1[d]);
            if m > w {
                w = m;
            }
            println!(
                "run0 vs run{} d{} md {:.6} at {} same_tt {}",
                j,
                d,
                m,
                at,
                snaps[0].2 == snaps[j].2
            );
        }
        println!("run{} worst {:.6}", j, w);
    }
    Ok(())
}
