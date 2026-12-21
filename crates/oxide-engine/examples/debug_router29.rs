use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}
fn top8(v: &[f32]) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    idx.truncate(8);
    idx.into_iter().map(|i| (i, v[i])).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = 1900;
    let wrap: usize = 198;
    let rows: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(16);
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let experts = weights.config.experts;
    let topk = weights.config.top_k;
    let mut model = Qwen4Model::from_weights_with_context(Arc::clone(&weights), 16384);
    let mut tokens = Vec::with_capacity(len);
    for i in 0..len {
        tokens.push(wrap as u32 ^ (i as u32 % 7));
    }
    let mut lg = model.prefill(&tokens)?;
    let base = model.snapshot_state()?;
    let mut plain = Vec::new();
    for _ in 0..rows {
        let t = argmax(&lg);
        plain.push(t);
        lg = model.forward(t)?;
    }
    println!("plain tokens {:?}", plain);
    // Single-token path: run plain[0], then plain[1] stopped after layer 29.
    model.restore_state(&base)?;
    let _ = model.forward(plain[0])?;
    let ends = model.debug_layer_ends();
    println!(
        "ends {} l29 {} l30 {}",
        ends.len(),
        ends[29],
        ends.get(30).copied().unwrap_or(0)
    );
    model.set_debug_step_limit(Some(ends[29]));
    let _ = model.forward(plain[1])?;
    model.set_debug_step_limit(None);
    let pr = model.gpu_buffer("router_logits").unwrap();
    let pc = model.gpu_buffer("chosen").unwrap();
    let pw = model.gpu_buffer("weights").unwrap();
    let pm = model.gpu_buffer("mixed").unwrap();
    let ps = model.gpu_buffer("sub").unwrap();
    println!("plain top8 {:?}", top8(&pr));
    println!(
        "plain chosen {:?}",
        pc[..topk].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    println!("plain weights {:?}", &pw[..topk]);
    // Tree path from the prompt snapshot, rows 16 triggers the >8 kernels.
    model.restore_state(&base)?;
    let mut tt = vec![plain[0]];
    let mut anc = vec![1u32];
    let mut dep = vec![0u16];
    for d in 1..rows {
        tt.push(plain[d]);
        anc.push(anc[d - 1] | (1u32 << d));
        dep.push(d as u16);
    }
    // Row1 only needs plain[0], plain[1]; keep tokens valid for all rows.
    let _ = model.tree_mark()?;
    let _ = model.forward_verify_tree_tokens_only(&tt, &anc, &dep)?; // build plan
    let names = model.debug_verify_steps();
    let chains: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| **n == "router_topk_tree")
        .map(|(i, _)| i)
        .collect();
    let target = chains[29];
    model.set_debug_step_limit(Some(target + 1));
    let _ = model.forward_verify_tree_tokens_only(&tt, &anc, &dep)?;
    let tr = model.gpu_tree_buffer("router").unwrap();
    let tc = model.gpu_tree_buffer("chosen").unwrap();
    let tw = model.gpu_tree_buffer("wts").unwrap();
    let tm = model.gpu_tree_buffer("mixed").unwrap();
    let ts = model.gpu_tree_buffer("sub").unwrap();
    let off = experts; // row 1
    let r1 = &tr[off..off + experts];
    println!("tree row1 top8 {:?}", top8(r1));
    println!(
        "tree row1 chosen {:?}",
        tc[topk..2 * topk]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    println!("tree row1 wts {:?}", &tw[topk..2 * topk]);
    let hidden = weights.config.hidden;
    let md = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    println!(
        "mixed row1 max diff {}",
        md(&pm[..hidden], &tm[hidden..2 * hidden])
    );
    println!(
        "sub row1 max diff {}",
        md(&ps[..hidden], &ts[hidden..2 * hidden])
    );
    println!("router max diff {}", md(r1, &pr));
    Ok(())
}
