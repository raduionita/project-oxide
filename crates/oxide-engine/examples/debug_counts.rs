use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string("prompts/review-find-issues-go.md")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 8192)?;
    model.prefill(&ids)?;
    let (counts, padded) = model.batch_counts().ok_or("no batch")?;
    let mut hist = [0usize; 16];
    let mut fine = [0usize; 33];
    let total: u32 = counts.iter().sum();
    let mut maxc = 0;
    let mut minc = 999;
    for &c in &counts {
        hist[(c as usize / 8).min(15)] += 1;
        if c as usize <= 32 {
            fine[c as usize] += 1;
        }
        maxc = maxc.max(c);
        minc = minc.min(c);
    }
    let lastp = padded[padded.len() - 1];
    let tiles: u32 = counts.iter().map(|c| c.div_ceil(16)).sum();
    let eff8: u32 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|c| c.div_ceil(8) * 8)
        .sum();
    let tiles32: u32 = counts.iter().map(|c| c.div_ceil(32)).sum();
    let tiles64: u32 = counts.iter().map(|c| c.div_ceil(64)).sum();
    let active = counts.iter().filter(|&&c| c > 0).count();
    println!(
        "total {total} min {minc} max {maxc} padded_end {lastp} row_tiles {tiles} active {active} eff8 {eff8} tiles32 {tiles32} tiles64 {tiles64}"
    );
    println!("hist {hist:?}");
    println!("fine {fine:?}");
    for b in [1usize, 2, 3, 4, 8, 16] {
        let n: u32 = counts
            .iter()
            .filter(|&&c| c > 0 && c as usize <= b)
            .map(|&c| c)
            .sum();
        let ex: u32 = counts
            .iter()
            .filter(|&&c| c > 0 && c as usize <= b)
            .map(|&c| (c + 7) / 8 * 8)
            .sum();
        println!("<= {b}: rows {n} eff8 {ex}");
    }
    let mut top: Vec<u32> = counts.clone();
    top.sort_by(|a, b| b.cmp(a));
    println!("top10 {:?}", &top[..10]);
    Ok(())
}
