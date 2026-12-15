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
    let total: u32 = counts.iter().sum();
    let mut maxc = 0;
    let mut minc = 999;
    for &c in &counts {
        hist[(c as usize / 8).min(15)] += 1;
        maxc = maxc.max(c);
        minc = minc.min(c);
    }
    let lastp = padded[padded.len() - 1];
    let tiles: u32 = counts.iter().map(|c| c.div_ceil(16)).sum();
    println!("total {total} min {minc} max {maxc} padded_end {lastp} row_tiles {tiles}");
    println!("hist {hist:?}");
    let mut top: Vec<u32> = counts.clone();
    top.sort_by(|a, b| b.cmp(a));
    println!("top10 {:?}", &top[..10]);
    Ok(())
}
