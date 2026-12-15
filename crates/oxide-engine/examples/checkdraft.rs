//! Compares the GPU draft block with its host reference.

use std::path::Path;
use std::sync::Arc;

use oxide_engine::dflash2::{Dflash2Config, Dflash2Draft};
use oxide_engine::qwen4::Qwen4Weights;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let draft = args.next().ok_or("draft")?;
    let target = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let config = Dflash2Config::from_dir(Path::new(&draft))?;
    let mut d = Dflash2Draft::load(Path::new(&draft), target)?;
    let mut ids = vec![config.mask; 8];
    ids[0] = 220;
    let gpu = d.block(&ids, 0)?;
    let host = d.host_block(&ids, 0)?;
    let width = config.hidden;
    for row in 0..8 {
        let a = &gpu[row * width..(row + 1) * width];
        let b = &host[row * width..(row + 1) * width];
        let mut max = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            max = max.max((x - y).abs());
            dot += f64::from(*x) * f64::from(*y);
            na += f64::from(*x) * f64::from(*x);
            nb += f64::from(*y) * f64::from(*y);
        }
        println!(
            "row {row} max {max:.5} cos {:.5} gpu0 {:.4} host0 {:.4}",
            dot / (na * nb).sqrt(),
            a[0],
            b[0]
        );
    }
    Ok(())
}
