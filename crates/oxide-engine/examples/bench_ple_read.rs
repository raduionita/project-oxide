use oxide_io::{MappedFile, Shard};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("model dir")?;
    let mode = std::env::args().nth(2).unwrap_or_else(|| "pread".into());
    let dir = Path::new(&dir);
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "safetensors") {
            files.push(p);
        }
    }
    files.sort();
    let mut tables = Vec::new();
    for head in 0..16usize {
        let prefix = format!("model.layers.1.ple.ple_embedding.ngram_embedding.{head}");
        for file in &files {
            let shard = Shard::open(file)?;
            if let (Some(w), Some(s), Some(b)) = (
                shard.tensor(&format!("{prefix}.weight")),
                shard.tensor(&format!("{prefix}.scales")),
                shard.tensor(&format!("{prefix}.biases")),
            ) {
                tables.push((
                    file.clone(),
                    w.file_offset,
                    w.info.byte_len(),
                    s.file_offset,
                    s.info.byte_len(),
                    b.file_offset,
                    b.info.byte_len(),
                    w.info.shape[0],
                ));
                break;
            }
        }
    }
    println!("tables {}", tables.len());
    let start = Instant::now();
    if mode == "pread" {
        std::thread::scope(|scope| {
            for (t, (path, wo, wl, so, sl, bo, bl, vocab)) in tables.iter().enumerate() {
                let path = path.clone();
                scope.spawn(move || -> std::io::Result<()> {
                    let file = File::open(path)?;
                    let mut w = vec![0u8; 64];
                    let mut s = vec![0u8; 4];
                    let mut b = vec![0u8; 4];
                    let mut total = 0u64;
                    let n = 1500 + (t as usize % 2) * 500;
                    for i in 0..n {
                        let id = (i * 987654321usize + t * 12345) % *vocab;
                        file.read_exact_at(&mut w, *wo as u64 + (id as u64) * 64)?;
                        file.read_exact_at(&mut s, *so as u64 + (id as u64) * 4)?;
                        file.read_exact_at(&mut b, *bo as u64 + (id as u64) * 4)?;
                        total += w[0] as u64 + s[0] as u64 + b[0] as u64;
                    }
                    std::hint::black_box(total);
                    let _ = (wl, sl, bl);
                    Ok(())
                });
            }
        });
    } else {
        let maps: Vec<_> = tables
            .iter()
            .map(|t| MappedFile::open(&t.0).unwrap())
            .collect();
        std::thread::scope(|scope| {
            for (t, (_, wo, _, so, _, bo, _, vocab)) in tables.iter().enumerate() {
                let bytes = maps[t].as_slice();
                scope.spawn(move || {
                    let mut total = 0u64;
                    let n = 1500 + (t as usize % 2) * 500;
                    for i in 0..n {
                        let id = (i * 987654321usize + t * 12345) % *vocab;
                        let w = &bytes[*wo + id * 64..*wo + id * 64 + 64];
                        let s = &bytes[*so + id * 4..*so + id * 4 + 4];
                        let b = &bytes[*bo + id * 4..*bo + id * 4 + 4];
                        total += w[0] as u64 + s[0] as u64 + b[0] as u64;
                    }
                    std::hint::black_box(total);
                });
            }
        });
    }
    if mode == "blocks" {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for (t, (path, wo, wl, so, sl, bo, bl, vocab)) in tables.iter().enumerate() {
                let path = path.clone();
                scope.spawn(move || -> std::io::Result<()> {
                    let file = File::open(path)?;
                    let mut buf = vec![0u8; 8192];
                    let mut total = 0u64;
                    let n = 1500 + (t as usize % 2) * 500;
                    let mut read_at =
                        |off: u64, len: usize, buf: &mut [u8]| -> std::io::Result<()> {
                            let block = off & !4095u64;
                            let skip = (off - block) as usize;
                            let need = ((skip + len + 4095) / 4096) * 4096;
                            file.read_exact_at(&mut buf[..need], block)?;
                            Ok(())
                        };
                    for i in 0..n {
                        let id = (i * 987654321usize + t * 12345) % *vocab;
                        read_at(*wo as u64 + (id as u64) * 64, 64, &mut buf)?;
                        total += buf[(id % 4096) as usize] as u64;
                        read_at(*so as u64 + (id as u64) * 4, 4, &mut buf)?;
                        total += buf[0] as u64;
                        read_at(*bo as u64 + (id as u64) * 4, 4, &mut buf)?;
                        total += buf[0] as u64;
                    }
                    std::hint::black_box(total);
                    let _ = (wl, sl, bl);
                    Ok(())
                });
            }
        });
        println!("mode blocks took {:?}", start.elapsed());
        return Ok(());
    }
    println!("mode {mode} took {:?}", start.elapsed());
    Ok(())
}
