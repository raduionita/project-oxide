//! Encodes the goal prompt with the pinned tokenizer and records its hashes.

use std::path::Path;

use oxide_io::Tokenizer;
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_prompt <checkpoint> <prompt>")?;
    let prompt = args
        .next()
        .ok_or("usage: qwen4_prompt <checkpoint> <prompt>")?;
    let bytes = std::fs::read(&prompt)?;
    let tokenizer = Tokenizer::from_dir(Path::new(&dir))?;
    let text = String::from_utf8(bytes.clone())?;
    let ids = tokenizer.encode(&text)?;
    let file_sha = hex(&Sha256::digest(&bytes));
    let mut raw = Vec::with_capacity(ids.len() * 4);
    for id in &ids {
        raw.extend_from_slice(&id.to_le_bytes());
    }
    let ids_sha = hex(&Sha256::digest(&raw));
    let csv_sha = hex(&Sha256::digest(
        ids.iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
            .as_bytes(),
    ));
    println!("prompt_bytes={} prompt_sha256={file_sha}", bytes.len());
    println!(
        "token_count={} token_ids_le_u32_sha256={ids_sha} token_ids_csv_sha256={csv_sha}",
        ids.len()
    );
    println!(
        "first_ids={:?} last_ids={:?}",
        &ids[..ids.len().min(8)],
        &ids[ids.len().saturating_sub(8)..]
    );
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}
