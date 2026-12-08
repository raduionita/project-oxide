//! Loads the resident model, runs one token, and reports RSS around drop.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;

fn rss_mib() -> u64 {
    let pid = std::process::id().to_string();
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output();
    output
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .map_or(0, |kb| kb / 1024)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_resident_rss <checkpoint>")?;
    println!("rss baseline {} MiB", rss_mib());
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    println!("rss after load {} MiB", rss_mib());
    model.reset();
    let _ = model.forward(220)?;
    println!("rss after forward {} MiB", rss_mib());
    drop(model);
    println!("rss after drop {} MiB", rss_mib());
    Ok(())
}
