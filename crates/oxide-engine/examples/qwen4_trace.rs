//! Dumps the Qwen4 intermediate state after each decoder sub-step.

use std::io::Write;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

fn dump(name: &str, values: &[f32]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(format!("/tmp/oxide_{name}.f32"))?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_trace <dir> <token>...")?;
    let tokens: Vec<u32> = std::env::args()
        .skip(2)
        .map(|value| value.parse::<u32>())
        .collect::<Result<_, _>>()?;
    let weights = std::sync::Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights(weights);
    let (last, prefix) = tokens.split_last().ok_or("no tokens")?;
    for token in prefix {
        model.forward(*token)?;
    }
    for (name, values) in model.forward_traced(*last)? {
        dump(&name, &values)?;
    }
    Ok(())
}
