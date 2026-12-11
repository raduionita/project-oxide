//! Measures how often the MTP head agrees with the target's greedy next token.

use std::path::Path;
use std::time::Instant;

use oxide_engine::mtp::MtpHead;
use oxide_engine::qwen4::Qwen4Model;
use oxide_io::Tokenizer;

/// Matches, attempts and head milliseconds at one draft depth.
type Level = (u64, u64, f64);

/// One prompt: tokens, the tap after each token, and the target's greedy next.
struct Pass {
    tokens: Vec<u32>,
    taps: Vec<Vec<f32>>,
    greedy: Vec<u32>,
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

/// Runs the target once over `text` and records taps and greedy choices.
fn run_target(
    model: &mut Qwen4Model,
    tokenizer: &Tokenizer,
    text: &str,
    tap: usize,
) -> Result<Pass, Box<dyn std::error::Error>> {
    let tokens = tokenizer.encode(text)?;
    model.reset();
    let mut taps = Vec::with_capacity(tokens.len());
    let mut greedy = Vec::with_capacity(tokens.len());
    for token in &tokens {
        let (logits, captured) = model.forward_tapped(*token, &[tap])?;
        taps.push(captured[0].clone());
        greedy.push(argmax(&logits));
    }
    Ok(Pass {
        tokens,
        taps,
        greedy,
    })
}

/// Counts depth 1..=3 chain matches over one prompt, plus head time per step.
fn measure(
    head: &mut MtpHead,
    model: &Qwen4Model,
    pass: &Pass,
) -> Result<[Level; 3], Box<dyn std::error::Error>> {
    head.reset();
    let mut chain = [0u64; 3];
    let mut total = [0u64; 3];
    let mut millis = [0.0f64; 3];
    let mut seen = 0u32;

    for position in 0..pass.tokens.len() {
        let started = Instant::now();
        let (first, stream) = head.advance(model, &pass.taps[position], pass.tokens[position])?;
        millis[0] += started.elapsed().as_secs_f64() * 1000.0;
        let base = head.position();

        // Chain deeper drafts only where the target still has those tokens.
        let mut preds = vec![first];
        if position + 2 < pass.tokens.len() {
            let started = Instant::now();
            let (second, stream) = head.advance(model, &stream, first)?;
            millis[1] += started.elapsed().as_secs_f64() * 1000.0;
            preds.push(second);
            if position + 3 < pass.tokens.len() {
                let started = Instant::now();
                let (third, _) = head.advance(model, &stream, second)?;
                millis[2] += started.elapsed().as_secs_f64() * 1000.0;
                preds.push(third);
            }
        }

        // Compare against the target's own greedy path at the same offsets.
        for level in 0..preds.len() {
            let expected = position + level;
            if expected >= pass.greedy.len() {
                break;
            }
            total[level] += 1;
            let prefix_ok = (0..=level).all(|index| preds[index] == pass.greedy[position + index]);
            if prefix_ok {
                chain[level] += 1;
            }
        }
        seen += 1;
        head.truncate(base);
    }

    let mut out: [Level; 3] = [(0, 0, 0.0); 3];
    for index in 0..3 {
        out[index] = (chain[index], total[index], millis[index] / f64::from(seen));
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_mtp <base> [mtp_dir] [tokenizer_dir]")?;
    let mtp_dir = args.next().unwrap_or_else(|| dir.clone());
    let tokenizer_dir = args.next().unwrap_or_else(|| dir.clone());
    let tokenizer = Tokenizer::from_dir(Path::new(&tokenizer_dir))?;

    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let tap = model.config().layers - 1;
    let mut head = MtpHead::load(Path::new(&mtp_dir), model.device(), model.config())?;
    println!(
        "head bytes={} values={} bits={:.2} layers=1 tap={tap}",
        head.bytes(),
        head.values(),
        head.bits()
    );

    let prose = "The quick brown fox jumps over the lazy dog. A metal engine on Apple silicon reads its own shards and writes tokens. Speculative decoding drafts a few tokens, then the target verifies every one before it leaves the stream.";
    let pattern =
        "1 2 3 4 5 6 7 8 9 10, 11 12 13 14 15 16 17 18 19 20, 21 22 23 24 25 26 27 28 29 30.";
    for (name, text) in [("prose", prose), ("pattern", pattern)] {
        let pass = run_target(&mut model, &tokenizer, text, tap)?;
        println!("{} tokens={}", name, pass.tokens.len());
        let results = measure(&mut head, &model, &pass)?;
        for (index, (hits, attempts, millis)) in results.iter().enumerate() {
            println!(
                "  depth {} chain {}/{} ({:.1}%) {:.1} ms/step",
                index + 1,
                hits,
                attempts,
                100.0 * *hits as f64 / (*attempts).max(1) as f64,
                millis
            );
        }
    }
    Ok(())
}
