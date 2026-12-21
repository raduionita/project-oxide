use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::argmax;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let steps: usize = std::env::args().nth(2).map_or(Ok(64), |v| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 2048)?;
    // Reference sequential greedy.
    let mut logits = model.prefill(&ids)?;
    let mut reference = Vec::new();
    let mut ref_logits = Vec::new();
    for _ in 0..steps {
        let t = argmax(&logits);
        reference.push(t);
        logits = model.forward(t)?;
        ref_logits.push(logits.clone());
    }
    println!("reference first {:?}", &reference[..8.min(steps)]);
    // Verify + commit path.
    model.reset();
    logits = model.prefill(&ids)?;
    let mut produced = Vec::new();
    let mut cycles = 0usize;
    let mut accepted_total = 0usize;
    while produced.len() < steps {
        let pending = argmax(&logits);
        produced.push(pending);
        if produced.len() >= steps {
            break;
        }
        let mut seq = vec![pending];
        for j in 0..7 {
            let want = reference.get(produced.len() + j).copied().unwrap_or(0);
            // Mostly correct guesses, with one wrong slot to force rejection.
            seq.push(if j == 5 { (want + 1) % 248320 } else { want });
        }
        let mark = model.snapshot_recurrent()?;
        let flat = model.forward_verify(&seq)?;
        let vocab = flat.len() / seq.len();
        let row = |r: usize| &flat[r * vocab..(r + 1) * vocab];
        let mut accepted = 0usize;
        while accepted < 7 && argmax(row(accepted)) == seq[1 + accepted] {
            accepted += 1;
        }
        // Check accepted row argmax equals reference next token.
        let next = argmax(row(accepted));
        let exp = if produced.len() + accepted < steps {
            reference[produced.len() + accepted]
        } else {
            next
        };
        if next != exp {
            println!(
                "row mismatch at produced {} accepted {}: got {} want {}",
                produced.len(),
                accepted,
                next,
                exp
            );
            break;
        }
        if accepted < 7 {
            let kept = seq[..=accepted].to_vec();
            model.commit_kept(mark, &kept)?;
            for t in kept.iter().skip(1).take(accepted) {
                produced.push(*t);
            }
            // Logits for next pending is row(accepted) (predicts after kept last token).
            logits = row(accepted).to_vec();
        } else {
            for t in seq.iter().skip(1) {
                produced.push(*t);
            }
            logits = row(7).to_vec();
        }
        accepted_total += accepted;
        // Avoid overshoot cleanup at end (fine for check).
        cycles += 1;
    }
    produced.truncate(steps);
    let ok = produced == reference;
    println!(
        "cycles {} accepted {} produced {} match {} produced_head {:?}",
        cycles,
        accepted_total,
        produced.len(),
        ok,
        &produced[..8.min(produced.len())]
    );
    if !ok {
        let d = produced.iter().zip(&reference).position(|(a, b)| a != b);
        println!(
            "first diff {d:?} produced {} ref {}",
            d.map_or(0, |i| produced[i]),
            d.map_or(0, |i| reference[i])
        );
    }
    Ok(())
}
