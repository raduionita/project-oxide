//! Uploads slab experts into resident GPU slots and compares logits.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;
use oxide_io::SlabIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_upload <checkpoint> <slab> [layer] [expert] [all]")?;
    let slab = args
        .next()
        .ok_or("usage: qwen4_upload <checkpoint> <slab> [layer] [expert] [all]")?;
    let layer = args.next().map_or(Ok(0usize), |value| value.parse())?;
    let expert = args.next().map_or(Ok(0usize), |value| value.parse())?;
    let mode = args.next();
    let all = mode.as_deref() == Some("all");
    let one_layer = mode.as_deref() == Some("layer");
    let scan = mode.as_deref() == Some("scan");

    let (index, reader) = SlabIndex::open(Path::new(&slab))?;
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let config = model.config().clone();
    model.reset();
    let before = model.forward(220)?;

    // Probe each expert alone, so only routed experts can reveal a bad slice.
    if scan {
        for expert in 0..config.experts {
            model.upload_expert(&index, &reader, layer, expert, expert)?;
            model.reset();
            let after = model.forward(220)?;
            let diff = worst_diff(&before, &after);
            if diff > 1e-6 {
                println!("expert {expert} diff {diff:e}");
            }
        }
        return Ok(());
    }

    // Upload every expert into its resident slot, which isolates slab bytes from arena layout.
    if all || one_layer {
        let first = 0;
        let last = if all { config.layers } else { layer + 1 };
        for layer in first..last {
            for expert in 0..config.experts {
                model.upload_expert(&index, &reader, layer, expert, expert)?;
            }
            let slots = (0..config.experts as u32).collect::<Vec<_>>();
            model.set_expert_slots(layer, &slots)?;
        }
        model.reset();
        let after = model.forward(220)?;
        let worst = worst_diff(&before, &after);
        let experts = config.experts;
        println!("uploaded all {experts} experts per layer, worst logit diff {worst:e}");
        assert!(worst < 1e-6, "slab upload changed logits: {worst:e}");
        return Ok(());
    }

    model.reset();
    let bytes = model.upload_expert(&index, &reader, layer, expert, expert)?;
    model.reset();
    let after = model.forward(220)?;
    let worst = worst_diff(&before, &after);
    println!("layer {layer} expert {expert} uploaded {bytes} bytes, worst logit diff {worst:e}");
    assert_eq!(before.len(), after.len());
    assert!(worst < 1e-6, "identity upload changed logits: {worst:e}");

    // Swap experts 0 and 1, then map routing through the swapped slots.
    let other = usize::from(expert == 0);
    model.upload_expert(&index, &reader, layer, other, expert)?;
    model.upload_expert(&index, &reader, layer, expert, other)?;
    let mut slots = (0..model.config().experts as u32).collect::<Vec<_>>();
    slots[expert] = other as u32;
    slots[other] = expert as u32;
    model.set_expert_slots(layer, &slots)?;
    model.reset();
    let swapped = model.forward(220)?;
    let worst = worst_diff(&before, &swapped);
    println!("swapped experts {expert} and {other}, worst logit diff {worst:e}");
    assert!(worst < 1e-6, "slot swap changed logits: {worst:e}");
    Ok(())
}

fn worst_diff(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max)
}
