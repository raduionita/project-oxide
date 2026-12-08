//! Host/GPU `SplitMix64` parity.
//!
//! The sampler's determinism contract is only real if a GPU draw lands on the
//! same value as the host draw. These tests run `metal/rng/splitmix.metal` and
//! compare it bit for bit with [`Rng64::derive`], then spend the draws on a
//! sampling decision to prove the two paths pick the same token.

use oxide_engine::{Rng64, Sampler, SamplerConfig};
use oxide_metal::{Buffer, Device};

const PAIRS: usize = 1024;
const THREADS: usize = 64;

fn device() -> Option<Device> {
    Device::system_default().ok()
}

fn metallib() -> Option<&'static [u8]> {
    oxide_kernels::METALLIB
}

fn upload(device: &Device, values: &[u64]) -> Buffer {
    let mut buffer = device.allocate(values.len() * 8).expect("allocate");
    for (chunk, value) in buffer.as_mut_slice().chunks_exact_mut(8).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    buffer
}

fn run(
    device: &Device,
    kernel: &str,
    seeds: &[u64],
    counters: &[u64],
    out_bytes: usize,
) -> Vec<u8> {
    let library = device
        .library(metallib().expect("metallib built"))
        .expect("library");
    let function = library.function(kernel).expect("kernel present");
    let pipeline = device.compute_pipeline(&function).expect("pipeline");

    let seed_buffer = upload(device, seeds);
    let counter_buffer = upload(device, counters);
    let out = device.allocate(out_bytes).expect("allocate output");
    let count = u32::try_from(seeds.len()).expect("count fits");

    let queue = device.command_queue().expect("queue");
    let command = queue.command_buffer().expect("command buffer");
    {
        let encoder = command.compute().expect("encoder");
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&seed_buffer, 0, 0).expect("bind seeds");
        encoder
            .set_buffer(&counter_buffer, 0, 1)
            .expect("bind counters");
        encoder.set_buffer(&out, 0, 2).expect("bind output");
        encoder
            .set_bytes(&count.to_le_bytes(), 3)
            .expect("bind count");
        encoder.dispatch_threads([seeds.len(), 1, 1], [THREADS, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("kernel succeeded");
    out.as_slice().to_vec()
}

fn pairs(seed: u64) -> (Vec<u64>, Vec<u64>) {
    let seeds = vec![seed; PAIRS];
    let counters: Vec<u64> = (0..PAIRS as u64).collect();
    (seeds, counters)
}

#[test]
fn derive_matches_the_host_bit_for_bit() {
    let Some(device) = device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    if metallib().is_none() {
        eprintln!("no metallib (Xcode toolchain missing); skipping");
        return;
    }
    for seed in [0u64, 1, 42, 0xDEAD_BEEF_CAFE_F00D] {
        let (seeds, counters) = pairs(seed);
        let raw = run(&device, "rng_derive", &seeds, &counters, PAIRS * 8);
        for (counter, chunk) in raw.chunks_exact(8).enumerate() {
            let got = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            let want = Rng64::derive(seed, counter as u64);
            assert_eq!(got, want, "seed {seed} counter {counter}");
        }
    }
}

#[test]
fn uniform_matches_the_host_24_bit_conversion() {
    let Some(device) = device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    if metallib().is_none() {
        eprintln!("no metallib (Xcode toolchain missing); skipping");
        return;
    }
    let seed = 0x5EED_u64;
    let (seeds, counters) = pairs(seed);
    let raw = run(&device, "rng_uniform", &seeds, &counters, PAIRS * 4);
    for (counter, chunk) in raw.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(chunk.try_into().expect("4 bytes"));
        let bits = (Rng64::derive(seed, counter as u64) >> 40) as u32;
        let want = bits as f32 / (1u32 << 24) as f32;
        assert_eq!(got, want, "seed {seed} counter {counter}");
        assert!((0.0..1.0).contains(&got), "{got}");
    }
}

/// Cumulative sampling from one draw, shared by both paths.
fn pick(probabilities: &[f32], draw: f32) -> usize {
    let mut cumulative = 0.0f32;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if draw < cumulative {
            return index;
        }
    }
    probabilities.len() - 1
}

#[test]
fn gpu_draws_take_the_same_sampling_decision_as_the_host() {
    let Some(device) = device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    if metallib().is_none() {
        eprintln!("no metallib (Xcode toolchain missing); skipping");
        return;
    }
    // A fixed distribution: the decision must depend only on the draw.
    let probabilities = [0.05f32, 0.10, 0.25, 0.30, 0.15, 0.10, 0.03, 0.02];
    let seed = 0x1234_5678_u64;
    let (seeds, counters) = pairs(seed);
    let raw = run(&device, "rng_uniform", &seeds, &counters, PAIRS * 4);
    for (counter, chunk) in raw.chunks_exact(4).enumerate() {
        let gpu_draw = f32::from_le_bytes(chunk.try_into().expect("4 bytes"));
        let host_draw =
            ((Rng64::derive(seed, counter as u64) >> 40) as u32) as f32 / (1u32 << 24) as f32;
        assert_eq!(
            pick(&probabilities, gpu_draw),
            pick(&probabilities, host_draw)
        );
    }
}

#[test]
fn greedy_continuation_is_stable_across_runs() {
    // Greedy sampling never draws, so this checks the model/cache path only;
    // it is the "same tokens twice" half of the exit gate.
    let config = oxide_models::ReferenceConfig::tiny();
    let prompt = [1u32, 5, 9];
    let mut first = oxide_models::ReferenceModel::random(config, 32, 3).expect("model");
    let mut second = oxide_models::ReferenceModel::random(config, 32, 3).expect("model");
    assert_eq!(
        first.generate_greedy(&prompt, 12, None).expect("run"),
        second.generate_greedy(&prompt, 12, None).expect("run")
    );

    // Temperature sampling from a fixed seed is also reproducible.
    let logits = vec![0.2f32, 0.4, -0.1, 0.0, 0.9, 0.3, -0.5, 0.1];
    let sample = |seed: u64| {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.9,
            seed,
            ..SamplerConfig::default()
        })
        .expect("sampler");
        sampler.sample(&mut logits.clone(), &[]).expect("sample")
    };
    assert_eq!(sample(77), sample(77));
}
