//! Deterministic random numbers shared by host and GPU.
//!
//! Sampling is part of the numerical contract: a seed must produce the same
//! token stream on every run, and the GPU must be able to reproduce the host's
//! stream without shipping a stateful RNG across the command buffer. `SplitMix64`
//! gives both: [`Rng64`] is a tiny state machine, and [`Rng64::derive`] is a
//! stateless function of `(seed, counter)` that a kernel can evaluate per draw.

/// `SplitMix64`. Small state, good avalanche, no platform dependence.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    /// Seed the stream. Every seed is valid.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform in `[0, 1)` with a 24-bit mantissa, exactly representable in f32.
    pub fn uniform(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 / (1u32 << 24) as f32
    }

    /// Stateless draw for a `(seed, counter)` pair.
    ///
    /// A kernel author can call this with `counter = token_index * calls + i`
    /// and obtain the same value the host sampler used.
    #[must_use]
    pub fn derive(seed: u64, counter: u64) -> u64 {
        let mut rng = Self::new(seed ^ counter.wrapping_mul(0xD1B5_4A32_D192_ED03));
        rng.next_u64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = Rng64::new(7);
        let mut b = Rng64::new(7);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Rng64::new(1);
        let mut b = Rng64::new(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn uniform_stays_in_range() {
        let mut rng = Rng64::new(0xDEAD_BEEF);
        for _ in 0..4096 {
            let value = rng.uniform();
            assert!((0.0..1.0).contains(&value), "{value}");
        }
    }

    #[test]
    fn derive_is_reproducible_and_counter_sensitive() {
        assert_eq!(Rng64::derive(42, 0), Rng64::derive(42, 0));
        assert_ne!(Rng64::derive(42, 0), Rng64::derive(42, 1));
        assert_ne!(Rng64::derive(42, 0), Rng64::derive(43, 0));
    }
}
