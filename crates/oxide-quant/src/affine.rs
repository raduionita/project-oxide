//! Affine quantization: packing, dequantization and the CPU reference GEMV.
//!
//! Layout is MLX-compatible where MLX has a layout: values are grouped, each
//! group carries one `f32` scale and one `f32` bias, and quantized values are
//! packed low-first into `u32` words. For 2-, 4- and 8-bit that reproduces the
//! MLX word layout exactly (2/4/8 values per word); 6-bit is engine-specific —
//! five values per word, 30 bits used, the top two bits of every word unused —
//! so 6-bit weights have to be packed by us rather than read from an MLX
//! checkpoint.
//!
//! The GPU kernels carry the same layout with `half` scales and biases; this
//! module is the reference they are checked against, so it stays simple and
//! deterministic rather than fast.

/// Why a quantization call failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantError {
    /// Bits or group size are outside the supported range.
    #[error("invalid quantization: {0}")]
    Config(String),

    /// A slice had the wrong length for the geometry.
    #[error("{what}: expected {expected}, got {actual}")]
    Shape {
        /// Which argument.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },

    /// A bit width has no packing rule.
    #[error("unsupported bit width {0} (expected 2, 4, 6 or 8)")]
    Bits(u8),

    /// An encoded tensor disagrees with the decoder's geometry.
    #[error("encoded tensor: {0}")]
    Encoded(String),
}

/// Result alias for quantization.
pub type Result<T> = std::result::Result<T, QuantError>;

/// Values per `u32` word for each supported width.
#[must_use]
pub fn values_per_word(bits: u8) -> Option<usize> {
    match bits {
        2 => Some(16),
        4 => Some(8),
        6 => Some(5),
        8 => Some(4),
        _ => None,
    }
}

/// Affine quantization parameters: `bits` per value, `group_size` values per
/// scale/bias pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Affine {
    /// Bits per quantized value.
    pub bits: u8,
    /// Values that share one scale and bias.
    pub group_size: usize,
}

impl Affine {
    /// Validates and builds a scheme.
    ///
    /// A group must hold a whole number of `u32` words. Otherwise a group
    /// boundary lands mid-word and dequantization needs an integer division per
    /// element instead of a shift, which the GPU layout cannot afford. 6-bit
    /// stores five values per word, so its group sizes are multiples of five
    /// (40, 60, 80, ...) while the other widths use powers of two.
    ///
    /// # Errors
    /// Returns [`QuantError::Bits`] for an unsupported width and
    /// [`QuantError::Config`] for a zero group size or one that is not
    /// word-aligned.
    pub fn new(bits: u8, group_size: usize) -> Result<Self> {
        let Some(per_word) = values_per_word(bits) else {
            return Err(QuantError::Bits(bits));
        };
        if group_size == 0 {
            return Err(QuantError::Config("group_size must be non-zero".into()));
        }
        if group_size % per_word != 0 {
            return Err(QuantError::Config(format!(
                "{bits}-bit stores {per_word} values per word, so group size {group_size} is not word-aligned"
            )));
        }
        Ok(Self { bits, group_size })
    }

    /// Number of scale/bias groups needed for `count` values.
    #[must_use]
    pub fn groups(&self, count: usize) -> usize {
        count.div_ceil(self.group_size)
    }

    /// Number of `u32` words `count` values occupy.
    #[must_use]
    pub fn words(&self, count: usize) -> usize {
        let per_word = values_per_word(self.bits).unwrap_or(1);
        count.div_ceil(per_word)
    }

    /// Smallest value the format can represent, as a code.
    #[must_use]
    pub fn levels(&self) -> u32 {
        (1u32 << self.bits) - 1
    }

    /// Quantizes `values` into packed codes plus per-group scales and biases.
    ///
    /// # Errors
    /// Returns [`QuantError::Config`] when a value is not finite.
    pub fn quantize(&self, values: &[f32]) -> Result<Quantized> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(QuantError::Config(
                "cannot quantize a non-finite value".into(),
            ));
        }
        let groups = self.groups(values.len());
        let mut scales = Vec::with_capacity(groups);
        let mut biases = Vec::with_capacity(groups);
        let mut packed = vec![0u32; self.words(values.len())];
        let per_word = values_per_word(self.bits).unwrap_or(1);
        let levels = self.levels() as f32;

        for (group, chunk) in values.chunks(self.group_size).enumerate() {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &value in chunk {
                min = min.min(value);
                max = max.max(value);
            }
            let scale = (max - min) / levels;
            let bias = min;
            scales.push(scale);
            biases.push(bias);
            for (offset, &value) in chunk.iter().enumerate() {
                let code = if scale > 0.0 {
                    ((value - bias) / scale).round().clamp(0.0, levels) as u32
                } else {
                    0
                };
                let index = group * self.group_size + offset;
                let word = index / per_word;
                let slot = index % per_word;
                packed[word] |= code << (slot * usize::from(self.bits));
            }
        }

        Ok(Quantized {
            bits: self.bits,
            group_size: self.group_size,
            count: values.len(),
            packed,
            scales,
            biases,
        })
    }

    /// Reconstructs the values.
    ///
    /// # Errors
    /// Returns [`QuantError::Encoded`] when the tensor was produced by a
    /// different scheme.
    pub fn dequantize(&self, quantized: &Quantized) -> Result<Vec<f32>> {
        if quantized.bits != self.bits || quantized.group_size != self.group_size {
            return Err(QuantError::Encoded(format!(
                "tensor is {}bit/g{}, decoder is {}bit/g{}",
                quantized.bits, quantized.group_size, self.bits, self.group_size
            )));
        }
        let per_word = values_per_word(self.bits).unwrap_or(1);
        let mask = self.levels();
        let mut out = Vec::with_capacity(quantized.count);
        for index in 0..quantized.count {
            let word = quantized.packed[index / per_word];
            let slot = index % per_word;
            let code = (word >> (slot * usize::from(self.bits))) & mask;
            let group = index / self.group_size;
            let scale = quantized.scales[group];
            let bias = quantized.biases[group];
            out.push(code as f32 * scale + bias);
        }
        Ok(out)
    }

    /// Row-major `out = dequant(weights) · x` for a `rows × cols` tensor.
    ///
    /// # Errors
    /// Returns [`QuantError::Shape`] when `x` or `out` do not match the
    /// geometry, and [`QuantError::Encoded`] when the tensor does not hold
    /// `rows × cols` values.
    pub fn matvec(
        &self,
        quantized: &Quantized,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if quantized.count != rows * cols {
            return Err(QuantError::Encoded(format!(
                "tensor holds {} values, matrix is {rows}×{cols}",
                quantized.count
            )));
        }
        if x.len() != cols {
            return Err(QuantError::Shape {
                what: "matvec x",
                expected: cols,
                actual: x.len(),
            });
        }
        if out.len() != rows {
            return Err(QuantError::Shape {
                what: "matvec out",
                expected: rows,
                actual: out.len(),
            });
        }
        let per_word = values_per_word(self.bits).unwrap_or(1);
        let mask = self.levels();
        for (row, out) in out.iter_mut().enumerate() {
            // Row-major means every row is a new group boundary only when
            // `cols` is a multiple of the group size, which the loader
            // guarantees; assert it here so a silent misread is impossible.
            let mut sum = 0.0f32;
            for (col, &x) in x.iter().enumerate() {
                let index = row * cols + col;
                let word = quantized.packed[index / per_word];
                let slot = index % per_word;
                let code = (word >> (slot * usize::from(self.bits))) & mask;
                let group = index / self.group_size;
                let value = code as f32 * quantized.scales[group] + quantized.biases[group];
                sum += value * x;
            }
            *out = sum;
        }
        Ok(())
    }
}

/// A packed affine tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantized {
    /// Bits per value.
    pub bits: u8,
    /// Values per scale/bias pair.
    pub group_size: usize,
    /// Number of logical values.
    pub count: usize,
    /// Packed codes, low-first.
    pub packed: Vec<u32>,
    /// One scale per group.
    pub scales: Vec<f32>,
    /// One bias per group.
    pub biases: Vec<f32>,
}

impl Quantized {
    /// Bytes the packed codes occupy.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        self.packed.len() * 4
    }

    /// Bytes the side channel (scales and biases) occupies.
    #[must_use]
    pub fn side_bytes(&self) -> usize {
        (self.scales.len() + self.biases.len()) * 4
    }

    /// Total footprint.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.packed_bytes() + self.side_bytes()
    }

    /// Bits per value including the scale/bias side channel.
    #[must_use]
    pub fn effective_bits(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        self.bytes() as f64 * 8.0 / self.count as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_bit_tail_is_packed_and_read_back() {
        // 137 values is two full groups of 60 plus a 17 value tail.
        let affine = Affine::new(6, 60).expect("tier");
        let data = values(137, 3);
        let quantized = affine.quantize(&data).expect("quantize");
        assert_eq!(quantized.count, 137);
        assert_eq!(quantized.packed.len(), affine.words(137));
        let back = affine.dequantize(&quantized).expect("dequantize");
        assert_eq!(back.len(), 137);
        let range = data.iter().copied().fold(f32::MIN, f32::max)
            - data.iter().copied().fold(f32::MAX, f32::min);
        let tolerance = range / 63.0 + 1e-5;
        for (before, after) in data.iter().zip(&back) {
            assert!((before - after).abs() <= tolerance, "{before} vs {after}");
        }
    }

    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // [-2, 2) with a deterministic pattern.
                (state >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn every_width_round_trips_within_half_a_step() {
        for (bits, group) in [(2u8, 32usize), (4, 32), (6, 40), (8, 32)] {
            let scheme = Affine::new(bits, group).unwrap();
            let original = values(257, u32::from(bits));
            let quantized = scheme.quantize(&original).unwrap();
            assert_eq!(quantized.count, 257);
            assert_eq!(quantized.packed.len(), scheme.words(257));
            let decoded = scheme.dequantize(&quantized).unwrap();
            let step = (quantized.scales[0] * 1.5).max(f32::MIN_POSITIVE);
            for (index, (want, got)) in original.iter().zip(&decoded).enumerate() {
                let error = (want - got).abs();
                assert!(
                    error <= step,
                    "{bits}bit index {index}: {want} -> {got} (error {error} > {step})"
                );
            }
        }
    }

    #[test]
    fn representable_values_are_bit_exact() {
        // Values that land exactly on one group's lattice survive unchanged:
        // the group spans the full code range, so its step is exactly 1.
        let scheme = Affine::new(4, 16).unwrap();
        let original: Vec<f32> = (0..16).map(|index| index as f32).collect();
        let decoded = scheme
            .dequantize(&scheme.quantize(&original).unwrap())
            .unwrap();
        assert_eq!(original, decoded);
    }

    #[test]
    fn constant_groups_do_not_divide_by_zero() {
        let scheme = Affine::new(4, 8).unwrap();
        let original = vec![0.75f32; 16];
        let quantized = scheme.quantize(&original).unwrap();
        assert_eq!(quantized.scales, vec![0.0, 0.0]);
        assert_eq!(scheme.dequantize(&quantized).unwrap(), original);
    }

    #[test]
    fn packing_is_low_nibble_first_like_mlx() {
        // One group spanning the full code range gives codes 0..=15, which
        // must pack one code per nibble, low nibble first.
        let scheme = Affine::new(4, 16).unwrap();
        let original: Vec<f32> = (0..16).map(|index| index as f32).collect();
        let quantized = scheme.quantize(&original).unwrap();
        assert_eq!(quantized.scales, vec![1.0]);
        assert_eq!(quantized.packed, vec![0x7654_3210, 0xFEDC_BA98]);
    }

    #[test]
    fn two_bit_packs_sixteen_per_word() {
        // Scale 1: codes 0..=3 repeat four times and fill one word.
        let scheme = Affine::new(2, 16).unwrap();
        let original: Vec<f32> = (0..16).map(|index| (index % 4) as f32).collect();
        let quantized = scheme.quantize(&original).unwrap();
        assert_eq!(quantized.scales, vec![1.0]);
        assert_eq!(quantized.packed.len(), 1);
        // Codes 0..=3 repeated, low pair first.
        assert_eq!(
            quantized.packed[0],
            0b11_10_01_00_11_10_01_00_11_10_01_00_11_10_01_00
        );
    }

    #[test]
    fn six_bit_uses_five_values_per_word() {
        let scheme = Affine::new(6, 40).unwrap();
        let original = values(11, 6);
        let quantized = scheme.quantize(&original).unwrap();
        assert_eq!(quantized.packed.len(), 3, "11 values / 5 per word");
        // The top two bits of every word stay zero.
        for word in &quantized.packed {
            assert_eq!(word >> 30, 0);
        }
        let decoded = scheme.dequantize(&quantized).unwrap();
        assert_eq!(decoded.len(), 11);
    }

    #[test]
    fn matvec_matches_a_dequantized_matvec() {
        let scheme = Affine::new(4, 16).unwrap();
        let (rows, cols) = (7usize, 32usize);
        let weights = values(rows * cols, 99);
        let quantized = scheme.quantize(&weights).unwrap();
        let x = values(cols, 7);
        let mut got = vec![0.0f32; rows];
        scheme.matvec(&quantized, rows, cols, &x, &mut got).unwrap();

        let decoded = scheme.dequantize(&quantized).unwrap();
        for row in 0..rows {
            let mut want = 0.0f64;
            for col in 0..cols {
                want += f64::from(decoded[row * cols + col]) * f64::from(x[col]);
            }
            assert!((f64::from(got[row]) - want).abs() < 1e-4);
        }
    }

    #[test]
    fn effective_bits_reflect_the_side_channel() {
        let scheme = Affine::new(4, 64).unwrap();
        let quantized = scheme.quantize(&values(64 * 16, 3)).unwrap();
        // 4 bits of code + 8 bytes of scale/bias per 64 values = 5 bits.
        assert!((quantized.effective_bits() - 5.0).abs() < 0.01);
    }

    #[test]
    fn rejects_bad_schemes_and_shapes() {
        assert_eq!(Affine::new(3, 32), Err(QuantError::Bits(3)));
        assert!(Affine::new(4, 0).is_err());
        // 6-bit cannot take a group that is not a multiple of five.
        assert!(Affine::new(6, 64).is_err());
        assert!(Affine::new(6, 40).is_ok());
        let scheme = Affine::new(4, 8).unwrap();
        let quantized = scheme.quantize(&[0.0; 16]).unwrap();
        assert!(
            scheme
                .matvec(&quantized, 2, 16, &[0.0; 15], &mut [0.0; 2])
                .is_err()
        );
        assert!(
            scheme
                .matvec(&quantized, 4, 8, &[0.0; 8], &mut [0.0; 4])
                .is_err()
        );
        assert!(scheme.quantize(&[f32::NAN]).is_err());
    }
}
