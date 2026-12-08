use std::fmt;

use thiserror::Error;

/// Quantization scheme recorded in an MLX checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum QuantMode {
    /// Per-group affine quantization: `w = scale * q + bias`.
    Affine,
    /// Any scheme we do not model yet, preserved verbatim.
    Other(String),
}

impl fmt::Display for QuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Affine => f.write_str("affine"),
            Self::Other(s) => f.write_str(s),
        }
    }
}

/// Quantization metadata from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Quantization {
    /// Bits per weight.
    pub bits: u8,
    /// Elements sharing one scale/bias pair.
    pub group_size: usize,
    /// Quantization scheme.
    pub mode: QuantMode,
}

impl Default for Quantization {
    fn default() -> Self {
        Self {
            bits: 16,
            group_size: 64,
            mode: QuantMode::Affine,
        }
    }
}

/// Error for invalid quantization metadata.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum QuantError {
    #[error("bits must be one of 2, 3, 4, 5, 6, 8; got {0}")]
    UnsupportedBits(u8),
    #[error("group_size must be a positive power of two; got {0}")]
    InvalidGroupSize(usize),
}

impl Quantization {
    /// Validates the parameters.
    ///
    /// # Errors
    /// Returns [`QuantError`] when bits or group size are unsupported.
    pub fn validate(&self) -> Result<(), QuantError> {
        if !matches!(self.bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(QuantError::UnsupportedBits(self.bits));
        }
        if self.group_size == 0 || !self.group_size.is_power_of_two() {
            return Err(QuantError::InvalidGroupSize(self.group_size));
        }
        Ok(())
    }

    /// Bytes of packed weight data for `params` parameters, excluding scales
    /// and biases.
    #[must_use]
    pub fn packed_bytes(&self, params: usize) -> u64 {
        let bits = u64::from(self.bits);
        ((params as u64) * bits).div_ceil(8)
    }

    /// Total bytes for `params` parameters including per-group scales and
    /// biases stored at `aux_bits` each.
    #[must_use]
    pub fn total_bytes(&self, params: usize, aux_bits: u32) -> u64 {
        let groups = (params as u64).div_ceil(self.group_size as u64);
        self.packed_bytes(params) + groups * u64::from(aux_bits) * 2 / 8
    }

    /// Effective bits per parameter, including scales and biases.
    #[must_use]
    pub fn effective_bits(&self, aux_bits: u32) -> f64 {
        let groups_per_param = 1.0 / self.group_size as f64;
        f64::from(self.bits) + 2.0 * f64::from(aux_bits) * groups_per_param
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_bit_packing() {
        let q = Quantization {
            bits: 4,
            group_size: 64,
            mode: QuantMode::Affine,
        };
        assert_eq!(q.packed_bytes(3), 2);
        assert_eq!(q.packed_bytes(64), 32);
        // 4-bit + 2 * 16-bit / 64 = 4.5 effective bits.
        assert!((q.effective_bits(16) - 4.5).abs() < 1e-9);
    }

    #[test]
    fn validates_bits_and_group_size() {
        let ok = Quantization {
            bits: 4,
            group_size: 64,
            mode: QuantMode::Affine,
        };
        assert!(ok.validate().is_ok());
        let bad_bits = Quantization {
            bits: 7,
            ..ok.clone()
        };
        assert!(matches!(
            bad_bits.validate(),
            Err(QuantError::UnsupportedBits(7))
        ));
        let bad_group = Quantization {
            group_size: 48,
            ..ok
        };
        assert!(matches!(
            bad_group.validate(),
            Err(QuantError::InvalidGroupSize(48))
        ));
    }
}
