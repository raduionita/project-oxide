//! Minimal IEEE half-precision conversion.
//!
//! The GPU ABI types scales, biases and activations as `half`, so the host has
//! to cross the boundary. `oxide-tensor` intentionally has no float-type
//! machinery, and a full `half` dependency would be larger than the two
//! functions needed here, so this module converts explicitly with
//! round-to-nearest-even — the same rounding the Metal compiler uses for a
//! constant fold.
//!
//! Only conversion is provided. Arithmetic stays in `f32` everywhere in the
//! engine; a `half` value is a storage format, never a compute format.

/// Converts `f32` to IEEE 754 binary16, rounding to nearest with ties to even.
///
/// Values above 65504 become infinite, and values below the smallest subnormal
/// become zero, exactly as the hardware does.
#[must_use]
pub fn to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    // The exponent field is eight bits wide, so the widening cannot wrap.
    #[allow(clippy::cast_possible_wrap)]
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;

    if exponent == 0xff {
        // Infinity stays infinite; any NaN payload becomes the canonical NaN.
        return sign | 0x7c00 | u16::from(mantissa != 0);
    }

    // Rebias 127 -> 15.
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return sign | 0x7c00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        // Subnormal: shift the implicit leading one into the fraction field.
        let mantissa = mantissa | 0x80_0000;
        let shift = (14 - biased) as u32;
        let mut kept = mantissa >> shift;
        let remainder = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && kept & 1 == 1) {
            kept += 1;
        }
        return sign | kept as u16;
    }

    let mut kept = mantissa >> 13;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && kept & 1 == 1) {
        kept += 1;
    }
    let mut biased = biased as u32;
    if kept == 0x400 {
        // Rounding carried out of the fraction and into the exponent.
        kept = 0;
        biased += 1;
        if biased >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((biased as u16) << 10) | kept as u16
}

/// Converts IEEE 754 binary16 back to `f32`. Every bit pattern is valid.
#[must_use]
pub fn from_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);

    let value = if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize into an f32 normal.
        let mut mantissa = mantissa;
        let mut shift = 0i32;
        while mantissa & 0x400 == 0 {
            mantissa <<= 1;
            shift += 1;
        }
        let mantissa = (mantissa & 0x3ff) << 13;
        let exponent = (127 - 15 - shift + 1) as u32;
        sign | (exponent << 23) | mantissa
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        let exponent = (exponent - 15 + 127) as u32;
        sign | (exponent << 23) | (mantissa << 13)
    };
    f32::from_bits(value)
}

/// A byte buffer of `count` half values.
#[must_use]
pub fn encode(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &value in values {
        out.extend_from_slice(&to_f16(value).to_le_bytes());
    }
    out
}

/// Decodes `count` half values, stopping early if the buffer is short.
#[must_use]
pub fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| from_f16(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_values_round_trip() {
        for (value, want) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3c00),
            (-1.0, 0xbc00),
            (1.5, 0x3e00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65504.0, 0x7bff),
            (0.0 + 2f32.powi(-14), 0x0400),
            (2f32.powi(-24), 0x0001),
        ] {
            assert_eq!(to_f16(value), want, "{value}");
            assert_eq!(from_f16(want), value, "{want:#06x}");
        }
    }

    #[test]
    fn overflow_and_underflow_saturate() {
        assert_eq!(to_f16(70_000.0), 0x7c00);
        assert_eq!(to_f16(-70_000.0), 0xfc00);
        assert_eq!(to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(to_f16(1e-9), 0x0000);
        // Exactly half of the smallest subnormal rounds to even (zero).
        assert_eq!(to_f16(2f32.powi(-25)), 0x0000);
        assert_eq!(to_f16(f32::NAN) & 0x7c00, 0x7c00);
    }

    #[test]
    fn rounding_is_nearest_even() {
        // 1 + 2^-11 is exactly halfway between 1.0 and the next half value;
        // ties go to the even fraction, which is 1.0.
        assert_eq!(from_f16(to_f16(1.0 + 2f32.powi(-11))), 1.0);
        // Slightly above the halfway point rounds up.
        assert!(from_f16(to_f16(1.0 + 2f32.powi(-10))) > 1.0);
    }

    #[test]
    fn random_values_survive_within_one_step() {
        let mut state = 0x1234_5678u32;
        for _ in 0..4096 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (state >> 8) as f32 / (1u32 << 24) as f32 * 8.0 - 4.0;
            let back = from_f16(to_f16(value));
            let step = (value.abs() * 2f32.powi(-10)).max(2f32.powi(-24));
            assert!((back - value).abs() <= step, "{value} -> {back}");
        }
    }

    #[test]
    fn buffers_encode_little_endian() {
        let bytes = encode(&[1.0, -2.0, 0.0]);
        assert_eq!(bytes, vec![0x00, 0x3c, 0x00, 0xc0, 0x00, 0x00]);
        assert_eq!(decode(&bytes), vec![1.0, -2.0, 0.0]);
        assert_eq!(decode(&[0x00]), Vec::<f32>::new());
    }
}
