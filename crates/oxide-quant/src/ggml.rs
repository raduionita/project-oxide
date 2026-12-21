//! GGML block formats used by GGUF checkpoints.
//!
//! Only formats that fit Apple GPU arithmetic are accepted here. Every decoder
//! is a CPU reference for the Metal path and for host row reads.

use std::fmt;

use thiserror::Error;

/// Why a GGML block or tensor could not be decoded.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum GgmlError {
    /// The GGUF tensor type is not in the supported set.
    #[error("unsupported GGUF tensor type {0}")]
    UnsupportedType(u32),
    /// A row is not a whole number of blocks.
    #[error("row width {cols} is not a multiple of {block} for {name}")]
    RowWidth {
        /// Stored type name.
        name: &'static str,
        /// Logical row width.
        cols: usize,
        /// Elements per block.
        block: usize,
    },
    /// The source byte range does not hold the requested rows.
    #[error("short {name} tensor: need {need} bytes, have {have}")]
    Short {
        /// Stored type name.
        name: &'static str,
        /// Required bytes.
        need: usize,
        /// Available bytes.
        have: usize,
    },
}

/// Supported GGUF tensor types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Iq4Nl,
    Iq4Xs,
}

const IQ4_NL_VALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

impl GgmlType {
    /// Look up a GGUF tensor type identifier.
    #[must_use]
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::Iq4Nl,
            23 => Self::Iq4Xs,
            30 => Self::BF16,
            _ => return None,
        })
    }

    /// GGUF tensor type identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
            Self::BF16 => 30,
        }
    }

    /// Name used in GGUF headers and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8_0 => "Q8_0",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq4Xs => "IQ4_XS",
        }
    }

    /// Elements per stored block.
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
        }
    }

    /// Bytes per stored block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Nl => 18,
            Self::Iq4Xs => 136,
        }
    }

    /// Supported type names in error messages.
    #[must_use]
    pub const fn supported_names() -> &'static str {
        "F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS"
    }

    /// Bytes one row of `cols` values occupies.
    ///
    /// # Errors
    /// Returns [`GgmlError::RowWidth`] when `cols` is not whole blocks.
    pub fn row_bytes(self, cols: usize) -> Result<usize, GgmlError> {
        if cols % self.block_elements() != 0 {
            return Err(GgmlError::RowWidth {
                name: self.name(),
                cols,
                block: self.block_elements(),
            });
        }
        Ok(cols / self.block_elements() * self.block_bytes())
    }

    /// Bytes a `rows x cols` tensor occupies.
    ///
    /// # Errors
    /// Returns [`GgmlError::RowWidth`] when a row is not whole blocks.
    pub fn tensor_bytes(self, rows: usize, cols: usize) -> Result<usize, GgmlError> {
        self.row_bytes(cols)?
            .checked_mul(rows)
            .ok_or(GgmlError::Short {
                name: self.name(),
                need: usize::MAX,
                have: 0,
            })
    }

    /// Decode one row of `cols` values into `out`.
    ///
    /// # Errors
    /// Returns an error for a partial row or a short source.
    pub fn decode_row(self, bytes: &[u8], cols: usize, out: &mut [f32]) -> Result<(), GgmlError> {
        let need = self.row_bytes(cols)?;
        if bytes.len() < need {
            return Err(GgmlError::Short {
                name: self.name(),
                need,
                have: bytes.len(),
            });
        }
        if out.len() < cols {
            return Err(GgmlError::Short {
                name: self.name(),
                need: cols * 4,
                have: out.len() * 4,
            });
        }
        let block_elements = self.block_elements();
        let block_bytes = self.block_bytes();
        for (block, chunk) in bytes[..need].chunks_exact(block_bytes).enumerate() {
            decode_block(
                self,
                chunk,
                &mut out[block * block_elements..][..block_elements],
            );
        }
        Ok(())
    }

    /// Decode `rows` rows into row-major f32 values.
    ///
    /// # Errors
    /// Returns an error for a partial row or a short source.
    pub fn dequantize(self, bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, GgmlError> {
        let row_bytes = self.row_bytes(cols)?;
        let need = row_bytes.checked_mul(rows).ok_or(GgmlError::Short {
            name: self.name(),
            need: usize::MAX,
            have: bytes.len(),
        })?;
        if bytes.len() < need {
            return Err(GgmlError::Short {
                name: self.name(),
                need,
                have: bytes.len(),
            });
        }
        let mut out = vec![0.0; rows * cols];
        for row in 0..rows {
            let src = &bytes[row * row_bytes..(row + 1) * row_bytes];
            self.decode_row(src, cols, &mut out[row * cols..(row + 1) * cols])?;
        }
        Ok(out)
    }

    /// Dot product of one stored row with a dense input vector.
    ///
    /// # Errors
    /// Returns an error for a short row or mismatched input.
    pub fn dot_row(self, bytes: &[u8], cols: usize, x: &[f32]) -> Result<f32, GgmlError> {
        if x.len() < cols {
            return Err(GgmlError::Short {
                name: self.name(),
                need: cols * 4,
                have: x.len() * 4,
            });
        }
        let mut row = vec![0.0; cols];
        self.decode_row(bytes, cols, &mut row)?;
        Ok(row.iter().zip(&x[..cols]).map(|(w, v)| w * v).sum())
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

fn f16_value(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from(bits & 0x7c00);
    let frac = u32::from(bits & 0x03ff);
    let out = match (exp, frac) {
        (0, 0) => sign,
        (0, frac) => {
            let mut exp = 127 - 14;
            let mut frac = frac;
            while frac & 0x0400 == 0 {
                frac <<= 1;
                exp -= 1;
            }
            frac &= 0x03ff;
            sign | (exp << 23) | (frac << 13)
        }
        (0x7c00, frac) => sign | 0x7f80_0000 | (frac << 13),
        (exp, frac) => sign | ((exp >> 10) + 112) << 23 | (frac << 13),
    };
    f32::from_bits(out)
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn f16_at(bytes: &[u8], at: usize) -> f32 {
    f16_value(u16_at(bytes, at))
}

fn bf16_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(u32::from(u16_at(bytes, at)) << 16)
}

fn k_scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        let scale = (scales[group + 4] & 0x0f) | ((scales[group - 4] >> 6) << 4);
        let min = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        (scale, min)
    }
}

fn decode_block(kind: GgmlType, block: &[u8], out: &mut [f32]) {
    match kind {
        GgmlType::F32 => {
            for (index, value) in out.iter_mut().enumerate() {
                let at = index * 4;
                *value =
                    f32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
            }
        }
        GgmlType::F16 => {
            for (index, value) in out.iter_mut().enumerate() {
                *value = f16_at(block, index * 2);
            }
        }
        GgmlType::BF16 => {
            for (index, value) in out.iter_mut().enumerate() {
                *value = bf16_at(block, index * 2);
            }
        }
        GgmlType::Q8_0 => {
            let d = f16_at(block, 0);
            for (index, value) in out.iter_mut().enumerate() {
                *value = d * f32::from(block[2 + index] as i8);
            }
        }
        GgmlType::Q4_0 => {
            let d = f16_at(block, 0);
            for (index, value) in out.iter_mut().enumerate() {
                let q = (block[2 + index % 16] >> (4 * (index / 16))) & 0x0f;
                *value = d * (f32::from(q) - 8.0);
            }
        }
        GgmlType::Iq4Nl => {
            let d = f16_at(block, 0);
            for (index, value) in out.iter_mut().enumerate() {
                let q = (block[2 + index % 16] >> (4 * (index / 16))) & 0x0f;
                *value = d * IQ4_NL_VALUES[usize::from(q)];
            }
        }
        GgmlType::Q4K => {
            let d = f16_at(block, 0);
            let dmin = f16_at(block, 2);
            let scales = &block[4..16];
            for (index, value) in out.iter_mut().enumerate() {
                let group = index / 32;
                let lane = index % 32;
                let (scale, min) = k_scale_min(scales, group);
                let q = (block[16 + (group / 2) * 32 + lane] >> ((group % 2) * 4)) & 0x0f;
                *value = d * f32::from(scale) * f32::from(q) - dmin * f32::from(min);
            }
        }
        GgmlType::Q5K => {
            let d = f16_at(block, 0);
            let dmin = f16_at(block, 2);
            let scales = &block[4..16];
            for (index, value) in out.iter_mut().enumerate() {
                let group = index / 32;
                let lane = index % 32;
                let (scale, min) = k_scale_min(scales, group);
                let high = (block[16 + lane] >> group) & 1;
                let q = ((block[48 + (group / 2) * 32 + lane] >> ((group % 2) * 4)) & 0x0f)
                    | (high << 4);
                *value = d * f32::from(scale) * f32::from(q) - dmin * f32::from(min);
            }
        }
        GgmlType::Q6K => {
            let d = f16_at(block, 208);
            for (index, value) in out.iter_mut().enumerate() {
                let half = index / 128;
                let rest = index % 128;
                let quarter = rest / 32;
                let pos = rest % 32;
                let low =
                    (block[half * 64 + (quarter & 1) * 32 + pos] >> ((quarter >> 1) * 4)) & 0x0f;
                let high = (block[128 + half * 32 + pos] >> (2 * quarter)) & 3;
                let scale = block[192 + half * 8 + 2 * quarter + pos / 16] as i8;
                let q = i32::from(low | (high << 4)) - 32;
                *value = d * f32::from(scale) * q as f32;
            }
        }
        GgmlType::Iq4Xs => {
            let d = f16_at(block, 0);
            let scales_h = u16_at(block, 2);
            for (index, value) in out.iter_mut().enumerate() {
                let group = index / 32;
                let lane = index % 32;
                let low = (block[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
                let high = ((scales_h >> (2 * group)) & 3) as u8;
                let scale = i32::from(low | (high << 4)) - 32;
                let q = (block[8 + 16 * group + lane % 16] >> (4 * (lane / 16))) & 0x0f;
                *value = d * scale as f32 * IQ4_NL_VALUES[usize::from(q)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_ids_round_trip() {
        for kind in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Q8_0,
            GgmlType::Iq4Nl,
            GgmlType::Iq4Xs,
        ] {
            assert_eq!(GgmlType::from_id(kind.id()), Some(kind));
            assert_eq!(
                kind.row_bytes(kind.block_elements()).unwrap(),
                kind.block_bytes()
            );
        }
    }

    #[test]
    fn q8_block_matches_hand_decode() {
        let mut block = Vec::new();
        block.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0 in f16
        for value in -4i8..=4 {
            block.push(value as u8);
        }
        for _ in 9..32 {
            block.push(0);
        }
        let values = GgmlType::Q8_0.dequantize(&block, 1, 32).unwrap();
        assert_eq!(values[0], -4.0);
        assert_eq!(values[4], 0.0);
        assert_eq!(values[8], 4.0);
    }

    #[test]
    fn float_blocks_decode() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.0f32).to_le_bytes());
        assert_eq!(
            GgmlType::F32.dequantize(&bytes, 1, 2).unwrap(),
            vec![1.5, -2.0]
        );
        let mut bf = Vec::new();
        bf.extend_from_slice(&0x3fc0u16.to_le_bytes());
        assert_eq!(GgmlType::BF16.dequantize(&bf, 1, 1).unwrap(), vec![1.5]);
    }

    #[test]
    fn partial_rows_are_refused() {
        let err = GgmlType::Q4K.row_bytes(200).unwrap_err();
        assert!(matches!(err, GgmlError::RowWidth { .. }));
    }
}
