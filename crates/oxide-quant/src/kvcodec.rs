//! KV-cache codecs.
//!
//! A codec owns one token's K or V vector — `kv_heads × head_dim` values — and
//! turns it into bytes. Tokens are stored **token-major**, so a context is a
//! contiguous byte range and two contexts concatenate by memcpy. That is the
//! layout the paged KV planes want: page `p` is `64 × token_bytes` and a prefix
//! share is a shared byte range.
//!
//! Four families are here:
//!
//! - [`AffineKv`]: block affine at 4 or 8 bits, the same packing as
//!   [`crate::affine`]. Cheap, no transform, and the fallback that always works.
//! - [`Int8Kv`]: one signed scale per head. Near-lossless for K, where the
//!   distribution is close to Gaussian around zero.
//! - [`TurboKv`] (`Mse`/`Prod`/`Split`): a deterministic Walsh–Hadamard
//!   rotation followed by a scalar quantizer. Rotating equalizes coordinate
//!   variance, which is what makes scalar quantization competitive at low bits.
//! - [`TurboKv`] with [`TurboVariant::Polar`]/[`TurboVariant::PolarProd`]: the
//!   rotated vector is re-expressed as `(radius, angle)` pairs, so a coarse
//!   radius code does not throw away directional information.
//!
//! The transform has a fixed, data-independent ordering: no randomness, no
//! pivots, so encode-decode is reproducible bit for bit across runs and hosts.
//! Quantizing one head never reads another, which is what lets a tile be
//! decoded on its own inside an attention kernel.

use std::f32::consts::PI;
use std::fmt;

use crate::affine::{QuantError, values_per_word};

/// Why a codec operation failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvCodecError {
    /// The codec's own arithmetic rejected the tensor.
    #[error(transparent)]
    Quant(#[from] QuantError),

    /// `out` or `bytes` has the wrong length for the geometry.
    #[error("{what}: expected {expected}, got {actual}")]
    Shape {
        /// Which slice.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },

    /// The codec needs a power-of-two head dimension for its transform.
    #[error("head_dim {0} is not a power of two")]
    PowerOfTwo(usize),

    /// Two streams cannot be concatenated.
    #[error("cannot concatenate {other} onto {mine}")]
    Mismatch {
        /// The stream being appended to.
        mine: String,
        /// The stream being appended.
        other: String,
    },
}

/// Result alias for codecs.
pub type Result<T> = std::result::Result<T, KvCodecError>;

/// One KV-cache encoding.
///
/// `encode_tile`/`decode_tile` are the primitives; the whole-token methods loop
/// over heads, so a codec only has to get one head right.
pub trait KvCodec: fmt::Debug + Send + Sync {
    /// Stable name, used in reports and to refuse mismatched concatenation.
    fn name(&self) -> &'static str;

    /// Bytes one head's `head_dim` values occupy.
    fn tile_bytes(&self, head_dim: usize) -> usize;

    /// Encodes one head's values.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] for a wrong-length slice and
    /// [`KvCodecError::PowerOfTwo`] when the codec transforms a head dimension
    /// that is not a power of two.
    fn encode_tile(&self, values: &[f32], out: &mut [u8]) -> Result<()>;

    /// Decodes one head's values.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] for a wrong-length slice.
    fn decode_tile(&self, bytes: &[u8], out: &mut [f32]) -> Result<()>;

    /// Bytes one token (`kv_heads × head_dim`) occupies.
    fn token_bytes(&self, kv_heads: usize, head_dim: usize) -> usize {
        kv_heads * self.tile_bytes(head_dim)
    }

    /// Encodes a token-major vector of `kv_heads × head_dim` values.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] when `values.len()` is not a multiple of
    /// `head_dim` or `out` is not `values.len() / head_dim` tiles long.
    fn encode(&self, values: &[f32], head_dim: usize, out: &mut [u8]) -> Result<()> {
        encode_heads(self, values, head_dim, out)
    }

    /// Decodes a token-major byte range into `kv_heads × head_dim` values.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] when the slices disagree.
    fn decode(&self, bytes: &[u8], head_dim: usize, out: &mut [f32]) -> Result<()> {
        decode_heads(self, bytes, head_dim, out)
    }

    /// Encodes `tokens` token-major vectors in one call.
    ///
    /// This is the prefill path: a scheduler hands over a whole prompt's K or V
    /// rows and the codec writes them back to back, so nothing in the caller has
    /// to compute per-token byte offsets. Each token is still encoded
    /// independently, which is what keeps a page a self-contained byte range.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] when `tokens` is zero, `values` does not
    /// divide evenly into `tokens` whole head vectors, or `out` is not one
    /// token's worth of bytes per token.
    fn batch(&self, values: &[f32], tokens: usize, head_dim: usize, out: &mut [u8]) -> Result<()> {
        if tokens == 0 || head_dim == 0 || values.len() % tokens != 0 {
            return Err(KvCodecError::Shape {
                what: "batch values",
                expected: tokens.max(1) * head_dim.max(1),
                actual: values.len(),
            });
        }
        let per_token = values.len() / tokens;
        if per_token % head_dim != 0 {
            return Err(KvCodecError::Shape {
                what: "batch values",
                expected: per_token.div_ceil(head_dim) * head_dim,
                actual: values.len(),
            });
        }
        let heads = per_token / head_dim;
        let tile = self.token_bytes(heads, head_dim);
        if out.len() != tokens * tile {
            return Err(KvCodecError::Shape {
                what: "batch output",
                expected: tokens * tile,
                actual: out.len(),
            });
        }
        for token in 0..tokens {
            self.encode(
                &values[token * per_token..(token + 1) * per_token],
                head_dim,
                &mut out[token * tile..(token + 1) * tile],
            )?;
        }
        Ok(())
    }
}

/// Splits a token-major vector into per-head tiles and encodes each.
fn encode_heads<C: KvCodec + ?Sized>(
    codec: &C,
    values: &[f32],
    head_dim: usize,
    out: &mut [u8],
) -> Result<()> {
    if head_dim == 0 || values.len() % head_dim != 0 {
        return Err(KvCodecError::Shape {
            what: "encode values",
            expected: head_dim.max(1),
            actual: values.len(),
        });
    }
    let heads = values.len() / head_dim;
    let tile = codec.tile_bytes(head_dim);
    if out.len() != heads * tile {
        return Err(KvCodecError::Shape {
            what: "encode output",
            expected: heads * tile,
            actual: out.len(),
        });
    }
    for head in 0..heads {
        let values = &values[head * head_dim..(head + 1) * head_dim];
        let out = &mut out[head * tile..(head + 1) * tile];
        codec.encode_tile(values, out)?;
    }
    Ok(())
}

/// Decodes per-head tiles back into a token-major vector.
fn decode_heads<C: KvCodec + ?Sized>(
    codec: &C,
    bytes: &[u8],
    head_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    if head_dim == 0 || out.len() % head_dim != 0 {
        return Err(KvCodecError::Shape {
            what: "decode output",
            expected: head_dim.max(1),
            actual: out.len(),
        });
    }
    let heads = out.len() / head_dim;
    let tile = codec.tile_bytes(head_dim);
    if bytes.len() != heads * tile {
        return Err(KvCodecError::Shape {
            what: "decode input",
            expected: heads * tile,
            actual: bytes.len(),
        });
    }
    for head in 0..heads {
        let bytes = &bytes[head * tile..(head + 1) * tile];
        let out = &mut out[head * head_dim..(head + 1) * head_dim];
        codec.decode_tile(bytes, out)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared packing
// ---------------------------------------------------------------------------

fn code_words(count: usize, bits: u8) -> usize {
    count.div_ceil(values_per_word(bits).unwrap_or(1))
}

/// Stores `code` at logical `index`. The caller guarantees `code < 2^bits`.
fn put_code(words: &mut [u32], index: usize, bits: u8, code: u32) {
    let per_word = values_per_word(bits).unwrap_or(1);
    let slot = index % per_word;
    words[index / per_word] |= code << (slot * usize::from(bits));
}

/// Reads the code at logical `index`.
fn get_code(words: &[u32], index: usize, bits: u8) -> u32 {
    let per_word = values_per_word(bits).unwrap_or(1);
    let mask = (1u32 << bits) - 1;
    let slot = index % per_word;
    (words[index / per_word] >> (slot * usize::from(bits))) & mask
}

fn write_words(words: &[u32], out: &mut [u8]) {
    for (slot, word) in out.chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

fn read_words(bytes: &[u8], count: usize) -> Vec<u32> {
    bytes[..count * 4]
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4 bytes")))
        .collect()
}

/// Quantizes one group of values onto `levels` uniformly spaced codes.
fn quantize_group(values: &[f32], levels: f32, codes: &mut [u32], bits: u8, base: usize) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &value in values {
        min = min.min(value);
        max = max.max(value);
    }
    let scale = (max - min) / levels;
    let origin = min;
    for (offset, &value) in values.iter().enumerate() {
        let code = if scale > 0.0 {
            ((value - origin) / scale).round().clamp(0.0, levels) as u32
        } else {
            0
        };
        put_code(codes, base + offset, bits, code);
    }
}

// ---------------------------------------------------------------------------
// Affine KV
// ---------------------------------------------------------------------------

/// Block affine KV at 4 or 8 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineKv {
    /// Bit width (4 or 8).
    pub bits: u8,
    /// Values per scale/bias group; must divide `head_dim`.
    pub group: usize,
}

impl AffineKv {
    /// Builds a scheme, rejecting widths other than 4 and 8.
    ///
    /// # Errors
    /// Returns [`QuantError::Config`] for an unsupported width, a zero group,
    /// or a group that is not word-aligned.
    pub fn new(bits: u8, group: usize) -> std::result::Result<Self, QuantError> {
        if bits != 4 && bits != 8 {
            return Err(QuantError::Config(format!(
                "KV affine is 4 or 8 bits, not {bits}"
            )));
        }
        if group == 0 {
            return Err(QuantError::Config("group must be non-zero".into()));
        }
        if group % values_per_word(bits).unwrap_or(1) != 0 {
            return Err(QuantError::Config(format!(
                "{bits}-bit group {group} is not word-aligned"
            )));
        }
        Ok(Self { bits, group })
    }

    fn groups(&self, head_dim: usize) -> usize {
        head_dim.div_ceil(self.group)
    }

    fn levels(&self) -> f32 {
        ((1u32 << self.bits) - 1) as f32
    }
}

impl KvCodec for AffineKv {
    fn name(&self) -> &'static str {
        match self.bits {
            4 => "affine4",
            _ => "affine8",
        }
    }

    fn tile_bytes(&self, head_dim: usize) -> usize {
        code_words(head_dim, self.bits) * 4 + self.groups(head_dim) * 8
    }

    fn encode_tile(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        if out.len() != self.tile_bytes(values.len()) {
            return Err(KvCodecError::Shape {
                what: "affine tile",
                expected: self.tile_bytes(values.len()),
                actual: out.len(),
            });
        }
        let words = code_words(values.len(), self.bits);
        let groups = self.groups(values.len());
        let mut codes = vec![0u32; words];
        for (group, chunk) in values.chunks(self.group).enumerate() {
            quantize_group(
                chunk,
                self.levels(),
                &mut codes,
                self.bits,
                group * self.group,
            );
        }
        write_words(&codes, &mut out[..words * 4]);
        let mut offset = words * 4;
        for (group, chunk) in values.chunks(self.group).enumerate() {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &value in chunk {
                min = min.min(value);
                max = max.max(value);
            }
            debug_assert!(group < groups);
            out[offset..offset + 4].copy_from_slice(&((max - min) / self.levels()).to_le_bytes());
            out[offset + 4..offset + 8].copy_from_slice(&min.to_le_bytes());
            offset += 8;
        }
        Ok(())
    }

    fn decode_tile(&self, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        if bytes.len() != self.tile_bytes(out.len()) {
            return Err(KvCodecError::Shape {
                what: "affine tile",
                expected: self.tile_bytes(out.len()),
                actual: bytes.len(),
            });
        }
        let words = code_words(out.len(), self.bits);
        let codes = read_words(bytes, words);
        let mut offset = words * 4;
        for (group, chunk) in out.chunks_mut(self.group).enumerate() {
            let scale = f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"));
            let bias =
                f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().expect("4 bytes"));
            offset += 8;
            for (slot, value) in chunk.iter_mut().enumerate() {
                let index = group * self.group + slot;
                *value = get_code(&codes, index, self.bits) as f32 * scale + bias;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// INT8 KV
// ---------------------------------------------------------------------------

/// One signed scale per head, `i8` codes.
///
/// Queries stay `f32` (or `bf16` on the GPU); only the cache is narrowed, so
/// attention mixes full-precision queries against 8-bit keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Int8Kv;

impl KvCodec for Int8Kv {
    fn name(&self) -> &'static str {
        "int8"
    }

    fn tile_bytes(&self, head_dim: usize) -> usize {
        head_dim + 4
    }

    fn encode_tile(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        if out.len() != values.len() + 4 {
            return Err(KvCodecError::Shape {
                what: "int8 tile",
                expected: values.len() + 4,
                actual: out.len(),
            });
        }
        let peak = values
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };
        out[..4].copy_from_slice(&scale.to_le_bytes());
        for (slot, &value) in out[4..].iter_mut().zip(values) {
            let code = (value / scale).round().clamp(-127.0, 127.0) as i8;
            *slot = code as u8;
        }
        Ok(())
    }

    fn decode_tile(&self, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        if bytes.len() != out.len() + 4 {
            return Err(KvCodecError::Shape {
                what: "int8 tile",
                expected: out.len() + 4,
                actual: bytes.len(),
            });
        }
        let scale = f32::from_le_bytes(bytes[..4].try_into().expect("4 bytes"));
        for (slot, &code) in out.iter_mut().zip(&bytes[4..]) {
            *slot = f32::from(i8::from_ne_bytes([code])) * scale;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TurboQuant family
// ---------------------------------------------------------------------------

/// Which shape the rotated vector is quantized in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboVariant {
    /// One scale for the whole head.
    Mse,
    /// One scale per sub-vector of `sub` values (product quantization).
    Prod,
    /// One scale per half of the head.
    Split,
    /// Radius/angle pairs over the rotated vector.
    Polar,
    /// Radius/angle pairs with the radii product-quantized.
    PolarProd,
}

/// A rotated scalar quantizer for the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurboKv {
    /// Bits per scalar code (2, 4 or 8).
    pub bits: u8,
    /// Sub-vector length for `Prod` and `PolarProd`; ignored otherwise.
    pub sub: usize,
    /// Which family member.
    pub variant: TurboVariant,
}

impl TurboKv {
    /// Validates a variant.
    ///
    /// # Errors
    /// Returns [`QuantError::Bits`] for a width other than 2, 4 or 8, and
    /// [`QuantError::Config`] for a zero sub-vector or one that is not a
    /// multiple of the packing width.
    pub fn new(
        bits: u8,
        sub: usize,
        variant: TurboVariant,
    ) -> std::result::Result<Self, QuantError> {
        if !matches!(bits, 2 | 4 | 8) {
            return Err(QuantError::Bits(bits));
        }
        if matches!(variant, TurboVariant::Prod | TurboVariant::PolarProd) {
            if sub == 0 {
                return Err(QuantError::Config(
                    "product quantization needs a non-zero sub-vector".into(),
                ));
            }
            let width = values_per_word(bits).unwrap_or(1);
            if sub % width != 0 {
                return Err(QuantError::Config(format!(
                    "sub-vector {sub} is not a multiple of {width}"
                )));
            }
        }
        Ok(Self { bits, sub, variant })
    }

    /// Logical values per scale group at a given head dimension.
    fn group_len(&self, head_dim: usize) -> usize {
        match self.variant {
            TurboVariant::Mse | TurboVariant::Polar => head_dim.max(1),
            TurboVariant::Split => (head_dim / 2).max(1),
            TurboVariant::Prod | TurboVariant::PolarProd => self.sub.max(1),
        }
    }

    fn is_polar(&self) -> bool {
        matches!(self.variant, TurboVariant::Polar | TurboVariant::PolarProd)
    }

    fn levels(&self) -> f32 {
        ((1u32 << self.bits) - 1) as f32
    }
}

/// Normalized Walsh–Hadamard transform. Its own inverse: `W·W = I`.
fn rotate(values: &mut [f32]) -> Result<()> {
    let n = values.len();
    if n == 0 || n & (n - 1) != 0 {
        return Err(KvCodecError::PowerOfTwo(n));
    }
    let mut half = 1;
    while half < n {
        let mut start = 0;
        while start < n {
            for i in start..start + half {
                let a = values[i];
                let b = values[i + half];
                values[i] = a + b;
                values[i + half] = a - b;
            }
            start += half * 2;
        }
        half *= 2;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for value in values.iter_mut() {
        *value *= norm;
    }
    Ok(())
}

impl KvCodec for TurboKv {
    fn name(&self) -> &'static str {
        match self.variant {
            TurboVariant::Mse => "turbo-mse",
            TurboVariant::Prod => "turbo-prod",
            TurboVariant::Split => "turbo-split",
            TurboVariant::Polar => "turbo-polar",
            TurboVariant::PolarProd => "turbo-polarprod",
        }
    }

    fn tile_bytes(&self, head_dim: usize) -> usize {
        let group = self.group_len(head_dim);
        let groups = head_dim.div_ceil(group);
        if self.is_polar() {
            let pairs = head_dim / 2;
            code_words(pairs, self.bits) * 4 + pairs * 2 + groups * 8
        } else {
            code_words(head_dim, self.bits) * 4 + groups * 8
        }
    }

    fn encode_tile(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        if out.len() != self.tile_bytes(values.len()) {
            return Err(KvCodecError::Shape {
                what: "turbo tile",
                expected: self.tile_bytes(values.len()),
                actual: out.len(),
            });
        }
        let mut rotated = values.to_vec();
        rotate(&mut rotated)?;
        if self.is_polar() {
            self.encode_polar(&rotated, out);
        } else {
            self.encode_scalar(&rotated, out);
        }
        Ok(())
    }

    fn decode_tile(&self, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        if bytes.len() != self.tile_bytes(out.len()) {
            return Err(KvCodecError::Shape {
                what: "turbo tile",
                expected: self.tile_bytes(out.len()),
                actual: bytes.len(),
            });
        }
        if self.is_polar() {
            self.decode_polar(bytes, out);
        } else {
            self.decode_scalar(bytes, out);
        }
        rotate(out)
    }
}

impl TurboKv {
    fn group_of(&self, head_dim: usize) -> usize {
        self.group_len(head_dim).max(1)
    }

    fn encode_scalar(&self, rotated: &[f32], out: &mut [u8]) {
        let head_dim = rotated.len();
        let group = self.group_of(head_dim);
        let groups = head_dim.div_ceil(group);
        let words = code_words(head_dim, self.bits);
        let mut codes = vec![0u32; words];
        let mut offset = words * 4;
        for (index, chunk) in rotated.chunks(group).enumerate() {
            quantize_group(chunk, self.levels(), &mut codes, self.bits, index * group);
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &value in chunk {
                min = min.min(value);
                max = max.max(value);
            }
            out[offset..offset + 4].copy_from_slice(&((max - min) / self.levels()).to_le_bytes());
            out[offset + 4..offset + 8].copy_from_slice(&min.to_le_bytes());
            offset += 8;
        }
        debug_assert_eq!(offset, words * 4 + groups * 8);
        write_words(&codes, &mut out[..words * 4]);
    }

    fn decode_scalar(&self, bytes: &[u8], out: &mut [f32]) {
        let head_dim = out.len();
        let group = self.group_of(head_dim);
        let words = code_words(head_dim, self.bits);
        let codes = read_words(bytes, words);
        let mut offset = words * 4;
        for (index, chunk) in out.chunks_mut(group).enumerate() {
            let scale = f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"));
            let bias =
                f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().expect("4 bytes"));
            offset += 8;
            for (slot, value) in chunk.iter_mut().enumerate() {
                let code = get_code(&codes, index * group + slot, self.bits);
                *value = code as f32 * scale + bias;
            }
        }
    }

    fn encode_polar(&self, rotated: &[f32], out: &mut [u8]) {
        let pairs = rotated.len() / 2;
        let group = (self.group_of(rotated.len()) / 2).max(1);
        let groups = pairs.div_ceil(group);
        let words = code_words(pairs, self.bits);
        let radius_words = words * 4;

        let mut radii = Vec::with_capacity(pairs);
        let mut codes = vec![0u32; words];
        for index in 0..pairs {
            let x = rotated[2 * index];
            let y = rotated[2 * index + 1];
            radii.push(x.hypot(y));
            let angle = y.atan2(x);
            let code =
                (((angle + PI) / (2.0 * PI)).clamp(0.0, 0.999_999_9) * 65_536.0).round() as u16;
            out[radius_words + index * 2..radius_words + index * 2 + 2]
                .copy_from_slice(&code.to_le_bytes());
        }
        // Radii are non-negative; quantize them grouping the pairs.
        let mut offset = radius_words + pairs * 2;
        for (index, chunk) in radii.chunks(group).enumerate() {
            quantize_group(chunk, self.levels(), &mut codes, self.bits, index * group);
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &value in chunk {
                min = min.min(value);
                max = max.max(value);
            }
            out[offset..offset + 4].copy_from_slice(&((max - min) / self.levels()).to_le_bytes());
            out[offset + 4..offset + 8].copy_from_slice(&min.to_le_bytes());
            offset += 8;
        }
        debug_assert_eq!(offset, self.tile_bytes(rotated.len()));
        debug_assert!(groups * 8 + radius_words + pairs * 2 <= out.len());
        write_words(&codes, &mut out[..radius_words]);
    }

    fn decode_polar(&self, bytes: &[u8], out: &mut [f32]) {
        let pairs = out.len() / 2;
        let group = (self.group_of(out.len()) / 2).max(1);
        let radius_words = code_words(pairs, self.bits) * 4;
        let codes = read_words(bytes, radius_words / 4);
        let mut offset = radius_words + pairs * 2;
        let mut radii = vec![0.0f32; pairs];
        for (index, chunk) in radii.chunks_mut(group).enumerate() {
            let scale = f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"));
            let bias =
                f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().expect("4 bytes"));
            offset += 8;
            for (slot, value) in chunk.iter_mut().enumerate() {
                let code = get_code(&codes, index * group + slot, self.bits);
                *value = code as f32 * scale + bias;
            }
        }
        for index in 0..pairs {
            let code = u16::from_le_bytes(
                bytes[radius_words + index * 2..radius_words + index * 2 + 2]
                    .try_into()
                    .expect("2 bytes"),
            );
            let angle = (f32::from(code) + 0.5) / 65_536.0 * (2.0 * PI) - PI;
            let (sin, cos) = angle.sin_cos();
            out[2 * index] = radii[index] * cos;
            out[2 * index + 1] = radii[index] * sin;
        }
    }
}

// ---------------------------------------------------------------------------
// Token-major stream
// ---------------------------------------------------------------------------

/// A token-major run of encoded KV vectors.
///
/// This is the host mirror of a GPU plane: `slice` yields the exact bytes a page
/// holds, and `concat` is the prefix-sharing operation. It carries no paging or
/// refcounts — [`crate::vanilla`]/[`oxide_engine`] own those — so it stays a
/// simple, testable byte container.
pub struct KvStream {
    codec: Box<dyn KvCodec>,
    kv_heads: usize,
    head_dim: usize,
    token_bytes: usize,
    data: Vec<u8>,
}

impl fmt::Debug for KvStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `data` is printed as a length: a 128K-token stream is hundreds of
        // megabytes and a `Debug` impl must not dump it.
        f.debug_struct("KvStream")
            .field("codec", &self.codec.name())
            .field("kv_heads", &self.kv_heads)
            .field("head_dim", &self.head_dim)
            .field("token_bytes", &self.token_bytes)
            .field("tokens", &self.tokens())
            .field("data", &format_args!("{} bytes", self.data.len()))
            .finish()
    }
}

impl KvStream {
    /// Creates an empty stream for a geometry.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] when the geometry is degenerate.
    pub fn new(codec: Box<dyn KvCodec>, kv_heads: usize, head_dim: usize) -> Result<Self> {
        if kv_heads == 0 || head_dim == 0 {
            return Err(KvCodecError::Shape {
                what: "kv geometry",
                expected: 1,
                actual: 0,
            });
        }
        let token_bytes = codec.token_bytes(kv_heads, head_dim);
        Ok(Self {
            codec,
            kv_heads,
            head_dim,
            token_bytes,
            data: Vec::new(),
        })
    }

    /// The codec in use.
    #[must_use]
    pub fn codec(&self) -> &dyn KvCodec {
        self.codec.as_ref()
    }

    /// Heads per token.
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Width of one head.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Stored bytes per token.
    #[must_use]
    pub fn token_bytes(&self) -> usize {
        self.token_bytes
    }

    /// Tokens stored.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.data.len() / self.token_bytes
    }

    /// Bytes stored.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Reserves room for `tokens` more tokens.
    pub fn reserve(&mut self, tokens: usize) {
        self.data.reserve(tokens * self.token_bytes);
    }

    /// Drops every token, keeping the allocation.
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Encodes and appends one token.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] unless `values` is `kv_heads × head_dim`.
    pub fn push(&mut self, values: &[f32]) -> Result<()> {
        if values.len() != self.kv_heads * self.head_dim {
            return Err(KvCodecError::Shape {
                what: "token values",
                expected: self.kv_heads * self.head_dim,
                actual: values.len(),
            });
        }
        let start = self.data.len();
        self.data.resize(start + self.token_bytes, 0);
        self.codec
            .encode(values, self.head_dim, &mut self.data[start..])
    }

    /// Encodes and appends `tokens` token-major vectors in one call.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] unless `values` is
    /// `tokens × kv_heads × head_dim`.
    pub fn push_batch(&mut self, values: &[f32], tokens: usize) -> Result<()> {
        let expected = tokens * self.kv_heads * self.head_dim;
        if tokens == 0 || values.len() != expected {
            return Err(KvCodecError::Shape {
                what: "batch token values",
                expected,
                actual: values.len(),
            });
        }
        let start = self.data.len();
        self.data.resize(start + tokens * self.token_bytes, 0);
        self.codec
            .batch(values, tokens, self.head_dim, &mut self.data[start..])
    }

    /// Decodes one token into `out`.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Shape`] when the token is missing or `out` is
    /// not `kv_heads × head_dim`.
    pub fn decode_token(&self, token: usize, out: &mut [f32]) -> Result<()> {
        let bytes = self.slice(token, token + 1).ok_or(KvCodecError::Shape {
            what: "token index",
            expected: self.tokens(),
            actual: token,
        })?;
        self.codec.decode(bytes, self.head_dim, out)
    }

    /// Raw bytes for tokens `[start, end)`, which is exactly what a page slice
    /// covers.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Option<&[u8]> {
        if start > end || end > self.tokens() {
            return None;
        }
        Some(&self.data[start * self.token_bytes..end * self.token_bytes])
    }

    /// Appends another stream's tokens.
    ///
    /// # Errors
    /// Returns [`KvCodecError::Mismatch`] when the codec or geometry differs.
    pub fn concat(&mut self, other: &Self) -> Result<()> {
        if self.codec.name() != other.codec.name()
            || self.kv_heads != other.kv_heads
            || self.head_dim != other.head_dim
        {
            return Err(KvCodecError::Mismatch {
                mine: format!(
                    "{} {}h×{}d",
                    self.codec.name(),
                    self.kv_heads,
                    self.head_dim
                ),
                other: format!(
                    "{} {}h×{}d",
                    other.codec.name(),
                    other.kv_heads,
                    other.head_dim
                ),
            });
        }
        self.data.extend_from_slice(&other.data);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(seed: u32, count: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Roughly Gaussian: sum of three uniforms.
                let mut value = 0.0f32;
                for _ in 0..3 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    value += (state >> 8) as f32 / (1u32 << 24) as f32;
                }
                (value / 3.0 - 0.5) * 4.0
            })
            .collect()
    }

    fn round_trip(codec: &dyn KvCodec, values: &[f32], head_dim: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; codec.token_bytes(values.len() / head_dim, head_dim)];
        codec.encode(values, head_dim, &mut bytes).expect("encode");
        let mut out = vec![0.0f32; values.len()];
        codec.decode(&bytes, head_dim, &mut out).expect("decode");
        out
    }

    fn mean_relative_error(want: &[f32], got: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        let mut scale = 0.0f32;
        for (want, got) in want.iter().zip(got) {
            sum += (want - got).abs();
            scale += want.abs();
        }
        if scale == 0.0 {
            return if sum == 0.0 { 0.0 } else { f32::INFINITY };
        }
        sum / scale
    }

    #[test]
    fn every_codec_round_trips_close_enough() {
        // head_dim 64 is a power of two and a multiple of every packing width.
        let (heads, head_dim) = (2usize, 64usize);
        let values = sample(11, heads * head_dim);
        let cases: Vec<(Box<dyn KvCodec>, f32)> = vec![
            (Box::new(AffineKv::new(4, 64).unwrap()), 0.20),
            (Box::new(AffineKv::new(8, 64).unwrap()), 0.02),
            (Box::new(Int8Kv), 0.02),
            (
                Box::new(TurboKv::new(8, 0, TurboVariant::Mse).unwrap()),
                0.02,
            ),
            (
                Box::new(TurboKv::new(4, 0, TurboVariant::Mse).unwrap()),
                0.40,
            ),
            (
                Box::new(TurboKv::new(4, 16, TurboVariant::Prod).unwrap()),
                0.40,
            ),
            (
                Box::new(TurboKv::new(4, 0, TurboVariant::Split).unwrap()),
                0.45,
            ),
            (
                Box::new(TurboKv::new(4, 0, TurboVariant::Polar).unwrap()),
                0.45,
            ),
            (
                Box::new(TurboKv::new(4, 32, TurboVariant::PolarProd).unwrap()),
                0.45,
            ),
        ];
        for (codec, tolerance) in cases {
            let got = round_trip(codec.as_ref(), &values, head_dim);
            let error = mean_relative_error(&values, &got);
            assert!(
                error < tolerance,
                "{} relative error {error} >= {tolerance}",
                codec.name()
            );
        }
    }

    #[test]
    fn rotation_is_its_own_inverse() {
        let mut values = sample(3, 64);
        let original = values.clone();
        rotate(&mut values).unwrap();
        rotate(&mut values).unwrap();
        for (want, got) in original.iter().zip(&values) {
            assert!((want - got).abs() < 1e-6, "{want} != {got}");
        }
        // And it is not the identity.
        let mut rotated = original.clone();
        rotate(&mut rotated).unwrap();
        assert!(
            rotated
                .iter()
                .zip(&original)
                .any(|(a, b)| (a - b).abs() > 1e-3)
        );
        assert!(rotate(&mut [0.0f32; 3]).is_err());
    }

    #[test]
    fn batch_encoding_matches_token_by_token_pushes() {
        let (heads, head_dim, tokens) = (2usize, 64usize, 5usize);
        let mut batched = KvStream::new(Box::new(AffineKv::new(4, 64).unwrap()), heads, head_dim)
            .expect("stream");
        let mut pushed = KvStream::new(Box::new(AffineKv::new(4, 64).unwrap()), heads, head_dim)
            .expect("stream");

        let values = sample(77, tokens * heads * head_dim);
        batched.push_batch(&values, tokens).expect("batch");
        for token in 0..tokens {
            let per_token = heads * head_dim;
            pushed
                .push(&values[token * per_token..(token + 1) * per_token])
                .expect("push");
        }
        assert_eq!(batched.tokens(), tokens);
        assert_eq!(batched.slice(0, tokens), pushed.slice(0, tokens));

        // A batch that is not a whole number of tokens is refused.
        assert!(
            batched
                .push_batch(&values[..values.len() - 1], tokens)
                .is_err()
        );
        assert!(batched.push_batch(&values, 0).is_err());
        // And so is a token-major batch whose rows do not fill a head.
        let codec = AffineKv::new(4, 64).unwrap();
        assert!(
            codec
                .batch(&values, tokens, 40, &mut vec![0u8; 4096])
                .is_err()
        );
    }

    #[test]
    fn encoding_is_deterministic() {
        let codec = TurboKv::new(4, 32, TurboVariant::PolarProd).unwrap();
        let values = sample(21, 128);
        let first = round_trip(&codec, &values, 64);
        let second = round_trip(&codec, &values, 64);
        assert_eq!(first, second);
    }

    #[test]
    fn streams_store_token_major_pages_and_share_prefixes() {
        let mut stream = KvStream::new(Box::new(AffineKv::new(4, 64).unwrap()), 2, 64).unwrap();
        assert_eq!(stream.token_bytes(), 2 * 64 / 8 * 4 + 2 * 8);

        stream.reserve(4);
        for token in 0..4u32 {
            stream.push(&sample(token + 1, 128)).unwrap();
        }
        assert_eq!(stream.tokens(), 4);
        assert_eq!(stream.bytes(), 4 * stream.token_bytes());

        let page = stream.slice(1, 3).unwrap();
        assert_eq!(page.len(), 2 * stream.token_bytes());

        let mut prefix = KvStream::new(Box::new(AffineKv::new(4, 64).unwrap()), 2, 64).unwrap();
        prefix.concat(&stream).unwrap();
        assert_eq!(prefix.bytes(), stream.bytes());
        assert_eq!(prefix.slice(0, 3), stream.slice(0, 3));

        // A different codec cannot be concatenated onto this stream.
        let mut other = KvStream::new(Box::new(Int8Kv), 2, 64).unwrap();
        assert!(matches!(
            other.concat(&stream),
            Err(KvCodecError::Mismatch { .. })
        ));
    }

    #[test]
    fn decoded_tokens_survive_a_stream_round_trip() {
        let codec = TurboKv::new(8, 0, TurboVariant::Mse).unwrap();
        let mut stream = KvStream::new(Box::new(codec), 2, 32).unwrap();
        let mut originals = Vec::new();
        for token in 0..3u32 {
            let values = sample(token + 40, 64);
            stream.push(&values).unwrap();
            originals.push(values);
        }
        for (token, want) in originals.iter().enumerate() {
            let mut got = vec![0.0f32; 64];
            stream.decode_token(token, &mut got).unwrap();
            assert!(mean_relative_error(want, &got) < 0.02);
        }
        assert!(stream.decode_token(3, &mut [0.0f32; 64]).is_err());
    }
}
