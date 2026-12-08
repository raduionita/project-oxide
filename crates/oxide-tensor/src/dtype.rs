use std::fmt;
use std::str::FromStr;

use thiserror::Error;

/// Element type of a tensor as stored on disk or in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

/// Error returned when a dtype string is not recognised.
#[derive(Debug, Error)]
#[error("unknown dtype: {0}")]
pub struct UnknownDType(pub String);

impl DType {
    /// Size of one element in bytes.
    #[must_use]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Whether the type holds floating point values.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
    }

    /// Whether the type is an integer.
    #[must_use]
    pub const fn is_integer(self) -> bool {
        !self.is_float() && !matches!(self, Self::Bool)
    }

    /// Canonical safetensors spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }

    /// Bytes required for `count` elements.
    #[must_use]
    pub const fn bytes_for(self, count: usize) -> usize {
        self.size_in_bytes().saturating_mul(count)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DType {
    type Err = UnknownDType;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "F64" | "f64" => Self::F64,
            "F32" | "f32" => Self::F32,
            "F16" | "f16" => Self::F16,
            "BF16" | "bf16" => Self::BF16,
            "I64" | "i64" => Self::I64,
            "I32" | "i32" => Self::I32,
            "I16" | "i16" => Self::I16,
            "I8" | "i8" => Self::I8,
            "U64" | "u64" => Self::U64,
            "U32" | "u32" => Self::U32,
            "U16" | "u16" => Self::U16,
            "U8" | "u8" => Self::U8,
            "BOOL" | "bool" => Self::Bool,
            other => return Err(UnknownDType(other.to_owned())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_safetensors() {
        assert_eq!(DType::BF16.size_in_bytes(), 2);
        assert_eq!(DType::U32.size_in_bytes(), 4);
        assert_eq!(DType::Bool.size_in_bytes(), 1);
    }

    #[test]
    fn round_trip_all_types() {
        for ty in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I64,
            DType::I32,
            DType::I16,
            DType::I8,
            DType::U64,
            DType::U32,
            DType::U16,
            DType::U8,
            DType::Bool,
        ] {
            assert_eq!(ty.as_str().parse::<DType>().unwrap(), ty);
        }
    }

    #[test]
    fn rejects_unknown() {
        assert!("F8".parse::<DType>().is_err());
    }
}
