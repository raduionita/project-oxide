use std::fmt;
use std::ops::{Add, AddAssign, Sub};

/// A byte count with human-readable formatting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bytes(pub u64);

impl Bytes {
    /// Zero bytes.
    pub const ZERO: Self = Self(0);

    /// Number of whole GiB.
    #[must_use]
    pub fn gib(self) -> f64 {
        self.0 as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Number of whole MiB.
    #[must_use]
    pub fn mib(self) -> f64 {
        self.0 as f64 / (1024.0 * 1024.0)
    }

    /// Builds a byte count from GiB.
    #[must_use]
    pub fn from_gib(gib: f64) -> Self {
        Self((gib * 1024.0 * 1024.0 * 1024.0).max(0.0) as u64)
    }

    /// Saturating addition.
    #[must_use]
    pub fn saturating_add(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    /// Saturating subtraction.
    #[must_use]
    pub fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

impl Add for Bytes {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign for Bytes {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl Sub for Bytes {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl fmt::Display for Bytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bytes = self.0;
        if bytes >= 1024 * 1024 * 1024 {
            write!(f, "{:.1} GiB", self.gib())
        } else if bytes >= 1024 * 1024 {
            write!(f, "{:.1} MiB", self.mib())
        } else if bytes >= 1024 {
            write!(f, "{:.1} KiB", bytes as f64 / 1024.0)
        } else {
            write!(f, "{bytes} B")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_human_readable() {
        assert_eq!(Bytes::from_gib(1.0).to_string(), "1.0 GiB");
        assert_eq!(Bytes(2048).to_string(), "2.0 KiB");
        assert_eq!(Bytes(7).to_string(), "7 B");
    }

    #[test]
    fn arithmetic_saturates() {
        assert_eq!(Bytes(10).saturating_sub(Bytes(20)), Bytes::ZERO);
        assert_eq!(Bytes(u64::MAX).saturating_add(Bytes(1)), Bytes(u64::MAX));
    }
}
