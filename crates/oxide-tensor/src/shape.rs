use std::fmt;

use thiserror::Error;

/// Overflow while computing an element count or byte size.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("tensor dimension overflow")]
pub struct DimensionOverflow;

/// Logical tensor dimensions, outermost first (row-major convention).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Creates a shape from dimensions.
    ///
    /// # Errors
    /// Returns [`DimensionOverflow`] if the element count does not fit in `usize`.
    pub fn new(dims: impl Into<Vec<usize>>) -> Result<Self, DimensionOverflow> {
        let shape = Self(dims.into());
        shape.numel()?;
        Ok(shape)
    }

    /// Creates a scalar (rank-0) shape.
    #[must_use]
    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    /// Dimensions, outermost first.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Number of dimensions.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Total number of elements.
    ///
    /// # Errors
    /// Returns [`DimensionOverflow`] when the product overflows `usize`.
    pub fn numel(&self) -> Result<usize, DimensionOverflow> {
        self.0.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or(DimensionOverflow)
        })
    }

    /// Size of dimension `axis`.
    #[must_use]
    pub fn dim(&self, axis: usize) -> Option<usize> {
        self.0.get(axis).copied()
    }

    /// Contiguous row-major strides for this shape.
    #[must_use]
    pub fn contiguous_strides(&self) -> Strides {
        let mut strides = vec![1usize; self.0.len()];
        let mut acc = 1usize;
        for (stride, &dim) in strides.iter_mut().zip(self.0.iter()).rev() {
            *stride = acc;
            acc = acc.saturating_mul(dim);
        }
        Strides(strides)
    }

    /// Number of bytes needed by an array of `dtype` with this shape.
    ///
    /// # Errors
    /// Returns [`DimensionOverflow`] if the element count overflows.
    pub fn bytes_for(&self, dtype: crate::DType) -> Result<usize, DimensionOverflow> {
        Ok(dtype.bytes_for(self.numel()?))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{d}")?;
        }
        f.write_str("]")
    }
}

/// Element strides, in elements (not bytes).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides(Vec<usize>);

impl Strides {
    /// Strides from raw values.
    #[must_use]
    pub fn new(strides: impl Into<Vec<usize>>) -> Self {
        Self(strides.into())
    }

    /// Stride values.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// Byte offset of an index, if the index is in range.
    #[must_use]
    pub fn offset_of(&self, index: &[usize], elem_size: usize) -> Option<usize> {
        if index.len() != self.0.len() {
            return None;
        }
        let mut offset = 0usize;
        for (&i, &stride) in index.iter().zip(self.0.iter()) {
            offset = offset.checked_add(i.checked_mul(stride)?)?;
        }
        offset.checked_mul(elem_size)
    }
}

/// Shape plus strides.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    pub shape: Shape,
    pub strides: Strides,
}

impl Layout {
    /// Contiguous layout for `shape`.
    #[must_use]
    pub fn contiguous(shape: Shape) -> Self {
        let strides = shape.contiguous_strides();
        Self { shape, strides }
    }

    /// Whether the layout is dense row-major.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.strides == self.shape.contiguous_strides()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;

    #[test]
    fn numel_and_bytes() {
        let s = Shape::new([2, 3, 4]).unwrap();
        assert_eq!(s.numel().unwrap(), 24);
        assert_eq!(s.bytes_for(DType::BF16).unwrap(), 48);
    }

    #[test]
    fn scalar_has_one_element() {
        assert_eq!(Shape::scalar().numel().unwrap(), 1);
        assert_eq!(Shape::scalar().rank(), 0);
    }

    #[test]
    fn contiguous_strides_are_row_major() {
        let s = Shape::new([2, 3, 4]).unwrap();
        assert_eq!(s.contiguous_strides().as_slice(), &[12, 4, 1]);
        assert!(Layout::contiguous(s).is_contiguous());
    }

    #[test]
    fn offsets_are_in_elements_then_bytes() {
        let s = Shape::new([2, 3, 4]).unwrap();
        let strides = s.contiguous_strides();
        assert_eq!(strides.offset_of(&[1, 2, 3], 2), Some(46));
        assert_eq!(strides.offset_of(&[1, 2], 2), None);
    }

    #[test]
    fn zero_dimension_is_allowed() {
        let s = Shape::new([4, 0, 2]).unwrap();
        assert_eq!(s.numel().unwrap(), 0);
    }
}
