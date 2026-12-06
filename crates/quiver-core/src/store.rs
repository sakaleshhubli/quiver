//! The vector store: every vector in one flat `Vec<f32>`.
//!
//! Row `i` lives at `data[i*dim..(i+1)*dim]`. The store knows only the
//! dimension and the rows. It knows nothing about IDs, metrics, deletes or
//! normalization; the layers above own those.

use std::ops::Range;

use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct VectorStore {
    dim: usize,
    data: Vec<f32>,
}

impl VectorStore {
    /// Creates an empty store for vectors of length `dim`.
    pub fn new(dim: usize) -> Result<Self> {
        Self::with_capacity(dim, 0)
    }

    /// Creates an empty store with room for `rows` vectors already allocated.
    ///
    /// Use this when the final size is known (for example a bulk load), so
    /// the underlying `Vec` does not have to grow and copy itself repeatedly.
    pub fn with_capacity(dim: usize, rows: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidDimension);
        }
        let mut store = Self { dim, data: Vec::new() };
        store.reserve(rows)?;
        Ok(store)
    }

    /// Makes room for `additional_rows` more vectors without adding any.
    ///
    /// Fails with `CapacityExceeded` if those rows could not all be numbered
    /// with a `u32`, or if the size in bytes would overflow.
    pub fn reserve(&mut self, additional_rows: usize) -> Result<()> {
        if additional_rows > 0 {
            let last_row = self
                .len()
                .checked_add(additional_rows - 1)
                .ok_or(Error::CapacityExceeded)?;
            row_number(last_row)?;
        }
        let values = additional_rows
            .checked_mul(self.dim)
            .ok_or(Error::CapacityExceeded)?;
        self.data.reserve(values);
        Ok(())
    }

    /// Length of every vector in this store.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Appends a vector and returns its row number.
    ///
    /// Fails with `DimensionMismatch` if the length is wrong, and with
    /// `CapacityExceeded` if the row number would not fit in a `u32`.
    /// On failure the store is left unchanged.
    pub fn push(&mut self, vector: &[f32]) -> Result<u32> {
        self.check_len(vector)?;
        let row = row_number(self.len())?;
        self.data.extend_from_slice(vector);
        Ok(row)
    }

    /// Returns the vector at `row`, or `None` if there is no such row.
    pub fn get(&self, row: u32) -> Option<&[f32]> {
        self.row_range(row).map(|range| &self.data[range])
    }

    /// Overwrites the vector at `row`.
    ///
    /// Fails with `DimensionMismatch` if the length is wrong.
    ///
    /// # Panics
    ///
    /// Panics if `row` does not exist. Row numbers come from the database's
    /// own ID map, never from the user, so a bad row is a bug, not bad input.
    pub fn set(&mut self, row: u32, vector: &[f32]) -> Result<()> {
        self.check_len(vector)?;
        let range = self
            .row_range(row)
            .unwrap_or_else(|| panic!("row {row} out of range (store has {} rows)", self.len()));
        self.data[range].copy_from_slice(vector);
        Ok(())
    }

    /// Walks every row in order, yielding `(row number, vector)`.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u32, &[f32])> {
        // Cast is safe: `push` never lets the row count pass `u32` range.
        self.data
            .chunks_exact(self.dim)
            .enumerate()
            .map(|(row, vector)| (row as u32, vector))
    }

    /// All vectors back to back, for scans that split the data across threads.
    pub(crate) fn as_flat(&self) -> &[f32] {
        &self.data
    }

    fn check_len(&self, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                actual: vector.len(),
            });
        }
        Ok(())
    }

    /// The slice range of `row` inside `data`, if the row exists.
    fn row_range(&self, row: u32) -> Option<Range<usize>> {
        let row = row as usize;
        if row >= self.len() {
            return None;
        }
        Some(row * self.dim..(row + 1) * self.dim)
    }
}

/// Converts a row count into the next row number, if it fits in a `u32`.
fn row_number(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| Error::CapacityExceeded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_with_three_rows() -> VectorStore {
        let mut store = VectorStore::new(3).unwrap();
        store.push(&[0.1, 0.2, 0.3]).unwrap();
        store.push(&[0.4, 0.5, 0.6]).unwrap();
        store.push(&[0.7, 0.8, 0.9]).unwrap();
        store
    }

    #[test]
    fn new_rejects_zero_dimension() {
        assert!(matches!(VectorStore::new(0), Err(Error::InvalidDimension)));
    }

    #[test]
    fn push_returns_sequential_row_numbers() {
        let mut store = VectorStore::new(2).unwrap();
        assert!(store.is_empty());
        assert_eq!(store.push(&[1.0, 2.0]).unwrap(), 0);
        assert_eq!(store.push(&[3.0, 4.0]).unwrap(), 1);
        assert_eq!(store.len(), 2);
        assert_eq!(store.dim(), 2);
    }

    #[test]
    fn get_returns_the_row_that_was_pushed() {
        let store = store_with_three_rows();
        assert_eq!(store.get(1), Some(&[0.4, 0.5, 0.6][..]));
    }

    #[test]
    fn get_out_of_range_is_none() {
        let store = store_with_three_rows();
        assert_eq!(store.get(3), None);
        assert_eq!(store.get(u32::MAX), None);
    }

    #[test]
    fn push_rejects_wrong_length_and_leaves_store_unchanged() {
        let mut store = store_with_three_rows();
        let err = store.push(&[1.0, 2.0]).unwrap_err();
        assert!(matches!(
            err,
            Error::DimensionMismatch { expected: 3, actual: 2 }
        ));
        assert_eq!(store.len(), 3);
    }

    #[test]
    fn set_overwrites_only_that_row() {
        let mut store = store_with_three_rows();
        store.set(1, &[9.0, 9.0, 9.0]).unwrap();
        assert_eq!(store.get(0), Some(&[0.1, 0.2, 0.3][..]));
        assert_eq!(store.get(1), Some(&[9.0, 9.0, 9.0][..]));
        assert_eq!(store.get(2), Some(&[0.7, 0.8, 0.9][..]));
    }

    #[test]
    fn set_rejects_wrong_length() {
        let mut store = store_with_three_rows();
        let err = store.set(0, &[1.0]).unwrap_err();
        assert!(matches!(
            err,
            Error::DimensionMismatch { expected: 3, actual: 1 }
        ));
        assert_eq!(store.get(0), Some(&[0.1, 0.2, 0.3][..]));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn set_out_of_range_panics() {
        let mut store = store_with_three_rows();
        let _ = store.set(3, &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn iter_yields_every_row_in_order() {
        let store = store_with_three_rows();
        let rows: Vec<(u32, &[f32])> = store.iter().collect();
        assert_eq!(
            rows,
            vec![
                (0, &[0.1, 0.2, 0.3][..]),
                (1, &[0.4, 0.5, 0.6][..]),
                (2, &[0.7, 0.8, 0.9][..]),
            ]
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn row_number_past_u32_is_capacity_exceeded() {
        assert_eq!(row_number(u32::MAX as usize).unwrap(), u32::MAX);
        assert!(matches!(
            row_number(u32::MAX as usize + 1),
            Err(Error::CapacityExceeded)
        ));
    }

    #[test]
    fn with_capacity_reserves_space_without_adding_rows() {
        let store = VectorStore::with_capacity(3, 100).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.data.capacity() >= 300);
    }

    #[test]
    fn with_capacity_rejects_zero_dimension() {
        assert!(matches!(
            VectorStore::with_capacity(0, 10),
            Err(Error::InvalidDimension)
        ));
    }

    #[test]
    fn reserve_rejects_impossible_sizes() {
        let mut store = VectorStore::new(3).unwrap();
        assert!(matches!(
            store.reserve(usize::MAX),
            Err(Error::CapacityExceeded)
        ));
    }

    #[test]
    fn iter_knows_its_length() {
        let store = store_with_three_rows();
        assert_eq!(store.iter().len(), 3);
    }
}