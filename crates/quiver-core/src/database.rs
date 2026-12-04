//! The database: a vector store plus the bookkeeping around it.
//!
//! This is the API boundary. Every vector is checked here, once, on the way
//! in (length, NaN/infinity, and normalization for cosine), so the code
//! behind it can skip those checks.
//!
//! Three structures must always agree, and only this file touches them:
//! - `store`: the vectors, one row each
//! - `ids` / `row_ids`: user ID -> row, and row -> user ID
//! - `deleted`: a tombstone flag per row
//!
//! Deleting never removes a row, because that would shift every later row
//! number. The row stays, marked deleted, until a future compaction.

use std::collections::HashMap;

use crate::distance::{normalize, validate};
use crate::error::{Error, Result};
use crate::metric::Metric;
use crate::store::VectorStore;

/// What `upsert` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsertOutcome {
    Inserted,
    Replaced,
}

#[derive(Debug)]
pub struct Database {
    metric: Metric,
    store: VectorStore,
    /// Live IDs only: user ID -> row.
    ids: HashMap<u64, u32>,
    /// Every row, live or deleted: row -> user ID.
    row_ids: Vec<u64>,
    /// Every row, live or deleted: `true` means tombstoned.
    deleted: Vec<bool>,
}

impl Database {
    /// Creates an empty database. Dimension and metric are fixed from here on.
    pub fn new(dim: usize, metric: Metric) -> Result<Self> {
        Ok(Self {
            metric,
            store: VectorStore::new(dim)?,
            ids: HashMap::new(),
            row_ids: Vec::new(),
            deleted: Vec::new(),
        })
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn dim(&self) -> usize {
        self.store.dim()
    }

    /// Number of live (not deleted) vectors.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn contains(&self, id: u64) -> bool {
        self.ids.contains_key(&id)
    }

    /// Returns the stored vector for `id`.
    ///
    /// Under cosine this is the normalized vector, not the one that was
    /// inserted.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        let row = *self.ids.get(&id)?;
        self.store.get(row)
    }

    /// Adds a new vector. Fails with `IdAlreadyExists` if `id` is live.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<()> {
        let prepared = self.prepare(vector)?;
        if self.contains(id) {
            return Err(Error::IdAlreadyExists(id));
        }
        self.append(id, &prepared)
    }

    /// Adds the vector, or replaces it in place if `id` already exists.
    pub fn upsert(&mut self, id: u64, vector: &[f32]) -> Result<UpsertOutcome> {
        let prepared = self.prepare(vector)?;
        match self.ids.get(&id) {
            Some(&row) => {
                self.store.set(row, &prepared)?;
                Ok(UpsertOutcome::Replaced)
            }
            None => {
                self.append(id, &prepared)?;
                Ok(UpsertOutcome::Inserted)
            }
        }
    }

    /// Marks `id` as deleted. Fails with `IdNotFound` if it is not live.
    pub fn delete(&mut self, id: u64) -> Result<()> {
        let row = self.ids.remove(&id).ok_or(Error::IdNotFound(id))?;
        self.deleted[row as usize] = true;
        Ok(())
    }

    /// Checks a user vector and returns the copy that will be stored.
    fn prepare(&self, vector: &[f32]) -> Result<Vec<f32>> {
        if vector.len() != self.dim() {
            return Err(Error::DimensionMismatch {
                expected: self.dim(),
                actual: vector.len(),
            });
        }
        let mut prepared = vector.to_vec();
        match self.metric {
            Metric::Cosine => normalize(&mut prepared)?,
            Metric::Dot | Metric::L2 => validate(&prepared)?,
        }
        Ok(prepared)
    }

    /// Pushes a new row and registers it. Nothing changes if the push fails.
    fn append(&mut self, id: u64, prepared: &[f32]) -> Result<()> {
        let row = self.store.push(prepared)?;
        self.ids.insert(id, row);
        self.row_ids.push(id);
        self.deleted.push(false);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "expected {expected:?}, got {actual:?}");
        }
    }

    fn db(metric: Metric) -> Database {
        Database::new(2, metric).unwrap()
    }

    #[test]
    fn new_rejects_zero_dimension() {
        assert!(matches!(
            Database::new(0, Metric::Dot),
            Err(Error::InvalidDimension)
        ));
    }

    #[test]
    fn insert_then_get() {
        let mut db = db(Metric::Dot);
        db.insert(7, &[1.0, 2.0]).unwrap();
        assert_eq!(db.get(7), Some(&[1.0, 2.0][..]));
        assert_eq!(db.len(), 1);
        assert!(db.contains(7));
        assert_eq!(db.get(8), None);
    }

    #[test]
    fn insert_duplicate_id_fails_and_keeps_the_original() {
        let mut db = db(Metric::Dot);
        db.insert(7, &[1.0, 2.0]).unwrap();
        let err = db.insert(7, &[9.0, 9.0]).unwrap_err();
        assert!(matches!(err, Error::IdAlreadyExists(7)));
        assert_eq!(db.get(7), Some(&[1.0, 2.0][..]));
        assert_eq!(db.store.len(), 1);
    }

    #[test]
    fn insert_wrong_length_fails_and_changes_nothing() {
        let mut db = db(Metric::Dot);
        let err = db.insert(1, &[1.0, 2.0, 3.0]).unwrap_err();
        assert!(matches!(
            err,
            Error::DimensionMismatch { expected: 2, actual: 3 }
        ));
        assert!(db.is_empty());
        assert_eq!(db.store.len(), 0);
    }

    #[test]
    fn insert_non_finite_value_fails_for_every_metric() {
        for metric in Metric::ALL {
            let mut db = db(metric);
            let err = db.insert(1, &[1.0, f32::NAN]).unwrap_err();
            assert!(matches!(err, Error::NonFiniteValue { index: 1 }));
            assert!(db.is_empty());
        }
    }

    #[test]
    fn cosine_normalizes_on_insert() {
        let mut db = db(Metric::Cosine);
        db.insert(1, &[3.0, 4.0]).unwrap();
        assert_close(db.get(1).unwrap(), &[0.6, 0.8]);
    }

    #[test]
    fn cosine_rejects_a_zero_vector() {
        let mut db = db(Metric::Cosine);
        assert!(matches!(
            db.insert(1, &[0.0, 0.0]),
            Err(Error::ZeroVector)
        ));
        assert!(db.is_empty());
    }

    #[test]
    fn dot_and_l2_store_vectors_as_given() {
        for metric in [Metric::Dot, Metric::L2] {
            let mut db = db(metric);
            db.insert(1, &[3.0, 4.0]).unwrap();
            assert_eq!(db.get(1), Some(&[3.0, 4.0][..]));
        }
    }

    #[test]
    fn upsert_inserts_a_new_id() {
        let mut db = db(Metric::Dot);
        assert_eq!(db.upsert(5, &[1.0, 1.0]).unwrap(), UpsertOutcome::Inserted);
        assert_eq!(db.get(5), Some(&[1.0, 1.0][..]));
    }

    #[test]
    fn upsert_replaces_in_place_without_adding_a_row() {
        let mut db = db(Metric::Dot);
        db.insert(5, &[1.0, 1.0]).unwrap();
        assert_eq!(db.upsert(5, &[2.0, 2.0]).unwrap(), UpsertOutcome::Replaced);
        assert_eq!(db.get(5), Some(&[2.0, 2.0][..]));
        assert_eq!(db.len(), 1);
        assert_eq!(db.store.len(), 1);
    }

    #[test]
    fn delete_hides_the_id_but_keeps_the_row() {
        let mut db = db(Metric::Dot);
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.insert(2, &[0.0, 1.0]).unwrap();
        db.delete(1).unwrap();

        assert_eq!(db.get(1), None);
        assert!(!db.contains(1));
        assert_eq!(db.len(), 1);
        assert_eq!(db.store.len(), 2); // row stays until compaction
        assert_eq!(db.deleted, vec![true, false]);
        assert_eq!(db.get(2), Some(&[0.0, 1.0][..])); // other rows unaffected
    }

    #[test]
    fn delete_unknown_or_already_deleted_id_fails() {
        let mut db = db(Metric::Dot);
        assert!(matches!(db.delete(1), Err(Error::IdNotFound(1))));
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.delete(1).unwrap();
        assert!(matches!(db.delete(1), Err(Error::IdNotFound(1))));
    }

    #[test]
    fn reinsert_after_delete_appends_a_fresh_row() {
        let mut db = db(Metric::Dot);
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.delete(1).unwrap();
        db.insert(1, &[5.0, 5.0]).unwrap();

        assert_eq!(db.get(1), Some(&[5.0, 5.0][..]));
        assert_eq!(db.len(), 1);
        assert_eq!(db.store.len(), 2);
        assert_eq!(db.deleted, vec![true, false]);
        assert_eq!(db.row_ids, vec![1, 1]);
    }
}