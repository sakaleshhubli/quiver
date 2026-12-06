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

use rayon::prelude::*;

use crate::distance::{normalize, validate};
use crate::error::{Error, Result};
use crate::metric::Metric;
use crate::store::VectorStore;
use crate::topk::TopK;

/// Below this many rows a scan stays on one thread: starting threads costs
/// more than it saves on a small database. Tune it with the benchmarks.
const PARALLEL_MIN_ROWS: usize = 10_000;

/// Fewest rows one parallel task handles. Smaller pieces cost more in heap
/// creation and merging than they save.
const PARALLEL_MIN_BLOCK: usize = 2_048;

/// What `upsert` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsertOutcome {
    Inserted,
    Replaced,
}

/// One search result. A higher score is always a better match.
///
/// Under L2 the score is the negated squared distance, so it is `<= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    pub id: u64,
    pub score: f32,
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

    /// Exact search: scores `query` against every live vector and returns
    /// the `k` best, best first.
    ///
    /// Returns fewer than `k` hits if the database holds fewer live vectors.
    /// Equal scores are ordered by insertion row, so results are repeatable
    /// (and identical whether or not the scan ran on several threads).
    /// Fails with `InvalidK` for `k = 0`, and with the same input errors as
    /// `insert` for a bad query.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>> {
        if k == 0 {
            return Err(Error::InvalidK);
        }
        let query = self.prepare(query)?;

        let top = if self.store.len() >= PARALLEL_MIN_ROWS {
            self.scan_parallel(&query, k)
        } else {
            self.scan_sequential(&query, k)
        };

        Ok(top
            .into_sorted()
            .into_iter()
            .map(|(row, score)| SearchHit {
                id: self.row_ids[row as usize],
                score,
            })
            .collect())
    }

    fn scan_sequential(&self, query: &[f32], k: usize) -> TopK {
        let mut top = TopK::new(k);
        for (row, vector) in self.store.iter() {
            if !self.deleted[row as usize] {
                top.push(row, self.metric.score(query, vector));
            }
        }
        top
    }

    /// Each thread scans a contiguous block of rows into its own heap, then
    /// the heaps are merged.
    fn scan_parallel(&self, query: &[f32], k: usize) -> TopK {
        self.store
            .as_flat()
            .par_chunks_exact(self.dim())
            .enumerate()
            .with_min_len(PARALLEL_MIN_BLOCK)
            .fold(
                || TopK::new(k),
                |mut top, (row, vector)| {
                    if !self.deleted[row] {
                        top.push(row as u32, self.metric.score(query, vector));
                    }
                    top
                },
            )
            .reduce(|| TopK::new(k), TopK::merge)
    }

    /// Checks a user vector and returns the copy that will be stored or
    /// searched with.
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

    fn ids(hits: &[SearchHit]) -> Vec<u64> {
        hits.iter().map(|h| h.id).collect()
    }

    // ---- insert, upsert, delete ----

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

    // ---- search ----

    #[test]
    fn search_dot_returns_best_first() {
        let mut db = db(Metric::Dot);
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.insert(2, &[2.0, 0.0]).unwrap();
        db.insert(3, &[0.6, 0.8]).unwrap();

        let hits = db.search(&[1.0, 0.0], 3).unwrap();
        assert_eq!(ids(&hits), vec![2, 1, 3]);
        assert_close(&[hits[0].score, hits[1].score, hits[2].score], &[2.0, 1.0, 0.6]);
    }

    #[test]
    fn search_cosine_ignores_vector_length() {
        let mut db = db(Metric::Cosine);
        db.insert(1, &[10.0, 0.0]).unwrap();
        db.insert(2, &[0.0, 1.0]).unwrap();
        db.insert(3, &[1.0, 1.0]).unwrap();

        let hits = db.search(&[100.0, 1.0], 3).unwrap();
        assert_eq!(ids(&hits), vec![1, 3, 2]);
        assert!((hits[0].score - 1.0).abs() < 1e-3);
    }

    #[test]
    fn search_l2_returns_the_nearest_first_with_negative_scores() {
        let mut db = db(Metric::L2);
        db.insert(10, &[0.0, 0.0]).unwrap();
        db.insert(11, &[1.0, 1.0]).unwrap();
        db.insert(12, &[5.0, 5.0]).unwrap();

        let hits = db.search(&[0.9, 0.9], 2).unwrap();
        assert_eq!(ids(&hits), vec![11, 10]);
        assert!(hits.iter().all(|h| h.score <= 0.0));
    }

    #[test]
    fn search_skips_deleted_vectors() {
        let mut db = db(Metric::Dot);
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.insert(2, &[2.0, 0.0]).unwrap();
        db.delete(2).unwrap();

        let hits = db.search(&[1.0, 0.0], 5).unwrap();
        assert_eq!(ids(&hits), vec![1]);
    }

    #[test]
    fn search_with_k_larger_than_the_database_returns_everything() {
        let mut db = db(Metric::Dot);
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.insert(2, &[0.0, 1.0]).unwrap();
        assert_eq!(db.search(&[1.0, 1.0], 100).unwrap().len(), 2);
    }

    #[test]
    fn search_on_an_empty_database_returns_nothing() {
        let db = db(Metric::Dot);
        assert!(db.search(&[1.0, 0.0], 3).unwrap().is_empty());
    }

    #[test]
    fn search_rejects_k_zero() {
        let db = db(Metric::Dot);
        assert!(matches!(db.search(&[1.0, 0.0], 0), Err(Error::InvalidK)));
    }

    #[test]
    fn search_rejects_a_bad_query() {
        let db = db(Metric::Cosine);
        assert!(matches!(
            db.search(&[1.0, 0.0, 0.0], 1),
            Err(Error::DimensionMismatch { expected: 2, actual: 3 })
        ));
        assert!(matches!(db.search(&[0.0, 0.0], 1), Err(Error::ZeroVector)));
    }

    /// Tiny deterministic generator, so tests need no extra dependency.
    struct Rng(u32);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
        }

        fn vector(&mut self, dim: usize) -> Vec<f32> {
            (0..dim).map(|_| self.next_f32()).collect()
        }
    }

    /// The sanity check: the heap must agree with "score everything, sort
    /// everything, take k" on random data, with deletions mixed in.
    #[test]
    fn search_matches_a_naive_full_sort() {
        const N: u64 = 500;
        const DIM: usize = 8;
        const K: usize = 10;

        for metric in Metric::ALL {
            let mut rng = Rng(0x9E37_79B9);
            let mut db = Database::new(DIM, metric).unwrap();
            for id in 0..N {
                db.insert(id, &rng.vector(DIM)).unwrap();
            }
            for id in (0..N).step_by(7) {
                db.delete(id).unwrap();
            }

            for _ in 0..20 {
                let query = rng.vector(DIM);
                let prepared = db.prepare(&query).unwrap();

                let mut naive: Vec<SearchHit> = (0..N)
                    .filter(|&id| db.contains(id))
                    .map(|id| SearchHit {
                        id,
                        score: metric.score(&prepared, db.get(id).unwrap()),
                    })
                    .collect();
                naive.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
                naive.truncate(K);

                assert_eq!(db.search(&query, K).unwrap(), naive, "metric {metric}");
            }
        }
    }

    /// The parallel scan must give exactly the sequential result, including
    /// ties (every 10th vector is a copy of the one before it).
    #[test]
    fn parallel_scan_matches_sequential_scan() {
        const N: u64 = 3_000;
        const DIM: usize = 8;

        for metric in Metric::ALL {
            let mut rng = Rng(0x1234_5678);
            let mut db = Database::new(DIM, metric).unwrap();
            let mut vector = rng.vector(DIM);
            for id in 0..N {
                if id % 10 != 9 {
                    vector = rng.vector(DIM);
                }
                db.insert(id, &vector).unwrap();
            }
            for id in (0..N).step_by(7) {
                db.delete(id).unwrap();
            }

            for _ in 0..10 {
                let query = db.prepare(&rng.vector(DIM)).unwrap();
                let sequential = db.scan_sequential(&query, 10).into_sorted();
                let parallel = db.scan_parallel(&query, 10).into_sorted();
                assert_eq!(sequential, parallel, "metric {metric}");
            }
        }
    }
}