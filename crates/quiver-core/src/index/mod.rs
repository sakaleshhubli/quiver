//! Search strategies over the vector store.
//!
//! `flat` is exact brute force and the ground truth. `hnsw` is the
//! approximate graph index, not yet connected to `Database`.

pub(crate) mod flat;

// Unused until HNSW is wired into `Database` (step v).

#[allow(dead_code)]
pub(crate) mod hnsw;