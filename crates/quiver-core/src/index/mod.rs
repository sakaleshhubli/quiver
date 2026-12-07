//! Search strategies over the vector store.
//!
//! `flat` is exact brute force and the ground truth. HNSW joins it later,
//! and this is where the choice between them will live.

pub(crate) mod flat;