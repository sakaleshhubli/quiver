//! Exact search: score the query against every live row.
//!
//! Always correct, so it is the ground truth that approximate indexes are
//! measured against. Large stores are scanned on several threads.

use rayon::prelude::*;

use crate::metric::Metric;
use crate::store::VectorStore;
use crate::topk::TopK;

/// Below this many rows a scan stays on one thread: starting threads costs
/// more than it saves on a small database. Tune it with the benchmarks.
const PARALLEL_MIN_ROWS: usize = 10_000;

/// Fewest rows one parallel task handles. Smaller pieces cost more in heap
/// creation and merging than they save.
const PARALLEL_MIN_BLOCK: usize = 2_048;

/// Returns the `k` best live rows for `query`.
///
/// `query` must already be prepared (length checked, normalized for cosine).
/// `deleted` has one flag per row of `store`.
pub(crate) fn search(
    store: &VectorStore,
    deleted: &[bool],
    metric: Metric,
    query: &[f32],
    k: usize,
) -> TopK {
    if store.len() >= PARALLEL_MIN_ROWS {
        scan_parallel(store, deleted, metric, query, k)
    } else {
        scan_sequential(store, deleted, metric, query, k)
    }
}

pub(crate) fn scan_sequential(
    store: &VectorStore,
    deleted: &[bool],
    metric: Metric,
    query: &[f32],
    k: usize,
) -> TopK {
    let mut top = TopK::new(k);
    for (row, vector) in store.iter() {
        if !deleted[row as usize] {
            top.push(row, metric.score(query, vector));
        }
    }
    top
}

/// Each thread scans a contiguous block of rows into its own heap, then
/// the heaps are merged.
pub(crate) fn scan_parallel(
    store: &VectorStore,
    deleted: &[bool],
    metric: Metric,
    query: &[f32],
    k: usize,
) -> TopK {
    store
        .as_flat()
        .par_chunks_exact(store.dim())
        .enumerate()
        .with_min_len(PARALLEL_MIN_BLOCK)
        .fold(
            || TopK::new(k),
            |mut top, (row, vector)| {
                if !deleted[row] {
                    top.push(row as u32, metric.score(query, vector));
                }
                top
            },
        )
        .reduce(|| TopK::new(k), TopK::merge)
}