//! Exact search checked against a naive version built only from public
//! calls. This is the test HNSW will have to match later.

use quiver_core::{normalize, Database, Metric};

const N: u64 = 2_000;
const DIM: usize = 16;
const K: usize = 10;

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

/// The metric formulas, written out again independently of the library.
/// `stored` is what `Database::get` returns, so it is already normalized
/// under cosine.
fn naive_score(metric: Metric, query: &[f32], stored: &[f32]) -> f32 {
    match metric {
        Metric::Cosine | Metric::Dot => query.iter().zip(stored).map(|(q, s)| q * s).sum(),
        Metric::L2 => -query
            .iter()
            .zip(stored)
            .map(|(q, s)| (q - s) * (q - s))
            .sum::<f32>(),
    }
}

fn build(metric: Metric, rng: &mut Rng) -> Database {
    let mut db = Database::new(DIM, metric).unwrap();
    for id in 0..N {
        db.insert(id, &rng.vector(DIM)).unwrap();
    }
    for id in (0..N).step_by(5) {
        db.delete(id).unwrap();
    }
    db
}

#[test]
fn exact_search_matches_a_naive_sort_for_every_metric() {
    for metric in Metric::ALL {
        let mut rng = Rng(0x9E37_79B9);
        let db = build(metric, &mut rng);

        for _ in 0..25 {
            let query = rng.vector(DIM);
            let mut prepared = query.clone();
            if metric == Metric::Cosine {
                normalize(&mut prepared).unwrap();
            }

            let mut naive: Vec<(u64, f32)> = (0..N)
                .filter(|&id| db.contains(id))
                .map(|id| (id, naive_score(metric, &prepared, db.get(id).unwrap())))
                .collect();
            naive.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            naive.truncate(K);

            let hits = db.search(&query, K).unwrap();
            assert_eq!(hits.len(), naive.len(), "{metric}");
            for (hit, (id, score)) in hits.iter().zip(&naive) {
                assert_eq!(hit.id, *id, "{metric}");
                assert!((hit.score - score).abs() < 1e-5, "{metric}");
            }
        }
    }
}

#[test]
fn repeated_queries_give_identical_results() {
    let mut rng = Rng(12345);
    let db = build(Metric::Cosine, &mut rng);
    let query = rng.vector(DIM);
    assert_eq!(db.search(&query, K).unwrap(), db.search(&query, K).unwrap());
}

#[test]
fn ties_are_ordered_by_insertion() {
    let mut db = Database::new(2, Metric::Dot).unwrap();
    // Identical vectors, so every score ties. IDs are deliberately not sorted.
    for id in [50, 40, 30, 20, 10] {
        db.insert(id, &[1.0, 1.0]).unwrap();
    }
    for _ in 0..3 {
        let hits = db.search(&[1.0, 1.0], 3).unwrap();
        let found: Vec<u64> = hits.iter().map(|hit| hit.id).collect();
        assert_eq!(found, vec![50, 40, 30]);
    }
}