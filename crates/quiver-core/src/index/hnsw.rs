//! HNSW: a layered proximity graph for approximate nearest-neighbour search.
//!
//! Every row of the vector store is a node, and node numbers are row
//! numbers. Each node lives on layers `0..=level`. Layer 0 holds every node
//! and the upper layers hold exponentially fewer, so a search can take long
//! hops near the top and refine near the bottom.
//!
//! Scores follow the rest of the crate: higher is always better.
//!
//! Deleted rows stay in the graph so it remains navigable. Hiding them from
//! results is the search step's job.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

use crate::error::{Error, Result};
use crate::metric::Metric;
use crate::store::VectorStore;

/// Hard cap on layers. With M = 16 a node reaching layer 16 is about a
/// 1-in-10^19 event, so this only guards against a pathological random draw.
const MAX_LEVEL: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HnswParams {
    /// Links kept per node on upper layers. Layer 0 keeps up to `2 * m`.
    pub m: usize,
    /// Candidates tracked while inserting. Higher means a better graph, slower builds.
    pub ef_construction: usize,
    /// Candidates tracked while searching. Higher means better recall, slower queries.
    pub ef_search: usize,
    /// Seed for the level generator, so builds are repeatable.
    pub seed: u64,
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl HnswParams {
    pub fn validate(&self) -> Result<()> {
        if self.m < 2 {
            return Err(Error::InvalidConfig("hnsw m must be at least 2".into()));
        }
        if self.ef_construction < self.m {
            return Err(Error::InvalidConfig(
                "hnsw ef_construction must be at least m".into(),
            ));
        }
        if self.ef_search == 0 {
            return Err(Error::InvalidConfig(
                "hnsw ef_search must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

/// A row with its score. Ordering means "better is greater": a higher score,
/// and on a tie the lower row, so results are repeatable.
#[derive(Debug, Clone, Copy)]
struct Scored {
    row: u32,
    score: f32,
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.row.cmp(&self.row))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Scored {}

/// Small seeded xorshift generator.
#[derive(Debug)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        // xorshift gets stuck at zero, so never start there.
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    /// A float in `(0, 1]`, so its logarithm is always finite.
    fn next_unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) + 1) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug)]
pub(crate) struct Hnsw {
    params: HnswParams,
    metric: Metric,
    /// `1 / ln(m)`: sets how quickly layers thin out.
    level_mult: f64,
    rng: Rng,
    /// `links[row][level]` = neighbours of `row` on that layer.
    /// `links[row].len() - 1` is the node's top layer.
    links: Vec<Vec<Vec<u32>>>,
    /// The node a search starts from, and its layer: the highest in the graph.
    entry: Option<(u32, usize)>,
}

impl Hnsw {
    pub fn new(metric: Metric, params: HnswParams) -> Result<Self> {
        params.validate()?;
        Ok(Self {
            level_mult: 1.0 / (params.m as f64).ln(),
            rng: Rng::new(params.seed),
            params,
            metric,
            links: Vec::new(),
            entry: None,
        })
    }

    /// Number of nodes in the graph (live or deleted).
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Adds `row` to the graph. Rows must arrive in order (0, 1, 2, ...),
    /// each already present in `store`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is not the next row, or is missing from `store`.
    /// Both would be bugs in quiver, not bad user input.
    pub fn insert(&mut self, store: &VectorStore, row: u32) {
        assert_eq!(
            row as usize,
            self.links.len(),
            "hnsw rows must be inserted in order"
        );
        let level = self.random_level();
        self.links.push(vec![Vec::new(); level + 1]);

        let Some((entry_row, top)) = self.entry else {
            self.entry = Some((row, level));
            return;
        };

        let query = vector(store, row);
        let mut eps = vec![self.scored(store, query, entry_row)];

        // Layers above the new node's top: only travel, no linking.
        for l in (level + 1..=top).rev() {
            eps = self.search_layer(store, query, &eps, 1, l);
        }

        // From the shared top layer down to 0: find neighbours and link both ways.
        for l in (0..=level.min(top)).rev() {
            let found = self.search_layer(store, query, &eps, self.params.ef_construction, l);
            let chosen: Vec<u32> = found.iter().take(self.params.m).map(|s| s.row).collect();

            for &n in &chosen {
                self.links[n as usize][l].push(row);
                self.prune(store, n, l);
            }
            self.links[row as usize][l] = chosen;
            eps = found;
        }

        if level > top {
            self.entry = Some((row, level));
        }
    }

    /// Draws a layer: `floor(-ln(u) / ln(m))`. About `1/m` of nodes reach
    /// layer 1, `1/m²` reach layer 2, and so on.
    fn random_level(&mut self) -> usize {
        let level = (-self.rng.next_unit().ln() * self.level_mult).floor() as usize;
        level.min(MAX_LEVEL)
    }

    fn max_links(&self, level: usize) -> usize {
        if level == 0 {
            2 * self.params.m
        } else {
            self.params.m
        }
    }

    fn scored(&self, store: &VectorStore, query: &[f32], row: u32) -> Scored {
        Scored {
            row,
            score: self.metric.score(query, vector(store, row)),
        }
    }

    /// Best-first search on one layer, starting from `entry_points`.
    /// Returns up to `ef` rows, best first.
    fn search_layer(
        &self,
        store: &VectorStore,
        query: &[f32],
        entry_points: &[Scored],
        ef: usize,
        level: usize,
    ) -> Vec<Scored> {
        let mut visited: HashSet<u32> = HashSet::new();
        // Nodes still to expand, best first.
        let mut candidates: BinaryHeap<Scored> = BinaryHeap::new();
        // The best `ef` seen so far; `Reverse` puts the worst on top.
        let mut results: BinaryHeap<Reverse<Scored>> = BinaryHeap::new();

        for &ep in entry_points {
            if visited.insert(ep.row) {
                candidates.push(ep);
                results.push(Reverse(ep));
            }
        }

        while let Some(current) = candidates.pop() {
            if let Some(&Reverse(worst)) = results.peek() {
                if results.len() >= ef && current < worst {
                    break; // nothing left to expand can improve the results
                }
            }
            for &n in &self.links[current.row as usize][level] {
                if !visited.insert(n) {
                    continue;
                }
                let s = self.scored(store, query, n);
                let improves = match results.peek() {
                    Some(&Reverse(worst)) => results.len() < ef || s > worst,
                    None => true,
                };
                if improves {
                    candidates.push(s);
                    results.push(Reverse(s));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        // Ascending order of `Reverse<Scored>` is best first.
        results.into_sorted_vec().into_iter().map(|Reverse(s)| s).collect()
    }

    /// Trims `node`'s links on `level` to the allowed number, keeping the
    /// ones closest to `node`.
    fn prune(&mut self, store: &VectorStore, node: u32, level: usize) {
        let max = self.max_links(level);
        if self.links[node as usize][level].len() <= max {
            return;
        }
        let base = vector(store, node);
        let mut scored: Vec<Scored> = self.links[node as usize][level]
            .iter()
            .map(|&n| self.scored(store, base, n))
            .collect();
        scored.sort_unstable_by(|a, b| b.cmp(a));
        scored.truncate(max);
        self.links[node as usize][level] = scored.into_iter().map(|s| s.row).collect();
    }
}

fn vector(store: &VectorStore, row: u32) -> &[f32] {
    store
        .get(row)
        .expect("hnsw row must exist in the vector store")
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIM: usize = 8;

    fn small_params() -> HnswParams {
        HnswParams { m: 8, ef_construction: 50, ef_search: 20, seed: 42 }
    }

    /// Tiny deterministic generator, so tests need no extra dependency.
    struct TestRng(u32);

    impl TestRng {
        fn vector(&mut self, dim: usize) -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 17;
                    self.0 ^= self.0 << 5;
                    (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect()
        }
    }

    fn build(n: usize) -> (VectorStore, Hnsw) {
        let mut rng = TestRng(0x9E37_79B9);
        let mut store = VectorStore::new(DIM).unwrap();
        let mut hnsw = Hnsw::new(Metric::L2, small_params()).unwrap();
        for _ in 0..n {
            let row = store.push(&rng.vector(DIM)).unwrap();
            hnsw.insert(&store, row);
        }
        (store, hnsw)
    }

    #[test]
    fn params_validation() {
        assert!(HnswParams::default().validate().is_ok());
        let bad_m = HnswParams { m: 1, ..HnswParams::default() };
        let bad_ef_c = HnswParams { ef_construction: 4, ..HnswParams::default() };
        let bad_ef_s = HnswParams { ef_search: 0, ..HnswParams::default() };
        for params in [bad_m, bad_ef_c, bad_ef_s] {
            assert!(matches!(
                Hnsw::new(Metric::L2, params),
                Err(Error::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn most_nodes_stay_on_layer_zero() {
        let mut hnsw = Hnsw::new(Metric::L2, HnswParams::default()).unwrap();
        let above_zero = (0..10_000).filter(|_| hnsw.random_level() >= 1).count();
        // Expected about 1/16 = 6.25%, so roughly 625 of 10,000.
        assert!((300..1_000).contains(&above_zero), "got {above_zero}");
    }

    #[test]
    fn first_insert_becomes_the_entry_point() {
        let (_, hnsw) = build(1);
        let (row, level) = hnsw.entry.unwrap();
        assert_eq!(row, 0);
        assert_eq!(level, hnsw.links[0].len() - 1);
        assert_eq!(hnsw.len(), 1);
    }

    #[test]
    #[should_panic(expected = "in order")]
    fn inserting_rows_out_of_order_panics() {
        let mut store = VectorStore::new(DIM).unwrap();
        let mut hnsw = Hnsw::new(Metric::L2, small_params()).unwrap();
        store.push(&[0.0; DIM]).unwrap();
        store.push(&[1.0; DIM]).unwrap();
        hnsw.insert(&store, 1);
    }

    #[test]
    fn graph_invariants_hold() {
        const N: usize = 400;
        let (_, hnsw) = build(N);
        assert_eq!(hnsw.len(), N);

        for (row, layers) in hnsw.links.iter().enumerate() {
            for (level, links) in layers.iter().enumerate() {
                assert!(links.len() <= hnsw.max_links(level), "degree, row {row}");
                let mut seen = HashSet::new();
                for &n in links {
                    assert_ne!(n as usize, row, "self link");
                    assert!((n as usize) < N, "link out of range");
                    assert!(hnsw.links[n as usize].len() > level, "link to a node missing that layer");
                    assert!(seen.insert(n), "duplicate link");
                }
            }
        }

        // The entry point sits on the highest layer in the graph.
        let top = hnsw.links.iter().map(|layers| layers.len() - 1).max().unwrap();
        let (entry_row, entry_level) = hnsw.entry.unwrap();
        assert_eq!(entry_level, top);
        assert_eq!(hnsw.links[entry_row as usize].len() - 1, top);
    }

    #[test]
    fn nearly_every_node_is_reachable_on_layer_zero() {
        const N: usize = 400;
        let (_, hnsw) = build(N);

        let (start, _) = hnsw.entry.unwrap();
        let mut seen = HashSet::from([start]);
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            for &n in &hnsw.links[node as usize][0] {
                if seen.insert(n) {
                    stack.push(n);
                }
            }
        }
        assert!(seen.len() * 100 >= N * 99, "only {} of {N} reachable", seen.len());
    }
}