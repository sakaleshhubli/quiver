//! A bounded heap that keeps the `k` best-scoring rows seen so far.
//!
//! Scanning n rows costs about `n * log k` instead of the `n * log n` of
//! sorting everything, and memory stays at `k` entries.
//!
//! Higher scores are better. When two scores are equal, the lower row
//! number wins, so results are identical on every run.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// A scored row. Ordering means "better is greater".
#[derive(Debug, Clone, Copy)]
struct Candidate {
    row: u32,
    score: f32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // `total_cmp` gives floats a total order, so the heap never panics.
        // On a tie the lower row is "greater", meaning better.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.row.cmp(&self.row))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

pub struct TopK {
    k: usize,
    /// `Reverse` turns Rust's max-heap into a min-heap, so the top of the
    /// heap is always the worst of the current best `k`.
    heap: BinaryHeap<Reverse<Candidate>>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self { k, heap: BinaryHeap::new() }
    }

    /// Offers a row. It is kept only if it is among the best `k` so far.
    pub fn push(&mut self, row: u32, score: f32) {
        if self.k == 0 {
            return;
        }
        // Adding 0.0 turns -0.0 into 0.0, which `total_cmp` would otherwise
        // treat as two different scores.
        let candidate = Candidate { row, score: score + 0.0 };

        if self.heap.len() < self.k {
            self.heap.push(Reverse(candidate));
        } else if let Some(Reverse(worst)) = self.heap.peek() {
            if candidate > *worst {
                self.heap.pop();
                self.heap.push(Reverse(candidate));
            }
        }
    }
        /// Combines two heaps into one that holds the best `k` of both.
    ///
    /// Because every candidate has a total order (score, then lower row),
    /// the result is the same however the rows were split between heaps.
    pub fn merge(mut self, other: TopK) -> TopK {
        for Reverse(c) in other.heap {
            self.push(c.row, c.score);
        }
        self
    }

    /// Consumes the heap and returns `(row, score)` pairs, best first.
    pub fn into_sorted(self) -> Vec<(u32, f32)> {
        // Ascending order of `Reverse<Candidate>` is descending order of
        // `Candidate`, which is best first.
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(c)| (c.row, c.score))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_k_best_sorted_best_first() {
        let mut top = TopK::new(3);
        for (row, score) in [(0, 0.1), (1, 0.9), (2, 0.5), (3, 0.7), (4, 0.2)] {
            top.push(row, score);
        }
        assert_eq!(top.into_sorted(), vec![(1, 0.9), (3, 0.7), (2, 0.5)]);
    }

    #[test]
    fn fewer_than_k_candidates_returns_them_all() {
        let mut top = TopK::new(10);
        top.push(0, 1.0);
        top.push(1, 2.0);
        assert_eq!(top.into_sorted(), vec![(1, 2.0), (0, 1.0)]);
    }

    #[test]
    fn ties_prefer_the_lower_row() {
        let mut top = TopK::new(2);
        for row in [3, 1, 2, 0] {
            top.push(row, 1.0);
        }
        assert_eq!(top.into_sorted(), vec![(0, 1.0), (1, 1.0)]);
    }

    #[test]
    fn k_zero_keeps_nothing() {
        let mut top = TopK::new(0);
        top.push(0, 1.0);
        assert!(top.into_sorted().is_empty());
    }

    #[test]
    fn negative_scores_rank_correctly() {
        // L2 scores are negative: closer to zero is better.
        let mut top = TopK::new(2);
        top.push(0, -4.0);
        top.push(1, -0.5);
        top.push(2, -2.0);
        assert_eq!(top.into_sorted(), vec![(1, -0.5), (2, -2.0)]);
    }
        #[test]
    fn merge_equals_one_heap_fed_everything() {
        let items = [(0, 0.3), (1, 0.9), (2, 0.9), (3, 0.1), (4, 0.5), (5, 0.9)];
        let mut whole = TopK::new(3);
        let mut left = TopK::new(3);
        let mut right = TopK::new(3);
        for (i, &(row, score)) in items.iter().enumerate() {
            whole.push(row, score);
            if i < 3 {
                left.push(row, score);
            } else {
                right.push(row, score);
            }
        }
        assert_eq!(left.merge(right).into_sorted(), whole.into_sorted());
    }
}