//! Cost of one score between two vectors, at common embedding sizes.
//!
//! Goes through `Metric::score`, which is public, so the library API does
//! not need to change just to be benchmarked.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use quiver_core::Metric;

const DIMS: [usize; 3] = [128, 384, 768];

/// Tiny deterministic generator, so benchmarks need no extra dependency.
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

fn bench_score(c: &mut Criterion) {
    // Cosine scores with the same dot product as `Dot`, so it is not repeated.
    for metric in [Metric::Dot, Metric::L2] {
        let mut group = c.benchmark_group(format!("score/{metric}"));
        for dim in DIMS {
            let mut rng = Rng(0x9E37_79B9);
            let a = rng.vector(dim);
            let b = rng.vector(dim);
            group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |bench, _| {
                bench.iter(|| metric.score(black_box(&a), black_box(&b)));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_score);
criterion_main!(benches);