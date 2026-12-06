//! Full exact search: the number your "p95 under about 10 ms at 100k" target
//! is about. Dimension 384 matches bge-small-en.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use quiver_core::{Database, Metric};

const DIM: usize = 384;
const K: usize = 10;
const SIZES: [u64; 2] = [10_000, 100_000];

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

fn bench_search(c: &mut Criterion) {
    for metric in Metric::ALL {
        let mut group = c.benchmark_group(format!("search/{metric}"));
        group.sample_size(20); // each iteration scans the whole database

        for n in SIZES {
            let mut rng = Rng(0x9E37_79B9);
            let mut db = Database::new(DIM, metric).unwrap();
            for id in 0..n {
                db.insert(id, &rng.vector(DIM)).unwrap();
            }
            let query = rng.vector(DIM);

            group.throughput(Throughput::Elements(n)); // reports vectors scanned per second
            group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, _| {
                bench.iter(|| db.search(black_box(&query), K).unwrap());
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_search);
criterion_main!(benches);