//! The math behind each metric.
//!
//! Every function here is a hot loop, so none of them returns a `Result`.
//! The database checks dimensions and values once, at its API boundary, and
//! the length checks in this file are `debug_assert`s that cost nothing in
//! release builds.
//!
//! `dot` and `l2_squared` add up their products in `LANES` independent
//! running sums instead of one. A single sum forces every addition to wait
//! for the previous one, because float addition is not associative and the
//! compiler may not reorder it. Independent sums break that chain and let
//! the CPU (and the auto-vectorizer) work on several numbers at once.
//! The side effect is that the last digits of a result can differ slightly
//! from a plain left-to-right sum.

use crate::error::{Error, Result};
use crate::metric::Metric;

/// How many numbers are processed per step, each with its own running sum.
const LANES: usize = 8;

/// Dot product: `a₁b₁ + a₂b₂ + ... + aₙbₙ`.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "vectors must have the same length");

    // `as_chunks` gives fixed-size arrays, so the compiler knows each chunk
    // holds exactly `LANES` numbers and needs no bounds checks.
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();

    let mut lanes = [0.0f32; LANES];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            lanes[i] += x[i] * y[i];
        }
    }

    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// Squared L2 distance: `(a₁−b₁)² + ... + (aₙ−bₙ)²`.
///
/// The square root is skipped on purpose. It never changes the ordering,
/// so comparing squared distances ranks candidates identically for less work.
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "vectors must have the same length");

    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();

    let mut lanes = [0.0f32; LANES];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            let diff = x[i] - y[i];
            lanes[i] += diff * diff;
        }
    }

    let tail: f32 = a_tail
        .iter()
        .zip(b_tail)
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum();
    lanes.iter().sum::<f32>() + tail
}

/// Rejects NaN and infinite values, reporting the first bad position.
pub fn validate(v: &[f32]) -> Result<()> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(index) => Err(Error::NonFiniteValue { index }),
        None => Ok(()),
    }
}

/// Scales `v` to length 1, in place.
///
/// Fails with `NonFiniteValue` if `v` holds NaN or infinity, and with
/// `ZeroVector` if its length is 0 (there is no direction to keep).
pub fn normalize(v: &mut [f32]) -> Result<()> {
    validate(v)?;
    let length = dot(v, v).sqrt();
    if length == 0.0 {
        return Err(Error::ZeroVector);
    }
    for x in v.iter_mut() {
        *x /= length;
    }
    Ok(())
}

impl Metric {
    /// Scores how well `b` matches `a`. A higher score is always a better match.
    ///
    /// - `Cosine` is a plain dot product, so both vectors must already be
    ///   normalized. The database guarantees this on insert and on search.
    /// - `Dot` is the raw dot product.
    /// - `L2` is `-L2²`, negated so that "higher is better" holds here too.
    ///
    /// This lives in `distance.rs` rather than `metric.rs` so that `metric.rs`
    /// stays a pure label with no math in it.
    pub fn score(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::Cosine | Metric::Dot => dot(a, b),
            Metric::L2 => -l2_squared(a, b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The worked example from the devlog.
    const Q: [f32; 2] = [1.0, 0.0];
    const A: [f32; 2] = [2.0, 0.0];
    const B: [f32; 2] = [0.6, 0.8];

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn dot_matches_hand_computed_values() {
        assert_close(dot(&Q, &A), 2.0);
        assert_close(dot(&Q, &B), 0.6);
    }

    #[test]
    fn l2_squared_matches_hand_computed_values() {
        assert_close(l2_squared(&Q, &A), 1.0);
        assert_close(l2_squared(&Q, &B), 0.8);
        assert_close(l2_squared(&Q, &Q), 0.0);
    }

    #[test]
    fn dot_prefers_a_and_l2_prefers_b() {
        // The metric changes the answer, not just the speed.
        assert!(Metric::Dot.score(&Q, &A) > Metric::Dot.score(&Q, &B));
        assert!(Metric::L2.score(&Q, &B) > Metric::L2.score(&Q, &A));
    }

    #[test]
    fn l2_score_is_negated_squared_distance() {
        assert_close(Metric::L2.score(&Q, &A), -1.0);
        assert_close(Metric::L2.score(&Q, &Q), 0.0);
    }

    #[test]
    fn cosine_score_on_normalized_vectors_is_the_angle() {
        let mut a = A;
        normalize(&mut a).unwrap();
        assert_close(Metric::Cosine.score(&Q, &a), 1.0); // same direction
        assert_close(Metric::Cosine.score(&Q, &B), 0.6);
    }

    #[test]
    fn normalize_scales_to_length_one() {
        let mut v = [3.0, 4.0];
        normalize(&mut v).unwrap();
        assert_close(v[0], 0.6);
        assert_close(v[1], 0.8);
        assert_close(dot(&v, &v), 1.0);
    }

    #[test]
    fn normalize_rejects_a_zero_vector() {
        let mut v = [0.0, 0.0, 0.0];
        assert!(matches!(normalize(&mut v), Err(Error::ZeroVector)));
    }

    #[test]
    fn normalize_rejects_non_finite_values() {
        let mut v = [1.0, f32::NAN];
        assert!(matches!(
            normalize(&mut v),
            Err(Error::NonFiniteValue { index: 1 })
        ));
    }

    #[test]
    fn validate_reports_the_first_bad_position() {
        assert!(validate(&[1.0, 2.0, 3.0]).is_ok());
        assert!(matches!(
            validate(&[1.0, f32::INFINITY, f32::NAN]),
            Err(Error::NonFiniteValue { index: 1 })
        ));
    }

    /// Deterministic test vector, different for each `seed`.
    fn sample(len: usize, seed: f32) -> Vec<f32> {
        (0..len).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
    }

    /// Every length from empty to well past two full chunks, so the tail
    /// (0 to 7 leftover numbers) is exercised in every size.
    #[test]
    fn dot_and_l2_match_a_plain_f64_sum_at_every_length() {
        for len in 0..=40 {
            let a = sample(len, 1.0);
            let b = sample(len, 2.0);

            let want_dot: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let want_l2: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
                .sum();

            assert!((dot(&a, &b) as f64 - want_dot).abs() < 1e-4, "dot, len {len}");
            assert!(
                (l2_squared(&a, &b) as f64 - want_l2).abs() < 1e-4,
                "l2, len {len}"
            );
        }
    }

    #[test]
    fn real_embedding_sizes_match_a_plain_f64_sum() {
        for len in [128, 384, 768] {
            let a = sample(len, 3.0);
            let b = sample(len, 4.0);
            let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            assert!((dot(&a, &b) as f64 - want).abs() < 1e-3, "len {len}");
        }
    }
}