//! Every way the public API can reject input, and what it leaves behind.

use quiver_core::{Database, Error, Metric};

fn dot_db() -> Database {
    Database::new(2, Metric::Dot).unwrap()
}

#[test]
fn zero_dimension_is_rejected() {
    assert!(matches!(
        Database::new(0, Metric::Cosine),
        Err(Error::InvalidDimension)
    ));
}

#[test]
fn wrong_length_is_rejected_on_insert_upsert_and_search() {
    let mut db = dot_db();
    let bad = [1.0, 2.0, 3.0];
    assert!(matches!(
        db.insert(1, &bad),
        Err(Error::DimensionMismatch { expected: 2, actual: 3 })
    ));
    assert!(matches!(
        db.upsert(1, &bad),
        Err(Error::DimensionMismatch { expected: 2, actual: 3 })
    ));
    assert!(matches!(
        db.search(&bad, 1),
        Err(Error::DimensionMismatch { expected: 2, actual: 3 })
    ));
}

#[test]
fn nan_and_infinity_are_rejected_for_every_metric() {
    for metric in Metric::ALL {
        let mut db = Database::new(2, metric).unwrap();
        assert!(matches!(
            db.insert(1, &[f32::INFINITY, 1.0]),
            Err(Error::NonFiniteValue { index: 0 })
        ));
        assert!(matches!(
            db.insert(1, &[1.0, f32::NAN]),
            Err(Error::NonFiniteValue { index: 1 })
        ));
        assert!(db.is_empty());
    }
}

#[test]
fn zero_vector_is_rejected_only_under_cosine() {
    let mut cosine = Database::new(2, Metric::Cosine).unwrap();
    assert!(matches!(
        cosine.insert(1, &[0.0, 0.0]),
        Err(Error::ZeroVector)
    ));

    for metric in [Metric::Dot, Metric::L2] {
        let mut db = Database::new(2, metric).unwrap();
        db.insert(1, &[0.0, 0.0]).unwrap();
        assert_eq!(db.len(), 1);
    }
}

#[test]
fn duplicate_insert_fails_but_upsert_replaces() {
    let mut db = dot_db();
    db.insert(1, &[1.0, 0.0]).unwrap();
    assert!(matches!(
        db.insert(1, &[2.0, 0.0]),
        Err(Error::IdAlreadyExists(1))
    ));
    db.upsert(1, &[2.0, 0.0]).unwrap();
    assert_eq!(db.get(1), Some(&[2.0, 0.0][..]));
}

#[test]
fn delete_unknown_id_fails() {
    let mut db = dot_db();
    assert!(matches!(db.delete(42), Err(Error::IdNotFound(42))));
}

#[test]
fn search_with_k_zero_fails() {
    let db = dot_db();
    assert!(matches!(db.search(&[1.0, 0.0], 0), Err(Error::InvalidK)));
}

#[test]
fn failed_operations_leave_the_database_unchanged() {
    let mut db = dot_db();
    db.insert(1, &[1.0, 0.0]).unwrap();

    let _ = db.insert(1, &[9.0, 9.0]); // duplicate
    let _ = db.insert(2, &[1.0, 2.0, 3.0]); // wrong length
    let _ = db.upsert(3, &[f32::NAN, 0.0]); // not finite
    let _ = db.delete(99); // unknown id

    assert_eq!(db.len(), 1);
    assert_eq!(db.get(1), Some(&[1.0, 0.0][..]));
    let hits = db.search(&[1.0, 0.0], 10).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 1);
}