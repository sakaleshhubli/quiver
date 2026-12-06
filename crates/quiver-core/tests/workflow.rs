//! End-to-end behaviour through the public API only.

use quiver_core::{Database, Metric, SearchHit, UpsertOutcome};

fn ids(hits: &[SearchHit]) -> Vec<u64> {
    hits.iter().map(|hit| hit.id).collect()
}

/// These vectors and queries are chosen so that all three metrics agree on
/// the order, including ties (which fall back to insertion order).
#[test]
fn full_flow_gives_the_same_ordering_for_every_metric() {
    for metric in Metric::ALL {
        let mut db = Database::new(2, metric).unwrap();
        db.insert(1, &[1.0, 0.0]).unwrap();
        db.insert(2, &[0.0, 1.0]).unwrap();
        db.insert(3, &[1.0, 1.0]).unwrap();
        assert_eq!(ids(&db.search(&[1.0, 0.0], 3).unwrap()), vec![1, 3, 2], "{metric}");

        // Move id 2 next to the query.
        db.upsert(2, &[1.0, 0.1]).unwrap();
        assert_eq!(ids(&db.search(&[1.0, 0.0], 3).unwrap()), vec![1, 2, 3], "{metric}");

        // Remove the best match.
        db.delete(1).unwrap();
        assert_eq!(ids(&db.search(&[1.0, 0.0], 3).unwrap()), vec![2, 3], "{metric}");
        assert_eq!(db.len(), 2);
        assert!(db.get(1).is_none());
    }
}

#[test]
fn upsert_reports_whether_it_inserted_or_replaced() {
    let mut db = Database::new(2, Metric::Dot).unwrap();
    assert_eq!(db.upsert(1, &[1.0, 0.0]).unwrap(), UpsertOutcome::Inserted);
    assert_eq!(db.upsert(1, &[2.0, 0.0]).unwrap(), UpsertOutcome::Replaced);
    assert_eq!(db.len(), 1);
    assert_eq!(db.get(1), Some(&[2.0, 0.0][..]));
}

#[test]
fn cosine_stores_unit_length_vectors() {
    let mut db = Database::new(2, Metric::Cosine).unwrap();
    db.insert(1, &[3.0, 4.0]).unwrap();
    let stored = db.get(1).unwrap();
    let length = (stored[0] * stored[0] + stored[1] * stored[1]).sqrt();
    assert!((length - 1.0).abs() < 1e-6);
}

#[test]
fn deleted_id_can_be_reinserted() {
    let mut db = Database::new(2, Metric::Dot).unwrap();
    db.insert(1, &[1.0, 0.0]).unwrap();
    db.delete(1).unwrap();
    db.insert(1, &[0.0, 5.0]).unwrap();

    assert_eq!(db.len(), 1);
    assert_eq!(db.get(1), Some(&[0.0, 5.0][..]));
    assert_eq!(ids(&db.search(&[0.0, 1.0], 5).unwrap()), vec![1]);
}