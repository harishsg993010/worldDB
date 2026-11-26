//! HNSW index tests:
//!   * top-1 agreement with brute force on synthetic data
//!   * ANN honours enable/disable toggles
//!   * hydrate from SQL on reopen works
//!   * perf smoke: HNSW clearly faster than brute force at 10k nodes

use std::time::Instant;

use vgw_engine::types::NodeBuilder;
use vgw_engine::{Store, TimeRange};

const DIM: usize = 16;

fn rand_vec(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..DIM)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn store_many(store: &Store, n: usize) {
    store
        .bulk_write(|bw| {
            for i in 0..n {
                let mut node = NodeBuilder::new("Entity", format!("n-{i}"), i as i64 + 1)
                    .content(format!("item {i}"))
                    .t_valid(TimeRange {
                        from: i as i64 + 1,
                        to: None,
                    })
                    .t_ingested(i as i64 + 1)
                    .build();
                node.embedding = rand_vec(i as u64 + 1);
                bw.store_node(&node)?;
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn ann_top1_matches_brute_force() {
    // HNSW is approximate — exact top-1 match is not guaranteed. The property
    // we test is high recall: ANN's top-1 must be in brute-force's top-5 with
    // a similarity gap well under the magnitudes we actually care about.
    let store = Store::in_memory().unwrap();
    store_many(&store, 500);

    let mut exact_hits = 0;
    let mut top5_hits = 0;
    for seed in 10..30 {
        let q = rand_vec(10_000 + seed);
        let bf = store.similar_to_brute_force(&q, 5).unwrap();
        let ann = store.similar_to(&q, 1).unwrap();
        assert!(!bf.is_empty());
        assert!(!ann.is_empty());

        if ann[0].0 == bf[0].0 {
            exact_hits += 1;
            top5_hits += 1;
            continue;
        }
        let in_top5 = bf.iter().any(|(h, _)| *h == ann[0].0);
        if in_top5 {
            top5_hits += 1;
        }
        let gap = bf[0].1 - ann[0].1;
        assert!(
            gap.abs() < 0.05,
            "ann top-1 gap vs brute-force top-1 too large: {gap}"
        );
    }
    assert!(top5_hits >= 18, "ann recall@5 = {top5_hits}/20 — too low");
    assert!(exact_hits >= 10, "ann exact top-1 = {exact_hits}/20 — too low");
}

#[test]
fn ann_disabled_falls_back_to_brute_force() {
    let store = Store::in_memory().unwrap();
    store_many(&store, 200);
    assert!(store.ann_size() > 0);
    store.disable_ann();
    assert_eq!(store.ann_size(), 0);

    // similar_to still works.
    let q = rand_vec(424242);
    let hits = store.similar_to(&q, 5).unwrap();
    assert_eq!(hits.len(), 5);
}

#[test]
fn ann_hydrates_on_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("ann.db");

    {
        let store = Store::open(&path).unwrap();
        store_many(&store, 100);
        assert!(store.ann_size() >= 100);
    }

    // Reopen — index must rehydrate from SQL.
    let store = Store::open(&path).unwrap();
    assert!(store.ann_size() >= 100, "ann should rebuild from embeddings table");

    let q = rand_vec(9999);
    let ann_hits = store.similar_to(&q, 3).unwrap();
    let bf_hits = store.similar_to_brute_force(&q, 5).unwrap();
    // HNSW is approximate — ann top-1 should land inside brute-force's top-5
    // with high probability even after a non-deterministic parallel rebuild.
    assert!(
        bf_hits.iter().any(|(h, _)| *h == ann_hits[0].0),
        "ann top-1 must be in brute-force top-5 after reopen"
    );
}

#[test]
fn ann_faster_than_brute_force() {
    if std::env::var("VGW_PERF").ok().as_deref() != Some("1") {
        eprintln!("skip: set VGW_PERF=1 to run the ANN perf smoke");
        return;
    }
    let store = Store::in_memory().unwrap();
    store_many(&store, 10_000);
    assert!(store.ann_size() >= 10_000);

    let q = rand_vec(77777);
    // Warm both paths.
    let _ = store.similar_to(&q, 10).unwrap();
    let _ = store.similar_to_brute_force(&q, 10).unwrap();

    let t0 = Instant::now();
    for i in 0..50 {
        let _ = store.similar_to(&rand_vec(1_000 + i), 10).unwrap();
    }
    let ann_ms = t0.elapsed().as_micros() / 50;

    let t0 = Instant::now();
    for i in 0..50 {
        let _ = store.similar_to_brute_force(&rand_vec(1_000 + i), 10).unwrap();
    }
    let bf_ms = t0.elapsed().as_micros() / 50;

    eprintln!("[ann perf] ann={ann_ms}us  brute={bf_ms}us  speedup={:.1}x", bf_ms as f64 / ann_ms.max(1) as f64);
    assert!(
        ann_ms < bf_ms,
        "ANN ({ann_ms}us) should beat brute force ({bf_ms}us) at 10k nodes"
    );
}
