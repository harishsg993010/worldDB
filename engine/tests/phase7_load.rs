//! Phase 7 load test per CODING_AGENT_PROMPT §6:
//!
//!   "Load test: 1M nodes, P95 read < 500ms, write throughput > 100/sec."
//!
//! Builds a 1M-node graph via bulk_write + deferred ANN, rebuilds the
//! HNSW index in parallel, then probes read latency on three shapes:
//! seed traversal, BM25 text search, and cosine similarity. Also reports
//! effective write throughput (nodes/s + edges/s).
//!
//! Gated on VGW_PERF=1 — do not run in the default test suite. Use
//! `cargo test --release --test phase7_load -- --nocapture`.

use std::time::Instant;

use vgw_engine::types::NodeBuilder;
use vgw_engine::{Direction, Edge, EdgeType, Store, TimeRange};

const N_NODES: usize = 1_000_000;
const N_EDGES: usize = 2_500_000;
const EMBED_DIM: usize = 16;

fn fmt_dur(secs: f64) -> String {
    if !secs.is_finite() {
        return "?".into();
    }
    let s = secs as u64;
    let (h, rest) = (s / 3600, s % 3600);
    let (m, s) = (rest / 60, rest % 60);
    if h > 0 {
        format!("{h}h{m:02}m{s:02}s")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{secs:.2}s")
    }
}

fn synthetic_embedding(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..dim)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn percentile(xs: &[u128], p: f64) -> u128 {
    let mut v: Vec<u128> = xs.to_vec();
    v.sort();
    let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
    v[idx]
}

#[test]
fn million_node_load() {
    if std::env::var("VGW_PERF").ok().as_deref() != Some("1") {
        eprintln!("skip: set VGW_PERF=1 and run with --release");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("load.db");
    let store = Store::open(&path).unwrap();
    store.tune_for_bulk_load().unwrap();
    store.disable_ann();

    let load_start = Instant::now();
    let mut hashes: Vec<vgw_engine::Hash> = Vec::with_capacity(N_NODES);
    let types = ["Entity", "Fact", "Decision", "Topic"];

    store
        .bulk_write(|bw| {
            let step = (N_NODES / 10).max(1);
            let t_nodes = Instant::now();
            for i in 0..N_NODES {
                let t = types[i % types.len()];
                let mut node = NodeBuilder::new(t, format!("n-{i}"), 1_000 + i as i64)
                    .content(format!("row {i} area {}", i % 256))
                    .t_valid(TimeRange {
                        from: 1_000 + i as i64,
                        to: None,
                    })
                    .t_ingested(1_000 + i as i64)
                    .build();
                node.embedding = synthetic_embedding(i as u64, EMBED_DIM);
                bw.store_node(&node)?;
                hashes.push(node.id);
                if (i + 1) % step == 0 || i + 1 == N_NODES {
                    let done = i + 1;
                    let e = t_nodes.elapsed().as_secs_f64();
                    eprintln!(
                        "  nodes {done}/{N_NODES}  {:.0}/s  elapsed {}  eta {}",
                        done as f64 / e.max(0.001),
                        fmt_dur(e),
                        fmt_dur((N_NODES - done) as f64 / (done as f64 / e.max(0.001))),
                    );
                }
            }
            let t_edges = Instant::now();
            let step = (N_EDGES / 10).max(1);
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
            for i in 0..N_EDGES {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let a = (rng >> 33) as usize % N_NODES;
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let b = (rng >> 33) as usize % N_NODES;
                if a == b {
                    continue;
                }
                let e = Edge::new(
                    hashes[a].clone(),
                    hashes[b].clone(),
                    EdgeType::RefersTo,
                    serde_json::Value::Null,
                    TimeRange { from: 1_000, to: None },
                    1_000,
                );
                bw.write_edge(&e, 1_000)?;
                if (i + 1) % step == 0 || i + 1 == N_EDGES {
                    let done = i + 1;
                    let el = t_edges.elapsed().as_secs_f64();
                    eprintln!(
                        "  edges {done}/{N_EDGES}  {:.0}/s  elapsed {}  eta {}",
                        done as f64 / el.max(0.001),
                        fmt_dur(el),
                        fmt_dur((N_EDGES - done) as f64 / (done as f64 / el.max(0.001))),
                    );
                }
            }
            Ok(())
        })
        .unwrap();

    let load_elapsed = load_start.elapsed();
    let ann_start = Instant::now();
    store.rebuild_ann().unwrap();
    let ann_elapsed = ann_start.elapsed();

    let total_writes = N_NODES as f64 + store.edge_count().unwrap() as f64;
    let throughput = total_writes / load_elapsed.as_secs_f64();
    eprintln!(
        "loaded {} nodes + {} edges in {}  (ann rebuild {})",
        N_NODES,
        store.edge_count().unwrap(),
        fmt_dur(load_elapsed.as_secs_f64()),
        fmt_dur(ann_elapsed.as_secs_f64()),
    );
    eprintln!("write throughput: {throughput:.0} writes/sec  (node+edge)");
    assert!(
        throughput >= 100.0,
        "write throughput {throughput:.0}/s below 100/s target"
    );

    // ---- Read latency probes ----
    let mut rng: u64 = 0xCAFE_BABE_DEAD_BEEF;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 33) as usize
    };

    // Warm.
    let _ = store.text_search("row 1", 10).unwrap();
    let _ = store
        .similar_to(&synthetic_embedding(1, EMBED_DIM), 10)
        .unwrap();

    let runs = 100;

    let mut seeds = Vec::with_capacity(runs);
    for _ in 0..runs {
        let seed = hashes[next() % N_NODES].clone();
        let t0 = Instant::now();
        let _ = store
            .query()
            .seed(seed)
            .traverse_dir(Some(EdgeType::RefersTo), Direction::Outgoing)
            .limit(50)
            .execute()
            .unwrap();
        seeds.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&seeds, 0.5);
    let p95 = percentile(&seeds, 0.95);
    eprintln!("[seed 1-hop]   p50={p50}us p95={p95}us");
    assert!(
        p95 < 500_000,
        "seed p95 {p95}us exceeds 500ms target"
    );

    let mut texts = Vec::with_capacity(runs);
    for i in 0..runs {
        let t0 = Instant::now();
        let _ = store.text_search(&format!("area {}", i % 256), 10).unwrap();
        texts.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&texts, 0.5);
    let p95 = percentile(&texts, 0.95);
    eprintln!("[text search]  p50={p50}us p95={p95}us");
    assert!(
        p95 < 500_000,
        "text search p95 {p95}us exceeds 500ms target"
    );

    let mut cosines = Vec::with_capacity(runs);
    for i in 0..runs {
        let v = synthetic_embedding(i as u64 + 9_999, EMBED_DIM);
        let t0 = Instant::now();
        let _ = store.similar_to(&v, 10).unwrap();
        cosines.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&cosines, 0.5);
    let p95 = percentile(&cosines, 0.95);
    eprintln!("[cosine top10] p50={p50}us p95={p95}us");
    assert!(
        p95 < 500_000,
        "cosine p95 {p95}us exceeds 500ms target"
    );
}
