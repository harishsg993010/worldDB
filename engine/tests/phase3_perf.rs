//! Phase 3 perf test per §6:
//!   "P95 query latency < 300ms on a 100k-node graph (match Graphiti's bar)"
//!
//! Loads 100k entity/fact/decision nodes with synthetic 16-dim embeddings
//! and a dense refers_to graph, then runs three canonical query shapes 100x
//! each: seed traversal, BM25 text lookup, and cosine top-k. Emits P50/P95.
//!
//! Skipped unless `VGW_PERF=1`. Release mode is required for meaningful
//! numbers (`cargo test --release --test phase3_perf`).

use std::time::Instant;

use vgw_engine::types::NodeBuilder;
use vgw_engine::{Direction, Edge, EdgeType, Store, TimeRange};

const N_NODES: usize = 100_000;
const N_EDGES: usize = 250_000;
const EMBED_DIM: usize = 16;

fn synthetic_embedding(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..dim)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn percentile(xs: &[u128], p: f64) -> u128 {
    let mut sorted: Vec<u128> = xs.to_vec();
    sorted.sort();
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx]
}

fn fmt_eta(secs: f64) -> String {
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
        format!("{s}s")
    }
}

fn load_graph(store: &Store) -> Vec<vgw_engine::Hash> {
    let types = ["Entity", "Fact", "Decision", "Topic"];
    let mut hashes = Vec::with_capacity(N_NODES);
    store
        .bulk_write(|bw| {
            let t_start = Instant::now();
            let step = (N_NODES / 20).max(1);
            for i in 0..N_NODES {
                let t = types[i % types.len()];
                let mut n = NodeBuilder::new(t, format!("node-{i}"), 1000 + i as i64)
                    .content(format!(
                        "content body for node {i} describing area {}",
                        i % 64
                    ))
                    .t_valid(TimeRange {
                        from: 1000 + i as i64,
                        to: None,
                    })
                    .t_ingested(1000 + i as i64)
                    .build();
                n.embedding = synthetic_embedding(i as u64, EMBED_DIM);
                bw.store_node(&n)?;
                hashes.push(n.id);
                if (i + 1) % step == 0 || i + 1 == N_NODES {
                    let done = i + 1;
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let rate = done as f64 / elapsed.max(0.001);
                    let eta = (N_NODES - done) as f64 / rate.max(0.001);
                    eprintln!(
                        "  nodes {done}/{N_NODES}  {rate:.0}/s  elapsed {}  eta {}",
                        fmt_eta(elapsed),
                        fmt_eta(eta),
                    );
                }
            }
            let t_edges = Instant::now();
            let step = (N_EDGES / 20).max(1);
            let mut state = 0x9E3779B97F4A7C15u64;
            for i in 0..N_EDGES {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let a = (state >> 33) as usize % N_NODES;
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let b = (state >> 33) as usize % N_NODES;
                if a == b {
                    continue;
                }
                let e = Edge::new(
                    hashes[a].clone(),
                    hashes[b].clone(),
                    EdgeType::RefersTo,
                    serde_json::Value::Null,
                    TimeRange { from: 1000, to: None },
                    1000,
                );
                bw.write_edge(&e, 1000)?;
                if (i + 1) % step == 0 || i + 1 == N_EDGES {
                    let done = i + 1;
                    let elapsed = t_edges.elapsed().as_secs_f64();
                    let rate = done as f64 / elapsed.max(0.001);
                    let eta = (N_EDGES - done) as f64 / rate.max(0.001);
                    eprintln!(
                        "  edges {done}/{N_EDGES}  {rate:.0}/s  elapsed {}  eta {}",
                        fmt_eta(elapsed),
                        fmt_eta(eta),
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    hashes
}

#[test]
fn p95_latency_budget() {
    if std::env::var("VGW_PERF").ok().as_deref() != Some("1") {
        eprintln!("skip: set VGW_PERF=1 and run with --release to measure");
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("perf.db");
    let store = Store::open(&path).unwrap();
    store.tune_for_bulk_load().unwrap();
    // Defer ANN construction — per-row HNSW insert during bulk_write
    // dominates the load. Rebuild in parallel after commit.
    store.disable_ann();

    let start = Instant::now();
    let hashes = load_graph(&store);
    let load_elapsed = start.elapsed();
    let rebuild = Instant::now();
    store.rebuild_ann().unwrap();
    let rebuild_elapsed = rebuild.elapsed();
    eprintln!(
        "loaded {} nodes + {} edges in {:?}  (ann rebuild {:?})",
        N_NODES,
        store.edge_count().unwrap(),
        load_elapsed,
        rebuild_elapsed,
    );

    // Warm BM25 and cosine indexes.
    let _ = store.text_search("node", 10).unwrap();
    let _ = store
        .similar_to(&synthetic_embedding(42, EMBED_DIM), 10)
        .unwrap();

    let mut rng_state = 0xCAFEBABEu64;
    let mut next_rng = || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng_state >> 33) as usize
    };

    let runs = 100;

    // Shape 1: 2-hop traversal from a seed.
    let mut ts = Vec::with_capacity(runs);
    for _ in 0..runs {
        let seed = hashes[next_rng() % N_NODES].clone();
        let t0 = Instant::now();
        let _ = store
            .query()
            .seed(seed)
            .traverse_dir(Some(EdgeType::RefersTo), Direction::Outgoing)
            .filter_type("Decision")
            .limit(50)
            .execute()
            .unwrap();
        ts.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&ts, 0.5);
    let p95 = percentile(&ts, 0.95);
    eprintln!("[seed 2-hop]   p50={}us p95={}us", p50, p95);
    assert!(p95 < 300_000, "seed traversal p95 {}us > 300ms", p95);

    // Shape 2: BM25 text lookup.
    let mut ts = Vec::with_capacity(runs);
    for i in 0..runs {
        let area = i % 64;
        let t0 = Instant::now();
        let _ = store.text_search(&format!("area {area}"), 10).unwrap();
        ts.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&ts, 0.5);
    let p95 = percentile(&ts, 0.95);
    eprintln!("[text search]  p50={}us p95={}us", p50, p95);
    assert!(p95 < 300_000, "text search p95 {}us > 300ms", p95);

    // Shape 3: cosine top-10 (brute-force baseline).
    let mut ts = Vec::with_capacity(runs);
    for i in 0..runs {
        let vec = synthetic_embedding(i as u64 + 9999, EMBED_DIM);
        let t0 = Instant::now();
        let _ = store.similar_to(&vec, 10).unwrap();
        ts.push(t0.elapsed().as_micros());
    }
    let p50 = percentile(&ts, 0.5);
    let p95 = percentile(&ts, 0.95);
    eprintln!("[cosine top10] p50={}us p95={}us", p50, p95);
    // Brute-force cosine at 100k×16 should land well inside budget;
    // assert loose so a proper ANN upgrade can replace it later.
    assert!(p95 < 300_000, "similar_to p95 {}us > 300ms", p95);
}
