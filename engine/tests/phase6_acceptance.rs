//! Phase 6 acceptance per CODING_AGENT_PROMPT §6:
//!
//!   "Ingest 1000 conversational turns over a simulated month. Without
//!    consolidation, top-level world queries should get slower; with
//!    consolidation, they should stay fast because queries hit summary
//!    nodes by default and only descend on demand."
//!
//! Structure:
//!   corpus (Corpus)
//!   └── topic-0..99 (Topic)  — 100 of them
//!       └── fact-0..9 (Fact) — 10 per topic, 1000 total
//!
//! Post-consolidate each topic gains a Summary child that also `contains`
//! the 10 detail facts. A summary-level traversal then returns 100 nodes
//! instead of 1000 — that's the "default-depth view" the spec describes.

use std::time::Instant;

use vgw_engine::types::NodeBuilder;
use vgw_engine::{
    ConcatSummarizer, ConsolidateOpts, Direction, Edge, EdgeType, Store, TimeRange,
};

const N_TOPICS: usize = 100;
const FACTS_PER_TOPIC: usize = 10;

fn build_corpus() -> (Store, vgw_engine::Hash, Vec<vgw_engine::Hash>) {
    let store = Store::in_memory().unwrap();
    store.disable_ann();

    let mut topic_ids = Vec::with_capacity(N_TOPICS);

    // Build leaves + topics first, then the corpus pointing at topics.
    let mut topic_fact_map: Vec<(String, Vec<vgw_engine::Hash>)> = Vec::new();

    store
        .bulk_write(|bw| {
            // 30 days of turns; spread 1000 turns roughly evenly.
            let day_secs = 86_400_i64;
            for t in 0..N_TOPICS {
                let mut facts = Vec::with_capacity(FACTS_PER_TOPIC);
                for f in 0..FACTS_PER_TOPIC {
                    let seq = (t * FACTS_PER_TOPIC + f) as i64;
                    let ts = 1_700_000_000 + seq * (day_secs / (N_TOPICS as i64));
                    let node = NodeBuilder::new(
                        "Fact",
                        format!("t{t}-f{f}"),
                        ts,
                    )
                    .content(format!("fact {f} in topic {t}"))
                    .t_valid(TimeRange { from: ts, to: None })
                    .t_ingested(ts)
                    .build();
                    bw.store_node(&node)?;
                    facts.push(node.id.clone());
                }
                topic_fact_map.push((format!("topic-{t}"), facts));
            }
            Ok(())
        })
        .unwrap();

    // Now build topic + corpus nodes. Topics need fact hashes as children,
    // which is already computed.
    for (name, facts) in &topic_fact_map {
        let topic = NodeBuilder::new("Topic", name, 1_700_000_000)
            .content(format!("{name} topic bucket"))
            .t_valid(TimeRange {
                from: 1_700_000_000,
                to: None,
            })
            .t_ingested(1_700_000_000)
            .children(facts.clone())
            .build();
        store.store_node(&topic).unwrap();
        topic_ids.push(topic.id);
    }

    let corpus = NodeBuilder::new("Corpus", "month-of-chat", 1_700_000_000)
        .content("all ingested topics for the month")
        .t_valid(TimeRange {
            from: 1_700_000_000,
            to: None,
        })
        .t_ingested(1_700_000_000)
        .children(topic_ids.clone())
        .build();
    store.store_node(&corpus).unwrap();

    (store, corpus.id, topic_ids)
}

#[test]
fn consolidation_shrinks_default_depth_view() {
    let (store, corpus_id, topic_ids) = build_corpus();

    // Before: descend from corpus through topics into all facts. This is
    // the "detail" traversal. Count nodes.
    let detail = store
        .query()
        .seed(corpus_id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing) // topics
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing) // facts
        .filter_type("Fact")
        .execute()
        .unwrap();
    assert_eq!(
        detail.nodes.len(),
        N_TOPICS * FACTS_PER_TOPIC,
        "detail traversal should see all 1000 facts"
    );

    // Before consolidation: no summaries exist.
    let pre_summaries = store
        .query()
        .seed(corpus_id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing) // topics
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing) // summaries (none yet)
        .filter_type("Summary")
        .execute()
        .unwrap();
    assert!(pre_summaries.nodes.is_empty());

    // Consolidate.
    let now = 1_700_000_000 + 86_400 * 60; // simulate running 60 days later
    let report = store
        .consolidate(
            None,
            &ConcatSummarizer::default(),
            &ConsolidateOpts {
                min_age_secs: 0,
                max_summaries: N_TOPICS,
                summarizable_types: vec!["Topic".into()],
                min_children: 2,
                infer_edges: false,
            },
            now,
        )
        .unwrap();
    assert_eq!(
        report.summaries_created.len(),
        N_TOPICS,
        "one summary per topic"
    );
    assert_eq!(report.candidates_scanned, N_TOPICS);

    // After: the summary-first view traverses corpus → topics → summaries.
    // That's 100 nodes instead of 1000. "Queries hit summary nodes by
    // default" — the default depth view is the summary layer.
    let post_summaries = store
        .query()
        .seed(corpus_id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .filter_type("Summary")
        .execute()
        .unwrap();
    assert_eq!(post_summaries.nodes.len(), N_TOPICS);

    // Detail is still reachable "on demand".
    let detail_post = store
        .query()
        .seed(corpus_id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .filter_type("Fact")
        .execute()
        .unwrap();
    assert_eq!(
        detail_post.nodes.len(),
        N_TOPICS * FACTS_PER_TOPIC,
        "detail is preserved — only the default view changes"
    );

    // Time the two views. Use median over enough runs to shrug off
    // process-noise when this test runs alongside the workspace's other
    // parallel suites.
    let runs = 9;
    let mut detail_ts: Vec<u128> = (0..runs)
        .map(|_| {
            let t0 = Instant::now();
            let _ = store
                .query()
                .seed(corpus_id.clone())
                .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
                .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
                .filter_type("Fact")
                .execute()
                .unwrap();
            t0.elapsed().as_micros()
        })
        .collect();
    let mut summary_ts: Vec<u128> = (0..runs)
        .map(|_| {
            let t0 = Instant::now();
            let _ = store
                .query()
                .seed(corpus_id.clone())
                .prefer_summaries()
                .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
                .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
                .execute()
                .unwrap();
            t0.elapsed().as_micros()
        })
        .collect();
    detail_ts.sort();
    summary_ts.sort();
    let t_detail = detail_ts[runs / 2];
    let t_summary = summary_ts[runs / 2];
    eprintln!(
        "[phase6] detail={t_detail}us  summary={t_summary}us  ratio={:.1}x",
        t_detail as f64 / t_summary.max(1) as f64
    );
    assert!(
        t_summary * 2 <= t_detail,
        "summary view should be ≥2x faster: detail={t_detail}us summary={t_summary}us"
    );

    // Re-running consolidate must be idempotent — already-summarized
    // topics are skipped.
    let r2 = store
        .consolidate(
            None,
            &ConcatSummarizer::default(),
            &ConsolidateOpts {
                min_age_secs: 0,
                max_summaries: N_TOPICS,
                summarizable_types: vec!["Topic".into()],
                min_children: 2,
                infer_edges: false,
            },
            now,
        )
        .unwrap();
    assert!(
        r2.summaries_created.is_empty(),
        "consolidate must not duplicate summaries"
    );
    // Sanity: unused topic_ids reference to keep them alive for the test.
    let _ = topic_ids.len();
}

#[test]
fn infer_transitive_edges_closes_causes_chain() {
    let store = Store::in_memory().unwrap();
    let a = NodeBuilder::new("Event", "a", 1).build();
    let b = NodeBuilder::new("Event", "b", 1).build();
    let c = NodeBuilder::new("Event", "c", 1).build();
    store.store_node(&a).unwrap();
    store.store_node(&b).unwrap();
    store.store_node(&c).unwrap();

    let mk = |from, to| {
        Edge::new(
            from,
            to,
            EdgeType::Causes,
            serde_json::Value::Null,
            TimeRange { from: 1, to: None },
            1,
        )
    };
    store.write_edge(&mk(a.id.clone(), b.id.clone()), 1).unwrap();
    store.write_edge(&mk(b.id.clone(), c.id.clone()), 1).unwrap();

    let inferred = store.infer_transitive_edges(10).unwrap();
    assert_eq!(inferred.len(), 1, "exactly one transitive edge a→c");
    // Running again should produce no new edges (closure reached).
    let second = store.infer_transitive_edges(10).unwrap();
    assert!(second.is_empty());

    // The inferred edge is reachable via traversal.
    let reached = store
        .query()
        .seed(a.id.clone())
        .traverse_dir(Some(EdgeType::Causes), Direction::Outgoing)
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> = reached.nodes.iter().map(|n| n.id.clone()).collect();
    assert!(ids.contains(&b.id));
    assert!(ids.contains(&c.id));
}

#[test]
fn consolidate_respects_age_threshold() {
    let store = Store::in_memory().unwrap();
    let f1 = NodeBuilder::new("Fact", "f1", 1_000)
        .t_ingested(1_000)
        .build();
    let f2 = NodeBuilder::new("Fact", "f2", 1_000)
        .t_ingested(1_000)
        .build();
    store.store_node(&f1).unwrap();
    store.store_node(&f2).unwrap();
    let topic = NodeBuilder::new("Topic", "recent", 5_000)
        .t_ingested(5_000)
        .children(vec![f1.id.clone(), f2.id.clone()])
        .build();
    store.store_node(&topic).unwrap();

    // `now` just past topic ingestion with a 3600s age threshold →
    // the topic is still "too fresh" and must not be summarized.
    let report = store
        .consolidate(
            None,
            &ConcatSummarizer::default(),
            &ConsolidateOpts {
                min_age_secs: 3600,
                ..ConsolidateOpts::default()
            },
            5_100,
        )
        .unwrap();
    assert!(report.summaries_created.is_empty());

    // Later, threshold has passed → summary created.
    let report2 = store
        .consolidate(
            None,
            &ConcatSummarizer::default(),
            &ConsolidateOpts {
                min_age_secs: 3600,
                ..ConsolidateOpts::default()
            },
            10_000,
        )
        .unwrap();
    assert_eq!(report2.summaries_created.len(), 1);
}
