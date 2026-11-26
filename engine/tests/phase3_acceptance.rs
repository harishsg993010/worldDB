//! Phase 3 acceptance test from CODING_AGENT_PROMPT §6:
//!
//!   "Multi-hop queries ('Which decisions did Sarah make that contradict Q2
//!    guidance?') should work via `traverse(refers_to) → filter(type=decision)
//!    → traverse(contradicts)`."

use serde_json::Value;
use vgw_engine::types::NodeBuilder;
use vgw_engine::{Direction, Edge, EdgeType, Store, TimeRange};

fn node(typ: &str, name: &str, content: &str, t: i64) -> vgw_engine::Node {
    NodeBuilder::new(typ, name, t)
        .content(content)
        .t_valid(TimeRange { from: t, to: None })
        .t_ingested(t)
        .build()
}

fn edge(
    from: vgw_engine::Hash,
    to: vgw_engine::Hash,
    et: EdgeType,
    t: i64,
) -> Edge {
    Edge::new(
        from,
        to,
        et,
        Value::Null,
        TimeRange { from: t, to: None },
        t,
    )
}

/// Build a small graph with two people, two guidance docs, and four decisions.
fn scenario() -> (Store, Scenario) {
    let store = Store::in_memory().unwrap();
    let sarah = node("Entity", "Sarah", "engineering lead", 1000);
    let bob = node("Entity", "Bob", "product manager", 1000);
    let q2 = node("Document", "Q2-guidance", "Q2 priorities", 1000);
    let q3 = node("Document", "Q3-guidance", "Q3 priorities", 1000);

    // Sarah's decisions:
    //   d_a — contradicts Q2 (the target)
    //   d_b — contradicts Q3 (wrong guidance)
    //   d_c — no contradictions at all
    let d_a = node("Decision", "Reorganize-team", "Ignored Q2 staffing plan", 1500);
    let d_b = node("Decision", "Swap-toolchain", "Against Q3 stability order", 1600);
    let d_c = node("Decision", "Run-hackathon", "Extra engagement event", 1700);
    // Bob's decision: contradicts Q2 (but wrong author)
    let d_d = node("Decision", "Cut-scope", "Dropped Q2-mandated feature", 1800);

    for n in [&sarah, &bob, &q2, &q3, &d_a, &d_b, &d_c, &d_d] {
        store.store_node(n).unwrap();
    }

    // Author edges (decision -> author via refers_to).
    store
        .write_edge(
            &edge(d_a.id.clone(), sarah.id.clone(), EdgeType::RefersTo, 1500),
            1500,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d_b.id.clone(), sarah.id.clone(), EdgeType::RefersTo, 1600),
            1600,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d_c.id.clone(), sarah.id.clone(), EdgeType::RefersTo, 1700),
            1700,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d_d.id.clone(), bob.id.clone(), EdgeType::RefersTo, 1800),
            1800,
        )
        .unwrap();

    // Contradictions (decision -> guidance via contradicts).
    store
        .write_edge(
            &edge(d_a.id.clone(), q2.id.clone(), EdgeType::Contradicts, 1500),
            1500,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d_b.id.clone(), q3.id.clone(), EdgeType::Contradicts, 1600),
            1600,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d_d.id.clone(), q2.id.clone(), EdgeType::Contradicts, 1800),
            1800,
        )
        .unwrap();

    let scenario = Scenario {
        sarah: sarah.id,
        q2: q2.id,
        d_a: d_a.id,
        d_b: d_b.id,
        d_c: d_c.id,
        d_d: d_d.id,
    };
    (store, scenario)
}

struct Scenario {
    sarah: vgw_engine::Hash,
    q2: vgw_engine::Hash,
    d_a: vgw_engine::Hash,
    d_b: vgw_engine::Hash,
    d_c: vgw_engine::Hash,
    d_d: vgw_engine::Hash,
}

#[test]
fn sarah_decisions_contradicting_q2() {
    let (store, s) = scenario();
    // §6 Phase 3 pattern: traverse(refers_to) → filter(type=Decision)
    // → traverse(contradicts). The acceptance case adds a final
    // where_connected to pin the contradiction target to Q2.
    let result = store
        .query()
        .seed(s.sarah.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .where_connected(EdgeType::Contradicts, Direction::Outgoing, s.q2.clone())
        .execute()
        .unwrap();

    let ids: std::collections::HashSet<_> = result.nodes.iter().map(|n| n.id.clone()).collect();
    assert!(ids.contains(&s.d_a), "must include Sarah's decision that contradicts Q2");
    assert!(!ids.contains(&s.d_b), "must exclude decision targeting Q3 not Q2");
    assert!(!ids.contains(&s.d_c), "must exclude decision with no contradictions");
    assert!(!ids.contains(&s.d_d), "must exclude Bob's decision even though it contradicts Q2");
    assert_eq!(result.nodes.len(), 1, "exactly one match");
}

#[test]
fn text_search_entry_point() {
    let (store, _) = scenario();
    let result = store.query().text("Q2 priorities", 10).execute().unwrap();
    let names: Vec<_> = result.nodes.iter().map(|n| n.name.clone()).collect();
    assert!(names.iter().any(|n| n == "Q2-guidance"));
}

#[test]
fn fts_pipeline_chains_with_traversal() {
    // Start from text, then hop to authors of matched decisions.
    let (store, s) = scenario();
    let result = store
        .query()
        .text("Q2 staffing", 10)
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Outgoing)
        .filter_type("Entity")
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> = result.nodes.iter().map(|n| n.id.clone()).collect();
    assert!(ids.contains(&s.sarah));
}

#[test]
fn similar_to_returns_nearest_by_cosine() {
    let store = Store::in_memory().unwrap();

    let mut a = node("Entity", "a", "", 1);
    a.embedding = vec![1.0, 0.0, 0.0];
    let mut b = node("Entity", "b", "", 1);
    b.embedding = vec![0.9, 0.1, 0.0];
    let mut c = node("Entity", "c", "", 1);
    c.embedding = vec![0.0, 1.0, 0.0];
    // Rebuild ids after setting embedding — embedding isn't part of the hash,
    // so the ids are unchanged, but we use NodeBuilder to be precise.
    store.store_node(&a).unwrap();
    store.store_node(&b).unwrap();
    store.store_node(&c).unwrap();

    let hits = store.similar_to(&[1.0, 0.0, 0.0], 2).unwrap();
    let top_ids: Vec<String> = hits.iter().map(|(h, _)| h.to_string()).collect();
    assert_eq!(top_ids[0], a.id.to_string(), "exact match first");
    assert_eq!(top_ids[1], b.id.to_string(), "near match second");
}

#[test]
fn as_of_respects_validity_interval() {
    let (store, s) = scenario();
    // Close Sarah's validity at t=1650 so queries as_of 1400 still include
    // her, but our scenario builder doesn't write a close yet — instead,
    // supersede one of her decisions and verify it's hidden as-of now.
    store
        .write_edge(
            &edge(s.d_c.clone(), s.d_a.clone(), EdgeType::Supersedes, 2000),
            2000,
        )
        .unwrap();

    let current = store
        .query()
        .seed(s.sarah.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> = current.nodes.iter().map(|n| n.id.clone()).collect();
    assert!(!ids.contains(&s.d_a), "superseded decision hidden by default");
    assert!(ids.contains(&s.d_b));
    assert!(ids.contains(&s.d_c));

    let historical = store
        .query()
        .seed(s.sarah.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .include_superseded()
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> = historical.nodes.iter().map(|n| n.id.clone()).collect();
    assert!(ids.contains(&s.d_a), "include_superseded resurfaces closed decision");
}

#[test]
fn world_scope_prevents_leaking_siblings() {
    let store = Store::in_memory().unwrap();
    let inner_a = node("Entity", "inner_a", "", 1);
    let inner_b = node("Entity", "inner_b", "", 1);
    store.store_node(&inner_a).unwrap();
    store.store_node(&inner_b).unwrap();

    let world_a = NodeBuilder::new("World", "a", 1)
        .child(inner_a.id.clone())
        .build();
    let world_b = NodeBuilder::new("World", "b", 1)
        .child(inner_b.id.clone())
        .build();
    store.store_node(&world_a).unwrap();
    store.store_node(&world_b).unwrap();

    // A custom edge between inner_a and inner_b — not a refers_to, so it
    // shouldn't cross world boundaries when scoped.
    store
        .write_edge(
            &edge(
                inner_a.id.clone(),
                inner_b.id.clone(),
                EdgeType::Causes,
                1,
            ),
            1,
        )
        .unwrap();

    let result = store
        .query()
        .seed(inner_a.id.clone())
        .in_world(world_a.id.clone())
        .traverse(EdgeType::Causes)
        .execute()
        .unwrap();
    assert!(
        !result.hashes().contains(&inner_b.id),
        "causes across worlds must not leak under in_world"
    );
}
