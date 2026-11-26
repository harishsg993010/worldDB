//! Phase 7 custom benchmark per CODING_AGENT_PROMPT §6:
//!
//!   "Custom benchmark showcasing what nothing else can do: multi-hop
//!    queries spanning worlds with supersession + contradiction (e.g. 'How
//!    did Tesla's strategy change between Q1 and Q3, and which of Elon's
//!    decisions drove that?')."
//!
//! The scenario:
//!
//!   Tesla (Entity) ──contains──> Q1-strategy (Strategy)
//!                   ──contains──> Q3-strategy (Strategy)   <-- supersedes Q1
//!   Q1-strategy  <──refers_to── d1, d2, d3 (Decisions)
//!   Q3-strategy  <──refers_to── d4, d5 (Decisions)
//!   d4 contradicts d1  (change driver)
//!   d5 contradicts d2
//!   d4 refers_to Elon  (author)
//!   d5 refers_to Elon
//!   d1, d2, d3 refer_to Elon too (prior eras)
//!
//! The question "which of Elon's Q3 decisions drove Tesla's strategy
//! change?" reduces to:
//!   seed Elon → traverse refers_to (in) → filter Decision →
//!     where_connected contradicts → one of d1/d2/d3 (any Q1 decision)
//!   ⇒ {d4, d5}
//!
//! Without supersession + contradiction semantics this set isn't derivable
//! from vector search alone: a cosine query for "Q3 strategy changes" won't
//! cleanly exclude the Q1 decisions that authored the old strategy.

use serde_json::Value;
use vgw_engine::types::NodeBuilder;
use vgw_engine::{
    Direction, Edge, EdgeType, Hash, Store, TimeRange,
};

fn node(typ: &str, name: &str, t: i64) -> vgw_engine::Node {
    NodeBuilder::new(typ, name, t)
        .content(format!("{name}: {typ} at t={t}"))
        .t_valid(TimeRange { from: t, to: None })
        .t_ingested(t)
        .build()
}

fn edge(from: Hash, to: Hash, et: EdgeType, t: i64) -> Edge {
    Edge::new(
        from,
        to,
        et,
        Value::Null,
        TimeRange { from: t, to: None },
        t,
    )
}

#[test]
fn elon_q3_decisions_that_drove_tesla_strategy_change() {
    let store = Store::in_memory().unwrap();

    let tesla = node("Entity", "Tesla", 1000);
    let elon = node("Entity", "Elon", 1000);
    let q1 = node("Strategy", "Q1-strategy", 1100);
    let q3 = node("Strategy", "Q3-strategy", 1900);
    let d1 = node("Decision", "d1-mass-production", 1200);
    let d2 = node("Decision", "d2-high-volume-pricing", 1300);
    let d3 = node("Decision", "d3-factory-expansion", 1400);
    let d4 = node("Decision", "d4-premium-only", 2000);
    let d5 = node("Decision", "d5-margin-focus", 2100);

    for n in [
        &tesla, &elon, &q1, &q3, &d1, &d2, &d3, &d4, &d5,
    ] {
        store.store_node(n).unwrap();
    }

    // Containment.
    for s in [&q1, &q3] {
        store
            .write_edge(
                &edge(tesla.id.clone(), s.id.clone(), EdgeType::Contains, 1000),
                1000,
            )
            .unwrap();
    }

    // Strategies authored by decisions.
    for d in [&d1, &d2, &d3] {
        store
            .write_edge(
                &edge(d.id.clone(), q1.id.clone(), EdgeType::RefersTo, d.t_ingested),
                d.t_ingested,
            )
            .unwrap();
    }
    for d in [&d4, &d5] {
        store
            .write_edge(
                &edge(d.id.clone(), q3.id.clone(), EdgeType::RefersTo, d.t_ingested),
                d.t_ingested,
            )
            .unwrap();
    }

    // Every decision is Elon's.
    for d in [&d1, &d2, &d3, &d4, &d5] {
        store
            .write_edge(
                &edge(d.id.clone(), elon.id.clone(), EdgeType::RefersTo, d.t_ingested),
                d.t_ingested,
            )
            .unwrap();
    }

    // Q3 supersedes Q1.
    store
        .write_edge(
            &edge(q3.id.clone(), q1.id.clone(), EdgeType::Supersedes, 1900),
            1900,
        )
        .unwrap();

    // Change drivers: d4 contradicts d1; d5 contradicts d2. d3 is
    // superseded by time but nothing contradicts it — "did not drive
    // the change".
    store
        .write_edge(
            &edge(d4.id.clone(), d1.id.clone(), EdgeType::Contradicts, 2000),
            2000,
        )
        .unwrap();
    store
        .write_edge(
            &edge(d5.id.clone(), d2.id.clone(), EdgeType::Contradicts, 2100),
            2100,
        )
        .unwrap();

    // --- Query 1: Elon's decisions. Without include_superseded, the
    // Q1 decisions should still be reachable (they aren't superseded
    // themselves; only Q1-strategy was).
    let elons_decisions = store
        .query()
        .seed(elon.id.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .execute()
        .unwrap();
    let all_ids: std::collections::HashSet<_> =
        elons_decisions.nodes.iter().map(|n| n.id.clone()).collect();
    for d in [&d1, &d2, &d3, &d4, &d5] {
        assert!(
            all_ids.contains(&d.id),
            "Elon's decision {} missing from Q-agnostic query",
            d.name
        );
    }

    // --- Query 2: Elon's decisions that contradict a Q1 decision.
    // For each Q1 decision target, we verify the driver set.
    let drivers_for_d1 = store
        .query()
        .seed(elon.id.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .where_connected(EdgeType::Contradicts, Direction::Outgoing, d1.id.clone())
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> =
        drivers_for_d1.nodes.iter().map(|n| n.id.clone()).collect();
    assert_eq!(ids, [d4.id.clone()].into_iter().collect());

    // --- Query 3: all Q3 decisions (i.e. Elon's decisions authoring the
    // currently-valid strategy).
    let q3_decisions = store
        .query()
        .seed(elon.id.clone())
        .traverse_dir(Some(EdgeType::RefersTo), Direction::Incoming)
        .filter_type("Decision")
        .where_connected(EdgeType::RefersTo, Direction::Outgoing, q3.id.clone())
        .execute()
        .unwrap();
    let ids: std::collections::HashSet<_> =
        q3_decisions.nodes.iter().map(|n| n.id.clone()).collect();
    assert_eq!(
        ids,
        [d4.id.clone(), d5.id.clone()].into_iter().collect()
    );

    // --- Query 4: Q1 strategy is superseded — default traversal from
    // Tesla→contains should exclude Q1 once Q1's validity is closed.
    // Note that supersedes closes the TARGET's t_valid, so Q1 becomes
    // historical.
    let tesla_current_strategies = store
        .query()
        .seed(tesla.id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .filter_type("Strategy")
        .execute()
        .unwrap();
    let names: std::collections::HashSet<_> = tesla_current_strategies
        .nodes
        .iter()
        .map(|n| n.name.clone())
        .collect();
    assert!(names.contains("Q3-strategy"));
    assert!(
        !names.contains("Q1-strategy"),
        "Q1 should be hidden by default (superseded)"
    );

    // --- Query 5: Historical replay — with include_superseded, both show.
    let all_strategies = store
        .query()
        .seed(tesla.id.clone())
        .traverse_dir(Some(EdgeType::Contains), Direction::Outgoing)
        .filter_type("Strategy")
        .include_superseded()
        .execute()
        .unwrap();
    assert_eq!(all_strategies.nodes.len(), 2);

    // --- Query 6: "How did the strategy change?" — pairs of
    // (new-decision, old-decision-it-contradicts). We surface the set
    // of (d4,d1) and (d5,d2) by walking Contradicts from Q3 decisions.
    let mut pairs: Vec<(String, String)> = Vec::new();
    for new in &q3_decisions.nodes {
        let contradicted = store
            .query()
            .seed(new.id.clone())
            .traverse_dir(Some(EdgeType::Contradicts), Direction::Outgoing)
            .execute()
            .unwrap();
        for old in contradicted.nodes {
            pairs.push((new.name.clone(), old.name.clone()));
        }
    }
    pairs.sort();
    assert_eq!(
        pairs,
        vec![
            ("d4-premium-only".into(), "d1-mass-production".into()),
            ("d5-margin-focus".into(), "d2-high-volume-pricing".into()),
        ]
    );
}
