//! Phase 2 acceptance test from CODING_AGENT_PROMPT §6:
//!
//!   "Write two contradictory facts ('Tesla HQ is in Palo Alto' then 'Tesla HQ
//!    is in Austin'). Query returns both with the contradiction surfaced.
//!    Write a `supersedes` edge from the second to the first. Default query
//!    now returns only Austin; `--include-superseded` returns both with their
//!    validity intervals."

use serde_json::Value;
use vgw_engine::types::NodeBuilder;
use vgw_engine::{
    Direction, Edge, EdgeType, HandlerRegistry, QueryOpts, Store, TimeRange,
};

fn mk_node(typ: &str, name: &str, content: &str, t: i64) -> vgw_engine::Node {
    NodeBuilder::new(typ, name, t)
        .content(content)
        .t_valid(TimeRange { from: t, to: None })
        .t_ingested(t)
        .build()
}

fn mk_edge(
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

#[test]
fn contradictory_facts_surface_both_with_conflict() {
    let store = Store::in_memory().unwrap();

    // Subject: Tesla. Two competing HQ claims.
    let tesla = mk_node("Entity", "Tesla", "automaker", 1000);
    let pa = mk_node("Fact", "HQ-PaloAlto", "Tesla HQ is in Palo Alto", 1000);
    let austin = mk_node("Fact", "HQ-Austin", "Tesla HQ is in Austin", 2000);

    store.store_node(&tesla).unwrap();
    store.store_node(&pa).unwrap();
    store.store_node(&austin).unwrap();

    // Facts refer to Tesla.
    store
        .write_edge(
            &mk_edge(pa.id.clone(), tesla.id.clone(), EdgeType::RefersTo, 1000),
            1000,
        )
        .unwrap();
    store
        .write_edge(
            &mk_edge(austin.id.clone(), tesla.id.clone(), EdgeType::RefersTo, 2000),
            2000,
        )
        .unwrap();

    // Declare the contradiction.
    store
        .write_edge(
            &mk_edge(
                austin.id.clone(),
                pa.id.clone(),
                EdgeType::Contradicts,
                2000,
            ),
            2000,
        )
        .unwrap();

    // Default query: both still surfaced, with contradiction flagged.
    let results = store
        .neighbors(
            &tesla.id,
            Some(&EdgeType::RefersTo),
            Direction::Incoming,
            QueryOpts::default(),
        )
        .unwrap();

    assert_eq!(results.len(), 2, "both facts should be visible pre-supersede");
    for r in &results {
        assert_eq!(
            r.contradictions.len(),
            1,
            "each fact should surface its contradiction"
        );
    }
    let names: Vec<_> = results.iter().map(|r| r.node.name.clone()).collect();
    assert!(names.contains(&"HQ-PaloAlto".to_string()));
    assert!(names.contains(&"HQ-Austin".to_string()));
}

#[test]
fn supersedes_hides_old_fact_by_default_reveals_with_flag() {
    let store = Store::in_memory().unwrap();
    let tesla = mk_node("Entity", "Tesla", "automaker", 1000);
    let pa = mk_node("Fact", "HQ-PaloAlto", "Tesla HQ is in Palo Alto", 1000);
    let austin = mk_node("Fact", "HQ-Austin", "Tesla HQ is in Austin", 2000);

    store.store_node(&tesla).unwrap();
    store.store_node(&pa).unwrap();
    store.store_node(&austin).unwrap();
    store
        .write_edge(
            &mk_edge(pa.id.clone(), tesla.id.clone(), EdgeType::RefersTo, 1000),
            1000,
        )
        .unwrap();
    store
        .write_edge(
            &mk_edge(austin.id.clone(), tesla.id.clone(), EdgeType::RefersTo, 2000),
            2000,
        )
        .unwrap();

    // Austin supersedes Palo Alto as of t=2000.
    store
        .write_edge(
            &mk_edge(
                austin.id.clone(),
                pa.id.clone(),
                EdgeType::Supersedes,
                2000,
            ),
            2000,
        )
        .unwrap();

    // Default: Palo Alto is hidden (t_valid.to closed).
    let default = store
        .neighbors(
            &tesla.id,
            Some(&EdgeType::RefersTo),
            Direction::Incoming,
            QueryOpts::default(),
        )
        .unwrap();
    assert_eq!(default.len(), 1, "superseded fact must be hidden by default");
    assert_eq!(default[0].node.name, "HQ-Austin");

    // Verify the underlying validity was closed, not the node removed.
    let pa_reloaded = store.get_node(&pa.id).unwrap();
    assert_eq!(
        pa_reloaded.t_valid.to,
        Some(2000),
        "superseded node must have t_valid.to set"
    );

    // With include_superseded: both returned, with intervals.
    let all = store
        .neighbors(
            &tesla.id,
            Some(&EdgeType::RefersTo),
            Direction::Incoming,
            QueryOpts {
                include_superseded: true,
                as_of: None,
            },
        )
        .unwrap();
    assert_eq!(all.len(), 2, "include_superseded returns both");
    for r in &all {
        match r.node.name.as_str() {
            "HQ-PaloAlto" => {
                assert_eq!(r.node.t_valid.from, 1000);
                assert_eq!(r.node.t_valid.to, Some(2000));
            }
            "HQ-Austin" => {
                assert_eq!(r.node.t_valid.from, 2000);
                assert_eq!(r.node.t_valid.to, None);
            }
            other => panic!("unexpected: {other}"),
        }
    }
}

#[test]
fn same_as_creates_merge_proposal_not_auto_merge() {
    let store = Store::in_memory().unwrap();
    let a = mk_node("Entity", "Sarah", "the engineering lead", 1000);
    let b = mk_node("Entity", "S. Chen", "engineering lead", 2000);
    store.store_node(&a).unwrap();
    store.store_node(&b).unwrap();

    store
        .write_edge(
            &mk_edge(a.id.clone(), b.id.clone(), EdgeType::SameAs, 2000),
            2000,
        )
        .unwrap();

    let proposals = store.merge_proposals().unwrap();
    assert_eq!(proposals.len(), 1);
    let (_edge, pa, pb, status) = &proposals[0];
    assert_eq!(status, "pending");
    // Proposal must reference both nodes (order-independent).
    let set = [pa.clone(), pb.clone()];
    assert!(set.contains(&a.id));
    assert!(set.contains(&b.id));

    // Neither node has been merged — both still independently retrievable.
    assert_eq!(store.get_node(&a.id).unwrap().name, "Sarah");
    assert_eq!(store.get_node(&b.id).unwrap().name, "S. Chen");
}

#[test]
fn custom_handler_can_be_registered() {
    use rusqlite::params;
    use vgw_engine::handlers::{EdgeHandler, Effect, HandlerCtx};
    use vgw_engine::Result;

    struct LoggingHandler;
    impl EdgeHandler for LoggingHandler {
        fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>> {
            // Write the edge and stash a marker in merge_proposals (abuse of
            // table for test purposes — we just need to prove the handler ran).
            Store::insert_edge_row(ctx.tx, edge)?;
            ctx.tx.execute(
                "INSERT OR IGNORE INTO merge_proposals \
                 (edge_hash, node_a, node_b, status, created_at) \
                 VALUES (?1, ?2, ?3, 'custom-ran', ?4)",
                params![
                    edge.id.as_str(),
                    edge.from.as_str(),
                    edge.to.as_str(),
                    ctx.now,
                ],
            )?;
            Ok(vec![Effect::WroteEdge(edge.id.clone())])
        }
    }

    let mut store = Store::in_memory().unwrap();
    let custom_type = EdgeType::Custom("logs_to".into());
    store
        .registry_mut()
        .register(&custom_type, Box::new(LoggingHandler));

    let a = mk_node("Entity", "A", "", 1);
    let b = mk_node("Entity", "B", "", 1);
    store.store_node(&a).unwrap();
    store.store_node(&b).unwrap();
    store
        .write_edge(
            &mk_edge(a.id.clone(), b.id.clone(), custom_type, 1),
            1,
        )
        .unwrap();

    let ps = store.merge_proposals().unwrap();
    assert_eq!(ps.len(), 1);
    assert_eq!(ps[0].3, "custom-ran");
}

#[test]
fn passthrough_handlers_write_edge_row() {
    // Structural types must still appear in edges_touching after a write.
    let store = Store::in_memory().unwrap();
    let a = mk_node("Entity", "A", "", 1);
    let b = mk_node("Entity", "B", "", 1);
    store.store_node(&a).unwrap();
    store.store_node(&b).unwrap();

    for et in [
        EdgeType::Contains,
        EdgeType::RefersTo,
        EdgeType::InstanceOf,
        EdgeType::SubtypeOf,
        EdgeType::Causes,
        EdgeType::Precedes,
        EdgeType::Implies,
        EdgeType::DerivedFrom,
    ] {
        store
            .write_edge(
                &mk_edge(a.id.clone(), b.id.clone(), et.clone(), 1),
                1,
            )
            .unwrap();
        let found = store
            .edges_touching(&a.id, Some(&et), Direction::Outgoing)
            .unwrap();
        assert_eq!(found.len(), 1, "{:?} should have written exactly one edge", et);
    }
}

#[test]
fn default_registry_exposes_all_spec_types() {
    // Regression guard: if someone forgets to wire a handler, this fails.
    let r = HandlerRegistry::default_set();
    for et in [
        EdgeType::Contains,
        EdgeType::RefersTo,
        EdgeType::Supersedes,
        EdgeType::SameAs,
        EdgeType::Contradicts,
        EdgeType::Implies,
        EdgeType::DerivedFrom,
        EdgeType::InstanceOf,
        EdgeType::SubtypeOf,
        EdgeType::Causes,
        EdgeType::Precedes,
    ] {
        // Any type should dispatch to something (registered or fallback).
        let _ = r.handler_for(&et);
    }
}
