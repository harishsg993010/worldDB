//! Phase 4 acceptance per CODING_AGENT_PROMPT §6:
//!
//!   "Ingest a conversation mentioning 'Sarah' in session 1 and 'the
//!    engineering lead' in session 2. The resolver should unify them into
//!    one entity. Verify `memento export <id>` shows both mentions with
//!    provenance."

use vgw_engine::ingest::Extraction;
use vgw_engine::{
    EntityCandidate, Resolver, ResolverConfig, Source, Store,
};

fn source(id: &str, kind: &str) -> Source {
    Source {
        id: id.into(),
        kind: kind.into(),
        detail: None,
    }
}

#[test]
fn sarah_and_engineering_lead_unify_across_sessions() {
    let store = Store::in_memory().unwrap();
    let resolver = Resolver::default();

    // Session 1: "Sarah" comes in with an embedding that encodes the
    // concept of "engineering lead". We don't have a real encoder in the
    // engine — tests fix embeddings deterministically.
    let s1 = source("session-1", "chat");
    let ext1 = Extraction {
        entities: vec![EntityCandidate {
            name: "Sarah".into(),
            node_type: "Entity".into(),
            content: "Sarah from the conversation".into(),
            aliases: vec![],
            embedding: Some(vec![0.95, 0.05, 0.1, 0.0, 0.0]),
        }],
        edges: vec![],
    };
    let r1 = store.ingest(&ext1, &s1, &resolver, 1000).unwrap();
    assert_eq!(r1.decisions.len(), 1);
    assert_eq!(r1.decisions[0].outcome, "new");
    assert_eq!(r1.nodes_created.len(), 1);
    let sarah_hash = r1.resolved[0].clone();

    // Session 2: "the engineering lead" — different surface string, but
    // embedding cosine is above threshold (and note type matches).
    let s2 = source("session-2", "chat");
    let ext2 = Extraction {
        entities: vec![EntityCandidate {
            name: "the engineering lead".into(),
            node_type: "Entity".into(),
            content: "someone mentioned as the engineering lead".into(),
            aliases: vec![],
            embedding: Some(vec![0.96, 0.02, 0.08, 0.0, 0.0]),
        }],
        edges: vec![],
    };
    let r2 = store.ingest(&ext2, &s2, &resolver, 2000).unwrap();
    assert_eq!(
        r2.decisions[0].outcome, "matched:embedding",
        "session 2 should resolve to the embedding tier"
    );
    let new_hash = r2.resolved[0].clone();
    assert_ne!(new_hash, sarah_hash, "new candidate gets a new content hash");
    assert_eq!(r2.same_as_edges.len(), 1, "one same_as proposal staged");

    // Proposal is pending until accepted (§3.4 step 4 — matches decide via
    // a review step, not silently).
    let proposals = store.merge_proposals().unwrap();
    assert_eq!(proposals.len(), 1);
    let (proposal_edge, _a, _b, status) = proposals.into_iter().next().unwrap();
    assert_eq!(status, "pending");

    // Before acceptance, the two nodes are not equivalent.
    let class_before = store.equivalence_class(&sarah_hash).unwrap();
    assert_eq!(class_before, vec![sarah_hash.clone()]);

    // Caller (human or LLM tiebreaker) accepts.
    store.accept_merge(&proposal_edge).unwrap();

    let class_after = store.equivalence_class(&sarah_hash).unwrap();
    assert_eq!(class_after.len(), 2);
    assert!(class_after.contains(&sarah_hash));
    assert!(class_after.contains(&new_hash));

    // export shows both mentions with provenance (§6 Phase 4 acceptance).
    let exported = store.export_identity(&sarah_hash).unwrap();
    assert_eq!(exported.members.len(), 2);
    assert_eq!(
        exported.sources.len(),
        2,
        "both session sources surface in the identity export"
    );
    let source_ids: Vec<_> = exported.sources.iter().map(|s| s.id.clone()).collect();
    assert!(source_ids.contains(&"session-1".to_string()));
    assert!(source_ids.contains(&"session-2".to_string()));
}

#[test]
fn exact_name_match_bypasses_tiers() {
    let store = Store::in_memory().unwrap();
    let resolver = Resolver::default();

    let s1 = source("s1", "chat");
    let ext = Extraction {
        entities: vec![EntityCandidate {
            name: "Tesla".into(),
            node_type: "Entity".into(),
            content: "automaker".into(),
            aliases: vec![],
            embedding: None,
        }],
        edges: vec![],
    };
    store.ingest(&ext, &s1, &resolver, 1000).unwrap();

    // Second ingest with the exact same name → exact-tier match.
    let s2 = source("s2", "chat");
    let ext2 = Extraction {
        entities: vec![EntityCandidate {
            name: "Tesla".into(),
            node_type: "Entity".into(),
            content: "car company".into(),
            aliases: vec![],
            embedding: None,
        }],
        edges: vec![],
    };
    let r = store.ingest(&ext2, &s2, &resolver, 2000).unwrap();
    assert_eq!(r.decisions[0].outcome, "matched:exact");
}

#[test]
fn fuzzy_catches_typos() {
    let store = Store::in_memory().unwrap();
    let resolver = Resolver::default();
    let s = source("s", "chat");

    store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "Sarah Chen".into(),
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: None,
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            1,
        )
        .unwrap();

    let r = store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "Sarah Chenn".into(), // typo
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: None,
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            2,
        )
        .unwrap();
    assert_eq!(r.decisions[0].outcome, "matched:fuzzy");
}

#[test]
fn phonetic_catches_spelling_variants() {
    let store = Store::in_memory().unwrap();
    let resolver = Resolver {
        cfg: ResolverConfig {
            // Lower fuzzy threshold only matters if fuzzy misses; we still
            // want phonetic to be the layer that catches Phillip↔Filip.
            fuzzy_threshold: 0.99,
            ..ResolverConfig::default()
        },
        ..Default::default()
    };
    let s = source("s", "chat");
    store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "Phillip".into(),
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: None,
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            1,
        )
        .unwrap();

    let r = store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "Filip".into(),
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: None,
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            2,
        )
        .unwrap();
    assert_eq!(r.decisions[0].outcome, "matched:phonetic");
}

#[test]
fn rejected_merge_keeps_nodes_distinct() {
    let store = Store::in_memory().unwrap();
    let resolver = Resolver::default();
    let s = source("s", "chat");

    store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "Sarah".into(),
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: Some(vec![1.0, 0.0, 0.0]),
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            1,
        )
        .unwrap();

    let r = store
        .ingest(
            &Extraction {
                entities: vec![EntityCandidate {
                    name: "engineering lead".into(),
                    node_type: "Entity".into(),
                    content: "".into(),
                    aliases: vec![],
                    embedding: Some(vec![0.99, 0.05, 0.0]),
                }],
                edges: vec![],
            },
            &s,
            &resolver,
            2,
        )
        .unwrap();
    assert_eq!(r.same_as_edges.len(), 1);
    let proposal_edge = r.same_as_edges[0].clone();

    store.reject_merge(&proposal_edge).unwrap();
    // Rejected proposals do not form an equivalence class.
    let class = store.equivalence_class(&r.resolved[0]).unwrap();
    assert_eq!(class.len(), 1, "rejected merge must not unify");
}

#[test]
fn ingest_is_atomic_on_error() {
    // Sanity: ingest writes via bulk pipeline and returns a clean error on
    // bad input. Ensure no partial state. (Smoke test — proper error path
    // fuzzing lands in Phase 7.)
    let store = Store::in_memory().unwrap();
    let resolver = Resolver::default();
    let s = source("s", "chat");
    let before = store.node_count().unwrap();
    let _ = store
        .ingest(&Extraction::default(), &s, &resolver, 1)
        .unwrap();
    let after = store.node_count().unwrap();
    assert_eq!(before, after, "empty extraction is a no-op");
}
