//! Phase 1 acceptance test from CODING_AGENT_PROMPT §6:
//!
//!   "Create a 3-level nested world tree (e.g. Car > Tesla > Elon).
//!    Retrieve by hash. Verify identical content produces identical hashes.
//!    Verify a tiny edit to a leaf produces a new hash at every ancestor."

use vgw_engine::types::NodeBuilder;
use vgw_engine::Store;

fn build_three_level(elon_content: &str) -> (vgw_engine::Node, vgw_engine::Node, vgw_engine::Node) {
    let elon = NodeBuilder::new("Entity", "Elon", 1_700_000_000)
        .content(elon_content)
        .build();

    let tesla = NodeBuilder::new("Entity", "Tesla", 1_700_000_001)
        .content("electric vehicle manufacturer")
        .child(elon.id.clone())
        .build();

    let car = NodeBuilder::new("Topic", "Car", 1_700_000_002)
        .content("automobiles")
        .child(tesla.id.clone())
        .build();

    (car, tesla, elon)
}

#[test]
fn three_level_nested_tree_roundtrips() {
    let store = Store::in_memory().unwrap();
    let (car, tesla, elon) = build_three_level("CEO of Tesla");

    store.store_node(&elon).unwrap();
    store.store_node(&tesla).unwrap();
    store.store_node(&car).unwrap();

    let tree = store.load_tree(&car.id, 8).unwrap();
    assert_eq!(tree.node.name, "Car");
    assert_eq!(tree.children.len(), 1);
    assert_eq!(tree.children[0].node.name, "Tesla");
    assert_eq!(tree.children[0].children.len(), 1);
    assert_eq!(tree.children[0].children[0].node.name, "Elon");
}

#[test]
fn retrieve_by_hash_matches_stored() {
    let store = Store::in_memory().unwrap();
    let (car, tesla, elon) = build_three_level("CEO");
    store.store_node(&elon).unwrap();
    store.store_node(&tesla).unwrap();
    store.store_node(&car).unwrap();

    let fetched = store.get_node(&tesla.id).unwrap();
    assert_eq!(fetched, tesla);
}

#[test]
fn identical_content_produces_identical_hashes() {
    let (car1, tesla1, elon1) = build_three_level("CEO");
    let (car2, tesla2, elon2) = build_three_level("CEO");
    assert_eq!(elon1.id, elon2.id);
    assert_eq!(tesla1.id, tesla2.id);
    assert_eq!(car1.id, car2.id);
}

#[test]
fn leaf_edit_propagates_to_every_ancestor() {
    let (car_a, tesla_a, elon_a) = build_three_level("CEO of Tesla");
    let (car_b, tesla_b, elon_b) = build_three_level("CEO of Tesla and SpaceX");

    assert_ne!(elon_a.id, elon_b.id, "leaf hash must change");
    assert_ne!(tesla_a.id, tesla_b.id, "middle hash must change");
    assert_ne!(car_a.id, car_b.id, "root hash must change");
}

#[test]
fn idempotent_store() {
    let store = Store::in_memory().unwrap();
    let n = NodeBuilder::new("Entity", "x", 1).content("c").build();
    store.store_node(&n).unwrap();
    store.store_node(&n).unwrap();
    assert_eq!(store.node_count().unwrap(), 1);
    assert_eq!(store.get_node(&n.id).unwrap(), n);
}

#[test]
fn hash_is_64_char_hex() {
    let n = NodeBuilder::new("Entity", "x", 1).content("c").build();
    let s = n.id.to_string();
    assert_eq!(s.len(), 64);
    assert!(s.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn missing_hash_returns_not_found() {
    use vgw_engine::Hash;
    let store = Store::in_memory().unwrap();
    let h = Hash::from_hex("f".repeat(64)).unwrap();
    let err = store.get_node(&h).unwrap_err();
    assert!(matches!(err, vgw_engine::Error::NotFound(_)));
}
