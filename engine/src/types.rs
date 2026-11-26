//! Core data model per CODING_AGENT_PROMPT §3.
//!
//! A Node is a world — a container with its own interior graph. Nodes are
//! immutable (§4.1); edits produce new hashes. The hash covers structure
//! (children and edges), not validity intervals, so supersession/merging
//! (Phase 2+) can alter time metadata without rewriting content.

use serde::{Deserialize, Serialize};

use crate::hash::{Hash, Hasher};

/// Source of a fact. Identifier plus free-form metadata.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Source {
    pub id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Provenance {
    pub sources: Vec<Source>,
}

/// Half-open validity interval. `to = None` means "still valid".
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TimeRange {
    pub from: i64,
    pub to: Option<i64>,
}

/// Default ontology per §3.2. Users can add their own via `Custom`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum EdgeType {
    Contains,
    RefersTo,
    Supersedes,
    SameAs,
    Contradicts,
    Implies,
    DerivedFrom,
    InstanceOf,
    SubtypeOf,
    Causes,
    Precedes,
    Custom(String),
}

impl EdgeType {
    pub fn as_str(&self) -> String {
        match self {
            EdgeType::Contains => "contains".into(),
            EdgeType::RefersTo => "refers_to".into(),
            EdgeType::Supersedes => "supersedes".into(),
            EdgeType::SameAs => "same_as".into(),
            EdgeType::Contradicts => "contradicts".into(),
            EdgeType::Implies => "implies".into(),
            EdgeType::DerivedFrom => "derived_from".into(),
            EdgeType::InstanceOf => "instance_of".into(),
            EdgeType::SubtypeOf => "subtype_of".into(),
            EdgeType::Causes => "causes".into(),
            EdgeType::Precedes => "precedes".into(),
            EdgeType::Custom(s) => format!("custom:{s}"),
        }
    }
}

/// An edge between two nodes (or between children of a parent world).
///
/// `t_valid.to` may be mutated by supersession handlers in Phase 2, so it is
/// excluded from the edge hash. Everything else is content-addressed.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Edge {
    pub id: Hash,
    pub from: Hash,
    pub to: Hash,
    #[serde(rename = "type")]
    pub edge_type: EdgeType,
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub t_valid: TimeRange,
    pub t_ingested: i64,
}

impl Edge {
    pub fn new(
        from: Hash,
        to: Hash,
        edge_type: EdgeType,
        metadata: serde_json::Value,
        t_valid: TimeRange,
        t_ingested: i64,
    ) -> Self {
        let id = compute_edge_hash(&from, &to, &edge_type, &metadata, &t_valid, t_ingested);
        Self {
            id,
            from,
            to,
            edge_type,
            metadata,
            t_valid,
            t_ingested,
        }
    }
}

fn compute_edge_hash(
    from: &Hash,
    to: &Hash,
    edge_type: &EdgeType,
    metadata: &serde_json::Value,
    t_valid: &TimeRange,
    t_ingested: i64,
) -> Hash {
    let mut h = Hasher::new();
    h.write_str("edge/v1");
    h.write_str(from.as_str());
    h.write_str(to.as_str());
    h.write_str(&edge_type.as_str());
    let canonical = canonical_json(metadata);
    h.write_str(&canonical);
    h.write_i64(t_valid.from);
    h.write_i64(t_ingested);
    h.finalize()
}

/// An immutable world. `children` and `edges` make it a composite world (§3.1);
/// a leaf world has both empty. The ID is `content_hash(type, content,
/// children_ids, edges_ids, created_at)` — identical inputs always produce the
/// same hash, enabling deduplication and verifiable references.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Node {
    pub id: Hash,
    #[serde(rename = "type")]
    pub node_type: String,
    pub name: String,
    pub content: String,
    #[serde(default)]
    pub children: Vec<Hash>,
    #[serde(default)]
    pub edges: Vec<Hash>,
    #[serde(default)]
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub provenance: Provenance,
    #[serde(default)]
    pub t_valid: TimeRange,
    pub t_ingested: i64,
    pub created_at: i64,
    #[serde(default)]
    pub parent_world: Option<Hash>,
}

/// Builder-style constructor that computes the hash from the supplied fields.
/// `children` and `edges` are sorted before hashing so order does not matter.
pub struct NodeBuilder {
    node_type: String,
    name: String,
    content: String,
    children: Vec<Hash>,
    edges: Vec<Hash>,
    embedding: Vec<f32>,
    provenance: Provenance,
    t_valid: TimeRange,
    t_ingested: i64,
    created_at: i64,
    parent_world: Option<Hash>,
}

impl NodeBuilder {
    pub fn new(node_type: impl Into<String>, name: impl Into<String>, created_at: i64) -> Self {
        Self {
            node_type: node_type.into(),
            name: name.into(),
            content: String::new(),
            children: Vec::new(),
            edges: Vec::new(),
            embedding: Vec::new(),
            provenance: Provenance::default(),
            t_valid: TimeRange::default(),
            t_ingested: created_at,
            created_at,
            parent_world: None,
        }
    }

    pub fn content(mut self, content: impl Into<String>) -> Self {
        self.content = content.into();
        self
    }

    pub fn child(mut self, h: Hash) -> Self {
        self.children.push(h);
        self
    }

    pub fn children(mut self, hs: Vec<Hash>) -> Self {
        self.children.extend(hs);
        self
    }

    pub fn edge(mut self, h: Hash) -> Self {
        self.edges.push(h);
        self
    }

    pub fn edges(mut self, hs: Vec<Hash>) -> Self {
        self.edges.extend(hs);
        self
    }

    pub fn embedding(mut self, v: Vec<f32>) -> Self {
        self.embedding = v;
        self
    }

    pub fn provenance(mut self, p: Provenance) -> Self {
        self.provenance = p;
        self
    }

    pub fn t_valid(mut self, tr: TimeRange) -> Self {
        self.t_valid = tr;
        self
    }

    pub fn t_ingested(mut self, t: i64) -> Self {
        self.t_ingested = t;
        self
    }

    pub fn parent(mut self, p: Hash) -> Self {
        self.parent_world = Some(p);
        self
    }

    pub fn build(mut self) -> Node {
        self.children.sort();
        self.edges.sort();
        let id = compute_node_hash(
            &self.node_type,
            &self.name,
            &self.content,
            &self.children,
            &self.edges,
            self.created_at,
        );
        Node {
            id,
            node_type: self.node_type,
            name: self.name,
            content: self.content,
            children: self.children,
            edges: self.edges,
            embedding: self.embedding,
            provenance: self.provenance,
            t_valid: self.t_valid,
            t_ingested: self.t_ingested,
            created_at: self.created_at,
            parent_world: self.parent_world,
        }
    }
}

fn compute_node_hash(
    node_type: &str,
    name: &str,
    content: &str,
    children: &[Hash],
    edges: &[Hash],
    created_at: i64,
) -> Hash {
    let mut h = Hasher::new();
    h.write_str("node/v1");
    h.write_str(node_type);
    h.write_str(name);
    h.write_str(content);
    h.write_i64(children.len() as i64);
    for c in children {
        h.write_str(c.as_str());
    }
    h.write_i64(edges.len() as i64);
    for e in edges {
        h.write_str(e.as_str());
    }
    h.write_i64(created_at);
    h.finalize()
}

/// Deterministic canonical JSON for metadata hashing: object keys sorted, no
/// whitespace, arrays preserved.
fn canonical_json(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "null".into(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => serde_json::to_string(s).unwrap(),
        serde_json::Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", parts.join(","))
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap(),
                        canonical_json(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_content_identical_hash() {
        let a = NodeBuilder::new("Entity", "Elon", 1000)
            .content("CEO")
            .build();
        let b = NodeBuilder::new("Entity", "Elon", 1000)
            .content("CEO")
            .build();
        assert_eq!(a.id, b.id);
    }

    #[test]
    fn different_content_different_hash() {
        let a = NodeBuilder::new("Entity", "Elon", 1000)
            .content("CEO")
            .build();
        let b = NodeBuilder::new("Entity", "Elon", 1000)
            .content("Founder")
            .build();
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn child_order_does_not_affect_hash() {
        let c1 = Hash::from_hex("0".repeat(64)).unwrap();
        let c2 = Hash::from_hex("1".repeat(64)).unwrap();
        let a = NodeBuilder::new("T", "n", 1).child(c1.clone()).child(c2.clone()).build();
        let b = NodeBuilder::new("T", "n", 1).child(c2).child(c1).build();
        assert_eq!(a.id, b.id);
    }

    #[test]
    fn changing_child_changes_parent_hash() {
        let c1 = Hash::from_hex("0".repeat(64)).unwrap();
        let c2 = Hash::from_hex("1".repeat(64)).unwrap();
        let a = NodeBuilder::new("T", "n", 1).child(c1).build();
        let b = NodeBuilder::new("T", "n", 1).child(c2).build();
        assert_ne!(a.id, b.id);
    }
}
