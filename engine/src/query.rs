//! Phase 3 query layer.
//!
//! Reads are deterministic and compositional (§4.2/§4.3) — no LLM runs on the
//! read path. A query is a start set (seed hashes, text match, or vector
//! similarity) plus a pipeline of graph-shaped operations (`traverse`,
//! `filter_type`, `where_connected`, `as_of`, …). `execute` returns a
//! `Subgraph` rather than flat rows (§4.3).
//!
//! The design intentionally echoes Graphiti's hybrid retrieval: the start set
//! chooses *which worlds to look at*, and the pipeline walks typed edges from
//! there. Vectors are an entry-point selector, never the final ranker (§3.3).

use std::collections::HashSet;

use crate::error::Result;
use crate::hash::Hash;
use crate::store::{Direction, Store};
use crate::types::{Edge, EdgeType, Node};

#[derive(Debug, Clone, Default)]
pub struct Subgraph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

impl Subgraph {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    pub fn hashes(&self) -> Vec<Hash> {
        self.nodes.iter().map(|n| n.id.clone()).collect()
    }
    pub fn contains(&self, h: &Hash) -> bool {
        self.nodes.iter().any(|n| n.id == *h)
    }
}

#[derive(Debug, Clone)]
enum StartSet {
    Seeds(Vec<Hash>),
    Text { q: String, k: usize },
    Similar { vec: Vec<f32>, k: usize },
}

#[derive(Debug, Clone)]
enum Op {
    Traverse {
        edge_type: Option<EdgeType>,
        direction: Direction,
    },
    FilterType(String),
    FilterTime {
        from: Option<i64>,
        to: Option<i64>,
    },
    FilterName(String),
    WhereConnected {
        edge_type: EdgeType,
        direction: Direction,
        target: Hash,
    },
    InWorld(Hash),
    Limit(usize),
}

pub struct QueryBuilder<'a> {
    store: &'a Store,
    start: Option<StartSet>,
    ops: Vec<Op>,
    include_superseded: bool,
    as_of: Option<i64>,
    prefer_summaries: bool,
}

impl<'a> QueryBuilder<'a> {
    pub fn new(store: &'a Store) -> Self {
        Self {
            store,
            start: None,
            ops: Vec::new(),
            include_superseded: false,
            as_of: None,
            prefer_summaries: false,
        }
    }

    pub fn seed(mut self, h: Hash) -> Self {
        match &mut self.start {
            Some(StartSet::Seeds(v)) => v.push(h),
            _ => self.start = Some(StartSet::Seeds(vec![h])),
        }
        self
    }

    pub fn seeds(mut self, hs: impl IntoIterator<Item = Hash>) -> Self {
        self.start = Some(StartSet::Seeds(hs.into_iter().collect()));
        self
    }

    /// BM25 text entry point.
    pub fn text(mut self, q: impl Into<String>, k: usize) -> Self {
        self.start = Some(StartSet::Text { q: q.into(), k });
        self
    }

    /// Vector entry point (§3.3 use #1: entry-point lookup).
    pub fn similar_to(mut self, vec: Vec<f32>, k: usize) -> Self {
        self.start = Some(StartSet::Similar { vec, k });
        self
    }

    pub fn traverse(self, edge_type: EdgeType) -> Self {
        self.traverse_dir(Some(edge_type), Direction::Both)
    }

    pub fn traverse_dir(mut self, edge_type: Option<EdgeType>, direction: Direction) -> Self {
        self.ops.push(Op::Traverse {
            edge_type,
            direction,
        });
        self
    }

    pub fn filter_type(mut self, t: impl Into<String>) -> Self {
        self.ops.push(Op::FilterType(t.into()));
        self
    }

    pub fn filter_name(mut self, n: impl Into<String>) -> Self {
        self.ops.push(Op::FilterName(n.into()));
        self
    }

    pub fn filter_time(mut self, from: Option<i64>, to: Option<i64>) -> Self {
        self.ops.push(Op::FilterTime { from, to });
        self
    }

    /// Keep only nodes that have an edge of `edge_type` to (or from) `target`.
    /// Used for patterns like "decisions that contradict Q2 guidance".
    pub fn where_connected(
        mut self,
        edge_type: EdgeType,
        direction: Direction,
        target: Hash,
    ) -> Self {
        self.ops.push(Op::WhereConnected {
            edge_type,
            direction,
            target,
        });
        self
    }

    /// Scope the query to a world — `refers_to` is still traversable out
    /// (§4.7), but other edges will not leak results from sibling worlds.
    pub fn in_world(mut self, world: Hash) -> Self {
        self.ops.push(Op::InWorld(world));
        self
    }

    pub fn limit(mut self, n: usize) -> Self {
        self.ops.push(Op::Limit(n));
        self
    }

    pub fn include_superseded(mut self) -> Self {
        self.include_superseded = true;
        self
    }

    /// During `contains` traversals, if a node has any Summary-typed
    /// contains children, return only those and drop the detail siblings.
    /// This is the §6 Phase 6 "summary becomes the default-depth view"
    /// behavior — callers who want raw detail omit this flag.
    pub fn prefer_summaries(mut self) -> Self {
        self.prefer_summaries = true;
        self
    }

    pub fn as_of(mut self, t: i64) -> Self {
        self.as_of = Some(t);
        self
    }

    pub fn execute(mut self) -> Result<Subgraph> {
        let start = self
            .start
            .take()
            .ok_or_else(|| crate::error::Error::Other("query has no start set".into()))?;
        let mut current: Vec<Hash> = match start {
            StartSet::Seeds(h) => h,
            StartSet::Text { q, k } => self
                .store
                .text_search(&q, k)?
                .into_iter()
                .map(|(h, _)| h)
                .collect(),
            StartSet::Similar { vec, k } => self
                .store
                .similar_to(&vec, k)?
                .into_iter()
                .map(|(h, _)| h)
                .collect(),
        };

        // Edges visited across traversals, for the returned Subgraph.
        let mut collected_edges: Vec<Edge> = Vec::new();
        let mut world_scope: Option<HashSet<Hash>> = None;

        let ops = std::mem::take(&mut self.ops);
        for op in ops {
            match op {
                Op::Traverse {
                    edge_type,
                    direction,
                } => {
                    let mut next: Vec<Hash> = Vec::new();
                    let mut seen: HashSet<Hash> = HashSet::new();
                    let is_outgoing_contains = matches!(
                        (edge_type.as_ref(), direction),
                        (Some(EdgeType::Contains), Direction::Outgoing)
                    );
                    for h in &current {
                        // Fast summary-preferred path: batch one SQL per parent
                        // to get (child, type) pairs, then decide pruning in-memory.
                        if self.prefer_summaries && is_outgoing_contains {
                            let kids = self.store.outgoing_contains_children_with_type(h)?;
                            let has_summary = kids.iter().any(|(_, t)| t == "Summary");
                            for (child, ty) in kids {
                                if has_summary && ty != "Summary" {
                                    continue;
                                }
                                if let Some(scope) = &world_scope {
                                    if !scope.contains(&child) {
                                        continue;
                                    }
                                }
                                if seen.insert(child.clone()) {
                                    next.push(child);
                                }
                            }
                            continue;
                        }

                        let edges = self.store.edges_touching(h, edge_type.as_ref(), direction)?;
                        for e in edges {
                            let other = if e.from == *h { &e.to } else { &e.from };
                            if let Some(scope) = &world_scope {
                                let crosses_worlds =
                                    matches!(e.edge_type, EdgeType::RefersTo);
                                if !crosses_worlds && !scope.contains(other) {
                                    continue;
                                }
                            }
                            collected_edges.push(e.clone());
                            if seen.insert(other.clone()) {
                                next.push(other.clone());
                            }
                        }
                    }
                    current = next;
                }
                Op::FilterType(t) => {
                    current = self.filter_by_type(&current, &t)?;
                }
                Op::FilterName(n) => {
                    current = self.filter_by_name(&current, &n)?;
                }
                Op::FilterTime { from, to } => {
                    current = self.filter_by_time(&current, from, to)?;
                }
                Op::WhereConnected {
                    edge_type,
                    direction,
                    target,
                } => {
                    current = self.filter_connected(&current, &edge_type, direction, &target)?;
                }
                Op::InWorld(world) => {
                    world_scope = Some(self.expand_world(&world)?);
                    // Also immediately filter current set to be inside scope.
                    if let Some(scope) = &world_scope {
                        current.retain(|h| scope.contains(h));
                    }
                }
                Op::Limit(n) => {
                    current.truncate(n);
                }
            }
        }

        let nodes = self.load_nodes(&current)?;
        // Ensure edges reference only nodes in the final set (or skip cleanup
        // — the raw edge trace is useful for debugging multi-hop queries).
        Ok(Subgraph {
            nodes,
            edges: dedup_edges(collected_edges),
        })
    }

    fn filter_by_type(&self, hs: &[Hash], t: &str) -> Result<Vec<Hash>> {
        if hs.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = placeholder_list(hs.len());
        let sql = format!(
            "SELECT hash FROM nodes WHERE type = ?1 AND hash IN ({placeholders})"
        );
        let mut stmt = self.store.raw().prepare(&sql)?;
        let mut p: Vec<rusqlite::types::Value> =
            vec![rusqlite::types::Value::from(t.to_string())];
        for h in hs {
            p.push(rusqlite::types::Value::from(h.as_str().to_string()));
        }
        let rows: Vec<String> = stmt
            .query_map(rusqlite::params_from_iter(p), |row| row.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter().map(Hash::from_hex).collect()
    }

    fn filter_by_name(&self, hs: &[Hash], pattern: &str) -> Result<Vec<Hash>> {
        if hs.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = placeholder_list(hs.len());
        let sql = format!(
            "SELECT hash FROM nodes WHERE name LIKE ?1 AND hash IN ({placeholders})"
        );
        let mut stmt = self.store.raw().prepare(&sql)?;
        let mut p: Vec<rusqlite::types::Value> =
            vec![rusqlite::types::Value::from(format!("%{pattern}%"))];
        for h in hs {
            p.push(rusqlite::types::Value::from(h.as_str().to_string()));
        }
        let rows: Vec<String> = stmt
            .query_map(rusqlite::params_from_iter(p), |row| row.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter().map(Hash::from_hex).collect()
    }

    fn filter_by_time(
        &self,
        hs: &[Hash],
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Vec<Hash>> {
        let mut out = Vec::new();
        for h in hs {
            let n = self.store.get_node(h)?;
            if let Some(f) = from {
                if n.t_valid.from < f {
                    continue;
                }
            }
            if let Some(t) = to {
                if let Some(node_to) = n.t_valid.to {
                    if node_to > t {
                        continue;
                    }
                }
            }
            out.push(h.clone());
        }
        Ok(out)
    }

    fn filter_connected(
        &self,
        hs: &[Hash],
        edge_type: &EdgeType,
        direction: Direction,
        target: &Hash,
    ) -> Result<Vec<Hash>> {
        let mut out = Vec::with_capacity(hs.len());
        for h in hs {
            let edges = self.store.edges_touching(h, Some(edge_type), direction)?;
            let connects = edges.iter().any(|e| e.from == *target || e.to == *target);
            if connects {
                out.push(h.clone());
            }
        }
        Ok(out)
    }

    fn expand_world(&self, world: &Hash) -> Result<HashSet<Hash>> {
        // Compute the set of nodes contained in `world`, recursively via
        // `contains` edges AND the node's own `children` list (which is the
        // canonical containment per §3.1).
        let mut scope: HashSet<Hash> = HashSet::new();
        let mut frontier: Vec<Hash> = vec![world.clone()];
        while let Some(h) = frontier.pop() {
            if !scope.insert(h.clone()) {
                continue;
            }
            if let Ok(n) = self.store.get_node(&h) {
                for c in &n.children {
                    frontier.push(c.clone());
                }
            }
            let edges = self
                .store
                .edges_touching(&h, Some(&EdgeType::Contains), Direction::Outgoing)?;
            for e in edges {
                frontier.push(e.to);
            }
        }
        Ok(scope)
    }

    fn load_nodes(&self, hs: &[Hash]) -> Result<Vec<Node>> {
        // Respect superseded filter and as_of.
        let mut out = Vec::with_capacity(hs.len());
        // Preserve order but dedupe.
        let mut seen = HashSet::new();
        for h in hs {
            if !seen.insert(h.clone()) {
                continue;
            }
            let n = self.store.get_node(h)?;
            if !self.include_superseded {
                if let Some(t_to) = n.t_valid.to {
                    let cutoff = self.as_of.unwrap_or(i64::MAX);
                    if t_to <= cutoff {
                        continue;
                    }
                }
            }
            if let Some(cutoff) = self.as_of {
                if n.t_valid.from > cutoff {
                    continue;
                }
            }
            out.push(n);
        }
        Ok(out)
    }
}

fn placeholder_list(n: usize) -> String {
    // ?2, ?3, ..., ?(n+1)   — the first slot is the non-hash parameter.
    (0..n)
        .map(|i| format!("?{}", i + 2))
        .collect::<Vec<_>>()
        .join(",")
}

fn dedup_edges(edges: Vec<Edge>) -> Vec<Edge> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(edges.len());
    for e in edges {
        if seen.insert(e.id.clone()) {
            out.push(e);
        }
    }
    out
}

/// Declarative query spec. The planner picks a start set (§6 Phase 3
/// "query planner that picks among vector/BM25/graph/key based on query
/// shape") and applies the filters/traversals in order.
#[derive(Debug, Clone, Default)]
pub struct QuerySpec {
    pub seeds: Vec<Hash>,
    pub text: Option<String>,
    pub similar: Option<Vec<f32>>,
    pub traversals: Vec<QueryHop>,
    pub filter_type: Option<String>,
    pub world: Option<Hash>,
    pub where_connected: Option<(EdgeType, Direction, Hash)>,
    pub limit: usize,
    pub include_superseded: bool,
    pub as_of: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct QueryHop {
    pub edge_type: Option<EdgeType>,
    pub direction: Direction,
}

/// Heuristic query planner. Picks the start set in this priority order:
///   1. explicit seeds (key lookup — cheapest)
///   2. text (BM25 — cheap, high precision when query has keywords)
///   3. vector (cosine — all-pairs; last resort)
/// and builds a `QueryBuilder` that runs the declared pipeline. Returns a
/// helpful error if none of the three are provided.
pub fn plan<'a>(store: &'a crate::store::Store, spec: QuerySpec) -> Result<QueryBuilder<'a>> {
    let mut q = QueryBuilder::new(store);
    let has_seeds = !spec.seeds.is_empty();
    let has_text = spec.text.is_some();
    let has_vec = spec.similar.is_some();
    match (has_seeds, has_text, has_vec) {
        (true, _, _) => q = q.seeds(spec.seeds.clone()),
        (false, true, _) => q = q.text(spec.text.clone().unwrap(), spec.limit.max(16)),
        (false, false, true) => {
            q = q.similar_to(spec.similar.clone().unwrap(), spec.limit.max(16))
        }
        (false, false, false) => {
            return Err(crate::error::Error::Other(
                "QuerySpec needs at least one of: seeds, text, similar".into(),
            ))
        }
    }
    if let Some(world) = spec.world.clone() {
        q = q.in_world(world);
    }
    for hop in &spec.traversals {
        q = q.traverse_dir(hop.edge_type.clone(), hop.direction);
    }
    if let Some(t) = spec.filter_type.clone() {
        q = q.filter_type(t);
    }
    if let Some((et, dir, target)) = spec.where_connected.clone() {
        q = q.where_connected(et, dir, target);
    }
    if spec.include_superseded {
        q = q.include_superseded();
    }
    if let Some(t) = spec.as_of {
        q = q.as_of(t);
    }
    if spec.limit > 0 {
        q = q.limit(spec.limit);
    }
    Ok(q)
}

