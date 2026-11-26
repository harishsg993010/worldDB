//! Edge-type handlers per CODING_AGENT_PROMPT §3.2, §3.4.
//!
//! Every edge write goes through its type's handler (§3.4 "never just
//! appends"). The handler owns the on_insert behavior: structural edges are
//! pass-through; `supersedes` closes the target's validity; `contradicts`
//! records both sides as conflicting; `same_as` stages a merge proposal for
//! Phase 4 to resolve.
//!
//! Handlers receive a transaction so their effects are atomic with the edge
//! row itself. Side-effects are reported as `Effect`s for audit.

use std::collections::HashMap;

use rusqlite::{params, Transaction};

use crate::error::Result;
use crate::hash::Hash;
use crate::store::Store;
use crate::types::{Edge, EdgeType};

#[derive(Debug, Clone)]
pub enum Effect {
    WroteEdge(Hash),
    ClosedNodeValidity { node: Hash, t_valid_to: i64 },
    FlaggedContradiction { a: Hash, b: Hash },
    CreatedMergeProposal { edge: Hash, a: Hash, b: Hash },
}

pub struct HandlerCtx<'a> {
    pub tx: &'a Transaction<'a>,
    pub registry: &'a HandlerRegistry,
    pub now: i64,
}

pub trait EdgeHandler: Send + Sync {
    fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>>;

    fn on_delete(&self, _ctx: &HandlerCtx, _edge: &Edge) -> Result<Vec<Effect>> {
        Ok(Vec::new())
    }
}

/// Default handler: just writes the edge row. Used for structural edges
/// (`contains`, `refers_to`, `instance_of`, etc.) where semantics are defined
/// at query time rather than write time.
pub struct PassThroughHandler;

impl EdgeHandler for PassThroughHandler {
    fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>> {
        Store::insert_edge_row(ctx.tx, edge)?;
        Ok(vec![Effect::WroteEdge(edge.id.clone())])
    }
}

/// `A supersedes B` — B is historical. Convention: `edge.from` is the new
/// fact, `edge.to` is the superseded one. Closes B's `t_valid.to` at the
/// moment the new fact takes effect, so default queries surface only A.
pub struct SupersedesHandler;

impl EdgeHandler for SupersedesHandler {
    fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>> {
        Store::insert_edge_row(ctx.tx, edge)?;
        // Close the superseded node's validity as of the new fact's validity
        // start. Only tighten — never extend an already-closed interval.
        let t_close = edge.t_valid.from;
        ctx.tx.execute(
            "UPDATE nodes \
             SET t_valid_to = ?1 \
             WHERE hash = ?2 AND (t_valid_to IS NULL OR t_valid_to > ?1)",
            params![t_close, edge.to.as_str()],
        )?;
        Ok(vec![
            Effect::WroteEdge(edge.id.clone()),
            Effect::ClosedNodeValidity {
                node: edge.to.clone(),
                t_valid_to: t_close,
            },
        ])
    }
}

/// `A contradicts B` — preserve both (§4.5), surface the conflict. The edge
/// itself is the flag; query code scans contradicts edges to surface
/// conflicts alongside results.
pub struct ContradictsHandler;

impl EdgeHandler for ContradictsHandler {
    fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>> {
        Store::insert_edge_row(ctx.tx, edge)?;
        Ok(vec![
            Effect::WroteEdge(edge.id.clone()),
            Effect::FlaggedContradiction {
                a: edge.from.clone(),
                b: edge.to.clone(),
            },
        ])
    }
}

/// `A same_as B` — stage a merge proposal. The actual merge is executed in
/// Phase 4 after confirmation (§3.4 step 4).
pub struct SameAsHandler;

impl EdgeHandler for SameAsHandler {
    fn on_insert(&self, ctx: &HandlerCtx, edge: &Edge) -> Result<Vec<Effect>> {
        Store::insert_edge_row(ctx.tx, edge)?;
        ctx.tx.execute(
            "INSERT OR IGNORE INTO merge_proposals \
             (edge_hash, node_a, node_b, status, created_at) \
             VALUES (?1, ?2, ?3, 'pending', ?4)",
            params![
                edge.id.as_str(),
                edge.from.as_str(),
                edge.to.as_str(),
                ctx.now,
            ],
        )?;
        Ok(vec![
            Effect::WroteEdge(edge.id.clone()),
            Effect::CreatedMergeProposal {
                edge: edge.id.clone(),
                a: edge.from.clone(),
                b: edge.to.clone(),
            },
        ])
    }
}

pub struct HandlerRegistry {
    map: HashMap<String, Box<dyn EdgeHandler>>,
    fallback: Box<dyn EdgeHandler>,
}

impl HandlerRegistry {
    pub fn empty() -> Self {
        Self {
            map: HashMap::new(),
            fallback: Box::new(PassThroughHandler),
        }
    }

    /// Default ontology from §3.2.
    pub fn default_set() -> Self {
        let mut r = Self::empty();
        // Pass-through for structural/referential types — semantics live in
        // query rewriting and the consolidator, not the insert path.
        for t in [
            EdgeType::Contains,
            EdgeType::RefersTo,
            EdgeType::InstanceOf,
            EdgeType::SubtypeOf,
            EdgeType::Causes,
            EdgeType::Precedes,
            EdgeType::Implies,
            EdgeType::DerivedFrom,
        ] {
            r.register(&t, Box::new(PassThroughHandler));
        }
        r.register(&EdgeType::Supersedes, Box::new(SupersedesHandler));
        r.register(&EdgeType::Contradicts, Box::new(ContradictsHandler));
        r.register(&EdgeType::SameAs, Box::new(SameAsHandler));
        r
    }

    pub fn register(&mut self, t: &EdgeType, h: Box<dyn EdgeHandler>) {
        self.map.insert(t.as_str(), h);
    }

    pub fn handler_for(&self, t: &EdgeType) -> &dyn EdgeHandler {
        self.map
            .get(&t.as_str())
            .map(|b| b.as_ref())
            .unwrap_or(self.fallback.as_ref())
    }
}

impl Default for HandlerRegistry {
    fn default() -> Self {
        Self::default_set()
    }
}
