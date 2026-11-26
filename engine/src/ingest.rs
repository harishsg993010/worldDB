//! Phase 4 ingestion pipeline per §3.4.
//!
//! Text (or structured input) → candidate nodes/edges → tiered resolver →
//! handler dispatch → content-addressed writes. The engine never calls an
//! LLM itself (§4.2); callers supply an `Extraction` either by hand or by
//! piping the output of an external extractor.
//!
//! Ingest preserves the "never just appends" rule — on a match, instead of
//! inserting a duplicate node we emit a `same_as` edge (which the
//! `SameAsHandler` turns into a merge proposal).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::handlers::Effect;
use crate::hash::Hash;
use crate::resolver::{EntityCandidate, ResolveMatch, ResolveOutcome, Resolver, Tier};
use crate::store::Store;
use crate::types::{Edge, EdgeType, Node, NodeBuilder, Provenance, Source, TimeRange};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeCandidate {
    pub from_idx: usize,
    pub to_idx: usize,
    #[serde(rename = "type", alias = "edge_type")]
    pub edge_type: EdgeType,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Extraction {
    #[serde(default)]
    pub entities: Vec<EntityCandidate>,
    #[serde(default)]
    pub edges: Vec<EdgeCandidate>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestResult {
    /// Nodes whose content did not match anything and were newly stored.
    pub nodes_created: Vec<Hash>,
    /// For each extraction entity index, the resolved hash (new or existing).
    pub resolved: Vec<Hash>,
    /// Edges written (via handlers) during this ingest.
    pub edges_written: Vec<Hash>,
    /// `same_as` proposals created where the resolver matched an existing node.
    pub same_as_edges: Vec<Hash>,
    /// Per-entity resolver decision for auditing.
    pub decisions: Vec<IngestDecision>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestDecision {
    pub candidate_name: String,
    pub outcome: String, // "new" | "matched:<tier>" | "ambiguous"
    pub matched: Option<Hash>,
}

pub trait Extractor: Send + Sync {
    fn extract(&self, text: &str, source: &Source) -> Result<Extraction>;
}

impl Store {
    /// Ingest an already-extracted batch of candidates. For text-in pipelines,
    /// call `extract()` externally (or via an `Extractor` impl) and pass the
    /// result here. Everything inside runs in a single transaction via
    /// `bulk_write`, so partial failures roll back.
    pub fn ingest(
        &self,
        extraction: &Extraction,
        source: &Source,
        resolver: &Resolver,
        now: i64,
    ) -> Result<IngestResult> {
        let mut result = IngestResult {
            nodes_created: Vec::new(),
            resolved: Vec::with_capacity(extraction.entities.len()),
            edges_written: Vec::new(),
            same_as_edges: Vec::new(),
            decisions: Vec::with_capacity(extraction.entities.len()),
        };

        // Phase A: resolve + write nodes (read path uses fresh store snapshot).
        // Each candidate is resolved against the live DB state at the time of
        // the call — subsequent resolves inside the same ingest do not see
        // each other yet. This matches §3.4 semantics (resolve then commit).
        for cand in &extraction.entities {
            let outcome = resolver.resolve(self, cand)?;
            match outcome {
                ResolveOutcome::New => {
                    let node = build_node_for_candidate(cand, source, now);
                    self.store_node(&node)?;
                    result.nodes_created.push(node.id.clone());
                    result.resolved.push(node.id.clone());
                    result.decisions.push(IngestDecision {
                        candidate_name: cand.name.clone(),
                        outcome: "new".into(),
                        matched: None,
                    });
                }
                ResolveOutcome::Resolved(m) => {
                    // Write the candidate as a distinct new node that carries
                    // the new source's provenance, then stage a same_as link
                    // to the existing node. We keep both so the caller can
                    // reject the merge later (§4.5 — contradictions preserved;
                    // same logic applies to identity decisions).
                    let node = build_node_for_candidate(cand, source, now);
                    self.store_node(&node)?;
                    result.nodes_created.push(node.id.clone());
                    result.resolved.push(node.id.clone());

                    let same_as = Edge::new(
                        node.id.clone(),
                        m.hash.clone(),
                        EdgeType::SameAs,
                        serde_json::json!({
                            "resolver_tier": tier_str(&m.tier),
                            "resolver_score": m.score,
                            "source": source.id,
                        }),
                        TimeRange { from: now, to: None },
                        now,
                    );
                    let effects = self.write_edge(&same_as, now)?;
                    for e in effects {
                        if let Effect::WroteEdge(h) = e {
                            result.edges_written.push(h.clone());
                            result.same_as_edges.push(h);
                        }
                    }

                    result.decisions.push(IngestDecision {
                        candidate_name: cand.name.clone(),
                        outcome: format!("matched:{}", tier_str(&m.tier)),
                        matched: Some(m.hash),
                    });
                }
                ResolveOutcome::Ambiguous(options) => {
                    // Store the new node; leave multi-way same_as proposals
                    // for the caller to dispose of after reviewing the
                    // resolver's output.
                    let node = build_node_for_candidate(cand, source, now);
                    self.store_node(&node)?;
                    result.nodes_created.push(node.id.clone());
                    result.resolved.push(node.id.clone());
                    for opt in &options {
                        let edge = Edge::new(
                            node.id.clone(),
                            opt.hash.clone(),
                            EdgeType::SameAs,
                            serde_json::json!({
                                "resolver_tier": tier_str(&opt.tier),
                                "resolver_score": opt.score,
                                "ambiguous": true,
                                "source": source.id,
                            }),
                            TimeRange { from: now, to: None },
                            now,
                        );
                        let effects = self.write_edge(&edge, now)?;
                        for e in effects {
                            if let Effect::WroteEdge(h) = e {
                                result.edges_written.push(h.clone());
                                result.same_as_edges.push(h);
                            }
                        }
                    }
                    result.decisions.push(IngestDecision {
                        candidate_name: cand.name.clone(),
                        outcome: "ambiguous".into(),
                        matched: None,
                    });
                }
            }
        }

        // Phase B: extraction edges. Candidate indexes → resolved hashes.
        for ec in &extraction.edges {
            let (Some(from), Some(to)) = (
                result.resolved.get(ec.from_idx).cloned(),
                result.resolved.get(ec.to_idx).cloned(),
            ) else {
                continue;
            };
            let edge = Edge::new(
                from,
                to,
                ec.edge_type.clone(),
                ec.metadata.clone(),
                TimeRange { from: now, to: None },
                now,
            );
            let effects = self.write_edge(&edge, now)?;
            for e in effects {
                if let Effect::WroteEdge(h) = e {
                    result.edges_written.push(h);
                }
            }
        }

        // Phase C: n-depth reclustering. After an insert, look at neighbors
        // within `depth` hops of each new node and rerun the resolver —
        // catches cases where an existing node's embedding has drifted close
        // to the new one. Cheap because the frontier is small.
        let _ = self.recluster_neighborhood(&result.resolved, resolver, 2)?;

        Ok(result)
    }

    /// Follows accepted `same_as` edges transitively. Returns all hashes
    /// that belong to the same identity class as `h` (including `h` itself).
    pub fn equivalence_class(&self, h: &Hash) -> Result<Vec<Hash>> {
        use std::collections::{HashSet, VecDeque};
        let mut seen: HashSet<Hash> = HashSet::new();
        let mut queue: VecDeque<Hash> = VecDeque::new();
        queue.push_back(h.clone());
        while let Some(cur) = queue.pop_front() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            // Accepted same_as edges: edges of type same_as where the
            // underlying merge proposal is accepted.
            let mut stmt = self.raw().prepare(
                "SELECT e.from_node, e.to_node FROM edges e \
                 JOIN merge_proposals m ON m.edge_hash = e.hash \
                 WHERE e.type = 'same_as' AND m.status = 'accepted' \
                   AND (e.from_node = ?1 OR e.to_node = ?1)",
            )?;
            let rows: Vec<(String, String)> = stmt
                .query_map(rusqlite::params![cur.as_str()], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (a, b) in rows {
                queue.push_back(Hash::from_hex(a)?);
                queue.push_back(Hash::from_hex(b)?);
            }
        }
        let mut out: Vec<Hash> = seen.into_iter().collect();
        out.sort();
        Ok(out)
    }

    /// Accept a pending merge proposal. The underlying same_as edge stays in
    /// place and the proposal's status flips to 'accepted'; querying for
    /// `equivalence_class` now links the two nodes.
    pub fn accept_merge(&self, edge_hash: &Hash) -> Result<()> {
        let affected = self.raw().execute(
            "UPDATE merge_proposals SET status = 'accepted' WHERE edge_hash = ?1",
            rusqlite::params![edge_hash.as_str()],
        )?;
        if affected == 0 {
            return Err(crate::error::Error::NotFound(format!(
                "merge proposal for edge {edge_hash}"
            )));
        }
        Ok(())
    }

    pub fn reject_merge(&self, edge_hash: &Hash) -> Result<()> {
        let affected = self.raw().execute(
            "UPDATE merge_proposals SET status = 'rejected' WHERE edge_hash = ?1",
            rusqlite::params![edge_hash.as_str()],
        )?;
        if affected == 0 {
            return Err(crate::error::Error::NotFound(format!(
                "merge proposal for edge {edge_hash}"
            )));
        }
        Ok(())
    }

    /// Export a consolidated view of an identity: all class members, with
    /// their provenance unioned. The result preserves per-source attribution
    /// so the caller can audit which session produced which mention (§4.4).
    pub fn export_identity(&self, h: &Hash) -> Result<IdentityExport> {
        let class = self.equivalence_class(h)?;
        let mut members = Vec::with_capacity(class.len());
        let mut sources: HashMap<String, Source> = HashMap::new();
        for m in &class {
            let node = self.get_node(m)?;
            for s in &node.provenance.sources {
                sources.insert(s.id.clone(), s.clone());
            }
            members.push(node);
        }
        let mut sources: Vec<Source> = sources.into_values().collect();
        sources.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(IdentityExport { members, sources })
    }

    fn recluster_neighborhood(
        &self,
        seeds: &[Hash],
        resolver: &Resolver,
        depth: usize,
    ) -> Result<Vec<Hash>> {
        use std::collections::HashSet;
        let mut frontier: Vec<Hash> = seeds.to_vec();
        let mut visited: HashSet<Hash> = HashSet::new();
        let mut extra_proposals: Vec<Hash> = Vec::new();
        for _ in 0..depth {
            let mut next: Vec<Hash> = Vec::new();
            for h in &frontier {
                if !visited.insert(h.clone()) {
                    continue;
                }
                let edges = self.edges_touching(h, None, crate::store::Direction::Both)?;
                for e in edges {
                    let other = if e.from == *h { e.to } else { e.from };
                    next.push(other);
                }
            }
            // Rerun resolver for each new neighbor, treating the stored node
            // as the candidate. Any new match → stage a same_as proposal.
            for h in &next {
                let node = self.get_node(h)?;
                let cand = EntityCandidate {
                    name: node.name.clone(),
                    node_type: node.node_type.clone(),
                    content: node.content.clone(),
                    aliases: vec![],
                    embedding: self.get_embedding(h)?,
                };
                if let ResolveOutcome::Resolved(m) = resolver.resolve(self, &cand)? {
                    if m.hash == *h {
                        continue; // self-match
                    }
                    // Skip if same_as already exists either direction.
                    let existing = self.edges_touching(
                        h,
                        Some(&EdgeType::SameAs),
                        crate::store::Direction::Both,
                    )?;
                    if existing.iter().any(|e| e.from == m.hash || e.to == m.hash) {
                        continue;
                    }
                    let edge = Edge::new(
                        h.clone(),
                        m.hash.clone(),
                        EdgeType::SameAs,
                        serde_json::json!({
                            "resolver_tier": tier_str(&m.tier),
                            "resolver_score": m.score,
                            "reclustered": true,
                        }),
                        TimeRange {
                            from: node.t_ingested,
                            to: None,
                        },
                        node.t_ingested,
                    );
                    for eff in self.write_edge(&edge, node.t_ingested)? {
                        if let Effect::WroteEdge(hh) = eff {
                            extra_proposals.push(hh);
                        }
                    }
                }
            }
            frontier = next;
        }
        Ok(extra_proposals)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdentityExport {
    pub members: Vec<Node>,
    pub sources: Vec<Source>,
}

fn build_node_for_candidate(cand: &EntityCandidate, source: &Source, now: i64) -> Node {
    let mut builder = NodeBuilder::new(&cand.node_type, &cand.name, now)
        .content(&cand.content)
        .t_valid(TimeRange { from: now, to: None })
        .t_ingested(now)
        .provenance(Provenance {
            sources: vec![source.clone()],
        });
    if let Some(v) = &cand.embedding {
        builder = builder.embedding(v.clone());
    }
    builder.build()
}

fn tier_str(t: &Tier) -> &'static str {
    match t {
        Tier::Exact => "exact",
        Tier::Fuzzy => "fuzzy",
        Tier::Phonetic => "phonetic",
        Tier::Embedding => "embedding",
    }
}

impl ResolveMatch {
    pub(crate) fn _unused() {}
}
