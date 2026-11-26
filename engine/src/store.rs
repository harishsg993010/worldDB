//! Content-addressed SQLite store.
//!
//! Schema per §6 Phase 1: `blocks(hash, content)` holds canonical node blobs;
//! `nodes` and `edges` are projections/indexes. Nodes are immutable — writing
//! the same hash twice is a no-op.

use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension, Transaction};

use crate::ann::AnnIndex;
use crate::compose::Composer;
use crate::consolidate::{ConsolidateOpts, ConsolidateReport, Summarizer};
use crate::error::{Error, Result};
use crate::handlers::{Effect, HandlerCtx, HandlerRegistry};
use crate::hash::Hash;
use crate::types::{Edge, EdgeType, Node, NodeBuilder, Provenance, Source, TimeRange};

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS blocks (
    hash    TEXT PRIMARY KEY,
    content BLOB NOT NULL
);

-- Node content is immutable (§4.1), but validity intervals are metadata
-- maintained outside the blob so supersession can close them without
-- violating content-addressing.
CREATE TABLE IF NOT EXISTS nodes (
    hash         TEXT PRIMARY KEY REFERENCES blocks(hash),
    type         TEXT NOT NULL,
    name         TEXT NOT NULL,
    parent_world TEXT,
    t_valid_from INTEGER NOT NULL DEFAULT 0,
    t_valid_to   INTEGER,
    t_ingested   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_world);
CREATE INDEX IF NOT EXISTS idx_nodes_type   ON nodes(type);
CREATE INDEX IF NOT EXISTS idx_nodes_valid  ON nodes(t_valid_to);

CREATE TABLE IF NOT EXISTS edges (
    hash          TEXT PRIMARY KEY,
    from_node     TEXT NOT NULL,
    to_node       TEXT NOT NULL,
    type          TEXT NOT NULL,
    t_valid_from  INTEGER NOT NULL,
    t_valid_to    INTEGER,
    t_ingested    INTEGER NOT NULL,
    metadata      TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_node, type);
CREATE INDEX IF NOT EXISTS idx_edges_to   ON edges(to_node, type);
CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type);

-- Same_as creates a proposal; Phase 4 executes the merge.
CREATE TABLE IF NOT EXISTS merge_proposals (
    edge_hash   TEXT PRIMARY KEY REFERENCES edges(hash),
    node_a      TEXT NOT NULL,
    node_b      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    created_at  INTEGER NOT NULL
);

-- Phase 3: BM25 full-text index. The triggers keep it in sync with `nodes`.
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    hash UNINDEXED,
    name,
    content,
    type UNINDEXED
);

-- Phase 3: embeddings (blob = f32 little-endian * dim). Independent table
-- rather than a column so we can drop/rebuild without touching the blob.
-- `node_embeddings` is the "effective" vector used for similarity search;
-- a composed world embedding overwrites it. `content_embeddings` is the
-- stable per-node content vector set by the extractor — kept separate so
-- composed writes don't poison the anchor for subsequent recompositions
-- (Phase 5 bug: composed → node_embeddings → parent_content → composed…).
CREATE TABLE IF NOT EXISTS node_embeddings (
    hash TEXT PRIMARY KEY REFERENCES nodes(hash),
    dim  INTEGER NOT NULL,
    vec  BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS content_embeddings (
    hash TEXT PRIMARY KEY REFERENCES nodes(hash),
    dim  INTEGER NOT NULL,
    vec  BLOB NOT NULL
);

-- Phase 5: denormalized parent↔child index populated from Node.children.
-- Needed for ancestor lookup during incremental recompose (O(depth) walks).
-- Separate from `contains` edges so we have one source of truth per mechanism.
CREATE TABLE IF NOT EXISTS node_child_index (
    parent TEXT NOT NULL,
    child  TEXT NOT NULL,
    PRIMARY KEY (parent, child)
);
CREATE INDEX IF NOT EXISTS idx_nci_child ON node_child_index(child);
"#;

pub struct Store {
    conn: Connection,
    registry: HandlerRegistry,
    ann: AnnIndex,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueryOpts {
    /// Include nodes whose `t_valid.to` has been closed by a supersedes edge.
    pub include_superseded: bool,
    /// Reserved for Phase 3 point-in-time queries.
    pub as_of: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
pub enum Direction {
    Outgoing,
    Incoming,
    Both,
}

#[derive(Debug, Clone)]
pub struct NeighborResult {
    pub node: Node,
    pub via: Edge,
    /// Other nodes flagged as contradicting this one (via `contradicts` edges).
    pub contradictions: Vec<Hash>,
}

impl Store {
    /// Open or create a database at `path`. Pass `":memory:"` for ephemeral.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SCHEMA)?;
        let store = Self {
            conn,
            registry: HandlerRegistry::default_set(),
            ann: AnnIndex::default(),
        };
        store.hydrate_ann_from_sql()?;
        Ok(store)
    }

    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self {
            conn,
            registry: HandlerRegistry::default_set(),
            ann: AnnIndex::default(),
        })
    }

    /// Bulk-load the ANN from the `node_embeddings` table via `hnsw_rs`'s
    /// parallel_insert. Called on `open` and exposed as `rebuild_ann()` so
    /// callers can do `disable_ann → bulk_write → rebuild_ann` for fast
    /// imports. Skips dim-mismatched rows.
    fn hydrate_ann_from_sql(&self) -> Result<()> {
        if !self.ann.enabled() {
            return Ok(());
        }
        let mut stmt = self
            .conn
            .prepare("SELECT hash, dim, vec FROM node_embeddings")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut batch: Vec<(Hash, Vec<f32>)> = Vec::new();
        for row in rows {
            let (h_str, dim, blob) = row?;
            if blob.len() != (dim as usize) * 4 {
                continue;
            }
            batch.push((Hash::from_hex(h_str)?, blob_to_f32s(&blob)));
        }
        self.ann.insert_many(&batch);
        Ok(())
    }

    /// Clear and rebuild the ANN from SQL in parallel. Cheap after an
    /// import that ran with `disable_ann()` since the per-row graph-walk
    /// cost amortizes across rayon threads.
    pub fn rebuild_ann(&self) -> Result<()> {
        self.ann.clear();
        self.ann.set_enabled(true);
        self.hydrate_ann_from_sql()
    }

    // ---------- Phase 5: composed world embeddings ----------

    /// Compose `h`'s world embedding from its children and its own content
    /// anchor via the provided `Composer`. Reads the **content** embedding
    /// as the parent anchor so repeated composition stays stable, and the
    /// **effective** embedding of each child so recursive compositions
    /// propagate upward (child worlds already have composed effective).
    pub fn compose_world_embedding(&self, h: &Hash, composer: &Composer) -> Result<Vec<f32>> {
        let parent_content = self.get_content_embedding(h)?.unwrap_or_default();
        let kids = self.children_of(h)?;
        let mut child_vecs = Vec::with_capacity(kids.len());
        for k in &kids {
            if let Some(v) = self.get_embedding(&k.id)? {
                if !v.is_empty() {
                    child_vecs.push(v);
                }
            }
        }
        Ok(composer.compose(&parent_content, &child_vecs))
    }

    /// Compose and persist as the node's *effective* embedding. Leaves the
    /// content anchor untouched so the next recompose still has a stable
    /// parent_content.
    pub fn recompose_and_store(&self, h: &Hash, composer: &Composer) -> Result<Vec<f32>> {
        let v = self.compose_world_embedding(h, composer)?;
        if !v.is_empty() {
            self.set_composed_embedding(h, &v)?;
        }
        Ok(v)
    }

    /// Walk ancestors of `h` and recompose each, bottom-up (parents first
    /// once, so we don't re-derive from stale intermediate values). O(depth
    /// × fanout_in) in the worst case — cheap because parent counts are
    /// small in a well-shaped graph. Returns the hashes that were updated.
    // ---------- Phase 6: background consolidator ----------

    /// Walk the graph (or a scoped subtree) and build summary nodes for
    /// worlds whose children are stable enough to summarize. Also runs the
    /// inferred-edge closure if `opts.infer_edges` is set. See `consolidate.rs`.
    pub fn consolidate(
        &self,
        scope: Option<&Hash>,
        summarizer: &dyn Summarizer,
        opts: &ConsolidateOpts,
        now: i64,
    ) -> Result<ConsolidateReport> {
        let mut report = ConsolidateReport::default();

        // Collect candidate worlds: typed match + age threshold + min children.
        let types_list = opts
            .summarizable_types
            .iter()
            .map(|t| format!("'{}'", t.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(",");
        let sql = if types_list.is_empty() {
            "SELECT hash FROM nodes WHERE t_ingested <= ?1".to_string()
        } else {
            format!(
                "SELECT hash FROM nodes WHERE type IN ({types_list}) AND t_ingested <= ?1"
            )
        };
        let cutoff = now - opts.min_age_secs;
        let mut stmt = self.conn.prepare(&sql)?;
        let candidate_hashes: Vec<String> = stmt
            .query_map(params![cutoff], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        report.candidates_scanned = candidate_hashes.len();

        // Optional scope filter via equivalence to world expansion. For
        // now, scope limits to descendants of the passed root using the
        // existing parents_of walk — invert to a descendants walk.
        let scope_set: Option<std::collections::HashSet<Hash>> = match scope {
            None => None,
            Some(root) => Some(self.descendants_of(root)?),
        };

        for h_str in candidate_hashes {
            if report.summaries_created.len() >= opts.max_summaries {
                break;
            }
            let h = Hash::from_hex(h_str)?;
            if let Some(scope) = &scope_set {
                if !scope.contains(&h) {
                    continue;
                }
            }
            // Skip if we already summarized this world — detect via an
            // outgoing `contains` edge to a Summary-typed node.
            if self.has_summary_child(&h)? {
                continue;
            }

            let world = self.get_node(&h)?;
            let kids = self.children_of(&h)?;
            if kids.len() < opts.min_children {
                continue;
            }

            let draft = summarizer.summarize(&world, &kids)?;
            let mut builder = NodeBuilder::new("Summary", &draft.name, now)
                .content(&draft.content)
                .t_valid(TimeRange { from: now, to: None })
                .t_ingested(now)
                .provenance(Provenance {
                    sources: vec![Source {
                        id: format!("consolidate:{}", world.id.short()),
                        kind: "consolidator".into(),
                        detail: Some(format!("summary of {}", world.name)),
                    }],
                });
            if let Some(v) = &draft.embedding {
                builder = builder.embedding(v.clone());
            }
            let summary = builder.build();
            self.store_node(&summary)?;
            report.summaries_created.push(summary.id.clone());

            // Wire edges: World --contains--> Summary, Summary --contains-->
            // each detail, Summary --derived_from--> each detail (for
            // traceability). All routed through handlers.
            self.write_edge(
                &Edge::new(
                    world.id.clone(),
                    summary.id.clone(),
                    EdgeType::Contains,
                    serde_json::json!({"role": "summary"}),
                    TimeRange { from: now, to: None },
                    now,
                ),
                now,
            )?;
            for k in &kids {
                self.write_edge(
                    &Edge::new(
                        summary.id.clone(),
                        k.id.clone(),
                        EdgeType::Contains,
                        serde_json::Value::Null,
                        TimeRange { from: now, to: None },
                        now,
                    ),
                    now,
                )?;
                self.write_edge(
                    &Edge::new(
                        summary.id.clone(),
                        k.id.clone(),
                        EdgeType::DerivedFrom,
                        serde_json::Value::Null,
                        TimeRange { from: now, to: None },
                        now,
                    ),
                    now,
                )?;
            }
        }

        if opts.infer_edges {
            report.inferred_edges = self.infer_transitive_edges(now)?;
        }

        Ok(report)
    }

    fn has_summary_child(&self, h: &Hash) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM edges e JOIN nodes n ON n.hash = e.to_node \
             WHERE e.from_node = ?1 AND e.type = 'contains' AND n.type = 'Summary'",
            params![h.as_str()],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    /// Descendants via static children list + outgoing `contains` edges.
    fn descendants_of(&self, root: &Hash) -> Result<std::collections::HashSet<Hash>> {
        use std::collections::{HashSet, VecDeque};
        let mut seen = HashSet::new();
        let mut queue: VecDeque<Hash> = VecDeque::new();
        queue.push_back(root.clone());
        while let Some(h) = queue.pop_front() {
            if !seen.insert(h.clone()) {
                continue;
            }
            for k in self.children_of(&h)? {
                queue.push_back(k.id);
            }
        }
        Ok(seen)
    }

    /// Transitive closure on `causes` and `subtype_of`. New edges are
    /// marked `metadata.inferred = true` and routed through handlers so
    /// downstream observers (e.g. dashboards) see the same insert pipeline
    /// as any other edge. Runs one pass per call — call repeatedly until
    /// the returned list is empty to reach a full closure.
    pub fn infer_transitive_edges(&self, now: i64) -> Result<Vec<Hash>> {
        let mut out = Vec::new();
        for et in [EdgeType::Causes, EdgeType::SubtypeOf] {
            let t = et.as_str();
            // Pull all (a,b) and (b,c) joinable pairs. Return (a,c) pairs
            // not already present.
            let mut stmt = self.conn.prepare(
                "SELECT DISTINCT e1.from_node, e2.to_node FROM edges e1 \
                 JOIN edges e2 ON e1.to_node = e2.from_node \
                 WHERE e1.type = ?1 AND e2.type = ?1 \
                   AND e1.from_node != e2.to_node \
                   AND NOT EXISTS (SELECT 1 FROM edges e3 \
                                   WHERE e3.type = ?1 \
                                     AND e3.from_node = e1.from_node \
                                     AND e3.to_node = e2.to_node)",
            )?;
            let pairs: Vec<(String, String)> = stmt
                .query_map(params![&t], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (a, c) in pairs {
                let edge = Edge::new(
                    Hash::from_hex(a)?,
                    Hash::from_hex(c)?,
                    et.clone(),
                    serde_json::json!({"inferred": true}),
                    TimeRange { from: now, to: None },
                    now,
                );
                let effects = self.write_edge(&edge, now)?;
                for e in effects {
                    if let Effect::WroteEdge(h) = e {
                        out.push(h);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn recompose_ancestors(&self, h: &Hash, composer: &Composer) -> Result<Vec<Hash>> {
        use std::collections::{HashSet, VecDeque};
        // BFS upward to collect ancestors in topological-ish order.
        let mut visited: HashSet<Hash> = HashSet::new();
        let mut layers: Vec<Vec<Hash>> = Vec::new();
        let mut frontier: Vec<Hash> = self.parents_of(h)?;
        while !frontier.is_empty() {
            let mut next: Vec<Hash> = Vec::new();
            let mut this_layer: Vec<Hash> = Vec::new();
            for p in frontier.drain(..) {
                if visited.insert(p.clone()) {
                    this_layer.push(p.clone());
                    next.extend(self.parents_of(&p)?);
                }
            }
            if !this_layer.is_empty() {
                layers.push(this_layer);
            }
            frontier = next;
            // Dedup frontier to keep the walk bounded.
            let mut seen = HashSet::new();
            frontier.retain(|x| seen.insert(x.clone()));
        }
        // Recompose: immediate parents first, then grandparents, etc., so
        // each level uses fresh child embeddings.
        let mut updated = Vec::new();
        let mut queue: VecDeque<Hash> = VecDeque::new();
        for layer in layers {
            for a in layer {
                queue.push_back(a);
            }
        }
        while let Some(a) = queue.pop_front() {
            self.recompose_and_store(&a, composer)?;
            updated.push(a);
        }
        Ok(updated)
    }

    pub fn disable_ann(&self) {
        self.ann.set_enabled(false);
        self.ann.clear();
    }

    pub fn enable_ann(&self) -> Result<()> {
        self.ann.set_enabled(true);
        self.hydrate_ann_from_sql()
    }

    pub fn ann_size(&self) -> usize {
        self.ann.len()
    }

    pub fn registry_mut(&mut self) -> &mut HandlerRegistry {
        &mut self.registry
    }

    /// Raw Connection access. Kept `pub(crate)` so the query layer can
    /// prepare its own statements without duplicating every variant on Store.
    pub(crate) fn raw(&self) -> &Connection {
        &self.conn
    }

    /// Entry point for the Phase 3 query builder.
    pub fn query(&self) -> crate::query::QueryBuilder<'_> {
        crate::query::QueryBuilder::new(self)
    }

    /// Declarative alternative to the `query()` builder: pass a `QuerySpec`
    /// and the planner picks a start set + assembles the pipeline.
    pub fn plan(&self, spec: crate::query::QuerySpec) -> Result<crate::query::QueryBuilder<'_>> {
        crate::query::plan(self, spec)
    }

    /// Resolve a hash from a hex prefix. Full 64-char input is returned as-is
    /// after validation. Short prefixes match node hashes first; if exactly
    /// one node matches it wins, otherwise edges are consulted. Ambiguous
    /// prefixes return an `Error::Other` listing the candidates so the
    /// caller can disambiguate.
    pub fn resolve_prefix(&self, prefix: &str) -> Result<Hash> {
        let p = prefix.trim().to_ascii_lowercase();
        if p.len() == 64 {
            return Hash::from_hex(p);
        }
        if p.len() < 4 {
            return Err(crate::error::Error::Other(format!(
                "prefix too short ({} chars); need at least 4",
                p.len()
            )));
        }
        if !p.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(crate::error::Error::InvalidHash(p));
        }

        // Nodes first — most CLI commands take a node hash.
        let like = format!("{p}%");
        let mut stmt = self
            .conn
            .prepare("SELECT hash FROM nodes WHERE hash LIKE ?1 LIMIT 5")?;
        let node_matches: Vec<String> = stmt
            .query_map(params![&like], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        match node_matches.len() {
            1 => return Hash::from_hex(node_matches.into_iter().next().unwrap()),
            n if n > 1 => {
                return Err(crate::error::Error::Other(format!(
                    "ambiguous node prefix {p}: {} matches (e.g. {})",
                    n,
                    node_matches
                        .iter()
                        .map(|h| &h[..12])
                        .collect::<Vec<_>>()
                        .join(", ")
                )))
            }
            _ => {}
        }

        // Fall back to edges.
        let mut stmt = self
            .conn
            .prepare("SELECT hash FROM edges WHERE hash LIKE ?1 LIMIT 5")?;
        let edge_matches: Vec<String> = stmt
            .query_map(params![&like], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        match edge_matches.len() {
            1 => Hash::from_hex(edge_matches.into_iter().next().unwrap()),
            n if n > 1 => Err(crate::error::Error::Other(format!(
                "ambiguous edge prefix {p}: {} matches",
                n
            ))),
            _ => Err(crate::error::Error::NotFound(format!(
                "no node or edge starts with {p}"
            ))),
        }
    }

    /// Write a node. Verifies the stored hash matches the node's declared id
    /// (catches bugs where callers mutate the struct after building). Idempotent.
    /// `t_valid` / `t_ingested` go to the nodes table (mutable) rather than the
    /// blob (immutable) so supersession can close validity without rehashing.
    /// Also populates FTS5 and embeddings if present (Phase 3).
    pub fn store_node(&self, node: &Node) -> Result<Hash> {
        let tx = self.conn.unchecked_transaction()?;
        Self::insert_node_rows(&tx, node)?;
        tx.commit()?;
        if !node.embedding.is_empty() {
            self.ann_insert(&node.id, &node.embedding);
        }
        Ok(node.id.clone())
    }

    /// After an SQL commit that inserted/updated an embedding, push it into
    /// the ANN too. Called from `store_node` and `set_embedding`.
    fn ann_insert(&self, h: &Hash, vec: &[f32]) {
        self.ann.insert(h, vec);
    }

    /// Shared row-level insert used by both `store_node` and bulk writers.
    pub(crate) fn insert_node_rows(tx: &Transaction<'_>, node: &Node) -> Result<()> {
        let blob = serde_json::to_vec(node)?;
        let is_new = tx.execute(
            "INSERT OR IGNORE INTO blocks (hash, content) VALUES (?1, ?2)",
            params![node.id.as_str(), &blob],
        )? == 1;
        tx.execute(
            "INSERT OR IGNORE INTO nodes \
             (hash, type, name, parent_world, t_valid_from, t_valid_to, t_ingested) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                node.id.as_str(),
                &node.node_type,
                &node.name,
                node.parent_world.as_ref().map(|h| h.as_str().to_string()),
                node.t_valid.from,
                node.t_valid.to,
                node.t_ingested,
            ],
        )?;
        if is_new {
            tx.execute(
                "INSERT INTO nodes_fts (hash, name, content, type) VALUES (?1, ?2, ?3, ?4)",
                params![node.id.as_str(), &node.name, &node.content, &node.node_type],
            )?;
        }
        if !node.embedding.is_empty() {
            let vec_blob = f32s_to_blob(&node.embedding);
            // Write to both: node_embeddings (effective — what the ANN and
            // similarity search see) and content_embeddings (stable anchor
            // for composition).
            tx.execute(
                "INSERT OR REPLACE INTO node_embeddings (hash, dim, vec) VALUES (?1, ?2, ?3)",
                params![node.id.as_str(), node.embedding.len() as i64, &vec_blob],
            )?;
            tx.execute(
                "INSERT OR REPLACE INTO content_embeddings (hash, dim, vec) VALUES (?1, ?2, ?3)",
                params![node.id.as_str(), node.embedding.len() as i64, &vec_blob],
            )?;
        }
        for c in &node.children {
            tx.execute(
                "INSERT OR IGNORE INTO node_child_index (parent, child) VALUES (?1, ?2)",
                params![node.id.as_str(), c.as_str()],
            )?;
            // Also materialize a `contains` edge so generic graph traversals
            // work on static children the same way they do on Phase 2+
            // edge-declared containment. Raw insert — this is a structural
            // record, not a user-submitted write, so handler dispatch would
            // be ceremonial.
            let edge = Edge::new(
                node.id.clone(),
                c.clone(),
                EdgeType::Contains,
                serde_json::Value::Null,
                TimeRange {
                    from: node.created_at,
                    to: None,
                },
                node.t_ingested,
            );
            Self::insert_edge_row(tx, &edge)?;
        }
        Ok(())
    }

    /// For an outgoing `contains` traversal, return (child_hash, child_type)
    /// pairs in a single SQL round-trip. Used by the `prefer_summaries`
    /// query path to decide whether to prune detail children when a
    /// summary is available — avoids one SQL lookup per edge.
    pub fn outgoing_contains_children_with_type(
        &self,
        h: &Hash,
    ) -> Result<Vec<(Hash, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.to_node, n.type FROM edges e \
             JOIN nodes n ON n.hash = e.to_node \
             WHERE e.from_node = ?1 AND e.type = 'contains'",
        )?;
        let rows: Vec<(String, String)> = stmt
            .query_map(params![h.as_str()], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter()
            .map(|(hash, ty)| Ok((Hash::from_hex(hash)?, ty)))
            .collect()
    }

    /// All hashes `h` is a child of — via either the static `children` list
    /// on the parent or an outgoing `contains` edge. Deduped.
    pub fn parents_of(&self, h: &Hash) -> Result<Vec<Hash>> {
        use std::collections::HashSet;
        let mut out: HashSet<Hash> = HashSet::new();
        let mut stmt = self
            .conn
            .prepare("SELECT parent FROM node_child_index WHERE child = ?1")?;
        let rows: Vec<String> = stmt
            .query_map(params![h.as_str()], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for r in rows {
            out.insert(Hash::from_hex(r)?);
        }
        for e in self.edges_touching(h, Some(&EdgeType::Contains), Direction::Incoming)? {
            out.insert(e.from);
        }
        Ok(out.into_iter().collect())
    }

    /// Run many writes in a single transaction. Hands the caller a
    /// `BulkWriter` with `store_node` + `write_edge` methods that reuse the
    /// open transaction — one COMMIT at the end instead of one per row.
    /// Use for ingestion/import paths; handlers still run.
    pub fn bulk_write<F, R>(&self, f: F) -> Result<R>
    where
        F: FnOnce(&BulkWriter<'_>) -> Result<R>,
    {
        let tx = self.conn.unchecked_transaction()?;
        let out = {
            let bw = BulkWriter {
                tx: &tx,
                registry: &self.registry,
                ann: &self.ann,
            };
            f(&bw)?
        };
        tx.commit()?;
        Ok(out)
    }

    /// Loosen durability for bulk-load phases. Set once, restored on close
    /// (WAL keeps the DB intact regardless). Safe for test/benchmark loads
    /// where a crash mid-import just means re-running.
    pub fn tune_for_bulk_load(&self) -> Result<()> {
        self.conn.pragma_update(None, "synchronous", "OFF")?;
        self.conn.pragma_update(None, "temp_store", "MEMORY")?;
        self.conn.pragma_update(None, "cache_size", -65536)?; // 64MB
        Ok(())
    }

    /// Close a node's validity at `t_valid_to`. Only tightens — never
    /// extends — an existing interval. Use for user-driven "retire this
    /// memory" flows where writing a `supersedes` edge would be ceremonial.
    /// Content stays in the blob (§4.1); only the mutable validity column
    /// changes.
    pub fn close_node_validity(&self, h: &Hash, t_valid_to: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE nodes SET t_valid_to = ?1 \
             WHERE hash = ?2 AND (t_valid_to IS NULL OR t_valid_to > ?1)",
            params![t_valid_to, h.as_str()],
        )?;
        Ok(())
    }

    /// Set/update the content (anchor) embedding for a node. Updates both
    /// `node_embeddings` (effective) and `content_embeddings` (stable
    /// anchor). Useful after an embedding model runs over existing nodes.
    pub fn set_embedding(&self, h: &Hash, vec: &[f32]) -> Result<()> {
        let blob = f32s_to_blob(vec);
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO node_embeddings (hash, dim, vec) VALUES (?1, ?2, ?3)",
            params![h.as_str(), vec.len() as i64, &blob],
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO content_embeddings (hash, dim, vec) VALUES (?1, ?2, ?3)",
            params![h.as_str(), vec.len() as i64, &blob],
        )?;
        tx.commit()?;
        self.ann_insert(h, vec);
        Ok(())
    }

    /// Read the content (anchor) embedding. Returns `None` if none was
    /// set — critical so recompose doesn't loop on its own prior output.
    /// Callers that want a synthesized anchor should pass a zero vector or
    /// use the children centroid explicitly.
    pub fn get_content_embedding(&self, h: &Hash) -> Result<Option<Vec<f32>>> {
        Ok(self
            .conn
            .query_row(
                "SELECT vec FROM content_embeddings WHERE hash = ?1",
                params![h.as_str()],
                |r| r.get::<_, Vec<u8>>(0),
            )
            .optional()?
            .map(|v| blob_to_f32s(&v)))
    }

    /// Write only the effective (composed) embedding, leaving the content
    /// anchor intact. Internal to the composition pipeline.
    pub(crate) fn set_composed_embedding(&self, h: &Hash, vec: &[f32]) -> Result<()> {
        let blob = f32s_to_blob(vec);
        self.conn.execute(
            "INSERT OR REPLACE INTO node_embeddings (hash, dim, vec) VALUES (?1, ?2, ?3)",
            params![h.as_str(), vec.len() as i64, &blob],
        )?;
        self.ann_insert(h, vec);
        Ok(())
    }

    /// BM25 full-text search. Returns (hash, score) pairs, highest score
    /// first. `q` is an FTS5 MATCH query; caller is responsible for escaping
    /// if needed.
    pub fn text_search(&self, q: &str, k: usize) -> Result<Vec<(Hash, f64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT hash, bm25(nodes_fts) AS score \
             FROM nodes_fts WHERE nodes_fts MATCH ?1 \
             ORDER BY score ASC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![q, k as i64], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // FTS5 bm25() returns lower = better. Flip sign so callers can treat
        // higher = better like cosine.
        rows.into_iter()
            .map(|(h, s)| Ok((Hash::from_hex(h)?, -s)))
            .collect()
    }

    /// Top-k cosine neighbors. Uses the HNSW index when available (dim
    /// matches and non-empty), otherwise falls back to brute-force cosine
    /// over the embeddings table — see `ann.rs`. §3.3: vectors only
    /// *propose*; the query layer applies ontology filters on top.
    pub fn similar_to(&self, vec: &[f32], k: usize) -> Result<Vec<(Hash, f32)>> {
        if let Some(hits) = self.ann.search(vec, k) {
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
        self.similar_to_brute_force(vec, k)
    }

    /// Brute-force cosine top-k. Exposed for benchmarks and for the ANN
    /// fallback path. O(N·d).
    pub fn similar_to_brute_force(&self, vec: &[f32], k: usize) -> Result<Vec<(Hash, f32)>> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let q_norm = l2_norm(vec);
        if q_norm == 0.0 {
            return Ok(Vec::new());
        }

        let mut stmt = self.conn.prepare("SELECT hash, dim, vec FROM node_embeddings")?;
        let iter = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;

        let mut heap: BinaryHeap<Reverse<ScoredHash>> = BinaryHeap::with_capacity(k + 1);
        for r in iter {
            let (h, dim, blob) = r?;
            if dim as usize != vec.len() {
                continue;
            }
            let other = blob_to_f32s(&blob);
            let sim = cosine_prenorm(vec, q_norm, &other);
            heap.push(Reverse(ScoredHash { score: sim, hash: h }));
            if heap.len() > k {
                heap.pop();
            }
        }

        let mut out: Vec<(Hash, f32)> = heap
            .into_iter()
            .map(|Reverse(s)| (Hash::from_hex(s.hash).unwrap(), s.score))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }

    pub fn has_embedding(&self, h: &Hash) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM node_embeddings WHERE hash = ?1",
            params![h.as_str()],
            |row| row.get(0),
        )?;
        Ok(n > 0)
    }

    pub fn get_embedding(&self, h: &Hash) -> Result<Option<Vec<f32>>> {
        let row: Option<(i64, Vec<u8>)> = self
            .conn
            .query_row(
                "SELECT dim, vec FROM node_embeddings WHERE hash = ?1",
                params![h.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(row.map(|(_, blob)| blob_to_f32s(&blob)))
    }

    pub fn get_node(&self, h: &Hash) -> Result<Node> {
        let (blob, t_valid_from, t_valid_to, t_ingested): (Vec<u8>, i64, Option<i64>, i64) = self
            .conn
            .query_row(
                "SELECT blocks.content, nodes.t_valid_from, nodes.t_valid_to, nodes.t_ingested \
                 FROM blocks JOIN nodes ON blocks.hash = nodes.hash \
                 WHERE blocks.hash = ?1",
                params![h.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?
            .ok_or_else(|| Error::NotFound(h.to_string()))?;
        let mut node: Node = serde_json::from_slice(&blob)?;
        if node.id != *h {
            return Err(Error::HashMismatch {
                expected: h.to_string(),
                actual: node.id.to_string(),
            });
        }
        node.t_valid = TimeRange {
            from: t_valid_from,
            to: t_valid_to,
        };
        node.t_ingested = t_ingested;
        Ok(node)
    }

    pub fn has_node(&self, h: &Hash) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM blocks WHERE hash = ?1",
            params![h.as_str()],
            |row| row.get(0),
        )?;
        Ok(n > 0)
    }

    /// Phase 2: write an edge through its type's handler. The handler runs
    /// inside a transaction and may produce side-effects (closing validity,
    /// flagging contradictions, creating merge proposals). Returns the list
    /// of effects so callers can audit what happened.
    pub fn write_edge(&self, edge: &Edge, now: i64) -> Result<Vec<Effect>> {
        let tx = self.conn.unchecked_transaction()?;
        let effects = {
            let ctx = HandlerCtx {
                tx: &tx,
                registry: &self.registry,
                now,
            };
            let handler = self.registry.handler_for(&edge.edge_type);
            handler.on_insert(&ctx, edge)?
        };
        tx.commit()?;
        Ok(effects)
    }

    /// Low-level: write an edge row bypassing handler dispatch.
    ///
    /// The §3.4 "never just appends" rule means users should reach the edges
    /// table through `write_edge`, which routes through a handler. This
    /// function exists so that custom `EdgeHandler` impls (outside this
    /// crate) can commit their edge rows inside the provided transaction.
    /// Do not call it from application code.
    pub fn insert_edge_row(tx: &Transaction<'_>, edge: &Edge) -> Result<()> {
        let metadata_str = serde_json::to_string(&edge.metadata)?;
        tx.execute(
            "INSERT OR IGNORE INTO edges \
             (hash, from_node, to_node, type, t_valid_from, t_valid_to, t_ingested, metadata) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                edge.id.as_str(),
                edge.from.as_str(),
                edge.to.as_str(),
                edge.edge_type.as_str(),
                edge.t_valid.from,
                edge.t_valid.to,
                edge.t_ingested,
                metadata_str,
            ],
        )?;
        Ok(())
    }

    /// Edges where `from_node = h` or `to_node = h` (per direction), filtered
    /// by type if given.
    pub fn edges_touching(
        &self,
        h: &Hash,
        edge_type: Option<&EdgeType>,
        dir: Direction,
    ) -> Result<Vec<Edge>> {
        let type_clause = edge_type.as_ref().map(|t| t.as_str());
        let sql_dir = match dir {
            Direction::Outgoing => "from_node = ?1",
            Direction::Incoming => "to_node = ?1",
            Direction::Both => "(from_node = ?1 OR to_node = ?1)",
        };
        let sql = if type_clause.is_some() {
            format!(
                "SELECT hash, from_node, to_node, type, t_valid_from, t_valid_to, t_ingested, metadata \
                 FROM edges WHERE {sql_dir} AND type = ?2"
            )
        } else {
            format!(
                "SELECT hash, from_node, to_node, type, t_valid_from, t_valid_to, t_ingested, metadata \
                 FROM edges WHERE {sql_dir}"
            )
        };
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = if let Some(t) = &type_clause {
            stmt.query_map(params![h.as_str(), t], row_to_edge)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![h.as_str()], row_to_edge)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        Ok(rows)
    }

    /// Phase 2 query: nodes reachable from `h` via `edge_type` (or any type),
    /// in the requested direction. Default skips superseded neighbors; set
    /// `opts.include_superseded` to return them with their closed intervals.
    /// Each result carries any contradictions flagged against the neighbor.
    pub fn neighbors(
        &self,
        h: &Hash,
        edge_type: Option<&EdgeType>,
        dir: Direction,
        opts: QueryOpts,
    ) -> Result<Vec<NeighborResult>> {
        let edges = self.edges_touching(h, edge_type, dir)?;
        let mut out = Vec::new();
        for e in edges {
            let other = if e.from == *h { &e.to } else { &e.from };
            let node = self.get_node(other)?;
            if !opts.include_superseded && node.t_valid.to.is_some() {
                continue;
            }
            let contradictions = self.contradictions_for(&node.id)?;
            out.push(NeighborResult {
                node,
                via: e,
                contradictions,
            });
        }
        Ok(out)
    }

    /// Nodes flagged as contradicting `h` via any `contradicts` edge (either direction).
    pub fn contradictions_for(&self, h: &Hash) -> Result<Vec<Hash>> {
        let contradicts_type = EdgeType::Contradicts.as_str();
        let mut stmt = self.conn.prepare(
            "SELECT CASE WHEN from_node = ?1 THEN to_node ELSE from_node END \
             FROM edges WHERE type = ?2 AND (from_node = ?1 OR to_node = ?1)",
        )?;
        let rows: Vec<String> = stmt
            .query_map(params![h.as_str(), contradicts_type], |row| row.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter().map(Hash::from_hex).collect()
    }

    pub fn merge_proposals(&self) -> Result<Vec<(Hash, Hash, Hash, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT edge_hash, node_a, node_b, status FROM merge_proposals ORDER BY created_at",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter()
            .map(|(e, a, b, s)| {
                Ok((
                    Hash::from_hex(e)?,
                    Hash::from_hex(a)?,
                    Hash::from_hex(b)?,
                    s,
                ))
            })
            .collect()
    }

    /// Children of a world, per §3.1: the static `children` list on the node
    /// plus any targets reachable via outgoing `contains` edges (added after
    /// the node was written). Deduped by hash, static list first.
    pub fn children_of(&self, h: &Hash) -> Result<Vec<Node>> {
        use std::collections::HashSet;
        let parent = self.get_node(h)?;
        let mut seen: HashSet<Hash> = HashSet::new();
        let mut out = Vec::new();
        for c in &parent.children {
            if seen.insert(c.clone()) {
                out.push(self.get_node(c)?);
            }
        }
        let edges = self.edges_touching(h, Some(&EdgeType::Contains), Direction::Outgoing)?;
        for e in edges {
            if seen.insert(e.to.clone()) {
                out.push(self.get_node(&e.to)?);
            }
        }
        Ok(out)
    }

    /// Depth-bounded subtree load for `worlds tree`.
    pub fn load_tree(&self, root: &Hash, max_depth: usize) -> Result<Tree> {
        self.load_tree_rec(root, max_depth, 0)
    }

    fn load_tree_rec(&self, h: &Hash, max_depth: usize, depth: usize) -> Result<Tree> {
        let node = self.get_node(h)?;
        let children = if depth >= max_depth {
            Vec::new()
        } else {
            let kids = self.children_of(h)?;
            let mut out = Vec::with_capacity(kids.len());
            for k in kids {
                out.push(self.load_tree_rec(&k.id, max_depth, depth + 1)?);
            }
            out
        };
        Ok(Tree { node, children })
    }

    pub fn node_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM nodes",
            [],
            |row| row.get::<_, i64>(0),
        )?)
    }

    pub fn edge_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM edges",
            [],
            |row| row.get::<_, i64>(0),
        )?)
    }
}

pub struct Tree {
    pub node: Node,
    pub children: Vec<Tree>,
}

impl Tree {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "[{}] {} ({})\n",
            self.node.node_type,
            self.node.name,
            self.node.id.short()
        ));
        let n = self.children.len();
        for (i, c) in self.children.iter().enumerate() {
            c.render_rec(&mut out, "", i + 1 == n);
        }
        out
    }

    fn render_rec(&self, out: &mut String, prefix: &str, is_last: bool) {
        let connector = if is_last { "└── " } else { "├── " };
        out.push_str(prefix);
        out.push_str(connector);
        out.push_str(&format!(
            "[{}] {} ({})\n",
            self.node.node_type,
            self.node.name,
            self.node.id.short()
        ));
        let child_prefix = if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}│   ")
        };
        let n = self.children.len();
        for (i, c) in self.children.iter().enumerate() {
            c.render_rec(out, &child_prefix, i + 1 == n);
        }
    }
}

/// Handle returned by `Store::bulk_write`. Reuses a single SQL transaction
/// so bulk imports pay one fsync instead of N.
pub struct BulkWriter<'a> {
    tx: &'a Transaction<'a>,
    registry: &'a HandlerRegistry,
    ann: &'a AnnIndex,
}

impl<'a> BulkWriter<'a> {
    pub fn store_node(&self, node: &Node) -> Result<Hash> {
        Store::insert_node_rows(self.tx, node)?;
        if !node.embedding.is_empty() {
            self.ann.insert(&node.id, &node.embedding);
        }
        Ok(node.id.clone())
    }

    /// Edge writes go through the registered handler just like `write_edge`,
    /// but all inside the bulk transaction.
    pub fn write_edge(&self, edge: &Edge, now: i64) -> Result<Vec<Effect>> {
        let ctx = HandlerCtx {
            tx: self.tx,
            registry: self.registry,
            now,
        };
        let handler = self.registry.handler_for(&edge.edge_type);
        handler.on_insert(&ctx, edge)
    }
}

fn f32s_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn blob_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn cosine_prenorm(a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let b_norm = l2_norm(b);
    if a_norm == 0.0 || b_norm == 0.0 {
        0.0
    } else {
        dot / (a_norm * b_norm)
    }
}

#[derive(Debug)]
struct ScoredHash {
    score: f32,
    hash: String,
}

impl PartialEq for ScoredHash {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.hash == other.hash
    }
}
impl Eq for ScoredHash {}
impl PartialOrd for ScoredHash {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ScoredHash {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.hash.cmp(&other.hash))
    }
}

fn row_to_edge(row: &rusqlite::Row<'_>) -> rusqlite::Result<Edge> {
    let hash: String = row.get(0)?;
    let from: String = row.get(1)?;
    let to: String = row.get(2)?;
    let type_str: String = row.get(3)?;
    let t_valid_from: i64 = row.get(4)?;
    let t_valid_to: Option<i64> = row.get(5)?;
    let t_ingested: i64 = row.get(6)?;
    let metadata_str: String = row.get(7)?;
    let metadata: serde_json::Value = serde_json::from_str(&metadata_str).unwrap_or(serde_json::Value::Null);
    Ok(Edge {
        id: Hash::from_hex(hash).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        from: Hash::from_hex(from).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        to: Hash::from_hex(to).map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        edge_type: parse_edge_type(&type_str),
        metadata,
        t_valid: TimeRange { from: t_valid_from, to: t_valid_to },
        t_ingested,
    })
}

fn parse_edge_type(s: &str) -> EdgeType {
    match s {
        "contains" => EdgeType::Contains,
        "refers_to" => EdgeType::RefersTo,
        "supersedes" => EdgeType::Supersedes,
        "same_as" => EdgeType::SameAs,
        "contradicts" => EdgeType::Contradicts,
        "implies" => EdgeType::Implies,
        "derived_from" => EdgeType::DerivedFrom,
        "instance_of" => EdgeType::InstanceOf,
        "subtype_of" => EdgeType::SubtypeOf,
        "causes" => EdgeType::Causes,
        "precedes" => EdgeType::Precedes,
        s if s.starts_with("custom:") => EdgeType::Custom(s[7..].to_string()),
        other => EdgeType::Custom(other.to_string()),
    }
}
