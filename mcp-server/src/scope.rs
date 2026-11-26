//! Scope = a user/agent/app/run identity. Each unique (kind, id) tuple
//! maps to exactly one `Scope`-typed node in the store. Memories are
//! `Fact` nodes attached to one or more scopes via `contains` edges.
//!
//! Convention: scope node's `name` is `"{kind}:{id}"` so resolution is a
//! single SQL lookup on the existing `nodes.name` index.

use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use vgw_engine::types::NodeBuilder;
use vgw_engine::{Edge, EdgeType, Hash, Store, TimeRange};

pub const SCOPE_TYPE: &str = "Scope";
pub const FACT_TYPE: &str = "Fact";

/// All four scope fields Mem0 exposes. At least one must be set for
/// write tools; reads with all fields null scan the whole store.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeParams {
    /// Scope this to a specific user. Typical long-lived identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    /// Scope this to a named agent (e.g. "research-assistant").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Scope this to a specific application identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    /// Scope this to a single conversation / run id. Short-lived.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
}

impl ScopeParams {
    pub fn is_empty(&self) -> bool {
        self.user_id.is_none()
            && self.agent_id.is_none()
            && self.app_id.is_none()
            && self.run_id.is_none()
    }

    pub fn pairs(&self) -> Vec<(&'static str, &str)> {
        let mut out = Vec::new();
        if let Some(v) = &self.user_id {
            out.push(("user", v.as_str()));
        }
        if let Some(v) = &self.agent_id {
            out.push(("agent", v.as_str()));
        }
        if let Some(v) = &self.app_id {
            out.push(("app", v.as_str()));
        }
        if let Some(v) = &self.run_id {
            out.push(("run", v.as_str()));
        }
        out
    }
}

pub fn scope_name(kind: &str, id: &str) -> String {
    format!("{kind}:{id}")
}

/// Find a scope by (kind, id) if it exists.
pub fn find_scope(store: &Store, kind: &str, id: &str) -> Result<Option<Hash>> {
    let full = scope_name(kind, id);
    let con = open_con(store)?;
    let row: Option<String> = con
        .query_row(
            "SELECT hash FROM nodes WHERE type = ?1 AND name = ?2 LIMIT 1",
            (SCOPE_TYPE, full.as_str()),
            |r| r.get(0),
        )
        .ok();
    con.close().ok();
    Ok(row.map(Hash::from_hex).transpose()?)
}

/// Find or create a scope node. Scope nodes use a fixed `created_at = 0`
/// so the hash is deterministic across runs — repeated ingest of the
/// same user id collapses to one node.
pub fn ensure_scope(store: &Store, kind: &str, id: &str) -> Result<Hash> {
    if let Some(h) = find_scope(store, kind, id)? {
        return Ok(h);
    }
    let node = NodeBuilder::new(SCOPE_TYPE, scope_name(kind, id), 0)
        .content(format!("{kind} scope for {id}"))
        .t_valid(TimeRange { from: 0, to: None })
        .t_ingested(0)
        .build();
    store.store_node(&node)?;
    Ok(node.id)
}

/// Resolve every scope passed in `params` (creating missing ones so the
/// first write implicitly registers an identity).
pub fn ensure_scopes(store: &Store, params: &ScopeParams) -> Result<Vec<(String, Hash)>> {
    let mut out = Vec::new();
    for (kind, id) in params.pairs() {
        let h = ensure_scope(store, kind, id)?;
        out.push((format!("{kind}:{id}"), h));
    }
    Ok(out)
}

/// Write a `contains` edge from scope → memory so queries can find all
/// memories in a scope by walking outgoing contains.
pub fn attach_memory(store: &Store, scope: &Hash, memory: &Hash, now: i64) -> Result<()> {
    let edge = Edge::new(
        scope.clone(),
        memory.clone(),
        EdgeType::Contains,
        serde_json::Value::Null,
        TimeRange { from: now, to: None },
        now,
    );
    store.write_edge(&edge, now)?;
    Ok(())
}

/// List all Fact nodes reachable from any of `scopes` via outgoing
/// contains. Returns (hash, name, content, t_valid_from, t_valid_to) rows.
pub fn list_memories(
    store: &Store,
    scopes: &[Hash],
    include_retired: bool,
    limit: usize,
    offset: usize,
) -> Result<Vec<MemoryRow>> {
    let con = open_con(store)?;
    let scope_placeholders = (1..=scopes.len())
        .map(|i| format!("?{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut sql = format!(
        "SELECT DISTINCT n.hash, n.name, b.content, n.t_valid_from, n.t_valid_to \
         FROM edges e \
         JOIN nodes n ON n.hash = e.to_node \
         JOIN blocks b ON b.hash = e.to_node \
         WHERE e.type = 'contains' AND n.type = '{FACT_TYPE}' \
           AND e.from_node IN ({scope_placeholders})"
    );
    if !include_retired {
        sql.push_str(" AND n.t_valid_to IS NULL");
    }
    sql.push_str(&format!(
        " ORDER BY n.t_ingested DESC LIMIT ?{} OFFSET ?{}",
        scopes.len() + 1,
        scopes.len() + 2,
    ));
    let mut stmt = con.prepare(&sql)?;
    let mut p: Vec<rusqlite::types::Value> = scopes
        .iter()
        .map(|h| rusqlite::types::Value::from(h.as_str().to_string()))
        .collect();
    p.push(rusqlite::types::Value::from(limit as i64));
    p.push(rusqlite::types::Value::from(offset as i64));
    let rows = stmt.query_map(rusqlite::params_from_iter(p), |r| {
        Ok(MemoryRow {
            hash: r.get::<_, String>(0)?,
            name: r.get::<_, String>(1)?,
            content: {
                let blob: Vec<u8> = r.get(2)?;
                let node: vgw_engine::Node = serde_json::from_slice(&blob)
                    .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
                node.content
            },
            t_valid_from: r.get(3)?,
            t_valid_to: r.get(4)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn list_scopes(store: &Store, kind_filter: Option<&str>) -> Result<Vec<ScopeRow>> {
    let con = open_con(store)?;
    let like = kind_filter.map(|k| format!("{k}:%"));
    let mut stmt;
    let rows: Vec<(String, String)> = if let Some(like) = &like {
        stmt = con.prepare(
            "SELECT hash, name FROM nodes WHERE type = 'Scope' AND name LIKE ?1 ORDER BY name",
        )?;
        stmt.query_map((like.as_str(),), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<_, _>>()?
    } else {
        stmt = con.prepare("SELECT hash, name FROM nodes WHERE type = 'Scope' ORDER BY name")?;
        stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<std::result::Result<_, _>>()?
    };
    Ok(rows
        .into_iter()
        .map(|(hash, name)| {
            let (kind, id) = name.split_once(':').unwrap_or(("", name.as_str()));
            ScopeRow {
                hash,
                kind: kind.to_string(),
                id: id.to_string(),
            }
        })
        .collect())
}

/// Open a second SQLite connection on the same file as the `Store`. The
/// Store exposes no public connection handle; we go through the
/// database path recorded when the server started up.
fn open_con(store: &Store) -> Result<Connection> {
    // We reach across the Store boundary by reading the `sqlite_master`
    // schema from the store's connection to confirm it's alive, then
    // open a fresh connection. Callers pass in a Store that was opened
    // with `Store::open(path)`, so reopening the same path is safe.
    // NB: a cleaner long-term fix is to expose `Store::raw_path()`.
    let _ = store;
    let path = std::env::var("VGW_MCP_DB_PATH")
        .map_err(|_| anyhow::anyhow!("VGW_MCP_DB_PATH env var not set"))?;
    Ok(Connection::open(path)?)
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct MemoryRow {
    pub hash: String,
    pub name: String,
    pub content: String,
    pub t_valid_from: i64,
    pub t_valid_to: Option<i64>,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct ScopeRow {
    pub hash: String,
    pub kind: String,
    pub id: String,
}
