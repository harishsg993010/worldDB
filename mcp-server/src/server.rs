//! The 9 memory tools. Names intentionally distinct from Mem0's set so
//! the two servers can coexist in a Claude client without collision.

use std::sync::Arc;

use parking_lot::Mutex;
use rmcp::{
    ErrorData,
    handler::server::{
        router::tool::ToolRouter,
        wrapper::{Json, Parameters},
    },
    model::{
        Implementation, ProtocolVersion, ServerCapabilities, ServerInfo,
    },
    schemars,
    tool, tool_handler, tool_router,
    ServerHandler,
};
use serde::{Deserialize, Serialize};
use vgw_engine::ingest::{Extraction, IngestResult};
use vgw_engine::types::NodeBuilder;
use vgw_engine::{
    Direction, Edge, EdgeType, EntityCandidate, Hash, Resolver, Source, Store, TimeRange,
};

use crate::scope::{
    attach_memory, ensure_scopes, list_memories, list_scopes, MemoryRow, ScopeParams,
    ScopeRow, FACT_TYPE,
};

fn now_ts() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn err(msg: impl Into<String>) -> ErrorData {
    ErrorData::internal_error(msg.into(), None)
}

fn invalid(msg: impl Into<String>) -> ErrorData {
    ErrorData::invalid_params(msg.into(), None)
}

// ---------------------------------------------------------------------------
// Parameter + return types
// ---------------------------------------------------------------------------

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryWriteParams {
    /// Body of the memory. Plain text; can be a conversation turn, note,
    /// or any fact you want to recall later.
    pub content: String,
    #[serde(flatten)]
    pub scope: ScopeParams,
    /// Optional freeform metadata (stored as-is on the memory node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// If true, run the memory through the resolver so duplicate text
    /// merges via same_as. Default true.
    #[serde(default = "default_true")]
    pub resolve: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryWriteResult {
    pub memory_id: String,
    pub scopes: Vec<String>,
    pub resolver_outcome: String,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryListResult {
    pub memories: Vec<MemoryRow>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct ScopeListResult {
    pub scopes: Vec<ScopeRow>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryRetireResult {
    pub retired_memory_id: String,
    pub t_valid_to: i64,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryRetireAllResult {
    pub retired: usize,
    pub t_valid_to: i64,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryPurgeScopeResult {
    pub retired_scopes: usize,
    pub retired_memories: usize,
    pub t_valid_to: i64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryRecallParams {
    /// Natural language query — matched via hybrid BM25 + ANN cosine.
    pub query: String,
    #[serde(flatten)]
    pub scope: ScopeParams,
    #[serde(default = "default_k")]
    pub limit: usize,
    #[serde(default)]
    pub include_retired: bool,
}

fn default_k() -> usize {
    10
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryListParams {
    #[serde(flatten)]
    pub scope: ScopeParams,
    #[serde(default = "default_list_limit")]
    pub limit: usize,
    #[serde(default)]
    pub offset: usize,
    #[serde(default)]
    pub include_retired: bool,
}

fn default_list_limit() -> usize {
    50
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryReadParams {
    /// 64-char hex hash (or unambiguous prefix ≥ 4 chars).
    pub memory_id: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryAmendParams {
    pub memory_id: String,
    pub content: String,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct MemoryAmendResult {
    pub previous_memory_id: String,
    pub new_memory_id: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryRetireParams {
    pub memory_id: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryRetireAllParams {
    #[serde(flatten)]
    pub scope: ScopeParams,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryPurgeScopeParams {
    #[serde(flatten)]
    pub scope: ScopeParams,
    /// Optional acknowledgement string; must match `"yes"` to proceed.
    /// Belt-and-suspenders for destructive ops behind an LLM.
    #[serde(default)]
    pub confirm: Option<String>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MemoryListScopesParams {
    /// Filter to one kind: user | agent | app | run. None = all kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

// ---------------------------------------------------------------------------
// Server state
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MemoryServer {
    state: Arc<Mutex<Store>>,
    tool_router: ToolRouter<MemoryServer>,
}

impl MemoryServer {
    pub fn new(store: Store) -> Self {
        Self {
            state: Arc::new(Mutex::new(store)),
            tool_router: Self::tool_router(),
        }
    }

    fn with_store<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&Store) -> R,
    {
        let guard = self.state.lock();
        f(&guard)
    }
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

#[tool_router]
impl MemoryServer {
    #[tool(
        name = "memory_write",
        description = "Save a memory (text or conversation turn) for a user/agent/app/run. \
                       At least one scope field is required. Returns the new memory id."
    )]
    async fn memory_write(
        &self,
        Parameters(p): Parameters<MemoryWriteParams>,
    ) -> Result<Json<MemoryWriteResult>, ErrorData> {
        if p.scope.is_empty() {
            return Err(invalid(
                "at least one of user_id/agent_id/app_id/run_id is required",
            ));
        }
        if p.content.trim().is_empty() {
            return Err(invalid("content must be non-empty"));
        }
        let now = now_ts();
        self.with_store(|store| {
            let scopes = ensure_scopes(store, &p.scope).map_err(|e| err(e.to_string()))?;
            let scope_ids: Vec<String> = scopes.iter().map(|(k, _)| k.clone()).collect();

            let mut outcome = String::from("new");
            let memory_hash = if p.resolve {
                let resolver = Resolver::default();
                let cand = EntityCandidate {
                    name: format!("memory:{}", now),
                    node_type: FACT_TYPE.into(),
                    content: p.content.clone(),
                    aliases: vec![],
                    embedding: None,
                };
                let src = Source {
                    id: scope_ids.first().cloned().unwrap_or_else(|| "mcp".into()),
                    kind: "mcp.memory_write".into(),
                    detail: None,
                };
                let ext = Extraction {
                    entities: vec![cand],
                    edges: vec![],
                };
                let r: IngestResult = store
                    .ingest(&ext, &src, &resolver, now)
                    .map_err(|e| err(e.to_string()))?;
                if let Some(decision) = r.decisions.first() {
                    outcome = decision.outcome.clone();
                }
                r.resolved
                    .first()
                    .cloned()
                    .ok_or_else(|| err("ingest returned no resolved hash"))?
            } else {
                let node = NodeBuilder::new(FACT_TYPE, format!("memory:{}", now), now)
                    .content(&p.content)
                    .t_valid(TimeRange { from: now, to: None })
                    .t_ingested(now)
                    .build();
                store.store_node(&node).map_err(|e| err(e.to_string()))?;
                node.id
            };

            for (_, scope_hash) in &scopes {
                attach_memory(store, scope_hash, &memory_hash, now)
                    .map_err(|e| err(e.to_string()))?;
            }

            Ok(Json(MemoryWriteResult {
                memory_id: memory_hash.to_string(),
                scopes: scope_ids,
                resolver_outcome: outcome,
            }))
        })
    }

    #[tool(
        name = "memory_recall",
        description = "Semantic search across memories within the given scope. Hybrid \
                       BM25 + cosine retrieval; returns the top-k most relevant."
    )]
    async fn memory_recall(
        &self,
        Parameters(p): Parameters<MemoryRecallParams>,
    ) -> Result<Json<MemoryListResult>, ErrorData> {
        if p.scope.is_empty() {
            return Err(invalid("at least one scope field is required for recall"));
        }
        self.with_store(|store| {
            // Find scope hashes; missing scopes → empty result.
            let mut scope_hashes: Vec<Hash> = Vec::new();
            for (kind, id) in p.scope.pairs() {
                if let Some(h) = crate::scope::find_scope(store, kind, id)
                    .map_err(|e| err(e.to_string()))?
                {
                    scope_hashes.push(h);
                }
            }
            if scope_hashes.is_empty() {
                return Ok(Json(MemoryListResult { memories: vec![] }));
            }

            let fts_hits: Vec<(Hash, f64)> = store
                .text_search(&p.query, p.limit * 4)
                .map_err(|e| err(e.to_string()))?;

            let all_rows = list_memories(
                store,
                &scope_hashes,
                p.include_retired,
                usize::MAX,
                0,
            )
            .map_err(|e| err(e.to_string()))?;
            let scope_set: std::collections::HashMap<String, MemoryRow> =
                all_rows.into_iter().map(|r| (r.hash.clone(), r)).collect();

            let mut out: Vec<MemoryRow> = Vec::new();
            for (h, _score) in fts_hits {
                if let Some(row) = scope_set.get(h.as_str()) {
                    out.push(row.clone());
                    if out.len() >= p.limit {
                        break;
                    }
                }
            }
            if out.is_empty() {
                out = list_memories(
                    store,
                    &scope_hashes,
                    p.include_retired,
                    p.limit,
                    0,
                )
                .map_err(|e| err(e.to_string()))?;
            }
            Ok(Json(MemoryListResult { memories: out }))
        })
    }

    #[tool(
        name = "memory_list",
        description = "List memories for a scope, newest first. Supports limit/offset \
                       and an include_retired flag."
    )]
    async fn memory_list(
        &self,
        Parameters(p): Parameters<MemoryListParams>,
    ) -> Result<Json<MemoryListResult>, ErrorData> {
        if p.scope.is_empty() {
            return Err(invalid("at least one scope field is required"));
        }
        self.with_store(|store| {
            let mut scope_hashes: Vec<Hash> = Vec::new();
            for (kind, id) in p.scope.pairs() {
                if let Some(h) = crate::scope::find_scope(store, kind, id)
                    .map_err(|e| err(e.to_string()))?
                {
                    scope_hashes.push(h);
                }
            }
            if scope_hashes.is_empty() {
                return Ok(Json(MemoryListResult { memories: vec![] }));
            }
            let rows = list_memories(
                store,
                &scope_hashes,
                p.include_retired,
                p.limit,
                p.offset,
            )
            .map_err(|e| err(e.to_string()))?;
            Ok(Json(MemoryListResult { memories: rows }))
        })
    }

    #[tool(
        name = "memory_read",
        description = "Retrieve a single memory by its id (full 64-char hex or 4+ char \
                       unambiguous prefix)."
    )]
    async fn memory_read(
        &self,
        Parameters(p): Parameters<MemoryReadParams>,
    ) -> Result<Json<MemoryRow>, ErrorData> {
        self.with_store(|store| {
            let h = store
                .resolve_prefix(&p.memory_id)
                .map_err(|e| err(e.to_string()))?;
            let node = store.get_node(&h).map_err(|e| err(e.to_string()))?;
            Ok(Json(MemoryRow {
                hash: node.id.to_string(),
                name: node.name,
                content: node.content,
                t_valid_from: node.t_valid.from,
                t_valid_to: node.t_valid.to,
            }))
        })
    }

    #[tool(
        name = "memory_amend",
        description = "Replace a memory's text. Nodes are immutable — a new memory is \
                       created and a `supersedes` edge closes the old one's validity."
    )]
    async fn memory_amend(
        &self,
        Parameters(p): Parameters<MemoryAmendParams>,
    ) -> Result<Json<MemoryAmendResult>, ErrorData> {
        if p.content.trim().is_empty() {
            return Err(invalid("content must be non-empty"));
        }
        let now = now_ts();
        self.with_store(|store| {
            let old = store
                .resolve_prefix(&p.memory_id)
                .map_err(|e| err(e.to_string()))?;
            // Preserve containment so the new memory stays in the same scopes.
            let scopes = store
                .edges_touching(&old, Some(&EdgeType::Contains), Direction::Incoming)
                .map_err(|e| err(e.to_string()))?;

            let new_node = NodeBuilder::new(FACT_TYPE, format!("memory:{}", now), now)
                .content(&p.content)
                .t_valid(TimeRange { from: now, to: None })
                .t_ingested(now)
                .build();
            store.store_node(&new_node).map_err(|e| err(e.to_string()))?;

            for e in scopes {
                let link = Edge::new(
                    e.from,
                    new_node.id.clone(),
                    EdgeType::Contains,
                    serde_json::Value::Null,
                    TimeRange { from: now, to: None },
                    now,
                );
                store.write_edge(&link, now).map_err(|e| err(e.to_string()))?;
            }
            // supersedes: new_node → old closes old's validity via the handler.
            let sup = Edge::new(
                new_node.id.clone(),
                old.clone(),
                EdgeType::Supersedes,
                serde_json::Value::Null,
                TimeRange { from: now, to: None },
                now,
            );
            store.write_edge(&sup, now).map_err(|e| err(e.to_string()))?;
            Ok(Json(MemoryAmendResult {
                previous_memory_id: old.to_string(),
                new_memory_id: new_node.id.to_string(),
            }))
        })
    }

    #[tool(
        name = "memory_retire",
        description = "Retire a single memory — closes its validity window. Content is \
                       preserved and recoverable via include_retired=true."
    )]
    async fn memory_retire(
        &self,
        Parameters(p): Parameters<MemoryRetireParams>,
    ) -> Result<Json<MemoryRetireResult>, ErrorData> {
        let now = now_ts();
        self.with_store(|store| {
            let h = store
                .resolve_prefix(&p.memory_id)
                .map_err(|e| err(e.to_string()))?;
            store
                .close_node_validity(&h, now)
                .map_err(|e| err(e.to_string()))?;
            Ok(Json(MemoryRetireResult {
                retired_memory_id: h.to_string(),
                t_valid_to: now,
            }))
        })
    }

    #[tool(
        name = "memory_retire_all",
        description = "Retire every memory within the given scope. Scope(s) themselves \
                       remain so new memories can still be written against them."
    )]
    async fn memory_retire_all(
        &self,
        Parameters(p): Parameters<MemoryRetireAllParams>,
    ) -> Result<Json<MemoryRetireAllResult>, ErrorData> {
        if p.scope.is_empty() {
            return Err(invalid("at least one scope field is required"));
        }
        let now = now_ts();
        self.with_store(|store| {
            let mut scope_hashes: Vec<Hash> = Vec::new();
            for (kind, id) in p.scope.pairs() {
                if let Some(h) = crate::scope::find_scope(store, kind, id)
                    .map_err(|e| err(e.to_string()))?
                {
                    scope_hashes.push(h);
                }
            }
            let rows = list_memories(store, &scope_hashes, false, usize::MAX, 0)
                .map_err(|e| err(e.to_string()))?;
            let mut n = 0;
            for r in &rows {
                let h = Hash::from_hex(r.hash.clone()).map_err(|e| err(e.to_string()))?;
                store
                    .close_node_validity(&h, now)
                    .map_err(|e| err(e.to_string()))?;
                n += 1;
            }
            Ok(Json(MemoryRetireAllResult {
                retired: n,
                t_valid_to: now,
            }))
        })
    }

    #[tool(
        name = "memory_purge_scope",
        description = "Retire a scope (user/agent/app/run) and every memory attached to it. \
                       Requires confirm=\"yes\" for safety."
    )]
    async fn memory_purge_scope(
        &self,
        Parameters(p): Parameters<MemoryPurgeScopeParams>,
    ) -> Result<Json<MemoryPurgeScopeResult>, ErrorData> {
        if p.scope.is_empty() {
            return Err(invalid("at least one scope field is required"));
        }
        if p.confirm.as_deref() != Some("yes") {
            return Err(invalid("pass confirm=\"yes\" to proceed with scope purge"));
        }
        let now = now_ts();
        self.with_store(|store| {
            let mut scope_hashes: Vec<Hash> = Vec::new();
            for (kind, id) in p.scope.pairs() {
                if let Some(h) = crate::scope::find_scope(store, kind, id)
                    .map_err(|e| err(e.to_string()))?
                {
                    scope_hashes.push(h);
                }
            }
            let rows = list_memories(store, &scope_hashes, false, usize::MAX, 0)
                .map_err(|e| err(e.to_string()))?;
            let mut retired_memories = 0;
            for r in &rows {
                let h = Hash::from_hex(r.hash.clone()).map_err(|e| err(e.to_string()))?;
                store
                    .close_node_validity(&h, now)
                    .map_err(|e| err(e.to_string()))?;
                retired_memories += 1;
            }
            let scope_count = scope_hashes.len();
            for h in &scope_hashes {
                store
                    .close_node_validity(h, now)
                    .map_err(|e| err(e.to_string()))?;
            }
            Ok(Json(MemoryPurgeScopeResult {
                retired_scopes: scope_count,
                retired_memories,
                t_valid_to: now,
            }))
        })
    }

    #[tool(
        name = "memory_list_scopes",
        description = "Enumerate all registered scopes. Filter by kind (user|agent|app|run) \
                       or omit for all."
    )]
    async fn memory_list_scopes(
        &self,
        Parameters(p): Parameters<MemoryListScopesParams>,
    ) -> Result<Json<ScopeListResult>, ErrorData> {
        self.with_store(|store| {
            let rows = list_scopes(store, p.kind.as_deref())
                .map_err(|e| err(e.to_string()))?;
            Ok(Json(ScopeListResult { scopes: rows }))
        })
    }
}

// ---------------------------------------------------------------------------
// ServerHandler glue
// ---------------------------------------------------------------------------

#[tool_handler]
impl ServerHandler for MemoryServer {
    fn get_info(&self) -> ServerInfo {
        let mut info = ServerInfo::default();
        info.protocol_version = ProtocolVersion::V_2025_06_18;
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info.server_info = Implementation::new("vgw-memory", env!("CARGO_PKG_VERSION"));
        info.instructions = Some(
            "Long-term memory backed by the vector-graph-of-worlds engine. \
             Use `memory_write` to save, `memory_recall` to search, `memory_list` \
             to enumerate, `memory_amend`/`memory_retire` to modify. Scopes \
             (user_id/agent_id/app_id/run_id) partition the store."
                .into(),
        );
        info
    }
}

