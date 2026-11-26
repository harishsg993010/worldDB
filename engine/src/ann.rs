//! ANN (HNSW) index wrapping `hnsw_rs`.
//!
//! Sits alongside the SQL store: SQL is the source of truth for embeddings;
//! this index is a mutable, in-memory shortcut. Built lazily on open from
//! the `node_embeddings` table; incrementally updated on writes.
//!
//! The engine falls back to brute-force cosine (§3.3 use #2 "entry-point
//! lookup") when:
//!   - the index is empty or the dim doesn't match, or
//!   - the caller disabled the ANN via `Store::disable_ann()` (benchmarks,
//!     tests comparing against brute force).
//!
//! Per §3.3, vectors "never final rank" — the ontology does. The ANN only
//! picks entry candidates for the query pipeline.

use hnsw_rs::prelude::{DistCosine, Hnsw};
use parking_lot::RwLock;

use crate::hash::Hash;

/// Configuration mirrors `hnsw_rs` with sane defaults. `max_elements` is an
/// expected-size hint, not a hard cap — `hnsw_rs` grows past it.
#[derive(Clone, Copy, Debug)]
pub struct AnnConfig {
    pub max_nb_connection: usize,
    pub max_elements: usize,
    pub max_layer: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
}

impl Default for AnnConfig {
    fn default() -> Self {
        Self {
            max_nb_connection: 16,
            max_elements: 100_000,
            max_layer: 16,
            ef_construction: 200,
            ef_search: 64,
        }
    }
}

struct State {
    hnsw: Hnsw<'static, f32, DistCosine>,
    dim: usize,
    /// external-id → hash. `hnsw_rs` wants usize ids; we hand out sequential
    /// ones and map back through this vector.
    id_to_hash: Vec<Hash>,
    cfg: AnnConfig,
}

pub struct AnnIndex {
    state: RwLock<Option<State>>,
    enabled: std::sync::atomic::AtomicBool,
    cfg: AnnConfig,
}

impl Default for AnnIndex {
    fn default() -> Self {
        Self::with_config(AnnConfig::default())
    }
}

impl AnnIndex {
    pub fn with_config(cfg: AnnConfig) -> Self {
        Self {
            state: RwLock::new(None),
            enabled: std::sync::atomic::AtomicBool::new(true),
            cfg,
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_enabled(&self, v: bool) {
        self.enabled.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn clear(&self) {
        *self.state.write() = None;
    }

    pub fn len(&self) -> usize {
        self.state
            .read()
            .as_ref()
            .map(|s| s.id_to_hash.len())
            .unwrap_or(0)
    }

    pub fn dim(&self) -> Option<usize> {
        self.state.read().as_ref().map(|s| s.dim)
    }

    /// Insert a single vector. Silently skips dimension mismatches after the
    /// first insert — the caller is responsible for ensuring one-dim-per-DB
    /// (enforced at set_embedding time too).
    pub fn insert(&self, h: &Hash, vec: &[f32]) {
        if !self.enabled() || vec.is_empty() {
            return;
        }
        let mut guard = self.state.write();
        if guard.is_none() {
            *guard = Some(State::new(self.cfg, vec.len()));
        }
        let s = guard.as_mut().unwrap();
        if s.dim != vec.len() {
            return; // dim mismatch — skip silently
        }
        let id = s.id_to_hash.len();
        s.hnsw.insert((vec, id));
        s.id_to_hash.push(h.clone());
    }

    /// Bulk parallel insert. Much faster than calling `insert` in a loop for
    /// large hydrations — `hnsw_rs` parallelizes via rayon internally. All
    /// vectors must share `dim` with the index (or, if the index is empty,
    /// with each other). Skips any row whose dim differs.
    pub fn insert_many(&self, items: &[(Hash, Vec<f32>)]) {
        if !self.enabled() || items.is_empty() {
            return;
        }
        let first_dim = items[0].1.len();
        if first_dim == 0 {
            return;
        }
        let mut guard = self.state.write();
        if guard.is_none() {
            *guard = Some(State::new(self.cfg, first_dim));
        }
        let s = guard.as_mut().unwrap();
        if s.dim != first_dim {
            // Mixed-dim: fall back to per-row insert, filtering.
            for (h, v) in items {
                if v.len() == s.dim {
                    let id = s.id_to_hash.len();
                    s.hnsw.insert((v.as_slice(), id));
                    s.id_to_hash.push(h.clone());
                }
            }
            return;
        }
        let start_id = s.id_to_hash.len();
        let mut payload: Vec<(&[f32], usize)> = Vec::with_capacity(items.len());
        for (i, (h, v)) in items.iter().enumerate() {
            if v.len() != s.dim {
                continue;
            }
            payload.push((v.as_slice(), start_id + i));
            s.id_to_hash.push(h.clone());
        }
        s.hnsw.parallel_insert_slice(&payload);
    }

    /// Top-k cosine neighbors. Returns (hash, cosine_similarity) with higher
    /// = more similar, matching the brute-force path on `Store`. Returns
    /// None if the index is disabled, empty, or dim-mismatched — the caller
    /// falls back to brute force.
    pub fn search(&self, vec: &[f32], k: usize) -> Option<Vec<(Hash, f32)>> {
        if !self.enabled() {
            return None;
        }
        let guard = self.state.read();
        let s = guard.as_ref()?;
        if s.dim != vec.len() || s.id_to_hash.is_empty() {
            return None;
        }
        let ef = self.cfg.ef_search.max(k);
        let neighbours = s.hnsw.search(vec, k, ef);
        let out = neighbours
            .into_iter()
            .filter_map(|n| {
                // DistCosine returns distance = 1 - cos_sim ∈ [0, 2]
                // (possibly [0, 1] for non-negative vectors). Convert.
                let sim = 1.0_f32 - n.distance;
                s.id_to_hash.get(n.d_id).map(|h| (h.clone(), sim))
            })
            .collect();
        Some(out)
    }
}

impl State {
    fn new(cfg: AnnConfig, dim: usize) -> Self {
        let hnsw = Hnsw::<f32, DistCosine>::new(
            cfg.max_nb_connection,
            cfg.max_elements,
            cfg.max_layer,
            cfg.ef_construction,
            DistCosine,
        );
        Self {
            hnsw,
            dim,
            id_to_hash: Vec::new(),
            cfg,
        }
    }
}

// Keep cfg field referenced to suppress unused warning (future: expose mutability)
#[allow(dead_code)]
fn _touch(s: &State) -> usize {
    s.cfg.max_elements
}
