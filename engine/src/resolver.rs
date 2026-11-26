//! Phase 4 tiered entity resolver per CODING_AGENT_PROMPT §3.4 step 2.
//!
//! For each incoming candidate we try tiers in order and stop as soon as one
//! produces a confident match:
//!
//!   1. **Exact** — case-insensitive name or alias equality.
//!   2. **Fuzzy** — Jaro-Winkler over name + aliases (cheap, good for typos
//!      and minor renames).
//!   3. **Phonetic** — consonant-class keying (Soundex-style) so "Filip" and
//!      "Philip" collide.
//!   4. **Embedding** — cosine similarity entry lookup (§3.3 use #2).
//!   5. **Tiebreaker** — caller-supplied adjudicator (LLM, user prompt,
//!      auto-accept). Runs when multiple tiers disagree.
//!
//! Vectors only *propose*; the ontology (here, the tiebreaker + merge
//! pipeline) decides — §3.3 rule.

use std::collections::HashSet;

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::hash::Hash;
use crate::store::Store;

#[derive(Clone, Debug)]
pub struct ResolverConfig {
    /// Jaro-Winkler ≥ this → fuzzy match. 0.92 is tight enough to avoid
    /// "Sarah" ↔ "Sara Lee" while still catching "Sarahh" / "Sara".
    pub fuzzy_threshold: f64,
    /// Cosine similarity ≥ this → embedding match.
    pub embedding_threshold: f32,
    /// Candidate pool sizes per tier.
    pub fuzzy_top_k: usize,
    pub embedding_top_k: usize,
    /// Type must match between candidate and stored node. Set false to
    /// allow cross-type merges (rare; usually indicates a modeling issue).
    pub require_type_match: bool,
}

impl Default for ResolverConfig {
    fn default() -> Self {
        Self {
            fuzzy_threshold: 0.92,
            embedding_threshold: 0.88,
            fuzzy_top_k: 8,
            embedding_top_k: 8,
            require_type_match: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityCandidate {
    pub name: String,
    #[serde(rename = "type", alias = "node_type")]
    pub node_type: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub enum Tier {
    Exact,
    Fuzzy,
    Phonetic,
    Embedding,
}

#[derive(Clone, Debug)]
pub struct ResolveMatch {
    pub hash: Hash,
    pub tier: Tier,
    /// Tier-specific similarity (1.0 for exact; Jaro-Winkler for fuzzy;
    /// cosine for embedding; 1.0 for phonetic).
    pub score: f64,
}

pub enum ResolveOutcome {
    /// Confident match — the caller should treat this as the same entity.
    Resolved(ResolveMatch),
    /// Multiple tiers disagree; let the tiebreaker pick.
    Ambiguous(Vec<ResolveMatch>),
    /// No match above threshold. The caller should write a new node.
    New,
}

pub trait Tiebreaker: Send + Sync {
    fn pick(&self, cand: &EntityCandidate, options: &[ResolveMatch]) -> Option<ResolveMatch>;
}

/// Default tiebreaker: trust the highest-confidence tier in this order —
/// exact > fuzzy > embedding > phonetic. The LLM-backed tiebreaker lives in
/// user code (this crate never runs an LLM at write time either; §3.4 step 2
/// says "LLM tiebreaker" and we keep the call site out of the engine).
pub struct DefaultTiebreaker;

pub(crate) fn tier_rank(t: &Tier) -> u8 {
    match t {
        Tier::Exact => 0,
        Tier::Fuzzy => 1,
        Tier::Embedding => 2,
        Tier::Phonetic => 3,
    }
}

impl Tiebreaker for DefaultTiebreaker {
    fn pick(&self, _cand: &EntityCandidate, options: &[ResolveMatch]) -> Option<ResolveMatch> {
        options
            .iter()
            .min_by(|a, b| {
                tier_rank(&a.tier).cmp(&tier_rank(&b.tier)).then_with(|| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            })
            .cloned()
    }
}

pub struct Resolver {
    pub cfg: ResolverConfig,
    pub tiebreaker: Box<dyn Tiebreaker>,
}

impl Default for Resolver {
    fn default() -> Self {
        Self {
            cfg: ResolverConfig::default(),
            tiebreaker: Box::new(DefaultTiebreaker),
        }
    }
}

impl Resolver {
    pub fn with_tiebreaker(mut self, tb: Box<dyn Tiebreaker>) -> Self {
        self.tiebreaker = tb;
        self
    }

    pub fn resolve(&self, store: &Store, cand: &EntityCandidate) -> Result<ResolveOutcome> {
        let mut matches: Vec<ResolveMatch> = Vec::new();

        if let Some(h) = self.try_exact(store, cand)? {
            matches.push(ResolveMatch {
                hash: h,
                tier: Tier::Exact,
                score: 1.0,
            });
            // Exact dominates — no need to check other tiers.
            return Ok(ResolveOutcome::Resolved(matches.remove(0)));
        }

        if let Some(m) = self.try_fuzzy(store, cand)? {
            matches.push(m);
        }

        if let Some(m) = self.try_phonetic(store, cand)? {
            matches.push(m);
        }

        if let Some(m) = self.try_embedding(store, cand)? {
            matches.push(m);
        }

        match matches.len() {
            0 => Ok(ResolveOutcome::New),
            1 => Ok(ResolveOutcome::Resolved(matches.pop().unwrap())),
            _ => {
                // Agreement on the same hash is not ambiguous — pick the
                // most-trusted tier (exact > fuzzy > embedding > phonetic).
                // Score is only a tiebreaker within the same tier.
                let first_hash = &matches[0].hash;
                if matches.iter().all(|m| m.hash == *first_hash) {
                    let mut picks = matches;
                    picks.sort_by(|a, b| {
                        tier_rank(&a.tier)
                            .cmp(&tier_rank(&b.tier))
                            .then_with(|| {
                                b.score
                                    .partial_cmp(&a.score)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                    });
                    return Ok(ResolveOutcome::Resolved(picks.remove(0)));
                }
                match self.tiebreaker.pick(cand, &matches) {
                    Some(m) => Ok(ResolveOutcome::Resolved(m)),
                    None => Ok(ResolveOutcome::Ambiguous(matches)),
                }
            }
        }
    }

    fn try_exact(&self, store: &Store, cand: &EntityCandidate) -> Result<Option<Hash>> {
        let lower = cand.name.to_lowercase();
        let names: Vec<String> = std::iter::once(lower)
            .chain(cand.aliases.iter().map(|s| s.to_lowercase()))
            .collect();
        for name in names {
            let sql = if self.cfg.require_type_match {
                "SELECT hash FROM nodes WHERE LOWER(name) = ?1 AND type = ?2 LIMIT 1"
            } else {
                "SELECT hash FROM nodes WHERE LOWER(name) = ?1 LIMIT 1"
            };
            let row: Option<String> = store
                .raw()
                .query_row(
                    sql,
                    params![name, &cand.node_type],
                    |r| r.get(0),
                )
                .or_else(|e| match e {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    other => Err(other),
                })
                .map(Some)
                .unwrap_or(None)
                .flatten();
            if let Some(h) = row {
                return Ok(Some(Hash::from_hex(h)?));
            }
        }
        Ok(None)
    }

    fn try_fuzzy(&self, store: &Store, cand: &EntityCandidate) -> Result<Option<ResolveMatch>> {
        // Candidate pool: same-type (or all) nodes. At large scale this
        // wants an n-gram block; Phase 4 ships the simple full-scan.
        let rows = self.candidate_pool(store, cand)?;
        let mut best: Option<(f64, Hash)> = None;
        let cand_name = cand.name.to_lowercase();
        for (hash, name) in rows {
            let score = strsim::jaro_winkler(&cand_name, &name.to_lowercase());
            for alias in &cand.aliases {
                let s = strsim::jaro_winkler(&alias.to_lowercase(), &name.to_lowercase());
                if s > score {
                    // Keep the higher of candidate-name vs candidate-alias.
                    if best.as_ref().map_or(true, |(bs, _)| s > *bs) {
                        best = Some((s, hash.clone()));
                    }
                }
            }
            if score >= self.cfg.fuzzy_threshold
                && best.as_ref().map_or(true, |(bs, _)| score > *bs)
            {
                best = Some((score, hash));
            }
        }
        Ok(best.and_then(|(s, h)| {
            if s >= self.cfg.fuzzy_threshold {
                Some(ResolveMatch {
                    hash: h,
                    tier: Tier::Fuzzy,
                    score: s,
                })
            } else {
                None
            }
        }))
    }

    fn try_phonetic(&self, store: &Store, cand: &EntityCandidate) -> Result<Option<ResolveMatch>> {
        let cand_key = phonetic_key(&cand.name);
        if cand_key.is_empty() {
            return Ok(None);
        }
        let rows = self.candidate_pool(store, cand)?;
        for (hash, name) in rows {
            if phonetic_key(&name) == cand_key {
                return Ok(Some(ResolveMatch {
                    hash,
                    tier: Tier::Phonetic,
                    score: 1.0,
                }));
            }
        }
        Ok(None)
    }

    fn try_embedding(
        &self,
        store: &Store,
        cand: &EntityCandidate,
    ) -> Result<Option<ResolveMatch>> {
        let Some(vec) = &cand.embedding else {
            return Ok(None);
        };
        let hits = store.similar_to(vec, self.cfg.embedding_top_k)?;
        for (hash, score) in hits {
            if score < self.cfg.embedding_threshold {
                break;
            }
            if self.cfg.require_type_match {
                let node = store.get_node(&hash)?;
                if node.node_type != cand.node_type {
                    continue;
                }
            }
            return Ok(Some(ResolveMatch {
                hash,
                tier: Tier::Embedding,
                score: score as f64,
            }));
        }
        Ok(None)
    }

    /// Narrow the fuzzy/phonetic candidate pool with FTS5 first (name+alias
    /// keywords). If FTS returns nothing — e.g. the candidate has no
    /// alphabetic tokens — fall back to a full scan, which preserves
    /// correctness on tiny corpora and tokenizer quirks.
    fn candidate_pool(&self, store: &Store, cand: &EntityCandidate) -> Result<Vec<(Hash, String)>> {
        if let Some(pool) = self.block_via_fts(store, cand)? {
            if !pool.is_empty() {
                return Ok(pool);
            }
        }
        self.candidate_pool_full_scan(store, cand)
    }

    fn block_via_fts(
        &self,
        store: &Store,
        cand: &EntityCandidate,
    ) -> Result<Option<Vec<(Hash, String)>>> {
        // Tokenize the candidate name + aliases into keywords. FTS5 MATCH with
        // OR keeps recall high enough that fuzzy can still find near matches;
        // the fuzzy threshold then cuts false positives.
        let mut tokens: Vec<String> = Vec::new();
        for src in std::iter::once(&cand.name).chain(cand.aliases.iter()) {
            for tok in src.split(|c: char| !c.is_alphanumeric()) {
                if tok.len() >= 3 {
                    tokens.push(tok.to_ascii_lowercase());
                }
            }
        }
        tokens.sort();
        tokens.dedup();
        if tokens.is_empty() {
            return Ok(None);
        }
        let query = tokens.join(" OR ");
        let sql = if self.cfg.require_type_match {
            "SELECT nodes.hash, nodes.name FROM nodes \
             JOIN nodes_fts ON nodes.hash = nodes_fts.hash \
             WHERE nodes_fts MATCH ?1 AND nodes.type = ?2 \
             LIMIT 256"
        } else {
            "SELECT nodes.hash, nodes.name FROM nodes \
             JOIN nodes_fts ON nodes.hash = nodes_fts.hash \
             WHERE nodes_fts MATCH ?1 \
             LIMIT 256"
        };
        let mut stmt = store.raw().prepare(sql)?;
        let rows: Vec<(String, String)> = if self.cfg.require_type_match {
            stmt.query_map(params![&query, &cand.node_type], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![&query], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let out = rows
            .into_iter()
            .map(|(h, n)| Ok::<_, crate::error::Error>((Hash::from_hex(h)?, n)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(out))
    }

    fn candidate_pool_full_scan(
        &self,
        store: &Store,
        cand: &EntityCandidate,
    ) -> Result<Vec<(Hash, String)>> {
        let sql = if self.cfg.require_type_match {
            "SELECT hash, name FROM nodes WHERE type = ?1"
        } else {
            "SELECT hash, name FROM nodes"
        };
        let mut stmt = store.raw().prepare(sql)?;
        let rows: Vec<(String, String)> = if self.cfg.require_type_match {
            stmt.query_map(params![&cand.node_type], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };
        rows.into_iter()
            .map(|(h, n)| Ok((Hash::from_hex(h)?, n)))
            .collect()
    }
}

/// Very simple phonetic key: uppercase, drop non-alphabetic, drop vowels
/// after the first letter, collapse duplicated consonant classes. Closer to
/// Soundex than Metaphone, but good enough to collide "Sarah" ↔ "Sara" and
/// "Filip" ↔ "Philip" without pulling in a full phonetic crate.
pub fn phonetic_key(s: &str) -> String {
    let upper: String = s
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(|c| c.to_uppercase())
        .collect();
    if upper.is_empty() {
        return String::new();
    }
    // Normalize common digraphs so spelling variants collide:
    //   PH → F   (Phillip ↔ Filip)
    //   CK → K
    //   KN → N   (silent K, e.g. Knight)
    //   WR → R   (silent W, e.g. Wright)
    let upper = upper
        .replace("PH", "F")
        .replace("CK", "K")
        .replacen("KN", "N", 1)
        .replacen("WR", "R", 1);
    let first = upper.chars().next().unwrap();
    let mut out = String::new();
    out.push(first);
    let mut last_class = soundex_class(first);
    for c in upper.chars().skip(1) {
        let cls = soundex_class(c);
        if cls == '0' {
            continue; // vowel/H/W/Y — ignore
        }
        if cls == last_class {
            continue; // collapse runs
        }
        out.push(cls);
        last_class = cls;
    }
    out
}

fn soundex_class(c: char) -> char {
    match c {
        'B' | 'F' | 'P' | 'V' => '1',
        'C' | 'G' | 'J' | 'K' | 'Q' | 'S' | 'X' | 'Z' => '2',
        'D' | 'T' => '3',
        'L' => '4',
        'M' | 'N' => '5',
        'R' => '6',
        _ => '0',
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonetic_collides_sarah_variants() {
        assert_eq!(phonetic_key("Sarah"), phonetic_key("Sara"));
        assert_eq!(phonetic_key("Filip"), phonetic_key("Phillip"));
        assert_ne!(phonetic_key("Sarah"), phonetic_key("Tesla"));
    }

    #[test]
    fn phonetic_key_well_formed() {
        let k = phonetic_key("Robert");
        assert!(k.starts_with('R'));
        assert!(!k.is_empty());
    }

    #[test]
    fn _tiebreaker_prefers_exact_over_fuzzy() {
        let tb = DefaultTiebreaker;
        let cand = EntityCandidate {
            name: "x".into(),
            node_type: "Entity".into(),
            content: "".into(),
            aliases: vec![],
            embedding: None,
        };
        use crate::hash::Hash;
        let h1 = Hash::from_hex("0".repeat(64)).unwrap();
        let h2 = Hash::from_hex("1".repeat(64)).unwrap();
        let picked = tb
            .pick(
                &cand,
                &[
                    ResolveMatch {
                        hash: h2.clone(),
                        tier: Tier::Fuzzy,
                        score: 0.95,
                    },
                    ResolveMatch {
                        hash: h1.clone(),
                        tier: Tier::Exact,
                        score: 1.0,
                    },
                ],
            )
            .unwrap();
        assert_eq!(picked.hash, h1);
    }
}

#[allow(dead_code)]
fn _unused_hashset(_: HashSet<String>) {}
