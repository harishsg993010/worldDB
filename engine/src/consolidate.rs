//! Phase 6 background consolidator per CODING_AGENT_PROMPT §6:
//!
//!   "Consolidator walks subgraphs older than threshold T […] Generates
//!    summary nodes […] Computes inferred edges […] Contradiction sweep"
//!
//! The engine never runs an LLM internally (§4.2), so summarization goes
//! through a pluggable `Summarizer`. The default impl deterministically
//! concatenates child names/content and truncates — fine for tests and
//! offline use. Production users plug in their own (Anthropic, OpenAI,
//! local via Ollama, etc.) via the trait.

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::hash::Hash;
use crate::types::Node;

/// What the summarizer returns. The consolidator writes a `Summary` node
/// built from these fields and embeds it if `embedding` is `Some`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SummaryDraft {
    pub name: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

pub trait Summarizer: Send + Sync {
    fn summarize(&self, world: &Node, children: &[Node]) -> Result<SummaryDraft>;
}

/// Deterministic, LLM-free default. Useful for tests and as the behaviour
/// users get without extra configuration — avoids surprising them by
/// reaching out to an LLM they didn't set up.
pub struct ConcatSummarizer {
    pub max_chars: usize,
}

impl Default for ConcatSummarizer {
    fn default() -> Self {
        Self { max_chars: 512 }
    }
}

impl Summarizer for ConcatSummarizer {
    fn summarize(&self, world: &Node, children: &[Node]) -> Result<SummaryDraft> {
        let mut content = String::new();
        content.push_str(&format!(
            "Summary of {} ({} children):",
            world.name,
            children.len()
        ));
        for c in children {
            content.push_str(" • ");
            content.push_str(&c.name);
            if !c.content.is_empty() {
                content.push_str(": ");
                let snippet: String = c.content.chars().take(80).collect();
                content.push_str(&snippet);
            }
        }
        content.truncate(self.max_chars);
        Ok(SummaryDraft {
            name: format!("{}-summary", world.name),
            content,
            embedding: None,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidateOpts {
    /// Only summarize subgraphs whose most recent child was ingested at
    /// least this many seconds before `now`. 0 = consolidate unconditionally.
    pub min_age_secs: i64,
    /// Hard cap on how many summaries one call may create. Keeps a long-
    /// running consolidation responsive and bounds SQL churn.
    pub max_summaries: usize,
    /// Only consolidate worlds of these types. Defaults cover the spec's
    /// containment archetypes.
    pub summarizable_types: Vec<String>,
    /// Skip worlds whose children are below this count (not worth
    /// summarizing). 2 is a reasonable floor.
    pub min_children: usize,
    /// Compute transitive closures on `causes` and `subtype_of`.
    pub infer_edges: bool,
}

impl Default for ConsolidateOpts {
    fn default() -> Self {
        Self {
            min_age_secs: 0,
            max_summaries: 1000,
            summarizable_types: vec!["Topic".into(), "World".into(), "Corpus".into()],
            min_children: 2,
            infer_edges: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ConsolidateReport {
    pub summaries_created: Vec<Hash>,
    pub inferred_edges: Vec<Hash>,
    /// Pairs of nodes flagged as contradictory by the structural sweep.
    /// (Placeholder in Phase 6 — full implementation lands with Phase 7
    /// fuzzing.)
    pub flagged_contradictions: Vec<(Hash, Hash)>,
    pub candidates_scanned: usize,
}
