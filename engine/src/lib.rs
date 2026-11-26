//! Vector Graph-of-Worlds memory engine.
//!
//! Phase 1: content-addressed storage of immutable worlds. No appends — every
//! write is addressed by the hash of its content, and identical content
//! produces identical hashes. See CODING_AGENT_PROMPT.md §3, §4, §6.

pub mod ann;
pub mod compose;
pub mod consolidate;
pub mod error;
pub mod handlers;
pub mod hash;
pub mod ingest;
pub mod query;
pub mod resolver;
pub mod store;
pub mod types;

pub use compose::{CompositionMode, Composer};
pub use consolidate::{ConcatSummarizer, ConsolidateOpts, ConsolidateReport, Summarizer, SummaryDraft};
pub use error::{Error, Result};
pub use handlers::{Effect, EdgeHandler, HandlerRegistry};
pub use hash::Hash;
pub use ingest::{EdgeCandidate, Extraction, Extractor, IdentityExport, IngestResult};
pub use query::{plan, QueryBuilder, QueryHop, QuerySpec, Subgraph};
pub use resolver::{
    EntityCandidate, ResolveMatch, ResolveOutcome, Resolver, ResolverConfig, Tier, Tiebreaker,
};
pub use store::{BulkWriter, Direction, NeighborResult, QueryOpts, Store};
pub use types::{Edge, EdgeType, Node, Provenance, Source, TimeRange};
