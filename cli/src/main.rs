//! `worlds` CLI — Phase 1 entry points.
//!
//! A thin shell over `vgw_engine::Store`. Commands per §6 Phase 1:
//!   worlds create  — store a new world with optional children/parent
//!   worlds get     — fetch a world by hash
//!   worlds tree    — render a world's subtree
//!   worlds stats   — graph size
//!
//! Hashes may be specified with their 64-char prefix or first 12 chars for
//! terminal convenience; resolution happens against the DB.

use std::path::PathBuf;

use std::io::Read;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use vgw_engine::ingest::Extraction;
use vgw_engine::types::NodeBuilder;
use vgw_engine::{
    ConcatSummarizer, ConsolidateOpts, Direction, Edge, EdgeType, Hash, QueryOpts, Resolver,
    Source, Store, TimeRange,
};

#[derive(Parser)]
#[command(name = "worlds", version, about = "Vector Graph-of-Worlds CLI")]
struct Cli {
    /// Path to the worlds database. Defaults to ./worlds.db.
    #[arg(long, global = true, default_value = "worlds.db")]
    db: PathBuf,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Create a new world.
    Create {
        #[arg(long, default_value = "Entity")]
        r#type: String,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "")]
        content: String,
        /// Child world hash. Repeatable.
        #[arg(long = "child")]
        children: Vec<String>,
        /// Parent world hash (informational; does not add a containment edge).
        #[arg(long)]
        parent: Option<String>,
        /// created_at epoch seconds. Defaults to current time.
        #[arg(long)]
        created_at: Option<i64>,
        /// t_valid.from. Defaults to created_at.
        #[arg(long)]
        t_valid_from: Option<i64>,
    },
    /// Get a world by hash.
    Get {
        hash: String,
        /// Pretty-print JSON.
        #[arg(long)]
        pretty: bool,
    },
    /// Render a world's subtree.
    Tree {
        hash: String,
        #[arg(long, default_value_t = 8)]
        max_depth: usize,
    },
    /// Write an edge through its type's handler.
    Edge {
        from: String,
        to: String,
        /// contains | refers_to | supersedes | same_as | contradicts |
        /// implies | derived_from | instance_of | subtype_of | causes |
        /// precedes | custom:<name>
        #[arg(long = "type")]
        r#type: String,
        #[arg(long)]
        t_valid_from: Option<i64>,
    },
    /// List neighbors of a node through typed edges.
    Neighbors {
        hash: String,
        #[arg(long = "type")]
        r#type: Option<String>,
        #[arg(long, default_value = "both")]
        direction: DirectionArg,
        #[arg(long)]
        include_superseded: bool,
    },
    /// List pending merge proposals (from same_as edges).
    MergeProposals,
    /// BM25 full-text search.
    Search {
        q: String,
        #[arg(long, default_value_t = 10)]
        k: usize,
    },
    /// Top-k cosine neighbors of a node's stored embedding.
    SimilarTo {
        hash: String,
        #[arg(long, default_value_t = 10)]
        k: usize,
    },
    /// Run a pipeline query: seed → [traverse] → [filter_type] → …
    Query {
        /// Starting seed hash. Mutually exclusive with --text.
        #[arg(long)]
        seed: Option<String>,
        /// Start from a BM25 text match.
        #[arg(long)]
        text: Option<String>,
        /// Traverse edge type (repeatable). Direction follows --direction.
        #[arg(long = "traverse")]
        traverse: Vec<String>,
        #[arg(long, default_value = "both")]
        direction: DirectionArg,
        /// Keep nodes of this type at the final step.
        #[arg(long = "filter-type")]
        filter_type: Option<String>,
        /// Keep only nodes connected to `target` via `edge_type`.
        #[arg(long)]
        where_edge_type: Option<String>,
        #[arg(long)]
        where_edge_target: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        include_superseded: bool,
    },
    /// Ingest an Extraction JSON blob. Reads from `--file` or stdin.
    /// Schema: {entities:[{name,type,content,aliases,embedding}],
    ///          edges:[{from_idx,to_idx,type,metadata}]}
    Ingest {
        #[arg(long)]
        source_id: String,
        #[arg(long, default_value = "chat")]
        source_kind: String,
        /// Path to extraction JSON; `-` reads stdin.
        #[arg(long, default_value = "-")]
        file: String,
        /// Override now (epoch seconds) for deterministic testing.
        #[arg(long)]
        now: Option<i64>,
    },
    /// Accept a pending merge proposal (by the edge hash printed in
    /// `merge-proposals`).
    AcceptMerge { edge_hash: String },
    /// Reject a pending merge proposal.
    RejectMerge { edge_hash: String },
    /// Print the identity class of a node — all nodes transitively linked
    /// via accepted same_as edges, unioned with their provenance.
    ExportIdentity {
        hash: String,
        #[arg(long)]
        pretty: bool,
    },
    /// Run the background consolidator: create summary nodes for stable
    /// subgraphs and (optionally) compute transitive edge closures.
    Consolidate {
        /// Optional root hash to scope the walk.
        #[arg(long)]
        scope: Option<String>,
        /// Only summarize nodes whose t_ingested <= now - this.
        #[arg(long, default_value_t = 0)]
        min_age_secs: i64,
        /// Hard cap on summaries created per call.
        #[arg(long, default_value_t = 1000)]
        max: usize,
        /// Minimum children required for a world to be summarized.
        #[arg(long, default_value_t = 2)]
        min_children: usize,
        /// Types eligible for summarization. Repeatable.
        #[arg(long)]
        r#type: Vec<String>,
        /// Skip transitive-edge inference.
        #[arg(long)]
        no_infer: bool,
    },
    /// Print store statistics.
    Stats,
}

#[derive(Clone, Copy, ValueEnum)]
enum DirectionArg {
    In,
    Out,
    Both,
}

impl From<DirectionArg> for Direction {
    fn from(d: DirectionArg) -> Self {
        match d {
            DirectionArg::In => Direction::Incoming,
            DirectionArg::Out => Direction::Outgoing,
            DirectionArg::Both => Direction::Both,
        }
    }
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

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Look up a stored hash by a full or short-hex prefix.
fn resolve_hash(store: &Store, input: &str) -> Result<Hash> {
    store.resolve_prefix(input).map_err(Into::into)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let store = Store::open(&cli.db).with_context(|| format!("opening {:?}", cli.db))?;

    match cli.cmd {
        Cmd::Create {
            r#type,
            name,
            content,
            children,
            parent,
            created_at,
            t_valid_from,
        } => {
            let t = created_at.unwrap_or_else(now);
            let tv = t_valid_from.unwrap_or(t);
            let mut b = NodeBuilder::new(r#type, &name, t)
                .content(content)
                .t_valid(TimeRange { from: tv, to: None })
                .t_ingested(t);
            for c in &children {
                b = b.child(resolve_hash(&store, c)?);
            }
            if let Some(p) = parent {
                b = b.parent(resolve_hash(&store, &p)?);
            }
            let node = b.build();
            store.store_node(&node)?;
            println!("{}", node.id);
        }
        Cmd::Get { hash, pretty } => {
            let h = resolve_hash(&store, &hash)?;
            let node = store.get_node(&h)?;
            let out = if pretty {
                serde_json::to_string_pretty(&node)?
            } else {
                serde_json::to_string(&node)?
            };
            println!("{out}");
        }
        Cmd::Tree { hash, max_depth } => {
            let h = resolve_hash(&store, &hash)?;
            let tree = store.load_tree(&h, max_depth)?;
            print!("{}", tree.render());
        }
        Cmd::Edge {
            from,
            to,
            r#type,
            t_valid_from,
        } => {
            let now_ts = now();
            let from_h = resolve_hash(&store, &from)?;
            let to_h = resolve_hash(&store, &to)?;
            let et = parse_edge_type(&r#type);
            let edge = Edge::new(
                from_h,
                to_h,
                et,
                serde_json::Value::Null,
                TimeRange {
                    from: t_valid_from.unwrap_or(now_ts),
                    to: None,
                },
                now_ts,
            );
            let effects = store.write_edge(&edge, now_ts)?;
            println!("{}", edge.id);
            for eff in effects {
                println!("  effect: {eff:?}");
            }
        }
        Cmd::Neighbors {
            hash,
            r#type,
            direction,
            include_superseded,
        } => {
            let h = resolve_hash(&store, &hash)?;
            let et = r#type.as_deref().map(parse_edge_type);
            let opts = QueryOpts {
                include_superseded,
                as_of: None,
            };
            let results = store.neighbors(&h, et.as_ref(), direction.into(), opts)?;
            if results.is_empty() {
                println!("(no neighbors)");
            }
            for r in results {
                let valid = match r.node.t_valid.to {
                    Some(t) => format!("[{}..{}]", r.node.t_valid.from, t),
                    None => format!("[{}..)", r.node.t_valid.from),
                };
                print!(
                    "{} {} {} {} {}",
                    r.node.id.short(),
                    r.node.node_type,
                    r.node.name,
                    r.via.edge_type.as_str(),
                    valid,
                );
                if !r.contradictions.is_empty() {
                    let conflicts: Vec<String> =
                        r.contradictions.iter().map(|h| h.short().into()).collect();
                    print!("  !! contradicts: {}", conflicts.join(", "));
                }
                println!();
            }
        }
        Cmd::MergeProposals => {
            let ps = store.merge_proposals()?;
            if ps.is_empty() {
                println!("(no merge proposals)");
            }
            for (edge, a, b, status) in ps {
                println!(
                    "{}  {} <-> {}  [{}]",
                    edge.short(),
                    a.short(),
                    b.short(),
                    status
                );
            }
        }
        Cmd::Search { q, k } => {
            for (h, score) in store.text_search(&q, k)? {
                let n = store.get_node(&h)?;
                println!("{:>7.2}  {}  [{}] {}", score, h.short(), n.node_type, n.name);
            }
        }
        Cmd::SimilarTo { hash, k } => {
            let h = resolve_hash(&store, &hash)?;
            let vec = store
                .get_embedding(&h)?
                .ok_or_else(|| anyhow!("no embedding stored for {h}"))?;
            for (other, score) in store.similar_to(&vec, k)? {
                let n = store.get_node(&other)?;
                println!("{:>7.4}  {}  [{}] {}", score, other.short(), n.node_type, n.name);
            }
        }
        Cmd::Query {
            seed,
            text,
            traverse,
            direction,
            filter_type,
            where_edge_type,
            where_edge_target,
            limit,
            include_superseded,
        } => {
            let mut q = store.query();
            match (seed, text) {
                (Some(s), None) => q = q.seed(resolve_hash(&store, &s)?),
                (None, Some(t)) => q = q.text(t, limit.max(10)),
                (Some(_), Some(_)) => return Err(anyhow!("pass --seed or --text, not both")),
                (None, None) => return Err(anyhow!("must pass --seed or --text")),
            };
            for et in &traverse {
                q = q.traverse_dir(Some(parse_edge_type(et)), direction.into());
            }
            if let Some(t) = filter_type {
                q = q.filter_type(t);
            }
            match (where_edge_type, where_edge_target) {
                (Some(et), Some(tg)) => {
                    q = q.where_connected(
                        parse_edge_type(&et),
                        Direction::Both,
                        resolve_hash(&store, &tg)?,
                    );
                }
                (None, None) => {}
                _ => return Err(anyhow!("--where-edge-type and --where-edge-target must be paired")),
            }
            if include_superseded {
                q = q.include_superseded();
            }
            let sg = q.limit(limit).execute()?;
            for n in &sg.nodes {
                println!("{}  [{}] {}", n.id.short(), n.node_type, n.name);
            }
            if sg.nodes.is_empty() {
                println!("(no results)");
            }
        }
        Cmd::Ingest {
            source_id,
            source_kind,
            file,
            now: now_override,
        } => {
            let payload = read_input(&file).with_context(|| format!("reading {file}"))?;
            let extraction: Extraction = serde_json::from_str(&payload)
                .with_context(|| "parsing extraction JSON")?;
            let source = Source {
                id: source_id,
                kind: source_kind,
                detail: None,
            };
            let resolver = Resolver::default();
            let t = now_override.unwrap_or_else(now);
            let result = store.ingest(&extraction, &source, &resolver, t)?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Cmd::AcceptMerge { edge_hash } => {
            store.accept_merge(&resolve_hash(&store, &edge_hash)?)?;
            println!("accepted");
        }
        Cmd::RejectMerge { edge_hash } => {
            store.reject_merge(&resolve_hash(&store, &edge_hash)?)?;
            println!("rejected");
        }
        Cmd::ExportIdentity { hash, pretty } => {
            let export = store.export_identity(&resolve_hash(&store, &hash)?)?;
            let out = if pretty {
                serde_json::to_string_pretty(&export)?
            } else {
                serde_json::to_string(&export)?
            };
            println!("{out}");
        }
        Cmd::Consolidate {
            scope,
            min_age_secs,
            max,
            min_children,
            r#type,
            no_infer,
        } => {
            let scope_h = scope
                .as_deref()
                .map(|s| resolve_hash(&store, s))
                .transpose()?;
            let types = if r#type.is_empty() {
                vec!["Topic".into(), "World".into(), "Corpus".into()]
            } else {
                r#type
            };
            let opts = ConsolidateOpts {
                min_age_secs,
                max_summaries: max,
                min_children,
                summarizable_types: types,
                infer_edges: !no_infer,
            };
            let report = store.consolidate(
                scope_h.as_ref(),
                &ConcatSummarizer::default(),
                &opts,
                now(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Stats => {
            println!("nodes: {}", store.node_count()?);
            println!("edges: {}", store.edge_count()?);
        }
    }
    Ok(())
}

fn read_input(path: &str) -> Result<String> {
    if path == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        Ok(buf)
    } else {
        Ok(std::fs::read_to_string(path)?)
    }
}
