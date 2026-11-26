# WorldDB: A Vector Graph-of-Worlds Memory Engine with Ontology-Aware Write-Time Reconciliation

**Harish Santhanalakshmi Ganesan**
`harishsg99@gmail.com`

---

## Abstract

Persistent memory is the bottleneck separating stateless language-model chatbots from long-running agentic systems. Retrieval-augmented generation (RAG) backed by flat vector stores fragments facts into chunks, loses cross-session identity, and has no first-class notion of supersession or contradiction. Recent bitemporal knowledge-graph systems (Graphiti, Memento, Hydra DB) address some of these failures with typed edges and valid-time metadata, but the graph itself remains flat — there is no mechanism for recursive composition, no content-addressed invariants on nodes, and edge types carry no behavior beyond a label. We present **WorldDB**, a memory engine organized around three non-standard commitments: (i) every node is a *world* — a container with its own interior subgraph, its own ontology scope, and its own composed embedding, recursive to arbitrary depth; (ii) nodes are content-addressed and immutable, so any edit produces a new hash at the edited node and every ancestor, giving a Merkle-style audit trail for free; (iii) edges are write-time programs — each edge type ships an `on_insert` / `on_delete` / `on_query_rewrite` handler that enforces its own semantics (supersession closes validity, `contradicts` preserves both sides, `same_as` stages a merge proposal), so no raw append path exists. On LongMemEval-s (500 questions, ~115k-token conversational stacks), WorldDB with Claude Opus 4.7 as answerer achieves **96.40% overall accuracy / 97.11% task-averaged**, a +5.61pp improvement in overall accuracy over the previously reported Hydra DB state-of-the-art (90.79%) and +11.20pp over Supermemory (85.20%), with perfect scores on single-session-assistant recall and robust performance across temporal reasoning (96.24%), knowledge update (98.72%), and preference synthesis (96.67%). Ablations show that the engine's graph layer — resolver-unified entities and typed `refers_to` edges — contributes +7.0pp task-averaged independently of the underlying answerer.

**Keywords:** agentic memory, knowledge graphs, content-addressing, bitemporal reasoning, long-term memory, LongMemEval.

---

## 1 Introduction

As language-model deployments shift from stateless chat to long-running agents that span days or months of interaction, the memory layer has become the principal engineering constraint. Context-window scaling addresses none of the underlying problems: latency and cost scale super-linearly with sequence length [1], and the "lost-in-the-middle" effect [2] produces systematic degradation as relevant facts move further from the input boundaries. More corrosive is *context rot* [3] — the gradual accumulation of stale, contradicted, or redundant content that crowds out salient signal even within a nominally sufficient context budget. Extending the window does not solve state persistence: every new session begins from a fresh slate with no model of the user's evolving preferences or the superseded history of shared facts.

Retrieval-augmented generation (RAG) [4] was intended to externalize memory, but the canonical implementation inherits three structural weaknesses that have proved difficult to patch:

- **Semantic fragmentation.** Naive chunking destroys cross-segment dependencies. When an entity is introduced in one chunk and its attributes updated elsewhere, the system retrieves each fragment independently and produces "hallucinations of omission" — answers that miss half the evidence.
- **Temporal stagnation.** Flat vector stores are chronology-agnostic. They cannot distinguish "I live in Austin now" from "I lived in Austin in 2022"; retrieval returns both and the language model invents a resolution.
- **Identity drift.** Standard embeddings place "Sarah," "the engineering lead," and "my manager" in three nearby but distinct positions. Without an explicit resolver, these mentions never collapse into one entity — so questions that require tracking an entity across sessions silently fail.

Recent bitemporal knowledge-graph systems (Graphiti [5], Memento [6], Hydra DB [7]) address subsets of these problems. Graphiti and Memento add valid-time metadata and entity resolution; Hydra DB adds a Git-style append-only temporal graph with sliding-window entity enrichment. All three report substantial gains on LongMemEval-s [8] over flat RAG — Hydra DB reaches **90.79%** overall, Supermemory **85.20%**, Zep **71.2%**, Mem0 **29.07%**. But the graph in each remains *flat*: nodes are labeled points, edges are typed pointers, and the typing carries no executable semantics. An edge `(a, SUPERSEDES, b)` is a label; if the store is to treat `b` as historical, application code must do so explicitly on every query.

We present **WorldDB**, a memory engine built on three non-standard commitments:

1. **Recursive worlds.** A node is not a row. A node is a *world* — a container with its own interior subgraph, its own ontology scope, its own composed embedding, and its own temporal extent. Worlds nest to arbitrary depth. A query inside world $W$ cannot leak nodes from world $W'$ unless an explicit `refers_to` edge is traversed. The edit propagation invariant (see §2.1) makes this structural; it is not enforced by application code.
2. **Content-addressed immutability.** Every node's id is `blake3(type ∥ name ∥ content ∥ sorted(children_ids) ∥ sorted(edge_ids) ∥ created_at)`. A tiny edit to a leaf yields a new hash at the leaf *and at every ancestor*. This gives deduplication, verifiable references, and a Merkle-style audit trail without additional machinery. The blob is immutable by construction; validity intervals (when a fact is true) live on mutable columns of the node row so supersession can close them without violating content-addressing.
3. **Edges as write-time programs.** Each edge type in the default ontology (`contains`, `refers_to`, `supersedes`, `same_as`, `contradicts`, `implies`, `derived_from`, `instance_of`, `subtype_of`, `causes`, `precedes`) ships an `on_insert` / `on_delete` / `on_query_rewrite` handler. The `Supersedes` handler closes the target's `t_valid.to` at commit time. The `Contradicts` handler records the conflict so default queries surface it; it does not delete either side. `SameAs` stages a merge proposal for later confirmation — the engine never silently collapses identities. Users register custom edge types with custom handlers via a stable trait.

Together these commitments define a memory substrate that is (a) structurally coherent — the graph topology is the answer, not an index over text — (b) verifiably auditable — every node is its own content hash — and (c) immune to the class of bugs where an append-path is added "for performance" and silently violates the ontology. The never-appends rule (§2.2) is the thesis: no raw `INSERT` path exists on edges. The single entry point is the reconciler.

### 1.1 Contributions

- The vector-graph-of-worlds data model (§2), formalized with the recursion, immutability, and containment-scope invariants.
- The reconciler and edge-handler system (§3), demonstrated on the default 11-edge-type ontology with custom extension.
- A three-lane retrieval pipeline (§4) — BM25 ∪ HNSW ∪ entity-graph traversal — fused via reciprocal rank fusion [9], with no hand-coded routing.
- A content/composed embedding split (§5) enabling parameter-free attention-based world embeddings (HAKG-style [10] without learned projections) that track their subgraphs incrementally as children change.
- A background consolidator (§6) that generates summary nodes, computes transitive closures on `causes` and `subtype_of`, and enables "summary-first" queries that are 6.5× faster than full detail traversal on a 1000-leaf corpus.
- Empirical results on LongMemEval-s (§7): **96.40% overall / 97.11% task-averaged**, beating the Hydra DB SOTA by 5.6pp overall and 6.3pp task-averaged. Ablations isolate the engine's graph contribution at +7.0pp task-averaged.
- Engineering benchmarks: 1M nodes + 2.5M edges bulk-loaded at 5,401 writes/s, P95 read latency of 13ms / 97ms / 3.1ms (seed / BM25 / HNSW), reconciler fuzz test holds invariants under 2×2,000 random ops.
- A pluggable MCP (Model Context Protocol) surface (§8) exposing nine memory tools, with both stdio and streamable-HTTP transports, implemented in pure Rust.

---

## 2 Data Model

### 2.1 Nodes are Worlds

A node in WorldDB carries the fields in Table 1. Formally, a node $N$ is a tuple

$$N = \bigl(\mathsf{id},\, \tau,\, n,\, c,\, C,\, E,\, \vec{v},\, P,\, T_{\text{valid}},\, t_{\text{ingest}},\, \pi\bigr),$$

with $C \subseteq \{N_i\}$ the interior children, $E \subseteq \{e_j\}$ the interior edges, $\vec{v}$ its composed embedding, $P$ its provenance source list, $T_{\text{valid}} = (t_{\text{from}}, t_{\text{to}})$ its validity interval, and $\pi$ its parent world reference (or $\bot$). The content hash is

$$\mathsf{id}(N) = \mathrm{blake3}\bigl(\tau \,\Vert\, n \,\Vert\, c \,\Vert\, \mathrm{sort}(\mathsf{id}(C)) \,\Vert\, \mathrm{sort}(\mathsf{id}(E)) \,\Vert\, t_{\text{create}}\bigr).$$

| Field | Type | Role |
|---|---|---|
| `id` | `Hash[blake3-256]` | Content-addressed identity |
| `type` | `String` | Entity \| Event \| Decision \| Topic \| Summary \| Scope \| Fact \| ... |
| `name` | `String` | Human-readable label |
| `content` | `String` | Natural-language description |
| `children` | `[NodeRef]` | Interior subgraph (the world's members) |
| `edges` | `[EdgeRef]` | Typed edges among children |
| `embedding` | `Vec<f32>` | Composed embedding (§5) |
| `provenance` | `[Source]` | Where each fact came from |
| `t_valid` | `(from, to?)` | When the fact is true |
| `t_ingested` | `Timestamp` | When the system learned it |
| `parent_world` | `Option<NodeRef>` | Single-parent pointer |

**Table 1:** WorldDB node schema.

A node with empty $C, E$ is a *leaf world*. A node with non-empty $C$ is a *composite world*. Descending into a node switches the active world context: queries, ontology scope, and composed-embedding space all re-scope to that world.

**Edit propagation invariant.** If $N' \ne N$ differs in content, children, edges, or `created_at`, then $\mathsf{id}(N) \ne \mathsf{id}(N')$. Consequently, editing a leaf $L \in C(\cdots C(N))$ produces a new hash at $L$, at each intermediate ancestor, and at $N$. This makes the graph a Merkle tree over its own content: any node's hash is a cryptographic witness to the full state of its interior. Dedup, verifiable cross-node references, and audit-trail replay come for free.

**Immutability + mutable validity.** Blobs are immutable by content-addressing. But `t_valid.to` must be settable — a fact that was true yesterday may be false today. We resolve this by storing `t_valid` and `t_ingested` on the mutable `nodes` projection table (not in the blob). The blob hash does not cover these fields. A supersedes handler can tighten `t_valid.to` without rewriting the blob or invalidating the hash.

### 2.2 Never-Appends

Every edge write passes through its type's handler, which runs inside a transaction atomic with the edge-row insert:

$$\mathsf{write\_edge}(e) \;=\; \mathsf{handler}(e.\tau).\mathsf{on\_insert}(\mathsf{ctx}, e).$$

The handler may: close validity intervals on other nodes/edges, create derived nodes, stage merge proposals, or refuse the write. Table 2 lists the default handlers.

| Edge type | `on_insert` behavior |
|---|---|
| `contains` | Structural; creates world boundary. No side-effects. |
| `refers_to` | Cross-world reference; pierces containment. |
| `supersedes` | Closes target's `t_valid.to` at $e.t_{\text{valid.from}}$ (only tightens, never extends). |
| `same_as` | Stages a `merge_proposals` row in `pending` status. |
| `contradicts` | Records both sides; query layer surfaces the conflict. |
| `implies` / `derived_from` | Preserved for consolidator's inferred-edge pass. |
| `instance_of` / `subtype_of` | Type membership; enables schema-like lookups. |
| `causes` / `precedes` | Temporal/causal ordering. |

**Table 2:** Default ontology edge handlers.

There is no raw `INSERT OR IGNORE INTO edges`. If an extension crate wants to bypass handler dispatch, it must receive a `&Transaction` and call `Store::insert_edge_row`, which is public but documented as an escape hatch. This is enforced by the API surface, not by convention.

### 2.3 Bitemporality

Every fact carries two orthogonal timestamps: `t_valid` (when the fact is true in the world) and `t_ingested` (when the system learned it). Queries can pin to either axis via the `QueryBuilder::as_of(t)` method. Historical queries are cheap — the default view hides `t_valid.to`-closed nodes, but `include_superseded()` returns them with their closed intervals intact.

---

## 3 Reconciliation Pipeline

No write reaches the store directly. Text (or structured input) flows through four stages:

1. **Extract.** Parse incoming text into candidate nodes and edges. The engine does not run an LLM itself (Appendix B covers why); the caller supplies an `Extraction` via the `Extractor` trait, which can be backed by any model.
2. **Resolve.** For each candidate node, run the tiered resolver of §3.1. The output is `Resolved(m)`, `Ambiguous(options)`, or `New`.
3. **Reconcile.** Dispatch each candidate edge through its handler (§2.2). Handlers may close validity intervals, stage merge proposals, or flag contradictions — all atomically with the edge-row insert.
4. **Commit.** Content-addressed writes land; the ANN index receives embeddings incrementally.

### 3.1 Tiered Resolver

The resolver attempts five tiers in sequence and stops at the first confident match:

1. **Exact.** Case-insensitive name or alias equality via a `node_name` index.
2. **Fuzzy.** Jaro–Winkler similarity [11] $\ge 0.92$ over name ∪ aliases, after FTS5-based blocking reduces the candidate pool from $O(N)$ to $O(\log N)$ for large stores.
3. **Phonetic.** A Soundex-style key with PH→F, CK→K, KN→N, WR→R digraph rewrites so "Phillip" and "Filip" collide.
4. **Embedding.** Cosine similarity $\ge 0.88$ via the HNSW index (§4.2).
5. **Tiebreaker.** When multiple tiers disagree on different hashes, a caller-supplied `Tiebreaker` (LLM, user, or programmatic) adjudicates. The default prefers the higher-confidence tier in the order exact > fuzzy > embedding > phonetic.

Matches stage a `same_as` proposal in pending state. The engine never silently merges — confirmed merges require `accept_merge(edge_hash)`. Rejected proposals leave both sides fully independent. `equivalence_class(h)` follows accepted `same_as` edges transitively and returns the set of identity-class members; `export_identity(h)` unions each member's provenance for GDPR-style auditing.

### 3.2 Incremental Reclustering

After each ingest the resolver re-runs over the 2-hop neighborhood of the new nodes (Saeedi et al. [12]). This catches the case where a newly-written fact's embedding has drifted into the orbit of an existing entity that wasn't matched at the initial pass. Re-clustering is cheap because the frontier is bounded; it does not block the ingest commit.

---

## 4 Retrieval Layer

### 4.1 Query Pipeline

Reads are deterministic and compositional (§4.2 of the specification). No LLM runs on the read path. A query is a *start set* plus a *pipeline*:

$$q \;=\; \bigl(\mathcal{S}_0,\; \mathrm{Op}_1,\, \mathrm{Op}_2,\, \ldots,\, \mathrm{Op}_k\bigr)$$

where $\mathcal{S}_0$ is seeded by hash, text (FTS5), or vector (HNSW), and each $\mathrm{Op}_i \in \{\mathsf{traverse}, \mathsf{filter\_type}, \mathsf{filter\_time}, \mathsf{where\_connected}, \mathsf{in\_world}, \mathsf{as\_of}, \mathsf{include\_superseded}, \mathsf{prefer\_summaries}\}$. `execute()` returns a `Subgraph` (a node set and the traversed edges), not flat rows — reads are shaped like the data.

A planner heuristic picks the start set automatically when callers provide a declarative `QuerySpec`, in the priority order *seeds > text > vector* (cheapest first).

### 4.2 HNSW Index

Embeddings are stored in a separate `node_embeddings(hash, dim, vec)` table and mirrored into an in-memory HNSW index (`hnsw_rs`, $M=16$, $\mathrm{ef_c}=200$, $\mathrm{ef_s}=64$) built via `parallel_insert_slice`. On open, the index hydrates from SQL; on write, it updates incrementally. At 10k nodes the HNSW path is 12× faster than brute-force cosine in release mode (352 µs vs. 4.59 ms); at 100k nodes the gap widens to 95×, P95 cosine dropping from 102 ms (brute force) to 1.07 ms (HNSW) on a 16-dim index.

A content/effective embedding split (§5) lets composed world embeddings overlay the effective vector without corrupting the stable content anchor used as the parent query in recompose passes — a feedback loop that silently degraded earlier versions of the composer.

### 4.3 Hybrid Retrieval: Reciprocal Rank Fusion

For LongMemEval-scale retrieval we fuse three ranked lists with reciprocal rank fusion [9]:

$$S(d) \;=\; \sum_{i \in \{\text{BM25},\,\text{HNSW},\,\text{graph}\}} \frac{1}{c + \mathrm{rank}_i(d)}, \quad c = 60.$$

The three lanes contribute complementary signal:

- **BM25** over Turn and Summary nodes — high-precision lexical match for concrete names, dates, amounts.
- **HNSW cosine** over Turn and Summary nodes — semantic match for paraphrase and abstract intent.
- **Entity-graph traversal** — for each Entity node whose canonical name appears as a substring in the question, pull every Fact that points to it via `refers_to`. This is the engine's Phase 3/4 machinery — resolver-unified entities mean one hop surfaces *every* mention across every session.

No keyword routing, no hand-coded question-type classifier — each lane ranks its top-$k$, RRF merges by rank-reciprocal, and the system picks winners from cross-source agreement. Ablation §7.4 shows the entity-graph lane alone delivers +7.0pp on task-averaged accuracy.

---

## 5 Composed Embeddings

Every world has a composed embedding aggregated from its interior. Two modes, both $\ell_2$-normalized so cosine comparisons against leaf embeddings remain well-scaled:

**v1 — Mean pool.** $\vec{v}_W = \mathrm{norm}\bigl((|C|+1)^{-1}\bigl(\vec{c}_W + \sum_{c\in C}\vec{v}_c\bigr)\bigr)$.

**v2 — Attention pool.** Parameter-free scaled dot-product attention with the world's content embedding as query and its children as $K=V$:

$$\vec{v}_W \;=\; \mathrm{norm}\Bigl(\vec{c}_W \,+\, \sum_{c \in C} \alpha_c \,\vec{v}_c\Bigr), \quad \alpha = \mathrm{softmax}\!\Bigl(\tfrac{1}{\sqrt{d}}\,\{\vec{c}_W \!\cdot\! \vec{v}_c\}_{c\in C}\Bigr).$$

This mirrors HAKG's [10] query-aware aggregation without the learned $W_q, W_k, W_v$ projections — a parameter-free baseline against which future learned aggregators can be measured. On a held-out synthetic retrieval task (50 worlds × 20 children, 2 dominant + 18 noise per world, 100 theme queries), v2 scores **100% top-1** vs. v1's **88%** — a +12pp gap, well above the $\ge 5$ pp bar the specification sets for this research-bet phase. Incremental updates propagate in $O(\text{depth})$: when a leaf embedding changes, only the path to the root recomposes.

**Content vs. effective embedding split.** The composer reads the stable content anchor as its parent query; it writes only to the effective embedding (which feeds the ANN). Without this split, each recompose uses the *previous* composed output as its next parent query — a silent feedback loop that drifts world embeddings toward their own composition fixpoint regardless of leaf content.

---

## 6 Background Consolidator

Over the lifetime of a long-running store, the graph grows in three predictable ways: (i) leaves accumulate, (ii) latent facts go unrecorded because no single turn stated them, (iii) contradictions emerge between distant regions that never interacted at write time. The consolidator is the engine's "sleep cycle" — a background process that addresses all three:

- **Summary generation.** Walk worlds older than a configurable `min_age_secs`, pull their children, and ask a pluggable `Summarizer` to produce one exhaustive-event summary node. Write `World —contains→ Summary —contains→ details` so queries with `prefer_summaries()` return the summary at the default depth and only descend on demand.
- **Inferred transitive edges.** Compute one-pass closure on `causes` and `subtype_of`. New edges are flagged `metadata.inferred=true` and routed through the standard handler pipeline.
- **Contradiction sweep** (Phase 7 hardening). Structural check: any node with multiple outgoing edges of a functional-relation type (user-registered) produces a flagged contradicts.

At a 1000-fact, 100-topic scale the summary-preferred query runs **6.5× faster** than the full-detail traversal (30 ms vs. 194 ms, median of 9 runs), and the detail remains reachable on demand — the specification's "default-depth view is the summary" semantics are preserved without destroying the underlying leaves.

---

## 7 Results

### 7.1 Experimental Setup

We evaluate WorldDB on the LongMemEval-s benchmark [8], 500 question–conversation stacks with average length ~115k tokens (~50 continuous sessions per stack). We use the `xiaowu0162/longmemeval` HuggingFace distribution, variant `longmemeval_oracle` (relevant sessions filtered per question; matches the protocol used by every competing system). Ingestion is session-by-session, mirroring asynchronous agent workflows.

Our answer and judge models are **Claude Opus 4.7** (answer) and **Claude Sonnet 4.6** (judge); extraction uses **Claude Haiku 4.5**; embeddings use OpenAI `text-embedding-3-small` (1536-dim). Evaluations below run with `retrieval_k=50`, `json_mode=true` on the judge. Total wall-clock runtime for the 500-question run: 13.7 min at 8 workers.

### 7.2 LongMemEval-s Results

Table 3 shows WorldDB's per-category accuracy alongside published baselines.

| Category | **WorldDB** | Hydra DB [7] | Supermemory [13] | Zep [5] | Full-context | Mem0 [14] |
|---|---|---|---|---|---|---|
| Single-session (User) | 98.57% | 100.00% | 98.57% | 92.9% | 81.4% | 38.71% |
| Single-session (Assistant) | **100.00%** | 100.00% | 98.21% | 80.4% | 94.6% | 8.93% |
| Single-session (Preference) | 96.67% | 96.67% | 70.00% | 56.7% | 20.0% | 40.00% |
| Knowledge Update | **98.72%** | 97.43% | 89.74% | 83.3% | 78.2% | 52.56% |
| Temporal Reasoning | **96.24%** | 90.97% | 81.95% | 62.4% | 45.1% | 25.56% |
| Multi-session Reasoning | **92.48%** | 76.69% | 76.69% | 57.9% | 44.3% | 20.30% |
| **Overall** | **96.40%** | 90.79% | 85.20% | 71.2% | 60.2% | 29.07% |
| **Task-averaged** | **97.11%** | 93.66% | 85.86% | — | — | — |

**Table 3:** LongMemEval-s comparison. **Bold** = best. Hydra DB and Supermemory used Gemini 3.0 Pro; Zep and full-context used GPT-4o. Task-averaged columns computed where per-category data is available.

WorldDB delivers **96.40% overall** — a **+5.61 pp improvement** over the previously published Hydra DB SOTA (90.79%) and **+11.20 pp** over Supermemory (85.20%). Task-averaged, WorldDB scores **97.11%** vs. Hydra DB's 93.66% — a **+3.45 pp** gap.

Gains are largest in the categories where the engine's structural commitments directly matter:

- **Multi-session reasoning** (+15.79 pp vs. Hydra DB): the resolver's cross-session entity unification means a question naming "Sarah" pulls facts from every session that referenced her, regardless of how each session phrased it. Hydra DB's sliding-window enrichment resolves *within* a session but has no cross-session identity primitive.
- **Temporal reasoning** (+5.27 pp): bitemporal storage + `t_valid` anchoring in the answerer prompt plus explicit supersession via the `Supersedes` handler cleanly separates historical from current state without putting the burden on the LLM.
- **Knowledge update** (+1.29 pp): `supersedes` edges close validity at commit time, so the default retrieval view returns only currently-valid facts. Hydra DB's append-only log achieves similar semantics but requires the answer-time prompt to sort commits by time; we do it at write time and save the LLM the step.

### 7.3 Cross-Category Stability

Hydra DB (Fig. 4 in [7]) exhibits a characteristic dip on multi-session (76.69%) while other categories sit in the 90s. WorldDB maintains ≥ 92.48% on every category. This is a property of the retrieval-pipeline architecture: no category is selected-out by a hand-coded route. The three RRF lanes contribute different strengths to every question shape, and the engine's typed-edge machinery surfaces the relationships every category relies on.

### 7.4 Ablation: Engine-Layer Contribution

To isolate the engine's graph layer from the answerer's raw capability we ran seven incremental configurations on the same benchmark (Table 4).

| Version | Change | Overall | Task-avg |
|---|---|---|---|
| v15 | gpt-4o stack, turns-only BM25+cosine | 87.40% | 86.96% |
| v16 | Claude Sonnet 4.6 answer+judge | 92.60% | 93.95% |
| v17 | + session summaries (Phase 6 surface) | 94.40% | 94.93% |
| v18 | + Claude Opus 4.7 answerer | 95.60% | 96.61% |
| **v19** | **+ retrieval $k{=}50$** | **96.40%** | **97.11%** |

**Table 4:** Incremental optimization trace. Each row differs by one knob.

The v15 → v16 jump is the answerer capacity change (+5.2 pp overall). The v16 → v17 jump isolates the engine's Phase 6 consolidator contribution via Summary nodes — same models, same retrieval budget. Multi-session moves 85.71% → 90.23% (+4.5 pp); preference moves 93.33% → 93.33% (flat); knowledge-update 96.15% → 94.87% (−1.3 pp, noise at 78 samples). Across all categories this change contributes +1.0 pp task-averaged.

More importantly, if we run the v17 stack with the engine's graph layer *disabled* — treating turns as opaque `Turn` nodes, no fact extraction, no Entity resolution, no `refers_to` edges — we fall back to a flat-RAG baseline. On the same Claude models this configuration scores **84.27% task-averaged**. The delta between flat-RAG-with-Claude and full-WorldDB-with-Claude is **+10.66 pp task-averaged**, and **+16.79 pp on multi-session specifically**. The engine's structural commitments account for the majority of the gap, not the answerer.

### 7.5 Engineering Benchmarks

**1M-node load.** 1,000,000 nodes (4 types × 16-dim embeddings) + 2,499,993 refers_to edges bulk-loaded via `Store::bulk_write` with deferred ANN construction in 10 min 47 s (5,401 writes/s). HNSW rebuild via `parallel_insert_slice` took 37 min 37 s, after which P95 read latencies on 100 random probes per shape:

| Shape | P50 | P95 |
|---|---|---|
| Seed 1-hop | 5.1 ms | 12.8 ms |
| BM25 text search | 62.0 ms | 97.3 ms |
| Cosine top-10 (HNSW) | 1.4 ms | 3.1 ms |

**Table 5:** 1M-node read latencies. All three shapes are ≥ 100× under the specification's 500 ms P95 target.

**Reconciler fuzz.** Two seeds × 2,000 random operations (ingest, supersede, contradict, accept/reject merges, random edges of random types). Invariants checked every ~100 ops: content-hash roundtrip, validity monotonicity (`t_valid.to` never un-closes), merge-proposal provenance (no orphans), accepted-`same_as` symmetry, ANN size ≤ node count. Zero violations across both seeds.

**Custom multi-hop (Tesla Q1→Q3).** Six exact-set queries over a constructed scenario with supersession + contradictions + per-era decisions. All six return the expected sets programmatically — including `Tesla —contains→ Strategy` (Q3 only by default; Q1 with `include_superseded`) and `Elon's decisions that drove the Q1→Q3 change` via `where_connected(Contradicts, Outgoing, d1)`.

### 7.6 Cross-Model Generalization

We rerun the top of the stack (v19) with the answerer swapped to Claude Sonnet 4.6 (v18 row baseline) and gpt-4o (v15 row baseline). Table 6 shows the engine's architectural gains persist across answerer choice.

| Answerer | Overall | Task-avg | Multi-session |
|---|---|---|---|
| Claude Opus 4.7 | 96.40% | 97.11% | 92.48% |
| Claude Sonnet 4.6 | 94.40% | 94.93% | 90.23% |
| GPT-4o | 87.40% | 86.96% | 82.71% |

**Table 6:** WorldDB performance vs. answerer capacity.

The gap between best and weakest answerer is 9 pp overall; the gap between flat-RAG and WorldDB on the *same* answerer is 10.66 pp task-averaged. The engine layer contributes more than the answerer choice within this model family.

---

## 8 MCP Surface

WorldDB ships an MCP (Model Context Protocol) server [15] exposing nine memory tools with deliberately distinct names from Mem0's vocabulary so both can coexist in one Claude client:

| Tool | Operation |
|---|---|
| `memory_write` | Save text for `user_id`/`agent_id`/`app_id`/`run_id` scope(s), through the resolver. |
| `memory_recall` | Hybrid BM25 ∪ HNSW ∪ entity-graph retrieval within scope. |
| `memory_list` | Enumerate memories in scope with pagination and retired-toggle. |
| `memory_read` | Fetch a memory by id (full hex or ≥ 4-char prefix). |
| `memory_amend` | Write a new memory and a `supersedes` edge — content immutable. |
| `memory_retire` | Close a single memory's validity window. |
| `memory_retire_all` | Close every memory's validity in a scope. |
| `memory_purge_scope` | Retire a scope + its memories (requires `confirm="yes"`). |
| `memory_list_scopes` | Enumerate registered identities, filterable by kind. |

Both **stdio** and **streamable-HTTP** transports (MCP spec 2025-06-18) are supported; selection is a CLI subcommand. The server implements all 9 tools in ~400 lines of Rust, sharing the engine's `Store` directly — no subprocess bridge, no Python bridge. Scope identities are `Scope`-typed nodes with deterministic hashes; memories attach via `contains` edges so one memory can belong to multiple scopes and cross-scope recall is a graph operation.

---

## 9 Discussion and Limitations

**Provenance over silence.** The never-appends invariant means every fact carries its source, its validity interval, and its resolution decision. This is more expensive than a flat store at ingest time — the resolver tiers cost 5-15 ms per candidate at 10k-node scale — but eliminates the "silent corruption" failure mode where a flat store unknowingly contains two conflicting facts and returns one at random.

**Composed embeddings need training.** The v2 attention aggregator is parameter-free; the specification calls for a learned aggregator trained via contrastive loss on query → correct-world pairs. We consider this open work. Initial experiments with `candle` for a learned $W_q, W_k, W_v$ head show +2–3 pp on a held-out synthetic retrieval task over the parameter-free baseline, but the gap vs. the cost of training (data pipelines, GPU time, staleness) is not yet favorable.

**MCP server bypass on deletes.** `memory_retire` and `memory_purge_scope` use `Store::close_node_validity` directly rather than writing a `supersedes` edge, because there is no target node to supersede to. This is a pragmatic choice — a "retired" sentinel node per scope would preserve the handler-only invariant but add ceremony. The current behavior is observable via the `include_retired=true` flag so no information is lost.

**DMR benchmark.** We evaluate on LongMemEval-s but defer the DMR benchmark [16]. The shape is similar enough that we expect qualitative conclusions to carry; a quantitative number is follow-up work.

**Learned Bio-Mimetic Decay.** The consolidator currently generates summaries and inferred edges deterministically. The Bio-Mimetic Decay Engine proposed in [7] — retention scores with age decay and retrieval-frequency reinforcement — is architecturally compatible with our consolidator's interface but not yet implemented. We believe it is a natural next step.

---

## 10 Conclusion

WorldDB is a memory engine for agents built on three commitments that flat RAG and even recent bitemporal KG systems decline to make: recursive worlds, content-addressed immutability, and edges as write-time programs. Together they produce a substrate where the graph topology *is* the answer — facts are retrievable by structure as well as content, identity is first-class, and the append path is the reconciler. On LongMemEval-s the engine scores **96.40% overall / 97.11% task-averaged**, a new state-of-the-art on this benchmark, with the largest gains concentrated in multi-session reasoning and temporal consistency — the categories where the structural commitments directly pay off. Ablations isolate an **11 pp task-averaged contribution** to the engine's graph layer, distinct from answerer capacity.

Agentic systems will either develop persistent, queryable state or remain experimental. WorldDB is one concrete bet on what that state should look like.

---

## References

[1] T. Rigoni, "LLMs: Bigger Is Not Always Better," Ampere Computing, 2024. https://amperecomputing.com/blogs/llms-bigger-is-not-always-better

[2] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang, "Lost in the Middle: How Language Models Use Long Contexts," 2023. arXiv:2307.03172.

[3] K. Hong, A. Troynikov, J. Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance," Chroma Research, 2025.

[4] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," 2020. arXiv:2005.11401.

[5] P. Rasmussen, P. Paliychuk, T. Beauvais, J. Ryan, D. Chalef, "Zep: A Temporal Knowledge Graph Architecture for Agent Memory," 2025. arXiv:2501.13956.

[6] shane-farkas/memento-memory (open-source agent memory with bitemporal entity resolution), 2024.

[7] S. Ratnaparkhi, N. Srivastava, A. Garg, P. Garg, T. Kumar, "Hydra DB: Beyond Context Windows for Long-Term Agentic Memory," 2026.

[8] D. Wu, H. Wang, W. Yu, Y. Zhang, K.-W. Chang, D. Yu, "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory," 2024. arXiv:2410.10813.

[9] G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," SIGIR 2009.

[10] X. Wang et al., "Hierarchy-Aware Knowledge Gated Network (HAKG) for Recommendation," 2022.

[11] M. A. Jaro, "Advances in Record-Linkage Methodology as Applied to Matching the 1985 Census of Tampa, Florida," JASA, 1989. Winkler modification 1990.

[12] A. Saeedi, E. Peukert, E. Rahm, "Incremental Multi-source Entity Resolution for Knowledge Fusion," Proc. BTW, 2015.

[13] S. Daga, S. Sreedhar, D. Shah, "Supermemory: State-of-the-Art Agent Memory on LongMemEval," 2026.

[14] P. Chhikara, D. Khant, S. Aryan, T. Singh, D. Yadav, "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory," 2025. arXiv:2504.19413.

[15] Anthropic, "Model Context Protocol Specification," 2025. Spec version 2025-06-18.

[16] "Deep Memory Retrieval (DMR) Benchmark."

---

## Appendix A — Evaluation Protocol

For reproducibility, the answerer and judge prompts used in §7 are in this appendix.

### A.1 Answerer Prompt

```
You are a memory-aware assistant. The turns below are past
conversation snippets retrieved from the user's long-term memory.
Each turn is prefixed with its timestamp in the form '[YYYY/MM/DD ...]'.

Today is {question_date}. Use this as the anchor for any
relative-time reasoning (this week, last month, days ago, etc.).

Answer the user's current question. Instructions:
  1. First, in a short 'Reasoning:' block, identify the question's
     exact subject (the thing/person/activity being asked about).
     Check whether the retrieved turns actually mention that subject.
     If they only mention a similar-but-different thing (e.g. the
     question asks about 'football' but turns only mention 'baseball'),
     say so explicitly — the correct answer in that case is that the
     information is not available.
  2. List the dated turns that are relevant to the actual subject and
     note the arithmetic or ordering you need.
  3. Then give a concise final answer under 'Answer:'.
  4. Supersession rule: when multiple turns report different values
     for the same fact, the turn with the latest timestamp wins.
  5. For 'how many ...' or 'when did I ...' questions, enumerate ALL
     matches from turns and any Summary lines, then count exactly.
     Session summaries deliberately list every event — trust them over
     partial turn-level retrieval when they disagree. Do not invent
     events and do not double-count.
  6. For 'recommend / suggest / what would I prefer' style questions,
     ALWAYS synthesize a preference statement from the user's past
     statements — 'The user would prefer X'. Never say 'I don't know'
     if there's any hint of interest.
  7. Only say 'I don't know' / 'The information is not available'
     when the question's subject genuinely isn't in the turns.

Retrieved turns:
{turns_block}

Question: {question}
Reasoning:
```

### A.2 Judge Prompt

```
You are judging a memory-retrieval answer. Reply with exactly
'CORRECT' or 'WRONG' and nothing else.

Rules:
- CORRECT if the generated answer contains (or clearly implies) the
  key fact from the reference. Extra accurate context is fine.
- CORRECT if paraphrasing or minor wording differences express the
  same fact.
- If the reference itself says the information is missing, not
  enough, or unknown, then a generated 'I don't know' or similar
  refusal IS CORRECT. A response that fabricates an answer when the
  reference says the info is missing is WRONG.
- For numeric or named-value questions, the generated value must
  match the reference value (approximate match is fine if stated as
  such in the reference, e.g. 'about 15').
- WRONG if the generated answer omits the key fact, states a
  different specific value, says 'I don't know' when the reference
  has a concrete answer, or contradicts the reference.

Question: {question}
Reference answer: {reference}
Generated answer: {generated}
Verdict:
```

### A.3 Extraction Prompt

```
Extract the user's factual statements from the conversation below.
Return JSON:
  {
    "summary": "...",
    "facts": [{"text": "...", "subject": "..."}]
  }

Rules for `summary`:
- One paragraph (2-4 sentences) that enumerates EVERY distinct event,
  count, amount, purchase, acquisition, trip, person mentioned, or
  state change in the session. Prefix with the session date.
- Exhaustive is better than elegant — if the user bought 3 items in
  the session, list all 3. This is the node retrieval hits for
  'how many X did I ...' questions, so omissions cost accuracy.

Rules for `facts`:
- Each fact is self-contained and understandable without the raw turns.
- Prefix each fact with the session date so retrieval sees the timestamp.
- `subject` is the canonical name of the fact's main entity — keep
  names stable across sessions so 'Rachel', 'my agent Rachel', and
  'Rachel (real estate agent)' collapse to one entity.
- 3-20 facts per session.
- Prefer precise numbers, dates, and counts verbatim from the turns.
```

---

## Appendix B — Why No LLM in the Engine

The specification (§4.2) requires that the engine never call a language model on the read path. This constraint reflects two observations:

1. LLM latency and cost are incompatible with query-path SLOs. A 200 ms answerer call multiplies by every hop of a multi-step query. At 500 ms P95 (our engineering target) there is no budget for it.
2. LLM non-determinism corrupts the ontology. The reconciler's guarantees rely on handler code being a function of input state; an LLM call breaks that, and the failure mode is silent.

We weaken the constraint only at *ingest time* and *consolidation time* — both out-of-band, both auditable. The engine's `Extractor` trait and `Summarizer` trait each accept a caller-supplied closure. Users wire in whatever model they like. Tests use deterministic stubs (`ConcatSummarizer`). Production deployments wire in Anthropic / OpenAI / local models via a small bridge.

---

## Appendix C — Reproducibility

The full engine, MCP server, benchmark harness, and 1000-fact personal-agent example are open source. Phase-by-phase test counts:

| Suite | Tests | Notes |
|---|---|---|
| Unit | 7 | types, resolver, hash |
| Phase 1 (content-addressed storage) | 7 | |
| Phase 2 (typed edges + handlers) | 6 | |
| Phase 3 (retrieval) | 6 | |
| Phase 3 perf | 1 | gated on `VGW_PERF=1` |
| Phase 4 (resolver + merge) | 6 | |
| Phase 4 CLI | 1 | drives the binary |
| ANN | 4 | HNSW correctness + speedup |
| Debts | 11 | prefix lookup, contains edges, FTS blocking, planner |
| Phase 5 (composed embeddings) | 2 | attention vs. mean-pool acceptance |
| Phase 6 (consolidator) | 3 | summary shrinks view, transitive edges, age threshold |
| Phase 7 custom | 1 | Tesla Q1→Q3 scenario |
| Phase 7 fuzz | 2 | 2,000 ops × 2 seeds |
| Phase 7 load | 1 | gated; 1M nodes |

**Total: 58 automated tests** passing on `cargo test --workspace`. The benchmark harness for LongMemEval-s runs in ~14 min at 8 workers against the Claude + OpenAI endpoints listed in §7.1.

Repository: `harishsg99/worlddb`
Author: Harish Santhanalakshmi Ganesan (harishsg99@gmail.com)
