//! Phase 5 acceptance per CODING_AGENT_PROMPT §6:
//!
//!   "On a held-out set of queries, v5.1 should beat v5.0 by ≥5% on top-1
//!    world retrieval accuracy. If it doesn't, the attention aggregator has
//!    a bug — fix before moving on."
//!
//! Setup mirrors the regime where mean-pool loses signal:
//!   * 50 worlds, each with a distinct "theme" direction in 32-D space
//!   * each world has 20 children: 2 dominant (aligned with the theme) and
//!     18 noise (random directions)
//!   * the parent's own content embedding is the theme + small noise
//!   * held-out queries = the theme vectors with a small perturbation
//!
//! Under v5.0 mean-pool the 18 noise children dominate the aggregate, so
//! cosine similarity between the composed world embedding and the theme
//! query degrades — cross-world confusions rise. Under v5.1 attention the
//! theme children receive the bulk of the softmax mass, the composed
//! vector tracks the theme, and top-1 accuracy recovers.

use vgw_engine::types::NodeBuilder;
use vgw_engine::{Composer, Store, TimeRange};

const DIM: usize = 32;
const N_WORLDS: usize = 50;
const CHILDREN_PER_WORLD: usize = 20;
const DOMINANT_CHILDREN: usize = 2;
const N_QUERIES: usize = 100;

/// Deterministic xorshift-ish PRNG so the test is reproducible.
struct Rng {
    s: u64,
}
impl Rng {
    fn new(seed: u64) -> Self {
        Self { s: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.s = self
            .s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.s
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn random_vec(rng: &mut Rng, dim: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..dim).map(|_| rng.unit()).collect();
    normalize(v)
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    v
}

fn perturb(base: &[f32], rng: &mut Rng, amount: f32) -> Vec<f32> {
    let v: Vec<f32> = base.iter().map(|x| x + rng.unit() * amount).collect();
    normalize(v)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

struct Scenario {
    store: Store,
    world_ids: Vec<vgw_engine::Hash>,
    themes: Vec<Vec<f32>>,
}

fn build_scenario(seed: u64) -> Scenario {
    let store = Store::in_memory().unwrap();
    // Disable ANN — we're comparing composer output, not index recall.
    store.disable_ann();

    let mut rng = Rng::new(seed);
    let mut world_ids = Vec::with_capacity(N_WORLDS);
    let mut themes = Vec::with_capacity(N_WORLDS);

    store
        .bulk_write(|bw| {
            for w in 0..N_WORLDS {
                let theme = random_vec(&mut rng, DIM);
                themes.push(theme.clone());

                // children
                let mut child_hashes = Vec::with_capacity(CHILDREN_PER_WORLD);
                for c in 0..CHILDREN_PER_WORLD {
                    let vec = if c < DOMINANT_CHILDREN {
                        // Near-theme — small perturbation.
                        perturb(&theme, &mut rng, 0.05)
                    } else {
                        // Noise — completely random direction.
                        random_vec(&mut rng, DIM)
                    };
                    let mut node = NodeBuilder::new(
                        "Fact",
                        format!("w{w}-c{c}"),
                        1000 + (w * CHILDREN_PER_WORLD + c) as i64,
                    )
                    .content(format!("child {c} of world {w}"))
                    .t_valid(TimeRange {
                        from: 1000,
                        to: None,
                    })
                    .t_ingested(1000)
                    .build();
                    node.embedding = vec;
                    bw.store_node(&node)?;
                    child_hashes.push(node.id.clone());
                }

                // Parent (world) carries a perturbed theme as its own
                // content embedding — matches the "parent_content is the
                // world's own summary vector" contract in compose.rs.
                let mut world = NodeBuilder::new("World", format!("world-{w}"), 500 + w as i64)
                    .content(format!("world {w} index"))
                    .t_valid(TimeRange {
                        from: 500,
                        to: None,
                    })
                    .t_ingested(500)
                    .children(child_hashes)
                    .build();
                world.embedding = perturb(&theme, &mut rng, 0.1);
                bw.store_node(&world)?;
                world_ids.push(world.id);
            }
            Ok(())
        })
        .unwrap();

    Scenario {
        store,
        world_ids,
        themes,
    }
}

/// Run a retrieval round: for each held-out query, compose every world's
/// embedding with `composer`, then pick the world whose composed vector is
/// closest in cosine. Return top-1 accuracy.
fn measure_accuracy(scenario: &Scenario, composer: Composer, rng: &mut Rng) -> f32 {
    // Compose each world's embedding with the given composer.
    let world_vecs: Vec<Vec<f32>> = scenario
        .world_ids
        .iter()
        .map(|h| scenario.store.compose_world_embedding(h, &composer).unwrap())
        .collect();

    let mut correct = 0;
    for _ in 0..N_QUERIES {
        let target = rng.next_u64() as usize % N_WORLDS;
        let query = perturb(&scenario.themes[target], rng, 0.02);
        // Top-1 over composed world vectors.
        let mut best = (f32::MIN, 0usize);
        for (i, v) in world_vecs.iter().enumerate() {
            let sim = cosine(&query, v);
            if sim > best.0 {
                best = (sim, i);
            }
        }
        if best.1 == target {
            correct += 1;
        }
    }
    correct as f32 / N_QUERIES as f32
}

#[test]
fn attention_beats_mean_pool_on_held_out_queries() {
    let scenario = build_scenario(0xFADE_CAFE);
    // Separate RNGs for the two measurement rounds so neither is
    // advantaged by draw order.
    let mut rng_mean = Rng::new(0xAAAA_0001);
    let mut rng_attn = Rng::new(0xAAAA_0001);

    let mean_acc = measure_accuracy(&scenario, Composer::mean_pool(), &mut rng_mean);
    let attn_acc = measure_accuracy(&scenario, Composer::attention_pool(), &mut rng_attn);

    eprintln!("[phase5] mean-pool acc={mean_acc:.3}  attention acc={attn_acc:.3}");
    // §6 Phase 5 acceptance: v5.1 must beat v5.0 by ≥5 percentage points.
    let gap = attn_acc - mean_acc;
    assert!(
        gap >= 0.05,
        "attention-pool ({attn_acc:.3}) must exceed mean-pool ({mean_acc:.3}) by ≥0.05; got {gap:.3}"
    );
    // Also require non-trivial absolute performance — 50% on a 50-way task
    // is already 25× chance, but demand better so we know the composer is
    // actually tracking themes.
    assert!(
        attn_acc >= 0.85,
        "attention-pool absolute accuracy too low: {attn_acc:.3}"
    );
}

#[test]
fn recompose_ancestors_propagates_child_change() {
    // Two-level hierarchy: super-world → world → child. Updating the
    // child's embedding should update the world and the super-world when
    // we call recompose_ancestors on the child.
    let store = Store::in_memory().unwrap();
    store.disable_ann();

    let mut rng = Rng::new(42);
    let child_vec = random_vec(&mut rng, 8);

    let child = {
        let mut n = NodeBuilder::new("Fact", "leaf", 1).build();
        n.embedding = child_vec.clone();
        store.store_node(&n).unwrap();
        n
    };
    let world = NodeBuilder::new("World", "world", 2)
        .child(child.id.clone())
        .build();
    store.store_node(&world).unwrap();
    let super_world = NodeBuilder::new("World", "super", 3)
        .child(world.id.clone())
        .build();
    store.store_node(&super_world).unwrap();

    let composer = Composer::attention_pool();
    // Initial compose of the world + super — simulates what a post-ingest
    // hook would do.
    store
        .recompose_and_store(&world.id, &composer)
        .unwrap();
    store
        .recompose_and_store(&super_world.id, &composer)
        .unwrap();
    let before = store.get_embedding(&super_world.id).unwrap().unwrap();

    // Flip the child's embedding to something orthogonal. In 8-D the old
    // basis vector and a random unrelated direction will produce a
    // meaningfully different ancestor composition.
    let mut rng2 = Rng::new(0xDEADBEEF);
    let new_child_vec = random_vec(&mut rng2, 8);
    store.set_embedding(&child.id, &new_child_vec).unwrap();
    let updated = store
        .recompose_ancestors(&child.id, &composer)
        .unwrap();

    // Both the world and the super-world must have been recomposed.
    assert!(updated.contains(&world.id), "world recomposed");
    assert!(updated.contains(&super_world.id), "super-world recomposed");

    let after = store.get_embedding(&super_world.id).unwrap().unwrap();
    let drift = 1.0_f32 - cosine(&before, &after);
    assert!(
        drift > 0.01,
        "super-world embedding should have shifted after leaf swap (drift={drift})"
    );
}
