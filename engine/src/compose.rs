//! Phase 5 composed world embeddings per CODING_AGENT_PROMPT §6 and §3.1:
//!
//!   "Every world has a composed embedding aggregated from its interior."
//!
//! Two modes:
//!   * **v5.0 MeanPool** — `normalize(mean(parent_content ++ children))`.
//!     Cheap, unbiased, but dilutes dominant themes in long child lists.
//!   * **v5.1 AttentionPool** — parameter-free scaled dot-product attention
//!     with parent's own embedding as Q, children as K/V. Concentrates on
//!     children aligned with the parent's semantic, which is the regime
//!     where mean-pool loses signal. Matches HAKG's "query-aware aggregation"
//!     idea without learned projections; learned projections are the v5.2
//!     follow-up and the spec's §6 Phase 5.1 "learned via contrastive loss"
//!     deliverable.
//!
//! Both modes L2-normalize the output so cosine with the ANN index stays
//! on the same scale as leaf embeddings.

#[derive(Clone, Copy, Debug)]
pub enum CompositionMode {
    MeanPool,
    AttentionPool,
}

#[derive(Clone, Copy, Debug)]
pub struct Composer {
    pub mode: CompositionMode,
}

impl Default for Composer {
    fn default() -> Self {
        Self {
            mode: CompositionMode::AttentionPool,
        }
    }
}

impl Composer {
    pub fn mean_pool() -> Self {
        Self {
            mode: CompositionMode::MeanPool,
        }
    }
    pub fn attention_pool() -> Self {
        Self {
            mode: CompositionMode::AttentionPool,
        }
    }

    /// Returns an empty Vec if there is nothing to compose — no parent
    /// embedding and no children. Callers should treat empty output as
    /// "skip set_embedding".
    pub fn compose(&self, parent_content: &[f32], children: &[Vec<f32>]) -> Vec<f32> {
        let dim = parent_content
            .len()
            .max(children.first().map(|c| c.len()).unwrap_or(0));
        if dim == 0 {
            return Vec::new();
        }
        let filtered: Vec<&Vec<f32>> = children.iter().filter(|c| c.len() == dim).collect();
        let parent = if parent_content.len() == dim {
            Some(parent_content)
        } else {
            None
        };
        let raw = match self.mode {
            CompositionMode::MeanPool => mean_pool(dim, parent, &filtered),
            CompositionMode::AttentionPool => attention_pool(dim, parent, &filtered),
        };
        normalize(raw)
    }
}

fn mean_pool(dim: usize, parent: Option<&[f32]>, children: &[&Vec<f32>]) -> Vec<f32> {
    let mut acc = vec![0.0_f32; dim];
    let mut n = 0.0_f32;
    if let Some(p) = parent {
        for i in 0..dim {
            acc[i] += p[i];
        }
        n += 1.0;
    }
    for c in children {
        for i in 0..dim {
            acc[i] += c[i];
        }
        n += 1.0;
    }
    if n > 0.0 {
        for x in acc.iter_mut() {
            *x /= n;
        }
    }
    acc
}

fn attention_pool(dim: usize, parent: Option<&[f32]>, children: &[&Vec<f32>]) -> Vec<f32> {
    // With no children, attention degenerates to the parent.
    if children.is_empty() {
        return parent.map(|p| p.to_vec()).unwrap_or_else(|| vec![0.0; dim]);
    }
    // Query: parent content if present; else centroid of children (the
    // "what are we looking at?" proxy). Scale by sqrt(d) per the standard
    // scaled dot-product formula so magnitudes stay bounded.
    let query = match parent {
        Some(p) => p.to_vec(),
        None => {
            let mut q = vec![0.0; dim];
            for c in children {
                for i in 0..dim {
                    q[i] += c[i];
                }
            }
            let n = children.len() as f32;
            for x in q.iter_mut() {
                *x /= n;
            }
            q
        }
    };
    let scale = (dim as f32).sqrt();
    let scores: Vec<f32> = children.iter().map(|c| dot(&query, c) / scale).collect();
    let weights = softmax(&scores);
    let mut attn = vec![0.0_f32; dim];
    for (c, w) in children.iter().zip(weights.iter()) {
        for i in 0..dim {
            attn[i] += w * c[i];
        }
    }
    // Combine: parent + weighted children. This keeps the parent's
    // identity anchored so a fully-replaced child set doesn't erase the
    // original meaning.
    let mut out = attn;
    if let Some(p) = parent {
        for i in 0..dim {
            out[i] += p[i];
        }
    }
    out
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores.iter().cloned().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum == 0.0 {
        return vec![1.0 / scores.len() as f32; scores.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_pool_averages_inputs() {
        let parent = vec![1.0, 0.0, 0.0];
        let children = vec![vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
        let out = Composer::mean_pool().compose(&parent, &children);
        // Raw mean = (1/3, 1/3, 1/3); normalized = (1/√3, 1/√3, 1/√3).
        let expected = 1.0 / (3.0_f32.sqrt());
        for (got, want) in out.iter().zip([expected; 3].iter()) {
            assert!((got - want).abs() < 1e-5, "mean-pool expected ~{want} got {got}");
        }
    }

    #[test]
    fn attention_concentrates_on_aligned_child() {
        let parent = vec![1.0, 0.0, 0.0];
        let children = vec![
            vec![0.99, 0.01, 0.01], // dominant, aligned with parent
            vec![0.0, 1.0, 0.0],    // noise
            vec![0.0, 0.0, 1.0],    // noise
        ];
        let out = Composer::attention_pool().compose(&parent, &children);
        // Compared to mean-pool, attention should land closer to the parent's
        // direction — i.e. out[0] dominates.
        assert!(out[0] > 0.7, "expected attention to favor parent direction; got {out:?}");
    }

    #[test]
    fn empty_inputs_return_empty_or_parent() {
        let c = Composer::attention_pool();
        assert!(c.compose(&[], &[]).is_empty());
        let p = vec![1.0, 2.0];
        let out = c.compose(&p, &[]);
        assert_eq!(out.len(), 2);
    }
}
