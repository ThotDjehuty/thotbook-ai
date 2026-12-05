//! Information geometry on the topic simplex.
//!
//! The whole feature rests on one modelling choice: a stretch of speech is not
//! a point in embedding space, it is a **probability distribution over topics**
//! — a point `p` of the simplex `Δ^{K-1}`. The natural geometry of that space
//! is not Euclidean; it is the one induced by the Fisher information metric,
//! under which the simplex is isometric to the positive orthant of a sphere of
//! radius 2 via `p ↦ 2·√p`. Every distance, mean and boundary score below is
//! computed in that geometry.
//!
//! Why it matters in practice:
//!
//! * **Fisher–Rao distance** `d(p,q) = 2·arccos Σ√(p_k q_k)` is the geodesic
//!   distance of the metric, so it is invariant under re-parametrisation of the
//!   topics and it saturates correctly: two distributions with disjoint support
//!   sit exactly `π` apart, whereas a Euclidean distance on probabilities would
//!   call them "close" merely because every coordinate is small.
//! * **Topic boundaries** fall where the curve `t ↦ p(t)` moves fastest along
//!   the manifold. The speed `d(p_t, p_{t+1})/Δt` is the discrete arc length of
//!   that curve, i.e. the amount of *information* the speaker changed per
//!   second — which is exactly what a chapter break is.
//! * **Comparing two videos** (or a video and a paper) means comparing their
//!   Fréchet means on the same manifold, computed with a Karcher iteration
//!   rather than a coordinate average, so the mean is a genuine barycentre.
//!
//! Everything here is pure, deterministic, dependency-free numerics: no model,
//! no network, no randomness beyond an explicitly seeded PRNG.

/// Numerical floor for probabilities. The √-embedding is smooth away from the
/// boundary of the simplex; clamping keeps gradients and `arccos` finite when a
/// topic gets essentially zero mass.
const EPS: f64 = 1e-12;

// --------------------------------------------------------------------------- //
// Simplex primitives
// --------------------------------------------------------------------------- //

/// Project an arbitrary non-negative score vector onto the simplex.
pub fn normalise(v: &[f32]) -> Vec<f32> {
    let sum: f64 = v.iter().map(|x| (*x as f64).max(0.0)).sum();
    if sum <= EPS {
        let u = 1.0 / v.len().max(1) as f32;
        return vec![u; v.len()];
    }
    v.iter()
        .map(|x| ((*x as f64).max(0.0) / sum) as f32)
        .collect()
}

/// Softmax of `logits / temperature`, i.e. the exponential-family coordinates
/// of the simplex. Lower temperature ⇒ a more confident (lower-entropy) point.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let t = temperature.max(1e-6) as f64;
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits
        .iter()
        .map(|z| (((*z as f64) - max) / t).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= EPS {
        let u = 1.0 / logits.len().max(1) as f32;
        return vec![u; logits.len()];
    }
    exps.iter().map(|e| (e / sum) as f32).collect()
}

/// Fisher–Rao (geodesic) distance on the multinomial simplex, in radians.
///
/// Range is `[0, π]`: `0` for identical distributions, `π` for disjoint
/// support. This is twice the great-circle distance of the `√p` embedding on
/// the unit sphere, which is the standard isometry for the Fisher metric.
pub fn fisher_rao(p: &[f32], q: &[f32]) -> f32 {
    debug_assert_eq!(p.len(), q.len());
    let bc: f64 = p
        .iter()
        .zip(q.iter())
        .map(|(a, b)| ((*a as f64).max(0.0) * (*b as f64).max(0.0)).sqrt())
        .sum();
    (2.0 * bc.clamp(-1.0, 1.0).acos()) as f32
}

/// Bhattacharyya coefficient `Σ√(p q)` — the cosine of the half-angle between
/// the `√p` vectors, and the quantity every other divergence here derives from.
pub fn bhattacharyya(p: &[f32], q: &[f32]) -> f32 {
    p.iter()
        .zip(q.iter())
        .map(|(a, b)| ((*a as f64).max(0.0) * (*b as f64).max(0.0)).sqrt())
        .sum::<f64>() as f32
}

/// Hellinger distance, in `[0, 1]`. Useful when a bounded score is wanted (the
/// website shows it as a percentage); Fisher–Rao is the metric used for ranking.
pub fn hellinger(p: &[f32], q: &[f32]) -> f32 {
    (1.0 - bhattacharyya(p, q).clamp(0.0, 1.0)).max(0.0).sqrt()
}

/// Kullback–Leibler divergence `D(p‖q)` in nats.
pub fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
    p.iter()
        .zip(q.iter())
        .map(|(a, b)| {
            let (a, b) = ((*a as f64).max(EPS), (*b as f64).max(EPS));
            a * (a / b).ln()
        })
        .sum::<f64>() as f32
}

/// Jensen–Shannon divergence in nats, bounded by `ln 2`.
///
/// Kept alongside Fisher–Rao because it is what the segmentation literature
/// reports, and because the two disagree on *where* a boundary is sharpest:
/// JS is flat near the simplex boundary, Fisher–Rao is not.
pub fn jensen_shannon(p: &[f32], q: &[f32]) -> f32 {
    let m: Vec<f32> = p.iter().zip(q.iter()).map(|(a, b)| 0.5 * (a + b)).collect();
    0.5 * kl_divergence(p, &m) + 0.5 * kl_divergence(q, &m)
}

/// Shannon entropy in nats — how *spread* a window is across topics. A low
/// value means the speaker is on one concept; a spike means a transition or an
/// aside.
pub fn entropy(p: &[f32]) -> f32 {
    -p.iter()
        .map(|x| {
            let x = (*x as f64).max(EPS);
            x * x.ln()
        })
        .sum::<f64>() as f32
}

// --------------------------------------------------------------------------- //
// Fréchet (Karcher) mean on the simplex
// --------------------------------------------------------------------------- //

/// Weighted Fréchet mean of simplex points under the Fisher–Rao metric.
///
/// Computed by Karcher iteration on the `√p` sphere: map every point into the
/// tangent space at the current estimate with the spherical logarithm, average
/// there, and map back with the exponential. Falls back to the chordal mean
/// (normalised average of `√p`) when the iteration cannot improve — which is
/// also the exact answer for tightly clustered inputs.
///
/// A coordinate-wise average of probabilities is *not* this mean: it pulls
/// towards the uniform distribution and systematically overstates how much two
/// videos have in common.
pub fn frechet_mean(points: &[Vec<f32>], weights: Option<&[f32]>) -> Vec<f32> {
    if points.is_empty() {
        return Vec::new();
    }
    let k = points[0].len();
    let w: Vec<f64> = match weights {
        Some(w) => w.iter().map(|x| (*x as f64).max(0.0)).collect(),
        None => vec![1.0; points.len()],
    };
    let wsum: f64 = w.iter().sum();
    if wsum <= EPS {
        return vec![1.0 / k as f32; k];
    }

    // sqrt-embedding onto the unit sphere (radius 1; the factor 2 only scales
    // distances and cancels in the mean).
    let sq: Vec<Vec<f64>> = points
        .iter()
        .map(|p| p.iter().map(|x| (*x as f64).max(0.0).sqrt()).collect())
        .collect();

    // Chordal initialisation.
    let mut mu = vec![0.0f64; k];
    for (u, wi) in sq.iter().zip(w.iter()) {
        for (m, x) in mu.iter_mut().zip(u.iter()) {
            *m += wi * x;
        }
    }
    normalise_sphere(&mut mu);

    // Karcher iteration.
    for _ in 0..64 {
        let mut tangent = vec![0.0f64; k];
        for (u, wi) in sq.iter().zip(w.iter()) {
            let dot = dot(&mu, u).clamp(-1.0, 1.0);
            let theta = dot.acos();
            if theta < 1e-9 {
                continue; // u ≈ mu contributes nothing to the tangent average
            }
            let scale = wi * theta / theta.sin();
            for j in 0..k {
                tangent[j] += scale * (u[j] - dot * mu[j]);
            }
        }
        for t in tangent.iter_mut() {
            *t /= wsum;
        }
        let norm = tangent.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-10 {
            break;
        }
        let (c, s) = (norm.cos(), norm.sin());
        for j in 0..k {
            mu[j] = c * mu[j] + s * tangent[j] / norm;
        }
        normalise_sphere(&mut mu);
        if norm < 1e-7 {
            break;
        }
    }

    // Back to the simplex.
    let p: Vec<f32> = mu.iter().map(|x| (x * x) as f32).collect();
    normalise(&p)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn normalise_sphere(v: &mut [f64]) {
    // Stay in the non-negative orthant: `√p` has non-negative coordinates by
    // construction and a Karcher step must not push the mean outside it.
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > EPS {
        for x in v.iter_mut() {
            *x /= n;
        }
    } else {
        let u = 1.0 / (v.len() as f64).sqrt();
        for x in v.iter_mut() {
            *x = u;
        }
    }
}

// --------------------------------------------------------------------------- //
// Topic anchors: spherical k-means over embeddings
// --------------------------------------------------------------------------- //

/// A set of topic anchors (centroids) in embedding space.
///
/// Anchors are the *shared coordinate system*: a video, a paper, a selected
/// span and a candidate video are only comparable when their topic
/// distributions are expressed against the same anchors. [`Anchors::project`]
/// is therefore the single entry point used everywhere a simplex point is
/// produced.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Anchors {
    pub centroids: Vec<Vec<f32>>,
    /// Softmax temperature used when projecting an embedding to the simplex.
    pub temperature: f32,
    /// Cosine logit of the background ("none of these topics") component.
    #[serde(default = "default_background")]
    pub background: f32,
}

/// Fallback affinity a real anchor must beat to claim a window, used when
/// there are too few anchors to measure one. [`Anchors::fit`] computes a
/// better value from the data.
pub fn default_background() -> f32 {
    0.25
}

impl Anchors {
    /// Build anchors and calibrate the background level from the data.
    ///
    /// The background logit is the **mean cosine between distinct anchors**:
    /// two different topics of the same video already share everything that is
    /// not topical — the language, the register, the speaker's tics — so that
    /// similarity is precisely what "related to nothing in particular" looks
    /// like under this embedder. Text that matches an anchor no better than
    /// another anchor does therefore lands on the background coordinate.
    ///
    /// Calibrating rather than hard-coding matters because the baseline is
    /// embedder-dependent: a lexical embedder puts unrelated French text
    /// around 0.4–0.6, a trained sentence encoder around 0.1.
    pub fn fit(centroids: Vec<Vec<f32>>, temperature: f32) -> Self {
        let k = centroids.len();
        let background = if k < 2 {
            default_background()
        } else {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for i in 0..k {
                for j in (i + 1)..k {
                    sum += cosine(&centroids[i], &centroids[j]) as f64;
                    n += 1;
                }
            }
            ((sum / n.max(1) as f64) as f32).clamp(-1.0, 0.95)
        };
        Self {
            centroids,
            temperature,
            background,
        }
    }

    /// Number of real topics.
    pub fn k(&self) -> usize {
        self.centroids.len()
    }

    /// Dimension of the simplex points: the topics plus the background.
    pub fn dim(&self) -> usize {
        self.centroids.len() + 1
    }

    /// Project one L2-normalised embedding onto the topic simplex.
    ///
    /// The logits are cosine similarities, so the result is the posterior of a
    /// von Mises–Fisher mixture with equal concentration `1/temperature` and
    /// equal priors — the exponential-family model whose Fisher metric is the
    /// one used by every distance in this module.
    ///
    /// The last coordinate is a **background component** with a fixed logit.
    /// Without it, text unrelated to every anchor gets a uniform posterior and
    /// therefore sits at the barycentre of the simplex — which is close to any
    /// diffuse distribution, so an off-topic video would score as a good match
    /// against a wide-ranging one. With it, "related to nothing here" is its
    /// own place on the manifold, far from every real topic.
    pub fn project(&self, embedding: &[f32]) -> Vec<f32> {
        let mut logits: Vec<f32> = self
            .centroids
            .iter()
            .map(|c| cosine(embedding, c))
            .collect();
        logits.push(self.background);
        softmax(&logits, self.temperature)
    }

    /// Project many embeddings.
    pub fn project_all(&self, embeddings: &[Vec<f32>]) -> Vec<Vec<f32>> {
        embeddings.iter().map(|e| self.project(e)).collect()
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    if na <= EPS || nb <= EPS {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// Deterministic xorshift64* PRNG. A seeded, reproducible stream matters more
/// here than statistical quality: the same video must always yield the same
/// topics, otherwise a published course stops matching its own video.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Spherical k-means (cosine) with k-means++ seeding.
///
/// Spherical rather than Euclidean because the embeddings are L2-normalised:
/// on the unit sphere, minimising squared Euclidean distance and maximising
/// cosine similarity are the same problem, and keeping the centroids on the
/// sphere is what makes [`Anchors::project`] a well-defined vMF posterior.
pub fn spherical_kmeans(
    embeddings: &[Vec<f32>],
    k: usize,
    iters: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let n = embeddings.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    let dim = embeddings[0].len();
    let mut rng = Rng::new(seed);

    // k-means++ seeding on cosine distance.
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let first = (rng.next_f32() * n as f32) as usize % n;
    centroids.push(embeddings[first].clone());
    while centroids.len() < k {
        let d2: Vec<f32> = embeddings
            .iter()
            .map(|e| {
                let best = centroids
                    .iter()
                    .map(|c| cosine(e, c))
                    .fold(f32::NEG_INFINITY, f32::max);
                (1.0 - best).max(0.0).powi(2)
            })
            .collect();
        let total: f32 = d2.iter().sum();
        if total <= 0.0 {
            // Degenerate corpus (all windows identical): pad deterministically.
            centroids.push(embeddings[centroids.len() % n].clone());
            continue;
        }
        let mut target = rng.next_f32() * total;
        let mut pick = n - 1;
        for (i, d) in d2.iter().enumerate() {
            target -= d;
            if target <= 0.0 {
                pick = i;
                break;
            }
        }
        centroids.push(embeddings[pick].clone());
    }

    let mut assign = vec![0usize; n];
    for _ in 0..iters.max(1) {
        let mut moved = false;
        for (i, e) in embeddings.iter().enumerate() {
            let mut best = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for (c, centroid) in centroids.iter().enumerate() {
                let s = cosine(e, centroid);
                if s > best_sim {
                    best_sim = s;
                    best = c;
                }
            }
            if assign[i] != best {
                assign[i] = best;
                moved = true;
            }
        }

        let mut sums = vec![vec![0.0f32; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, e) in embeddings.iter().enumerate() {
            let c = assign[i];
            counts[c] += 1;
            for (s, x) in sums[c].iter_mut().zip(e.iter()) {
                *s += x;
            }
        }
        for c in 0..k {
            if counts[c] == 0 {
                // Re-seed an empty cluster on the worst-explained point rather
                // than dropping it: a dropped cluster silently changes K and
                // breaks comparability with previously computed anchors.
                let worst = embeddings
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (i, cosine(e, &centroids[assign[i]])))
                    .fold((0usize, f32::INFINITY), |acc, (i, s)| {
                        if s < acc.1 {
                            (i, s)
                        } else {
                            acc
                        }
                    })
                    .0;
                centroids[c] = embeddings[worst].clone();
                continue;
            }
            let norm: f32 = sums[c].iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                centroids[c] = sums[c].iter().map(|x| x / norm).collect();
            }
        }
        if !moved {
            break;
        }
    }
    centroids
}

// --------------------------------------------------------------------------- //
// Segmentation: where does the curve on the manifold turn?
// --------------------------------------------------------------------------- //

/// One detected topic boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Boundary {
    /// Index of the first window of the new segment.
    pub index: usize,
    /// Fisher–Rao distance between the barycentres either side, in radians.
    pub fisher_rao: f32,
    /// Jensen–Shannon divergence across the same cut, in nats.
    pub jensen_shannon: f32,
    /// How many standard deviations above the mean cut score this one sits.
    pub z_score: f32,
}

/// A cut must move the topic mix by at least this much (radians) to be called
/// a boundary, whatever its z-score. `π/4` is a quarter of the way to disjoint
/// support — below it the two sides are talking about the same thing with
/// different words.
pub const MIN_BOUNDARY_FISHER_RAO: f32 = 0.785;

/// Below this many candidate cuts, a z-score carries no information (with two
/// candidates it is always ±1), so the absolute threshold decides alone.
const MIN_SAMPLES_FOR_Z: usize = 8;

/// Score every possible cut by the Fisher–Rao distance between the Fréchet
/// means of the `half_window` points either side, then keep the local maxima
/// that clear `z_threshold`.
///
/// Using barycentres rather than single windows is what makes this robust to a
/// speaker drawing breath mid-concept: one anomalous window cannot move a mean
/// of eight far enough to clear the threshold, but a genuine change of subject
/// moves every window after the cut.
/// `half_window` is an upper bound, not a requirement: a short video is
/// narrowed down to what its window count can support rather than silently
/// returning no boundary at all, which is what a fixed width does to anything
/// under ~7 minutes.
pub fn detect_boundaries(
    points: &[Vec<f32>],
    half_window: usize,
    z_threshold: f32,
) -> Vec<Boundary> {
    let n = points.len();
    if n < 3 {
        return Vec::new();
    }
    let h = half_window.max(1).min((n - 1) / 2);
    if h == 0 || n < 2 * h + 1 {
        return Vec::new();
    }

    let mut scores = vec![0.0f32; n];
    let mut js = vec![0.0f32; n];
    for i in h..(n - h) {
        let left = frechet_mean(&points[i - h..i], None);
        let right = frechet_mean(&points[i..i + h], None);
        scores[i] = fisher_rao(&left, &right);
        js[i] = jensen_shannon(&left, &right);
    }

    let valid: Vec<f32> = scores[h..n - h].to_vec();
    let mean = valid.iter().sum::<f32>() / valid.len().max(1) as f32;
    let var = valid.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / valid.len().max(1) as f32;
    let sd = var.sqrt().max(1e-6);

    let enough_for_z = valid.len() >= MIN_SAMPLES_FOR_Z;
    let mut out = Vec::new();
    for i in h..(n - h) {
        let z = (scores[i] - mean) / sd;
        if scores[i] < MIN_BOUNDARY_FISHER_RAO {
            continue;
        }
        if enough_for_z && z < z_threshold {
            continue;
        }
        // Local maximum within the half-window, so one transition yields one
        // boundary rather than a cluster of near-identical cuts.
        let lo = i.saturating_sub(h);
        let hi = (i + h + 1).min(n);
        if scores[lo..hi].iter().cloned().fold(f32::MIN, f32::max) > scores[i] {
            continue;
        }
        if let Some(prev) = out.last() {
            let prev: &Boundary = prev;
            if i - prev.index < h {
                continue;
            }
        }
        out.push(Boundary {
            index: i,
            fisher_rao: scores[i],
            jensen_shannon: js[i],
            z_score: z,
        });
    }
    out
}

/// Discrete arc length of the curve `t ↦ p(t)` per second: how much
/// information the speaker changes per unit time. Index `i` holds the speed
/// between window `i` and `i+1`; the last entry repeats the previous one.
pub fn semantic_speed(points: &[Vec<f32>], times: &[f32]) -> Vec<f32> {
    let n = points.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut v = Vec::with_capacity(n);
    for i in 0..n - 1 {
        let dt = (times[i + 1] - times[i]).max(1e-3);
        v.push(fisher_rao(&points[i], &points[i + 1]) / dt);
    }
    v.push(*v.last().unwrap_or(&0.0));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn fisher_rao_is_zero_on_identical_and_pi_on_disjoint() {
        let p = vec![0.5, 0.3, 0.2];
        assert!(close(fisher_rao(&p, &p), 0.0, 1e-5));

        // Disjoint support ⇒ Bhattacharyya 0 ⇒ 2·arccos(0) = π.
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!(close(fisher_rao(&a, &b), std::f32::consts::PI, 1e-4));
    }

    #[test]
    fn fisher_rao_is_a_metric_on_a_triangle() {
        let p = normalise(&[0.7, 0.2, 0.1]);
        let q = normalise(&[0.2, 0.7, 0.1]);
        let r = normalise(&[0.3, 0.3, 0.4]);
        let (pq, qr, pr) = (fisher_rao(&p, &q), fisher_rao(&q, &r), fisher_rao(&p, &r));
        assert!(
            pr <= pq + qr + 1e-5,
            "triangle inequality: {pr} > {pq}+{qr}"
        );
        assert!(close(pq, fisher_rao(&q, &p), 1e-6), "symmetry");
    }

    #[test]
    fn fisher_rao_separates_what_euclid_confuses() {
        // Two distributions over 100 topics with disjoint support. Every
        // coordinate differs by at most 0.5, so the Euclidean distance is
        // small — but they share nothing and Fisher–Rao says so.
        let mut a = vec![0.0f32; 100];
        let mut b = vec![0.0f32; 100];
        a[0] = 0.5;
        a[1] = 0.5;
        b[2] = 0.5;
        b[3] = 0.5;
        let euclid: f32 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(euclid < 1.1);
        assert!(close(fisher_rao(&a, &b), std::f32::consts::PI, 1e-4));
    }

    #[test]
    fn jensen_shannon_is_bounded_by_ln2() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let js = jensen_shannon(&a, &b);
        assert!(js <= std::f32::consts::LN_2 + 1e-4, "js={js}");
        assert!(js > 0.69, "disjoint support should saturate, got {js}");
    }

    #[test]
    fn frechet_mean_of_one_point_is_that_point() {
        let p = normalise(&[0.6, 0.3, 0.1]);
        let m = frechet_mean(std::slice::from_ref(&p), None);
        for (a, b) in m.iter().zip(p.iter()) {
            assert!(close(*a, *b, 1e-4), "{a} vs {b}");
        }
    }

    #[test]
    fn frechet_mean_is_closer_to_the_cluster_than_the_coordinate_average() {
        // Nine points concentrated on topic 0, one outlier on topic 2. The
        // arithmetic mean gives the outlier 1/10 of the mass; the Fisher–Rao
        // barycentre is pulled less far, because the simplex is curved.
        let mut pts: Vec<Vec<f32>> = (0..9).map(|_| normalise(&[0.9, 0.05, 0.05])).collect();
        pts.push(normalise(&[0.05, 0.05, 0.9]));

        let mut arith = vec![0.0f32; 3];
        for p in &pts {
            for (a, x) in arith.iter_mut().zip(p.iter()) {
                *a += x / pts.len() as f32;
            }
        }
        let karcher = frechet_mean(&pts, None);
        let target = normalise(&[0.9, 0.05, 0.05]);
        assert!(
            fisher_rao(&karcher, &target) < fisher_rao(&arith, &target),
            "karcher {:?} should beat arithmetic {:?}",
            karcher,
            arith
        );
    }

    #[test]
    fn entropy_is_maximal_on_the_uniform_point() {
        let k = 5;
        let u = vec![1.0 / k as f32; k];
        let peaked = normalise(&[0.9, 0.025, 0.025, 0.025, 0.025]);
        assert!(close(entropy(&u), (k as f32).ln(), 1e-4));
        assert!(entropy(&peaked) < entropy(&u));
    }

    #[test]
    fn spherical_kmeans_recovers_two_planted_clusters() {
        let mut emb = Vec::new();
        for i in 0..10 {
            let j = i as f32 * 0.01;
            emb.push(unit(&[1.0, j, 0.0]));
        }
        for i in 0..10 {
            let j = i as f32 * 0.01;
            emb.push(unit(&[0.0, j, 1.0]));
        }
        let cs = spherical_kmeans(&emb, 2, 50, 42);
        assert_eq!(cs.len(), 2);
        let anchors = Anchors {
            centroids: cs,
            temperature: 0.1,
            background: -1.0,
        };
        let first = anchors.project(&emb[0]);
        let last = anchors.project(&emb[19]);
        // Opposite ends of the corpus must land on different topics.
        assert!(fisher_rao(&first, &last) > 1.0, "{first:?} vs {last:?}");
    }

    #[test]
    fn kmeans_is_deterministic_for_a_fixed_seed() {
        let emb: Vec<Vec<f32>> = (0..20)
            .map(|i| unit(&[i as f32, (20 - i) as f32, 1.0]))
            .collect();
        let a = spherical_kmeans(&emb, 3, 30, 7);
        let b = spherical_kmeans(&emb, 3, 30, 7);
        assert_eq!(a, b, "same seed must give the same anchors");
    }

    #[test]
    fn boundaries_land_on_a_planted_topic_change() {
        // 20 windows on topic 0, then 20 on topic 1.
        let mut pts = Vec::new();
        for _ in 0..20 {
            pts.push(normalise(&[0.95, 0.025, 0.025]));
        }
        for _ in 0..20 {
            pts.push(normalise(&[0.025, 0.95, 0.025]));
        }
        let bs = detect_boundaries(&pts, 4, 1.0);
        assert!(!bs.is_empty(), "no boundary found at a hard cut");
        let best = bs
            .iter()
            .max_by(|a, b| a.fisher_rao.total_cmp(&b.fisher_rao))
            .unwrap();
        assert!(
            (best.index as i32 - 20).abs() <= 2,
            "boundary at {} not near 20",
            best.index
        );
    }

    #[test]
    fn no_boundaries_in_a_homogeneous_transcript() {
        let pts: Vec<Vec<f32>> = (0..40).map(|_| normalise(&[0.8, 0.1, 0.1])).collect();
        let bs = detect_boundaries(&pts, 4, 2.5);
        assert!(
            bs.is_empty(),
            "invented {} boundaries in flat input",
            bs.len()
        );
    }

    #[test]
    fn semantic_speed_spikes_at_the_change() {
        let mut pts = Vec::new();
        for _ in 0..5 {
            pts.push(normalise(&[0.95, 0.05]));
        }
        for _ in 0..5 {
            pts.push(normalise(&[0.05, 0.95]));
        }
        let times: Vec<f32> = (0..10).map(|i| i as f32 * 10.0).collect();
        let v = semantic_speed(&pts, &times);
        let peak = v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(peak, 4, "speed should peak on the transition step");
    }

    fn unit(v: &[f32]) -> Vec<f32> {
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }
}
