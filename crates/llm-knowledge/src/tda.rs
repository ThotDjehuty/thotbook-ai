//! Topological structure of the corpus, with optimiz-rs.
//!
//! * **Clusters from H0 persistence.** The 0-dimensional persistence diagram
//!   of the document cloud (Vietoris–Rips on unit embeddings) records the
//!   scale at which every pair of clusters merges. We cut at the largest gap
//!   between successive death times: below it documents agree, above it they
//!   are only joined by the global graph. Components at that scale are the
//!   *topical continents* of the corpus. The cut is checked against the
//!   diagram: the number of components equals `1 + #{deaths > ε*}`.
//! * **Communities from spectral clustering.** At a finer H0 scale the cloud
//!   collapses to ≤ 300 super-nodes; their kNN cosine graph is clustered with
//!   optimiz-rs' Ng–Jordan–Weiss spectral clustering.
//! * **Local loops (H1).** Around each document, the persistent H1 of its
//!   neighbourhood measures how its neighbours relate *to each other* without
//!   going through it — a loop means the document bridges themes.
//! * **Structural distance.** The H0 diagram of a document's own chunks
//!   describes how its content spreads; the bottleneck distance between two
//!   such diagrams compares documents by shape, not just by mean.

use optimizr::graph::spectral_cluster;
use optimizr::topology::{bottleneck_distance, persistent_homology, PersistencePair};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusTopology {
    pub n: usize,
    /// Components of at least `continent_min_size` documents at `cut_scale`.
    pub n_continents: usize,
    pub continent_min_size: usize,
    /// optimiz-rs' H0 deaths equal the Kruskal merge scales (sanity check).
    pub h0_matches_mst: bool,
    /// Finite H0 death scales, ascending.
    pub h0_deaths: Vec<f64>,
    pub cut_scale: f64,
    pub component: Vec<u32>,
    pub n_components: usize,
    pub fine_scale: f64,
    pub supernodes: usize,
    pub community: Vec<u32>,
    pub n_communities: usize,
    pub fiedler_value: f64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LocalTopology {
    pub h1_bars: usize,
    pub h1_total_persistence: f64,
    pub h1_max_persistence: f64,
    pub h0_total_persistence: f64,
}

pub fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

struct Dsu(Vec<usize>);
impl Dsu {
    fn new(n: usize) -> Self {
        Dsu((0..n).collect())
    }
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.0[r] != r {
            r = self.0[r];
        }
        let mut c = x;
        while self.0[c] != r {
            let n = self.0[c];
            self.0[c] = r;
            c = n;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra] = rb;
        }
    }
}

/// Components of the ε-neighbourhood graph, labelled 0.. by first member.
fn components_at(points: &[Vec<f64>], eps: f64) -> Vec<u32> {
    let n = points.len();
    let mut d = Dsu::new(n);
    for i in 0..n {
        for j in (i + 1)..n {
            if dist(&points[i], &points[j]) <= eps {
                d.union(i, j);
            }
        }
    }
    let mut label = std::collections::HashMap::new();
    (0..n)
        .map(|i| {
            let r = d.find(i);
            let next = label.len() as u32;
            *label.entry(r).or_insert(next)
        })
        .collect()
}

pub fn corpus_topology(points: &[Vec<f64>]) -> optimizr::core::Result<CorpusTopology> {
    let n = points.len();
    if n < 3 {
        return Ok(CorpusTopology { n, component: vec![0; n], community: vec![0; n], n_components: 1.min(n), n_communities: 1.min(n), ..Default::default() });
    }
    // max_dim = 1 builds the edges, which is all H0 needs.
    let diag = persistent_homology(points, 1, 2.0 + 1e-9)?;
    let mut deaths: Vec<f64> = diag.pairs.iter().filter(|p| p.dim == 0 && p.death.is_finite()).map(|p| p.death).collect();
    deaths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = deaths.len(); // = n − 1 for a connected cloud

    // The same merge sequence by Kruskal (H0 deaths are exactly the minimum
    // spanning tree's edge lengths), to know *which* clusters merge.
    let mut edges: Vec<(f64, u32, u32)> = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            edges.push((dist(&points[i], &points[j]), i as u32, j as u32));
        }
    }
    edges.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let min_size = (n / 100).max(5).min(n);
    let mut dsu = Dsu::new(n);
    let mut size = vec![1usize; n];
    let mut big = if min_size <= 1 { n } else { 0 };
    // (merge scale, continents after it)
    let mut merges: Vec<(f64, usize)> = Vec::with_capacity(n);
    for &(w, a, b) in &edges {
        let (ra, rb) = (dsu.find(a as usize), dsu.find(b as usize));
        if ra == rb {
            continue;
        }
        let (sa, sb) = (size[ra], size[rb]);
        let before = (sa >= min_size) as usize + (sb >= min_size) as usize;
        dsu.0[ra] = rb;
        size[rb] = sa + sb;
        big = big + (size[rb] >= min_size) as usize - before;
        merges.push((w, big));
        if merges.len() == n - 1 {
            break;
        }
    }
    // Zero-length bars (duplicate documents) are not reported by optimiz-rs.
    let mst: Vec<f64> = merges.iter().map(|x| x.0).filter(|&w| w > 1e-12).collect();
    let pos: Vec<f64> = deaths.iter().copied().filter(|&w| w > 1e-12).collect();
    let h0_matches_mst = mst.len() == pos.len() && mst.iter().zip(&pos).all(|(a, b)| (a - b).abs() < 1e-9);
    // Continents: the scale with the most clusters of at least `min_size`
    // documents; among ties, the one that persists longest (widest gap to the
    // next merge).
    let mut best: Option<(usize, f64, usize)> = None; // (continents, gap, merge index)
    for (k, &(w, c)) in merges.iter().enumerate() {
        let next = merges.get(k + 1).map(|x| x.0).unwrap_or(w);
        let gap = next - w;
        let better = match best {
            None => true,
            Some((bc, bg, _)) => c > bc || (c == bc && gap > bg),
        };
        if better {
            best = Some((c, gap, k));
        }
    }
    let cut = match best {
        Some((_, _, k)) if k + 1 < merges.len() => 0.5 * (merges[k].0 + merges[k + 1].0),
        Some((_, _, k)) => merges[k].0 + 1e-9,
        None => 0.0,
    };
    let component = components_at(points, cut);
    let n_components = component.iter().copied().max().map(|x| x as usize + 1).unwrap_or(0);
    let mut sizes = std::collections::HashMap::new();
    for &c in &component {
        *sizes.entry(c).or_insert(0usize) += 1;
    }
    let n_continents = sizes.values().filter(|&&s| s >= min_size).count();

    // Fine scale → super-nodes → spectral communities.
    let target = n.min(300);
    let fine = if m > target { 0.5 * (deaths[m - target] + deaths[m - target + 1].min(deaths[m - 1])) } else { 0.0 };
    let fine_lab = if fine > 0.0 { components_at(points, fine) } else { (0..n as u32).collect() };
    let s = fine_lab.iter().copied().max().map(|x| x as usize + 1).unwrap_or(0);
    let k = points[0].len();
    let mut centers = vec![vec![0.0f64; k]; s];
    for (i, &l) in fine_lab.iter().enumerate() {
        centers[l as usize].iter_mut().zip(&points[i]).for_each(|(a, b)| *a += b);
    }
    for c in centers.iter_mut() {
        let nn = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nn > 0.0 {
            c.iter_mut().for_each(|x| *x /= nn);
        }
    }
    let (community, n_communities, fiedler) = if s >= 6 {
        let knn = 8.min(s - 1);
        let mut w = ndarray::Array2::<f64>::zeros((s, s));
        for i in 0..s {
            let mut sims: Vec<(usize, f64)> = (0..s).filter(|&j| j != i).map(|j| (j, centers[i].iter().zip(&centers[j]).map(|(a, b)| a * b).sum::<f64>())).collect();
            sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(j, c) in sims.iter().take(knn) {
                let c = c.max(0.0) + 1e-6;
                w[[i, j]] = w[[i, j]].max(c);
                w[[j, i]] = w[[j, i]].max(c);
            }
        }
        let c = ((s as f64 / 2.0).sqrt().round() as usize).clamp(2, 24).min(s - 1);
        let res = spectral_cluster(w.view(), c, 100, 7)?;
        let comm: Vec<u32> = fine_lab.iter().map(|&l| res.labels[l as usize] as u32).collect();
        (comm, c, res.fiedler_value)
    } else {
        (vec![0; n], 1, 0.0)
    };
    Ok(CorpusTopology {
        n,
        n_continents,
        continent_min_size: min_size,
        h0_matches_mst,
        h0_deaths: deaths,
        cut_scale: cut,
        component,
        n_components,
        fine_scale: fine,
        supernodes: s,
        community,
        n_communities,
        fiedler_value: fiedler,
    })
}

/// H1 (and total H0) persistence of a small neighbourhood.
pub fn local_topology(points: &[Vec<f64>]) -> LocalTopology {
    if points.len() < 4 {
        return LocalTopology::default();
    }
    match persistent_homology(points, 2, 2.0 + 1e-9) {
        Ok(d) => {
            let h1: Vec<f64> = d.pairs.iter().filter(|p| p.dim == 1 && p.death.is_finite()).map(|p| p.death - p.birth).collect();
            LocalTopology {
                h1_bars: h1.len(),
                h1_total_persistence: h1.iter().sum(),
                h1_max_persistence: h1.iter().cloned().fold(0.0, f64::max),
                h0_total_persistence: d.pairs.iter().filter(|p| p.dim == 0 && p.death.is_finite()).map(|p| p.death - p.birth).sum(),
            }
        }
        Err(_) => LocalTopology::default(),
    }
}

/// Finite H0 pairs of a point cloud (a document's chunks).
pub fn h0_diagram(points: &[Vec<f64>]) -> Vec<(f64, f64)> {
    if points.len() < 2 {
        return Vec::new();
    }
    persistent_homology(points, 1, 2.0 + 1e-9)
        .map(|d| d.pairs.iter().filter(|p| p.dim == 0 && p.death.is_finite()).map(|p| (p.birth, p.death)).collect())
        .unwrap_or_default()
}

pub fn bottleneck(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let conv = |v: &[(f64, f64)]| v.iter().map(|&(birth, death)| PersistencePair { dim: 0, birth, death }).collect::<Vec<_>>();
    bottleneck_distance(&conv(a), &conv(b)).unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(cx: f64, cy: f64, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut r = crate::linalg::Rng::new(seed);
        (0..n)
            .map(|_| {
                let v = vec![cx + 0.02 * r.gauss() as f64, cy + 0.02 * r.gauss() as f64, 1.0];
                let nn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.into_iter().map(|x| x / nn).collect()
            })
            .collect()
    }

    #[test]
    fn two_blobs_give_two_components() {
        let mut pts = blob(0.0, 0.0, 12, 1);
        pts.extend(blob(1.5, 1.5, 12, 2));
        let t = corpus_topology(&pts).expect("topology");
        assert_eq!(t.n_components, 2, "cut {}", t.cut_scale);
        assert_ne!(t.component[0], t.component[20]);
        assert_eq!(t.n_components, 1 + t.h0_deaths.iter().filter(|&&d| d > t.cut_scale).count());
        assert!(t.h0_matches_mst, "optimiz-rs H0 deaths must equal the MST edge lengths");
        assert_eq!(t.n_continents, 2);
    }

    #[test]
    fn circle_neighbourhood_has_a_loop() {
        let pts: Vec<Vec<f64>> = (0..12)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / 12.0;
                vec![a.cos(), a.sin()]
            })
            .collect();
        let l = local_topology(&pts);
        assert!(l.h1_bars >= 1 && l.h1_max_persistence > 0.1, "{l:?}");
    }
}
