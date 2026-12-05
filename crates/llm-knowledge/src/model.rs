//! The learnt concept space.
//!
//! Chunks become sublinear tf-idf vectors over a vocabulary of unigrams and
//! bigrams. A randomised SVD (Halko–Martinsson–Tropp, two power iterations)
//! gives the rank-`k` right singular basis `V` — the subspace that minimises
//! the squared reconstruction error `Σ_c ||x_c − x_c V Vᵀ||²` over all
//! chunks. A document is then the mean of its chunk coordinates `x_c V`, and
//! its *reconstruction loss* is `1 − ||x_c V||²` averaged over its chunks
//! (every `x_c` has unit norm, so the loss is the fraction of the chunk the
//! concept space cannot express).
//!
//! Re-fitting is a handful of sparse × thin products plus one `(k+10)²`
//! eigen-problem, so it runs in seconds on a laptop CPU; between re-fits new
//! documents are folded in with the existing `V`.

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::linalg::{orthonormalize_columns, sym_eig, Rng};
use crate::{io_err, text, write_atomic, Error, Result};

/// A sparse, L2-normalised tf-idf vector, indices ascending.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SparseVec {
    pub idx: Vec<u32>,
    pub val: Vec<f32>,
}

impl SparseVec {
    pub fn nnz(&self) -> usize {
        self.idx.len()
    }
}

/// One latent concept axis, labelled by its heaviest terms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Axis {
    pub index: usize,
    pub singular_value: f32,
    pub label: String,
    pub top_terms: Vec<String>,
    pub negative_terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    pub terms: Vec<String>,
    pub idf: Vec<f32>,
    pub k: usize,
    pub sigma: Vec<f32>,
    pub axes: Vec<Axis>,
    pub fitted_at: String,
    pub n_docs: usize,
    pub n_chunks: usize,
    /// Share of the chunk matrix energy the k axes reproduce (1 − mean loss).
    pub explained_energy: f32,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub meta: ModelMeta,
    pub index: HashMap<String, u32>,
    /// `V`, row-major `terms × k`.
    pub v: Vec<f32>,
}

/// Vocabulary limits.
pub const MAX_UNIGRAMS: usize = 20_000;
pub const MAX_BIGRAMS: usize = 14_000;
/// Only the beginning of very long documents counts towards document
/// frequency, so one 600-page book cannot dominate the vocabulary.
const DF_PREFIX_CHARS: usize = 150_000;

/// Document frequencies of terms over `docs` (each a full text).
pub fn document_frequencies<'a>(docs: impl IntoParallelIterator<Item = &'a str>) -> (HashMap<String, u32>, usize) {
    let sets: Vec<Vec<String>> = docs
        .into_par_iter()
        .map(|t| {
            let mut end = t.len().min(DF_PREFIX_CHARS);
            while !t.is_char_boundary(end) {
                end -= 1;
            }
            let mut uniq: Vec<String> = text::terms(&t[..end]);
            uniq.sort_unstable();
            uniq.dedup();
            uniq
        })
        .collect();
    let n = sets.len();
    let mut df: HashMap<String, u32> = HashMap::new();
    for s in sets {
        for t in s {
            *df.entry(t).or_insert(0) += 1;
        }
    }
    (df, n)
}

/// Pick the vocabulary from document frequencies.
pub fn build_vocab(df: &HashMap<String, u32>, n_docs: usize) -> (Vec<String>, Vec<f32>) {
    let n = n_docs.max(1) as f32;
    let max_uni = ((0.4 * n) as u32).max(3);
    let max_bi = ((0.3 * n) as u32).max(3);
    let mut uni: Vec<(&String, u32)> = df
        .iter()
        .filter(|(t, &d)| !t.contains(' ') && d >= 2 && d <= max_uni)
        .map(|(t, &d)| (t, d))
        .collect();
    let mut bi: Vec<(&String, u32)> = df
        .iter()
        .filter(|(t, &d)| t.contains(' ') && d >= 3 && d <= max_bi)
        .map(|(t, &d)| (t, d))
        .collect();
    let by_df = |a: &(&String, u32), b: &(&String, u32)| b.1.cmp(&a.1).then(a.0.cmp(b.0));
    uni.sort_by(by_df);
    bi.sort_by(by_df);
    uni.truncate(MAX_UNIGRAMS);
    bi.truncate(MAX_BIGRAMS);
    let mut terms: Vec<(String, u32)> = uni
        .into_iter()
        .chain(bi)
        .map(|(t, d)| (t.clone(), d))
        .collect();
    terms.sort_by(|a, b| a.0.cmp(&b.0));
    let idf = terms
        .iter()
        .map(|(_, d)| ((n + 1.0) / (*d as f32 + 1.0)).ln() + 1.0)
        .collect();
    (terms.into_iter().map(|(t, _)| t).collect(), idf)
}

/// Sublinear tf-idf of `text` over a vocabulary, L2-normalised.
pub fn tfidf(index: &HashMap<String, u32>, idf: &[f32], text_in: &str) -> SparseVec {
    let mut counts: HashMap<u32, f32> = HashMap::new();
    for t in text::terms(text_in) {
        if let Some(&i) = index.get(&t) {
            *counts.entry(i).or_insert(0.0) += 1.0;
        }
    }
    let mut pairs: Vec<(u32, f32)> = counts
        .into_iter()
        .map(|(i, c)| (i, (1.0 + c.ln()) * idf[i as usize]))
        .collect();
    pairs.sort_by_key(|p| p.0);
    let n: f32 = pairs.iter().map(|p| p.1 * p.1).sum::<f32>().sqrt();
    if n > 0.0 {
        pairs.iter_mut().for_each(|p| p.1 /= n);
    }
    SparseVec {
        idx: pairs.iter().map(|p| p.0).collect(),
        val: pairs.iter().map(|p| p.1).collect(),
    }
}

impl Model {
    pub fn k(&self) -> usize {
        self.meta.k
    }

    pub fn tfidf(&self, text_in: &str) -> SparseVec {
        tfidf(&self.index, &self.meta.idf, text_in)
    }

    /// Coordinates `x V` (not normalised; for a unit `x`, `||xV||² ≤ 1` is the
    /// share of `x` the concept space reproduces).
    pub fn project(&self, x: &SparseVec) -> Vec<f32> {
        let k = self.meta.k;
        let mut z = vec![0.0f32; k];
        for (&i, &w) in x.idx.iter().zip(&x.val) {
            let row = &self.v[i as usize * k..(i as usize + 1) * k];
            z.iter_mut().zip(row).for_each(|(a, b)| *a += w * b);
        }
        z
    }

    /// Row `t` of `V`: the term's position in concept space.
    pub fn term_vector(&self, t: u32) -> &[f32] {
        let k = self.meta.k;
        &self.v[t as usize * k..(t as usize + 1) * k]
    }

    /// Fit the concept space from chunk vectors.
    pub fn fit(
        terms: Vec<String>,
        idf: Vec<f32>,
        chunks: &[SparseVec],
        k_wanted: usize,
        n_docs: usize,
        seed: u64,
    ) -> Result<Model> {
        let nv = terms.len();
        let m = chunks.len();
        if nv < 8 || m < 8 {
            return Err(Error::Model(format!(
                "not enough material to fit: {m} chunks, {nv} terms"
            )));
        }
        let k = k_wanted.min(m - 1).min(nv - 1);
        let l = (k + 10).min(nv).min(m);
        let mut rng = Rng::new(seed);

        // Ω: m × l Gaussian test matrix, row-major.
        let omega: Vec<f32> = (0..m * l).map(|_| rng.gauss()).collect();
        // Y = Xᵀ Ω (nv × l)
        let mut y = xt_times(chunks, &omega, nv, l);
        orthonormalize_columns(&mut y, nv, l);
        for _ in 0..2 {
            let z = x_times(chunks, &y, l); // m × l
            y = xt_times(chunks, &z, nv, l);
            orthonormalize_columns(&mut y, nv, l);
        }
        // B = X Q (m × l); C = Bᵀ B (l × l)
        let b = x_times(chunks, &y, l);
        let mut c = vec![0.0f64; l * l];
        for r in 0..m {
            let row = &b[r * l..(r + 1) * l];
            for i in 0..l {
                let bi = row[i] as f64;
                if bi == 0.0 {
                    continue;
                }
                for j in i..l {
                    c[i * l + j] += bi * row[j] as f64;
                }
            }
        }
        for i in 0..l {
            for j in 0..i {
                c[i * l + j] = c[j * l + i];
            }
        }
        let (vals, vecs) = sym_eig(&c, l);
        // V = Q W[:, :k]
        let mut v = vec![0.0f32; nv * k];
        v.par_chunks_mut(k).enumerate().for_each(|(t, out)| {
            let q = &y[t * l..(t + 1) * l];
            for j in 0..k {
                let mut s = 0.0f64;
                for i in 0..l {
                    s += q[i] as f64 * vecs[i * l + j];
                }
                out[j] = s as f32;
            }
        });
        // Sign convention: heaviest loading positive.
        for j in 0..k {
            let (mut mx, mut mn) = (0.0f32, 0.0f32);
            for t in 0..nv {
                mx = mx.max(v[t * k + j]);
                mn = mn.min(v[t * k + j]);
            }
            if -mn > mx {
                for t in 0..nv {
                    v[t * k + j] = -v[t * k + j];
                }
            }
        }
        let sigma: Vec<f32> = vals.iter().take(k).map(|&x| x.max(0.0).sqrt() as f32).collect();
        let energy: f64 = vals.iter().take(k).map(|&x| x.max(0.0)).sum();
        let total: f64 = chunks.iter().map(|c| c.val.iter().map(|&w| (w * w) as f64).sum::<f64>()).sum();

        let index: HashMap<String, u32> = terms.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let axes = label_axes(&terms, &v, &sigma, k);
        Ok(Model {
            meta: ModelMeta {
                terms,
                idf,
                k,
                sigma,
                axes,
                fitted_at: crate::now_iso(),
                n_docs,
                n_chunks: m,
                explained_energy: if total > 0.0 { (energy / total) as f32 } else { 0.0 },
                seed,
            },
            index,
            v,
        })
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        let meta = serde_json::to_vec(&self.meta).map_err(|e| Error::Json(e.to_string()))?;
        write_atomic(&dir.join("meta.json"), &meta)?;
        let mut bytes = Vec::with_capacity(self.v.len() * 4);
        for x in &self.v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        write_atomic(&dir.join("terms.f32"), &bytes)
    }

    pub fn load(dir: &Path) -> Result<Model> {
        let p = dir.join("meta.json");
        let meta: ModelMeta = serde_json::from_slice(&std::fs::read(&p).map_err(io_err(&p))?)
            .map_err(|e| Error::Json(e.to_string()))?;
        let p = dir.join("terms.f32");
        let v = read_f32(&p)?;
        if v.len() != meta.terms.len() * meta.k {
            return Err(Error::Model(format!(
                "{}: {} floats, expected {}",
                p.display(),
                v.len(),
                meta.terms.len() * meta.k
            )));
        }
        let index = meta.terms.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        Ok(Model { meta, index, v })
    }
}

pub fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).map_err(io_err(p))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn write_f32(p: &Path, v: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    write_atomic(p, &bytes)
}

/// Xᵀ M for a row-major `m × l` matrix `M`; result row-major `nv × l`.
fn xt_times(chunks: &[SparseVec], mat: &[f32], nv: usize, l: usize) -> Vec<f32> {
    let parts: Vec<Vec<f32>> = chunks
        .par_chunks(chunks.len().div_ceil(rayon::current_num_threads().max(1)).max(1))
        .enumerate()
        .map(|(block, rows)| {
            let base = block * chunks.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
            let mut acc = vec![0.0f32; nv * l];
            for (off, row) in rows.iter().enumerate() {
                let m_row = &mat[(base + off) * l..(base + off + 1) * l];
                for (&t, &w) in row.idx.iter().zip(&row.val) {
                    let dst = &mut acc[t as usize * l..(t as usize + 1) * l];
                    dst.iter_mut().zip(m_row).for_each(|(a, b)| *a += w * b);
                }
            }
            acc
        })
        .collect();
    let mut out = vec![0.0f32; nv * l];
    for p in parts {
        out.iter_mut().zip(p).for_each(|(a, b)| *a += b);
    }
    out
}

/// X Q for a row-major `nv × l` matrix `Q`; result row-major `m × l`.
fn x_times(chunks: &[SparseVec], q: &[f32], l: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; chunks.len() * l];
    out.par_chunks_mut(l).zip(chunks.par_iter()).for_each(|(dst, row)| {
        for (&t, &w) in row.idx.iter().zip(&row.val) {
            let src = &q[t as usize * l..(t as usize + 1) * l];
            dst.iter_mut().zip(src).for_each(|(a, b)| *a += w * b);
        }
    });
    out
}

fn label_axes(terms: &[String], v: &[f32], sigma: &[f32], k: usize) -> Vec<Axis> {
    (0..k)
        .map(|j| {
            let mut col: Vec<(usize, f32)> = (0..terms.len()).map(|t| (t, v[t * k + j])).collect();
            col.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<String> = col.iter().take(10).map(|(t, _)| terms[*t].clone()).collect();
            let neg: Vec<String> = col.iter().rev().take(6).filter(|(_, w)| *w < 0.0).map(|(t, _)| terms[*t].clone()).collect();
            Axis {
                index: j,
                singular_value: sigma[j],
                label: top.iter().take(3).cloned().collect::<Vec<_>>().join(" · "),
                top_terms: top,
                negative_terms: neg,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<&'static str> {
        vec![
            "chern simons gauge theory anyons topological mass photon",
            "chern simons vortices abelian higgs model topological solitons",
            "gauge theory yang mills confinement mass gap lattice",
            "portfolio optimisation mean variance risk aversion utility",
            "portfolio risk cvar optimisation convex duality utility",
            "mean reversion ornstein uhlenbeck spread trading risk",
            "anyons fractional statistics quantum hall effect topological",
            "persistent homology vietoris rips filtration topological data",
            "bottleneck distance persistence diagram homology data",
            "lattice gauge theory monte carlo confinement",
        ]
    }

    #[test]
    fn fit_separates_topics_and_reports_energy() {
        let docs = corpus();
        let (df, n) = document_frequencies(docs.clone());
        let (terms, idf) = build_vocab(&df, n);
        let index: HashMap<String, u32> = terms.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let chunks: Vec<SparseVec> = docs.iter().map(|d| tfidf(&index, &idf, d)).collect();
        let m = Model::fit(terms, idf, &chunks, 4, n, 7).expect("fit");
        assert!(m.meta.explained_energy > 0.3 && m.meta.explained_energy <= 1.0001);
        let e = |s: &str| {
            let mut z = m.project(&m.tfidf(s));
            crate::linalg::normalize(&mut z);
            z
        };
        let physics = e("chern simons gauge theory topological");
        let finance = e("portfolio risk optimisation utility");
        let physics2 = e("anyons topological chern simons");
        assert!(crate::linalg::dot(&physics, &physics2) > crate::linalg::dot(&physics, &finance));
        // V has orthonormal columns.
        let k = m.k();
        for a in 0..k {
            let d: f32 = (0..m.meta.terms.len()).map(|t| m.v[t * k + a] * m.v[t * k + a]).sum();
            assert!((d - 1.0).abs() < 1e-3);
        }
    }
}
