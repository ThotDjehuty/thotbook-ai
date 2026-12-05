//! Extractive summary chosen to minimise reconstruction loss.
//!
//! Every prose sentence of the document becomes a unit vector `z_i` in the
//! concept space. We pick at most `m` sentences `S` greedily so that the
//! residual `Σ_i ||z_i − P_S z_i||²` (projection onto their span) is smallest:
//! at each step the sentence whose residual direction explains the most
//! remaining energy is added (a column-subset-selection greedy, i.e. pivoted
//! Gram–Schmidt). The reported loss is the residual energy over the total; the
//! "lead" loss is the same quantity for the first `m` sentences, as a
//! baseline.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::linalg::{dot, normalize};
use crate::model::Model;
use crate::store::even_sample;
use crate::text;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Summary {
    pub sentences: Vec<String>,
    /// Byte offsets of the chosen sentences in the document text.
    pub offsets: Vec<usize>,
    pub reconstruction_loss: f32,
    pub lead_baseline_loss: f32,
    pub candidates: usize,
}

const MAX_CANDIDATES: usize = 900;

pub fn summarize(model: &Model, body: &str, m: usize) -> Summary {
    let spans = even_sample(&text::sentences(body), MAX_CANDIDATES);
    let k = model.k();
    let mut z: Vec<Vec<f32>> = Vec::with_capacity(spans.len());
    let mut keep: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(s, e) in &spans {
        let mut v = model.project(&model.tfidf(&body[s..e]));
        if v.iter().map(|x| x * x).sum::<f32>() < 1e-8 {
            continue;
        }
        normalize(&mut v);
        z.push(v);
        keep.push((s, e));
    }
    let n = z.len();
    if n == 0 {
        return Summary::default();
    }
    let total = n as f32;
    let lead: Vec<usize> = (0..m.min(n)).collect();
    let lead_loss = residual_after(&z, &lead, k) / total;

    let mut r = z.clone();
    let mut chosen: Vec<usize> = Vec::new();
    for _ in 0..m.min(n) {
        let best = (0..n)
            .into_par_iter()
            .filter(|j| !chosen.contains(j))
            .map(|j| {
                let nj = dot(&r[j], &r[j]);
                if nj < 1e-6 {
                    return (j, 0.0f32);
                }
                let g: f32 = r.iter().map(|ri| {
                    let d = dot(ri, &r[j]);
                    d * d
                }).sum::<f32>() / nj;
                (j, g)
            })
            .reduce(|| (usize::MAX, -1.0), |a, b| if b.1 > a.1 { b } else { a });
        if best.0 == usize::MAX || best.1 <= 1e-6 {
            break;
        }
        let mut u = r[best.0].clone();
        normalize(&mut u);
        r.par_iter_mut().for_each(|ri| {
            let d = dot(ri, &u);
            ri.iter_mut().zip(&u).for_each(|(a, b)| *a -= d * b);
        });
        chosen.push(best.0);
    }
    let residual: f32 = r.iter().map(|ri| dot(ri, ri)).sum();
    chosen.sort_unstable();
    Summary {
        sentences: chosen.iter().map(|&i| body[keep[i].0..keep[i].1].replace('\n', " ")).collect(),
        offsets: chosen.iter().map(|&i| keep[i].0).collect(),
        reconstruction_loss: residual / total,
        lead_baseline_loss: lead_loss,
        candidates: n,
    }
}

fn residual_after(z: &[Vec<f32>], sel: &[usize], _k: usize) -> f32 {
    let mut basis: Vec<Vec<f32>> = Vec::new();
    for &j in sel {
        let mut v = z[j].clone();
        for b in &basis {
            let d = dot(&v, b);
            v.iter_mut().zip(b).for_each(|(a, c)| *a -= d * c);
        }
        if dot(&v, &v) > 1e-8 {
            normalize(&mut v);
            basis.push(v);
        }
    }
    z.iter()
        .map(|zi| {
            let proj: f32 = basis.iter().map(|b| dot(zi, b).powi(2)).sum();
            (dot(zi, zi) - proj).max(0.0)
        })
        .sum()
}
