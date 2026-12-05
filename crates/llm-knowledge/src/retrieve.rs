//! Retrieval over the learnt index: concept-space cosine on chunks, blended
//! with lexical overlap, title and arXiv-id matches. Used by the CLI, the MCP
//! tools and `llm-serve` (prompt augmentation), so it has no heavy deps.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::linalg::{dot, normalize};
use crate::model::{read_f32, Model};
use crate::store::{ChunkRef, DocMeta};
use crate::{io_err, text, Error, Paths, Result};

pub struct KnowledgeIndex {
    pub model: Model,
    pub docs: Vec<DocMeta>,
    pub doc_emb: Vec<f32>,
    pub chunks: Vec<ChunkRef>,
    pub chunk_emb: Vec<f32>,
    text_dir: PathBuf,
    stamp: String,
    index_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct Excerpt {
    pub text: String,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub score: f32,
    pub doc: DocMeta,
    pub excerpts: Vec<Excerpt>,
}

impl KnowledgeIndex {
    pub fn load(paths: &Paths) -> Result<KnowledgeIndex> {
        Self::load_dir(&paths.state_dir)
    }

    /// Load from a state directory (`…/data/knowledge`).
    pub fn load_dir(state_dir: &Path) -> Result<KnowledgeIndex> {
        let model = Model::load(&state_dir.join("model"))?;
        let dir = state_dir.join("index");
        let p = dir.join("docs.json");
        let docs: Vec<DocMeta> = serde_json::from_slice(&std::fs::read(&p).map_err(io_err(&p))?)
            .map_err(|e| Error::Json(e.to_string()))?;
        let p = dir.join("chunks.json");
        let chunks: Vec<ChunkRef> = serde_json::from_slice(&std::fs::read(&p).map_err(io_err(&p))?)
            .map_err(|e| Error::Json(e.to_string()))?;
        let doc_emb = read_f32(&dir.join("doc_emb.f32"))?;
        let chunk_emb = read_f32(&dir.join("chunk_emb.f32"))?;
        let k = model.k();
        if doc_emb.len() != docs.len() * k || chunk_emb.len() != chunks.len() * k {
            return Err(Error::Model("index and model disagree on dimensions: run `thotbook-know retrain`".into()));
        }
        let stamp = std::fs::read_to_string(dir.join("stamp")).unwrap_or_default();
        Ok(KnowledgeIndex {
            model,
            docs,
            doc_emb,
            chunks,
            chunk_emb,
            text_dir: state_dir.join("text"),
            stamp,
            index_dir: dir,
        })
    }

    /// True when the pipeline has rewritten the index since this load.
    pub fn is_stale(&self) -> bool {
        std::fs::read_to_string(self.index_dir.join("stamp")).unwrap_or_default() != self.stamp
    }

    pub fn embed_query(&self, q: &str) -> Option<Vec<f32>> {
        let mut z = self.model.project(&self.model.tfidf(q));
        if z.iter().all(|x| *x == 0.0) {
            return None;
        }
        normalize(&mut z);
        Some(z)
    }

    fn doc_text(&self, cache: &mut HashMap<u32, String>, doc: u32) -> String {
        cache
            .entry(doc)
            .or_insert_with(|| {
                let id = &self.docs[doc as usize].id;
                std::fs::read_to_string(self.text_dir.join(format!("{id}.txt"))).unwrap_or_default()
            })
            .clone()
    }

    fn chunk_text(&self, cache: &mut HashMap<u32, String>, c: &ChunkRef) -> String {
        let t = self.doc_text(cache, c.doc);
        let (s, e) = (c.start as usize, (c.end as usize).min(t.len()));
        if s < e && t.is_char_boundary(s) && t.is_char_boundary(e) {
            t[s..e].to_string()
        } else {
            String::new()
        }
    }

    /// The `top_docs` best documents for `query`, each with up to two excerpts.
    pub fn search(&self, query: &str, top_docs: usize) -> Vec<Hit> {
        let k = self.model.k();
        let qtok: HashSet<String> = text::tokens(query).into_iter().collect();
        let qz = self.embed_query(query);
        let ids = arxiv_like(query);

        // Candidate chunks by concept-space cosine.
        let mut scored: Vec<(usize, f32)> = match &qz {
            Some(z) => (0..self.chunks.len())
                .map(|i| (i, dot(z, &self.chunk_emb[i * k..(i + 1) * k])))
                .collect(),
            None => Vec::new(),
        };
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(300);

        let mut cache: HashMap<u32, String> = HashMap::new();
        let mut per_doc: HashMap<u32, Vec<(f32, String)>> = HashMap::new();
        for (ci, cos) in scored {
            let c = self.chunks[ci];
            let t = self.chunk_text(&mut cache, &c);
            let ct: HashSet<String> = text::tokens(&t).into_iter().collect();
            let lex = if qtok.is_empty() { 0.0 } else { qtok.intersection(&ct).count() as f32 / qtok.len() as f32 };
            per_doc.entry(c.doc).or_default().push((0.75 * cos + 0.25 * lex, t));
        }

        let mut hits: Vec<Hit> = Vec::new();
        for (d, meta) in self.docs.iter().enumerate() {
            let title_tok: HashSet<String> = text::tokens(&format!("{} {}", meta.title, meta.slug)).into_iter().collect();
            let title_overlap = if qtok.is_empty() { 0.0 } else { qtok.intersection(&title_tok).count() as f32 / qtok.len() as f32 };
            let id_match = meta
                .arxiv_id
                .as_deref()
                .map(|a| ids.iter().any(|q| a.contains(q.as_str())))
                .unwrap_or(false)
                || ids.iter().any(|q| meta.slug.contains(q.as_str()) || meta.rel.contains(q.as_str()));
            let doc_cos = qz.as_ref().map(|z| dot(z, &self.doc_emb[d * k..(d + 1) * k])).unwrap_or(0.0);
            let mut chunks = per_doc.remove(&(d as u32)).unwrap_or_default();
            chunks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let best = chunks.first().map(|c| c.0).unwrap_or(0.0);
            let score = best + 0.3 * doc_cos + 0.35 * title_overlap + if id_match { 2.0 } else { 0.0 };
            if score <= 0.05 {
                continue;
            }
            let excerpts = chunks
                .into_iter()
                .take(2)
                .map(|(s, t)| Excerpt { text: clip(&t, 700), score: s })
                .collect();
            hits.push(Hit { score, doc: meta.clone(), excerpts });
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(top_docs);
        hits
    }

    /// A compact context block for prompt augmentation (local audience).
    pub fn context_for(&self, query: &str, top_docs: usize, max_chars: usize) -> String {
        context_from_hits(&self.search(query, top_docs), max_chars)
    }
}

/// Context block from (possibly egress-filtered) hits.
pub fn context_from_hits(hits: &[Hit], max_chars: usize) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "Knowledge learnt by thotbook-ai from your corpus (cite the titles; say when the answer is not in it):\n",
    );
    for (i, h) in hits.iter().enumerate() {
        let d = &h.doc;
        s.push_str(&format!("\n[{}] {}", i + 1, d.title));
        if let Some(a) = &d.arxiv_id {
            s.push_str(&format!(" (arXiv:{a})"));
        }
        s.push_str(&format!("\n  file: {}\n  learnt summary: {}\n", d.rel, clip(&d.summary, 900)));
        if !d.concepts.is_empty() {
            s.push_str(&format!("  key concepts: {}\n", d.concepts.iter().take(10).cloned().collect::<Vec<_>>().join(", ")));
        }
        if let Some(e) = h.excerpts.first() {
            s.push_str(&format!("  excerpt: {}\n", clip(&e.text, 500)));
        }
        if s.len() > max_chars {
            break;
        }
    }
    clip(&s, max_chars)
}

/// arXiv-looking tokens in a query: `9902115`, `hep-th/9902115`, `2405.02709`.
pub fn arxiv_like(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    for w in q.split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')') {
        let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '/');
        let digits = w.chars().filter(|c| c.is_ascii_digit()).count();
        if digits >= 7 {
            let core = w.rsplit('/').next().unwrap_or(w);
            let core = core.trim_start_matches("arXiv:").trim_start_matches("arxiv:");
            let core = core.split('v').next().unwrap_or(core);
            out.push(core.to_string());
        }
    }
    out
}

pub fn clip(s: &str, max: usize) -> String {
    let s = s.trim();
    if s.len() <= max {
        return s.replace('\n', " ");
    }
    let mut e = max;
    while !s.is_char_boundary(e) {
        e -= 1;
    }
    format!("{}…", s[..e].replace('\n', " "))
}

#[cfg(test)]
mod tests {
    #[test]
    fn arxiv_ids() {
        assert_eq!(super::arxiv_like("what is hep-th/9902115v1 about?"), vec!["9902115"]);
        assert_eq!(super::arxiv_like("paper 2405.02709"), vec!["2405.02709"]);
        assert!(super::arxiv_like("chern simons").is_empty());
    }
}
