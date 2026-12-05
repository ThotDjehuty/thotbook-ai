//! On-disk state: the document registry, the extracted-text cache and the
//! retrieval index.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{io_err, write_atomic, Error, Paths, Result};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DocRecord {
    /// SHA-256 of the file bytes.
    pub id: String,
    pub path: String,
    pub rel: String,
    pub project: String,
    pub kind: String,
    pub title: String,
    #[serde(default)]
    pub arxiv_id: Option<String>,
    pub mtime: i64,
    pub bytes: u64,
    pub n_chars: usize,
    pub slug: String,
    /// Workspace-relative folder of the learnt outputs.
    pub out_dir: String,
    /// `ok`, `empty`, or `error: …`.
    pub status: String,
    /// Other paths with the same bytes.
    #[serde(default)]
    pub aliases: Vec<String>,
    pub learned_at: String,
    /// Excluded from the shared ThotBook wiki by its own rule (tag `uap` or
    /// war-gov sources): learnt, but its folder stays in the private state dir.
    #[serde(default)]
    pub restricted: bool,
    /// `public` (published elsewhere, or declared public), `private` (the
    /// researcher's own unpublished material — the default) or `restricted`.
    /// Only `public` documents may reach a remote audience or shared weights.
    #[serde(default)]
    pub visibility: String,
}

impl DocRecord {
    pub fn ok(&self) -> bool {
        self.status == "ok"
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Registry {
    pub docs: Vec<DocRecord>,
}

impl Registry {
    pub fn load(paths: &Paths) -> Result<Registry> {
        let p = paths.registry_path();
        if !p.exists() {
            return Ok(Registry::default());
        }
        let bytes = std::fs::read(&p).map_err(io_err(&p))?;
        serde_json::from_slice(&bytes).map_err(|e| Error::Json(format!("{}: {e}", p.display())))
    }

    pub fn save(&self, paths: &Paths) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| Error::Json(e.to_string()))?;
        write_atomic(&paths.registry_path(), &bytes)
    }

    pub fn by_path(&self) -> HashMap<String, usize> {
        let mut m = HashMap::new();
        for (i, d) in self.docs.iter().enumerate() {
            m.insert(d.path.clone(), i);
            for a in &d.aliases {
                m.insert(a.clone(), i);
            }
        }
        m
    }

    pub fn by_id(&self) -> HashMap<String, usize> {
        self.docs.iter().enumerate().map(|(i, d)| (d.id.clone(), i)).collect()
    }

    pub fn learnt(&self) -> impl Iterator<Item = &DocRecord> {
        self.docs.iter().filter(|d| d.ok())
    }
}

pub fn text_path(paths: &Paths, id: &str) -> PathBuf {
    paths.text_dir().join(format!("{id}.txt"))
}

pub fn read_text(paths: &Paths, id: &str) -> Result<String> {
    let p = text_path(paths, id);
    std::fs::read_to_string(&p).map_err(io_err(&p))
}

/// What the retriever needs about a document.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DocMeta {
    pub id: String,
    pub title: String,
    pub project: String,
    pub rel: String,
    pub out_dir: String,
    pub slug: String,
    #[serde(default)]
    pub arxiv_id: Option<String>,
    pub summary: String,
    pub concepts: Vec<String>,
    #[serde(default)]
    pub related: Vec<String>,
    #[serde(default)]
    pub visibility: String,
}

/// A chunk: byte range of the cached text of document `doc`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ChunkRef {
    pub doc: u32,
    pub start: u32,
    pub end: u32,
}

pub fn save_index(
    dir: &Path,
    docs: &[DocMeta],
    doc_emb: &[f32],
    chunks: &[ChunkRef],
    chunk_emb: &[f32],
) -> Result<()> {
    let j = serde_json::to_vec(docs).map_err(|e| Error::Json(e.to_string()))?;
    write_atomic(&dir.join("docs.json"), &j)?;
    crate::model::write_f32(&dir.join("doc_emb.f32"), doc_emb)?;
    let j = serde_json::to_vec(chunks).map_err(|e| Error::Json(e.to_string()))?;
    write_atomic(&dir.join("chunks.json"), &j)?;
    crate::model::write_f32(&dir.join("chunk_emb.f32"), chunk_emb)?;
    // Written last: readers reload when this stamp changes.
    write_atomic(&dir.join("stamp"), crate::now_iso().as_bytes())
}

/// Chunk a text into ~`target`-byte pieces cut at paragraph or sentence ends.
pub fn chunk_spans(text: &str, target: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        let mut end = (start + target).min(bytes.len());
        if end < bytes.len() {
            // look ahead up to 40% for a paragraph break, else a sentence end
            let window_end = (start + target + target * 2 / 5).min(bytes.len());
            let win = &text[floor_boundary(text, end)..floor_boundary(text, window_end)];
            if let Some(p) = win.find("\n\n") {
                end = floor_boundary(text, end) + p + 2;
            } else if let Some(p) = win.find(". ") {
                end = floor_boundary(text, end) + p + 2;
            } else {
                end = floor_boundary(text, window_end);
            }
        }
        let end = floor_boundary(text, end).max(start + 1).min(bytes.len());
        let end = floor_boundary(text, end);
        if end <= start {
            break;
        }
        if text[start..end].trim().len() > 80 {
            spans.push((start, end));
        }
        start = end;
    }
    spans
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Keep at most `max` items, evenly spaced, preserving order.
pub fn even_sample<T: Clone>(v: &[T], max: usize) -> Vec<T> {
    if v.len() <= max {
        return v.to_vec();
    }
    (0..max).map(|i| v[i * v.len() / max].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_text_on_boundaries() {
        let para = "The Chern–Simons term gives the photon a topological mass. ".repeat(40);
        let text = format!("{para}\n\n{para}\n\n{para}");
        let spans = chunk_spans(&text, 1000);
        assert!(spans.len() >= 3);
        for (s, e) in &spans {
            assert!(text.is_char_boundary(*s) && text.is_char_boundary(*e));
        }
    }

    #[test]
    fn even_sample_keeps_bounds() {
        let v: Vec<u32> = (0..100).collect();
        let s = even_sample(&v, 10);
        assert_eq!(s.len(), 10);
        assert_eq!(s[0], 0);
    }
}
