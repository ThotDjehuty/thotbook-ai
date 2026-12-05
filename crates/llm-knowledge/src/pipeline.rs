//! Orchestration: discover → extract (cached by content hash) → fit the
//! concept space → analyse every document → write thot-fs/wiki outputs,
//! lakehouse tables, SFT shards and the retrieval index.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::config::{SourceRoot, OUT_DIR_NAME};
use crate::equations::{self, Equation};
use crate::extract;
use crate::linalg::{dot, normalize};
use crate::model::{self, Model, SparseVec};
use crate::references::{self, Reference};
use crate::store::{self, ChunkRef, DocMeta, DocRecord, Registry};
use crate::summary::{self, Summary};
use crate::tda::{self, CorpusTopology, LocalTopology};
use crate::{io_err, text, write_atomic, Error, Paths, Result};

#[derive(Debug, Clone)]
pub struct Options {
    pub k: usize,
    pub summary_sentences: usize,
    pub max_equations: usize,
    pub arxiv_source: bool,
    pub jobs: usize,
    pub timeout: Duration,
    pub lakehouse: bool,
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            k: 128,
            summary_sentences: 7,
            max_equations: 24,
            arxiv_source: true,
            jobs: 6,
            timeout: Duration::from_secs(180),
            lakehouse: true,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: PathBuf,
    pub project: String,
    /// Directory of the file relative to its root: the output folder mirrors it.
    pub sub: PathBuf,
    pub mtime: i64,
    pub size: u64,
}

const SKIP_DIRS: &[&str] = &[OUT_DIR_NAME, "node_modules", "target", "__pycache__", ".ipynb_checkpoints", ".git", ".obsidian"];

fn skip_component(c: &str) -> bool {
    c.starts_with('.') || SKIP_DIRS.contains(&c)
}

fn file_source(path: &Path, project: &str, sub: PathBuf) -> Option<SourceFile> {
    let kind = extract::classify(path)?;
    let md = std::fs::metadata(path).ok()?;
    let cap: u64 = if kind == "pdf" { 250 << 20 } else { 30 << 20 };
    if md.len() < 200 || md.len() > cap {
        return None;
    }
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Some(SourceFile { path: path.to_path_buf(), project: project.to_string(), sub, mtime, size: md.len() })
}

/// Every learnable file under the roots, plus the files the ThotBook wiki
/// indexes, newest first (a backfill learns recent material first).
pub fn discover(paths: &Paths, roots: &[SourceRoot], wiki_index: Option<&Path>) -> Vec<SourceFile> {
    let mut out: Vec<SourceFile> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for root in roots {
        if !root.path.is_dir() {
            continue;
        }
        let walker = WalkDir::new(&root.path).into_iter().filter_entry(|e| {
            e.depth() == 0 || !e.file_name().to_str().map(skip_component).unwrap_or(true)
        });
        for e in walker.filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
            let p = e.path();
            let sub = p.parent().and_then(|d| d.strip_prefix(&root.path).ok()).map(Path::to_path_buf).unwrap_or_default();
            if let Some(f) = file_source(p, &root.project, sub) {
                if seen.insert(f.path.clone()) {
                    out.push(f);
                }
            }
        }
    }
    if let Some(idx) = wiki_index {
        for f in wiki_sources(paths, idx) {
            if seen.insert(f.path.clone()) {
                out.push(f);
            }
        }
    }
    out.sort_by(|a, b| b.mtime.cmp(&a.mtime).then(a.path.cmp(&b.path)));
    out
}

/// Source files of the pages in a copy of the wiki's `wiki-index.json`
/// (`/sources/...` paths map to the workspace).
pub fn wiki_sources(paths: &Paths, idx: &Path) -> Vec<SourceFile> {
    let Ok(bytes) = std::fs::read(idx) else { return Vec::new() };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return Vec::new() };
    let mut out = Vec::new();
    for page in v["pages"].as_array().into_iter().flatten() {
        let Some(sp) = page["source_path"].as_str() else { continue };
        let Some(rel) = sp.strip_prefix("/sources/") else { continue };
        let p = paths.workspace.join(rel);
        if rel.split('/').any(skip_component) || !p.is_file() {
            continue;
        }
        let project = format!("wiki-{}", page["project"].as_str().unwrap_or("misc"));
        let sub = Path::new(rel).parent().map(Path::to_path_buf).unwrap_or_default();
        if let Some(f) = file_source(&p, &project, sub) {
            out.push(f);
        }
    }
    out
}

/// A file given by path, tagged with the root it lives under.
pub fn source_for(paths: &Paths, p: &Path) -> Option<SourceFile> {
    let p = std::fs::canonicalize(p).ok()?;
    let md = std::fs::metadata(&p).ok()?;
    let roots = paths.roots();
    let (project, sub) = roots
        .iter()
        .find_map(|r| p.strip_prefix(&r.path).ok().map(|rel| (r.project.clone(), rel.parent().map(Path::to_path_buf).unwrap_or_default())))
        .unwrap_or_else(|| ("misc".into(), p.parent().and_then(|d| d.strip_prefix(&paths.workspace).ok()).map(Path::to_path_buf).unwrap_or_default()));
    Some(SourceFile {
        mtime: md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0),
        size: md.len(),
        path: p,
        project,
        sub,
    })
}

/// Files that are new, or whose size or mtime differ from what was learnt.
pub fn changed_files(reg: &Registry, files: Vec<SourceFile>) -> Vec<SourceFile> {
    let by_path = reg.by_path();
    files
        .into_iter()
        .filter(|f| match by_path.get(&f.path.to_string_lossy().to_string()) {
            Some(&i) => reg.docs[i].mtime != f.mtime || reg.docs[i].bytes != f.size,
            None => true,
        })
        .collect()
}

/// Re-fit when `threshold` documents were folded in since the last fit (or
/// there is no model yet). Counted from the registry, so it survives
/// one-shot runs (`watch --once` from launchd).
pub fn needs_refit(paths: &Paths, reg: &Registry, incoming: usize, threshold: usize) -> bool {
    match Model::load(&paths.model_dir()) {
        Ok(m) => reg.learnt().count() + incoming >= m.meta.n_docs + threshold,
        Err(_) => true,
    }
}

/// Who may learn of a document (membership-inference defence: what is not
/// public never reaches a remote audience nor the shared training set).
/// Restricted > declared (front matter / marker file) > published on arXiv >
/// open-source documentation projects (`THOTBOOK_PUBLIC_PROJECTS`) > private.
pub fn visibility_of(paths: &Paths, d: &DocRecord) -> &'static str {
    if d.restricted {
        return "restricted";
    }
    let p = Path::new(&d.path);
    if let Some(v) = extract::declared_visibility(p, &paths.workspace) {
        return v;
    }
    if d.arxiv_id.is_some() {
        return "public";
    }
    let public_projects = std::env::var("THOTBOOK_PUBLIC_PROJECTS").unwrap_or_else(|_| "wiki-optimiz-rs,wiki-pysic-rs".into());
    if public_projects.split(',').map(str::trim).any(|x| !x.is_empty() && x == d.project) {
        return "public";
    }
    "private"
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).map_err(io_err(path))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Per-document analysis cached between runs; valid while the model is.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DocAnalysis {
    pub model_fitted_at: String,
    pub summary: Summary,
    pub keyphrases: Vec<(String, f32)>,
    pub equations: Vec<Equation>,
    pub references: Vec<Reference>,
    pub chunk_h0: Vec<(f64, f64)>,
    pub reconstruction_loss: f32,
    pub n_chunks: usize,
    pub oov_ratio: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Link {
    pub to: usize,
    pub weight: f64,
    pub cosine: f64,
    pub same_component: bool,
    pub same_community: bool,
    pub bottleneck: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdjacentConcept {
    pub term: String,
    pub similarity: f32,
    pub documents: Vec<usize>,
}

/// Everything known about the corpus after an analysis pass.
pub struct Corpus {
    pub docs: Vec<DocRecord>,
    pub analysis: Vec<DocAnalysis>,
    pub doc_emb: Vec<Vec<f32>>,
    pub topology: CorpusTopology,
    pub local: Vec<LocalTopology>,
    pub links: Vec<Vec<Link>>,
    pub adjacent: Vec<Vec<AdjacentConcept>>,
    pub latent: Vec<Vec<(usize, f32)>>,
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub discovered: usize,
    pub extracted: usize,
    pub unchanged: usize,
    pub aliases: usize,
    pub failed: usize,
    pub empty: usize,
    pub learnt_docs: usize,
    pub chunks_indexed: usize,
    pub refit: bool,
    pub explained_energy: f32,
    pub k: usize,
    pub vocabulary: usize,
    pub components: usize,
    pub communities: usize,
    pub outputs_written: usize,
    pub samples_written: usize,
    pub lakehouse_version: Option<i64>,
    pub new_docs: Vec<String>,
    pub seconds: f64,
}

pub struct Pipeline {
    pub paths: Paths,
    pub opts: Options,
    /// This executable, re-invoked as `extract-one` for isolated PDF parsing.
    pub exe: PathBuf,
}

const CHUNK_BYTES: usize = 1100;
const FIT_CHUNKS_PER_DOC: usize = 200;
const INDEX_CHUNKS_PER_DOC: usize = 600;
const ANALYSIS_TEXT_CAP: usize = 2_500_000;

impl Pipeline {
    pub fn new(paths: Paths, opts: Options) -> Self {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("thotbook-know"));
        Self { paths, opts, exe }
    }

    fn log(&self, msg: impl AsRef<str>) {
        eprintln!("[knowledge] {}", msg.as_ref());
    }

    /// Extract new or changed files into the text cache and registry.
    /// Returns the ids of documents whose content is new.
    pub fn sync_files(&self, reg: &mut Registry, files: &[SourceFile], report: &mut Report) -> Result<Vec<String>> {
        report.discovered += files.len();
        let by_path = reg.by_path();
        let mut todo: Vec<&SourceFile> = Vec::new();
        for f in files {
            let key = f.path.to_string_lossy().to_string();
            match by_path.get(&key) {
                Some(&i) if reg.docs[i].mtime == f.mtime && reg.docs[i].bytes == f.size => report.unchanged += 1,
                _ => todo.push(f),
            }
        }
        if todo.is_empty() {
            return Ok(Vec::new());
        }
        self.log(format!("{} file(s) to read ({} unchanged)", todo.len(), report.unchanged));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(self.opts.jobs.max(1)).build().map_err(|e| Error::Extract(e.to_string()))?;
        let mut new_ids = Vec::new();
        for batch in todo.chunks(24) {
            let results: Vec<(SourceFile, Result<(String, extract::Extracted)>)> = pool.install(|| {
                batch
                    .par_iter()
                    .map(|f| {
                        let r = sha256_file(&f.path).and_then(|id| {
                            // Same bytes already learnt elsewhere: no need to parse.
                            if reg.docs.iter().any(|d| d.id == id) {
                                return Ok((id, extract::Extracted::default()));
                            }
                            let kind = extract::classify(&f.path).unwrap_or("txt");
                            let mut e = extract::extract(&f.path, kind, &self.exe, self.opts.timeout)?;
                            if kind == "pdf" && self.opts.arxiv_source {
                                if let Some(a) = &e.arxiv_id {
                                    if let Ok(Some(src)) = crate::llm::arxiv_source(a, &self.paths.state_dir.join("arxiv")) {
                                        e.source = Some(src);
                                    }
                                }
                            }
                            Ok((id, e))
                        });
                        ((*f).clone(), r)
                    })
                    .collect()
            });
            for (f, r) in results {
                let path_s = f.path.to_string_lossy().to_string();
                match r {
                    Ok((id, e)) => {
                        if let Some(existing) = reg.docs.iter_mut().find(|d| d.id == id) {
                            if existing.path == path_s {
                                // Touched but not changed.
                                existing.mtime = f.mtime;
                                existing.bytes = f.size;
                                report.unchanged += 1;
                            } else {
                                if !existing.aliases.contains(&path_s) {
                                    existing.aliases.push(path_s.clone());
                                }
                                report.aliases += 1;
                            }
                            continue;
                        }
                        // New content at this path: drop what the path held before.
                        reg.docs.retain(|d| d.path != path_s);
                        for d in reg.docs.iter_mut() {
                            d.aliases.retain(|a| a != &path_s);
                        }
                        let kind = extract::classify(&f.path).unwrap_or("txt").to_string();
                        let stem = f.path.file_stem().and_then(|s| s.to_str()).unwrap_or("doc").to_string();
                        let title = e.title.clone().filter(|t| t.len() >= 4).unwrap_or_else(|| stem.replace(['_', '-'], " "));
                        let mut slug = text::slugify(&stem, 48);
                        let ts = text::slugify(&title, 64);
                        if !ts.is_empty() && ts != slug && !slug.contains(&ts) {
                            slug = format!("{slug}--{ts}");
                        }
                        if slug.is_empty() {
                            slug = id[..12].to_string();
                        }
                        let out_dir = self.paths.out_root.join(&f.project).join(&f.sub).join(&slug);
                        let status = if e.text.trim().len() < 300 { "empty".to_string() } else { "ok".to_string() };
                        if status == "ok" {
                            write_atomic(&store::text_path(&self.paths, &id), e.text.as_bytes())?;
                            if let Some(src) = &e.source {
                                write_atomic(&self.paths.state_dir.join("source").join(format!("{id}.src")), src.as_bytes())?;
                            }
                            report.extracted += 1;
                            new_ids.push(id.clone());
                        } else {
                            report.empty += 1;
                        }
                        reg.docs.push(DocRecord {
                            id,
                            path: path_s,
                            rel: self.paths.rel(&f.path),
                            project: f.project.clone(),
                            kind,
                            title,
                            arxiv_id: e.arxiv_id,
                            mtime: f.mtime,
                            bytes: f.size,
                            n_chars: e.text.len(),
                            slug,
                            out_dir: self.paths.rel(&out_dir),
                            status,
                            aliases: Vec::new(),
                            learned_at: String::new(),
                            restricted: false,
                            visibility: String::new(),
                        });
                    }
                    Err(err) => {
                        reg.docs.retain(|d| d.path != path_s);
                        report.failed += 1;
                        self.log(format!("skip {}: {err}", self.paths.rel(&f.path)));
                        reg.docs.push(DocRecord {
                            id: format!("failed:{}", path_s),
                            path: path_s,
                            rel: self.paths.rel(&f.path),
                            project: f.project.clone(),
                            kind: extract::classify(&f.path).unwrap_or("txt").to_string(),
                            title: f.path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string(),
                            mtime: f.mtime,
                            bytes: f.size,
                            status: format!("error: {err}"),
                            ..Default::default()
                        });
                    }
                }
            }
            reg.save(&self.paths)?;
            self.log(format!("… {} learnt so far", reg.learnt().count()));
        }
        Ok(new_ids)
    }

    fn texts(&self, docs: &[DocRecord]) -> Vec<String> {
        docs.par_iter()
            .map(|d| {
                let mut t = store::read_text(&self.paths, &d.id).unwrap_or_default();
                if t.len() > ANALYSIS_TEXT_CAP {
                    let mut e = ANALYSIS_TEXT_CAP;
                    while !t.is_char_boundary(e) {
                        e -= 1;
                    }
                    t.truncate(e);
                }
                t
            })
            .collect()
    }

    /// Fit the concept space on every learnt document (the "re-train").
    pub fn fit(&self, reg: &Registry) -> Result<Model> {
        let docs: Vec<DocRecord> = reg.learnt().cloned().collect();
        let texts = self.texts(&docs);
        self.log(format!("fitting concept space on {} documents", docs.len()));
        let (df, n) = model::document_frequencies(texts.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        let (terms, idf) = model::build_vocab(&df, n);
        let index: HashMap<String, u32> = terms.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let chunks: Vec<SparseVec> = texts
            .par_iter()
            .flat_map_iter(|t| {
                let spans = store::even_sample(&store::chunk_spans(t, CHUNK_BYTES), FIT_CHUNKS_PER_DOC);
                spans.into_iter().map(|(s, e)| model::tfidf(&index, &idf, &t[s..e])).collect::<Vec<_>>()
            })
            .filter(|v| v.nnz() > 0)
            .collect();
        self.log(format!("vocabulary {} terms, {} chunks", terms.len(), chunks.len()));
        let t_fit = std::time::Instant::now();
        let m = Model::fit(terms, idf, &chunks, self.opts.k, n, 20261204)?;
        m.save(&self.paths.model_dir())?;
        self.log(format!(
            "k = {}, explained energy {:.1}% (randomised SVD {:.1}s)",
            m.k(),
            100.0 * m.meta.explained_energy,
            t_fit.elapsed().as_secs_f64()
        ));
        Ok(m)
    }

    /// Analyse every learnt document with `model`, recomputing cached
    /// analyses for `focus` (and any whose cache predates the model), then
    /// write outputs for `focus` and its neighbours (`all` = everything).
    pub fn analyze(&self, reg: &mut Registry, model: &Model, focus: &HashSet<String>, all: bool, report: &mut Report) -> Result<Corpus> {
        self.route_outputs(reg)?;
        let docs: Vec<DocRecord> = reg.learnt().cloned().collect();
        let n = docs.len();
        let k = model.k();
        let texts = self.texts(&docs);
        self.log(format!("analysing {n} documents in a {k}-dimensional concept space"));

        // Chunks → coordinates.
        struct Proj {
            spans: Vec<(usize, usize)>,
            z: Vec<Vec<f32>>,
            emb: Vec<f32>,
            loss: f32,
        }
        let proj: Vec<Proj> = texts
            .par_iter()
            .map(|t| {
                // The bibliography is not what a document is about: index the body only.
                let body_end = references::split_body(t).0.len();
                let mut all_spans = store::chunk_spans(t, CHUNK_BYTES);
                all_spans.retain(|&(s, _)| s < body_end);
                let spans = store::even_sample(&all_spans, INDEX_CHUNKS_PER_DOC);
                let mut z = Vec::with_capacity(spans.len());
                let mut keep = Vec::with_capacity(spans.len());
                let mut loss = 0.0f32;
                let mut emb = vec![0.0f32; k];
                for &(s, e) in &spans {
                    let x = model.tfidf(&t[s..e]);
                    if x.nnz() == 0 {
                        continue;
                    }
                    let zc = model.project(&x);
                    loss += 1.0 - dot(&zc, &zc).min(1.0);
                    emb.iter_mut().zip(&zc).for_each(|(a, b)| *a += b);
                    keep.push((s, e));
                    z.push(zc);
                }
                let nk = keep.len().max(1) as f32;
                normalize(&mut emb);
                Proj { spans: keep, z, emb, loss: loss / nk }
            })
            .collect();
        let emb64: Vec<Vec<f64>> = proj.iter().map(|p| p.emb.iter().map(|&x| x as f64).collect()).collect();

        // Corpus topology (optimiz-rs).
        let topology = tda::corpus_topology(&emb64).map_err(|e| Error::Model(format!("topology: {e}")))?;
        self.log(format!(
            "H0 cut ε* = {:.3} → {} continents (≥ {} docs; {} components), H0 = MST check {}; {} spectral communities over {} super-nodes",
            topology.cut_scale, topology.n_continents, topology.continent_min_size, topology.n_components, topology.h0_matches_mst, topology.n_communities, topology.supernodes
        ));

        // Cosine neighbours.
        let neighbours: Vec<Vec<(usize, f32)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut s: Vec<(usize, f32)> = (0..n).filter(|&j| j != i).map(|j| (j, dot(&proj[i].emb, &proj[j].emb))).collect();
                s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                s.truncate(24);
                s
            })
            .collect();

        // Per-document analyses (cached).
        let analysis_dir = self.paths.state_dir.join("analysis");
        let fitted = model.meta.fitted_at.clone();
        let analysis: Vec<DocAnalysis> = docs
            .par_iter()
            .enumerate()
            .map(|(i, d)| {
                let cache = analysis_dir.join(format!("{}.json", d.id));
                if !all && !focus.contains(&d.id) {
                    if let Ok(b) = std::fs::read(&cache) {
                        if let Ok(a) = serde_json::from_slice::<DocAnalysis>(&b) {
                            if a.model_fitted_at == fitted {
                                return a;
                            }
                        }
                    }
                }
                let a = self.analyse_one(d, &texts[i], model, &proj[i].z, proj[i].loss, proj[i].spans.len());
                if let Ok(b) = serde_json::to_vec(&a) {
                    let _ = write_atomic(&cache, &b);
                }
                a
            })
            .collect();

        // Links weighted by topology.
        let bn_all: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| neighbours[i].iter().take(16).map(|&(j, _)| tda::bottleneck(&analysis[i].chunk_h0, &analysis[j].chunk_h0)).collect())
            .collect();
        let mut finite: Vec<f64> = bn_all.iter().flatten().copied().filter(|x| x.is_finite()).collect();
        finite.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let tau = finite.get(finite.len() / 2).copied().unwrap_or(0.5).max(1e-3);
        let links: Vec<Vec<Link>> = (0..n)
            .map(|i| {
                let mut l: Vec<Link> = neighbours[i]
                    .iter()
                    .take(16)
                    .zip(&bn_all[i])
                    .map(|(&(j, c), &bn)| {
                        let same_component = topology.component[i] == topology.component[j];
                        let same_community = topology.community[i] == topology.community[j];
                        let bnw = if bn.is_finite() { (-bn / tau).exp() } else { 0.5 };
                        let w = (c.max(0.0) as f64)
                            * (1.0 + 0.25 * same_component as u8 as f64 + 0.25 * same_community as u8 as f64)
                            * (0.5 + 0.5 * bnw);
                        Link { to: j, weight: w, cosine: c as f64, same_component, same_community, bottleneck: bn }
                    })
                    .collect();
                l.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
                l.truncate(10);
                l
            })
            .collect();

        let local: Vec<LocalTopology> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut pts = vec![emb64[i].clone()];
                pts.extend(neighbours[i].iter().take(15).map(|&(j, _)| emb64[j].clone()));
                tda::local_topology(&pts)
            })
            .collect();

        // Adjacent concepts: terms close to the document in concept space that
        // it does not name itself, with the documents that do.
        let mut term_docs: HashMap<&str, Vec<(usize, f32)>> = HashMap::new();
        for (i, a) in analysis.iter().enumerate() {
            for (t, w) in &a.keyphrases {
                term_docs.entry(t.as_str()).or_default().push((i, *w));
            }
        }
        for v in term_docs.values_mut() {
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        let nterms = model.meta.terms.len();
        let term_norm: Vec<f32> = (0..nterms).map(|t| crate::linalg::norm(model.term_vector(t as u32)).max(1e-9)).collect();
        let adjacent: Vec<Vec<AdjacentConcept>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let own: HashSet<&str> = analysis[i].keyphrases.iter().map(|(t, _)| t.as_str()).collect();
                let own_words: HashSet<&str> = own.iter().flat_map(|t| t.split(' ')).collect();
                let mut sims: Vec<(usize, f32)> = (0..nterms)
                    .map(|t| (t, dot(model.term_vector(t as u32), &proj[i].emb) / term_norm[t]))
                    .collect();
                sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                sims.into_iter()
                    .filter(|(t, _)| {
                        let term = model.meta.terms[*t].as_str();
                        !own.contains(term) && !term.split(' ').all(|w| own_words.contains(w))
                    })
                    .take(12)
                    .map(|(t, s)| {
                        let term = model.meta.terms[t].clone();
                        let documents = term_docs.get(term.as_str()).map(|v| v.iter().filter(|(j, _)| *j != i).take(3).map(|(j, _)| *j).collect()).unwrap_or_default();
                        AdjacentConcept { term, similarity: s, documents }
                    })
                    .collect()
            })
            .collect();

        let latent: Vec<Vec<(usize, f32)>> = proj
            .iter()
            .map(|p| {
                let mut v: Vec<(usize, f32)> = p.emb.iter().copied().enumerate().collect();
                v.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                v.truncate(6);
                v
            })
            .collect();

        // Retrieval index.
        let metas: Vec<DocMeta> = docs
            .iter()
            .enumerate()
            .map(|(i, d)| DocMeta {
                id: d.id.clone(),
                title: d.title.clone(),
                project: d.project.clone(),
                rel: d.rel.clone(),
                out_dir: d.out_dir.clone(),
                slug: d.slug.clone(),
                arxiv_id: d.arxiv_id.clone(),
                summary: analysis[i].summary.sentences.join(" "),
                concepts: analysis[i].keyphrases.iter().take(12).map(|(t, _)| t.clone()).collect(),
                related: links[i].iter().take(5).map(|l| docs[l.to].title.clone()).collect(),
                visibility: d.visibility.clone(),
            })
            .collect();
        let mut chunk_refs: Vec<ChunkRef> = Vec::new();
        let mut chunk_emb: Vec<f32> = Vec::new();
        for (i, p) in proj.iter().enumerate() {
            for (&(s, e), z) in p.spans.iter().zip(&p.z) {
                chunk_refs.push(ChunkRef { doc: i as u32, start: s as u32, end: e as u32 });
                let mut zn = z.clone();
                normalize(&mut zn);
                chunk_emb.extend(zn);
            }
        }
        let doc_emb_flat: Vec<f32> = proj.iter().flat_map(|p| p.emb.iter().copied()).collect();
        store::save_index(&self.paths.index_dir(), &metas, &doc_emb_flat, &chunk_refs, &chunk_emb)?;
        report.chunks_indexed = chunk_refs.len();
        report.learnt_docs = n;
        report.components = topology.n_continents;
        report.communities = topology.n_communities;
        report.k = k;
        report.vocabulary = model.meta.terms.len();
        report.explained_energy = model.meta.explained_energy;

        let corpus = Corpus {
            docs,
            analysis,
            doc_emb: proj.into_iter().map(|p| p.emb).collect(),
            topology,
            local,
            links,
            adjacent,
            latent,
        };

        // Which documents get their files (re)written.
        let mut write: HashSet<usize> = HashSet::new();
        for (i, d) in corpus.docs.iter().enumerate() {
            if all || focus.contains(&d.id) {
                write.insert(i);
                for l in &corpus.links[i] {
                    write.insert(l.to);
                }
            }
        }
        let arxiv_dirs: HashMap<String, String> = corpus
            .docs
            .iter()
            .filter_map(|d| d.arxiv_id.as_ref().map(|a| (a.rsplit('/').next().unwrap_or(a).to_string(), d.out_dir.clone())))
            .collect();
        let written: Vec<usize> = write
            .par_iter()
            .copied()
            .filter(|&i| match crate::render::write_doc(&self.paths, model, &corpus, i, &arxiv_dirs) {
                Ok(()) => true,
                Err(e) => {
                    self.log(format!("write {}: {e}", corpus.docs[i].rel));
                    false
                }
            })
            .collect();
        report.outputs_written = written.len();
        crate::render::write_corpus(&self.paths, model, &corpus)?;
        let now = crate::now_iso();
        let written_ids: HashSet<&str> = written.iter().map(|&i| corpus.docs[i].id.as_str()).collect();
        for d in reg.docs.iter_mut() {
            if written_ids.contains(d.id.as_str()) {
                d.learned_at = now.clone();
            }
        }
        reg.save(&self.paths)?;

        // Supervised samples for the trainer.
        let tenant = crate::samples::tenant(&self.paths);
        let sample_set: Vec<usize> = corpus.docs.iter().enumerate().filter(|(_, d)| all || focus.contains(&d.id)).map(|(i, _)| i).collect();
        let mut samples = 0usize;
        for i in sample_set {
            samples += crate::samples::write_doc_samples(&self.paths, &tenant, &corpus, i)?;
        }
        report.samples_written = samples;

        #[cfg(feature = "lakehouse")]
        if self.opts.lakehouse {
            match crate::lakehouse::write(&self.paths, model, &corpus) {
                Ok(v) => report.lakehouse_version = Some(v),
                Err(e) => self.log(format!("lakehouse write failed: {e}")),
            }
        }
        Ok(corpus)
    }

    /// Documents the ThotBook wiki would not publish keep their folder in the
    /// private state dir (`data/knowledge/restricted/…`); a folder that was
    /// written to the shared tree before is removed.
    fn route_outputs(&self, reg: &mut Registry) -> Result<()> {
        let public = self.paths.out_root.clone();
        let private = self.paths.state_dir.join("restricted");
        // Truncated slugs can collide (long, similar file names): one folder
        // per document, the later ones get an id suffix.
        let mut used: HashSet<PathBuf> = HashSet::new();
        for d in reg.docs.iter_mut().filter(|d| d.ok()) {
            let restricted = extract::is_restricted(Path::new(&d.path)) || d.aliases.iter().any(|a| extract::is_restricted(Path::new(a)));
            let abs = self.paths.workspace.join(&d.out_dir);
            // The part under either tree (also from an older state dir).
            let tail = d
                .out_dir
                .split_once(&format!("/{OUT_DIR_NAME}/"))
                .or_else(|| d.out_dir.split_once("/restricted/"))
                .map(|(_, t)| PathBuf::from(t))
                .unwrap_or_else(|| PathBuf::from(&d.slug));
            let mut want = if restricted { private.join(&tail) } else { public.join(&tail) };
            if !used.insert(want.clone()) {
                let base = want.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let suffix = &d.id[..8.min(d.id.len())];
                let base = base.strip_suffix(&format!("-{suffix}")).unwrap_or(&base).to_string();
                want = want.with_file_name(format!("{base}-{suffix}"));
                d.slug = format!("{}-{suffix}", d.slug.strip_suffix(&format!("-{suffix}")).unwrap_or(&d.slug));
                used.insert(want.clone());
            }
            if want != abs && abs.starts_with(&public) && abs.is_dir() {
                std::fs::remove_dir_all(&abs).map_err(io_err(&abs))?;
            }
            d.restricted = restricted;
            // Re-check the arXiv id with the strict rule (older passes took
            // any id cited near the top): a wrong id makes an unpublished draft
            // "public" and pulled someone else's LaTeX as its equations.
            {
                let head: String = store::read_text(&self.paths, &d.id).unwrap_or_default().chars().take(4000).collect();
                let strict = extract::arxiv_for(Path::new(&d.path), &head);
                if strict != d.arxiv_id {
                    // A PDF's cached source came from arXiv for that id: drop it.
                    // Markdown/LaTeX sources are the document's own: keep them.
                    if d.kind == "pdf" {
                        let _ = std::fs::remove_file(self.paths.state_dir.join("source").join(format!("{}.src", d.id)));
                    }
                    let _ = std::fs::remove_file(self.paths.state_dir.join("analysis").join(format!("{}.json", d.id)));
                    d.arxiv_id = strict;
                }
            }
            d.visibility = visibility_of(&self.paths, d).to_string();
            d.out_dir = self.paths.rel(&want);
        }
        Ok(())
    }

    fn analyse_one(&self, d: &DocRecord, t: &str, model: &Model, z: &[Vec<f32>], loss: f32, n_chunks: usize) -> DocAnalysis {
        let (body, _) = references::split_body(t);
        let summary = summary::summarize(model, body, self.opts.summary_sentences);
        // Key phrases: document-level tf-idf, bigrams favoured, no unigram
        // repeated inside a chosen bigram.
        let mut prefix_end = t.len().min(400_000);
        while !t.is_char_boundary(prefix_end) {
            prefix_end -= 1;
        }
        let x = model.tfidf(&t[..prefix_end]);
        let mut kp: Vec<(String, f32)> = x
            .idx
            .iter()
            .zip(&x.val)
            .map(|(&i, &w)| {
                let term = &model.meta.terms[i as usize];
                (term.clone(), if term.contains(' ') { w * 1.3 } else { w })
            })
            .collect();
        kp.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut keyphrases: Vec<(String, f32)> = Vec::new();
        for (term, w) in kp {
            if keyphrases.len() >= 15 {
                break;
            }
            let covered = keyphrases.iter().any(|(k, _)| k.split(' ').any(|p| p == term) || term.split(' ').all(|p| k.contains(p)));
            if !covered {
                keyphrases.push((term, w));
            }
        }
        let source = std::fs::read_to_string(self.paths.state_dir.join("source").join(format!("{}.src", d.id))).ok();
        let max_eq = self.opts.max_equations;
        let (equations, references) = match (&source, d.kind.as_str()) {
            (Some(src), "md") | (Some(src), "ipynb") => (equations::from_markdown(src, max_eq), references::from_text(t, 120)),
            (Some(src), _) if src.contains('\\') => {
                let mut eqs = equations::from_tex(src, max_eq);
                if eqs.is_empty() {
                    eqs = equations::from_plain(t, max_eq);
                }
                let mut refs = references::from_tex(src, 120);
                if refs.is_empty() {
                    refs = references::from_text(t, 120);
                }
                (eqs, refs)
            }
            _ => (equations::from_plain(t, max_eq), references::from_text(t, 120)),
        };
        let pts: Vec<Vec<f64>> = store::even_sample(z, 40)
            .into_iter()
            .map(|mut v| {
                normalize(&mut v);
                v.into_iter().map(|x| x as f64).collect()
            })
            .collect();
        let mut tok_end = prefix_end.min(200_000);
        while !t.is_char_boundary(tok_end) {
            tok_end -= 1;
        }
        let toks = text::tokens(&t[..tok_end]);
        let oov = if toks.is_empty() { 0.0 } else { toks.iter().filter(|w| !model.index.contains_key(*w)).count() as f32 / toks.len() as f32 };
        DocAnalysis {
            model_fitted_at: model.meta.fitted_at.clone(),
            summary,
            keyphrases,
            equations,
            references,
            chunk_h0: tda::h0_diagram(&pts),
            reconstruction_loss: loss,
            n_chunks,
            oov_ratio: oov,
        }
    }

    /// Full pass: sync every file, re-fit, analyse and write everything.
    pub fn backfill(&self, files: &[SourceFile], report: &mut Report) -> Result<Corpus> {
        let mut reg = Registry::load(&self.paths)?;
        let new_ids = self.sync_files(&mut reg, files, report)?;
        report.new_docs = new_ids;
        let model = self.fit(&reg)?;
        report.refit = true;
        self.analyze(&mut reg, &model, &HashSet::new(), true, report)
    }

    /// Learn specific files now: fold them into the existing concept space
    /// (or fit one if none exists) and rewrite them and their neighbours.
    pub fn ingest(&self, files: &[SourceFile], refit: bool, report: &mut Report) -> Result<Corpus> {
        let mut reg = Registry::load(&self.paths)?;
        let new_ids = self.sync_files(&mut reg, files, report)?;
        // Files that were already learnt still count as the focus.
        let mut focus: HashSet<String> = new_ids.iter().cloned().collect();
        let by_path = reg.by_path();
        for f in files {
            if let Some(&i) = by_path.get(&f.path.to_string_lossy().to_string()) {
                if reg.docs[i].ok() {
                    focus.insert(reg.docs[i].id.clone());
                }
            }
        }
        report.new_docs = new_ids;
        let model = match (refit, Model::load(&self.paths.model_dir())) {
            (false, Ok(m)) => m,
            _ => {
                report.refit = true;
                self.fit(&reg)?
            }
        };
        let all = report.refit;
        self.analyze(&mut reg, &model, &focus, all, report)
    }

    /// Re-fit on what is already extracted and rewrite everything.
    pub fn retrain(&self, report: &mut Report) -> Result<Corpus> {
        let mut reg = Registry::load(&self.paths)?;
        // Drop documents whose files are gone.
        for d in reg.docs.iter_mut() {
            if d.ok() && !Path::new(&d.path).exists() && !d.aliases.iter().any(|a| Path::new(a).exists()) {
                d.status = "missing".into();
            }
        }
        let model = self.fit(&reg)?;
        report.refit = true;
        self.analyze(&mut reg, &model, &HashSet::new(), true, report)
    }
}

/// One-way PDF mirror (rsync `--include='*.pdf'` semantics, no deletion):
/// every PDF under `src` that is missing from `dest`, or differs in size, or
/// is newer there, is copied to the same relative path. Returns what was copied.
pub fn mirror_pdfs(src: &Path, dest: &Path) -> Result<Vec<PathBuf>> {
    let mut copied = Vec::new();
    if !src.is_dir() {
        return Ok(copied);
    }
    let walker = WalkDir::new(src).into_iter().filter_entry(|e| {
        e.depth() == 0 || !e.file_name().to_str().map(skip_component).unwrap_or(true)
    });
    for e in walker.filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
        let p = e.path();
        if !p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("pdf")).unwrap_or(false) {
            continue;
        }
        let Ok(rel) = p.strip_prefix(src) else { continue };
        let to = dest.join(rel);
        let (Ok(sm), dm) = (std::fs::metadata(p), std::fs::metadata(&to)) else { continue };
        let stale = match dm {
            Ok(dm) => dm.len() != sm.len() || matches!((sm.modified(), dm.modified()), (Ok(a), Ok(b)) if a > b),
            Err(_) => true,
        };
        if !stale {
            continue;
        }
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).map_err(io_err(parent))?;
        }
        let tmp = to.with_extension("pdf.part");
        std::fs::copy(p, &tmp).map_err(io_err(&tmp))?;
        std::fs::rename(&tmp, &to).map_err(io_err(&to))?;
        copied.push(to);
    }
    Ok(copied)
}

pub fn load_text_file(p: &Path) -> Result<String> {
    std::fs::read_to_string(p).map_err(io_err(p))
}
