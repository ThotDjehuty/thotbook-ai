//! Python bindings of `llm-knowledge`. The heavy calls (ingest, re-fit,
//! backfill) release the GIL and run on all cores (rayon), so a notebook stays
//! responsive while the concept space is re-fitted.

use std::path::{Path, PathBuf};
use std::time::Duration;

use llm_knowledge::config::default_roots;
use llm_knowledge::egress::{self, Audience, Policy};
use llm_knowledge::retrieve::context_from_hits;
use llm_knowledge::pipeline::{self, Options, Pipeline, Report};
use llm_knowledge::store::Registry;
use llm_knowledge::{KnowledgeIndex, Paths};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn paths_for(workspace: Option<String>) -> Paths {
    match workspace {
        Some(w) => Paths::from_workspace(Path::new(&w)),
        None => Paths::detect(),
    }
}

fn pipeline(paths: &Paths, k: usize, jobs: usize, arxiv: bool, lakehouse: bool, pdf_docker: &str) -> Pipeline {
    if pdf_docker != "none" {
        llm_knowledge::extract::use_docker_pdftotext(pdf_docker, &paths.workspace);
    }
    let mut p = Pipeline::new(
        paths.clone(),
        Options { k, jobs, arxiv_source: arxiv, lakehouse, timeout: Duration::from_secs(180), ..Options::default() },
    );
    // The PDF fallback re-invokes the CLI, not the Python interpreter.
    p.exe = paths.workspace.join("thotbook-ai/target/release/thotbook-know");
    p
}

fn report_json(r: &Report) -> PyResult<String> {
    serde_json::to_string(r).map_err(err)
}

/// The learnt index, kept in memory; `search` reloads it when the pipeline
/// has rewritten it.
#[pyclass(module = "thotbook_knowledge")]
struct Index {
    inner: KnowledgeIndex,
    state_dir: PathBuf,
}

#[pymethods]
impl Index {
    #[new]
    #[pyo3(signature = (workspace = None))]
    fn new(workspace: Option<String>) -> PyResult<Self> {
        let p = paths_for(workspace);
        let inner = KnowledgeIndex::load(&p).map_err(err)?;
        Ok(Self { inner, state_dir: p.state_dir })
    }

    /// Reload when stale; returns True if it reloaded.
    fn reload(&mut self) -> PyResult<bool> {
        if self.inner.is_stale() {
            self.inner = KnowledgeIndex::load_dir(&self.state_dir).map_err(err)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// JSON list of hits: score, doc (title, rel, out_dir, summary, concepts…), excerpts.
    /// `audience="remote"` applies the egress policy (no restricted documents,
    /// THOTBOOK_EGRESS redaction) — use it for anything sent to a hosted model.
    #[pyo3(signature = (query, top = 5, audience = "local"))]
    fn search_json(&mut self, py: Python<'_>, query: &str, top: usize, audience: &str) -> PyResult<String> {
        self.reload()?;
        let inner = &self.inner;
        let aud = Audience::parse(audience);
        if aud == Audience::Remote {
            egress::admit_remote_query(&self.state_dir, query, "python").map_err(err)?;
        }
        let hits = py.allow_threads(|| egress::search_for(inner, query, top, aud, Policy::from_env()));
        serde_json::to_string(&hits).map_err(err)
    }

    /// Context block for prompting a model; `audience` as in `search_json`,
    /// or pass the model's base URL as `endpoint` to classify it.
    #[pyo3(signature = (query, top = 4, max_chars = 6000, audience = "local", endpoint = None))]
    fn context(&mut self, py: Python<'_>, query: &str, top: usize, max_chars: usize, audience: &str, endpoint: Option<&str>) -> PyResult<String> {
        self.reload()?;
        let inner = &self.inner;
        let aud = endpoint.map(egress::audience_for_url).unwrap_or_else(|| Audience::parse(audience));
        Ok(py.allow_threads(|| context_from_hits(&egress::search_for(inner, query, top, aud, Policy::from_env()), max_chars)))
    }

    /// Unit vector of `text` in the concept space (empty if no known term).
    fn embed(&self, text: &str) -> Vec<f32> {
        self.inner.embed_query(text).unwrap_or_default()
    }

    /// Embedding of the n-th learnt document.
    fn document_embedding(&self, n: usize) -> PyResult<Vec<f32>> {
        let k = self.inner.model.k();
        self.inner.doc_emb.get(n * k..(n + 1) * k).map(|s| s.to_vec()).ok_or_else(|| err("no such document"))
    }

    /// JSON list of learnt documents (metadata, summaries, concepts).
    fn documents_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.docs).map_err(err)
    }

    /// JSON list of the concept axes (label, singular value, terms).
    fn axes_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.model.meta.axes).map_err(err)
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.model.k()
    }

    #[getter]
    fn n_documents(&self) -> usize {
        self.inner.docs.len()
    }

    #[getter]
    fn fitted_at(&self) -> String {
        self.inner.model.meta.fitted_at.clone()
    }

    #[getter]
    fn explained_energy(&self) -> f32 {
        self.inner.model.meta.explained_energy
    }
}

/// Learn these files now (fold-in, or re-fit with `retrain=True`). JSON report.
#[pyfunction]
#[pyo3(signature = (files, retrain = false, workspace = None, k = 128, jobs = 6, arxiv = true, lakehouse = true, pdf_docker = "thotcloud-thotbook-wiki"))]
#[allow(clippy::too_many_arguments)]
fn ingest(py: Python<'_>, files: Vec<String>, retrain: bool, workspace: Option<String>, k: usize, jobs: usize, arxiv: bool, lakehouse: bool, pdf_docker: &str) -> PyResult<String> {
    let paths = paths_for(workspace);
    let p = pipeline(&paths, k, jobs, arxiv, lakehouse, pdf_docker);
    let sources: Vec<_> = files.iter().filter_map(|f| pipeline::source_for(&paths, Path::new(f))).collect();
    let rep = py.allow_threads(move || {
        let mut rep = Report::default();
        p.ingest(&sources, retrain, &mut rep).map(|_| rep)
    });
    report_json(&rep.map_err(err)?)
}

/// Re-fit the concept space on all cores and rewrite every output. JSON report.
#[pyfunction]
#[pyo3(signature = (workspace = None, k = 128, jobs = 6, lakehouse = true))]
fn retrain(py: Python<'_>, workspace: Option<String>, k: usize, jobs: usize, lakehouse: bool) -> PyResult<String> {
    let paths = paths_for(workspace);
    let p = pipeline(&paths, k, jobs, true, lakehouse, "none");
    let rep = py.allow_threads(move || {
        let mut rep = Report::default();
        p.retrain(&mut rep).map(|_| rep)
    });
    report_json(&rep.map_err(err)?)
}

fn sources(paths: &Paths, wiki: bool, quartz: bool) -> Vec<pipeline::SourceFile> {
    let mut roots = default_roots(&paths.workspace);
    if !quartz {
        roots.retain(|r| r.project != "quartz-wiki");
    }
    let w = paths.wiki_index_path();
    let wiki = (wiki && w.exists()).then_some(w);
    pipeline::discover(paths, &roots, wiki.as_deref())
}

/// Files that would be learnt by the next pass (workspace-relative).
#[pyfunction]
#[pyo3(signature = (workspace = None, wiki = true, quartz = true))]
fn pending(workspace: Option<String>, wiki: bool, quartz: bool) -> PyResult<Vec<String>> {
    let paths = paths_for(workspace);
    let reg = Registry::load(&paths).map_err(err)?;
    Ok(pipeline::changed_files(&reg, sources(&paths, wiki, quartz)).iter().map(|f| paths.rel(&f.path)).collect())
}

/// One watch pass: learn whatever changed; re-fit after `retrain_after` fold-ins.
/// JSON report, or None when nothing changed.
#[pyfunction]
#[pyo3(signature = (workspace = None, retrain_after = 25, k = 128, jobs = 6, wiki = true, quartz = true))]
fn watch_once(py: Python<'_>, workspace: Option<String>, retrain_after: usize, k: usize, jobs: usize, wiki: bool, quartz: bool) -> PyResult<Option<String>> {
    let paths = paths_for(workspace);
    let reg = Registry::load(&paths).map_err(err)?;
    let changed = pipeline::changed_files(&reg, sources(&paths, wiki, quartz));
    if changed.is_empty() {
        return Ok(None);
    }
    let refit = pipeline::needs_refit(&paths, &reg, changed.len(), retrain_after);
    let p = pipeline(&paths, k, jobs, true, true, "thotcloud-thotbook-wiki");
    let rep = py.allow_threads(move || {
        let mut rep = Report::default();
        p.ingest(&changed, refit, &mut rep).map(|_| rep)
    });
    Ok(Some(report_json(&rep.map_err(err)?)?))
}

/// "local" or "remote" for an endpoint URL (loopback, LAN, tailnet are local).
#[pyfunction]
fn endpoint_audience(url: &str) -> &'static str {
    match egress::audience_for_url(url) {
        Audience::Local => "local",
        Audience::Remote => "remote",
    }
}

/// Ask any OpenAI-compatible endpoint (llm-serve/AmentI, Ollama, OpenAI, vLLM).
/// A remote provider is refused unless THOTBOOK_ALLOW_REMOTE_LLM=1.
#[pyfunction]
#[pyo3(signature = (base_url, system, user, model = "thotbook-ai", api_key = None, max_tokens = 600))]
fn chat_completion(py: Python<'_>, base_url: &str, system: &str, user: &str, model: &str, api_key: Option<String>, max_tokens: usize) -> PyResult<String> {
    let cfg = llm_knowledge::llm::LlmConfig { base_url: base_url.trim_end_matches('/').to_string(), model: model.to_string(), api_key };
    py.allow_threads(|| llm_knowledge::llm::chat(&cfg, system, user, max_tokens)).map_err(err)
}

/// Workspace-derived locations, as a dict.
#[pyfunction]
#[pyo3(signature = (workspace = None))]
fn locations(workspace: Option<String>) -> Vec<(String, String)> {
    let p = paths_for(workspace);
    vec![
        ("workspace".into(), p.workspace.display().to_string()),
        ("state_dir".into(), p.state_dir.display().to_string()),
        ("out_root".into(), p.out_root.display().to_string()),
        ("shards_dir".into(), p.shards_dir.display().to_string()),
        ("lakehouse_dir".into(), p.lakehouse_dir.display().to_string()),
    ]
}

#[pymodule]
fn thotbook_knowledge_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Index>()?;
    m.add_function(wrap_pyfunction!(ingest, m)?)?;
    m.add_function(wrap_pyfunction!(retrain, m)?)?;
    m.add_function(wrap_pyfunction!(pending, m)?)?;
    m.add_function(wrap_pyfunction!(watch_once, m)?)?;
    m.add_function(wrap_pyfunction!(chat_completion, m)?)?;
    m.add_function(wrap_pyfunction!(endpoint_audience, m)?)?;
    m.add_function(wrap_pyfunction!(locations, m)?)?;
    Ok(())
}
