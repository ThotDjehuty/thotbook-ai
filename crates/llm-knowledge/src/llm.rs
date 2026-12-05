//! Network-optional helpers: any OpenAI-compatible chat endpoint (AmentI via
//! `llm-serve`, Ollama, a vLLM box… — never an OpenAI model or endpoint) and the arXiv LaTeX source of a
//! paper (cached; skipped silently when offline).

use std::io::Read;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::{write_atomic, Error, Result};

#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Base URL ending in `/v1`, e.g. `http://127.0.0.1:8100/v1`.
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl LlmConfig {
    /// `THOTBOOK_LLM_URL`, `THOTBOOK_LLM_MODEL`, `THOTBOOK_LLM_KEY`.
    /// `None` when no URL is set: answers stay extractive.
    pub fn from_env() -> Option<Self> {
        let base_url = std::env::var("THOTBOOK_LLM_URL").ok().filter(|s| !s.is_empty())?;
        Some(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model: std::env::var("THOTBOOK_LLM_MODEL").unwrap_or_else(|_| "thotbook-ai".into()),
            api_key: std::env::var("THOTBOOK_LLM_KEY").ok(),
        })
    }
}

pub fn chat(cfg: &LlmConfig, system: &str, user: &str, max_tokens: usize) -> Result<String> {
    if crate::egress::is_openai(&cfg.base_url) || crate::egress::is_openai(&cfg.model) {
        return Err(Error::Llm(format!("{} / {}: OpenAI models and endpoints are never used by thotbook-ai", cfg.base_url, cfg.model)));
    }
    if crate::egress::audience_for_url(&cfg.base_url) == crate::egress::Audience::Remote && !crate::egress::remote_llm_allowed() {
        return Err(Error::Llm(format!(
            "{} is a remote provider: refused (the corpus stays local). Use a local endpoint (llm-serve, Ollama), \
             or set THOTBOOK_ALLOW_REMOTE_LLM=1 to send an egress-filtered context (THOTBOOK_EGRESS=redacted|local-only|open).",
            cfg.base_url
        )));
    }
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(600)).build();
    let mut req = agent.post(&format!("{}/chat/completions", cfg.base_url));
    if let Some(k) = &cfg.api_key {
        req = req.set("Authorization", &format!("Bearer {k}"));
    }
    let body = serde_json::json!({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2
    });
    let resp: serde_json::Value = req
        .send_json(body)
        .map_err(|e| Error::Llm(e.to_string()))?
        .into_json()
        .map_err(|e| Error::Llm(e.to_string()))?;
    resp["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| Error::Llm(format!("unexpected response: {resp}")))
}

static LAST_ARXIV: Mutex<Option<Instant>> = Mutex::new(None);

/// LaTeX source of an arXiv paper, cached in `cache_dir/<id>/source.tex`.
/// `Ok(None)` when the paper has no source (PDF-only submission) or arXiv is
/// unreachable; the caller then falls back to the PDF text.
pub fn arxiv_source(id: &str, cache_dir: &Path) -> Result<Option<String>> {
    let dir = cache_dir.join(id.replace('/', "_"));
    let cached = dir.join("source.tex");
    if cached.exists() {
        return Ok(std::fs::read_to_string(&cached).ok());
    }
    if dir.join("none").exists() {
        return Ok(None);
    }
    // arXiv asks for at most one request every three seconds.
    {
        let mut last = LAST_ARXIV.lock().map_err(|_| Error::Llm("arxiv lock".into()))?;
        if let Some(t) = *last {
            let wait = Duration::from_secs(3).saturating_sub(t.elapsed());
            std::thread::sleep(wait);
        }
        *last = Some(Instant::now());
    }
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(60)).build();
    let resp = match agent
        .get(&format!("https://arxiv.org/e-print/{id}"))
        .set("User-Agent", "thotbook-ai/0.4 (local research assistant)")
        .call()
    {
        Ok(r) => r,
        Err(_) => return Ok(None), // offline or not found: not an error
    };
    let mut raw = Vec::new();
    resp.into_reader().take(80 << 20).read_to_end(&mut raw).map_err(|e| Error::Llm(e.to_string()))?;
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(&raw[..]).read_to_end(&mut out).map_err(|e| Error::Llm(format!("gunzip: {e}")))?;
        out
    } else {
        raw
    };
    let tex = if bytes.len() > 262 && &bytes[257..262] == b"ustar" {
        let mut files: Vec<(String, String)> = Vec::new();
        let mut ar = tar::Archive::new(&bytes[..]);
        for entry in ar.entries().map_err(|e| Error::Llm(e.to_string()))? {
            let mut entry = entry.map_err(|e| Error::Llm(e.to_string()))?;
            let name = entry.path().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
            if name.ends_with(".tex") || name.ends_with(".bbl") {
                let mut s = String::new();
                if entry.read_to_string(&mut s).is_ok() {
                    files.push((name, s));
                }
            }
        }
        // Main file first (the one with \documentclass), then the rest.
        files.sort_by_key(|(n, s)| (!s.contains("\\documentclass") && !s.contains("\\documentstyle"), n.clone()));
        let joined: String = files.into_iter().map(|(_, s)| s).collect::<Vec<_>>().join("\n\n");
        Some(joined).filter(|s| !s.is_empty())
    } else if bytes.starts_with(b"%PDF") {
        None
    } else {
        let s = String::from_utf8_lossy(&bytes).into_owned();
        Some(s).filter(|s| s.contains('\\'))
    };
    match &tex {
        Some(t) => write_atomic(&cached, t.as_bytes())?,
        None => write_atomic(&dir.join("none"), b"")?,
    }
    Ok(tex)
}
