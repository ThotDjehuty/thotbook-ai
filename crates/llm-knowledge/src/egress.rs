//! What may leave the machine.
//!
//! ThotBook-AI works with any agent — a local model behind `llm-serve`,
//! opencode, Claude Code, any hosted agent — but the learnt corpus is private
//! research. Anything sent to a hosted model can be logged, retained or used
//! by its provider, so every path out is classified:
//!
//! * **Local audience** — `llm-serve` (AmentI), Ollama or vLLM on loopback, a
//!   LAN or tailnet address, the terminal. Gets everything.
//! * **Remote audience** — any other HTTP endpoint, and MCP tool results
//!   (whatever model sits behind the MCP client receives them).
//!
//! **Membership inference.** The researcher's unpublished results must not be
//! inferable by anyone without authorisation — not even whether a document
//! exists. So a remote audience only ever sees documents whose visibility is
//! `public` (published on arXiv, declared public, open-source docs): private
//! and restricted documents are absent, exactly as if they did not exist —
//! same result count (over-fetch, then filter, then truncate), same "nothing
//! matches" message, no similarity scores (ranks only), and a per-minute query
//! budget with an audit log against probing (`THOTBOOK_REMOTE_QPM`, default 30).
//! `THOTBOOK_EGRESS` then decides how much of a public document leaves:
//!   * `redacted` (default): summaries and one short excerpt, with credentials,
//!     e-mail addresses and home paths scrubbed;
//!   * `local-only`: titles, paths, key concepts only;
//!   * `open`: full text, and private (never restricted) documents too —
//!     only for a deployment whose remote side is yourself.
//!
//! Sending a prompt to a remote LLM endpoint from the CLI or Python is refused
//! unless `THOTBOOK_ALLOW_REMOTE_LLM=1`.

use std::net::IpAddr;
use std::sync::OnceLock;

use regex::Regex;

use crate::retrieve::Hit;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Audience {
    Local,
    Remote,
}

impl Audience {
    pub fn parse(s: &str) -> Audience {
        if s.eq_ignore_ascii_case("local") {
            Audience::Local
        } else {
            Audience::Remote
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Open,
    Redacted,
    LocalOnly,
}

impl Policy {
    pub fn from_env() -> Policy {
        match std::env::var("THOTBOOK_EGRESS").unwrap_or_default().to_ascii_lowercase().as_str() {
            "open" => Policy::Open,
            "local-only" | "local" | "metadata" => Policy::LocalOnly,
            _ => Policy::Redacted,
        }
    }
}

/// Loopback, private (RFC 1918), CGNAT/tailnet (100.64.0.0/10), link-local,
/// `localhost`, `*.local`, `*.home.arpa`, `*.ts.net` are local; anything else
/// is a remote provider.
pub fn audience_for_url(url: &str) -> Audience {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let hostport = rest.split('/').next().unwrap_or("");
    let host = if hostport.starts_with('[') {
        hostport.trim_start_matches('[').split(']').next().unwrap_or("")
    } else {
        hostport.rsplit_once(':').map(|(h, _)| h).unwrap_or(hostport)
    }
    .to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".local") || host.ends_with(".home.arpa") || host.ends_with(".ts.net") || host.ends_with(".internal") {
        return Audience::Local;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => {
            let o = v4.octets();
            let cgnat = o[0] == 100 && (64..128).contains(&o[1]);
            if v4.is_loopback() || v4.is_private() || v4.is_link_local() || cgnat {
                Audience::Local
            } else {
                Audience::Remote
            }
        }
        Ok(IpAddr::V6(v6)) => {
            let seg = v6.segments();
            let ula = (seg[0] & 0xfe00) == 0xfc00;
            let link = (seg[0] & 0xffc0) == 0xfe80;
            if v6.is_loopback() || ula || link {
                Audience::Local
            } else {
                Audience::Remote
            }
        }
        Err(_) => Audience::Remote,
    }
}

pub fn remote_llm_allowed() -> bool {
    matches!(std::env::var("THOTBOOK_ALLOW_REMOTE_LLM").as_deref(), Ok("1") | Ok("true") | Ok("yes"))
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).expect("static regex"))
}

/// Scrub credentials, e-mail addresses and home-directory paths.
pub fn redact(s: &str) -> String {
    static KEYS: OnceLock<Regex> = OnceLock::new();
    static ASSIGN: OnceLock<Regex> = OnceLock::new();
    static EMAIL: OnceLock<Regex> = OnceLock::new();
    static HOME: OnceLock<Regex> = OnceLock::new();
    let s = re(
        &KEYS,
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|AccountKey=[A-Za-z0-9+/=]{20,}|[?&]sig=[A-Za-z0-9%+/]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|hft_[A-Za-z0-9]{16,}|tskey-[A-Za-z0-9-]{10,}",
    )
    .replace_all(s, "[REDACTED]");
    let s = re(&ASSIGN, r"(?i)\b(api[_-]?key|secret|password|passwd|token|bearer)\b(\s*[:=]\s*|\s+)([^\s,;]{6,})")
        .replace_all(&s, "$1$2[REDACTED]");
    let s = re(&EMAIL, r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").replace_all(&s, "[email]");
    re(&HOME, r"/(?:Users|home)/[^/\s]+/").replace_all(&s, "~/").into_owned()
}

pub fn is_restricted(out_dir: &str) -> bool {
    out_dir.contains("/restricted/") || out_dir.starts_with("restricted/")
}

fn may_see(visibility: &str, out_dir: &str, policy: Policy) -> bool {
    if is_restricted(out_dir) || visibility == "restricted" {
        return false;
    }
    visibility == "public" || policy == Policy::Open
}

/// Apply the policy to retrieval hits before they reach `audience`.
pub fn filter_hits(hits: Vec<Hit>, audience: Audience, policy: Policy) -> Vec<Hit> {
    if audience == Audience::Local {
        return hits;
    }
    hits.into_iter()
        .filter(|h| may_see(&h.doc.visibility, &h.doc.out_dir, policy))
        .enumerate()
        .map(|(rank, mut h)| {
            // Scores measure how close a query is to a document: a membership
            // signal. Remote audiences get the rank only.
            h.score = 1.0 / (rank as f32 + 1.0);
            h.doc.rel = redact(&h.doc.rel);
            h.doc.out_dir = redact(&h.doc.out_dir);
            for e in h.excerpts.iter_mut() {
                e.score = 0.0;
            }
            match policy {
                Policy::LocalOnly => {
                    h.doc.summary = String::from("[kept local: ask AmentI or set THOTBOOK_EGRESS=redacted]");
                    h.doc.related.clear();
                    h.excerpts.clear();
                }
                Policy::Redacted => {
                    h.doc.summary = redact(&h.doc.summary);
                    h.doc.related.clear();
                    h.excerpts.truncate(1);
                    for e in h.excerpts.iter_mut() {
                        e.text = crate::retrieve::clip(&redact(&e.text), 500);
                    }
                }
                Policy::Open => {
                    h.doc.summary = redact(&h.doc.summary);
                    for e in h.excerpts.iter_mut() {
                        e.text = redact(&e.text);
                    }
                }
            }
            h
        })
        .collect()
}

/// Search for an audience: over-fetch, filter, then truncate, so the number
/// of results does not reveal how many hidden documents matched.
pub fn search_for(idx: &crate::KnowledgeIndex, query: &str, top: usize, audience: Audience, policy: Policy) -> Vec<Hit> {
    if audience == Audience::Local {
        return idx.search(query, top);
    }
    let mut hits = filter_hits(idx.search(query, (top * 8).max(40)), audience, policy);
    hits.truncate(top);
    hits
}

/// Rate limit and audit remote queries: one JSON line per query (time,
/// query hash, length, caller) in `state_dir/audit/remote-queries.jsonl`;
/// refused beyond `THOTBOOK_REMOTE_QPM` queries in the last 60 s.
pub fn admit_remote_query(state_dir: &std::path::Path, query: &str, caller: &str) -> std::result::Result<(), String> {
    use sha2::{Digest, Sha256};
    use std::io::Write;
    let limit: usize = std::env::var("THOTBOOK_REMOTE_QPM").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let dir = state_dir.join("audit");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("remote-queries.jsonl");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let recent = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .lines()
        .rev()
        .take(limit + 1)
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["admitted"].as_bool().unwrap_or(false) && now.saturating_sub(v["t"].as_u64().unwrap_or(0)) < 60)
        .count();
    let admitted = recent < limit;
    let digest: String = Sha256::digest(query.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{}", serde_json::json!({"t": now, "q": digest, "len": query.len(), "caller": caller, "admitted": admitted}));
    }
    if admitted {
        Ok(())
    } else {
        Err(format!("rate limited: more than {limit} remote queries in the last minute"))
    }
}

/// A learnt representation (`representation.json`) made safe for `audience`.
/// `None` when the document may not be shown at all.
pub fn filter_representation(mut v: serde_json::Value, audience: Audience, policy: Policy) -> Option<serde_json::Value> {
    if audience == Audience::Local {
        return Some(v);
    }
    let folder = v["folder"].as_str().unwrap_or("").to_string();
    // A representation written before visibility existed counts as private.
    let visibility = v["visibility"].as_str().unwrap_or("private").to_string();
    if !may_see(&visibility, &folder, policy) {
        return None;
    }
    if let Some(o) = v.as_object_mut() {
        o.remove("embedding");
        o.remove("aliases");
        // Neighbours and concept carriers are documents too.
        for key in ["adjacent_documents"] {
            if let Some(adj) = o.get_mut(key).and_then(|a| a.as_array_mut()) {
                adj.retain(|d| may_see(d["visibility"].as_str().unwrap_or("private"), d["folder"].as_str().unwrap_or(""), policy));
                for d in adj.iter_mut() {
                    if let Some(m) = d.as_object_mut() {
                        for k in ["weight", "cosine", "bottleneck"] {
                            m.remove(k);
                        }
                    }
                }
            }
        }
        if let Some(cs) = o.get_mut("adjacent_concepts").and_then(|a| a.as_array_mut()) {
            for c in cs.iter_mut() {
                if let Some(docs) = c.get_mut("documents").and_then(|a| a.as_array_mut()) {
                    docs.retain(|d| may_see(d["visibility"].as_str().unwrap_or("private"), d["folder"].as_str().unwrap_or(""), policy));
                }
            }
        }
        if policy == Policy::LocalOnly {
            for k in ["summary", "equations", "references"] {
                o.insert(k.into(), serde_json::json!("[kept local: ask AmentI or set THOTBOOK_EGRESS=redacted]"));
            }
        }
    }
    Some(redact_json(v))
}

fn redact_json(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(redact(&s)),
        serde_json::Value::Array(a) => serde_json::Value::Array(a.into_iter().map(redact_json).collect()),
        serde_json::Value::Object(o) => serde_json::Value::Object(o.into_iter().map(|(k, v)| (k, redact_json(v))).collect()),
        x => x,
    }
}

/// OpenAI models and endpoints are never used by thotbook-ai, whatever the
/// configuration says: `openai/…` ids, GPT / o-series / Codex / embedding /
/// Whisper / DALL·E names (gpt-oss weights included), and *.openai.com or
/// Azure OpenAI hosts. ("OpenAI-compatible" — the wire protocol — is fine.)
pub fn is_openai(name_or_url: &str) -> bool {
    let s = name_or_url.trim().to_ascii_lowercase();
    if let Some(rest) = s.split("://").nth(1) {
        let host = rest.split(['/', ':']).next().unwrap_or("");
        if host == "openai.com" || host.ends_with(".openai.com") || host.ends_with(".openai.azure.com") {
            return true;
        }
        return false;
    }
    if s.starts_with("openai/") || s.starts_with("openai:") {
        return true;
    }
    let base = s.rsplit('/').next().unwrap_or(&s);
    let base = base.split(':').next().unwrap_or(base);
    const PREFIXES: &[&str] = &["gpt-", "gpt_", "gpt4", "gpt3", "gptoss", "chatgpt", "codex", "text-embedding-3", "text-embedding-ada", "whisper", "dall-e", "davinci", "babbage", "tts-1", "sora"];
    if PREFIXES.iter().any(|p| base.starts_with(p)) {
        return true;
    }
    // o1, o3-mini, o4-mini…
    let b = base.as_bytes();
    b.len() >= 2 && b[0] == b'o' && b[1].is_ascii_digit() && (b.len() == 2 || matches!(b[2], b'-' | b'.' | b'_'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_is_never_admitted() {
        for bad in ["gpt-oss:20b", "openai/gpt-5-nano", "gpt-5.4-mini", "o3-mini", "o1", "o4-mini:latest", "text-embedding-3-small",
                    "https://api.openai.com/v1", "https://x.openai.azure.com/openai", "codex-mini", "chatgpt-4o-latest", "whisper-1"] {
            assert!(is_openai(bad), "{bad}");
        }
        for ok in ["llama3.2:3b", "phi4-mini:3.8b", "granite3.3:2b", "qwen3:4b", "deepseek/deepseek-v4.1-flash", "olmo2:7b",
                   "https://opencode.ai/inference/openai/v1", "http://127.0.0.1:11434/v1", "nemotron-3.5-lightning-free"] {
            assert!(!is_openai(ok), "{ok}");
        }
    }

    #[test]
    fn audiences() {
        for local in ["http://127.0.0.1:8100/v1", "http://localhost:11434/v1", "http://192.168.1.21:8100", "https://node-1.tail0000.ts.net/v1", "http://100.64.0.7:8100/v1", "http://[::1]:8100/v1", "http://lab.home.arpa/v1"] {
            assert_eq!(audience_for_url(local), Audience::Local, "{local}");
        }
        for remote in ["https://api.openai.com/v1", "https://api.anthropic.com/v1", "https://generativelanguage.googleapis.com/v1beta/openai", "http://8.8.8.8/v1"] {
            assert_eq!(audience_for_url(remote), Audience::Remote, "{remote}");
        }
    }

    #[test]
    fn redaction() {
        // Built at run time so the source holds no token-shaped literal.
        let input = format!("key {}{} mail ada@example.org path {}ada/Documents/x password: hunter22", "sk-", "abcdefghijklmnopqrstuvwxyz012345", "/Us".to_owned() + "ers/");
        let s = redact(&input);
        assert!(!s.contains("sk-abc") && !s.contains("ada@") && !s.contains("ada/Documents") && !s.contains("hunter22"), "{s}");
        assert!(s.contains("~/Documents/x"));
    }

    #[test]
    fn restricted_never_leaves() {
        let v = serde_json::json!({"folder": "/home/x/.thotcloud/knowledge/restricted/quartz-wiki/a", "summary": "s", "visibility": "restricted"});
        assert!(filter_representation(v.clone(), Audience::Remote, Policy::Open).is_none());
        assert!(filter_representation(v, Audience::Local, Policy::Open).is_some());
    }

    #[test]
    fn private_is_indistinguishable_from_absent() {
        let private = serde_json::json!({"folder": "x/_thotbook/a", "visibility": "private", "summary": "unpublished result"});
        assert!(filter_representation(private.clone(), Audience::Remote, Policy::Redacted).is_none());
        assert!(filter_representation(private.clone(), Audience::Remote, Policy::LocalOnly).is_none());
        assert!(filter_representation(private, Audience::Remote, Policy::Open).is_some());
        let legacy = serde_json::json!({"folder": "x/_thotbook/b", "summary": "s"});
        assert!(filter_representation(legacy, Audience::Remote, Policy::Redacted).is_none(), "no visibility = private");
        let public = serde_json::json!({"folder": "x/_thotbook/c", "visibility": "public", "summary": "s",
            "adjacent_documents": [{"folder": "x/_thotbook/a", "visibility": "private", "cosine": 0.9}, {"folder": "x/_thotbook/d", "visibility": "public", "cosine": 0.8}]});
        let out = filter_representation(public, Audience::Remote, Policy::Redacted).unwrap();
        let adj = out["adjacent_documents"].as_array().unwrap();
        assert_eq!(adj.len(), 1);
        assert!(adj[0].get("cosine").is_none(), "no similarity scores leave");
    }

    #[test]
    fn rate_limit() {
        let dir = std::env::temp_dir().join(format!("know-qpm-{}", std::process::id()));
        std::env::set_var("THOTBOOK_REMOTE_QPM", "3");
        for _ in 0..3 {
            assert!(admit_remote_query(&dir, "q", "test").is_ok());
        }
        assert!(admit_remote_query(&dir, "q", "test").is_err());
        std::env::remove_var("THOTBOOK_REMOTE_QPM");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
