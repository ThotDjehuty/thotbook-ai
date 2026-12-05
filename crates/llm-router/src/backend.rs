//! The model inventory: Ollama's local models (sized from their GGUF
//! metadata) and AmentI, thotbook-ai's own server.

use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};

use crate::catalog;
use crate::plan::{Backend, Model};

#[derive(Debug, Clone)]
pub struct Endpoints {
    pub ollama: String,
    pub amenti: Option<String>,
    pub amenti_model_dir: Option<std::path::PathBuf>,
    /// Context length every model is sized for (and Ollama is started with).
    pub ctx: u64,
    /// KV cache bytes relative to f16 (0.5 when Ollama runs a q8_0 cache).
    pub kv_factor: f64,
}

pub fn client() -> reqwest::Client {
    reqwest::Client::builder().connect_timeout(Duration::from_secs(5)).build().expect("http client")
}

async fn get_json(http: &reqwest::Client, url: &str) -> Option<Value> {
    http.get(url).timeout(Duration::from_secs(10)).send().await.ok()?.json().await.ok()
}

async fn post_json(http: &reqwest::Client, url: &str, body: &Value, secs: u64) -> Option<Value> {
    http.post(url).timeout(Duration::from_secs(secs)).json(body).send().await.ok()?.json().await.ok()
}

pub async fn ollama_up(http: &reqwest::Client, base: &str) -> bool {
    get_json(http, &format!("{base}/api/version")).await.is_some()
}

/// Ollama models resident now: name → bytes.
pub async fn ollama_loaded(http: &reqwest::Client, base: &str) -> Vec<(String, u64)> {
    get_json(http, &format!("{base}/api/ps"))
        .await
        .and_then(|v| v["models"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|m| Some((m["name"].as_str()?.to_string(), m["size"].as_u64().unwrap_or(0))))
        .collect()
}

pub async fn ollama_unload(http: &reqwest::Client, base: &str, name: &str) {
    let _ = post_json(http, &format!("{base}/api/generate"), &json!({"model": name, "keep_alive": 0}), 30).await;
}

/// KV bytes per token from GGUF metadata, when Ollama exposes it.
fn kv_from_info(info: &Value) -> Option<u64> {
    let arch = info["general.architecture"].as_str()?;
    let n = |k: &str| info[format!("{arch}.{k}")].as_u64();
    let layers = n("block_count")?;
    let heads = n("attention.head_count")?;
    let kv_heads = n("attention.head_count_kv").unwrap_or(heads);
    let head_dim = n("attention.key_length").or_else(|| n("embedding_length").map(|e| e / heads.max(1)))?;
    Some(2 * layers * kv_heads * head_dim * 2)
}

pub async fn inventory(http: &reqwest::Client, ep: &Endpoints) -> Vec<Model> {
    let mut out = Vec::new();
    let loaded = ollama_loaded(http, &ep.ollama).await;
    let tags = get_json(http, &format!("{}/api/tags", ep.ollama)).await.and_then(|v| v["models"].as_array().cloned()).unwrap_or_default();
    for t in tags {
        let Some(name) = t["name"].as_str().map(str::to_string) else { continue };
        // OpenAI models are never used (gpt-oss weights included).
        if catalog::is_openai(&name) || t["details"]["family"].as_str().map(|f| f.to_ascii_lowercase().starts_with("gpt")).unwrap_or(false) {
            continue;
        }
        let size = t["size"].as_u64().unwrap_or(0);
        // Hosted models proxied by Ollama ("…-cloud", remote_host): not local,
        // not free of egress — never selected.
        let local = t.get("remote_host").map(|h| h.is_null()).unwrap_or(true) && !name.contains("cloud") && size > 0;
        let show = post_json(http, &format!("{}/api/show", ep.ollama), &json!({"model": name}), 20).await.unwrap_or(Value::Null);
        let caps: Vec<String> = show["capabilities"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(str::to_string)).collect()).unwrap_or_default();
        let known = catalog::lookup(&name);
        let tools = if caps.is_empty() { known.map(|k| k.tools).unwrap_or(false) } else { caps.iter().any(|c| c == "tools") };
        if !caps.is_empty() && !caps.iter().any(|c| c == "completion") {
            continue; // embedding-only models
        }
        let kv = kv_from_info(&show["model_info"]).or(known.map(|k| k.kv)).unwrap_or(150_000);
        let family = known.map(|k| k.family.to_string()).or_else(|| t["details"]["family"].as_str().map(str::to_string)).unwrap_or_default();
        let quality = known.map(|k| k.quality).unwrap_or_else(|| {
            let p: f32 = t["details"]["parameter_size"].as_str().and_then(|s| s.trim_end_matches(['B', 'b']).parse().ok()).unwrap_or(1.0);
            (p * 8.0).min(70.0) as u8
        });
        out.push(Model {
            loaded: loaded.iter().find(|(n, _)| *n == name).map(|(_, b)| *b),
            estimate: catalog::estimate(size, kv, ep.ctx, ep.kv_factor),
            license: known.map(|k| k.license.to_string()).unwrap_or_else(|| "see model card".into()),
            id: name,
            backend: Backend::Ollama,
            family,
            tools,
            quality,
            local,
            managed: true,
        });
    }
    if let Some(base) = &ep.amenti {
        if get_json(http, &format!("{base}/health")).await.is_some() {
            // candle runs the safetensors in f32: twice the bf16 file.
            let weights: u64 = ep
                .amenti_model_dir
                .as_deref()
                .map(|d| dir_bytes(d, "safetensors"))
                .filter(|b| *b > 0)
                .unwrap_or(1_500_000_000);
            let est = weights * 2 + (500 << 20);
            out.push(Model {
                id: "amenti".into(),
                backend: Backend::Amenti,
                family: "AmentI (Qwen3 + ThotBook knowledge)".into(),
                license: "Apache-2.0".into(),
                tools: false,
                quality: 20,
                estimate: est,
                loaded: Some(est),
                local: true,
                managed: false,
            });
        }
    }
    out
}

fn dir_bytes(dir: &Path, ext: &str) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(ext))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// Download a model (blocking until done).
pub async fn ollama_pull(http: &reqwest::Client, base: &str, name: &str) -> Result<(), String> {
    let r = http
        .post(format!("{base}/api/pull"))
        .json(&json!({"model": name, "stream": false}))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let v: Value = r.json().await.map_err(|e| e.to_string())?;
    match v["status"].as_str() {
        Some("success") => Ok(()),
        _ => Err(v.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_from_gguf_metadata() {
        let info = json!({"general.architecture": "llama", "llama.block_count": 28, "llama.attention.head_count": 24,
                          "llama.attention.head_count_kv": 8, "llama.embedding_length": 3072});
        assert_eq!(kv_from_info(&info), Some(2 * 28 * 8 * 128 * 2));
    }
}
