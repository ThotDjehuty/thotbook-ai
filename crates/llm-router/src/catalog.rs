//! Free, open-weight models the router knows how to size and rank. Anything
//! else Ollama has locally is still used, with a conservative estimate.
//!
//! `kv` = KV-cache bytes per token of context at f16 = 2 (K, V) × layers ×
//! KV heads × head dim × 2 bytes (halved when Ollama runs a q8_0 cache).

#[derive(Debug, Clone, Copy)]
pub struct Known {
    /// Ollama tag (`name:size`).
    pub tag: &'static str,
    pub family: &'static str,
    pub license: &'static str,
    pub params_b: f32,
    /// Tool calling (agents need it).
    pub tools: bool,
    /// Rough capability rank, 0–100 (agentic use on a CPU).
    pub quality: u8,
    pub kv: u64,
    /// Download size, bytes (Q4_K_M as published by Ollama).
    pub download: u64,
}

const fn kv(layers: u64, kv_heads: u64, head_dim: u64) -> u64 {
    2 * layers * kv_heads * head_dim * 2
}

const GB: u64 = 1_000_000_000;

pub const KNOWN: &[Known] = &[
    Known { tag: "llama3.1:8b", family: "Llama 3.1", license: "Llama 3.1 Community", params_b: 8.0, tools: true, quality: 80, kv: kv(32, 8, 128), download: 49 * GB / 10 },
    Known { tag: "qwen2.5-coder:7b", family: "Qwen2.5 Coder", license: "Apache-2.0", params_b: 7.6, tools: true, quality: 78, kv: kv(28, 4, 128), download: 47 * GB / 10 },
    Known { tag: "granite3.3:8b", family: "Granite 3.3", license: "Apache-2.0", params_b: 8.2, tools: true, quality: 76, kv: kv(40, 8, 128), download: 49 * GB / 10 },
    Known { tag: "mistral:7b", family: "Mistral", license: "Apache-2.0", params_b: 7.2, tools: true, quality: 70, kv: kv(32, 8, 128), download: 41 * GB / 10 },
    Known { tag: "qwen3:4b", family: "Qwen3", license: "Apache-2.0", params_b: 4.0, tools: true, quality: 70, kv: kv(36, 8, 128), download: 25 * GB / 10 },
    // Ranked below Llama 3.2: under opencode's ~11k-token prompt it wrote its
    // tool call as JSON text instead of a structured call (2026-12-05).
    Known { tag: "phi4-mini:3.8b", family: "Phi-4 mini", license: "MIT", params_b: 3.8, tools: true, quality: 55, kv: kv(32, 8, 128), download: 25 * GB / 10 },
    Known { tag: "gemma3:4b", family: "Gemma 3", license: "Gemma", params_b: 4.3, tools: false, quality: 62, kv: kv(34, 4, 256), download: 33 * GB / 10 },
    Known { tag: "llama3.2:3b", family: "Llama 3.2", license: "Llama 3.2 Community", params_b: 3.2, tools: true, quality: 60, kv: kv(28, 8, 128), download: 20 * GB / 10 },
    Known { tag: "granite3.3:2b", family: "Granite 3.3", license: "Apache-2.0", params_b: 2.5, tools: true, quality: 52, kv: kv(40, 8, 64), download: 15 * GB / 10 },
    Known { tag: "qwen3:1.7b", family: "Qwen3", license: "Apache-2.0", params_b: 1.7, tools: true, quality: 45, kv: kv(28, 8, 128), download: 14 * GB / 10 },
    Known { tag: "llama3.2:1b", family: "Llama 3.2", license: "Llama 3.2 Community", params_b: 1.2, tools: true, quality: 38, kv: kv(16, 8, 64), download: 13 * GB / 10 },
    Known { tag: "smollm2:1.7b", family: "SmolLM2", license: "Apache-2.0", params_b: 1.7, tools: true, quality: 35, kv: kv(24, 32, 64), download: 18 * GB / 10 },
];

/// Ollama answers `phi4-mini` and `phi4-mini:latest` for `phi4-mini:3.8b`.
pub fn lookup(tag: &str) -> Option<&'static Known> {
    let base = tag.trim_end_matches(":latest");
    KNOWN.iter().find(|k| k.tag == tag || k.tag == base || k.tag.split(':').next() == Some(base))
}

/// Runtime footprint of a GGUF model: weights + KV cache for `ctx` tokens +
/// compute buffers. `kv_factor` is 1.0 for an f16 cache, 0.5 for q8_0.
pub fn estimate(weights: u64, kv_per_token: u64, ctx: u64, kv_factor: f64) -> u64 {
    let kv = (kv_per_token as f64 * ctx as f64 * kv_factor) as u64;
    weights + weights / 10 + kv + 300 * (1 << 20)
}

/// The models worth pulling when RAM allows `budget` bytes for one model,
/// best first, at most one per family — so the router has several to run in
/// parallel and is never limited to one vendor.
pub fn recommended(budget: u64, ctx: u64, kv_factor: f64) -> Vec<&'static Known> {
    let mut out: Vec<&'static Known> = Vec::new();
    let mut ranked: Vec<&'static Known> = KNOWN.iter().filter(|k| k.tools).collect();
    ranked.sort_by(|a, b| b.quality.cmp(&a.quality));
    for k in ranked {
        if estimate(k.download, k.kv, ctx, kv_factor) <= budget && !out.iter().any(|o| o.family == k.family) {
            out.push(k);
        }
    }
    out
}

/// OpenAI models are never used by thotbook-ai — not even open weights
/// (gpt-oss). Same rule as `llm_knowledge::egress::is_openai`.
pub fn is_openai(name: &str) -> bool {
    let s = name.trim().to_ascii_lowercase();
    if s.starts_with("openai/") || s.starts_with("openai:") {
        return true;
    }
    let base = s.rsplit('/').next().unwrap_or(&s);
    let base = base.split(':').next().unwrap_or(base);
    const PREFIXES: &[&str] = &["gpt-", "gpt_", "gpt4", "gpt3", "gptoss", "chatgpt", "codex", "text-embedding-3", "text-embedding-ada", "whisper", "dall-e", "davinci", "babbage", "tts-1", "sora"];
    if PREFIXES.iter().any(|p| base.starts_with(p)) {
        return true;
    }
    let b = base.as_bytes();
    b.len() >= 2 && b[0] == b'o' && b[1].is_ascii_digit() && (b.len() == 2 || matches!(b[2], b'-' | b'.' | b'_'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_accepts_ollama_aliases() {
        assert_eq!(lookup("phi4-mini:latest").map(|k| k.tag), Some("phi4-mini:3.8b"));
        assert_eq!(lookup("llama3.2:3b").map(|k| k.family), Some("Llama 3.2"));
        assert!(lookup("unknown-model:1b").is_none());
    }

    #[test]
    fn no_openai_model_ever() {
        for bad in ["gpt-oss:20b", "gpt-oss:120b", "openai/gpt-5-nano", "o3-mini", "o4-mini:latest", "codex-mini"] {
            assert!(is_openai(bad), "{bad}");
        }
        for ok in ["llama3.2:3b", "olmo2:7b", "phi4-mini:3.8b", "granite3.3:2b", "qwen3:4b"] {
            assert!(!is_openai(ok), "{ok}");
        }
        assert!(KNOWN.iter().all(|k| !is_openai(k.tag)));
    }

    #[test]
    fn recommended_fits_and_is_diverse() {
        let r = recommended(5 * GB, 16384, 0.5);
        assert!(!r.is_empty());
        for k in &r {
            assert!(estimate(k.download, k.kv, 16384, 0.5) <= 5 * GB);
        }
        let mut fam: Vec<_> = r.iter().map(|k| k.family).collect();
        fam.dedup();
        assert_eq!(fam.len(), r.len());
        assert!(r.iter().any(|k| !k.family.starts_with("Qwen")), "not only Qwen");
    }
}
