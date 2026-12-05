//! Embedding backends.
//!
//! `llm-rag` already has an Ollama embedder, but depending on it would drag
//! candle (and a multi-minute build) into a crate that is otherwise pure
//! numerics. The trait here is three lines, and keeping it local means
//! `llm-video` builds and tests on a machine with no model and no network —
//! which is what [`HashEmbedder`] is for.

use crate::error::{Result, VideoError};

/// Anything that turns text into an L2-normalised vector.
pub trait Embedder: Send {
    fn embed(&mut self, text: &str) -> Result<Vec<f32>>;

    /// Embed a batch, preserving order.
    fn embed_all(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

pub const DEFAULT_MODEL: &str = "nomic-embed-text";
// 127.0.0.1 rather than "localhost": macOS clients race ::1 and 127.0.0.1 per
// RFC 8305 and Ollama binds IPv4 only, so the name costs a timeout per call.
pub const DEFAULT_URL: &str = "http://127.0.0.1:11434";

/// Ollama `/api/embed`, the same backend `thotbook rag build` uses.
pub struct HttpEmbedder {
    agent: ureq::Agent,
    url: String,
    model: String,
    dim: Option<usize>,
}

#[derive(serde::Deserialize)]
struct EmbedResponse {
    #[serde(default)]
    embeddings: Vec<Vec<f32>>,
    #[serde(default)]
    embedding: Vec<f32>,
}

impl HttpEmbedder {
    pub fn from_env() -> Self {
        let url = std::env::var("THOTBOOK_EMBED_URL").unwrap_or_else(|_| DEFAULT_URL.to_string());
        let model =
            std::env::var("THOTBOOK_EMBED_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
        Self::new(&url, &model)
    }

    pub fn new(url: &str, model: &str) -> Self {
        Self {
            agent: ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(5))
                .timeout(std::time::Duration::from_secs(30))
                .build(),
            url: url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            dim: None,
        }
    }

    /// Fail fast, before a long run, if nothing is listening.
    pub fn preflight(&mut self) -> Result<usize> {
        Ok(self.embed("preflight")?.len())
    }
}

impl Embedder for HttpEmbedder {
    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        const MAX_CHARS: usize = 2000;
        let clamped = if text.chars().count() > MAX_CHARS {
            let end = text
                .char_indices()
                .nth(MAX_CHARS)
                .map(|(i, _)| i)
                .unwrap_or(text.len());
            &text[..end]
        } else {
            text
        };

        let body = serde_json::json!({ "model": self.model, "input": clamped });
        let mut last = String::new();
        let mut parsed: Option<EmbedResponse> = None;
        for attempt in 0..3 {
            match self
                .agent
                .post(&format!("{}/api/embed", self.url))
                .send_json(&body)
            {
                Ok(resp) => match resp.into_json::<EmbedResponse>() {
                    Ok(r) => {
                        parsed = Some(r);
                        break;
                    }
                    Err(e) => last = format!("decoding response: {e}"),
                },
                Err(e) => {
                    last = e.to_string();
                    std::thread::sleep(std::time::Duration::from_millis(300 * (attempt + 1)));
                }
            }
        }
        let parsed = parsed.ok_or_else(|| {
            VideoError::Embedding(format!(
                "POST {}/api/embed failed after 3 attempts: {last}",
                self.url
            ))
        })?;

        let mut v = parsed
            .embeddings
            .into_iter()
            .next()
            .unwrap_or(parsed.embedding);
        if v.is_empty() {
            return Err(VideoError::Embedding(format!(
                "model '{}' returned a zero-length embedding — it is probably a \
                 generative model. Try THOTBOOK_EMBED_MODEL=nomic-embed-text",
                self.model
            )));
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        match self.dim {
            None => self.dim = Some(v.len()),
            Some(d) if d != v.len() => {
                return Err(VideoError::Embedding(format!(
                    "dimension changed mid-run: {d} then {}",
                    v.len()
                )))
            }
            _ => {}
        }
        Ok(v)
    }
}

/// A deterministic hashed bag-of-words embedder.
///
/// Not a semantic model and never presented as one: it exists so the pipeline,
/// its tests and the showcase fixtures run with no model loaded. It does carry
/// real lexical signal — two windows sharing vocabulary get a high cosine — so
/// the geometry it produces is meaningful enough to exercise and to demo.
pub struct HashEmbedder {
    pub dim: usize,
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self { dim: 256 }
    }
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(8) }
    }
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Lowercase, strip punctuation, drop one-character tokens. Shared with the
/// keyword extractor so "Fisher," and "fisher" are the same term everywhere.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
        .map(|w| {
            w.trim_matches(|c: char| c == '-' || c == '\'')
                .to_lowercase()
        })
        .filter(|w| w.chars().count() > 1)
        .collect()
}

impl Embedder for HashEmbedder {
    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let mut v = vec![0.0f32; self.dim];
        // Function words would otherwise dominate: two unrelated French
        // transcripts share "de la que nous donc" and nothing else, and the
        // cosine between them would read as topical similarity.
        let tokens: Vec<String> = tokenize(text)
            .into_iter()
            .filter(|t| !crate::topics::is_stopword(t))
            .collect();
        for t in &tokens {
            let h = fnv1a(t);
            let idx = (h % self.dim as u64) as usize;
            // Signed hashing keeps unrelated collisions from always adding up.
            let sign = if (h >> 63) & 1 == 1 { -1.0 } else { 1.0 };
            v[idx] += sign;
        }
        // Bigrams add a little word order, which matters for "information
        // geometry" vs "geometry of information gain".
        for pair in tokens.windows(2) {
            let h = fnv1a(&format!("{}_{}", pair[0], pair[1]));
            let idx = (h % self.dim as u64) as usize;
            let sign = if (h >> 63) & 1 == 1 { -1.0 } else { 1.0 };
            v[idx] += 0.5 * sign;
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            v[0] = 1.0;
        }
        Ok(v)
    }
}

/// Build the embedder named by `THOTBOOK_VIDEO_EMBEDDER` (`http` or `hash`),
/// defaulting to HTTP with an automatic fall back to hashing when the backend
/// is unreachable — a demo that cannot reach Ollama should still produce a
/// course, and say which embedder produced it.
pub fn from_env_with_fallback() -> (Box<dyn Embedder>, &'static str) {
    match std::env::var("THOTBOOK_VIDEO_EMBEDDER").as_deref() {
        Ok("hash") => (Box::new(HashEmbedder::default()), "hash"),
        _ => {
            let mut http = HttpEmbedder::from_env();
            match http.preflight() {
                Ok(_) => (Box::new(http), "http"),
                Err(e) => {
                    tracing::warn!(error = %e, "embedding backend unreachable, falling back to the hashed embedder");
                    (Box::new(HashEmbedder::default()), "hash")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infogeom::cosine;

    #[test]
    fn hash_embeddings_are_unit_norm() {
        let mut e = HashEmbedder::default();
        let v = e.embed("la géométrie de l'information").unwrap();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5, "norm {n}");
    }

    #[test]
    fn hash_embeddings_are_deterministic() {
        let mut a = HashEmbedder::default();
        let mut b = HashEmbedder::default();
        assert_eq!(
            a.embed("Fisher metric").unwrap(),
            b.embed("Fisher metric").unwrap()
        );
    }

    #[test]
    fn shared_vocabulary_beats_unrelated_text() {
        let mut e = HashEmbedder::new(512);
        let a = e
            .embed("the Fisher information metric on the statistical manifold")
            .unwrap();
        let b = e
            .embed("the Fisher metric and the statistical manifold of distributions")
            .unwrap();
        let c = e
            .embed("recette de cuisine pour un gâteau au chocolat fondant")
            .unwrap();
        assert!(
            cosine(&a, &b) > cosine(&a, &c),
            "{} vs {}",
            cosine(&a, &b),
            cosine(&a, &c)
        );
    }

    #[test]
    fn empty_text_still_yields_a_unit_vector() {
        let mut e = HashEmbedder::default();
        let v = e.embed("").unwrap();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5);
    }

    #[test]
    fn tokenize_folds_case_and_punctuation() {
        assert_eq!(
            tokenize("Fisher, Rao — l'information!"),
            vec!["fisher", "rao", "l'information"]
        );
    }
}
