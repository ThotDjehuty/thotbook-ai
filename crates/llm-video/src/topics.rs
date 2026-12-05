//! Naming what the geometry found, and pulling the references out.
//!
//! The clustering says *that* windows 12–19 are one topic; it cannot say the
//! topic is "the Fisher metric as a pullback of the Euclidean metric". That is
//! the LLM's job, and only that: the model never decides the boundaries, it
//! labels regions the geometry already fixed. Keeping the two apart is what
//! makes the output reproducible — rerunning with a different model changes
//! the prose, never the structure.
//!
//! Every LLM call degrades to a deterministic lexical fallback, so a machine
//! with no model still produces a usable (if plainer) course.

use std::collections::HashMap;

use crate::embed::tokenize;
use crate::error::{Result, VideoError};
use crate::infogeom;
use crate::transcript::{hhmmss, Window};

// --------------------------------------------------------------------------- //
// LLM client
// --------------------------------------------------------------------------- //

/// An OpenAI-compatible chat endpoint — `llm-serve` on :8100, or Ollama, or
/// anything else speaking the same shape.
pub struct LlmClient {
    agent: ureq::Agent,
    url: String,
    model: String,
    api_key: Option<String>,
    /// When false, every call short-circuits to the lexical fallback.
    pub enabled: bool,
}

impl LlmClient {
    pub fn from_env() -> Self {
        let url = std::env::var("THOTBOOK_LLM_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8100".to_string());
        let model = std::env::var("THOTBOOK_LLM_MODEL").unwrap_or_else(|_| "thotbook".to_string());
        let enabled = std::env::var("THOTBOOK_VIDEO_NO_LLM").is_err();
        Self {
            agent: ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(5))
                .timeout(std::time::Duration::from_secs(180))
                .build(),
            url: url.trim_end_matches('/').to_string(),
            model,
            api_key: std::env::var("THOTBOOK_LLM_API_KEY").ok(),
            enabled,
        }
    }

    pub fn disabled() -> Self {
        let mut c = Self::from_env();
        c.enabled = false;
        c
    }

    /// One chat completion. Returns the assistant message content.
    pub fn complete(&self, system: &str, user: &str) -> Result<String> {
        if !self.enabled {
            return Err(VideoError::Llm("llm disabled".into()));
        }
        let body = serde_json::json!({
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        });
        let mut req = self
            .agent
            .post(&format!("{}/v1/chat/completions", self.url))
            .set("content-type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.set("authorization", &format!("Bearer {key}"));
        }
        let resp = req
            .send_json(&body)
            .map_err(|e| VideoError::Llm(format!("POST {}/v1/chat/completions: {e}", self.url)))?;
        let v: serde_json::Value = resp
            .into_json()
            .map_err(|e| VideoError::Llm(format!("decoding completion: {e}")))?;
        v["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.trim().to_string())
            .ok_or_else(|| VideoError::Llm(format!("no content in response: {v}")))
    }

    /// A completion expected to be JSON, tolerating a fenced code block around it.
    pub fn complete_json(&self, system: &str, user: &str) -> Result<serde_json::Value> {
        let raw = self.complete(system, user)?;
        let cleaned = strip_fence(&raw);
        serde_json::from_str(&cleaned)
            .map_err(|e| VideoError::Llm(format!("model did not return JSON ({e}): {raw}")))
    }
}

fn strip_fence(s: &str) -> String {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim().to_string();
        }
    }
    // A model that chatted before the JSON: take the outermost braces.
    if let (Some(a), Some(b)) = (t.find('{'), t.rfind('}')) {
        if b > a {
            return t[a..=b].to_string();
        }
    }
    t.to_string()
}

// --------------------------------------------------------------------------- //
// Topics
// --------------------------------------------------------------------------- //

/// A contiguous stretch of video on one subject.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Segment {
    pub id: usize,
    pub start: f32,
    pub end: f32,
    /// Window indices making up this segment.
    pub windows: Vec<usize>,
    /// Barycentre of the segment's windows on the topic simplex.
    pub distribution: Vec<f32>,
    /// Anchor carrying the most mass.
    pub dominant_topic: usize,
    /// Entropy of `distribution`, in nats: low = one clean concept, high = a
    /// passage that mixes several.
    pub entropy: f32,
    pub url: String,
    pub timecode: String,
}

/// A named topic: one anchor of the simplex, described in words.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Topic {
    pub id: usize,
    pub label: String,
    pub summary: String,
    pub keywords: Vec<String>,
    /// Share of total speaking time, i.e. the topic's marginal probability.
    pub share: f32,
    /// Segments where this topic dominates.
    pub segments: Vec<usize>,
    /// Where it is best explained: the segment with the most mass on it.
    pub best_entry: Option<String>,
}

/// Group windows into segments at the detected boundaries.
///
/// `k` is the number of *real* topics: the trailing background coordinate is
/// excluded from `dominant_topic`, because "mostly unrelated to every anchor"
/// is a property of the segment, not a topic you can write a chapter about.
pub fn segments_from_boundaries(
    windows: &[Window],
    points: &[Vec<f32>],
    boundaries: &[infogeom::Boundary],
    video_id: &str,
    k: usize,
) -> Vec<Segment> {
    let mut cuts: Vec<usize> = boundaries.iter().map(|b| b.index).collect();
    cuts.insert(0, 0);
    cuts.push(windows.len());
    cuts.dedup();

    let mut out = Vec::new();
    for (id, pair) in cuts.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        if b <= a {
            continue;
        }
        let members: Vec<usize> = (a..b).collect();
        let dist = infogeom::frechet_mean(&points[a..b], None);
        let real = k.min(dist.len());
        let dominant = dist[..real]
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let start = windows[a].start;
        let end = windows[b - 1].end;
        out.push(Segment {
            id,
            start,
            end,
            windows: members,
            entropy: infogeom::entropy(&dist),
            distribution: dist,
            dominant_topic: dominant,
            url: crate::fetch::watch_url(video_id, Some(start)),
            timecode: hhmmss(start),
        });
    }
    out
}

/// Marginal topic distribution over the whole video, weighted by duration.
///
/// Weighting by seconds rather than window count is what makes the number
/// readable as "share of the video": windows overlap, and a dense passage
/// would otherwise count twice.
pub fn topic_shares(segments: &[Segment], k: usize) -> Vec<f32> {
    let mut shares = vec![0.0f32; k];
    let mut total = 0.0f32;
    for s in segments {
        let w = (s.end - s.start).max(0.0);
        total += w;
        for (i, p) in s.distribution.iter().enumerate() {
            shares[i] += w * p;
        }
    }
    if total > 0.0 {
        for s in shares.iter_mut() {
            *s /= total;
        }
    }
    infogeom::normalise(&shares)
}

/// Terms that distinguish a cluster from the rest of the video (TF-IDF with the
/// other clusters as the document collection).
pub fn distinctive_terms(cluster_text: &str, all_texts: &[String], n: usize) -> Vec<String> {
    let stop = stopwords();
    let tf: HashMap<String, f32> = {
        let mut m: HashMap<String, f32> = HashMap::new();
        for t in tokenize(cluster_text) {
            if stop.contains(t.as_str()) || t.chars().all(|c| c.is_numeric()) {
                continue;
            }
            *m.entry(t).or_insert(0.0) += 1.0;
        }
        m
    };
    if tf.is_empty() {
        return Vec::new();
    }
    let max_tf = tf.values().cloned().fold(0.0f32, f32::max).max(1.0);
    let n_docs = all_texts.len().max(1) as f32;

    let mut scored: Vec<(String, f32)> = tf
        .into_iter()
        .map(|(term, count)| {
            let df = all_texts
                .iter()
                .filter(|d| d.to_lowercase().contains(&term))
                .count()
                .max(1) as f32;
            let idf = (n_docs / df).ln() + 1.0;
            (term, (0.5 + 0.5 * count / max_tf) * idf)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().take(n).map(|(t, _)| t).collect()
}

/// Name and summarise each topic.
///
/// `cluster_texts[i]` is the concatenated speech that landed on anchor `i`.
pub fn label_topics(
    llm: &LlmClient,
    cluster_texts: &[String],
    shares: &[f32],
    segments: &[Segment],
    language: &str,
) -> Vec<Topic> {
    let mut topics = Vec::with_capacity(cluster_texts.len());

    for (id, text) in cluster_texts.iter().enumerate() {
        let keywords = distinctive_terms(text, cluster_texts, 8);
        let mine: Vec<usize> = segments
            .iter()
            .filter(|s| s.dominant_topic == id)
            .map(|s| s.id)
            .collect();
        let best_entry = segments
            .iter()
            .filter(|s| s.distribution.get(id).copied().unwrap_or(0.0) > 0.0)
            .max_by(|a, b| a.distribution[id].total_cmp(&b.distribution[id]))
            .map(|s| s.url.clone());

        let (label, summary) = match label_one(llm, text, &keywords, language) {
            Ok(pair) => pair,
            Err(e) => {
                tracing::debug!(topic = id, error = %e, "llm labelling failed, using keywords");
                (
                    keywords
                        .iter()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" · "),
                    first_sentences(text, 2),
                )
            }
        };

        topics.push(Topic {
            id,
            label: if label.is_empty() {
                format!("Thème {}", id + 1)
            } else {
                label
            },
            summary,
            keywords,
            share: shares.get(id).copied().unwrap_or(0.0),
            segments: mine,
            best_entry,
        });
    }
    topics
}

fn label_one(
    llm: &LlmClient,
    text: &str,
    keywords: &[String],
    language: &str,
) -> Result<(String, String)> {
    let system = "Tu es un assistant de recherche. Tu réponds uniquement en JSON valide, \
                  sans texte autour. Tu ne inventes rien qui ne soit pas dans l'extrait.";
    let excerpt: String = text.chars().take(6000).collect();
    let user = format!(
        "Voici la transcription d'un passage de vidéo (langue: {language}).\n\
         Termes distinctifs détectés: {}.\n\n\
         Donne un JSON avec:\n\
         - \"label\": un titre de 3 à 7 mots nommant le concept traité;\n\
         - \"summary\": 2 à 3 phrases expliquant le contenu sémantique du passage, \
           au niveau d'un cours de master.\n\n\
         Transcription:\n{excerpt}",
        keywords.join(", ")
    );
    let v = llm.complete_json(system, &user)?;
    let label = v["label"].as_str().unwrap_or_default().trim().to_string();
    let summary = v["summary"].as_str().unwrap_or_default().trim().to_string();
    if label.is_empty() && summary.is_empty() {
        return Err(VideoError::Llm("empty label and summary".into()));
    }
    Ok((label, summary))
}

fn first_sentences(text: &str, n: usize) -> String {
    let mut out = String::new();
    let mut count = 0;
    for part in text.split_inclusive(['.', '!', '?']) {
        out.push_str(part);
        count += 1;
        if count >= n || out.len() > 400 {
            break;
        }
    }
    out.trim().to_string()
}

// --------------------------------------------------------------------------- //
// References
// --------------------------------------------------------------------------- //

/// A work cited inside the video — spoken or on a slide.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Reference {
    pub kind: RefKind,
    /// As it appears, normalised.
    pub raw: String,
    /// Seconds into the video where it was mentioned.
    pub at: f32,
    pub timecode: String,
    pub url: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    ArXiv,
    Doi,
    AuthorYear,
    Url,
    Book,
}

/// Pull citations out of the transcript by pattern.
///
/// Deliberately regex-first: spoken references are formulaic ("Amari 1985",
/// "arXiv one two zero three point…"), and a pattern match carries a timecode
/// the LLM would have to be trusted to preserve. The LLM pass in
/// [`enrich_references`] only adds what the patterns cannot see.
pub fn extract_references(cues: &[crate::transcript::Cue]) -> Vec<Reference> {
    use fancy_regex::Regex;

    let arxiv = Regex::new(r"(?i)arxiv[:\s]*(\d{4}\.\d{4,5})").unwrap();
    let doi = Regex::new(r"(?i)\b(10\.\d{4,9}/[-._;()/:a-z0-9]+)\b").unwrap();
    let url = Regex::new(r"(?i)\bhttps?://[^\s)]+").unwrap();
    // "Amari (1985)", "Amari et al. 2016", "Cover and Thomas, 2006"
    let author_year =
        Regex::new(r"\b([A-Z][\p{L}'’-]+(?:\s+(?:et\s+al\.?|and|&|et)\s+[A-Z][\p{L}'’-]+)?)[,\s]*\(?((?:1[89]|20)\d{2})\)?")
            .unwrap();

    let mut out: Vec<Reference> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for cue in cues {
        let t = &cue.text;
        let mut push = |kind: RefKind, raw: String, link: Option<String>| {
            let key = (kind, raw.to_lowercase());
            if seen.insert(key) {
                out.push(Reference {
                    kind,
                    raw,
                    at: cue.start,
                    timecode: hhmmss(cue.start),
                    url: link,
                });
            }
        };

        for c in arxiv.captures_iter(t).flatten() {
            if let Some(m) = c.get(1) {
                let id = m.as_str().to_string();
                push(
                    RefKind::ArXiv,
                    format!("arXiv:{id}"),
                    Some(format!("https://arxiv.org/abs/{id}")),
                );
            }
        }
        for c in doi.captures_iter(t).flatten() {
            if let Some(m) = c.get(1) {
                let id = m.as_str().trim_end_matches('.').to_string();
                push(
                    RefKind::Doi,
                    format!("doi:{id}"),
                    Some(format!("https://doi.org/{id}")),
                );
            }
        }
        for c in url.captures_iter(t).flatten() {
            if let Some(m) = c.get(0) {
                let u = m.as_str().trim_end_matches(['.', ',']).to_string();
                push(RefKind::Url, u.clone(), Some(u));
            }
        }
        for c in author_year.captures_iter(t).flatten() {
            if let (Some(a), Some(y)) = (c.get(1), c.get(2)) {
                let author = a.as_str().trim();
                // Reject sentence-initial noise like "Nous 2020".
                if author.chars().count() < 3
                    || STOP_AUTHORS.contains(&author.to_lowercase().as_str())
                {
                    continue;
                }
                push(
                    RefKind::AuthorYear,
                    format!("{author} ({})", y.as_str()),
                    None,
                );
            }
        }
    }
    out
}

const STOP_AUTHORS: &[&str] = &[
    "nous",
    "vous",
    "ils",
    "elles",
    "donc",
    "mais",
    "alors",
    "the",
    "this",
    "that",
    "and",
    "then",
    "here",
    "there",
    "when",
    "what",
    "with",
    "janvier",
    "février",
    "mars",
    "avril",
    "juin",
    "juillet",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
];

/// Ask the model for references the patterns missed — a book named without a
/// year, a theorem attributed in passing. Returns only what it marks as
/// explicitly mentioned; anything else is dropped.
pub fn enrich_references(
    llm: &LlmClient,
    transcript_text: &str,
    found: &[Reference],
) -> Vec<Reference> {
    if !llm.enabled {
        return Vec::new();
    }
    let system = "Tu extrais des références bibliographiques explicitement citées. \
                  Réponds uniquement en JSON: {\"references\":[{\"raw\":\"...\",\"kind\":\"book|author_year\"}]}. \
                  N'invente aucune référence: si rien n'est cité, renvoie une liste vide.";
    let excerpt: String = transcript_text.chars().take(12000).collect();
    let known: Vec<&str> = found.iter().map(|r| r.raw.as_str()).collect();
    let user = format!(
        "Références déjà détectées (ne pas répéter): {}.\n\nTranscription:\n{excerpt}",
        known.join(", ")
    );

    let Ok(v) = llm.complete_json(system, &user) else {
        return Vec::new();
    };
    let Some(arr) = v["references"].as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|r| {
            let raw = r["raw"].as_str()?.trim().to_string();
            if raw.is_empty() || found.iter().any(|f| f.raw.eq_ignore_ascii_case(&raw)) {
                return None;
            }
            // Only keep it if the words really occur in the transcript.
            let head: String = raw.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
            if !transcript_text
                .to_lowercase()
                .contains(&head.to_lowercase())
            {
                return None;
            }
            let kind = match r["kind"].as_str() {
                Some("book") => RefKind::Book,
                _ => RefKind::AuthorYear,
            };
            Some(Reference {
                kind,
                raw,
                at: 0.0,
                timecode: String::new(),
                url: None,
            })
        })
        .collect()
}

/// Is this a function word? Shared with the hashed embedder so the lexical
/// path and the keyword extractor agree on what carries no topic.
pub fn is_stopword(t: &str) -> bool {
    stopwords().contains(t)
}

fn stopwords() -> std::collections::HashSet<&'static str> {
    [
        "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "que", "qui", "quoi",
        "dans", "pour", "par", "sur", "avec", "sans", "est", "sont", "été", "être", "avoir", "on",
        "nous", "vous", "ils", "elles", "il", "elle", "je", "tu", "ce", "cette", "ces", "cela",
        "ça", "donc", "mais", "alors", "comme", "plus", "moins", "très", "tout", "tous", "toute",
        "aussi", "bien", "peu", "faire", "fait", "voilà", "voici", "ici", "là", "en", "au", "aux",
        "se", "sa", "son", "ses", "leur", "leurs", "ne", "pas", "si", "quand", "the", "a", "an",
        "of", "and", "or", "to", "in", "on", "for", "with", "that", "this", "it", "is", "are",
        "was", "were", "be", "been", "as", "at", "by", "from", "we", "you", "they", "he", "she",
        "but", "so", "if", "then", "there", "here", "what", "which", "can", "will", "just", "like",
        "about", "into", "out", "up", "do", "does", "did", "not",
    ]
    .into_iter()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Cue;

    fn cue(start: f32, text: &str) -> Cue {
        Cue {
            start,
            duration: 3.0,
            text: text.into(),
        }
    }

    #[test]
    fn arxiv_doi_and_url_are_extracted_with_timecodes() {
        let cues = vec![
            cue(10.0, "voir arXiv 1609.04747 pour la descente de gradient"),
            cue(65.0, "le papier doi:10.1088/1742-5468/ab3195 détaille ça"),
            cue(120.0, "tout est sur https://arxiv.org/abs/1802.01396 ."),
        ];
        let refs = extract_references(&cues);
        assert!(refs
            .iter()
            .any(|r| r.raw == "arXiv:1609.04747" && r.kind == RefKind::ArXiv));
        assert!(refs.iter().any(|r| r.kind == RefKind::Doi));
        let u = refs.iter().find(|r| r.kind == RefKind::Url).unwrap();
        assert_eq!(
            u.raw, "https://arxiv.org/abs/1802.01396",
            "trailing period kept"
        );
        assert_eq!(u.timecode, "2:00");
    }

    #[test]
    fn author_year_is_extracted_but_common_words_are_not() {
        let cues = vec![
            cue(5.0, "comme l'a montré Amari (1985) dans son livre"),
            cue(9.0, "Cover and Thomas, 2006, chapitre 2"),
            cue(30.0, "Nous 2020 avons vu que"),
        ];
        let refs = extract_references(&cues);
        assert!(refs.iter().any(|r| r.raw == "Amari (1985)"));
        assert!(refs.iter().any(|r| r.raw.starts_with("Cover and Thomas")));
        assert!(
            !refs
                .iter()
                .any(|r| r.raw.to_lowercase().starts_with("nous")),
            "stop-word author leaked: {refs:?}"
        );
    }

    #[test]
    fn references_are_deduplicated() {
        let cues = vec![
            cue(1.0, "arXiv 1609.04747"),
            cue(50.0, "encore arXiv:1609.04747"),
        ];
        let refs = extract_references(&cues);
        assert_eq!(refs.len(), 1, "{refs:?}");
        assert_eq!(refs[0].at, 1.0, "first mention wins");
    }

    #[test]
    fn distinctive_terms_prefer_what_is_local_to_the_cluster() {
        let a = "fisher metric fisher metric statistical manifold geodesic".to_string();
        let b = "trading orderbook latency trading orderbook".to_string();
        let c = "the manifold and the metric appear everywhere".to_string();
        let terms = distinctive_terms(&a, &[a.clone(), b.clone(), c.clone()], 3);
        assert!(terms.contains(&"fisher".to_string()), "{terms:?}");
        assert!(
            !terms.contains(&"the".to_string()),
            "stopword leaked: {terms:?}"
        );
    }

    #[test]
    fn topic_shares_weight_by_duration_and_sum_to_one() {
        let seg = |id, start, end, d: Vec<f32>| Segment {
            id,
            start,
            end,
            windows: vec![],
            dominant_topic: 0,
            entropy: 0.0,
            distribution: d,
            url: String::new(),
            timecode: String::new(),
        };
        // 100 s on topic 0, 10 s on topic 1.
        let segs = vec![
            seg(0, 0.0, 100.0, vec![1.0, 0.0]),
            seg(1, 100.0, 110.0, vec![0.0, 1.0]),
        ];
        let shares = topic_shares(&segs, 2);
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(shares[0] > 0.85, "{shares:?}");
    }

    #[test]
    fn segments_cover_every_window_exactly_once() {
        let windows: Vec<Window> = (0..10)
            .map(|i| Window {
                index: i,
                start: i as f32 * 10.0,
                end: i as f32 * 10.0 + 10.0,
                text: format!("w{i}"),
            })
            .collect();
        let points: Vec<Vec<f32>> = (0..10)
            .map(|i| {
                if i < 5 {
                    vec![0.9, 0.1]
                } else {
                    vec![0.1, 0.9]
                }
            })
            .collect();
        let bounds = vec![infogeom::Boundary {
            index: 5,
            fisher_rao: 1.0,
            jensen_shannon: 0.5,
            z_score: 3.0,
        }];
        let segs = segments_from_boundaries(&windows, &points, &bounds, "vid", 2);
        assert_eq!(segs.len(), 2);
        let covered: usize = segs.iter().map(|s| s.windows.len()).sum();
        assert_eq!(covered, 10);
        assert_eq!(segs[1].start, 50.0);
        assert!(segs[1].url.contains("t=50s"), "{}", segs[1].url);
    }

    #[test]
    fn strip_fence_handles_fenced_and_chatty_json() {
        assert_eq!(strip_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fence("Voici: {\"a\":1} voilà"), "{\"a\":1}");
        assert_eq!(strip_fence("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn disabled_llm_fails_instead_of_calling_out() {
        let llm = LlmClient::disabled();
        assert!(llm.complete("s", "u").is_err());
        assert!(enrich_references(&llm, "texte", &[]).is_empty());
    }
}
