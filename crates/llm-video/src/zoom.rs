//! Zooming: take one passage and go deeper with ThotCloud Research.
//!
//! The course gives the map; zoom is the magnifying glass. A span (or a whole
//! topic) becomes a query against the private corpus — papers, notebooks,
//! LaTeX courses, session transcripts already ingested by `thotbook ingest` —
//! and the retrieved passages plus the video's own words become a research
//! brief, or a new chapter that goes beyond what the video said.
//!
//! Retrieval has two backends:
//!
//! * **HTTP** to a ThotCloud Research endpoint (`THOTBOOK_RESEARCH_URL`), used
//!   when the lab is up.
//! * **The local `chunks.jsonl`** written by `thotbook ingest`, scored with the
//!   same embedder as the video. No server, no index build, no extra
//!   dependency — and it means a zoom works on a laptop on a train.
//!
//! The brief always separates *what the video says* from *what the corpus
//! says*: they carry different authority and the reader must see which is which.

use std::path::{Path, PathBuf};

use crate::embed::Embedder;
use crate::error::{Result, VideoError};
use crate::infogeom::{self, cosine};
use crate::pipeline::VideoAnalysis;
use crate::topics::LlmClient;
use crate::transcript::hhmmss;

/// What to zoom into.
#[derive(Debug, Clone)]
pub enum Target {
    /// A time range in seconds.
    Span { start: f32, end: f32 },
    /// Every segment dominated by this topic.
    Topic(usize),
    /// One segment by id.
    Segment(usize),
}

#[derive(Debug, Clone)]
pub struct ZoomConfig {
    pub target: Target,
    /// Optional question to steer the retrieval and the write-up.
    pub question: Option<String>,
    /// Corpus chunks to retrieve.
    pub top_k: usize,
    /// `data/ingest` by default.
    pub corpus: PathBuf,
    /// ThotCloud Research endpoint; `None` disables the HTTP path.
    pub research_url: Option<String>,
    pub use_llm: bool,
    pub language: String,
}

impl Default for ZoomConfig {
    fn default() -> Self {
        Self {
            target: Target::Span {
                start: 0.0,
                end: f32::INFINITY,
            },
            question: None,
            top_k: 8,
            corpus: PathBuf::from("data/ingest"),
            research_url: std::env::var("THOTBOOK_RESEARCH_URL").ok(),
            use_llm: true,
            language: "fr".into(),
        }
    }
}

/// A passage retrieved from the private corpus.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CorpusHit {
    pub source: String,
    pub text: String,
    pub score: f32,
}

/// The deliverable of a zoom.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ZoomResult {
    pub video_id: String,
    pub label: String,
    pub start: f32,
    pub end: f32,
    pub url: String,
    pub question: Option<String>,
    /// What the video itself says, verbatim.
    pub excerpt: String,
    /// Topic distribution of the selected span — the query point on the simplex.
    pub distribution: Vec<f32>,
    /// How far this span sits from the video's overall signature. A large
    /// value means the passage is an aside rather than the main thread.
    pub divergence_from_video: f32,
    pub hits: Vec<CorpusHit>,
    /// The written brief (Markdown).
    pub brief: String,
    pub llm_used: bool,
}

impl ZoomResult {
    pub fn write(&self, dir: &Path, stem: &str) -> Result<PathBuf> {
        std::fs::create_dir_all(dir).map_err(|e| VideoError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        let md = dir.join(format!("{stem}.md"));
        std::fs::write(&md, &self.brief).map_err(|e| VideoError::Io {
            path: md.clone(),
            source: e,
        })?;
        let json = dir.join(format!("{stem}.json"));
        std::fs::write(&json, serde_json::to_string_pretty(self)?).map_err(|e| VideoError::Io {
            path: json.clone(),
            source: e,
        })?;
        Ok(md)
    }
}

/// Resolve a target to `(label, start, end)`.
fn resolve(analysis: &VideoAnalysis, target: &Target) -> Result<(String, f32, f32)> {
    match target {
        Target::Span { start, end } => {
            let end = if end.is_finite() {
                *end
            } else {
                analysis.duration
            };
            if end <= *start {
                return Err(VideoError::Degenerate(format!("empty span {start}..{end}")));
            }
            Ok((format!("{} – {}", hhmmss(*start), hhmmss(end)), *start, end))
        }
        Target::Topic(id) => {
            let segs: Vec<_> = analysis
                .segments
                .iter()
                .filter(|s| s.dominant_topic == *id)
                .collect();
            if segs.is_empty() {
                return Err(VideoError::Degenerate(format!(
                    "topic {id} dominates no segment (the video has {} topics)",
                    analysis.topics.len()
                )));
            }
            let label = analysis
                .topic(*id)
                .map(|t| t.label.clone())
                .unwrap_or_else(|| format!("Thème {id}"));
            let start = segs.iter().map(|s| s.start).fold(f32::INFINITY, f32::min);
            let end = segs.iter().map(|s| s.end).fold(0.0f32, f32::max);
            Ok((label, start, end))
        }
        Target::Segment(id) => {
            let s = analysis
                .segments
                .iter()
                .find(|s| s.id == *id)
                .ok_or_else(|| VideoError::Degenerate(format!("no segment {id}")))?;
            let label = analysis
                .topic(s.dominant_topic)
                .map(|t| t.label.clone())
                .unwrap_or_else(|| format!("Segment {id}"));
            Ok((label, s.start, s.end))
        }
    }
}

/// Run a zoom.
pub fn zoom(
    analysis: &VideoAnalysis,
    embedder: &mut dyn Embedder,
    llm: &LlmClient,
    config: &ZoomConfig,
) -> Result<ZoomResult> {
    let (label, start, end) = resolve(analysis, &config.target)?;

    let excerpt: String = analysis
        .windows
        .iter()
        .filter(|w| w.end > start && w.start < end)
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    if excerpt.trim().is_empty() {
        return Err(VideoError::Degenerate(format!(
            "nothing is said between {} and {}",
            hhmmss(start),
            hhmmss(end)
        )));
    }

    // Where this span sits on the simplex, in the video's own coordinates.
    let span_points: Vec<Vec<f32>> = analysis
        .windows
        .iter()
        .zip(analysis.points.iter())
        .filter(|(w, _)| w.end > start && w.start < end)
        .map(|(_, p)| p.clone())
        .collect();
    let distribution = infogeom::frechet_mean(&span_points, None);
    let divergence_from_video = infogeom::fisher_rao(&distribution, &analysis.signature);

    // Query = the question if given, else the span's own distinctive words.
    let query = match &config.question {
        Some(q) => q.clone(),
        None => {
            let kw = crate::topics::distinctive_terms(&excerpt, std::slice::from_ref(&excerpt), 12);
            format!("{label} {}", kw.join(" "))
        }
    };

    let hits = retrieve(&query, embedder, config)?;

    let llm_used = config.use_llm && llm.enabled;
    let brief_body = if llm_used {
        write_brief(llm, &label, &excerpt, &hits, config).unwrap_or_else(|e| {
            tracing::debug!(error = %e, "brief generation failed, using the raw material");
            String::new()
        })
    } else {
        String::new()
    };

    let brief = render_brief(
        analysis,
        &label,
        start,
        end,
        &query,
        &excerpt,
        &hits,
        &brief_body,
        divergence_from_video,
    );

    Ok(ZoomResult {
        video_id: analysis.video_id.clone(),
        label,
        start,
        end,
        url: crate::fetch::watch_url(&analysis.video_id, Some(start)),
        question: config.question.clone(),
        excerpt,
        distribution,
        divergence_from_video,
        hits,
        brief,
        llm_used: llm_used && !brief_body.is_empty(),
    })
}

/// HTTP first, local corpus second, empty third — a zoom with no corpus is
/// still a useful brief on the video's own words.
fn retrieve(
    query: &str,
    embedder: &mut dyn Embedder,
    config: &ZoomConfig,
) -> Result<Vec<CorpusHit>> {
    if let Some(url) = &config.research_url {
        match retrieve_http(url, query, config.top_k) {
            Ok(hits) if !hits.is_empty() => return Ok(hits),
            Ok(_) => tracing::debug!("research endpoint returned nothing, trying the local corpus"),
            Err(e) => {
                tracing::debug!(error = %e, "research endpoint unavailable, trying the local corpus")
            }
        }
    }
    match retrieve_local(&config.corpus, query, embedder, config.top_k) {
        Ok(h) => Ok(h),
        Err(e) => {
            tracing::info!(error = %e, corpus = %config.corpus.display(), "no local corpus; the brief will use the video alone");
            Ok(Vec::new())
        }
    }
}

fn retrieve_http(url: &str, query: &str, top_k: usize) -> Result<Vec<CorpusHit>> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(60))
        .build();
    let resp = agent
        .post(&format!("{}/v1/rag/search", url.trim_end_matches('/')))
        .send_json(serde_json::json!({ "query": query, "top_k": top_k }))
        .map_err(|e| VideoError::Http {
            what: "research search".into(),
            reason: e.to_string(),
        })?;
    let v: serde_json::Value = resp.into_json().map_err(|e| VideoError::Http {
        what: "research search".into(),
        reason: e.to_string(),
    })?;
    let arr = v["results"].as_array().cloned().unwrap_or_default();
    Ok(arr
        .iter()
        .filter_map(|r| {
            Some(CorpusHit {
                source: r["source"].as_str().unwrap_or("corpus").to_string(),
                text: r["text"].as_str()?.to_string(),
                score: r["score"].as_f64().unwrap_or(0.0) as f32,
            })
        })
        .collect())
}

/// Rank `chunks.jsonl` by cosine against the query, using the caller's embedder
/// so the video and the corpus live in the same space.
pub fn retrieve_local(
    corpus_dir: &Path,
    query: &str,
    embedder: &mut dyn Embedder,
    top_k: usize,
) -> Result<Vec<CorpusHit>> {
    let path = corpus_dir.join("chunks.jsonl");
    let raw = std::fs::read_to_string(&path).map_err(|e| VideoError::Io {
        path: path.clone(),
        source: e,
    })?;

    let qv = embedder.embed(query)?;
    let mut scored: Vec<CorpusHit> = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        // `thotbook ingest` writes {doc_id, source, source_type, chunk:{text,..}}
        let text = v["chunk"]["text"]
            .as_str()
            .or_else(|| v["text"].as_str())
            .unwrap_or("");
        if text.trim().is_empty() {
            continue;
        }
        let ev = embedder.embed(text)?;
        scored.push(CorpusHit {
            source: v["source"].as_str().unwrap_or("corpus").to_string(),
            text: text.to_string(),
            score: cosine(&qv, &ev),
        });
    }
    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    scored.truncate(top_k);
    Ok(scored)
}

#[allow(clippy::too_many_arguments)]
fn render_brief(
    analysis: &VideoAnalysis,
    label: &str,
    start: f32,
    end: f32,
    query: &str,
    excerpt: &str,
    hits: &[CorpusHit],
    written: &str,
    divergence: f32,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Zoom — {label}\n\n"));
    out.push_str(&format!(
        "> [{} – {}]({}) de *{}* · requête : `{}`\n",
        hhmmss(start),
        hhmmss(end),
        crate::fetch::watch_url(&analysis.video_id, Some(start)),
        if analysis.title.is_empty() {
            analysis.video_id.as_str()
        } else {
            analysis.title.as_str()
        },
        query
    ));
    out.push_str(&format!(
        "> Écart à la ligne directrice de la vidéo : d<sub>FR</sub> = {divergence:.3} rad \
         ({}).\n\n",
        if divergence > 1.0 {
            "digression"
        } else {
            "dans le fil du propos"
        }
    ));

    if !written.is_empty() {
        out.push_str("## Synthèse\n\n");
        out.push_str(written.trim());
        out.push_str("\n\n");
    }

    out.push_str("## Ce que dit la vidéo\n\n> ");
    out.push_str(
        &excerpt
            .chars()
            .take(2500)
            .collect::<String>()
            .replace('\n', "\n> "),
    );
    out.push_str("\n\n");

    if hits.is_empty() {
        out.push_str(
            "## Corpus ThotCloud Research\n\n*Aucun passage trouvé — le corpus n'est pas \
             indexé sur cette machine (`thotbook ingest <sources> --output data/ingest`).*\n\n",
        );
    } else {
        out.push_str("## Corpus ThotCloud Research\n\n");
        for h in hits {
            out.push_str(&format!(
                "- **{}** (score {:.3}) — {}\n",
                h.source,
                h.score,
                h.text
                    .chars()
                    .take(320)
                    .collect::<String>()
                    .replace('\n', " ")
            ));
        }
        out.push('\n');
    }

    out.push_str(&format!(
        "---\n*Pour transformer ce zoom en chapitre : `thotbook video course {} --topic-only` \
         ou en note : `thotbook paper \"{}\"`.*\n",
        analysis.video_id, label
    ));
    out
}

fn write_brief(
    llm: &LlmClient,
    label: &str,
    excerpt: &str,
    hits: &[CorpusHit],
    config: &ZoomConfig,
) -> Result<String> {
    let corpus: String = hits
        .iter()
        .map(|h| {
            format!(
                "[{}] {}",
                h.source,
                h.text.chars().take(1200).collect::<String>()
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let question = config
        .question
        .clone()
        .unwrap_or_else(|| format!("Approfondir : {label}"));

    let system = format!(
        "Tu rédiges une note de recherche en {}. Deux sources: la transcription d'un \
         passage vidéo, et des extraits d'un corpus privé. Tu distingues explicitement \
         ce qui vient de la vidéo de ce qui vient du corpus, et tu signales ce que ni \
         l'un ni l'autre ne permet de conclure. Aucune invention, aucune référence non \
         fournie. Markdown, pas de titre de niveau 1.",
        config.language
    );
    let user = format!(
        "Question: {question}\n\n## Passage vidéo\n{}\n\n## Extraits du corpus\n{}",
        excerpt.chars().take(8000).collect::<String>(),
        if corpus.is_empty() {
            "(aucun)".to_string()
        } else {
            corpus
        }
    );
    llm.complete(&system, &user)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::pipeline::{analyse, AnalysisConfig};
    use crate::transcript::{Cue, Transcript, WindowConfig};

    fn analysis() -> VideoAnalysis {
        let blocks = [
            "la métrique de Fisher et la distance de Rao sur la variété statistique",
            "le carnet d'ordres la liquidité et le spread bid ask du marché",
        ];
        let mut cues = Vec::new();
        let mut t = 0.0f32;
        for b in blocks {
            for _ in 0..20 {
                cues.push(Cue {
                    start: t,
                    duration: 3.0,
                    text: b.to_string(),
                });
                t += 3.0;
            }
        }
        let tr = Transcript {
            video_id: "vid123".into(),
            title: "Deux sujets".into(),
            channel: String::new(),
            language: "fr".into(),
            cues,
            ..Default::default()
        };
        let mut e = HashEmbedder::new(512);
        analyse(
            &tr,
            &mut e,
            "hash",
            &LlmClient::disabled(),
            &AnalysisConfig {
                topics: Some(2),
                window: WindowConfig {
                    seconds: 30.0,
                    overlap: 0.0,
                    min_words: 5,
                },
                ..Default::default()
            },
        )
        .unwrap()
    }

    fn config(target: Target) -> ZoomConfig {
        ZoomConfig {
            target,
            use_llm: false,
            research_url: None,
            corpus: PathBuf::from("/nonexistent-corpus"),
            ..Default::default()
        }
    }

    #[test]
    fn zoom_on_a_span_quotes_only_that_span() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Span {
                start: 0.0,
                end: 50.0,
            }),
        )
        .unwrap();
        assert!(r.excerpt.contains("Fisher"), "{}", r.excerpt);
        assert!(
            !r.excerpt.contains("bid ask"),
            "span leaked into the next topic"
        );
        assert!(r.url.contains("vid123"));
    }

    #[test]
    fn zoom_on_a_topic_covers_all_its_segments() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        let topic = a.segments[0].dominant_topic;
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Topic(topic)),
        )
        .unwrap();
        assert!(r.end > r.start);
        assert!(r.brief.contains("# Zoom"));
    }

    #[test]
    fn zoom_on_an_unknown_topic_is_an_error() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Topic(99)),
        );
        assert!(r.is_err());
    }

    #[test]
    fn missing_corpus_degrades_to_a_video_only_brief() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Span {
                start: 0.0,
                end: 30.0,
            }),
        )
        .unwrap();
        assert!(r.hits.is_empty());
        assert!(
            r.brief.contains("Aucun passage trouvé"),
            "the brief must say the corpus is missing"
        );
        assert!(!r.llm_used);
    }

    #[test]
    fn local_corpus_is_ranked_by_similarity() {
        let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let lines = [
            serde_json::json!({"source":"fisher.md","chunk":{"text":"la métrique de Fisher Rao sur la variété statistique"}}),
            serde_json::json!({"source":"pain.md","chunk":{"text":"la fermentation du levain et la cuisson du pain"}}),
        ];
        let body: String = lines
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("chunks.jsonl"), body).unwrap();

        let mut e = HashEmbedder::new(512);
        let hits =
            retrieve_local(&dir, "métrique de Fisher variété statistique", &mut e, 2).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].source, "fisher.md", "{hits:?}");
        assert!(hits[0].score > hits[1].score);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zoom_result_writes_both_markdown_and_json() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Segment(0)),
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
        let md = r.write(&dir, "zoom").unwrap();
        assert!(md.exists());
        assert!(dir.join("zoom.json").exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn divergence_flags_a_digression() {
        let a = analysis();
        let mut e = HashEmbedder::new(512);
        // The second half is a different subject from the video's barycentre.
        let r = zoom(
            &a,
            &mut e,
            &LlmClient::disabled(),
            &config(Target::Span {
                start: 60.0,
                end: 120.0,
            }),
        )
        .unwrap();
        assert!(r.divergence_from_video > 0.0);
        assert!(r.divergence_from_video <= std::f32::consts::PI);
    }
}
