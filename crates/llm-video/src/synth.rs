//! Turning the semantic map into something you can read: a course, or a paper
//! synthesis.
//!
//! Both are built from the same material — topics in order of first
//! appearance, segments as the body, references as the bibliography — and both
//! keep every claim anchored to a timecode. A course sentence that cannot be
//! traced back to a moment in the video is a sentence the model invented, so
//! the deep link is not decoration: it is the audit trail.

use std::path::Path;

use crate::error::{Result, VideoError};
use crate::pipeline::VideoAnalysis;
use crate::topics::{LlmClient, RefKind};
use crate::transcript::hhmmss;

/// What to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// A course in Markdown, chapter per topic.
    Course,
    /// A LaTeX synthesis in the shape of a short paper.
    Paper,
}

#[derive(Debug, Clone)]
pub struct SynthConfig {
    pub format: Format,
    /// `master`, `licence`, `vulgarisation` — passed to the model as the level
    /// to write for.
    pub level: String,
    pub language: String,
    /// Include the raw transcript excerpt under each section.
    pub include_excerpts: bool,
    pub use_llm: bool,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            format: Format::Course,
            level: "master".into(),
            language: "fr".into(),
            include_excerpts: false,
            use_llm: true,
        }
    }
}

/// A rendered deliverable.
#[derive(Debug, Clone)]
pub struct Synthesis {
    pub title: String,
    pub body: String,
    pub extension: &'static str,
    /// Sections that came from the model rather than from the transcript verbatim.
    pub llm_sections: usize,
}

impl Synthesis {
    pub fn write(&self, dir: &Path, stem: &str) -> Result<std::path::PathBuf> {
        std::fs::create_dir_all(dir).map_err(|e| VideoError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        let path = dir.join(format!("{stem}.{}", self.extension));
        std::fs::write(&path, &self.body).map_err(|e| VideoError::Io {
            path: path.clone(),
            source: e,
        })?;
        Ok(path)
    }
}

/// Build a course or a paper from an analysis.
pub fn synthesise(analysis: &VideoAnalysis, llm: &LlmClient, config: &SynthConfig) -> Synthesis {
    match config.format {
        Format::Course => course(analysis, llm, config),
        Format::Paper => paper(analysis, llm, config),
    }
}

/// Topics ordered by when the video first spends real time on them.
fn topics_in_order(analysis: &VideoAnalysis) -> Vec<usize> {
    let mut first_seen: Vec<(usize, f32)> = analysis
        .topics
        .iter()
        .map(|t| {
            let at = analysis
                .segments
                .iter()
                .filter(|s| s.dominant_topic == t.id)
                .map(|s| s.start)
                .fold(f32::INFINITY, f32::min);
            (t.id, at)
        })
        .collect();
    first_seen.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    first_seen
        .into_iter()
        .filter(|(_, at)| at.is_finite())
        .map(|(id, _)| id)
        .collect()
}

fn title_for(analysis: &VideoAnalysis) -> String {
    if !analysis.title.is_empty() {
        analysis.title.clone()
    } else {
        let heads: Vec<String> = analysis
            .topics
            .iter()
            .take(2)
            .map(|t| t.label.clone())
            .collect();
        if heads.is_empty() {
            format!("Vidéo {}", analysis.video_id)
        } else {
            heads.join(" & ")
        }
    }
}

fn course(analysis: &VideoAnalysis, llm: &LlmClient, config: &SynthConfig) -> Synthesis {
    let title = title_for(analysis);
    let mut out = String::new();
    let mut llm_sections = 0usize;

    out.push_str(&format!("# {title}\n\n"));
    out.push_str(&format!(
        "> Cours synthétisé depuis [{}]({}) — {} · durée {} · {} thèmes, {} segments.\n",
        if analysis.channel.is_empty() {
            analysis.video_id.as_str()
        } else {
            analysis.channel.as_str()
        },
        analysis.url,
        analysis.language,
        hhmmss(analysis.duration),
        analysis.topics.len(),
        analysis.segments.len()
    ));
    out.push_str(&format!(
        "> Structure extraite par géométrie de l'information (métrique de Fisher–Rao sur le \
         simplexe des thèmes). Embeddings: `{}`{}.\n\n",
        analysis.embedder,
        if analysis.llm_used {
            ", rédaction assistée par modèle"
        } else {
            ", sans modèle de langue (libellés lexicaux)"
        }
    ));

    // Carte du cours
    out.push_str("## Carte du cours\n\n");
    out.push_str("| # | Thème | Part | Entrée |\n|---|---|---|---|\n");
    for id in topics_in_order(analysis) {
        let Some(t) = analysis.topic(id) else {
            continue;
        };
        let entry = t.best_entry.clone().unwrap_or_else(|| analysis.url.clone());
        out.push_str(&format!(
            "| {} | {} | {:.0}% | [écouter]({}) |\n",
            id + 1,
            t.label,
            t.share * 100.0,
            entry
        ));
    }
    out.push('\n');

    // Chapitres
    for (n, id) in topics_in_order(analysis).into_iter().enumerate() {
        let Some(topic) = analysis.topic(id) else {
            continue;
        };
        let segs: Vec<_> = analysis
            .segments
            .iter()
            .filter(|s| s.dominant_topic == id)
            .collect();
        if segs.is_empty() {
            continue;
        }

        out.push_str(&format!("## {}. {}\n\n", n + 1, topic.label));
        if !topic.keywords.is_empty() {
            out.push_str(&format!(
                "*Notions clés :* {}\n\n",
                topic.keywords.join(", ")
            ));
        }

        let excerpt: String = segs
            .iter()
            .map(|s| analysis_text(analysis, s.start, s.end))
            .collect::<Vec<_>>()
            .join("\n\n");

        let written = if config.use_llm && llm.enabled {
            match write_chapter(llm, &topic.label, &excerpt, config) {
                Ok(text) => {
                    llm_sections += 1;
                    text
                }
                Err(e) => {
                    tracing::debug!(error = %e, "chapter generation failed, using the summary");
                    topic.summary.clone()
                }
            }
        } else {
            topic.summary.clone()
        };
        out.push_str(written.trim());
        out.push_str("\n\n");

        out.push_str("**Repères dans la vidéo**\n\n");
        for s in &segs {
            out.push_str(&format!(
                "- [{}]({}) — {} s, entropie {:.2} nats\n",
                s.timecode,
                s.url,
                (s.end - s.start) as i64,
                s.entropy
            ));
        }
        out.push('\n');

        if config.include_excerpts {
            out.push_str("<details><summary>Transcription</summary>\n\n");
            out.push_str("> ");
            out.push_str(&excerpt.replace('\n', "\n> "));
            out.push_str("\n\n</details>\n\n");
        }

        // Pour aller plus loin: the zoom command, pre-filled.
        out.push_str(&format!(
            "*Approfondir :* `thotbook video zoom {} --topic {} --question \"...\"`\n\n",
            analysis.video_id, id
        ));
    }

    // Transitions — the part only the geometry can tell you.
    if !analysis.boundaries.is_empty() {
        out.push_str("## Ruptures conceptuelles\n\n");
        out.push_str(
            "Les instants où la distribution thématique se déplace le plus vite sur la \
             variété (distance de Fisher–Rao entre les barycentres de part et d'autre) :\n\n",
        );
        for b in &analysis.boundaries {
            let w = &analysis.windows[b.index];
            out.push_str(&format!(
                "- [{}]({}) — d<sub>FR</sub> = {:.3} rad (z = {:.1}), JS = {:.3} nats\n",
                hhmmss(w.start),
                crate::fetch::watch_url(&analysis.video_id, Some(w.start)),
                b.fisher_rao,
                b.z_score,
                b.jensen_shannon
            ));
        }
        out.push('\n');
    }

    out.push_str(&bibliography_md(analysis));
    Synthesis {
        title,
        body: out,
        extension: "md",
        llm_sections,
    }
}

fn analysis_text(analysis: &VideoAnalysis, start: f32, end: f32) -> String {
    analysis
        .windows
        .iter()
        .filter(|w| w.end > start && w.start < end)
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_chapter(
    llm: &LlmClient,
    label: &str,
    excerpt: &str,
    config: &SynthConfig,
) -> Result<String> {
    let system = format!(
        "Tu rédiges un chapitre de cours de niveau {} en {}. Tu t'appuies \
         STRICTEMENT sur la transcription fournie: aucun fait, aucune formule et aucune \
         référence qui n'y figure pas. Markdown, sans titre de niveau 1 ou 2. \
         Structure: un paragraphe de cadrage, les définitions ou résultats énoncés, \
         puis une courte liste « À retenir ».",
        config.level, config.language
    );
    let user: String = format!(
        "Thème: {label}\n\nTranscription du passage:\n{}",
        excerpt.chars().take(9000).collect::<String>()
    );
    llm.complete(&system, &user)
}

fn bibliography_md(analysis: &VideoAnalysis) -> String {
    if analysis.references.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Références citées dans la vidéo\n\n");
    for r in &analysis.references {
        let when = if r.timecode.is_empty() {
            String::new()
        } else {
            format!(
                " — [{}]({})",
                r.timecode,
                crate::fetch::watch_url(&analysis.video_id, Some(r.at))
            )
        };
        match &r.url {
            Some(u) => out.push_str(&format!("- [{}]({}){}\n", r.raw, u, when)),
            None => out.push_str(&format!("- {}{}\n", r.raw, when)),
        }
    }
    out.push('\n');
    out
}

fn paper(analysis: &VideoAnalysis, llm: &LlmClient, config: &SynthConfig) -> Synthesis {
    let title = title_for(analysis);
    let mut llm_sections = 0usize;
    let mut out = String::new();

    out.push_str("\\documentclass[11pt,a4paper]{article}\n");
    out.push_str("\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n");
    out.push_str("\\usepackage[margin=2.4cm]{geometry}\n");
    out.push_str("\\usepackage{amsmath,amssymb}\n\\usepackage[hidelinks]{hyperref}\n");
    out.push_str(&format!("\\title{{{}}}\n", tex_escape(&title)));
    out.push_str("\\author{Synthèse automatique — thotbook-ai \\texttt{llm-video}}\n");
    out.push_str("\\date{\\today}\n\n\\begin{document}\n\\maketitle\n\n");

    out.push_str("\\begin{abstract}\n");
    let abstract_text = if config.use_llm && llm.enabled {
        match write_abstract(llm, analysis, config) {
            Ok(a) => {
                llm_sections += 1;
                a
            }
            Err(_) => default_abstract(analysis),
        }
    } else {
        default_abstract(analysis)
    };
    out.push_str(&tex_escape(&abstract_text));
    out.push_str("\n\\end{abstract}\n\n");

    out.push_str("\\section*{Source et méthode}\n");
    out.push_str(&format!(
        "Source: \\url{{{}}} (durée {}). La structure thématique est obtenue sans \
         supervision: chaque fenêtre de transcription est projetée sur le simplexe \
         $\\Delta^{{K-1}}$ des $K={}$ thèmes via la postérieure d'un mélange de von \
         Mises--Fisher, puis les ruptures sont détectées par la distance géodésique de \
         Fisher--Rao $d(p,q) = 2\\arccos\\sum_k \\sqrt{{p_k q_k}}$ entre les barycentres \
         de Fréchet de part et d'autre de chaque coupure.\n\n",
        analysis.url,
        hhmmss(analysis.duration),
        analysis.topics.len()
    ));

    for (n, id) in topics_in_order(analysis).into_iter().enumerate() {
        let Some(topic) = analysis.topic(id) else {
            continue;
        };
        let segs: Vec<_> = analysis
            .segments
            .iter()
            .filter(|s| s.dominant_topic == id)
            .collect();
        if segs.is_empty() {
            continue;
        }
        out.push_str(&format!("\\section{{{}}}\n", tex_escape(&topic.label)));
        let excerpt: String = segs
            .iter()
            .map(|s| analysis_text(analysis, s.start, s.end))
            .collect::<Vec<_>>()
            .join("\n\n");
        let body = if config.use_llm && llm.enabled {
            match write_section(llm, &topic.label, &excerpt, config) {
                Ok(t) => {
                    llm_sections += 1;
                    t
                }
                Err(_) => topic.summary.clone(),
            }
        } else {
            topic.summary.clone()
        };
        out.push_str(&tex_escape(body.trim()));
        out.push_str("\n\n");
        out.push_str(&format!(
            "\\par\\noindent\\footnotesize Passages: {}.\\normalsize\n\n",
            segs.iter()
                .map(|s| format!("\\href{{{}}}{{{}}}", s.url, s.timecode))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let _ = n;
    }

    if !analysis.references.is_empty() {
        out.push_str("\\begin{thebibliography}{99}\n");
        for (i, r) in analysis.references.iter().enumerate() {
            let label = match r.kind {
                RefKind::ArXiv => "arXiv",
                RefKind::Doi => "DOI",
                RefKind::Url => "Web",
                RefKind::Book => "Ouvrage",
                RefKind::AuthorYear => "Cité",
            };
            let link = match &r.url {
                Some(u) => format!(" \\url{{{u}}}"),
                None => String::new(),
            };
            out.push_str(&format!(
                "\\bibitem[{}{}]{{ref{}}} {}.{}\n",
                label,
                i + 1,
                i + 1,
                tex_escape(&r.raw),
                link
            ));
        }
        out.push_str("\\end{thebibliography}\n");
    }

    out.push_str("\n\\end{document}\n");
    Synthesis {
        title,
        body: out,
        extension: "tex",
        llm_sections,
    }
}

fn default_abstract(analysis: &VideoAnalysis) -> String {
    let labels: Vec<String> = topics_in_order(analysis)
        .into_iter()
        .filter_map(|id| analysis.topic(id).map(|t| t.label.clone()))
        .collect();
    format!(
        "Cette note synthétise une vidéo de {} organisée en {} thèmes: {}. \
         La segmentation est obtenue par géométrie de l'information; chaque section \
         renvoie aux passages correspondants.",
        hhmmss(analysis.duration),
        labels.len(),
        labels.join(" ; ")
    )
}

fn write_abstract(
    llm: &LlmClient,
    analysis: &VideoAnalysis,
    config: &SynthConfig,
) -> Result<String> {
    let outline: Vec<String> = analysis
        .topics
        .iter()
        .map(|t| format!("- {} ({:.0}%): {}", t.label, t.share * 100.0, t.summary))
        .collect();
    llm.complete(
        &format!(
            "Tu rédiges un résumé scientifique en {} (6 à 10 lignes), sans titre, \
             strictement à partir du plan fourni.",
            config.language
        ),
        &format!("Plan de la vidéo:\n{}", outline.join("\n")),
    )
}

fn write_section(
    llm: &LlmClient,
    label: &str,
    excerpt: &str,
    config: &SynthConfig,
) -> Result<String> {
    llm.complete(
        &format!(
            "Tu rédiges une section d'article scientifique en {} (niveau {}), en texte \
             continu, sans commande LaTeX de sectionnement, strictement fondée sur la \
             transcription fournie. N'invente ni résultat ni référence.",
            config.language, config.level
        ),
        &format!(
            "Section: {label}\n\nTranscription:\n{}",
            excerpt.chars().take(9000).collect::<String>()
        ),
    )
}

/// Escape the characters that would otherwise break the LaTeX build.
pub fn tex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => {
                out.push('\\');
                out.push(c);
            }
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            _ => out.push(c),
        }
    }
    out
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
                    text: format!("{b} voir arXiv 1609.04747"),
                });
                t += 3.0;
            }
        }
        let transcript = Transcript {
            video_id: "vid123".into(),
            title: "Géométrie & marchés".into(),
            channel: "Chaîne".into(),
            language: "fr".into(),
            cues,
            ..Default::default()
        };
        let mut e = HashEmbedder::new(512);
        analyse(
            &transcript,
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

    #[test]
    fn course_carries_deep_links_and_a_bibliography() {
        let a = analysis();
        let s = synthesise(
            &a,
            &LlmClient::disabled(),
            &SynthConfig {
                use_llm: false,
                ..Default::default()
            },
        );
        assert_eq!(s.extension, "md");
        assert!(s.body.contains("# Géométrie & marchés"));
        assert!(
            s.body.contains("youtube.com/watch?v=vid123&t="),
            "no deep link"
        );
        assert!(s.body.contains("arXiv:1609.04747"), "bibliography missing");
        assert!(s.body.contains("Carte du cours"));
        assert_eq!(s.llm_sections, 0, "no model was used");
    }

    #[test]
    fn course_states_when_no_model_was_used() {
        let a = analysis();
        let s = synthesise(
            &a,
            &LlmClient::disabled(),
            &SynthConfig {
                use_llm: false,
                ..Default::default()
            },
        );
        assert!(
            s.body.contains("sans modèle de langue"),
            "the reader must be told the labels are lexical"
        );
    }

    #[test]
    fn paper_is_compilable_latex_with_escaped_title() {
        let a = analysis();
        let s = synthesise(
            &a,
            &LlmClient::disabled(),
            &SynthConfig {
                format: Format::Paper,
                use_llm: false,
                ..Default::default()
            },
        );
        assert_eq!(s.extension, "tex");
        assert!(s.body.starts_with("\\documentclass"));
        assert!(s.body.trim_end().ends_with("\\end{document}"));
        assert!(
            s.body.contains("\\title{Géométrie \\& marchés}"),
            "ampersand not escaped"
        );
        assert!(s.body.contains("\\begin{thebibliography}"));
    }

    #[test]
    fn tex_escape_covers_the_dangerous_characters() {
        assert_eq!(
            tex_escape("a_b & c% $d# {e}"),
            "a\\_b \\& c\\% \\$d\\# \\{e\\}"
        );
        assert_eq!(tex_escape("\\x"), "\\textbackslash{}x");
    }

    #[test]
    fn topics_are_ordered_by_first_appearance() {
        let a = analysis();
        let order = topics_in_order(&a);
        assert_eq!(order.len(), a.topics.len());
        let firsts: Vec<f32> = order
            .iter()
            .map(|id| {
                a.segments
                    .iter()
                    .filter(|s| s.dominant_topic == *id)
                    .map(|s| s.start)
                    .fold(f32::INFINITY, f32::min)
            })
            .collect();
        assert!(firsts.windows(2).all(|w| w[0] <= w[1]), "{firsts:?}");
    }

    #[test]
    fn synthesis_writes_to_disk() {
        let a = analysis();
        let s = synthesise(
            &a,
            &LlmClient::disabled(),
            &SynthConfig {
                use_llm: false,
                ..Default::default()
            },
        );
        let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
        let p = s.write(&dir, "course").unwrap();
        assert!(p.exists());
        assert_eq!(p.extension().unwrap(), "md");
        std::fs::remove_dir_all(&dir).ok();
    }
}
