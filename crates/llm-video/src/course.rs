//! The course generator — research-course grade, not a paragraph per topic.
//!
//! [`crate::synth`] turns an analysis into a readable document. That is not the
//! same thing as a *course*: a course has a theorem with a name, a pivot
//! equation you can check, a derivation you can follow, worked examples in more
//! than one domain, graded exercises, and prerequisites that point at material
//! that exists. This module produces that shape, chapter by chapter, following
//! the mandatory sandwich of `research-writer.agent.md` adapted from notebooks
//! to a course document:
//!
//! ```text
//! PRE   │ Introduction motivante (2–3 §)
//!       │ Théorème / Modèle utilisé  (+ renvoi)
//!       │ Équation pivot             ($$ … $$, sourcée)
//!       │ Démonstration              (ou esquisse honnête, □)
//!       │ Ce que montre le passage   (une phrase)
//! CORPS │ Preuves au banc d'essai: les passages les mieux pondérés par
//!       │ l'attention, cités avec leur timecode cliquable et leur poids
//! POST  │ Résultat attendu · Lecture · Conclusion
//!       │ intuition · exemples (maths/physique/finance) · exercices ★★★
//!       │ labref · prérequis · liens vers les cours et carnets existants
//! ```
//!
//! # Three rules that shape every line of this module
//!
//! **Never invent a result.** The pivot equation is sourced, in order, from
//! (a) mathematics actually spoken in the transcript, (b)
//! `thotbook_equations` on the real corpus, (c) a language model *constrained*
//! to the transcript and checked against it afterwards. When all three fail the
//! chapter says `équation non explicitée dans la vidéo` and moves on. A
//! plausible-looking formula with no source is worse than no formula: the
//! reader cannot tell them apart, so one fabrication poisons the whole
//! document.
//!
//! **Degradation is visible.** The old behaviour — no model, no corpus, emit a
//! thin course anyway — is gone. [`CourseReport`] carries `llm_used`,
//! `mcp_used` and `is_degraded`, the document opens with a banner naming
//! exactly which sources were unreachable, and the CLI is expected to refuse
//! `--paper` when `is_degraded` is true. A degraded course is still useful as a
//! navigation aid; it is not publishable, and it must not look publishable.
//!
//! **Evidence carries its weight.** Each quoted passage shows the attention
//! weight that selected it ([`crate::attention`]), because a passage at weight
//! 0.31 and one at 0.02 support very different claims.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::attention::{self, SalientPassage, TopicAttention};
use crate::error::{Result, VideoError};
use crate::graph::{self, ConceptGraph, EdgeKind};
use crate::mcp::{McpClient, McpEquation, McpHit};
use crate::pipeline::VideoAnalysis;
use crate::synth::{tex_escape, Format};
use crate::topics::{LlmClient, RefKind, Segment, Topic};
use crate::transcript::hhmmss;

/// The honest placeholder for a chapter whose mathematics could not be sourced.
/// Exported so the CLI and the tests can assert on the exact wording rather
/// than on a substring that might drift.
pub const NO_EQUATION: &str = "équation non explicitée dans la vidéo";

/// Below this [`VideoAnalysis::boundary_agreement`] the two independent
/// segmenters — Fisher–Rao boundaries and the trajectory dynamics — disagree
/// about where the chapters are, and the structure deserves a human glance.
pub const AGREEMENT_FLOOR: f32 = 0.5;

// --------------------------------------------------------------------------- //
// Configuration and reporting
// --------------------------------------------------------------------------- //

/// Knobs for one course build.
#[derive(Debug, Clone)]
pub struct CourseConfig {
    /// Output format: a Markdown course or a LaTeX paper.
    pub format: Format,
    /// Language of the generated prose, as a hint to the model. The scaffolding
    /// is French: these are French-language course deliverables.
    pub language: String,
    /// `licence`, `master`, `doctorat`, `vulgarisation` — passed to the model
    /// and printed in the header so a reader knows what was aimed at.
    pub level: String,
    pub use_llm: bool,
    /// May the generator spawn and query the `thotbook-research` MCP server?
    pub use_mcp: bool,
    /// Hard ceiling on MCP tool calls for the whole document.
    pub max_mcp_calls: usize,
    /// Build the concept graph and use its `Precedes` edges as prerequisite
    /// hints. Costs one pass over the windows.
    pub use_concept_graph: bool,
    /// Quoted passages per chapter.
    pub evidence_per_chapter: usize,
    /// Exercises per chapter. Clamped to at least 3 — the agent brief makes
    /// three the minimum, and a config cannot opt out of it.
    pub exercises_per_chapter: usize,
    /// Append the raw transcript of each chapter in a collapsed block.
    pub include_transcript: bool,
}

impl Default for CourseConfig {
    fn default() -> Self {
        Self {
            format: Format::Course,
            language: "fr".into(),
            level: "master".into(),
            use_llm: true,
            use_mcp: true,
            // Four corpus-wide calls plus ~two per chapter for a dozen
            // chapters, which is where a build stops feeling interactive.
            max_mcp_calls: 24,
            use_concept_graph: true,
            evidence_per_chapter: 3,
            exercises_per_chapter: 3,
            include_transcript: false,
        }
    }
}

/// What actually happened during a build — the provenance record.
///
/// The CLI reads this, not the document: `is_degraded` is what gates
/// `--paper`, and `unavailable` is what it prints to tell the operator which
/// service to start.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CourseReport {
    /// At least one language-model call succeeded.
    pub llm_used: bool,
    /// At least one MCP tool call returned usable content.
    pub mcp_used: bool,
    /// Neither a model nor the corpus was reachable: the document is
    /// lexical-only and must not be published as a paper.
    pub is_degraded: bool,
    pub chapters: usize,
    /// Successful language-model calls.
    pub llm_calls: usize,
    /// Successful MCP tool calls.
    pub mcp_calls: usize,
    /// Chapters whose pivot equation has a real source.
    pub equations_sourced: usize,
    /// Chapters that print [`NO_EQUATION`].
    pub equations_missing: usize,
    /// Human-readable names of the sources that were not reachable.
    pub unavailable: Vec<String>,
    /// True when the embedder was the hashed lexical fallback, so even the
    /// geometry is lexical.
    pub lexical_embedder: bool,
    /// Set when the two segmenters disagree (see [`AGREEMENT_FLOOR`]).
    pub structure_needs_review: bool,
}

/// A rendered course or paper.
#[derive(Debug, Clone)]
pub struct Course {
    pub title: String,
    pub body: String,
    pub extension: &'static str,
    pub report: CourseReport,
}

impl Course {
    /// Write `<dir>/<stem>.<extension>`, creating `dir` if needed.
    pub fn write(&self, dir: &Path, stem: &str) -> Result<PathBuf> {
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

// --------------------------------------------------------------------------- //
// The chapter model
// --------------------------------------------------------------------------- //

/// Where a pivot equation came from. The chapter prints this: provenance is
/// not metadata here, it is the thing that makes the equation trustworthy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquationSource {
    /// Lifted verbatim from the captions.
    Transcript { timecode: String },
    /// Already typeset somewhere in the ThotBook corpus.
    Thotbook { label: String, source: String },
    /// Written by the model and verified to rest on words actually spoken.
    Llm { support: String },
    /// Nothing could be sourced.
    None,
}

/// The chapter's central equation.
#[derive(Debug, Clone)]
pub struct PivotEquation {
    /// LaTeX body without delimiters; `None` when nothing could be sourced.
    pub latex: Option<String>,
    pub source: EquationSource,
}

impl PivotEquation {
    fn missing() -> Self {
        Self {
            latex: None,
            source: EquationSource::None,
        }
    }

    /// One French line stating where the formula comes from, for the reader.
    pub fn provenance(&self) -> String {
        match &self.source {
            EquationSource::Transcript { timecode } => {
                format!("transcrite telle qu'énoncée dans la vidéo à {timecode}")
            }
            EquationSource::Thotbook { label, source } => {
                format!("reprise du corpus ThotBook — {label} ({source})")
            }
            EquationSource::Llm { support } => format!(
                "mise en forme par modèle de langue à partir de l'énoncé oral « {support} »"
            ),
            EquationSource::None => NO_EQUATION.to_string(),
        }
    }
}

/// The named result a chapter is built around.
#[derive(Debug, Clone)]
pub struct NamedResult {
    /// `Théorème (Amari 1985)`, `Modèle de von Mises–Fisher`, …
    pub name: String,
    /// Where it is stated: chapter, timecode, corpus id.
    pub cross_ref: String,
    /// False when the name was inferred from vocabulary rather than attributed
    /// by the video or the corpus — the chapter says so.
    pub attributed: bool,
}

/// A derivation, or an honest statement that it is only a sketch.
#[derive(Debug, Clone)]
pub struct Demonstration {
    pub body: String,
    /// `true` ⇒ rendered as `Démonstration (esquisse)`. Per the agent brief a
    /// sketch may never masquerade as a proof.
    pub is_sketch: bool,
}

impl Demonstration {
    /// The body with the closing tombstone, which the brief requires.
    pub fn with_tombstone(&self) -> String {
        let b = self.body.trim();
        if b.ends_with('□') {
            b.to_string()
        } else {
            format!("{b} □")
        }
    }
}

/// Which domain a worked example is drawn from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExampleDomain {
    Maths,
    Physics,
    Finance,
}

impl ExampleDomain {
    pub fn label(self) -> &'static str {
        match self {
            ExampleDomain::Maths => "mathématiques",
            ExampleDomain::Physics => "physique",
            ExampleDomain::Finance => "finance",
        }
    }
}

/// One worked example.
#[derive(Debug, Clone)]
pub struct Example {
    pub domain: ExampleDomain,
    pub text: String,
    /// False when the illustration is the generator's, not the video's. Printed,
    /// so a reader never mistakes an analogy for something the lecturer said.
    pub from_video: bool,
}

/// A graded exercise. `stars` is 1, 2 or 3 — ★ straightforward, ★★
/// intermediate, ★★★ research-level.
#[derive(Debug, Clone)]
pub struct Exercise {
    pub stars: u8,
    pub statement: String,
}

impl Exercise {
    pub fn grade(&self) -> &'static str {
        match self.stars {
            0 | 1 => "★",
            2 => "★★",
            _ => "★★★",
        }
    }
}

/// Pointer to the companion notebook cell that runs this chapter.
#[derive(Debug, Clone)]
pub struct LabRef {
    pub notebook: String,
    /// Cell tag, e.g. `ch03-pivot`.
    pub cell: String,
    pub url: Option<String>,
}

/// A figure the chapter references.
///
/// Structurally the same as `frames::Figure`; kept separate so this module
/// compiles while `frames` is still being written, and so the course's own
/// rendering never depends on a frame extractor being present.
#[derive(Debug, Clone)]
pub struct CourseFigure {
    pub path_or_url: String,
    pub caption: String,
    pub at: f32,
}

/// Figures for one segment.
///
/// TODO(frames): replace the body with a call to
/// `frames::figures_for_segment(analysis, segment) -> Vec<frames::Figure>`,
/// mapping `{ path_or_url, caption, at }` into [`CourseFigure`]. The call is
/// isolated here on purpose: when `src/frames.rs` lands, wiring it in is a
/// three-line diff and no renderer changes, and until then a course simply has
/// no figure section rather than a broken one.
#[allow(unused_variables)]
fn figures_for(analysis: &VideoAnalysis, segment: &Segment) -> Vec<CourseFigure> {
    Vec::new()
}

/// One chapter, fully built and not yet rendered.
///
/// Splitting "build" from "render" is what lets the Markdown course and the
/// LaTeX paper share every sourcing decision — including the refusal to invent
/// an equation — instead of drifting apart as two prompt pipelines.
#[derive(Debug, Clone)]
pub struct Chapter {
    pub number: usize,
    pub topic_id: usize,
    pub title: String,
    /// 2–3 motivating paragraphs.
    pub intro: Vec<String>,
    pub result: NamedResult,
    pub pivot: PivotEquation,
    pub demonstration: Demonstration,
    /// One sentence: what the quoted passage establishes.
    pub what_the_passage_shows: String,
    pub evidence: Vec<SalientPassage>,
    /// How to read the evidence, from the attention entropy.
    pub dispersion_note: String,
    pub expected: String,
    pub reading: String,
    pub conclusion: String,
    pub intuition: String,
    pub examples: Vec<Example>,
    pub exercises: Vec<Exercise>,
    pub labref: LabRef,
    pub prerequisites: Vec<String>,
    /// Existing courses, papers and notebooks on the same material.
    pub related: Vec<McpHit>,
    pub figures: Vec<CourseFigure>,
    /// Segments of the video this chapter covers.
    pub segments: Vec<usize>,
    /// Deep link to the first second of the chapter — a "start here" link,
    /// distinct from the strongest passage, which may sit anywhere inside it.
    pub entry_url: String,
    pub entry_timecode: String,
    pub keywords: Vec<String>,
}

// --------------------------------------------------------------------------- //
// Build context
// --------------------------------------------------------------------------- //

/// Everything a chapter builder needs, in one place — otherwise every helper
/// grows six parameters and the clippy lint is right to complain.
struct Ctx<'a> {
    analysis: &'a VideoAnalysis,
    llm: &'a LlmClient,
    mcp: &'a McpClient,
    config: &'a CourseConfig,
    graph: Option<ConceptGraph>,
    llm_calls: usize,
}

impl<'a> Ctx<'a> {
    fn llm_enabled(&self) -> bool {
        self.config.use_llm && self.llm.enabled
    }

    fn mcp_enabled(&self) -> bool {
        self.config.use_mcp && self.mcp.is_enabled()
    }

    /// One LLM completion, counted. `None` on any failure.
    fn ask(&mut self, system: &str, user: &str) -> Option<String> {
        if !self.llm_enabled() {
            return None;
        }
        match self.llm.complete(system, user) {
            Ok(t) if !t.trim().is_empty() => {
                self.llm_calls += 1;
                Some(t.trim().to_string())
            }
            Ok(_) => None,
            Err(e) => {
                tracing::debug!(error = %e, "llm call failed, falling back to the lexical path");
                None
            }
        }
    }

    /// One LLM completion expected to be JSON, counted.
    fn ask_json(&mut self, system: &str, user: &str) -> Option<serde_json::Value> {
        if !self.llm_enabled() {
            return None;
        }
        match self.llm.complete_json(system, user) {
            Ok(v) => {
                self.llm_calls += 1;
                Some(v)
            }
            Err(e) => {
                tracing::debug!(error = %e, "llm json call failed");
                None
            }
        }
    }
}

// --------------------------------------------------------------------------- //
// Entry points
// --------------------------------------------------------------------------- //

/// Build a course (or a paper) from an analysis.
///
/// Never fails: an unreachable model, an unreachable corpus and an empty
/// topic list all produce a document that states what is missing.
pub fn generate(
    analysis: &VideoAnalysis,
    llm: &LlmClient,
    mcp: &McpClient,
    config: &CourseConfig,
) -> Course {
    let graph = if config.use_concept_graph {
        Some(graph::build(analysis, &graph::GraphConfig::default()))
    } else {
        None
    };
    let mut ctx = Ctx {
        analysis,
        llm,
        mcp,
        config,
        graph,
        llm_calls: 0,
    };

    let order = topics_in_order(analysis);
    let mut chapters: Vec<Chapter> = Vec::new();
    for (n, id) in order.iter().enumerate() {
        if let Some(ch) = build_chapter(&mut ctx, *id, n + 1, &chapters) {
            chapters.push(ch);
        }
    }

    let bibliography = build_bibliography(&mut ctx, &chapters);

    let llm_calls = ctx.llm_calls;
    let mcp_calls = mcp.successful_calls();
    let llm_used = llm_calls > 0;
    let mcp_used = mcp_calls > 0;

    let mut unavailable: Vec<String> = Vec::new();
    if !llm_used {
        unavailable.push(if config.use_llm {
            "modèle de langue (`THOTBOOK_LLM_URL`) injoignable".to_string()
        } else {
            "modèle de langue désactivé par configuration".to_string()
        });
    }
    if !mcp_used {
        unavailable.push(if config.use_mcp {
            "serveur MCP `thotbook-research` (`THOTBOOK_MCP_CMD`) injoignable".to_string()
        } else {
            "serveur MCP `thotbook-research` désactivé par configuration".to_string()
        });
    }
    let lexical_embedder = analysis.embedder != "http";
    if lexical_embedder {
        unavailable.push(format!(
            "serveur d'embeddings (`THOTBOOK_EMBED_URL`) : plongements `{}`, lexicaux",
            analysis.embedder
        ));
    }

    let structure_needs_review = analysis
        .boundary_agreement
        .map(|a| a < AGREEMENT_FLOOR)
        .unwrap_or(false);

    let report = CourseReport {
        llm_used,
        mcp_used,
        is_degraded: !llm_used && !mcp_used,
        chapters: chapters.len(),
        llm_calls,
        mcp_calls,
        equations_sourced: chapters.iter().filter(|c| c.pivot.latex.is_some()).count(),
        equations_missing: chapters.iter().filter(|c| c.pivot.latex.is_none()).count(),
        unavailable,
        lexical_embedder,
        structure_needs_review,
    };

    let title = title_for(analysis);
    let body = match config.format {
        Format::Course => {
            render_markdown(analysis, &title, &chapters, &bibliography, &report, config)
        }
        Format::Paper => render_latex(analysis, &title, &chapters, &bibliography, &report, config),
    };
    Course {
        title,
        body,
        extension: match config.format {
            Format::Course => "md",
            Format::Paper => "tex",
        },
        report,
    }
}

/// Topics ordered by when the video first spends real time on them.
fn topics_in_order(analysis: &VideoAnalysis) -> Vec<usize> {
    let mut first: Vec<(usize, f32)> = analysis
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
    first.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    first
        .into_iter()
        .filter(|(_, at)| at.is_finite())
        .map(|(id, _)| id)
        .collect()
}

fn title_for(analysis: &VideoAnalysis) -> String {
    if !analysis.title.is_empty() {
        return analysis.title.clone();
    }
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

// --------------------------------------------------------------------------- //
// Chapter construction
// --------------------------------------------------------------------------- //

fn build_chapter(
    ctx: &mut Ctx<'_>,
    topic_id: usize,
    number: usize,
    previous: &[Chapter],
) -> Option<Chapter> {
    let topic = ctx.analysis.topic(topic_id)?.clone();
    let segments: Vec<&Segment> = ctx
        .analysis
        .segments
        .iter()
        .filter(|s| s.dominant_topic == topic_id)
        .collect();
    if segments.is_empty() {
        return None;
    }
    let segment_ids: Vec<usize> = segments.iter().map(|s| s.id).collect();
    let first = segments[0];

    let att: TopicAttention = attention::topic_attention(ctx.analysis, topic_id);
    let want = ctx.config.evidence_per_chapter.max(1);
    // Quote the chapter's own stretch of video first. Topic attention ranks
    // every window of the video, so without this filter a chapter can end up
    // illustrated by a passage the reader will meet two chapters later —
    // correct by similarity, wrong for someone reading in order. The global
    // ranking is still the fallback when the chapter is too short to fill the
    // quota on its own.
    let inside: std::collections::HashSet<usize> = segments
        .iter()
        .flat_map(|s| s.windows.iter().copied())
        .collect();
    let mut evidence = attention::passages_prefer_dwell(ctx.analysis, &att, want * 3)
        .into_iter()
        .filter(|p| inside.contains(&p.window))
        .take(want)
        .collect::<Vec<_>>();
    if evidence.len() < want {
        for p in attention::passages_prefer_dwell(ctx.analysis, &att, want * 3) {
            if evidence.len() >= want {
                break;
            }
            if !evidence.iter().any(|q| q.window == p.window) {
                evidence.push(p);
            }
        }
    }
    // Selection prefers dwell points; presentation follows the attention
    // weights, because that is the reading order the chapter tells you to use.
    evidence.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    let corpus: String = evidence
        .iter()
        .map(|p| p.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let chapter_text = if corpus.trim().is_empty() {
        segments
            .iter()
            .map(|s| text_between(ctx.analysis, s.start, s.end))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        corpus
    };

    let pivot = source_pivot(ctx, &topic, &chapter_text, &evidence);
    let result = name_result(ctx, &topic, &chapter_text, number, first, &pivot);
    let prose = write_prose(ctx, &topic, &chapter_text, &pivot);
    let demonstration = build_demonstration(ctx, &topic, &chapter_text, &pivot);
    let examples = build_examples(ctx, &topic, &chapter_text);
    let exercises = build_exercises(ctx, &topic, &pivot, &evidence, number);
    let related = related_material(ctx, &topic);
    let prerequisites = prerequisites(ctx, topic_id, previous);
    let labref = labref(ctx, number, &topic, &related);
    let figures = segments
        .iter()
        .flat_map(|s| figures_for(ctx.analysis, s))
        .collect();

    Some(Chapter {
        number,
        topic_id,
        title: topic.label.clone(),
        intro: prose.intro,
        result,
        pivot,
        demonstration,
        what_the_passage_shows: prose.shows,
        dispersion_note: att.dispersion_note(),
        entry_url: crate::fetch::watch_url(&ctx.analysis.video_id, Some(first.start)),
        entry_timecode: hhmmss(first.start),
        evidence,
        expected: prose.expected,
        reading: prose.reading,
        conclusion: prose.conclusion,
        intuition: prose.intuition,
        examples,
        exercises,
        labref,
        prerequisites,
        related,
        figures,
        segments: segment_ids,
        keywords: topic.keywords.clone(),
    })
}

fn text_between(analysis: &VideoAnalysis, start: f32, end: f32) -> String {
    analysis
        .windows
        .iter()
        .filter(|w| w.end > start && w.start < end)
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

// --- Pivot equation -------------------------------------------------------- //

/// Source the chapter's pivot equation, in strict order of trustworthiness.
///
/// The order is not arbitrary. The transcript is the only source that is
/// *about this video*; the corpus is real mathematics but may be about
/// something adjacent; the model is the only one that can be wrong in a way
/// that reads perfectly. Each step is tried only when the previous one came up
/// empty, and the model's output is rejected unless the words it claims to be
/// formalising really occur in the transcript.
fn source_pivot(
    ctx: &mut Ctx<'_>,
    topic: &Topic,
    chapter_text: &str,
    evidence: &[SalientPassage],
) -> PivotEquation {
    // (a) Mathematics actually spoken, located on the timeline.
    for p in evidence {
        if let Some(cand) = graph::equation_candidates(&p.text).into_iter().next() {
            return PivotEquation {
                latex: Some(clean_latex(&cand)),
                source: EquationSource::Transcript {
                    timecode: p.timecode.clone(),
                },
            };
        }
    }
    if let Some(cand) = graph::equation_candidates(chapter_text).into_iter().next() {
        return PivotEquation {
            latex: Some(clean_latex(&cand)),
            source: EquationSource::Transcript {
                timecode: hhmmss(0.0),
            },
        };
    }

    // (b) The corpus.
    if ctx.mcp_enabled() {
        let query = equation_query(topic);
        let found: Vec<McpEquation> = ctx.mcp.equations(&query, 5);
        if let Some(eq) = found.into_iter().find(|e| !e.latex.trim().is_empty()) {
            return PivotEquation {
                latex: Some(eq.latex.trim().to_string()),
                source: EquationSource::Thotbook {
                    label: if eq.label.is_empty() {
                        "équation".into()
                    } else {
                        eq.label
                    },
                    source: if eq.source.is_empty() {
                        "corpus ThotBook".into()
                    } else {
                        eq.source
                    },
                },
            };
        }
    }

    // (c) The model, constrained and then verified.
    let system = "Tu formalises en LaTeX une relation EXPLICITEMENT énoncée à l'oral dans la \
                  transcription fournie. Réponds uniquement en JSON: \
                  {\"latex\":\"...\",\"support\":\"...\"} où \"support\" est la citation \
                  LITTÉRALE et CONTIGUË de la transcription que tu formalises. \
                  Si aucune relation mathématique n'est énoncée, réponds {\"latex\":\"\",\"support\":\"\"}. \
                  N'invente aucun résultat, aucune constante, aucune hypothèse.";
    let user = format!(
        "Thème: {}\nTermes: {}\n\nTranscription:\n{}",
        topic.label,
        topic.keywords.join(", "),
        chapter_text.chars().take(6000).collect::<String>()
    );
    if let Some(v) = ctx.ask_json(system, &user) {
        let latex = v["latex"].as_str().unwrap_or_default().trim().to_string();
        let support = v["support"].as_str().unwrap_or_default().trim().to_string();
        if !latex.is_empty() && !support.is_empty() && is_grounded(&support, chapter_text) {
            return PivotEquation {
                latex: Some(clean_latex(&latex)),
                source: EquationSource::Llm { support },
            };
        }
        tracing::debug!(
            topic = topic.id,
            "model equation rejected: support not found verbatim in the transcript"
        );
    }

    PivotEquation::missing()
}

/// The query handed to `thotbook_equations`: the topic's own vocabulary, which
/// is what makes a corpus hit about the same mathematics.
fn equation_query(topic: &Topic) -> String {
    let mut parts: Vec<&str> = topic.keywords.iter().take(4).map(|s| s.as_str()).collect();
    if parts.is_empty() {
        parts.push(topic.label.as_str());
    }
    parts.join(" ")
}

/// Is this claimed quotation really in the transcript?
///
/// Word-level, not byte-level: captions are re-punctuated and re-cased between
/// the prompt and the answer, and a strict `contains` would reject every true
/// positive. A run of five consecutive content words is specific enough that a
/// model cannot hit it by inventing.
fn is_grounded(support: &str, transcript: &str) -> bool {
    let hay: Vec<String> = crate::embed::tokenize(transcript);
    let needle: Vec<String> = crate::embed::tokenize(support);
    if needle.is_empty() {
        return false;
    }
    let n = needle.len().min(5);
    if hay.len() < n {
        return false;
    }
    hay.windows(n).any(|w| w == &needle[..n])
}

/// Normalise a formula lifted from prose into something `$$ … $$` can hold.
fn clean_latex(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // A candidate pulled out of inline maths still carries its delimiters.
    while s.starts_with('$') {
        s.remove(0);
    }
    while s.ends_with('$') {
        s.pop();
    }
    // Unicode operators a caption may carry, mapped to LaTeX. Only unambiguous
    // substitutions: nothing here changes the meaning of the formula.
    for (from, to) in [
        ("×", "\\times "),
        ("÷", "\\div "),
        ("≤", "\\leq "),
        ("≥", "\\geq "),
        ("≠", "\\neq "),
        ("≈", "\\approx "),
        ("→", "\\to "),
        ("∞", "\\infty "),
        ("√", "\\sqrt"),
        ("∑", "\\sum "),
        ("∫", "\\int "),
        ("∂", "\\partial "),
        ("−", "-"),
    ] {
        s = s.replace(from, to);
    }
    s.trim().to_string()
}

// --- The named result ------------------------------------------------------ //

fn name_result(
    ctx: &mut Ctx<'_>,
    topic: &Topic,
    chapter_text: &str,
    number: usize,
    first: &Segment,
    pivot: &PivotEquation,
) -> NamedResult {
    let location = format!(
        "ch. {number}, [{}]({}) — segment {}",
        first.timecode, first.url, first.id
    );

    // The corpus names things the way the literature does; prefer it.
    if let EquationSource::Thotbook { label, source } = &pivot.source {
        return NamedResult {
            name: format!("Résultat « {label} »"),
            cross_ref: format!("{location} · {source}"),
            attributed: true,
        };
    }
    // A work cited inside this chapter's span is a real attribution.
    if let Some(r) = ctx.analysis.references.iter().find(|r| {
        matches!(r.kind, RefKind::AuthorYear | RefKind::Book)
            && r.at >= first.start
            && r.at < first.end
    }) {
        return NamedResult {
            name: format!("Théorème ({})", r.raw),
            cross_ref: format!("{location} · cité à {}", r.timecode),
            attributed: true,
        };
    }
    // Ask the model for the standard name — and only accept a name, never a
    // statement, so there is nothing for it to get substantively wrong.
    let asked = ctx.ask(
        "Tu donnes UNIQUEMENT le nom standard du théorème, du modèle ou de la définition \
         traités dans l'extrait, en 2 à 6 mots, sans phrase et sans ponctuation finale. \
         Si l'extrait n'en traite aucun de façon identifiable, réponds exactement: INCONNU.",
        &format!(
            "Termes: {}\n\nExtrait:\n{}",
            topic.keywords.join(", "),
            chapter_text.chars().take(3000).collect::<String>()
        ),
    );
    if let Some(name) = asked {
        let clean = name.trim().trim_end_matches('.').to_string();
        if !clean.is_empty() && !clean.eq_ignore_ascii_case("inconnu") && clean.len() < 120 {
            return NamedResult {
                name: clean,
                cross_ref: location,
                attributed: true,
            };
        }
    }

    NamedResult {
        name: format!("Modèle utilisé : {}", topic.label),
        cross_ref: location,
        attributed: false,
    }
}

// --- Prose ----------------------------------------------------------------- //

struct Prose {
    intro: Vec<String>,
    shows: String,
    expected: String,
    reading: String,
    conclusion: String,
    intuition: String,
}

fn write_prose(
    ctx: &mut Ctx<'_>,
    topic: &Topic,
    chapter_text: &str,
    pivot: &PivotEquation,
) -> Prose {
    let system = format!(
        "Tu rédiges un chapitre de cours de niveau {} en {}. Tu t'appuies STRICTEMENT sur la \
         transcription: aucun fait, aucune formule, aucune référence qui n'y figure pas. \
         Réponds uniquement en JSON avec les clés: \
         \"intro\" (tableau de 2 à 3 paragraphes motivants), \
         \"shows\" (UNE phrase: ce que montre le passage), \
         \"expected\" (le résultat attendu, qualitatif ou numérique), \
         \"reading\" (comment lire le passage ou la figure), \
         \"conclusion\" (un paragraphe reliant au reste du cours), \
         \"intuition\" (l'idée en une image, sans formalisme).",
        ctx.config.level, ctx.config.language
    );
    let user = format!(
        "Thème: {}\nTermes: {}\nÉquation pivot: {}\n\nTranscription:\n{}",
        topic.label,
        topic.keywords.join(", "),
        pivot
            .latex
            .clone()
            .unwrap_or_else(|| NO_EQUATION.to_string()),
        chapter_text.chars().take(9000).collect::<String>()
    );
    if let Some(v) = ctx.ask_json(&system, &user) {
        let paragraphs: Vec<String> = v["intro"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let field = |k: &str| v[k].as_str().unwrap_or_default().trim().to_string();
        if !paragraphs.is_empty() {
            return Prose {
                intro: paragraphs,
                shows: non_empty(field("shows"), || lexical_shows(topic)),
                expected: non_empty(field("expected"), || lexical_expected(topic, pivot)),
                reading: non_empty(field("reading"), lexical_reading),
                conclusion: non_empty(field("conclusion"), || lexical_conclusion(topic)),
                intuition: non_empty(field("intuition"), || lexical_intuition(topic)),
            };
        }
    }
    lexical_prose(ctx.analysis, topic, chapter_text, pivot)
}

fn non_empty(s: String, fallback: impl FnOnce() -> String) -> String {
    if s.is_empty() {
        fallback()
    } else {
        s
    }
}

/// The no-model path. Deliberately *descriptive* rather than explanatory: it
/// says what the geometry measured and what the video said, and never pretends
/// to explain a concept it cannot read. That is the honest version of a
/// lexical course.
fn lexical_prose(
    analysis: &VideoAnalysis,
    topic: &Topic,
    chapter_text: &str,
    pivot: &PivotEquation,
) -> Prose {
    let share = topic.share * 100.0;
    let terms = if topic.keywords.is_empty() {
        "aucun terme distinctif".to_string()
    } else {
        topic.keywords.join(", ")
    };
    let mut intro = vec![
        format!(
            "Ce chapitre couvre le thème « {} », qui occupe {share:.0} % du temps de parole de \
             la vidéo et se reconnaît au vocabulaire suivant : {terms}. La délimitation n'est pas \
             éditoriale : elle vient de la projection de chaque fenêtre de transcription sur le \
             simplexe des thèmes, puis des ruptures détectées par la distance de Fisher–Rao.",
            topic.label
        ),
        format!(
            "Les passages cités plus bas sont ceux que l'attention retient : la requête est \
             l'ancre du thème, complétée par ses termes distinctifs, et les poids indiqués sont \
             les poids d'attention eux-mêmes. {}",
            if analysis.llm_used {
                "Le reste du chapitre est rédigé à partir de ces passages."
            } else {
                "Aucun modèle de langue n'a été joint : le texte qui suit décrit ce que la \
                 géométrie a mesuré, il n'explique pas la notion."
            }
        ),
    ];
    if !topic.summary.trim().is_empty() {
        intro.push(format!(
            "Résumé extrait du passage : {}",
            first_sentences(&topic.summary, 3)
        ));
    } else {
        intro.push(format!(
            "Premières phrases du passage, verbatim : {}",
            first_sentences(chapter_text, 2)
        ));
    }

    Prose {
        intro,
        shows: lexical_shows(topic),
        expected: lexical_expected(topic, pivot),
        reading: lexical_reading(),
        conclusion: lexical_conclusion(topic),
        intuition: lexical_intuition(topic),
    }
}

fn lexical_shows(topic: &Topic) -> String {
    format!(
        "Le passage installe le vocabulaire de « {} » et le relie aux termes {}.",
        topic.label,
        topic
            .keywords
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn lexical_expected(topic: &Topic, pivot: &PivotEquation) -> String {
    match &pivot.latex {
        Some(_) => format!(
            "L'équation pivot doit se vérifier sur les valeurs énoncées dans le passage ; \
             {}.",
            pivot.provenance()
        ),
        None => format!(
            "Aucune relation quantitative n'est énoncée pour « {} » : {NO_EQUATION}. \
             Le résultat attendu est donc qualitatif — la reconnaissance du vocabulaire et \
             de son emploi.",
            topic.label
        ),
    }
}

fn lexical_reading() -> String {
    "Lire les passages dans l'ordre des poids d'attention : le premier porte l'essentiel du \
     thème, les suivants le confirment ou en montrent une variante. Les timecodes sont \
     cliquables et ramènent à l'instant exact."
        .to_string()
}

fn lexical_conclusion(topic: &Topic) -> String {
    format!(
        "« {} » est acquis lorsque l'on sait retrouver, sans la vidéo, les termes qui le \
         caractérisent et l'instant où il est le mieux expliqué.",
        topic.label
    )
}

fn lexical_intuition(topic: &Topic) -> String {
    format!(
        "Intuition : tout ce chapitre tient dans un déplacement sur la variété des thèmes — \
         le discours reste près de l'ancre « {} » tant que le sujet ne change pas, et c'est \
         précisément cette proximité que les poids d'attention mesurent.",
        topic.label
    )
}

fn first_sentences(text: &str, n: usize) -> String {
    let mut out = String::new();
    for (i, part) in text.split_inclusive(['.', '!', '?']).enumerate() {
        out.push_str(part);
        if i + 1 >= n || out.chars().count() > 400 {
            break;
        }
    }
    let t = out.trim();
    if t.is_empty() {
        "(passage sans phrase ponctuée)".to_string()
    } else {
        t.to_string()
    }
}

// --- Demonstration --------------------------------------------------------- //

fn build_demonstration(
    ctx: &mut Ctx<'_>,
    topic: &Topic,
    chapter_text: &str,
    pivot: &PivotEquation,
) -> Demonstration {
    if pivot.latex.is_some() {
        let system = "Tu rédiges la démonstration de la relation donnée, en t'appuyant \
                      STRICTEMENT sur les étapes énoncées dans la transcription. \
                      Réponds uniquement en JSON: {\"body\":\"...\",\"complete\":true|false}. \
                      \"complete\" est true seulement si TOUTES les étapes sont justifiées par la \
                      transcription; sinon false et \"body\" est une esquisse annoncée comme telle. \
                      N'ajoute aucune hypothèse absente de la transcription.";
        let user = format!(
            "Relation: {}\n\nTranscription:\n{}",
            pivot.latex.clone().unwrap_or_default(),
            chapter_text.chars().take(7000).collect::<String>()
        );
        if let Some(v) = ctx.ask_json(system, &user) {
            let body = v["body"].as_str().unwrap_or_default().trim().to_string();
            if !body.is_empty() {
                return Demonstration {
                    body,
                    is_sketch: !v["complete"].as_bool().unwrap_or(false),
                };
            }
        }
    }
    lexical_demonstration(topic, chapter_text, pivot)
}

/// Without a model, the only honest "demonstration" is the video's own chain of
/// reasoning, extracted by its connectives and labelled as a sketch.
fn lexical_demonstration(
    topic: &Topic,
    chapter_text: &str,
    pivot: &PivotEquation,
) -> Demonstration {
    const CONNECTIVES: &[&str] = &[
        "donc",
        "car",
        "parce que",
        "il suit",
        "on obtient",
        "d'où",
        "par conséquent",
        "ce qui donne",
        "puisque",
        "on en déduit",
        "therefore",
        "hence",
        "because",
        "so that",
    ];
    let steps: Vec<String> = chapter_text
        .split_inclusive(['.', '!', '?'])
        .map(str::trim)
        .filter(|s| s.chars().count() > 25)
        .filter(|s| {
            let low = s.to_lowercase();
            CONNECTIVES.iter().any(|c| low.contains(c))
        })
        .take(5)
        .map(|s| s.to_string())
        .collect();

    if steps.is_empty() {
        return Demonstration {
            body: format!(
                "Aucune chaîne de déduction n'est explicitée dans le passage consacré à « {} » : \
                 {}. Il n'y a donc rien à démontrer ici, et rien n'est démontré — l'ajout d'une \
                 preuve serait une invention.",
                topic.label,
                match pivot.latex {
                    Some(_) => "la relation est énoncée sans justification orale".to_string(),
                    None => NO_EQUATION.to_string(),
                }
            ),
            is_sketch: true,
        };
    }

    let mut body = String::from(
        "Étapes telles qu'énoncées dans la vidéo, dans l'ordre, sans ajout ni reformulation :\n",
    );
    for (i, s) in steps.iter().enumerate() {
        body.push_str(&format!("{}. {}\n", i + 1, s));
    }
    body.push_str(
        "Les justifications manquantes ne sont pas comblées ici : c'est une esquisse, pas une \
         preuve.",
    );
    Demonstration {
        body,
        is_sketch: true,
    }
}

// --- Examples -------------------------------------------------------------- //

const PHYSICS_MARKERS: &[&str] = &[
    "énergie",
    "lagrangien",
    "hamiltonien",
    "champ",
    "jauge",
    "entropie",
    "thermodynamique",
    "quantique",
    "particule",
    "spin",
    "onde",
    "gravité",
    "relativité",
    "symétrie",
    "action",
    "energy",
    "field",
    "gauge",
    "quantum",
    "wave",
    "entropy",
];
const FINANCE_MARKERS: &[&str] = &[
    "marché",
    "prix",
    "actif",
    "portefeuille",
    "volatilité",
    "arbitrage",
    "liquidité",
    "spread",
    "carnet",
    "ordre",
    "rendement",
    "risque",
    "couverture",
    "option",
    "trading",
    "exécution",
    "market",
    "price",
    "portfolio",
    "volatility",
    "arbitrage",
    "liquidity",
    "orderbook",
];

/// Which of `markers` the text really mentions.
///
/// Matching is on **whole tokens**, not substrings. A substring test looks
/// harmless until "profondeur" matches the physics marker "onde" and the
/// chapter sprouts a wave-mechanics example for a passage about order-book
/// depth — which is precisely the fabricated cross-domain example the brief
/// forbids. "fraction"/"action" and "champagne"/"champ" fail the same way.
///
/// A marker of six characters or more may still match a longer token that
/// starts with it, so "relativité" catches "relativiste" and "quantique"
/// catches "quantiques"; short markers must match exactly.
fn mentions(text: &str, markers: &[&str]) -> Vec<String> {
    let tokens: std::collections::HashSet<String> =
        crate::embed::tokenize(text).into_iter().collect();
    markers
        .iter()
        .filter(|m| {
            let m = m.to_lowercase();
            tokens.contains(&m)
                || (m.chars().count() >= 6 && tokens.iter().any(|t| t.starts_with(&m)))
        })
        .map(|m| m.to_string())
        .collect()
}

/// Build the worked examples.
///
/// A mathematical example always exists — the chapter is about something. The
/// physics and finance examples are produced **only when the material allows**,
/// i.e. when the transcript or the topic's vocabulary actually touches that
/// domain. Fabricating a finance application for a chapter on bread-making is
/// exactly the "decorative" move the agent brief forbids.
fn build_examples(ctx: &mut Ctx<'_>, topic: &Topic, chapter_text: &str) -> Vec<Example> {
    let haystack = format!(
        "{} {} {}",
        topic.label,
        topic.keywords.join(" "),
        chapter_text
    );
    let phys = mentions(&haystack, PHYSICS_MARKERS);
    let fin = mentions(&haystack, FINANCE_MARKERS);

    let mut wanted = vec!["mathématique"];
    if !phys.is_empty() {
        wanted.push("physique");
    }
    if !fin.is_empty() {
        wanted.push("finance");
    }

    let system = format!(
        "Tu rédiges des exemples travaillés de niveau {} en {}, STRICTEMENT fondés sur la \
         transcription fournie : chaque exemple doit pouvoir être rattaché à une phrase de \
         l'extrait. Réponds uniquement en JSON: \
         {{\"examples\":[{{\"domain\":\"mathématique|physique|finance\",\"text\":\"...\",\
         \"from_video\":true|false}}]}}. \
         \"from_video\" est false quand l'exemple est une illustration de ton cru : dans ce cas \
         il doit rester une analogie, sans chiffre ni résultat inventé. \
         Domaines demandés: {}.",
        ctx.config.level,
        ctx.config.language,
        wanted.join(", ")
    );
    let user = format!(
        "Thème: {}\nTermes: {}\nIndices physique: {}\nIndices finance: {}\n\nTranscription:\n{}",
        topic.label,
        topic.keywords.join(", "),
        phys.join(", "),
        fin.join(", "),
        chapter_text.chars().take(6000).collect::<String>()
    );
    if let Some(v) = ctx.ask_json(&system, &user) {
        let parsed: Vec<Example> = v["examples"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| {
                        let text = x["text"].as_str()?.trim().to_string();
                        if text.is_empty() {
                            return None;
                        }
                        let domain = match x["domain"].as_str().unwrap_or("") {
                            d if d.starts_with("phys") => ExampleDomain::Physics,
                            d if d.starts_with("fin") => ExampleDomain::Finance,
                            _ => ExampleDomain::Maths,
                        };
                        // A domain the material does not support is dropped even
                        // when the model offers it.
                        if domain == ExampleDomain::Physics && phys.is_empty() {
                            return None;
                        }
                        if domain == ExampleDomain::Finance && fin.is_empty() {
                            return None;
                        }
                        Some(Example {
                            domain,
                            text,
                            from_video: x["from_video"].as_bool().unwrap_or(false),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !parsed.is_empty() {
            return parsed;
        }
    }

    // Lexical path: point at the material instead of inventing an application.
    let mut out = vec![Example {
        domain: ExampleDomain::Maths,
        text: format!(
            "Prendre les termes {} tels qu'employés dans le passage et écrire, pour chacun, \
             l'objet mathématique qu'il désigne et son type (ensemble, application, mesure, \
             métrique). L'exercice est entièrement contenu dans le vocabulaire de la vidéo.",
            topic
                .keywords
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ),
        from_video: true,
    }];
    if !phys.is_empty() {
        out.push(Example {
            domain: ExampleDomain::Physics,
            text: format!(
                "Le passage mentionne {} : repérer où ces notions apparaissent et vérifier si \
                 elles y sont employées au sens physique ou par analogie.",
                phys.join(", ")
            ),
            from_video: true,
        });
    }
    if !fin.is_empty() {
        out.push(Example {
            domain: ExampleDomain::Finance,
            text: format!(
                "Le passage mentionne {} : reconstituer la grandeur de marché concernée et \
                 l'unité dans laquelle elle se mesure.",
                fin.join(", ")
            ),
            from_video: true,
        });
    }
    out
}

// --- Exercises ------------------------------------------------------------- //

/// Three graded exercises minimum, ★ to ★★★.
///
/// The lexical versions are intentionally *tasks on the material* rather than
/// invented problems: "reconstruct this passage's argument", "check this
/// equation numerically", "extend it and compare against the corpus". Those are
/// answerable, gradable, and impossible to get factually wrong.
fn build_exercises(
    ctx: &mut Ctx<'_>,
    topic: &Topic,
    pivot: &PivotEquation,
    evidence: &[SalientPassage],
    number: usize,
) -> Vec<Exercise> {
    let min = ctx.config.exercises_per_chapter.max(3);
    let system = format!(
        "Tu rédiges {min} exercices de difficulté croissante en {}, STRICTEMENT fondés sur la \
         transcription et sur l'équation fournie. Réponds uniquement en JSON: \
         {{\"exercises\":[{{\"stars\":1|2|3,\"statement\":\"...\"}}]}}. \
         Un exercice ★ est direct, ★★ demande un calcul, ★★★ est de niveau recherche \
         (ouverture, généralisation, lien avec la littérature). N'invente ni donnée numérique \
         ni résultat absent de la transcription.",
        ctx.config.language
    );
    let user = format!(
        "Thème: {}\nÉquation pivot: {}\nPassages (timecodes): {}\n\nExtraits:\n{}",
        topic.label,
        pivot
            .latex
            .clone()
            .unwrap_or_else(|| NO_EQUATION.to_string()),
        evidence
            .iter()
            .map(|p| p.timecode.clone())
            .collect::<Vec<_>>()
            .join(", "),
        evidence
            .iter()
            .map(|p| p.quote(600))
            .collect::<Vec<_>>()
            .join("\n---\n")
    );
    if let Some(v) = ctx.ask_json(&system, &user) {
        let mut parsed: Vec<Exercise> = v["exercises"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| {
                        let statement = x["statement"].as_str()?.trim().to_string();
                        if statement.is_empty() {
                            return None;
                        }
                        Some(Exercise {
                            stars: x["stars"].as_u64().unwrap_or(1).clamp(1, 3) as u8,
                            statement,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        if parsed.len() >= min {
            parsed.sort_by_key(|e| e.stars);
            return parsed;
        }
        // Too few: keep what came back and top up lexically rather than
        // dropping a usable exercise.
        let mut out = parsed;
        out.extend(lexical_exercises(topic, pivot, evidence, number));
        out.sort_by_key(|e| e.stars);
        out.truncate(min.max(3).max(out.len().min(6)));
        return out;
    }
    lexical_exercises(topic, pivot, evidence, number)
}

fn lexical_exercises(
    topic: &Topic,
    pivot: &PivotEquation,
    evidence: &[SalientPassage],
    number: usize,
) -> Vec<Exercise> {
    let first_tc = evidence
        .first()
        .map(|p| p.timecode.clone())
        .unwrap_or_else(|| "0:00".to_string());
    let eq = match &pivot.latex {
        Some(l) => format!("$${l}$$"),
        None => format!("*{NO_EQUATION}*"),
    };
    vec![
        Exercise {
            stars: 1,
            statement: format!(
                "Reformuler en une phrase ce que le passage à {first_tc} établit à propos de \
                 « {} », puis replacer les termes {} dans cette phrase.",
                topic.label,
                topic
                    .keywords
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        },
        Exercise {
            stars: 2,
            statement: match &pivot.latex {
                Some(_) => format!(
                    "Vérifier numériquement la relation pivot {eq} sur un cas de votre choix, \
                     en reprenant les valeurs énoncées dans le passage. Reporter l'erreur \
                     relative obtenue dans la cellule `ch{number:02}-pivot` du carnet compagnon."
                ),
                None => format!(
                    "Le passage n'énonce pas de relation quantifiée ({NO_EQUATION}). Construire \
                     la plus petite expérience numérique qui rendrait le propos falsifiable, et \
                     dire quelle grandeur il faudrait mesurer."
                ),
            },
        },
        Exercise {
            stars: 3,
            statement: format!(
                "Niveau recherche. Situer « {} » par rapport à la littérature : identifier un \
                 résultat qui le généralise, énoncer l'hypothèse que la vidéo laisse implicite, \
                 et proposer un test empirique (intervalles de confiance par bootstrap par \
                 blocs, ℓ ≈ 21, B ≥ 2000) qui distinguerait les deux.",
                topic.label
            ),
        },
    ]
}

// --- Prerequisites, related material, lab reference ------------------------ //

/// Prerequisites, from three sources that do not overlap.
///
/// The concept graph's `Precedes` edges are explicitly a *hint* in
/// [`crate::graph`] ("lecturers usually build up"), so they are phrased as a
/// hint here too. `thotbook_paper_prerequisites` is the only source that is a
/// real roadmap, and it needs an arXiv id, which only a video that cites one
/// can provide.
fn prerequisites(ctx: &mut Ctx<'_>, topic_id: usize, previous: &[Chapter]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();

    if let Some(g) = &ctx.graph {
        let me = format!("t{topic_id}");
        let earlier: Vec<String> = g
            .edges_of(EdgeKind::Precedes)
            .filter(|e| e.to == me)
            .filter_map(|e| g.node(&e.from).map(|n| n.label.clone()))
            .collect();
        for label in earlier {
            out.push(format!("{label} (introduit plus tôt dans la vidéo)"));
        }
    }
    if out.is_empty() {
        for ch in previous.iter().rev().take(2) {
            out.push(format!("Chapitre {} — {}", ch.number, ch.title));
        }
    }

    if ctx.mcp_enabled() {
        let arxiv = ctx
            .analysis
            .references
            .iter()
            .find(|r| r.kind == RefKind::ArXiv)
            .map(|r| r.raw.trim_start_matches("arXiv:").to_string());
        if let Some(id) = arxiv {
            if let Some(roadmap) = ctx.mcp.paper_prerequisites(&id, "standard") {
                for line in roadmap
                    .lines()
                    .map(str::trim)
                    .filter(|l| l.starts_with('-') || l.starts_with('*'))
                    .take(6)
                {
                    out.push(format!(
                        "{} — feuille de route `thotbook_paper_prerequisites` pour arXiv:{id}",
                        line.trim_start_matches(['-', '*']).trim()
                    ));
                }
            }
        }
    }

    out.dedup();
    out
}

fn related_material(ctx: &mut Ctx<'_>, topic: &Topic) -> Vec<McpHit> {
    if !ctx.mcp_enabled() {
        return Vec::new();
    }
    let query = equation_query(topic);
    let mut out = ctx.mcp.search(&query, 5);
    out.extend(ctx.mcp.notebooks(Some(&query), 3));
    // Same title from two tools is one entry.
    let mut seen: BTreeSet<String> = BTreeSet::new();
    out.retain(|h| seen.insert(h.title.to_lowercase()));
    out.truncate(6);
    out
}

fn labref(ctx: &mut Ctx<'_>, number: usize, topic: &Topic, related: &[McpHit]) -> LabRef {
    let existing = related.iter().find(|h| h.kind == "notebook");
    let notebook = match existing {
        Some(h) => {
            h.id.clone()
                .unwrap_or_else(|| format!("{}.ipynb", slug(&h.title)))
        }
        None => format!("notebooks/{}_lab.ipynb", ctx.analysis.video_id),
    };
    LabRef {
        notebook,
        cell: format!("ch{number:02}-{}", slug(&topic.label)),
        url: existing
            .and_then(|h| h.id.clone())
            .map(|id| format!("thotbook://notebook/{id}")),
    }
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_matches('-').chars().take(40).collect()
}

// --- Bibliography ---------------------------------------------------------- //

/// One bibliography entry, whatever it came from.
#[derive(Debug, Clone)]
pub struct BibEntry {
    pub label: String,
    pub text: String,
    pub url: Option<String>,
    /// Timecode of the mention, when the video is the source.
    pub timecode: Option<String>,
    /// `vidéo`, `ThotBook`, `arXiv`.
    pub origin: &'static str,
}

fn build_bibliography(ctx: &mut Ctx<'_>, chapters: &[Chapter]) -> Vec<BibEntry> {
    let mut out: Vec<BibEntry> = ctx
        .analysis
        .references
        .iter()
        .enumerate()
        .map(|(i, r)| BibEntry {
            label: match r.kind {
                RefKind::ArXiv => format!("arXiv{}", i + 1),
                RefKind::Doi => format!("DOI{}", i + 1),
                RefKind::Url => format!("Web{}", i + 1),
                RefKind::Book => format!("Ouvrage{}", i + 1),
                RefKind::AuthorYear => format!("Cité{}", i + 1),
            },
            text: r.raw.clone(),
            url: r.url.clone().or_else(|| {
                (!r.timecode.is_empty())
                    .then(|| crate::fetch::watch_url(&ctx.analysis.video_id, Some(r.at)))
            }),
            timecode: (!r.timecode.is_empty()).then(|| r.timecode.clone()),
            origin: "vidéo",
        })
        .collect();

    if ctx.mcp_enabled() {
        // One corpus query and one arXiv query for the whole document: the
        // bibliography is about the video's subject, not about each chapter.
        let query: String = chapters
            .iter()
            .flat_map(|c| c.keywords.iter().take(2))
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        if !query.trim().is_empty() {
            for (i, h) in ctx.mcp.papers(Some(&query), 5).into_iter().enumerate() {
                out.push(BibEntry {
                    label: format!("TB{}", i + 1),
                    text: match &h.id {
                        Some(id) => format!("{} [ThotBook `{id}`]", h.title),
                        None => h.title.clone(),
                    },
                    url: None,
                    timecode: None,
                    origin: "ThotBook",
                });
            }
            for (i, h) in ctx.mcp.arxiv_search(&query, 5).into_iter().enumerate() {
                out.push(BibEntry {
                    label: format!("AX{}", i + 1),
                    text: h.title.clone(),
                    url: h
                        .id
                        .as_ref()
                        .map(|id| format!("https://arxiv.org/abs/{id}")),
                    timecode: None,
                    origin: "arXiv",
                });
            }
        }
    }
    out
}

// --------------------------------------------------------------------------- //
// Rendering — Markdown
// --------------------------------------------------------------------------- //

/// The banner a degraded document opens with.
///
/// It names the sources, not just the fact: an operator reading "modèle de
/// langue injoignable" knows to start `llm-serve`, whereas "mode dégradé"
/// tells them nothing and gets ignored.
fn degradation_banner(report: &CourseReport) -> String {
    let mut out = String::new();
    if report.is_degraded {
        out.push_str(
            "> ## ⚠ DOCUMENT DÉGRADÉ — CONTENU LEXICAL UNIQUEMENT\n>\n\
             > Ni modèle de langue ni corpus de recherche n'étaient joignables pendant la \
             génération. Ce document n'explique rien : il décrit la structure mesurée par la \
             géométrie et cite la vidéo verbatim. **Il n'est pas publiable comme cours ni comme \
             article.**\n>\n> Sources indisponibles :\n",
        );
    } else if !report.unavailable.is_empty() {
        out.push_str("> ### Génération partiellement dégradée\n>\n> Sources indisponibles :\n");
    }
    if !out.is_empty() {
        for u in &report.unavailable {
            out.push_str(&format!("> - {u}\n"));
        }
        out.push_str(">\n");
        out.push_str(&format!(
            "> Provenance : {} appel(s) de modèle, {} appel(s) MCP réussis.\n\n",
            report.llm_calls, report.mcp_calls
        ));
    }
    if report.structure_needs_review {
        out.push_str(
            "> **Structure à relire.** Les deux segmenteurs indépendants (ruptures de \
             Fisher–Rao et dynamique de la trajectoire) ne s'accordent pas sur le découpage \
             en chapitres : un regard humain est nécessaire avant publication.\n\n",
        );
    }
    out
}

fn render_markdown(
    analysis: &VideoAnalysis,
    title: &str,
    chapters: &[Chapter],
    bibliography: &[BibEntry],
    report: &CourseReport,
    config: &CourseConfig,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {title}\n\n"));
    out.push_str(&degradation_banner(report));

    out.push_str(&format!(
        "> Cours synthétisé depuis [{}]({}) — {} · durée {} · {} thèmes, {} segments · niveau {}.\n",
        if analysis.channel.is_empty() {
            analysis.video_id.as_str()
        } else {
            analysis.channel.as_str()
        },
        analysis.url,
        analysis.language,
        hhmmss(analysis.duration),
        analysis.topics.len(),
        analysis.segments.len(),
        config.level
    ));
    out.push_str(&format!(
        "> Structure par géométrie de l'information (Fisher–Rao sur le simplexe des thèmes). \
         Plongements `{}`{}{}.\n",
        analysis.embedder,
        if report.llm_used {
            ", rédaction assistée par modèle"
        } else {
            ", sans modèle de langue"
        },
        if report.mcp_used {
            ", priors issus du corpus ThotBook"
        } else {
            ", sans corpus de recherche"
        }
    ));
    if let Some(a) = analysis.boundary_agreement {
        out.push_str(&format!(
            "> Accord des segmenteurs : {:.0} %{}.\n",
            a * 100.0,
            if a < AGREEMENT_FLOOR {
                " — **à relire**"
            } else {
                ""
            }
        ));
    }
    out.push_str(&format!(
        "> Équations sourcées : {}/{} chapitres.\n\n",
        report.equations_sourced,
        report.chapters.max(1)
    ));

    // Carte du cours
    out.push_str("## Carte du cours\n\n");
    out.push_str("| # | Chapitre | Part | Équation pivot | Entrée |\n|---|---|---|---|---|\n");
    for ch in chapters {
        let share = analysis
            .topic(ch.topic_id)
            .map(|t| t.share * 100.0)
            .unwrap_or(0.0);
        out.push_str(&format!(
            "| {} | [{}](#{}-{}) | {:.0}% | {} | [écouter]({}) |\n",
            ch.number,
            ch.title,
            ch.number,
            slug(&ch.title),
            share,
            if ch.pivot.latex.is_some() {
                "oui"
            } else {
                "—"
            },
            // Where the chapter begins, not where its strongest passage is:
            // this column is a "start here" link.
            ch.entry_url.clone()
        ));
    }
    out.push('\n');

    for ch in chapters {
        out.push_str(&render_chapter_md(ch, config));
    }

    if !analysis.boundaries.is_empty() {
        out.push_str("## Ruptures conceptuelles\n\n");
        out.push_str(
            "Instants où la distribution thématique se déplace le plus vite sur la variété \
             (distance de Fisher–Rao entre les barycentres de part et d'autre) :\n\n",
        );
        for b in &analysis.boundaries {
            if let Some(w) = analysis.windows.get(b.index) {
                out.push_str(&format!(
                    "- [{}]({}) — d<sub>FR</sub> = {:.3} rad (z = {:.1}), JS = {:.3} nats\n",
                    hhmmss(w.start),
                    crate::fetch::watch_url(&analysis.video_id, Some(w.start)),
                    b.fisher_rao,
                    b.z_score,
                    b.jensen_shannon
                ));
            }
        }
        out.push('\n');
    }

    if !bibliography.is_empty() {
        out.push_str("## Bibliographie\n\n");
        for e in bibliography {
            let when = e
                .timecode
                .as_ref()
                .map(|t| format!(" — {t}"))
                .unwrap_or_default();
            match &e.url {
                Some(u) => {
                    out.push_str(&format!("- [{}]({}){} *({})*\n", e.text, u, when, e.origin))
                }
                None => out.push_str(&format!("- {}{} *({})*\n", e.text, when, e.origin)),
            }
        }
        out.push('\n');
    }

    out.push_str("---\n\n");
    out.push_str(&format!(
        "*Généré par `thotbook-ai / llm-video` — {} chapitres, {} appels de modèle, {} appels MCP. \
         Chaque affirmation renvoie à un timecode : une phrase sans timecode est une phrase à \
         vérifier.*\n",
        report.chapters, report.llm_calls, report.mcp_calls
    ));
    out
}

fn render_chapter_md(ch: &Chapter, config: &CourseConfig) -> String {
    let mut out = String::new();
    out.push_str(&format!("## {}. {}\n\n", ch.number, ch.title));

    if !ch.prerequisites.is_empty() {
        out.push_str("**Prérequis**\n\n");
        for p in &ch.prerequisites {
            out.push_str(&format!("- {p}\n"));
        }
        out.push('\n');
    }
    if !ch.keywords.is_empty() {
        out.push_str(&format!("*Notions clés :* {}\n\n", ch.keywords.join(", ")));
    }

    for p in &ch.intro {
        out.push_str(p.trim());
        out.push_str("\n\n");
    }

    out.push_str(&format!(
        "**Théorème / Modèle utilisé** — {} *({})*{}\n\n",
        ch.result.name,
        ch.result.cross_ref,
        if ch.result.attributed {
            ""
        } else {
            " — nom déduit du vocabulaire du passage, non attribué dans la vidéo"
        }
    ));

    out.push_str("**Équation pivot**\n\n");
    match &ch.pivot.latex {
        Some(l) => {
            out.push_str(&format!("$$\n{l}\n$$\n\n"));
            out.push_str(&format!("*Source : {}.*\n\n", ch.pivot.provenance()));
        }
        None => out.push_str(&format!(
            "*{NO_EQUATION}* — aucune relation n'a pu être sourcée ni dans la transcription, ni \
             dans le corpus ThotBook, ni par un modèle contraint à la transcription. Rien n'est \
             inventé ici.\n\n"
        )),
    }

    out.push_str(&format!(
        "**Démonstration{}**\n\n{}\n\n",
        if ch.demonstration.is_sketch {
            " (esquisse)"
        } else {
            ""
        },
        ch.demonstration.with_tombstone()
    ));

    out.push_str(&format!(
        "**Ce que montre le passage** — {}\n\n",
        ch.what_the_passage_shows
    ));

    if !ch.evidence.is_empty() {
        out.push_str("**Pièces au dossier** (passages retenus par l'attention)\n\n");
        out.push_str(&format!("*{}*\n\n", ch.dispersion_note));
        for p in &ch.evidence {
            out.push_str(&format!(
                "- [{}]({}) — poids d'attention **{:.3}**\n  > {}\n",
                p.timecode,
                p.url,
                p.weight,
                p.quote(600)
            ));
        }
        out.push('\n');
    }

    if !ch.figures.is_empty() {
        out.push_str("**Figures**\n\n");
        for f in &ch.figures {
            out.push_str(&format!(
                "![{}]({}) — *{} ({})*\n\n",
                f.caption,
                f.path_or_url,
                f.caption,
                hhmmss(f.at)
            ));
        }
    }

    out.push_str(&format!("**Résultat attendu** — {}\n\n", ch.expected));
    out.push_str(&format!("**Lecture** — {}\n\n", ch.reading));
    out.push_str(&format!("**Conclusion** — {}\n\n", ch.conclusion));

    out.push_str(&format!("> **Intuition.** {}\n\n", ch.intuition));

    if !ch.examples.is_empty() {
        out.push_str("**Exemples**\n\n");
        for e in &ch.examples {
            out.push_str(&format!(
                "- *{}* — {}{}\n",
                e.domain.label(),
                e.text,
                if e.from_video {
                    ""
                } else {
                    " *(illustration ajoutée, absente de la vidéo)*"
                }
            ));
        }
        out.push('\n');
    }

    out.push_str("**Exercices**\n\n");
    for ex in &ch.exercises {
        out.push_str(&format!("- {} {}\n", ex.grade(), ex.statement));
    }
    out.push('\n');

    out.push_str(&format!(
        "> **labref.** Carnet compagnon `{}`, cellule `{}`.{}\n\n",
        ch.labref.notebook,
        ch.labref.cell,
        ch.labref
            .url
            .as_ref()
            .map(|u| format!(" Carnet existant : `{u}`."))
            .unwrap_or_default()
    ));

    if !ch.related.is_empty() {
        out.push_str("**À lire à côté**\n\n");
        for h in &ch.related {
            out.push_str(&format!(
                "- {}{}{}\n",
                h.title,
                h.id.as_ref()
                    .map(|i| format!(" (`{i}`)"))
                    .unwrap_or_default(),
                if h.snippet.is_empty() {
                    String::new()
                } else {
                    format!(" — {}", h.snippet)
                }
            ));
        }
        out.push('\n');
    }

    if config.include_transcript && !ch.evidence.is_empty() {
        out.push_str("<details><summary>Transcription des passages cités</summary>\n\n");
        for p in &ch.evidence {
            out.push_str(&format!("> **{}** — {}\n\n", p.timecode, p.text.trim()));
        }
        out.push_str("</details>\n\n");
    }

    out.push_str(&format!(
        "*Approfondir :* `thotbook video zoom {} --topic {} --question \"...\"`\n\n",
        "<video-id>", ch.topic_id
    ));
    out
}

// --------------------------------------------------------------------------- //
// Rendering — LaTeX
// --------------------------------------------------------------------------- //

/// The LaTeX paper.
///
/// The preamble stays inside what `texlive-basic` ships (`amsmath`, `amssymb`,
/// `amsthm`, `geometry`, `hyperref`) — the agent brief's own compile discipline
/// is "no undefined control sequence", and a generated file that needs a
/// private `.sty` fails on every machine but one. The theorem-like environments
/// are therefore declared here rather than assumed.
fn render_latex(
    analysis: &VideoAnalysis,
    title: &str,
    chapters: &[Chapter],
    bibliography: &[BibEntry],
    report: &CourseReport,
    config: &CourseConfig,
) -> String {
    let mut out = String::new();
    out.push_str("\\documentclass[11pt,a4paper]{article}\n");
    out.push_str("\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n");
    out.push_str("\\usepackage[margin=2.4cm]{geometry}\n");
    out.push_str("\\usepackage{amsmath,amssymb,amsthm}\n");
    out.push_str("\\usepackage[hidelinks]{hyperref}\n");
    out.push_str("\\theoremstyle{plain}\n\\newtheorem{theorem}{Théorème}[section]\n");
    out.push_str("\\theoremstyle{definition}\n\\newtheorem{exercice}{Exercice}[section]\n");
    out.push_str("\\newtheorem{exemple}{Exemple}[section]\n");
    out.push_str("\\theoremstyle{remark}\n\\newtheorem*{intuition}{Intuition}\n");
    out.push_str("\\newtheorem*{labref}{Carnet compagnon}\n");
    out.push_str(&format!("\\title{{{}}}\n", tex_escape(title)));
    out.push_str("\\author{Synthèse automatique — thotbook-ai \\texttt{llm-video}}\n");
    out.push_str("\\date{\\today}\n\n\\begin{document}\n\\maketitle\n\n");

    if report.is_degraded {
        out.push_str("\\begin{center}\\fbox{\\parbox{0.92\\textwidth}{\\bfseries\n");
        out.push_str(
            "DOCUMENT DÉGRADÉ — CONTENU LEXICAL UNIQUEMENT. Ni modèle de langue ni corpus de \
             recherche n'étaient joignables : ce document décrit la structure mesurée et cite la \
             vidéo, il n'explique rien et n'est pas publiable.\\\\[2pt]\n",
        );
        out.push_str("Sources indisponibles :\n\\begin{itemize}\n");
        for u in &report.unavailable {
            out.push_str(&format!("\\item {}\n", tex_escape(u)));
        }
        out.push_str("\\end{itemize}}}\\end{center}\n\n");
    } else if !report.unavailable.is_empty() {
        out.push_str("\\begin{center}\\fbox{\\parbox{0.92\\textwidth}{\\small\n");
        out.push_str(
            "Génération partiellement dégradée. Sources indisponibles :\n\\begin{itemize}\n",
        );
        for u in &report.unavailable {
            out.push_str(&format!("\\item {}\n", tex_escape(u)));
        }
        out.push_str("\\end{itemize}}}\\end{center}\n\n");
    }
    if report.structure_needs_review {
        out.push_str(
            "\\par\\noindent\\textbf{Structure à relire :} les deux segmenteurs indépendants ne \
             s'accordent pas sur le découpage en chapitres.\\par\n\n",
        );
    }

    out.push_str("\\section*{Source et méthode}\n");
    out.push_str(&format!(
        "Source : \\url{{{}}} (durée {}, niveau visé {}). La structure thématique est obtenue \
         sans supervision : chaque fenêtre de transcription est projetée sur le simplexe \
         $\\Delta^{{K-1}}$ des $K={}$ thèmes via la postérieure d'un mélange de von \
         Mises--Fisher, puis les ruptures sont détectées par la distance géodésique de \
         Fisher--Rao $d(p,q) = 2\\arccos\\sum_k \\sqrt{{p_k q_k}}$. Les passages cités sont \
         sélectionnés par attention produit-scalaire normalisée, dont le poids est reporté.\n\n",
        analysis.url,
        hhmmss(analysis.duration),
        tex_escape(&config.level),
        analysis.topics.len()
    ));
    out.push_str(&format!(
        "Provenance : {} appel(s) de modèle de langue, {} appel(s) MCP, {} équation(s) sourcée(s) \
         sur {} chapitre(s).\n\n",
        report.llm_calls, report.mcp_calls, report.equations_sourced, report.chapters
    ));

    for ch in chapters {
        out.push_str(&render_chapter_tex(ch));
    }

    if !bibliography.is_empty() {
        out.push_str("\\begin{thebibliography}{99}\n");
        for e in bibliography {
            let link = e
                .url
                .as_ref()
                .map(|u| format!(" \\url{{{u}}}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "\\bibitem[{}]{{{}}} {} ({}).{}\n",
                tex_escape(&e.label),
                slug(&e.label),
                tex_escape(&e.text),
                e.origin,
                link
            ));
        }
        out.push_str("\\end{thebibliography}\n");
    }

    out.push_str("\n\\end{document}\n");
    out
}

fn render_chapter_tex(ch: &Chapter) -> String {
    let mut out = String::new();
    out.push_str(&format!("\\section{{{}}}\n", tex_escape(&ch.title)));

    if !ch.prerequisites.is_empty() {
        out.push_str("\\paragraph{Prérequis.}\n\\begin{itemize}\n");
        for p in &ch.prerequisites {
            out.push_str(&format!("\\item {}\n", tex_escape(p)));
        }
        out.push_str("\\end{itemize}\n");
    }
    for p in &ch.intro {
        out.push_str(&tex_escape(p.trim()));
        out.push_str("\n\n");
    }

    out.push_str("\\begin{theorem}[");
    out.push_str(&tex_escape(&ch.result.name));
    out.push_str("]\n");
    out.push_str(&tex_escape(&ch.what_the_passage_shows));
    out.push_str(&format!(
        "\n\\par\\noindent\\footnotesize Renvoi : {}.",
        tex_escape(&ch.result.cross_ref)
    ));
    if !ch.result.attributed {
        out.push_str(" Nom déduit du vocabulaire du passage, non attribué dans la vidéo.");
    }
    out.push_str("\\normalsize\n\\end{theorem}\n\n");

    out.push_str("\\paragraph{Équation pivot.}\n");
    match &ch.pivot.latex {
        Some(l) => {
            // The body is LaTeX already: escaping it would destroy it.
            out.push_str(&format!("\\begin{{equation*}}\n{l}\n\\end{{equation*}}\n"));
            out.push_str(&format!(
                "\\par\\noindent\\footnotesize Source : {}.\\normalsize\n\n",
                tex_escape(&ch.pivot.provenance())
            ));
        }
        None => out.push_str(&format!(
            "\\emph{{{}}} — aucune relation sourçable; rien n'est inventé.\n\n",
            tex_escape(NO_EQUATION)
        )),
    }

    out.push_str(&format!(
        "\\begin{{proof}}{}\n{}\n\\end{{proof}}\n\n",
        if ch.demonstration.is_sketch {
            "[Esquisse]"
        } else {
            ""
        },
        tex_escape(ch.demonstration.body.trim())
    ));

    if !ch.evidence.is_empty() {
        out.push_str("\\paragraph{Pièces au dossier.}\n");
        out.push_str(&format!(
            "{}\n\\begin{{itemize}}\n",
            tex_escape(&ch.dispersion_note)
        ));
        for p in &ch.evidence {
            out.push_str(&format!(
                "\\item \\href{{{}}}{{{}}} (poids {:.3}) : « {} »\n",
                p.url,
                tex_escape(&p.timecode),
                p.weight,
                tex_escape(&p.quote(400))
            ));
        }
        out.push_str("\\end{itemize}\n\n");
    }

    for f in &ch.figures {
        out.push_str(&format!(
            "\\par\\noindent Figure : \\texttt{{{}}} — {} ({}).\\par\n\n",
            tex_escape(&f.path_or_url),
            tex_escape(&f.caption),
            hhmmss(f.at)
        ));
    }

    out.push_str(&format!(
        "\\paragraph{{Résultat attendu.}} {}\n\n\\paragraph{{Lecture.}} {}\n\n\
         \\paragraph{{Conclusion.}} {}\n\n",
        tex_escape(&ch.expected),
        tex_escape(&ch.reading),
        tex_escape(&ch.conclusion)
    ));

    out.push_str(&format!(
        "\\begin{{intuition}}\n{}\n\\end{{intuition}}\n\n",
        tex_escape(&ch.intuition)
    ));

    for e in &ch.examples {
        out.push_str(&format!(
            "\\begin{{exemple}}[{}]\n{}{}\n\\end{{exemple}}\n\n",
            tex_escape(e.domain.label()),
            tex_escape(&e.text),
            if e.from_video {
                ""
            } else {
                " (illustration ajoutée, absente de la vidéo)"
            }
        ));
    }

    for ex in &ch.exercises {
        out.push_str(&format!(
            "\\begin{{exercice}}[{}]\n{}\n\\end{{exercice}}\n\n",
            ex.grade(),
            tex_escape(&ex.statement)
        ));
    }

    out.push_str(&format!(
        "\\begin{{labref}}\nCarnet \\texttt{{{}}}, cellule \\texttt{{{}}}.\n\\end{{labref}}\n\n",
        tex_escape(&ch.labref.notebook),
        tex_escape(&ch.labref.cell)
    ));

    if !ch.related.is_empty() {
        out.push_str("\\paragraph{À lire à côté.}\n\\begin{itemize}\n");
        for h in &ch.related {
            out.push_str(&format!("\\item {}\n", tex_escape(&h.title)));
        }
        out.push_str("\\end{itemize}\n\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::pipeline::{analyse, AnalysisConfig};
    use crate::transcript::{Cue, Transcript, WindowConfig};

    fn transcript() -> Transcript {
        let blocks = [
            "la métrique de Fisher et la distance de Rao sur la variété statistique donc la \
             géodésique est bien définie car la métrique est riemannienne on obtient \
             d(p,q) = 2*arccos(bc) voir Amari (1985) et arXiv 1609.04747",
            "le carnet d'ordres la liquidité le spread bid ask du marché donc le coût \
             d'exécution augmente avec la profondeur et le prix dérive",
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
        Transcript {
            video_id: "vid123".into(),
            title: "Géométrie & marchés".into(),
            channel: "Chaîne".into(),
            language: "fr".into(),
            cues,
            ..Default::default()
        }
    }

    fn analysis() -> VideoAnalysis {
        let mut e = HashEmbedder::new(512);
        analyse(
            &transcript(),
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

    fn degraded(format: Format) -> Course {
        generate(
            &analysis(),
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                format,
                use_llm: false,
                use_mcp: false,
                ..Default::default()
            },
        )
    }

    #[test]
    fn a_course_is_produced_with_no_model_and_no_corpus() {
        let c = degraded(Format::Course);
        assert_eq!(c.extension, "md");
        assert!(c.report.chapters >= 2, "{:?}", c.report);
        assert!(c.body.contains("# Géométrie & marchés"));
        assert!(c.body.contains("Carte du cours"));
    }

    #[test]
    fn the_degraded_path_shouts_instead_of_whispering() {
        let c = degraded(Format::Course);
        assert!(c.report.is_degraded, "{:?}", c.report);
        assert!(!c.report.llm_used);
        assert!(!c.report.mcp_used);
        assert!(
            c.body.contains("DOCUMENT DÉGRADÉ"),
            "no banner in the degraded output"
        );
        assert!(
            c.body.contains("modèle de langue"),
            "the banner must name the missing model"
        );
        assert!(
            c.body.contains("thotbook-research"),
            "the banner must name the missing corpus"
        );
        assert!(
            c.report.unavailable.len() >= 2,
            "{:?}",
            c.report.unavailable
        );
    }

    #[test]
    fn a_report_lets_the_cli_refuse_a_paper() {
        // The contract the CLI depends on: three independent booleans.
        let c = degraded(Format::Paper);
        assert!(c.report.is_degraded);
        assert_eq!(c.report.llm_calls, 0);
        assert_eq!(c.report.mcp_calls, 0);
        // And the LaTeX itself carries the warning, in case it is compiled anyway.
        assert!(c.body.contains("DOCUMENT DÉGRADÉ"));
    }

    #[test]
    fn every_chapter_carries_the_mandatory_sandwich() {
        let c = degraded(Format::Course);
        for section in [
            "**Théorème / Modèle utilisé**",
            "**Équation pivot**",
            "**Démonstration",
            "**Ce que montre le passage**",
            "**Résultat attendu**",
            "**Lecture**",
            "**Conclusion**",
            "**Intuition.**",
            "**Exemples**",
            "**Exercices**",
            "**labref.**",
            "**Pièces au dossier**",
        ] {
            assert!(
                c.body.contains(section),
                "missing mandatory section {section}"
            );
        }
    }

    #[test]
    fn a_demonstration_is_marked_as_a_sketch_and_closed_with_a_tombstone() {
        let c = degraded(Format::Course);
        assert!(
            c.body.contains("**Démonstration (esquisse)**"),
            "a sketch must announce itself"
        );
        assert!(c.body.contains('□'), "no tombstone");
    }

    #[test]
    fn nothing_is_invented_when_no_equation_can_be_sourced() {
        // A transcript with no mathematics at all.
        let mut t = transcript();
        for cue in t.cues.iter_mut() {
            cue.text = "on parle de cuisine et de pain et de levain sans aucune formule".into();
        }
        let mut e = HashEmbedder::new(512);
        let a = analyse(
            &t,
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
        .unwrap();
        let c = generate(
            &a,
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                use_llm: false,
                use_mcp: false,
                ..Default::default()
            },
        );
        assert!(
            c.body.contains(NO_EQUATION),
            "the honest fallback is missing"
        );
        assert_eq!(c.report.equations_sourced, 0);
        assert!(c.report.equations_missing >= 1);
        assert!(
            !c.body.contains("$$\n$$"),
            "an empty equation block was emitted"
        );
    }

    #[test]
    fn a_spoken_equation_is_sourced_from_the_transcript_with_its_timecode() {
        let c = degraded(Format::Course);
        assert!(
            c.report.equations_sourced >= 1,
            "the spoken d(p,q) = … was not picked up: {:?}",
            c.report
        );
        assert!(
            c.body.contains("transcrite telle qu'énoncée"),
            "provenance of the transcript-sourced equation is not stated"
        );
    }

    #[test]
    fn evidence_is_quoted_with_a_clickable_timecode_and_its_weight() {
        let c = degraded(Format::Course);
        assert!(
            c.body.contains("youtube.com/watch?v=vid123&t="),
            "no deep link"
        );
        assert!(
            c.body.contains("poids d'attention"),
            "the attention weight is not shown"
        );
    }

    #[test]
    fn at_least_three_graded_exercises_per_chapter() {
        let c = degraded(Format::Course);
        let one = c.body.matches("- ★ ").count();
        let two = c.body.matches("- ★★ ").count();
        let three = c.body.matches("- ★★★ ").count();
        assert!(one >= c.report.chapters, "★ missing: {one}");
        assert!(two >= c.report.chapters, "★★ missing: {two}");
        assert!(three >= c.report.chapters, "★★★ missing: {three}");
    }

    #[test]
    fn the_exercise_floor_cannot_be_configured_away() {
        let c = generate(
            &analysis(),
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                exercises_per_chapter: 0,
                use_llm: false,
                use_mcp: false,
                ..Default::default()
            },
        );
        assert!(c.body.matches("- ★★★ ").count() >= 1);
    }

    /// Regression: markers used to be matched as substrings, so "profondeur"
    /// (order-book depth) contained the physics marker "onde" and a chapter on
    /// market microstructure grew a wave-mechanics example.
    #[test]
    fn domain_markers_match_whole_words_not_substrings() {
        assert!(
            mentions("la profondeur du carnet d'ordres", PHYSICS_MARKERS).is_empty(),
            "\"profondeur\" must not count as the physics marker \"onde\""
        );
        assert!(
            mentions("une fraction du volume", PHYSICS_MARKERS).is_empty(),
            "\"fraction\" must not count as \"action\""
        );
        // Real mentions still land, including inflected forms of long markers.
        assert!(!mentions("le champ de jauge", PHYSICS_MARKERS).is_empty());
        assert!(
            mentions("des corrections quantiques", PHYSICS_MARKERS)
                .contains(&"quantique".to_string()),
            "a six-letter marker should still catch its plural"
        );
        assert!(!mentions("le spread du marché", FINANCE_MARKERS).is_empty());
    }

    #[test]
    fn examples_only_claim_the_domains_the_material_supports() {
        let c = degraded(Format::Course);
        // The transcript talks about markets, so finance is allowed.
        assert!(c.body.contains("*finance*"), "finance example missing");
        // It never mentions energy, gauge fields or quanta.
        assert!(
            !c.body.contains("*physique*"),
            "a physics example was invented for material that has none"
        );
    }

    #[test]
    fn a_paper_is_compilable_latex_with_escaped_title() {
        let c = degraded(Format::Paper);
        assert_eq!(c.extension, "tex");
        assert!(c.body.starts_with("\\documentclass"));
        assert!(c.body.trim_end().ends_with("\\end{document}"));
        assert!(
            c.body.contains("\\title{Géométrie \\& marchés}"),
            "ampersand not escaped"
        );
        assert!(c.body.contains("\\begin{thebibliography}"));
        assert!(c.body.contains("\\begin{proof}[Esquisse]"));
        assert!(c.body.contains("\\begin{exercice}"));
        assert!(c.body.contains("\\begin{labref}"));
    }

    #[test]
    fn latex_math_is_not_escaped_into_oblivion() {
        let c = degraded(Format::Paper);
        if c.report.equations_sourced > 0 {
            assert!(c.body.contains("\\begin{equation*}"));
            assert!(
                !c.body.contains("\\textbackslash{}arccos"),
                "the equation body was tex-escaped"
            );
        }
    }

    #[test]
    fn the_bibliography_keeps_the_video_s_own_references() {
        let c = degraded(Format::Course);
        assert!(c.body.contains("arXiv:1609.04747"), "video reference lost");
        assert!(c.body.contains("Amari (1985)"));
        assert!(
            c.body.contains("*(vidéo)*"),
            "origin of the entry not stated"
        );
    }

    #[test]
    fn prerequisites_are_present_and_phrased_as_hints() {
        let c = degraded(Format::Course);
        assert!(c.body.contains("**Prérequis**"));
    }

    #[test]
    fn a_disabled_mcp_client_is_never_consulted() {
        let mcp = McpClient::disabled();
        let _ = generate(
            &analysis(),
            &LlmClient::disabled(),
            &mcp,
            &CourseConfig::default(),
        );
        assert_eq!(mcp.successful_calls(), 0);
        assert_eq!(mcp.failed_calls(), 0, "a disabled client must not even try");
    }

    #[test]
    fn a_low_segmenter_agreement_is_surfaced() {
        let mut a = analysis();
        a.boundary_agreement = Some(0.1);
        let c = generate(
            &a,
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                use_llm: false,
                use_mcp: false,
                ..Default::default()
            },
        );
        assert!(c.report.structure_needs_review);
        assert!(c.body.contains("Structure à relire"));
        a.boundary_agreement = Some(0.9);
        let ok = generate(
            &a,
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                use_llm: false,
                use_mcp: false,
                ..Default::default()
            },
        );
        assert!(!ok.report.structure_needs_review);
        assert!(!ok.body.contains("Structure à relire"));
    }

    #[test]
    fn the_lexical_embedder_is_reported_as_a_missing_source() {
        let c = degraded(Format::Course);
        assert!(c.report.lexical_embedder);
        assert!(c
            .report
            .unavailable
            .iter()
            .any(|u| u.contains("embeddings")));
    }

    #[test]
    fn grounding_rejects_a_quotation_that_is_not_there() {
        let transcript = "la métrique de fisher définit une géométrie riemannienne sur la variété";
        assert!(is_grounded(
            "la métrique de Fisher définit une géométrie",
            transcript
        ));
        assert!(!is_grounded(
            "le théorème central limite s'applique aux martingales",
            transcript
        ));
        assert!(!is_grounded("", transcript));
    }

    #[test]
    fn clean_latex_strips_delimiters_and_maps_unicode() {
        assert_eq!(clean_latex("$d(p,q) = 2x$"), "d(p,q) = 2x");
        assert!(clean_latex("a ≤ b").contains("\\leq"));
        assert!(clean_latex("2 × 3").contains("\\times"));
    }

    #[test]
    fn exercise_grades_map_to_stars() {
        for (n, s) in [(1u8, "★"), (2, "★★"), (3, "★★★"), (9, "★★★")] {
            assert_eq!(
                Exercise {
                    stars: n,
                    statement: String::new()
                }
                .grade(),
                s
            );
        }
    }

    #[test]
    fn a_missing_pivot_still_provides_a_demonstration_and_a_tombstone() {
        let d = lexical_demonstration(
            &Topic {
                id: 0,
                label: "Sujet".into(),
                summary: String::new(),
                keywords: vec![],
                share: 0.5,
                segments: vec![],
                best_entry: None,
            },
            "une phrase sans aucun connecteur logique du tout ici",
            &PivotEquation::missing(),
        );
        assert!(d.is_sketch);
        assert!(d.with_tombstone().ends_with('□'));
        assert!(d.body.contains(NO_EQUATION));
    }

    #[test]
    fn a_course_writes_to_disk() {
        let c = degraded(Format::Course);
        let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
        let p = c.write(&dir, "cours").unwrap();
        assert!(p.exists());
        assert_eq!(p.extension().unwrap(), "md");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn generation_is_reproducible_without_a_model() {
        let a = analysis();
        let cfg = CourseConfig {
            use_llm: false,
            use_mcp: false,
            ..Default::default()
        };
        let x = generate(&a, &LlmClient::disabled(), &McpClient::disabled(), &cfg);
        let y = generate(&a, &LlmClient::disabled(), &McpClient::disabled(), &cfg);
        assert_eq!(x.body, y.body);
    }

    #[test]
    fn a_video_with_no_topics_does_not_panic() {
        let mut a = analysis();
        a.topics.clear();
        a.segments.clear();
        let c = generate(
            &a,
            &LlmClient::disabled(),
            &McpClient::disabled(),
            &CourseConfig {
                use_llm: false,
                use_mcp: false,
                use_concept_graph: false,
                ..Default::default()
            },
        );
        assert_eq!(c.report.chapters, 0);
        assert!(c.body.contains("DOCUMENT DÉGRADÉ"));
    }

    #[test]
    fn slug_is_url_safe_and_bounded() {
        assert_eq!(slug("Géométrie & marchés !"), "géométrie-marchés");
        assert!(slug(&"x".repeat(200)).chars().count() <= 40);
        assert_eq!(slug("---"), "");
    }
}
