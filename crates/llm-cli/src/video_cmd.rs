//! `thotbook video …` — the YouTube → course / paper / zoom / discovery chain.
//!
//! Every subcommand works from a cached `analysis.json` when one exists, so
//! `analyse` is paid once and `course`, `zoom` and `discover` are instant and
//! offline. `--refresh` forces a re-fetch.

use std::path::PathBuf;

use clap::{Args, Subcommand};

use llm_video::course::{self, CourseConfig};
use llm_video::discover::{self, DiscoverConfig, Query};
use llm_video::embed;
use llm_video::fetch::FetchConfig;
use llm_video::graph;
use llm_video::mcp::McpClient;
use llm_video::pipeline::{self, AnalysisConfig, VideoAnalysis};
use llm_video::synth::Format;
use llm_video::topics::LlmClient;
use llm_video::transcript::{hhmmss, WindowConfig};
use llm_video::zoom::{self, Target, ZoomConfig};

type Boxed = Result<(), Box<dyn std::error::Error>>;

#[derive(Subcommand)]
pub enum VideoAction {
    /// Extract the topics of a video and their semantics.
    Analyse(AnalyseArgs),
    /// Write a course (Markdown) or a paper synthesis (LaTeX).
    Course(CourseArgs),
    /// Zoom into a passage with ThotCloud Research.
    Zoom(ZoomArgs),
    /// Find the videos closest to a video, a subset of its topics, or a paper.
    Discover(DiscoverArgs),
}

/// Flags shared by every subcommand: how to get the video and where artifacts live.
#[derive(Args, Clone)]
pub struct Common {
    /// YouTube URL or video id.
    pub url: String,
    /// Read the transcript from a file (.vtt/.srt/.json/.txt) instead of fetching.
    #[arg(long)]
    pub transcript: Option<PathBuf>,
    /// Artifact root; each video gets `<root>/<video_id>/`.
    #[arg(long, default_value = "output/video")]
    pub out: PathBuf,
    /// Re-analyse even if a cached analysis.json exists.
    #[arg(long)]
    pub refresh: bool,
    /// Do not call a language model: lexical labels only.
    #[arg(long)]
    pub no_llm: bool,
}

#[derive(Args)]
pub struct AnalyseArgs {
    #[command(flatten)]
    pub common: Common,
    /// Number of topics K. Default: chosen from the video's length.
    #[arg(long)]
    pub topics: Option<usize>,
    /// Analysis window, in seconds.
    #[arg(long, default_value_t = 45.0)]
    pub window: f32,
    /// Overlap between consecutive windows, 0..0.9.
    #[arg(long, default_value_t = 0.33)]
    pub overlap: f32,
    /// Print the full timeline rather than a summary.
    #[arg(long)]
    pub timeline: bool,
}

#[derive(Args)]
pub struct CourseArgs {
    #[command(flatten)]
    pub common: Common,
    /// Produce a LaTeX paper synthesis instead of a Markdown course.
    #[arg(long)]
    pub paper: bool,
    /// Audience level passed to the model.
    #[arg(long, default_value = "master")]
    pub level: String,
    /// Output language.
    #[arg(long, default_value = "fr")]
    pub lang: String,
    /// Include the raw transcript under each chapter.
    #[arg(long)]
    pub excerpts: bool,
    /// Do not query the thotbook-research MCP for priors.
    #[arg(long)]
    pub no_mcp: bool,
    /// Quoted passages per chapter.
    #[arg(long, default_value_t = 3)]
    pub evidence: usize,
    /// Also write the concept graph (graph.json + graph.mmd).
    #[arg(long)]
    pub graph: bool,
    /// Build the paper even when neither a model nor the corpus was
    /// reachable. The document will be lexical-only; you are asserting you
    /// know that.
    #[arg(long)]
    pub allow_degraded: bool,
}

#[derive(Args)]
pub struct ZoomArgs {
    #[command(flatten)]
    pub common: Common,
    /// Zoom on every segment dominated by this topic.
    #[arg(long, conflicts_with_all = ["segment", "start"])]
    pub topic: Option<usize>,
    /// Zoom on one segment.
    #[arg(long, conflicts_with_all = ["topic", "start"])]
    pub segment: Option<usize>,
    /// Zoom on a time range: start, in seconds.
    #[arg(long, requires = "end")]
    pub start: Option<f32>,
    /// End of the time range, in seconds.
    #[arg(long)]
    pub end: Option<f32>,
    /// Question to steer retrieval and the write-up.
    #[arg(long)]
    pub question: Option<String>,
    /// Ingested corpus directory (`thotbook ingest --output`).
    #[arg(long, default_value = "data/ingest")]
    pub corpus: PathBuf,
    /// ThotCloud Research endpoint. Defaults to $THOTBOOK_RESEARCH_URL.
    #[arg(long)]
    pub research_url: Option<String>,
    /// Corpus passages to retrieve.
    #[arg(long, default_value_t = 8)]
    pub top_k: usize,
}

#[derive(Args)]
pub struct DiscoverArgs {
    #[command(flatten)]
    pub common: Common,
    /// Restrict the query to these topic ids (comma separated).
    #[arg(long, value_delimiter = ',')]
    pub topics: Option<Vec<usize>>,
    /// Restrict the query to a time range: start, in seconds.
    #[arg(long, requires = "end")]
    pub start: Option<f32>,
    /// End of the time range, in seconds.
    #[arg(long)]
    pub end: Option<f32>,
    /// Match against this paper/course text instead of the video itself.
    /// Still uses the video's anchors, so the scores stay comparable.
    #[arg(long)]
    pub text: Option<PathBuf>,
    /// Candidate videos to score (repeatable). Without any, YouTube is searched.
    #[arg(long = "candidate")]
    pub candidates: Vec<String>,
    /// How many matches to report.
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
}

fn fetch_config(common: &Common) -> FetchConfig {
    FetchConfig {
        transcript_file: common.transcript.clone(),
        ..FetchConfig::new()
    }
}

fn analysis_path(common: &Common, video_id: &str) -> PathBuf {
    pipeline::artifact_dir(&common.out, video_id).join("analysis.json")
}

/// Load the cached analysis, or run one and cache it.
fn load_or_analyse(
    common: &Common,
    config: &AnalysisConfig,
) -> Result<VideoAnalysis, Box<dyn std::error::Error>> {
    let id = llm_video::fetch::video_id(&common.url)?;
    let path = analysis_path(common, &id);
    if !common.refresh && path.exists() {
        tracing::info!(path = %path.display(), "using the cached analysis (--refresh to redo)");
        return Ok(VideoAnalysis::load(&path)?);
    }
    let analysis = pipeline::analyse_url(&common.url, &fetch_config(common), config)?;
    analysis.save(&path)?;
    tracing::info!(path = %path.display(), "analysis cached");
    Ok(analysis)
}

pub fn run(action: VideoAction) -> Boxed {
    match action {
        VideoAction::Analyse(args) => analyse(args),
        VideoAction::Course(args) => course(args),
        VideoAction::Zoom(args) => zoom_cmd(args),
        VideoAction::Discover(args) => discover_cmd(args),
    }
}

fn analyse(args: AnalyseArgs) -> Boxed {
    let config = AnalysisConfig {
        topics: args.topics,
        window: WindowConfig {
            seconds: args.window,
            overlap: args.overlap,
            ..WindowConfig::default()
        },
        use_llm: !args.common.no_llm,
        ..AnalysisConfig::default()
    };
    let a = load_or_analyse(&args.common, &config)?;
    report(&a, args.timeline);
    println!(
        "\nArtifacts: {}",
        analysis_path(&args.common, &a.video_id).display()
    );
    println!(
        "Next: thotbook video course {} | thotbook video discover {}",
        a.video_id, a.video_id
    );
    Ok(())
}

fn report(a: &VideoAnalysis, timeline: bool) {
    println!(
        "=== {} ({}) ===",
        if a.title.is_empty() {
            &a.video_id
        } else {
            &a.title
        },
        a.url
    );
    println!(
        "durée {} · {} fenêtres · {} thèmes · {} segments · embeddings {}{}",
        hhmmss(a.duration),
        a.windows.len(),
        a.topics.len(),
        a.segments.len(),
        a.embedder,
        if a.llm_used {
            " · modèle utilisé"
        } else {
            " · sans modèle"
        }
    );
    println!("\nThèmes (part du temps de parole):");
    for t in &a.topics {
        println!(
            "  [{}] {:>5.1}%  {}  — {}",
            t.id,
            t.share * 100.0,
            t.label,
            t.keywords.join(", ")
        );
        if !t.summary.is_empty() {
            println!("        {}", truncate(&t.summary, 160));
        }
    }

    if !a.boundaries.is_empty() {
        println!("\nRuptures conceptuelles (Fisher–Rao):");
        for b in &a.boundaries {
            let w = &a.windows[b.index];
            println!(
                "  {:>8}  d_FR={:.3} rad  z={:.1}  JS={:.3}",
                hhmmss(w.start),
                b.fisher_rao,
                b.z_score,
                b.jensen_shannon
            );
        }
    }

    if !a.references.is_empty() {
        println!("\nRéférences citées ({}):", a.references.len());
        for r in a.references.iter().take(20) {
            println!(
                "  {:>8}  {}{}",
                if r.timecode.is_empty() {
                    "-"
                } else {
                    &r.timecode
                },
                r.raw,
                r.url
                    .as_deref()
                    .map(|u| format!("  {u}"))
                    .unwrap_or_default()
            );
        }
    }

    if timeline {
        println!("\nSegments:");
        for s in &a.segments {
            let label = a
                .topic(s.dominant_topic)
                .map(|t| t.label.as_str())
                .unwrap_or("?");
            println!(
                "  {:>8} → {:>8}  H={:.2}  {}  {}",
                hhmmss(s.start),
                hhmmss(s.end),
                s.entropy,
                label,
                s.url
            );
        }
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        return s.to_string();
    }
    let cut: String = s.chars().take(n).collect();
    format!("{cut}…")
}

fn course(args: CourseArgs) -> Boxed {
    let config = AnalysisConfig {
        use_llm: !args.common.no_llm,
        ..AnalysisConfig::default()
    };
    let a = load_or_analyse(&args.common, &config)?;

    let llm = if args.common.no_llm {
        LlmClient::disabled()
    } else {
        LlmClient::from_env()
    };
    let mcp = if args.no_mcp {
        McpClient::disabled()
    } else {
        McpClient::from_env()
    };

    let format = if args.paper {
        Format::Paper
    } else {
        Format::Course
    };
    let course_config = CourseConfig {
        format,
        level: args.level,
        language: if args.lang.is_empty() {
            a.language.clone()
        } else {
            args.lang
        },
        use_llm: !args.common.no_llm,
        use_mcp: !args.no_mcp,
        evidence_per_chapter: args.evidence,
        include_transcript: args.excerpts,
        ..CourseConfig::default()
    };

    let c = course::generate(&a, &llm, &mcp, &course_config);
    let r = &c.report;

    // A paper is a publishable artefact. Emitting one with neither a model nor
    // the corpus means publishing TF-IDF keyword lists under a title page, so
    // it takes an explicit assertion rather than a silent downgrade.
    if args.paper && r.is_degraded && !args.allow_degraded {
        return Err(format!(
            "refus de produire un article en mode dégradé : {} injoignable(s).\n\
             Démarrez un modèle (`make serve`) ou le MCP de recherche, ou relancez \
             avec --allow-degraded pour accepter un document lexical.",
            r.unavailable.join(", ")
        )
        .into());
    }

    let dir = pipeline::artifact_dir(&args.common.out, &a.video_id);
    let stem = if args.paper { "paper" } else { "course" };
    let path = c.write(&dir, stem)?;

    println!(
        "{}: {}",
        if args.paper { "Synthèse" } else { "Cours" },
        c.title
    );
    println!(
        "  {} chapitre(s) · {} équation(s) sourcée(s), {} absente(s) · {} appel(s) modèle, {} appel(s) MCP",
        r.chapters, r.equations_sourced, r.equations_missing, r.llm_calls, r.mcp_calls
    );
    if r.lexical_embedder {
        println!("  ⚠ embeddings lexicaux : la géométrie elle-même est approximative.");
    }
    if r.structure_needs_review {
        println!("  ⚠ les deux segmenteurs divergent : la structure mérite une relecture.");
    }
    if !r.unavailable.is_empty() {
        println!("  ⚠ sources injoignables : {}", r.unavailable.join(", "));
    }
    println!("  {}", path.display());

    if args.graph {
        let g = graph::build(&a, &graph::GraphConfig::default());
        let json = dir.join("graph.json");
        g.save_json(&json)?;
        let mmd = dir.join("graph.mmd");
        std::fs::write(&mmd, g.to_mermaid())?;
        println!(
            "  graphe de concepts : {} nœuds, {} arêtes → {}",
            g.nodes.len(),
            g.edges.len(),
            json.display()
        );
    }

    if args.paper {
        println!(
            "  Compiler: pdflatex -interaction=nonstopmode {}",
            path.display()
        );
    }
    Ok(())
}

fn zoom_cmd(args: ZoomArgs) -> Boxed {
    let a = load_or_analyse(
        &args.common,
        &AnalysisConfig {
            use_llm: !args.common.no_llm,
            ..AnalysisConfig::default()
        },
    )?;

    let target =
        match (args.topic, args.segment, args.start, args.end) {
            (Some(t), _, _, _) => Target::Topic(t),
            (_, Some(s), _, _) => Target::Segment(s),
            (_, _, Some(start), Some(end)) => Target::Span { start, end },
            _ => return Err(
                "choose what to zoom on: --topic <id>, --segment <id>, or --start <s> --end <s>"
                    .into(),
            ),
        };

    let (mut embedder, _) = embed::from_env_with_fallback();
    let llm = if args.common.no_llm {
        LlmClient::disabled()
    } else {
        LlmClient::from_env()
    };
    let config = ZoomConfig {
        target,
        question: args.question,
        top_k: args.top_k,
        corpus: args.corpus,
        research_url: args
            .research_url
            .or_else(|| std::env::var("THOTBOOK_RESEARCH_URL").ok()),
        use_llm: !args.common.no_llm,
        language: a.language.clone(),
    };
    let r = zoom::zoom(&a, embedder.as_mut(), &llm, &config)?;

    let dir = pipeline::artifact_dir(&args.common.out, &a.video_id).join("zoom");
    let stem = slug(&r.label);
    let path = r.write(&dir, &stem)?;

    println!(
        "Zoom — {} [{} → {}]",
        r.label,
        hhmmss(r.start),
        hhmmss(r.end)
    );
    println!("  {}", r.url);
    println!(
        "  écart à la ligne directrice: d_FR={:.3} rad · {} passage(s) du corpus",
        r.divergence_from_video,
        r.hits.len()
    );
    for h in r.hits.iter().take(5) {
        println!("    [{:.3}] {}", h.score, h.source);
    }
    println!("  {}", path.display());
    Ok(())
}

fn discover_cmd(args: DiscoverArgs) -> Boxed {
    let a = load_or_analyse(
        &args.common,
        &AnalysisConfig {
            use_llm: !args.common.no_llm,
            ..AnalysisConfig::default()
        },
    )?;
    let (mut embedder, _) = embed::from_env_with_fallback();

    let query = match (&args.text, &args.topics, args.start, args.end) {
        (Some(path), _, _, _) => Query::from_text_file(path, &a.anchors, embedder.as_mut())?,
        (_, Some(ids), _, _) => Query::from_topics(&a, ids)?,
        (_, _, Some(start), Some(end)) => Query::from_span(&a, start, end)?,
        _ => Query::from_video(&a),
    };

    println!("Cible: {}", query.label);
    println!(
        "  signature: [{}]",
        query
            .distribution
            .iter()
            .enumerate()
            .map(|(i, p)| format!("{i}:{:.2}", p))
            .collect::<Vec<_>>()
            .join(" ")
    );

    let config = DiscoverConfig {
        candidates: args.candidates.clone(),
        limit: args.limit,
        fetch: fetch_config(&args.common),
        ..DiscoverConfig::default()
    };
    if config.candidates.is_empty() && config.api_key.is_none() {
        tracing::info!(
            "no YOUTUBE_API_KEY: falling back to parsing the public results page, \
             which YouTube may refuse"
        );
    }

    let matches = discover::discover(&query, embedder.as_mut(), &config)?;
    println!("\n{} vidéo(s) proches:", matches.len());
    for (i, m) in matches.iter().enumerate() {
        println!(
            "{:>2}. {:>5.1}%  (forme {:.0}% × couverture {:.0}%)  d_FR={:.3}  {}  [{}]",
            i + 1,
            m.similarity * 100.0,
            m.shape * 100.0,
            m.relevance * 100.0,
            m.fisher_rao,
            if m.title.is_empty() {
                &m.video_id
            } else {
                &m.title
            },
            m.shared_topics
                .iter()
                .filter_map(|t| a.topic(*t).map(|t| t.label.clone()))
                .collect::<Vec<_>>()
                .join(" / ")
        );
        println!("     {}", m.url);
    }

    let dir = pipeline::artifact_dir(&args.common.out, &a.video_id);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("matches.json");
    std::fs::write(&path, serde_json::to_string_pretty(&matches)?)?;
    println!("\n{}", path.display());
    Ok(())
}

fn slug(s: &str) -> String {
    // Accented letters are kept (every filesystem this runs on is UTF-8, and
    // "géodésiques" reads better than "g-od-siques"), but lowercased properly
    // rather than with the ASCII-only fold, which would leave 'É' alone.
    let out: String = s
        .chars()
        .flat_map(|c| {
            if c.is_alphanumeric() {
                c.to_lowercase().collect::<Vec<char>>()
            } else {
                vec!['-']
            }
        })
        .collect();
    let out = out
        .split('-')
        .filter(|p| !p.is_empty())
        .take(6)
        .collect::<Vec<_>>()
        .join("-");
    if out.is_empty() {
        "zoom".into()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_is_filesystem_safe_and_short() {
        assert_eq!(
            slug("Métrique de Fisher–Rao & géodésiques"),
            "métrique-de-fisher-rao-géodésiques"
        );
        assert_eq!(
            slug("ÉNERGIE libre"),
            "énergie-libre",
            "unicode lowercasing"
        );
        assert_eq!(
            slug("un deux trois quatre cinq six sept huit"),
            "un-deux-trois-quatre-cinq-six",
            "capped at six parts"
        );
        assert_eq!(slug("!!!"), "zoom");
    }

    #[test]
    fn truncate_keeps_whole_characters() {
        assert_eq!(truncate("abc", 10), "abc");
        assert_eq!(truncate("éééé", 2), "éé…");
    }
}
