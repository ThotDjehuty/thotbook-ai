//! The analysis pipeline: URL in, a navigable semantic map of the video out.
//!
//! ```text
//! transcript → windows → embeddings → anchors (spherical k-means)
//!            → topic simplex (vMF posterior) → Fisher–Rao boundaries
//!            → segments → LLM labels → references
//! ```
//!
//! The geometry decides the structure; the model only names it. That split is
//! deliberate: the structure is reproducible, the prose is not.

use std::path::{Path, PathBuf};

use crate::embed::{self, Embedder};
use crate::error::{Result, VideoError};
use crate::fetch::{self, FetchConfig};
use crate::geodesic::{self, GeodesicConfig, GeodesicFit};
use crate::infogeom::{self, Anchors};
use crate::topics::{self, LlmClient, Reference, Segment, Topic};
use crate::transcript::{Transcript, Window, WindowConfig};

/// Knobs for one analysis run.
#[derive(Debug, Clone)]
pub struct AnalysisConfig {
    pub window: WindowConfig,
    /// Number of topic anchors `K`. `None` picks one from the video's length.
    pub topics: Option<usize>,
    /// Softmax temperature of the vMF posterior. Lower ⇒ harder assignments.
    pub temperature: f32,
    /// Cosine affinity a topic must beat to claim a window; below it the mass
    /// goes to the background coordinate. `None` calibrates it from the
    /// anchors (see [`Anchors::fit`]), which is almost always what you want.
    pub background: Option<f32>,
    /// Half-width, in windows, of the boundary detector.
    pub boundary_half_window: usize,
    /// How many standard deviations a cut must clear to be a boundary.
    pub boundary_z: f32,
    pub kmeans_iters: usize,
    pub seed: u64,
    pub use_llm: bool,
    /// Fit the physics-informed trajectory (see [`crate::geodesic`]). It costs
    /// a few hundred cheap iterations and gives the course its dwell points,
    /// so it is on by default.
    pub fit_trajectory: bool,
    pub geodesic: GeodesicConfig,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            topics: None,
            // 0.15 on cosine logits in [-1,1] gives posteriors that are
            // confident without collapsing to one-hot — one-hot would make
            // every Fisher–Rao distance either 0 or π and destroy the ranking.
            temperature: 0.15,
            background: None,
            boundary_half_window: 4,
            boundary_z: 1.2,
            kmeans_iters: 60,
            seed: 20_261_117,
            use_llm: true,
            fit_trajectory: true,
            geodesic: GeodesicConfig::default(),
        }
    }
}

/// Pick `K` from the amount of material: roughly one topic per four minutes,
/// clamped to a range where the simplex is neither trivial nor noise.
pub fn suggested_k(n_windows: usize, duration_s: f32) -> usize {
    let by_time = (duration_s / 240.0).round() as usize;
    let by_windows = n_windows / 6;
    by_time.max(by_windows).clamp(3, 12).min(n_windows.max(1))
}

/// Everything the rest of the system consumes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VideoAnalysis {
    pub video_id: String,
    pub title: String,
    pub channel: String,
    pub language: String,
    pub duration: f32,
    pub url: String,
    /// Shared coordinate system — required to compare this video with anything else.
    pub anchors: Anchors,
    pub windows: Vec<Window>,
    /// Topic distribution of each window.
    pub points: Vec<Vec<f32>>,
    /// Fisher–Rao arc length per second, window by window (raw, unsmoothed).
    pub semantic_speed: Vec<f32>,
    /// The physics-informed fit of the trajectory, when it was computed.
    /// Its dwell points are the passages a course should quote; its
    /// transitions cross-check `boundaries`.
    #[serde(default)]
    pub trajectory: Option<GeodesicFit>,
    /// Fraction of `boundaries` that the trajectory dynamics also calls a
    /// transition. Below ~0.5 the segmentation deserves a human glance.
    #[serde(default)]
    pub boundary_agreement: Option<f32>,
    pub boundaries: Vec<infogeom::Boundary>,
    pub segments: Vec<Segment>,
    pub topics: Vec<Topic>,
    pub references: Vec<Reference>,
    /// Share of the video that resembles none of its own topics — the
    /// background coordinate of the signature. A high value means the anchors
    /// do not explain the material and `K` should go up.
    pub background_share: f32,
    /// Barycentre of the whole video on the topic simplex: its "semantic
    /// signature", and the only thing [`crate::discover`] needs to compare it
    /// with another video or a paper.
    pub signature: Vec<f32>,
    /// Which embedder produced this (`http` or `hash`) — the hashed one is
    /// lexical, not semantic, and the UI must be able to say so.
    pub embedder: String,
    pub llm_used: bool,
    /// The chapters published with the video — an editorial segmentation to
    /// hold the Fisher–Rao one against.
    #[serde(default)]
    pub chapters: Vec<crate::transcript::Chapter>,
    /// Proper nouns the captions misheard and that were set right from the
    /// video's own metadata before anything else ran.
    #[serde(default)]
    pub name_repairs: Vec<crate::names::NameRepair>,
}

impl VideoAnalysis {
    pub fn segment_at(&self, seconds: f32) -> Option<&Segment> {
        self.segments
            .iter()
            .find(|s| seconds >= s.start && seconds < s.end)
            .or_else(|| self.segments.last())
    }

    pub fn topic(&self, id: usize) -> Option<&Topic> {
        self.topics.iter().find(|t| t.id == id)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| VideoError::Io {
                path: dir.to_path_buf(),
                source: e,
            })?;
        }
        let body = serde_json::to_string_pretty(self)?;
        std::fs::write(path, body).map_err(|e| VideoError::Io {
            path: path.to_path_buf(),
            source: e,
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| VideoError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        Ok(serde_json::from_str(&raw)?)
    }
}

/// Fetch and analyse in one call.
pub fn analyse_url(
    url_or_id: &str,
    fetch_config: &FetchConfig,
    config: &AnalysisConfig,
) -> Result<VideoAnalysis> {
    let mut transcript = fetch::fetch(url_or_id, fetch_config)?;
    let repairs = crate::names::repair(&mut transcript);
    let (mut embedder, name) = embed::from_env_with_fallback();
    let llm = if config.use_llm {
        LlmClient::from_env()
    } else {
        LlmClient::disabled()
    };
    let mut analysis = analyse(&transcript, embedder.as_mut(), name, &llm, config)?;
    analysis.name_repairs = repairs;
    Ok(analysis)
}

/// Analyse an already-fetched transcript.
pub fn analyse(
    transcript: &Transcript,
    embedder: &mut dyn Embedder,
    embedder_name: &str,
    llm: &LlmClient,
    config: &AnalysisConfig,
) -> Result<VideoAnalysis> {
    let windows = transcript.windows(&config.window)?;
    tracing::info!(
        video = %transcript.video_id,
        windows = windows.len(),
        duration = transcript.duration(),
        "analysing"
    );

    let texts: Vec<String> = windows.iter().map(|w| w.text.clone()).collect();
    let embeddings = embedder.embed_all(&texts)?;
    if embeddings.is_empty() {
        return Err(VideoError::Degenerate("no embeddings produced".into()));
    }

    let k = config
        .topics
        .unwrap_or_else(|| suggested_k(windows.len(), transcript.duration()))
        .clamp(1, windows.len());

    let centroids = infogeom::spherical_kmeans(&embeddings, k, config.kmeans_iters, config.seed);
    // Calibrated from the anchors themselves unless the caller pinned a value.
    let anchors = match config.background {
        Some(b) => Anchors {
            centroids,
            temperature: config.temperature,
            background: b,
        },
        None => Anchors::fit(centroids, config.temperature),
    };
    let points = anchors.project_all(&embeddings);

    let times: Vec<f32> = windows.iter().map(|w| w.midpoint()).collect();
    let semantic_speed = infogeom::semantic_speed(&points, &times);
    let boundaries =
        infogeom::detect_boundaries(&points, config.boundary_half_window, config.boundary_z);

    // Fit the curve the windows trace on the manifold. Done after the
    // boundaries, not before: smoothing first would blur the very cuts the
    // detector is looking for, and the two are more useful as independent
    // measurements that can be compared.
    let trajectory = config
        .fit_trajectory
        .then(|| geodesic::fit(&points, &times, &config.geodesic));
    let boundary_agreement = trajectory
        .as_ref()
        .map(|t| t.agreement_with(&boundaries, config.boundary_half_window));
    if let Some(a) = boundary_agreement {
        tracing::info!(agreement = a, "trajectory vs Fisher–Rao boundary agreement");
    }
    let segments = topics::segments_from_boundaries(
        &windows,
        &points,
        &boundaries,
        &transcript.video_id,
        anchors.k(),
    );
    let shares = topics::topic_shares(&segments, anchors.dim());

    // Text belonging to each anchor, for labelling: a window contributes to the
    // anchor it is most probable under.
    // Argmax over the real topics only: a window sitting mostly on the
    // background still has a closest anchor, and its words belong there.
    let k_real = anchors.k();
    let mut cluster_texts = vec![String::new(); k_real];
    for (w, p) in windows.iter().zip(points.iter()) {
        let top = p[..k_real]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        cluster_texts[top].push_str(&w.text);
        cluster_texts[top].push(' ');
    }

    let mut topic_list = topics::label_topics(
        llm,
        &cluster_texts,
        &shares,
        &segments,
        &transcript.language,
    );
    // A video with a single segment would send every topic to its start: the
    // window that leans most on a topic is the sharper entry point.
    for t in topic_list.iter_mut() {
        let best = windows
            .iter()
            .zip(points.iter())
            .filter(|(_, p)| t.id < p.len())
            .max_by(|a, b| a.1[t.id].total_cmp(&b.1[t.id]));
        if let Some((w, _)) = best {
            t.best_entry = Some(fetch::watch_url(&transcript.video_id, Some(w.start)));
        }
    }

    let mut references = topics::extract_references(&transcript.cues);
    references.extend(topics::enrich_references(
        llm,
        &transcript.text(),
        &references,
    ));

    let signature = infogeom::frechet_mean(
        &segments
            .iter()
            .map(|s| s.distribution.clone())
            .collect::<Vec<_>>(),
        Some(&segments.iter().map(|s| s.end - s.start).collect::<Vec<_>>()),
    );

    Ok(VideoAnalysis {
        video_id: transcript.video_id.clone(),
        title: transcript.title.clone(),
        channel: transcript.channel.clone(),
        language: transcript.language.clone(),
        duration: transcript.duration(),
        url: fetch::watch_url(&transcript.video_id, None),
        anchors,
        windows,
        points,
        semantic_speed,
        trajectory,
        boundary_agreement,
        boundaries,
        segments,
        topics: topic_list,
        references,
        background_share: *signature.last().unwrap_or(&0.0),
        signature,
        embedder: embedder_name.to_string(),
        llm_used: llm.enabled,
        chapters: transcript.chapters.clone(),
        name_repairs: Vec::new(),
    })
}

/// Default on-disk home for an analysis.
pub fn artifact_dir(root: &Path, video_id: &str) -> PathBuf {
    root.join(video_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::transcript::Cue;

    /// A synthetic lecture: three clearly different subjects, 60 s each.
    fn planted_transcript() -> Transcript {
        let blocks = [
            "la métrique de Fisher définit une géométrie riemannienne sur la variété \
             statistique et la distance de Rao en est la géodésique",
            "le carnet d'ordres agrège la liquidité le spread bid ask mesure le coût \
             d'exécution et la profondeur limite l'impact de marché",
            "la cuisson du pain demande une fermentation lente le levain acidifie la \
             pâte et la croûte caramélise au four",
        ];
        let mut cues = Vec::new();
        let mut t = 0.0f32;
        for block in blocks {
            for _ in 0..20 {
                cues.push(Cue {
                    start: t,
                    duration: 3.0,
                    text: block.to_string(),
                });
                t += 3.0;
            }
        }
        Transcript {
            video_id: "planted".into(),
            title: "Trois sujets".into(),
            language: "fr".into(),
            cues,
            ..Default::default()
        }
    }

    fn run(t: &Transcript, k: usize) -> VideoAnalysis {
        let mut e = HashEmbedder::new(512);
        analyse(
            t,
            &mut e,
            "hash",
            &LlmClient::disabled(),
            &AnalysisConfig {
                topics: Some(k),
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
    fn three_planted_subjects_give_three_separated_topics() {
        let a = run(&planted_transcript(), 3);
        assert_eq!(a.topics.len(), 3);
        // Each topic should hold a real share: nothing collapsed.
        for t in &a.topics {
            assert!(t.share > 0.1, "topic {} starved: {:?}", t.id, t.share);
        }
        // The first and last window must be far apart on the manifold.
        let d = infogeom::fisher_rao(a.points.first().unwrap(), a.points.last().unwrap());
        assert!(d > 1.5, "unrelated subjects only {d} apart");
    }

    #[test]
    fn boundaries_fall_near_the_planted_cuts() {
        let a = run(&planted_transcript(), 3);
        assert!(!a.boundaries.is_empty(), "no boundary in a 3-subject video");
        // Cuts are at 60 s and 120 s.
        for b in &a.boundaries {
            let t = a.windows[b.index].start;
            let near = (t - 60.0).abs() < 31.0 || (t - 120.0).abs() < 31.0;
            assert!(near, "boundary at {t}s is not near a planted cut");
        }
    }

    #[test]
    fn segments_tile_the_timeline_without_gaps() {
        let a = run(&planted_transcript(), 3);
        for pair in a.segments.windows(2) {
            assert!(
                pair[1].start >= pair[0].start,
                "segments out of order: {:?}",
                a.segments.iter().map(|s| s.start).collect::<Vec<_>>()
            );
        }
        assert_eq!(a.segments.first().unwrap().start, a.windows[0].start);
        assert!(a.segments.last().unwrap().end >= a.duration - 31.0);
    }

    #[test]
    fn signature_is_a_probability_distribution() {
        let a = run(&planted_transcript(), 3);
        assert_eq!(a.signature.len(), 4, "3 topics + the background coordinate");
        let sum: f32 = a.signature.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "signature sums to {sum}");
        assert!(a.signature.iter().all(|x| *x >= 0.0));
        assert_eq!(a.background_share, *a.signature.last().unwrap());
    }

    #[test]
    fn analysis_is_reproducible_for_a_fixed_seed() {
        let t = planted_transcript();
        let a = run(&t, 3);
        let b = run(&t, 3);
        assert_eq!(a.signature, b.signature);
        assert_eq!(
            a.boundaries.iter().map(|x| x.index).collect::<Vec<_>>(),
            b.boundaries.iter().map(|x| x.index).collect::<Vec<_>>()
        );
    }

    #[test]
    fn analysis_round_trips_through_json() {
        let a = run(&planted_transcript(), 3);
        let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
        let path = dir.join("analysis.json");
        a.save(&path).unwrap();
        let b = VideoAnalysis::load(&path).unwrap();
        assert_eq!(a.signature, b.signature);
        assert_eq!(a.segments.len(), b.segments.len());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn without_a_model_the_analysis_says_so() {
        let a = run(&planted_transcript(), 3);
        assert_eq!(a.embedder, "hash");
        assert!(!a.llm_used, "llm must be reported as unused");
        // Labels still exist, built from distinctive terms.
        assert!(a.topics.iter().all(|t| !t.label.is_empty()));
    }

    #[test]
    fn suggested_k_stays_in_range() {
        assert_eq!(suggested_k(4, 60.0), 3, "short video floors at 3");
        assert!(suggested_k(200, 7200.0) <= 12, "long video caps at 12");
        assert_eq!(suggested_k(2, 3600.0), 2, "K can never exceed the windows");
    }

    #[test]
    fn empty_transcript_is_rejected() {
        let t = Transcript::default();
        let mut e = HashEmbedder::default();
        let r = analyse(
            &t,
            &mut e,
            "hash",
            &LlmClient::disabled(),
            &AnalysisConfig::default(),
        );
        assert!(r.is_err());
    }
}
