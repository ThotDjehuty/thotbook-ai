//! Pictures for the course — and an honest caption under each one.
//!
//! A synthesised course about a lecture is much easier to read with the slide
//! the lecturer was showing. Getting that slide is the part nobody can promise:
//! it needs `yt-dlp` to resolve a media URL and `ffmpeg` to decode one frame,
//! neither of which is installed everywhere, and both of which can fail on a
//! given video for reasons that have nothing to do with us (geo-block, DRM, a
//! live stream, an expired URL).
//!
//! So this module is a **degradation ladder**, in the same spirit as the rest of
//! the crate — and, crucially, the caption says which rung produced the image:
//!
//! | Rung | Needs | Caption says |
//! | --- | --- | --- |
//! | **a. real keyframe** | `yt-dlp` + `ffmpeg` on `PATH` | `image extraite à 12:03` |
//! | **b. YouTube preview** | nothing (a URL) | `image de prévisualisation YouTube (~1/2 de la vidéo)` |
//! | **c. nothing** | — | no figure at all |
//!
//! # Why the caption matters more than the image
//!
//! Rung (b) is the tempting one: `https://img.youtube.com/vi/<id>/2.jpg` always
//! exists, costs nothing and looks like a frame from the video. It is **not** a
//! frame from the moment we asked for. YouTube generates `1.jpg`, `2.jpg` and
//! `3.jpg` at fixed fractions of the runtime — roughly a quarter, a half and
//! three quarters — and `0.jpg`/`hqdefault.jpg` are the *cover* image, a frame
//! the uploader or YouTube chose for the thumbnail.
//!
//! Captioning one of those "image extraite à 12:03" would be a fabrication: a
//! reader checking the video at 12:03 would find something else, and would be
//! right to stop trusting every other number in the course. So rung (b) states
//! the fraction it actually is, and names the timecode only as the moment it is
//! *standing in for*.
//!
//! # Caching
//!
//! Rung (a) is slow (a network fetch plus a decode per frame) and perfectly
//! deterministic given `(video_id, timestamp)`, so extracted frames are cached
//! under [`FrameConfig::cache_dir`] at `<dir>/<video_id>/<ms>.jpg`. A rebuild of
//! the course reuses them and is instant. Millisecond granularity in the key
//! because segment boundaries are floats: rounding to the second would collide
//! two frames a reader asked for separately.
//!
//! Resolved media URLs are *not* cached: they are signed and expire within
//! hours, and a stale one produces a confusing `ffmpeg` failure instead of a
//! clean re-resolution.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::topics::Segment;
use crate::transcript::hhmmss;

/// One picture in the course.
///
/// `path_or_url` is a local path when the frame was extracted (rung a) and an
/// `https://` URL when it is a YouTube preview (rung b) — a Markdown or LaTeX
/// writer can embed either without caring which.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Figure {
    pub path_or_url: String,
    pub caption: String,
    /// The moment in the video, in seconds, that this figure stands for.
    pub at: f32,
}

/// How hard to try for a picture.
#[derive(Debug, Clone)]
pub struct FrameConfig {
    /// Master switch. `false` ⇒ [`figures_for_segment`] returns nothing, which
    /// is a supported outcome: the course must read without figures.
    pub enabled: bool,
    /// Rung (a): allow shelling out to `yt-dlp` and `ffmpeg`.
    pub allow_ffmpeg: bool,
    /// Rung (b): allow YouTube preview URLs.
    pub allow_thumbnails: bool,
    /// Where extracted frames live.
    pub cache_dir: PathBuf,
    /// Figures per segment. 2 by default: one picture anchors a chapter, three
    /// of the same slide pad it.
    pub max_figures: usize,
    /// Moments of highest attention, in seconds, from the whole video. Those
    /// falling inside the segment are preferred over the geometric thirds —
    /// a frame from where the speaker dwells is far more likely to show the
    /// slide the passage is about. Empty is the normal case.
    pub attention: Vec<f32>,
    /// Total runtime, in seconds. Rung (b) needs it to map a timestamp to a
    /// numbered preview; `0.0` means unknown, and rung (b) then falls back to
    /// the cover image and says so.
    pub duration: f32,
    /// Spend an HTTP request checking that `maxresdefault.jpg` exists before
    /// using it. Off by default: `hqdefault.jpg` exists for every video,
    /// `maxresdefault.jpg` only for those uploaded in HD, and an unverified
    /// 404 in a course is worse than a smaller picture.
    pub verify_urls: bool,
    /// Seconds to wait for `yt-dlp` / `ffmpeg` before giving up on rung (a).
    pub timeout_s: u64,
}

impl Default for FrameConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            allow_ffmpeg: true,
            allow_thumbnails: true,
            cache_dir: std::env::temp_dir().join("llm-video-frames"),
            max_figures: 2,
            attention: Vec::new(),
            duration: 0.0,
            verify_urls: false,
            timeout_s: 60,
        }
    }
}

impl FrameConfig {
    /// Rung (b) and (c) only — no subprocesses. What CI and a locked-down
    /// container should use.
    pub fn urls_only() -> Self {
        Self {
            allow_ffmpeg: false,
            ..Self::default()
        }
    }

    /// Rung (c) only: the course is written without figures.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }
}

// --------------------------------------------------------------------------- //
// The ladder
// --------------------------------------------------------------------------- //

/// Figures illustrating one segment, best rung first.
///
/// Never fails: every rung that cannot deliver is logged at `info` and the next
/// one is tried. The last rung is an empty `Vec`.
pub fn figures_for_segment(video_id: &str, segment: &Segment, config: &FrameConfig) -> Vec<Figure> {
    if !config.enabled || config.max_figures == 0 {
        return Vec::new();
    }
    let stamps = sample_timestamps(segment, config);
    if stamps.is_empty() {
        return Vec::new();
    }

    // -- rung (a): a real frame ---------------------------------------------
    if config.allow_ffmpeg {
        match extract_frames(video_id, &stamps, config) {
            Ok(figs) if !figs.is_empty() => return figs,
            Ok(_) => tracing::info!(
                video = %video_id,
                segment = segment.id,
                "ffmpeg produced no frame, falling back to preview images"
            ),
            Err(e) => tracing::info!(
                video = %video_id,
                segment = segment.id,
                error = %e,
                "keyframe extraction unavailable, falling back to preview images"
            ),
        }
    }

    // -- rung (b): YouTube's own preview images ------------------------------
    if config.allow_thumbnails {
        return preview_figures(video_id, &stamps, config);
    }

    // -- rung (c): no picture ------------------------------------------------
    tracing::info!(video = %video_id, segment = segment.id, "no figure for this segment");
    Vec::new()
}

/// Which moments of the segment to illustrate.
///
/// Attention peaks inside the segment win when the caller supplied any:
/// the speaker lingering is the best available proxy for "there is something on
/// screen worth seeing". Otherwise the geometric thirds — start, +1/3, +2/3 —
/// which at least spread the samples over the passage. The segment's very end is
/// deliberately never sampled: it is the transition, and a frame there shows the
/// *next* subject.
pub fn sample_timestamps(segment: &Segment, config: &FrameConfig) -> Vec<f32> {
    let span = (segment.end - segment.start).max(0.0);
    let n = config.max_figures;
    if n == 0 {
        return Vec::new();
    }

    let mut peaks: Vec<f32> = config
        .attention
        .iter()
        .copied()
        .filter(|t| *t >= segment.start && *t < segment.end)
        .collect();
    if !peaks.is_empty() {
        // Caller order is a ranking (strongest first); keep it, then sort the
        // chosen few back into timeline order so the figures read top to bottom.
        peaks.truncate(n);
        peaks.sort_by(f32::total_cmp);
        return peaks;
    }

    let fractions = [0.0f32, 1.0 / 3.0, 2.0 / 3.0];
    let mut out: Vec<f32> = fractions
        .iter()
        .take(n.min(fractions.len()))
        .map(|f| segment.start + span * f)
        .collect();
    // More figures requested than the three canonical points: spread evenly.
    if n > fractions.len() && span > 0.0 {
        out = (0..n)
            .map(|i| segment.start + span * (i as f32 / n as f32))
            .collect();
    }
    out.dedup_by(|a, b| (*a - *b).abs() < 0.5);
    out
}

// --------------------------------------------------------------------------- //
// Rung (a): yt-dlp + ffmpeg
// --------------------------------------------------------------------------- //

/// Error from the subprocess rung. Local on purpose: a missing `ffmpeg` is not
/// a [`crate::VideoError`] the caller should have to handle, it is a normal
/// branch of the ladder.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("{0} is not on PATH")]
    MissingTool(&'static str),
    #[error("yt-dlp could not resolve a media URL for {video_id}: {reason}")]
    NoMediaUrl { video_id: String, reason: String },
    #[error("ffmpeg failed at {at}s: {reason}")]
    Ffmpeg { at: f32, reason: String },
    #[error("cache directory {path}: {source}")]
    Cache {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// `<cache_dir>/<video_id>/<milliseconds>.jpg`.
///
/// The video id is a directory rather than a filename prefix so a cache can be
/// pruned one video at a time, and the id is sanitised even though YouTube ids
/// are already `[A-Za-z0-9_-]{11}` — this function is also reachable with a
/// local file's stem as the "video id".
pub fn cache_path(cache_dir: &Path, video_id: &str, at: f32) -> PathBuf {
    let safe: String = video_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let ms = (at.max(0.0) * 1000.0).round() as i64;
    cache_dir.join(safe).join(format!("{ms}.jpg"))
}

/// Is this binary callable?
fn which(bin: &str) -> bool {
    Command::new("sh")
        .arg("-c")
        .arg(format!("command -v {bin}"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Extract one JPEG per timestamp, reusing anything already cached.
///
/// Not exercised by the test suite: `ffmpeg` is not installed on the machine
/// this was written on, so the only honest claim is that it is reviewed, not
/// that it is verified. Everything around it — the ladder, the cache key, the
/// captions — is tested, and a failure here is a logged fallback, never a panic.
fn extract_frames(
    video_id: &str,
    stamps: &[f32],
    config: &FrameConfig,
) -> std::result::Result<Vec<Figure>, FrameError> {
    // Anything already on disk needs neither tool, so check the cache before
    // deciding we cannot do this at all.
    let mut figures = Vec::new();
    let mut missing: Vec<f32> = Vec::new();
    for at in stamps {
        let path = cache_path(&config.cache_dir, video_id, *at);
        if path.is_file() {
            figures.push(extracted_figure(&path, *at));
        } else {
            missing.push(*at);
        }
    }
    if missing.is_empty() {
        return Ok(figures);
    }

    if !which("yt-dlp") {
        return Err(FrameError::MissingTool("yt-dlp"));
    }
    if !which("ffmpeg") {
        return Err(FrameError::MissingTool("ffmpeg"));
    }

    let media_url = resolve_media_url(video_id, config)?;

    for at in missing {
        let path = cache_path(&config.cache_dir, video_id, at);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| FrameError::Cache {
                path: dir.to_path_buf(),
                source: e,
            })?;
        }
        // `-ss` BEFORE `-i` is input seeking: ffmpeg jumps to the nearest
        // preceding keyframe instead of decoding from zero, which turns a
        // minutes-long decode into a sub-second one. The cost is that the frame
        // can land up to a keyframe interval (a few seconds) early — acceptable
        // for a slide, and the reason the caption rounds to the second rather
        // than claiming the frame.
        //
        // `-nostdin` so a batch run cannot have ffmpeg swallow the terminal,
        // `-frames:v 1` for exactly one picture, `-q:v 2` for near-lossless JPEG.
        let out = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                &format!("{at:.3}"),
                "-i",
                &media_url,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-y",
                &path.to_string_lossy(),
            ])
            .output()
            .map_err(|e| FrameError::Ffmpeg {
                at,
                reason: e.to_string(),
            })?;

        if !out.status.success() || !path.is_file() {
            let reason = String::from_utf8_lossy(&out.stderr)
                .lines()
                .last()
                .unwrap_or("no output written")
                .to_string();
            // One bad timestamp (past the end of the stream, say) must not sink
            // the others: drop the half-written file and carry on.
            std::fs::remove_file(&path).ok();
            tracing::info!(video = %video_id, at, reason = %reason, "ffmpeg skipped a frame");
            continue;
        }
        figures.push(extracted_figure(&path, at));
    }

    figures.sort_by(|a, b| a.at.total_cmp(&b.at));
    Ok(figures)
}

/// `yt-dlp --get-url` for a progressive, modest-resolution stream.
///
/// 720p-capped and `[vcodec!=none]` because we want *a* decodable video track,
/// not the best one: a 4K VP9 stream costs seconds of decode per frame and
/// shows the same slide. `--no-warnings --quiet` keeps stdout to the URL alone.
fn resolve_media_url(
    video_id: &str,
    config: &FrameConfig,
) -> std::result::Result<String, FrameError> {
    let out = Command::new("yt-dlp")
        .args([
            "--quiet",
            "--no-warnings",
            "--no-playlist",
            "--socket-timeout",
            &config.timeout_s.to_string(),
            "-f",
            "best[height<=720][vcodec!=none]/bestvideo[height<=720]/best",
            "--get-url",
            &crate::fetch::watch_url(video_id, None),
        ])
        .output()
        .map_err(|e| FrameError::NoMediaUrl {
            video_id: video_id.to_string(),
            reason: e.to_string(),
        })?;

    if !out.status.success() {
        return Err(FrameError::NoMediaUrl {
            video_id: video_id.to_string(),
            reason: String::from_utf8_lossy(&out.stderr)
                .lines()
                .last()
                .unwrap_or("yt-dlp failed")
                .to_string(),
        });
    }
    // A format selector can resolve to several URLs (separate video and audio
    // tracks); the first is the video one, which is all ffmpeg needs here.
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("http"))
        .map(str::to_string)
        .ok_or_else(|| FrameError::NoMediaUrl {
            video_id: video_id.to_string(),
            reason: "yt-dlp printed no URL".into(),
        })
}

fn extracted_figure(path: &Path, at: f32) -> Figure {
    Figure {
        path_or_url: path.to_string_lossy().to_string(),
        caption: format!("image extraite à {}", hhmmss(at)),
        at,
    }
}

// --------------------------------------------------------------------------- //
// Rung (b): YouTube preview images
// --------------------------------------------------------------------------- //

/// `https://img.youtube.com/vi/<id>/<name>.jpg`.
///
/// `name` is `maxresdefault`, `hqdefault`, `mqdefault`, `sddefault`, or one of
/// `0`/`1`/`2`/`3`. Only `hqdefault`, `mqdefault` and the numbered ones exist
/// for every video.
pub fn thumbnail_url(video_id: &str, name: &str) -> String {
    format!("https://img.youtube.com/vi/{video_id}/{name}.jpg")
}

/// The numbered preview at a fixed fraction of the runtime: `1` ≈ 1/4,
/// `2` ≈ 1/2, `3` ≈ 3/4. (`0.jpg` is the cover image, not a fraction, which is
/// why [`storyboard_index`] never returns it.)
pub fn storyboard_url(video_id: &str, index: usize) -> String {
    thumbnail_url(video_id, &index.to_string())
}

/// The three fractions YouTube's numbered previews actually sit at.
pub const STORYBOARD_FRACTIONS: [f32; 3] = [0.25, 0.5, 0.75];

/// Which numbered preview is closest to `at`, as `1`, `2` or `3`.
///
/// Returns `None` when the runtime is unknown or non-positive: without it there
/// is no fraction to compare against, and guessing would be exactly the
/// dishonesty this module exists to avoid.
pub fn storyboard_index(at: f32, duration: f32) -> Option<usize> {
    // `duration.is_nan()` spelled out rather than `!(duration > 0.0)`: the
    // negated comparison hides that NaN must also be rejected here.
    if duration.is_nan() || duration <= 0.0 || !at.is_finite() {
        return None;
    }
    let f = (at / duration).clamp(0.0, 1.0);
    let (best, _) = STORYBOARD_FRACTIONS
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - f).abs().total_cmp(&(b.1 - f).abs()))?;
    Some(best + 1)
}

/// Human name of a fraction, for the caption.
fn fraction_label(index: usize) -> &'static str {
    match index {
        1 => "1/4",
        2 => "1/2",
        _ => "3/4",
    }
}

/// Rung (b): one preview image per distinct numbered slot the segment touches.
///
/// Distinct slots, not distinct timestamps: three timestamps inside the same
/// quarter of the video all map to `2.jpg`, and emitting the same picture three
/// times under three different captions would be absurd and misleading.
fn preview_figures(video_id: &str, stamps: &[f32], config: &FrameConfig) -> Vec<Figure> {
    let mut out: Vec<Figure> = Vec::new();
    let mut used: Vec<usize> = Vec::new();

    for at in stamps {
        match storyboard_index(*at, config.duration) {
            Some(idx) => {
                if used.contains(&idx) {
                    continue;
                }
                used.push(idx);
                out.push(Figure {
                    path_or_url: storyboard_url(video_id, idx),
                    // States what the image is (a preview at a fixed fraction)
                    // and what it stands in for (the timecode) — in that order,
                    // so a skimming reader cannot mistake it for a real frame.
                    caption: format!(
                        "image de prévisualisation YouTube (~{} de la vidéo), \
                         à défaut d'une image du passage à {}",
                        fraction_label(idx),
                        hhmmss(*at)
                    ),
                    at: *at,
                });
            }
            None => {
                // Runtime unknown: the cover image is the only honest option,
                // and only once per segment.
                if !out.is_empty() {
                    continue;
                }
                out.push(Figure {
                    path_or_url: cover_url(video_id, config),
                    caption: format!(
                        "miniature de couverture de la vidéo — ce n'est pas une image du \
                         passage à {} (durée de la vidéo inconnue)",
                        hhmmss(*at)
                    ),
                    at: *at,
                });
            }
        }
        if out.len() >= config.max_figures {
            break;
        }
    }
    out
}

/// The cover image. `hqdefault` unless we are allowed to spend a request
/// confirming that the HD variant exists.
fn cover_url(video_id: &str, config: &FrameConfig) -> String {
    if config.verify_urls {
        let max = thumbnail_url(video_id, "maxresdefault");
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(3))
            .timeout(std::time::Duration::from_secs(6))
            .build();
        // YouTube answers a placeholder 120×90 image with 404 for a missing
        // maxres, so the status is a reliable test.
        match agent.head(&max).call() {
            Ok(r) if r.status() == 200 => return max,
            Ok(r) => tracing::info!(video = %video_id, status = r.status(), "no maxres thumbnail"),
            Err(e) => tracing::info!(video = %video_id, error = %e, "maxres check failed"),
        }
    }
    thumbnail_url(video_id, "hqdefault")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(id: usize, start: f32, end: f32) -> Segment {
        Segment {
            id,
            start,
            end,
            windows: vec![],
            distribution: vec![1.0, 0.0],
            dominant_topic: 0,
            entropy: 0.0,
            url: crate::fetch::watch_url("vid", Some(start)),
            timecode: hhmmss(start),
        }
    }

    #[test]
    fn preview_urls_are_built_the_way_youtube_serves_them() {
        assert_eq!(
            thumbnail_url("lba87kInOJA", "hqdefault"),
            "https://img.youtube.com/vi/lba87kInOJA/hqdefault.jpg"
        );
        assert_eq!(
            thumbnail_url("lba87kInOJA", "maxresdefault"),
            "https://img.youtube.com/vi/lba87kInOJA/maxresdefault.jpg"
        );
        for i in 0..=3 {
            assert_eq!(
                storyboard_url("lba87kInOJA", i),
                format!("https://img.youtube.com/vi/lba87kInOJA/{i}.jpg")
            );
        }
    }

    #[test]
    fn the_fraction_to_index_mapping_is_the_documented_one() {
        let d = 1200.0; // 20 minutes
        assert_eq!(storyboard_index(0.0, d), Some(1), "the start rounds to 1/4");
        assert_eq!(storyboard_index(300.0, d), Some(1), "1/4 exactly");
        assert_eq!(storyboard_index(600.0, d), Some(2), "1/2 exactly");
        assert_eq!(storyboard_index(900.0, d), Some(3), "3/4 exactly");
        assert_eq!(
            storyboard_index(1200.0, d),
            Some(3),
            "the end rounds to 3/4"
        );
        // The nearest fraction, not the containing one: the tipping point
        // between 1/4 and 1/2 is 3/8 of the runtime, i.e. 450 s here.
        assert_eq!(storyboard_index(440.0, d), Some(1), "0.367 is nearer 1/4");
        assert_eq!(storyboard_index(460.0, d), Some(2), "0.383 is nearer 1/2");
        // No runtime, no fraction — and no guess.
        assert_eq!(storyboard_index(100.0, 0.0), None);
        assert_eq!(storyboard_index(100.0, -5.0), None);
    }

    #[test]
    fn preview_captions_never_claim_to_be_a_frame() {
        let config = FrameConfig {
            allow_ffmpeg: false,
            duration: 1200.0,
            ..FrameConfig::default()
        };
        let figs = figures_for_segment("vid", &segment(0, 600.0, 700.0), &config);
        assert!(!figs.is_empty());
        for f in &figs {
            assert!(
                f.caption.contains("prévisualisation") || f.caption.contains("miniature"),
                "caption hides its provenance: {}",
                f.caption
            );
            assert!(
                !f.caption.contains("extraite"),
                "a preview image claimed to be an extracted frame: {}",
                f.caption
            );
            assert!(
                f.caption.contains('/'),
                "the fraction must be stated: {}",
                f.caption
            );
            assert!(f.path_or_url.starts_with("https://img.youtube.com/vi/vid/"));
        }
        // 600–700 s of a 1200 s video is the middle: 2.jpg.
        assert!(figs[0].path_or_url.ends_with("/2.jpg"), "{:?}", figs[0]);
        assert!(figs[0].caption.contains("~1/2"), "{}", figs[0].caption);
        assert!(figs[0].caption.contains("10:00"), "{}", figs[0].caption);
    }

    #[test]
    fn an_unknown_runtime_degrades_to_the_cover_image_and_admits_it() {
        let config = FrameConfig {
            allow_ffmpeg: false,
            duration: 0.0,
            ..FrameConfig::default()
        };
        let figs = figures_for_segment("vid", &segment(2, 300.0, 400.0), &config);
        assert_eq!(figs.len(), 1, "one cover image, not one per timestamp");
        assert!(figs[0].path_or_url.ends_with("/hqdefault.jpg"), "{figs:?}");
        assert!(figs[0].caption.contains("couverture"), "{figs:?}");
        assert!(
            figs[0].caption.contains("pas une image du passage"),
            "{figs:?}"
        );
    }

    #[test]
    fn one_preview_per_slot_not_one_per_timestamp() {
        let config = FrameConfig {
            allow_ffmpeg: false,
            duration: 1200.0,
            max_figures: 3,
            ..FrameConfig::default()
        };
        // 0–100 s all sits in the first quarter: one picture.
        let figs = figures_for_segment("vid", &segment(0, 0.0, 100.0), &config);
        assert_eq!(figs.len(), 1, "{figs:?}");
        // A segment spanning the whole video, sampled at its thirds (0, 1/3,
        // 2/3), touches only two slots: 1/3 is nearer 1/4 than 1/2, and 2/3 is
        // nearer 3/4. Three previews need three timestamps near the quarters,
        // which is what attention peaks give.
        let slots = |figs: &[Figure]| {
            let mut s: Vec<String> = figs
                .iter()
                .map(|f| f.path_or_url.rsplit('/').next().unwrap().to_string())
                .collect();
            s.sort();
            s
        };
        let thirds = figures_for_segment("vid", &segment(1, 0.0, 1200.0), &config);
        assert_eq!(slots(&thirds), vec!["1.jpg", "3.jpg"], "{thirds:?}");

        let peaked = figures_for_segment(
            "vid",
            &segment(2, 0.0, 1200.0),
            &FrameConfig {
                attention: vec![300.0, 600.0, 900.0],
                ..config.clone()
            },
        );
        assert_eq!(
            slots(&peaked),
            vec!["1.jpg", "2.jpg", "3.jpg"],
            "{peaked:?}"
        );
    }

    #[test]
    fn disabling_figures_yields_none_and_the_course_survives() {
        let seg = segment(0, 0.0, 120.0);
        assert!(figures_for_segment("vid", &seg, &FrameConfig::disabled()).is_empty());
        // Every rung refused: still empty, still no panic.
        let nothing = FrameConfig {
            allow_ffmpeg: false,
            allow_thumbnails: false,
            duration: 600.0,
            ..FrameConfig::default()
        };
        assert!(figures_for_segment("vid", &seg, &nothing).is_empty());
        // And a zero budget is respected even with every rung allowed.
        let none = FrameConfig {
            max_figures: 0,
            duration: 600.0,
            ..FrameConfig::urls_only()
        };
        assert!(figures_for_segment("vid", &seg, &none).is_empty());
    }

    #[test]
    fn timestamps_default_to_the_thirds_of_the_segment() {
        let seg = segment(0, 100.0, 400.0);
        let stamps = sample_timestamps(
            &seg,
            &FrameConfig {
                max_figures: 3,
                ..FrameConfig::default()
            },
        );
        assert_eq!(stamps, vec![100.0, 200.0, 300.0]);
        // The budget caps them, from the start.
        let two = sample_timestamps(&seg, &FrameConfig::default());
        assert_eq!(two, vec![100.0, 200.0]);
        // A degenerate segment does not produce three copies of one instant.
        let flat = sample_timestamps(&segment(1, 50.0, 50.0), &FrameConfig::default());
        assert_eq!(flat, vec![50.0]);
    }

    #[test]
    fn attention_peaks_win_over_the_thirds_but_only_inside_the_segment() {
        let seg = segment(0, 100.0, 400.0);
        let config = FrameConfig {
            // Ranked by attention: 380 is the strongest. 900 is in another
            // segment and must be ignored; 350 is the third-ranked peak and
            // falls outside a two-figure budget.
            attention: vec![380.0, 900.0, 150.0, 350.0],
            max_figures: 2,
            ..FrameConfig::default()
        };
        let stamps = sample_timestamps(&seg, &config);
        assert_eq!(
            stamps,
            vec![150.0, 380.0],
            "the two strongest in-segment peaks, in timeline order"
        );
        // Peaks that all fall outside: back to the thirds.
        let outside = FrameConfig {
            attention: vec![10.0, 900.0],
            ..config
        };
        assert_eq!(sample_timestamps(&seg, &outside), vec![100.0, 200.0]);
    }

    #[test]
    fn the_cache_key_is_the_video_and_the_millisecond() {
        let dir = Path::new("/tmp/frames");
        assert_eq!(
            cache_path(dir, "lba87kInOJA", 723.5),
            PathBuf::from("/tmp/frames/lba87kInOJA/723500.jpg")
        );
        // Two timestamps a reader asked for separately do not collide.
        assert_ne!(
            cache_path(dir, "v", 10.0),
            cache_path(dir, "v", 10.4),
            "rounding to the second would merge distinct frames"
        );
        // A local transcript's stem is a legal "video id".
        assert_eq!(
            cache_path(dir, "my lecture/2024", 0.0),
            PathBuf::from("/tmp/frames/my_lecture_2024/0.jpg")
        );
    }

    #[test]
    fn a_cached_frame_is_reused_without_either_tool() {
        // Rung (a) is otherwise untestable here (no ffmpeg on this machine),
        // but the cache branch runs before the tool check — and that is the
        // branch a course rebuild takes.
        let dir = std::env::temp_dir().join(format!("llm-video-frames-{}", uuid::Uuid::new_v4()));
        let seg = segment(0, 90.0, 300.0);
        let config = FrameConfig {
            cache_dir: dir.clone(),
            max_figures: 1,
            duration: 1200.0,
            ..FrameConfig::default()
        };
        let path = cache_path(&dir, "vid", 90.0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not really a jpeg").unwrap();

        let figs = figures_for_segment("vid", &seg, &config);
        assert_eq!(figs.len(), 1, "{figs:?}");
        assert_eq!(figs[0].path_or_url, path.to_string_lossy());
        assert_eq!(
            figs[0].caption, "image extraite à 1:30",
            "an extracted frame says exactly when it is from"
        );
        assert_eq!(figs[0].at, 90.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn figures_serialise_with_the_field_names_the_course_writer_expects() {
        let f = Figure {
            path_or_url: "x.jpg".into(),
            caption: "c".into(),
            at: 1.5,
        };
        let json = serde_json::to_string(&f).unwrap();
        assert_eq!(json, r#"{"path_or_url":"x.jpg","caption":"c","at":1.5}"#);
    }
}
