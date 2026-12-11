//! Getting a time-stamped transcript out of a YouTube URL.
//!
//! Three sources, tried in order, because any one of them can be unavailable
//! on a given machine or a given video:
//!
//! 1. **A local file** (`--transcript`), which also makes the whole pipeline
//!    testable and runnable offline — the lab has no outbound network by
//!    default.
//! 2. **`yt-dlp`**, if it is on `PATH`. It handles consent cookies, signature
//!    ciphers and auto-generated captions, none of which are worth
//!    reimplementing.
//! 3. **The `timedtext` endpoint** directly over HTTP, as a last resort for a
//!    machine without `yt-dlp`.
//!
//! Nothing here downloads audio or video: only captions and the metadata the
//! course header and [`crate::names`] need (title, channel, audio language,
//! tags, hashtags, chapters). A video with captions disabled fails with
//! [`VideoError::NoTranscript`] and the caller is told to supply `--transcript`
//! (from Whisper, say) rather than being handed an empty analysis.

use std::path::Path;
use std::process::Command;

use crate::error::{Result, VideoError};
use crate::transcript::{Cue, Transcript};

/// Parse a video id out of any of the URL shapes YouTube hands out, or accept
/// a bare 11-character id.
pub fn video_id(input: &str) -> Result<String> {
    let s = input.trim();
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';

    if s.len() == 11 && s.chars().all(is_id) {
        return Ok(s.to_string());
    }

    // youtu.be/<id>, youtube.com/watch?v=<id>, /embed/<id>, /shorts/<id>, /live/<id>
    let after = |marker: &str| -> Option<String> {
        let idx = s.find(marker)? + marker.len();
        let rest: String = s[idx..].chars().take_while(|c| is_id(*c)).collect();
        (rest.len() == 11).then_some(rest)
    };

    for marker in ["v=", "youtu.be/", "/embed/", "/shorts/", "/live/", "/v/"] {
        if let Some(id) = after(marker) {
            return Ok(id);
        }
    }
    Err(VideoError::BadUrl(input.to_string()))
}

/// Canonical watch URL for an id, with an optional `t=` deep link in seconds.
pub fn watch_url(video_id: &str, at: Option<f32>) -> String {
    match at {
        Some(t) if t > 0.0 => format!("https://www.youtube.com/watch?v={video_id}&t={}s", t as i64),
        _ => format!("https://www.youtube.com/watch?v={video_id}"),
    }
}

/// Where a transcript should come from.
#[derive(Debug, Clone, Default)]
pub struct FetchConfig {
    /// Read this file instead of going to the network (`.json`, `.vtt`,
    /// `.srt` or plain text).
    pub transcript_file: Option<std::path::PathBuf>,
    /// Caption languages to try, in order.
    pub languages: Vec<String>,
    /// Allow shelling out to `yt-dlp`.
    pub allow_yt_dlp: bool,
    /// Allow direct HTTP to YouTube.
    pub allow_network: bool,
}

impl FetchConfig {
    /// Offline-first defaults: a file if given, `yt-dlp` if installed, HTTP
    /// only when explicitly allowed.
    pub fn new() -> Self {
        Self {
            transcript_file: None,
            languages: vec!["fr".into(), "en".into()],
            allow_yt_dlp: true,
            allow_network: true,
        }
    }
}

/// Fetch a transcript for `url_or_id`.
pub fn fetch(url_or_id: &str, config: &FetchConfig) -> Result<Transcript> {
    let id = video_id(url_or_id)?;

    if let Some(path) = &config.transcript_file {
        let mut t = load_file(path)?;
        t.video_id = id;
        return Ok(t);
    }

    let mut last = String::from("no source enabled");

    if config.allow_yt_dlp && which("yt-dlp") {
        match fetch_yt_dlp(&id, config) {
            Ok(t) => return Ok(t),
            Err(e) => last = e.to_string(),
        }
    }

    if config.allow_network {
        // The player API first: it carries the caption-track URLs *and* the
        // title/channel, where the bare timedtext endpoint carries neither and
        // increasingly answers empty.
        match fetch_innertube(&id, config) {
            Ok(t) => return Ok(t),
            Err(e) => last = format!("{last}; {e}"),
        }
        match fetch_timedtext(&id, config) {
            Ok(t) => return Ok(t),
            Err(e) => last = format!("{last}; {e}"),
        }
    }

    Err(VideoError::NoTranscript {
        video_id: id,
        reason: format!(
            "{last}. Pass --transcript <file> with a .vtt/.srt/.json transcript \
             (Whisper output works) to run fully offline."
        ),
    })
}

fn which(bin: &str) -> bool {
    Command::new("sh")
        .arg("-c")
        .arg(format!("command -v {bin}"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// One `yt-dlp` request: which caption tracks to ask for.
#[derive(Debug, Clone, PartialEq)]
struct SubRequest {
    langs: String,
    auto: bool,
}

/// What `yt-dlp` said about the video, even when the subtitles failed.
#[derive(Debug, Default)]
struct YtMeta {
    title: String,
    channel: String,
    language: String,
    chapters: Vec<crate::transcript::Chapter>,
    /// Tags, then the description's hashtags.
    keywords: Vec<String>,
}

impl YtMeta {
    /// From the `--write-info-json` file.
    fn from_info(v: &serde_json::Value) -> Self {
        let s = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_str())
                .unwrap_or_default()
                .to_string()
        };
        let channel = match s("channel") {
            c if c.is_empty() => s("uploader"),
            c => c,
        };
        let mut keywords: Vec<String> = v
            .get("tags")
            .and_then(|t| t.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        keywords.extend(
            s("description")
                .split_whitespace()
                .filter_map(|w| w.strip_prefix('#'))
                .map(|w| {
                    w.trim_end_matches(|c: char| !c.is_alphanumeric())
                        .to_string()
                })
                .filter(|w| !w.is_empty()),
        );
        let chapters = v
            .get("chapters")
            .and_then(|c| c.as_array())
            .map(|a| {
                a.iter()
                    .map(|c| crate::transcript::Chapter {
                        start: c.get("start_time").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                        end: c.get("end_time").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                        title: c
                            .get("title")
                            .and_then(|x| x.as_str())
                            .unwrap_or_default()
                            .to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self {
            title: s("title"),
            channel,
            language: s("language"),
            chapters,
            keywords,
        }
    }
}

/// Primary subtag of a language tag: `en-US` → `en`, `fr-FR-orig` → `fr`.
/// `None` for yt-dlp's `NA` and anything that is not a language.
fn primary_subtag(tag: &str) -> Option<String> {
    let p = tag.trim().split(['-', '_']).next()?.to_ascii_lowercase();
    let ok = (2..=3).contains(&p.len()) && p.chars().all(|c| c.is_ascii_alphabetic());
    (ok && p != "na").then_some(p)
}

/// yt-dlp regex for the speech-recognition track of these languages in their
/// own audio: `en-orig`, `fr-FR-orig`, …
fn orig_pattern(langs: &[String]) -> String {
    format!("({})(-[A-Za-z]+)?-orig", langs.join("|"))
}

/// The order in which caption tracks are requested.
///
/// YouTube answers `429 Too Many Requests` to machine-translated caption
/// tracks far more readily than to original ones, and a single 429 aborts a
/// multi-language `yt-dlp` call. Videos with AI-dubbed audio also carry one
/// `<lang>-orig` recognition track per dub, so "any `-orig`" is not "the
/// original". Hence: human subtitles in the wanted languages (never
/// translated), then the recognition track of the video's own audio language
/// (`audio`, read from the first call's metadata), then those of the wanted
/// languages, and only then the request that may hit a translated track.
fn sub_requests(wanted: &[String], audio: Option<&str>) -> Vec<SubRequest> {
    let mut reqs = vec![SubRequest {
        langs: wanted.join(","),
        auto: false,
    }];
    if let Some(a) = audio {
        reqs.push(SubRequest {
            langs: orig_pattern(&[a.to_string()]),
            auto: true,
        });
    }
    reqs.push(SubRequest {
        langs: orig_pattern(wanted),
        auto: true,
    });
    reqs.push(SubRequest {
        langs: wanted.join(","),
        auto: true,
    });
    reqs.dedup();
    reqs
}

/// Among the subtitle files one call wrote, the one in the most preferred
/// language (`prefs` in order), original tracks before translations.
fn pick_sub(files: &[std::path::PathBuf], prefs: &[String]) -> Option<std::path::PathBuf> {
    files
        .iter()
        .min_by_key(|p| {
            // `sub.fr-FR-orig.json3` → "fr-FR-orig"
            let tag = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.rsplit('.').next())
                .unwrap_or_default();
            let rank = primary_subtag(tag)
                .and_then(|l| prefs.iter().position(|w| *w == l))
                .unwrap_or(usize::MAX);
            (rank, !tag.ends_with("-orig"))
        })
        .cloned()
}

/// `yt-dlp --skip-download --write-sub [--write-auto-sub] --sub-format json3`,
/// trying the tracks of [`sub_requests`] in turn.
fn fetch_yt_dlp(id: &str, config: &FetchConfig) -> Result<Transcript> {
    let wanted: Vec<String> = if config.languages.is_empty() {
        vec!["en".into()]
    } else {
        config.languages.clone()
    };
    let mut errors = Vec::new();
    let mut audio: Option<String> = None;
    let mut step = 0;
    while let Some(req) = sub_requests(&wanted, audio.as_deref()).get(step).cloned() {
        let mut prefs: Vec<String> = audio.iter().cloned().collect();
        prefs.extend(
            wanted
                .iter()
                .filter(|w| Some(*w) != audio.as_ref())
                .cloned(),
        );
        let (meta, result) = fetch_yt_dlp_once(id, &req, &prefs);
        // Only the first call may set it: the request list must not shift
        // under the index.
        if step == 0 {
            audio = meta.and_then(|m| primary_subtag(&m.language));
        }
        step += 1;
        match result {
            Ok(t) => return Ok(t),
            Err(e) => errors.push(format!(
                "yt-dlp [{}{}]: {e}",
                req.langs,
                if req.auto { ", auto" } else { "" }
            )),
        }
    }
    Err(VideoError::NoTranscript {
        video_id: id.to_string(),
        reason: errors.join("; "),
    })
}

fn fetch_yt_dlp_once(
    id: &str,
    req: &SubRequest,
    prefs: &[String],
) -> (Option<YtMeta>, Result<Transcript>) {
    let dir = std::env::temp_dir().join(format!("llm-video-{}", uuid::Uuid::new_v4()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        let err = VideoError::Io {
            path: dir.clone(),
            source: e,
        };
        return (None, Err(err));
    }
    let result = run_yt_dlp(id, req, prefs, &dir);
    let meta = std::fs::read_to_string(dir.join("sub.info.json"))
        .ok()
        .and_then(|body| serde_json::from_str::<serde_json::Value>(&body).ok())
        .map(|v| YtMeta::from_info(&v));
    std::fs::remove_dir_all(&dir).ok();
    let result = result.map(|mut t| {
        if let Some(m) = &meta {
            t.title = m.title.clone();
            t.channel = m.channel.clone();
            t.chapters = m.chapters.clone();
            t.keywords = m.keywords.clone();
        }
        t
    });
    (meta, result)
}

fn run_yt_dlp(id: &str, req: &SubRequest, prefs: &[String], dir: &Path) -> Result<Transcript> {
    let mut cmd = Command::new("yt-dlp");
    // Recent yt-dlp only enables deno for YouTube's JS challenges; without a
    // runtime some formats and tracks are missing.
    if !which("deno") && which("node") {
        cmd.args(["--js-runtimes", "node"]);
    }
    cmd.args(["--skip-download", "--write-sub"]);
    if req.auto {
        cmd.arg("--write-auto-sub");
    }
    let out = cmd
        .args([
            "--sub-langs",
            &req.langs,
            "--sub-format",
            "json3",
            "--write-info-json",
            "-o",
            &dir.join("sub").to_string_lossy(),
            &watch_url(id, None),
        ])
        .output()
        .map_err(|e| VideoError::Http {
            what: "yt-dlp".into(),
            reason: e.to_string(),
        })?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(VideoError::Http {
            what: "yt-dlp".into(),
            reason: err.lines().last().unwrap_or("failed").to_string(),
        });
    }

    let files: Vec<_> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("json3") | Some("vtt")
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let sub = pick_sub(&files, prefs).ok_or_else(|| VideoError::NoTranscript {
        video_id: id.to_string(),
        reason: "yt-dlp wrote no subtitle file (captions disabled?)".into(),
    })?;

    let mut transcript = load_file(&sub)?;
    transcript.video_id = id.to_string();
    if let Some(lang) = sub
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.rsplit('.').next())
        .and_then(primary_subtag)
    {
        transcript.language = lang;
    }
    Ok(transcript)
}

/// Public web key of the `youtubei` player endpoint. It is not a credential —
/// it is embedded in every watch page — and it is what lets us ask for the
/// caption-track list without scraping HTML.
const INNERTUBE_KEY: &str = "AIzaSyAO_FJ2SlqU8Q4STEHLGCilw_Y9_11qcW8";

/// Ask the player API for the caption tracks, then download the chosen one.
///
/// Returns metadata even when no captions exist, so the caller's error can say
/// *which* video refused — and a datacenter IP will often get
/// `UNPLAYABLE` here, which is exactly the case where `yt-dlp` (with the
/// user's own cookies) is the right tool and this is only the fallback.
pub fn fetch_innertube(id: &str, config: &FetchConfig) -> Result<Transcript> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(25))
        .build();

    let hl = config
        .languages
        .first()
        .cloned()
        .unwrap_or_else(|| "en".into());
    let body = serde_json::json!({
        "context": {"client": {
            "clientName": "WEB",
            "clientVersion": "2.20240101.00.00",
            "hl": hl,
        }},
        "videoId": id,
    });

    let resp = agent
        .post(&format!(
            "https://www.youtube.com/youtubei/v1/player?key={INNERTUBE_KEY}"
        ))
        .set("content-type", "application/json")
        .send_json(&body)
        .map_err(|e| VideoError::Http {
            what: "youtubei player".into(),
            reason: e.to_string(),
        })?;
    let v: serde_json::Value = resp.into_json().map_err(|e| VideoError::Http {
        what: "youtubei player".into(),
        reason: e.to_string(),
    })?;

    let title = v["videoDetails"]["title"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let channel = v["videoDetails"]["author"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let status = v["playabilityStatus"]["status"].as_str().unwrap_or("");

    let tracks = v["captions"]["playerCaptionsTracklistRenderer"]["captionTracks"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if tracks.is_empty() {
        return Err(VideoError::NoTranscript {
            video_id: id.to_string(),
            reason: format!(
                "the player API returned no caption track for \"{title}\" (status {status}) \
                 — install yt-dlp, or pass --transcript"
            ),
        });
    }

    // Preferred language first, then a manual track, then whatever exists.
    let pick = config
        .languages
        .iter()
        .find_map(|lang| {
            tracks
                .iter()
                .find(|t| t["languageCode"].as_str() == Some(lang.as_str()))
        })
        .or_else(|| tracks.iter().find(|t| t["kind"].as_str() != Some("asr")))
        .unwrap_or(&tracks[0]);

    let base = pick["baseUrl"]
        .as_str()
        .ok_or_else(|| VideoError::NoTranscript {
            video_id: id.to_string(),
            reason: "caption track without a baseUrl".into(),
        })?;
    let lang = pick["languageCode"].as_str().unwrap_or("").to_string();

    let url = if base.contains("fmt=") {
        base.to_string()
    } else {
        format!("{base}&fmt=json3")
    };
    let body = agent
        .get(&url)
        .call()
        .map_err(|e| VideoError::Http {
            what: "caption track".into(),
            reason: e.to_string(),
        })?
        .into_string()
        .map_err(|e| VideoError::Http {
            what: "caption track".into(),
            reason: e.to_string(),
        })?;

    let mut t = parse_json3(&body)?;
    if t.cues.is_empty() {
        return Err(VideoError::NoTranscript {
            video_id: id.to_string(),
            reason: "caption track downloaded but empty".into(),
        });
    }
    t.video_id = id.to_string();
    t.title = title;
    t.channel = channel;
    t.language = lang;
    Ok(t)
}

/// Direct `timedtext` call. Works for videos with published (not
/// auto-translated) captions and no consent interstitial.
fn fetch_timedtext(id: &str, config: &FetchConfig) -> Result<Transcript> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(20))
        .build();

    for lang in config.languages.iter().map(|s| s.as_str()).chain(["en"]) {
        let url = format!("https://www.youtube.com/api/timedtext?v={id}&lang={lang}&fmt=json3");
        let Ok(resp) = agent.get(&url).call() else {
            continue;
        };
        let Ok(body) = resp.into_string() else {
            continue;
        };
        if body.trim().is_empty() {
            continue;
        }
        if let Ok(t) = parse_json3(&body) {
            if !t.cues.is_empty() {
                let mut t = t;
                t.video_id = id.to_string();
                t.language = lang.to_string();
                return Ok(t);
            }
        }
    }

    Err(VideoError::NoTranscript {
        video_id: id.to_string(),
        reason: "timedtext returned no captions".into(),
    })
}

/// Load a transcript from a local file, guessing the format from its contents.
pub fn load_file(path: &Path) -> Result<Transcript> {
    let raw = std::fs::read_to_string(path).map_err(|e| VideoError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let trimmed = raw.trim_start();

    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        // json3, Whisper, or our own serialised Transcript.
        if let Ok(t) = serde_json::from_str::<Transcript>(&raw) {
            if !t.cues.is_empty() {
                return Ok(t);
            }
        }
        if let Ok(t) = parse_json3(&raw) {
            return Ok(t);
        }
        if let Ok(t) = parse_whisper(&raw) {
            return Ok(t);
        }
        return Err(VideoError::Degenerate(format!(
            "{}: JSON transcript in an unrecognised shape (expected json3, \
             Whisper segments, or a serialised Transcript)",
            path.display()
        )));
    }

    if trimmed.starts_with("WEBVTT") || raw.contains("-->") {
        return parse_vtt(&raw);
    }

    // Plain text: no timings, so synthesise a uniform timeline. Topic
    // extraction still works; only the deep links are approximate.
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.is_empty() {
        return Err(VideoError::Degenerate(format!("{}: empty", path.display())));
    }
    let per_cue = 40usize;
    let cues: Vec<Cue> = words
        .chunks(per_cue)
        .enumerate()
        .map(|(i, w)| Cue {
            start: i as f32 * 15.0,
            duration: 15.0,
            text: w.join(" "),
        })
        .collect();
    Ok(Transcript {
        cues,
        ..Default::default()
    })
}

/// YouTube `json3`: `{"events":[{"tStartMs":..,"dDurationMs":..,"segs":[{"utf8":".."}]}]}`
pub fn parse_json3(body: &str) -> Result<Transcript> {
    let v: serde_json::Value = serde_json::from_str(body)?;
    let events = v["events"]
        .as_array()
        .ok_or_else(|| VideoError::Degenerate("json3: no events array".into()))?;

    let mut cues = Vec::new();
    for e in events {
        let Some(segs) = e["segs"].as_array() else {
            continue;
        };
        let text: String = segs
            .iter()
            .filter_map(|s| s["utf8"].as_str())
            .collect::<Vec<_>>()
            .join("");
        let text = text.replace('\n', " ");
        if text.trim().is_empty() {
            continue;
        }
        cues.push(Cue {
            start: e["tStartMs"].as_f64().unwrap_or(0.0) as f32 / 1000.0,
            duration: e["dDurationMs"].as_f64().unwrap_or(0.0) as f32 / 1000.0,
            text: text.trim().to_string(),
        });
    }
    Ok(Transcript {
        cues,
        ..Default::default()
    })
}

/// Whisper / faster-whisper JSON: `{"segments":[{"start":..,"end":..,"text":".."}]}`
pub fn parse_whisper(body: &str) -> Result<Transcript> {
    let v: serde_json::Value = serde_json::from_str(body)?;
    let segs = v["segments"]
        .as_array()
        .ok_or_else(|| VideoError::Degenerate("whisper: no segments array".into()))?;
    let cues: Vec<Cue> = segs
        .iter()
        .filter_map(|s| {
            let text = s["text"].as_str()?.trim().to_string();
            if text.is_empty() {
                return None;
            }
            let start = s["start"].as_f64().unwrap_or(0.0) as f32;
            let end = s["end"].as_f64().unwrap_or(start as f64 + 1.0) as f32;
            Some(Cue {
                start,
                duration: (end - start).max(0.1),
                text,
            })
        })
        .collect();
    Ok(Transcript {
        cues,
        language: v["language"].as_str().unwrap_or("").to_string(),
        ..Default::default()
    })
}

/// WebVTT / SRT.
pub fn parse_vtt(body: &str) -> Result<Transcript> {
    let mut cues = Vec::new();
    let mut pending: Option<(f32, f32)> = None;
    let mut text = String::new();

    let flush = |cues: &mut Vec<Cue>, pending: &mut Option<(f32, f32)>, text: &mut String| {
        if let Some((start, end)) = pending.take() {
            let t = text.trim();
            if !t.is_empty() {
                cues.push(Cue {
                    start,
                    duration: (end - start).max(0.1),
                    text: strip_tags(t),
                });
            }
        }
        text.clear();
    };

    for line in body.lines() {
        let l = line.trim();
        if l.contains("-->") {
            flush(&mut cues, &mut pending, &mut text);
            let mut parts = l.split("-->");
            let a = parts.next().unwrap_or("").trim();
            let b = parts
                .next()
                .unwrap_or("")
                .split_whitespace()
                .next()
                .unwrap_or("");
            if let (Some(s), Some(e)) = (parse_timestamp(a), parse_timestamp(b)) {
                pending = Some((s, e));
            }
        } else if l.is_empty() {
            flush(&mut cues, &mut pending, &mut text);
        } else if pending.is_some() {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(l);
        }
    }
    flush(&mut cues, &mut pending, &mut text);

    if cues.is_empty() {
        return Err(VideoError::Degenerate("vtt: no cues parsed".into()));
    }
    Ok(Transcript {
        cues,
        ..Default::default()
    })
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for c in s.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `00:01:02.345` or `01:02,345` or `62.5` → seconds.
fn parse_timestamp(s: &str) -> Option<f32> {
    let s = s.trim().replace(',', ".");
    let parts: Vec<&str> = s.split(':').collect();
    let nums: Option<Vec<f32>> = parts.iter().map(|p| p.parse::<f32>().ok()).collect();
    let nums = nums?;
    Some(match nums.len() {
        1 => nums[0],
        2 => nums[0] * 60.0 + nums[1],
        3 => nums[0] * 3600.0 + nums[1] * 60.0 + nums[2],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_id_from_every_url_shape() {
        let id = "lba87kInOJA";
        for url in [
            "lba87kInOJA",
            "https://youtu.be/lba87kInOJA?si=dVNTJrgFX0M_6211",
            "https://www.youtube.com/watch?v=lba87kInOJA",
            "https://www.youtube.com/watch?v=lba87kInOJA&t=120s",
            "https://www.youtube.com/embed/lba87kInOJA",
            "https://www.youtube.com/shorts/lba87kInOJA",
            "https://www.youtube.com/live/lba87kInOJA",
        ] {
            assert_eq!(video_id(url).unwrap(), id, "failed on {url}");
        }
    }

    #[test]
    fn original_track_is_asked_before_translations() {
        let wanted = vec!["fr".to_string(), "en".to_string()];
        let reqs = sub_requests(&wanted, None);
        assert_eq!(
            reqs[0],
            SubRequest {
                langs: "fr,en".into(),
                auto: false
            }
        );
        assert_eq!(reqs[1].langs, "(fr|en)(-[A-Za-z]+)?-orig");
        assert!(reqs[2].auto && reqs[2].langs == "fr,en");

        // Once the audio language is known its own track comes first.
        let reqs = sub_requests(&wanted, Some("en"));
        assert_eq!(reqs[1].langs, "(en)(-[A-Za-z]+)?-orig");
        assert_eq!(reqs.len(), 4);
        // ...and is not asked twice when it is the only wanted language.
        assert_eq!(sub_requests(&["en".into()], Some("en")).len(), 3);
    }

    #[test]
    fn dubbed_videos_pick_the_audio_language() {
        let files: Vec<std::path::PathBuf> = [
            "sub.ar-orig.json3",
            "sub.fr-FR-orig.json3",
            "sub.en-orig.json3",
        ]
        .iter()
        .map(|f| std::path::PathBuf::from(f))
        .collect();
        let prefs = vec!["en".to_string(), "fr".to_string()];
        assert_eq!(
            pick_sub(&files, &prefs).unwrap(),
            std::path::PathBuf::from("sub.en-orig.json3")
        );
        assert_eq!(primary_subtag("en-US").as_deref(), Some("en"));
        assert_eq!(primary_subtag("fr-FR-orig").as_deref(), Some("fr"));
        assert_eq!(primary_subtag("NA"), None);
    }

    #[test]
    fn info_json_gives_chapters_and_keywords() {
        let v: serde_json::Value = serde_json::from_str(
            r##"{"title":"T","channel":"","uploader":"U","language":"en-US",
                "tags":["niels bohr"],
                "description":"10 quotes\n\n#physics #dirac.",
                "chapters":[{"start_time":0.0,"end_time":13.0,"title":"Intro"}]}"##,
        )
        .unwrap();
        let m = YtMeta::from_info(&v);
        assert_eq!(m.channel, "U");
        assert_eq!(m.keywords, vec!["niels bohr", "physics", "dirac"]);
        assert_eq!(m.chapters.len(), 1);
        assert_eq!(m.chapters[0].end, 13.0);
        assert_eq!(primary_subtag(&m.language).as_deref(), Some("en"));
    }

    #[test]
    fn video_id_rejects_rubbish() {
        assert!(video_id("https://example.com/video").is_err());
        assert!(video_id("").is_err());
    }

    #[test]
    fn watch_url_carries_the_timestamp() {
        assert_eq!(
            watch_url("abc", Some(93.7)),
            "https://www.youtube.com/watch?v=abc&t=93s"
        );
        assert_eq!(
            watch_url("abc", None),
            "https://www.youtube.com/watch?v=abc"
        );
        assert_eq!(
            watch_url("abc", Some(0.0)),
            "https://www.youtube.com/watch?v=abc"
        );
    }

    #[test]
    fn json3_round_trip() {
        let body = r#"{"events":[
            {"tStartMs":0,"dDurationMs":2000,"segs":[{"utf8":"Bonjour "},{"utf8":"à tous"}]},
            {"tStartMs":2000,"dDurationMs":1500,"segs":[{"utf8":"\n"}]},
            {"tStartMs":3500,"dDurationMs":2500,"segs":[{"utf8":"la géométrie"}]}
        ]}"#;
        let t = parse_json3(body).unwrap();
        assert_eq!(t.cues.len(), 2, "blank cue should be dropped");
        assert_eq!(t.cues[0].text, "Bonjour à tous");
        assert!((t.cues[1].start - 3.5).abs() < 1e-5);
    }

    #[test]
    fn vtt_parses_timestamps_and_strips_tags() {
        let body =
            "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<v Speaker>Information <i>geometry</i>\n\n\
                    00:01:00.500 --> 00:01:03.000\nFisher metric\n";
        let t = parse_vtt(body).unwrap();
        assert_eq!(t.cues.len(), 2);
        assert_eq!(t.cues[0].text, "Information geometry");
        assert!((t.cues[1].start - 60.5).abs() < 1e-4);
        assert!((t.cues[1].duration - 2.5).abs() < 1e-4);
    }

    #[test]
    fn whisper_segments_parse() {
        let body = r#"{"language":"fr","segments":[
            {"start":0.0,"end":3.2,"text":" Le théorème de Noether"},
            {"start":3.2,"end":6.0,"text":"  "}]}"#;
        let t = parse_whisper(body).unwrap();
        assert_eq!(t.cues.len(), 1);
        assert_eq!(t.language, "fr");
        assert_eq!(t.cues[0].text, "Le théorème de Noether");
    }

    #[test]
    fn timestamps_in_all_three_shapes() {
        assert_eq!(parse_timestamp("00:00:02.500"), Some(2.5));
        assert_eq!(parse_timestamp("01:02,250"), Some(62.25));
        assert_eq!(parse_timestamp("7.5"), Some(7.5));
        assert_eq!(parse_timestamp("nope"), None);
    }
}
