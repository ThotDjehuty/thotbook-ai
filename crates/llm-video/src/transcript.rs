//! Caption cues in, overlapping analysis windows out.
//!
//! Captions arrive as 1–3 second fragments, which is far too short to embed:
//! a fragment carries no topic. The windowing step rebuilds units of speech
//! long enough to mean something (~45 s by default) and overlaps them so a
//! concept that straddles a boundary is seen whole by at least one window.

use crate::error::{Result, VideoError};

/// One caption cue.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Cue {
    pub start: f32,
    pub duration: f32,
    pub text: String,
}

impl Cue {
    pub fn end(&self) -> f32 {
        self.start + self.duration
    }
}

/// A full transcript with whatever metadata the source gave us.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Transcript {
    #[serde(default)]
    pub video_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub channel: String,
    #[serde(default)]
    pub language: String,
    pub cues: Vec<Cue>,
    /// The uploader's (or YouTube's automatic) chapters, when the source has any.
    #[serde(default)]
    pub chapters: Vec<Chapter>,
    /// Tags and hashtags: the correctly spelt names that speech recognition
    /// mangles (see [`crate::names`]).
    #[serde(default)]
    pub keywords: Vec<String>,
}

/// A chapter as published with the video.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Chapter {
    pub start: f32,
    pub end: f32,
    pub title: String,
}

impl Transcript {
    pub fn duration(&self) -> f32 {
        self.cues.last().map(|c| c.end()).unwrap_or(0.0)
    }

    pub fn word_count(&self) -> usize {
        self.cues
            .iter()
            .map(|c| c.text.split_whitespace().count())
            .sum()
    }

    /// Full text, for reference extraction and for the LLM when a span is small
    /// enough to pass whole.
    pub fn text(&self) -> String {
        self.cues
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Text spoken between `start` and `end` seconds.
    pub fn text_between(&self, start: f32, end: f32) -> String {
        self.cues
            .iter()
            .filter(|c| c.end() > start && c.start < end)
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Cut the transcript into overlapping windows.
    pub fn windows(&self, config: &WindowConfig) -> Result<Vec<Window>> {
        if self.cues.is_empty() {
            return Err(VideoError::Degenerate("transcript has no cues".into()));
        }
        let span = config.seconds.max(5.0);
        let hop = (span * (1.0 - config.overlap.clamp(0.0, 0.9))).max(1.0);

        let total = self.duration();
        let mut out = Vec::new();
        let mut start = self.cues[0].start;
        let mut index = 0usize;

        while start < total {
            let end = start + span;
            let text = self.text_between(start, end);
            let words = text.split_whitespace().count();
            if words >= config.min_words {
                out.push(Window {
                    index,
                    start,
                    end: end.min(total),
                    text,
                });
                index += 1;
            }
            start += hop;
        }

        if out.is_empty() {
            // Short video: one window over everything rather than nothing.
            out.push(Window {
                index: 0,
                start: self.cues[0].start,
                end: total,
                text: self.text(),
            });
        }
        Ok(out)
    }
}

/// How to cut the timeline.
#[derive(Debug, Clone)]
pub struct WindowConfig {
    /// Window length in seconds.
    pub seconds: f32,
    /// Fraction of a window shared with the next one, in `[0, 0.9]`.
    pub overlap: f32,
    /// Windows with fewer words than this are dropped (silence, music, applause).
    pub min_words: usize,
}

impl Default for WindowConfig {
    fn default() -> Self {
        // 45 s ≈ 110 spoken words ≈ one developed idea, and comfortably inside
        // the 256-token context of the usual embedding models once chunked.
        Self {
            seconds: 45.0,
            overlap: 0.33,
            min_words: 12,
        }
    }
}

/// One analysis window.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Window {
    pub index: usize,
    pub start: f32,
    pub end: f32,
    pub text: String,
}

impl Window {
    /// Midpoint, used as the window's position on the timeline.
    pub fn midpoint(&self) -> f32 {
        0.5 * (self.start + self.end)
    }
}

/// `3754.2` → `"1:02:34"`.
pub fn hhmmss(seconds: f32) -> String {
    let s = seconds.max(0.0) as i64;
    let (h, m, sec) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{sec:02}")
    } else {
        format!("{m}:{sec:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transcript(n: usize) -> Transcript {
        let cues = (0..n)
            .map(|i| Cue {
                start: i as f32 * 3.0,
                duration: 3.0,
                text: format!("phrase numéro {i} avec assez de mots pour compter vraiment"),
            })
            .collect();
        Transcript {
            video_id: "test".into(),
            cues,
            ..Default::default()
        }
    }

    #[test]
    fn windows_overlap_and_cover_the_timeline() {
        let t = transcript(100); // 300 s
        let w = t
            .windows(&WindowConfig {
                seconds: 60.0,
                overlap: 0.5,
                min_words: 5,
            })
            .unwrap();
        assert!(w.len() >= 5, "got {} windows", w.len());
        // hop = 30 s at 50% overlap
        assert!((w[1].start - w[0].start - 30.0).abs() < 1e-3);
        assert!(w[0].end > w[1].start, "windows must overlap");
        assert!(w.last().unwrap().end <= t.duration() + 1e-3);
    }

    #[test]
    fn window_indices_are_contiguous_after_dropping_quiet_spans() {
        let mut t = transcript(40);
        // A silent minute in the middle: cues exist but carry no words.
        for c in t.cues.iter_mut().skip(10).take(10) {
            c.text = "♪".into();
        }
        let w = t.windows(&WindowConfig::default()).unwrap();
        for (i, win) in w.iter().enumerate() {
            assert_eq!(win.index, i, "indices must stay 0..n after drops");
        }
    }

    #[test]
    fn short_video_still_yields_one_window() {
        let t = transcript(2); // 6 s, below any window length
        let w = t.windows(&WindowConfig::default()).unwrap();
        assert_eq!(w.len(), 1);
        assert!(!w[0].text.is_empty());
    }

    #[test]
    fn empty_transcript_is_an_error_not_an_empty_analysis() {
        let t = Transcript::default();
        assert!(t.windows(&WindowConfig::default()).is_err());
    }

    #[test]
    fn text_between_respects_bounds() {
        let t = transcript(10);
        let s = t.text_between(9.0, 15.0);
        assert!(s.contains("numéro 3"), "{s}");
        assert!(!s.contains("numéro 0"), "{s}");
    }

    #[test]
    fn hhmmss_formats_both_sides_of_an_hour() {
        assert_eq!(hhmmss(0.0), "0:00");
        assert_eq!(hhmmss(62.0), "1:02");
        assert_eq!(hhmmss(3754.2), "1:02:34");
    }
}
