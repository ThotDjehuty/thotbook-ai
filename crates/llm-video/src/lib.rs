//! `llm-video` — from a YouTube URL to a course, a paper, and the next video
//! worth watching.
//!
//! Four capabilities, one geometry:
//!
//! | Capability | Entry point |
//! | --- | --- |
//! | Extract every topic and its semantics | [`pipeline::analyse_url`] |
//! | Synthesise a course or a paper (with the references the video cites) | [`synth::synthesise`] |
//! | Zoom into a passage with ThotCloud Research | [`zoom::zoom`] |
//! | Find the videos that match a context, a subset, or a paper | [`discover::discover`] |
//!
//! The common substrate is [`infogeom`]: a window of speech is a point of the
//! topic simplex `Δ^{K-1}`, and every structural decision — where a chapter
//! starts, how close two videos are, whether a passage is a digression — is a
//! Fisher–Rao measurement on that manifold. Embeddings and language models are
//! inputs to it, not the thing itself, which is why the structure is stable
//! across models and reproducible for a fixed seed.
//!
//! Everything degrades rather than fails: no `yt-dlp` falls back to HTTP
//! captions, no embedding server falls back to a hashed lexical embedder, no
//! language model falls back to TF-IDF labels — and the output always states
//! which path produced it.
//!
//! ```no_run
//! use llm_video::{fetch::FetchConfig, pipeline::{analyse_url, AnalysisConfig}};
//! use llm_video::synth::{synthesise, SynthConfig};
//! use llm_video::topics::LlmClient;
//!
//! let analysis = analyse_url(
//!     "https://youtu.be/lba87kInOJA",
//!     &FetchConfig::new(),
//!     &AnalysisConfig::default(),
//! )?;
//! let course = synthesise(&analysis, &LlmClient::from_env(), &SynthConfig::default());
//! course.write(std::path::Path::new("output/courses"), &analysis.video_id)?;
//! # Ok::<(), llm_video::VideoError>(())
//! ```

pub mod attention;
pub mod course;
pub mod discover;
pub mod embed;
pub mod error;
pub mod fetch;
pub mod frames;
pub mod geodesic;
pub mod graph;
pub mod infogeom;
pub mod mcp;
pub mod names;
pub mod pipeline;
pub mod synth;
pub mod topics;
pub mod transcript;
pub mod zoom;

pub use error::{Result, VideoError};
pub use pipeline::{analyse, analyse_url, AnalysisConfig, VideoAnalysis};
pub use synth::{synthesise, Format, SynthConfig, Synthesis};
pub use transcript::{Transcript, Window, WindowConfig};
