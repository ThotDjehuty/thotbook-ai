use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("not a YouTube URL or video id: {0}")]
    BadUrl(String),

    #[error("no transcript available for {video_id}: {reason}")]
    NoTranscript { video_id: String, reason: String },

    #[error("http {what} failed: {reason}")]
    Http { what: String, reason: String },

    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("embedding failed: {0}")]
    Embedding(String),

    #[error("llm call failed: {0}")]
    Llm(String),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// The analysis cannot proceed because the input is degenerate (an empty
    /// transcript, fewer windows than requested topics, …). Separate from
    /// `NoTranscript` so callers can tell "nothing to work with" from
    /// "YouTube refused us".
    #[error("{0}")]
    Degenerate(String),
}

pub type Result<T> = std::result::Result<T, VideoError>;
