//! `llm-knowledge` — turn every document of the research corpus into a learnt
//! representation that AmentI (and any other model) can be questioned about.
//!
//! ```text
//!  files ──extract──► text cache ──tf-idf──► sparse chunks ──rSVD──► concept space (k dims)
//!                                                                   │
//!        summary = sentence subset minimising reconstruction loss ◄─┤
//!        concepts = key terms + latent axes                       ◄─┤
//!        links = cosine × persistent-homology clusters × spectral   ◄─┘
//!                communities × bottleneck distance (optimiz-rs TDA)
//!  outputs: thot-fs folder per document (JSON + Markdown + LaTeX + adjacency
//!  + references), Delta tables, supervised SFT shards, retrieval index.
//! ```
//!
//! Nothing here depends on a particular language model: the concept space is
//! fitted from the corpus itself (randomised SVD of the tf-idf matrix, i.e.
//! the rank-k reconstruction that minimises squared error). A model is only
//! needed to phrase an answer, through any OpenAI-compatible endpoint or an MCP
//! client.

pub mod config;
pub mod egress;
pub mod equations;
pub mod linalg;
pub mod model;
pub mod references;
pub mod retrieve;
pub mod store;
pub mod summary;
pub mod tda;
pub mod text;

#[cfg(feature = "extract")]
pub mod extract;
#[cfg(feature = "extract")]
pub mod pipeline;
#[cfg(feature = "extract")]
pub mod render;
#[cfg(feature = "extract")]
pub mod samples;

#[cfg(feature = "lakehouse")]
pub mod lakehouse;

#[cfg(feature = "llm")]
pub mod llm;

pub use config::Paths;
pub use model::Model;
pub use retrieve::KnowledgeIndex;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Io(std::path::PathBuf, std::io::Error),
    Json(String),
    Model(String),
    Extract(String),
    Lakehouse(String),
    Llm(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Json(m) => write!(f, "json: {m}"),
            Error::Model(m) => write!(f, "model: {m}"),
            Error::Extract(m) => write!(f, "extract: {m}"),
            Error::Lakehouse(m) => write!(f, "lakehouse: {m}"),
            Error::Llm(m) => write!(f, "llm: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn io_err(path: &std::path::Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |e| Error::Io(path.to_path_buf(), e)
}

/// Write `bytes` to `path` atomically (temp file + rename), creating parents.
pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(io_err(parent))?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("")
    ));
    std::fs::write(&tmp, bytes).map_err(io_err(&tmp))?;
    std::fs::rename(&tmp, path).map_err(io_err(path))?;
    Ok(())
}

/// ISO-8601 UTC timestamp without pulling in a date crate.
pub fn now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    iso_from_unix(secs)
}

pub fn iso_from_unix(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn iso_dates() {
        assert_eq!(super::iso_from_unix(0), "1970-01-01T00:00:00Z");
        assert_eq!(super::iso_from_unix(951_782_400), "2000-02-29T00:00:00Z");
    }
}
