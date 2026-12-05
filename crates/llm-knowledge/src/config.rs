//! Where everything lives. All paths derive from the workspace root, which is
//! `$THOTBOOK_WORKSPACE`, else the first ancestor of the current directory that
//! holds both `thotbook-ai/` and `ThotCloud/`.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Paths {
    pub workspace: PathBuf,
    /// Model, text cache, retrieval index, restricted folders, SFT shards:
    /// `$THOTBOOK_KNOWLEDGE_DIR`, default `~/.thotcloud/knowledge`. Outside the
    /// workspace on purpose: the ThotBook wiki and thot-fs catalogue the whole
    /// workspace (thotbook-ai included), and the raw text of every document —
    /// restricted ones too — must not become wiki pages or Drive files.
    pub state_dir: PathBuf,
    /// One folder per learnt document, inside the thot-fs writable volume and
    /// a wiki catalogue root, so both pick it up without configuration.
    pub out_root: PathBuf,
    /// Supervised samples for `thotbook train --owner-shards` (`state_dir/shards`).
    pub shards_dir: PathBuf,
    /// Delta lakehouse of thotbook-ai.
    pub lakehouse_dir: PathBuf,
    /// The MCP's tenant id, which the trainer requires on every sample.
    pub tenant_file: PathBuf,
    /// A private space (`--space DIR`): one researcher's own corpus, learnt
    /// apart from everyone else's — roots `DIR/papers` and `DIR/knowledge`,
    /// outputs in `DIR/_thotbook`, state in `DIR/.knowledge`.
    pub space: bool,
}

/// Folder name of the learnt outputs; discovery always skips it so the
/// pipeline never learns its own summaries.
pub const OUT_DIR_NAME: &str = "_thotbook";

impl Paths {
    pub fn from_workspace(ws: &Path) -> Self {
        let ai = ws.join("thotbook-ai");
        let state_dir = default_state_dir();
        Self {
            workspace: ws.to_path_buf(),
            shards_dir: state_dir.join("shards"),
            state_dir,
            out_root: ws
                .join("ThotCloud/data/files/HFThot-Research")
                .join(OUT_DIR_NAME),
            lakehouse_dir: ai.join("data/lakehouse"),
            tenant_file: ws.join("ThotCloud/services/thotbook-research-mcp/data/tenant.json"),
            space: false,
        }
    }

    /// A researcher's private space: nothing in it touches the shared
    /// corpus, its concept space or its training shards, and nothing of the
    /// shared corpus is written into it.
    pub fn for_space(dir: &Path) -> Self {
        let state_dir = dir.join(".knowledge");
        Self {
            workspace: dir.to_path_buf(),
            shards_dir: state_dir.join("shards"),
            out_root: dir.join(OUT_DIR_NAME),
            lakehouse_dir: state_dir.join("lakehouse"),
            tenant_file: state_dir.join("tenant.json"),
            state_dir,
            space: true,
        }
    }

    pub fn detect() -> Self {
        Self::from_workspace(&detect_workspace())
    }

    /// The trees whose documents are learnt.
    pub fn roots(&self) -> Vec<SourceRoot> {
        if self.space {
            return vec![
                SourceRoot { path: self.workspace.join("papers"), project: "papers".into() },
                SourceRoot { path: self.workspace.join("knowledge"), project: "knowledge".into() },
            ];
        }
        default_roots(&self.workspace)
    }

    pub fn model_dir(&self) -> PathBuf {
        self.state_dir.join("model")
    }
    pub fn index_dir(&self) -> PathBuf {
        self.state_dir.join("index")
    }
    pub fn text_dir(&self) -> PathBuf {
        self.state_dir.join("text")
    }
    pub fn registry_path(&self) -> PathBuf {
        self.state_dir.join("docs.json")
    }
    pub fn wiki_index_path(&self) -> PathBuf {
        self.state_dir.join("wiki-index.json")
    }

    /// Workspace-relative form of `p` (unchanged when outside the workspace).
    pub fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.workspace)
            .unwrap_or(p)
            .to_string_lossy()
            .into_owned()
    }
}

pub fn default_state_dir() -> PathBuf {
    if let Ok(d) = std::env::var("THOTBOOK_KNOWLEDGE_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."));
    home.join(".thotcloud/knowledge")
}

pub fn detect_workspace() -> PathBuf {
    if let Ok(ws) = std::env::var("THOTBOOK_WORKSPACE") {
        return PathBuf::from(ws);
    }
    let start = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for dir in start.ancestors() {
        if dir.join("thotbook-ai").is_dir() && dir.join("ThotCloud").is_dir() {
            return dir.to_path_buf();
        }
    }
    // thotbook-ai/ itself is the usual working directory.
    start
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(start)
}

/// A directory tree whose documents are learnt, tagged with a project name.
#[derive(Debug, Clone)]
pub struct SourceRoot {
    pub path: PathBuf,
    pub project: String,
}

/// HFThot-Research and the Quartz wiki. The ThotBook wiki is added from its
/// live index (see `pipeline::wiki_sources`), which already applies the
/// wiki's sensitivity filter.
pub fn default_roots(ws: &Path) -> Vec<SourceRoot> {
    vec![
        SourceRoot {
            path: ws.join("ThotCloud/data/files/HFThot-Research"),
            project: "hfthot-research".into(),
        },
        SourceRoot {
            path: ws.join("quartz-wiki/content"),
            project: "quartz-wiki".into(),
        },
    ]
}
