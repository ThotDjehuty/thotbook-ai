//! File → text, title and arXiv id. PDFs go through `pdftotext` when it is
//! installed, else `pdf-extract` in a child process (`thotbook-know
//! extract-one`), so a PDF that panics or loops cannot take the pipeline down.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::{equations, text, Error, Result};

pub const KINDS: &[&str] = &["pdf", "tex", "md", "txt", "ipynb", "rst"];

pub fn classify(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    KINDS.iter().copied().find(|k| *k == ext)
}

#[derive(Debug, Clone, Default)]
pub struct Extracted {
    pub text: String,
    /// Raw LaTeX / Markdown source, kept for exact equations and \bibitem.
    pub source: Option<String>,
    pub title: Option<String>,
    pub arxiv_id: Option<String>,
}

fn read_lossy(path: &Path, max: usize) -> Result<String> {
    let mut f = std::fs::File::open(path).map_err(crate::io_err(path))?;
    let mut buf = Vec::new();
    f.by_ref().take(max as u64).read_to_end(&mut buf).map_err(crate::io_err(path))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

pub fn which(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(bin))
            .find(|p| p.is_file())
    })
}

/// Run a command, returning stdout, killing it after `timeout`.
fn run_with_timeout(mut cmd: Command, timeout: Duration) -> Result<String> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| Error::Extract(format!("spawn: {e}")))?;
    let mut out = child.stdout.take().expect("piped stdout");
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out.read_to_end(&mut buf);
        buf
    });
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let buf = reader.join().unwrap_or_default();
                if !status.success() {
                    return Err(Error::Extract(format!("exit {status}")));
                }
                return Ok(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(None) if start.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Extract(format!("timed out after {}s", timeout.as_secs())));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(Error::Extract(e.to_string())),
        }
    }
}

/// In-process PDF extraction (used by the `extract-one` child).
pub fn pdf_in_process(path: &Path) -> Result<String> {
    llm_ingest::pdf::extract_pdf(path).map_err(|e| Error::Extract(e.to_string()))
}

/// `pdftotext` inside a running container that mounts the workspace at
/// `/sources` (the ThotBook wiki image ships poppler). Set once at start-up.
static DOCKER_PDF: std::sync::OnceLock<Option<(String, PathBuf)>> = std::sync::OnceLock::new();

pub fn use_docker_pdftotext(container: &str, workspace: &Path) {
    let _ = DOCKER_PDF.set(Some((container.to_string(), workspace.to_path_buf())));
}

pub fn pdf_text(path: &Path, exe: &Path, timeout: Duration) -> Result<String> {
    if let Some(bin) = which("pdftotext") {
        let mut c = Command::new(bin);
        c.arg("-enc").arg("UTF-8").arg(path).arg("-");
        if let Ok(t) = run_with_timeout(c, timeout) {
            if t.trim().len() > 200 {
                return Ok(t);
            }
        }
    } else if let Some(Some((container, ws))) = DOCKER_PDF.get() {
        if let (Some(docker), Ok(rel)) = (which("docker"), path.strip_prefix(ws)) {
            let mut c = Command::new(docker);
            c.args(["exec", container, "pdftotext", "-enc", "UTF-8"]).arg(Path::new("/sources").join(rel)).arg("-");
            if let Ok(t) = run_with_timeout(c, timeout) {
                if t.trim().len() > 200 {
                    return Ok(t);
                }
            }
        }
    }
    let mut c = Command::new(exe);
    c.arg("extract-one").arg(path);
    // pdf-extract prints font-decoding diagnostics on stdout.
    Ok(run_with_timeout(c, timeout)?
        .lines()
        .filter(|l| !l.starts_with("Unicode mismatch"))
        .collect::<Vec<_>>()
        .join("\n"))
}

pub fn extract(path: &Path, kind: &str, exe: &Path, timeout: Duration) -> Result<Extracted> {
    let mut e = Extracted::default();
    match kind {
        "pdf" => {
            e.text = text::normalize(&pdf_text(path, exe, timeout)?);
            e.title = pdf_title(&e.text);
        }
        "tex" => {
            let src = read_lossy(path, 8 << 20)?;
            e.text = text::normalize(&llm_ingest::latex::strip_latex(&src));
            e.title = tex_title(&src);
            e.source = Some(src);
        }
        "md" => {
            let src = read_lossy(path, 8 << 20)?;
            let (fm, body) = llm_ingest::markdown::strip_frontmatter(&src);
            e.title = fm.as_deref().and_then(fm_title).or_else(|| md_heading(body));
            e.text = text::normalize(body);
            e.source = Some(body.to_string());
        }
        "ipynb" => {
            let raw = read_lossy(path, 64 << 20)?;
            let v: serde_json::Value = serde_json::from_str(&raw).map_err(|x| Error::Extract(format!("ipynb: {x}")))?;
            let mut s = String::new();
            for cell in v["cells"].as_array().into_iter().flatten() {
                let src = match &cell["source"] {
                    serde_json::Value::Array(a) => a.iter().filter_map(|l| l.as_str()).collect::<String>(),
                    serde_json::Value::String(x) => x.clone(),
                    _ => String::new(),
                };
                s.push_str(&src);
                s.push_str("\n\n");
            }
            e.title = md_heading(&s);
            e.text = text::normalize(&s);
            e.source = Some(s);
        }
        _ => {
            e.text = text::normalize(&read_lossy(path, 16 << 20)?);
            e.title = md_heading(&e.text);
        }
    }
    e.arxiv_id = arxiv_for(path, &e.text);
    Ok(e)
}

/// `build_index.py`'s `EXCLUDE_PREFIXES`: source roots the ThotBook wiki never publishes.
const WIKI_EXCLUDED_SOURCE_PREFIXES: &[&str] = &["sources", "war-gov-uap-wiki", "fbi-detroit", "fbi-fd", "adc-", "afbir-"];

/// The ThotBook wiki's own exclusion rule (`is_war_gov`): a Markdown page
/// tagged `uap`, or citing sources under an excluded root, is not published
/// to the shared wiki.
pub fn is_restricted(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()) != Some("md") {
        return false;
    }
    let Ok(head) = read_lossy(path, 16 << 10) else { return false };
    let Some(rest) = head.strip_prefix("---") else { return false };
    let fm = rest.split("\n---").next().unwrap_or("");
    let mut section = "";
    for line in fm.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once(':').filter(|_| !t.starts_with('-')) {
            section = k.trim();
            let v = v.trim().trim_start_matches('[').trim_end_matches(']');
            for item in v.split(',').map(|x| x.trim().trim_matches(['"', '\''])) {
                if section == "tags" && item.eq_ignore_ascii_case("uap") {
                    return true;
                }
                if section == "sources" && WIKI_EXCLUDED_SOURCE_PREFIXES.iter().any(|p| item.split('/').next().unwrap_or("").starts_with(p)) && !item.is_empty() {
                    return true;
                }
            }
        } else if let Some(item) = t.strip_prefix("- ") {
            let item = item.trim().trim_matches(['"', '\'']);
            if section == "tags" && item.eq_ignore_ascii_case("uap") {
                return true;
            }
            if section == "sources" && WIKI_EXCLUDED_SOURCE_PREFIXES.iter().any(|p| item.split('/').next().unwrap_or("").starts_with(p)) {
                return true;
            }
        }
    }
    false
}

/// Visibility the author declared: `visibility: public|private` in Markdown
/// front matter, or a `.thotbook-public` / `.thotbook-private` marker file in
/// the document's directory or any parent up to `stop`.
pub fn declared_visibility(path: &Path, stop: &Path) -> Option<&'static str> {
    if path.extension().and_then(|e| e.to_str()) == Some("md") {
        if let Ok(head) = read_lossy(path, 8 << 10) {
            if let Some(rest) = head.strip_prefix("---") {
                let fm = rest.split("\n---").next().unwrap_or("");
                for line in fm.lines() {
                    if let Some(v) = line.trim().strip_prefix("visibility:") {
                        match v.trim().trim_matches(['"', '\'']).to_ascii_lowercase().as_str() {
                            "public" => return Some("public"),
                            "private" => return Some("private"),
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    let mut dir = path.parent();
    while let Some(d) = dir {
        if d.join(".thotbook-private").exists() {
            return Some("private");
        }
        if d.join(".thotbook-public").exists() {
            return Some("public");
        }
        if d == stop || !d.starts_with(stop) {
            break;
        }
        dir = d.parent();
    }
    None
}

fn fm_title(fm: &str) -> Option<String> {
    fm.lines()
        .find_map(|l| l.strip_prefix("title:"))
        .map(|t| t.trim().trim_matches(['"', '\'']).to_string())
        .filter(|t| !t.is_empty())
}

fn md_heading(body: &str) -> Option<String> {
    body.lines()
        .find_map(|l| l.trim().strip_prefix("# "))
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn tex_title(src: &str) -> Option<String> {
    let i = src.find("\\title")?;
    let rest = &src[i..];
    let open = rest.find('{')?;
    let mut depth = 0i32;
    for (j, c) in rest[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let t = equations::detex(&rest[open + 1..open + j]);
                    return Some(t).filter(|t| t.len() > 3);
                }
            }
            _ => {}
        }
    }
    None
}

fn pdf_title(t: &str) -> Option<String> {
    for line in t.lines().take(40) {
        let l = line.trim();
        if l.len() < 8 || l.len() > 160 || l.to_lowercase().contains("arxiv") || l.contains('@') {
            continue;
        }
        let words = l.split_whitespace().count();
        let letters = l.chars().filter(|c| c.is_alphabetic()).count();
        if (2..=22).contains(&words)
            && letters * 10 >= l.len() * 7
            && !l.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return Some(l.to_string());
        }
    }
    None
}

/// arXiv id of a document that IS an arXiv paper: from the file name
/// (`2405.02709v1.pdf`, `hep-th_9902115.pdf`, `9902115v1.pdf`) or from the
/// arXiv margin stamp in the first lines (`arXiv:hep-th/9902115v1 16 Feb 1999`,
/// `arXiv:2405.02709v1 [hep-th] 4 May 2024`). An id merely *cited* near the
/// top does not count: a draft citing a paper is not that paper, and calling
/// it published would hand the researcher's unpublished work to remote
/// audiences (see egress).
pub fn arxiv_for(path: &Path, text_in: &str) -> Option<String> {
    use std::sync::OnceLock;
    static STAMP: OnceLock<regex::Regex> = OnceLock::new();
    let stamp = STAMP.get_or_init(|| {
        regex::Regex::new(r"(?i)^\s*arXiv:\s*([a-z\-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})v\d+\s+(?:\[[\w.\-]+\]\s+)?\d{1,2}\s+[A-Za-z]{3}\s+\d{4}")
            .expect("static regex")
    });
    let from_stamp = text_in
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(12)
        .find_map(|l| stamp.captures(l).map(|c| c[1].to_string()));
    let stem = path.file_stem()?.to_str()?;
    let norm = stem.replace('_', "/");
    let digits = norm.rsplit('/').next().unwrap_or(&norm).split('v').next().unwrap_or(&norm).to_string();
    if let Some(t) = &from_stamp {
        return Some(t.clone());
    }
    let is_new = digits.len() >= 9 && digits.chars().nth(4) == Some('.') && digits.chars().filter(|c| c.is_ascii_digit()).count() >= 8;
    let is_old = digits.len() == 7 && digits.chars().all(|c| c.is_ascii_digit());
    if is_new || is_old {
        // `hep-th_9902115.pdf` keeps its archive prefix.
        return Some(if norm.contains('/') && is_old { norm.split('v').next().unwrap_or(&norm).to_string() } else { digits });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arxiv_from_old_style_stamp() {
        let t = "arXiv:hep-th/9902115v1 16 Feb 1999\n\nAspects of Chern-Simons Theory\nGerald V. Dunne";
        assert_eq!(arxiv_for(Path::new("x/9902115v1.pdf"), t).as_deref(), Some("hep-th/9902115"));
        assert_eq!(pdf_title(t).as_deref(), Some("Aspects of Chern-Simons Theory"));
        assert_eq!(arxiv_for(Path::new("x/2405.02709v1.pdf"), "no stamp").as_deref(), Some("2405.02709"));
        assert_eq!(arxiv_for(Path::new("x/notes.pdf"), "nothing"), None);
        // A draft that cites a paper near the top is not that paper.
        assert_eq!(arxiv_for(Path::new("x/these_v3_final.pdf"), "Dossier de thèse\nVoir arXiv:2405.02709 pour le contexte."), None);
        assert_eq!(arxiv_for(Path::new("x/a.pdf"), "arXiv:2405.02709v1 [hep-th] 4 May 2024\nTitle").as_deref(), Some("2405.02709"));
        assert_eq!(arxiv_for(Path::new("x/hep-th_9906064.pdf"), "no stamp").as_deref(), Some("hep-th/9906064"));
    }

    #[test]
    fn restricted_follows_the_wiki_rule() {
        let dir = std::env::temp_dir().join(format!("know-restricted-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.md");
        std::fs::write(&a, "---\ntitle: Orb\ntags:\n- uap\n- pattern\n---\nbody").unwrap();
        let b = dir.join("b.md");
        std::fs::write(&b, "---\ntitle: X\nsources:\n- sources/report.json\n---\nbody").unwrap();
        let c = dir.join("c.md");
        std::fs::write(&c, "---\ntitle: Chern-Simons\ntags: [physics, topology]\n---\nbody").unwrap();
        assert!(is_restricted(&a) && is_restricted(&b) && !is_restricted(&c));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn titles() {
        assert_eq!(tex_title(r"\title{Aspects of {\em Chern--Simons} Theory}").as_deref(), Some("Aspects of Chern--Simons Theory"));
        assert_eq!(fm_title("title: \"Persistent homology\"\ntags: [x]").as_deref(), Some("Persistent homology"));
    }
}
