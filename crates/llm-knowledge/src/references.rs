//! Bibliography of a document: entries, arXiv ids and DOIs.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reference {
    pub text: String,
    #[serde(default)]
    pub arxiv: Option<String>,
    #[serde(default)]
    pub doi: Option<String>,
    /// Workspace-relative folder of the learnt document, when the reference
    /// is itself in the corpus.
    #[serde(default)]
    pub in_corpus: Option<String>,
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).expect("static regex"))
}

/// Split at the last "References" heading in the second half of the text.
pub fn split_body(text: &str) -> (&str, Option<&str>) {
    static HEAD: OnceLock<Regex> = OnceLock::new();
    let h = re(&HEAD, r"(?mi)^\s*(?:\d+\s+)?(references|bibliography|références|bibliographie|literature cited)\s*$");
    let half = text.len() * 2 / 5;
    match h.find_iter(text).filter(|m| m.start() >= half).last() {
        Some(m) => (&text[..m.start()], Some(&text[m.end()..])),
        None => (text, None),
    }
}

pub fn arxiv_ids(s: &str) -> Vec<String> {
    static NEW: OnceLock<Regex> = OnceLock::new();
    static OLD: OnceLock<Regex> = OnceLock::new();
    let mut out: Vec<String> = re(&NEW, r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b").captures_iter(s).map(|c| c[1].to_string()).collect();
    out.extend(
        re(&OLD, r"\b((?:hep-th|hep-ph|hep-lat|hep-ex|gr-qc|quant-ph|cond-mat|math-ph|nucl-th|astro-ph|math|physics|cs|q-fin)(?:\.[A-Za-z\-]{2,})?/\d{7})(?:v\d+)?\b")
            .captures_iter(s)
            .map(|c| c[1].to_string()),
    );
    out.dedup();
    out
}

fn doi(s: &str) -> Option<String> {
    static DOI: OnceLock<Regex> = OnceLock::new();
    re(&DOI, r"\b10\.\d{4,9}/[^\s,;]+").find(s).map(|m| m.as_str().trim_end_matches('.').to_string())
}

fn entry(t: &str) -> Option<Reference> {
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.len() < 20 || t.len() > 600 {
        return None;
    }
    Some(Reference { arxiv: arxiv_ids(&t).into_iter().next(), doi: doi(&t), text: t, in_corpus: None })
}

/// References from the plain text's bibliography section.
pub fn from_text(text: &str, max: usize) -> Vec<Reference> {
    static NUM: OnceLock<Regex> = OnceLock::new();
    let Some(refs) = split_body(text).1 else { return Vec::new() };
    let refs = &refs[..refs.len().min(60_000)];
    let splitter = re(&NUM, r"(?m)^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+");
    let starts: Vec<usize> = splitter.find_iter(refs).map(|m| m.start()).collect();
    let pieces: Vec<&str> = if starts.len() >= 3 {
        starts
            .iter()
            .enumerate()
            .map(|(i, &s)| &refs[s..starts.get(i + 1).copied().unwrap_or(refs.len())])
            .collect()
    } else {
        refs.split("\n\n").collect()
    };
    pieces
        .into_iter()
        .map(|p| splitter.replace(p, "").to_string())
        .filter_map(|p| entry(&p))
        .take(max)
        .collect()
}

/// References from `\bibitem`s of a LaTeX source.
pub fn from_tex(src: &str, max: usize) -> Vec<Reference> {
    static KEY: OnceLock<Regex> = OnceLock::new();
    let Some(start) = src.find("\\bibitem") else { return Vec::new() };
    let end = src.find("\\end{thebibliography}").unwrap_or(src.len());
    let key = re(&KEY, r"^(\[[^\]]*\])?\{[^}]*\}");
    src[start..end.max(start)]
        .split("\\bibitem")
        .map(|p| key.replace(p.trim_start(), "").to_string())
        .map(|p| crate::equations::detex(&p))
        .filter_map(|p| entry(&p))
        .take(max)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_bibliography() {
        let body = "x ".repeat(400);
        let t = format!("{body}\nReferences\n[1] E. Witten, Quantum field theory and the Jones polynomial, Commun. Math. Phys. 121 (1989) 351.\n[2] S. Deser, R. Jackiw, S. Templeton, Topologically massive gauge theories, Ann. Phys. 140 (1982) 372.\n[3] G. Dunne, Aspects of Chern-Simons theory, hep-th/9902115.\n");
        let r = from_text(&t, 10);
        assert_eq!(r.len(), 3, "{r:?}");
        assert_eq!(r[2].arxiv.as_deref(), Some("hep-th/9902115"));
    }

    #[test]
    fn bibitems() {
        let src = r"\begin{thebibliography}{9}\bibitem{w} E. Witten, Commun. Math. Phys. 121 (1989) 351. \bibitem[DJT]{djt} S. Deser, R. Jackiw and S. Templeton, Ann. Phys. 140 (1982) 372.\end{thebibliography}";
        assert_eq!(from_tex(src, 10).len(), 2);
    }
}
