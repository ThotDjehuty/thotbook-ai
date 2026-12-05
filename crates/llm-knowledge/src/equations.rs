//! Displayed equations: exact from LaTeX or Markdown sources, approximate
//! (flagged) from PDF-extracted text.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Equation {
    /// LaTeX when `exact`, else the formula line as extracted from the PDF.
    pub latex: String,
    pub exact: bool,
    #[serde(default)]
    pub label: Option<String>,
    /// The prose just before the equation (what it is about).
    pub context: String,
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).expect("static regex"))
}

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| {
            let b = l.as_bytes();
            let mut cut = l.len();
            for i in 0..b.len() {
                if b[i] == b'%' && (i == 0 || b[i - 1] != b'\\') {
                    cut = i;
                    break;
                }
            }
            &l[..cut]
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Rough LaTeX → prose for context strings.
pub fn detex(s: &str) -> String {
    static CMD: OnceLock<Regex> = OnceLock::new();
    static MATH: OnceLock<Regex> = OnceLock::new();
    let s = re(&MATH, r"\$[^$]{0,80}\$").replace_all(s, " ");
    let s = re(&CMD, r"\\[a-zA-Z]+\*?(\[[^\]]*\])?").replace_all(&s, " ");
    s.replace(['{', '}', '~'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn clean_math(m: &str) -> (String, Option<String>) {
    static LABEL: OnceLock<Regex> = OnceLock::new();
    let lab = re(&LABEL, r"\\label\{([^}]*)\}");
    let label = lab.captures(m).map(|c| c[1].to_string());
    let s = lab.replace_all(m, "");
    let s = s
        .replace("\\nonumber", "")
        .replace("\\notag", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let s = s.trim().trim_end_matches("\\\\").trim().trim_end_matches([',', '.', ';']).trim().to_string();
    (s, label)
}

fn context_before(src: &str, pos: usize) -> String {
    let mut start = pos.saturating_sub(320);
    while !src.is_char_boundary(start) {
        start += 1;
    }
    let ctx = detex(&src[start..pos]);
    // last sentence-ish piece
    let piece = ctx.rsplit(". ").next().unwrap_or(&ctx).trim().to_string();
    crate::retrieve::clip(&piece, 220)
}

pub fn from_tex(src: &str, max: usize) -> Vec<Equation> {
    static ENV: OnceLock<Regex> = OnceLock::new();
    static BRACKET: OnceLock<Regex> = OnceLock::new();
    static DOLLARS: OnceLock<Regex> = OnceLock::new();
    let src = strip_comments(src);
    let mut found: Vec<(usize, Equation)> = Vec::new();
    let pats = [
        re(&ENV, r"(?s)\\begin\{(?:equation|align|eqnarray|gather|multline|displaymath)\*?\}(.*?)\\end\{(?:equation|align|eqnarray|gather|multline|displaymath)\*?\}"),
        re(&BRACKET, r"(?s)\\\[(.*?)\\\]"),
        re(&DOLLARS, r"(?s)\$\$(.*?)\$\$"),
    ];
    for r in pats {
        for c in r.captures_iter(&src) {
            let m = c.get(1).expect("group");
            let (latex, label) = clean_math(m.as_str());
            if latex.len() < 8 || latex.len() > 700 {
                continue;
            }
            let pos = c.get(0).expect("match").start();
            found.push((pos, Equation { latex, exact: true, label, context: context_before(&src, pos) }));
        }
    }
    finish(found, max)
}

pub fn from_markdown(src: &str, max: usize) -> Vec<Equation> {
    static DOLLARS: OnceLock<Regex> = OnceLock::new();
    static BRACKET: OnceLock<Regex> = OnceLock::new();
    let mut found = Vec::new();
    for r in [re(&DOLLARS, r"(?s)\$\$(.*?)\$\$"), re(&BRACKET, r"(?s)\\\[(.*?)\\\]")] {
        for c in r.captures_iter(src) {
            let (latex, label) = clean_math(&c[1]);
            if latex.len() < 6 || latex.len() > 700 {
                continue;
            }
            let pos = c.get(0).expect("match").start();
            found.push((pos, Equation { latex, exact: true, label, context: context_before(src, pos) }));
        }
    }
    finish(found, max)
}

/// Formula-looking lines of PDF text. Not LaTeX: flagged `exact: false`.
pub fn from_plain(text_in: &str, max: usize) -> Vec<Equation> {
    let mut found = Vec::new();
    let mut offset = 0usize;
    let mut prev = String::new();
    for line in text_in.split('\n') {
        if crate::text::is_mathy(line) {
            found.push((
                offset,
                Equation {
                    latex: line.split_whitespace().collect::<Vec<_>>().join(" "),
                    exact: false,
                    label: None,
                    context: crate::retrieve::clip(prev.trim(), 220),
                },
            ));
        } else if line.trim().len() > 30 {
            prev = line.to_string();
        }
        offset += line.len() + 1;
    }
    finish(found, max)
}

fn finish(mut found: Vec<(usize, Equation)>, max: usize) -> Vec<Equation> {
    found.sort_by_key(|f| f.0);
    let mut seen = std::collections::HashSet::new();
    found.retain(|(_, e)| seen.insert(e.latex.clone()));
    // Labelled equations are the ones the author refers back to: keep them
    // first, then fill in document order.
    let mut out: Vec<(usize, Equation)> = found.iter().filter(|f| f.1.label.is_some()).take(max).cloned().collect();
    for f in &found {
        if out.len() >= max {
            break;
        }
        if f.1.label.is_none() {
            out.push(f.clone());
        }
    }
    out.sort_by_key(|f| f.0);
    out.into_iter().map(|f| f.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tex_environments_and_labels() {
        let src = r"The Chern-Simons Lagrangian reads
\begin{equation}
{\cal L}_{CS} = \frac{\kappa}{2}\epsilon^{\mu\nu\rho}A_\mu\partial_\nu A_\rho \label{cs}
\end{equation}
% \[ ignored = 1 \]
and the Gauss law is \[ \rho = \kappa B \]";
        let e = from_tex(src, 10);
        assert_eq!(e.len(), 2, "{e:?}");
        assert_eq!(e[0].label.as_deref(), Some("cs"));
        assert!(e[0].context.contains("Chern-Simons Lagrangian"));
        assert!(e[1].latex.contains("\\kappa B"));
    }

    #[test]
    fn plain_lines_are_approximate() {
        let e = from_plain("Some prose here explaining the model at length.\nL = κ/2 εμνρ Aμ ∂ν Aρ\n", 5);
        assert_eq!(e.len(), 1);
        assert!(!e[0].exact);
    }
}
