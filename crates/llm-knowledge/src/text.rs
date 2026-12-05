//! Text normalisation, tokenisation (EN + FR stop words), sentences, slugs.

use std::collections::HashSet;
use std::sync::OnceLock;

const STOP: &str = "a about above after again against all also although am among an and any are as at be \
because been before being below between both but by can cannot could did do does doing down during each \
either else etc even ever every few for from further had has have having he her here hers him his how however \
i if in into is it its itself just let like may me might more most much must my neither no nor not now of off \
often on once one only or other others our ours out over own per rather same shall she should since so some \
such than that the their theirs them then there therefore these they this those though through thus to too \
under until up upon us use used using very via was we were what when where whereas whether which while who \
whom whose why will with within without would yet you your yours one two three first second third also \
fig figure figures eq eqs eqn equation equations ref refs table section sections chapter appendix see cf \
ie eg al et pp vol page pages paper papers result results show shown shows given give gives obtain obtained \
note let thus hence consider considered case cases way ways well new may non get gets make makes made take \
takes taken find found term terms part parts form forms order number numbers set sets let us whose \
np plt ax axs fig df pd import def return self print true false none elif lambda len range dtype axis zeros ones \
linspace figsize subplot subplots xlabel ylabel legend label color alpha lw ls plot show savefig tight layout \
frac mathrm mathbf mathcal mathbb left right begin end cdot cdots ldots dots text quad qquad displaystyle \
operatorname tilde hat bar vec sqrt sum int prod lim infty partial nabla align eqnarray nonumber emph textbf \
http https www com org html pdf png jpg md tex ipynb json csv \
le la les un une des du de d l et en est sont dans pour par sur au aux avec ce cette ces qui que quoi dont \
où ou mais donc or ni car ne pas plus moins se sa son ses leur leurs nous vous ils elles il elle on y \
être avoir fait faire été comme ainsi alors aussi bien très tout tous toute toutes entre sans sous chez \
cela celui celle ceux celles lorsque quand puis afin selon dont même mêmes autre autres chaque peu";

fn stopwords() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| STOP.split_whitespace().collect())
}

pub fn is_stopword(w: &str) -> bool {
    stopwords().contains(w)
}

/// Repair what PDF extraction typically breaks: ligatures, soft hyphens,
/// words split across lines, CRLF, runs of blank lines.
pub fn normalize(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            '\u{FB00}' => s.push_str("ff"),
            '\u{FB01}' => s.push_str("fi"),
            '\u{FB02}' => s.push_str("fl"),
            '\u{FB03}' => s.push_str("ffi"),
            '\u{FB04}' => s.push_str("ffl"),
            '\u{00AD}' | '\u{0000}' => {}
            '\r' => {}
            '\u{2018}' | '\u{2019}' => s.push('\''),
            '\u{201C}' | '\u{201D}' => s.push('"'),
            '\u{2013}' | '\u{2014}' => s.push('-'),
            '\t' | '\u{00A0}' => s.push(' '),
            c => s.push(c),
        }
    }
    // De-hyphenate "geo-\nmetry" → "geometry" (lowercase continuation only).
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '-'
            && i > 0
            && chars[i - 1].is_alphabetic()
            && i + 1 < chars.len()
            && chars[i + 1] == '\n'
        {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && chars[j].is_lowercase() {
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    // Collapse 3+ newlines and long space runs.
    let mut res = String::with_capacity(out.len());
    let (mut nl, mut sp) = (0usize, 0usize);
    for c in out.chars() {
        if c == '\n' {
            nl += 1;
            sp = 0;
            if nl <= 2 {
                res.push(c);
            }
        } else if c == ' ' {
            sp += 1;
            if sp <= 1 {
                res.push(c);
            }
        } else {
            nl = 0;
            sp = 0;
            res.push(c);
        }
    }
    res
}

/// Lower-cased content words: alphanumeric runs of 3..=32 chars that are not
/// stop words and not pure numbers.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            let n = cur.chars().count();
            if (3..=32).contains(&n)
                && !cur.chars().all(|c| c.is_ascii_digit())
                && !is_stopword(cur)
            {
                out.push(std::mem::take(cur));
            } else {
                cur.clear();
            }
        }
    };
    for c in text.chars() {
        if c.is_alphanumeric() {
            for l in c.to_lowercase() {
                cur.push(l);
            }
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Unigrams plus bigrams of adjacent content words within one sentence-ish
/// span (the bigram never crosses punctuation that ended a clause).
pub fn terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for clause in text.split(|c: char| matches!(c, '.' | ';' | ':' | '!' | '?' | '\n' | '(' | ')' | ',')) {
        let toks = tokens(clause);
        for w in toks.windows(2) {
            out.push(format!("{} {}", w[0], w[1]));
        }
        out.extend(toks);
    }
    out
}

/// Sentence spans (byte offsets) of prose: 40..=600 bytes, mostly letters,
/// not a table-of-contents line.
pub fn sentences(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let end_here = if b == b'.' || b == b'?' || b == b'!' {
            // end of sentence when followed by whitespace then an uppercase
            // letter or a newline
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\n') {
                j += 1;
            }
            j > i + 1 && (j >= bytes.len() || bytes[j].is_ascii_uppercase() || bytes[j] == b'\n')
        } else {
            b == b'\n' && i + 1 < bytes.len() && bytes[i + 1] == b'\n'
        };
        if end_here {
            push_span(text, start, i + 1, &mut spans);
            start = i + 1;
        }
        i += 1;
    }
    push_span(text, start, bytes.len(), &mut spans);
    spans
}

fn push_span(text: &str, mut s: usize, mut e: usize, out: &mut Vec<(usize, usize)>) {
    while s < e && !text.is_char_boundary(s) {
        s += 1;
    }
    while e > s && !text.is_char_boundary(e) {
        e -= 1;
    }
    let t = &text[s..e];
    let lead = t.len() - t.trim_start().len();
    let t = t.trim();
    if t.len() < 40 || t.len() > 600 || t.contains("....") || t.contains(". . .") {
        return;
    }
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    let total = t.chars().filter(|c| !c.is_whitespace()).count().max(1);
    if (letters as f32) / (total as f32) < 0.72 || tokens(t).len() < 5 {
        return;
    }
    out.push((s + lead, s + lead + t.len()));
}

/// ASCII slug: lowercase alphanumerics separated by single dashes.
pub fn slugify(s: &str, max: usize) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in s.chars() {
        let c = fold_accent(c);
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
        if out.len() >= max {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

fn fold_accent(c: char) -> char {
    match c {
        'à' | 'â' | 'ä' | 'á' | 'ã' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'î' | 'ï' | 'í' => 'i',
        'ô' | 'ö' | 'ó' | 'õ' => 'o',
        'ù' | 'û' | 'ü' | 'ú' => 'u',
        'ç' => 'c',
        'À' | 'Â' | 'Ä' => 'A',
        'É' | 'È' | 'Ê' | 'Ë' => 'E',
        'Ô' | 'Ö' => 'O',
        'Ç' => 'C',
        _ => c,
    }
}

const MATH_CHARS: &str = "∫∂∑∏√∞≤≥≈≠∇∈∉⊂⊆∪∩→←↔⇒⇔⊗⊕αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ±×·∼′″ℏ";

/// A line that reads like a displayed formula in PDF-extracted text.
pub fn is_mathy(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 6 || t.len() > 220 || !t.contains('=') {
        return false;
    }
    let math = t.chars().filter(|c| MATH_CHARS.contains(*c)).count();
    let words = t.split_whitespace().filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 5).count();
    math >= 2 && words <= 4
}

/// Escape prose for LaTeX, mapping common Unicode maths to commands so the
/// file compiles with pdflatex.
pub fn tex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => {
                out.push('\\');
                out.push(c);
            }
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            c if greek(c).is_some() => {
                out.push_str("\\ensuremath{");
                out.push_str(greek(c).unwrap_or(""));
                out.push('}');
            }
            c if (c as u32) < 0x2000 => out.push(c),
            _ => out.push(' '),
        }
    }
    out
}

fn greek(c: char) -> Option<&'static str> {
    Some(match c {
        'α' => "\\alpha",
        'β' => "\\beta",
        'γ' => "\\gamma",
        'δ' => "\\delta",
        'ε' => "\\epsilon",
        'θ' => "\\theta",
        'κ' => "\\kappa",
        'λ' => "\\lambda",
        'μ' => "\\mu",
        'ν' => "\\nu",
        'π' => "\\pi",
        'ρ' => "\\rho",
        'σ' => "\\sigma",
        'τ' => "\\tau",
        'φ' => "\\phi",
        'χ' => "\\chi",
        'ψ' => "\\psi",
        'ω' => "\\omega",
        'Γ' => "\\Gamma",
        'Δ' => "\\Delta",
        'Θ' => "\\Theta",
        'Λ' => "\\Lambda",
        'Π' => "\\Pi",
        'Σ' => "\\Sigma",
        'Φ' => "\\Phi",
        'Ψ' => "\\Psi",
        'Ω' => "\\Omega",
        '∞' => "\\infty",
        '∂' => "\\partial",
        '∇' => "\\nabla",
        '≤' => "\\leq",
        '≥' => "\\geq",
        '≈' => "\\approx",
        '±' => "\\pm",
        '×' => "\\times",
        '→' => "\\to",
        'ℏ' => "\\hbar",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_drop_stopwords_and_numbers() {
        assert_eq!(tokens("The Chern-Simons term in 2+1 dimensions"), vec!["chern", "simons", "dimensions"]);
    }

    #[test]
    fn bigrams_stay_inside_clauses() {
        let t = terms("gauge theory. anyon statistics");
        assert!(t.contains(&"gauge theory".to_string()));
        assert!(!t.contains(&"theory anyon".to_string()));
    }

    #[test]
    fn normalize_dehyphenates() {
        assert_eq!(normalize("topo-\nlogical ﬁeld"), "topological field");
    }

    #[test]
    fn slug() {
        assert_eq!(slugify("Aspects of Chern–Simons Théorie!", 80), "aspects-of-chern-simons-theorie");
    }

    #[test]
    fn sentences_keep_prose_only() {
        let t = "Contents ...................... 3\n\nThe Chern-Simons term is a topological term that gives the photon a mass in three dimensions. It also changes the statistics of charged particles into anyons.";
        let s = sentences(t);
        assert_eq!(s.len(), 2, "{s:?}");
        assert!(t[s[0].0..s[0].1].starts_with("The Chern"));
    }
}
