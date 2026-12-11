//! Proper nouns set right from the video's own metadata.
//!
//! Speech recognition spells the names it does not know by ear: in a
//! five-minute video about Dirac the captions write him *Drack*, *Durac*,
//! *Derak* and *Draq*, and *Feynman* becomes *Fineman*. Every later stage —
//! topic labels, references, quotations — would inherit the misspelling.
//! The title, tags and chapter titles are typed (or generated from text) and
//! spell the names right, so the lexicon comes from there.
//!
//! A caption word is replaced only when all of these hold, because a wrong
//! replacement is worse than a misspelling:
//!
//! 1. it is capitalised away from the start of a sentence (where the
//!    mapping is learnt; it is then applied everywhere);
//! 2. it never occurs in lower case in the transcript — a real word would;
//! 3. it sounds like exactly one lexicon name (Soundex-style consonant
//!    skeleton, equal adjacent codes collapsed);
//! 4. it is within an edit distance of half that name's length.

use std::collections::{BTreeMap, HashSet};

use crate::transcript::Transcript;

/// One misheard name and what it was replaced with.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NameRepair {
    pub heard: String,
    pub name: String,
    pub count: usize,
}

/// Set the misheard proper nouns of `t` right, in place, from its own
/// metadata. Returns what was replaced, most frequent first.
pub fn repair(t: &mut Transcript) -> Vec<NameRepair> {
    let lowercase = lowercase_words(t);
    let lexicon: Vec<String> = lexicon(t)
        .into_iter()
        .filter(|w| !lowercase.contains(&w.to_lowercase()))
        .collect();
    if lexicon.is_empty() {
        return Vec::new();
    }

    let mut mapping: BTreeMap<String, String> = BTreeMap::new();
    let mut sentence_start = true;
    for cue in &t.cues {
        for raw in cue.text.split_whitespace() {
            let (_, core, _) = split_token(raw);
            let word = strip_possessive(core);
            if !sentence_start && is_capitalised(word) && !lowercase.contains(&word.to_lowercase())
            {
                if let Some(name) = closest_name(word, &lexicon) {
                    mapping.insert(word.to_string(), name);
                }
            }
            sentence_start = ends_sentence(raw);
        }
    }
    if mapping.is_empty() {
        return Vec::new();
    }

    let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
    for cue in &mut t.cues {
        let mut fixed = String::with_capacity(cue.text.len());
        for piece in cue.text.split_inclusive(char::is_whitespace) {
            let raw = piece.trim_end_matches(char::is_whitespace);
            let (pre, core, post) = split_token(raw);
            let word = strip_possessive(core);
            match mapping.get(word) {
                Some(name) => {
                    *counts.entry((word.to_string(), name.clone())).or_default() += 1;
                    fixed.push_str(&format!("{pre}{name}{}{post}", &core[word.len()..]));
                }
                None => fixed.push_str(raw),
            }
            fixed.push_str(&piece[raw.len()..]);
        }
        cue.text = fixed;
    }

    let mut out: Vec<NameRepair> = counts
        .into_iter()
        .map(|((heard, name), count)| NameRepair { heard, name, count })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then(a.heard.cmp(&b.heard)));
    tracing::info!(repairs = out.len(), "proper nouns repaired from metadata");
    out
}

/// Candidate names: words of four letters or more that are capitalised in
/// the title or the chapter titles, plus every word of the tags (which
/// YouTube stores in whatever case the uploader typed).
pub fn lexicon(t: &Transcript) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let typed =
        std::iter::once(t.title.as_str()).chain(t.chapters.iter().map(|c| c.title.as_str()));
    for s in typed {
        for w in s.split(|c: char| !c.is_alphabetic() && c != '\'') {
            let w = strip_possessive(w);
            if w.chars().count() >= 4 && is_capitalised(w) {
                words.push(w.to_string());
            }
        }
    }
    for tag in &t.keywords {
        for w in tag.split(|c: char| !c.is_alphabetic() && c != '\'') {
            let w = strip_possessive(w);
            if w.chars().count() >= 4 {
                words.push(capitalise(w));
            }
        }
    }
    let mut seen = HashSet::new();
    words.retain(|w| seen.insert(w.to_lowercase()));
    words
}

fn closest_name(word: &str, lexicon: &[String]) -> Option<String> {
    if word.chars().count() < 3 || lexicon.iter().any(|n| n.eq_ignore_ascii_case(word)) {
        return None;
    }
    let k = sound_key(word);
    let lw = word.to_lowercase();
    let mut best: Option<(usize, &String)> = None;
    let mut tie = false;
    for name in lexicon {
        if sound_key(name) != k {
            continue;
        }
        let d = levenshtein(&lw, &name.to_lowercase());
        if d > (name.chars().count() + 1) / 2 {
            continue;
        }
        match best {
            Some((bd, _)) if d > bd => {}
            Some((bd, _)) if d == bd => tie = true,
            _ => {
                best = Some((d, name));
                tie = false;
            }
        }
    }
    if tie {
        return None;
    }
    best.map(|(_, n)| n.clone())
}

/// Soundex-style key without truncation: first letter, then the consonant
/// classes, vowels dropped and equal adjacent classes collapsed, so that
/// *Feynman* and *Fineman* (or *Dirac* and *Drack*) share a key.
pub fn sound_key(word: &str) -> String {
    let letters: Vec<char> = word
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    let Some(&first) = letters.first() else {
        return String::new();
    };
    let class = |c: char| match c {
        'b' | 'f' | 'p' | 'v' => '1',
        'c' | 'g' | 'j' | 'k' | 'q' | 's' | 'x' | 'z' => '2',
        'd' | 't' => '3',
        'l' => '4',
        'm' | 'n' => '5',
        'r' => '6',
        _ => '0',
    };
    let mut key = String::new();
    key.push(if "aeiouy".contains(first) { 'a' } else { first });
    let mut prev = class(first);
    for &c in &letters[1..] {
        let k = class(c);
        if k == '0' || k == prev {
            continue;
        }
        key.push(k);
        prev = k;
    }
    key
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut prev = row[0];
        row[0] = i;
        for j in 1..=b.len() {
            let cur = row[j];
            row[j] = (prev + usize::from(a[i - 1] != b[j - 1]))
                .min(row[j] + 1)
                .min(row[j - 1] + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

fn lowercase_words(t: &Transcript) -> HashSet<String> {
    t.cues
        .iter()
        .flat_map(|c| c.text.split_whitespace())
        .map(|raw| strip_possessive(split_token(raw).1))
        .filter(|w| w.chars().next().is_some_and(|c| c.is_lowercase()))
        .map(str::to_string)
        .collect()
}

/// `"(Drack's),"` → (`"(`, `Drack's`, `),"`)
fn split_token(raw: &str) -> (&str, &str, &str) {
    let start = raw.find(|c: char| c.is_alphabetic()).unwrap_or(raw.len());
    let end = raw
        .rfind(|c: char| c.is_alphabetic())
        .map(|i| i + raw[i..].chars().next().map_or(1, char::len_utf8))
        .unwrap_or(start);
    (
        &raw[..start],
        &raw[start..end.max(start)],
        &raw[end.max(start)..],
    )
}

fn strip_possessive(w: &str) -> &str {
    w.strip_suffix("'s")
        .or_else(|| w.strip_suffix("’s"))
        .or_else(|| w.strip_suffix('\''))
        .unwrap_or(w)
}

/// `Drack` yes; `DRA` (an acronym or a shout) and `drack` no.
fn is_capitalised(w: &str) -> bool {
    let mut chars = w.chars();
    chars.next().is_some_and(char::is_uppercase) && chars.any(char::is_lowercase)
}

fn ends_sentence(raw: &str) -> bool {
    raw.trim_end_matches(['"', '\'', '”', '’', ')'])
        .ends_with(['.', '!', '?', ':'])
}

fn capitalise(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{Chapter, Cue};

    fn transcript(lines: &[&str]) -> Transcript {
        Transcript {
            title: "Paul Dirac: 10 Times his fellow Physicists".into(),
            keywords: vec![
                "Richard feynman".into(),
                "niels bohr".into(),
                "dirac".into(),
            ],
            chapters: vec![Chapter {
                start: 0.0,
                end: 10.0,
                title: "Max Born's First Impression".into(),
            }],
            cues: lines
                .iter()
                .enumerate()
                .map(|(i, l)| Cue {
                    start: i as f32 * 3.0,
                    duration: 3.0,
                    text: l.to_string(),
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn keys_match_what_the_ear_confuses() {
        assert_eq!(sound_key("Dirac"), sound_key("Drack"));
        assert_eq!(sound_key("Dirac"), sound_key("Durac"));
        assert_eq!(sound_key("Feynman"), sound_key("Fineman"));
        assert_eq!(sound_key("Born"), sound_key("Bourne"));
        assert_ne!(sound_key("Dirac"), sound_key("Dra"));
        assert_eq!(levenshtein("drack", "dirac"), 2);
    }

    #[test]
    fn misheard_names_are_set_right_and_counted() {
        let mut t = transcript(&[
            "One, Richard Fineman. Fineman from his paper",
            "says that Drack was his hero, and Drack's equation,",
            "the one Durac guessed. Max Bourne was impressed.",
        ]);
        let repairs = repair(&mut t);
        let text = t.text();
        assert!(text.contains("Richard Feynman. Feynman from"), "{text}");
        assert!(
            text.contains("that Dirac was his hero, and Dirac's equation,"),
            "{text}"
        );
        assert!(text.contains("the one Dirac guessed"), "{text}");
        assert!(text.contains("Max Born was"), "{text}");
        assert_eq!(repairs[0].count, 2);
        assert!(repairs
            .iter()
            .any(|r| r.heard == "Durac" && r.name == "Dirac"));
    }

    #[test]
    fn real_words_and_sentence_starts_are_left_alone() {
        // "Fine" sounds like Feynman's skeleton but is a word used in lower
        // case too; "Drake" starts a sentence only, so nothing is learnt.
        let mut t = transcript(&[
            "That is Fine with me, a fine result.",
            "Drake went home.",
            "DRA is an acronym here.",
        ]);
        assert!(repair(&mut t).is_empty());
        assert_eq!(t.cues[0].text, "That is Fine with me, a fine result.");
        assert_eq!(t.cues[1].text, "Drake went home.");
    }

    #[test]
    fn no_metadata_no_change() {
        let mut t = transcript(&["Drack said so."]);
        t.title.clear();
        t.keywords.clear();
        t.chapters.clear();
        assert!(repair(&mut t).is_empty());
        assert_eq!(t.cues[0].text, "Drack said so.");
    }
}
