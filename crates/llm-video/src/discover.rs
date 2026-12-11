//! Finding the videos that actually match a context.
//!
//! Keyword search returns videos that *say* the words. This returns videos
//! whose **topic distribution** is close to the target's, measured on the same
//! statistical manifold as everything else in this crate.
//!
//! The method hinges on one constraint: a distance between two simplex points
//! only means something when both are expressed in the same coordinates. So
//! the target's [`Anchors`] — not the candidate's own clustering — project
//! every candidate. A candidate is then described by where *the target's*
//! topics fall in it, and `d_FR` is a genuine comparison rather than two
//! unrelated clusterings being talked about as if they matched.
//!
//! The target can be a whole video, a subset of its topics, a time span, or a
//! paper / course text — all of them become a point of `Δ^{K-1}`.

use std::path::Path;

use crate::embed::Embedder;
use crate::error::{Result, VideoError};
use crate::fetch::{self, FetchConfig};
use crate::infogeom::{self, Anchors};
use crate::pipeline::VideoAnalysis;
use crate::transcript::{Transcript, WindowConfig};

/// What we are looking for: a point on the simplex plus the anchors it lives in.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Query {
    pub label: String,
    pub anchors: Anchors,
    pub distribution: Vec<f32>,
    /// Free-text terms used to fetch candidates from YouTube.
    pub terms: Vec<String>,
    /// Ready-made search strings aimed at *talks given by the people the video
    /// cites* — see [`author_terms`]. Kept on the query rather than rebuilt at
    /// search time so a serialised query reproduces the same candidate set.
    ///
    /// `#[serde(default)]`: queries saved before this field existed still load.
    #[serde(default)]
    pub author_terms: Vec<String>,
    /// Videos to exclude (the source video, usually).
    pub exclude: Vec<String>,
}

impl Query {
    /// The whole video.
    pub fn from_video(analysis: &VideoAnalysis) -> Self {
        let terms = analysis
            .topics
            .iter()
            .flat_map(|t| {
                std::iter::once(t.label.clone()).chain(t.keywords.iter().take(3).cloned())
            })
            .collect();
        Self {
            label: if analysis.title.is_empty() {
                analysis.video_id.clone()
            } else {
                analysis.title.clone()
            },
            anchors: analysis.anchors.clone(),
            distribution: analysis.signature.clone(),
            terms,
            author_terms: author_terms(analysis),
            exclude: vec![analysis.video_id.clone()],
        }
    }

    /// A subset of the video's topics — "find me more about *this* part".
    ///
    /// The distribution is restricted to the chosen anchors and renormalised,
    /// which is the conditional distribution given the subset: exactly what
    /// "more like this part, not like the rest" means.
    pub fn from_topics(analysis: &VideoAnalysis, topic_ids: &[usize]) -> Result<Self> {
        if topic_ids.is_empty() {
            return Err(VideoError::Degenerate("no topic selected".into()));
        }
        let k = analysis.anchors.k();
        // Length `dim`, not `k`: the trailing background coordinate must exist
        // (at zero mass — we want *this* topic, not "unrelated") or the vector
        // cannot be compared with a projected candidate at all.
        let mut d = vec![0.0f32; analysis.anchors.dim()];
        for id in topic_ids {
            if *id >= k {
                return Err(VideoError::Degenerate(format!(
                    "topic {id} does not exist (K = {k})"
                )));
            }
            d[*id] = analysis.signature.get(*id).copied().unwrap_or(0.0);
        }
        if d.iter().sum::<f32>() <= 0.0 {
            // The selected topics carry no mass in the signature; fall back to
            // a uniform point over them rather than returning nonsense.
            for id in topic_ids {
                d[*id] = 1.0;
            }
        }
        let labels: Vec<String> = topic_ids
            .iter()
            .filter_map(|id| analysis.topic(*id).map(|t| t.label.clone()))
            .collect();
        let terms: Vec<String> = topic_ids
            .iter()
            .filter_map(|id| analysis.topic(*id))
            .flat_map(|t| {
                std::iter::once(t.label.clone()).chain(t.keywords.iter().take(4).cloned())
            })
            .collect();
        Ok(Self {
            label: labels.join(" + "),
            anchors: analysis.anchors.clone(),
            distribution: infogeom::normalise(&d),
            terms,
            author_terms: author_terms(analysis),
            exclude: vec![analysis.video_id.clone()],
        })
    }

    /// A time span of the video.
    pub fn from_span(analysis: &VideoAnalysis, start: f32, end: f32) -> Result<Self> {
        let points: Vec<Vec<f32>> = analysis
            .windows
            .iter()
            .zip(analysis.points.iter())
            .filter(|(w, _)| w.end > start && w.start < end)
            .map(|(_, p)| p.clone())
            .collect();
        if points.is_empty() {
            return Err(VideoError::Degenerate(format!(
                "no window between {start}s and {end}s"
            )));
        }
        let text: String = analysis
            .windows
            .iter()
            .filter(|w| w.end > start && w.start < end)
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Self {
            label: format!(
                "{} – {}",
                crate::transcript::hhmmss(start),
                crate::transcript::hhmmss(end)
            ),
            anchors: analysis.anchors.clone(),
            distribution: infogeom::frechet_mean(&points, None),
            terms: crate::topics::distinctive_terms(&text, std::slice::from_ref(&text), 8),
            author_terms: author_terms(analysis),
            exclude: vec![analysis.video_id.clone()],
        })
    }

    /// A paper, a course, or any text — including a course this crate produced
    /// from another video, which is what closes the loop.
    pub fn from_text(
        label: &str,
        text: &str,
        anchors: &Anchors,
        embedder: &mut dyn Embedder,
    ) -> Result<Self> {
        if text.trim().is_empty() {
            return Err(VideoError::Degenerate("empty text".into()));
        }
        // Chunk so one long document does not collapse to a single vector:
        // a paper covers several topics and its barycentre should reflect that.
        let words: Vec<&str> = text.split_whitespace().collect();
        let chunks: Vec<String> = words
            .chunks(180)
            .map(|c| c.join(" "))
            .filter(|c| c.split_whitespace().count() > 20)
            .collect();
        let chunks = if chunks.is_empty() {
            vec![text.to_string()]
        } else {
            chunks
        };
        let embeddings = embedder.embed_all(&chunks)?;
        let points = anchors.project_all(&embeddings);
        Ok(Self {
            label: label.to_string(),
            anchors: anchors.clone(),
            distribution: infogeom::frechet_mean(&points, None),
            terms: crate::topics::distinctive_terms(text, &[text.to_string()], 10),
            // A free text carries no reference list of its own: there is no
            // analysis to mine authors from. The caller can set this field, or
            // use [`playlist_terms`] with an analysis in hand.
            author_terms: Vec::new(),
            exclude: Vec::new(),
        })
    }

    pub fn from_text_file(
        path: &Path,
        anchors: &Anchors,
        embedder: &mut dyn Embedder,
    ) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| VideoError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let label = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document")
            .to_string();
        Self::from_text(&label, &text, anchors, embedder)
    }
}

/// A candidate video, described in the query's coordinates.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Candidate {
    pub video_id: String,
    pub title: String,
    pub channel: String,
    pub url: String,
    pub distribution: Vec<f32>,
    pub duration: f32,
    /// Did this candidate come back from an author-talk query rather than a
    /// topical one? Carried so [`rank`] can say so in [`Match::reason`].
    ///
    /// `#[serde(default)]`: candidate sets saved before this field existed load
    /// as "topical", which is the conservative reading.
    #[serde(default)]
    pub from_author_query: bool,
}

/// A scored match.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Match {
    pub video_id: String,
    pub title: String,
    pub channel: String,
    pub url: String,
    /// Geodesic distance between the two *topical* profiles (background
    /// excluded, both renormalised), in radians.
    pub fisher_rao: f32,
    /// `1 - d/π`: do the two spend their time on the same topics, in the same
    /// proportions?
    pub shape: f32,
    /// Fraction of the candidate that is about the target's topics at all,
    /// i.e. `1 - background`. A video about something else entirely scores ~0
    /// here however its remaining mass happens to be distributed.
    pub relevance: f32,
    /// `relevance × shape` — the number shown in the UI.
    ///
    /// Shape alone is not enough: a candidate spread thinly over everything
    /// sits near the barycentre of the simplex, which is close to any
    /// wide-ranging target, and would out-rank a video that covers one of the
    /// target's topics deeply. Multiplying by relevance asks the second
    /// question — *is this video about our topics at all* — that a distance
    /// between barycentres cannot answer on its own.
    pub similarity: f32,
    /// Jensen–Shannon divergence, in nats.
    pub jensen_shannon: f32,
    /// Topics (anchor ids) the two share most mass on.
    pub shared_topics: Vec<usize>,
    /// The candidate's own position in the query's coordinates — kept so a UI
    /// (or a human debugging a ranking) can see *why* the score is what it is.
    pub distribution: Vec<f32>,
    pub duration: f32,
    /// One sentence, in French, saying why this video is in the list: how many
    /// of the target's topics it shares, how well it covers them, and whether it
    /// was found by looking for talks by an author the video cites.
    ///
    /// Appended at the end of the struct so every existing field keeps its
    /// position — a UI reading these by index is unaffected.
    ///
    /// Derived, never a model's prose: a ranking a user cannot interrogate is a
    /// ranking they have to take on faith, which is the one thing this crate
    /// refuses to ask of them.
    #[serde(default)]
    pub reason: String,
}

/// Split a projected point into its topical part (renormalised) and the
/// background mass. The last coordinate is the background by construction —
/// see [`Anchors::project`].
pub fn split_background(p: &[f32]) -> (Vec<f32>, f32) {
    if p.len() < 2 {
        return (p.to_vec(), 0.0);
    }
    let background = *p.last().unwrap_or(&0.0);
    (
        infogeom::normalise(&p[..p.len() - 1]),
        background.clamp(0.0, 1.0),
    )
}

/// Rank candidates against the query. Pure: no network, fully testable.
pub fn rank(query: &Query, candidates: &[Candidate], limit: usize) -> Vec<Match> {
    let (q_real, q_background) = split_background(&query.distribution);
    let q_relevance = (1.0 - q_background).clamp(0.0, 1.0);
    let mut out: Vec<Match> = candidates
        .iter()
        .filter(|c| !query.exclude.contains(&c.video_id))
        .filter(|c| c.distribution.len() == query.distribution.len())
        .map(|c| {
            let (c_real, background) = split_background(&c.distribution);
            let d = infogeom::fisher_rao(&q_real, &c_real);
            let shape = (1.0 - d / std::f32::consts::PI).clamp(0.0, 1.0);
            let relevance = (1.0 - background).clamp(0.0, 1.0);
            // Mass both carry on the same anchor: the overlap that explains
            // the score, in the order a reader would want it.
            // Overlap is measured on the *unnormalised* topical mass, i.e.
            // after scaling each side by its own relevance. Renormalising
            // first would hand a video that is 100 % background a uniform
            // topical profile, and the UI would then tell the reader it
            // "shares two themes" with a video it has nothing to do with.
            let mut shared: Vec<(usize, f32)> = q_real
                .iter()
                .zip(c_real.iter())
                .enumerate()
                .map(|(i, (a, b))| (i, (a * q_relevance).min(b * relevance)))
                .filter(|(_, m)| *m > 0.01)
                .collect();
            shared.sort_by(|a, b| b.1.total_cmp(&a.1));
            let shared_ids: Vec<usize> = shared.iter().take(3).map(|(i, _)| *i).collect();
            let reason = match_reason(&shared_ids, shape, relevance, c.from_author_query);
            Match {
                video_id: c.video_id.clone(),
                title: c.title.clone(),
                channel: c.channel.clone(),
                url: c.url.clone(),
                fisher_rao: d,
                shape,
                relevance,
                similarity: shape * relevance,
                jensen_shannon: infogeom::jensen_shannon(&q_real, &c_real),
                shared_topics: shared_ids,
                distribution: c.distribution.clone(),
                duration: c.duration,
                reason,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| a.fisher_rao.total_cmp(&b.fisher_rao))
            .then_with(|| a.video_id.cmp(&b.video_id))
    });
    out.truncate(limit);
    out
}

/// Describe a candidate transcript in the query's coordinates.
pub fn profile(
    query: &Query,
    transcript: &Transcript,
    embedder: &mut dyn Embedder,
    window: &WindowConfig,
) -> Result<Candidate> {
    let windows = transcript.windows(window)?;
    // Cap the work: a two-hour candidate does not need every window to place
    // it on the simplex, and the barycentre is stable well before that.
    let texts: Vec<String> = windows
        .iter()
        .step_by((windows.len() / 40).max(1))
        .map(|w| w.text.clone())
        .collect();
    let embeddings = embedder.embed_all(&texts)?;
    let points = query.anchors.project_all(&embeddings);
    Ok(Candidate {
        video_id: transcript.video_id.clone(),
        title: transcript.title.clone(),
        channel: transcript.channel.clone(),
        url: fetch::watch_url(&transcript.video_id, None),
        distribution: infogeom::frechet_mean(&points, None),
        duration: transcript.duration(),
        from_author_query: false,
    })
}

/// The human sentence behind a score. Pure string formatting over numbers the
/// caller can check for themselves.
fn match_reason(shared: &[usize], shape: f32, relevance: f32, from_author: bool) -> String {
    let origin = if from_author {
        " ; trouvé en cherchant un exposé d'un auteur cité par la vidéo"
    } else {
        ""
    };
    let topics = match shared.len() {
        0 => "aucun thème en commun".to_string(),
        1 => format!("1 thème en commun (#{})", shared[0]),
        n => format!(
            "{n} thèmes en commun (#{})",
            shared
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", #")
        ),
    };
    format!(
        "{topics}, couverture {:.0} %, forme {:.0} %{origin}.",
        relevance * 100.0,
        shape * 100.0
    )
}

// --------------------------------------------------------------------------- //
// Author-aware and playlist queries
// --------------------------------------------------------------------------- //

/// At most this many authors are turned into queries.
///
/// A lecture cites a dozen people; querying all of them floods the candidate
/// list with videos that share one footnote. Three is the number of names a
/// viewer would themselves look up after watching.
const MAX_AUTHORS: usize = 3;

/// Search strings aimed at **talks given by the people the video cites**.
///
/// Why this is worth a separate query path: if a lecture spends twenty minutes
/// on Amari's work, the most useful next video is very often Amari explaining it
/// himself — and no topical query will surface it, because a keyword search for
/// "information geometry Fisher metric" returns the same genre of lecture the
/// user is already watching. The citation list is the one place the video tells
/// us whose own words to go and find.
///
/// Only [`RefKind::AuthorYear`] references are mined. arXiv ids, DOIs and bare
/// URLs are deliberately left alone: resolving them to an author list means a
/// network round-trip per reference and a metadata API, and a wrong guess
/// ("arXiv 1609" is not a person) produces a query that quietly pollutes the
/// results. A [`RefKind::Book`] entry is a title, not an attribution, so it is
/// skipped too.
///
/// Queries per author: `"<author> lecture"`, `"<author> talk"`,
/// `"<author> seminar"` — the three words that actually appear in the titles of
/// recorded talks, in English because that is how such videos are titled whatever
/// the speaker's language — plus `"<author> <topic>"` to catch a talk titled
/// after its subject rather than its format.
pub fn author_terms(analysis: &VideoAnalysis) -> Vec<String> {
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for r in &analysis.references {
        if r.kind != crate::topics::RefKind::AuthorYear {
            continue;
        }
        if let Some(name) = surname(&r.raw) {
            *counts.entry(name).or_insert(0) += 1;
        }
    }
    if counts.is_empty() {
        return Vec::new();
    }

    // Most-cited first; the name itself breaks ties, so the query set is stable.
    let mut authors: Vec<(String, usize)> = counts.into_iter().collect();
    authors.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    authors.truncate(MAX_AUTHORS);

    // The subject to pair a name with: the topic the video spends most time on.
    let subject = analysis
        .topics
        .iter()
        .max_by(|a, b| a.share.total_cmp(&b.share).then_with(|| b.id.cmp(&a.id)))
        .map(|t| clip_words(&t.label, 4))
        .filter(|s| !s.is_empty());

    let mut out = Vec::new();
    for (author, _) in authors {
        for format in ["lecture", "talk", "seminar"] {
            out.push(format!("{author} {format}"));
        }
        if let Some(s) = &subject {
            out.push(clip_words(&format!("{author} {s}"), 6));
        }
    }
    dedup_queries(out)
}

/// The query set for "build me a playlist on this".
///
/// Broader than [`search_terms`] on purpose: a playlist is allowed to be
/// uneven, and the cost of a query that returns nothing is one wasted request,
/// while the cost of a missing query is a playlist that stops at four videos.
///
/// Composition, in this order — the order matters, because `per_query` truncates
/// each query's results and the earlier queries therefore get more of the list:
///
/// 1. the selected topics' labels, which are the user's actual subject;
/// 2. the user's own extra keywords, each alone and each anchored to the main
///    topic (a bare "stability" finds structural engineering; "stability
///    information geometry" does not);
/// 3. the author-talk queries from [`author_terms`];
/// 4. each topic's distinctive terms, three at a time — the widest net, last.
///
/// `topic_ids` empty means every topic. Unknown ids are ignored rather than
/// rejected: a playlist request is not the place to fail on a stale id.
pub fn playlist_terms(
    analysis: &VideoAnalysis,
    topic_ids: &[usize],
    extra_keywords: &[String],
) -> Vec<String> {
    let chosen: Vec<&crate::topics::Topic> = if topic_ids.is_empty() {
        analysis.topics.iter().collect()
    } else {
        topic_ids
            .iter()
            .filter_map(|id| analysis.topic(*id))
            .collect()
    };

    let mut out: Vec<String> = Vec::new();

    // 1. labels
    for t in &chosen {
        let label = clip_words(&t.label, 6);
        if !label.is_empty() {
            out.push(label);
        }
    }

    let anchor = chosen
        .first()
        .map(|t| clip_words(&t.label, 3))
        .filter(|s| !s.is_empty());

    // 2. the user's keywords, bare and anchored
    for kw in extra_keywords {
        let k = clip_words(kw, 6);
        if k.is_empty() {
            continue;
        }
        out.push(k.clone());
        if let Some(a) = &anchor {
            if !k.to_lowercase().contains(&a.to_lowercase()) {
                out.push(clip_words(&format!("{k} {a}"), 6));
            }
        }
    }

    // 3. author talks
    out.extend(author_terms(analysis));

    // 4. distinctive terms, three at a time
    for t in &chosen {
        for group in t.keywords.chunks(3) {
            let q = clip_words(&group.join(" "), 6);
            if !q.is_empty() {
                out.push(q);
            }
        }
    }

    if out.is_empty() {
        // Still better than nothing: the title is what a human would type.
        let fallback = clip_words(&analysis.title, 6);
        if !fallback.is_empty() {
            out.push(fallback);
        }
    }
    dedup_queries(out)
}

/// The surname to search for, out of an `author_year` reference.
///
/// `"Amari (1985)"` → `"Amari"`, `"Cover and Thomas, 2006"` → `"Cover"`,
/// `"Amari et al. 2016"` → `"Amari"`. Only the first name is kept: `"Cover and
/// Thomas talk"` is a query for a book, not for a person, and the first-listed
/// author is the one whose talks exist.
///
/// Returns `None` for anything that does not look like a surname — too short,
/// not capitalised, or a function word that the citation regex picked up at the
/// start of a sentence.
fn surname(raw: &str) -> Option<String> {
    let head = raw.split('(').next().unwrap_or(raw);
    let first = head
        .split_whitespace()
        .next()?
        .trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’');

    if first.chars().count() < 3 {
        return None;
    }
    // A citation is `Surname Year`; a surname is capitalised and alphabetic.
    if !first.chars().next()?.is_uppercase() {
        return None;
    }
    if !first
        .chars()
        .all(|c| c.is_alphabetic() || c == '-' || c == '\'' || c == '’')
    {
        return None;
    }
    // "Nous 2020", "Alors 1985": the regex in `topics` guards its own list, but
    // an LLM-enriched reference has not been through it.
    if crate::topics::is_stopword(&first.to_lowercase())
        || NON_AUTHORS.contains(&first.to_lowercase().as_str())
    {
        return None;
    }
    Some(first.to_string())
}

/// Words that pass the "capitalised, alphabetic, 3+ letters" test and are still
/// not people. Months are the common case: "Mars 2019" is a date.
const NON_AUTHORS: &[&str] = &[
    "janvier",
    "février",
    "fevrier",
    "mars",
    "avril",
    "juin",
    "juillet",
    "août",
    "aout",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
    "decembre",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "chapitre",
    "chapter",
    "figure",
    "table",
    "section",
    "theorem",
    "théorème",
    "theoreme",
    "lemme",
    "lemma",
    "page",
    "voir",
    "ainsi",
    "enfin",
    "ensuite",
    "aujourd'hui",
];

/// Keep the first `n` words. YouTube's relevance collapses on long queries:
/// every extra term is an extra AND-ish constraint, and a six-word query is
/// already specific enough to come back with something.
fn clip_words(s: &str, n: usize) -> String {
    let mut words: Vec<&str> = s
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .take(n)
        .collect();
    // Never end a search query on a dangling function word. Clipping
    // "…cours complet en Rust" at six words leaves "…cours complet en", which
    // is both uglier and a worse query than stopping one word earlier.
    while words.last().is_some_and(|w| {
        crate::topics::is_stopword(
            &w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase(),
        )
    }) {
        words.pop();
    }
    words.join(" ").trim().to_string()
}

/// Case-insensitive dedup, first occurrence wins, order preserved.
fn dedup_queries(queries: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    queries
        .into_iter()
        .filter(|q| !q.trim().is_empty())
        .filter(|q| seen.insert(q.to_lowercase()))
        .collect()
}

/// How to look for candidates.
#[derive(Debug, Clone)]
pub struct DiscoverConfig {
    /// Explicit candidates (ids or URLs). When non-empty, no search is done.
    pub candidates: Vec<String>,
    /// How many search results to consider per query.
    pub per_query: usize,
    /// How many queries to build from the target's terms.
    pub queries: usize,
    pub limit: usize,
    pub window: WindowConfig,
    pub fetch: FetchConfig,
    /// YouTube Data API key; without one, the public results page is parsed.
    pub api_key: Option<String>,
    /// Also search for *talks by the authors the video cites*, and issue those
    /// queries first (see [`author_terms`]).
    ///
    /// On by default, because it is the only path that finds a primary source
    /// rather than another video of the same genre, and because it costs at most
    /// a handful of extra queries. Set it to `false` to get exactly the
    /// pre-existing behaviour: topical queries from [`search_terms`] only.
    pub prefer_author_talks: bool,
}

impl Default for DiscoverConfig {
    fn default() -> Self {
        Self {
            candidates: Vec::new(),
            per_query: 8,
            queries: 3,
            limit: 10,
            window: WindowConfig::default(),
            fetch: FetchConfig::new(),
            api_key: std::env::var("YOUTUBE_API_KEY").ok(),
            prefer_author_talks: true,
        }
    }
}

/// Where one candidate comes from. The `bool` on `Id` records whether the id
/// came back from an author-talk query, which [`Match::reason`] reports.
enum Source {
    Id(String, bool),
    File(std::path::PathBuf),
}

impl Source {
    fn name(&self) -> String {
        match self {
            Source::Id(id, _) => id.clone(),
            Source::File(p) => p.display().to_string(),
        }
    }

    /// Did this candidate come from an author-talk query? (Named as a
    /// predicate rather than a `from_*` constructor — clippy is right that
    /// `from_` reads like one.)
    fn is_from_author_query(&self) -> bool {
        matches!(self, Source::Id(_, true))
    }
}

/// Search → fetch transcripts → project → rank.
///
/// Candidates whose transcript cannot be fetched are skipped with a log line
/// rather than failing the run: on a list of ten, two or three will always
/// have captions disabled.
pub fn discover(
    query: &Query,
    embedder: &mut dyn Embedder,
    config: &DiscoverConfig,
) -> Result<Vec<Match>> {
    // A candidate is either a local transcript file (offline evaluation, and
    // what the demo uses) or something with a video id in it.
    let candidates: Vec<Source> = if config.candidates.is_empty() {
        search_candidates(query, config)?
            .into_iter()
            .map(|(id, from_author)| Source::Id(id, from_author))
            .collect()
    } else {
        config
            .candidates
            .iter()
            .filter_map(|c| {
                let p = Path::new(c);
                if p.exists() {
                    Some(Source::File(p.to_path_buf()))
                } else {
                    fetch::video_id(c).ok().map(|id| Source::Id(id, false))
                }
            })
            .collect()
    };

    let mut profiles = Vec::new();
    for source in candidates {
        let loaded = match &source {
            Source::Id(id, _) => {
                if query.exclude.contains(id) {
                    continue;
                }
                fetch::fetch(id, &config.fetch)
            }
            Source::File(path) => fetch::load_file(path).map(|mut t| {
                if t.video_id.is_empty() {
                    t.video_id = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("local")
                        .to_string();
                }
                if t.title.is_empty() {
                    t.title = t.video_id.clone();
                }
                t
            }),
        };
        let name = source.name();
        let from_author = source.is_from_author_query();
        match loaded {
            Ok(t) => match profile(query, &t, embedder, &config.window) {
                Ok(mut p) => {
                    p.from_author_query = from_author;
                    profiles.push(p);
                }
                Err(e) => tracing::info!(video = %name, error = %e, "candidate not profilable"),
            },
            Err(e) => tracing::info!(video = %name, error = %e, "candidate transcript unavailable"),
        }
    }

    if profiles.is_empty() {
        return Err(VideoError::Degenerate(
            "no candidate had a usable transcript — pass --candidate <url> explicitly, \
             or install yt-dlp"
                .into(),
        ));
    }
    Ok(rank(query, &profiles, config.limit))
}

/// Build the search strings sent to YouTube from the target's own vocabulary.
pub fn search_terms(query: &Query, n: usize) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let terms: Vec<&String> = query
        .terms
        .iter()
        .filter(|t| seen.insert(t.to_lowercase()))
        .collect();
    if terms.is_empty() {
        return vec![query.label.clone()];
    }
    // Groups of three: one term is too broad, a whole topic list returns nothing.
    terms
        .chunks(3)
        .take(n.max(1))
        .map(|c| c.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" "))
        .collect()
}

/// The queries to issue, each flagged with whether it is an author-talk query.
///
/// Author queries go first when enabled: `per_query` caps each query's results,
/// so being first is what "prefer" means in practice — the primary sources head
/// the candidate list and the topical queries fill in behind them.
fn planned_queries(query: &Query, config: &DiscoverConfig) -> Vec<(String, bool)> {
    let mut plan: Vec<(String, bool)> = Vec::new();
    if config.prefer_author_talks {
        plan.extend(query.author_terms.iter().cloned().map(|q| (q, true)));
    }
    plan.extend(
        search_terms(query, config.queries)
            .into_iter()
            .map(|q| (q, false)),
    );
    plan
}

/// Search → ids, each tagged with the provenance of the query that found it.
///
/// First tag wins: a video returned by both an author query and a topical one is
/// reported as the author find, because that is the fact worth telling the user.
fn search_candidates(query: &Query, config: &DiscoverConfig) -> Result<Vec<(String, bool)>> {
    let mut ids: Vec<(String, bool)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (q, from_author) in planned_queries(query, config) {
        let found = match &config.api_key {
            Some(key) => search_api(&q, key, config.per_query)?,
            None => search_scrape(&q, config.per_query)?,
        };
        for id in found {
            if seen.insert(id.clone()) {
                ids.push((id, from_author));
            }
        }
    }
    Ok(ids)
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(20))
        .build()
}

fn search_api(q: &str, key: &str, n: usize) -> Result<Vec<String>> {
    let url = format!(
        "https://www.googleapis.com/youtube/v3/search?part=snippet&type=video&maxResults={}&q={}&key={}",
        n.min(50),
        urlencode(q),
        key
    );
    let resp = agent().get(&url).call().map_err(|e| VideoError::Http {
        what: "youtube search".into(),
        reason: e.to_string(),
    })?;
    let v: serde_json::Value = resp.into_json().map_err(|e| VideoError::Http {
        what: "youtube search".into(),
        reason: e.to_string(),
    })?;
    Ok(v["items"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|i| i["id"]["videoId"].as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default())
}

/// Pull video ids out of the public results page. Fragile by nature — YouTube
/// changes that payload freely — which is why the API path exists and why a
/// failure here is a normal, logged outcome rather than a panic.
fn search_scrape(q: &str, n: usize) -> Result<Vec<String>> {
    let url = format!(
        "https://www.youtube.com/results?search_query={}",
        urlencode(q)
    );
    let body = agent()
        .get(&url)
        .set("accept-language", "fr,en;q=0.8")
        .call()
        .map_err(|e| VideoError::Http {
            what: "youtube results".into(),
            reason: e.to_string(),
        })?
        .into_string()
        .map_err(|e| VideoError::Http {
            what: "youtube results".into(),
            reason: e.to_string(),
        })?;
    Ok(extract_video_ids(&body, n))
}

/// `"videoId":"XXXXXXXXXXX"` → ids, in page order, deduplicated.
pub fn extract_video_ids(body: &str, n: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let needle = "\"videoId\":\"";
    let mut rest = body;
    while let Some(i) = rest.find(needle) {
        let start = i + needle.len();
        let id: String = rest[start..].chars().take(11).collect();
        rest = &rest[start..];
        let ok = id.len() == 11
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if ok && seen.insert(id.clone()) {
            out.push(id);
            if out.len() >= n {
                break;
            }
        }
    }
    out
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;

    fn anchors(k: usize) -> Anchors {
        // Orthogonal anchors: anchor i is the i-th basis vector.
        Anchors {
            centroids: (0..k)
                .map(|i| {
                    let mut v = vec![0.0f32; k];
                    v[i] = 1.0;
                    v
                })
                .collect(),
            temperature: 0.15,
            background: -1.0, // tests want pure topic coordinates
        }
    }

    fn candidate(id: &str, d: Vec<f32>) -> Candidate {
        Candidate {
            video_id: id.into(),
            title: id.into(),
            channel: "c".into(),
            url: fetch::watch_url(id, None),
            distribution: d,
            duration: 600.0,
            from_author_query: false,
        }
    }

    fn query(d: Vec<f32>) -> Query {
        Query {
            label: "q".into(),
            anchors: anchors(d.len()),
            distribution: d,
            terms: vec!["fisher".into(), "rao".into(), "manifold".into()],
            author_terms: Vec::new(),
            exclude: vec!["self".into()],
        }
    }

    /// An analysis with a citation list, for the author/playlist paths.
    fn analysis_with_refs(refs: Vec<crate::topics::Reference>) -> VideoAnalysis {
        use crate::topics::Topic;
        VideoAnalysis {
            video_id: "v".into(),
            title: "Géométrie de l'information, cours complet en huit parties".into(),
            channel: String::new(),
            language: "fr".into(),
            duration: 100.0,
            url: String::new(),
            anchors: anchors(2),
            windows: vec![],
            points: vec![],
            semantic_speed: vec![],
            boundaries: vec![],
            segments: vec![],
            topics: vec![
                Topic {
                    id: 0,
                    label: "Métrique de Fisher".into(),
                    summary: String::new(),
                    keywords: vec!["fisher".into(), "rao".into(), "variété".into()],
                    share: 0.7,
                    segments: vec![],
                    best_entry: None,
                },
                Topic {
                    id: 1,
                    label: "Divergence de Bregman".into(),
                    summary: String::new(),
                    keywords: vec!["bregman".into(), "divergence".into(), "convexe".into()],
                    share: 0.3,
                    segments: vec![],
                    best_entry: None,
                },
            ],
            references: refs,
            signature: vec![0.6, 0.3, 0.1],
            background_share: 0.1,
            embedder: "hash".into(),
            llm_used: false,
            chapters: Vec::new(),
            name_repairs: Vec::new(),
            trajectory: None,
            boundary_agreement: None,
        }
    }

    fn reference(kind: crate::topics::RefKind, raw: &str) -> crate::topics::Reference {
        crate::topics::Reference {
            kind,
            raw: raw.into(),
            at: 10.0,
            timecode: "0:10".into(),
            url: None,
        }
    }

    // In every case below the LAST coordinate is the background, as
    // `Anchors::project` produces it.
    #[test]
    fn ranking_puts_the_closest_distribution_first() {
        let q = query(vec![0.7, 0.25, 0.05]);
        let cands = vec![
            candidate("far", vec![0.08, 0.90, 0.02]),
            candidate("near", vec![0.68, 0.27, 0.05]),
            candidate("mid", vec![0.45, 0.50, 0.05]),
        ];
        let r = rank(&q, &cands, 10);
        assert_eq!(r[0].video_id, "near", "{r:?}");
        assert_eq!(r[2].video_id, "far", "{r:?}");
        assert!(r[0].similarity > r[2].similarity);
        assert!(
            r.windows(2).all(|w| w[0].similarity >= w[1].similarity),
            "results must come back sorted: {r:?}"
        );
    }

    /// The case that motivated `relevance`: a candidate sitting at the same
    /// place on the simplex as the target, but mostly about something else.
    #[test]
    fn coverage_beats_shape_alone() {
        let q = query(vec![0.5, 0.45, 0.05]);
        let diffuse = candidate("diffuse", vec![0.25, 0.22, 0.53]);
        let focused = candidate("focused", vec![0.52, 0.43, 0.05]);
        let r = rank(&q, &[diffuse, focused], 10);
        assert_eq!(r[0].video_id, "focused", "{r:?}");
        // Their *shapes* are nearly identical — only coverage separates them.
        assert!(
            (r[0].shape - r[1].shape).abs() < 0.1,
            "shapes should be close: {r:?}"
        );
        assert!(r[1].relevance < 0.6 && r[0].relevance > 0.9, "{r:?}");
    }

    #[test]
    fn exclusions_and_dimension_mismatches_are_dropped() {
        let q = query(vec![0.5, 0.45, 0.05]);
        let cands = vec![
            candidate("self", vec![0.5, 0.45, 0.05]),
            candidate("wrongdim", vec![0.3, 0.3, 0.2, 0.2]),
            candidate("ok", vec![0.4, 0.55, 0.05]),
        ];
        let r = rank(&q, &cands, 10);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].video_id, "ok");
    }

    #[test]
    fn similarity_spans_the_whole_range() {
        let q = query(vec![1.0, 0.0, 0.0]);
        let r = rank(
            &q,
            &[
                candidate("same", vec![1.0, 0.0, 0.0]),
                candidate("disjoint", vec![0.0, 1.0, 0.0]),
                candidate("background", vec![0.0, 0.0, 1.0]),
            ],
            10,
        );
        assert_eq!(r[0].video_id, "same");
        assert!((r[0].similarity - 1.0).abs() < 1e-4, "{:?}", r[0]);
        // Disjoint topics: perfect relevance, zero shape.
        let disjoint = r.iter().find(|m| m.video_id == "disjoint").unwrap();
        assert!(disjoint.similarity < 1e-4, "{disjoint:?}");
        // Pure background: zero relevance, whatever the shape.
        let bg = r.iter().find(|m| m.video_id == "background").unwrap();
        assert!(bg.relevance < 1e-4 && bg.similarity < 1e-4, "{bg:?}");
    }

    #[test]
    fn shared_topics_name_the_overlap() {
        let q = query(vec![0.6, 0.3, 0.1]);
        let r = rank(&q, &[candidate("c", vec![0.5, 0.4, 0.1])], 1);
        assert_eq!(r[0].shared_topics[0], 0, "{:?}", r[0].shared_topics);
        assert!(
            r[0].shared_topics.iter().all(|t| *t < 2),
            "the background coordinate is not a topic: {:?}",
            r[0].shared_topics
        );
    }

    #[test]
    fn limit_is_honoured() {
        let q = query(vec![0.5, 0.45, 0.05]);
        let cands: Vec<Candidate> = (0..20)
            .map(|i| candidate(&format!("v{i:02}"), vec![0.5, 0.45, 0.05]))
            .collect();
        assert_eq!(rank(&q, &cands, 5).len(), 5);
    }

    #[test]
    fn ranking_is_stable_for_ties() {
        let q = query(vec![0.5, 0.45, 0.05]);
        let cands = vec![
            candidate("bbb", vec![0.5, 0.45, 0.05]),
            candidate("aaa", vec![0.5, 0.45, 0.05]),
        ];
        let r = rank(&q, &cands, 10);
        assert_eq!(r[0].video_id, "aaa", "ties must break deterministically");
    }

    #[test]
    fn text_query_lands_on_the_right_anchor() {
        // Anchors in the hashed embedder's own space: two planted vocabularies.
        let mut e = HashEmbedder::new(512);
        let fisher = e
            .embed("fisher rao metric statistical manifold geodesic information")
            .unwrap();
        let bread = e
            .embed("levain fermentation pain croûte four cuisson")
            .unwrap();
        let a = Anchors {
            centroids: vec![fisher, bread],
            temperature: 0.15,
            background: infogeom::default_background(),
        };
        let q = Query::from_text(
            "paper",
            "La métrique de Fisher Rao induit une géométrie riemannienne sur la variété \
             statistique, et la distance géodésique associée mesure l'information qui \
             sépare deux lois de probabilité dans ce cadre informationnel.",
            &a,
            &mut e,
        )
        .unwrap();
        assert!(
            q.distribution[0] > q.distribution[1],
            "{:?} should favour the Fisher anchor",
            q.distribution
        );
    }

    /// Regression: before the background component existed, a candidate that
    /// resembled *none* of the anchors got a near-uniform posterior, landed at
    /// the barycentre of the simplex and therefore scored as the closest match
    /// to a wide-ranging video. Unrelated must rank last.
    #[test]
    fn an_unrelated_candidate_ranks_last() {
        use crate::pipeline::{analyse, AnalysisConfig};
        use crate::topics::LlmClient;
        use crate::transcript::{Cue, Transcript};

        let relativity = "la relativité générale décrit la gravitation comme la courbure de \
                          l'espace-temps et les équations d'Einstein relient courbure et énergie";
        let quantum = "la gravitation quantique à boucles décrit l'espace par des réseaux de \
                       spin et l'aire devient un opérateur au spectre discret";
        let markets = "le carnet d'ordres agrège la liquidité et le spread mesure le coût \
                       d'exécution immédiat sur le marché";

        let build = |id: &str, blocks: &[&str]| {
            let mut cues = Vec::new();
            let mut t = 0.0f32;
            for b in blocks {
                for _ in 0..10 {
                    cues.push(Cue {
                        start: t,
                        duration: 6.0,
                        text: b.to_string(),
                    });
                    t += 6.0;
                }
            }
            Transcript {
                video_id: id.into(),
                title: id.into(),
                channel: String::new(),
                language: "fr".into(),
                cues,
                ..Default::default()
            }
        };

        let source = build("source", &[relativity, quantum]);
        let mut e = HashEmbedder::new(512);
        let a = analyse(
            &source,
            &mut e,
            "hash",
            &LlmClient::disabled(),
            &AnalysisConfig {
                topics: Some(2),
                window: crate::transcript::WindowConfig {
                    seconds: 30.0,
                    overlap: 0.0,
                    min_words: 5,
                },
                ..Default::default()
            },
        )
        .unwrap();

        let q = Query::from_video(&a);
        let cands: Vec<Candidate> = [
            ("related", vec![quantum, relativity]),
            ("unrelated", vec![markets]),
        ]
        .into_iter()
        .map(|(id, blocks)| {
            profile(
                &q,
                &build(id, &blocks),
                &mut e,
                &crate::transcript::WindowConfig {
                    seconds: 30.0,
                    overlap: 0.0,
                    min_words: 5,
                },
            )
            .unwrap()
        })
        .collect();

        let r = rank(&q, &cands, 10);
        assert_eq!(r.len(), 2);
        assert_eq!(
            r[0].video_id, "related",
            "off-topic candidate out-ranked the related one: {r:?}"
        );
        assert!(
            r[0].similarity > r[1].similarity + 0.3,
            "the two should be clearly separated: {r:?}"
        );
        // And the reason must be relevance, not shape: an unrelated candidate
        // can easily land at a similar *position* on the simplex, which is the
        // whole point of scoring coverage as well as shape.
        assert!(
            r[1].relevance < 0.7,
            "the off-topic video should sit mostly on the background: {:?}",
            r[1]
        );
        assert!(r[0].relevance > 0.9, "{:?}", r[0]);
    }

    #[test]
    fn search_terms_group_by_three() {
        let q = query(vec![0.5, 0.5]);
        let terms = search_terms(&q, 3);
        assert_eq!(terms, vec!["fisher rao manifold"]);
    }

    #[test]
    fn video_ids_are_extracted_from_a_results_payload() {
        let body = r#"junk{"videoId":"lba87kInOJA"} more {"videoId":"dQw4w9WgXcQ"}
                      {"videoId":"lba87kInOJA"} {"videoId":"tooshort"}"#;
        let ids = extract_video_ids(body, 10);
        assert_eq!(
            ids,
            vec!["lba87kInOJA", "dQw4w9WgXcQ"],
            "dedup or filter failed"
        );
        assert_eq!(extract_video_ids(body, 1).len(), 1, "limit ignored");
    }

    #[test]
    fn urlencode_escapes_what_matters() {
        assert_eq!(urlencode("fisher rao & co"), "fisher+rao+%26+co");
        assert_eq!(urlencode("géo"), "g%C3%A9o");
    }

    #[test]
    fn topic_subset_keeps_the_background_slot() {
        use crate::pipeline::VideoAnalysis;
        let a = VideoAnalysis {
            video_id: "v".into(),
            title: String::new(),
            channel: String::new(),
            language: "fr".into(),
            duration: 100.0,
            url: String::new(),
            anchors: anchors(3),
            windows: vec![],
            points: vec![],
            semantic_speed: vec![],
            boundaries: vec![],
            segments: vec![],
            topics: vec![],
            references: vec![],
            signature: vec![0.5, 0.3, 0.15, 0.05],
            background_share: 0.05,
            embedder: "hash".into(),
            llm_used: false,
            chapters: Vec::new(),
            name_repairs: Vec::new(),
            trajectory: None,
            boundary_agreement: None,
        };
        let q = Query::from_topics(&a, &[1]).unwrap();
        assert_eq!(
            q.distribution.len(),
            a.anchors.dim(),
            "a subset query must stay comparable with projected candidates"
        );
        assert!(
            *q.distribution.last().unwrap() < 1e-6,
            "{:?}",
            q.distribution
        );
        // And it must actually rank: same dimension as a projected candidate.
        let c = candidate("c", vec![0.1, 0.8, 0.05, 0.05]);
        assert_eq!(rank(&q, &[c], 5).len(), 1, "subset query matched nothing");
    }

    #[test]
    fn topic_subset_is_a_conditional_distribution() {
        use crate::pipeline::VideoAnalysis;
        let a = VideoAnalysis {
            video_id: "v".into(),
            title: String::new(),
            channel: String::new(),
            language: "fr".into(),
            duration: 100.0,
            url: String::new(),
            anchors: anchors(3),
            windows: vec![],
            points: vec![],
            semantic_speed: vec![],
            boundaries: vec![],
            segments: vec![],
            topics: vec![],
            references: vec![],
            signature: vec![0.5, 0.3, 0.15, 0.05],
            background_share: 0.05,
            embedder: "hash".into(),
            llm_used: false,
            chapters: Vec::new(),
            name_repairs: Vec::new(),
            trajectory: None,
            boundary_agreement: None,
        };
        let q = Query::from_topics(&a, &[1, 2]).unwrap();
        assert!(q.distribution[0] < 1e-6, "{:?}", q.distribution);
        assert!((q.distribution.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // 0.3 : 0.15 renormalised is 2/3 : 1/3.
        assert!(
            (q.distribution[1] - 2.0 / 3.0).abs() < 1e-3,
            "{:?}",
            q.distribution
        );
        assert!(Query::from_topics(&a, &[7]).is_err());
        assert!(Query::from_topics(&a, &[]).is_err());
    }

    // --------------------------------------------------------------------- //
    // Author-aware search
    // --------------------------------------------------------------------- //

    #[test]
    fn author_terms_prefer_talks_and_ignore_what_is_not_a_person() {
        use crate::topics::RefKind;
        let a = analysis_with_refs(vec![
            reference(RefKind::AuthorYear, "Amari (1985)"),
            reference(RefKind::AuthorYear, "Amari et al. (2016)"),
            reference(RefKind::AuthorYear, "Cover and Thomas, 2006"),
            // Not people, and must not become queries:
            reference(RefKind::ArXiv, "arXiv:1609.04747"),
            reference(RefKind::Doi, "doi:10.1088/1742-5468/ab3195"),
            reference(RefKind::Url, "https://arxiv.org/abs/1802.01396"),
            reference(RefKind::Book, "Methods of Information Geometry"),
            reference(RefKind::AuthorYear, "Nous (2020)"),
            reference(RefKind::AuthorYear, "Mars (2019)"),
            reference(RefKind::AuthorYear, "Li (1999)"),
        ]);
        let terms = author_terms(&a);

        assert!(terms.contains(&"Amari lecture".to_string()), "{terms:?}");
        assert!(terms.contains(&"Amari talk".to_string()), "{terms:?}");
        assert!(terms.contains(&"Amari seminar".to_string()), "{terms:?}");
        // Paired with the dominant topic, so a talk titled after its subject is
        // reachable too.
        assert!(
            terms
                .iter()
                .any(|t| t.starts_with("Amari ") && t.contains("Fisher")),
            "{terms:?}"
        );
        // Only the first-listed author of a multi-author citation.
        assert!(terms.contains(&"Cover lecture".to_string()), "{terms:?}");
        assert!(
            !terms.iter().any(|t| t.contains("Thomas")),
            "a book's second author is not a speaker: {terms:?}"
        );

        // Nothing non-human leaked.
        for bad in ["arXiv", "doi", "http", "Information", "Nous", "Mars", "Li "] {
            assert!(
                !terms.iter().any(|t| t.contains(bad)),
                "{bad:?} leaked into {terms:?}"
            );
        }
        // Most-cited first: Amari (2 citations) before Cover (1).
        assert!(
            terms.iter().position(|t| t.starts_with("Amari")).unwrap()
                < terms.iter().position(|t| t.starts_with("Cover")).unwrap(),
            "{terms:?}"
        );
        // At most MAX_AUTHORS names, and every query is short.
        assert!(terms.len() <= MAX_AUTHORS * 4, "{terms:?}");
        for t in &terms {
            assert!(t.split_whitespace().count() <= 6, "too long: {t:?}");
        }

        // No citations at all ⇒ no author queries, not a fabricated one.
        assert!(author_terms(&analysis_with_refs(vec![])).is_empty());
    }

    #[test]
    fn the_surname_extractor_is_conservative() {
        assert_eq!(surname("Amari (1985)").as_deref(), Some("Amari"));
        assert_eq!(surname("Cover and Thomas, 2006").as_deref(), Some("Cover"));
        assert_eq!(surname("Amari et al. 2016").as_deref(), Some("Amari"));
        assert_eq!(surname("Čencov (1982)").as_deref(), Some("Čencov"));
        assert_eq!(surname("Le Cam (1986)").as_deref(), None, "two letters");
        assert_eq!(surname("the (2020)"), None, "lowercase function word");
        assert_eq!(surname("Donc (2020)"), None, "capitalised stop-word");
        assert_eq!(surname("Chapitre (3)"), None);
        assert_eq!(surname("1985"), None);
        assert_eq!(surname(""), None);
    }

    #[test]
    fn playlist_terms_carry_the_users_own_keywords() {
        use crate::topics::RefKind;
        let a = analysis_with_refs(vec![reference(RefKind::AuthorYear, "Amari (1985)")]);
        let extra = vec!["stabilité numérique".to_string(), "".to_string()];
        let terms = playlist_terms(&a, &[], &extra);

        assert!(
            terms.contains(&"stabilité numérique".to_string()),
            "the user's keyword must survive verbatim: {terms:?}"
        );
        // …and anchored to the main topic, so it is not read out of context.
        assert!(
            terms
                .iter()
                .any(|t| t.contains("stabilité") && t.contains("Métrique")),
            "{terms:?}"
        );
        // Topic labels, distinctive terms and the author talks are all in.
        assert!(
            terms.contains(&"Métrique de Fisher".to_string()),
            "{terms:?}"
        );
        assert!(
            terms.contains(&"Divergence de Bregman".to_string()),
            "{terms:?}"
        );
        assert!(terms.iter().any(|t| t.contains("fisher rao")), "{terms:?}");
        assert!(terms.contains(&"Amari lecture".to_string()), "{terms:?}");

        // Deduplicated, never empty, never long-winded.
        let mut lower: Vec<String> = terms.iter().map(|t| t.to_lowercase()).collect();
        lower.sort();
        let before = lower.len();
        lower.dedup();
        assert_eq!(before, lower.len(), "duplicate queries: {terms:?}");
        for t in &terms {
            assert!(!t.trim().is_empty());
            assert!(t.split_whitespace().count() <= 6, "too long: {t:?}");
        }

        // A topic subset restricts the labels but keeps the authors.
        let subset = playlist_terms(&a, &[1], &[]);
        assert!(
            subset.contains(&"Divergence de Bregman".to_string()),
            "{subset:?}"
        );
        assert!(
            !subset.contains(&"Métrique de Fisher".to_string()),
            "{subset:?}"
        );
        assert!(subset.contains(&"Amari lecture".to_string()), "{subset:?}");

        // An unknown id is ignored, and an analysis with nothing to say about
        // itself still yields the title rather than an empty playlist.
        let mut bare = analysis_with_refs(vec![]);
        bare.topics.clear();
        let fallback = playlist_terms(&bare, &[42], &[]);
        assert_eq!(fallback, vec!["Géométrie de l'information, cours complet"]);
    }

    #[test]
    fn every_match_explains_itself() {
        let q = query(vec![0.6, 0.3, 0.1]);
        let mut from_author = candidate("author", vec![0.55, 0.35, 0.10]);
        from_author.from_author_query = true;
        let topical = candidate("topical", vec![0.50, 0.40, 0.10]);
        let background = candidate("background", vec![0.0, 0.0, 1.0]);

        let r = rank(&q, &[from_author, topical, background], 10);
        for m in &r {
            assert!(!m.reason.is_empty(), "{m:?}");
            assert!(m.reason.ends_with('.'), "one sentence: {}", m.reason);
            assert!(m.reason.contains("couverture"), "{}", m.reason);
        }

        let author = r.iter().find(|m| m.video_id == "author").unwrap();
        assert!(
            author.reason.contains("auteur cité"),
            "an author find must say so: {}",
            author.reason
        );
        assert!(
            author.reason.contains("2 thèmes en commun (#0, #1)"),
            "{}",
            author.reason
        );

        let topical = r.iter().find(|m| m.video_id == "topical").unwrap();
        assert!(
            !topical.reason.contains("auteur"),
            "a topical find must not claim an author origin: {}",
            topical.reason
        );

        let unrelated = r.iter().find(|m| m.video_id == "background").unwrap();
        assert!(
            unrelated.reason.starts_with("aucun thème en commun"),
            "{}",
            unrelated.reason
        );
        assert!(
            unrelated.reason.contains("couverture 0 %"),
            "{}",
            unrelated.reason
        );
    }

    #[test]
    fn author_queries_lead_the_plan_and_the_flag_restores_the_old_behaviour() {
        let mut q = query(vec![0.5, 0.45, 0.05]);
        q.author_terms = vec!["Amari lecture".into(), "Amari talk".into()];

        let on = planned_queries(&q, &DiscoverConfig::default());
        assert_eq!(
            on.first().map(|(s, a)| (s.as_str(), *a)),
            Some(("Amari lecture", true)),
            "{on:?}"
        );
        assert!(
            on.iter().any(|(s, a)| s == "fisher rao manifold" && !*a),
            "the topical queries must still be issued: {on:?}"
        );

        let off = planned_queries(
            &q,
            &DiscoverConfig {
                prefer_author_talks: false,
                ..DiscoverConfig::default()
            },
        );
        assert_eq!(
            off,
            vec![("fisher rao manifold".to_string(), false)],
            "with the flag off the plan is exactly what it was before"
        );
        assert!(
            DiscoverConfig::default().prefer_author_talks,
            "default is on"
        );
    }

    #[test]
    fn a_query_built_from_a_video_carries_its_authors() {
        use crate::topics::RefKind;
        let a = analysis_with_refs(vec![reference(RefKind::AuthorYear, "Amari (1985)")]);
        let q = Query::from_video(&a);
        assert!(
            q.author_terms.contains(&"Amari lecture".to_string()),
            "{q:?}"
        );
        // And a subset query keeps them: the authors are the video's, not the
        // topic's.
        let sub = Query::from_topics(&a, &[0]).unwrap();
        assert_eq!(sub.author_terms, q.author_terms);
        // Round-trips…
        let json = serde_json::to_string(&q).unwrap();
        let back: Query = serde_json::from_str(&json).unwrap();
        assert_eq!(back.author_terms, q.author_terms);
        // …and a payload written before the field existed still loads.
        let legacy = serde_json::json!({
            "label": "q",
            "anchors": q.anchors,
            "distribution": q.distribution,
            "terms": [],
            "exclude": [],
        });
        let old: Query = serde_json::from_value(legacy).unwrap();
        assert!(old.author_terms.is_empty());
    }
}
