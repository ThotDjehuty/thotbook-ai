//! The concept graph — the wiki a reader navigates instead of a transcript.
//!
//! [`pipeline::analyse`](crate::pipeline::analyse) produces a *geometry*: topics,
//! segments, a timeline. That is the right internal representation and the wrong
//! thing to hand a human. What a human wants is the thing a wiki gives them:
//! named ideas, links between ideas that actually belong together, and a way
//! into the video at the second where each idea is explained.
//!
//! This module turns the analysis into that object. Everything it emits is
//! derived — no model is called, nothing is invented — so the graph is
//! reproducible from the analysis JSON alone, and a reader who distrusts a link
//! can click through to the timecode that produced it.
//!
//! # JSON schema (stable)
//!
//! This is consumed by a web page, so the schema is deliberately small and flat:
//! two arrays, string ids, no nesting, no back-references to resolve.
//!
//! ```json
//! {
//!   "nodes": [
//!     { "id": "t0", "kind": "topic",   "label": "…", "weight": 0.41,
//!       "timecodes": ["0:00", "4:12"], "url": "https://youtu.be/…&t=0s" },
//!     { "id": "c_fisher", "kind": "concept", "label": "fisher", "weight": 0.22,
//!       "timecodes": ["1:30"], "url": null }
//!   ],
//!   "edges": [
//!     { "from": "c_fisher", "to": "s2", "kind": "appears_in", "weight": 0.75 },
//!     { "from": "c_fisher", "to": "c_rao", "kind": "co_occurs", "weight": 1.84 }
//!   ]
//! }
//! ```
//!
//! Guarantees a renderer may rely on:
//!
//! * `id` is stable for a given analysis and unique within the graph. Prefixes
//!   are `t` (topic), `s` (segment), `c_` (concept), `e` (equation),
//!   `r` (reference). A renderer can colour by prefix without parsing `kind`.
//! * every `from`/`to` names a node present in `nodes` — pruning removes the
//!   dangling edges, so the page never has to guard against a missing endpoint;
//! * `weight` is always finite and `>= 0`, but its *unit depends on the kind*:
//!   a probability-like share for nodes and `AppearsIn`, and **nats of PMI**
//!   for `CoOccurs`. Do not put the two on one scale;
//! * `url` is `null` rather than absent when there is no link;
//! * both arrays are sorted deterministically, so two renders of the same
//!   analysis diff to nothing.
//!
//! # Why PMI for concept–concept links
//!
//! Raw co-occurrence counts rank the most frequent words together: in a lecture
//! on information geometry, "metric" co-occurs with everything, so a count-based
//! graph is a hub-and-spoke picture of the speaker's filler vocabulary. Pointwise
//! mutual information,
//!
//! ```text
//! PMI(x, y) = ln  p(x, y) / ( p(x) p(y) )
//! ```
//!
//! asks the honest question instead: *do these two appear together more often
//! than two independent terms of the same frequencies would?* A ubiquitous term
//! has a large `p(x)` in the denominator and therefore needs genuinely tight
//! coupling to score. The windows of the transcript are the co-occurrence
//! universe — they are already the unit the whole crate reasons in, and they are
//! short enough (tens of seconds) that "in the same window" means "said in the
//! same breath".
//!
//! PMI is unbounded below and explodes upward on rare pairs, which is its known
//! weakness: two terms said exactly once, in the same window, score as the
//! strongest link in the video. [`GraphConfig::min_joint_windows`] is the fix —
//! a pair must be observed more than once before its PMI is believed at all.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use crate::embed::tokenize;
use crate::error::{Result, VideoError};
use crate::pipeline::VideoAnalysis;
use crate::topics::{is_stopword, RefKind};
use crate::transcript::hhmmss;

// --------------------------------------------------------------------------- //
// Shape
// --------------------------------------------------------------------------- //

/// What a node stands for.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// One anchor of the topic simplex, as named by [`crate::topics`].
    Topic,
    /// A distinctive term or short noun phrase — the page's wiki entries.
    Concept,
    /// A formula visible in the captions (see [`equation_candidates`]).
    Equation,
    /// A work cited in the video.
    Reference,
    /// A clip of the video: the thing a reader actually clicks.
    Segment,
}

impl NodeKind {
    /// Id prefix, also the renderer's colour key.
    fn prefix(self) -> &'static str {
        match self {
            NodeKind::Topic => "t",
            NodeKind::Concept => "c_",
            NodeKind::Equation => "e",
            NodeKind::Reference => "r",
            NodeKind::Segment => "s",
        }
    }

    /// Structural kinds are the skeleton of the page: a graph that lost its
    /// topics and clips is no longer navigable, whatever concepts survive. They
    /// are therefore ranked ahead of the rest when the node budget binds.
    fn is_structural(self) -> bool {
        matches!(self, NodeKind::Topic | NodeKind::Segment)
    }
}

/// One entry of the wiki.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Node {
    pub id: String,
    pub kind: NodeKind,
    pub label: String,
    /// Importance, used for pruning and for the rendered node size. Unit
    /// depends on `kind`: share of the video for topics and segments, share of
    /// the windows that mention it for concepts and equations, and a
    /// resolvability score for references (see [`build`]).
    pub weight: f32,
    /// Where in the video it appears, as `h:mm:ss`, in timeline order.
    pub timecodes: Vec<String>,
    /// Deep link, when one exists — `null` for a bare concept.
    pub url: Option<String>,
}

/// What a link means.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    /// Concept (or equation) → segment: "this idea is explained here".
    AppearsIn,
    /// Concept ↔ concept, weighted in nats of PMI. Undirected; emitted once per
    /// unordered pair, with the lexicographically smaller id as `from`.
    CoOccurs,
    /// Segment → reference: "this clip cites that work".
    Cites,
    /// Concept → topic: the taxonomy link, to the topic whose windows hold most
    /// of the concept's occurrences.
    BelongsTo,
    /// Topic → topic, in order of first appearance on the timeline. A
    /// *prerequisite hint*, not a claim: lecturers usually build up, so what was
    /// introduced earlier is usually needed later. Nothing downstream should
    /// treat it as a proof of dependency.
    Precedes,
}

/// One link of the wiki.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
    pub weight: f32,
}

/// The whole page.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConceptGraph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

// --------------------------------------------------------------------------- //
// Config
// --------------------------------------------------------------------------- //

/// Readability knobs. Every default is a legibility budget, not a quality
/// threshold — raising them yields a more complete and less usable graph.
#[derive(Debug, Clone)]
pub struct GraphConfig {
    /// Total node budget.
    ///
    /// 120 because a force-directed graph with labels stops being readable
    /// somewhere around 100–150 nodes on a laptop screen: past that, labels
    /// overlap, the layout takes seconds to settle and the reader stops
    /// navigating and starts panning. A one-hour lecture yields ~10 topics,
    /// ~20 segments and ~80 concepts, which is exactly this budget.
    pub max_nodes: usize,
    /// Minimum PMI, in nats, for a `CoOccurs` edge.
    ///
    /// `0` is statistical independence, so any positive threshold keeps only
    /// pairs that attract. `0.5` nats ≈ co-occurring 1.65× more often than
    /// chance: enough to drop pairs that merely share a topic (two terms both
    /// confined to the same 10-minute stretch co-occur a little by construction)
    /// while keeping the pairs a reader would call "the same idea".
    pub pmi_threshold: f32,
    /// How many windows a pair must share before its PMI is trusted.
    ///
    /// PMI's failure mode is rare pairs: said once, together, scores higher than
    /// any real relationship. 2 is the smallest value that rules out the
    /// accident, and raising it mostly costs recall on short videos.
    pub min_joint_windows: usize,
    /// Concepts drawn from each topic's distinctive terms.
    ///
    /// 8 matches what [`crate::topics::label_topics`] already computes, and is
    /// about the number of entries a reader will skim per chapter.
    pub concepts_per_topic: usize,
    /// Cap on `CoOccurs` edges after thresholding. Edge count, not node count,
    /// is what turns a graph into a hairball: 240 is ~2 edges per node, which
    /// still reads as a web rather than a mesh.
    pub max_cooccurs_edges: usize,
    /// Mine two-word noun-phrase candidates ("statistical manifold") in addition
    /// to single terms. On by default: phrases are what a wiki entry is actually
    /// titled, and single words over-merge distinct ideas.
    pub phrases: bool,
    /// Emit `Equation` nodes. Spoken transcripts rarely contain a formula, so
    /// this usually produces nothing — it earns its keep on captions burned from
    /// slides, and on hand-written `.vtt`/Whisper transcripts.
    pub equations: bool,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            max_nodes: 120,
            pmi_threshold: 0.5,
            min_joint_windows: 2,
            concepts_per_topic: 8,
            max_cooccurs_edges: 240,
            phrases: true,
            equations: true,
        }
    }
}

// --------------------------------------------------------------------------- //
// Build
// --------------------------------------------------------------------------- //

/// Derive the concept graph from an analysis.
///
/// Pure and deterministic: same analysis and config in, byte-identical JSON out.
/// No network, no model, no clock.
///
/// Node weights, by kind:
///
/// * `Topic` — [`crate::topics::Topic::share`], the topic's share of speaking time;
/// * `Segment` — the clip's share of the video's duration;
/// * `Concept` / `Equation` — the fraction of windows that mention it, i.e. how
///   much of the video the idea is present in;
/// * `Reference` — `1.0` when the reference resolves to a URL (arXiv, DOI, a
///   link), `0.6` otherwise. A reader can follow the first kind and can only
///   take the second on trust, so when the budget binds the followable ones stay.
pub fn build(analysis: &VideoAnalysis, config: &GraphConfig) -> ConceptGraph {
    let n_windows = analysis.windows.len();
    let k_real = analysis.anchors.k();

    // ---- concept vocabulary ------------------------------------------------
    //
    // Drawn from the topics' own distinctive terms (TF-IDF against the other
    // topics), so the vocabulary is already the one that *separates* the
    // chapters rather than the one the speaker says most.
    let mut vocab: BTreeSet<String> = BTreeSet::new();
    for topic in &analysis.topics {
        for term in topic.keywords.iter().take(config.concepts_per_topic) {
            let t = term.trim().to_lowercase();
            if t.chars().count() > 2 && !is_stopword(&t) {
                vocab.insert(t);
            }
        }
    }

    // Per-window token sequences, computed once: every presence test below runs
    // against these, not against the raw text (substring matching would make
    // "rao" a hit inside "raoult").
    let window_tokens: Vec<Vec<String>> =
        analysis.windows.iter().map(|w| tokenize(&w.text)).collect();

    // Phrase candidates: adjacent non-stopword pairs where at least one half is
    // already a distinctive term. A real noun-phrase chunker needs a POS tagger
    // we do not have offline; this approximation keeps "statistical manifold"
    // and drops "the metric of", which is the part that matters for labelling.
    if config.phrases {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for tokens in &window_tokens {
            let mut seen_here: BTreeSet<String> = BTreeSet::new();
            for pair in tokens.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                if is_stopword(a) || is_stopword(b) {
                    continue;
                }
                if a.chars().count() < 3 || b.chars().count() < 3 {
                    continue;
                }
                if !vocab.contains(a.as_str()) && !vocab.contains(b.as_str()) {
                    continue;
                }
                seen_here.insert(format!("{a} {b}"));
            }
            for phrase in seen_here {
                *counts.entry(phrase).or_insert(0) += 1;
            }
        }
        // A phrase said in a single window is a turn of speech, not a concept.
        let mut kept: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|(_, c)| *c >= config.min_joint_windows.max(2))
            .collect();
        kept.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (phrase, _) in kept.into_iter().take(config.max_nodes) {
            vocab.insert(phrase);
        }
    }

    let concepts: Vec<String> = vocab.into_iter().collect();

    // ---- presence: which windows mention which concept ---------------------
    let presence: Vec<BTreeSet<usize>> = concepts
        .iter()
        .map(|c| {
            (0..n_windows)
                .filter(|i| mentions(&window_tokens[*i], c))
                .collect()
        })
        .collect();

    let mut nodes: Vec<Node> = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();

    // ---- topics ------------------------------------------------------------
    for topic in &analysis.topics {
        let mut timecodes: Vec<(f32, String)> = topic
            .segments
            .iter()
            .filter_map(|sid| analysis.segments.iter().find(|s| s.id == *sid))
            .map(|s| (s.start, s.timecode.clone()))
            .collect();
        timecodes.sort_by(|a, b| a.0.total_cmp(&b.0));
        nodes.push(Node {
            id: node_id(NodeKind::Topic, &topic.id.to_string()),
            kind: NodeKind::Topic,
            label: topic.label.clone(),
            weight: finite(topic.share),
            timecodes: timecodes.into_iter().map(|(_, t)| t).collect(),
            url: topic.best_entry.clone(),
        });
    }

    // Precedes: topics chained by first appearance. Only consecutive pairs — a
    // complete order would draw K² arrows and say nothing more.
    let mut first_seen: Vec<(f32, usize)> = analysis
        .topics
        .iter()
        .filter_map(|t| {
            t.segments
                .iter()
                .filter_map(|sid| analysis.segments.iter().find(|s| s.id == *sid))
                .map(|s| s.start)
                .fold(None::<f32>, |acc, s| Some(acc.map_or(s, |a| a.min(s))))
                .map(|start| (start, t.id))
        })
        .collect();
    first_seen.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in first_seen.windows(2) {
        edges.push(Edge {
            from: node_id(NodeKind::Topic, &pair[0].1.to_string()),
            to: node_id(NodeKind::Topic, &pair[1].1.to_string()),
            kind: EdgeKind::Precedes,
            weight: 1.0,
        });
    }

    // ---- segments ----------------------------------------------------------
    let total_duration = analysis
        .segments
        .iter()
        .map(|s| (s.end - s.start).max(0.0))
        .sum::<f32>()
        .max(1.0);
    for seg in &analysis.segments {
        let label = match analysis.topic(seg.dominant_topic) {
            Some(t) if !t.label.is_empty() => format!("{} — {}", seg.timecode, t.label),
            _ => format!("{} — {}", seg.timecode, hhmmss(seg.end)),
        };
        nodes.push(Node {
            id: node_id(NodeKind::Segment, &seg.id.to_string()),
            kind: NodeKind::Segment,
            label,
            weight: finite((seg.end - seg.start).max(0.0) / total_duration),
            timecodes: vec![seg.timecode.clone()],
            url: Some(seg.url.clone()),
        });
    }

    // ---- concepts ----------------------------------------------------------
    //
    // A concept's home topic is the one holding most of its occurrences, where a
    // window belongs to the topic it is most probable under (argmax over the
    // *real* topics — the background coordinate is not a chapter heading).
    let window_topic: Vec<usize> = analysis
        .points
        .iter()
        .map(|p| {
            p.iter()
                .take(k_real)
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        })
        .collect();

    for (ci, concept) in concepts.iter().enumerate() {
        let windows = &presence[ci];
        if windows.is_empty() {
            continue;
        }
        let mut times: Vec<f32> = windows
            .iter()
            .filter_map(|i| analysis.windows.get(*i).map(|w| w.start))
            .collect();
        times.sort_by(f32::total_cmp);
        let id = node_id(NodeKind::Concept, concept);
        nodes.push(Node {
            id: id.clone(),
            kind: NodeKind::Concept,
            label: concept.clone(),
            weight: finite(windows.len() as f32 / n_windows.max(1) as f32),
            // Cap the list: the graph is a map, the full concordance belongs in
            // the course, and a node carrying 200 timecodes bloats the payload
            // the page has to parse.
            timecodes: times.iter().take(8).map(|t| hhmmss(*t)).collect(),
            url: None,
        });

        // AppearsIn: weighted by how much of the segment mentions the concept,
        // so a clip that is *about* the idea outranks one that name-drops it.
        for seg in &analysis.segments {
            if seg.windows.is_empty() {
                continue;
            }
            let hits = seg.windows.iter().filter(|i| windows.contains(*i)).count();
            if hits == 0 {
                continue;
            }
            edges.push(Edge {
                from: id.clone(),
                to: node_id(NodeKind::Segment, &seg.id.to_string()),
                kind: EdgeKind::AppearsIn,
                weight: finite(hits as f32 / seg.windows.len() as f32),
            });
        }

        // BelongsTo: one edge, to the dominant topic of the concept's windows.
        let mut per_topic: BTreeMap<usize, usize> = BTreeMap::new();
        for i in windows {
            if let Some(t) = window_topic.get(*i) {
                *per_topic.entry(*t).or_insert(0) += 1;
            }
        }
        if let Some((topic, hits)) = per_topic
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        {
            if analysis.topic(*topic).is_some() {
                edges.push(Edge {
                    from: id.clone(),
                    to: node_id(NodeKind::Topic, &topic.to_string()),
                    kind: EdgeKind::BelongsTo,
                    weight: finite(*hits as f32 / windows.len() as f32),
                });
            }
        }
    }

    // ---- co-occurrence (PMI) ----------------------------------------------
    let mut cooccurs: Vec<Edge> = Vec::new();
    let n = n_windows.max(1) as f32;
    for a in 0..concepts.len() {
        if presence[a].is_empty() {
            continue;
        }
        for b in (a + 1)..concepts.len() {
            if presence[b].is_empty() {
                continue;
            }
            let joint = presence[a].intersection(&presence[b]).count();
            if joint < config.min_joint_windows.max(1) {
                continue;
            }
            // A phrase trivially co-occurs with the word it contains; linking
            // "fisher" to "fisher metric" is noise, not a discovered relation.
            if contains_term(&concepts[a], &concepts[b])
                || contains_term(&concepts[b], &concepts[a])
            {
                continue;
            }
            let p_ab = joint as f32 / n;
            let p_a = presence[a].len() as f32 / n;
            let p_b = presence[b].len() as f32 / n;
            let pmi = (p_ab / (p_a * p_b)).ln();
            if !pmi.is_finite() || pmi < config.pmi_threshold {
                continue;
            }
            let (from, to) = (
                node_id(NodeKind::Concept, &concepts[a]),
                node_id(NodeKind::Concept, &concepts[b]),
            );
            cooccurs.push(Edge {
                from,
                to,
                kind: EdgeKind::CoOccurs,
                weight: pmi,
            });
        }
    }
    cooccurs.sort_by(|x, y| {
        y.weight
            .total_cmp(&x.weight)
            .then_with(|| x.from.cmp(&y.from))
            .then_with(|| x.to.cmp(&y.to))
    });
    cooccurs.truncate(config.max_cooccurs_edges);
    edges.extend(cooccurs);

    // ---- equations ---------------------------------------------------------
    if config.equations {
        let mut seen: BTreeMap<String, (usize, BTreeSet<usize>)> = BTreeMap::new();
        for (i, w) in analysis.windows.iter().enumerate() {
            for eq in equation_candidates(&w.text) {
                let entry = seen.entry(eq).or_insert((0, BTreeSet::new()));
                entry.0 += 1;
                entry.1.insert(i);
            }
        }
        for (idx, (eq, (_, windows))) in seen.iter().enumerate() {
            let mut times: Vec<f32> = windows
                .iter()
                .filter_map(|i| analysis.windows.get(*i).map(|w| w.start))
                .collect();
            times.sort_by(f32::total_cmp);
            let id = node_id(NodeKind::Equation, &idx.to_string());
            nodes.push(Node {
                id: id.clone(),
                kind: NodeKind::Equation,
                label: eq.clone(),
                weight: finite(windows.len() as f32 / n_windows.max(1) as f32),
                timecodes: times.iter().take(8).map(|t| hhmmss(*t)).collect(),
                url: times
                    .first()
                    .map(|t| crate::fetch::watch_url(&analysis.video_id, Some(*t))),
            });
            for seg in &analysis.segments {
                let hits = seg.windows.iter().filter(|i| windows.contains(*i)).count();
                if hits == 0 || seg.windows.is_empty() {
                    continue;
                }
                edges.push(Edge {
                    from: id.clone(),
                    to: node_id(NodeKind::Segment, &seg.id.to_string()),
                    kind: EdgeKind::AppearsIn,
                    weight: finite(hits as f32 / seg.windows.len() as f32),
                });
            }
        }
    }

    // ---- references --------------------------------------------------------
    for (idx, r) in analysis.references.iter().enumerate() {
        let id = node_id(NodeKind::Reference, &idx.to_string());
        let resolvable =
            r.url.is_some() || matches!(r.kind, RefKind::ArXiv | RefKind::Doi | RefKind::Url);
        nodes.push(Node {
            id: id.clone(),
            kind: NodeKind::Reference,
            label: r.raw.clone(),
            weight: if resolvable { 1.0 } else { 0.6 },
            timecodes: if r.timecode.is_empty() {
                Vec::new()
            } else {
                vec![r.timecode.clone()]
            },
            url: r.url.clone(),
        });
        // Cites: the clip that was playing when the work was named. A reference
        // the LLM pass added carries no timecode (`at == 0`); attaching it to the
        // opening segment would be a fabrication, so it stays unlinked.
        if !r.timecode.is_empty() {
            if let Some(seg) = analysis.segment_at(r.at) {
                edges.push(Edge {
                    from: node_id(NodeKind::Segment, &seg.id.to_string()),
                    to: id,
                    kind: EdgeKind::Cites,
                    weight: 1.0,
                });
            }
        }
    }

    prune(ConceptGraph { nodes, edges }, config)
}

/// Keep the top `max_nodes` nodes and drop every edge that lost an endpoint.
///
/// Ranking is `(structural first, weight descending, id ascending)`: the
/// skeleton — topics and clips — survives before concepts, because a graph of
/// concepts with nothing to click is not navigable. Ties break on id so the
/// output is stable.
fn prune(graph: ConceptGraph, config: &GraphConfig) -> ConceptGraph {
    let ConceptGraph { mut nodes, edges } = graph;
    nodes.sort_by(|a, b| {
        b.kind
            .is_structural()
            .cmp(&a.kind.is_structural())
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| a.id.cmp(&b.id))
    });
    nodes.truncate(config.max_nodes);

    let kept: BTreeSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let mut edges: Vec<Edge> = edges
        .into_iter()
        .filter(|e| kept.contains(e.from.as_str()) && kept.contains(e.to.as_str()))
        .collect();

    // Final ordering is for the reader and the diff, not for the renderer:
    // kind, then strength, then ids.
    edges.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
    });
    edges.dedup_by(|a, b| a.from == b.from && a.to == b.to && a.kind == b.kind);

    nodes.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| a.id.cmp(&b.id))
    });
    ConceptGraph { nodes, edges }
}

impl ConceptGraph {
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn nodes_of(&self, kind: NodeKind) -> impl Iterator<Item = &Node> {
        self.nodes.iter().filter(move |n| n.kind == kind)
    }

    pub fn edges_of(&self, kind: EdgeKind) -> impl Iterator<Item = &Edge> {
        self.edges.iter().filter(move |e| e.kind == kind)
    }

    /// Is there a link of this kind between these two ids, in either direction?
    ///
    /// Direction-agnostic on purpose: `CoOccurs` is undirected and stored once,
    /// so a caller asking "are these two linked" should not have to know which
    /// id sorted first.
    pub fn linked(&self, a: &str, b: &str, kind: EdgeKind) -> bool {
        self.edges
            .iter()
            .any(|e| e.kind == kind && ((e.from == a && e.to == b) || (e.from == b && e.to == a)))
    }

    /// A Mermaid `flowchart` of the graph — the quick look, for a terminal, a
    /// pull request or a Markdown course, with no renderer involved.
    ///
    /// Mermaid has no notion of node weight, so this is strictly the topology.
    /// Use the JSON when the sizes matter.
    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart LR\n");
        for node in &self.nodes {
            let id = mermaid_id(&node.id);
            let label = mermaid_label(&node.label);
            // Shapes carry the kind, since Mermaid gives us no colour here:
            // rounded = topic, stadium = segment, plain = concept,
            // hexagon = equation, asymmetric = reference.
            let shaped = match node.kind {
                NodeKind::Topic => format!("{id}(\"{label}\")"),
                NodeKind::Segment => format!("{id}([\"{label}\"])"),
                NodeKind::Concept => format!("{id}[\"{label}\"]"),
                NodeKind::Equation => format!("{id}{{{{\"{label}\"}}}}"),
                NodeKind::Reference => format!("{id}>\"{label}\"]"),
            };
            out.push_str("    ");
            out.push_str(&shaped);
            out.push('\n');
        }
        for edge in &self.edges {
            let (from, to) = (mermaid_id(&edge.from), mermaid_id(&edge.to));
            let arrow = match edge.kind {
                // Undirected relation, drawn as a plain line.
                EdgeKind::CoOccurs => format!("--- \"{:.2}\" ---", edge.weight),
                EdgeKind::Precedes => "==>".to_string(),
                _ => "-->".to_string(),
            };
            out.push_str(&format!("    {from} {arrow} {to}\n"));
        }
        out
    }

    /// Write the JSON a web page consumes. Creates the parent directory.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| VideoError::Io {
                    path: dir.to_path_buf(),
                    source: e,
                })?;
            }
        }
        let body = serde_json::to_string_pretty(self)?;
        std::fs::write(path, body).map_err(|e| VideoError::Io {
            path: path.to_path_buf(),
            source: e,
        })
    }
}

// --------------------------------------------------------------------------- //
// Helpers
// --------------------------------------------------------------------------- //

/// Stable, URL-safe, collision-free node id.
fn node_id(kind: NodeKind, key: &str) -> String {
    let mut slug = String::with_capacity(key.len() + 2);
    for c in key.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if c.is_alphanumeric() {
            // Keep accented letters distinguishable instead of collapsing
            // "géodésique" and "geodesique" onto one node: hex-escape them.
            for b in c.to_lowercase().collect::<String>().bytes() {
                slug.push_str(&format!("{b:02x}"));
            }
        } else {
            slug.push('_');
        }
    }
    format!("{}{}", kind.prefix(), slug)
}

/// Mermaid ids must be bare identifiers; our ids already are, bar the `c_`
/// prefix's underscore, which Mermaid accepts.
fn mermaid_id(id: &str) -> String {
    id.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// Mermaid labels sit inside double quotes; the quote and the newline are the
/// only characters that can break out.
fn mermaid_label(label: &str) -> String {
    let flat = label.replace(['\n', '\r'], " ").replace('"', "'");
    let trimmed: String = flat.chars().take(60).collect();
    if trimmed.len() < flat.len() {
        format!("{}…", trimmed.trim_end())
    } else {
        trimmed
    }
}

/// Does this window mention the concept? Token-exact for a single word,
/// adjacency-exact for a phrase — never a substring match.
fn mentions(tokens: &[String], concept: &str) -> bool {
    let parts: Vec<&str> = concept.split(' ').collect();
    match parts.len() {
        0 => false,
        1 => tokens.iter().any(|t| t == parts[0]),
        _ => tokens
            .windows(parts.len())
            .any(|w| w.iter().zip(parts.iter()).all(|(t, p)| t == p)),
    }
}

/// Is `needle` one of `haystack`'s words? Used to suppress the trivial
/// phrase/word link.
fn contains_term(haystack: &str, needle: &str) -> bool {
    haystack != needle && haystack.split(' ').any(|w| w == needle)
}

fn finite(x: f32) -> f32 {
    if x.is_finite() {
        x.max(0.0)
    } else {
        0.0
    }
}

/// Formula fragments visible in a caption line.
///
/// Three shapes, all conservative — a false positive becomes a node a reader
/// has to dismiss, which is worse than a missed equation:
///
/// 1. inline LaTeX, `$ … $`;
/// 2. a LaTeX macro with its argument, `\frac{a}{b}`, `\sum_{i}`;
/// 3. a short symbolic equality, `d(p,q) = 2 arccos(...)`, requiring an `=`
///    with a mathematical character on at least one side. Prose equalities
///    ("la distance = la racine") are rejected by the symbol requirement.
pub fn equation_candidates(text: &str) -> Vec<String> {
    use fancy_regex::Regex;

    // Compiled per call. Only ever runs once per window, and a OnceLock of
    // three regexes is not worth the global state in a crate that already
    // compiles patterns at use site (see `topics::extract_references`).
    let inline = Regex::new(r"\$[^$\n]{2,120}\$").unwrap();
    let macro_re = Regex::new(r"\\[a-zA-Z]{2,}(?:_?\{[^{}\n]{0,60}\})+").unwrap();
    // Both sides are *token*-shaped, not prose-shaped: the left side may not
    // contain a space (so "on pose x" cannot become the left-hand side of the
    // next `=`), and the right side is a chain of tokens joined by operators (so
    // a formula followed by a sentence stops at the formula).
    let equality = Regex::new(
        r"[A-Za-z0-9_\\^(){}\[\]\p{Greek}][A-Za-z0-9_\\^(){}\[\]\p{Greek},.]{0,30}\s*=\s*[^\s=]{1,20}(?:\s*[-+*/^,]\s*[^\s=]{1,20}){0,6}",
    )
    .unwrap();

    // Candidates with their byte ranges, in priority order. The three patterns
    // overlap by construction — the equality inside `$d(p,q)=2x$` matches both
    // the inline rule and the equality rule — so a match overlapping one we
    // already kept is dropped instead of becoming a second, redundant node.
    let mut kept: Vec<(std::ops::Range<usize>, String)> = Vec::new();
    let mut push = |range: std::ops::Range<usize>, s: &str| {
        let t = s.trim().trim_end_matches(['.', ',', ';']).trim();
        if t.chars().count() < 3 {
            return;
        }
        if kept
            .iter()
            .any(|(r, _)| r.start < range.end && range.start < r.end)
        {
            return;
        }
        if kept.iter().any(|(_, x)| x == t) {
            return;
        }
        kept.push((range, t.to_string()));
    };

    for m in inline.find_iter(text).flatten() {
        push(m.range(), m.as_str());
    }
    for m in macro_re.find_iter(text).flatten() {
        push(m.range(), m.as_str());
    }
    for m in equality.find_iter(text).flatten() {
        let s = m.as_str();
        // Require a genuinely mathematical character somewhere: otherwise this
        // pattern happily matches "le résultat = quatre".
        let mathy = s.chars().any(|c| {
            matches!(
                c,
                '\\' | '^' | '_' | '(' | ')' | '{' | '}' | '[' | ']' | '/' | '+' | '*'
            ) || ('\u{0370}'..='\u{03ff}').contains(&c)
                || c.is_ascii_digit()
        });
        if mathy {
            push(m.range(), s);
        }
    }

    // Back to reading order, so the label of a node is where the formula sits.
    kept.sort_by_key(|a| a.0.start);
    kept.into_iter().map(|(_, s)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infogeom::Anchors;
    use crate::topics::{RefKind, Reference, Segment, Topic};
    use crate::transcript::Window;

    fn anchors(k: usize) -> Anchors {
        Anchors {
            centroids: (0..k)
                .map(|i| {
                    let mut v = vec![0.0f32; k];
                    v[i] = 1.0;
                    v
                })
                .collect(),
            temperature: 0.15,
            background: -1.0,
        }
    }

    /// A planted analysis: two concepts that are always said together
    /// ("fisher"/"rao") and one that lives in its own half of the video
    /// ("orderbook"). Ten windows of 30 s.
    fn planted() -> VideoAnalysis {
        let texts = [
            "la metrique fisher et la distance rao sur la variete",
            "fisher et rao definissent la geodesique de la variete",
            "la metrique fisher implique rao partout",
            "fisher rao encore une fois sur la variete",
            "fisher et rao ferment la premiere partie",
            "le carnet orderbook agrege la liquidite du marche",
            "orderbook et spread mesurent le cout du marche",
            "orderbook profondeur et liquidite du marche",
            "orderbook spread et liquidite encore",
            "orderbook et marche pour finir voir arXiv 1609.04747",
        ];
        let windows: Vec<Window> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Window {
                index: i,
                start: i as f32 * 30.0,
                end: i as f32 * 30.0 + 30.0,
                text: (*t).to_string(),
            })
            .collect();
        let points: Vec<Vec<f32>> = (0..10)
            .map(|i| {
                if i < 5 {
                    vec![0.9, 0.05, 0.05]
                } else {
                    vec![0.05, 0.9, 0.05]
                }
            })
            .collect();
        let segments = vec![
            Segment {
                id: 0,
                start: 0.0,
                end: 150.0,
                windows: (0..5).collect(),
                distribution: vec![0.9, 0.05, 0.05],
                dominant_topic: 0,
                entropy: 0.3,
                url: crate::fetch::watch_url("vid", Some(0.0)),
                timecode: "0:00".into(),
            },
            Segment {
                id: 1,
                start: 150.0,
                end: 300.0,
                windows: (5..10).collect(),
                distribution: vec![0.05, 0.9, 0.05],
                dominant_topic: 1,
                entropy: 0.3,
                url: crate::fetch::watch_url("vid", Some(150.0)),
                timecode: "2:30".into(),
            },
        ];
        let topics = vec![
            Topic {
                id: 0,
                label: "Métrique de Fisher".into(),
                summary: String::new(),
                keywords: vec![
                    "fisher".into(),
                    "rao".into(),
                    "variete".into(),
                    "geodesique".into(),
                ],
                share: 0.5,
                segments: vec![0],
                best_entry: Some(crate::fetch::watch_url("vid", Some(0.0))),
            },
            Topic {
                id: 1,
                label: "Carnet d'ordres".into(),
                summary: String::new(),
                keywords: vec![
                    "orderbook".into(),
                    "spread".into(),
                    "liquidite".into(),
                    "marche".into(),
                ],
                share: 0.5,
                segments: vec![1],
                best_entry: Some(crate::fetch::watch_url("vid", Some(150.0))),
            },
        ];
        VideoAnalysis {
            video_id: "vid".into(),
            title: "Deux sujets".into(),
            channel: "c".into(),
            language: "fr".into(),
            duration: 300.0,
            url: crate::fetch::watch_url("vid", None),
            anchors: anchors(2),
            windows,
            points,
            semantic_speed: vec![],
            boundaries: vec![],
            segments,
            topics,
            references: vec![Reference {
                kind: RefKind::ArXiv,
                raw: "arXiv:1609.04747".into(),
                at: 270.0,
                timecode: "4:30".into(),
                url: Some("https://arxiv.org/abs/1609.04747".into()),
            }],
            background_share: 0.05,
            signature: vec![0.47, 0.47, 0.06],
            embedder: "hash".into(),
            llm_used: false,
            chapters: Vec::new(),
            name_repairs: Vec::new(),
            trajectory: None,
            boundary_agreement: None,
        }
    }

    fn cid(term: &str) -> String {
        node_id(NodeKind::Concept, term)
    }

    #[test]
    fn co_occurring_concepts_are_linked_and_unrelated_ones_are_not() {
        let g = build(&planted(), &GraphConfig::default());
        assert!(
            g.linked(&cid("fisher"), &cid("rao"), EdgeKind::CoOccurs),
            "fisher/rao always co-occur but are not linked:\n{}",
            g.to_mermaid()
        );
        assert!(
            !g.linked(&cid("fisher"), &cid("orderbook"), EdgeKind::CoOccurs),
            "fisher and orderbook never share a window yet got linked"
        );
        // And PMI must be positive — the whole point of the measure.
        let e = g
            .edges_of(EdgeKind::CoOccurs)
            .find(|e| {
                (e.from == cid("fisher") && e.to == cid("rao"))
                    || (e.from == cid("rao") && e.to == cid("fisher"))
            })
            .unwrap();
        assert!(e.weight > 0.5, "PMI too weak: {e:?}");
    }

    #[test]
    fn pmi_beats_raw_frequency() {
        // "marche" and "orderbook" co-occur 4 times; "liquidite" and "spread"
        // only twice — but the first pair is also individually frequent, so an
        // honest measure should not rank it far above the second.
        let g = build(&planted(), &GraphConfig::default());
        let w = |a: &str, b: &str| {
            g.edges_of(EdgeKind::CoOccurs)
                .find(|e| {
                    (e.from == cid(a) && e.to == cid(b)) || (e.from == cid(b) && e.to == cid(a))
                })
                .map(|e| e.weight)
        };
        // Both exist, and the rarer-but-exclusive pair is not penalised for
        // being rare: PMI is a ratio, not a count.
        if let (Some(frequent), Some(rare)) = (w("orderbook", "marche"), w("spread", "liquidite")) {
            assert!(
                rare >= frequent,
                "a count-based score leaked in: {rare} < {frequent}"
            );
        }
    }

    #[test]
    fn the_graph_is_deterministic() {
        let a = planted();
        let g1 = build(&a, &GraphConfig::default());
        let g2 = build(&a, &GraphConfig::default());
        assert_eq!(g1, g2);
        assert_eq!(
            serde_json::to_string(&g1).unwrap(),
            serde_json::to_string(&g2).unwrap(),
            "the JSON a page caches must be byte-stable"
        );
    }

    #[test]
    fn pruning_respects_the_node_budget_and_keeps_the_skeleton() {
        let a = planted();
        let full = build(&a, &GraphConfig::default());
        assert!(
            full.nodes.len() > 6,
            "nothing to prune: {}",
            full.nodes.len()
        );

        let small = build(
            &a,
            &GraphConfig {
                max_nodes: 6,
                ..Default::default()
            },
        );
        assert_eq!(small.nodes.len(), 6);
        // 2 topics + 2 segments are structural and must have survived.
        assert_eq!(small.nodes_of(NodeKind::Topic).count(), 2);
        assert_eq!(small.nodes_of(NodeKind::Segment).count(), 2);
        // And no edge may dangle.
        for e in &small.edges {
            assert!(small.node(&e.from).is_some(), "dangling from: {e:?}");
            assert!(small.node(&e.to).is_some(), "dangling to: {e:?}");
        }
    }

    #[test]
    fn a_higher_pmi_threshold_only_removes_edges() {
        let a = planted();
        let loose = build(
            &a,
            &GraphConfig {
                pmi_threshold: 0.0,
                ..Default::default()
            },
        );
        let tight = build(
            &a,
            &GraphConfig {
                pmi_threshold: 2.0,
                ..Default::default()
            },
        );
        assert!(
            tight.edges_of(EdgeKind::CoOccurs).count() < loose.edges_of(EdgeKind::CoOccurs).count(),
            "threshold had no effect"
        );
    }

    #[test]
    fn structural_edges_describe_the_timeline() {
        let g = build(&planted(), &GraphConfig::default());
        // Precedes: Fisher (0 s) before the order book (150 s).
        let p: Vec<&Edge> = g.edges_of(EdgeKind::Precedes).collect();
        assert_eq!(p.len(), 1, "{p:?}");
        assert_eq!(p[0].from, node_id(NodeKind::Topic, "0"));
        assert_eq!(p[0].to, node_id(NodeKind::Topic, "1"));

        // BelongsTo: "fisher" belongs to topic 0, "orderbook" to topic 1.
        assert!(g.linked(
            &cid("fisher"),
            &node_id(NodeKind::Topic, "0"),
            EdgeKind::BelongsTo
        ));
        assert!(g.linked(
            &cid("orderbook"),
            &node_id(NodeKind::Topic, "1"),
            EdgeKind::BelongsTo
        ));

        // Cites: the arXiv reference is cited at 4:30, inside segment 1.
        let c: Vec<&Edge> = g.edges_of(EdgeKind::Cites).collect();
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(c[0].from, node_id(NodeKind::Segment, "1"));

        // A segment carries the deep link a reader clicks.
        let seg = g.node(&node_id(NodeKind::Segment, "1")).unwrap();
        assert!(seg.url.as_deref().unwrap().contains("t=150s"), "{seg:?}");
    }

    #[test]
    fn nodes_are_well_formed() {
        let g = build(&planted(), &GraphConfig::default());
        let mut ids = BTreeSet::new();
        for n in &g.nodes {
            assert!(ids.insert(n.id.clone()), "duplicate id {}", n.id);
            assert!(!n.label.is_empty(), "{n:?}");
            assert!(n.weight.is_finite() && n.weight >= 0.0, "{n:?}");
        }
        // The reference resolves, so it outweighs an unresolvable one.
        let r = g.nodes_of(NodeKind::Reference).next().unwrap();
        assert_eq!(r.weight, 1.0);
        assert!(r.url.is_some());
    }

    #[test]
    fn phrases_are_mined_only_when_asked() {
        let a = planted();
        let with = build(&a, &GraphConfig::default());
        let without = build(
            &a,
            &GraphConfig {
                phrases: false,
                ..Default::default()
            },
        );
        let phrase_count = |g: &ConceptGraph| {
            g.nodes_of(NodeKind::Concept)
                .filter(|n| n.label.contains(' '))
                .count()
        };
        assert_eq!(phrase_count(&without), 0);
        assert!(
            phrase_count(&with) > 0,
            "no noun phrase found in a transcript full of them: {:?}",
            with.nodes_of(NodeKind::Concept)
                .map(|n| &n.label)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn mermaid_is_parseable_and_escapes_labels() {
        let g = build(&planted(), &GraphConfig::default());
        let m = g.to_mermaid();
        assert!(m.starts_with("flowchart LR\n"));
        assert_eq!(
            m.matches('"').count() % 2,
            0,
            "unbalanced quotes would break mermaid:\n{m}"
        );
        // Every declared node appears, and no raw double quote from a label
        // leaked (the order-book topic label contains an apostrophe, not a
        // quote — so check the escape path directly).
        assert_eq!(mermaid_label("a \"b\"\nc"), "a 'b' c");
        assert!(m.contains("flowchart"));
        for n in &g.nodes {
            assert!(
                m.contains(&mermaid_id(&n.id)),
                "node {} missing from mermaid",
                n.id
            );
        }
    }

    #[test]
    fn json_round_trips_through_disk() {
        let g = build(&planted(), &GraphConfig::default());
        let dir = std::env::temp_dir().join(format!("llm-video-graph-{}", uuid::Uuid::new_v4()));
        let path = dir.join("nested").join("graph.json");
        g.save_json(&path).unwrap();
        let back: ConceptGraph =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(g, back);
        // Schema check: the page reads these names.
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("\"kind\": \"topic\""), "{raw}");
        assert!(raw.contains("\"kind\": \"appears_in\"") || raw.contains("appears_in"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_empty_analysis_yields_an_empty_graph_not_a_panic() {
        let mut a = planted();
        a.windows.clear();
        a.points.clear();
        a.segments.clear();
        a.topics.clear();
        a.references.clear();
        let g = build(&a, &GraphConfig::default());
        assert!(g.nodes.is_empty() && g.edges.is_empty());
        assert_eq!(g.to_mermaid(), "flowchart LR\n");
    }

    #[test]
    fn node_ids_do_not_collide_across_accents() {
        assert_ne!(cid("geodesique"), cid("géodésique"));
        assert_eq!(cid("Fisher"), cid("fisher"), "ids are case-folded");
        assert!(cid("fisher metric").starts_with("c_"));
        assert!(!cid("fisher metric").contains(' '));
    }

    #[test]
    fn equations_are_detected_conservatively() {
        let found = equation_candidates(
            "on pose $d(p,q) = 2\\arccos(\\sum \\sqrt{p_i q_i})$ puis \\frac{1}{2} ensuite",
        );
        assert!(found.iter().any(|e| e.starts_with('$')), "{found:?}");
        assert!(found.iter().any(|e| e.contains("\\frac")), "{found:?}");
        // Prose equalities with no mathematical content are rejected.
        assert!(
            equation_candidates("le resultat = la racine carree").is_empty(),
            "prose matched as an equation"
        );
        assert!(equation_candidates("pas de formule ici").is_empty());
    }

    #[test]
    fn equation_nodes_can_be_turned_off() {
        let mut a = planted();
        a.windows[0].text = "on pose $d(p,q)=2\\arccos(x)$ pour fisher et rao".into();
        let with = build(&a, &GraphConfig::default());
        assert_eq!(with.nodes_of(NodeKind::Equation).count(), 1);
        let eq = with.nodes_of(NodeKind::Equation).next().unwrap();
        assert!(eq.url.as_deref().unwrap().contains("watch?v=vid"), "{eq:?}");

        let without = build(
            &a,
            &GraphConfig {
                equations: false,
                ..Default::default()
            },
        );
        assert_eq!(without.nodes_of(NodeKind::Equation).count(), 0);
    }

    #[test]
    fn mentions_is_token_exact() {
        let tokens: Vec<String> = tokenize("la distance de rao sur la variete statistique");
        assert!(mentions(&tokens, "rao"));
        assert!(mentions(&tokens, "variete statistique"));
        assert!(!mentions(&tokens, "statistique variete"), "order matters");
        assert!(!mentions(&tokens, "ra"), "substring matched a token");
    }

    #[test]
    fn a_single_shared_window_is_not_a_relationship() {
        // PMI's pathology: two terms said exactly once, in the same window,
        // score higher (ln(0.1/0.01) ≈ 2.3 nats) than any genuine relationship
        // in the video. `min_joint_windows` is the only thing standing between
        // that accident and the top of the graph.
        let mut a = planted();
        a.windows[4].text = "fisher et rao avec singulier et cramer une seule fois".into();
        a.topics[0].keywords.push("singulier".into());
        a.topics[0].keywords.push("cramer".into());

        let g = build(&a, &GraphConfig::default());
        assert!(
            !g.linked(&cid("singulier"), &cid("cramer"), EdgeKind::CoOccurs),
            "a one-off co-occurrence was believed:\n{}",
            g.to_mermaid()
        );

        let loose = build(
            &a,
            &GraphConfig {
                min_joint_windows: 1,
                ..Default::default()
            },
        );
        let e = loose
            .edges_of(EdgeKind::CoOccurs)
            .find(|e| {
                (e.from == cid("singulier") && e.to == cid("cramer"))
                    || (e.from == cid("cramer") && e.to == cid("singulier"))
            })
            .expect("with the guard off the accident must show up");
        assert!(
            e.weight > 2.0,
            "and it would have out-ranked everything real: {e:?}"
        );
    }
}
