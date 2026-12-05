//! Attention-based salience: *which* 45 seconds of speech actually carry a
//! topic.
//!
//! The geometry in [`crate::infogeom`] answers "where does chapter 3 start and
//! stop". It does not answer "which sentence of chapter 3 should the course
//! quote", and that is a different question: a segment is twelve windows long,
//! eleven of them are the lecturer re-stating the same thing in other words,
//! and one is the worked example that makes the chapter click.
//!
//! Scaled dot-product attention is the right tool because it is a *soft*
//! selector: it returns a distribution over windows instead of an argmax, so
//! the course can read off both the ranking (what to quote) and the spread
//! (whether quoting one passage is honest at all — see
//! [`TopicAttention::normalised_entropy`]).
//!
//! Two deliberate choices:
//!
//! * **Two key spaces, not one.** The anchor head attends in the *topic
//!   simplex* `Δ^K`, where a window is its own topic posterior and the query is
//!   the anchor's posterior. The term heads attend in a *lexical* space built
//!   on the fly by [`crate::embed::HashEmbedder`]. The reason is that
//!   `VideoAnalysis` deliberately does not persist window embeddings (they are
//!   embedder-specific and would make a saved analysis unreadable by a machine
//!   running a different model), so the only semantic representation available
//!   offline is the simplex point — and the simplex alone is too coarse to tell
//!   two windows of the same topic apart.
//!
//! * **Multi-head, and why.** A single anchor query is a query for the cluster
//!   *centroid*, so it reliably selects the most average window of the topic —
//!   the restatement, never the worked example, because the example is the
//!   window that deviates most from the centroid while still being on topic.
//!   Adding one head per distinctive term (`"geodesic"`, `"bid-ask"`, `"levain"`)
//!   re-introduces exactly that lexical specificity: the term heads spike on the
//!   window where the term is actually *used*, which is normally where it is
//!   defined or applied. Averaging the per-head distributions (an equal-weight
//!   mixture, not a concatenation) keeps the result a distribution over windows
//!   and keeps one noisy head from dominating.
//!
//! Everything here is pure numerics: no network, no model, no I/O. Running it
//! twice on the same analysis gives bit-identical weights, which is what lets a
//! published course cite a timecode and still match the video a year later.

use crate::embed::{Embedder, HashEmbedder};
use crate::infogeom;
use crate::pipeline::VideoAnalysis;
use crate::transcript::hhmmss;

/// Dimension of the lexical key space used by the term heads.
///
/// 512 buckets for a vocabulary of a few thousand transcript tokens keeps
/// hash collisions rare enough that a query term's bucket is dominated by that
/// term, which is the only property the term heads rely on.
pub const DEFAULT_HASH_DIM: usize = 512;

/// Below this normalised attention entropy the topic is carried by essentially
/// one passage, and the course quotes it verbatim; above it the attention is
/// spread and the course summarises several passages instead. The value is the
/// point at which the top weight stops being more than ~half of the mass on a
/// typical chapter of ten windows.
pub const CONCENTRATION_THRESHOLD: f32 = 0.55;

/// Knobs for the attention pass.
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    /// Softmax temperature applied *after* the canonical `1/√d` scaling.
    ///
    /// `1/√d` keeps the logits at a sane magnitude as `d` grows, but it says
    /// nothing about how sharp the selection should be, and on the simplex the
    /// raw dot products live in `[0, 1]` — a plain softmax over them is nearly
    /// uniform and would make every window equally quotable. The default
    /// matches [`crate::pipeline::AnalysisConfig::temperature`] so that
    /// attention is as confident as the topic posterior it reads from.
    pub temperature: f32,
    /// How many distinctive terms to turn into extra heads. `0` leaves the
    /// anchor head alone, which is the behaviour this module exists to avoid.
    pub term_heads: usize,
    /// Mixture weight of the anchor head relative to each term head. `1.0` is
    /// an equal-weight mixture; above `1.0` trusts the geometry more than the
    /// vocabulary.
    pub anchor_weight: f32,
    pub hash_dim: usize,
}

impl Default for AttentionConfig {
    fn default() -> Self {
        Self {
            temperature: 0.15,
            term_heads: 4,
            // The anchor head is the only one that knows about the topic
            // *model*; the term heads are lexical and individually noisy, so
            // the anchor is worth about as much as all of them together.
            anchor_weight: 2.0,
            hash_dim: DEFAULT_HASH_DIM,
        }
    }
}

/// Scaled dot-product attention of one query against a bank of keys.
///
/// Returns `softmax(q·kᵀ / (√d · τ))`, one weight per key, summing to 1. With
/// no keys the result is empty; with keys of mismatched length only the shared
/// prefix contributes, which is what makes it safe to call on a deserialised
/// analysis whose `K` differs from the caller's expectation.
pub fn scaled_dot_product_attention(
    query: &[f32],
    keys: &[Vec<f32>],
    temperature: f32,
) -> Vec<f32> {
    if keys.is_empty() {
        return Vec::new();
    }
    let d = query.len().max(1) as f32;
    let scale = 1.0 / d.sqrt();
    let logits: Vec<f32> = keys
        .iter()
        .map(|k| {
            let dot: f64 = query
                .iter()
                .zip(k.iter())
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum();
            dot as f32 * scale
        })
        .collect();
    infogeom::softmax(&logits, temperature.max(1e-4))
}

/// Multi-head attention: one distribution per query, mixed into one.
///
/// The heads are *averaged*, not concatenated, because the output is a
/// distribution over the same keys for every head — mixing distributions keeps
/// the result normalised and makes the mixture weights interpretable as "how
/// much do I trust this query". `weights` must have one entry per query;
/// `None` means equal weights.
///
/// Heads whose key space differs in dimension are fine: each head is computed
/// against its own key bank by the caller, which is why this takes
/// pre-computed per-head distributions rather than raw queries.
pub fn mix_heads(heads: &[Vec<f32>], weights: Option<&[f32]>) -> Vec<f32> {
    let n = heads.iter().map(|h| h.len()).max().unwrap_or(0);
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; n];
    let mut total = 0.0f32;
    for (i, h) in heads.iter().enumerate() {
        let w = weights.and_then(|w| w.get(i).copied()).unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        total += w;
        for (o, x) in out.iter_mut().zip(h.iter()) {
            *o += w * x;
        }
    }
    if total <= 0.0 {
        return vec![1.0 / n as f32; n];
    }
    for o in out.iter_mut() {
        *o /= total;
    }
    infogeom::normalise(&out)
}

/// Shannon entropy of an attention distribution, in nats.
///
/// Low means one passage carries the topic. High means the topic is diffuse —
/// a running theme rather than a result stated once.
pub fn attention_entropy(weights: &[f32]) -> f32 {
    infogeom::entropy(weights)
}

/// [`attention_entropy`] divided by `ln n`, so it lands in `[0, 1]` and is
/// comparable between a 4-window video and a 400-window one. Comparability is
/// the point: the course uses a fixed threshold
/// ([`CONCENTRATION_THRESHOLD`]) to decide how to write the evidence section,
/// and a raw nat count would make that threshold depend on the video's length.
pub fn normalised_attention_entropy(weights: &[f32]) -> f32 {
    let n = weights.len();
    if n < 2 {
        return 0.0;
    }
    (attention_entropy(weights) / (n as f32).ln()).clamp(0.0, 1.0)
}

/// The attention profile of one topic over every window of the video.
#[derive(Debug, Clone)]
pub struct TopicAttention {
    pub topic_id: usize,
    /// One weight per window of [`VideoAnalysis::windows`], summing to 1.
    pub weights: Vec<f32>,
    /// Number of heads that were mixed — 1 means the term heads found nothing
    /// to query with, and the selection is centroid-biased.
    pub heads: usize,
    /// Entropy of `weights` in nats.
    pub entropy: f32,
    /// `entropy / ln n`, in `[0, 1]`.
    pub normalised_entropy: f32,
}

impl TopicAttention {
    /// True when the topic is carried by few enough passages that quoting them
    /// verbatim is representative.
    pub fn is_concentrated(&self) -> bool {
        self.normalised_entropy < CONCENTRATION_THRESHOLD
    }

    /// Window indices, highest attention first.
    pub fn ranking(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.weights.len()).collect();
        // Ties broken by index so the ranking is stable, not arbitrary.
        idx.sort_by(|a, b| {
            self.weights[*b]
                .total_cmp(&self.weights[*a])
                .then_with(|| a.cmp(b))
        });
        idx
    }

    /// A one-line French statement of how the evidence should be read. The
    /// course prints it so a reader can tell "this is *the* passage" from
    /// "this is one of many".
    pub fn dispersion_note(&self) -> String {
        if self.is_concentrated() {
            format!(
                "attention concentrée (entropie normalisée {:.2}) : le thème est porté par \
                 un petit nombre de passages, cités ci-dessous.",
                self.normalised_entropy
            )
        } else {
            format!(
                "attention dispersée (entropie normalisée {:.2}) : le thème est récurrent, \
                 les passages ci-dessous en sont des représentants et non la source unique.",
                self.normalised_entropy
            )
        }
    }
}

/// One quotable passage, with the weight that selected it.
///
/// The weight is part of the output on purpose: a course that quotes a passage
/// at weight 0.31 and one at weight 0.02 is making two very different claims,
/// and the reader is entitled to see which is which.
#[derive(Debug, Clone)]
pub struct SalientPassage {
    pub window: usize,
    pub start: f32,
    pub end: f32,
    pub timecode: String,
    /// Deep link into the video at `start`.
    pub url: String,
    pub text: String,
    pub weight: f32,
    /// The window is a dwell point of the fitted trajectory
    /// ([`crate::geodesic::GeodesicFit::dwell_points`]): the curve slows there,
    /// so the concept is being *developed* rather than announced.
    ///
    /// A selection heuristic, not a claim about the content — nothing in the
    /// generated prose refers to it.
    pub at_dwell: bool,
}

impl SalientPassage {
    /// The passage trimmed to `max_chars` on a word boundary, for quoting.
    pub fn quote(&self, max_chars: usize) -> String {
        let collapsed = self.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.chars().count() <= max_chars {
            return collapsed;
        }
        let end = collapsed
            .char_indices()
            .nth(max_chars)
            .map(|(i, _)| i)
            .unwrap_or(collapsed.len());
        let cut = collapsed[..end].rfind(' ').unwrap_or(end);
        format!("{}…", collapsed[..cut].trim_end())
    }
}

/// Lexical keys: every window embedded by the deterministic hashed embedder.
fn lexical_keys(analysis: &VideoAnalysis, dim: usize) -> Vec<Vec<f32>> {
    let mut e = HashEmbedder::new(dim);
    analysis
        .windows
        .iter()
        .map(|w| e.embed(&w.text).unwrap_or_else(|_| vec![0.0; dim]))
        .collect()
}

fn lexical_query(text: &str, dim: usize) -> Vec<f32> {
    let mut e = HashEmbedder::new(dim);
    e.embed(text).unwrap_or_else(|_| vec![0.0; dim])
}

/// Attention of a topic over the video's windows, with the default config.
pub fn topic_attention(analysis: &VideoAnalysis, topic_id: usize) -> TopicAttention {
    topic_attention_with(analysis, topic_id, &AttentionConfig::default())
}

/// Attention of a topic over the video's windows.
///
/// Head 0 is the anchor head in simplex space; heads 1.. are one per
/// distinctive term of the topic, in lexical space. A topic with no keywords
/// (a video with no vocabulary of its own) degrades to the anchor head alone
/// and says so through [`TopicAttention::heads`].
pub fn topic_attention_with(
    analysis: &VideoAnalysis,
    topic_id: usize,
    config: &AttentionConfig,
) -> TopicAttention {
    let n = analysis.windows.len();
    if n == 0 {
        return TopicAttention {
            topic_id,
            weights: Vec::new(),
            heads: 0,
            entropy: 0.0,
            normalised_entropy: 0.0,
        };
    }

    let mut heads: Vec<Vec<f32>> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();

    // --- Head 0: the anchor, in the topic simplex. ------------------------- //
    // The query is the anchor's *own* posterior rather than the vertex
    // `e_topic`: an anchor is never perfectly separated from its neighbours, and
    // using the vertex would silently assume it is.
    if let Some(centroid) = analysis.anchors.centroids.get(topic_id) {
        let query = analysis.anchors.project(centroid);
        heads.push(scaled_dot_product_attention(
            &query,
            &analysis.points,
            config.temperature,
        ));
        weights.push(config.anchor_weight.max(0.0));
    } else {
        // No such anchor: fall back to the raw topic coordinate of each window,
        // which is still a valid (if unsharpened) salience signal.
        let w: Vec<f32> = analysis
            .points
            .iter()
            .map(|p| p.get(topic_id).copied().unwrap_or(0.0))
            .collect();
        heads.push(infogeom::normalise(&w));
        weights.push(config.anchor_weight.max(0.0));
    }

    // --- Heads 1..: the distinctive terms, in lexical space. --------------- //
    let terms: Vec<String> = analysis
        .topic(topic_id)
        .map(|t| t.keywords.iter().take(config.term_heads).cloned().collect())
        .unwrap_or_default();
    if !terms.is_empty() {
        let keys = lexical_keys(analysis, config.hash_dim);
        for term in &terms {
            let q = lexical_query(term, config.hash_dim);
            heads.push(scaled_dot_product_attention(&q, &keys, config.temperature));
            weights.push(1.0);
        }
    }

    let mixed = mix_heads(&heads, Some(&weights));
    let entropy = attention_entropy(&mixed);
    let normalised_entropy = normalised_attention_entropy(&mixed);
    TopicAttention {
        topic_id,
        weights: mixed,
        heads: heads.len(),
        entropy,
        normalised_entropy,
    }
}

/// How many times `n` passages to consider before the dwell-point preference
/// is applied. Keeping the pool small is what stops the heuristic from
/// dragging in a window that dwells on something else entirely.
pub const DWELL_POOL_FACTOR: usize = 3;

/// Turn an attention profile into quotable passages, highest weight first.
///
/// Consecutive windows overlap by a third by default, so the two highest
/// weights are usually the same sentence seen twice. Overlapping winners are
/// therefore collapsed: a passage is skipped when it shares time with one
/// already selected, which is what makes `n = 3` mean three *different*
/// passages.
///
/// This is the pure-attention ranking. Prefer
/// [`salient_passages`]/[`passages_prefer_dwell`] for course evidence: attention
/// alone happily selects a transition sentence ("voilà pour X, passons à Y"),
/// which scores well on topical similarity and teaches nothing.
pub fn passages_from(
    analysis: &VideoAnalysis,
    att: &TopicAttention,
    n: usize,
) -> Vec<SalientPassage> {
    let mut out: Vec<SalientPassage> = Vec::new();
    for i in att.ranking() {
        if out.len() >= n {
            break;
        }
        let Some(w) = analysis.windows.get(i) else {
            continue;
        };
        if out.iter().any(|p| w.start < p.end && p.start < w.end) {
            continue;
        }
        out.push(SalientPassage {
            window: i,
            start: w.start,
            end: w.end,
            timecode: hhmmss(w.start),
            url: crate::fetch::watch_url(&analysis.video_id, Some(w.start)),
            text: w.text.clone(),
            weight: att.weights.get(i).copied().unwrap_or(0.0),
            at_dwell: false,
        });
    }
    out
}

/// Attention *intersected with the trajectory's dwell points*.
///
/// Two independent signals, and they fail differently. Attention says "this
/// window is about the topic", which a hinge sentence satisfies perfectly
/// while carrying no content. The physics-informed fit
/// ([`crate::geodesic`]) says "the curve slows here", i.e. the speaker is
/// staying put and elaborating — which is where the definitions, the
/// derivations and the worked examples are, and which is blind to *what* is
/// being elaborated.
///
/// Composition: take the top `DWELL_POOL_FACTOR · n` windows by attention
/// (on-topic by construction), then promote the dwell points inside that pool
/// ahead of the rest, keeping attention order within each tier. When the two
/// disagree the dwell point wins; when no trajectory was fitted this is exactly
/// [`passages_from`].
pub fn passages_prefer_dwell(
    analysis: &VideoAnalysis,
    att: &TopicAttention,
    n: usize,
) -> Vec<SalientPassage> {
    let dwell: std::collections::HashSet<usize> = analysis
        .trajectory
        .as_ref()
        .map(|t| t.dwell_points().into_iter().collect())
        .unwrap_or_default();
    if dwell.is_empty() || n == 0 {
        return passages_from(analysis, att, n);
    }

    let ranking = att.ranking();
    let pool_size = n.saturating_mul(DWELL_POOL_FACTOR).max(n);
    let pool: Vec<usize> = ranking.into_iter().take(pool_size).collect();
    // Stable partition: dwell points first, attention order preserved inside.
    let mut ordered: Vec<usize> = pool.iter().copied().filter(|i| dwell.contains(i)).collect();
    ordered.extend(pool.iter().copied().filter(|i| !dwell.contains(i)));

    let mut out: Vec<SalientPassage> = Vec::new();
    for i in ordered {
        if out.len() >= n {
            break;
        }
        let Some(w) = analysis.windows.get(i) else {
            continue;
        };
        if out.iter().any(|p| w.start < p.end && p.start < w.end) {
            continue;
        }
        out.push(SalientPassage {
            window: i,
            start: w.start,
            end: w.end,
            timecode: hhmmss(w.start),
            url: crate::fetch::watch_url(&analysis.video_id, Some(w.start)),
            text: w.text.clone(),
            weight: att.weights.get(i).copied().unwrap_or(0.0),
            at_dwell: true,
        });
    }
    for p in out.iter_mut() {
        p.at_dwell = dwell.contains(&p.window);
    }
    out
}

/// The `n` passages a course chapter quotes as evidence: highest attention,
/// biased towards where the trajectory dwells (see [`passages_prefer_dwell`]).
pub fn salient_passages(
    analysis: &VideoAnalysis,
    topic_id: usize,
    n: usize,
) -> Vec<SalientPassage> {
    let att = topic_attention(analysis, topic_id);
    passages_prefer_dwell(analysis, &att, n)
}

/// Attention of a free-text question over the windows, in lexical space.
///
/// Lexical and not semantic, and the caller must say so to the reader: the
/// analysis does not persist window embeddings, so there is no model-space
/// query to run here without re-embedding the whole transcript. For a
/// model-space question use [`attention_for_embedding`].
pub fn question_attention(analysis: &VideoAnalysis, question: &str) -> TopicAttention {
    let config = AttentionConfig::default();
    let keys = lexical_keys(analysis, config.hash_dim);
    let q = lexical_query(question, config.hash_dim);
    let weights = scaled_dot_product_attention(&q, &keys, config.temperature);
    let entropy = attention_entropy(&weights);
    let normalised_entropy = normalised_attention_entropy(&weights);
    TopicAttention {
        topic_id: usize::MAX,
        weights,
        heads: 1,
        entropy,
        normalised_entropy,
    }
}

/// Attention of an arbitrary query *embedding*, projected onto the video's own
/// anchors first so that query and keys live in the same simplex.
///
/// This is the entry point for a caller that has a real embedder: embed the
/// user's question with the same model that produced `analysis.anchors` and
/// pass it here. Passing an embedding from a different model is not detectable
/// from the vector alone and will produce a meaningless, confidently-weighted
/// answer — which is why [`VideoAnalysis::embedder`] records the model name.
pub fn attention_for_embedding(analysis: &VideoAnalysis, embedding: &[f32]) -> TopicAttention {
    let query = analysis.anchors.project(embedding);
    let weights = scaled_dot_product_attention(
        &query,
        &analysis.points,
        AttentionConfig::default().temperature,
    );
    let entropy = attention_entropy(&weights);
    let normalised_entropy = normalised_attention_entropy(&weights);
    TopicAttention {
        topic_id: usize::MAX,
        weights,
        heads: 1,
        entropy,
        normalised_entropy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::pipeline::{analyse, AnalysisConfig};
    use crate::topics::LlmClient;
    use crate::transcript::{Cue, Transcript, WindowConfig};

    /// Three subjects, 60 s each, and — planted inside the first one — a single
    /// window holding the worked example: the only place where the word
    /// "géodésique" is actually computed on numbers.
    fn planted() -> Transcript {
        let filler = "la métrique de Fisher définit une géométrie riemannienne sur la variété \
                      statistique et nous en reparlerons plus tard";
        let example = "exemple numérique la géodésique entre deux lois de Bernoulli de \
                       paramètres 0.2 et 0.8 mesure 1.287 radian par la formule de Rao";
        let market = "le carnet d'ordres agrège la liquidité le spread bid ask mesure le coût \
                      d'exécution et la profondeur limite l'impact";
        let bread = "la cuisson du pain demande une fermentation lente le levain acidifie la \
                     pâte et la croûte caramélise au four";

        let mut cues = Vec::new();
        let mut t = 0.0f32;
        let push = |cues: &mut Vec<Cue>, t: &mut f32, text: &str, reps: usize| {
            for _ in 0..reps {
                cues.push(Cue {
                    start: *t,
                    duration: 3.0,
                    text: text.to_string(),
                });
                *t += 3.0;
            }
        };
        push(&mut cues, &mut t, filler, 10); // 0–30 s
        push(&mut cues, &mut t, example, 10); // 30–60 s  ← should win
        push(&mut cues, &mut t, filler, 10); // 60–90 s
        push(&mut cues, &mut t, market, 20); // 90–150 s
        push(&mut cues, &mut t, bread, 20); // 150–210 s

        Transcript {
            video_id: "att".into(),
            title: "Trois sujets".into(),
            language: "fr".into(),
            cues,
            ..Default::default()
        }
    }

    fn analysis() -> VideoAnalysis {
        let mut e = HashEmbedder::new(512);
        analyse(
            &planted(),
            &mut e,
            "hash",
            &LlmClient::disabled(),
            &AnalysisConfig {
                topics: Some(3),
                window: WindowConfig {
                    seconds: 30.0,
                    overlap: 0.0,
                    min_words: 5,
                },
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn attention_is_a_distribution_over_windows() {
        let a = analysis();
        let att = topic_attention(&a, 0);
        assert_eq!(att.weights.len(), a.windows.len());
        let sum: f32 = att.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "weights sum to {sum}");
        assert!(att.weights.iter().all(|w| *w >= 0.0));
    }

    #[test]
    fn a_query_matching_one_key_concentrates_on_it() {
        let keys = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ];
        let w = scaled_dot_product_attention(&[1.0, 0.0, 0.0, 0.0], &keys, 0.15);
        assert!(w[0] > 0.9, "{w:?}");
        assert!(w[1] < 0.05 && w[2] < 0.05, "{w:?}");
    }

    #[test]
    fn a_uniform_query_gives_a_uniform_answer() {
        let keys = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let w = scaled_dot_product_attention(&[0.5, 0.5], &keys, 0.15);
        assert!((w[0] - w[1]).abs() < 1e-5, "{w:?}");
    }

    #[test]
    fn empty_key_bank_yields_no_weights() {
        assert!(scaled_dot_product_attention(&[1.0], &[], 0.15).is_empty());
    }

    #[test]
    fn the_term_heads_find_the_worked_example_the_anchor_misses() {
        let a = analysis();
        // The example lives in 30–60 s; "géodésique" is unique to it.
        let keys = lexical_keys(&a, DEFAULT_HASH_DIM);
        let q = lexical_query("géodésique", DEFAULT_HASH_DIM);
        let w = scaled_dot_product_attention(&q, &keys, 0.15);
        let best = w
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(i, _)| i)
            .unwrap();
        let win = &a.windows[best];
        assert!(
            win.start >= 30.0 && win.start < 60.0,
            "term head picked {}s, not the worked example",
            win.start
        );
        // And a window that should NOT win: the bread one.
        let bread = a
            .windows
            .iter()
            .position(|w| w.start >= 150.0)
            .expect("a bread window");
        assert!(
            w[bread] < w[best],
            "off-topic window scored {} vs {}",
            w[bread],
            w[best]
        );
    }

    #[test]
    fn mixing_heads_keeps_a_distribution_and_respects_weights() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 0.0, 1.0];
        let equal = mix_heads(&[a.clone(), b.clone()], None);
        assert!((equal[0] - 0.5).abs() < 1e-5, "{equal:?}");
        let biased = mix_heads(&[a, b], Some(&[3.0, 1.0]));
        assert!(biased[0] > biased[2], "{biased:?}");
        assert!((biased.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn entropy_separates_a_spike_from_a_spread() {
        let spike = vec![0.97, 0.01, 0.01, 0.01];
        let spread = vec![0.25, 0.25, 0.25, 0.25];
        assert!(attention_entropy(&spike) < attention_entropy(&spread));
        assert!(normalised_attention_entropy(&spike) < CONCENTRATION_THRESHOLD);
        assert!(normalised_attention_entropy(&spread) > 0.99);
    }

    #[test]
    fn normalised_entropy_is_comparable_across_lengths() {
        let short = vec![0.5, 0.5];
        let long = vec![0.1; 10];
        let (a, b) = (
            normalised_attention_entropy(&short),
            normalised_attention_entropy(&long),
        );
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }

    #[test]
    fn salient_passages_are_distinct_and_ordered_by_weight() {
        let a = analysis();
        let p = passages_from(&a, &topic_attention(&a, 0), 3);
        assert!(!p.is_empty());
        assert!(p.len() <= 3);
        assert!(
            p.windows(2).all(|x| x[0].weight >= x[1].weight),
            "not ordered: {:?}",
            p.iter().map(|x| x.weight).collect::<Vec<_>>()
        );
        for pair in p.windows(2) {
            let (x, y) = (&pair[0], &pair[1]);
            assert!(
                !(x.start < y.end && y.start < x.end),
                "two overlapping passages returned: {}–{} and {}–{}",
                x.start,
                x.end,
                y.start,
                y.end
            );
        }
        for q in &p {
            assert!(q.url.contains("t="), "no deep link: {}", q.url);
            assert!(!q.timecode.is_empty());
        }
    }

    #[test]
    fn salient_passages_for_a_topic_land_on_that_topic() {
        let a = analysis();
        // Whatever anchor the market block got, its best passage must be inside
        // the market block, not in the bread one.
        let market_topic = a
            .segments
            .iter()
            .find(|s| s.start >= 90.0 && s.start < 150.0)
            .map(|s| s.dominant_topic)
            .expect("a market segment");
        let p = salient_passages(&a, market_topic, 1);
        let got = p.first().expect("one passage");
        assert!(
            got.start >= 60.0 && got.start < 150.0,
            "topic {market_topic} quoted {}s, outside its own block",
            got.start
        );
    }

    #[test]
    fn multi_head_is_actually_multi_head_when_keywords_exist() {
        let a = analysis();
        let att = topic_attention(&a, 0);
        assert!(att.heads > 1, "only {} head(s)", att.heads);
        let only_anchor = topic_attention_with(
            &a,
            0,
            &AttentionConfig {
                term_heads: 0,
                ..Default::default()
            },
        );
        assert_eq!(only_anchor.heads, 1);
        assert_ne!(
            att.weights, only_anchor.weights,
            "the term heads changed nothing, so they are not wired in"
        );
    }

    #[test]
    fn a_question_selects_the_passage_that_answers_it() {
        let a = analysis();
        let att = question_attention(&a, "comment mesure-t-on le coût d'exécution ?");
        let p = passages_from(&a, &att, 1);
        let got = p.first().expect("one passage");
        assert!(
            got.start >= 90.0 && got.start < 150.0,
            "question answered from {}s instead of the market block",
            got.start
        );
    }

    #[test]
    fn dispersion_note_tells_the_reader_which_regime_it_is_in() {
        let spike = TopicAttention {
            topic_id: 0,
            weights: vec![0.97, 0.01, 0.01, 0.01],
            heads: 2,
            entropy: 0.0,
            normalised_entropy: 0.1,
        };
        assert!(spike.is_concentrated());
        assert!(spike.dispersion_note().contains("concentrée"));
        let flat = TopicAttention {
            normalised_entropy: 0.95,
            ..spike
        };
        assert!(!flat.is_concentrated());
        assert!(flat.dispersion_note().contains("dispersée"));
    }

    #[test]
    fn a_dwell_point_is_promoted_over_a_higher_attention_transition() {
        let a = analysis();
        let att = topic_attention(&a, 0);
        let pure = passages_from(&a, &att, 1);
        let dwelled = passages_prefer_dwell(&a, &att, 1);
        assert_eq!(dwelled.len(), pure.len());
        match a.trajectory.as_ref().map(|t| t.dwell_points()) {
            Some(points) if !points.is_empty() => {
                let chosen = dwelled[0].window;
                let pool: Vec<usize> = att.ranking().into_iter().take(DWELL_POOL_FACTOR).collect();
                // Whatever it picked, it stayed inside the on-topic pool...
                assert!(pool.contains(&chosen), "{chosen} left the attention pool");
                // ...and if any pool member dwells, the winner must be one.
                if pool.iter().any(|i| points.contains(i)) {
                    assert!(
                        dwelled[0].at_dwell,
                        "a dwell point was available in {pool:?} but {chosen} was picked"
                    );
                }
            }
            // No trajectory fitted: the two selections must be identical.
            _ => assert_eq!(dwelled[0].window, pure[0].window),
        }
    }

    #[test]
    fn without_a_trajectory_dwell_preference_is_plain_attention() {
        let mut a = analysis();
        a.trajectory = None;
        let att = topic_attention(&a, 0);
        let pure = passages_from(&a, &att, 3);
        let dwelled = passages_prefer_dwell(&a, &att, 3);
        assert_eq!(
            pure.iter().map(|p| p.window).collect::<Vec<_>>(),
            dwelled.iter().map(|p| p.window).collect::<Vec<_>>()
        );
        assert!(dwelled.iter().all(|p| !p.at_dwell));
    }

    #[test]
    fn dwell_passages_stay_distinct_and_carry_links() {
        let a = analysis();
        let p = salient_passages(&a, 0, 3);
        assert!(!p.is_empty());
        for pair in p.windows(2) {
            assert!(
                !(pair[0].start < pair[1].end && pair[1].start < pair[0].end),
                "overlapping evidence survived the dwell pass"
            );
        }
        assert!(p.iter().all(|q| q.url.contains("t=")));
    }

    #[test]
    fn attention_is_reproducible() {
        let a = analysis();
        assert_eq!(
            topic_attention(&a, 1).weights,
            topic_attention(&a, 1).weights
        );
    }

    #[test]
    fn quote_trims_on_a_word_boundary() {
        let p = SalientPassage {
            window: 0,
            start: 0.0,
            end: 1.0,
            timecode: "0:00".into(),
            url: String::new(),
            text: "la  métrique\nde Fisher définit une géométrie".into(),
            weight: 0.5,
            at_dwell: false,
        };
        assert_eq!(p.quote(100), "la métrique de Fisher définit une géométrie");
        let short = p.quote(20);
        assert!(short.ends_with('…'), "{short}");
        assert!(!short.contains("  "), "whitespace not collapsed: {short}");
        assert!(short.chars().count() <= 21, "{short}");
    }

    #[test]
    fn an_analysis_with_no_windows_does_not_panic() {
        let mut a = analysis();
        a.windows.clear();
        a.points.clear();
        let att = topic_attention(&a, 0);
        assert!(att.weights.is_empty());
        assert_eq!(att.heads, 0);
        assert!(passages_from(&a, &att, 3).is_empty());
    }
}
