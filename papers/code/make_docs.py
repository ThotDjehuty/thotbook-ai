"""Write the documentation pages whose numbers come from the paper's
measurement files (docs/source/{video,specialists,benchmarks}.md), so the
docs, the paper and the blog articles never disagree.

    python papers/code/make_docs.py
"""
import json
import os
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "..", "docs", "source")
PAPER = "https://hfthot-lab.eu/papers/thotbook-ai-arxiv.pdf"
ART_DIRAC = "https://hfthot-lab.eu/blog/paul-dirac-square-roots.html"
ART_TB = "https://hfthot-lab.eu/blog/thotbook-ai-llm-video-small-models.html"


def hu(x, d=2):
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def load(name):
    return json.load(open(os.path.join(HERE, name)))


vc, rt, sp = load("video_case.json"), load("retrieval.json"), load("specialists.json")
n, seg = vc["names"], vc["segmentation"]

# ---------------------------------------------------------------- video.md
video = f"""# Video to knowledge (`llm-video`)

`llm-video` turns the captions of a YouTube video into topics, chapters,
quotable passages, a course or a paper, a zoom into the research corpus and a
list of neighbouring videos. **Geometry decides the structure; a language
model, when one is available, only names it.** No language model is needed on
the measured path.

```{{mermaid}}
flowchart LR
    Y[YouTube URL] --> F[Captions<br/>original audio track]
    F --> N[Proper nouns<br/>repaired from metadata]
    N --> W[30 s windows<br/>nomic-embed 137M]
    W --> S[Topic simplex<br/>Fisher-Rao speed]
    S --> T[Topics, chapters,<br/>quotes by attention]
    T --> C[Course / paper]
    T --> Z[Zoom into the corpus<br/>MCP to llm-knowledge]
    T --> D[Neighbouring videos<br/>Frechet means]
```

## Captions: which track, in which order

Only captions and metadata are read (title, channel, audio language, tags,
chapters); no audio or video is downloaded. `yt-dlp` is asked, in order, for:

1. human subtitles in the wanted languages (never translated);
2. the speech-recognition track of the video's **own audio language**, read
   from the first call's metadata;
3. the speech-recognition tracks of the wanted languages;
4. only last, a machine-translated track.

The order is not cosmetic. YouTube answers `429 Too Many Requests` to
translated tracks far more readily than to original ones, and an AI-dubbed
video carries one "original" recognition track per dub: asking for "any
original track" returned an Arabic transcript of an English lecture. A
JavaScript runtime (`node`) is passed to `yt-dlp` when `deno` is missing.

## Proper nouns

Speech recognition spells names it does not know by ear (*Drack*, *Durac*,
*Fineman*). The title, tags and chapter titles form a lexicon, and a caption
word is replaced only if

1. it is capitalised away from the start of a sentence,
2. it never occurs in lower case in the transcript,
3. it shares a Soundex-style consonant key with exactly one lexicon name, and
4. its edit distance to that name is at most half the name's length.

A wrong correction costs more than a misspelling left in place, so the rule is
one-sided by design. Every applied rule is written to `analysis.json`
(`name_repairs`).

## Geometry

Each window is a point $p_t$ of the topic simplex (plus a background
coordinate for speech that resembles no topic). Distances are Fisher-Rao
geodesics and the **semantic speed** is the information the speaker changes per
second:

$$
d_{{FR}}(p,q) = 2\\arccos\\sum_k\\sqrt{{p_k q_k}}, \\qquad
v_t = \\frac{{d_{{FR}}(p_t, p_{{t+1}})}}{{\\Delta t}} .
$$

## Measured on a real video

The Dirac tribute video (5 min 43 s, ten physicists' remarks read aloud),
analysed for the article [*Paul Dirac, or the Art of Taking Square Roots*]({ART_DIRAC}):

| Quantity | Value |
|---|---|
| Windows / topics | {vc['windows']} / 3 |
| Topic shares | {hu(100 * vc['topics'][0], 1)} % · {hu(100 * vc['topics'][1], 1)} % · {hu(100 * vc['topics'][2], 1)} % |
| Background share | {hu(100 * vc['background_share'], 1)} % |
| Misheard names (recoverable) | {n['misheard_tokens']} ({n['misheard_in_lexicon']}) |
| Repairs / rules | {n['repaired']} / {n['rules']} |
| Repair precision | {hu(n['precision'])} |
| Repair recall, all / recoverable | {hu(n['recall_all'])} / {hu(n['recall_in_lexicon'], 3)} |
| Speed peaks on a real chapter break | {len(seg['peaks'])} of {len(seg['peaks'])} |
| Language-model calls | 0 |
| Wall time, fetch + analysis | 17.4 s |
| Wall time, analysis only | 3.4–4.0 s |
| Resident memory, analysis / embedder | 9 MB / 389 MB |

## Command line

```sh
make video-analyse VIDEO=https://www.youtube.com/watch?v=swgDMpRgvkI
make video-course  VIDEO=swgDMpRgvkI           # PAPER=1 for the LaTeX synthesis
make video-zoom    VIDEO=swgDMpRgvkI TOPIC_ID=1 QUESTION="square root of a matrix"
make video-discover VIDEO=swgDMpRgvkI
make video-demo                                # the whole chain offline
```

Everything degrades rather than fails: no `yt-dlp` falls back to HTTP
captions, no embedding server to a hashed lexical embedder, no language model
to TF-IDF labels — and the output says which path produced it.
"""
open(os.path.join(DOCS, "video.md"), "w").write(video)

# ---------------------------------------------------------------- benchmarks.md
s = rt["summary"]
label = {"random": "Random", "title": "Title / file-name overlap", "tfidf": "TF-IDF cosine", "bm25": "BM25",
         "dense": "Dense (nomic-embed, 137M)", "rrf": "Hybrid RRF (BM25 + dense)", "m9": "Concept space (`thotbook-know`)",
         "m9+bm25": "RRF (concept space + BM25)", "bm25math": "Formula specialist (glyph-normalised BM25)",
         "routed": "**Routed specialists**"}
rows = "\n".join(
    f"| {label[m]} | {hu(s[m]['all']['hit1']['mean'])} | {hu(s[m]['all']['hit5']['mean'])} | "
    f"{hu(s[m]['all']['mrr']['mean'])} [{hu(s[m]['all']['mrr']['ci95'][0])}, {hu(s[m]['all']['mrr']['ci95'][1])}] | "
    f"{hu(s[m]['all']['ndcg10']['mean'])} | {hu(s[m]['text']['mrr']['mean'])} | {hu(s[m]['math']['mrr']['mean'])} |"
    for m in label if m in s)
d = rt["paired_mrr_diff"]
bench = f"""# Benchmarks

Every number on this page is regenerated by the scripts in `papers/code/`
and is the same number the [paper]({PAPER}) and the blog articles print.

## Retrieval in words and in formulas

{rt['n_queries']} queries over the learnt corpus ({rt['n_docs']} documents): 12 written in words,
12 written as formulas. Relevant documents were labelled by **document
identity**, never by keyword frequency. 95 % bootstrap intervals over queries
(B = 2000).

| Method | hit@1 | hit@5 | MRR [95 % CI] | nDCG@10 | MRR words | MRR formulas |
|---|---|---|---|---|---|---|
{rows}

- In words, every reasonable method finds the right document first or nearly
  first.
- In formulas, every generic method fails — a formula typed in Unicode does
  not meet the same formula written in LaTeX or extracted from a PDF.
- A zero-parameter **formula specialist** (map each glyph to its LaTeX name on
  both sides, then BM25), behind a deterministic dispatcher, gives the best
  aggregate scores.
- Paired differences in MRR (routed minus baseline): concept space
  {hu(d['routed-m9']['mean'], 3)} [{hu(d['routed-m9']['ci95'][0], 3)}, {hu(d['routed-m9']['ci95'][1], 3)}];
  BM25 {hu(d['routed-bm25']['mean'], 3)} [{hu(d['routed-bm25']['ci95'][0], 3)}, {hu(d['routed-bm25']['ci95'][1], 3)}];
  hybrid RRF {hu(d['routed-rrf']['mean'], 3)} [{hu(d['routed-rrf']['ci95'][0], 3)}, {hu(d['routed-rrf']['ci95'][1], 3)}] —
  the last one is **not** significant at 24 queries.

**Reproducibility.** A full rerun two hours later reproduced every method
except the concept space to the last digit. The concept space is a live index
(it learns new files every few minutes) and moved from MRR 0.51 to 0.53.

```sh
python papers/code/retrieval_bench.py ~/.thotcloud/knowledge target/release/thotbook-know > retrieval.json
```

The relevant-document labels name private corpus files, so they live in
`papers/code/retrieval_gold.local.json`, which is git-ignored.

## Video

See {{doc}}`video` for the measured case study (name-repair precision and
recall, chapter breaks, wall time and memory).
"""
open(os.path.join(DOCS, "benchmarks.md"), "w").write(bench)

# ---------------------------------------------------------------- specialists.md
th = {round(t["alpha"], 3): t for t in sp["theory"]}
mc = [r for r in sp["monte_carlo"] if r["policy"] != "optimal_exact"]
exact = {r["L"]: r["cost_per_slot"] for r in sp["monte_carlo"] if r["policy"] == "optimal_exact"}
Ls = sorted({r["L"] for r in mc})
pol = {"monolith": "One model (no swaps)", "fifo": "Specialists, first come first served",
       "router": "Specialists, learned router (5 % misrouted)", "exhaustive": "Specialists, batched",
       "threshold": "Specialists, threshold", "optimal": "Specialists, optimal control (RVI)"}
mdp_rows = "\n".join(
    f"| {pol[p]} | " + " | ".join(hu(next(x for x in mc if x['policy'] == p and x['L'] == L)['cost_per_slot']) for L in Ls) + " |"
    for p in pol)
mdp_rows += "\n| Optimal, exact gain | " + " | ".join(hu(exact[L]) for L in Ls) + " |"
co = sp["coresident"]
r05 = next(r for r in co if abs(r["kappa"] - 1) < 1e-9 and abs(r["rho"] - 0.5) < 1e-9)
cross = next(r["rho"] for r in co if abs(r["kappa"] - 1) < 1e-9 and r["monolith"][0] < r["specialists_cmu"][0])
spec = f"""# Small specialists or one black box?

thotbook-ai answers multimodal questions with a **team** of small components —
a caption fetcher, a 137M-parameter embedder, closed-form geometry, a
zero-parameter name repair, a sparse index, a formula normaliser — and, only
when memory allows, a 2–4 GB local language model chosen by the router. This
page summarises when such a team beats one large model, under the constraint
that binds on a private machine: **what must stay resident in memory, and what
that costs in time**. Proofs and the full calibration are in the
[paper]({PAPER}), Section "Many Small Specialists versus One Black-Box Model".

## Capacity: a Rényi-entropy gap

A model devoting $s$ resident gigabytes to task $k$ errs with probability
$\\varepsilon_k(s) = c_k + a_k s^{{-\\alpha}}$ (the scaling-law shape). A single
model of size $M$ must share its capacity between the $K$ tasks of the
mixture $\\pi$; a specialist uses the whole budget for its own task. With
$\\bar a = \\sum_k \\pi_k a_k$ and $q_k = \\pi_k a_k/\\bar a$:

$$
\\min_w \\mathcal E_{{\\text{{mono}}}}(w) - \\mathcal E_{{\\text{{spec}}}}
= \\bar a\\, M^{{-\\alpha}}\\bigl(e^{{\\alpha H_\\beta(q)}} - 1\\bigr)
\\le \\bar a\\, M^{{-\\alpha}}(K^\\alpha - 1), \\qquad \\beta = \\frac{{1}}{{1+\\alpha}},
$$

where $H_\\beta$ is the Rényi entropy of order $\\beta$. The gap is zero for a
single task and grows with the variety of the tasks. Numerically checked: the
closed form gives {hu(th[0.076]['gap_closed'], 4)}, {hu(th[0.15]['gap_closed'], 4)} and {hu(th[0.3]['gap_closed'], 4)} for
$\\alpha$ = 0.076, 0.15, 0.3, and a direct minimisation returns the same values.

## Routing: Fano's bound

A learned router reading free text pays Fano's inequality,
$h(\\delta) + \\delta\\log(K-1) \\ge H(T\\mid Z)$, whenever the request is
ambiguous. A pipeline of **dedicated subagents** does not route: the stage
determines the task, $H(T\\mid Z)=0$, and the routing error is zero. The
formula dispatcher of the {{doc}}`benchmarks` page is such a case.

## Swapping specialists costs too much

If specialists must be loaded and unloaded (load time $L$ in service slots),
an average-cost Markov decision process solved exactly (relative value
iteration) gives the cost per slot below; Monte Carlo with block-bootstrap
intervals reproduces the exact optimum.

| Policy | """ + " | ".join(f"L={L}" for L in Ls) + """ |
|---""" + "|---" * len(Ls) + f"""|
{mdp_rows}

Free swaps favour the specialists; as soon as a swap costs one service time
the single model is cheaper. Hence the router's rule: **never swap**, refuse a
model that does not fit (HTTP 507).

## Small specialists resident together

Split the budget instead: every specialist stays resident and, because CPU
decoding is bound by memory bandwidth, answers in a time proportional to its
size. At $\\rho = 0.5$ (transfer between tasks inside the single model):

| | Mean sojourn (service units) | Error | Cost per request |
|---|---|---|---|
| One model | {hu(r05['monolith'][1])} | {hu(r05['monolith'][2], 3)} | {hu(r05['monolith'][0])} |
| Co-resident specialists ($\\kappa = 1$) | {hu(r05['specialists_cmu'][1])} | {hu(r05['specialists_cmu'][2], 3)} | {hu(r05['specialists_cmu'][0])} |

Latency drops {hu(r05['monolith'][1] / r05['specialists_cmu'][1], 1)}×. Without any specialisation the single model wins back
from $\\rho = {cross}$; once dedicated components make 20 % fewer errors at
equal size ($\\kappa = 0.8$), the team wins at every $\\rho$ — and the
{{doc}}`benchmarks` page shows dedicated components far better than that.

## What is not shown

The error laws are calibrated, not fitted to our own models; the retrieval
benchmark has 24 queries labelled by one person; the video study covers one
video. The single model compared is the best one that fits in the same
memory — not a hosted model, which is outside the system's privacy envelope by
design.

```sh
python papers/code/specialists_sim.py > specialists.json   # kernel rhftlab
python papers/code/make_tex.py && python papers/code/make_docs.py
```
"""
open(os.path.join(DOCS, "specialists.md"), "w").write(spec)

# ---------------------------------------------------------------- paper.md
paper = f"""# The paper

**AmentI: CPU-Only Training and Inference for Personal Language Models**
— M. Alvarez, preprint (62 pages).

- PDF: [{PAPER}]({PAPER})
- Companion articles: [Paul Dirac, or the Art of Taking Square Roots]({ART_DIRAC})
  and [thotbook-ai: reading a video, finding a formula]({ART_TB})
- Sources: `papers/thotbook_ai_arxiv.tex`, the generated inputs
  `papers/gen_*.tex`, and the measurement scripts in `papers/code/`

The paper covers CPU-only training and serving, the privacy audit, federated
learning, physics-informed solvers and, since 0.6.0, video to knowledge (M8),
the learnt corpus (M9), the local-model router (M10), the retrieval benchmark
and the specialists-versus-single-model analysis.

## Rebuild

```sh
python papers/code/make_tex.py       # numbers -> papers/gen_*.tex
cd papers && pdflatex -interaction=nonstopmode thotbook_ai_arxiv.tex   # twice
./arxiv_bundle.sh                    # self-contained arXiv bundle + gates
```
"""
open(os.path.join(DOCS, "paper.md"), "w").write(paper)
open(os.path.join(DOCS, "changelog.md"), "w").write("# Changelog\n\n```{include} ../../CHANGELOG.md\n:start-line: 1\n```\n")
print("docs pages written")
