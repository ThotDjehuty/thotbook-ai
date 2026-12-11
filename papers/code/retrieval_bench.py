"""Retrieval benchmark on the learnt research corpus (M9), with baselines.

24 queries - 12 written in words, 12 written as formulas - each with the set
of documents a researcher would want back, labelled by hand by *document
identity* (the file the topic is about), never by keyword frequency, so the
lexical baselines are not favoured by construction. The labels are file-name
patterns of private documents, so they live in retrieval_gold.local.json,
which is never committed; the corpus itself is private in any case.

Methods, all on the same corpus:
  m9        thotbook-know ask (concept space, M9)
  bm25      Okapi BM25 (k1 = 1.2, b = 0.75) on the extracted text
  tfidf     TF-IDF cosine
  title     token overlap with title + file name
  random    uniform ranking (mean of 200 draws)
  dense     nomic-embed-text (137M parameters, local) cosine on the first
            2000 characters
  rrf       reciprocal rank fusion of bm25 and dense (k = 60), the M4 design
  m9+bm25   reciprocal rank fusion of m9 and bm25
  bm25math  the formula specialist: BM25 after mapping every math glyph to
            its LaTeX name on both sides (gamma, partial, hbar, int...), so a
            formula typed in Unicode meets the same formula written in LaTeX
            or extracted from a PDF; zero parameters
  routed    a deterministic dispatcher: queries containing math glyphs go to
            RRF(bm25math, dense), the others to RRF(bm25, dense)

95% CIs: bootstrap over queries (B = 2000, seed 7). Queries are exchangeable
- there is no time order - so the block length is 1, not the l ~ 21 used
for time series elsewhere in the paper.

    python retrieval_bench.py ~/.thotcloud/knowledge ../../../target/release/thotbook-know > retrieval.json
"""
import json
import math
import os
import random
import re
import subprocess
import sys
import urllib.request
from collections import Counter

QUERIES = [
    # (kind, query); the relevant documents of query i are in retrieval_gold.local.json
    ('text', 'Dirac equation plane wave spinors negative energy solutions'),
    ('text', 'supermanifold odd coordinates sheaf of supercommutative algebras'),
    ('text', 'super Poincare algebra supersymmetry generators Golfand Likhtman'),
    ('text', 'brisure spontanée de symétrie électrofaible mécanisme de Higgs'),
    ('text', 'loop representation knot theory quantum gravity Wilson loops'),
    ('text', 'Casimir effect parallel plates negative vacuum energy'),
    ('text', 'Wheeler-DeWitt equation minisuperspace factor ordering'),
    ('text', 'Yang-Mills mass gap non-abelian gauge theory'),
    ('text', 'Dirac magnetic monopole charge quantization Aharonov-Bohm'),
    ('text', 'graphene massless Dirac fermions Fermi velocity'),
    ('text', 'membership inference attack on federated learning'),
    ('text', 'physics-informed neural network trained on CPU'),
    ('math', '{γ^μ, γ^ν} = 2 η^{μν}'),
    ('math', '(i γ^μ ∂_μ − m) ψ = 0'),
    ('math', 'R(U)_ij = 1/2 Tr(σ_i U σ_j U†)  SU(2) → SO(3)'),
    ('math', '∫ dθ θ = 1  Berezinian Ber'),
    ('math', '{Q_α, Q̄_β} = 2 σ^μ P_μ'),
    ('math', 'Ĥ Ψ[h_ij] = 0  G_ijkl π^ij π^kl − √h R = 0'),
    ('math', 'E/A = −π² ħ c / (720 d³)'),
    ('math', 'S = k/4π ∫ Tr(A ∧ dA + 2/3 A ∧ A ∧ A)'),
    ('math', 'e g = n ħ c / 2'),
    ('math', 'E(k) = ± ħ v_F |k|   H = ħ v_F (σ_x k_x + σ_y k_y)'),
    ('math', 'L = −1/4 F^a_μν F^aμν   F = dA + [A, A]'),
    ('math', 'W[γ] = Tr P exp ∮_γ A'),
]

TOK = re.compile(r"[\wͰ-Ͽ∀-⋿]+", re.UNICODE)


GLYPH = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "η": "eta",
         "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "π": "pi", "ρ": "rho",
         "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "gamma",
         "Δ": "delta", "Θ": "theta", "Λ": "lambda", "Σ": "sigma", "Φ": "phi", "Ψ": "psi",
         "Ω": "omega", "ħ": "hbar", "∂": "partial", "∫": "int", "∮": "oint", "∑": "sum",
         "∇": "nabla", "√": "sqrt", "∧": "wedge", "⊗": "otimes", "†": "dagger", "∞": "infty",
         "±": "pm", "≈": "approx", "→": "to", "Ĥ": "hat"}
MATH = re.compile("[" + "".join(GLYPH) + "=^_{}]")


def tokenize_math(s):
    for k, v in GLYPH.items():
        s = s.replace(k, " " + v + " ")
    return [t for t in re.findall(r"[a-z]+", s.lower()) if len(t) > 1]


def tokenize(s):
    return [t for t in TOK.findall(s.lower()) if len(t) > 1 or not t.isascii()]


def is_gold(rel, pats):
    b = os.path.basename(rel).lower()
    return any(p in b for p in pats)


def metrics(ranked, pats, n_gold):
    rel = [is_gold(r, pats) for r in ranked[:10]]
    first = next((i + 1 for i, x in enumerate(rel) if x), None)
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(rel) if x)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, n_gold)))
    return {"hit1": float(rel[:1] == [True]), "hit5": float(any(rel[:5])),
            "mrr": 1 / first if first else 0.0, "p5": sum(rel[:5]) / 5,
            "ndcg10": dcg / idcg if idcg else 0.0}


def rrf(*rankings, k=60):
    s = Counter()
    for r in rankings:
        for i, d in enumerate(r):
            s[d] += 1 / (k + i + 1)
    return [d for d, _ in s.most_common()]


def embed(texts, url="http://127.0.0.1:11434/api/embed", model="nomic-embed-text"):
    out = []
    for i in range(0, len(texts), 32):
        body = json.dumps({"model": model, "input": texts[i:i + 32]}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        out += json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]
    return out


def cos(a, b):
    na = math.sqrt(sum(x * x for x in a)) or 1
    nb = math.sqrt(sum(x * x for x in b)) or 1
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def boot(vals, B=2000, seed=7):
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [means[int(0.025 * B)], means[int(0.975 * B) - 1]]


def main(state, know_bin):
    docs = json.load(open(os.path.join(state, "docs.json")))["docs"]
    texts, rels, titles, ids = [], [], [], []
    for d in docs:
        p = os.path.join(state, "text", d["id"] + ".txt")
        if not os.path.exists(p):
            continue
        texts.append(open(p, errors="ignore").read())
        rels.append(d["rel"])
        ids.append(d["id"])
        titles.append((d.get("title") or "") + " " + os.path.basename(d["rel"]))
    N = len(texts)
    tfs = [Counter(tokenize(t)) for t in texts]
    mtfs = [Counter(tokenize_math(t)) for t in texts]
    mdf = Counter()
    for tf in mtfs:
        mdf.update(tf.keys())
    midf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in mdf.items()}
    mlens = [sum(tf.values()) for tf in mtfs]
    mavg = sum(mlens) / N
    df = Counter()
    for tf in tfs:
        df.update(tf.keys())
    idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    lens = [sum(tf.values()) for tf in tfs]
    avg = sum(lens) / N
    norms = [math.sqrt(sum((c * idf[w]) ** 2 for w, c in tf.items())) or 1 for tf in tfs]

    def bm25(q):
        qt = tokenize(q)
        sc = []
        for i, tf in enumerate(tfs):
            s = 0.0
            for w in qt:
                f = tf.get(w, 0)
                if f:
                    s += idf[w] * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * lens[i] / avg))
            sc.append(s)
        return [rels[i] for i in sorted(range(N), key=lambda i: -sc[i])[:50]]

    def bm25math(q):
        qt = tokenize_math(q)
        sc = []
        for i, tf in enumerate(mtfs):
            s = 0.0
            for w in qt:
                f = tf.get(w, 0)
                if f:
                    s += midf[w] * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * mlens[i] / mavg))
            sc.append(s)
        return [rels[i] for i in sorted(range(N), key=lambda i: -sc[i])[:50]]

    def tfidf(q):
        qt = Counter(tokenize(q))
        qn = math.sqrt(sum((c * idf.get(w, 0)) ** 2 for w, c in qt.items())) or 1
        sc = [sum(c * idf.get(w, 0) * tfs[i].get(w, 0) * idf.get(w, 0) for w, c in qt.items()) / (qn * norms[i])
              for i in range(N)]
        return [rels[i] for i in sorted(range(N), key=lambda i: -sc[i])[:50]]

    ttoks = [set(tokenize(t)) for t in titles]

    def title(q):
        qt = set(tokenize(q))
        sc = [len(qt & tt) for tt in ttoks]
        return [rels[i] for i in sorted(range(N), key=lambda i: -sc[i])[:50]]

    def m9(q):
        out = subprocess.run([know_bin, "ask", "--top", "20", "--json", q], capture_output=True, text=True, check=True)
        return [h["doc"]["rel"] for h in json.loads(out.stdout)["hits"]]

    # The cache is keyed by document id: the corpus agent rewrites docs.json
    # (and its order) as it learns, so a positional cache would misalign.
    cache = os.environ.get("EMBED_CACHE")
    known = json.load(open(cache)) if cache and os.path.exists(cache) else {}
    if not isinstance(known, dict):
        known = {}
    todo = [i for i in range(N) if ids[i] not in known]
    if todo:
        sys.stderr.write(f"embedding {len(todo)} of {N} documents with nomic-embed-text...\n")
        for i, v in zip(todo, embed([(titles[i] + "\n" + texts[i][:2000]) for i in todo])):
            known[ids[i]] = v
        if cache:
            json.dump(known, open(cache, "w"))
    dvec = [known[ids[i]] for i in range(N)]
    qvec = embed(["search_query: " + q for _, q in QUERIES])

    def dense(qi):
        sc = [cos(qvec[qi], v) for v in dvec]
        return [rels[i] for i in sorted(range(N), key=lambda i: -sc[i])[:50]]

    rng = random.Random(11)
    per = {m: [] for m in ["m9", "bm25", "tfidf", "title", "random", "dense", "rrf", "m9+bm25", "bm25math", "routed"]}
    gold = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval_gold.local.json")))["gold"]
    for qi, (kind, q) in enumerate(QUERIES):
        pats = gold[str(qi)]
        n_gold = sum(is_gold(r, pats) for r in rels)
        r = {"m9": m9(q), "bm25": bm25(q), "tfidf": tfidf(q), "title": title(q), "dense": dense(qi)}
        r["rrf"] = rrf(r["bm25"], r["dense"])
        r["m9+bm25"] = rrf(r["m9"], r["bm25"])
        r["bm25math"] = bm25math(q)
        r["routed"] = rrf(r["bm25math"], r["dense"]) if MATH.search(q) else r["rrf"]
        for m, ranked in r.items():
            per[m].append(dict(metrics(ranked, pats, n_gold), kind=kind))
        draws = [metrics(rng.sample(rels, 10), pats, n_gold) for _ in range(200)]
        per["random"].append(dict({k: sum(d[k] for d in draws) / 200 for k in draws[0]}, kind=kind))

    summary = {}
    for m, rows in per.items():
        summary[m] = {}
        for subset in ["all", "text", "math"]:
            sel = [x for x in rows if subset == "all" or x["kind"] == subset]
            summary[m][subset] = {k: {"mean": sum(x[k] for x in sel) / len(sel), "ci95": boot([x[k] for x in sel])}
                                  for k in ["hit1", "hit5", "mrr", "p5", "ndcg10"]}
    diffs = {}
    for m in ["bm25", "dense", "rrf", "m9+bm25"]:
        d = [a["mrr"] - b["mrr"] for a, b in zip(per["m9"], per[m])]
        diffs["m9-" + m] = {"mean": sum(d) / len(d), "ci95": boot(d)}
    for m in ["rrf", "m9", "bm25"]:
        d = [a["mrr"] - b["mrr"] for a, b in zip(per["routed"], per[m])]
        diffs["routed-" + m] = {"mean": sum(d) / len(d), "ci95": boot(d)}
        dm = [a["mrr"] - b["mrr"] for a, b in zip(per["routed"], per[m]) if a["kind"] == "math"]
        diffs["routed-" + m + "-math"] = {"mean": sum(dm) / len(dm), "ci95": boot(dm)}
    # No ranked file names in the output: they would publish what the private
    # corpus contains (see the egress invariant of M9).
    try:   # the M9 index is live: record which state this run measured (counts only)
        st = json.loads(subprocess.run([know_bin, "stats"], capture_output=True, text=True).stdout)
        index_state = {k: st[k] for k in ("documents", "learnt", "by_status") if k in st}
    except Exception:
        index_state = None
    json.dump({"n_docs": N, "n_queries": len(QUERIES), "m9_index": index_state, "summary": summary,
               "paired_mrr_diff": diffs, "per_query": per}, sys.stdout, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]), sys.argv[2])
