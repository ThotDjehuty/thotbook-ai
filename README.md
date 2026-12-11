> **EDUCATIONAL PURPOSE ONLY** — This software is provided strictly for
> research, learning, and academic exploration. It is not intended for
> production use, commercial deployment, or any application where failure
> could cause harm. Use at your own risk.

<div align="center">

<img src="docs/source/_static/logo_thot_transparent.png" alt="thotbook-ai" width="360">

# thotbook-ai

[![Docs](https://readthedocs.org/projects/thotbook-ai/badge/?version=latest)](https://thotbook-ai.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-yellow.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org/)
[![Tests](https://img.shields.io/badge/tests-89%20passing-brightgreen.svg)](#)
[![Clippy](https://img.shields.io/badge/clippy-clean-brightgreen.svg)](#)

</div>


> **A private, local-first LLM training-to-serving pipeline in Rust.**
> Ingest your own knowledge corpus → tokenize → fine-tune → retrieve → serve
> an OpenAI-compatible private model. CPU-friendly, redaction-first,
> lakehouse-native.

---

## Overview

thotbook-ai turns your private documents, research notes, session transcripts
and paper indexes into a *personal language model* — fully on your own
hardware. It is built as six focused Rust crates wired together by a Polarway
Delta lakehouse:

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)"
          srcset="docs/diagrams/thotbook_pipeline_dark.svg">
  <source media="(prefers-color-scheme: light)"
          srcset="docs/diagrams/thotbook_pipeline.svg">
  <img alt="thotbook-ai pipeline: ingestion (M1 corpus ingest, M2 tokenize) feeds training (M3 LoRA, M4 RAG/HNSW) feeds serving (M5 OpenAI-compatible API, M7 llm-auto orchestration). The M6 citation crawler returns references to the corpus, and every stage reads and writes a versioned SQLite / Apache Arrow / Delta Lake substrate."
       src="docs/diagrams/thotbook_pipeline.svg" width="100%">
</picture>

</div>

Every stage reads from / writes to an **Apache Arrow → Delta Lake** lakehouse
(`data/lakehouse`), so any step can be re-run idempotently without losing data.

| Milestone | Crate | Purpose | Status |
| --- | --- | --- | --- |
| M1 | `llm-corpus` | Redact + ingest SQLite sources (sessions, papers, notebooks, equations, arxiv) into Delta tables | ✅ implemented |
| M2 | `llm-tokenize` | Tokenize lakehouse tables into sharded Arrow IPC training files | ✅ implemented |
| M3 | `llm-train` | CPU LoRA fine-tuning with real forward/loss computation | ✅ implemented |
| M4 | `llm-rag` | Embeddings + HNSW retrieval over the corpus | ✅ implemented |
| M5 | `llm-serve` | Private OpenAI-compatible Qwen3-8B server (candle, CPU) + `/v1/embeddings` | ✅ implemented |
| M6 | `llm-corpus` (crawler) | arXiv reference-closure citation crawler → `datasets.citations` | 🚧 planned |
| **M7** | `llm-auto` | **Autonomous orchestration**: task decomposition, sub-agents, self-training, paper generation | ✅ implemented |
| **M8** | `llm-video` | **Video → knowledge**: information-geometric topic extraction, course/paper synthesis, ThotCloud Research zoom, semantic video discovery | ✅ implemented |
| **M9** | `llm-knowledge` (+ `-py`) | **Learnt corpus**: concept space (randomised SVD), summaries that minimise reconstruction loss, TDA links (optimiz-rs), egress filter against membership inference, private per-researcher spaces | ✅ implemented |
| **M10** | `llm-router` | **Agent runtime**: picks the free local models that fit in host memory (several at once), one OpenAI-compatible endpoint; ThotBook-AI as an opencode agent | ✅ implemented |

## Design principles

- **Private by design.** Content is redacted at ingest time
  (`redact.rs` / `redact.py`, parity with the JS reference implementation).
  A write-time leak audit refuses to append any row that still contains
  secrets after redaction.
- **CPU-only.** No GPU required — the whole pipeline targets a 32 GB RAM
  laptop. Quantization and LoRA keep training and inference feasible on CPU.
- **Lakehouse-native.** Every stage produces versioned, queryable Delta
  tables (time-travel included) instead of ad-hoc files.
- **OpenAI-compatible surface.** Drop-in replacement for
  `POST /v1/chat/completions` on your own model.
- **Parity everywhere.** The redaction rules and tokenizer defaults are kept
  in lock-step between Rust, Python and the JS reference implementation.
- **Autonomous research.** Self-improving LLM that can decompose tasks, train
  on its own outputs, and generate research papers without external model dependencies.

## Repository layout

```text
thotbook-ai/
├── Cargo.toml                  # workspace root (14 members)
├── crates/
│   ├── llm-corpus/             # M1: SQLite → redacted Arrow → Delta
│   ├── llm-tokenize/           # M2: tokenizer + sharded Arrow IPC
│   ├── llm-train/              # M3: QLoRA SFT (placeholder → in dev)
│   ├── llm-rag/                # M4: embeddings + HNSW (placeholder → in dev)
│   ├── llm-serve/              # M5: axum OpenAI-compatible server
│   ├── llm-video/              # M8: video → topics (Fisher–Rao), course, discovery
│   ├── llm-knowledge/          # M9: learnt corpus, TDA links, egress, --space (thotbook-know)
│   ├── llm-knowledge-py/       # M9: Python bindings (maturin)
│   ├── llm-router/             # M10: memory-aware model router (thotbook-router)
│   └── llm-cli/                # unified CLI entrypoint (placeholder)
├── python/thotbook_ai/          # thin Python connectors (polars/pyarrow)
├── data/                       # lakehouse + tokenized shards (gitignored)
└── docs/                       # Sphinx docs (ReadTheDocs)
```

## Requirements

- **Rust** 1.92+ (stable)
- **Python** 3.10+ (only for the optional Python connectors)
- 16 GB+ RAM recommended (32 GB for M3 training / M5 Qwen3-8B serving)
- macOS or Linux

> **Note on `polarway-lakehouse`.** The workspace resolves
> `polarway-lakehouse` from a sibling checkout via a path dependency
> (`../polarway/polarway-lakehouse`). It is a private companion crate
> (Delta lakehouse primitives: `DeltaStore`, `ensure_table`, `append`,
> `scan`, `sql`, `compaction`). Check it out next to this repository and
> `cargo build` will resolve it. Everything else is crates.io.

## Quick start

```sh
# 1. Build the pipeline binaries
cargo build --release

# 2. Ingest SQLite sources into the lakehouse (redacts, refuses leaked rows)
cargo run --release -p llm-corpus -- ingest \
  --historia  /path/to/historia.db \
  --thotbook  /path/to/thotbook.db \
  --lakehouse data/lakehouse
# → writes datasets.sessions, datasets.corpus, datasets.equations, datasets.citations

# 3. Tokenize a lakehouse table into training shards
#    (downloads the Qwen3 tokenizer on first use)
cargo run --release -p llm-tokenize -- tokenize \
  --lakehouse data/lakehouse \
  --table datasets.sessions

# 4. Serve the private model (OpenAI-compatible, http://localhost:8100)
cargo run --release -p llm-serve -- --model-dir data/models/qwen3-8b
```

The tokenizer is fetched automatically on first use:
`https://huggingface.co/Qwen/Qwen3-4B/resolve/main/tokenizer.json`
→ `data/tokenizers/qwen3-tokenizer.json`.

### Example ingest output

```text
2026-08-09 INFO  llm_corpus: starting ingest
2026-08-09 INFO  rows=342 version=1 "wrote sessions"
2026-08-09 INFO  rows=256 version=1 "wrote corpus"
2026-08-09 INFO  rows=1943 version=1 "wrote equations"
2026-08-09 INFO  rows=60 version=1 "wrote citations"
2026-08-09 INFO  llm_corpus: ingest complete
```

Leaked rows (secrets still present after redaction) are reported and the
write is refused — the lakehouse never sees them.

## OpenAI-compatible server (M5)

`llm-serve` runs a **Qwen3-8B** model via `candle` with a seeded
greedy / temperature / top-p sampler, wrapped in an axum HTTP server.

| Endpoint | Description |
| --- | --- |
| `GET /health` | liveness probe |
| `GET /v1/models` | model id (e.g. `Qwen/Qwen3-8B`) |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion |

```sh
curl http://localhost:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Explain a Hawkes process."}],"temperature":0.7}'
```

Configuration is env-driven with sane defaults; every setting can be
overridden by CLI flags:

| Env var | Default | Description |
| --- | --- | --- |
| `LLM_SERVE_MODEL_ID` | `Qwen/Qwen3-8B` | HF model id (shown in `/v1/models`) |
| `LLM_SERVE_MODEL_DIR` | `data/models/qwen3-8b` | dir with `config.json` + `*.safetensors` |
| `LLM_SERVE_TOKENIZER_PATH` | `data/tokenizers/qwen3-tokenizer.json` | tokenizer file |
| `LLM_SERVE_HOST` | loopback only | bind interface |
| `LLM_SERVE_PORT` | `8100` | bind port |
| `LLM_SERVE_MAX_TOKENS` | `512` | default generation length |
| `LLM_SERVE_TEMPERATURE` | `0.7` | sampling temperature (0 = greedy) |
| `LLM_SERVE_TOP_P` | `0.9` | nucleus sampling |

Download the weights with:

```sh
huggingface-cli download Qwen/Qwen3-8B-Instruct --local-dir data/models/qwen3-8b
```

## Python connectors

Thin, build-free Python connectors that shell out to the compiled Rust
binaries and read results with **polars** — plus a `ChatClient` for the
local server:

```python
from thotbook_ai import ChatClient, CorpusClient, load_tokenizer, tokenize_doc, redact_secrets

# Local open-source chat — no API key, no billing, free by design.
with ChatClient() as assistant:            # http://localhost:8100/v1, Qwen/Qwen3-8B
    if assistant.is_online():
        reply = assistant.ask("Give one line of Kähler geometry intuition.")
        print(reply.text)

client = CorpusClient()              # defaults to data/lakehouse
client.tables()                      # ['datasets.citations', 'datasets.corpus', ...]
df = client.read("datasets.sessions")  # polars.DataFrame

redact_secrets("token=abc123")       # 'token=[REDACTED]'
contains_secrets("token=[REDACTED]") # False
```

```sh
pip install -e python/thotbook_ai
python -m thotbook_ai tables
python -m thotbook_ai health     # server status
python -m thotbook_ai chat "What is a fibration?"   # local inference
```

## ThotBook-AI as an opencode agent (M10)

```sh
make ollama-install      # Ollama's signed build (macOS) — or install it your way
make router-pull         # the free models this host can run, best of each family
make router-plan         # what fits in memory now, what runs together
make router-install      # always-on router (launchd) + the opencode agent
opencode run --agent thotbook-ai "…"     # or Tab to the agent in the TUI
```

`thotbook-router` serves `http://localhost:8190/v1`. With `model:
"thotbook-ai"` it chooses, per request, among the **free, local** models the
host can hold **now**:

* **Memory first, mandatory.** Available memory (macOS `vm_stat`, Linux
  `MemAvailable`) minus a reserve (3 GB) is the budget. Each model is sized
  as weights + KV cache for the context (16k, q8_0 cache) + buffers, or by its
  measured size once loaded. The plan keeps the best tool-capable model, then
  every other model that still fits — they run **side by side**, and a
  request goes to the best *idle* one, so concurrent requests use several
  models. A model that is not resident is loaded only after idle ones are
  unloaded to make room; if it still does not fit, the answer is **507**,
  never swap.
* **Free and local only.** Ollama (llama.cpp) runs the GGUF models —
  Llama 3.2, Phi-4 mini, Granite 3.3, Mistral, Gemma 3, Qwen…; hosted
  (`-cloud`) models are never used. AmentI (`llm-serve`, with the learnt
  corpus) is listed as `amenti`.
* **No OpenAI model, ever**: GPT, o-series, Codex, gpt-oss weights and
  OpenAI endpoints are refused in code (router, `thotbook-know --llm`).
* **opencode's free models too.** `make opencode-agent` also installs one
  helper subagent per *free* opencode (Zen) model with tool calling and a
  disclosed, non-OpenAI vendor (DeepSeek, NVIDIA Nemotron, Xiaomi MiMo,
  Tencent Hy, …; undisclosed "stealth" models are left out). The agent fans
  independent sub-tasks out to several of them in parallel; they are hosted,
  so they get public material and code only — `thotbook-know` is denied to
  them and the MCP answers them public-only.
* **Agents need tools**: requests that carry tools only go to tool-capable
  models. Streaming answers send headers at once and keep-alive comments while
  a CPU model reads a long prompt, so clients do not time out.

* **Memory pressure beats arithmetic.** When the kernel reports pressure, or
  the host swaps in more than 2 000 pages/s, the plan freezes to what is
  already resident; above 10 000 pages/s idle models are unloaded. A model
  that fits on paper but is paged in from swap does not fit.

`GET /v1/router/status` shows the plan; `make opencode-agent` (re)writes the
opencode provider `thotbook` and installs the agent.

**The host matters.** The development laptop once
evaluated a 10.8k-token agent prompt at 3.4 tok/s — nearly an hour before the
first token — because a file-synchronisation client stuck in a retry loop held
the CPU at 52 % of nominal speed; stopping it restored full speed within
seconds. CPU-only throughput claims need an uncontended host, so heavy
services now run on a dedicated cloud VM.

## The learnt corpus (M9)

`thotbook-know` (crate `llm-knowledge`) learns a research corpus — PDFs,
LaTeX, Markdown, notebooks — into a concept space any model can be questioned
about: ~1 100-byte chunks, sublinear tf-idf over unigrams and bigrams, a
randomised SVD with k = 128 axes, summaries that minimise reconstruction loss,
and document links weighted by persistent homology (optimiz-rs).

```sh
make know-backfill                      # learn everything, then fit
make know-ingest FILE=path/to/paper.pdf # fold one file in
make know-ask Q='what is hep-th/9902115 about?'
target/release/thotbook-know stats      # counts and model facts
```

Every document is **public** (an arXiv paper, open-source docs, or declared
public), **private** (the default) or **restricted**. Anything that leaves the
machine — MCP tool results, a hosted model — sees public documents only, and
cannot tell that anything else exists: results are over-fetched, filtered and
then truncated, ranks replace scores, a hidden document answers like a missing
one, and remote queries are rate-limited and logged. Shared training shards
hold public documents only; `--space DIR` learns one researcher's corpus alone.
On the author's laptop the deployed corpus has 1 380 registered documents,
1 317 learnt (136 public, 806 private, 375 restricted), 27 765 chunks and a
34 000-term vocabulary. Details: `crates/llm-knowledge/README.md`,
`docs/source/knowledge.rst`.

## A free Copilot, built by us

thotbook-ai is the model side of the HFThot Research Lab toolset: the
same corpus pipeline that ingests our sessions, notebooks and paper indexes
can fine-tune (`llm-train`) and serve a **local, open-source, CPU-only**
assistant — no subscription, no data leaving the machine. It is open-source
(Apache 2.0 weights, MIT/Apache code), free by principle (public research,
no vendor lock-in) and free by design (local-first, private).

## Testing

```sh
cargo test --workspace   # 89 tests: llm-serve (22), llm-ingest (15), llm-train (15),
                         #   llm-rag (13), llm-tokenize (10), llm-corpus (9),
                         #   llm-auto (4), llm-salviers (1)
                         # llm-train/llm-rag include characterization suites that
                         # pin two known defects - see notebooks/08 and loss.rs
pytest python/thotbook_ai/tests   # ChatClient mock + live integration (live auto-skips when server offline)
```

The redaction suite keeps Rust, Python and the JS reference in parity, and
`llm-serve` includes live HTTP tests against the running axum router.

## Getting a model

The Makefile reads live sizes from the HuggingFace API, measures your actual
bandwidth, and tells you whether a model fits this machine *before* you commit
to the download:

```sh
make models                             # size, ETA, and "does it fit 32 GB"
make plan-model  MODEL=dllama-qwen3-8b  # the plan only
make setup-model MODEL=dllama-qwen3-8b  # same plan, then y/N, then download
make doctor                             # installed / running / reachable
```

Two backends, and the difference matters:

| Backend | Path | Format | Notes |
| --- | --- | --- | --- |
| `candle` | `crates/llm-serve` | F16 safetensors | Qwen3 architecture only; peak RSS is ~2x the weights, so 4B is the practical ceiling on 32 GB |
| `dllama` | `../distributed-llama-cloudnostic` | 4-bit q40 | the only way to run a real 8B here; tensor-parallel over 2^n nodes; **inference only, no backward pass** |

```sh
make serve MODEL=qwen3-1.7b                    # candle, :8100
make dllama-serve MODEL=dllama-qwen3-8b        # 4-bit, :9990
make opencode-register MODEL=dllama-qwen3-8b   # add to opencode.json
```

## Training on your own history

```sh
make historia-db        # index the session files into a clean SQLite
make train-historia     # ingest -> tokenize -> CPU LoRA, end to end
```

`make historia-db` exists because the `historia-mcp` copy of `historia.db` is
truncated at exactly 1,000,000,000 bytes and fails `pragma integrity_check`;
the session files themselves are intact, so the index is rebuilt from those.

## Video → course, paper, and the next video (M8)

`llm-video` turns a YouTube URL into a navigable map of what is actually said
in it, and then into something you can read, extend, or search with.

```sh
make video-demo                                    # the whole chain, offline
make video-analyse  VIDEO=https://youtu.be/<id>    # topics, ruptures, references
make video-course   VIDEO=<id>                     # course.md   (PAPER=1 -> .tex)
make video-zoom     VIDEO=<id> TOPIC_ID=2 QUESTION="..."
make video-discover VIDEO=<id> TOPIC_IDS=1,2       # the closest videos
```

**How it decides.** Each ~45 s window of transcript is embedded and projected
onto the simplex `Δ^K` of the video's own topics, as the posterior of a von
Mises–Fisher mixture. That simplex is a statistical manifold, and the Fisher
information metric is its natural geometry, so every structural question
becomes a measurement on it:

| Question | Measurement |
| --- | --- |
| Where does a chapter start? | Local maxima of `d_FR(p_left, p_right)` between the Fréchet means either side of the cut |
| How fast is the speaker moving between ideas? | Arc length per second, `d_FR(p_t, p_{t+1}) / Δt` |
| Is this passage a digression? | `d_FR(p_span, p_video)` against the video's barycentre |
| Does another video cover the same ground? | `shape × coverage`: `1 - d_FR/π` on the topical coordinates, times the mass that is not background |

with `d_FR(p,q) = 2 arccos Σ_k √(p_k q_k)`, the geodesic distance of the Fisher
metric. The simplex carries an extra **background** coordinate, calibrated from
the mean similarity between distinct anchors, so "about none of these topics"
is its own place on the manifold rather than the centre of it — without it, a
video spread thinly over everything out-ranks one that covers a topic deeply.

**The model never decides the structure.** Clustering and segmentation are
unsupervised and reproducible for a fixed seed; the LLM only names the regions
and writes the prose. Changing model changes the wording, never the chapters.

**Everything degrades instead of failing.** No `yt-dlp` → the player API; no
embedding server → a hashed lexical embedder; no language model → TF-IDF
labels. The output always states which path produced it, and `make video-demo`
runs the full chain with none of the three.

**Zoom** takes a span or a topic and queries the private corpus — the same
`chunks.jsonl` that `thotbook ingest` writes, or a ThotCloud Research endpoint
— then writes a brief that keeps *what the video says* and *what the corpus
says* visibly apart. Every claim in a generated course carries the timecode it
came from.

**Captions and names.** Only captions and metadata are fetched, never audio or
video. Tracks are asked for in a fixed order — human subtitles, then the
speech-recognition track of the video's own audio language (read from its
metadata), then those of the wanted languages, translations last — because a
dubbed video carries one "original" track per dub and translated tracks are
the ones that get rate-limited. Proper nouns the recogniser misheard are set
right from the video's title, tags and chapter titles (`names.rs`), and only
under four conditions at once, since a wrong correction is worse than a
misspelling.

**On a real video.** The analysis of *Paul Dirac: 10 Times his fellow
Physicists gave their thoughts of the Man* (YouTube `swgDMpRgvkI`, 5 min 43 s)
is the starting point of the article
[*Paul Dirac, or the Art of Taking Square Roots*](https://hfthot-lab.eu/blog/paul-dirac-square-roots.html)
(9 December 2026). From the run's own artifacts: 17 windows of 30 s, three
topics holding 31.8 / 20.1 / 18.9 % of the speech (29.1 % resembles none), 10
name-repair rules correcting 25 tokens (*Drack*, *Durac*, *Draq*, *Derak* →
Dirac; *Fineman* → Feynman; …), a concept graph of 58 nodes and 348 links, and
a semantic speed whose three largest steps fall on three of the ten published
chapter boundaries. The boundary detector cut nothing on so short a video, so
the course is a single chapter, and with no language model reachable it marks
itself unpublishable — the article uses the measurements, not generated prose.
Paper §5 and `papers/thotbook_ai_arxiv.pdf` give the full table. To redo it
(needs `yt-dlp` and a local embedding server such as Ollama's
`nomic-embed-text`):

```sh
cargo run --release -p llm-cli -- video analyse swgDMpRgvkI --out output/video --window 30
cargo run --release -p llm-cli -- video course  swgDMpRgvkI --out output/video --no-llm --no-mcp --graph
```

## The runnable guide

`notebooks/08_thotbook_ai_guide.ipynb` is the single executable reference:
which tests pass, the equations behind training and retrieval each paired with
the line that implements it, five benchmarks measured on your own host, and the
ordered steps to train and then use the model. Every number in it is produced
by the cell above it.

```sh
cd notebooks && ../.venv/bin/python build_nb08_guide.py   # rebuilds + re-executes
```

## Reproducing the paper

```sh
make verify-paper       # every falsifiable claim, with evidence
```

Each claim comes back `PASS` (measured here), `FAIL` (measured, contradicts
the paper), `BLOCKED` (needs weights, a labelled set, or the second node) or
`ABSENT` (the paper describes machinery this tree does not contain). The
command exits non-zero if anything is `FAIL` or `ABSENT`, so CI can gate on
it. Run it before citing a number from `papers/thotbook_ai_arxiv.pdf`.

**Hardware.** Every measurement in the paper was taken on one laptop: a
6-core / 12-thread Intel Core i9-8950HK, 32 GB of RAM, no GPU, macOS. The
two-node campaign adds a 4-core cloud VM.

## Documentation

Full documentation is hosted on **ReadTheDocs**:
**https://thotbook-ai.readthedocs.io/** — see the `docs/` folder for the
Sphinx sources. Sibling projects: [optimiz-rs](https://optimiz-r.readthedocs.io/)
(numerical primitives) and [Polarway](https://polarway.readthedocs.io/)
(lakehouse / streaming).

## Roadmap

- **M3 `llm-train`** — CPU QLoRA SFT of Qwen3-4B on the tokenized corpus,
  reusing the LoRA / Q4-quantization math in `optimiz-rs`.
- **M4 `llm-rag`** — corpus embeddings + HNSW retrieval (the HNSW index is
  already exercised as a reusable primitive).
- **M6 citation crawler** — arXiv reference-closure to enrich
  `datasets.citations` edges.
- **`llm-cli`** — a single entrypoint orchestrating the whole pipeline.

## License

MIT OR Apache-2.0 (see `LICENSE`).
