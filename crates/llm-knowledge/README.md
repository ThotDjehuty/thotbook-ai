# llm-knowledge — learn the research corpus

Every document under `ThotCloud/data/files/HFThot-Research`, the Quartz wiki
(`quartz-wiki/content`) and the pages of the ThotBook wiki becomes a learnt
representation that AmentI — or any model — can be questioned about.

```text
 file ─► text cache ─► tf-idf chunks ─► randomised SVD (k axes) ─► concept space
                                                             │
   summary  = sentences minimising reconstruction loss ◄────┤
   concepts = key terms + latent axes + adjacent terms ◄────┤
   links    = cosine × H0 continents × spectral communities │
              × bottleneck distance (optimiz-rs TDA)   ◄────┘
```

| Output | Where |
|---|---|
| One folder per document: `representation.json`, `<slug>.md`, `<slug>.tex`, `adjacent.json`, `references.json` | `ThotCloud/data/files/HFThot-Research/_thotbook/<project>/<dir>/<slug>/` (thot-fs volume; the ThotBook wiki re-indexes it within 30 s) |
| Corpus map (`README.md`, `corpus.json`) | `…/_thotbook/` |
| Delta tables `knowledge_documents`, `knowledge_links`, `knowledge_axes` | `data/lakehouse/` |
| Supervised samples (tenant-tagged) | `~/.thotcloud/knowledge/shards/*.jsonl` |
| Model + retrieval index + text cache + restricted folders | `~/.thotcloud/knowledge/` (`$THOTBOOK_KNOWLEDGE_DIR`), outside the catalogued workspace |

## Use

```bash
make know-backfill                       # everything, newest first, then fit
make know-ingest FILE=…/new-paper.pdf    # fold one file in (seconds)
make know-retrain                        # re-fit the concept space on CPU
make know-ask Q='what is hep-th/9902115 about?'
make know-chat                           # interactive (LLM=1 to phrase answers)
make know-agent-install                  # learn new files every 5 minutes
make know-train                          # LoRA on the samples (thotbook train)
```

## Model-agnostic

* The concept space is fitted from the corpus itself; no language model is
  needed to learn a document.
* `llm-serve` (AmentI) injects the learnt context into every chat request
  (`LLM_SERVE_KNOWLEDGE_DIR`, default `~/.thotcloud/knowledge`) and reloads it when the
  index changes, and can merge a trained head LoRA (`--lora-dir`).
* `thotbook-know ask --llm` phrases answers with any OpenAI-compatible endpoint
  (`THOTBOOK_LLM_URL`, `THOTBOOK_LLM_MODEL`, `THOTBOOK_LLM_KEY`): llm-serve,
  Ollama, vLLM — never an OpenAI model or endpoint (refused in code).
* MCP clients (Claude Code, opencode, …) use `thotbook_knowledge_ask`,
  `_doc`, `_ingest`, `_stats` from `thotbook-research-mcp`.

## How the pieces are defined

* **Reconstruction loss of a chunk** `x` (unit tf-idf vector): `1 − ||x V||²`,
  the share of it the k concept axes cannot express. `V` is the rank-k right
  singular basis of the chunk matrix, which minimises the summed loss.
* **Summary**: greedy column-subset selection over the document's sentence
  vectors; reported loss = residual energy / total, with the first-`m`-sentences
  loss as a baseline.
* **Continents**: H0 persistence of the document cloud (optimiz-rs), followed
  along its merge tree; the cut is the scale with the most clusters of at least
  max(5, n/100) documents, the most persistent among ties. Checked on every
  run: optimiz-rs' H0 deaths equal the minimum-spanning-tree edge lengths.
* **Communities**: Ng–Jordan–Weiss spectral clustering of ≤ 300 super-nodes
  (H0 components at a finer scale).
* **Link weight**: `cos · (1 + ¼·same continent + ¼·same community) · (½ + ½·e^(−bottleneck/τ))`,
  bottleneck between the documents' chunk-cloud H0 diagrams, τ its median.

## Egress and membership inference

Every document has a **visibility**: `public` (an arXiv paper — by file name
or by the arXiv margin stamp, never by an id it merely cites —, open-source
docs in `THOTBOOK_PUBLIC_PROJECTS`, or declared with `visibility: public` front
matter or a `.thotbook-public` file), `restricted` (the wiki's war-gov rule) or
`private` — the default, i.e. the researcher's own, unpublished work.

* Local audiences — the terminal, `llm-serve` on loopback, Ollama/vLLM on
  loopback, LAN or tailnet — get everything.
* Remote audiences — MCP tool results, any hosted LLM, `llm-serve` bound
  beyond loopback — get **public documents only**, so nobody can learn that an
  unpublished result exists: hidden and missing documents answer identically,
  results are over-fetched then filtered then truncated (counts reveal nothing),
  ranks replace similarity scores, and remote queries are rate-limited
  (`THOTBOOK_REMOTE_QPM`, default 30/min) and logged in
  `~/.thotcloud/knowledge/audit/remote-queries.jsonl`.
* `THOTBOOK_EGRESS` = `redacted` (default: summary + one short excerpt,
  credentials/e-mails/home paths scrubbed) | `local-only` (titles, paths,
  concepts) | `open` (private documents too, never restricted ones).
* Hosted LLM endpoints are refused unless `THOTBOOK_ALLOW_REMOTE_LLM=1`.
* Training: the shared SFT set (`shards/`) holds public documents only, so the
  shared weights cannot reveal membership of unpublished work; private samples
  go to `shards-private/` (`make know-train SCOPE=private`, serve on 127.0.0.1).

## Automatic learning

`make know-agent-install` installs a launchd agent that runs
`thotbook-know watch --once` every 5 minutes (wiki index synced from the
container, new or changed files learnt, thot-fs re-indexed). macOS keeps
launchd jobs out of `~/Documents`: give Full Disk Access once to the launcher
`~/.thotcloud/bin/thotbook-agent`, which is never rebuilt, so updating
`thotbook-know` keeps the grant.

The agent also mirrors `thotbook-ai/papers/*.pdf` into
`HFThot-Research/thotbook-ai/` before each pass (`watch --mirror SRC=DEST`,
one-way, PDFs only, no deletion; `make papers-sync` does it at once).

## Private spaces (ThotBook Research)

`thotbook-know --space DIR <cmd>` learns one researcher's corpus alone:
roots `DIR/papers` and `DIR/knowledge`, outputs `DIR/_thotbook`, state
`DIR/.knowledge` — no wiki, Quartz, lakehouse or shared shards, and nothing of
the shared corpus. The ThotBook wiki runs a Linux build of it
(`make research-engine` → `thotBook_wiki/bin/thotbook-know`, built without the
`lakehouse` feature) for every account of https://hfthot-lab.eu/research/;
see `thotBook_wiki/RESEARCH.md`.

## Python

`crates/llm-knowledge-py` (`maturin develop --release`): `Knowledge().search /
doc / ask / ingest / retrain / chat`, heavy calls release the GIL.
