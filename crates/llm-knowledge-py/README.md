# thotbook-knowledge (Python)

Python face of `llm-knowledge`: the same Rust core as `thotbook-know`, the MCP
tools and `llm-serve`, so a notebook, an agent and AmentI all read one concept
space.

```bash
cd thotbook-ai/crates/llm-knowledge-py
~/miniconda3/envs/rhftlab/bin/maturin develop --release   # into the active env
```

```python
from thotbook_knowledge import Knowledge
kb = Knowledge()                       # workspace auto-detected
kb.search("chern-simons vortices")     # hits: title, file, learnt summary, concepts, excerpts
kb.doc("hep-th/9902115")               # representation: equations, topology, adjacency, references
kb.ingest("…/new-paper.pdf")           # fold in now (GIL released, all cores)
kb.retrain(k=128)                      # parallel CPU re-fit of the concept space
kb.ask("what is Dunne's paper about?", llm="http://127.0.0.1:8100/v1")   # AmentI
kb.chat()                              # interactive
```

`python -m thotbook_knowledge {ask,chat,doc,ingest,retrain,pending,watch,stats}`.

## Egress

* Local endpoints (loopback, LAN, tailnet, `*.ts.net`, `*.local`) get everything.
* A hosted provider (`https://api.openai.com/…`, …) is refused unless
  `THOTBOOK_ALLOW_REMOTE_LLM=1`; even then it only receives the context
  `THOTBOOK_EGRESS` allows: `redacted` (default; credentials, e-mails and home
  paths scrubbed, one short excerpt), `local-only` (titles, paths, concepts),
  `open` (full text). Restricted documents never leave.
* `kb.search(q, audience="remote")` shows exactly what an MCP client's model
  would receive.
