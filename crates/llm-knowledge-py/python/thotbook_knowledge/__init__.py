"""ThotBook-AI learnt corpus, from Python.

    >>> from thotbook_knowledge import Knowledge
    >>> kb = Knowledge()
    >>> kb.search("chern-simons vortices")[0]["doc"]["title"]
    >>> kb.doc("hep-th/9902115")["equations"][0]["latex"]
    >>> kb.ingest("ThotCloud/data/files/HFThot-Research/papers/physics/new.pdf")
    >>> kb.retrain(jobs=12)          # parallel CPU re-fit, GIL released
    >>> kb.ask("what does Dunne say about anyons?", llm="http://127.0.0.1:8100/v1")
    >>> kb.chat()                    # interactive

The heavy lifting is the Rust crate ``llm-knowledge`` (same code as the
``thotbook-know`` CLI, the MCP tools and ``llm-serve``), so every client sees
the same concept space.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .thotbook_knowledge_core import (  # type: ignore[import-not-found]
    Index,
    chat_completion,
    endpoint_audience,
    ingest as _ingest,
    locations as _locations,
    pending as _pending,
    retrain as _retrain,
    watch_once as _watch_once,
)

__all__ = ["Knowledge", "Index", "endpoint_audience"]

SYSTEM = (
    "You are AmentI, the ThotBook-AI research assistant. Answer from the learnt "
    "knowledge below; cite document titles; say plainly when it does not contain the answer."
)


class Knowledge:
    """One workspace's learnt corpus."""

    def __init__(self, workspace: str | os.PathLike[str] | None = None, jobs: int | None = None):
        self.workspace = str(workspace) if workspace is not None else os.environ.get("THOTBOOK_WORKSPACE")
        self.jobs = jobs or os.cpu_count() or 4
        self._index: Index | None = None

    # -- reading ---------------------------------------------------------
    @property
    def index(self) -> Index:
        if self._index is None:
            self._index = Index(self.workspace)
        return self._index

    @property
    def locations(self) -> dict[str, str]:
        return dict(_locations(self.workspace))

    def search(self, query: str, top: int = 5, audience: str = "local") -> list[dict[str, Any]]:
        """Best documents for ``query`` with learnt summary, concepts, excerpts.
        ``audience="remote"`` applies the egress policy (anything bound for a hosted model)."""
        return json.loads(self.index.search_json(query, top, audience))

    def context(self, query: str, top: int = 4, max_chars: int = 6000, endpoint: str | None = None) -> str:
        """Context block to prompt a model with; pass the model's ``endpoint`` URL so a
        hosted provider only gets what THOTBOOK_EGRESS allows."""
        return self.index.context(query, top, max_chars, "local", endpoint)

    def embed(self, text: str) -> list[float]:
        return self.index.embed(text)

    def documents(self) -> list[dict[str, Any]]:
        return json.loads(self.index.documents_json())

    def axes(self) -> list[dict[str, Any]]:
        return json.loads(self.index.axes_json())

    def doc(self, query: str) -> dict[str, Any]:
        """Full learnt representation (summary, equations, topology, adjacency, references)."""
        folder = query if "_thotbook" in query or "/restricted/" in query else None
        if folder is None:
            hits = self.search(query, 1)
            if not hits:
                raise KeyError(f"no learnt document matches {query!r}")
            folder = hits[0]["doc"]["out_dir"]
        ws = Path(self.locations["workspace"])
        path = Path(folder) if Path(folder).is_absolute() else ws / folder
        rep = json.loads((path / "representation.json").read_text())
        rep["folder"] = str(path)
        return rep

    def ask(self, question: str, top: int = 4, llm: str | None = None, model: str | None = None,
            api_key: str | None = None) -> dict[str, Any]:
        """Retrieve; phrase an answer with ``llm`` (OpenAI-compatible base URL) if given
        (or $THOTBOOK_LLM_URL). Without an LLM the answer is the learnt summaries."""
        hits = self.search(question, top)
        base = llm or os.environ.get("THOTBOOK_LLM_URL")
        answer = None
        if base:
            # A hosted provider only receives the egress-filtered context, and
            # only with THOTBOOK_ALLOW_REMOTE_LLM=1 (chat_completion refuses otherwise).
            answer = chat_completion(
                base, SYSTEM, f"{self.context(question, top, endpoint=base)}\n\nQuestion: {question}",
                model or os.environ.get("THOTBOOK_LLM_MODEL", "thotbook-ai"),
                api_key or os.environ.get("THOTBOOK_LLM_KEY") or os.environ.get("OPENAI_API_KEY"),
            )
        return {"question": question, "answer": answer, "hits": hits}

    # -- learning (parallel CPU, GIL released) ---------------------------
    def ingest(self, *files: str, retrain: bool = False, k: int = 128, arxiv: bool = True) -> dict[str, Any]:
        rep = json.loads(_ingest([str(f) for f in files], retrain, self.workspace, k, self.jobs, arxiv))
        self._index = None
        return rep

    def retrain(self, k: int = 128, jobs: int | None = None) -> dict[str, Any]:
        rep = json.loads(_retrain(self.workspace, k, jobs or self.jobs))
        self._index = None
        return rep

    def pending(self) -> list[str]:
        return _pending(self.workspace)

    def watch_once(self, retrain_after: int = 25) -> dict[str, Any] | None:
        out = _watch_once(self.workspace, retrain_after, 128, self.jobs)
        self._index = None
        return json.loads(out) if out else None

    # -- interactive -----------------------------------------------------
    def chat(self, llm: str | None = None) -> None:
        print("ThotBook-AI knowledge — ask about any learnt document (:q to quit)")
        while True:
            try:
                q = input("› ").strip()
            except EOFError:
                break
            if q in (":q", ":quit", "exit"):
                break
            if not q:
                continue
            r = self.ask(q, llm=llm)
            if r["answer"]:
                print(r["answer"], "\n")
            for i, h in enumerate(r["hits"], 1):
                d = h["doc"]
                print(f"[{i}] {d['title']}  ({h['score']:.2f})\n    {d['rel']}\n    {d['summary'][:400]}\n")
