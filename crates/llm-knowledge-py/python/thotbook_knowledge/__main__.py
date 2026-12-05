"""python -m thotbook_knowledge {ask,chat,doc,ingest,retrain,pending,watch,stats}"""
from __future__ import annotations

import argparse
import json
import sys

from . import Knowledge


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="thotbook-knowledge")
    ap.add_argument("--workspace")
    ap.add_argument("--jobs", type=int)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question", nargs="+")
    a.add_argument("--top", type=int, default=4)
    a.add_argument("--llm", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8100/v1")
    c = sub.add_parser("chat")
    c.add_argument("--llm")
    d = sub.add_parser("doc")
    d.add_argument("query", nargs="+")
    i = sub.add_parser("ingest")
    i.add_argument("files", nargs="+")
    i.add_argument("--retrain", action="store_true")
    r = sub.add_parser("retrain")
    r.add_argument("--k", type=int, default=128)
    sub.add_parser("pending")
    sub.add_parser("watch")
    sub.add_parser("stats")
    args = ap.parse_args(argv)
    kb = Knowledge(args.workspace, args.jobs)
    out: object
    if args.cmd == "ask":
        out = kb.ask(" ".join(args.question), top=args.top, llm=args.llm)
    elif args.cmd == "chat":
        kb.chat(args.llm)
        return 0
    elif args.cmd == "doc":
        out = kb.doc(" ".join(args.query))
        out.pop("embedding", None)  # type: ignore[union-attr]
    elif args.cmd == "ingest":
        out = kb.ingest(*args.files, retrain=args.retrain)
    elif args.cmd == "retrain":
        out = kb.retrain(k=args.k)
    elif args.cmd == "pending":
        out = kb.pending()
    elif args.cmd == "watch":
        out = kb.watch_once()
    else:
        idx = kb.index
        out = {"documents": idx.n_documents, "k": idx.k, "fitted_at": idx.fitted_at,
               "explained_energy": idx.explained_energy, **kb.locations}
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
