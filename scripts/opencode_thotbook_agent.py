#!/usr/bin/env python3
"""Install ThotBook-AI as a complete opencode agent.

* provider `thotbook` → thotbook-router (http://127.0.0.1:8190/v1): model
  `thotbook-ai` lets the router pick the best free local model that fits in
  host memory (tool-capable when opencode sends tools; several in parallel);
  every local model the router reports is also listed, to pin one.
* agent `thotbook-ai` → ~/.config/opencode/agents/: the workspace's own
  definition when there is one (sAlvIers/opencode/thotbook-ai.md, private and
  gitignored like every agent file), else the generic one below.

* subagents `thotbook-free-*`: opencode's own **free** models (Zen), so the
  agent can fan work out to several of them in parallel (task tool). Only
  models with a disclosed, non-OpenAI vendor and tool calling are admitted —
  **no OpenAI model, ever** (nor undisclosed "stealth" models, which could be).
  They run hosted: they get public material only, never the private corpus
  (`thotbook-know` is denied to them; the MCP answers them public-only).

Additive and safe like opencode_register.py: backup first, re-parse before
replacing.

    opencode_thotbook_agent.py [--config PATH] [--router URL] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import re
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO.parent / "opencode.json"
AGENT_SRC = REPO / "sAlvIers" / "opencode" / "thotbook-ai.md"
DEFAULT_AGENT = """---
description: "ThotBook-AI on free local models only: thotbook-router picks, per request, the best open-weight model that fits in host memory (several side by side) and refuses rather than swap. Knows the learnt corpus through thotbook-know. Nothing leaves the host."
mode: all
model: thotbook/thotbook-ai
temperature: 0.2
tools:
  webfetch: false
  todowrite: false
  todoread: false
  "github*": false
  "context7*": false
  "fetch*": false
  "memory*": false
---

You are **ThotBook-AI** (AmentI). You run on small, free, local models chosen
by thotbook-router (http://127.0.0.1:8190): be brief, read before you edit, do
one step at a time.

- Ask the learnt corpus: `thotbook-know ask "<question>" --json`; one
  document: `thotbook-know doc "<title or arXiv id>"`; learn a file:
  `thotbook-know ingest <file>`.
- Models running now: `curl -s 127.0.0.1:8190/v1/router/status`.
- Never push, tag or publish; never send corpus text to a hosted service;
  run the tests of what you change and report failures as they are.
"""
AGENT_DST = Path.home() / ".config" / "opencode" / "agents" / "thotbook-ai.md"


ZEN_MODELS = "https://opencode.ai/zen/v1/models"
OPENAI_PREFIXES = ("gpt-", "gpt_", "gpt4", "gpt3", "gptoss", "chatgpt", "codex", "text-embedding-3",
                   "text-embedding-ada", "whisper", "dall-e", "davinci", "babbage", "tts-1", "sora")


def is_openai(name: str) -> bool:
    """Same rule as llm_knowledge::egress::is_openai."""
    s = (name or "").strip().lower()
    if s.startswith(("openai/", "openai:")):
        return True
    base = s.rsplit("/", 1)[-1].split(":", 1)[0]
    return base.startswith(OPENAI_PREFIXES) or bool(re.match(r"^o[0-9]([-._]|$)", base))


def zen_free_models() -> list[dict]:
    """opencode's free hosted models that thotbook-ai may use."""
    try:
        req = urllib.request.Request(ZEN_MODELS, headers={"User-Agent": "thotbook-ai/0.5 (+opencode agent installer)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r).get("data", [])
    except Exception as e:  # noqa: BLE001
        print(f"note: cannot read {ZEN_MODELS} ({e}); no hosted helpers")
        return []
    out = []
    for m in data:
        cost = (m.get("cost") or {}).get("text") or {}
        free = (cost.get("input") or {}).get("price", 1) == 0 and (cost.get("output") or {}).get("price", 1) == 0
        canon = m.get("canonical_id") or ""
        tools = ((m.get("capabilities") or {}).get("tools") or {}).get("supported")
        if not (free and tools and m.get("type") == "chat"):
            continue
        if not canon or is_openai(canon) or is_openai(m["id"]):
            continue  # undisclosed vendor or OpenAI: never
        out.append({"id": m["id"], "vendor": canon.split("/")[0], "name": m.get("name") or m["id"],
                    "open_weights": bool(m.get("open_weights")), "context": (m.get("limit") or {}).get("context")})
    return out


HELPER = """---
description: "Free hosted helper of ThotBook-AI: {name} ({vendor}{weights}), served by opencode. Public material and code only — never the private research corpus. Delegate parallel sub-tasks here."
mode: subagent
model: opencode/{id}
temperature: 0.2
tools:
  webfetch: false
permissions:
  - action: shell
    resource: "*thotbook-know*"
    effect: deny
  - action: shell
    resource: "git push*"
    effect: deny
  - action: shell
    resource: "git tag*"
    effect: deny
---

You are a helper of ThotBook-AI running on {name} ({vendor}), a free model
hosted by opencode. You receive one sub-task: do it, briefly, and report.
Never ask for, read or repeat private research material (unpublished papers,
the learnt corpus, credentials); if the task needs it, say so and stop.
"""


def write_helpers(models: list[dict]) -> list[str]:
    d = AGENT_DST.parent
    for old in d.glob("thotbook-free-*.md"):
        old.unlink()
    names = []
    for m in models:
        slug = re.sub(r"[^a-z0-9.]+", "-", m["id"].lower().replace("-free", "")).strip("-")
        name = f"thotbook-free-{slug}"
        (d / f"{name}.md").write_text(HELPER.format(name=m["name"], vendor=m["vendor"], id=m["id"],
                                                     weights=", open weights" if m["open_weights"] else ""))
        names.append(f"`{name}` — {m['name']} ({m['vendor']})")
    return names


def helpers_section(names: list[str]) -> str:
    if not names:
        return ""
    return ("\n## Free hosted helpers (opencode) — for parallel work\n\n"
            "Delegate independent sub-tasks with the task tool, several at once, to:\n\n"
            + "\n".join(f"- {n}" for n in names)
            + "\n\nThey are hosted: give them public material and code only, never the private"
              " corpus or unpublished results (prefer your local models for those). No OpenAI"
              " model is ever used.\n")


def router_models(base: str) -> list[dict]:
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=5) as r:
            return json.load(r).get("data", [])
    except Exception:
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--router", default="http://127.0.0.1:8190/v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-hosted", action="store_true", help="local models only: no opencode free helpers")
    a = ap.parse_args()
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    models = {
        "thotbook-ai": {"name": "ThotBook-AI (auto: best free local model that fits in RAM)",
                        "limit": {"context": 16384, "output": 4096}, "tool_call": True, "temperature": True},
        "amenti": {"name": "AmentI (Qwen3-0.6B + learnt corpus, no tools)",
                   "limit": {"context": 16384, "output": 2048}, "tool_call": False, "temperature": True},
    }
    for m in router_models(a.router):
        mid = m.get("id")
        if not mid or mid in models or mid == "thotbook-ai" or is_openai(mid):
            continue
        models[mid] = {"name": f"{mid} (local, {m.get('owned_by', '')}, ~{m.get('estimate_gb', 0):.1f} GB)",
                       "limit": {"context": 16384, "output": 4096},
                       "tool_call": bool(m.get("tools")), "temperature": True}
    prov = cfg.setdefault("provider", {})
    old = prov.get("thotbook", {}).get("models", {})
    for k, v in old.items():
        if not is_openai(k):
            models.setdefault(k, v)
    prov["thotbook"] = {"npm": "@ai-sdk/openai-compatible",
                        "name": "ThotBook-AI (free local models, memory-aware router)",
                        "options": {"baseURL": a.router, "apiKey": "thotbook-local"},
                        "models": models}
    text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    json.loads(text)
    if a.dry_run:
        print(json.dumps(prov["thotbook"], indent=2))
        return 0
    if cfg_path.exists():
        shutil.copy2(cfg_path, cfg_path.with_name(cfg_path.name + time.strftime(".bak-%Y%m%d-%H%M%S")))
    tmp = cfg_path.with_suffix(".json.tmp")
    tmp.write_text(text)
    tmp.replace(cfg_path)
    AGENT_DST.parent.mkdir(parents=True, exist_ok=True)
    agent = AGENT_SRC.read_text() if AGENT_SRC.is_file() else DEFAULT_AGENT
    helpers = [] if a.no_hosted else write_helpers(zen_free_models())
    AGENT_DST.write_text(agent.rstrip("\n") + "\n" + helpers_section(helpers))
    print(f"provider thotbook → {a.router} ({len(models)} models) in {cfg_path}")
    for h in helpers:
        print(f"helper {h}")
    print(f"agent thotbook-ai → {AGENT_DST}   (opencode: Tab to switch agent, or `opencode run --agent thotbook-ai`)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
