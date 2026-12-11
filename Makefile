# ============================================================================
# thotbook-AmentI Makefile
# ============================================================================
# A private, local-first LLM training-to-serving pipeline in Rust.
# CPU-only, lakehouse-native, OpenAI-compatible.
#
#   make help            every target, grouped
#   make models          what you can download, with size + ETA + "does it fit"
#   make setup-model MODEL=dllama-qwen3-8b
#   make doctor          what is installed, running and reachable
#   make verify-paper    check the arXiv claims against this tree
# ============================================================================

SHELL := /bin/bash
PY    := python3 -I

# ---- paths ----------------------------------------------------------------
REPO            := $(CURDIR)
WORKSPACE       := $(abspath $(CURDIR)/..)
DLLAMA          ?= $(WORKSPACE)/distributed-llama-cloudnostic
POLARWAY        ?= $(WORKSPACE)/polarway
OPENCODE_CONFIG ?= $(WORKSPACE)/opencode.json

LAKEHOUSE   ?= data/lakehouse
HISTORIA_DIR?= $(WORKSPACE)/historia
HISTORIA_DB ?= data/ingest/historia.db
THOTBOOK_DB ?= $(WORKSPACE)/ThotCloud/services/thotbook-research-mcp/data/thotbook.db

# ---- defaults you will want to override -----------------------------------
MODEL     ?= qwen3-0.6b
TABLE     ?= datasets.sessions
TOKENIZED ?= data/tokenized/$(TABLE)
EPOCHS    ?= 3
LR        ?= 0.0002
MODE      ?= lora
RANK      ?= 16
HOST      ?= 127.0.0.1
PORT      ?= 8100
NTHREADS  ?= 10
WORKERS   ?=
STEPS     ?= 50

MODEL_DIR  = data/models/$(MODEL)
DLLAMA_BIN = $(DLLAMA)/dllama
DLLAMA_API = $(DLLAMA)/dllama-api

.DEFAULT_GOAL := help

.PHONY: all build release test check fmt clippy clean \
        models list-models plan-model setup-model setup-model-yes \
        serve serve-bg stop-serve dllama-build dllama-serve dllama-chat \
        opencode-register opencode-list opencode-remove \
        historia-db ingest-historia ingest tokenize \
        train train-historia train-bench train-custom \
        rag-build rag-search auto-research auto-extract auto-improve paper \
        video-analyse video-course video-zoom video-discover video-demo \
        video-explorer-data \
        status doctor agents smoke-test verify-paper verify-paper-json \
        docs docs-serve docs-clean install setup help \
        know-ingest know-ingest-dir know-retrain know-backfill know-ask know-chat \
        ollama-install router-build router-plan router-pull router-serve router-install router-remove opencode-agent

# ============================================================================
# Build
# ============================================================================

all: build

## Build all crates (debug)
build:
	cargo build --workspace

## Build all crates (release, optimised)
release:
	cargo build --workspace --release

## Run all tests
test:
	cargo test --workspace

## Type-check without building
check:
	cargo check --workspace

## Format all code
fmt:
	cargo fmt --all

## Run clippy with warnings as errors
clippy:
	cargo clippy --workspace -- -D warnings

## Remove build artifacts
clean:
	cargo clean

# ============================================================================
# Models  --  download and install weights
# ============================================================================
# `models` reads live sizes from the HuggingFace API, measures your actual
# bandwidth, and tells you whether each model fits THIS machine before you
# commit to a download. `setup-model` shows the same plan and waits for y/N.
#
# Backends differ in kind, not just degree:
#   candle  -> crates/llm-serve, F16 safetensors, Qwen3 architecture only
#   dllama  -> distributed-llama, 4-bit q40, tensor-parallel, inference only

## List every available model with size, ETA and whether it fits
models list-models:
	@$(PY) scripts/thotmodels.py list

## Show only models that llm-serve can load
models-candle:
	@$(PY) scripts/thotmodels.py list --backend candle

## Show only distributed-llama models
models-dllama:
	@$(PY) scripts/thotmodels.py list --backend dllama

## Show what downloading MODEL would cost, without downloading
plan-model:
	@$(PY) scripts/thotmodels.py plan $(MODEL)

## Download and install MODEL (prints the plan, then asks y/N)
setup-model:
	@$(PY) scripts/thotmodels.py setup $(MODEL)

## Same, without the confirmation prompt (for scripts and CI)
setup-model-yes:
	@$(PY) scripts/thotmodels.py setup $(MODEL) --yes

# ============================================================================
# Serving  --  candle (llm-serve)
# ============================================================================

## Start the OpenAI-compatible server on MODEL (foreground)
serve:
	@test -d "$(MODEL_DIR)" || { \
	  echo "no weights at $(MODEL_DIR)"; \
	  echo "run: make setup-model MODEL=$(MODEL)"; exit 1; }
	LLM_SERVE_MODEL_DIR=$(MODEL_DIR) \
	LLM_SERVE_MODEL_ID=$$($(PY) -c "import json;print(json.load(open('$(MODEL_DIR)/thotbook-model.json'))['model_id'])") \
	LLM_SERVE_HOST=$(HOST) LLM_SERVE_PORT=$(PORT) RUST_LOG=info \
	cargo run --release -p llm-cli -- serve --model-dir $(MODEL_DIR) \
	    --host $(HOST) --port $(PORT)

## Start the server in the background, logging to data/serve.log
serve-bg:
	@$(MAKE) --no-print-directory serve >data/serve.log 2>&1 & \
	echo "serving $(MODEL) on http://$(HOST):$(PORT)  (log: data/serve.log)"

## Stop a background server
stop-serve:
	@pkill -f "llm-cli -- serve" && echo "stopped" || echo "nothing to stop"

# ============================================================================
# Serving  --  distributed-llama (fast 4-bit, multi-node)
# ============================================================================
# This is the only path that runs a real 8B on a 32 GB laptop, and the one to
# use when you want speed. It does inference only: there is no backward pass
# anywhere in distributed-llama, so it cannot train or fine-tune.

## Compile the distributed-llama binaries
dllama-build:
	@test -d "$(DLLAMA)" || { echo "not found: $(DLLAMA)"; exit 1; }
	$(MAKE) -C $(DLLAMA) dllama dllama-api

## Serve MODEL through dllama-api on port 9990 (OpenAI-compatible)
dllama-serve: $(DLLAMA_API)
	@m=$$(ls $(MODEL_DIR)/*.m 2>/dev/null | head -1); \
	t=$$(ls $(MODEL_DIR)/*.t 2>/dev/null | head -1); \
	test -n "$$m" -a -n "$$t" || { \
	  echo "no dllama weights in $(MODEL_DIR)"; \
	  echo "run: make setup-model MODEL=dllama-qwen3-8b"; exit 1; }; \
	echo "serving $$m on http://127.0.0.1:9990/v1"; \
	$(DLLAMA_API) --model "$$m" --tokenizer "$$t" \
	    --buffer-float-type q80 --nthreads $(NTHREADS) --port 9990 \
	    $(if $(WORKERS),--workers $(WORKERS),)

## One-shot chat against MODEL through dllama (no server)
dllama-chat: $(DLLAMA_BIN)
	@m=$$(ls $(MODEL_DIR)/*.m 2>/dev/null | head -1); \
	t=$$(ls $(MODEL_DIR)/*.t 2>/dev/null | head -1); \
	$(DLLAMA_BIN) chat --model "$$m" --tokenizer "$$t" \
	    --buffer-float-type q80 --nthreads $(NTHREADS) \
	    $(if $(WORKERS),--workers $(WORKERS),)

$(DLLAMA_BIN) $(DLLAMA_API):
	@$(MAKE) --no-print-directory dllama-build

# ============================================================================
# Router  --  free local models that fit in host memory (crates/llm-router)
# ============================================================================
# One OpenAI-compatible endpoint (127.0.0.1:8190/v1) for opencode and any
# agent. Model "thotbook-ai" = the router picks, per request, the best free
# local model the host can hold NOW (tool-capable when tools are sent; idle
# ones first, so concurrent requests run on several models). Ollama runs the
# GGUF models (Llama, Phi, Granite, Mistral, Gemma, Qwen…), AmentI the corpus.
# Hosted models are never used; a model that does not fit is refused (507).
ROUTER_BIN    := target/release/thotbook-router
ROUTER_AGENT  := $(HOME)/Library/LaunchAgents/com.thotcloud.thotbook-router.plist
ROUTER_INST   := $(HOME)/.thotcloud/bin/thotbook-router

## Install Ollama's official signed macOS build in ~/.thotcloud/ollama (Homebrew
## builds it from source on Intel; Linux: https://ollama.com/download)
ollama-install:
	@test "$$(uname)" = Darwin || { echo "Linux: curl -fsSL https://ollama.com/install.sh | sh"; exit 1; }
	@mkdir -p $(HOME)/.thotcloud/ollama && tmp=$$(mktemp -d) && \
	 curl -fL --progress-bar -o $$tmp/ollama-darwin.tgz https://github.com/ollama/ollama/releases/latest/download/ollama-darwin.tgz && \
	 tar -xzf $$tmp/ollama-darwin.tgz -C $(HOME)/.thotcloud/ollama && rm -rf $$tmp && \
	 codesign -v $(HOME)/.thotcloud/ollama/ollama && $(HOME)/.thotcloud/ollama/ollama --version

## Build the model router
router-build:
	cargo build --release -p llm-router

## What fits in memory now, and what would run together
router-plan: router-build
	@$(ROUTER_BIN) plan

## Download the free models this host can run (best of each family, MAX=3)
router-pull: router-build
	@$(ROUTER_BIN) pull --auto --max $(or $(MAX),3)

## Run the router in the foreground (starts Ollama with memory-safe settings)
router-serve: router-build
	$(ROUTER_BIN) serve --spawn-ollama

## Always-on router (launchd, restarts on failure) + the opencode agent
router-install: router-build
	@mkdir -p $(dir $(ROUTER_INST)) $(dir $(ROUTER_AGENT)) $(HOME)/.thotcloud
	@cp $(ROUTER_BIN) $(ROUTER_INST).new && chmod 755 $(ROUTER_INST).new && mv $(ROUTER_INST).new $(ROUTER_INST)
	@printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>' \
	 '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
	 '<plist version="1.0"><dict>' \
	 '<key>Label</key><string>com.thotcloud.thotbook-router</string>' \
	 '<key>ProgramArguments</key><array><string>$(ROUTER_INST)</string><string>serve</string><string>--spawn-ollama</string></array>' \
	 '<key>EnvironmentVariables</key><dict><key>PATH</key><string>$(HOME)/.thotcloud/ollama:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string><key>RUST_LOG</key><string>info</string></dict>' \
	 '<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>' \
	 '<key>StandardOutPath</key><string>$(HOME)/.thotcloud/router.log</string>' \
	 '<key>StandardErrorPath</key><string>$(HOME)/.thotcloud/router.log</string>' \
	 '</dict></plist>' > $(ROUTER_AGENT)
	@launchctl bootout gui/$$(id -u) $(ROUTER_AGENT) 2>/dev/null || true
	@launchctl bootstrap gui/$$(id -u) $(ROUTER_AGENT) && echo "router on http://127.0.0.1:8190/v1 (log ~/.thotcloud/router.log)"
	@sleep 3; $(MAKE) --no-print-directory opencode-agent

## Remove the router's launchd agent
router-remove:
	@launchctl bootout gui/$$(id -u) $(ROUTER_AGENT) 2>/dev/null || true
	@rm -f $(ROUTER_AGENT) && echo "removed"

## Install ThotBook-AI as an opencode agent (provider "thotbook" → the router)
opencode-agent:
	@$(PY) scripts/opencode_thotbook_agent.py --config $(OPENCODE_CONFIG)

# ============================================================================
# opencode integration
# ============================================================================

## Add MODEL to opencode.json as a local provider (backs the file up first)
opencode-register:
	@$(PY) scripts/opencode_register.py --model $(MODEL) --config $(OPENCODE_CONFIG)

## Show installed models next to what opencode has registered
opencode-list:
	@$(PY) scripts/opencode_register.py --list --config $(OPENCODE_CONFIG)

## Print the opencode.json patch without writing it
opencode-dry-run:
	@$(PY) scripts/opencode_register.py --model $(MODEL) --dry-run \
	    --config $(OPENCODE_CONFIG)

## Unregister MODEL from opencode.json
opencode-remove:
	@$(PY) scripts/opencode_register.py --remove $(MODEL) --config $(OPENCODE_CONFIG)

# ============================================================================
# Corpus -> tokens -> training
# ============================================================================

## Rebuild a clean historia.db from $(HISTORIA_DIR)
# The historia-mcp copy is truncated at exactly 1e9 bytes and fails
# integrity_check, so we index the intact session files instead.
historia-db:
	@$(PY) scripts/build_historia_db.py --src $(HISTORIA_DIR) \
	    --out $(HISTORIA_DB) --force

## Ingest historia + thotbook into the Delta lakehouse (redacts, refuses leaks)
ingest-historia: $(HISTORIA_DB)
	@test -f "$(THOTBOOK_DB)" || { echo "missing $(THOTBOOK_DB)"; exit 1; }
	cargo run --release -p llm-corpus -- ingest \
	    --historia  $(HISTORIA_DB) \
	    --thotbook  $(THOTBOOK_DB) \
	    --lakehouse $(LAKEHOUSE)

$(HISTORIA_DB):
	@$(MAKE) --no-print-directory historia-db

## Tokenize TABLE from the lakehouse into sharded Arrow IPC
tokenize:
	cargo run --release -p llm-tokenize -- tokenize \
	    --lakehouse $(LAKEHOUSE) --table $(TABLE) --out $(TOKENIZED)

## Ingest arbitrary document directories (SOURCES=dir1 dir2 ...)
ingest:
	cargo run --release -p llm-cli -- ingest $(SOURCES)

## historia -> lakehouse -> tokens -> LoRA, end to end
train-historia: ingest-historia tokenize
	@$(MAKE) --no-print-directory train DATA=$(TOKENIZED)

## Train on DATA (LoRA on CPU by default)
train:
	@test -n "$(DATA)" || { echo "set DATA=<path>  (or use make train-historia)"; exit 1; }
	RUST_LOG=info cargo run --release -p llm-cli -- train \
	    --data $(DATA) --mode $(MODE) --epochs $(EPOCHS) --lr $(LR)

## Time STEPS training steps and extrapolate - the honest way to check
## the paper's "0.9 tok/s, 21 h for 3 epochs" without waiting 21 hours
train-bench:
	@test -n "$(DATA)" || { echo "set DATA=$(TOKENIZED) first"; exit 1; }
	RUST_LOG=info timeout_steps=$(STEPS) cargo run --release -p llm-cli -- train \
	    --data $(DATA) --mode $(MODE) --epochs 1 --lr $(LR)

## Train with every knob explicit
train-custom:
	cargo run --release -p llm-cli -- train \
	    --data $(DATA) --epochs $(EPOCHS) --lr $(LR) --mode $(MODE)

# ============================================================================
# Owner-only learning loop  (thotbook-mcp -> polarway-learn -> thotbook-ai)
# ============================================================================
# The MCP stamps every lakehouse row with the owner's tenant id; polarway-learn
# admits only rows carrying that id, accumulates them as training shards, and
# reinforces the concepts the owner keeps asking about from references the MCP
# already holds. No other user's questions or references are ever read.

MCP_DIR       ?= $(WORKSPACE)/ThotCloud/services/thotbook-research-mcp
MCP_LAKEHOUSE ?= $(MCP_DIR)/data/lakehouse
LEARN_BIN     := cargo run --release --manifest-path $(POLARWAY)/polarway-learn/Cargo.toml \
                   --features loop --bin thotbook-learn --
LEARN_OUT     ?= data/learn/shards
BATCH         ?= 32

## End-to-end proof of the owner-only chain, in a scratch directory:
## MCP writes -> tenant stamped -> polarway-learn admits only yours ->
## shards audited -> llm-train refuses a tainted one. Repeatable, writes
## nothing to the real lakehouse, shards or model.
chain-verify:
	@./scripts/verify_chain.sh

## What the lakehouse holds and how much of it is attributable to you
learn-census:
	@$(LEARN_BIN) --lakehouse $(MCP_LAKEHOUSE) --out $(LEARN_OUT) --db $(THOTBOOK_DB) \
	    --batch $(BATCH) --json

## Collect your rows into training shards (batch mode)
learn:
	@$(LEARN_BIN) --lakehouse $(MCP_LAKEHOUSE) --out $(LEARN_OUT) --db $(THOTBOOK_DB) \
	    --batch $(BATCH)

## Same, flushing a shard per sample - online learning
learn-online:
	@$(LEARN_BIN) --lakehouse $(MCP_LAKEHOUSE) --out $(LEARN_OUT) --db $(THOTBOOK_DB) --batch 1

## Also search the shared corpus for weak concepts (off by default: the
## question is yours, but which documents come back depends on what others
## have fetched)
learn-wide:
	@$(LEARN_BIN) --lakehouse $(MCP_LAKEHOUSE) --out $(LEARN_OUT) --db $(THOTBOOK_DB) \
	    --batch $(BATCH) --corpus-search

## Fine-tune on your shards only. Refuses the run if a shard contains a
## sample belonging to anyone else.
train-owner:
	@tenant="$(THOTBOOK_TENANT_ID)"; \
	if [ -z "$$tenant" ] && [ -f "$(MCP_DIR)/data/tenant.json" ]; then \
	    tenant=$$($(PY) -c 'import json,sys;print(json.load(open(sys.argv[1]))["tenant_id"])' \
	             "$(MCP_DIR)/data/tenant.json"); \
	fi; \
	test -n "$$tenant" || { \
	    echo "no tenant: set THOTBOOK_TENANT_ID, or run the MCP once so it writes"; \
	    echo "$(MCP_DIR)/data/tenant.json"; exit 1; }; \
	echo "training as $$tenant"; \
	RUST_LOG=info cargo run --release -p llm-cli -- train \
	    --owner-shards $(LEARN_OUT) --tenant "$$tenant" \
	    --model-dir data/models/$(MODEL) \
	    --mode $(MODE) --epochs $(EPOCHS) --lr $(LR)

## learn + train in one go
learn-and-train: learn train-owner

# ============================================================================
# Knowledge — learn the research corpus into AmentI's concept space
#   (crates/llm-knowledge, binary thotbook-know). Outputs: one folder per
#   document in ThotCloud/data/files/HFThot-Research/_thotbook (thot-fs +
#   wiki), Delta tables knowledge_* in data/lakehouse; model, retrieval
#   index, text cache and SFT shards in ~/.thotcloud/knowledge (outside the
#   workspace that the wiki and thot-fs catalogue).
# ============================================================================
KNOW_BIN       := target/release/thotbook-know
KNOW_DIR       := $(HOME)/.thotcloud/knowledge
WIKI_CONTAINER ?= thotcloud-thotbook-wiki
THOTFS_CONTAINER ?= thotcloud-thot-fs
KNOW_AGENT     := $(HOME)/Library/LaunchAgents/com.thotcloud.thotbook-knowledge.plist

# thotbook-ai/papers → HFThot-Research/thotbook-ai (PDFs only, one-way): the
# launchd agent mirrors it before every pass; papers-sync does it now.
PAPERS_MIRROR  := $(WORKSPACE)/ThotCloud/data/files/HFThot-Research/thotbook-ai

.PHONY: papers-sync papers-sync-dry
## Mirror papers/*.pdf into the shared HFThot-Research corpus and learn them.
## The PDFs then enter the lakehouse (thot-fs + wiki index + concept space).
papers-sync:
	@scripts/mirror_papers.sh

## Same, but only show what rsync would copy (nothing learnt)
papers-sync-dry:
	@scripts/mirror_papers.sh --dry-run

## Linux thotbook-know for the ThotBook Research container (per-account spaces)
## → ../thotBook_wiki/bin/thotbook-know, then rebuild thotcloud-thotbook-wiki.
research-engine:
	docker run --rm --cpus 4 -m 6g -v $(WORKSPACE):/ws:ro -v thotbook_know_target:/target \
	  -v thotbook_cargo_registry:/usr/local/cargo/registry -v $(WORKSPACE)/thotBook_wiki/bin:/out \
	  -w /ws/thotbook-ai rust:1-bookworm sh -c 'cargo build --release --locked -p llm-knowledge \
	  --bin thotbook-know --no-default-features --features extract,llm --target-dir /target -j 4 \
	  && cp /target/release/thotbook-know /out/thotbook-know'

## Build the knowledge pipeline
know-build:
	cargo build --release -p llm-knowledge

## Copy the live ThotBook wiki index (its pages are learnt too)
know-wiki-sync:
	@mkdir -p $(KNOW_DIR)
	@docker exec $(WIKI_CONTAINER) cat /wiki-data/wiki-index.json > $(KNOW_DIR)/wiki-index.json.tmp 2>/dev/null \
	  && mv $(KNOW_DIR)/wiki-index.json.tmp $(KNOW_DIR)/wiki-index.json \
	  && echo "wiki index copied" \
	  || { rm -f $(KNOW_DIR)/wiki-index.json.tmp; echo "wiki container not running: keeping the previous copy"; }

## Learn everything under the roots (newest first), fit, write all
know-backfill: know-build know-wiki-sync
	$(KNOW_BIN) backfill
	-@docker exec $(THOTFS_CONTAINER) thot-fs index >/dev/null 2>&1 && echo "thot-fs re-indexed"

## Learn FILE now (fold-in; RETRAIN=1 re-fits the concept space too)
know-ingest:
	@test -n "$(FILE)" || { echo "usage: make know-ingest FILE=path/to/paper.pdf [RETRAIN=1]"; exit 2; }
	$(KNOW_BIN) ingest $(if $(RETRAIN),--retrain) "$(FILE)"
	-@docker exec $(THOTFS_CONTAINER) thot-fs index >/dev/null 2>&1 && echo "thot-fs re-indexed"

## Learn every PDF under DIR in ONE pass (single load/fit, one thot-fs index).
## Much faster than repeating know-ingest per file. Example:
##   make know-ingest-dir DIR=../ThotCloud/data/files/HFThot-Research/papers
know-ingest-dir:
	@test -n "$(DIR)" || { echo "usage: make know-ingest-dir DIR=path/to/pdfs [RETRAIN=1]"; exit 2; }
	@files=$$(find "$(DIR)" -maxdepth 1 -type f -iname '*.pdf' -print | sort); \
	test -n "$$files" || { echo "no PDFs under $(DIR)"; exit 2; }; \
	count=$$(printf '%s\n' "$$files" | wc -l | tr -d ' '); \
	echo "learning $$count PDF(s) under $(DIR) in one pass…"; \
	$(KNOW_BIN) ingest $(if $(RETRAIN),--retrain) $$files
	-@docker exec $(THOTFS_CONTAINER) thot-fs index >/dev/null 2>&1 && echo "thot-fs re-indexed"

## Re-fit the concept space on CPU and rewrite every output
know-retrain:
	$(KNOW_BIN) retrain
	-@docker exec $(THOTFS_CONTAINER) thot-fs index >/dev/null 2>&1 && echo "thot-fs re-indexed"

## One watch pass (what the launchd agent runs every 5 minutes)
know-watch-once: know-wiki-sync
	@out=$$($(KNOW_BIN) watch --once 2>>$(KNOW_DIR)/watch.log); \
	if [ -n "$$out" ]; then echo "$$out"; docker exec $(THOTFS_CONTAINER) thot-fs index >/dev/null 2>&1 || true; fi

## Ask the learnt corpus: make know-ask Q='what is hep-th/9902115 about?' [LLM=1]
know-ask:
	@$(KNOW_BIN) ask $(if $(LLM),--llm) "$(Q)"

## Interactive questions (LLM=1 phrases answers with $$THOTBOOK_LLM_URL)
know-chat:
	@$(KNOW_BIN) chat $(if $(LLM),--llm)

## LoRA fine-tune AmentI on the learnt-corpus samples (MODEL=qwen3-0.6b).
## Default: public documents only, so the shared weights cannot leak the
## membership of unpublished work. SCOPE=private trains an owner-only adapter
## from the private shards — serve it on 127.0.0.1 only.
know-train:
	@$(MAKE) --no-print-directory train-owner LEARN_OUT=$(KNOW_DIR)/$(if $(filter private,$(SCOPE)),shards-private,shards)

## Install the launchd agent: learn new files every 5 minutes.
## launchd cannot read ~/Documents (macOS privacy), so the agent starts a
## never-rebuilt launcher (~/.thotcloud/bin/thotbook-agent) that runs the
## current binary; that ONE launcher needs Full Disk Access, once.
KNOW_AGENT_BIN := $(HOME)/.thotcloud/bin/thotbook-know
KNOW_LAUNCHER  := $(HOME)/.thotcloud/bin/thotbook-agent
# Seconds between agent runs; each run re-analyses the whole corpus (~40 CPU-s).
KNOW_INTERVAL  ?= 1800
know-agent-install: know-build
	@mkdir -p $(dir $(KNOW_AGENT)) $(KNOW_DIR) $(dir $(KNOW_AGENT_BIN))
	@cp $(KNOW_BIN) $(KNOW_AGENT_BIN).new && chmod 755 $(KNOW_AGENT_BIN).new && mv $(KNOW_AGENT_BIN).new $(KNOW_AGENT_BIN)
	@# The launcher is built once and never replaced: its Full Disk Access grant survives binary updates.
	@[ -x $(KNOW_LAUNCHER) ] || cc -O2 -o $(KNOW_LAUNCHER) crates/llm-knowledge/agent/thotbook-agent.c
	@printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>' \
	 '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">' \
	 '<plist version="1.0"><dict>' \
	 '<key>Label</key><string>com.thotcloud.thotbook-knowledge</string>' \
	 '<key>ProgramArguments</key><array><string>$(KNOW_LAUNCHER)</string><string>--workspace</string><string>$(WORKSPACE)</string><string>watch</string><string>--once</string><string>--sync-wiki-from</string><string>$(WIKI_CONTAINER)</string><string>--reindex-thotfs</string><string>$(THOTFS_CONTAINER)</string><string>--mirror</string><string>$(CURDIR)/papers=$(PAPERS_MIRROR)</string></array>' \
	 '<key>WorkingDirectory</key><string>$(KNOW_DIR)</string>' \
	 '<key>EnvironmentVariables</key><dict><key>PATH</key><string>$(HOME)/.docker/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string><key>THOTBOOK_KNOWLEDGE_DIR</key><string>$(KNOW_DIR)</string></dict>' \
	 '<key>StartInterval</key><integer>$(KNOW_INTERVAL)</integer>' \
	 '<key>RunAtLoad</key><true/>' \
	 '<key>Nice</key><integer>10</integer>' \
	 '<key>StandardOutPath</key><string>$(KNOW_DIR)/agent.log</string>' \
	 '<key>StandardErrorPath</key><string>$(KNOW_DIR)/agent.log</string>' \
	 '</dict></plist>' > $(KNOW_AGENT)
	@launchctl bootout gui/$$(id -u) $(KNOW_AGENT) 2>/dev/null || true
	@launchctl bootstrap gui/$$(id -u) $(KNOW_AGENT) && echo "installed $(KNOW_AGENT) (every $(KNOW_INTERVAL) s)"
	@echo "One-time: give Full Disk Access to $(KNOW_LAUNCHER) (System Settings > Privacy & Security > Full Disk Access); later updates of thotbook-know keep it."

## Remove the launchd agent
know-agent-remove:
	@launchctl bootout gui/$$(id -u) $(KNOW_AGENT) 2>/dev/null || true
	@rm -f $(KNOW_AGENT) && echo "removed"

# ============================================================================
# RAG
# ============================================================================

## Build the RAG index from INPUT
rag-build:
	cargo run --release -p llm-cli -- rag build --input $(INPUT)

## Search the index (QUERY=... TOP_K=5)
rag-search:
	cargo run --release -p llm-cli -- rag search "$(QUERY)" --top-k $(or $(TOP_K),5)

# ============================================================================
# Autonomous research
# ============================================================================

## Run autonomous research on TOPIC
auto-research:
	cargo run --release -p llm-cli -- auto research "$(TOPIC)"

## Extract training data from the session corpus
auto-extract:
	cargo run -p llm-cli -- auto extract --session-corpus $(or $(SESSION_CORPUS),../session-corpus)

## Check the self-improvement loop
auto-improve:
	cargo run -p llm-cli -- auto improve --data-dir $(or $(DATA_DIR),data)

## Generate a research paper on TOPIC
paper:
	cargo run --release -p llm-cli -- paper "$(TOPIC)"

# ============================================================================
# Video -> topics, course, zoom, discovery
# ============================================================================

VIDEO_OUT    ?= output/video
WEBSITE_DATA ?= $(WORKSPACE)/hfthot-lab-strategies/website/data/video/lba87kInOJA
VIDEO_CORPUS ?= data/ingest
VIDEO_FIXTURES := examples/video
# The research MCP of the ThotCloud checkout next to this repo (absolute, so it
# holds from any working directory).
export THOTBOOK_MCP_CMD ?= node $(WORKSPACE)/ThotCloud/services/thotbook-research-mcp/dist/index.js

## Analyse a video (VIDEO=<url|id> [TRANSCRIPT=file.vtt])
video-analyse:
	@test -n "$(VIDEO)" || { echo "set VIDEO=<youtube url or id>"; exit 1; }
	cargo run --release -p llm-cli -- video analyse "$(VIDEO)" \
	    --out $(VIDEO_OUT) $(if $(TRANSCRIPT),--transcript $(TRANSCRIPT),)

## Write the course for VIDEO (add PAPER=1 for the LaTeX synthesis)
video-course:
	@test -n "$(VIDEO)" || { echo "set VIDEO=<youtube url or id>"; exit 1; }
	cargo run --release -p llm-cli -- video course "$(VIDEO)" \
	    --out $(VIDEO_OUT) $(if $(PAPER),--paper,) \
	    $(if $(TRANSCRIPT),--transcript $(TRANSCRIPT),)

## Zoom into a topic with ThotCloud Research (VIDEO=.. TOPIC_ID=.. [QUESTION=..])
video-zoom:
	@test -n "$(VIDEO)" || { echo "set VIDEO=<youtube url or id>"; exit 1; }
	@test -n "$(TOPIC_ID)" || { echo "set TOPIC_ID=<n>  (see make video-analyse)"; exit 1; }
	cargo run --release -p llm-cli -- video zoom "$(VIDEO)" \
	    --out $(VIDEO_OUT) --topic $(TOPIC_ID) --corpus $(VIDEO_CORPUS) \
	    $(if $(QUESTION),--question "$(QUESTION)",)

## Refresh the website explorer's sample data from a real run
video-explorer-data: video-demo
	@test -d $(WEBSITE_DATA) || mkdir -p $(WEBSITE_DATA)
	cp $(VIDEO_OUT)/lba87kInOJA/analysis.json $(VIDEO_OUT)/lba87kInOJA/graph.json \
	   $(VIDEO_OUT)/lba87kInOJA/matches.json $(WEBSITE_DATA)/
	@echo "sample data refreshed in $(WEBSITE_DATA)"

## Find the videos closest to VIDEO (TOPIC_IDS=1,2 restricts to a subset)
video-discover:
	@test -n "$(VIDEO)" || { echo "set VIDEO=<youtube url or id>"; exit 1; }
	cargo run --release -p llm-cli -- video discover "$(VIDEO)" \
	    --out $(VIDEO_OUT) $(if $(TOPIC_IDS),--topics $(TOPIC_IDS),)

## The whole chain on bundled demo transcripts - no network, no model needed
video-demo: $(VIDEO_FIXTURES)/demo-beyond-einstein.vtt
	@echo "== analyse =="
	THOTBOOK_VIDEO_EMBEDDER=hash cargo run --release -p llm-cli -- video analyse \
	    "https://youtu.be/lba87kInOJA" \
	    --transcript $(VIDEO_FIXTURES)/demo-beyond-einstein.vtt \
	    --out $(VIDEO_OUT) --no-llm --window 30 --overlap 0 --timeline --refresh
	@echo ""
	@echo "== course + paper =="
	THOTBOOK_VIDEO_EMBEDDER=hash cargo run --release -p llm-cli -- video course \
	    lba87kInOJA --out $(VIDEO_OUT) --no-llm --no-mcp --graph
	@echo ""
	@echo "== discover =="
	THOTBOOK_VIDEO_EMBEDDER=hash cargo run --release -p llm-cli -- video discover \
	    lba87kInOJA --out $(VIDEO_OUT) --no-llm \
	    --candidate $(VIDEO_FIXTURES)/demo-candidate-quantum.vtt \
	    --candidate $(VIDEO_FIXTURES)/demo-candidate-markets.vtt \
	    --candidate $(VIDEO_FIXTURES)/demo-candidate-relativity.vtt

$(VIDEO_FIXTURES)/demo-beyond-einstein.vtt:
	python3 $(VIDEO_FIXTURES)/make_fixtures.py

# ============================================================================
# Status and verification
# ============================================================================

## CLI status
status:
	cargo run -p llm-cli -- status

## List available agents
agents:
	cargo run -p llm-cli -- agent

## What is installed, what is running, what is reachable
doctor:
	@echo ""
	@echo "  host"
	@printf "    %-22s %s\n" cpu "$$(sysctl -n machdep.cpu.brand_string)"
	@printf "    %-22s %s threads, %s GiB RAM\n" resources \
	    "$$(sysctl -n hw.ncpu)" "$$(($$(sysctl -n hw.memsize)/1073741824))"
	@printf "    %-22s %s free\n" disk "$$(df -h . | tail -1 | awk '{print $$4}')"
	@echo ""
	@echo "  toolchain"
	@printf "    %-22s %s\n" cargo "$$(cargo --version 2>/dev/null || echo MISSING)"
	@printf "    %-22s %s\n" python "$$(python3 -V 2>&1)"
	@printf "    %-22s %s\n" dllama \
	    "$$(test -x $(DLLAMA_BIN) && echo built || echo 'not built (make dllama-build)')"
	@printf "    %-22s %s\n" polarway \
	    "$$(test -d $(POLARWAY)/polarway-lakehouse && echo resolved || echo MISSING)"
	@echo ""
	@echo "  corpus"
	@printf "    %-22s %s\n" "historia dir" \
	    "$$(test -d $(HISTORIA_DIR) && echo "$$(ls $(HISTORIA_DIR) | wc -l | tr -d ' ') files" || echo MISSING)"
	@printf "    %-22s %s\n" "historia.db" \
	    "$$(test -f $(HISTORIA_DB) && echo "$$(sqlite3 $(HISTORIA_DB) 'select count(*) from documents' 2>/dev/null) docs, integrity $$(sqlite3 $(HISTORIA_DB) 'pragma integrity_check' 2>/dev/null)" || echo 'not built (make historia-db)')"
	@printf "    %-22s %s\n" "thotbook.db" \
	    "$$(test -f $(THOTBOOK_DB) && sqlite3 $(THOTBOOK_DB) 'pragma integrity_check' 2>/dev/null || echo MISSING)"
	@printf "    %-22s %s\n" lakehouse \
	    "$$(test -d $(LAKEHOUSE) && echo "$$(ls $(LAKEHOUSE) 2>/dev/null | wc -l | tr -d ' ') tables" || echo 'not built (make ingest-historia)')"
	@echo ""
	@echo "  models installed"
	@found=0; for d in data/models/*/; do \
	  [ -f "$$d/thotbook-model.json" ] || continue; \
	  found=1; m=$$(basename $$d); \
	  printf "    %-22s %-7s %s\n" "$$m" \
	    "$$($(PY) -c "import json;print(json.load(open('$$d/thotbook-model.json'))['backend'])" 2>/dev/null)" \
	    "$$(du -sh $$d 2>/dev/null | cut -f1)"; \
	done; [ $$found = 1 ] || echo "    (none yet - run: make models)"
	@for d in data/models/*/; do \
	  [ -d "$$d" ] && [ ! -f "$$d/thotbook-model.json" ] && \
	    echo "    (incomplete: $$(basename $$d) - no thotbook-model.json)" || true; \
	done
	@echo ""
	@echo "  endpoints"
	@printf "    %-22s %s\n" "llm-serve :$(PORT)" \
	    "$$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://$(HOST):$(PORT)/health 2>/dev/null | grep -q 200 && echo up || echo down)"
	@printf "    %-22s %s\n" "dllama-api :9990" \
	    "$$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:9990/v1/models 2>/dev/null | grep -qE '200|40' && echo up || echo down)"
	@echo ""

## Check every falsifiable claim in papers/thotbook_ai_arxiv.pdf
verify-paper:
	@$(PY) scripts/verify_paper.py

## Same, as JSON
verify-paper-json:
	@$(PY) scripts/verify_paper.py --json

## Fast subset (skips generation timing)
verify-paper-quick:
	@$(PY) scripts/verify_paper.py --quick

## Build then check the CLI answers
smoke-test: build
	cargo run -p llm-cli -- status
	@echo "smoke test passed."

# ============================================================================
# Documentation
# ============================================================================

## Build Sphinx docs
docs:
	cd docs && $(MAKE) html

## Serve docs on :8000
docs-serve:
	cd docs/build/html && python3 -m http.server 8000

## Clean docs
docs-clean:
	cd docs && $(MAKE) clean

# ============================================================================
# Install / setup
# ============================================================================

## Install the CLI globally
install:
	cargo install --path crates/llm-cli

## Create the lakehouse directory skeleton
setup-lakehouse:
	@mkdir -p data/lakehouse data/training data/ingest data/models data/tokenizers
	@echo "lakehouse directories ready."

## Build, create directories, then show the model menu
setup: setup-lakehouse build
	@echo ""
	@echo "Built. Now pick a model:"
	@$(PY) scripts/thotmodels.py list

# ============================================================================
# Help
# ============================================================================

## Show this help
help:
	@echo ""
	@echo "  thotbook-AmentI  --  private CPU LLM pipeline"
	@echo ""
	@echo "  FIRST RUN"
	@echo "    make setup                     build + show the model menu"
	@echo "    make models                    sizes, ETA, and what fits 32 GB"
	@echo "    make setup-model MODEL=<key>   plan + y/N, then download"
	@echo "    make doctor                    what is installed and running"
	@echo ""
	@echo "  SERVE (pick one)"
	@echo "    make serve MODEL=qwen3-1.7b           candle, F16, :8100"
	@echo "    make dllama-serve MODEL=dllama-qwen3-8b   4-bit, fast, :9990"
	@echo "    make serve-bg / make stop-serve       background the candle one"
	@echo ""
	@echo "  USE FROM OPENCODE"
	@echo "    make opencode-register MODEL=<key>    add to opencode.json"
	@echo "    make opencode-list                    installed vs registered"
	@echo ""
	@echo "  TRAIN ON YOUR OWN HISTORY"
	@echo "    make historia-db               rebuild the session index"
	@echo "    make ingest-historia           -> Delta lakehouse (redacted)"
	@echo "    make tokenize                  -> Arrow shards"
	@echo "    make train-historia            all three, then LoRA"
	@echo "    make train-bench DATA=...      time STEPS=50 steps, extrapolate"
	@echo ""
	@echo "  BUILD / QA"
	@echo "    make build release test check fmt clippy clean"
	@echo "    make verify-paper              arXiv claims vs this tree"
	@echo ""
	@echo "  KNOWLEDGE (learn the corpus)"
	@echo "    make know-backfill             learn every file, fit, write all"
	@echo "    make know-ingest FILE=...      learn one file now (RETRAIN=1)"
	@echo "    make know-retrain              re-fit the concept space (CPU)"
	@echo "    make know-ask Q='...'          ask (LLM=1 to phrase with an LLM)"
	@echo "    make know-chat                 interactive"
	@echo "    make know-agent-install        learn new files every 5 minutes (+ papers/ mirror)"
	@echo "    make papers-sync               mirror papers/*.pdf into HFThot-Research now"
	@echo "    make research-engine           Linux engine for ThotBook Research spaces"
	@echo ""
	@echo "  ROUTER (free local models that fit in RAM; opencode agent)"
	@echo "    make router-pull               download the free models this host can run"
	@echo "    make router-plan               what fits now, what runs together"
	@echo "    make router-install            always-on router + opencode agent thotbook-ai"
	@echo "    make know-train                LoRA on the learnt samples"
	@echo ""
	@echo "  RAG / RESEARCH"
	@echo "    make rag-build INPUT=...       make rag-search QUERY='...'"
	@echo "    make auto-research TOPIC='...' make paper TOPIC='...'"
	@echo ""
	@echo "  VIDEO -> COURSE"
	@echo "    make video-demo                       the whole chain, offline"
	@echo "    make video-analyse VIDEO=<url>        topics, ruptures, references"
	@echo "    make video-course  VIDEO=<url>        course.md  (PAPER=1 -> .tex)"
	@echo "    make video-zoom    VIDEO=<url> TOPIC_ID=2 QUESTION='...'"
	@echo "    make video-discover VIDEO=<url> [TOPIC_IDS=1,2]"
	@echo ""
	@echo "  Variables: MODEL TABLE DATA EPOCHS LR MODE RANK HOST PORT"
	@echo "             NTHREADS WORKERS STEPS LAKEHOUSE HISTORIA_DIR"
	@echo "             VIDEO TRANSCRIPT VIDEO_OUT VIDEO_CORPUS TOPIC_ID TOPIC_IDS"
	@echo ""
	@echo "  Multi-node dllama (worker on the VPS, root here):"
	@echo "    on the VPS:  ./dllama worker --port 9999 --nthreads 4"
	@echo "    here:        make dllama-serve MODEL=dllama-qwen3-8b \\"
	@echo "                     WORKERS=VPS_HOST:9999"
	@echo ""
