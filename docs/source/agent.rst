ThotBook-AI as an agent
=======================

ThotBook-AI runs as a complete coding and research agent in `opencode
<https://opencode.ai>`_ on **free, local** models only, chosen per request by
``thotbook-router`` (crate ``llm-router``) from what the host can hold *now*.

Install and run
---------------

.. code-block:: bash

   make ollama-install      # Ollama's signed build (macOS); Linux: ollama.com/download
   make router-pull         # the free models this host can run, best of each family
   make router-plan         # what fits in memory now, what runs together
   make router-install      # always-on router (launchd) + the opencode agent
   opencode run --agent thotbook-ai "summarise crates/llm-router"

The router serves ``http://127.0.0.1:8190/v1`` (OpenAI-compatible). opencode
talks to it through the provider ``thotbook``; the agent ``thotbook-ai`` pins
the model ``thotbook/thotbook-ai``.

How a model is chosen
---------------------

Memory is the hard constraint.

.. math::

   B = A + L_{\text{router}} - R

where :math:`A` is the memory available without swapping (macOS ``vm_stat``:
free + inactive + speculative + purgeable pages; Linux ``MemAvailable``),
:math:`L_{\text{router}}` what the router's own resident models hold (it can
unload them) and :math:`R` a reserve (3 GB by default). A model needs

.. math::

   m = w + \tfrac{w}{10} + c \cdot \kappa \cdot n_{\text{ctx}} + 300\ \text{MiB},
   \qquad \kappa = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_{\text{head}} \cdot 2\ \text{bytes}

with :math:`w` the GGUF weights, :math:`n_{\text{ctx}} = 16384` and
:math:`c = 1/2` for the q8_0 KV cache the router starts Ollama with; the
measured size replaces the estimate once a model is loaded.

The plan takes the best tool-capable model that fits, then every other one
that still fits (at most ``--max-models``, 3 by default): those stay resident
**side by side**. A request with ``model: "thotbook-ai"`` goes to the best
*idle* model of the plan — tool-capable if the request carries tools — so
concurrent requests run on different models. A model that is not resident is
loaded only once idle ones have been unloaded to make room; if the host still
cannot hold it, the request is refused with HTTP 507. Nothing is ever swapped.

Hosted models (Ollama ``-cloud``) are never used by the router: nothing
leaves the host. **No OpenAI model is ever used** — GPT, o-series, Codex,
``gpt-oss`` weights and OpenAI endpoints are refused in code. AmentI
(``llm-serve`` with the learnt corpus, see :doc:`knowledge`) is listed as
``amenti``.

opencode's free models
----------------------

``make opencode-agent`` also writes one helper subagent
(``thotbook-free-*``) per free opencode (Zen) model that has tool calling and
a disclosed, non-OpenAI vendor. The ``thotbook-ai`` agent delegates
independent sub-tasks to several of them in parallel with opencode's task
tool. They are hosted models: they receive public material and code only —
``thotbook-know`` is denied to them and the research MCP answers them with
public documents only.

Endpoints
---------

======================================  ==============================================
``GET  /v1/models``                     ``thotbook-ai`` + every local model, with fit
``POST /v1/chat/completions``           routed; ``x-thotbook-model`` names the model
``GET  /v1/router/status``              the plan: memory, budget, models, in-flight
``POST /v1/router/refresh``             re-measure now
``GET  /health``                        selected models, budget
======================================  ==============================================
