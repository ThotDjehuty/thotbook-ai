//! `llm-router` — ThotBook-AI's model router.
//!
//! Agents (opencode, Claude Code, scripts) talk to one OpenAI-compatible
//! endpoint; the router decides which **free, local** models may run, from
//! what the host can give *now*:
//!
//! ```text
//!  host memory (vm_stat / MemAvailable) ─┐
//!  Ollama models (GGUF size + KV cache)  ├─► plan: best tool model first, then
//!  AmentI (llm-serve, learnt corpus)     ┘   every other one that still fits
//!                                             │
//!  POST /v1/chat/completions {model: "thotbook-ai"} ─► idle selected model
//!  (tools → a tool-capable one; concurrent requests → different models)
//! ```
//!
//! Hosted models (Ollama "-cloud") are never used: nothing leaves the host.
//! A model that does not fit is refused with 507, never swapped in.

pub mod backend;
pub mod catalog;
pub mod memory;
pub mod plan;
pub mod server;
