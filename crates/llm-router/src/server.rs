//! One OpenAI-compatible endpoint in front of every local model.
//!
//! `model: "thotbook-ai"` (or `auto`) lets the router choose: among the models
//! the memory plan allows, a tool-capable one when the request carries tools,
//! the best idle one first — so concurrent requests run on different models
//! in parallel. A model that is not resident is loaded only when the host has
//! room for it (idle models are unloaded first); otherwise the request is
//! refused with 507, never swapped. Streaming answers send their headers at
//! once and keep-alive comments while the model reads a long prompt.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::backend::{self, Endpoints};
use crate::memory::{gib, host_memory, HostMemory};
use crate::plan::{make_plan, Backend, Model, Plan};

pub const AUTO: &[&str] = &["thotbook-ai", "auto", "thotbook-ai:auto"];
pub const AMENTI: &[&str] = &["amenti", "thotbook-ai-knowledge", "qwen3-0.6b"];

#[derive(Debug, Clone)]
pub struct Settings {
    pub endpoints: Endpoints,
    pub reserve: u64,
    pub max_models: usize,
}

pub struct App {
    pub settings: Settings,
    http: reqwest::Client,
    plan: RwLock<(Instant, Plan)>,
    inflight: Mutex<HashMap<String, usize>>,
}

struct Inflight(Arc<App>, String);

impl Inflight {
    fn new(app: &Arc<App>, id: &str) -> Self {
        *app.inflight.lock().unwrap().entry(id.to_string()).or_default() += 1;
        Inflight(app.clone(), id.to_string())
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        if let Some(n) = self.0.inflight.lock().unwrap().get_mut(&self.1) {
            *n = n.saturating_sub(1);
        }
    }
}

impl App {
    pub async fn new(settings: Settings) -> Arc<Self> {
        let http = backend::client();
        let plan = compute(&http, &settings).await;
        Arc::new(App { settings, http, plan: RwLock::new((Instant::now(), plan)), inflight: Mutex::new(HashMap::new()) })
    }

    pub fn plan(&self) -> Plan {
        self.plan.read().unwrap().1.clone()
    }

    pub async fn refresh(&self) -> Plan {
        let p = compute(&self.http, &self.settings).await;
        if p.memory.pressure >= 4 {
            // Critical pressure: give memory back now rather than let the host swap.
            for m in p.models.iter().filter(|m| m.managed && m.loaded.is_some()) {
                if self.busy(&m.id) == 0 {
                    tracing::warn!(model = %m.id, "critical memory pressure: unloading");
                    backend::ollama_unload(&self.http, &self.settings.endpoints.ollama, &m.id).await;
                }
            }
        }
        *self.plan.write().unwrap() = (Instant::now(), p.clone());
        p
    }

    async fn fresh_plan(&self) -> Plan {
        let stale = self.plan.read().unwrap().0.elapsed() > Duration::from_secs(10);
        if stale {
            self.refresh().await
        } else {
            self.plan()
        }
    }

    fn busy(&self, id: &str) -> usize {
        self.inflight.lock().unwrap().get(id).copied().unwrap_or(0)
    }

    /// The model for a request, or why none can serve it.
    pub fn choose(&self, plan: &Plan, want: &str, tools: bool) -> Result<Model, (StatusCode, String)> {
        if crate::catalog::is_openai(want) {
            return Err((StatusCode::FORBIDDEN, format!("{want}: OpenAI models are never used by thotbook-ai")));
        }
        let want = want.rsplit('/').next().unwrap_or(want);
        if AUTO.contains(&want) {
            let mut pool: Vec<&Model> = plan.selected.iter().filter_map(|id| plan.get(id)).filter(|m| !tools || m.tools).collect();
            if pool.is_empty() {
                let why = if tools { "no tool-capable local model fits in host memory now" } else { "no local model fits in host memory now" };
                return Err((StatusCode::INSUFFICIENT_STORAGE, format!("{why} (budget {:.1} GB)", gib(plan.budget))));
            }
            pool.sort_by_key(|m| (self.busy(&m.id), Reverse(m.score())));
            return Ok(pool[0].clone());
        }
        let m = if AMENTI.contains(&want) { plan.models.iter().find(|m| m.backend == Backend::Amenti) } else { plan.get(want) };
        match m {
            None => Err((StatusCode::NOT_FOUND, format!("unknown model {want}; GET /v1/models lists the local ones"))),
            Some(m) if !m.local => Err((StatusCode::FORBIDDEN, format!("{want} is hosted, not local: refused"))),
            Some(m) if !plan.fits_alone(m) => Err((
                StatusCode::INSUFFICIENT_STORAGE,
                format!("{want} needs ~{:.1} GB; the host can give {:.1} GB now", gib(m.need()), gib(plan.budget)),
            )),
            Some(m) => Ok(m.clone()),
        }
    }

    /// Make room for an Ollama model that is not resident: unload idle ones
    /// until the host has its size plus the reserve free, or refuse.
    async fn ensure_room(&self, m: &Model) -> Result<(), (StatusCode, String)> {
        let base = &self.settings.endpoints.ollama;
        for _ in 0..6 {
            let loaded = backend::ollama_loaded(&self.http, base).await;
            if loaded.iter().any(|(n, _)| *n == m.id) {
                return Ok(());
            }
            let mem = host_memory().unwrap_or(HostMemory { total: 0, available: 0, pressure: 4 });
            if !mem.under_pressure() && mem.available >= m.estimate + self.settings.reserve {
                return Ok(());
            }
            let Some((victim, _)) = loaded.iter().filter(|(n, _)| self.busy(n) == 0).max_by_key(|(_, b)| *b) else {
                break;
            };
            tracing::info!(unload = %victim, for_model = %m.id, "making room");
            backend::ollama_unload(&self.http, base, victim).await;
            tokio::time::sleep(Duration::from_millis(800)).await;
        }
        Err((
            StatusCode::INSUFFICIENT_STORAGE,
            format!("not enough free memory to load {} (~{:.1} GB + {:.1} GB reserve) without swapping", m.id, gib(m.estimate), gib(self.settings.reserve)),
        ))
    }
}

async fn compute(http: &reqwest::Client, s: &Settings) -> Plan {
    let models = backend::inventory(http, &s.endpoints).await;
    let mem = host_memory().unwrap_or(HostMemory { total: 0, available: 0, pressure: 4 });
    make_plan(models, mem, s.reserve, s.max_models)
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/router/status", get(status))
        .route("/v1/router/refresh", post(refresh))
        .route("/v1/chat/completions", post(chat))
        .with_state(app)
}

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": "thotbook_router"}}))).into_response()
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let p = app.plan();
    Json(json!({"status": "ok", "selected": p.selected, "budget_gb": gib(p.budget), "available_gb": gib(p.memory.available), "pressure": p.memory.pressure}))
}

async fn status(State(app): State<Arc<App>>) -> Json<Value> {
    let p = app.fresh_plan().await;
    let inflight = app.inflight.lock().unwrap().clone();
    Json(json!({"plan": p, "inflight": inflight}))
}

async fn refresh(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"plan": app.refresh().await}))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let p = app.fresh_plan().await;
    let mut data = vec![json!({"id": "thotbook-ai", "object": "model", "owned_by": "thotbook-router",
                                "description": "auto: the best local model that fits in memory now"})];
    for m in p.models.iter().filter(|m| m.local) {
        data.push(json!({"id": m.id, "object": "model", "owned_by": m.family, "tools": m.tools,
                         "selected": p.selected.contains(&m.id), "fits": p.fits_alone(m), "estimate_gb": gib(m.need())}));
    }
    Json(json!({"object": "list", "data": data}))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn sse(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let want = req["model"].as_str().unwrap_or("thotbook-ai").to_string();
    let tools = req["tools"].as_array().map(|a| !a.is_empty()).unwrap_or(false);
    let stream = req["stream"].as_bool().unwrap_or(false);
    let plan = app.fresh_plan().await;
    let model = match app.choose(&plan, &want, tools) {
        Ok(m) => m,
        Err((s, msg)) => return error(s, msg),
    };
    if model.backend == Backend::Ollama {
        if let Err((s, msg)) = app.ensure_room(&model).await {
            return error(s, msg);
        }
    }
    let base = match model.backend {
        Backend::Ollama => app.settings.endpoints.ollama.clone(),
        Backend::Amenti => app.settings.endpoints.amenti.clone().unwrap_or_default(),
    };
    req["model"] = json!(model.id);
    if model.backend == Backend::Amenti {
        // llm-serve answers in one piece and has no tool calling.
        if let Some(o) = req.as_object_mut() {
            o.remove("tools");
            o.remove("tool_choice");
            o.remove("stream");
            o.remove("stream_options");
        }
    }
    tracing::info!(requested = %want, served_by = %model.id, tools, stream, "chat");
    let guard = Inflight::new(&app, &model.id);
    let url = format!("{base}/v1/chat/completions");
    let upstream = app.http.post(url).json(&req).send();

    if !stream {
        let r = match upstream.await {
            Ok(r) => r,
            Err(e) => return error(StatusCode::BAD_GATEWAY, format!("{}: {e}", model.id)),
        };
        let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let bytes = r.bytes().await.unwrap_or_default();
        drop(guard);
        return Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-thotbook-model", model.id)
            .body(Body::from(bytes))
            .unwrap_or_else(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "response"));
    }

    // Streaming: headers now, keep-alive while the model reads the prompt.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let id = model.id.clone();
    let backend_kind = model.backend;
    tokio::spawn(async move {
        let _guard = guard;
        let mut tick = tokio::time::interval(Duration::from_secs(10));
        tick.tick().await;
        tokio::pin!(upstream);
        let resp = loop {
            tokio::select! {
                r = &mut upstream => break r,
                _ = tick.tick() => {
                    if tx.send(Ok(Bytes::from_static(b": thotbook-router: model is reading the prompt\n\n"))).await.is_err() { return; }
                }
            }
        };
        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Ok(sse(&json!({"error": {"message": format!("{id}: {e}")}})))).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let text = resp.text().await.unwrap_or_default();
            let _ = tx.send(Ok(sse(&json!({"error": {"message": format!("{id}: {text}")}})))).await;
            return;
        }
        if backend_kind == Backend::Amenti {
            // One answer → an OpenAI chunk stream.
            let v: Value = resp.json().await.unwrap_or(Value::Null);
            let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
            let base = json!({"id": format!("chatcmpl-{}", now()), "object": "chat.completion.chunk", "created": now(), "model": id});
            let mut c1 = base.clone();
            c1["choices"] = json!([{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": null}]);
            let mut c2 = base;
            c2["choices"] = json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]);
            let _ = tx.send(Ok(sse(&c1))).await;
            let _ = tx.send(Ok(sse(&c2))).await;
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            return;
        }
        let mut s = resp.bytes_stream();
        while let Some(chunk) = s.next().await {
            if tx.send(chunk.map_err(std::io::Error::other)).await.is_err() {
                return;
            }
        }
    });
    let body = Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|x| (x, rx)) }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-thotbook-model", model.id)
        .body(body)
        .unwrap_or_else(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "response"))
}
