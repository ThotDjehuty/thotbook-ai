//! A client for the `thotbook-research` MCP server — the course's source of
//! *real* priors.
//!
//! A course written from a transcript alone is a transcript with headings. What
//! makes it a course is that the theorem is named the way the literature names
//! it, the pivot equation is the one already typeset in a paper of the corpus,
//! and the prerequisites point at material that exists. None of that is in the
//! video; all of it is in ThotBook. This module is the bridge.
//!
//! # Transport
//!
//! MCP JSON-RPC 2.0 over **stdio**: the server is a child process, requests go
//! to its stdin, responses come back on its stdout, one JSON object per line
//! (the MCP stdio framing). LSP-style `Content-Length` headers are accepted on
//! read as well, because a server built on an LSP-flavoured SDK will emit them
//! and silently hanging on a framing mismatch is the worst possible failure
//! mode here.
//!
//! The handshake is `initialize` → `notifications/initialized` → `tools/call`,
//! done once per process and cached for the life of the client.
//!
//! # Degradation is the contract
//!
//! Every public method returns an empty result rather than an error, and logs
//! at `debug`. A missing `node`, a server that was never built, a tool that
//! returns garbage, a 10-second hang — none of them may fail a course build,
//! because the course is the deliverable and the priors are an enrichment. The
//! *visible* consequence is carried elsewhere: [`crate::course::CourseReport`]
//! reports `mcp_used`, and the document says in plain French that the priors
//! were unavailable. Silent degradation is the thing this design forbids; what
//! it allows is degradation that announces itself.
//!
//! A hard call budget ([`McpConfig::max_calls`]) bounds the whole thing: once
//! spent, every further call short-circuits. A 12-chapter course must not fire
//! 60 subprocess round-trips.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{json, Value};

/// Where the server lives when nothing says otherwise: the ThotCloud checkout
/// next to thotbook-ai (`THOTBOOK_MCP_CMD` overrides it).
pub const DEFAULT_MCP_CMD: &str = "node ../ThotCloud/services/thotbook-research-mcp/dist/index.js";

/// Protocol version this client speaks. Servers negotiate downwards; a server
/// that refuses is treated like a server that is absent.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

// --------------------------------------------------------------------------- //
// Configuration
// --------------------------------------------------------------------------- //

/// How to reach the server, and how much of it we are allowed to use.
#[derive(Debug, Clone)]
pub struct McpConfig {
    /// Full command line, split on whitespace. `THOTBOOK_MCP_CMD` overrides it.
    pub command: String,
    /// Per-call deadline, handshake included. Short on purpose: a course build
    /// is interactive, and a stalled subprocess must cost seconds, not minutes.
    pub timeout: Duration,
    /// Retries after the first failure. One, because the only failure a retry
    /// fixes is a cold start; a second failure means the server is not there.
    pub retries: usize,
    /// Total tool calls allowed for the lifetime of the client.
    pub max_calls: usize,
    pub enabled: bool,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            command: DEFAULT_MCP_CMD.to_string(),
            timeout: Duration::from_secs(10),
            retries: 1,
            max_calls: 24,
            enabled: true,
        }
    }
}

impl McpConfig {
    /// Read `THOTBOOK_MCP_CMD` (command line) and `THOTBOOK_VIDEO_NO_MCP`
    /// (set ⇒ disabled, the same shape as `THOTBOOK_VIDEO_NO_LLM`).
    pub fn from_env() -> Self {
        Self {
            command: std::env::var("THOTBOOK_MCP_CMD")
                .unwrap_or_else(|_| DEFAULT_MCP_CMD.to_string()),
            enabled: std::env::var("THOTBOOK_VIDEO_NO_MCP").is_err(),
            ..Default::default()
        }
    }
}

// --------------------------------------------------------------------------- //
// Framing
// --------------------------------------------------------------------------- //

/// Serialise one JSON-RPC message in MCP stdio framing: compact JSON, one line.
pub fn encode_message(message: &Value) -> Vec<u8> {
    let mut out = serde_json::to_vec(message).unwrap_or_else(|_| b"{}".to_vec());
    out.push(b'\n');
    out
}

/// Read one JSON-RPC message, accepting either framing.
///
/// Returns `Ok(None)` at end of stream. Blank lines and non-JSON noise (a
/// server that logs to stdout, which happens) are skipped rather than treated
/// as a protocol error: the alternative is a build that dies because a
/// dependency printed a deprecation warning.
pub fn decode_message(reader: &mut impl BufRead) -> std::io::Result<Option<Value>> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // LSP-style framing: headers, blank line, then exactly `len` bytes.
        if let Some(rest) = trimmed
            .to_ascii_lowercase()
            .strip_prefix("content-length:")
            .map(|s| s.trim().to_string())
        {
            let Ok(len) = rest.parse::<usize>() else {
                continue;
            };
            // Drain the remaining headers.
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h)? == 0 {
                    return Ok(None);
                }
                if h.trim().is_empty() {
                    break;
                }
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf)?;
            match serde_json::from_slice::<Value>(&buf) {
                Ok(v) => return Ok(Some(v)),
                Err(e) => {
                    tracing::debug!(error = %e, "undecodable content-length body, skipping");
                    continue;
                }
            }
        }

        match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => return Ok(Some(v)),
            Err(_) => {
                tracing::debug!(line = %trimmed.chars().take(200).collect::<String>(), "non-JSON line on mcp stdout, skipping");
                continue;
            }
        }
    }
}

/// Pull messages until the response with `id` arrives.
///
/// Notifications and responses to *other* ids are skipped — the server is free
/// to send progress notifications mid-call, and correlating strictly by id is
/// the only thing that keeps a slow `arxiv_search` from being answered with the
/// previous call's payload. `max_skips` bounds a chatty server.
fn correlate(
    id: u64,
    max_skips: usize,
    next: &mut dyn FnMut() -> Result<Option<Value>, String>,
) -> Result<Value, String> {
    for _ in 0..=max_skips {
        match next()? {
            None => return Err("server closed the stream".into()),
            Some(msg) => {
                let matches = msg
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .map(|got| got == id)
                    .unwrap_or(false);
                if !matches {
                    continue;
                }
                if let Some(err) = msg.get("error") {
                    return Err(format!("jsonrpc error: {err}"));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }
    Err(format!(
        "no response to id {id} within {max_skips} messages"
    ))
}

/// A JSON-RPC 2.0 peer over any reader/writer pair.
///
/// Exists as its own type so the framing and the id correlation can be tested
/// against an in-process `Cursor`/`Vec<u8>` instead of a real subprocess — the
/// tests in this module never spawn anything.
pub struct JsonRpc<R: BufRead, W: Write> {
    reader: R,
    writer: W,
    next_id: u64,
    /// How many unrelated messages to tolerate before a request gives up.
    pub max_skips: usize,
}

impl<R: BufRead, W: Write> JsonRpc<R, W> {
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            next_id: 1,
            max_skips: 32,
        }
    }

    /// Bytes written so far, for assertions.
    pub fn into_writer(self) -> W {
        self.writer
    }

    /// Send a notification (no id, no response expected).
    pub fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.writer
            .write_all(&encode_message(&msg))
            .and_then(|_| self.writer.flush())
            .map_err(|e| e.to_string())
    }

    /// Send a request and return its `result`.
    pub fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.writer
            .write_all(&encode_message(&msg))
            .and_then(|_| self.writer.flush())
            .map_err(|e| e.to_string())?;

        let reader = &mut self.reader;
        let max_skips = self.max_skips;
        correlate(id, max_skips, &mut || {
            decode_message(reader).map_err(|e| e.to_string())
        })
    }
}

// --------------------------------------------------------------------------- //
// Parsed results
// --------------------------------------------------------------------------- //

/// One ThotBook item — a paper, a notebook, an arXiv preprint.
///
/// The server answers in Markdown for human consumption, so these are parsed
/// out of it. Parsing prose is fragile by nature, which is another reason every
/// method degrades to an empty vector instead of erroring: a server that
/// changes its formatting must cost the course its priors, not its build.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpHit {
    pub title: String,
    /// ThotBook id (`paper:…`, a slug) when the server printed one.
    pub id: Option<String>,
    /// `paper`, `notebook`, `equation`, or empty when the tool does not say.
    pub kind: String,
    pub snippet: String,
}

/// One equation lifted from the corpus, with its LaTeX body.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpEquation {
    /// The label or section the server attached to it.
    pub label: String,
    /// The body, *without* the `$$` delimiters.
    pub latex: String,
    /// `paper: <id>` / `notebook: <id>` as printed.
    pub source: String,
    pub context: String,
}

/// Parse the numbered Markdown list the list/search tools return.
pub fn parse_hits(text: &str) -> Vec<McpHit> {
    let mut out: Vec<McpHit> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        // "1. 📄 [paper] **Title** (category)" or "3. **Title** (2024)"
        let is_item = line
            .split_once('.')
            .map(|(head, _)| !head.is_empty() && head.chars().all(|c| c.is_ascii_digit()))
            .unwrap_or(false);
        if is_item {
            if let Some(title) = between(line, "**", "**") {
                let kind = between(line, "[", "]").unwrap_or_default();
                out.push(McpHit {
                    title,
                    kind,
                    ..Default::default()
                });
            }
            continue;
        }
        // Continuation lines belong to the hit above.
        let Some(last) = out.last_mut() else {
            continue;
        };
        if last.id.is_none() {
            if let Some(after) = line.split("ID:").nth(1) {
                if let Some(id) = between(after, "`", "`") {
                    last.id = Some(id);
                }
            }
        }
        if last.snippet.is_empty() && !line.starts_with("Tags:") && !line.contains("ID:") {
            last.snippet = line.to_string();
        }
    }
    out
}

/// Parse the `$$ … $$` blocks of `thotbook_equations`.
pub fn parse_equations(text: &str) -> Vec<McpEquation> {
    let mut out = Vec::new();
    let mut label = String::new();
    let mut source = String::new();
    let mut body: Option<String> = None;

    for raw in text.lines() {
        let line = raw.trim();
        if line == "$$" {
            match body.take() {
                // Opening delimiter.
                None => body = Some(String::new()),
                // Closing delimiter: emit.
                Some(latex) => {
                    let latex = latex.trim().to_string();
                    if !latex.is_empty() {
                        out.push(McpEquation {
                            label: std::mem::take(&mut label),
                            latex,
                            source: std::mem::take(&mut source),
                            context: String::new(),
                        });
                    }
                }
            }
            continue;
        }
        if let Some(acc) = body.as_mut() {
            if !acc.is_empty() {
                acc.push('\n');
            }
            acc.push_str(line);
            continue;
        }
        if let Some(l) = between(line, "**", "**") {
            label = l;
            source = between(line, "(", ")").unwrap_or_default();
            continue;
        }
        if let Some(ctx) = line.strip_prefix("Context:") {
            if let Some(last) = out.last_mut() {
                last.context = ctx.trim().to_string();
            }
        }
    }
    out
}

/// Parse the backtick-separated tag list of `thotbook_topics`.
pub fn parse_topics(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        match after.find('`') {
            Some(end) => {
                let t = after[..end].trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                rest = &after[end + 1..];
            }
            None => break,
        }
    }
    out
}

fn between(s: &str, open: &str, close: &str) -> Option<String> {
    let start = s.find(open)? + open.len();
    let rest = &s[start..];
    let end = rest.find(close)?;
    let got = rest[..end].trim();
    if got.is_empty() {
        None
    } else {
        Some(got.to_string())
    }
}

// --------------------------------------------------------------------------- //
// The client
// --------------------------------------------------------------------------- //

/// A live child process plus the plumbing to talk to it with a deadline.
///
/// stdout is drained by a dedicated thread into a channel. That indirection is
/// what buys the timeout: `std` pipes have no read deadline, so without a
/// thread a server that accepts a request and never answers would hang the
/// build forever.
struct Session {
    child: Child,
    stdin: ChildStdin,
    inbox: Receiver<Value>,
    next_id: u64,
}

impl Drop for Session {
    fn drop(&mut self) {
        // Closing stdin is the polite shutdown for an MCP stdio server; the
        // kill is the one that actually guarantees no orphan is left behind.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The MCP client. Cheap to construct, lazily connected, always safe to call.
pub struct McpClient {
    config: McpConfig,
    /// `None` until the first call; `Some(None)` once a connection attempt has
    /// failed, so a missing server costs one spawn and not one per chapter.
    session: Mutex<Option<Option<Session>>>,
    calls: AtomicUsize,
    failures: AtomicUsize,
}

impl McpClient {
    pub fn new(config: McpConfig) -> Self {
        Self {
            config,
            session: Mutex::new(None),
            calls: AtomicUsize::new(0),
            failures: AtomicUsize::new(0),
        }
    }

    /// Build from the environment (see [`McpConfig::from_env`]).
    pub fn from_env() -> Self {
        Self::new(McpConfig::from_env())
    }

    /// A client that never spawns anything and always returns empty results.
    /// Use it in tests and wherever the caller must be sure nothing escapes the
    /// process.
    pub fn disabled() -> Self {
        Self::new(McpConfig {
            enabled: false,
            ..McpConfig::from_env()
        })
    }

    /// Was the client configured to reach out at all?
    pub fn is_enabled(&self) -> bool {
        self.config.enabled && self.config.max_calls > 0
    }

    /// Tool calls that returned usable content. Zero after a whole course build
    /// means the priors never arrived, and the document must say so.
    pub fn successful_calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    /// Calls that failed or timed out.
    pub fn failed_calls(&self) -> usize {
        self.failures.load(Ordering::Relaxed)
    }

    /// Remaining budget.
    pub fn budget_left(&self) -> usize {
        self.config.max_calls.saturating_sub(
            self.calls.load(Ordering::Relaxed) + self.failures.load(Ordering::Relaxed),
        )
    }

    // ---------------------------------------------------------------- //
    // Typed tools
    // ---------------------------------------------------------------- //

    /// `thotbook_search` — papers, notebooks and equations at once.
    pub fn search(&self, query: &str, limit: usize) -> Vec<McpHit> {
        self.text("thotbook_search", json!({"query": query, "limit": limit}))
            .map(|t| parse_hits(&t))
            .unwrap_or_default()
    }

    /// `thotbook_papers` — the indexed papers, optionally filtered.
    pub fn papers(&self, query: Option<&str>, limit: usize) -> Vec<McpHit> {
        let mut args = json!({"limit": limit});
        if let Some(q) = query {
            args["query"] = json!(q);
        }
        self.text("thotbook_papers", args)
            .map(|t| {
                let mut hits = parse_hits(&t);
                for h in hits.iter_mut() {
                    h.kind = "paper".into();
                }
                hits
            })
            .unwrap_or_default()
    }

    /// `thotbook_notebooks` — the indexed companion notebooks.
    pub fn notebooks(&self, query: Option<&str>, limit: usize) -> Vec<McpHit> {
        let mut args = json!({"limit": limit});
        if let Some(q) = query {
            args["query"] = json!(q);
        }
        self.text("thotbook_notebooks", args)
            .map(|t| {
                let mut hits = parse_hits(&t);
                for h in hits.iter_mut() {
                    h.kind = "notebook".into();
                }
                hits
            })
            .unwrap_or_default()
    }

    /// `thotbook_equations` — LaTeX already typeset somewhere in the corpus.
    /// This is the preferred source for a chapter's pivot equation.
    pub fn equations(&self, query: &str, limit: usize) -> Vec<McpEquation> {
        self.text(
            "thotbook_equations",
            json!({"query": query, "limit": limit}),
        )
        .map(|t| parse_equations(&t))
        .unwrap_or_default()
    }

    /// `thotbook_topics` — the corpus' own tag vocabulary.
    pub fn topics(&self) -> Vec<String> {
        self.text("thotbook_topics", json!({}))
            .map(|t| parse_topics(&t))
            .unwrap_or_default()
    }

    /// `thotbook_paper_prerequisites` — the reading roadmap for a paper.
    /// Returned raw: it is already a structured Markdown roadmap, and
    /// re-parsing it would lose more than it gains.
    pub fn paper_prerequisites(&self, arxiv_id: &str, depth: &str) -> Option<String> {
        self.text(
            "thotbook_paper_prerequisites",
            json!({"arxiv_id": arxiv_id, "depth": depth}),
        )
    }

    /// `thotbook_paper_explain` — a levelled explanation of a paper.
    pub fn paper_explain(&self, arxiv_id: &str, audience: &str) -> Option<String> {
        self.text(
            "thotbook_paper_explain",
            json!({"arxiv_id": arxiv_id, "audience": audience}),
        )
    }

    /// `thotbook_arxiv_search` — live arXiv, for the bibliography.
    pub fn arxiv_search(&self, query: &str, max_results: usize) -> Vec<McpHit> {
        self.text(
            "thotbook_arxiv_search",
            json!({"query": query, "max_results": max_results.clamp(1, 50)}),
        )
        .map(|t| {
            let mut hits = parse_hits(&t);
            for h in hits.iter_mut() {
                h.kind = "arxiv".into();
            }
            hits
        })
        .unwrap_or_default()
    }

    // ---------------------------------------------------------------- //
    // Plumbing
    // ---------------------------------------------------------------- //

    /// Call a tool and concatenate its text content blocks. `None` on any
    /// failure, including "disabled" and "out of budget".
    pub fn call_tool_text(&self, tool: &str, args: Value) -> Option<String> {
        self.text(tool, args)
    }

    fn text(&self, tool: &str, args: Value) -> Option<String> {
        if !self.is_enabled() {
            tracing::debug!(tool, "mcp disabled, skipping");
            return None;
        }
        if self.budget_left() == 0 {
            tracing::debug!(tool, "mcp call budget exhausted, skipping");
            return None;
        }

        let mut last = String::new();
        for attempt in 0..=self.config.retries {
            match self.call_once(tool, &args) {
                Ok(result) => {
                    let text = text_content(&result);
                    if text.trim().is_empty() {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        tracing::debug!(tool, "mcp tool returned no text content");
                        return None;
                    }
                    self.calls.fetch_add(1, Ordering::Relaxed);
                    return Some(text);
                }
                Err(e) => {
                    last = e;
                    // A dead pipe is unrecoverable for this session; drop it so
                    // the retry gets a fresh process.
                    if let Ok(mut guard) = self.session.lock() {
                        *guard = None;
                    }
                    tracing::debug!(tool, attempt, error = %last, "mcp call failed");
                }
            }
        }
        self.failures.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(tool, error = %last, "mcp unavailable, continuing without priors");
        None
    }

    fn call_once(&self, tool: &str, args: &Value) -> Result<Value, String> {
        let mut guard = self.session.lock().map_err(|_| "mcp mutex poisoned")?;
        if guard.is_none() {
            *guard = Some(self.connect().ok());
        }
        let session = guard
            .as_mut()
            .and_then(|s| s.as_mut())
            .ok_or_else(|| "mcp server unavailable".to_string())?;
        let params = json!({"name": tool, "arguments": args});
        let result = request(session, "tools/call", params, self.config.timeout)?;
        if result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err(format!("tool {tool} reported an error: {result}"));
        }
        Ok(result)
    }

    /// Spawn the server and run the handshake.
    fn connect(&self) -> Result<Session, String> {
        let mut parts = self.config.command.split_whitespace();
        let program = parts.next().ok_or("empty THOTBOOK_MCP_CMD")?;
        let argv: Vec<&str> = parts.collect();

        let mut child = Command::new(program)
            .args(&argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // The server logs to stderr; inheriting it would interleave Node
            // warnings with the CLI's own output, so it goes to /dev/null.
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawning `{}`: {e}", self.config.command))?;

        let stdin = child.stdin.take().ok_or("no stdin on the mcp child")?;
        let stdout = child.stdout.take().ok_or("no stdout on the mcp child")?;
        let (tx, inbox) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            while let Ok(Some(msg)) = decode_message(&mut reader) {
                if tx.send(msg).is_err() {
                    break;
                }
            }
        });

        let mut session = Session {
            child,
            stdin,
            inbox,
            next_id: 1,
        };

        let init = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "llm-video", "version": env!("CARGO_PKG_VERSION")},
        });
        request(&mut session, "initialize", init, self.config.timeout)?;
        notify(&mut session, "notifications/initialized", json!({}))?;
        tracing::debug!(command = %self.config.command, "mcp session ready");
        Ok(session)
    }
}

fn notify(session: &mut Session, method: &str, params: Value) -> Result<(), String> {
    let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
    session
        .stdin
        .write_all(&encode_message(&msg))
        .and_then(|_| session.stdin.flush())
        .map_err(|e| e.to_string())
}

fn request(
    session: &mut Session,
    method: &str,
    params: Value,
    timeout: Duration,
) -> Result<Value, String> {
    let id = session.next_id;
    session.next_id += 1;
    let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    session
        .stdin
        .write_all(&encode_message(&msg))
        .and_then(|_| session.stdin.flush())
        .map_err(|e| e.to_string())?;

    let inbox = &session.inbox;
    let deadline = std::time::Instant::now() + timeout;
    correlate(id, 64, &mut || {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match inbox.recv_timeout(left) {
            Ok(v) => Ok(Some(v)),
            Err(RecvTimeoutError::Timeout) => Err(format!("timed out after {timeout:?}")),
            Err(RecvTimeoutError::Disconnected) => Ok(None),
        }
    })
}

/// Concatenate the `text` blocks of an MCP `tools/call` result.
pub fn text_content(result: &Value) -> String {
    result
        .get("content")
        .and_then(|c| c.as_array())
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A canned server: the responses it will hand out, in order, already
    /// framed. Nothing is spawned.
    fn fake(responses: &[Value], content_length_framing: bool) -> Cursor<Vec<u8>> {
        let mut buf = Vec::new();
        for r in responses {
            let body = serde_json::to_vec(r).unwrap();
            if content_length_framing {
                buf.extend_from_slice(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes());
                buf.extend_from_slice(&body);
            } else {
                buf.extend_from_slice(&body);
                buf.push(b'\n');
            }
        }
        Cursor::new(buf)
    }

    #[test]
    fn a_request_is_line_framed_valid_jsonrpc() {
        let reader = fake(
            &[json!({"jsonrpc": "2.0", "id": 1, "result": {"ok": true}})],
            false,
        );
        let mut rpc = JsonRpc::new(reader, Vec::new());
        let r = rpc
            .request("tools/call", json!({"name": "thotbook_search"}))
            .unwrap();
        assert_eq!(r["ok"], json!(true));

        let sent = String::from_utf8(rpc.into_writer()).unwrap();
        assert!(sent.ends_with('\n'), "not newline framed: {sent:?}");
        assert_eq!(sent.lines().count(), 1, "one message, one line");
        let v: Value = serde_json::from_str(sent.trim()).unwrap();
        assert_eq!(v["jsonrpc"], json!("2.0"));
        assert_eq!(v["id"], json!(1));
        assert_eq!(v["method"], json!("tools/call"));
    }

    #[test]
    fn content_length_framing_is_accepted_on_read() {
        let reader = fake(
            &[json!({"jsonrpc": "2.0", "id": 1, "result": {"ok": 42}})],
            true,
        );
        let mut rpc = JsonRpc::new(reader, Vec::new());
        assert_eq!(
            rpc.request("initialize", json!({})).unwrap()["ok"],
            json!(42)
        );
    }

    #[test]
    fn responses_are_correlated_by_id_not_by_arrival_order() {
        // The server answers id 2 first, then id 1 — and interleaves a
        // notification and a progress message.
        let reader = fake(
            &[
                json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}),
                json!({"jsonrpc": "2.0", "id": 2, "result": {"which": "second"}}),
                json!({"jsonrpc": "2.0", "id": 1, "result": {"which": "first"}}),
            ],
            false,
        );
        let mut rpc = JsonRpc::new(reader, Vec::new());
        let r = rpc.request("tools/call", json!({})).unwrap();
        assert_eq!(
            r["which"],
            json!("first"),
            "a stale/out-of-order response was accepted for id 1"
        );
    }

    #[test]
    fn a_jsonrpc_error_is_an_error_not_an_empty_result() {
        let reader = fake(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "no such tool"}}),
            ],
            false,
        );
        let mut rpc = JsonRpc::new(reader, Vec::new());
        let e = rpc.request("tools/call", json!({})).unwrap_err();
        assert!(e.contains("no such tool"), "{e}");
    }

    #[test]
    fn a_closed_stream_is_an_error_not_a_hang() {
        let mut rpc = JsonRpc::new(Cursor::new(Vec::new()), Vec::new());
        assert!(rpc.request("initialize", json!({})).is_err());
    }

    #[test]
    fn noise_on_stdout_does_not_break_the_protocol() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"(node:123) Warning: deprecated API\n");
        buf.extend_from_slice(b"\n");
        buf.extend_from_slice(
            serde_json::to_string(&json!({"jsonrpc": "2.0", "id": 1, "result": {"ok": 1}}))
                .unwrap()
                .as_bytes(),
        );
        buf.push(b'\n');
        let mut rpc = JsonRpc::new(Cursor::new(buf), Vec::new());
        assert_eq!(
            rpc.request("initialize", json!({})).unwrap()["ok"],
            json!(1)
        );
    }

    #[test]
    fn notifications_carry_no_id() {
        let mut rpc = JsonRpc::new(Cursor::new(Vec::new()), Vec::new());
        rpc.notify("notifications/initialized", json!({})).unwrap();
        let sent = String::from_utf8(rpc.into_writer()).unwrap();
        let v: Value = serde_json::from_str(sent.trim()).unwrap();
        assert!(v.get("id").is_none(), "a notification must have no id: {v}");
        assert_eq!(v["method"], json!("notifications/initialized"));
    }

    #[test]
    fn ids_increment_so_two_calls_never_collide() {
        let reader = fake(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "result": {}}),
                json!({"jsonrpc": "2.0", "id": 2, "result": {}}),
            ],
            false,
        );
        let mut rpc = JsonRpc::new(reader, Vec::new());
        rpc.request("a", json!({})).unwrap();
        rpc.request("b", json!({})).unwrap();
        let sent = String::from_utf8(rpc.into_writer()).unwrap();
        let ids: Vec<i64> = sent
            .lines()
            .map(|l| {
                serde_json::from_str::<Value>(l).unwrap()["id"]
                    .as_i64()
                    .unwrap()
            })
            .collect();
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn text_content_concatenates_text_blocks_only() {
        let r = json!({"content": [
            {"type": "text", "text": "un"},
            {"type": "image", "data": "..."},
            {"type": "text", "text": "deux"},
        ]});
        assert_eq!(text_content(&r), "un\ndeux");
        assert_eq!(text_content(&json!({})), "");
    }

    #[test]
    fn hits_are_parsed_with_ids_and_kinds() {
        let text = "Found 2 results for \"fisher\":\n\n\
                    1. 📄 [paper] **Geometric Arbitrage** (q-fin.MF)\n   \
                    A gauge-theoretic treatment of arbitrage.\n   Tags: geometry, arbitrage\n\n\
                    2. 📓 [notebook] **chern_simons_finance_lab** (labs)\n   \
                    ID: `nb-chern-simons`\n   Tags: tqft";
        let hits = parse_hits(text);
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert_eq!(hits[0].title, "Geometric Arbitrage");
        assert_eq!(hits[0].kind, "paper");
        assert!(hits[0].snippet.contains("gauge-theoretic"));
        assert_eq!(hits[1].id.as_deref(), Some("nb-chern-simons"));
    }

    #[test]
    fn no_results_parses_to_nothing_rather_than_a_phantom_hit() {
        assert!(parse_hits("No results found for: \"xyzzy\"").is_empty());
        assert!(parse_equations("No equations found for: \"xyzzy\"").is_empty());
    }

    #[test]
    fn equations_are_parsed_with_their_latex_body() {
        let text = "🔢 2 equations:\n\n\
                    1. **eq:fisher-rao** (paper: `wp5-geom`)\n\
                    $$\nd(p,q) = 2\\arccos\\sum_k \\sqrt{p_k q_k}\n$$\n   \
                    Context: the geodesic distance on the simplex\n\n\
                    2. **eq:kl** (notebook: `nb-ig`)\n\
                    $$\nD(p\\|q) = \\sum_k p_k \\log(p_k/q_k)\n$$";
        let eqs = parse_equations(text);
        assert_eq!(eqs.len(), 2, "{eqs:?}");
        assert!(eqs[0].latex.contains("\\arccos"));
        assert!(!eqs[0].latex.contains("$$"), "delimiters leaked");
        assert_eq!(eqs[0].label, "eq:fisher-rao");
        assert!(eqs[0].source.contains("wp5-geom"));
        assert!(eqs[0].context.contains("geodesic"));
        assert!(eqs[1].latex.contains("\\log"));
    }

    #[test]
    fn multiline_latex_keeps_its_lines() {
        let text = "1. **eq:multi** (paper: `x`)\n$$\n\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}\n$$";
        let eqs = parse_equations(text);
        assert_eq!(eqs.len(), 1);
        assert_eq!(eqs[0].latex.lines().count(), 4, "{:?}", eqs[0].latex);
    }

    #[test]
    fn topics_are_parsed_from_the_backtick_list() {
        let t = parse_topics("🏷️ 3 topics:\n\n`geometry` · `arbitrage` · `tqft`");
        assert_eq!(t, vec!["geometry", "arbitrage", "tqft"]);
        assert!(parse_topics("No topics found. Run thotbook_reindex first.").is_empty());
    }

    #[test]
    fn a_disabled_client_never_reaches_out_and_returns_empty() {
        let c = McpClient::disabled();
        assert!(!c.is_enabled());
        assert!(c.search("fisher", 5).is_empty());
        assert!(c.papers(None, 5).is_empty());
        assert!(c.notebooks(None, 5).is_empty());
        assert!(c.equations("fisher", 5).is_empty());
        assert!(c.topics().is_empty());
        assert!(c.paper_prerequisites("2312.04589", "standard").is_none());
        assert!(c.paper_explain("2312.04589", "graduate").is_none());
        assert!(c.arxiv_search("fisher", 5).is_empty());
        assert_eq!(c.successful_calls(), 0);
        assert_eq!(
            c.failed_calls(),
            0,
            "a disabled client must not count failures"
        );
    }

    #[test]
    fn a_missing_server_degrades_instead_of_failing() {
        // A command that cannot exist: the spawn fails, and every method must
        // still return a value.
        let c = McpClient::new(McpConfig {
            command: "/nonexistent/thotbook-mcp-binary-9f3a".into(),
            timeout: Duration::from_millis(200),
            retries: 1,
            max_calls: 4,
            enabled: true,
        });
        assert!(c.is_enabled());
        assert!(c.search("fisher", 3).is_empty());
        assert_eq!(c.successful_calls(), 0);
        assert!(c.failed_calls() >= 1, "the failure must be recorded");
    }

    #[test]
    fn the_call_budget_is_respected() {
        let c = McpClient::new(McpConfig {
            command: "/nonexistent/thotbook-mcp-binary-9f3a".into(),
            timeout: Duration::from_millis(100),
            retries: 0,
            max_calls: 2,
            enabled: true,
        });
        for _ in 0..6 {
            let _ = c.search("x", 1);
        }
        assert!(
            c.failed_calls() <= 2,
            "budget of 2 exceeded: {} attempts",
            c.failed_calls()
        );
        assert_eq!(c.budget_left(), 0);
    }

    #[test]
    fn zero_budget_disables_the_client() {
        let c = McpClient::new(McpConfig {
            max_calls: 0,
            ..Default::default()
        });
        assert!(!c.is_enabled());
    }

    #[test]
    fn env_override_is_picked_up() {
        // Not the real server: only that the override reaches the config.
        std::env::set_var("THOTBOOK_MCP_CMD", "/bin/echo hello");
        let c = McpConfig::from_env();
        std::env::remove_var("THOTBOOK_MCP_CMD");
        assert_eq!(c.command, "/bin/echo hello");
        assert_eq!(McpConfig::default().command, DEFAULT_MCP_CMD);
    }

    #[test]
    fn encode_message_is_compact_and_newline_terminated() {
        let b = encode_message(&json!({"a": 1}));
        assert_eq!(b, b"{\"a\":1}\n".to_vec());
    }
}
