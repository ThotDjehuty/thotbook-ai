//! `thotbook-router` — run, inspect and provision ThotBook-AI's local models.
//!
//! ```text
//! thotbook-router serve [--spawn-ollama]   # the endpoint agents use (127.0.0.1:8190/v1)
//! thotbook-router plan                     # what fits in memory now, what would run together
//! thotbook-router pull --auto              # download the free models this host can run
//! ```

use std::path::PathBuf;
use std::process::Stdio;

use clap::{Parser, Subcommand};
use llm_router::backend::{self, Endpoints};
use llm_router::catalog;
use llm_router::memory::{gib, host_memory};
use llm_router::server::{self, App, Settings};

#[derive(Parser)]
#[command(name = "thotbook-router", about = "ThotBook-AI: free local models that fit in host memory, one OpenAI-compatible endpoint")]
struct Cli {
    /// Ollama endpoint (llama.cpp models: Llama, Phi, Granite, Mistral, Gemma, Qwen…).
    #[arg(long, global = true, default_value = "http://127.0.0.1:11434")]
    ollama: String,
    /// AmentI (thotbook-ai llm-serve with the learnt corpus); "none" disables.
    #[arg(long, global = true, default_value = "http://127.0.0.1:8100")]
    amenti: String,
    /// AmentI's model directory (sizes its memory).
    #[arg(long, global = true)]
    amenti_model_dir: Option<PathBuf>,
    /// Memory left to the system and other apps, GB.
    #[arg(long, global = true, default_value_t = 3.0)]
    reserve_gb: f64,
    /// Context length every model is sized and started for.
    #[arg(long, global = true, default_value_t = 16384)]
    ctx: u64,
    /// Models resident at once, at most.
    #[arg(long, global = true, default_value_t = 3)]
    max_models: usize,
    /// Ollama keeps a q8_0 KV cache (true when this router starts it).
    #[arg(long, global = true)]
    kv_q8: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI-compatible endpoint.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8190)]
        port: u16,
        /// Start `ollama serve` (memory-safe settings) if it is not running.
        #[arg(long)]
        spawn_ollama: bool,
    },
    /// Print the memory plan.
    Plan {
        #[arg(long)]
        json: bool,
    },
    /// Download free models: `--auto` picks the best of each family that fits.
    Pull {
        models: Vec<String>,
        #[arg(long)]
        auto: bool,
        /// With --auto: how many families at most.
        #[arg(long, default_value_t = 3)]
        max: usize,
    },
}

fn settings(cli: &Cli, kv_q8: bool) -> Settings {
    Settings {
        endpoints: Endpoints {
            ollama: cli.ollama.trim_end_matches('/').to_string(),
            amenti: (cli.amenti != "none").then(|| cli.amenti.trim_end_matches('/').to_string()),
            amenti_model_dir: cli.amenti_model_dir.clone(),
            ctx: cli.ctx,
            kv_factor: if kv_q8 { 0.5 } else { 1.0 },
        },
        reserve: (cli.reserve_gb * (1u64 << 30) as f64) as u64,
        max_models: cli.max_models,
    }
}

fn ollama_bin() -> Option<PathBuf> {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).map(|d| d.join("ollama")).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .chain(["/usr/local/bin/ollama", "/opt/homebrew/bin/ollama"].map(PathBuf::from))
        // The official macOS build unpacked next to the other ThotCloud binaries.
        .chain(std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".thotcloud/ollama/ollama")))
        .find(|p| p.is_file())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into())).init();
    let cli = Cli::parse();
    let http = backend::client();
    // Swap thrashing is a rate: take a first sample now so the first plan sees it.
    let _ = host_memory();
    std::thread::sleep(std::time::Duration::from_millis(1200));
    match &cli.cmd {
        Cmd::Serve { host, port, spawn_ollama } => {
            let mut child = None;
            let mut kv_q8 = cli.kv_q8;
            if *spawn_ollama && !backend::ollama_up(&http, &cli.ollama).await {
                match ollama_bin() {
                    Some(bin) => {
                        let hostport = cli.ollama.trim_start_matches("http://").trim_start_matches("https://").to_string();
                        tracing::info!(bin = %bin.display(), "starting ollama");
                        let c = tokio::process::Command::new(bin)
                            .arg("serve")
                            .env("OLLAMA_HOST", hostport)
                            .env("OLLAMA_MAX_LOADED_MODELS", cli.max_models.to_string())
                            .env("OLLAMA_NUM_PARALLEL", "1")
                            .env("OLLAMA_CONTEXT_LENGTH", cli.ctx.to_string())
                            .env("OLLAMA_FLASH_ATTENTION", "1")
                            .env("OLLAMA_KV_CACHE_TYPE", "q8_0")
                            .env("OLLAMA_KEEP_ALIVE", "15m")
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .kill_on_drop(true)
                            .spawn();
                        match c {
                            Ok(c) => {
                                child = Some(c);
                                kv_q8 = true;
                                for _ in 0..40 {
                                    if backend::ollama_up(&http, &cli.ollama).await {
                                        break;
                                    }
                                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                                }
                            }
                            Err(e) => tracing::warn!("cannot start ollama: {e}"),
                        }
                    }
                    None => tracing::warn!("ollama not installed: only AmentI is available"),
                }
            }
            let app = App::new(settings(&cli, kv_q8)).await;
            let p = app.plan();
            tracing::info!(budget_gb = gib(p.budget), selected = ?p.selected, "plan");
            let refresher = app.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                    refresher.refresh().await;
                }
            });
            let addr = format!("{host}:{port}");
            let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| panic!("bind {addr}: {e}"));
            tracing::info!("thotbook-router on http://{addr}/v1");
            axum::serve(listener, server::router(app))
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await
                .expect("server");
            drop(child);
        }
        Cmd::Plan { json } => {
            let app = App::new(settings(&cli, cli.kv_q8)).await;
            let p = app.plan();
            if *json {
                println!("{}", serde_json::to_string_pretty(&p).unwrap_or_default());
                return;
            }
            println!(
                "host {:.1} GB · available {:.1} GB · pressure {} · reserve {:.1} GB · budget for models {:.1} GB",
                gib(p.memory.total),
                gib(p.memory.available),
                match p.memory.pressure { 1 => "normal", 2 => "WARNING (no new model)", 4 => "CRITICAL (no new model)", _ => "?" },
                gib(p.reserve),
                gib(p.budget)
            );
            for m in &p.models {
                let tag = if p.selected.contains(&m.id) {
                    "RUN "
                } else if !m.local {
                    "host"
                } else if p.fits_alone(m) {
                    "fits"
                } else {
                    "TOO BIG"
                };
                println!(
                    "  [{tag:>7}] {:<28} {:>5.1} GB  tools={:<5} q={:<3} {}{}",
                    m.id,
                    gib(m.need()),
                    m.tools,
                    m.quality,
                    m.family,
                    if m.loaded.is_some() { "  (loaded)" } else { "" }
                );
            }
            if p.models.is_empty() {
                println!("  no model: `thotbook-router pull --auto` (needs Ollama), or start AmentI (make serve)");
            }
        }
        Cmd::Pull { models, auto, max } => {
            if !backend::ollama_up(&http, &cli.ollama).await {
                eprintln!("Ollama is not running at {} (brew install ollama; thotbook-router serve --spawn-ollama)", cli.ollama);
                std::process::exit(1);
            }
            let mut want: Vec<String> = models.clone();
            if *auto {
                let mem = host_memory().expect("memory");
                let budget = mem.available.saturating_sub((cli.reserve_gb * (1u64 << 30) as f64) as u64);
                let picks = catalog::recommended(budget, cli.ctx, 0.5);
                println!("host can give {:.1} GB to one model now; free models that fit, one per family:", gib(budget));
                for k in picks.iter().take(*max) {
                    println!("  {:<18} {:<20} {:>4.1}B  {}", k.tag, k.family, k.params_b, k.license);
                    want.push(k.tag.to_string());
                }
            }
            for m in want {
                println!("pulling {m} …");
                match backend::ollama_pull(&http, &cli.ollama, &m).await {
                    Ok(()) => println!("  {m} ready"),
                    Err(e) => eprintln!("  {m}: {e}"),
                }
            }
        }
    }
}
