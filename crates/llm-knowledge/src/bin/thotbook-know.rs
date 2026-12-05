//! `thotbook-know` — learn documents, keep the concept space fresh, ask it.
//!
//! ```text
//! thotbook-know backfill                 # every file under the roots, newest first
//! thotbook-know ingest <file>…           # learn these now (fold-in, seconds)
//! thotbook-know retrain                  # re-fit the concept space on CPU, rewrite all
//! thotbook-know watch [--once]           # poll the roots, learn what appears
//! thotbook-know ask "question" [--json]  # retrieval (+ any OpenAI-compatible LLM)
//! thotbook-know chat                     # interactive
//! thotbook-know stats
//! ```

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use llm_knowledge::config::SourceRoot;
use llm_knowledge::llm::{self, LlmConfig};
use llm_knowledge::pipeline::{self, Options, Pipeline, Report, SourceFile};
use llm_knowledge::egress::{self, Audience, Policy};
use llm_knowledge::retrieve::{clip, context_from_hits, KnowledgeIndex};
use llm_knowledge::store::Registry;
use llm_knowledge::{Paths, Result};

#[derive(Parser)]
#[command(name = "thotbook-know", about = "Learn the research corpus into ThotBook-AI's concept space")]
struct Cli {
    /// Workspace root (default: $THOTBOOK_WORKSPACE or auto-detected).
    #[arg(long, global = true)]
    workspace: Option<PathBuf>,
    /// Work in one researcher's private space instead of the shared corpus:
    /// learns DIR/papers and DIR/knowledge into DIR/_thotbook, state in
    /// DIR/.knowledge; no wiki, Quartz, lakehouse or shared shards.
    #[arg(long, global = true, conflicts_with = "workspace")]
    space: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct LearnArgs {
    /// Concept-space dimension.
    #[arg(long, default_value_t = 128)]
    k: usize,
    /// Parallel extraction jobs.
    #[arg(long, default_value_t = 6)]
    jobs: usize,
    /// Do not fetch arXiv LaTeX sources (offline).
    #[arg(long)]
    no_arxiv: bool,
    /// Do not write the Delta tables.
    #[arg(long)]
    no_lakehouse: bool,
    /// Skip the files listed in the ThotBook wiki index.
    #[arg(long)]
    no_wiki: bool,
    /// Skip the Quartz wiki.
    #[arg(long)]
    no_quartz: bool,
    /// Per-PDF extraction timeout in seconds.
    #[arg(long, default_value_t = 180)]
    timeout: u64,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
    /// When pdftotext is not installed here, run it in this container (which
    /// must mount the workspace at /sources); `none` disables.
    #[arg(long, default_value = "thotcloud-thotbook-wiki")]
    pdf_docker: String,
}

#[derive(Subcommand)]
enum Cmd {
    /// Learn every file under the roots (newest first), then fit and write all.
    Backfill {
        #[command(flatten)]
        args: LearnArgs,
        /// Leave these files out (e.g. to learn them later as new arrivals).
        #[arg(long)]
        exclude: Vec<PathBuf>,
        /// Only the N newest files.
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Learn these files now, in the current concept space.
    Ingest {
        paths: Vec<PathBuf>,
        #[command(flatten)]
        args: LearnArgs,
        /// Re-fit the concept space too.
        #[arg(long)]
        retrain: bool,
    },
    /// Re-fit the concept space on everything extracted and rewrite all outputs.
    Retrain {
        #[command(flatten)]
        args: LearnArgs,
    },
    /// Poll the roots and learn new or changed files as they appear.
    Watch {
        #[command(flatten)]
        args: LearnArgs,
        #[arg(long, default_value_t = 60)]
        interval: u64,
        /// One pass, then exit (for launchd/cron).
        #[arg(long)]
        once: bool,
        /// Re-fit once this many documents were folded in since the last fit.
        #[arg(long, default_value_t = 25)]
        retrain_after: usize,
        /// List what would be learnt, change nothing.
        #[arg(long)]
        dry_run: bool,
        /// Before each pass, copy the live ThotBook wiki index from this
        /// container (its pages are learnt too).
        #[arg(long)]
        sync_wiki_from: Option<String>,
        /// After a pass that learnt something, re-index thot-fs in this container.
        #[arg(long)]
        reindex_thotfs: Option<String>,
        /// Before each pass, mirror the PDFs of SRC into DEST (`SRC=DEST`,
        /// one-way, no deletion), e.g. thotbook-ai/papers into a
        /// HFThot-Research subfolder so they enter the corpus and lakehouse.
        #[arg(long, value_name = "SRC=DEST")]
        mirror: Vec<String>,
    },
    /// Ask the learnt corpus a question.
    Ask {
        question: Vec<String>,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long)]
        json: bool,
        /// Phrase the answer with the LLM in $THOTBOOK_LLM_URL.
        #[arg(long)]
        llm: bool,
        /// Who receives the output: `local` (terminal, local model) or `remote`
        /// (an MCP client or hosted model: egress policy applies).
        #[arg(long, default_value = "local")]
        audience: String,
    },
    /// One document's learnt representation (JSON), egress policy applied.
    Doc {
        query: Vec<String>,
        #[arg(long, default_value = "local")]
        audience: String,
    },
    /// Interactive question loop (`:q` quits, `:doc <n>` shows a hit's files).
    Chat {
        #[arg(long)]
        llm: bool,
    },
    /// Counts and model facts.
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// (internal) Print a PDF's text; run as a child so a bad PDF cannot crash the pipeline.
    #[command(hide = true)]
    ExtractOne { path: PathBuf },
}

fn options(a: &LearnArgs, paths: &Paths) -> Options {
    if a.pdf_docker != "none" && !paths.space {
        llm_knowledge::extract::use_docker_pdftotext(&a.pdf_docker, &paths.workspace);
    }
    Options {
        k: a.k,
        jobs: a.jobs,
        arxiv_source: !a.no_arxiv,
        lakehouse: !a.no_lakehouse && !paths.space,
        timeout: Duration::from_secs(a.timeout),
        ..Options::default()
    }
}

fn roots(paths: &Paths, a: &LearnArgs) -> (Vec<SourceRoot>, Option<PathBuf>) {
    let mut r = paths.roots();
    if a.no_quartz {
        r.retain(|x| x.project != "quartz-wiki");
    }
    let wiki = (!a.no_wiki && !paths.space).then(|| paths.wiki_index_path()).filter(|p| p.exists());
    (r, wiki)
}

fn print_report(r: &Report, json: bool, t0: Instant) {
    let mut r2 = serde_json::to_value(r).unwrap_or_default();
    r2["seconds"] = serde_json::json!(t0.elapsed().as_secs_f64());
    if json {
        println!("{}", serde_json::to_string_pretty(&r2).unwrap_or_default());
    } else {
        println!(
            "learnt {} documents ({} new, {} unchanged, {} duplicates, {} failed, {} empty) · {} chunks · k={} · vocab {} · energy {:.1}% · {} continents · {} communities · {} folders written · {} SFT samples{} · {:.1}s",
            r.learnt_docs, r.extracted, r.unchanged, r.aliases, r.failed, r.empty, r.chunks_indexed, r.k, r.vocabulary,
            100.0 * r.explained_energy, r.components, r.communities, r.outputs_written, r.samples_written,
            r.lakehouse_version.map(|v| format!(" · lakehouse v{v}")).unwrap_or_default(),
            t0.elapsed().as_secs_f64()
        );
    }
}

fn file_for(paths: &Paths, p: &Path) -> Option<SourceFile> {
    pipeline::source_for(paths, p)
}

fn answer(paths: &Paths, q: &str, top: usize, use_llm: bool, json: bool, audience: Audience) -> Result<()> {
    let idx = KnowledgeIndex::load(paths)?;
    let policy = Policy::from_env();
    if audience == Audience::Remote {
        if let Err(e) = egress::admit_remote_query(&paths.state_dir, q, "ask") {
            return Err(llm_knowledge::Error::Llm(e));
        }
    }
    let hits = egress::search_for(&idx, q, top, audience, policy);
    let llm_answer = if use_llm {
        match LlmConfig::from_env() {
            Some(cfg) => {
                // The model's endpoint is an audience of its own.
                let to_model = egress::search_for(&idx, q, top.min(5), egress::audience_for_url(&cfg.base_url), policy);
                let ctx = context_from_hits(&to_model, 7000);
                let sys = "You are AmentI, the ThotBook-AI research assistant. Answer from the learnt knowledge below; cite document titles; say plainly when it does not contain the answer.";
                Some(llm::chat(&cfg, sys, &format!("{ctx}\n\nQuestion: {q}"), 700).unwrap_or_else(|e| format!("(LLM unavailable: {e})")))
            }
            None => Some("(set THOTBOOK_LLM_URL to an OpenAI-compatible endpoint to phrase answers)".into()),
        }
    } else {
        None
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({"question": q, "answer": llm_answer, "hits": hits})).unwrap_or_default());
        return Ok(());
    }
    if let Some(a) = &llm_answer {
        println!("{a}\n");
    }
    if hits.is_empty() {
        println!("Nothing in the learnt corpus matches.");
    }
    for (n, h) in hits.iter().enumerate() {
        let d = &h.doc;
        println!("[{}] {}{}  (score {:.2})", n + 1, d.title, d.arxiv_id.as_ref().map(|a| format!(" — arXiv:{a}")).unwrap_or_default(), h.score);
        println!("    file    {}\n    learnt  {}/", d.rel, d.out_dir);
        if !d.summary.is_empty() {
            println!("    summary {}", clip(&d.summary, 600));
        }
        if !d.concepts.is_empty() {
            println!("    concepts {}", d.concepts.iter().take(8).cloned().collect::<Vec<_>>().join(", "));
        }
        if let Some(e) = h.excerpts.first() {
            println!("    excerpt {}", clip(&e.text, 300));
        }
        println!();
    }
    Ok(())
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let paths = match (&cli.space, &cli.workspace) {
        (Some(s), _) => {
            std::fs::create_dir_all(s.join(".knowledge")).map_err(|e| llm_knowledge::Error::Io(s.clone(), e))?;
            Paths::for_space(&std::fs::canonicalize(s).map_err(|e| llm_knowledge::Error::Io(s.clone(), e))?)
        }
        (None, Some(w)) => Paths::from_workspace(w),
        (None, None) => Paths::detect(),
    };
    let t0 = Instant::now();
    match cli.cmd {
        Cmd::ExtractOne { path } => {
            let t = llm_knowledge::extract::pdf_in_process(&path)?;
            std::io::stdout().write_all(t.as_bytes()).ok();
        }
        Cmd::Backfill { args, exclude, limit } => {
            let p = Pipeline::new(paths.clone(), options(&args, &paths));
            let (r, wiki) = roots(&paths, &args);
            let ex: HashSet<PathBuf> = exclude.iter().filter_map(|e| std::fs::canonicalize(e).ok()).collect();
            let mut files = pipeline::discover(&paths, &r, wiki.as_deref());
            files.retain(|f| !ex.contains(&f.path));
            if let Some(n) = limit {
                files.truncate(n);
            }
            let mut rep = Report::default();
            p.backfill(&files, &mut rep)?;
            print_report(&rep, args.json, t0);
        }
        Cmd::Ingest { paths: files, args, retrain } => {
            let p = Pipeline::new(paths.clone(), options(&args, &paths));
            let sources: Vec<SourceFile> = files.iter().filter_map(|f| file_for(&paths, f)).collect();
            let mut rep = Report::default();
            let corpus = p.ingest(&sources, retrain, &mut rep)?;
            print_report(&rep, args.json, t0);
            if !args.json {
                for s in &sources {
                    if let Some(i) = corpus.docs.iter().position(|d| d.path == s.path.to_string_lossy() || d.aliases.iter().any(|a| *a == s.path.to_string_lossy())) {
                        let d = &corpus.docs[i];
                        println!("\n{} → {}/", d.title, d.out_dir);
                        println!("  summary: {}", clip(&corpus.analysis[i].summary.sentences.join(" "), 700));
                        println!("  concepts: {}", corpus.analysis[i].keyphrases.iter().take(10).map(|(k, _)| k.clone()).collect::<Vec<_>>().join(", "));
                        println!("  related: {}", corpus.links[i].iter().take(5).map(|l| corpus.docs[l.to].title.clone()).collect::<Vec<_>>().join(" | "));
                        if corpus.analysis[i].oov_ratio > 0.35 {
                            println!("  note: {:.0}% of its words are outside the current vocabulary — run `thotbook-know retrain`", 100.0 * corpus.analysis[i].oov_ratio);
                        }
                    }
                }
            }
        }
        Cmd::Retrain { args } => {
            let p = Pipeline::new(paths.clone(), options(&args, &paths));
            let mut rep = Report::default();
            p.retrain(&mut rep)?;
            print_report(&rep, args.json, t0);
        }
        Cmd::Watch { args, interval, once, retrain_after, dry_run, sync_wiki_from, reindex_thotfs, mirror } => {
            let mirrors: Vec<(PathBuf, PathBuf)> = mirror
                .iter()
                .filter_map(|m| m.split_once('=').map(|(s, d)| (PathBuf::from(s), PathBuf::from(d))))
                .collect();
            let p = Pipeline::new(paths.clone(), options(&args, &paths));
            let docker = llm_knowledge::extract::which("docker")
                .or_else(|| {
                    let home = std::env::var("HOME").unwrap_or_default();
                    [format!("{home}/.docker/bin/docker"), "/usr/local/bin/docker".into(), "/opt/homebrew/bin/docker".into()]
                        .into_iter()
                        .map(PathBuf::from)
                        .find(|p| p.exists())
                });
            if docker.is_none() && (sync_wiki_from.is_some() || reindex_thotfs.is_some()) {
                eprintln!("[watch] docker not found: wiki index sync and thot-fs re-index skipped");
            }
            loop {
                if let (Some(c), Some(d)) = (&sync_wiki_from, &docker) {
                    match std::process::Command::new(d).args(["exec", c, "cat", "/wiki-data/wiki-index.json"]).output() {
                        Ok(o) if o.status.success() && o.stdout.len() > 1000 => {
                            let _ = llm_knowledge::write_atomic(&paths.wiki_index_path(), &o.stdout);
                        }
                        Ok(o) => eprintln!("[watch] wiki index not synced ({}): {}", o.status, String::from_utf8_lossy(&o.stderr).trim()),
                        Err(e) => eprintln!("[watch] wiki index not synced: {e}"),
                    }
                }
                if !dry_run {
                    for (s, d) in &mirrors {
                        match pipeline::mirror_pdfs(s, d) {
                            Ok(c) if !c.is_empty() => eprintln!("[watch] mirrored {} PDF(s) {} → {}", c.len(), s.display(), d.display()),
                            Ok(_) => {}
                            Err(e) => eprintln!("[watch] mirror {} → {}: {e}", s.display(), d.display()),
                        }
                    }
                }
                let (r, wiki) = roots(&paths, &args);
                let files = pipeline::discover(&paths, &r, wiki.as_deref());
                let reg = Registry::load(&paths)?;
                let changed = pipeline::changed_files(&reg, files);
                if dry_run {
                    for f in &changed {
                        println!("{}", paths.rel(&f.path));
                    }
                    break;
                }
                if !changed.is_empty() {
                    let refit = pipeline::needs_refit(&paths, &reg, changed.len(), retrain_after);
                    eprintln!("[watch] {} new or changed file(s){}", changed.len(), if refit { ", re-fitting" } else { "" });
                    let mut rep = Report::default();
                    match p.ingest(&changed, refit, &mut rep) {
                        Ok(_) => {
                            print_report(&rep, args.json, Instant::now());
                            if let (Some(c), Some(d)) = (&reindex_thotfs, &docker) {
                                match std::process::Command::new(d).args(["exec", c, "thot-fs", "index"]).output() {
                                    Ok(o) if o.status.success() => eprintln!("[watch] thot-fs re-indexed"),
                                    Ok(o) => eprintln!("[watch] thot-fs index failed ({}): {}", o.status, String::from_utf8_lossy(&o.stderr).trim()),
                                    Err(e) => eprintln!("[watch] thot-fs index failed: {e}"),
                                }
                            }
                        }
                        Err(e) => eprintln!("[watch] {e}"),
                    }
                }
                if once {
                    break;
                }
                std::thread::sleep(Duration::from_secs(interval));
            }
        }
        Cmd::Ask { question, top, json, llm, audience } => answer(&paths, &question.join(" "), top, llm, json, Audience::parse(&audience))?,
        Cmd::Doc { query, audience } => {
            let q = query.join(" ");
            let aud = Audience::parse(&audience);
            // For a remote audience a hidden document and a missing one
            // answer the same way: no membership signal.
            let nothing = || println!("null");
            if aud == Audience::Remote {
                if let Err(e) = egress::admit_remote_query(&paths.state_dir, &q, "doc") {
                    return Err(llm_knowledge::Error::Llm(e));
                }
            }
            let folder = if q.contains("_thotbook/") || q.contains("/restricted/") {
                q.trim_end_matches('/').to_string()
            } else {
                let idx = KnowledgeIndex::load(&paths)?;
                match egress::search_for(&idx, &q, 1, aud, Policy::from_env()).into_iter().next() {
                    // search_for redacts out_dir for remote audiences: resolve
                    // the real folder from the index by id.
                    Some(h) => idx.docs.iter().find(|d| d.id == h.doc.id).map(|d| d.out_dir.clone()).unwrap_or(h.doc.out_dir),
                    None => {
                        nothing();
                        return Ok(());
                    }
                }
            };
            if aud == Audience::Remote && egress::is_restricted(&folder) {
                nothing();
                return Ok(());
            }
            let dir = if Path::new(&folder).is_absolute() { PathBuf::from(&folder) } else { paths.workspace.join(&folder) };
            let p = dir.join("representation.json");
            let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).map_err(|e| llm_knowledge::Error::Io(p.clone(), e))?)
                .map_err(|e| llm_knowledge::Error::Json(e.to_string()))?;
            v["folder"] = serde_json::json!(folder);
            match egress::filter_representation(v, aud, Policy::from_env()) {
                Some(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default()),
                None => nothing(),
            }
        }
        Cmd::Chat { llm } => {
            println!("thotbook-know chat — ask about any learnt document (:q to quit)");
            let stdin = std::io::stdin();
            loop {
                print!("› ");
                std::io::stdout().flush().ok();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let q = line.trim();
                if q.is_empty() {
                    continue;
                }
                if q == ":q" || q == ":quit" {
                    break;
                }
                if let Err(e) = answer(&paths, q, 4, llm, false, Audience::Local) {
                    eprintln!("{e}");
                }
            }
        }
        Cmd::Stats { json } => {
            let reg = Registry::load(&paths)?;
            let ok = reg.learnt().count();
            let mut by_status = std::collections::BTreeMap::new();
            for d in &reg.docs {
                *by_status.entry(d.status.split(':').next().unwrap_or("").to_string()).or_insert(0usize) += 1;
            }
            let model = llm_knowledge::Model::load(&paths.model_dir()).ok();
            let v = serde_json::json!({
                "documents": reg.docs.len(), "learnt": ok, "by_status": by_status,
                "model": model.as_ref().map(|m| serde_json::json!({
                    "k": m.k(), "vocabulary": m.meta.terms.len(), "fitted_at": m.meta.fitted_at,
                    "explained_energy": m.meta.explained_energy, "chunks": m.meta.n_chunks
                })),
                "state_dir": paths.state_dir, "out_root": paths.out_root,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            } else {
                println!("{v:#}");
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
