//! Supervised samples for `thotbook train --owner-shards`: one JSONL file per
//! document (rewritten on every pass), in the shard format `llm-train` reads,
//! tagged with the MCP's tenant so the trainer's ownership check admits them.

use serde_json::json;

use crate::pipeline::Corpus;
use crate::{write_atomic, Paths, Result};

pub fn tenant(paths: &Paths) -> String {
    std::env::var("THOTBOOK_TENANT_ID").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| {
        std::fs::read(&paths.tenant_file)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v["tenant_id"].as_str().map(str::to_string))
            .unwrap_or_else(|| "local".into())
    })
}

pub fn write_doc_samples(paths: &Paths, tenant: &str, c: &Corpus, i: usize) -> Result<usize> {
    let d = &c.docs[i];
    let a = &c.analysis[i];
    let name = format!("{}.jsonl", &d.id[..16.min(d.id.len())]);
    let private_dir = paths.shards_dir.with_file_name("shards-private");
    if a.summary.sentences.is_empty() {
        // Nothing to learn from: drop any shard left by an earlier pass.
        let _ = std::fs::remove_file(paths.shards_dir.join(&name));
        let _ = std::fs::remove_file(private_dir.join(&name));
        return Ok(0);
    }
    let concepts: Vec<String> = a.keyphrases.iter().take(10).map(|(k, _)| k.clone()).collect();
    let refs: Vec<String> = a.references.iter().filter_map(|r| r.arxiv.clone()).take(20).collect();
    let summary = a.summary.sentences.join(" ");
    let mut pairs: Vec<(String, String)> = vec![
        (format!("What is \"{}\" about?", d.title), summary.clone()),
        (
            format!("What are the key concepts of \"{}\"?", d.title),
            format!("The key concepts of \"{}\" are: {}.", d.title, concepts.join(", ")),
        ),
    ];
    if let Some(ax) = &d.arxiv_id {
        pairs.push((
            format!("What is arXiv:{ax}?"),
            format!("arXiv:{ax} is \"{}\". {}", d.title, a.summary.sentences.iter().take(3).cloned().collect::<Vec<_>>().join(" ")),
        ));
    }
    let related: Vec<String> = c.links[i]
        .iter()
        .take(5)
        .map(|l| {
            let o = &c.docs[l.to];
            let shared: Vec<&str> = c.analysis[l.to]
                .keyphrases
                .iter()
                .filter(|(k, _)| concepts.contains(k))
                .map(|(k, _)| k.as_str())
                .take(3)
                .collect();
            if shared.is_empty() {
                format!("\"{}\" (similarity {:.2})", o.title, l.cosine)
            } else {
                format!("\"{}\" (shares {})", o.title, shared.join(", "))
            }
        })
        .collect();
    if !related.is_empty() {
        pairs.push((
            format!("Which documents in my corpus are related to \"{}\"?", d.title),
            format!("The closest documents to \"{}\" are {}.", d.title, related.join("; ")),
        ));
    }
    let exact: Vec<String> = a
        .equations
        .iter()
        .filter(|e| e.exact)
        .take(6)
        .map(|e| if e.context.is_empty() { format!("$${}$$", e.latex) } else { format!("{}: $${}$$", e.context, e.latex) })
        .collect();
    if !exact.is_empty() {
        pairs.push((format!("Give the main equations of \"{}\".", d.title), exact.join("\n")));
    }
    let adj: Vec<String> = c.adjacent[i].iter().take(6).map(|x| x.term.clone()).collect();
    if !adj.is_empty() {
        pairs.push((
            format!("Which related concepts could I develop from \"{}\"?", d.title),
            format!("Concepts adjacent to \"{}\" that it does not treat directly: {}.", d.title, adj.join(", ")),
        ));
    }
    let ts = crate::now_iso();
    let mut out = String::new();
    for (n, (prompt, completion)) in pairs.iter().enumerate() {
        let row = json!({
            "tenant": tenant, "kind": "supervised", "prompt": prompt, "completion": completion,
            "concepts": concepts, "references": refs,
            "source_id": format!("know-{}-{n}", &d.id[..12.min(d.id.len())]), "timestamp": ts,
        });
        out.push_str(&row.to_string());
        out.push('\n');
    }
    // Membership-inference defence: only public documents enter the shared
    // training set; the owner's private material trains an owner-only adapter
    // (`make know-train SCOPE=private`), never served beyond this machine.
    let (dst, other) = if d.visibility == "public" { (paths.shards_dir.clone(), private_dir) } else { (private_dir, paths.shards_dir.clone()) };
    let _ = std::fs::remove_file(other.join(&name));
    write_atomic(&dst.join(&name), out.as_bytes())?;
    Ok(pairs.len())
}
