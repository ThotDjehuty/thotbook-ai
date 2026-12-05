//! Per-document folder in thot-fs (indexed by the wiki too):
//!
//! ```text
//! _thotbook/<project>/<sub-dir>/<slug>/
//!   representation.json   machine-readable learnt representation
//!   <slug>.md             human-readable, maths in $$…$$ (wiki page)
//!   <slug>.tex            the same as a LaTeX article
//!   adjacent.json         adjacent documents + adjacent concepts (with folders)
//!   references.json       bibliography, arXiv ids, in-corpus matches
//! ```

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use serde_json::json;

use crate::model::Model;
use crate::pipeline::Corpus;
use crate::text::tex_escape;
use crate::{write_atomic, Error, Paths, Result};

/// Relative path from directory `from` to `to` (both absolute).
pub fn relative(from: &Path, to: &Path) -> PathBuf {
    let f: Vec<Component> = from.components().collect();
    let t: Vec<Component> = to.components().collect();
    let common = f.iter().zip(&t).take_while(|(a, b)| a == b).count();
    let mut p = PathBuf::new();
    for _ in common..f.len() {
        p.push("..");
    }
    for c in &t[common..] {
        p.push(c.as_os_str());
    }
    p
}

fn md_link(paths: &Paths, from_dir: &str, c: &Corpus, j: usize) -> String {
    let d = &c.docs[j];
    let target = paths.workspace.join(&d.out_dir).join(format!("{}.md", d.slug));
    let rel = relative(&paths.workspace.join(from_dir), &target);
    format!("[{}]({})", d.title.replace(['[', ']'], ""), rel.to_string_lossy().replace(' ', "%20"))
}

/// A shared (wiki-visible) page never names a restricted document.
fn visible(c: &Corpus, from: usize, to: usize) -> bool {
    c.docs[from].restricted || !c.docs[to].restricted
}

fn axis_label(model: &Model, axis: usize, w: f32) -> String {
    let a = &model.meta.axes[axis];
    if w >= 0.0 || a.negative_terms.is_empty() {
        a.label.clone()
    } else {
        format!("¬ {}", a.negative_terms.iter().take(3).cloned().collect::<Vec<_>>().join(" · "))
    }
}

pub fn representation(paths: &Paths, model: &Model, c: &Corpus, i: usize, arxiv_dirs: &HashMap<String, String>) -> serde_json::Value {
    let d = &c.docs[i];
    let a = &c.analysis[i];
    let t = &c.topology;
    let refs: Vec<serde_json::Value> = a
        .references
        .iter()
        .map(|r| {
            let in_corpus = r
                .arxiv
                .as_ref()
                .and_then(|x| arxiv_dirs.get(x.rsplit('/').next().unwrap_or(x)))
                .filter(|dir| **dir != d.out_dir && (d.restricted || !dir.contains("/restricted/")));
            json!({"text": r.text, "arxiv": r.arxiv, "doi": r.doi, "in_corpus": in_corpus})
        })
        .collect();
    json!({
        "schema": "thotbook.knowledge/v1",
        "id": d.id,
        "title": d.title,
        "source": d.rel,
        "aliases": d.aliases.iter().map(|p| paths.rel(Path::new(p))).collect::<Vec<_>>(),
        "project": d.project,
        "visibility": d.visibility,
        "kind": d.kind,
        "arxiv_id": d.arxiv_id,
        "learned_at": crate::now_iso(),
        "model": {
            "fitted_at": model.meta.fitted_at,
            "k": model.k(),
            "vocabulary": model.meta.terms.len(),
            "documents": model.meta.n_docs,
            "explained_energy": model.meta.explained_energy,
        },
        "reconstruction_loss": a.reconstruction_loss,
        "out_of_vocabulary_ratio": a.oov_ratio,
        "chunks": a.n_chunks,
        "summary": a.summary,
        "keyphrases": a.keyphrases.iter().map(|(t, w)| json!({"term": t, "weight": w})).collect::<Vec<_>>(),
        "latent_concepts": c.latent[i].iter().map(|&(ax, w)| json!({
            "axis": ax, "weight": w, "label": axis_label(model, ax, w),
            "terms": model.meta.axes[ax].top_terms.iter().take(6).collect::<Vec<_>>()
        })).collect::<Vec<_>>(),
        "equations": a.equations,
        "topology": {
            "component": t.component[i], "components": t.n_components, "cut_scale": t.cut_scale,
            "community": t.community[i], "communities": t.n_communities,
            "local": c.local[i],
            "chunk_h0_bars": a.chunk_h0.len(),
            "chunk_h0_total_persistence": a.chunk_h0.iter().map(|(b, e)| e - b).sum::<f64>(),
        },
        "adjacent_documents": adjacent_docs(c, i),
        "adjacent_concepts": c.adjacent[i].iter().map(|ac| json!({
            "term": ac.term, "similarity": ac.similarity,
            "documents": ac.documents.iter().filter(|&&j| visible(c, i, j)).map(|&j| json!({"title": c.docs[j].title, "folder": c.docs[j].out_dir, "visibility": c.docs[j].visibility})).collect::<Vec<_>>()
        })).collect::<Vec<_>>(),
        "references": refs,
        "embedding": c.doc_emb[i],
    })
}

fn adjacent_docs(c: &Corpus, i: usize) -> Vec<serde_json::Value> {
    c.links[i]
        .iter()
        .filter(|l| visible(c, i, l.to))
        .map(|l| {
            let o = &c.docs[l.to];
            json!({
                "title": o.title, "source": o.rel, "folder": o.out_dir, "arxiv_id": o.arxiv_id, "visibility": o.visibility,
                "weight": l.weight, "cosine": l.cosine,
                "same_component": l.same_component, "same_community": l.same_community,
                "bottleneck": if l.bottleneck.is_finite() { json!(l.bottleneck) } else { json!(null) },
            })
        })
        .collect()
}

pub fn write_doc(paths: &Paths, model: &Model, c: &Corpus, i: usize, arxiv_dirs: &HashMap<String, String>) -> Result<()> {
    let d = &c.docs[i];
    let dir = paths.workspace.join(&d.out_dir);
    let rep = representation(paths, model, c, i, arxiv_dirs);
    let j = |v: &serde_json::Value| serde_json::to_vec_pretty(v).map_err(|e| Error::Json(e.to_string()));
    write_atomic(&dir.join("representation.json"), &j(&rep)?)?;
    write_atomic(&dir.join("adjacent.json"), &j(&json!({
        "documents": rep["adjacent_documents"], "concepts": rep["adjacent_concepts"]
    }))?)?;
    write_atomic(&dir.join("references.json"), &j(&rep["references"])?)?;
    write_atomic(&dir.join(format!("{}.md", d.slug)), markdown(paths, model, c, i, &rep).as_bytes())?;
    write_atomic(&dir.join(format!("{}.tex", d.slug)), latex(model, c, i, &rep).as_bytes())?;
    Ok(())
}

fn yaml_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn markdown(paths: &Paths, model: &Model, c: &Corpus, i: usize, rep: &serde_json::Value) -> String {
    let d = &c.docs[i];
    let a = &c.analysis[i];
    let t = &c.topology;
    let mut s = String::new();
    let tags: Vec<String> = std::iter::once("thotbook-learned".to_string())
        .chain(a.keyphrases.iter().take(6).map(|(k, _)| crate::text::slugify(k, 40)))
        .collect();
    s.push_str("---\n");
    s.push_str(&format!("title: {}\n", yaml_str(&format!("{} — learnt by ThotBook-AI", d.title))));
    s.push_str(&format!("source: {}\n", yaml_str(&d.rel)));
    if let Some(ax) = &d.arxiv_id {
        s.push_str(&format!("arxiv: {}\n", yaml_str(ax)));
    }
    s.push_str(&format!("project: {}\ntags: [{}]\nlearned: {}\n", d.project, tags.join(", "), crate::now_iso()));
    s.push_str("---\n\n");
    s.push_str(&format!("# {}\n\n", d.title));
    s.push_str(&format!(
        "> Learnt representation of `{}`{}. Concept space: {} axes fitted on {} documents ({:.1}% of the corpus energy). \
         Summary reconstruction loss **{:.3}** (first-sentences baseline {:.3}); chunk reconstruction loss {:.3}.\n\n",
        d.rel,
        d.arxiv_id.as_ref().map(|x| format!(" ([arXiv:{x}](https://arxiv.org/abs/{x}))")).unwrap_or_default(),
        model.k(),
        model.meta.n_docs,
        100.0 * model.meta.explained_energy,
        a.summary.reconstruction_loss,
        a.summary.lead_baseline_loss,
        a.reconstruction_loss,
    ));
    s.push_str("## Summary\n\n");
    if a.summary.sentences.is_empty() {
        s.push_str("_No prose sentences could be extracted._\n\n");
    }
    for sent in &a.summary.sentences {
        s.push_str(&format!("- {}\n", sent.trim()));
    }
    s.push_str("\n## Key concepts\n\n");
    s.push_str(&a.keyphrases.iter().map(|(k, w)| format!("`{k}` ({w:.2})")).collect::<Vec<_>>().join(" · "));
    s.push_str("\n\n## Position in the concept space\n\n| axis | weight | concept |\n|---:|---:|---|\n");
    for &(ax, w) in &c.latent[i] {
        s.push_str(&format!("| {ax} | {w:+.3} | {} |\n", axis_label(model, ax, w)));
    }
    s.push_str("\n## Equations\n\n");
    if a.equations.is_empty() {
        s.push_str("_None found._\n");
    }
    for e in &a.equations {
        if !e.context.is_empty() {
            s.push_str(&format!("*{}*\n\n", e.context.replace('*', "")));
        }
        if e.exact {
            s.push_str(&format!("$$\n{}\n$${}\n\n", e.latex, e.label.as_ref().map(|l| format!(" `({l})`")).unwrap_or_default()));
        } else {
            s.push_str(&format!("```text\n{}\n```\n_(as extracted from the PDF, not LaTeX)_\n\n", e.latex));
        }
    }
    let l = &c.local[i];
    s.push_str("## Topological position (optimiz-rs persistent homology)\n\n");
    s.push_str(&format!(
        "- **Continent {}** ({} documents; the corpus has {} continents of ≥ {}) — H0 components at the persistence cut ε* = {:.3}.\n\
         - **Community {}** of {} — spectral clustering of the super-node graph.\n\
         - **Local H1**: {} loop(s) among its 15 nearest documents (total persistence {:.3}, max {:.3}){}.\n\
         - **Chunk cloud**: {} H0 bars, total persistence {:.3} (how spread its content is).\n\n",
        t.component[i], t.component.iter().filter(|&&x| x == t.component[i]).count(), t.n_continents, t.continent_min_size, t.cut_scale,
        t.community[i], t.n_communities,
        l.h1_bars, l.h1_total_persistence, l.h1_max_persistence,
        if l.h1_max_persistence > 0.05 { " — this document bridges themes its neighbours do not connect directly" } else { "" },
        a.chunk_h0.len(), a.chunk_h0.iter().map(|(b, e)| e - b).sum::<f64>(),
    ));
    s.push_str("## Adjacent documents\n\nWeight = cosine × (1 + ¼·same continent + ¼·same community) × (½ + ½·e^(−bottleneck/τ)).\n\n");
    s.push_str("| document | weight | cosine | continent | community | bottleneck |\n|---|---:|---:|:-:|:-:|---:|\n");
    for lk in c.links[i].iter().filter(|l| visible(c, i, l.to)) {
        s.push_str(&format!(
            "| {} | {:.3} | {:.3} | {} | {} | {} |\n",
            md_link(paths, &d.out_dir, c, lk.to),
            lk.weight,
            lk.cosine,
            if lk.same_component { "●" } else { "○" },
            if lk.same_community { "●" } else { "○" },
            if lk.bottleneck.is_finite() { format!("{:.3}", lk.bottleneck) } else { "—".into() },
        ));
    }
    s.push_str("\n## Adjacent concepts\n\nClose to this document in concept space without being among its key terms — directions to develop.\n\n");
    for ac in &c.adjacent[i] {
        let docs: Vec<String> = ac.documents.iter().filter(|&&j| visible(c, i, j)).map(|&j| md_link(paths, &d.out_dir, c, j)).collect();
        s.push_str(&format!(
            "- `{}` ({:.2}){}\n",
            ac.term,
            ac.similarity,
            if docs.is_empty() { String::new() } else { format!(" — in {}", docs.join(", ")) }
        ));
    }
    s.push_str("\n## References\n\n");
    let refs = rep["references"].as_array().cloned().unwrap_or_default();
    if refs.is_empty() {
        s.push_str("_No bibliography found._\n");
    }
    for (n, r) in refs.iter().enumerate() {
        let mut line = format!("{}. {}", n + 1, r["text"].as_str().unwrap_or(""));
        if let Some(ax) = r["arxiv"].as_str() {
            line.push_str(&format!(" [arXiv:{ax}](https://arxiv.org/abs/{ax})"));
        }
        if let Some(dir) = r["in_corpus"].as_str() {
            let rel = relative(&paths.workspace.join(&d.out_dir), &paths.workspace.join(dir));
            line.push_str(&format!(" — **in corpus**: [{}]({})", dir.rsplit('/').next().unwrap_or(dir), rel.to_string_lossy()));
        }
        s.push_str(&line);
        s.push('\n');
    }
    s.push_str(&format!(
        "\n## Files\n\n`representation.json` (embedding, scores) · `adjacent.json` · `references.json` · `{}.tex`\n",
        d.slug
    ));
    s
}

fn latex(model: &Model, c: &Corpus, i: usize, rep: &serde_json::Value) -> String {
    let d = &c.docs[i];
    let a = &c.analysis[i];
    let mut s = String::from(
        "\\documentclass[11pt]{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}\n\\usepackage{amsmath,amssymb}\n\\usepackage[hidelinks]{hyperref}\n\\providecommand{\\be}{\\begin{equation}}\\providecommand{\\ee}{\\end{equation}}\n",
    );
    s.push_str(&format!("\\title{{{}}}\n\\author{{ThotBook-AI --- learnt representation}}\n\\date{{{}}}\n\\begin{{document}}\n\\maketitle\n", tex_escape(&d.title), &crate::now_iso()[..10]));
    s.push_str(&format!(
        "\\paragraph{{Source.}} \\texttt{{{}}}{}. Concept space of {} axes over {} documents; summary reconstruction loss {:.3} (lead baseline {:.3}).\n",
        tex_escape(&d.rel),
        d.arxiv_id.as_ref().map(|x| format!(", \\href{{https://arxiv.org/abs/{x}}}{{arXiv:{}}}", tex_escape(x))).unwrap_or_default(),
        model.k(),
        model.meta.n_docs,
        a.summary.reconstruction_loss,
        a.summary.lead_baseline_loss
    ));
    s.push_str("\\section*{Summary}\n");
    for sent in &a.summary.sentences {
        s.push_str(&tex_escape(sent.trim()));
        s.push_str("\n\n");
    }
    s.push_str("\\section*{Key concepts}\n");
    s.push_str(&a.keyphrases.iter().map(|(k, _)| tex_escape(k)).collect::<Vec<_>>().join(", "));
    s.push_str(".\n\\section*{Equations}\n");
    for e in &a.equations {
        if !e.context.is_empty() {
            s.push_str(&format!("\\noindent\\emph{{{}}}\n", tex_escape(&e.context)));
        }
        if e.exact {
            let env = if e.latex.contains("\\\\") || e.latex.contains('&') { "align*" } else { "equation*" };
            s.push_str(&format!("\\begin{{{env}}}\n{}\n\\end{{{env}}}\n", e.latex));
        } else {
            s.push_str(&format!("\\begin{{verbatim}}\n{}\n\\end{{verbatim}}\n", e.latex.replace("\\end{verbatim}", "")));
        }
    }
    s.push_str("\\section*{Adjacent documents}\n\\begin{itemize}\n");
    for lk in c.links[i].iter().filter(|l| visible(c, i, l.to)) {
        s.push_str(&format!("\\item {} \\quad (weight {:.3}, cosine {:.3})\n", tex_escape(&c.docs[lk.to].title), lk.weight, lk.cosine));
    }
    s.push_str("\\end{itemize}\n\\section*{Adjacent concepts}\n");
    s.push_str(&c.adjacent[i].iter().map(|ac| tex_escape(&ac.term)).collect::<Vec<_>>().join(", "));
    s.push_str(".\n\\section*{References}\n\\begin{enumerate}\n");
    for r in rep["references"].as_array().into_iter().flatten() {
        s.push_str(&format!("\\item {}\n", tex_escape(r["text"].as_str().unwrap_or(""))));
    }
    s.push_str("\\end{enumerate}\n\\end{document}\n");
    s
}

/// Corpus map: README.md + corpus.json at the root of `_thotbook/`.
pub fn write_corpus(paths: &Paths, model: &Model, c: &Corpus) -> Result<()> {
    let t = &c.topology;
    let mut s = String::from("---\ntitle: \"ThotBook-AI — learnt corpus map\"\ntags: [thotbook-learned]\n---\n\n# ThotBook-AI — learnt corpus map\n\n");
    s.push_str(&format!(
        "{} documents · {} concept axes · vocabulary {} · {:.1}% of the chunk energy reproduced · fitted {}.\n\n\
         Persistent homology (H0) of the document cloud gives **{} continents** of ≥ {} documents at ε* = {:.3} ({} components in all; optimiz-rs H0 deaths match the MST: {}); spectral clustering of {} super-nodes gives **{} communities** (Fiedler value {:.4}). {} documents are learnt but kept out of this shared tree by the wiki's war-gov rule.\n\n",
        c.docs.len(), model.k(), model.meta.terms.len(), 100.0 * model.meta.explained_energy, model.meta.fitted_at,
        t.n_continents, t.continent_min_size, t.cut_scale, t.n_components, t.h0_matches_mst, t.supernodes, t.n_communities, t.fiedler_value,
        c.docs.iter().filter(|d| d.restricted).count()
    ));
    s.push_str("## Concept axes\n\n| axis | σ | heaviest terms |\n|---:|---:|---|\n");
    for ax in &model.meta.axes {
        s.push_str(&format!("| {} | {:.2} | {} |\n", ax.index, ax.singular_value, ax.top_terms.iter().take(6).cloned().collect::<Vec<_>>().join(", ")));
    }
    let mut by_comm: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in (0..c.docs.len()).filter(|&i| !c.docs[i].restricted) {
        by_comm.entry(t.community[i]).or_default().push(i);
    }
    let mut comms: Vec<(u32, Vec<usize>)> = by_comm.into_iter().collect();
    comms.sort_by_key(|(k, v)| (std::cmp::Reverse(v.len()), *k));
    s.push_str("\n## Communities\n");
    let root = paths.out_root.clone();
    for (k, members) in comms {
        s.push_str(&format!("\n### Community {k} — {} documents\n\n", members.len()));
        for &i in members.iter().take(60) {
            let d = &c.docs[i];
            let target = paths.workspace.join(&d.out_dir).join(format!("{}.md", d.slug));
            s.push_str(&format!("- [{}]({})\n", d.title.replace(['[', ']'], ""), relative(&root, &target).to_string_lossy().replace(' ', "%20")));
        }
        if members.len() > 60 {
            s.push_str(&format!("- … and {} more\n", members.len() - 60));
        }
    }
    write_atomic(&root.join("README.md"), s.as_bytes())?;
    let corpus = json!({
        "schema": "thotbook.knowledge.corpus/v1",
        "fitted_at": model.meta.fitted_at,
        "documents": c.docs.len(),
        "k": model.k(),
        "explained_energy": model.meta.explained_energy,
        "topology": t,
        "axes": model.meta.axes,
    });
    write_atomic(&root.join("corpus.json"), &serde_json::to_vec_pretty(&corpus).map_err(|e| Error::Json(e.to_string()))?)
}

#[cfg(test)]
mod tests {
    #[test]
    fn relative_paths() {
        let r = super::relative(std::path::Path::new("/w/_t/a/b"), std::path::Path::new("/w/_t/c/d/x.md"));
        assert_eq!(r, std::path::PathBuf::from("../../c/d/x.md"));
    }
}
