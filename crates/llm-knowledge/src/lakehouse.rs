//! Delta tables in `thotbook-ai/data/lakehouse` (overwritten each pass; Delta
//! keeps every previous version for time travel):
//!
//! * `knowledge_documents` — one row per learnt document,
//! * `knowledge_links`     — TDA-weighted adjacency,
//! * `knowledge_axes`      — the concept axes of the current fit.

use std::sync::Arc;

use deltalake::arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use deltalake::arrow::datatypes::{DataType, Field, Schema};
use deltalake::operations::write::SchemaMode;
use deltalake::protocol::SaveMode;
use deltalake::{open_table, DeltaTable};

use crate::model::Model;
use crate::pipeline::Corpus;
use crate::{Error, Paths, Result};

fn s(v: Vec<String>) -> ArrayRef {
    Arc::new(StringArray::from(v))
}
fn so(v: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from(v))
}
fn f(v: Vec<f64>) -> ArrayRef {
    Arc::new(Float64Array::from(v))
}
fn i(v: Vec<i64>) -> ArrayRef {
    Arc::new(Int64Array::from(v))
}
fn b(v: Vec<bool>) -> ArrayRef {
    Arc::new(BooleanArray::from(v))
}

fn batch(fields: Vec<(&str, DataType)>, cols: Vec<ArrayRef>) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(fields.into_iter().map(|(n, t)| Field::new(n, t, true)).collect::<Vec<_>>()));
    RecordBatch::try_new(schema, cols).map_err(|e| Error::Lakehouse(e.to_string()))
}

async fn overwrite(paths: &Paths, name: &str, rb: RecordBatch) -> Result<i64> {
    let dir = paths.lakehouse_dir.join(name);
    std::fs::create_dir_all(&dir).map_err(crate::io_err(&dir))?;
    let url = url::Url::from_directory_path(&dir).map_err(|_| Error::Lakehouse(format!("bad path {}", dir.display())))?;
    let table = match open_table(url.clone()).await {
        Ok(t) => t,
        Err(_) => DeltaTable::try_from_url(url).await.map_err(|e| Error::Lakehouse(e.to_string()))?,
    };
    let t = table
        .write(vec![rb])
        .with_save_mode(SaveMode::Overwrite)
        // Columns come and go between versions (e.g. `restricted`); the
        // previous schema stays readable through time travel.
        .with_schema_mode(SchemaMode::Overwrite)
        .await
        .map_err(|e| Error::Lakehouse(format!("{name}: {e}")))?;
    Ok(t.version().unwrap_or(-1))
}

pub fn write(paths: &Paths, model: &Model, c: &Corpus) -> Result<i64> {
    let n = c.docs.len();
    let a = &c.analysis;
    let docs = batch(
        vec![
            ("id", DataType::Utf8), ("title", DataType::Utf8), ("source", DataType::Utf8), ("project", DataType::Utf8),
            ("kind", DataType::Utf8), ("arxiv_id", DataType::Utf8), ("folder", DataType::Utf8), ("summary", DataType::Utf8),
            ("keyphrases", DataType::Utf8), ("equations", DataType::Int64), ("references", DataType::Int64),
            ("summary_reconstruction_loss", DataType::Float64), ("chunk_reconstruction_loss", DataType::Float64),
            ("component", DataType::Int64), ("community", DataType::Int64), ("local_h1_bars", DataType::Int64),
            ("local_h1_persistence", DataType::Float64), ("embedding", DataType::Utf8), ("model_fitted_at", DataType::Utf8),
            ("restricted", DataType::Boolean),
        ],
        vec![
            s(c.docs.iter().map(|d| d.id.clone()).collect()),
            s(c.docs.iter().map(|d| d.title.clone()).collect()),
            s(c.docs.iter().map(|d| d.rel.clone()).collect()),
            s(c.docs.iter().map(|d| d.project.clone()).collect()),
            s(c.docs.iter().map(|d| d.kind.clone()).collect()),
            so(c.docs.iter().map(|d| d.arxiv_id.clone()).collect()),
            s(c.docs.iter().map(|d| d.out_dir.clone()).collect()),
            // Restricted documents (kept out of the shared wiki) keep their
            // text out of this table too: the lakehouse sits in a catalogued tree.
            s(a.iter().zip(&c.docs).map(|(x, d)| if d.restricted { String::new() } else { x.summary.sentences.join(" ") }).collect()),
            s(a.iter().zip(&c.docs).map(|(x, d)| if d.restricted { String::new() } else { serde_json::to_string(&x.keyphrases).unwrap_or_default() }).collect()),
            i(a.iter().map(|x| x.equations.len() as i64).collect()),
            i(a.iter().map(|x| x.references.len() as i64).collect()),
            f(a.iter().map(|x| x.summary.reconstruction_loss as f64).collect()),
            f(a.iter().map(|x| x.reconstruction_loss as f64).collect()),
            i((0..n).map(|k| c.topology.component[k] as i64).collect()),
            i((0..n).map(|k| c.topology.community[k] as i64).collect()),
            i(c.local.iter().map(|l| l.h1_bars as i64).collect()),
            f(c.local.iter().map(|l| l.h1_total_persistence).collect()),
            s(c.doc_emb.iter().map(|e| serde_json::to_string(e).unwrap_or_default()).collect()),
            s(vec![model.meta.fitted_at.clone(); n]),
            b(c.docs.iter().map(|d| d.restricted).collect()),
        ],
    )?;
    let mut src = Vec::new();
    let mut dst = Vec::new();
    let (mut w, mut cs, mut bn, mut sc, mut sm) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (k, ls) in c.links.iter().enumerate() {
        for l in ls {
            src.push(c.docs[k].id.clone());
            dst.push(c.docs[l.to].id.clone());
            w.push(l.weight);
            cs.push(l.cosine);
            bn.push(if l.bottleneck.is_finite() { l.bottleneck } else { -1.0 });
            sc.push(l.same_component);
            sm.push(l.same_community);
        }
    }
    let links = batch(
        vec![
            ("src", DataType::Utf8), ("dst", DataType::Utf8), ("weight", DataType::Float64), ("cosine", DataType::Float64),
            ("bottleneck", DataType::Float64), ("same_component", DataType::Boolean), ("same_community", DataType::Boolean),
        ],
        vec![s(src), s(dst), f(w), f(cs), f(bn), b(sc), b(sm)],
    )?;
    let axes = batch(
        vec![("axis", DataType::Int64), ("singular_value", DataType::Float64), ("label", DataType::Utf8), ("top_terms", DataType::Utf8)],
        vec![
            i(model.meta.axes.iter().map(|x| x.index as i64).collect()),
            f(model.meta.axes.iter().map(|x| x.singular_value as f64).collect()),
            s(model.meta.axes.iter().map(|x| x.label.clone()).collect()),
            s(model.meta.axes.iter().map(|x| x.top_terms.join(", ")).collect()),
        ],
    )?;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| Error::Lakehouse(e.to_string()))?;
    rt.block_on(async {
        let v = overwrite(paths, "knowledge_documents", docs).await?;
        overwrite(paths, "knowledge_links", links).await?;
        overwrite(paths, "knowledge_axes", axes).await?;
        Ok(v)
    })
}
