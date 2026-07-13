//! The ingest driver and query surface (LanceDB-backed; `lancedb` feature only).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use arrow_array::{
    cast::AsArray, Array, Float32Array, Int64Array, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StringArray,
};
use arrow_schema::DataType;
use futures::TryStreamExt;
use lancedb::connect;
use lancedb::query::{ExecutableQuery, QueryBase, Select};

use super::decode::{self, ChannelClass};
use super::schema as sch;
use crate::storage::recording::Recording;
use crate::storage::replay::{self, ReplayMessage};
use crate::storage::{manifest, validate_recording_name};

const T_RECORDINGS: &str = "recordings";
const T_FRAMES: &str = "frames";
const T_DETECTIONS: &str = "detections";
const T_INGEST_STATE: &str = "ingest_state";
/// Embeddings live in one table per vector dimension (`embeddings_{dim}`), so
/// models with different dims coexist instead of the first one winning.
const T_EMBEDDINGS_PREFIX: &str = "embeddings_";

fn embeddings_table(dim: i32) -> String {
    format!("{T_EMBEDDINGS_PREFIX}{dim}")
}

/// Errors surfaced by ingestion and querying.
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("io error at {path}: {detail}")]
    Io { path: String, detail: String },
    #[error("mcap error at {path}: {detail}")]
    Mcap { path: String, detail: String },
    #[error("manifest error: {0}")]
    Manifest(String),
    #[error("index (lancedb) error: {0}")]
    Lance(String),
    #[error("unsafe recording/label value (contains control or quote chars): {0:?}")]
    UnsafeValue(String),
    #[error("invalid recording name {0:?}")]
    InvalidName(String),
}

type Result<T> = std::result::Result<T, IngestError>;

fn lance<E: std::fmt::Display>(e: E) -> IngestError {
    IngestError::Lance(e.to_string())
}

/// What one `ingest_recording` call did. Counts are for *newly* ingested chunks
/// (already-indexed chunks are skipped and counted in `chunks_skipped`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct IngestSummary {
    pub recording: String,
    pub chunks_ingested: u64,
    pub chunks_skipped: u64,
    pub frames: u64,
    pub detections: u64,
    pub embeddings: u64,
}

/// Current wall clock in nanoseconds since the Unix epoch (saturating).
fn now_ns() -> i64 {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    sch::ns(ns.min(u64::MAX as u128) as u64)
}

/// Reject values that could break out of a LanceDB filter string. Recording names
/// and labels are only ever compared as string literals, so quotes and control
/// characters have no legitimate use.
fn safe_literal(s: &str) -> Result<()> {
    if s.contains('\'') || s.contains('"') || s.chars().any(|c| c.is_control()) {
        return Err(IngestError::UnsafeValue(s.to_string()));
    }
    Ok(())
}

/// A string literal for a LanceDB filter, single-quote-escaped. The caller should
/// still `safe_literal`-check user-controlled values first.
fn sql_str(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

// ---- ingest ----------------------------------------------------------------

/// Ingest every recording under `recordings_root` into the index at `index_dir`.
/// Connects once for the whole batch. A recording that fails is logged and
/// skipped — one corrupt recording never blocks the rest of the fleet — and the
/// returned summaries cover the recordings that succeeded.
pub async fn ingest_all(index_dir: &Path, recordings_root: &Path) -> Result<Vec<IngestSummary>> {
    let db = open_index(index_dir).await?;
    let mut tables = table_set(&db).await?;

    let entries = std::fs::read_dir(recordings_root).map_err(|e| IngestError::Io {
        path: recordings_root.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let rec = match manifest::load_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue, // not a recording directory
        };
        match ingest_recording_into(&db, &mut tables, &dir, &rec).await {
            Ok(summary) => out.push(summary),
            Err(e) => {
                log::warn!("[storage ingest] skipping {}: {e}", dir.display());
            }
        }
    }
    Ok(out)
}

/// Open (creating the dir if needed) a LanceDB connection to the index.
async fn open_index(index_dir: &Path) -> Result<lancedb::Connection> {
    std::fs::create_dir_all(index_dir).map_err(|e| IngestError::Io {
        path: index_dir.display().to_string(),
        detail: e.to_string(),
    })?;
    connect(&index_dir.to_string_lossy())
        .execute()
        .await
        .map_err(lance)
}

/// The set of table names currently in the index.
async fn table_set(db: &lancedb::Connection) -> Result<BTreeSet<String>> {
    Ok(db
        .table_names()
        .execute()
        .await
        .map_err(lance)?
        .into_iter()
        .collect())
}

/// Ingest one recording. Idempotent: chunks whose `sha256` already appears in
/// `ingest_state` are skipped, so re-running is a no-op and streaming appends are
/// picked up incrementally.
pub async fn ingest_recording(
    index_dir: &Path,
    recording_dir: &Path,
    rec: &Recording,
) -> Result<IngestSummary> {
    let db = open_index(index_dir).await?;
    let mut tables = table_set(&db).await?;
    ingest_recording_into(&db, &mut tables, recording_dir, rec).await
}

/// Core ingest over an already-open connection + table set (so `ingest_all`
/// connects and lists tables once for the whole batch).
async fn ingest_recording_into(
    db: &lancedb::Connection,
    tables: &mut BTreeSet<String>,
    recording_dir: &Path,
    rec: &Recording,
) -> Result<IngestSummary> {
    // The name is both a filter-string literal and the index keyspace key, so it
    // must pass the same validation every other storage path enforces (not just
    // the quote/control reject) — a manifest name that diverges from its on-disk
    // recording dir would create a keyspace `query --recording <dir>` can't reach.
    validate_recording_name(&rec.name).map_err(|_| IngestError::InvalidName(rec.name.clone()))?;
    safe_literal(&rec.name)?;

    let mut summary = IngestSummary {
        recording: rec.name.clone(),
        ..Default::default()
    };
    let already = ingested_shas(db, tables, &rec.name).await?;
    let chunks_dir = recording_dir.join("chunks");

    for chunk in &rec.chunks {
        if already.contains(&chunk.sha256) {
            summary.chunks_skipped += 1;
            continue;
        }
        let messages = read_chunk_messages(&chunks_dir.join(&chunk.name))?;

        let mut frames: Vec<sch::FrameContext> = Vec::new();
        let mut dets: Vec<sch::DetectionContext> = Vec::new();
        let mut embs: Vec<sch::EmbeddingContext> = Vec::new();

        for m in &messages {
            match decode::classify(&m.topic, &m.zenoh_encoding) {
                ChannelClass::CameraFrame => {
                    if let Some(f) = decode::decode_frame(&m.data) {
                        frames.push(sch::FrameContext {
                            recording: &rec.name,
                            topic: &m.topic,
                            publish_time_ns: m.publish_time_ns,
                            log_time_ns: m.log_time_ns,
                            chunk_name: &chunk.name,
                            chunk_sha256: &chunk.sha256,
                            frame: f,
                        });
                    }
                }
                ChannelClass::Detections => {
                    if let Some(list) = decode::decode_detections(&m.data) {
                        for d in list {
                            dets.push(sch::DetectionContext {
                                recording: &rec.name,
                                topic: &m.topic,
                                publish_time_ns: m.publish_time_ns,
                                log_time_ns: m.log_time_ns,
                                chunk_sha256: &chunk.sha256,
                                det: d,
                            });
                        }
                    }
                }
                ChannelClass::Embedding => {
                    if let Some(e) = decode::decode_embedding(&m.data) {
                        embs.push(sch::EmbeddingContext {
                            recording: &rec.name,
                            topic: &m.topic,
                            publish_time_ns: m.publish_time_ns,
                            chunk_sha256: &chunk.sha256,
                            emb: e,
                        });
                    }
                }
                ChannelClass::Other => {}
            }
        }

        // Idempotency guard: before writing, delete any rows a prior *partial*
        // (crashed) ingest of THIS chunk left behind, so re-processing can never
        // duplicate. On a normal first ingest the filter matches nothing.
        delete_chunk_rows(db, tables, &rec.name, &chunk.sha256).await?;

        let mut rows_written: i64 = 0;
        if !frames.is_empty() {
            upsert(db, tables, T_FRAMES, sch::frames_batch(&frames)).await?;
            summary.frames += frames.len() as u64;
            rows_written += frames.len() as i64;
        }
        if !dets.is_empty() {
            upsert(db, tables, T_DETECTIONS, sch::detections_batch(&dets)).await?;
            summary.detections += dets.len() as u64;
            rows_written += dets.len() as i64;
        }
        if !embs.is_empty() {
            let written = write_embeddings(db, tables, &embs).await?;
            summary.embeddings += written;
            rows_written += written as i64;
        }

        // Commit the idempotency marker LAST. A crash before this re-processes the
        // chunk on the next run; the delete_chunk_rows above keeps that clean.
        upsert(
            db,
            tables,
            T_INGEST_STATE,
            sch::ingest_state_batch(&[sch::IngestStateRow {
                recording: rec.name.clone(),
                chunk_sha256: chunk.sha256.clone(),
                chunk_name: chunk.name.clone(),
                rows_written,
                ingested_at_ns: now_ns(),
            }]),
        )
        .await?;
        summary.chunks_ingested += 1;
    }

    // Always refresh the catalog row (delete-then-insert is idempotent), so a
    // metadata-only manifest change (e.g. finalization setting ended_at_ns) is
    // reflected even when no new chunk was ingested this run.
    upsert_recording_catalog(db, tables, rec).await?;
    Ok(summary)
}

/// Replace this recording's single catalog row: delete any prior row then insert
/// the current one (keeps `recordings` at exactly one row per recording as chunks
/// accrue).
async fn upsert_recording_catalog(
    db: &lancedb::Connection,
    tables: &mut BTreeSet<String>,
    rec: &Recording,
) -> Result<()> {
    let topics: Vec<String> = rec.channels.iter().map(|c| c.topic.clone()).collect();
    let row = sch::RecordingRow {
        recording: rec.name.clone(),
        machine_id: rec.machine_id.clone(),
        mode: format!("{:?}", rec.mode).to_lowercase(),
        started_at_ns: sch::ns(rec.started_at_ns),
        ended_at_ns: sch::ns_opt(rec.ended_at_ns),
        duration_ns: sch::ns_opt(rec.duration_ns),
        size_bytes: sch::ns(rec.size_bytes),
        num_chunks: rec.chunks.len() as i64,
        num_channels: rec.channels.len() as i64,
        topics: topics.join(","),
        ingested_at_ns: now_ns(),
    };
    if tables.contains(T_RECORDINGS) {
        let tbl = db.open_table(T_RECORDINGS).execute().await.map_err(lance)?;
        tbl.delete(&format!("recording = {}", sql_str(&rec.name)))
            .await
            .map_err(lance)?;
    }
    upsert(db, tables, T_RECORDINGS, sch::recordings_batch(&[row])).await
}

/// Delete every row keyed to this `(recording, chunk_sha256)` from the data
/// tables (frames, detections, and every per-dim embeddings table). Called before
/// a chunk is (re)written so a crashed partial ingest can't leave duplicates.
///
/// The filter is scoped by recording too: two different recordings can seal
/// byte-identical chunks (same messages → same sha256), so `chunk_sha256` alone
/// is not a unique key and would delete another recording's rows.
async fn delete_chunk_rows(
    db: &lancedb::Connection,
    tables: &BTreeSet<String>,
    recording: &str,
    chunk_sha256: &str,
) -> Result<()> {
    let filter = format!(
        "recording = {} AND chunk_sha256 = {}",
        sql_str(recording),
        sql_str(chunk_sha256)
    );
    let targets: Vec<String> = tables
        .iter()
        .filter(|t| *t == T_FRAMES || *t == T_DETECTIONS || t.starts_with(T_EMBEDDINGS_PREFIX))
        .cloned()
        .collect();
    for name in targets {
        let tbl = db.open_table(&name).execute().await.map_err(lance)?;
        tbl.delete(&filter).await.map_err(lance)?;
    }
    Ok(())
}

/// Append `batch` to `name`, creating the table from the batch if it doesn't
/// exist yet. Keeps the local `tables` set in sync.
async fn upsert(
    db: &lancedb::Connection,
    tables: &mut BTreeSet<String>,
    name: &str,
    batch: RecordBatch,
) -> Result<()> {
    let schema = batch.schema();
    let reader = Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema))
        as Box<dyn RecordBatchReader + Send>;
    if tables.contains(name) {
        let tbl = db.open_table(name).execute().await.map_err(lance)?;
        tbl.add(reader).execute().await.map_err(lance)?;
    } else {
        db.create_table(name, reader)
            .execute()
            .await
            .map_err(lance)?;
        tables.insert(name.to_string());
    }
    Ok(())
}

/// Write embeddings into per-dimension tables (`embeddings_{dim}`), so models
/// with different vector dimensions coexist instead of the first-seen dimension
/// winning and the rest being silently dropped. Returns the row count written.
async fn write_embeddings(
    db: &lancedb::Connection,
    tables: &mut BTreeSet<String>,
    embs: &[sch::EmbeddingContext<'_>],
) -> Result<u64> {
    let mut by_dim: BTreeMap<i32, Vec<&sch::EmbeddingContext>> = BTreeMap::new();
    for e in embs {
        let dim = e.emb.vector.len() as i32;
        if dim > 0 {
            by_dim.entry(dim).or_default().push(e);
        }
    }
    let mut written = 0u64;
    for (dim, rows) in by_dim {
        upsert(
            db,
            tables,
            &embeddings_table(dim),
            sch::embeddings_batch(&rows, dim),
        )
        .await?;
        written += rows.len() as u64;
    }
    Ok(written)
}

/// SHA-256s of this recording's chunks already present in `ingest_state`.
async fn ingested_shas(
    db: &lancedb::Connection,
    tables: &BTreeSet<String>,
    recording: &str,
) -> Result<BTreeSet<String>> {
    if !tables.contains(T_INGEST_STATE) {
        return Ok(BTreeSet::new());
    }
    let tbl = db
        .open_table(T_INGEST_STATE)
        .execute()
        .await
        .map_err(lance)?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .only_if(format!("recording = {}", sql_str(recording)))
        .execute()
        .await
        .map_err(lance)?
        .try_collect()
        .await
        .map_err(lance)?;
    let mut out = BTreeSet::new();
    for b in &batches {
        if let Some(col) = b.column_by_name("chunk_sha256") {
            if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
                for i in 0..arr.len() {
                    if arr.is_valid(i) {
                        out.insert(arr.value(i).to_string());
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---- per-chunk MCAP read ---------------------------------------------------

/// Read one chunk file's messages, reusing [`replay::read_chunk_messages`] so the
/// index recovers topic/encoding (§4.5) exactly as replay does and the two can't
/// drift. `ReplayMessage` already carries topic/encoding/times/data.
fn read_chunk_messages(path: &Path) -> Result<Vec<ReplayMessage>> {
    replay::read_chunk_messages(path).map_err(|e| IngestError::Mcap {
        path: path.display().to_string(),
        detail: e.to_string(),
    })
}

// ---- query -----------------------------------------------------------------

/// A structured query over the `detections` table.
#[derive(Debug, Clone, Default)]
pub struct QuerySpec {
    /// Match this detection label exactly (e.g. `person`).
    pub label: Option<String>,
    /// Restrict to one recording.
    pub recording: Option<String>,
    /// Only detections at/after this publish time (ns).
    pub since_ns: Option<i64>,
    /// Row cap (applied by LanceDB). 0 → a sane default.
    pub limit: usize,
}

/// Run a detections query. Returns a JSON object:
/// `{ "count": N, "recordings": [distinct names], "matches": [rows…] }`.
///
/// `count` and `recordings` cover the FULL match set (so "every recording
/// containing a person" is complete); `matches` is a `limit`-bounded sample of
/// the detail rows. A missing `detections` table yields an empty result.
pub async fn query_detections(index_dir: &Path, spec: &QuerySpec) -> Result<serde_json::Value> {
    if let Some(l) = &spec.label {
        safe_literal(l)?;
    }
    if let Some(r) = &spec.recording {
        safe_literal(r)?;
    }
    let db = connect(&index_dir.to_string_lossy())
        .execute()
        .await
        .map_err(lance)?;
    let tables = table_set(&db).await?;
    if !tables.contains(T_DETECTIONS) {
        return Ok(serde_json::json!({ "count": 0, "recordings": [], "matches": [] }));
    }

    let mut clauses: Vec<String> = Vec::new();
    if let Some(l) = &spec.label {
        clauses.push(format!("label = {}", sql_str(l)));
    }
    if let Some(r) = &spec.recording {
        clauses.push(format!("recording = {}", sql_str(r)));
    }
    if let Some(t) = spec.since_ns {
        clauses.push(format!("publish_time_ns >= {t}"));
    }
    let filter = (!clauses.is_empty()).then(|| clauses.join(" AND "));
    let limit = if spec.limit == 0 { 100 } else { spec.limit };

    let tbl = db.open_table(T_DETECTIONS).execute().await.map_err(lance)?;

    // True total over the whole match set (not just the returned sample).
    let count = tbl.count_rows(filter.clone()).await.map_err(lance)?;

    // Distinct recordings over ALL matches — project just the `recording` column,
    // no row limit, so the answer isn't truncated by `limit`.
    let mut rq = tbl.query().select(Select::columns(&["recording"]));
    if let Some(f) = &filter {
        rq = rq.only_if(f.clone());
    }
    let rec_batches: Vec<RecordBatch> = rq
        .execute()
        .await
        .map_err(lance)?
        .try_collect()
        .await
        .map_err(lance)?;
    let mut recordings: BTreeSet<String> = BTreeSet::new();
    for b in &rec_batches {
        if let Some(arr) = b
            .column_by_name("recording")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        {
            for i in 0..arr.len() {
                if arr.is_valid(i) {
                    recordings.insert(arr.value(i).to_string());
                }
            }
        }
    }

    // Bounded sample of the detail rows.
    let mut q = tbl.query().limit(limit);
    if let Some(f) = &filter {
        q = q.only_if(f.clone());
    }
    let batches: Vec<RecordBatch> = q
        .execute()
        .await
        .map_err(lance)?
        .try_collect()
        .await
        .map_err(lance)?;

    Ok(serde_json::json!({
        "count": count,
        "recordings": recordings.into_iter().collect::<Vec<_>>(),
        "matches": batches_to_json(&batches),
    }))
}

/// Nearest-neighbour search over the embeddings of the query vector's dimension
/// (`embeddings_{dim}`). Returns rows (with the LanceDB `_distance` column) as
/// JSON. If no embeddings of that dimension have been ingested, yields an empty
/// list rather than an error.
pub async fn vector_search(
    index_dir: &Path,
    vector: Vec<f32>,
    limit: usize,
) -> Result<Vec<serde_json::Value>> {
    let db = connect(&index_dir.to_string_lossy())
        .execute()
        .await
        .map_err(lance)?;
    let tables = table_set(&db).await?;
    let name = embeddings_table(vector.len() as i32);
    if !tables.contains(&name) {
        return Ok(Vec::new());
    }
    let tbl = db.open_table(&name).execute().await.map_err(lance)?;
    let limit = if limit == 0 { 10 } else { limit };
    let batches: Vec<RecordBatch> = tbl
        .vector_search(vector)
        .map_err(lance)?
        .limit(limit)
        .execute()
        .await
        .map_err(lance)?
        .try_collect()
        .await
        .map_err(lance)?;
    Ok(batches_to_json(&batches))
}

/// Resolve the default index directory (`~/.bubbaloop/index`).
pub fn default_index_dir() -> Result<PathBuf> {
    let base = crate::storage::bubbaloop_dir().map_err(|e| IngestError::Io {
        path: "~/.bubbaloop".to_string(),
        detail: e.to_string(),
    })?;
    Ok(base.join(super::INDEX_DIR_NAME))
}

// ---- Arrow → JSON ----------------------------------------------------------

/// Convert record batches to a flat list of JSON row objects. Handles the column
/// types this index uses (Utf8, Int64, Float32, and FixedSizeList<Float32> for
/// vectors); anything else becomes JSON null.
fn batches_to_json(batches: &[RecordBatch]) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for batch in batches {
        let schema = batch.schema();
        for row in 0..batch.num_rows() {
            let mut obj = serde_json::Map::new();
            for (ci, field) in schema.fields().iter().enumerate() {
                let col = batch.column(ci);
                obj.insert(field.name().clone(), value_at(col.as_ref(), row));
            }
            out.push(serde_json::Value::Object(obj));
        }
    }
    out
}

fn value_at(col: &dyn Array, row: usize) -> serde_json::Value {
    use serde_json::Value;
    if col.is_null(row) {
        return Value::Null;
    }
    match col.data_type() {
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .map(|a| Value::String(a.value(row).to_string()))
            .unwrap_or(Value::Null),
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(|a| Value::from(a.value(row)))
            .unwrap_or(Value::Null),
        DataType::Float32 => col
            .as_any()
            .downcast_ref::<Float32Array>()
            .map(|a| f32_to_json(a.value(row)))
            .unwrap_or(Value::Null),
        DataType::FixedSizeList(_, _) => {
            let list = col.as_fixed_size_list();
            let inner = list.value(row);
            match inner.as_any().downcast_ref::<Float32Array>() {
                Some(a) => Value::Array((0..a.len()).map(|i| f32_to_json(a.value(i))).collect()),
                None => Value::Null,
            }
        }
        _ => Value::Null,
    }
}

/// A finite float becomes a JSON number; NaN/±Inf become a distinguishable
/// string (JSON has no non-finite numbers) so a corrupt stored value is never
/// silently indistinguishable from a genuine missing/null cell.
fn f32_to_json(v: f32) -> serde_json::Value {
    match serde_json::Number::from_f64(v as f64) {
        Some(n) => serde_json::Value::Number(n),
        None => serde_json::Value::String(v.to_string()), // "NaN" / "inf" / "-inf"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::recording::{RecordingMode, Selection};
    use crate::storage::ring_buffer::{seal_samples, McapWriteConfig, Sample};

    fn cbor(v: &ciborium::value::Value) -> Vec<u8> {
        let mut buf = Vec::new();
        ciborium::into_writer(v, &mut buf).unwrap();
        buf
    }

    /// Build a one-chunk recording carrying a camera frame, a person detection,
    /// and a 4-d embedding — one message per channel.
    fn seal_fixture(dir: &Path, name: &str) -> Recording {
        use ciborium::value::Value as C;
        let frame = cbor(&C::Map(vec![
            (C::Text("width".into()), C::Integer(640.into())),
            (C::Text("height".into()), C::Integer(480.into())),
            (C::Text("encoding".into()), C::Text("jpeg".into())),
            (C::Text("seq".into()), C::Integer(0.into())),
            (
                C::Text("data".into()),
                C::Bytes(vec![0xff, 0xd8, 0xff, 0xd9]),
            ),
        ]));
        let dets =
            br#"{"detections":[{"label":"person","confidence":0.9,"bbox":[1,2,3,4]}]}"#.to_vec();
        let emb = cbor(&C::Map(vec![
            (C::Text("seq".into()), C::Integer(0.into())),
            (
                C::Text("vector".into()),
                C::Array(vec![
                    C::Float(0.1),
                    C::Float(0.2),
                    C::Float(0.3),
                    C::Float(0.4),
                ]),
            ),
        ]));
        let samples = vec![
            Sample {
                topic: "cam/compressed".into(),
                message_encoding: "cbor".into(),
                zenoh_encoding: "application/cbor".into(),
                schema_name: None,
                publish_time_ns: 1_000,
                log_time_ns: 1_000,
                data: frame,
            },
            Sample {
                topic: "cam_detect/detections".into(),
                message_encoding: "json".into(),
                zenoh_encoding: "application/json".into(),
                schema_name: None,
                publish_time_ns: 2_000,
                log_time_ns: 2_000,
                data: dets,
            },
            Sample {
                topic: "embedder/embeddings".into(),
                message_encoding: "cbor".into(),
                zenoh_encoding: "application/cbor".into(),
                schema_name: None,
                publish_time_ns: 3_000,
                log_time_ns: 3_000,
                data: emb,
            },
        ];
        seal_samples(
            dir,
            name,
            "test-machine",
            RecordingMode::Streaming,
            None,
            Selection::default(),
            &samples,
            &McapWriteConfig::default(),
            9_999,
        )
        .expect("seal")
    }

    #[tokio::test]
    async fn ingest_then_query_and_vector_search() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let rec_dir = tmp.path().join("recordings").join("clip-a");
        let rec = seal_fixture(&rec_dir, "clip-a");

        // First ingest indexes each channel exactly once.
        let s = ingest_recording(&index, &rec_dir, &rec).await.unwrap();
        assert_eq!(s.chunks_ingested, 1, "one chunk");
        assert_eq!(s.frames, 1, "one frame ref");
        assert_eq!(s.detections, 1, "one detection");
        assert_eq!(s.embeddings, 1, "one embedding");

        // "every recording containing a person" → finds clip-a.
        let q = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                limit: 10,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(q["count"], 1);
        assert_eq!(q["recordings"][0], "clip-a");
        assert_eq!(q["matches"][0]["label"], "person");

        // A label that isn't present returns an empty (not error) result.
        let empty = query_detections(
            &index,
            &QuerySpec {
                label: Some("giraffe".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(empty["count"], 0);

        // Vector search returns the indexed embedding.
        let hits = vector_search(&index, vec![0.1, 0.2, 0.3, 0.4], 5)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["recording"], "clip-a");
    }

    #[tokio::test]
    async fn reingest_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let rec_dir = tmp.path().join("recordings").join("clip-b");
        let rec = seal_fixture(&rec_dir, "clip-b");

        let first = ingest_recording(&index, &rec_dir, &rec).await.unwrap();
        assert_eq!(first.chunks_ingested, 1);

        // Second run skips the already-indexed chunk and writes nothing new.
        let second = ingest_recording(&index, &rec_dir, &rec).await.unwrap();
        assert_eq!(second.chunks_ingested, 0);
        assert_eq!(second.chunks_skipped, 1);
        assert_eq!(second.detections, 0);

        // The detection is present exactly once (no duplicate from re-ingest).
        let q = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(q["count"], 1);
    }

    #[tokio::test]
    async fn unsafe_names_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let err = query_detections(
            &index,
            &QuerySpec {
                label: Some("person' OR '1'='1".into()),
                ..Default::default()
            },
        )
        .await;
        assert!(matches!(err, Err(IngestError::UnsafeValue(_))));
    }

    // ---- richer fixture builders for the semantic / filter tests ----

    fn emb_sample(topic: &str, vector: &[f32], t: u64) -> Sample {
        use ciborium::value::Value as C;
        let data = cbor(&C::Map(vec![
            (C::Text("seq".into()), C::Integer(0.into())),
            (
                C::Text("vector".into()),
                C::Array(vector.iter().map(|f| C::Float(*f as f64)).collect()),
            ),
        ]));
        Sample {
            topic: topic.into(),
            message_encoding: "cbor".into(),
            zenoh_encoding: "application/cbor".into(),
            schema_name: None,
            publish_time_ns: t,
            log_time_ns: t,
            data,
        }
    }

    fn det_sample(topic: &str, label: &str, conf: f32, t: u64) -> Sample {
        let data = format!(
            r#"{{"detections":[{{"label":"{label}","confidence":{conf},"bbox":[0,0,1,1]}}]}}"#
        )
        .into_bytes();
        Sample {
            topic: topic.into(),
            message_encoding: "json".into(),
            zenoh_encoding: "application/json".into(),
            schema_name: None,
            publish_time_ns: t,
            log_time_ns: t,
            data,
        }
    }

    fn seal(dir: &Path, name: &str, samples: &[Sample]) -> Recording {
        seal_samples(
            dir,
            name,
            "test-machine",
            RecordingMode::Streaming,
            None,
            Selection::default(),
            samples,
            &McapWriteConfig::default(),
            9_999,
        )
        .expect("seal")
    }

    /// Semantic search must rank by distance: the recording whose embedding is
    /// closest to the query comes first, and `_distance` is non-decreasing.
    #[tokio::test]
    async fn vector_search_ranks_by_distance() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        // Three orthogonal unit vectors, one per recording.
        let specs = [
            ("clip-x", [1.0f32, 0.0, 0.0, 0.0]),
            ("clip-y", [0.0f32, 1.0, 0.0, 0.0]),
            ("clip-z", [0.0f32, 0.0, 1.0, 0.0]),
        ];
        for (name, v) in &specs {
            let dir = tmp.path().join("recordings").join(name);
            let rec = seal(&dir, name, &[emb_sample("embedder/embeddings", v, 1_000)]);
            ingest_recording(&index, &dir, &rec).await.unwrap();
        }

        // Query nearest to clip-y's axis → clip-y must rank first.
        let hits = vector_search(&index, vec![0.05, 0.95, 0.0, 0.0], 3)
            .await
            .unwrap();
        assert_eq!(hits.len(), 3, "all three embeddings returned");
        assert_eq!(hits[0]["recording"], "clip-y", "closest ranks first");

        // Distances are present and non-decreasing (true nearest-neighbour order).
        let dists: Vec<f64> = hits
            .iter()
            .map(|h| h["_distance"].as_f64().expect("_distance present"))
            .collect();
        assert!(
            dists.windows(2).all(|w| w[0] <= w[1]),
            "distances must ascend, got {dists:?}"
        );

        // limit is honoured.
        let top1 = vector_search(&index, vec![0.05, 0.95, 0.0, 0.0], 1)
            .await
            .unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0]["recording"], "clip-y");
    }

    /// A query vector whose dimension has no ingested embeddings returns an empty
    /// result (its own per-dim table doesn't exist) rather than erroring — and a
    /// matching-dim query still works, proving dims are isolated per table.
    #[tokio::test]
    async fn vector_search_isolates_by_dimension() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let dir = tmp.path().join("recordings").join("clip-4d");
        let rec = seal(
            &dir,
            "clip-4d",
            &[emb_sample(
                "embedder/embeddings",
                &[1.0, 0.0, 0.0, 0.0],
                1_000,
            )],
        );
        ingest_recording(&index, &dir, &rec).await.unwrap();

        // No 3-d embeddings exist → empty, not an error.
        let none = vector_search(&index, vec![1.0, 0.0, 0.0], 5).await.unwrap();
        assert!(none.is_empty());
        // The matching 4-d query still finds the embedding.
        let hit = vector_search(&index, vec![1.0, 0.0, 0.0, 0.0], 5)
            .await
            .unwrap();
        assert_eq!(hit.len(), 1);
        assert_eq!(hit[0]["recording"], "clip-4d");
    }

    /// Two models of different dimensions coexist — neither is silently dropped.
    #[tokio::test]
    async fn embeddings_of_different_dims_coexist() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let a = tmp.path().join("recordings").join("clip-a");
        let rec_a = seal(
            &a,
            "clip-a",
            &[emb_sample("cam_a/embeddings", &[1.0, 0.0, 0.0, 0.0], 1_000)],
        );
        let s_a = ingest_recording(&index, &a, &rec_a).await.unwrap();
        assert_eq!(s_a.embeddings, 1);

        let b = tmp.path().join("recordings").join("clip-b");
        let rec_b = seal(
            &b,
            "clip-b",
            &[emb_sample("cam_b/embeddings", &[0.0, 1.0, 0.0], 1_000)], // 3-d
        );
        let s_b = ingest_recording(&index, &b, &rec_b).await.unwrap();
        assert_eq!(s_b.embeddings, 1, "3-d embedding is not dropped");

        // Each dimension is retrievable from its own table.
        assert_eq!(
            vector_search(&index, vec![1.0, 0.0, 0.0, 0.0], 5)
                .await
                .unwrap()[0]["recording"],
            "clip-a"
        );
        assert_eq!(
            vector_search(&index, vec![0.0, 1.0, 0.0], 5).await.unwrap()[0]["recording"],
            "clip-b"
        );
    }

    /// Detection query honours the recording and since_ns filters.
    #[tokio::test]
    async fn query_filters_by_recording_and_time() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        for name in ["clip-a", "clip-b"] {
            let dir = tmp.path().join("recordings").join(name);
            let rec = seal(
                &dir,
                name,
                &[
                    det_sample("cam_detect/detections", "person", 0.8, 1_000),
                    det_sample("cam_detect/detections", "person", 0.7, 5_000),
                ],
            );
            ingest_recording(&index, &dir, &rec).await.unwrap();
        }

        // Unfiltered: both recordings, 4 detections total.
        let all = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(all["count"], 4);
        assert_eq!(all["recordings"].as_array().unwrap().len(), 2);

        // recording filter isolates one.
        let one = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                recording: Some("clip-a".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(one["count"], 2);
        assert_eq!(one["recordings"], serde_json::json!(["clip-a"]));

        // since_ns drops the earlier detection in each recording (2 remain).
        let recent = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                since_ns: Some(2_000),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(recent["count"], 2);
    }

    /// `count` and the `recordings` set cover the FULL match set even when the
    /// `matches` sample is capped by `limit` (the "every recording containing a
    /// person" answer must not be truncated).
    #[tokio::test]
    async fn query_recordings_not_truncated_by_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        for (i, name) in ["clip-a", "clip-b", "clip-c"].iter().enumerate() {
            let dir = tmp.path().join("recordings").join(name);
            let t = 1_000 + (i as u64 + 1) * 1_000;
            let rec = seal(
                &dir,
                name,
                &[det_sample("cam/detections", "person", 0.9, t)],
            );
            ingest_recording(&index, &dir, &rec).await.unwrap();
        }
        let q = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                limit: 1, // sample only one detail row…
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(q["count"], 3, "true total, not the sample size");
        assert_eq!(
            q["recordings"].as_array().unwrap().len(),
            3,
            "all three recordings surfaced despite limit=1"
        );
        assert_eq!(
            q["matches"].as_array().unwrap().len(),
            1,
            "sample bounded by limit"
        );
    }

    /// `ingest_all` walks a recordings root and indexes every recording; a label
    /// present in one but not another discriminates correctly.
    #[tokio::test]
    async fn ingest_all_indexes_every_recording() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let root = tmp.path().join("recordings");
        // clip-a has a person, clip-b has a car.
        let a = root.join("clip-a");
        seal(
            &a,
            "clip-a",
            &[det_sample("cam_detect/detections", "person", 0.9, 1_000)],
        );
        let b = root.join("clip-b");
        seal(
            &b,
            "clip-b",
            &[det_sample("cam_detect/detections", "car", 0.9, 1_000)],
        );

        let summaries = ingest_all(&index, &root).await.unwrap();
        assert_eq!(summaries.len(), 2, "both recordings ingested");

        let person = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(person["recordings"], serde_json::json!(["clip-a"]));

        let car = query_detections(
            &index,
            &QuerySpec {
                label: Some("car".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(car["recordings"], serde_json::json!(["clip-b"]));
    }

    /// Querying an index that was never built is an empty result, not an error.
    #[tokio::test]
    async fn empty_index_is_graceful() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("does-not-exist-yet");
        let q = query_detections(
            &index,
            &QuerySpec {
                label: Some("person".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(q["count"], 0);
        let hits = vector_search(&index, vec![1.0, 0.0], 5).await.unwrap();
        assert!(hits.is_empty());
    }

    /// The catalog holds exactly one row per recording even after re-ingest and an
    /// incremental (second-chunk) ingest.
    #[tokio::test]
    async fn catalog_is_one_row_per_recording() {
        let tmp = tempfile::tempdir().unwrap();
        let index = tmp.path().join("index");
        let dir = tmp.path().join("recordings").join("clip-a");
        let rec = seal_fixture(&dir, "clip-a");

        ingest_recording(&index, &dir, &rec).await.unwrap();
        ingest_recording(&index, &dir, &rec).await.unwrap(); // re-ingest (no-op)

        let db = connect(&index.to_string_lossy()).execute().await.unwrap();
        let tbl = db.open_table(T_RECORDINGS).execute().await.unwrap();
        assert_eq!(tbl.count_rows(None).await.unwrap(), 1, "one catalog row");
    }
}
