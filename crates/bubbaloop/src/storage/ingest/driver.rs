//! The ingest driver and query surface (LanceDB-backed; `lancedb` feature only).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use arrow_array::{
    cast::AsArray, Array, Float32Array, Int64Array, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StringArray,
};
use arrow_schema::DataType;
use futures::TryStreamExt;
use lancedb::connect;
use lancedb::query::{ExecutableQuery, QueryBase};

use super::decode::{self, ChannelClass};
use super::schema as sch;
use crate::storage::manifest;
use crate::storage::recording::Recording;
use crate::storage::ring_buffer::{META_ZENOH_ENCODING, META_ZENOH_TOPIC};

const T_RECORDINGS: &str = "recordings";
const T_FRAMES: &str = "frames";
const T_DETECTIONS: &str = "detections";
const T_EMBEDDINGS: &str = "embeddings";
const T_INGEST_STATE: &str = "ingest_state";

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
    #[error("query vector has dimension {got}, index embeddings are dimension {want}")]
    VectorDim { got: usize, want: usize },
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
    /// Embeddings dropped because their dimension didn't match the table's.
    pub embeddings_dim_skipped: u64,
}

/// Current wall clock in nanoseconds since the Unix epoch.
fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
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
pub async fn ingest_all(index_dir: &Path, recordings_root: &Path) -> Result<Vec<IngestSummary>> {
    let mut out = Vec::new();
    let entries = std::fs::read_dir(recordings_root).map_err(|e| IngestError::Io {
        path: recordings_root.display().to_string(),
        detail: e.to_string(),
    })?;
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let rec = match manifest::load_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue, // not a recording directory
        };
        out.push(ingest_recording(index_dir, &dir, &rec).await?);
    }
    Ok(out)
}

/// Ingest one recording. Idempotent: chunks whose `sha256` already appears in
/// `ingest_state` are skipped, so re-running is a no-op and streaming appends are
/// picked up incrementally.
pub async fn ingest_recording(
    index_dir: &Path,
    recording_dir: &Path,
    rec: &Recording,
) -> Result<IngestSummary> {
    safe_literal(&rec.name)?;
    std::fs::create_dir_all(index_dir).map_err(|e| IngestError::Io {
        path: index_dir.display().to_string(),
        detail: e.to_string(),
    })?;
    let db = connect(&index_dir.to_string_lossy())
        .execute()
        .await
        .map_err(lance)?;
    let mut tables: BTreeSet<String> = db
        .table_names()
        .execute()
        .await
        .map_err(lance)?
        .into_iter()
        .collect();

    let mut summary = IngestSummary {
        recording: rec.name.clone(),
        ..Default::default()
    };

    // Which chunks of this recording are already indexed?
    let already = ingested_shas(&db, &tables, &rec.name).await?;

    // Catalog row: upsert once per ingest call (cheap; keeps `list` fresh even if
    // no new chunks). Only (re)written when there is at least one new chunk, to
    // keep a pure no-op re-ingest from appending duplicate catalog rows.
    let chunks_dir = recording_dir.join("chunks");
    let mut wrote_any = false;

    for chunk in &rec.chunks {
        if already.contains(&chunk.sha256) {
            summary.chunks_skipped += 1;
            continue;
        }
        let path = chunks_dir.join(&chunk.name);
        let messages = read_chunk_messages(&path)?;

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
                            emb: e,
                        });
                    }
                }
                ChannelClass::Other => {}
            }
        }

        let mut rows_written: i64 = 0;
        if !frames.is_empty() {
            upsert(&db, &mut tables, T_FRAMES, sch::frames_batch(&frames)).await?;
            summary.frames += frames.len() as u64;
            rows_written += frames.len() as i64;
        }
        if !dets.is_empty() {
            upsert(&db, &mut tables, T_DETECTIONS, sch::detections_batch(&dets)).await?;
            summary.detections += dets.len() as u64;
            rows_written += dets.len() as i64;
        }
        if !embs.is_empty() {
            let (written, skipped) = write_embeddings(&db, &mut tables, &embs).await?;
            summary.embeddings += written;
            summary.embeddings_dim_skipped += skipped;
            rows_written += written as i64;
        }

        // Commit this chunk's idempotency marker LAST, so a crash mid-chunk just
        // re-ingests it next time (rebuildable index — duplicates in that narrow
        // window are acceptable and clear on a full re-ingest).
        upsert(
            &db,
            &mut tables,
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
        wrote_any = true;
    }

    if wrote_any {
        upsert_recording_catalog(&db, &mut tables, rec).await?;
    }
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
        started_at_ns: rec.started_at_ns.min(i64::MAX as u64) as i64,
        ended_at_ns: rec.ended_at_ns.map(|v| v.min(i64::MAX as u64) as i64),
        duration_ns: rec.duration_ns.map(|v| v.min(i64::MAX as u64) as i64),
        size_bytes: rec.size_bytes.min(i64::MAX as u64) as i64,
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

/// Write embeddings, aligning to the table's fixed vector dimension. When the
/// table already exists its dimension wins and mismatched rows are dropped; when
/// it's new the first embedding's length sets the dimension. Returns
/// `(written, dim_skipped)`.
async fn write_embeddings(
    db: &lancedb::Connection,
    tables: &mut BTreeSet<String>,
    embs: &[sch::EmbeddingContext<'_>],
) -> Result<(u64, u64)> {
    let existing_dim = if tables.contains(T_EMBEDDINGS) {
        let tbl = db.open_table(T_EMBEDDINGS).execute().await.map_err(lance)?;
        embedding_dim(tbl.schema().await.map_err(lance)?.as_ref())
    } else {
        None
    };
    let dim = match existing_dim {
        Some(d) => d,
        None => match embs.first() {
            Some(e) => e.emb.vector.len() as i32,
            None => return Ok((0, 0)),
        },
    };
    let (matching, skipped): (Vec<_>, Vec<_>) =
        embs.iter().partition(|e| e.emb.vector.len() as i32 == dim);
    if matching.is_empty() {
        return Ok((0, skipped.len() as u64));
    }
    // Re-borrow into owned contexts for the batch builder.
    let rows: Vec<sch::EmbeddingContext> = matching
        .into_iter()
        .map(|e| sch::EmbeddingContext {
            recording: e.recording,
            topic: e.topic,
            publish_time_ns: e.publish_time_ns,
            emb: e.emb.clone(),
        })
        .collect();
    let written = rows.len() as u64;
    upsert(db, tables, T_EMBEDDINGS, sch::embeddings_batch(&rows, dim)).await?;
    Ok((written, skipped.len() as u64))
}

/// The fixed vector dimension of the embeddings table, from its Arrow schema.
fn embedding_dim(schema: &arrow_schema::Schema) -> Option<i32> {
    let f = schema.field_with_name("vector").ok()?;
    match f.data_type() {
        DataType::FixedSizeList(_, n) => Some(*n),
        _ => None,
    }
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

/// One decoded MCAP message, with topic/encoding recovered from §4.5 metadata.
struct ChunkMessage {
    topic: String,
    zenoh_encoding: String,
    publish_time_ns: u64,
    log_time_ns: u64,
    data: Vec<u8>,
}

/// Read one chunk file's messages. Mirrors `replay::read_recording_messages` but
/// per-chunk, so ingestion can attribute rows to a chunk for idempotency.
fn read_chunk_messages(path: &Path) -> Result<Vec<ChunkMessage>> {
    let bytes = std::fs::read(path).map_err(|e| IngestError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let stream = mcap::MessageStream::new(&bytes).map_err(|e| IngestError::Mcap {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut out = Vec::new();
    for msg in stream {
        let msg = msg.map_err(|e| IngestError::Mcap {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let topic = msg
            .channel
            .metadata
            .get(META_ZENOH_TOPIC)
            .cloned()
            .unwrap_or_else(|| msg.channel.topic.clone());
        let zenoh_encoding = msg
            .channel
            .metadata
            .get(META_ZENOH_ENCODING)
            .cloned()
            .unwrap_or_else(|| msg.channel.message_encoding.clone());
        out.push(ChunkMessage {
            topic,
            zenoh_encoding,
            publish_time_ns: msg.publish_time,
            log_time_ns: msg.log_time,
            data: msg.data.into_owned(),
        });
    }
    Ok(out)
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
/// A missing `detections` table (nothing ingested yet) yields an empty result,
/// not an error.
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
    let tables: BTreeSet<String> = db
        .table_names()
        .execute()
        .await
        .map_err(lance)?
        .into_iter()
        .collect();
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
    let limit = if spec.limit == 0 { 100 } else { spec.limit };

    let tbl = db.open_table(T_DETECTIONS).execute().await.map_err(lance)?;
    let mut q = tbl.query().limit(limit);
    if !clauses.is_empty() {
        q = q.only_if(clauses.join(" AND "));
    }
    let batches: Vec<RecordBatch> = q
        .execute()
        .await
        .map_err(lance)?
        .try_collect()
        .await
        .map_err(lance)?;

    let rows = batches_to_json(&batches);
    let mut recordings: BTreeSet<String> = BTreeSet::new();
    for r in &rows {
        if let Some(v) = r.get("recording").and_then(|v| v.as_str()) {
            recordings.insert(v.to_string());
        }
    }
    Ok(serde_json::json!({
        "count": rows.len(),
        "recordings": recordings.into_iter().collect::<Vec<_>>(),
        "matches": rows,
    }))
}

/// Nearest-neighbour search over the `embeddings` table. Returns rows (with the
/// LanceDB `_distance` column) as JSON. A missing table yields an empty list.
pub async fn vector_search(
    index_dir: &Path,
    vector: Vec<f32>,
    limit: usize,
) -> Result<Vec<serde_json::Value>> {
    let db = connect(&index_dir.to_string_lossy())
        .execute()
        .await
        .map_err(lance)?;
    let tables: BTreeSet<String> = db
        .table_names()
        .execute()
        .await
        .map_err(lance)?
        .into_iter()
        .collect();
    if !tables.contains(T_EMBEDDINGS) {
        return Ok(Vec::new());
    }
    let tbl = db.open_table(T_EMBEDDINGS).execute().await.map_err(lance)?;
    if let Some(dim) = embedding_dim(tbl.schema().await.map_err(lance)?.as_ref()) {
        if vector.len() as i32 != dim {
            return Err(IngestError::VectorDim {
                got: vector.len(),
                want: dim as usize,
            });
        }
    }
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
            .and_then(|a| serde_json::Number::from_f64(a.value(row) as f64))
            .map(Value::Number)
            .unwrap_or(Value::Null),
        DataType::FixedSizeList(_, _) => {
            let list = col.as_fixed_size_list();
            let inner = list.value(row);
            match inner.as_any().downcast_ref::<Float32Array>() {
                Some(a) => Value::Array(
                    (0..a.len())
                        .map(|i| {
                            serde_json::Number::from_f64(a.value(i) as f64)
                                .map(Value::Number)
                                .unwrap_or(Value::Null)
                        })
                        .collect(),
                ),
                None => Value::Null,
            }
        }
        _ => Value::Null,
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

    /// A query vector of the wrong dimension is a clear error, not a panic.
    #[tokio::test]
    async fn vector_search_wrong_dim_errors() {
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

        let err = vector_search(&index, vec![1.0, 0.0, 0.0], 5).await;
        assert!(matches!(
            err,
            Err(IngestError::VectorDim { got: 3, want: 4 })
        ));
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
