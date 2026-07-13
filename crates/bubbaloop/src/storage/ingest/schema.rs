//! Arrow schemas and `RecordBatch` builders for the LanceDB index tables.
//!
//! Five tables, all **derived** from `manifest.json` + MCAP chunks and fully
//! rebuildable (drop the directory and re-ingest):
//!
//! | table          | grain              | purpose                                   |
//! |----------------|--------------------|-------------------------------------------|
//! | `recordings`   | one per recording  | catalog — O(1) `list`/filter at scale     |
//! | `frames`       | one per frame      | reference rows (dims, size); **no pixels** |
//! | `detections`   | one per detection  | "every recording containing a person"     |
//! | `embeddings`   | one per vector     | semantic / vector search                  |
//! | `ingest_state` | one per chunk      | idempotency key `(recording, chunk_sha256)`|
//!
//! Timestamps are `Int64` nanoseconds-since-epoch (fits until year 2262) so the
//! LanceDB filter DSL can compare them with plain `>`/`<`.

use std::sync::Arc;

use arrow_array::{
    types::Float32Type, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch,
    StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::decode::{Detection, Embedding, FrameRef};

/// Saturating `u64`-ns → `i64`-ns for Arrow storage. Shared so every timestamp
/// (columns here and the catalog casts in the driver) clamps identically rather
/// than one copy silently wrapping negative past `i64::MAX`.
pub(super) fn ns(v: u64) -> i64 {
    v.min(i64::MAX as u64) as i64
}

/// [`ns`] over an optional timestamp.
pub(super) fn ns_opt(v: Option<u64>) -> Option<i64> {
    v.map(ns)
}

// ---- recordings ------------------------------------------------------------

/// One catalog row describing a whole recording.
pub struct RecordingRow {
    pub recording: String,
    pub machine_id: String,
    pub mode: String,
    pub started_at_ns: i64,
    pub ended_at_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub size_bytes: i64,
    pub num_chunks: i64,
    pub num_channels: i64,
    pub topics: String,
    pub ingested_at_ns: i64,
}

pub fn recordings_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("recording", DataType::Utf8, false),
        Field::new("machine_id", DataType::Utf8, false),
        Field::new("mode", DataType::Utf8, false),
        Field::new("started_at_ns", DataType::Int64, false),
        Field::new("ended_at_ns", DataType::Int64, true),
        Field::new("duration_ns", DataType::Int64, true),
        Field::new("size_bytes", DataType::Int64, false),
        Field::new("num_chunks", DataType::Int64, false),
        Field::new("num_channels", DataType::Int64, false),
        Field::new("topics", DataType::Utf8, false),
        Field::new("ingested_at_ns", DataType::Int64, false),
    ]))
}

pub fn recordings_batch(rows: &[RecordingRow]) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.recording),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.machine_id),
        )),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| &r.mode))),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.started_at_ns),
        )),
        Arc::new(Int64Array::from(
            rows.iter().map(|r| r.ended_at_ns).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            rows.iter().map(|r| r.duration_ns).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.size_bytes),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.num_chunks),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.num_channels),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.topics),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.ingested_at_ns),
        )),
    ];
    RecordBatch::try_new(recordings_schema(), cols).expect("recordings batch")
}

// ---- frames ----------------------------------------------------------------

pub fn frames_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("recording", DataType::Utf8, false),
        Field::new("topic", DataType::Utf8, false),
        Field::new("seq", DataType::Int64, true),
        Field::new("publish_time_ns", DataType::Int64, false),
        Field::new("log_time_ns", DataType::Int64, false),
        Field::new("width", DataType::Int64, false),
        Field::new("height", DataType::Int64, false),
        Field::new("format", DataType::Utf8, false),
        Field::new("byte_size", DataType::Int64, false),
        Field::new("chunk_name", DataType::Utf8, false),
        Field::new("chunk_sha256", DataType::Utf8, false),
    ]))
}

/// A frame reference plus the join context (recording/topic/times/chunk) the
/// decoder doesn't carry. `chunk_sha256` keys the row to its source chunk so a
/// re-ingested chunk can delete its own prior rows first (idempotency).
pub struct FrameContext<'a> {
    pub recording: &'a str,
    pub topic: &'a str,
    pub publish_time_ns: u64,
    pub log_time_ns: u64,
    pub chunk_name: &'a str,
    pub chunk_sha256: &'a str,
    pub frame: FrameRef,
}

pub fn frames_batch(rows: &[FrameContext<'_>]) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.recording),
        )),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.topic))),
        Arc::new(Int64Array::from(
            rows.iter().map(|r| r.frame.seq).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| ns(r.publish_time_ns)),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| ns(r.log_time_ns)),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.frame.width),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.frame.height),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.frame.format),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.frame.byte_size),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.chunk_name),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.chunk_sha256),
        )),
    ];
    RecordBatch::try_new(frames_schema(), cols).expect("frames batch")
}

// ---- detections ------------------------------------------------------------

pub fn detections_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("recording", DataType::Utf8, false),
        Field::new("topic", DataType::Utf8, false),
        Field::new("publish_time_ns", DataType::Int64, false),
        Field::new("log_time_ns", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("confidence", DataType::Float32, false),
        Field::new("x", DataType::Float32, false),
        Field::new("y", DataType::Float32, false),
        Field::new("w", DataType::Float32, false),
        Field::new("h", DataType::Float32, false),
        Field::new("chunk_sha256", DataType::Utf8, false),
    ]))
}

pub struct DetectionContext<'a> {
    pub recording: &'a str,
    pub topic: &'a str,
    pub publish_time_ns: u64,
    pub log_time_ns: u64,
    pub chunk_sha256: &'a str,
    pub det: Detection,
}

pub fn detections_batch(rows: &[DetectionContext<'_>]) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.recording),
        )),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.topic))),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| ns(r.publish_time_ns)),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| ns(r.log_time_ns)),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.det.label),
        )),
        Arc::new(Float32Array::from_iter_values(
            rows.iter().map(|r| r.det.confidence),
        )),
        Arc::new(Float32Array::from_iter_values(rows.iter().map(|r| r.det.x))),
        Arc::new(Float32Array::from_iter_values(rows.iter().map(|r| r.det.y))),
        Arc::new(Float32Array::from_iter_values(rows.iter().map(|r| r.det.w))),
        Arc::new(Float32Array::from_iter_values(rows.iter().map(|r| r.det.h))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.chunk_sha256),
        )),
    ];
    RecordBatch::try_new(detections_schema(), cols).expect("detections batch")
}

// ---- embeddings ------------------------------------------------------------

/// Embeddings carry a fixed-size vector column. The driver stores each dimension
/// in its own table (`embeddings_{dim}`), so `dim` is a property of the table, not
/// a global first-writer-wins value.
pub fn embeddings_schema(dim: i32) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("recording", DataType::Utf8, false),
        Field::new("topic", DataType::Utf8, false),
        Field::new("publish_time_ns", DataType::Int64, false),
        Field::new("seq", DataType::Int64, true),
        Field::new("chunk_sha256", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]))
}

pub struct EmbeddingContext<'a> {
    pub recording: &'a str,
    pub topic: &'a str,
    pub publish_time_ns: u64,
    pub chunk_sha256: &'a str,
    pub emb: Embedding,
}

/// Build an embeddings batch from borrowed rows (no vector clone). All rows MUST
/// share `dim` (the caller groups by dimension first).
pub fn embeddings_batch(rows: &[&EmbeddingContext<'_>], dim: i32) -> RecordBatch {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        rows.iter()
            .map(|r| Some(r.emb.vector.iter().map(|f| Some(*f)).collect::<Vec<_>>())),
        dim,
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.recording),
        )),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.topic))),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| ns(r.publish_time_ns)),
        )),
        Arc::new(Int64Array::from(
            rows.iter().map(|r| r.emb.seq).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.chunk_sha256),
        )),
        Arc::new(vectors),
    ];
    RecordBatch::try_new(embeddings_schema(dim), cols).expect("embeddings batch")
}

// ---- ingest_state ----------------------------------------------------------

pub fn ingest_state_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("recording", DataType::Utf8, false),
        Field::new("chunk_sha256", DataType::Utf8, false),
        Field::new("chunk_name", DataType::Utf8, false),
        Field::new("rows_written", DataType::Int64, false),
        Field::new("ingested_at_ns", DataType::Int64, false),
    ]))
}

pub struct IngestStateRow {
    pub recording: String,
    pub chunk_sha256: String,
    pub chunk_name: String,
    pub rows_written: i64,
    pub ingested_at_ns: i64,
}

pub fn ingest_state_batch(rows: &[IngestStateRow]) -> RecordBatch {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.recording),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.chunk_sha256),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.chunk_name),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.rows_written),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.ingested_at_ns),
        )),
    ];
    RecordBatch::try_new(ingest_state_schema(), cols).expect("ingest_state batch")
}
