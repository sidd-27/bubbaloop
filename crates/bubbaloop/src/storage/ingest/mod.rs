//! LanceDB ingestion — the "record into MCAP, post-process into LanceDB" index.
//!
//! This is a **post-spec direction**, not in the original storage design doc: the
//! maintainer asked for "recording into mcap, and a second ingestion/post process
//! to parse to lancedb" (edgarriba, 2026-07-02). So the recording format, replay,
//! and ring buffer are untouched — this layer only *reads* finalized recordings.
//!
//! ## Why a second store doesn't violate the "no index DB" decision
//!
//! The design doc's committed decisions (§11) reject a metadata DB because it
//! *drifts from disk*. This index avoids that by being **derived and rebuildable**,
//! never a source of truth:
//!
//! - `manifest.json` + the MCAP chunks remain canonical. Nothing here is written
//!   back to them.
//! - Ingestion is **idempotent**, keyed on each chunk's `sha256` (the
//!   `ingest_state` table). Re-running `ingest` on an already-indexed recording is
//!   a no-op; a new streaming chunk is picked up incrementally.
//! - If the index is ever wrong or its schema changes, delete the directory and
//!   re-ingest. No migrations, no reconcile.
//!
//! The index lives at `~/.bubbaloop/index/` (separate from `recordings/`).
//!
//! Only the pure [`decode`] layer is compiled without the `lancedb` feature (so
//! its unit tests always run); everything that touches Arrow/LanceDB is gated.

pub mod decode;

#[cfg(feature = "lancedb")]
mod schema;

#[cfg(feature = "lancedb")]
mod driver;

#[cfg(feature = "lancedb")]
pub use driver::{
    default_index_dir, ingest_all, ingest_recording, query_detections, vector_search, IngestError,
    IngestSummary, QuerySpec,
};

/// Default index directory name under `~/.bubbaloop/`.
pub const INDEX_DIR_NAME: &str = "index";
