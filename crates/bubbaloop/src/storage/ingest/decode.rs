//! Message decoders for the LanceDB ingestion layer (the post-spec
//! "post-process into LanceDB" direction; see [`super`]).
//!
//! These are **pure** functions — no LanceDB, no filesystem — so the classify /
//! extract logic is unit-testable without a database. [`super::mod`] turns the
//! rows they return into Arrow batches.
//!
//! ## The derived-index contract
//!
//! Ingestion never copies frame *pixels* into the index (that would duplicate the
//! MCAP bytes and reintroduce the "two sources of truth" problem the design doc
//! rejects). A camera channel contributes only a *reference* row (dimensions, byte size, seq)
//! that points back at the recording; the pixels stay in the chunk. Detections
//! and embeddings are small derived signals, so their values are stored inline.
//!
//! ## Channel formats (v1)
//!
//! Classification keys off the recorded Zenoh encoding and then the payload shape;
//! the decoder is authoritative (a mislabeled channel that fails to parse falls
//! through to [`ChannelClass::Other`]).
//!
//! - **Camera frame** — `application/cbor` map `{width,height,encoding,seq,data}`
//!   (the webcam/camera wire format). Yields a [`FrameRef`].
//! - **Detections** — `application/json` object `{detections:[{label,confidence,
//!   bbox:[x,y,w,h]}, …]}`, matching the `camera-object-detector` node's output.
//!   Lenient aliases: `score`→confidence, `class`/`class_name`→label, and `bbox`
//!   may be a 4-element array or an `{x,y,w,h}` object. Yields [`Detection`]s.
//! - **Embedding** — `application/cbor` map `{seq,vector:[f32,…]}` (or `embedding`
//!   as an alias for `vector`). Yields an [`Embedding`]. The vector length (`dim`)
//!   is discovered from the data.

use serde::Deserialize;

/// Which extractor applies to a channel's payload. A hint from encoding/topic;
/// the matching decoder is what actually decides (it returns `None` on a shape
/// mismatch, and the caller falls back to `Other`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelClass {
    /// CBOR image map — contributes a reference row only (no pixels indexed).
    CameraFrame,
    /// JSON object detection results.
    Detections,
    /// CBOR embedding vector.
    Embedding,
    /// Not indexed (unknown/unsupported shape). Counted, never stored.
    Other,
}

/// A reference to one recorded camera frame — metadata only; the JPEG bytes stay
/// in the MCAP chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameRef {
    pub seq: Option<i64>,
    pub width: i64,
    pub height: i64,
    pub format: String,
    pub byte_size: i64,
}

/// One object detection extracted from a detections payload.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub label: String,
    pub confidence: f32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// One embedding vector extracted from an embedding payload.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    pub seq: Option<i64>,
    pub vector: Vec<f32>,
}

/// Classify a channel from its recorded Zenoh encoding and topic key. This is a
/// cheap first pass; the concrete `decode_*` call confirms the shape.
pub fn classify(topic: &str, zenoh_encoding: &str) -> ChannelClass {
    let enc = zenoh_encoding.to_ascii_lowercase();
    let is_json = enc.contains("json");
    let is_cbor = enc.contains("cbor");
    let t = topic.to_ascii_lowercase();

    if is_cbor && (t.contains("embed") || t.contains("embedding")) {
        return ChannelClass::Embedding;
    }
    if is_cbor {
        // Camera frames are the common CBOR case; confirmed by decode.
        return ChannelClass::CameraFrame;
    }
    if is_json {
        // Any JSON channel is tried as detections (topic naming is only a hint);
        // a payload that isn't a `{detections:[…]}` object decodes to `None` and
        // the caller falls back to `Other`.
        return ChannelClass::Detections;
    }
    ChannelClass::Other
}

// ---- camera frame (CBOR) ---------------------------------------------------

#[derive(Deserialize)]
struct CborFrame {
    width: Option<i64>,
    height: Option<i64>,
    #[serde(default)]
    encoding: Option<String>,
    #[serde(default)]
    seq: Option<i64>,
    // Decoded as an untyped CBOR value so we don't depend on `serde_bytes`; the
    // payload bytes are a CBOR byte-string (`Value::Bytes`) but some encoders emit
    // an array of integers, so both are measured. The pixels themselves are never
    // kept — only the length feeds `byte_size`.
    #[serde(default)]
    data: Option<ciborium::value::Value>,
}

/// Byte length of a CBOR `data` field regardless of whether it was encoded as a
/// byte-string or an integer array. `None` for any other shape.
fn cbor_byte_len(v: &ciborium::value::Value) -> Option<i64> {
    match v {
        ciborium::value::Value::Bytes(b) => Some(b.len() as i64),
        ciborium::value::Value::Array(a) => Some(a.len() as i64),
        _ => None,
    }
}

/// Decode a camera-frame CBOR payload into a [`FrameRef`]. Returns `None` unless
/// the payload is a CBOR map carrying both `width` and `height`.
pub fn decode_frame(payload: &[u8]) -> Option<FrameRef> {
    let f: CborFrame = ciborium::from_reader(payload).ok()?;
    // Require BOTH image dimensions to accept this as a camera frame. A generic
    // CBOR map that merely happens to carry a `data` field (some unrelated node's
    // payload) must not be mis-indexed as a zero-dimension frame.
    if f.width.is_none() || f.height.is_none() {
        return None;
    }
    let byte_size = f.data.as_ref().and_then(cbor_byte_len).unwrap_or(0);
    Some(FrameRef {
        seq: f.seq,
        width: f.width.unwrap_or(0),
        height: f.height.unwrap_or(0),
        format: f.encoding.unwrap_or_else(|| "unknown".to_string()),
        byte_size,
    })
}

// ---- detections (JSON) -----------------------------------------------------

#[derive(Deserialize)]
struct JsonDetections {
    #[serde(default)]
    detections: Vec<JsonDetection>,
}

#[derive(Deserialize)]
struct JsonDetection {
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    class: Option<String>,
    #[serde(default)]
    class_name: Option<String>,
    #[serde(default)]
    confidence: Option<f32>,
    #[serde(default)]
    score: Option<f32>,
    #[serde(default)]
    bbox: Option<serde_json::Value>,
}

/// Decode a detections JSON payload into zero or more [`Detection`]s. Returns
/// `None` if the payload isn't a `{detections:[…]}` object (so the caller can
/// classify it as `Other`); an empty `detections` array decodes to `Some(vec![])`.
pub fn decode_detections(payload: &[u8]) -> Option<Vec<Detection>> {
    let parsed: JsonDetections = serde_json::from_slice(payload).ok()?;
    let mut out = Vec::with_capacity(parsed.detections.len());
    for d in parsed.detections {
        let label = d
            .label
            .or(d.class)
            .or(d.class_name)
            .unwrap_or_else(|| "unknown".to_string());
        let confidence = d.confidence.or(d.score).unwrap_or(0.0);
        let (x, y, w, h) = parse_bbox(d.bbox.as_ref());
        out.push(Detection {
            label,
            confidence,
            x,
            y,
            w,
            h,
        });
    }
    Some(out)
}

/// Parse a bbox that may be a `[x,y,w,h]` array or an `{x,y,w,h}` object. Missing
/// or malformed values default to 0.0.
fn parse_bbox(v: Option<&serde_json::Value>) -> (f32, f32, f32, f32) {
    let Some(v) = v else {
        return (0.0, 0.0, 0.0, 0.0);
    };
    if let Some(arr) = v.as_array() {
        let g = |i: usize| arr.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        return (g(0), g(1), g(2), g(3));
    }
    if v.is_object() {
        let g = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        return (g("x"), g("y"), g("w"), g("h"));
    }
    (0.0, 0.0, 0.0, 0.0)
}

// ---- embedding (CBOR) ------------------------------------------------------

#[derive(Deserialize)]
struct CborEmbedding {
    #[serde(default)]
    seq: Option<i64>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

/// Decode an embedding CBOR payload into an [`Embedding`]. Returns `None` if there
/// is no non-empty `vector`/`embedding` array.
pub fn decode_embedding(payload: &[u8]) -> Option<Embedding> {
    let e: CborEmbedding = ciborium::from_reader(payload).ok()?;
    let vector = e.vector.or(e.embedding)?;
    if vector.is_empty() {
        return None;
    }
    Some(Embedding { seq: e.seq, vector })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cbor(v: &ciborium::Value) -> Vec<u8> {
        let mut buf = Vec::new();
        ciborium::into_writer(v, &mut buf).unwrap();
        buf
    }

    #[test]
    fn classify_uses_encoding_and_topic() {
        assert_eq!(
            classify("a/cam_detect/detections", "application/json"),
            ChannelClass::Detections
        );
        assert_eq!(
            classify("a/cam/compressed", "application/cbor"),
            ChannelClass::CameraFrame
        );
        assert_eq!(
            classify("a/embedder/embeddings", "application/cbor"),
            ChannelClass::Embedding
        );
        assert_eq!(
            classify("a/raw", "application/octet-stream"),
            ChannelClass::Other
        );
    }

    #[test]
    fn decode_frame_extracts_metadata_not_pixels() {
        use ciborium::Value;
        let payload = cbor(&Value::Map(vec![
            (Value::Text("width".into()), Value::Integer(640.into())),
            (Value::Text("height".into()), Value::Integer(480.into())),
            (Value::Text("encoding".into()), Value::Text("jpeg".into())),
            (Value::Text("seq".into()), Value::Integer(7.into())),
            (
                Value::Text("data".into()),
                Value::Bytes(vec![1, 2, 3, 4, 5]),
            ),
        ]));
        let f = decode_frame(&payload).expect("frame");
        assert_eq!(f.width, 640);
        assert_eq!(f.height, 480);
        assert_eq!(f.format, "jpeg");
        assert_eq!(f.seq, Some(7));
        assert_eq!(f.byte_size, 5);
    }

    #[test]
    fn decode_frame_rejects_non_frame_cbor() {
        use ciborium::Value;
        let payload = cbor(&Value::Map(vec![(
            Value::Text("hello".into()),
            Value::Text("world".into()),
        )]));
        assert!(decode_frame(&payload).is_none());
    }

    #[test]
    fn decode_detections_array_bbox_and_aliases() {
        let json = br#"{"detections":[
            {"label":"person","confidence":0.84,"bbox":[10,20,30,40]},
            {"class":"bus","score":0.6,"bbox":{"x":1,"y":2,"w":3,"h":4}}
        ]}"#;
        let d = decode_detections(json).expect("detections");
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].label, "person");
        assert!((d[0].confidence - 0.84).abs() < 1e-6);
        assert_eq!((d[0].x, d[0].y, d[0].w, d[0].h), (10.0, 20.0, 30.0, 40.0));
        assert_eq!(d[1].label, "bus");
        assert_eq!((d[1].x, d[1].y, d[1].w, d[1].h), (1.0, 2.0, 3.0, 4.0));
    }

    #[test]
    fn decode_detections_empty_array_is_some_empty() {
        let d = decode_detections(br#"{"detections":[]}"#).expect("some");
        assert!(d.is_empty());
    }

    #[test]
    fn decode_detections_rejects_non_object() {
        assert!(decode_detections(br#"[1,2,3]"#).is_none());
    }

    #[test]
    fn decode_embedding_vector_and_alias() {
        use ciborium::Value;
        let payload = cbor(&Value::Map(vec![
            (Value::Text("seq".into()), Value::Integer(3.into())),
            (
                Value::Text("vector".into()),
                Value::Array(vec![
                    Value::Float(0.1),
                    Value::Float(0.2),
                    Value::Float(0.3),
                ]),
            ),
        ]));
        let e = decode_embedding(&payload).expect("embedding");
        assert_eq!(e.seq, Some(3));
        assert_eq!(e.vector.len(), 3);
    }

    #[test]
    fn decode_embedding_rejects_empty() {
        use ciborium::Value;
        let payload = cbor(&Value::Map(vec![(
            Value::Text("vector".into()),
            Value::Array(vec![]),
        )]));
        assert!(decode_embedding(&payload).is_none());
    }
}
