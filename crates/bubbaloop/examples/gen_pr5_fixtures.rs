//! Seal a few real recordings into `$HOME/.bubbaloop/recordings` so the LanceDB
//! ingest/query path can be exercised end-to-end through the real CLI.
//!
//! Run with a sandbox HOME so it never touches a real `~/.bubbaloop`:
//!   HOME=/tmp/pr5-demo cargo run --example gen_pr5_fixtures --features lancedb
//!
//! Each recording carries one camera frame, some detections, and one embedding
//! vector (distinct per recording so vector search has something to rank).

use bubbaloop::storage::ring_buffer::{seal_samples, McapWriteConfig, Sample};
use bubbaloop::storage::{recording_dir, RecordingMode, Selection};
use ciborium::value::Value as C;

fn cbor(v: &C) -> Vec<u8> {
    let mut buf = Vec::new();
    ciborium::into_writer(v, &mut buf).unwrap();
    buf
}

fn frame(seq: i64, t: u64) -> Sample {
    let data = cbor(&C::Map(vec![
        (C::Text("width".into()), C::Integer(640.into())),
        (C::Text("height".into()), C::Integer(480.into())),
        (C::Text("encoding".into()), C::Text("jpeg".into())),
        (C::Text("seq".into()), C::Integer(seq.into())),
        (
            C::Text("data".into()),
            C::Bytes(vec![0xff, 0xd8, 0xff, 0xd9]),
        ),
    ]));
    Sample {
        topic: "cam/compressed".into(),
        message_encoding: "cbor".into(),
        zenoh_encoding: "application/cbor".into(),
        schema_name: None,
        publish_time_ns: t,
        log_time_ns: t,
        data,
    }
}

fn detection(label: &str, conf: f32, t: u64) -> Sample {
    let data = format!(
        r#"{{"detections":[{{"label":"{label}","confidence":{conf},"bbox":[10,20,30,40]}}]}}"#
    )
    .into_bytes();
    Sample {
        topic: "cam_detect/detections".into(),
        message_encoding: "json".into(),
        zenoh_encoding: "application/json".into(),
        schema_name: None,
        publish_time_ns: t,
        log_time_ns: t,
        data,
    }
}

fn embedding(vec: &[f32], t: u64) -> Sample {
    let data = cbor(&C::Map(vec![
        (C::Text("seq".into()), C::Integer(0.into())),
        (
            C::Text("vector".into()),
            C::Array(vec.iter().map(|f| C::Float(*f as f64)).collect()),
        ),
    ]));
    Sample {
        topic: "embedder/embeddings".into(),
        message_encoding: "cbor".into(),
        zenoh_encoding: "application/cbor".into(),
        schema_name: None,
        publish_time_ns: t,
        log_time_ns: t,
        data,
    }
}

fn make(name: &str, samples: &[Sample]) {
    let dir = recording_dir(name).expect("recording dir");
    seal_samples(
        &dir,
        name,
        "demo-machine",
        RecordingMode::Streaming,
        None,
        Selection::default(),
        samples,
        &McapWriteConfig::default(),
        9_999,
    )
    .expect("seal");
    println!("sealed {name} -> {}", dir.display());
}

fn main() {
    // clip-lobby: a person; embedding on the "x" axis.
    make(
        "clip-lobby",
        &[
            frame(0, 1_000),
            detection("person", 0.91, 1_100),
            detection("person", 0.72, 4_100),
            embedding(&[1.0, 0.0, 0.0, 0.0], 1_000),
        ],
    );
    // clip-street: a car; embedding on the "y" axis.
    make(
        "clip-street",
        &[
            frame(0, 2_000),
            detection("car", 0.88, 2_100),
            embedding(&[0.0, 1.0, 0.0, 0.0], 2_000),
        ],
    );
    // clip-empty: only camera frames, no detections; embedding on the "z" axis.
    make(
        "clip-empty",
        &[
            frame(0, 3_000),
            frame(1, 3_100),
            embedding(&[0.0, 0.0, 1.0, 0.0], 3_000),
        ],
    );
    println!("done");
}
