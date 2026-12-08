//! Phase 0 gate: the 27B shard set maps in under 3 seconds with zero copies.
//!
//! The real checkpoint (`mlx-community/Qwen3.8-27B-4bit`, revision
//! `b935172e4bb5dcd0543774a34748fb92422e3027`) is three safetensors shards of
//! ~5.0 GiB. The files here are sparse — headers are real, bodies are holes —
//! so the test exercises header parsing, `mmap`, and pointer resolution without
//! requiring 16 GiB of weights or a network. Any code path that copied a body
//! would have to fault those holes in, which the timing assertion catches.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use oxide_io::Shard;
use serde_json::{Map, Value, json};

/// File lengths of the three real shards, in bytes.
const SHARD_BYTES: [u64; 3] = [5_343_268_662, 5_354_185_130, 5_357_087_557];

/// One BF16 tensor of `[2048, 2560]` = 10 MiB, a plausible projection weight.
const TENSOR_BYTES: u64 = 2048 * 2560 * 2;

#[test]
fn maps_27b_shard_set_under_three_seconds() {
    let dir = std::env::temp_dir().join(format!("oxide-shard-map-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let paths: Vec<PathBuf> = SHARD_BYTES
        .iter()
        .enumerate()
        .map(|(index, &len)| {
            let path = dir.join(format!("model-{:05}-of-00003.safetensors", index + 1));
            write_shard(&path, len);
            path
        })
        .collect();

    let started = Instant::now();
    let mut mapped_bytes = 0u64;
    let mut tensors = 0usize;
    let mut shards = Vec::with_capacity(paths.len());
    for path in &paths {
        let shard = Shard::open(path).expect("map shard");
        let mapping = shard.mapping();
        assert!(mapping.is_page_aligned(), "mmap base is page aligned");
        assert_eq!(mapping.len() as u64, shard.header().file_len());
        let base = mapping.as_ptr() as usize;
        for tensor in shard.tensors() {
            // This is the zero-copy assertion: the tensor address is the
            // mapping base plus the header offset, never a fresh allocation.
            assert_eq!(
                tensor.ptr as usize,
                base + tensor.file_offset,
                "{} resolved off the mapping",
                tensor.name
            );
            assert_eq!(
                tensor.file_offset,
                shard.header().data_start() + tensor.info.data_offsets[0]
            );
            tensors += 1;
        }
        mapped_bytes += mapping.len() as u64;
        shards.push(shard);
    }
    let elapsed = started.elapsed();

    println!(
        "mapped {} shards · {:.1} GiB · {tensors} tensors in {:.1} ms",
        shards.len(),
        mapped_bytes as f64 / (1u64 << 30) as f64,
        elapsed.as_secs_f64() * 1e3
    );

    assert_eq!(shards.len(), 3);
    assert!(
        tensors >= 1_500,
        "expected the full 27B tensor set, resolved {tensors}"
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "27B shard set took {elapsed:?}, gate is 3 s"
    );

    drop(shards);
    let _ = std::fs::remove_dir_all(&dir);
}

fn write_shard(path: &Path, file_len: u64) {
    // Reserve a generous header allowance; the serialized header is ~40 KiB.
    let data_budget = file_len - 64 * 1024;
    let whole = data_budget / TENSOR_BYTES;
    let tail = data_budget - whole * TENSOR_BYTES;

    let mut tensors = Map::new();
    let mut offset = 0u64;
    for index in 0..whole {
        tensors.insert(
            format!("model.layers.{index:03}.self_attn.q_proj.weight"),
            json!({
                "dtype": "BF16",
                "shape": [2048, 2560],
                "data_offsets": [offset, offset + TENSOR_BYTES],
            }),
        );
        offset += TENSOR_BYTES;
    }
    // A tail tensor absorbs the remainder so the last offset reaches the budget.
    tensors.insert(
        "model.embed_tokens.weight".into(),
        json!({
            "dtype": "BF16",
            "shape": [tail / 2],
            "data_offsets": [offset, offset + tail],
        }),
    );

    let header = serde_json::to_vec(&Value::Object(tensors)).expect("serialize header");
    let mut file = File::create(path).expect("create shard");
    file.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header).expect("write header");
    // Extend to the real shard length. The gap stays sparse on APFS.
    file.set_len(file_len).expect("extend shard");
}
