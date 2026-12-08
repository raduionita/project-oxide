//! Checkpoint index: one mapping per shard, tensors as offset views.
//!
//! Invariant 1 of the engine is "one `MTLBuffer` per safetensors shard; tensors
//! are offset views". This module is where that starts: every `*.safetensors`
//! file in a checkpoint is mapped exactly once, and every tensor name resolves
//! to `(shard, offset, dtype, shape)`. Nothing here copies weight bytes, and
//! nothing here knows about Metal: the engine turns these views into buffers.
//!
//! Indexing is also the cheapest possible integrity check — duplicate tensor
//! names, shapes that disagree with their stored byte length, and headers with
//! offsets outside the file are all rejected before a single token is scored.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use oxide_tensor::DType;

use crate::error::{IoError, Result};
use crate::safetensors::{Shard, TensorRef};

/// Where one tensor lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    /// Full tensor name, e.g. `model.layers.3.mlp.down_proj.weight`.
    pub name: String,
    /// Index into [`ModelIndex::shards`].
    pub shard: usize,
    /// Stored dtype.
    pub dtype: DType,
    /// Logical shape.
    pub shape: Vec<usize>,
    /// Stored byte length (may be smaller than `dtype × numel` for packed
    /// quantization scales, which the quant plan interprets later).
    pub byte_len: usize,
}

impl TensorEntry {
    /// Number of logical elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the stored bytes match the dtype and shape exactly.
    #[must_use]
    pub fn is_dense(&self) -> bool {
        self.dtype.bytes_for(self.numel()) == self.byte_len
    }
}

/// A checkpoint opened as a shard table plus a tensor directory.
pub struct ModelIndex {
    dir: PathBuf,
    shards: Vec<Shard>,
    tensors: BTreeMap<String, TensorEntry>,
}

impl std::fmt::Debug for ModelIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelIndex")
            .field("dir", &self.dir)
            .field("shards", &self.shards.len())
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl ModelIndex {
    /// Opens a model directory (or a single shard) and indexes every tensor.
    ///
    /// A config-only directory yields an empty index rather than an error: the
    /// fixtures in `tests/fixtures` are fingerprintable before weights exist,
    /// and `model plan` must keep working on them.
    ///
    /// # Errors
    /// Returns [`IoError`] when a shard cannot be opened, when two shards
    /// declare the same tensor name, or when a tensor's stored length
    /// contradicts its dtype and shape.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let dir = if path.is_file() {
            path.parent()
                .ok_or_else(|| IoError::NotFound(path.to_path_buf()))?
                .to_path_buf()
        } else {
            path.to_path_buf()
        };

        let mut shards = Vec::new();
        for shard_path in shard_paths(path)? {
            shards.push(Shard::open(shard_path)?);
        }

        let mut tensors: BTreeMap<String, TensorEntry> = BTreeMap::new();
        for (shard_index, shard) in shards.iter().enumerate() {
            for (name, info) in shard.header().tensors() {
                if let Some(existing) = tensors.get(name) {
                    return Err(IoError::Header {
                        path: shard.path().to_path_buf(),
                        reason: format!(
                            "tensor {name} is declared in both {} and {}",
                            shards[existing.shard].path().display(),
                            shard.path().display()
                        ),
                    });
                }
                let dtype = info.dtype()?;
                let shape = info.shape.clone();
                let byte_len = info.byte_len();
                if !info.is_consistent() && !is_packed(dtype, &shape, byte_len) {
                    return Err(IoError::Header {
                        path: shard.path().to_path_buf(),
                        reason: format!(
                            "tensor {name} stores {byte_len} bytes but {dtype:?}{shape:?} needs {}",
                            dtype.bytes_for(info.numel())
                        ),
                    });
                }
                tensors.insert(
                    name.clone(),
                    TensorEntry {
                        name: name.clone(),
                        shard: shard_index,
                        dtype,
                        shape,
                        byte_len,
                    },
                );
            }
        }

        Ok(Self {
            dir,
            shards,
            tensors,
        })
    }

    /// Directory the checkpoint lives in.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Mapped shards, in file-name order. One mapping per shard.
    #[must_use]
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Tensor directory.
    #[must_use]
    pub fn tensors(&self) -> &BTreeMap<String, TensorEntry> {
        &self.tensors
    }

    /// Tensor names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Looks up one tensor's metadata.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    /// Resolves a tensor to a pointer inside its shard mapping.
    #[must_use]
    pub fn tensor_ref(&self, name: &str) -> Option<TensorRef<'_>> {
        let entry = self.tensors.get(name)?;
        self.shards[entry.shard].tensor(name)
    }

    /// Sum of logical tensor bytes.
    #[must_use]
    pub fn data_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.byte_len as u64).sum()
    }

    /// Sum of mapped file lengths (what the ledger charges, page rounded).
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|shard| shard.mapping().aligned_len() as u64)
            .sum()
    }

    /// Whether the checkpoint holds no weights.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// One-line report for `model inspect` and loader logs.
    #[must_use]
    pub fn summary(&self) -> String {
        let dtypes: BTreeMap<String, usize> =
            self.tensors
                .values()
                .fold(BTreeMap::new(), |mut acc, entry| {
                    *acc.entry(entry.dtype.to_string()).or_insert(0) += 1;
                    acc
                });
        let types = dtypes
            .iter()
            .map(|(dtype, count)| format!("{count}×{dtype}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "{} shard(s) · {} tensor(s) · {} · mapped {}",
            self.shards.len(),
            self.tensors.len(),
            if types.is_empty() {
                "no weights".to_string()
            } else {
                types
            },
            crate::Bytes(self.mapped_bytes())
        )
    }
}

/// Packed quantization stores sub-byte weights plus scales, so the stored
/// length is legitimately smaller than `dtype × numel`. Accept those; the quant
/// plan (Update 0.3.0) is responsible for proving the layout.
fn is_packed(dtype: DType, shape: &[usize], byte_len: usize) -> bool {
    dtype == DType::U32
        && shape.len() == 2
        && shape[0] > 0
        && byte_len > 0
        && byte_len <= dtype.bytes_for(shape[0] * shape[1] / 8)
}

fn shard_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut shards = Vec::new();
    let entries = std::fs::read_dir(path).map_err(|error| IoError::io(path, error))?;
    for entry in entries {
        let entry = entry.map_err(|error| IoError::io(path, error))?;
        let candidate = entry.path();
        if candidate
            .extension()
            .is_some_and(|extension| extension == "safetensors")
        {
            shards.push(candidate);
        }
    }
    shards.sort();
    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "oxide-index-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(path: &Path, tensors: &[(&str, &str, Vec<usize>)]) {
        let mut offset = 0usize;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape) in tensors {
            let bytes = match *dtype {
                "F32" => 4,
                "BF16" => 2,
                _ => 1,
            } * shape.iter().product::<usize>();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let text = serde_json::Value::Object(header).to_string();
        let mut file = File::create(path).unwrap();
        file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.write_all(&vec![0u8; offset]).unwrap();
    }

    #[test]
    fn indexes_two_shards_without_copying() {
        let dir = temp_dir("two");
        write_shard(
            &dir.join("model-00001-of-00002.safetensors"),
            &[("model.embed_tokens.weight", "BF16", vec![4, 4])],
        );
        write_shard(
            &dir.join("model-00002-of-00002.safetensors"),
            &[("model.norm.weight", "F32", vec![4])],
        );
        let index = ModelIndex::open(&dir).unwrap();
        assert_eq!(index.shards().len(), 2);
        assert_eq!(index.tensors().len(), 2);
        assert_eq!(index.data_bytes(), 32 + 16);
        assert!(index.mapped_bytes() >= index.data_bytes());

        let embed = index.get("model.embed_tokens.weight").unwrap();
        assert_eq!(embed.shard, 0);
        assert_eq!(embed.dtype, DType::BF16);
        assert!(embed.is_dense());
        let resolved = index.tensor_ref("model.embed_tokens.weight").unwrap();
        assert_eq!(resolved.info.byte_len(), 32);

        let norm = index.get("model.norm.weight").unwrap();
        assert_eq!(norm.shard, 1);
        assert!(index.summary().contains("2 shard(s)"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let dir = temp_dir("dupe");
        write_shard(&dir.join("a.safetensors"), &[("shared", "F32", vec![2])]);
        write_shard(&dir.join("b.safetensors"), &[("shared", "F32", vec![2])]);
        let error = ModelIndex::open(&dir).unwrap_err();
        assert!(matches!(error, IoError::Header { .. }));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn inconsistent_shapes_are_rejected() {
        let dir = temp_dir("short");
        let path = dir.join("model.safetensors");
        // Claims 8 f32 values but stores 4 bytes.
        let header = serde_json::json!({
            "w": {"dtype": "F32", "shape": [8], "data_offsets": [0, 4]}
        })
        .to_string();
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&[0u8; 4]).unwrap();
        assert!(ModelIndex::open(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn config_only_directory_is_empty_not_an_error() {
        let dir = temp_dir("config-only");
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        let index = ModelIndex::open(&dir).unwrap();
        assert!(index.is_empty());
        assert_eq!(index.shards().len(), 0);
        assert!(index.summary().contains("no weights"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
