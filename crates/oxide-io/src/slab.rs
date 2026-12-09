//! Repacked slab manifests.
//!
//! A slab is a single file holding a model's weights in the order the engine
//! binds them, with a manifest at the front. Only the manifest has to be trusted:
//! if it parses and every tensor stays inside the payload, the slab is usable; if
//! it does not, the slab is rebuilt instead of being partially read. That rule is
//! what makes a torn write safe — a half-written slab cannot describe itself.
//!
//! Layout, little-endian:
//!
//! ```text
//! magic  8 bytes  "OXSLAB01"
//! len    u32      manifest length in bytes
//! json   len      manifest
//! data   ..       tensor payload
//! ```
//!
//! Limits are deliberately small: a manifest over 64 MiB is refused, a tensor
//! that points outside the payload is refused, and a checksum that does not match
//! the tensor bytes is refused. Each of those is a fuzz target.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read as _, Write as _};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{IoError, Result};

/// Leading bytes of every slab file.
pub const MAGIC: &[u8; 8] = b"OXSLAB01";

/// Largest manifest the reader will allocate for.
pub const MAX_MANIFEST: usize = 64 << 20;

/// FNV-1a over tensor bytes, the checksum stored in the manifest.
#[must_use]
pub fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// One tensor's place in the payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabTensor {
    /// Tensor name, as the checkpoint spells it.
    pub name: String,
    /// Byte offset from the start of the payload.
    pub offset: u64,
    /// Byte length.
    pub len: u64,
    /// [`checksum`] of the tensor bytes.
    pub checksum: u64,
}

impl SlabTensor {
    /// End offset, or `None` on overflow.
    #[must_use]
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }
}

/// The manifest of one slab.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SlabIndex {
    /// Model name the slab was packed from.
    pub model: String,
    /// Payload length in bytes.
    pub data_bytes: u64,
    /// Tensors, in pack order.
    pub tensors: Vec<SlabTensor>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    model: String,
    data_bytes: u64,
    tensors: Vec<SlabTensor>,
}

impl SlabIndex {
    /// An index over a payload, with checksums taken from `tensors`.
    #[must_use]
    pub fn from_payload(model: impl Into<String>, tensors: &[(&str, &[u8])]) -> Self {
        let mut offset = 0u64;
        let entries = tensors
            .iter()
            .map(|(name, bytes)| {
                let entry = SlabTensor {
                    name: (*name).to_string(),
                    offset,
                    len: bytes.len() as u64,
                    checksum: checksum(bytes),
                };
                offset += bytes.len() as u64;
                entry
            })
            .collect();
        Self {
            model: model.into(),
            data_bytes: offset,
            tensors: entries,
        }
    }

    /// An index with explicit entries; the caller owns the checksums.
    #[must_use]
    pub fn new(model: impl Into<String>, data_bytes: u64, tensors: Vec<SlabTensor>) -> Self {
        Self {
            model: model.into(),
            data_bytes,
            tensors,
        }
    }

    /// Manifest bytes, without the magic and length word.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] if serialisation fails, which can only happen
    /// on a non-finite value and cannot occur for this type.
    pub fn manifest(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(&Manifest {
            model: self.model.clone(),
            data_bytes: self.data_bytes,
            tensors: self.tensors.clone(),
        })
        .map_err(|error| IoError::Config(format!("slab manifest: {error}")))
    }

    /// The full prefix: magic, length, manifest.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] when the manifest does not serialise.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let manifest = self.manifest()?;
        let len = u32::try_from(manifest.len())
            .map_err(|_| IoError::Config("slab manifest exceeds 4 GiB".to_string()))?;
        let mut out = Vec::with_capacity(12 + manifest.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&manifest);
        Ok(out)
    }

    /// Parses a manifest prefix.
    ///
    /// `blob` may be the whole file or only its prefix; `file_len` is the length
    /// of the file the manifest describes, and catches a truncated download.
    ///
    /// # Errors
    /// Returns [`IoError::Header`] for a bad magic, an implausible length, JSON
    /// that does not decode, a tensor outside the payload, a duplicate name, or a
    /// payload longer than the file.
    pub fn parse(blob: &[u8], file_len: u64) -> Result<Self> {
        if blob.len() < 12 {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!("slab prefix is {} bytes, need 12", blob.len()),
            });
        }
        if &blob[..8] != MAGIC {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: "bad slab magic".to_string(),
            });
        }
        let len = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
        if len > MAX_MANIFEST {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!("manifest length {len} exceeds {MAX_MANIFEST}"),
            });
        }
        let end = 12usize.checked_add(len).ok_or_else(|| IoError::Header {
            path: Path::new("<slab>").to_path_buf(),
            reason: "manifest length overflows".to_string(),
        })?;
        if blob.len() < end {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!("prefix holds {} bytes, manifest needs {end}", blob.len()),
            });
        }
        let manifest: Manifest =
            serde_json::from_slice(&blob[12..end]).map_err(|source| IoError::Json {
                path: Path::new("<slab>").to_path_buf(),
                source,
            })?;
        let index = Self {
            model: manifest.model,
            data_bytes: manifest.data_bytes,
            tensors: manifest.tensors,
        };
        index.validate(end as u64, file_len)?;
        Ok(index)
    }

    /// Reads the manifest prefix of a slab file.
    ///
    /// # Errors
    /// Returns [`IoError`] when the file cannot be read or the manifest is invalid.
    pub fn read(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(|error| IoError::io(path, error))?;
        let file_len = file
            .metadata()
            .map_err(|error| IoError::io(path, error))?
            .len();
        let mut prefix = vec![0u8; 12];
        file.read_exact(&mut prefix)
            .map_err(|error| IoError::io(path, error))?;
        if &prefix[..8] != MAGIC {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: "bad slab magic".to_string(),
            });
        }
        let len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
        if len > MAX_MANIFEST {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("manifest length {len} exceeds {MAX_MANIFEST}"),
            });
        }
        let mut blob = prefix;
        blob.resize(12 + len, 0);
        file.read_exact(&mut blob[12..])
            .map_err(|error| IoError::io(path, error))?;
        match Self::parse(&blob, file_len) {
            Ok(index) => Ok(index),
            Err(IoError::Header { reason, .. }) => Err(IoError::Header {
                path: path.to_path_buf(),
                reason,
            }),
            Err(other) => Err(other),
        }
    }

    /// Writes `header + payload` atomically.
    ///
    /// The temporary file is renamed only after both parts are on disk, so a
    /// crash leaves either the old slab or no slab, never half of a new one.
    ///
    /// # Errors
    /// Returns [`IoError`] on a failed write, a mismatched payload length, or a
    /// failed rename.
    pub fn write(&self, path: &Path, payload: &[u8]) -> Result<()> {
        if payload.len() as u64 != self.data_bytes {
            return Err(IoError::Config(format!(
                "slab manifest describes {} payload bytes, {} supplied",
                self.data_bytes,
                payload.len()
            )));
        }
        let header = self.encode()?;
        let tmp = path.with_extension("slab.tmp");
        {
            let mut file = File::create(&tmp).map_err(|error| IoError::io(&tmp, error))?;
            file.write_all(&header)
                .map_err(|error| IoError::io(&tmp, error))?;
            file.write_all(payload)
                .map_err(|error| IoError::io(&tmp, error))?;
            file.sync_all().map_err(|error| IoError::io(&tmp, error))?;
        }
        fs::rename(&tmp, path).map_err(|error| IoError::io(path, error))?;
        Ok(())
    }

    fn validate(&self, header_len: u64, file_len: u64) -> Result<()> {
        if self.model.is_empty() {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: "slab has no model name".to_string(),
            });
        }
        let payload = file_len.saturating_sub(header_len);
        if self.data_bytes > payload {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!(
                    "manifest claims {} payload bytes, file has {payload}",
                    self.data_bytes
                ),
            });
        }
        let mut names = BTreeSet::new();
        for tensor in &self.tensors {
            if tensor.name.is_empty() || !names.insert(tensor.name.as_str()) {
                return Err(IoError::Header {
                    path: Path::new("<slab>").to_path_buf(),
                    reason: format!("empty or duplicate tensor name {:?}", tensor.name),
                });
            }
            match tensor.end() {
                Some(end) if end <= self.data_bytes => {}
                _ => {
                    return Err(IoError::Header {
                        path: Path::new("<slab>").to_path_buf(),
                        reason: format!(
                            "tensor {} spans {}..{}, payload is {} bytes",
                            tensor.name,
                            tensor.offset,
                            end_or_max(tensor),
                            self.data_bytes
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Checks every tensor's checksum against `payload`.
    ///
    /// # Errors
    /// Returns [`IoError::Header`] when a tensor is out of range or a checksum
    /// does not match the bytes.
    pub fn verify(&self, payload: &[u8]) -> Result<()> {
        if (payload.len() as u64) < self.data_bytes {
            return Err(IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!(
                    "payload is {} bytes, manifest needs {}",
                    payload.len(),
                    self.data_bytes
                ),
            });
        }
        for tensor in &self.tensors {
            let end = tensor.end().ok_or_else(|| IoError::Header {
                path: Path::new("<slab>").to_path_buf(),
                reason: format!("tensor {} overflows", tensor.name),
            })?;
            let bytes = payload
                .get(tensor.offset as usize..end as usize)
                .ok_or_else(|| IoError::Header {
                    path: Path::new("<slab>").to_path_buf(),
                    reason: format!("tensor {} is outside the payload", tensor.name),
                })?;
            if checksum(bytes) != tensor.checksum {
                return Err(IoError::Header {
                    path: Path::new("<slab>").to_path_buf(),
                    reason: format!("tensor {} fails its checksum", tensor.name),
                });
            }
        }
        Ok(())
    }

    /// Looks a tensor up by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&SlabTensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }
}

fn end_or_max(tensor: &SlabTensor) -> u64 {
    tensor.end().unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ([(&'static str, &'static [u8]); 2], Vec<u8>) {
        let tensors = [
            ("a.weight", &b"0123456789"[..]),
            ("b.weight", &b"abcdef"[..]),
        ];
        let payload: Vec<u8> = tensors
            .iter()
            .flat_map(|(_, bytes)| bytes.iter().copied())
            .collect();
        (tensors, payload)
    }

    #[test]
    fn a_slab_round_trips_and_verifies() {
        let (tensors, payload) = sample();
        let index = SlabIndex::from_payload("tiny", &tensors);
        assert_eq!(index.data_bytes, 16);
        let header = index.encode().expect("encode");
        let parsed = SlabIndex::parse(&header, header.len() as u64 + 16).expect("parse");
        assert_eq!(parsed, index);
        parsed.verify(&payload).expect("verify");
        assert_eq!(parsed.tensor("b.weight").expect("b").offset, 10);
        assert!(parsed.tensor("missing").is_none());
    }

    #[test]
    fn a_slab_written_to_disk_reads_back() {
        let (tensors, payload) = sample();
        let index = SlabIndex::from_payload("tiny", &tensors);
        let dir = std::env::temp_dir().join(format!("oxide-slab-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("model.slab");
        index.write(&path, &payload).expect("write");
        let read = SlabIndex::read(&path).expect("read");
        assert_eq!(read, index);
        let raw = fs::read(&path).expect("raw");
        read.verify(&raw[read.encode().expect("header").len()..])
            .expect("verify");
        // A second write replaces the first atomically and leaves no temporary.
        index.write(&path, &payload).expect("rewrite");
        assert!(!path.with_extension("slab.tmp").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn truncated_and_garbage_prefixes_are_refused() {
        let (tensors, payload) = sample();
        let index = SlabIndex::from_payload("tiny", &tensors);
        let header = index.encode().expect("encode");
        for cut in [0, 4, 11, 12, header.len() - 1] {
            assert!(SlabIndex::parse(&header[..cut], 1000).is_err(), "cut {cut}");
        }
        let mut garbage = header.clone();
        garbage[0] = b'X';
        assert!(SlabIndex::parse(&garbage, 1000).is_err());
        // A length word past the prefix is refused before allocating.
        let mut huge = header.clone();
        huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(SlabIndex::parse(&huge, 1000).is_err());
        let _ = payload;
    }

    #[test]
    fn tensors_outside_the_payload_are_refused() {
        let (tensors, payload) = sample();
        let mut index = SlabIndex::from_payload("tiny", &tensors);
        let header = {
            let header = index.encode().expect("encode");
            SlabIndex::parse(&header, header.len() as u64 + 16).expect("parse")
        };
        index.tensors[0].offset = 10;
        index.tensors[0].len = 10;
        let bad = index.encode().expect("encode");
        assert!(SlabIndex::parse(&bad, bad.len() as u64 + 16).is_err());
        assert!(header.verify(&payload[..8]).is_err());
        // A checksum that does not describe the bytes is refused.
        index.tensors[0].offset = 0;
        index.tensors[0].len = 10;
        index.tensors[0].checksum ^= 1;
        let bad = index.encode().expect("encode");
        let parsed = SlabIndex::parse(&bad, bad.len() as u64 + 16).expect("structurally fine");
        assert!(parsed.verify(&payload).is_err());
    }

    #[test]
    fn duplicate_names_and_bad_lengths_are_refused() {
        let tensor = SlabTensor {
            name: "same".to_string(),
            offset: 0,
            len: 4,
            checksum: 0,
        };
        let index = SlabIndex::new("tiny", 8, vec![tensor.clone(), tensor]);
        let blob = index.encode().expect("encode");
        assert!(SlabIndex::parse(&blob, blob.len() as u64 + 8).is_err());

        let index = SlabIndex::new("", 0, Vec::new());
        let blob = index.encode().expect("encode");
        assert!(SlabIndex::parse(&blob, blob.len() as u64).is_err());

        let index = SlabIndex::new("tiny", 1 << 20, Vec::new());
        let blob = index.encode().expect("encode");
        // The file is shorter than the claim.
        assert!(SlabIndex::parse(&blob, blob.len() as u64).is_err());
    }
}
