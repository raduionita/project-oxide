//! Safetensors header parsing and zero-copy shard mapping.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use oxide_tensor::DType;
use serde::Deserialize;
use serde_json::Value;

use crate::error::{IoError, Result};

/// Upper bound on the JSON header size, matching the reference implementation.
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

const METADATA_KEY: &str = "__metadata__";

/// One tensor entry from a safetensors header.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

impl TensorInfo {
    /// Parsed dtype.
    ///
    /// # Errors
    /// Returns [`IoError::Dtype`] when the header names an unknown type.
    pub fn dtype(&self) -> Result<DType> {
        self.dtype
            .parse::<DType>()
            .map_err(|_| IoError::Dtype(self.dtype.clone()))
    }

    /// Number of elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Stored byte length.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }

    /// Whether the stored bytes agree with dtype × shape.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        self.dtype()
            .is_ok_and(|dt| dt.bytes_for(self.numel()) == self.byte_len())
    }
}

/// Parsed safetensors header (no weight data read).
#[derive(Debug, Clone, Default)]
pub struct SafetensorsHeader {
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
    /// Absolute byte offset where tensor data begins (8 + header length).
    data_start: usize,
    /// Total file length as observed when the header was read.
    file_len: u64,
}

impl SafetensorsHeader {
    /// Reads and validates the header of a safetensors file.
    ///
    /// Only the first `8 + header_len` bytes are read.
    ///
    /// # Errors
    /// Returns [`IoError`] on short reads, oversized headers, malformed JSON,
    /// or offsets that escape the file.
    pub fn read_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|e| IoError::io(path, e))?;
        let file_len = file.metadata().map_err(|e| IoError::io(path, e))?.len();

        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)
            .map_err(|e| IoError::io(path, e))?;
        let header_len = u64::from_le_bytes(len_bytes);

        if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len + 8 > file_len {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!(
                    "implausible header length {header_len} for file of {file_len} bytes"
                ),
            });
        }

        let mut buf = vec![0u8; header_len as usize];
        file.read_exact(&mut buf)
            .map_err(|e| IoError::io(path, e))?;

        Self::parse(&buf, file_len, path)
    }

    /// Parses a header blob (without the leading length word).
    ///
    /// # Errors
    /// Returns [`IoError`] on malformed JSON or out-of-range offsets.
    pub fn parse(blob: &[u8], file_len: u64, path: &Path) -> Result<Self> {
        let raw: BTreeMap<String, Value> =
            serde_json::from_slice(blob).map_err(|source| IoError::Json {
                path: path.to_path_buf(),
                source,
            })?;

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in raw {
            if name == METADATA_KEY {
                metadata = serde_json::from_value(value).map_err(|source| IoError::Json {
                    path: path.to_path_buf(),
                    source,
                })?;
                continue;
            }
            let info: TensorInfo =
                serde_json::from_value(value).map_err(|source| IoError::Json {
                    path: path.to_path_buf(),
                    source,
                })?;
            tensors.insert(name, info);
        }

        let data_start = 8 + blob.len();
        let data_len = file_len.saturating_sub(data_start as u64);
        for (name, info) in &tensors {
            if info.data_offsets[0] > info.data_offsets[1] {
                return Err(IoError::Header {
                    path: path.to_path_buf(),
                    reason: format!("tensor {name} has reversed data offsets"),
                });
            }
            if info.data_offsets[1] as u64 > data_len {
                return Err(IoError::Header {
                    path: path.to_path_buf(),
                    reason: format!(
                        "tensor {name} ends at {} but only {data_len} data bytes exist",
                        info.data_offsets[1]
                    ),
                });
            }
        }

        Ok(Self {
            tensors,
            metadata,
            data_start,
            file_len,
        })
    }

    /// Tensor table.
    #[must_use]
    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// Optional `__metadata__` map.
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Absolute offset of tensor data within the file.
    #[must_use]
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// Total file length.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Sum of all tensor byte lengths.
    #[must_use]
    pub fn total_data_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.byte_len() as u64).sum()
    }

    /// Looks up a tensor.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }
}

/// A read-only memory map, rounded up to a whole page.
pub struct MappedFile {
    map: Mmap,
    len: usize,
    aligned_len: usize,
}

impl std::fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedFile")
            .field("len", &self.len)
            .field("aligned_len", &self.aligned_len)
            .finish_non_exhaustive()
    }
}

impl MappedFile {
    /// Maps a file read-only. The mapping is page aligned, which is required for
    /// `newBufferWithBytesNoCopy`.
    ///
    /// # Errors
    /// Returns [`IoError`] when the file cannot be opened or mapped.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| IoError::io(path, e))?;
        let len = file.metadata().map_err(|e| IoError::io(path, e))?.len() as usize;

        // SAFETY: read-only mapping; no other handle writes the checkpoint while
        // it is mapped (HF cache is treated as immutable by this crate).
        let map =
            unsafe { MmapOptions::new().len(len).map(&file) }.map_err(|e| IoError::io(path, e))?;
        let aligned_len = len.div_ceil(page_size()) * page_size();
        Ok(Self {
            map,
            len,
            aligned_len,
        })
    }

    /// Base address of the mapping (page aligned).
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.map.as_ptr()
    }

    /// Asks the kernel to begin paging a mapped byte range in.
    pub fn advise_willneed(&self, start: usize, len: usize) {
        let page = page_size();
        let base = self.map.as_ptr() as usize;
        let limit = base + self.len;
        let from = (base.saturating_add(start)) & !(page - 1);
        let to = (base
            .saturating_add(start)
            .saturating_add(len)
            .saturating_add(page - 1)
            & !(page - 1))
            .min(limit);
        if to > from {
            // SAFETY: the range lies inside the read-only mapping.
            unsafe {
                libc_madvise(from as *mut std::ffi::c_void, to - from, 3);
            }
        }
    }

    /// Logical file length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length rounded up to a page boundary.
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.aligned_len
    }

    /// Read-only view of the bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.map
    }

    /// Whether the base address is page aligned (always true for mmap).
    #[must_use]
    pub fn is_page_aligned(&self) -> bool {
        self.as_ptr() as usize % page_size() == 0
    }
}

/// A tensor address inside a mapped shard.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a> {
    pub name: &'a str,
    pub info: &'a TensorInfo,
    /// Absolute byte offset within the mapped file.
    pub file_offset: usize,
    /// Pointer to the first element.
    pub ptr: *const u8,
}

impl<'a> TensorRef<'a> {
    /// Raw tensor bytes, as the header sized them.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        // SAFETY: header validation keeps the tensor inside the mapping.
        unsafe { std::slice::from_raw_parts(self.ptr, self.info.byte_len()) }
    }
}

// SAFETY: the mapping is read-only and immutable for its lifetime.
unsafe impl Send for TensorRef<'_> {}
unsafe impl Sync for TensorRef<'_> {}

/// A safetensors shard: header + mapping + tensor addressing.
#[derive(Debug)]
pub struct Shard {
    path: PathBuf,
    header: SafetensorsHeader,
    map: MappedFile,
}

impl Shard {
    /// Opens and maps a shard.
    ///
    /// # Errors
    /// Returns [`IoError`] if the header or mapping is invalid.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let header = SafetensorsHeader::read_from(&path)?;
        let map = MappedFile::open(&path)?;
        Ok(Self { path, header, map })
    }

    /// Shard path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Parsed header.
    #[must_use]
    pub fn header(&self) -> &SafetensorsHeader {
        &self.header
    }

    /// Mapping.
    #[must_use]
    pub fn mapping(&self) -> &MappedFile {
        &self.map
    }

    /// Resolves a tensor to a pointer within the mapping.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let (key, info) = self.header.tensors().get_key_value(name)?;
        let file_offset = self.header.data_start() + info.data_offsets[0];
        // SAFETY: the header was validated to keep data_offsets within the file,
        // and the mapping covers the whole file.
        let ptr = unsafe { self.map.as_ptr().add(file_offset) };
        Some(TensorRef {
            name: key.as_str(),
            info,
            file_offset,
            ptr,
        })
    }

    /// Iterates over all tensors with resolved pointers.
    pub fn tensors(&self) -> impl Iterator<Item = TensorRef<'_>> {
        self.header
            .tensors()
            .keys()
            .filter_map(move |name| self.tensor(name))
    }
}

/// Host page size in bytes (16 KiB on Apple Silicon).
#[must_use]
pub fn page_size() -> usize {
    // SAFETY: sysconf is always available; the value is a positive constant.
    let value = unsafe { libc_sysconf(29) }; // _SC_PAGESIZE
    if value <= 0 { 16_384 } else { value as usize }
}

unsafe extern "C" {
    #[link_name = "sysconf"]
    fn libc_sysconf(name: i32) -> i64;
    #[link_name = "madvise"]
    fn libc_madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_shard(dir: &Path) -> PathBuf {
        let header = serde_json::json!({
            "__metadata__": { "format": "pt" },
            "a": { "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8] },
            "b": { "dtype": "U32", "shape": [8], "data_offsets": [8, 12] }
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 12]);
        let path = dir.join("model.safetensors");
        let mut f = File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        path
    }

    #[test]
    fn parses_header_and_tensors() {
        let dir = std::env::temp_dir().join(format!("oxide-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_shard(&dir);
        let shard = Shard::open(&path).unwrap();

        assert_eq!(shard.header().tensors().len(), 2);
        assert_eq!(
            shard.header().metadata().get("format").map(String::as_str),
            Some("pt")
        );
        assert_eq!(shard.header().total_data_bytes(), 12);

        let a = shard.tensor("a").unwrap();
        assert_eq!(a.info.dtype, "BF16");
        assert_eq!(a.file_offset, shard.header().data_start());
        assert!(shard.mapping().is_page_aligned());

        assert!(shard.tensor("missing").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_offsets_past_end() {
        let blob = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,64]}}"#;
        let err = SafetensorsHeader::parse(blob, 16, Path::new("x")).unwrap_err();
        assert!(matches!(err, IoError::Header { .. }));
    }
}
