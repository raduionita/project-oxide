//! GGUF header parsing and tensor data access.
//!
//! Headers are read without touching tensor data; tensor bodies are read only
//! when a caller asks for them. Dimensions are kept in GGUF order and exposed
//! as `cols = dims[0]` and `rows = product(dims[1..])`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use oxide_quant::GgmlType;

use crate::error::{IoError, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_HEADER_BYTES: u64 = 512 * 1024 * 1024;
const MAX_DIMS: usize = 8;
const MAX_ARRAY_DEPTH: usize = 4;

/// One metadata value from a GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// Unsigned integer or positive integer.
    Uint(u64),
    /// Signed integer.
    Int(i64),
    /// Floating point scalar.
    Float(f64),
    /// Boolean scalar.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Homogeneous or mixed array.
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// Integer value when the scalar is numeric.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(value) => Some(*value),
            Self::Int(value) => (*value >= 0).then_some(*value as u64),
            Self::Bool(value) => Some(u64::from(*value)),
            _ => None,
        }
    }

    /// Signed integer value when the scalar is numeric.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Uint(value) => i64::try_from(*value).ok(),
            Self::Int(value) => Some(*value),
            Self::Bool(value) => Some(i64::from(*value)),
            _ => None,
        }
    }

    /// Floating point scalar.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            Self::Uint(value) => Some(*value as f64),
            Self::Int(value) => Some(*value as f64),
            _ => None,
        }
    }

    /// String scalar.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Array elements.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }
}

/// One tensor record from a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensor {
    /// Tensor name as stored in the file.
    pub name: String,
    /// Raw GGUF dimensions, fastest dimension first.
    pub dims: Vec<u64>,
    /// Raw GGUF type id.
    pub type_id: u32,
    /// Decodable type when supported.
    pub kind: Option<GgmlType>,
    /// Byte offset from the file's tensor data start.
    pub offset: u64,
    /// Index in the opened file list.
    pub file: usize,
    /// Absolute file offset where the tensor bytes begin.
    pub data_offset: u64,
}

impl GgufTensor {
    /// Input width, the fastest dimension.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    /// Output rows, the product of all dimensions after the first.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.dims
            .iter()
            .skip(1)
            .fold(1u64, |acc, dim| acc.saturating_mul(*dim)) as usize
    }

    /// Total element count.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.dims
            .iter()
            .fold(1u64, |acc, dim| acc.saturating_mul(*dim)) as usize
    }

    /// Exact stored byte length when the type is supported.
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        let kind = self.kind?;
        let cols = self.cols();
        let row = kind.row_bytes(cols).ok()?;
        let rows = u64::try_from(self.rows()).ok()?;
        u64::try_from(row).ok()?.checked_mul(rows)
    }

    /// Type name when the type is supported, otherwise the numeric id.
    #[must_use]
    pub fn type_name(&self) -> String {
        self.kind.map_or_else(
            || format!("type {}", self.type_id),
            |kind| kind.name().to_string(),
        )
    }
}

/// Parsed GGUF header and tensor table.
#[derive(Debug)]
pub struct GgufFile {
    paths: Vec<PathBuf>,
    data_starts: Vec<u64>,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensor>,
    index: HashMap<String, usize>,
    version: u32,
}

impl GgufFile {
    /// Opens one GGUF file, a split group or a model directory holding GGUF files.
    ///
    /// # Errors
    /// Returns an error for malformed headers, missing split parts or an
    /// ambiguous set of model files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let paths = resolve_paths(path.as_ref())?;
        Self::open_files(&paths)
    }

    /// Opens an explicit ordered list of GGUF part files.
    ///
    /// # Errors
    /// Returns an error for malformed headers or inconsistent split metadata.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(IoError::Config("no GGUF file".into()));
        }
        let mut parts = Vec::with_capacity(paths.len());
        for path in paths {
            parts.push(parse_file(path)?);
        }
        let version = parts.first().map_or(3, |part| part.version);
        let mut metadata = HashMap::new();
        let mut tensors = Vec::new();
        let mut data_starts = Vec::with_capacity(paths.len());
        for (file, part) in parts.into_iter().enumerate() {
            data_starts.push(part.data_start);
            if metadata.is_empty() {
                metadata = part.metadata;
            }
            for mut tensor in part.tensors {
                tensor.file = file;
                tensor.data_offset = tensor.data_offset.saturating_add(0);
                tensors.push(tensor);
            }
        }
        let mut index = HashMap::with_capacity(tensors.len());
        for (position, tensor) in tensors.iter().enumerate() {
            if index.insert(tensor.name.clone(), position).is_some() {
                return Err(IoError::Config(format!(
                    "duplicate GGUF tensor `{}`",
                    tensor.name
                )));
            }
        }
        if let Some(count) = metadata.get("split.count").and_then(GgufValue::as_u64)
            && count as usize != paths.len()
        {
            return Err(IoError::Config(format!(
                "split GGUF expects {count} parts, found {}",
                paths.len()
            )));
        }
        if let Some(count) = metadata
            .get("split.tensors.count")
            .and_then(GgufValue::as_u64)
            && count as usize != tensors.len()
        {
            return Err(IoError::Config(format!(
                "split GGUF expects {count} tensors, found {}",
                tensors.len()
            )));
        }
        Ok(Self {
            paths: paths.to_vec(),
            data_starts,
            metadata,
            tensors,
            index,
            version,
        })
    }

    /// Parser ABI version.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Files that make up this model.
    #[must_use]
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// All tensor records.
    #[must_use]
    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }

    /// Metadata scalar or array by key.
    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Unsigned metadata scalar.
    #[must_use]
    pub fn uint(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    /// Floating metadata scalar.
    #[must_use]
    pub fn float(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(GgufValue::as_f64)
    }

    /// String metadata scalar.
    #[must_use]
    pub fn string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    /// Array metadata.
    #[must_use]
    pub fn array(&self, key: &str) -> Option<&[GgufValue]> {
        self.metadata.get(key).and_then(GgufValue::as_array)
    }

    /// Tensor by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.index
            .get(name)
            .map(|position| &self.tensors[*position])
    }

    /// Tensor by name or a typed missing-tensor error.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] when the tensor is absent.
    pub fn require(&self, name: &str) -> Result<&GgufTensor> {
        self.tensor(name)
            .ok_or_else(|| IoError::Config(format!("missing GGUF tensor `{name}`")))
    }

    /// Reads the complete bytes of one tensor.
    ///
    /// # Errors
    /// Returns an error for unsupported types, short files or I/O failures.
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>> {
        let tensor = self.require(name)?;
        let len = tensor.byte_len().ok_or_else(|| {
            IoError::Config(format!(
                "tensor `{name}` has unsupported type {}",
                tensor.type_id
            ))
        })? as usize;
        self.read_range(tensor.file, tensor.data_offset, len)
    }

    /// Reads a byte range from one opened file.
    ///
    /// # Errors
    /// Returns an error when the range exceeds the file or the read fails.
    pub fn read_range(&self, file: usize, offset: u64, len: usize) -> Result<Vec<u8>> {
        let path = self
            .paths
            .get(file)
            .ok_or_else(|| IoError::Config(format!("GGUF file index {file} out of range")))?;
        let file_len = std::fs::metadata(path)
            .map_err(|e| IoError::io(path, e))?
            .len();
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| IoError::Config("GGUF tensor range overflow".into()))?;
        if end > file_len {
            return Err(IoError::Config(format!(
                "GGUF tensor range {offset}..{end} exceeds {} bytes in {}",
                file_len,
                path.display()
            )));
        }
        let mut bytes = vec![0u8; len];
        let handle = File::open(path).map_err(|e| IoError::io(path, e))?;
        use std::os::unix::fs::FileExt;
        handle
            .read_exact_at(&mut bytes, offset)
            .map_err(|e| IoError::io(path, e))?;
        Ok(bytes)
    }

    /// Reads one row from a tensor without copying the whole tensor.
    ///
    /// # Errors
    /// Returns an error for unsupported types, a partial row or I/O failures.
    pub fn read_row(&self, tensor: &GgufTensor, row: usize) -> Result<Vec<u8>> {
        let kind = tensor.kind.ok_or_else(|| {
            IoError::Config(format!(
                "tensor `{}` has unsupported type {}",
                tensor.name, tensor.type_id
            ))
        })?;
        let row_bytes = kind
            .row_bytes(tensor.cols())
            .map_err(|error| IoError::Config(format!("tensor `{}`: {error}", tensor.name)))?;
        if row >= tensor.rows() {
            return Err(IoError::Config(format!(
                "row {row} outside tensor `{}` of {} rows",
                tensor.name,
                tensor.rows()
            )));
        }
        let offset = tensor.data_offset + (row * row_bytes) as u64;
        self.read_range(tensor.file, offset, row_bytes)
    }

    /// Data start of a file after header alignment.
    #[must_use]
    pub fn data_start(&self, file: usize) -> Option<u64> {
        self.data_starts.get(file).copied()
    }
}

/// Whether a path is a GGUF file or a directory holding one or more GGUF targets.
#[must_use]
pub fn is_gguf_path(path: &Path) -> bool {
    if path.is_file() {
        return path.extension().is_some_and(|ext| ext == "gguf");
    }
    if !path.is_dir() {
        return false;
    }
    if !gguf_candidates(path).is_empty() {
        return true;
    }
    std::fs::read_dir(path).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let child = entry.path();
            child.is_dir() && !gguf_candidates(&child).is_empty()
        })
    })
}

fn gguf_candidates(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut candidates = Vec::new();
    for entry in entries.flatten() {
        let candidate = entry.path();
        let Some(name) = candidate.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if candidate.is_file() && name.ends_with(".gguf") && !companion(name) {
            candidates.push(candidate);
        }
    }
    candidates.sort();
    candidates
}

fn resolve_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(find_split(path));
    }
    if !path.is_dir() {
        return Err(IoError::NotFound(path.to_path_buf()));
    }
    let direct = gguf_candidates(path);
    let search = if direct.is_empty() {
        let variants: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| IoError::io(path, e))?
            .flatten()
            .map(|entry| entry.path())
            .filter(|child| child.is_dir() && !gguf_candidates(child).is_empty())
            .collect();
        match variants.as_slice() {
            [] => return Err(IoError::NotFound(path.to_path_buf())),
            [only] => only.clone(),
            many => {
                let names: Vec<String> = many
                    .iter()
                    .filter_map(|variant| variant.file_name())
                    .map(|name| name.to_string_lossy().into_owned())
                    .collect();
                return Err(IoError::Config(format!(
                    "{} holds several GGUF variants: {}; select a variant directory or file",
                    path.display(),
                    names.join(", ")
                )));
            }
        }
    } else {
        path.to_path_buf()
    };
    let candidates = gguf_candidates(&search);
    let mut groups: HashMap<String, Vec<(u32, u32, PathBuf)>> = HashMap::new();
    let mut whole = Vec::new();
    for candidate in candidates {
        if let Some((prefix, index, total)) = split_name(&candidate) {
            groups
                .entry(prefix)
                .or_default()
                .push((index, total, candidate));
        } else {
            whole.push(candidate);
        }
    }
    if whole.len() == 1 && groups.is_empty() {
        return Ok(find_split(&whole[0]));
    }
    if whole.is_empty() && groups.len() == 1 {
        let (_, mut parts) = groups.into_iter().next().unwrap_or_default();
        parts.sort_by_key(|(index, _, _)| *index);
        let total = parts[0].1;
        if parts.len() != total as usize {
            return Err(IoError::Config(format!(
                "split GGUF has {} of {total} parts",
                parts.len()
            )));
        }
        return Ok(parts.into_iter().map(|(_, _, path)| path).collect());
    }
    Err(IoError::Config(format!(
        "{} holds several GGUF targets; pass the file or split set explicitly",
        search.display()
    )))
}

fn companion(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("mmproj")
        || lower.contains("imatrix")
        || lower.contains("dflash")
        || lower.starts_with("mtp-")
        || lower.starts_with("draft")
}

fn split_name(path: &Path) -> Option<(String, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (before_total, total) = stem.rsplit_once("-of-")?;
    if total.len() != 5 {
        return None;
    }
    let marker = before_total.rfind('-')?;
    let index = &before_total[marker + 1..];
    if index.len() != 5 {
        return None;
    }
    let index = index.parse::<u32>().ok()?;
    let total = total.parse::<u32>().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some((before_total[..marker].to_string(), index, total))
}

fn find_split(path: &Path) -> Vec<PathBuf> {
    let Some((prefix, index, total)) = split_name(path) else {
        return vec![path.to_path_buf()];
    };
    let Some(parent) = path.parent() else {
        return vec![path.to_path_buf()];
    };
    let mut parts = Vec::with_capacity(total as usize);
    for part in 1..=total {
        let name = if part == index {
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_string()
        } else {
            format!("{prefix}-{part:05}-of-{total:05}.gguf")
        };
        let candidate = parent.join(name);
        if !candidate.is_file() {
            return vec![path.to_path_buf()];
        }
        parts.push(candidate);
    }
    parts
}

struct Part {
    version: u32,
    data_start: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensor>,
}

struct HeaderReader {
    reader: BufReader<File>,
    position: u64,
    limit: u64,
}

impl HeaderReader {
    fn new(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| IoError::io(path, e))?;
        let limit = file.metadata().map_err(|e| IoError::io(path, e))?.len();
        Ok(Self {
            reader: BufReader::new(file),
            position: 0,
            limit,
        })
    }

    fn bytes(&mut self, len: usize, path: &Path) -> Result<Vec<u8>> {
        if len as u64 > self.limit.saturating_sub(self.position) {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("read of {len} bytes past end of file"),
            });
        }
        let mut bytes = vec![0u8; len];
        self.reader
            .read_exact(&mut bytes)
            .map_err(|e| IoError::io(path, e))?;
        self.position += len as u64;
        if self.position > MAX_HEADER_BYTES {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: "header exceeds 512 MiB limit".into(),
            });
        }
        Ok(bytes)
    }

    fn u8(&mut self, path: &Path) -> Result<u8> {
        Ok(self.bytes(1, path)?[0])
    }

    fn u16(&mut self, path: &Path) -> Result<u16> {
        let b = self.bytes(2, path)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self, path: &Path) -> Result<u32> {
        let b = self.bytes(4, path)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self, path: &Path) -> Result<u64> {
        let b = self.bytes(8, path)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i8(&mut self, path: &Path) -> Result<i8> {
        Ok(self.u8(path)? as i8)
    }

    fn i16(&mut self, path: &Path) -> Result<i16> {
        Ok(self.u16(path)? as i16)
    }

    fn i32(&mut self, path: &Path) -> Result<i32> {
        Ok(self.u32(path)? as i32)
    }

    fn i64(&mut self, path: &Path) -> Result<i64> {
        Ok(self.u64(path)? as i64)
    }

    fn f32(&mut self, path: &Path) -> Result<f32> {
        Ok(f32::from_bits(self.u32(path)?))
    }

    fn f64(&mut self, path: &Path) -> Result<f64> {
        Ok(f64::from_bits(self.u64(path)?))
    }

    fn string(&mut self, path: &Path) -> Result<String> {
        let len = self.u64(path)?;
        let len = usize::try_from(len).map_err(|_| IoError::Header {
            path: path.to_path_buf(),
            reason: "string length exceeds address space".into(),
        })?;
        if len > 64 * 1024 * 1024 {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("string length {len} exceeds 64 MiB limit"),
            });
        }
        let bytes = self.bytes(len, path)?;
        String::from_utf8(bytes).map_err(|_| IoError::Header {
            path: path.to_path_buf(),
            reason: "metadata string is not UTF-8".into(),
        })
    }

    fn value(&mut self, path: &Path, depth: usize) -> Result<GgufValue> {
        let kind = self.u32(path)?;
        Ok(match kind {
            0 => GgufValue::Uint(u64::from(self.u8(path)?)),
            1 => GgufValue::Int(i64::from(self.i8(path)?)),
            2 => GgufValue::Uint(u64::from(self.u16(path)?)),
            3 => GgufValue::Int(i64::from(self.i16(path)?)),
            4 => GgufValue::Uint(u64::from(self.u32(path)?)),
            5 => GgufValue::Int(i64::from(self.i32(path)?)),
            6 => GgufValue::Float(f64::from(self.f32(path)?)),
            7 => GgufValue::Bool(self.u8(path)? != 0),
            8 => GgufValue::String(self.string(path)?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(IoError::Header {
                        path: path.to_path_buf(),
                        reason: "metadata arrays nest too deeply".into(),
                    });
                }
                let item = self.u32(path)?;
                let count = self.u64(path)?;
                if count > self.limit.saturating_sub(self.position) {
                    return Err(IoError::Header {
                        path: path.to_path_buf(),
                        reason: format!("metadata array count {count} exceeds file"),
                    });
                }
                if count > 300_000_000 {
                    return Err(IoError::Header {
                        path: path.to_path_buf(),
                        reason: format!("metadata array count {count} exceeds limit"),
                    });
                }
                let mut values = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    values.push(self.typed_value(item, path, depth + 1)?);
                }
                GgufValue::Array(values)
            }
            10 => GgufValue::Uint(self.u64(path)?),
            11 => GgufValue::Int(self.i64(path)?),
            12 => GgufValue::Float(self.f64(path)?),
            other => {
                return Err(IoError::Header {
                    path: path.to_path_buf(),
                    reason: format!("unknown metadata value type {other}"),
                });
            }
        })
    }

    fn typed_value(&mut self, kind: u32, path: &Path, depth: usize) -> Result<GgufValue> {
        // Reuse the scalar decoder by feeding it the already-read type id is
        // awkward, so arrays are decoded here with the same tags.
        Ok(match kind {
            0 => GgufValue::Uint(u64::from(self.u8(path)?)),
            1 => GgufValue::Int(i64::from(self.i8(path)?)),
            2 => GgufValue::Uint(u64::from(self.u16(path)?)),
            3 => GgufValue::Int(i64::from(self.i16(path)?)),
            4 => GgufValue::Uint(u64::from(self.u32(path)?)),
            5 => GgufValue::Int(i64::from(self.i32(path)?)),
            6 => GgufValue::Float(f64::from(self.f32(path)?)),
            7 => GgufValue::Bool(self.u8(path)? != 0),
            8 => GgufValue::String(self.string(path)?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(IoError::Header {
                        path: path.to_path_buf(),
                        reason: "metadata arrays nest too deeply".into(),
                    });
                }
                let item = self.u32(path)?;
                let count = self.u64(path)?;
                if count > 300_000_000 {
                    return Err(IoError::Header {
                        path: path.to_path_buf(),
                        reason: format!("metadata array count {count} exceeds limit"),
                    });
                }
                let mut values = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    values.push(self.typed_value(item, path, depth + 1)?);
                }
                GgufValue::Array(values)
            }
            10 => GgufValue::Uint(self.u64(path)?),
            11 => GgufValue::Int(self.i64(path)?),
            12 => GgufValue::Float(self.f64(path)?),
            other => {
                return Err(IoError::Header {
                    path: path.to_path_buf(),
                    reason: format!("unknown metadata value type {other}"),
                });
            }
        })
    }
}

fn parse_file(path: &Path) -> Result<Part> {
    let mut reader = HeaderReader::new(path)?;
    let magic = reader.bytes(4, path)?;
    if magic.as_slice() != GGUF_MAGIC {
        return Err(IoError::Header {
            path: path.to_path_buf(),
            reason: "not a GGUF file".into(),
        });
    }
    let version = reader.u32(path)?;
    if !(2..=3).contains(&version) {
        return Err(IoError::Header {
            path: path.to_path_buf(),
            reason: format!("unsupported GGUF version {version}"),
        });
    }
    let tensor_count = reader.u64(path)?;
    let meta_count = reader.u64(path)?;
    if tensor_count > 10_000_000 || meta_count > 10_000_000 {
        return Err(IoError::Header {
            path: path.to_path_buf(),
            reason: "header count exceeds limit".into(),
        });
    }
    let mut metadata = HashMap::with_capacity(meta_count as usize);
    for _ in 0..meta_count {
        let key = reader.string(path)?;
        let value = reader.value(path, 0)?;
        metadata.insert(key, value);
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufValue::as_u64)
        .unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(IoError::Header {
            path: path.to_path_buf(),
            reason: format!("invalid GGUF alignment {alignment}"),
        });
    }
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = reader.string(path)?;
        let n_dims = reader.u32(path)? as usize;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("tensor `{name}` has invalid dimension count {n_dims}"),
            });
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let dim = reader.u64(path)?;
            if dim == 0 {
                return Err(IoError::Header {
                    path: path.to_path_buf(),
                    reason: format!("tensor `{name}` has a zero dimension"),
                });
            }
            dims.push(dim);
        }
        let type_id = reader.u32(path)?;
        let offset = reader.u64(path)?;
        tensors.push(GgufTensor {
            name,
            dims,
            type_id,
            kind: GgmlType::from_id(type_id),
            offset,
            file: 0,
            data_offset: offset,
        });
    }
    let data_start = reader.position().div_ceil(alignment) * alignment;
    if data_start > reader.limit {
        return Err(IoError::Header {
            path: path.to_path_buf(),
            reason: "tensor data starts past end of file".into(),
        });
    }
    for tensor in &mut tensors {
        let Some(len) = tensor.byte_len() else {
            continue;
        };
        let start = data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| IoError::Header {
                path: path.to_path_buf(),
                reason: format!("tensor `{}` offset overflow", tensor.name),
            })?;
        let end = start.checked_add(len).ok_or_else(|| IoError::Header {
            path: path.to_path_buf(),
            reason: format!("tensor `{}` length overflow", tensor.name),
        })?;
        if end > reader.limit {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!(
                    "tensor `{}` range ends at {end}, past file size {}",
                    tensor.name, reader.limit
                ),
            });
        }
        tensor.data_offset = start;
    }
    // Unsupported tensors still need a usable absolute offset for diagnostics.
    for tensor in &mut tensors {
        if tensor.kind.is_none() {
            tensor.data_offset = data_start.saturating_add(tensor.offset);
        }
    }
    Ok(Part {
        version,
        data_start,
        metadata,
        tensors,
    })
}

trait Position {
    fn position(&self) -> u64;
}

impl Position for HeaderReader {
    fn position(&self) -> u64 {
        self.position
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn synthetic() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensors
        out.extend_from_slice(&2u64.to_le_bytes()); // metadata
        write_string(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut out, "qwen4exp");
        write_string(&mut out, "test.flag");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&7u32.to_le_bytes());
        write_string(&mut out, "test.weight");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_header_and_tensor() {
        let dir = std::env::temp_dir().join(format!("oxide-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        std::fs::write(&path, synthetic()).unwrap();
        let file = GgufFile::open(&path).unwrap();
        assert_eq!(file.string("general.architecture"), Some("qwen4exp"));
        let tensor = file.require("test.weight").unwrap();
        assert_eq!(tensor.cols(), 4);
        assert_eq!(tensor.rows(), 1);
        assert_eq!(tensor.kind, Some(GgmlType::F32));
        let bytes = file.read_tensor("test.weight").unwrap();
        assert_eq!(bytes.len(), 16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = std::env::temp_dir().join(format!("oxide-gguf-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.gguf");
        std::fs::write(&path, b"NOPE").unwrap();
        assert!(GgufFile::open(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
