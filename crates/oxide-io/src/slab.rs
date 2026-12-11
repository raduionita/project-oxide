//! Repacked slab manifests.
//!
//! A slab is one file holding a model's weights in the order the engine binds
//! them, with a manifest at the front. Only the manifest has to be trusted: if it
//! parses and every tensor stays inside the payload, the slab is usable; if it
//! does not, the slab is rebuilt instead of being partly read. That rule is what
//! makes a torn write safe, because a half-written slab cannot describe itself.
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
//! The manifest carries `format_version`. A version this build cannot read is
//! refused by name, and so is a capability section that claims to be written but
//! has no reader here. Limits are deliberately small: a manifest over 64 MiB is
//! refused, a tensor that points outside the payload is refused, and a checksum
//! that does not match the tensor bytes is refused. Each of those is a fuzz target.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read as _, Write as _};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{IoError, Result};

/// Leading bytes of every slab file.
pub const MAGIC: &[u8; 8] = b"OXSLAB01";

/// Manifest version this build writes and reads.
pub const FORMAT_VERSION: u32 = 1;

/// Largest manifest the reader will allocate for.
pub const MAX_MANIFEST: usize = 64 << 20;

/// Alignment of one expert record, so a cold read is one `pread`.
pub const RECORD_ALIGN: u64 = 16 << 10;

/// Capability sections this build knows how to read.
const KNOWN_CAPABILITIES: [&str; 2] = ["apple9", "apple10"];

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

/// Numeric payload of one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabDType {
    /// IEEE half.
    F16,
    /// Brain float.
    Bf16,
    /// IEEE single.
    F32,
    /// Packed quant words.
    U32,
    /// Raw bytes, usually packed scales or a byte table.
    U8,
    /// Signed bytes, for an integer tier.
    I8,
}

impl SlabDType {
    /// Spelling used in the manifest.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::U32 => "u32",
            Self::U8 => "u8",
            Self::I8 => "i8",
        }
    }

    /// Reads a spelling, `None` when unknown.
    #[must_use]
    pub fn from_wire(text: &str) -> Option<Self> {
        match text {
            "f16" => Some(Self::F16),
            "bf16" => Some(Self::Bf16),
            "f32" => Some(Self::F32),
            "u32" => Some(Self::U32),
            "u8" => Some(Self::U8),
            "i8" => Some(Self::I8),
            _ => None,
        }
    }
}

/// How the quant words are packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packing {
    /// The MLX affine word layout, shared by 2, 4 and 8 bits.
    MlxWord,
    /// The 6-bit layout this engine defines.
    OxideSixBit,
}

impl Packing {
    /// Spelling used in the manifest.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MlxWord => "mlx-word",
            Self::OxideSixBit => "oxide-6bit",
        }
    }

    /// Reads a spelling, `None` when unknown.
    #[must_use]
    pub fn from_wire(text: &str) -> Option<Self> {
        match text {
            "mlx-word" => Some(Self::MlxWord),
            "oxide-6bit" => Some(Self::OxideSixBit),
            _ => None,
        }
    }

    /// The only packing that can carry `bits`.
    #[must_use]
    pub const fn for_bits(bits: u8) -> Self {
        if bits == 6 {
            Self::OxideSixBit
        } else {
            Self::MlxWord
        }
    }
}

/// Quantization of one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quant {
    /// Bits per weight.
    pub bits: u8,
    /// Elements sharing one scale and bias pair.
    pub group_size: u32,
    /// Word layout.
    pub packing: Packing,
}

impl Quant {
    /// Checks the tier and that the packing matches it.
    ///
    /// # Errors
    /// Returns the field-level reason the tier cannot exist.
    pub fn validate(self, name: &str) -> Result<()> {
        if !matches!(self.bits, 2 | 4 | 6 | 8) {
            return Err(header(format!(
                "tensor {name}: bits {} is not a slab tier, use 2, 4, 6 or 8",
                self.bits
            )));
        }
        // The 6-bit packing spends 5 values per word, so its group is a multiple of 5.
        if self.group_size == 0 {
            return Err(header(format!(
                "tensor {name}: group_size 0 is not a group"
            )));
        }
        let group_ok = match self.packing {
            Packing::MlxWord => self.group_size.is_power_of_two(),
            Packing::OxideSixBit => self.group_size % 5 == 0,
        };
        if !group_ok {
            return Err(header(format!(
                "tensor {name}: group_size {} does not fit packing {}",
                self.group_size,
                self.packing.as_str()
            )));
        }
        let expected = Packing::for_bits(self.bits);
        if self.packing != expected {
            return Err(header(format!(
                "tensor {name}: bits {} needs packing {}, got {}",
                self.bits,
                expected.as_str(),
                self.packing.as_str()
            )));
        }
        Ok(())
    }
}

/// Where a tensor lives at run time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Residency {
    /// Mapped for the whole session.
    #[default]
    Resident,
    /// Cached on the host, moved to a GPU slot on demand.
    Streamed,
    /// Dropped under pressure and reloaded from the slab.
    Spillable,
    /// Read per use and never cached resident, PLE rows for example.
    StreamOnly,
}

impl Residency {
    /// Spelling used in the manifest.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streamed => "streamed",
            Self::Spillable => "spillable",
            Self::StreamOnly => "stream-only",
        }
    }

    /// Reads a spelling, `None` when unknown.
    #[must_use]
    pub fn from_wire(text: &str) -> Option<Self> {
        match text {
            "resident" => Some(Self::Resident),
            "streamed" => Some(Self::Streamed),
            "spillable" => Some(Self::Spillable),
            "stream-only" => Some(Self::StreamOnly),
            _ => None,
        }
    }
}

/// One section of the payload written for a device family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    /// Layout name, for example `row-major` or `tiled-16x16`.
    pub layout: String,
    /// Dtypes the section carries.
    pub dtypes: Vec<String>,
    /// Whether the bytes exist yet.
    pub written: bool,
}

/// One tensor's place in the payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlabTensor {
    /// Tensor name, as the checkpoint spells it.
    pub name: String,
    /// Byte offset from the start of the payload.
    pub offset: u64,
    /// Byte length.
    pub len: u64,
    /// [`checksum`] of the tensor bytes.
    pub checksum: u64,
    /// Numeric payload.
    pub dtype: SlabDType,
    /// Quantization, absent for a 16-bit tensor.
    pub quant: Option<Quant>,
    /// Run-time home.
    pub residency: Residency,
    /// Expert slot this record belongs to, `None` for dense weights.
    pub slot: Option<u16>,
}

impl SlabTensor {
    /// End offset, or `None` on overflow.
    #[must_use]
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }
}

/// One streamed expert, contiguous in the payload so a cold read is one `pread`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertRecord {
    /// Layer that owns the expert.
    pub layer: u16,
    /// Expert index inside the layer.
    pub expert: u16,
    /// Start of the record, page aligned.
    pub offset: u64,
    /// Bytes from the first tensor's start to the last tensor's end.
    pub len: u64,
    /// [`checksum`] of the whole record.
    pub checksum: u64,
}

impl ExpertRecord {
    /// End offset, or `None` on overflow.
    #[must_use]
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }

    /// Whether a tensor span fits entirely inside this record.
    #[must_use]
    fn holds(&self, tensor: &SlabTensor) -> bool {
        let Some(end) = tensor.end() else {
            return false;
        };
        let Some(record_end) = self.end() else {
            return false;
        };
        self.offset <= tensor.offset && end <= record_end
    }
}

/// The manifest of one slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlabIndex {
    /// Manifest version.
    pub format_version: u32,
    /// Model label, recorded for the operator and never keyed.
    pub model: String,
    /// Structure digest the pack was built from, empty when unknown.
    pub structure: String,
    /// Payload length in bytes.
    pub data_bytes: u64,
    /// Bits per residency tier, for example `hot` 4 and `cold` 2.
    pub slot_bits: BTreeMap<String, u8>,
    /// Payload sections by device family.
    pub capabilities: BTreeMap<String, Capability>,
    /// Tensors, in pack order.
    pub tensors: Vec<SlabTensor>,
    /// One contiguous record per streamed expert, empty for dense packs.
    pub experts: Vec<ExpertRecord>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    format_version: u32,
    model: String,
    #[serde(default)]
    structure: String,
    data_bytes: u64,
    #[serde(default)]
    slot_bits: BTreeMap<String, u8>,
    #[serde(default)]
    capabilities: BTreeMap<String, WireCapability>,
    tensors: Vec<WireTensor>,
    #[serde(default)]
    experts: Vec<WireExpert>,
}

#[derive(Serialize, Deserialize)]
struct WireCapability {
    layout: String,
    #[serde(default)]
    dtypes: Vec<String>,
    #[serde(default)]
    written: bool,
}

#[derive(Serialize, Deserialize)]
struct WireTensor {
    name: String,
    offset: u64,
    len: u64,
    checksum: u64,
    dtype: String,
    #[serde(default)]
    quant: Option<WireQuant>,
    #[serde(default)]
    residency: String,
    #[serde(default)]
    slot: Option<u16>,
}

#[derive(Serialize, Deserialize)]
struct WireQuant {
    bits: u8,
    group_size: u32,
    packing: String,
}

#[derive(Serialize, Deserialize)]
struct WireExpert {
    layer: u16,
    expert: u16,
    offset: u64,
    len: u64,
    checksum: u64,
}

/// Random-access reader over a slab payload, without loading the whole file.
#[derive(Debug)]
pub struct SlabReader {
    file: File,
    path: PathBuf,
    /// Byte offset where the payload begins.
    start: u64,
    /// Payload length in bytes.
    len: u64,
}

impl SlabReader {
    /// Opens a slab file and positions the reader at its payload.
    ///
    /// # Errors
    /// Returns [`IoError`] for a missing file, a bad magic, or a manifest that
    /// does not fit inside the file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|error| IoError::io(path, error))?;
        let file_len = file
            .metadata()
            .map_err(|error| IoError::io(path, error))?
            .len();
        let mut prefix = [0u8; 12];
        file.read_exact_at(&mut prefix, 0)
            .map_err(|error| IoError::io(path, error))?;
        if &prefix[..8] != MAGIC {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: "bad slab magic".to_string(),
            });
        }
        let manifest_len = u64::from(u32::from_le_bytes([
            prefix[8], prefix[9], prefix[10], prefix[11],
        ]));
        if manifest_len > MAX_MANIFEST as u64 {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("manifest length {manifest_len} exceeds {MAX_MANIFEST}"),
            });
        }
        let start = 12 + manifest_len;
        if start > file_len {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!("manifest ends at {start}, file is {file_len} bytes"),
            });
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            start,
            len: file_len - start,
        })
    }

    /// Payload length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the payload is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads an exact span of the payload.
    ///
    /// # Errors
    /// Returns [`IoError::Header`] when the span leaves the payload, or
    /// [`IoError::Io`] when the read fails.
    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let end = offset.checked_add(len).ok_or_else(|| IoError::Header {
            path: self.path.clone(),
            reason: format!("read at {offset} overflows"),
        })?;
        if end > self.len {
            return Err(IoError::Header {
                path: self.path.clone(),
                reason: format!("read {offset}..{end} leaves a {} byte payload", self.len),
            });
        }
        let size = usize::try_from(len).map_err(|_| IoError::Header {
            path: self.path.clone(),
            reason: format!("read of {len} bytes does not fit memory"),
        })?;
        let mut bytes = vec![0u8; size];
        self.file
            .read_exact_at(&mut bytes, self.start + offset)
            .map_err(|error| IoError::io(&self.path, error))?;
        Ok(bytes)
    }

    /// Reads the whole payload once.
    ///
    /// # Errors
    /// Returns [`IoError`] when the payload is unreadable.
    pub fn read_all(&self) -> Result<Vec<u8>> {
        self.read(0, self.len)
    }
}

impl SlabIndex {
    ///
    /// This is the test and fuzz constructor: no dtype, no quant, resident.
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
                    dtype: SlabDType::U8,
                    quant: None,
                    residency: Residency::Resident,
                    slot: None,
                };
                offset += bytes.len() as u64;
                entry
            })
            .collect();
        Self {
            format_version: FORMAT_VERSION,
            model: model.into(),
            structure: String::new(),
            data_bytes: offset,
            slot_bits: BTreeMap::new(),
            capabilities: BTreeMap::new(),
            tensors: entries,
            experts: Vec::new(),
        }
    }

    /// An index with explicit entries; the caller owns the checksums.
    #[must_use]
    pub fn new(model: impl Into<String>, data_bytes: u64, tensors: Vec<SlabTensor>) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            model: model.into(),
            structure: String::new(),
            data_bytes,
            slot_bits: BTreeMap::new(),
            capabilities: BTreeMap::new(),
            tensors,
            experts: Vec::new(),
        }
    }

    /// Manifest bytes, without the magic and length word.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] if serialisation fails, which can only happen
    /// on a non-finite value and cannot occur for this type.
    pub fn manifest(&self) -> Result<Vec<u8>> {
        let manifest = Manifest {
            format_version: self.format_version,
            model: self.model.clone(),
            structure: self.structure.clone(),
            data_bytes: self.data_bytes,
            slot_bits: self.slot_bits.clone(),
            capabilities: self
                .capabilities
                .iter()
                .map(|(id, cap)| {
                    (
                        id.clone(),
                        WireCapability {
                            layout: cap.layout.clone(),
                            dtypes: cap.dtypes.clone(),
                            written: cap.written,
                        },
                    )
                })
                .collect(),
            tensors: self
                .tensors
                .iter()
                .map(|tensor| WireTensor {
                    name: tensor.name.clone(),
                    offset: tensor.offset,
                    len: tensor.len,
                    checksum: tensor.checksum,
                    dtype: tensor.dtype.as_str().to_string(),
                    quant: tensor.quant.map(|quant| WireQuant {
                        bits: quant.bits,
                        group_size: quant.group_size,
                        packing: quant.packing.as_str().to_string(),
                    }),
                    residency: tensor.residency.as_str().to_string(),
                    slot: tensor.slot,
                })
                .collect(),
            experts: self
                .experts
                .iter()
                .map(|record| WireExpert {
                    layer: record.layer,
                    expert: record.expert,
                    offset: record.offset,
                    len: record.len,
                    checksum: record.checksum,
                })
                .collect(),
        };
        serde_json::to_vec(&manifest)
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
    /// that does not decode, an unknown version, dtype, packing, residency or
    /// written section, a tensor outside the payload, a duplicate name, an
    /// overlapping record, a misaligned expert record, or a payload longer than
    /// the file.
    pub fn parse(blob: &[u8], file_len: u64) -> Result<Self> {
        if blob.len() < 12 {
            return Err(header(format!(
                "slab prefix is {} bytes, need 12",
                blob.len()
            )));
        }
        if &blob[..8] != MAGIC {
            return Err(header("bad slab magic"));
        }
        let len = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
        if len > MAX_MANIFEST {
            return Err(header(format!(
                "manifest length {len} exceeds {MAX_MANIFEST}"
            )));
        }
        let end = 12usize
            .checked_add(len)
            .ok_or_else(|| header("manifest length overflows"))?;
        if blob.len() < end {
            return Err(header(format!(
                "prefix holds {} bytes, manifest needs {end}",
                blob.len()
            )));
        }
        let manifest: Manifest =
            serde_json::from_slice(&blob[12..end]).map_err(|source| IoError::Json {
                path: Path::new("<slab>").to_path_buf(),
                source,
            })?;
        let index = Self::from_manifest(manifest)?;
        index.validate(end as u64, file_len)?;
        Ok(index)
    }

    /// Reads a slab and returns its index plus the payload bytes.
    ///
    /// # Errors
    /// Returns [`IoError`] when the file or its manifest is invalid.
    pub fn load(path: &Path) -> Result<(Self, Vec<u8>)> {
        let (index, reader) = Self::open(path)?;
        let payload = reader.read_all()?;
        Ok((index, payload))
    }

    /// Reads the index and opens a random-access payload reader.
    ///
    /// This is the runtime form: the manifest is small, the payload stays on
    /// disk until a tensor or expert slot is bound.
    ///
    /// # Errors
    /// Returns [`IoError`] when the file or its manifest is invalid.
    pub fn open(path: &Path) -> Result<(Self, SlabReader)> {
        let index = Self::read(path)?;
        let reader = SlabReader::open(path)?;
        if reader.len() < index.data_bytes {
            return Err(IoError::Header {
                path: path.to_path_buf(),
                reason: format!(
                    "manifest needs {} payload bytes, file holds {}",
                    index.data_bytes,
                    reader.len()
                ),
            });
        }
        Ok((index, reader))
    }

    /// Reads one tensor by name through the reader.
    ///
    /// # Errors
    /// Returns [`IoError`] when the name is unknown or the read fails.
    pub fn read_tensor(&self, reader: &SlabReader, name: &str) -> Result<Vec<u8>> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| header(format!("tensor {name} is not in the slab")))?;
        reader.read(tensor.offset, tensor.len)
    }

    /// Reads one expert record through the reader.
    ///
    /// # Errors
    /// Returns [`IoError`] when the record is unknown or the read fails.
    pub fn read_expert(&self, reader: &SlabReader, layer: u16, expert: u16) -> Result<Vec<u8>> {
        let record = self
            .experts
            .iter()
            .find(|record| record.layer == layer && record.expert == expert)
            .ok_or_else(|| {
                header(format!(
                    "expert record layer {layer} expert {expert} is absent"
                ))
            })?;
        reader.read(record.offset, record.len)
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

    // Turns the wire manifest into typed fields, naming whatever cannot be read.
    fn from_manifest(manifest: Manifest) -> Result<Self> {
        if manifest.format_version == 0 {
            return Err(header("manifest has no format_version"));
        }
        if manifest.format_version != FORMAT_VERSION {
            return Err(header(format!(
                "format_version {}, this build reads {FORMAT_VERSION}",
                manifest.format_version
            )));
        }
        let mut capabilities = BTreeMap::new();
        for (id, cap) in manifest.capabilities {
            // A reserved section without bytes is fine, a written one needs a reader.
            if cap.written && !KNOWN_CAPABILITIES.contains(&id.as_str()) {
                return Err(header(format!(
                    "capability section {id} is marked written but this build has no reader"
                )));
            }
            capabilities.insert(
                id,
                Capability {
                    layout: cap.layout,
                    dtypes: cap.dtypes,
                    written: cap.written,
                },
            );
        }
        let mut tensors = Vec::with_capacity(manifest.tensors.len());
        for wire in manifest.tensors {
            let dtype = SlabDType::from_wire(&wire.dtype).ok_or_else(|| {
                header(format!(
                    "tensor {}: unknown dtype {:?}",
                    wire.name, wire.dtype
                ))
            })?;
            let quant = match wire.quant {
                Some(quant) => {
                    let packing = Packing::from_wire(&quant.packing).ok_or_else(|| {
                        header(format!(
                            "tensor {}: unknown packing {:?}",
                            wire.name, quant.packing
                        ))
                    })?;
                    let quant = Quant {
                        bits: quant.bits,
                        group_size: quant.group_size,
                        packing,
                    };
                    quant.validate(&wire.name)?;
                    Some(quant)
                }
                None => None,
            };
            let residency = Residency::from_wire(&wire.residency).ok_or_else(|| {
                header(format!(
                    "tensor {}: unknown residency {:?}",
                    wire.name, wire.residency
                ))
            })?;
            tensors.push(SlabTensor {
                name: wire.name,
                offset: wire.offset,
                len: wire.len,
                checksum: wire.checksum,
                dtype,
                quant,
                residency,
                slot: wire.slot,
            });
        }
        let experts = manifest
            .experts
            .into_iter()
            .map(|wire| ExpertRecord {
                layer: wire.layer,
                expert: wire.expert,
                offset: wire.offset,
                len: wire.len,
                checksum: wire.checksum,
            })
            .collect();
        Ok(Self {
            format_version: manifest.format_version,
            model: manifest.model,
            structure: manifest.structure,
            data_bytes: manifest.data_bytes,
            slot_bits: manifest.slot_bits,
            capabilities,
            tensors,
            experts,
        })
    }

    fn validate(&self, header_len: u64, file_len: u64) -> Result<()> {
        if self.model.is_empty() {
            return Err(header("slab has no model name"));
        }
        let payload = file_len.saturating_sub(header_len);
        if self.data_bytes > payload {
            return Err(header(format!(
                "manifest claims {} payload bytes, file has {payload}",
                self.data_bytes
            )));
        }
        for (tier, bits) in &self.slot_bits {
            if !matches!(bits, 2 | 4 | 6 | 8) {
                return Err(header(format!(
                    "slot tier {tier}: bits {bits} is not 2, 4, 6 or 8"
                )));
            }
        }
        let mut names = BTreeSet::new();
        for tensor in &self.tensors {
            if tensor.name.is_empty() || !names.insert(tensor.name.as_str()) {
                return Err(header(format!(
                    "empty or duplicate tensor name {:?}",
                    tensor.name
                )));
            }
            match tensor.end() {
                Some(end) if end <= self.data_bytes => {}
                _ => {
                    return Err(header(format!(
                        "tensor {} spans {}..{}, payload is {} bytes",
                        tensor.name,
                        tensor.offset,
                        end_or_max(tensor),
                        self.data_bytes
                    )));
                }
            }
        }
        self.validate_no_overlap()?;
        self.validate_experts()?;
        Ok(())
    }

    // Expert records are page aligned containers, and every slotted tensor sits in one.
    fn validate_experts(&self) -> Result<()> {
        let mut keys = BTreeSet::new();
        for record in &self.experts {
            if !keys.insert((record.layer, record.expert)) {
                return Err(header(format!(
                    "duplicate expert record layer {} expert {}",
                    record.layer, record.expert
                )));
            }
            if record.offset % RECORD_ALIGN != 0 {
                return Err(header(format!(
                    "expert record layer {} expert {} starts at {}, not {RECORD_ALIGN}-byte aligned",
                    record.layer, record.expert, record.offset
                )));
            }
            let Some(end) = record.end() else {
                return Err(header(format!(
                    "expert record layer {} expert {} overflows",
                    record.layer, record.expert
                )));
            };
            if record.len == 0 || end > self.data_bytes {
                return Err(header(format!(
                    "expert record layer {} expert {} spans {}..{end}, payload is {} bytes",
                    record.layer, record.expert, record.offset, self.data_bytes
                )));
            }
        }
        let mut spans: Vec<(u64, u64)> = self
            .experts
            .iter()
            .filter_map(|record| record.end().map(|end| (record.offset, end)))
            .collect();
        spans.sort_unstable();
        // Two expert records must not share bytes.
        for pair in spans.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(header(format!("expert records overlap at {}", pair[1].0)));
            }
        }
        // A slotted tensor must belong to exactly one record of its layer.
        for tensor in &self.tensors {
            let Some(layer) = tensor.slot else {
                continue;
            };
            if self.experts.is_empty() {
                continue;
            }
            let holders = self
                .experts
                .iter()
                .filter(|record| record.layer == layer && record.holds(tensor))
                .count();
            if holders != 1 {
                return Err(header(format!(
                    "tensor {} is not inside exactly one expert record",
                    tensor.name
                )));
            }
        }
        Ok(())
    }

    // Records must not overlap, otherwise a read can alias another tensor.
    fn validate_no_overlap(&self) -> Result<()> {
        let mut spans: Vec<(u64, u64, &str)> = self
            .tensors
            .iter()
            .filter_map(|tensor| {
                tensor
                    .end()
                    .map(|end| (tensor.offset, end, tensor.name.as_str()))
            })
            .collect();
        spans.sort_unstable();
        for pair in spans.windows(2) {
            let (_, first_end, first) = pair[0];
            let (second_start, _, second) = pair[1];
            if second_start < first_end {
                return Err(header(format!(
                    "tensor {first} and {second} overlap at {second_start}"
                )));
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
            return Err(header(format!(
                "payload is {} bytes, manifest needs {}",
                payload.len(),
                self.data_bytes
            )));
        }
        for tensor in &self.tensors {
            let end = tensor
                .end()
                .ok_or_else(|| header(format!("tensor {} overflows", tensor.name)))?;
            let bytes = payload
                .get(tensor.offset as usize..end as usize)
                .ok_or_else(|| header(format!("tensor {} is outside the payload", tensor.name)))?;
            if checksum(bytes) != tensor.checksum {
                return Err(header(format!("tensor {} fails its checksum", tensor.name)));
            }
        }
        // Each expert record is checked as one span, not per tensor.
        for record in &self.experts {
            let end = record
                .end()
                .ok_or_else(|| header(format!("expert record {} overflows", record.expert)))?;
            let bytes = payload
                .get(record.offset as usize..end as usize)
                .ok_or_else(|| {
                    header(format!(
                        "expert record {} is outside the payload",
                        record.expert
                    ))
                })?;
            if checksum(bytes) != record.checksum {
                return Err(header(format!(
                    "expert record layer {} expert {} fails its checksum",
                    record.layer, record.expert
                )));
            }
        }
        Ok(())
    }

    /// Verifies every tensor and expert checksum through a payload reader.
    ///
    /// # Errors
    /// Returns [`IoError::Header`] when a span is outside the payload or a
    /// checksum does not match.
    pub fn verify_with(&self, reader: &SlabReader) -> Result<()> {
        if reader.len() < self.data_bytes {
            return Err(header(format!(
                "payload is {} bytes, manifest needs {}",
                reader.len(),
                self.data_bytes
            )));
        }
        // Tensor records are the unit the loader binds by name.
        for tensor in &self.tensors {
            let bytes = reader.read(tensor.offset, tensor.len)?;
            if checksum(&bytes) != tensor.checksum {
                return Err(header(format!("tensor {} fails its checksum", tensor.name)));
            }
        }
        // Expert records are checked as one span, not per tensor.
        for record in &self.experts {
            let bytes = reader.read(record.offset, record.len)?;
            if checksum(&bytes) != record.checksum {
                return Err(header(format!(
                    "expert record layer {} expert {} fails its checksum",
                    record.layer, record.expert
                )));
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

fn header(reason: impl Into<String>) -> IoError {
    IoError::Header {
        path: Path::new("<slab>").to_path_buf(),
        reason: reason.into(),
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

    fn quantised() -> SlabIndex {
        let tensor = SlabTensor {
            name: "model.layers.0.mlp.down_proj.weight".to_string(),
            offset: 0,
            len: 32,
            checksum: checksum(&[7u8; 32]),
            dtype: SlabDType::U32,
            quant: Some(Quant {
                bits: 4,
                group_size: 128,
                packing: Packing::MlxWord,
            }),
            residency: Residency::Resident,
            slot: None,
        };
        let mut index = SlabIndex::new("qwen3-0.6b", 32, vec![tensor]);
        index.structure = "a9d4c1".to_string();
        index.slot_bits.insert("hot".to_string(), 4);
        index.slot_bits.insert("cold".to_string(), 2);
        index.capabilities.insert(
            "apple9".to_string(),
            Capability {
                layout: "row-major".to_string(),
                dtypes: vec!["f16".to_string(), "bf16".to_string()],
                written: true,
            },
        );
        index.capabilities.insert(
            "apple10".to_string(),
            Capability {
                layout: "tiled-16x16".to_string(),
                dtypes: vec!["bf16".to_string()],
                written: false,
            },
        );
        index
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
    fn a_flipped_payload_byte_fails_verification() {
        let (tensors, mut payload) = sample();
        let index = SlabIndex::from_payload("tiny", &tensors);
        payload[0] ^= 1;
        let error = index.verify(&payload).expect_err("refused");
        assert!(format!("{error}").contains("checksum"), "{error}");
    }

    #[test]
    fn typed_fields_survive_a_round_trip() {
        let index = quantised();
        let header = index.encode().expect("encode");
        let parsed = SlabIndex::parse(&header, header.len() as u64 + 32).expect("parse");
        assert_eq!(parsed.format_version, FORMAT_VERSION);
        assert_eq!(parsed.structure, "a9d4c1");
        assert_eq!(parsed.slot_bits["cold"], 2);
        assert!(!parsed.capabilities["apple10"].written);
        let tensor = parsed
            .tensor("model.layers.0.mlp.down_proj.weight")
            .expect("t");
        assert_eq!(tensor.dtype, SlabDType::U32);
        assert_eq!(tensor.quant.expect("quant").group_size, 128);
        parsed.verify(&[7u8; 32]).expect("verify");
    }

    #[test]
    fn a_manifest_from_the_future_is_refused_by_name() {
        let mut index = quantised();
        index.format_version = FORMAT_VERSION + 1;
        let future = index.encode().expect("encode");
        let error = SlabIndex::parse(&future, future.len() as u64 + 32).expect_err("refused");
        assert!(format!("{error}").contains("format_version 2"), "{error}");
    }

    #[test]
    fn unknown_written_sections_and_tiers_are_refused() {
        let mut index = quantised();
        index.capabilities.insert(
            "future".to_string(),
            Capability {
                layout: "unknown".to_string(),
                dtypes: Vec::new(),
                written: true,
            },
        );
        let header = index.encode().expect("encode");
        let error = SlabIndex::parse(&header, header.len() as u64 + 32).expect_err("refused");
        assert!(format!("{error}").contains("future"), "{error}");

        // A reserved section with no bytes is allowed, so a later pack loads here.
        index
            .capabilities
            .get_mut("future")
            .expect("future")
            .written = false;
        let header = index.encode().expect("encode");
        SlabIndex::parse(&header, header.len() as u64 + 32).expect("reserved section loads");
    }

    #[test]
    fn a_bad_tier_names_the_tensor() {
        let mut index = quantised();
        index.tensors[0].quant = Some(Quant {
            bits: 4,
            group_size: 60,
            packing: Packing::OxideSixBit,
        });
        let header = index.encode().expect("encode");
        let error = SlabIndex::parse(&header, header.len() as u64 + 32).expect_err("refused");
        let text = format!("{error}");
        assert!(text.contains("down_proj"), "{text}");
        assert!(text.contains("mlx-word"), "{text}");
    }

    fn expert_tensor(name: &str, offset: u64, len: u64) -> SlabTensor {
        SlabTensor {
            name: name.to_string(),
            offset,
            len,
            checksum: 0,
            dtype: SlabDType::U32,
            quant: Some(Quant {
                bits: 4,
                group_size: 64,
                packing: Packing::MlxWord,
            }),
            residency: Residency::Streamed,
            slot: Some(0),
        }
    }

    #[test]
    fn expert_records_hold_their_tensors() {
        let mut index = SlabIndex::new(
            "tiny",
            RECORD_ALIGN,
            vec![
                expert_tensor("experts.0.gate", 8, 16),
                expert_tensor("experts.0.up", 32, 16),
            ],
        );
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 0,
            offset: 0,
            len: 64,
            checksum: 0,
        });
        let header = index.encode().expect("encode");
        let parsed = SlabIndex::parse(&header, header.len() as u64 + RECORD_ALIGN)
            .expect("one record holds both tensors");
        assert_eq!(parsed.experts.len(), 1);
    }

    #[test]
    fn an_expert_record_must_start_on_a_page() {
        let mut index = SlabIndex::new(
            "tiny",
            RECORD_ALIGN,
            vec![expert_tensor("experts.0", 8, 16)],
        );
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 0,
            offset: 8,
            len: 32,
            checksum: 0,
        });
        let header = index.encode().expect("encode");
        let error =
            SlabIndex::parse(&header, header.len() as u64 + RECORD_ALIGN).expect_err("misaligned");
        assert!(format!("{error}").contains("aligned"), "{error}");
    }

    #[test]
    fn a_tensor_outside_its_expert_record_is_refused() {
        let mut index = SlabIndex::new(
            "tiny",
            2 * RECORD_ALIGN,
            vec![expert_tensor("experts.0", RECORD_ALIGN, 16)],
        );
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 0,
            offset: 0,
            len: 64,
            checksum: 0,
        });
        let header = index.encode().expect("encode");
        let error =
            SlabIndex::parse(&header, header.len() as u64 + 2 * RECORD_ALIGN).expect_err("outside");
        assert!(format!("{error}").contains("expert record"), "{error}");
    }

    #[test]
    fn expert_records_must_not_overlap() {
        let mut index = SlabIndex::new(
            "tiny",
            2 * RECORD_ALIGN,
            vec![expert_tensor("experts.0", 0, 16)],
        );
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 0,
            offset: 0,
            len: RECORD_ALIGN + 8,
            checksum: 0,
        });
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 1,
            offset: RECORD_ALIGN,
            len: 16,
            checksum: 0,
        });
        let header = index.encode().expect("encode");
        let error =
            SlabIndex::parse(&header, header.len() as u64 + 2 * RECORD_ALIGN).expect_err("overlap");
        assert!(format!("{error}").contains("overlap"), "{error}");
    }

    #[test]
    fn an_expert_checksum_covers_the_whole_record() {
        let payload = vec![7u8; 64];
        let mut tensor = expert_tensor("experts.0", 0, 64);
        tensor.checksum = checksum(&payload);
        let mut index = SlabIndex::new("tiny", 64, vec![tensor]);
        index.experts.push(ExpertRecord {
            layer: 0,
            expert: 0,
            offset: 0,
            len: 64,
            checksum: checksum(&payload),
        });
        index.verify(&payload).expect("record matches");
        index.experts[0].checksum ^= 1;
        let error = index.verify(&payload).expect_err("record differs");
        assert!(format!("{error}").contains("expert record"), "{error}");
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
            dtype: SlabDType::U8,
            quant: None,
            residency: Residency::Resident,
            slot: None,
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
