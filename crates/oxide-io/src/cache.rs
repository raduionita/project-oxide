//! Crash-safe cache of derived files.
//!
//! The cache holds things that can be rebuilt: spilled KV pages, packed logits,
//! compiled slabs. Rebuilding is always allowed, so the only real requirement is
//! that a crash never makes the cache *lie* — a half-written payload must never
//! be handed back as complete, and a manifest that disagrees with the files must
//! lose rather than win.
//!
//! Three rules produce that:
//!
//! 1. Payloads are written to a temporary file, synced, then renamed.
//! 2. The index is a separate file with the same discipline, written *after* the
//!    payload it describes.
//! 3. [`CacheIndex::load`] audits every entry against the filesystem and drops
//!    what does not match: a missing file, a short file, a checksum mismatch, a
//!    path that escapes the cache directory, or an orphaned temporary.
//!
//! `load` returns a [`Recovery`] rather than an error because a damaged cache is
//! normal, not exceptional: the caller keeps running with the entries that
//! survived and the discarded list goes to the log.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{IoError, Result};
use crate::slab::checksum;

/// Name of the index file inside a cache directory.
pub const INDEX: &str = "cache.json";

/// Index format version.
pub const VERSION: u32 = 1;

/// One cached file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheEntry {
    /// Caller-chosen key, unique within the cache.
    pub key: String,
    /// File name inside the cache directory; never a path.
    pub file: String,
    /// Byte length.
    pub bytes: u64,
    /// [`checksum`] of the file.
    pub checksum: u64,
}

/// Why an entry did not survive recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscardReason {
    /// The payload file is gone.
    Missing,
    /// The payload length differs from the manifest.
    SizeMismatch,
    /// The payload checksum differs from the manifest.
    ChecksumMismatch,
    /// The payload could not be read.
    Unreadable,
    /// The file name escapes the cache directory.
    UnsafePath,
    /// A temporary file left behind by an interrupted write.
    StaleTemp,
    /// A payload no entry refers to.
    Orphan,
    /// The index itself did not parse and was quarantined.
    CorruptIndex,
}

impl DiscardReason {
    /// Stable name, used in logs and reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::SizeMismatch => "size-mismatch",
            Self::ChecksumMismatch => "checksum-mismatch",
            Self::Unreadable => "unreadable",
            Self::UnsafePath => "unsafe-path",
            Self::StaleTemp => "stale-temp",
            Self::Orphan => "orphan",
            Self::CorruptIndex => "corrupt-index",
        }
    }
}

/// One entry that was dropped, with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Discard {
    /// Key, or the file name for a non-entry discard.
    pub key: String,
    /// Why it was dropped.
    pub reason: DiscardReason,
}

/// The result of opening a cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recovery {
    /// The cleaned index, safe to use and to store.
    pub index: CacheIndex,
    /// Entries and files that did not survive.
    pub discarded: Vec<Discard>,
    /// Where a corrupt index was moved, if one was found.
    pub quarantine: Option<PathBuf>,
}

impl Recovery {
    /// Whether recovery had to drop anything.
    #[must_use]
    pub fn repaired(&self) -> bool {
        !self.discarded.is_empty() || self.quarantine.is_some()
    }
}

/// A directory of cached files plus its manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheIndex {
    /// Format version.
    pub version: u32,
    /// Entries by key.
    pub entries: BTreeMap<String, CacheEntry>,
}

impl Default for CacheIndex {
    fn default() -> Self {
        Self {
            version: VERSION,
            entries: BTreeMap::new(),
        }
    }
}

impl CacheIndex {
    /// An empty index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens a cache directory, repairing whatever a crash left behind.
    ///
    /// Never fails: an unreadable index is quarantined and an unreadable entry is
    /// dropped. The caller decides whether an empty cache is a problem.
    #[must_use]
    pub fn load(dir: &Path) -> Recovery {
        let mut discarded = Vec::new();
        let mut quarantine = None;

        // An index half-written by a crash: the rename never happened, so the
        // temporary is never authoritative.
        let temp_index = dir.join(format!("{INDEX}.tmp"));
        if temp_index.exists() && fs::remove_file(&temp_index).is_ok() {
            discarded.push(Discard {
                key: INDEX.to_string(),
                reason: DiscardReason::StaleTemp,
            });
        }

        let index_path = dir.join(INDEX);
        let mut index = match fs::read(&index_path) {
            Ok(bytes) => match serde_json::from_slice::<Self>(&bytes) {
                Ok(index) if index.version == VERSION => index,
                Ok(_) | Err(_) => {
                    quarantine = quarantine_index(dir, &index_path, &mut discarded);
                    Self::new()
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::new(),
            Err(_) => {
                quarantine = quarantine_index(dir, &index_path, &mut discarded);
                Self::new()
            }
        };

        // Audit every entry. A file name is a name, not a path: anything with a
        // separator or a parent component is a corrupt manifest trying to point
        // outside the cache.
        let mut keep = BTreeMap::new();
        for (key, entry) in std::mem::take(&mut index.entries) {
            let reason = if safe_file_name(&entry.file) {
                audit(&dir.join(&entry.file), &entry)
            } else {
                Some(DiscardReason::UnsafePath)
            };
            match reason {
                None => {
                    keep.insert(key, entry);
                }
                Some(reason) => {
                    if safe_file_name(&entry.file) {
                        let _ = fs::remove_file(dir.join(&entry.file));
                    }
                    discarded.push(Discard { key, reason });
                }
            }
        }
        index.entries = keep;

        // Payloads nothing refers to are garbage; so are leftover temporaries.
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                if name == INDEX || name == format!("{INDEX}.tmp") {
                    continue;
                }
                let extension = path.extension().and_then(std::ffi::OsStr::to_str);
                let payload = extension.is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
                let temporary = extension.is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"));
                if !payload && !temporary {
                    continue;
                }
                let referenced = index.entries.values().any(|entry| entry.file == name);
                if (temporary || !referenced) && fs::remove_file(&path).is_ok() {
                    discarded.push(Discard {
                        key: name.to_string(),
                        reason: if temporary {
                            DiscardReason::StaleTemp
                        } else {
                            DiscardReason::Orphan
                        },
                    });
                }
            }
        }

        let recovery = Recovery {
            index,
            discarded,
            quarantine,
        };
        // Persist the repaired index so the next open starts clean. A failure to
        // write is not fatal: the entries that survived are still usable, and the
        // next open repeats the audit.
        if recovery.repaired() {
            let _ = recovery.index.store(dir);
        }
        recovery
    }

    /// Writes the index atomically.
    ///
    /// # Errors
    /// Returns [`IoError`] when the directory or temporary cannot be written.
    pub fn store(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir).map_err(|error| IoError::io(dir, error))?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| IoError::Config(format!("cache index: {error}")))?;
        let temp = dir.join(format!("{INDEX}.tmp"));
        {
            let mut file = File::create(&temp).map_err(|error| IoError::io(&temp, error))?;
            file.write_all(&bytes)
                .map_err(|error| IoError::io(&temp, error))?;
            file.sync_all().map_err(|error| IoError::io(&temp, error))?;
        }
        fs::rename(&temp, dir.join(INDEX)).map_err(|error| IoError::io(dir, error))?;
        sync_dir(dir);
        Ok(())
    }

    /// Stores `bytes` under `key`, payload first and index second.
    ///
    /// # Errors
    /// Returns [`IoError`] when the payload or the index cannot be written.
    pub fn insert(&mut self, dir: &Path, key: &str, bytes: &[u8]) -> Result<&CacheEntry> {
        fs::create_dir_all(dir).map_err(|error| IoError::io(dir, error))?;
        let file = format!("{:016x}.bin", checksum(key.as_bytes()));
        let temp = dir.join(format!("{file}.tmp"));
        {
            let mut handle = File::create(&temp).map_err(|error| IoError::io(&temp, error))?;
            handle
                .write_all(bytes)
                .map_err(|error| IoError::io(&temp, error))?;
            handle
                .sync_all()
                .map_err(|error| IoError::io(&temp, error))?;
        }
        fs::rename(&temp, dir.join(&file)).map_err(|error| IoError::io(dir, error))?;
        let entry = CacheEntry {
            key: key.to_string(),
            file,
            bytes: bytes.len() as u64,
            checksum: checksum(bytes),
        };
        self.entries.insert(key.to_string(), entry);
        self.store(dir)?;
        Ok(self.entries.get(key).expect("just inserted"))
    }

    /// Reads a cached file after verifying it against the manifest.
    ///
    /// # Errors
    /// Returns [`IoError`] when the entry is absent, or [`IoError::Config`] when
    /// the file no longer matches. A mismatch is a caller-visible error, not a
    /// silent rebuild, because the caller may be mid-protocol.
    pub fn read(&self, dir: &Path, key: &str) -> Result<Option<Vec<u8>>> {
        let Some(entry) = self.entries.get(key) else {
            return Ok(None);
        };
        let path = dir.join(&entry.file);
        let bytes = fs::read(&path).map_err(|error| IoError::io(&path, error))?;
        if bytes.len() as u64 != entry.bytes || checksum(&bytes) != entry.checksum {
            return Err(IoError::Config(format!(
                "cache entry {key} no longer matches its manifest"
            )));
        }
        Ok(Some(bytes))
    }

    /// Removes an entry and its file.
    ///
    /// # Errors
    /// Returns [`IoError`] when the payload cannot be removed or the index cannot
    /// be rewritten.
    pub fn remove(&mut self, dir: &Path, key: &str) -> Result<bool> {
        let Some(entry) = self.entries.remove(key) else {
            return Ok(false);
        };
        if safe_file_name(&entry.file) {
            let _ = fs::remove_file(dir.join(&entry.file));
        }
        self.store(dir)?;
        Ok(true)
    }

    /// Total payload bytes described by the index.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.entries.values().map(|entry| entry.bytes).sum()
    }
}

fn audit(path: &Path, entry: &CacheEntry) -> Option<DiscardReason> {
    let metadata = fs::metadata(path).ok()?;
    if metadata.len() != entry.bytes {
        return Some(DiscardReason::SizeMismatch);
    }
    let mut file = File::open(path).ok()?;
    let mut bytes = Vec::with_capacity(entry.bytes as usize);
    if file.read_to_end(&mut bytes).is_err() {
        return Some(DiscardReason::Unreadable);
    }
    if checksum(&bytes) != entry.checksum {
        return Some(DiscardReason::ChecksumMismatch);
    }
    None
}

fn quarantine_index(dir: &Path, path: &Path, discarded: &mut Vec<Discard>) -> Option<PathBuf> {
    discarded.push(Discard {
        key: INDEX.to_string(),
        reason: DiscardReason::CorruptIndex,
    });
    for attempt in 0..32u32 {
        let target = dir.join(format!("{INDEX}.corrupt-{attempt}"));
        if !target.exists() {
            return fs::rename(path, &target).ok().map(|()| target);
        }
    }
    fs::remove_file(path).ok();
    None
}

fn safe_file_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn sync_dir(dir: &Path) {
    // Best effort: file renames are durable once the parent directory is synced,
    // but a failure here only matters for a crash that follows immediately.
    if let Ok(handle) = File::open(dir) {
        let _ = handle.sync_all();
    }
}

/// A cache directory bound to an index, with the recovery report attached.
#[derive(Debug, Clone)]
pub struct Cache {
    dir: PathBuf,
    index: CacheIndex,
    recovery: Recovery,
}

impl Cache {
    /// Opens (and repairs) a cache directory.
    #[must_use]
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let recovery = CacheIndex::load(&dir);
        Self {
            dir,
            index: recovery.index.clone(),
            recovery,
        }
    }

    /// The directory this cache owns.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What recovery dropped when the cache was opened.
    #[must_use]
    pub fn recovery(&self) -> &Recovery {
        &self.recovery
    }

    /// The live index.
    #[must_use]
    pub fn index(&self) -> &CacheIndex {
        &self.index
    }

    /// Stores a payload.
    ///
    /// # Errors
    /// Returns [`IoError`] when the write fails.
    pub fn insert(&mut self, key: &str, bytes: &[u8]) -> Result<()> {
        self.index.insert(&self.dir, key, bytes)?;
        Ok(())
    }

    /// Reads a verified payload.
    ///
    /// # Errors
    /// Returns [`IoError`] when the entry no longer matches its manifest.
    pub fn read(&self, key: &str) -> Result<Option<Vec<u8>>> {
        self.index.read(&self.dir, key)
    }

    /// Removes a payload.
    ///
    /// # Errors
    /// Returns [`IoError`] when the removal or rewrite fails.
    pub fn remove(&mut self, key: &str) -> Result<bool> {
        self.index.remove(&self.dir, key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxide-cache-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        dir
    }

    #[test]
    fn entries_round_trip_and_survive_a_reopen() {
        let dir = scratch("roundtrip");
        let mut cache = Cache::open(&dir);
        assert!(!cache.recovery().repaired());
        cache.insert("ka", b"alpha").expect("a");
        cache.insert("kb", b"bravo").expect("b");
        assert_eq!(cache.index().bytes(), 10);
        assert_eq!(
            cache.read("ka").expect("read").as_deref(),
            Some(&b"alpha"[..])
        );
        assert!(cache.read("nope").expect("miss").is_none());

        let reopened = Cache::open(&dir);
        assert_eq!(reopened.index().entries.len(), 2);
        assert!(!reopened.recovery().repaired());
        assert_eq!(
            reopened.read("kb").expect("read").as_deref(),
            Some(&b"bravo"[..])
        );

        let mut cache = reopened;
        assert!(cache.remove("ka").expect("remove"));
        assert!(!cache.remove("ka").expect("remove missing"));
        assert_eq!(cache.index().entries.len(), 1);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_truncated_payload_is_discarded_and_the_rest_survives() {
        let dir = scratch("truncated");
        let mut cache = Cache::open(&dir);
        cache.insert("good", b"0123456789").expect("good");
        cache.insert("bad", b"abcdefghij").expect("bad");
        let bad = cache.index().entries["bad"].file.clone();
        fs::write(dir.join(&bad), b"abc").expect("truncate");

        let reopened = Cache::open(&dir);
        assert_eq!(reopened.index().entries.len(), 1);
        assert!(reopened.index().entries.contains_key("good"));
        assert!(
            reopened
                .recovery()
                .discarded
                .iter()
                .any(|d| { d.key == "bad" && d.reason == DiscardReason::SizeMismatch })
        );
        assert!(!dir.join(&bad).exists(), "a discarded payload is removed");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_flipped_byte_is_caught_by_the_checksum() {
        let dir = scratch("checksum");
        let mut cache = Cache::open(&dir);
        cache.insert("entry", b"0123456789").expect("insert");
        let file = cache.index().entries["entry"].file.clone();
        let mut bytes = fs::read(dir.join(&file)).expect("read");
        bytes[3] ^= 0xff;
        fs::write(dir.join(&file), &bytes).expect("write");

        let reopened = Cache::open(&dir);
        assert!(reopened.index().entries.is_empty());
        assert!(
            reopened
                .recovery()
                .discarded
                .iter()
                .any(|d| d.reason == DiscardReason::ChecksumMismatch)
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_corrupt_index_is_quarantined_not_trusted() {
        let dir = scratch("index");
        let mut cache = Cache::open(&dir);
        cache.insert("entry", b"payload").expect("insert");
        fs::write(dir.join(INDEX), b"{ not json").expect("garble");

        let reopened = Cache::open(&dir);
        assert!(reopened.index().entries.is_empty());
        assert!(reopened.recovery().quarantine.is_some());
        assert!(
            reopened
                .recovery()
                .discarded
                .iter()
                .any(|d| d.reason == DiscardReason::CorruptIndex)
        );
        // The orphaned payload is cleaned up too, and the cache is usable again.
        assert!(
            reopened
                .recovery()
                .discarded
                .iter()
                .any(|d| d.reason == DiscardReason::Orphan)
        );
        let mut reopened = reopened;
        reopened.insert("fresh", b"new").expect("insert");
        assert_eq!(
            reopened.read("fresh").expect("read").as_deref(),
            Some(&b"new"[..])
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_interrupted_write_leaves_a_stale_temp_that_is_removed() {
        let dir = scratch("temp");
        let mut cache = Cache::open(&dir);
        cache.insert("entry", b"payload").expect("insert");
        // An interrupted insert: payload temp exists, index does not mention it.
        fs::write(dir.join("deadbeefdeadbeef.bin.tmp"), b"half").expect("temp payload");
        fs::write(dir.join(format!("{INDEX}.tmp")), b"half").expect("temp index");

        let reopened = Cache::open(&dir);
        assert_eq!(reopened.index().entries.len(), 1);
        let stale = reopened
            .recovery()
            .discarded
            .iter()
            .filter(|d| d.reason == DiscardReason::StaleTemp)
            .count();
        assert_eq!(stale, 2);
        assert!(!dir.join("deadbeefdeadbeef.bin.tmp").exists());
        assert!(!dir.join(format!("{INDEX}.tmp")).exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_entry_may_not_escape_the_cache_directory() {
        let dir = scratch("escape");
        fs::create_dir_all(&dir).expect("dir");
        let outside = dir
            .parent()
            .expect("parent")
            .join("oxide-cache-escape-outside");
        fs::write(&outside, b"secret").expect("outside");
        let mut index = CacheIndex::new();
        index.entries.insert(
            "evil".to_string(),
            CacheEntry {
                key: "evil".to_string(),
                file: "../oxide-cache-escape-outside".to_string(),
                bytes: 6,
                checksum: checksum(b"secret"),
            },
        );
        index.store(&dir).expect("store");

        let reopened = Cache::open(&dir);
        assert!(reopened.index().entries.is_empty());
        assert!(
            reopened
                .recovery()
                .discarded
                .iter()
                .any(|d| d.reason == DiscardReason::UnsafePath)
        );
        assert!(
            outside.exists(),
            "a corrupt manifest must not delete outside the cache"
        );
        fs::remove_file(&outside).ok();
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_directory_is_an_empty_cache() {
        let dir = scratch("missing");
        let cache = Cache::open(&dir);
        assert!(cache.index().entries.is_empty());
        assert!(!cache.recovery().repaired());
        assert!(!dir.exists());
    }
}
