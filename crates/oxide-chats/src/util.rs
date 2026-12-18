use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::ChatError;

pub(crate) static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Current unix time in milliseconds.
pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as i64)
}

/// Generates a process-unique identifier with a readable prefix.
pub(crate) fn fresh_id(prefix: &str) -> String {
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{prefix}-{:x}-{:x}-{serial:x}",
        now_ms(),
        std::process::id()
    )
}

/// Wraps an io error with the path that caused it.
pub(crate) fn io_error(path: &Path, source: io::Error) -> ChatError {
    ChatError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Writes a sibling temp file, syncs it, and renames it over the target.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), ChatError> {
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".tmp-{}-{serial}", std::process::id()));
    let result = write_and_rename(&tmp, path, bytes);
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn write_and_rename(tmp: &Path, target: &Path, bytes: &[u8]) -> Result<(), ChatError> {
    // Flush and sync the temp file before exposing it under the final name.
    let mut file = File::create(tmp).map_err(|e| io_error(tmp, e))?;
    file.write_all(bytes).map_err(|e| io_error(tmp, e))?;
    file.sync_all().map_err(|e| io_error(tmp, e))?;
    drop(file);
    fs::rename(tmp, target).map_err(|e| io_error(target, e))
}
