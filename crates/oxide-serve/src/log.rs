//! Minimal operational logging controlled by the CLI quiet flag.

use std::sync::atomic::{AtomicBool, Ordering};

static QUIET: AtomicBool = AtomicBool::new(false);

/// Suppresses or enables operational log lines.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
}

/// Writes one operational line to stderr unless quiet mode is active.
pub fn line(message: impl AsRef<str>) {
    if QUIET.load(Ordering::Relaxed) {
        return;
    }
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis());
    eprintln!("[oxide {millis}] {}", message.as_ref());
}
