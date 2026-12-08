//! Generation timing, wire metadata and the per-session run log.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Version of one JSONL run record.
pub const LOG_FORMAT_VERSION: u32 = 1;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A process-local request id, unique within one server run.
#[must_use]
pub fn new_request_id() -> String {
    let count = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("{}-{count:06}", std::process::id())
}

/// A process-local session id for clients that did not send one.
#[must_use]
pub fn new_session_id(kind: &str) -> String {
    let count = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("{kind}-{}-{count:06}", std::process::id())
}

/// SHA-256 over the token ids the model actually saw.
#[must_use]
pub fn hash_tokens(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// Wall-clock milliseconds since the Unix epoch.
#[must_use]
pub fn timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

/// Timing and counters for one completed generation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationStats {
    /// Request id shared by the response and the log line.
    pub request_id: String,
    /// Chat session id, used to select the log file.
    pub session_id: String,
    /// Model name reported to the client.
    pub model: String,
    /// Code path that ran.
    pub path: String,
    /// Tokens the model prefilled.
    pub prompt_tokens: usize,
    /// Visible output tokens, never counting EOS.
    pub completion_tokens: usize,
    /// Output tokens spent inside a reasoning span.
    pub reasoning_tokens: usize,
    /// Pure prefill time.
    pub prefill: Duration,
    /// Decode time from the first sampled token to the end.
    pub decode: Duration,
    /// Admission to the first sampled token.
    pub ttft: Duration,
    /// Admission to the end of generation.
    pub total: Duration,
    /// `eos`, `stop`, `length` or `cancelled`.
    pub finish_reason: String,
    /// Log file when this turn was written.
    pub log_file: Option<PathBuf>,
}

impl GenerationStats {
    /// Prompt tokens per second during prefill.
    #[must_use]
    pub fn pp_tps(&self) -> f64 {
        rate(self.prompt_tokens, self.prefill)
    }

    /// Visible output tokens per second after the first token.
    #[must_use]
    pub fn tg_tps(&self) -> f64 {
        rate(self.completion_tokens, self.decode)
    }

    /// Prefill time in milliseconds.
    #[must_use]
    pub fn prefill_ms(&self) -> f64 {
        millis(self.prefill)
    }

    /// Decode time in milliseconds.
    #[must_use]
    pub fn decode_ms(&self) -> f64 {
        millis(self.decode)
    }

    /// Time to first token in milliseconds.
    #[must_use]
    pub fn ttft_ms(&self) -> f64 {
        millis(self.ttft)
    }

    /// End-to-end time in milliseconds.
    #[must_use]
    pub fn total_ms(&self) -> f64 {
        millis(self.total)
    }

    /// The `oxide` object every dialect carries next to its native usage.
    #[must_use]
    pub fn wire_json(&self) -> serde_json::Value {
        serde_json::json!({
            "request_id": self.request_id,
            "session_id": self.session_id,
            "pp_tps": round(self.pp_tps(), 1),
            "tg_tps": round(self.tg_tps(), 1),
            "prefill_ms": round(self.prefill_ms(), 1),
            "decode_ms": round(self.decode_ms(), 1),
            "ttft_ms": round(self.ttft_ms(), 1),
            "total_ms": round(self.total_ms(), 1),
            "finish_reason": self.finish_reason,
            "log_file": self.log_file.as_ref().map(|path| path.display().to_string()),
        })
    }

    /// Builds the append-only record for this turn.
    #[must_use]
    pub fn record(&self, input_hash: &str, transport: &str, streamed: bool) -> RunRecord {
        RunRecord {
            format_version: LOG_FORMAT_VERSION,
            timestamp_ms: timestamp_ms(),
            session_id: self.session_id.clone(),
            request_id: self.request_id.clone(),
            model: self.model.clone(),
            path: self.path.clone(),
            transport: transport.to_string(),
            streamed,
            input_hash: input_hash.to_string(),
            prompt_tokens: self.prompt_tokens,
            output_tokens: self.completion_tokens,
            reasoning_tokens: self.reasoning_tokens,
            prefill_ms: round(self.prefill_ms(), 3),
            decode_ms: round(self.decode_ms(), 3),
            ttft_ms: round(self.ttft_ms(), 3),
            total_ms: round(self.total_ms(), 3),
            pp_tps: round(self.pp_tps(), 3),
            tg_tps: round(self.tg_tps(), 3),
            finish_reason: self.finish_reason.clone(),
        }
    }
}

/// One line in a session log.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunRecord {
    /// Schema version for this line.
    pub format_version: u32,
    /// Wall-clock time of completion.
    pub timestamp_ms: u64,
    /// Chat session id.
    pub session_id: String,
    /// Request id.
    pub request_id: String,
    /// Model name.
    pub model: String,
    /// Code path.
    pub path: String,
    /// `openai`, `anthropic`, `ollama` or `cli`.
    pub transport: String,
    /// Whether the client asked for SSE.
    pub streamed: bool,
    /// SHA-256 of the prompt token ids.
    pub input_hash: String,
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Visible output tokens.
    pub output_tokens: usize,
    /// Reasoning tokens.
    pub reasoning_tokens: usize,
    /// Pure prefill time.
    pub prefill_ms: f64,
    /// Decode time.
    pub decode_ms: f64,
    /// Time to first token.
    pub ttft_ms: f64,
    /// End-to-end time.
    pub total_ms: f64,
    /// Prompt tokens per second.
    pub pp_tps: f64,
    /// Output tokens per second.
    pub tg_tps: f64,
    /// Finish reason.
    pub finish_reason: String,
}

/// Append-only JSONL log, one file per session.
#[derive(Debug, Clone)]
pub struct RunLog {
    dir: PathBuf,
}

impl RunLog {
    /// A log rooted at `dir`; the directory is created on first append.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Directory holding session files.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// File a session appends to.
    #[must_use]
    pub fn file_for(&self, session: &str) -> PathBuf {
        self.dir
            .join(format!("session-{}.jsonl", sanitize(session)))
    }

    /// Appends one record and returns the file it landed in.
    ///
    /// # Errors
    /// Returns [`io::Error`] when the directory, file or JSON write fails.
    pub fn append(&self, record: &RunRecord) -> io::Result<PathBuf> {
        std::fs::create_dir_all(&self.dir)?;
        let path = self.file_for(&record.session_id);
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        serde_json::to_writer(&mut file, record).map_err(io::Error::other)?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(path)
    }

    /// Opens one session file for callers that need a handle.
    ///
    /// # Errors
    /// Returns [`io::Error`] when the directory or file cannot be created.
    pub fn open(&self, session: &str) -> io::Result<File> {
        std::fs::create_dir_all(&self.dir)?;
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.file_for(session))
    }
}

/// Timing bundle for paths that expose their own loop.
#[derive(Debug, Clone, Copy, Default)]
pub struct PhaseTimings {
    /// Pure prefill time.
    pub prefill: Duration,
    /// Decode time.
    pub decode: Duration,
    /// Admission to first token.
    pub ttft: Duration,
    /// Admission to the end.
    pub total: Duration,
    /// Tokens prefilled.
    pub prefill_tokens: usize,
}

fn rate(tokens: usize, span: Duration) -> f64 {
    let seconds = span.as_secs_f64();
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
    }
}

fn millis(span: Duration) -> f64 {
    span.as_secs_f64() * 1e3
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale
}

fn sanitize(session: &str) -> String {
    let mut out = String::with_capacity(session.len());
    let mut last_dash = false;
    // Keep a filename-friendly subset and collapse runs of separators.
    for byte in session.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            out.push(char::from(byte));
            last_dash = false;
        } else if !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "session".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> GenerationStats {
        GenerationStats {
            request_id: "1-000001".into(),
            session_id: "chat-a".into(),
            model: "m".into(),
            path: "reference".into(),
            prompt_tokens: 17,
            completion_tokens: 16,
            reasoning_tokens: 0,
            prefill: Duration::from_millis(142),
            decode: Duration::from_millis(512),
            ttft: Duration::from_millis(148),
            total: Duration::from_millis(660),
            finish_reason: "eos".into(),
            log_file: None,
        }
    }

    #[test]
    fn rates_are_zero_safe() {
        let mut stats = stats();
        stats.prefill = Duration::ZERO;
        assert_eq!(stats.pp_tps(), 0.0);
        assert!(stats.pp_tps().is_finite());
    }

    #[test]
    fn tg_tps_counts_visible_tokens_only() {
        let stats = stats();
        assert!((stats.pp_tps() - 119.7).abs() < 0.1);
        assert!((stats.tg_tps() - 31.25).abs() < 0.01);
    }

    #[test]
    fn the_input_hash_is_deterministic_and_token_sensitive() {
        let one = hash_tokens(&[1, 2, 3]);
        assert_eq!(one, hash_tokens(&[1, 2, 3]));
        assert_ne!(one, hash_tokens(&[1, 2, 4]));
    }

    #[test]
    fn a_session_name_is_safe_for_a_file_name() {
        assert_eq!(sanitize("chat/../../etc/passwd"), "chat-etc-passwd");
        assert_eq!(sanitize("..."), "session");
    }

    #[test]
    fn a_record_has_no_prompt_text() {
        let record = stats().record("abc", "openai", true);
        let line = serde_json::to_string(&record).unwrap();
        assert!(line.contains("\"input_hash\":\"abc\""));
        assert!(!line.contains("prompt_text"));
        assert!(!line.contains("output_text"));
    }
}
