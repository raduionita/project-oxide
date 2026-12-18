//! Shared state for the loopback UI host.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use oxide_chats::ChatStore;
use oxide_io::OxidePaths;
use tokio::sync::watch;

use crate::error::UiError;

/// Default inference server address.
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:1234";

/// Active completion cancellation senders keyed by chat id.
pub(crate) type ActiveMap = Arc<Mutex<HashMap<String, watch::Sender<bool>>>>;

/// Shared handler state.
#[derive(Clone)]
pub(crate) struct AppState {
    /// Per-launch auth token.
    pub(crate) token: Arc<str>,
    /// Bound loopback port.
    pub(crate) port: u16,
    /// Chat store rooted under the resolved Oxide paths.
    pub(crate) store: ChatStore,
    /// Settings file path.
    pub(crate) settings_path: PathBuf,
    /// Normalized inference server base URL.
    pub(crate) server_base: Arc<str>,
    /// Upstream HTTP client.
    pub(crate) upstream: reqwest::Client,
    /// Live completion cancellation registry.
    pub(crate) active: ActiveMap,
}

impl AppState {
    /// Builds state once the port and token are known.
    pub(crate) fn new(
        port: u16,
        token: String,
        paths: &OxidePaths,
        server_url: Option<&str>,
        api_key: Option<&str>,
    ) -> Result<Self, UiError> {
        let base = resolve_server_url(paths, server_url)?;
        let mut builder = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5));
        if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
            let mut headers = reqwest::header::HeaderMap::new();
            let value =
                reqwest::header::HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
                    UiError::Config("API key contains invalid header characters".into())
                })?;
            headers.insert(reqwest::header::AUTHORIZATION, value);
            builder = builder.default_headers(headers);
        }
        let upstream = builder
            .build()
            .map_err(|error| UiError::Client(error.to_string()))?;
        Ok(Self {
            token: Arc::from(token),
            port,
            store: ChatStore::new(&paths.chats)?,
            settings_path: paths.settings.clone(),
            server_base: Arc::from(base),
            upstream,
            active: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Builds a URL for one fixed inference endpoint.
    pub(crate) fn upstream_url(&self, endpoint: &str) -> String {
        format!("{}{endpoint}", self.server_base)
    }
}

/// Resolves the configured server URL or discovers the newest runtime file.
///
/// # Errors
/// Returns [`UiError::Config`] when an explicit URL is not a plain HTTP base.
pub fn resolve_server_url(paths: &OxidePaths, configured: Option<&str>) -> Result<String, UiError> {
    if let Some(raw) = configured {
        return normalize_server_url(raw);
    }
    Ok(discover_runtime_url(paths).unwrap_or_else(|| DEFAULT_SERVER_URL.to_string()))
}

/// Discovers the newest `~/.oxide/run/server-<port>.json` runtime endpoint.
#[must_use]
pub fn discover_runtime_url(paths: &OxidePaths) -> Option<String> {
    let entries = std::fs::read_dir(&paths.run).ok()?;
    let mut best: Option<(u64, u16)> = None;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("server-")
            || !std::path::Path::new(&name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            continue;
        };
        if let Some(protocol) = value.get("protocol").and_then(serde_json::Value::as_u64) {
            if protocol != 1 {
                continue;
            }
        }
        let Some(port) = value
            .get("port")
            .and_then(serde_json::Value::as_u64)
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port != 0)
        else {
            continue;
        };
        let started = value
            .get("started_at")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        if best.is_none_or(|(best_started, _)| started >= best_started) {
            best = Some((started, port));
        }
    }
    best.map(|(_, port)| format!("http://127.0.0.1:{port}"))
}

/// Validates and normalizes a user supplied inference server base URL.
///
/// # Errors
/// Returns [`UiError::Config`] for non-HTTP schemes, credentials, queries, or fragments.
pub fn normalize_server_url(raw: &str) -> Result<String, UiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(UiError::Config("server url is empty".into()));
    }
    let url = reqwest::Url::parse(trimmed)
        .map_err(|error| UiError::Config(format!("invalid server url `{trimmed}`: {error}")))?;
    if url.scheme() != "http" {
        return Err(UiError::Config(format!(
            "server url must use http: `{trimmed}`"
        )));
    }
    if url.host_str().is_none() {
        return Err(UiError::Config(format!(
            "server url has no host: `{trimmed}`"
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(UiError::Config(format!(
            "server url must not carry credentials: `{trimmed}`"
        )));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(UiError::Config(format!(
            "server url must not carry a query or fragment: `{trimmed}`"
        )));
    }
    let mut normalized = url.to_string();
    while normalized.ends_with('/') {
        normalized.pop();
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_url_normalization_rejects_unsafe_forms() {
        assert_eq!(
            normalize_server_url("http://127.0.0.1:1234/").unwrap(),
            "http://127.0.0.1:1234"
        );
        assert_eq!(
            normalize_server_url(" http://localhost:9000/prefix/ ").unwrap(),
            "http://localhost:9000/prefix"
        );
        assert!(normalize_server_url("file:///etc/passwd").is_err());
        assert!(normalize_server_url("https://127.0.0.1:1234/").is_err());
        assert!(normalize_server_url("ftp://127.0.0.1/").is_err());
        assert!(normalize_server_url("http://user:pass@127.0.0.1:1").is_err());
        assert!(normalize_server_url("http://127.0.0.1:1/?x=1").is_err());
        assert!(normalize_server_url("").is_err());
    }

    #[test]
    fn runtime_discovery_picks_newest_server_file() {
        let root = std::env::temp_dir().join(format!("oxide-ui-run-{}", std::process::id()));
        let run = root.join("run");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(
            run.join("server-1001.json"),
            r#"{"pid":1,"port":1001,"started_at":10,"protocol":1}"#,
        )
        .unwrap();
        std::fs::write(
            run.join("server-1002.json"),
            r#"{"pid":2,"port":1002,"started_at":20,"protocol":1}"#,
        )
        .unwrap();
        std::fs::write(
            run.join("server-1003.json"),
            r#"{"pid":3,"port":1003,"started_at":30,"protocol":2}"#,
        )
        .unwrap();
        let paths = test_paths(&root);
        assert_eq!(
            discover_runtime_url(&paths).as_deref(),
            Some("http://127.0.0.1:1002")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn test_paths(root: &std::path::Path) -> OxidePaths {
        OxidePaths {
            home: root.to_path_buf(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        }
    }
}
