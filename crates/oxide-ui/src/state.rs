//! Shared state for the loopback UI host.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use oxide_chats::ChatStore;
use oxide_client::{ServerController, ServerStatus, probe_base_url_with_key};
use oxide_io::OxidePaths;
use tokio::sync::watch;

use crate::error::UiError;

/// Default inference server address.
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:1234";

const PROBE_TIMEOUT: Duration = Duration::from_millis(700);

/// Active completion cancellation senders keyed by chat id.
pub(crate) type ActiveMap = Arc<Mutex<HashMap<String, watch::Sender<bool>>>>;

/// One attached inference target with a client already holding its auth key.
#[derive(Clone)]
pub(crate) struct Upstream {
    /// Normalized base URL.
    pub(crate) base_url: Arc<str>,
    /// HTTP client bound to this target and key.
    pub(crate) client: reqwest::Client,
    /// Bearer key used for the target, kept for diagnostics only.
    api_key: Option<String>,
}

impl Upstream {
    /// Builds a URL for one inference endpoint.
    pub(crate) fn url(&self, endpoint: &str) -> String {
        format!("{}{endpoint}", self.base_url)
    }
}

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
    /// Resolved Oxide paths.
    pub(crate) paths: OxidePaths,
    /// Owned server lifecycle control.
    pub(crate) controller: ServerController,
    /// Sticky explicit attach URL from the command line.
    explicit: Option<String>,
    /// Key for external servers.
    key: Arc<Mutex<Option<String>>>,
    /// Current inference target, if any.
    upstream: Arc<RwLock<Option<Upstream>>>,
    /// Live completion cancellation registry.
    pub(crate) active: ActiveMap,
}

impl AppState {
    /// Builds state once the port and token are known.
    ///
    /// # Errors
    /// Returns [`UiError::Config`] for invalid URLs or keys and storage errors.
    pub(crate) fn new(
        port: u16,
        token: String,
        paths: &OxidePaths,
        server_url: Option<&str>,
        api_key: Option<&str>,
        bin: Option<PathBuf>,
    ) -> Result<Self, UiError> {
        let explicit = match server_url {
            Some(raw) => Some(normalize_server_url(raw)?),
            None => None,
        };
        let key = api_key
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .map(ToString::to_string);
        Ok(Self {
            token: Arc::from(token),
            port,
            store: ChatStore::new(&paths.chats)?,
            settings_path: paths.settings.clone(),
            paths: paths.clone(),
            controller: ServerController::new(paths.clone(), bin),
            explicit,
            key: Arc::new(Mutex::new(key)),
            upstream: Arc::new(RwLock::new(None)),
            active: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Current upstream target without probing.
    pub(crate) fn upstream(&self) -> Option<Upstream> {
        self.upstream.read().ok().and_then(|slot| slot.clone())
    }

    /// Returns the current target, refreshing the connection when the cache is empty.
    pub(crate) async fn ensure_upstream(&self) -> Option<Upstream> {
        if let Some(upstream) = self.upstream() {
            return Some(upstream);
        }
        self.refresh().await;
        self.upstream()
    }

    /// Probes managed and discovered servers and updates the cached target.
    pub(crate) async fn refresh(&self) -> ServerStatus {
        let key = self.key();
        if let Some(explicit) = self.explicit.as_deref() {
            if let Ok(meta) = probe_base_url_with_key(explicit, PROBE_TIMEOUT, key.as_deref()).await
            {
                if meta.is_ready() {
                    let status = ServerStatus {
                        state: "attached".into(),
                        base_url: Some(explicit.to_string()),
                        port: reqwest::Url::parse(explicit)
                            .ok()
                            .and_then(|url| url.port_or_known_default()),
                        pid: None,
                        model: meta.model.map(|model| model.id),
                        owned: false,
                        error: None,
                        log_tail: None,
                    };
                    self.set_target(status.base_url.as_deref(), key.as_deref());
                    return status;
                }
            }
        }
        let status = match self.controller.status(key.as_deref()).await {
            Ok(status) => status,
            Err(_) => ServerStatus::off(),
        };
        if status.is_ready() {
            self.set_target(status.base_url.as_deref(), key.as_deref());
        } else {
            self.clear_target();
        }
        status
    }

    /// Probes one external URL and attaches to it when it is ready.
    ///
    /// # Errors
    /// Returns [`UiError::Config`] for a malformed URL and an offline error otherwise.
    pub(crate) async fn attach(&self, server: String) -> Result<ServerStatus, UiError> {
        let server = normalize_server_url(&server)?;
        let key = self.key();
        let meta = probe_base_url_with_key(&server, PROBE_TIMEOUT, key.as_deref())
            .await
            .map_err(|error| UiError::Config(error.to_string()))?;
        if !meta.is_ready() {
            return Err(UiError::Config(format!("server at {server} is not ready")));
        }
        let status = ServerStatus {
            state: "attached".into(),
            base_url: Some(server.clone()),
            port: reqwest::Url::parse(&server)
                .ok()
                .and_then(|url| url.port_or_known_default()),
            pid: None,
            model: meta.model.map(|model| model.id),
            owned: false,
            error: None,
            log_tail: None,
        };
        self.set_target(Some(&server), key.as_deref());
        Ok(status)
    }

    /// Points the host at a new target, rebuilding the client with the key.
    ///
    /// # Errors
    /// Returns [`UiError::Config`] when the URL or key cannot form a client.
    pub(crate) fn set_target(&self, base_url: Option<&str>, api_key: Option<&str>) {
        let Some(base_url) = base_url else {
            self.clear_target();
            return;
        };
        let key = api_key.map(ToString::to_string);
        match build_client(key.as_deref()) {
            Ok(client) => {
                if let Ok(mut slot) = self.upstream.write() {
                    *slot = Some(Upstream {
                        base_url: Arc::from(base_url),
                        client,
                        api_key: key,
                    });
                }
            }
            Err(_) => self.clear_target(),
        }
    }

    /// Drops the cached target.
    pub(crate) fn clear_target(&self) {
        if let Ok(mut slot) = self.upstream.write() {
            *slot = None;
        }
    }

    /// Current external-server key.
    pub(crate) fn key(&self) -> Option<String> {
        self.key.lock().ok().and_then(|key| key.clone())
    }

    /// Replaces the external-server key.
    pub(crate) fn set_key(&self, api_key: Option<String>) {
        if let Ok(mut key) = self.key.lock() {
            *key = api_key.filter(|value| !value.trim().is_empty());
        }
    }

    /// Whether an attach key or owned server key is configured.
    pub(crate) fn has_key(&self) -> bool {
        self.key().is_some()
    }

    /// Sticky explicit attach URL, when configured.
    pub(crate) fn explicit(&self) -> Option<&str> {
        self.explicit.as_deref()
    }

    /// Key stored inside the current target, for control probe fallback.
    pub(crate) fn target_key(&self) -> Option<String> {
        self.upstream().and_then(|upstream| upstream.api_key)
    }
}

fn build_client(api_key: Option<&str>) -> Result<reqwest::Client, UiError> {
    let mut builder = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5));
    if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
        let mut headers = reqwest::header::HeaderMap::new();
        let value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| UiError::Config("API key contains invalid header characters".into()))?;
        headers.insert(reqwest::header::AUTHORIZATION, value);
        builder = builder.default_headers(headers);
    }
    builder
        .build()
        .map_err(|error| UiError::Client(error.to_string()))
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
