use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use oxide_io::OxidePaths;

use crate::error::ClientError;
use crate::http::{
    build_http_client, build_http_client_with_key, ensure_success, normalize_base_url, parse_json,
};
use crate::types::{ActiveModel, Meta, RuntimeInfo};

const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// A runtime file that answered the metadata probe.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredServer {
    pub runtime: RuntimeInfo,
    pub path: PathBuf,
    pub base_url: String,
    pub meta: Meta,
}

/// Path of the runtime discovery file for a port.
#[must_use]
pub fn runtime_file_path(paths: &OxidePaths, port: u16) -> PathBuf {
    paths.run.join(format!("server-{port}.json"))
}

/// Lists live servers discovered under `paths.run`.
///
/// Stale, malformed, and mismatched runtime files are removed when unchanged.
///
/// # Errors
/// Returns an error when the probe client cannot be built.
pub async fn list_servers(paths: &OxidePaths) -> Result<Vec<DiscoveredServer>, ClientError> {
    list_servers_with_timeout(paths, DEFAULT_PROBE_TIMEOUT).await
}

/// Lists live servers using a custom metadata probe timeout.
///
/// # Errors
/// Returns an error when the probe client cannot be built.
pub async fn list_servers_with_timeout(
    paths: &OxidePaths,
    probe_timeout: Duration,
) -> Result<Vec<DiscoveredServer>, ClientError> {
    list_servers_with_options(paths, probe_timeout, None).await
}

/// Lists live servers using an optional API key for metadata probes.
///
/// # Errors
/// Returns an error when the probe client or API key header is invalid.
pub async fn list_servers_with_options(
    paths: &OxidePaths,
    probe_timeout: Duration,
    api_key: Option<&str>,
) -> Result<Vec<DiscoveredServer>, ClientError> {
    let entries = match fs::read_dir(&paths.run) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(ClientError::Io(error)),
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.file_name().and_then(runtime_file_port).is_some() {
            files.push(path);
        }
    }
    files.sort();
    let client = build_http_client(probe_timeout)?;
    let auth_client = build_http_client_with_key(probe_timeout, api_key)?;
    let mut servers = Vec::new();
    for path in files {
        if let Some(server) = probe_file(&client, &auth_client, &path, probe_timeout).await {
            servers.push(server);
        }
    }
    servers.sort_by_key(|server| server.runtime.port);
    Ok(servers)
}

/// Finds one live server, optionally restricted to a port.
///
/// # Errors
/// Returns an error when the probe client cannot be built.
pub async fn find_server(
    paths: &OxidePaths,
    port: Option<u16>,
) -> Result<Option<DiscoveredServer>, ClientError> {
    find_server_with_timeout(paths, port, DEFAULT_PROBE_TIMEOUT).await
}

pub(crate) async fn find_server_with_timeout(
    paths: &OxidePaths,
    port: Option<u16>,
    probe_timeout: Duration,
) -> Result<Option<DiscoveredServer>, ClientError> {
    find_server_with_options(paths, port, probe_timeout, None).await
}

/// Finds one live server using an optional API key for metadata probes.
///
/// # Errors
/// Returns an error when the probe client or API key header is invalid.
pub async fn find_server_with_options(
    paths: &OxidePaths,
    port: Option<u16>,
    probe_timeout: Duration,
    api_key: Option<&str>,
) -> Result<Option<DiscoveredServer>, ClientError> {
    if let Some(port) = port {
        let path = runtime_file_path(paths, port);
        let client = build_http_client(probe_timeout)?;
        let auth_client = build_http_client_with_key(probe_timeout, api_key)?;
        return Ok(probe_file(&client, &auth_client, &path, probe_timeout).await);
    }
    Ok(list_servers_with_options(paths, probe_timeout, api_key)
        .await?
        .into_iter()
        .next())
}

#[derive(Debug, Default, serde::Deserialize)]
struct HealthProbe {
    #[serde(default)]
    protocol: u32,
    #[serde(default)]
    version: String,
    #[serde(default)]
    pid: u32,
    #[serde(default)]
    uptime_ms: u64,
    #[serde(default)]
    state: String,
}

async fn probe_health_with(
    client: &reqwest::Client,
    base_url: &str,
    timeout: Duration,
) -> Result<HealthProbe, ClientError> {
    let url = format!("{}/health", normalize_base_url(base_url));
    let response = client.get(url).timeout(timeout).send().await?;
    let response = ensure_success(response).await?;
    parse_json(response).await
}

fn runtime_base_url(runtime: &RuntimeInfo) -> String {
    let host = runtime
        .bind
        .rsplit_once(':')
        .map(|(host, _)| host.trim())
        .filter(|host| !host.is_empty() && *host != "0.0.0.0" && *host != "::")
        .unwrap_or("127.0.0.1");
    let host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    format!("http://{host}:{}", runtime.port)
}

fn fallback_meta(runtime: &RuntimeInfo, health: Option<&HealthProbe>) -> Meta {
    let status = health
        .map(|health| health.state.clone())
        .filter(|state| !state.is_empty())
        .unwrap_or_else(|| "ready".to_string());
    let model = runtime.model.as_ref().map(|name| ActiveModel {
        id: name.clone(),
        status: status.clone(),
        ..ActiveModel::default()
    });
    Meta {
        protocol: health.map_or(runtime.protocol, |health| health.protocol.max(1)),
        version: health
            .map(|health| health.version.clone())
            .unwrap_or_default(),
        status: status.clone(),
        phase: status,
        model: model.clone(),
        active_model: model,
        port: runtime.port,
        bind: runtime.bind.clone(),
        uptime_ms: health.map_or(0, |health| health.uptime_ms),
        ..Meta::default()
    }
}

pub(crate) async fn probe_meta_with(
    client: &reqwest::Client,
    base_url: &str,
    timeout: Duration,
) -> Result<Meta, ClientError> {
    let url = format!("{}/oxide/v1/meta", normalize_base_url(base_url));
    let response = client.get(url).timeout(timeout).send().await?;
    let response = ensure_success(response).await?;
    let meta: Meta = parse_json(response).await?;
    if meta.protocol == 0
        && meta.status.is_empty()
        && meta.phase.is_empty()
        && meta.model.is_none()
        && meta.active_model.is_none()
    {
        return Err(ClientError::Unavailable(
            "response is not Oxide metadata".into(),
        ));
    }
    Ok(meta)
}

pub(crate) async fn probe_base_url_with_key(
    base_url: &str,
    timeout: Duration,
    api_key: Option<&str>,
) -> Result<Meta, ClientError> {
    let plain = build_http_client(timeout)?;
    let health = probe_health_with(&plain, base_url, timeout).await.ok();
    let client = build_http_client_with_key(timeout, api_key)?;
    match probe_meta_with(&client, base_url, timeout).await {
        Ok(meta) => Ok(meta),
        Err(error) => {
            if let Some(health) = health.filter(|health| health.protocol == 1) {
                if let ClientError::HttpStatus { status, .. } = &error {
                    if *status == 401 || *status == 403 {
                        return Err(error);
                    }
                }
                return Ok(fallback_meta(
                    &RuntimeInfo {
                        pid: health.pid,
                        port: base_url
                            .rsplit(':')
                            .next()
                            .and_then(|port| port.trim_end_matches('/').parse().ok())
                            .unwrap_or(0),
                        bind: base_url.to_string(),
                        ..RuntimeInfo::default()
                    },
                    Some(&health),
                ));
            }
            Err(error)
        }
    }
}

async fn probe_file(
    client: &reqwest::Client,
    auth_client: &reqwest::Client,
    path: &Path,
    probe_timeout: Duration,
) -> Option<DiscoveredServer> {
    let Ok(bytes) = fs::read(path) else {
        return None;
    };
    let file_port = path.file_name().and_then(runtime_file_port)?;
    let Ok(runtime) = serde_json::from_slice::<RuntimeInfo>(&bytes) else {
        remove_if_unchanged(path, &bytes);
        return None;
    };
    if runtime.port == 0 || runtime.port != file_port {
        remove_if_unchanged(path, &bytes);
        return None;
    }
    let base_url = format!("http://127.0.0.1:{}", runtime.port);
    let health = probe_health_with(client, &base_url, probe_timeout)
        .await
        .ok();
    let health_matches = health.as_ref().is_some_and(|health| {
        health.protocol == 1 && (health.pid == 0 || health.pid == runtime.pid)
    });
    if health_matches {
        let meta = probe_meta_with(auth_client, &base_url, probe_timeout)
            .await
            .unwrap_or_else(|_| fallback_meta(&runtime, health.as_ref()));
        return Some(DiscoveredServer {
            runtime,
            path: path.to_path_buf(),
            base_url,
            meta,
        });
    }
    // Compatibility with older servers: fall back to the metadata probe.
    match probe_meta_with(auth_client, &base_url, probe_timeout).await {
        Ok(meta) => Some(DiscoveredServer {
            runtime,
            path: path.to_path_buf(),
            base_url,
            meta,
        }),
        Err(ClientError::HttpStatus { status, .. }) if status == 401 || status == 403 => {
            Some(DiscoveredServer {
                runtime: runtime.clone(),
                path: path.to_path_buf(),
                base_url: runtime_base_url(&runtime),
                meta: fallback_meta(&runtime, None),
            })
        }
        Err(_) => {
            remove_if_unchanged(path, &bytes);
            None
        }
    }
}

fn runtime_file_port(name: &std::ffi::OsStr) -> Option<u16> {
    let text = name.to_str()?;
    let rest = text.strip_prefix("server-")?.strip_suffix(".json")?;
    rest.parse().ok()
}

fn remove_if_unchanged(path: &Path, expected: &[u8]) -> bool {
    // Only unlink a file whose bytes still match what was probed.
    let Ok(current) = fs::read(path) else {
        return false;
    };
    if current != expected {
        return false;
    }
    fs::remove_file(path).is_ok()
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    fn temp_paths(prefix: &str) -> (OxidePaths, PathBuf) {
        let root = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let paths = OxidePaths {
            home: root.clone(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        };
        paths.ensure().unwrap();
        (paths, root)
    }

    #[tokio::test]
    async fn removes_dead_and_corrupt_runtime_files() {
        let (paths, root) = temp_paths("oxide-discovery-stale");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = listener.local_addr().unwrap().port();
        drop(listener);
        let dead = RuntimeInfo::for_current_process(
            dead_port,
            format!("127.0.0.1:{dead_port}"),
            Some("dead".into()),
        );
        let dead_path = runtime_file_path(&paths, dead_port);
        fs::write(&dead_path, serde_json::to_vec(&dead).unwrap()).unwrap();
        let corrupt_path = paths.run.join("server-65534.json");
        fs::write(&corrupt_path, b"not json").unwrap();
        let mismatch = RuntimeInfo::for_current_process(1234, "127.0.0.1:1234", None);
        let mismatch_path = runtime_file_path(&paths, 4321);
        fs::write(&mismatch_path, serde_json::to_vec(&mismatch).unwrap()).unwrap();

        let servers = list_servers_with_timeout(&paths, Duration::from_millis(100))
            .await
            .unwrap();
        assert_eq!(servers, Vec::<DiscoveredServer>::new());
        assert!(!dead_path.exists());
        assert!(!corrupt_path.exists());
        assert!(!mismatch_path.exists());
        let found = find_server(&paths, Some(dead_port)).await.unwrap();
        assert!(found.is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn keeps_runtime_files_for_live_servers() {
        use std::io::{Read, Write};

        let (paths, root) = temp_paths("oxide-discovery-live");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buffer = [0u8; 2048];
                let _ = stream.read(&mut buffer);
                let body = r#"{"protocol":1,"status":"ready"}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let runtime = RuntimeInfo::for_current_process(
            port,
            format!("127.0.0.1:{port}"),
            Some("live".into()),
        );
        let path = runtime_file_path(&paths, port);
        fs::write(&path, serde_json::to_vec(&runtime).unwrap()).unwrap();
        let servers = list_servers_with_timeout(&paths, Duration::from_millis(300))
            .await
            .unwrap();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0].runtime.port, port);
        assert_eq!(servers[0].meta.status, "ready");
        assert!(path.exists());
        let _ = handle.join();
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn authenticated_servers_keep_runtime_files_and_probe_with_key() {
        use std::io::{Read, Write};

        let (paths, root) = temp_paths("oxide-discovery-auth");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let pid = std::process::id();
        let handle = std::thread::spawn(move || {
            for _ in 0..8 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buffer = [0u8; 4096];
                let count = stream.read(&mut buffer).unwrap_or(0);
                let request = String::from_utf8_lossy(&buffer[..count]);
                let path = request
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("");
                let authorized = request
                    .lines()
                    .any(|line| line.eq_ignore_ascii_case("authorization: bearer secret"));
                let (status, body) = if path == "/health" {
                    (
                        "200 OK",
                        format!(
                            "{{\"protocol\":1,\"version\":\"test\",\"pid\":{pid},\"uptime_ms\":1,\"state\":\"ready\"}}"
                        ),
                    )
                } else if path == "/oxide/v1/meta" && authorized {
                    (
                        "200 OK",
                        r#"{"protocol":1,"version":"good","status":"ready","phase":"ready"}"#
                            .to_string(),
                    )
                } else {
                    (
                        "401 Unauthorized",
                        r#"{"error":{"message":"invalid or missing API key"}}"#.to_string(),
                    )
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let runtime = RuntimeInfo::for_current_process(
            port,
            format!("127.0.0.1:{port}"),
            Some("protected".into()),
        );
        let path = runtime_file_path(&paths, port);
        fs::write(&path, serde_json::to_vec(&runtime).unwrap()).unwrap();

        let without_key = list_servers_with_options(&paths, Duration::from_millis(300), None)
            .await
            .unwrap();
        assert_eq!(without_key.len(), 1);
        assert_eq!(without_key[0].meta.status, "ready");
        assert!(
            path.exists(),
            "auth failure must not delete a live runtime file"
        );

        let with_key =
            list_servers_with_options(&paths, Duration::from_millis(300), Some("secret"))
                .await
                .unwrap();
        assert_eq!(with_key.len(), 1);
        assert_eq!(with_key[0].meta.version, "good");

        let wrong_key =
            list_servers_with_options(&paths, Duration::from_millis(300), Some("wrong"))
                .await
                .unwrap();
        assert_eq!(wrong_key.len(), 1);
        assert!(path.exists());

        let found = find_server_with_options(
            &paths,
            Some(port),
            Duration::from_millis(300),
            Some("secret"),
        )
        .await
        .unwrap()
        .expect("server found");
        assert_eq!(found.meta.version, "good");
        let _ = handle.join();
        let _ = fs::remove_dir_all(&root);
    }
}
