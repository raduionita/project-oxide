use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use oxide_io::OxidePaths;

use crate::error::ClientError;
use crate::http::{build_http_client, ensure_success, normalize_base_url, parse_json};
use crate::types::{Meta, RuntimeInfo};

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
    let mut servers = Vec::new();
    for path in files {
        if let Some(server) = probe_file(&client, &path, probe_timeout).await {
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
    if let Some(port) = port {
        let path = runtime_file_path(paths, port);
        let client = build_http_client(probe_timeout)?;
        return Ok(probe_file(&client, &path, probe_timeout).await);
    }
    Ok(list_servers_with_timeout(paths, probe_timeout)
        .await?
        .into_iter()
        .next())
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

pub(crate) async fn probe_base_url(base_url: &str, timeout: Duration) -> Result<Meta, ClientError> {
    let client = build_http_client(timeout)?;
    probe_meta_with(&client, base_url, timeout).await
}

async fn probe_file(
    client: &reqwest::Client,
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
    if let Ok(meta) = probe_meta_with(client, &base_url, probe_timeout).await {
        Some(DiscoveredServer {
            runtime,
            path: path.to_path_buf(),
            base_url,
            meta,
        })
    } else {
        remove_if_unchanged(path, &bytes);
        None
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
}
