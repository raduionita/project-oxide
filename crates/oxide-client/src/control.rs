//! Owned server process control shared by frontends and the CLI.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use oxide_io::OxidePaths;
use serde::{Deserialize, Serialize};

use crate::discovery::{list_servers_with_options, probe_base_url_with_key};
use crate::error::ClientError;
use crate::lifecycle::{cleanup_runtime_file, resolve_oxide_bin};
use crate::serve::ServeConfig;

const CONTROL_PROBE_TIMEOUT: Duration = Duration::from_millis(500);
const CONTROL_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// Live control state for the interface-owned server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerStatus {
    /// One of `off`, `starting`, `ready`, `stopping`, `error` or `attached`.
    pub state: String,
    /// Base URL when a server is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Bound port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// Process id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Loaded model, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Whether this host owns and may stop the server.
    pub owned: bool,
    /// Last startup or stop error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Tail of the managed server log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_tail: Option<String>,
}

impl ServerStatus {
    /// Builds an offline status.
    #[must_use]
    pub fn off() -> Self {
        Self {
            state: "off".into(),
            base_url: None,
            port: None,
            pid: None,
            model: None,
            owned: false,
            error: None,
            log_tail: None,
        }
    }

    /// Whether the server accepts inference requests.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        matches!(self.state.as_str(), "ready" | "attached")
    }
}

struct OwnedProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    pid: u32,
    port: u16,
    base_url: String,
    model: Option<String>,
    config: ServeConfig,
}

struct Inner {
    process: Option<OwnedProcess>,
    state: String,
    error: Option<String>,
    log_path: Option<PathBuf>,
}

struct Shared {
    inner: Mutex<Inner>,
    paths: OxidePaths,
    bin: Option<PathBuf>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        let process = self
            .inner
            .lock()
            .ok()
            .and_then(|mut inner| inner.process.take());
        if let Some(mut process) = process {
            // Dropping stdin asks a lifeline-enabled server to stop gracefully.
            drop(process.stdin.take());
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                match process.child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                    Err(_) => break,
                }
            }
            let _ = process.child.kill();
            let _ = process.child.wait();
            cleanup_runtime_file(Some(&self.paths), process.port, process.pid);
        }
    }
}

/// Controls a server owned by one frontend instance.
#[derive(Clone)]
pub struct ServerController {
    shared: Arc<Shared>,
}

impl ServerController {
    /// Creates a controller rooted at the given Oxide paths.
    #[must_use]
    pub fn new(paths: OxidePaths, bin: Option<PathBuf>) -> Self {
        Self {
            shared: Arc::new(Shared {
                inner: Mutex::new(Inner {
                    process: None,
                    state: "off".into(),
                    error: None,
                    log_path: None,
                }),
                paths,
                bin,
            }),
        }
    }

    /// Starts an owned server in the background and returns its initial status.
    ///
    /// # Errors
    /// Returns configuration, path, log, or spawn errors.
    pub fn start(&self, config: &ServeConfig) -> Result<ServerStatus, ClientError> {
        config.validate(true)?;
        let bin = resolve_oxide_bin(self.shared.bin.as_deref())?;
        fs::create_dir_all(&self.shared.paths.logs)?;
        let log_path = self
            .shared
            .paths
            .logs
            .join(format!("server-{}.log", config.port));
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let log_err = log.try_clone()?;
        let mut command = Command::new(&bin);
        command.args(config.args());
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .env("OXIDE_STDIN_LIFELINE", "1")
            .env("OXIDE_HOME", &self.shared.paths.home);
        if let Some(key) = config.api_key.as_deref() {
            command.env("OXIDE_API_KEY", key.trim());
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }
        let mut child = command
            .spawn()
            .map_err(|error| ClientError::Spawn(format!("{} serve: {error}", bin.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ClientError::Spawn("child stdin was not piped".into()))?;
        let pid = child.id();
        let base_url = base_url_for(&config.host, config.port);
        let status = ServerStatus {
            state: "starting".into(),
            base_url: Some(base_url.clone()),
            port: Some(config.port),
            pid: Some(pid),
            model: config.model.clone(),
            owned: true,
            error: None,
            log_tail: log_tail(&log_path),
        };
        let mut inner = self
            .inner()
            .lock()
            .map_err(|_| ClientError::Lock("server controller mutex is poisoned".into()))?;
        inner.process = Some(OwnedProcess {
            child,
            stdin: Some(stdin),
            pid,
            port: config.port,
            base_url,
            model: config.model.clone(),
            config: config.clone(),
        });
        inner.state = "starting".into();
        inner.error = None;
        inner.log_path = Some(log_path);
        Ok(status)
    }

    /// Refreshes the managed or discovered server state.
    ///
    /// # Errors
    /// Returns discovery or probe errors.
    pub async fn status(&self, api_key: Option<&str>) -> Result<ServerStatus, ClientError> {
        let mut owned = None;
        let mut failed = None;
        {
            let mut inner = self
                .inner()
                .lock()
                .map_err(|_| ClientError::Lock("server controller mutex is poisoned".into()))?;
            let log = inner.log_path.as_deref().and_then(log_tail);
            let exited = match inner.process.as_mut() {
                Some(process) => match process.child.try_wait() {
                    Ok(None) => {
                        owned = Some((
                            process.base_url.clone(),
                            process.port,
                            process.pid,
                            process.model.clone(),
                            process.config.api_key.clone(),
                            inner.state.clone(),
                        ));
                        None
                    }
                    Ok(Some(status)) => Some(status.to_string()),
                    Err(error) => Some(error.to_string()),
                },
                None => None,
            };
            if let Some(message) = exited {
                let pid = inner.process.as_ref().map(|process| process.pid);
                let port = inner.process.as_ref().map(|process| process.port);
                let base_url = inner
                    .process
                    .as_ref()
                    .map(|process| process.base_url.clone());
                let model = inner.process.as_ref().and_then(|process| {
                    process
                        .model
                        .clone()
                        .or_else(|| process.config.model.clone())
                });
                inner.process = None;
                inner.state = "error".into();
                inner.error = Some(message);
                failed = Some(ServerStatus {
                    state: "error".into(),
                    base_url,
                    port,
                    pid,
                    model,
                    owned: true,
                    error: inner.error.clone(),
                    log_tail: log,
                });
            }
        }
        if let Some(status) = failed {
            return Ok(status);
        }
        if let Some((base_url, port, pid, model, key, state)) = owned {
            let probe_key = api_key.or(key.as_deref());
            let meta = probe_base_url_with_key(&base_url, CONTROL_PROBE_TIMEOUT, probe_key).await;
            if meta.as_ref().is_ok_and(|meta| meta.is_ready()) {
                if let Ok(mut inner) = self.inner().lock() {
                    inner.state = "ready".into();
                }
                return Ok(ServerStatus {
                    state: "ready".into(),
                    base_url: Some(base_url),
                    port: Some(port),
                    pid: Some(pid),
                    model: meta.ok().and_then(|meta| meta.model).map(|model| model.id),
                    owned: true,
                    error: None,
                    log_tail: None,
                });
            }
            return Ok(ServerStatus {
                state,
                base_url: Some(base_url),
                port: Some(port),
                pid: Some(pid),
                model,
                owned: true,
                error: None,
                log_tail: None,
            });
        }
        let servers =
            list_servers_with_options(&self.shared.paths, CONTROL_PROBE_TIMEOUT, api_key).await?;
        if let Some(server) = servers.into_iter().next() {
            return Ok(ServerStatus {
                state: "attached".into(),
                base_url: Some(server.base_url),
                port: Some(server.runtime.port),
                pid: Some(server.runtime.pid),
                model: server.meta.model.map(|model| model.id),
                owned: false,
                error: None,
                log_tail: None,
            });
        }
        let mut inner = self
            .inner()
            .lock()
            .map_err(|_| ClientError::Lock("server controller mutex is poisoned".into()))?;
        let log = inner.log_path.as_deref().and_then(log_tail);
        if inner.state == "error" {
            return Ok(ServerStatus {
                state: "error".into(),
                base_url: None,
                port: None,
                pid: None,
                model: None,
                owned: false,
                error: inner.error.clone(),
                log_tail: log,
            });
        }
        inner.state = "off".into();
        Ok(ServerStatus::off())
    }

    /// Stops the managed server and returns the resulting offline status.
    ///
    /// # Errors
    /// Returns errors while waiting for or killing the child.
    pub async fn stop(&self) -> Result<ServerStatus, ClientError> {
        let process = {
            let mut inner = self
                .inner()
                .lock()
                .map_err(|_| ClientError::Lock("server controller mutex is poisoned".into()))?;
            inner.state = "stopping".into();
            inner.error = None;
            inner.process.take()
        };
        let Some(mut process) = process else {
            if let Ok(mut inner) = self.inner().lock() {
                inner.state = "off".into();
            }
            return Ok(ServerStatus::off());
        };
        drop(process.stdin.take());
        let deadline = Instant::now() + CONTROL_CLOSE_TIMEOUT;
        let mut exited = false;
        while Instant::now() < deadline {
            if process.child.try_wait()?.is_some() {
                exited = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        if !exited {
            let _ = process.child.kill();
            let _ = process.child.wait();
        }
        cleanup_runtime_file(Some(&self.shared.paths), process.port, process.pid);
        let mut inner = self
            .inner()
            .lock()
            .map_err(|_| ClientError::Lock("server controller mutex is poisoned".into()))?;
        inner.state = "off".into();
        inner.process = None;
        Ok(ServerStatus::off())
    }

    /// Stops the managed server on normal host shutdown.
    pub async fn shutdown(&self) {
        let _ = self.stop().await;
    }

    fn inner(&self) -> &Mutex<Inner> {
        &self.shared.inner
    }
}

fn base_url_for(host: &str, port: u16) -> String {
    let host = match host.trim() {
        "" => "127.0.0.1",
        "0.0.0.0" | "::" => "127.0.0.1",
        value => value,
    };
    let host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    format!("http://{host}:{port}")
}

fn log_tail(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let lines: Vec<&str> = text.lines().collect();
    Some(lines[lines.len().saturating_sub(20)..].join("\n"))
}
