use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::MutexGuard;
use std::time::{Duration, Instant, SystemTime};

use oxide_io::OxidePaths;

use crate::client::{Client, ClientInner};
use crate::discovery::{
    DiscoveredServer, list_servers_with_options, probe_base_url_with_key, probe_meta_with,
    runtime_file_path,
};
use crate::error::ClientError;
use crate::http::{default_http_client_with_key, normalize_base_url};
use crate::types::RuntimeInfo;

const DEFAULT_PORT: u16 = 1234;
const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_millis(500);
const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_LOCK_TIMEOUT: Duration = Duration::from_secs(130);
const DEFAULT_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(50);
const DEFAULT_STALE_LOCK_AGE: Duration = Duration::from_secs(30);
const BIND_RACE_GRACE: Duration = Duration::from_millis(750);

/// Settings for server discovery, spawning, and shutdown.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub paths: Option<OxidePaths>,
    pub base_url: Option<String>,
    pub port: u16,
    pub host: String,
    pub api_key: Option<String>,
    pub bin: Option<PathBuf>,
    pub probe_timeout: Duration,
    pub startup_timeout: Duration,
    pub lock_timeout: Duration,
    pub close_timeout: Duration,
    pub poll_interval: Duration,
    pub stale_lock_age: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            paths: None,
            base_url: None,
            port: DEFAULT_PORT,
            host: "127.0.0.1".into(),
            api_key: std::env::var("OXIDE_API_KEY")
                .ok()
                .map(|key| key.trim().to_string())
                .filter(|key| !key.is_empty()),
            bin: None,
            probe_timeout: DEFAULT_PROBE_TIMEOUT,
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
            lock_timeout: DEFAULT_LOCK_TIMEOUT,
            close_timeout: DEFAULT_CLOSE_TIMEOUT,
            poll_interval: DEFAULT_POLL_INTERVAL,
            stale_lock_age: DEFAULT_STALE_LOCK_AGE,
        }
    }
}

impl ClientConfig {
    /// Creates default lifecycle settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the Oxide paths used for discovery and spawning.
    #[must_use]
    pub fn with_paths(mut self, paths: OxidePaths) -> Self {
        self.paths = Some(paths);
        self
    }

    /// Attaches to an explicit server URL instead of discovering or spawning.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Overrides the bind port used when spawning a server.
    #[must_use]
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    /// Overrides the bind host used when spawning a server.
    #[must_use]
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }

    /// Sets the API key sent to the server and passed to spawned servers.
    #[must_use]
    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        self
    }

    /// Overrides the executable used to spawn `oxide serve`.
    #[must_use]
    pub fn with_bin(mut self, bin: impl Into<PathBuf>) -> Self {
        self.bin = Some(bin.into());
        self
    }

    /// Overrides the metadata probe timeout.
    #[must_use]
    pub fn with_probe_timeout(mut self, timeout: Duration) -> Self {
        self.probe_timeout = timeout;
        self
    }

    /// Overrides the maximum time to wait for a spawned server to become ready.
    #[must_use]
    pub fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }

    /// Overrides the maximum time to wait for the startup lock.
    #[must_use]
    pub fn with_lock_timeout(mut self, timeout: Duration) -> Self {
        self.lock_timeout = timeout;
        self
    }

    /// Overrides the graceful shutdown wait before killing an owned child.
    #[must_use]
    pub fn with_close_timeout(mut self, timeout: Duration) -> Self {
        self.close_timeout = timeout;
        self
    }

    /// Overrides the polling interval for readiness and lock waits.
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }
}

pub(crate) struct OwnedServer {
    child: Child,
    stdin: Option<ChildStdin>,
    pid: u32,
    port: u16,
}

pub(crate) enum WaitOutcome {
    Ready,
    Exited(std::process::ExitStatus),
    Timeout,
}

impl Client {
    /// Connects to an existing server or spawns one for a model query.
    ///
    /// Attached servers are never signalled or stopped by this client.
    ///
    /// # Errors
    /// Returns discovery, model resolution, spawning, startup, or lock errors.
    pub async fn connect_or_spawn(model: &str) -> Result<Self, ClientError> {
        Self::connect_or_spawn_with(model, ClientConfig::default()).await
    }

    /// Connects or spawns with explicit lifecycle settings.
    ///
    /// # Errors
    /// Returns discovery, model resolution, spawning, startup, or lock errors.
    pub async fn connect_or_spawn_with(
        model: &str,
        config: ClientConfig,
    ) -> Result<Self, ClientError> {
        if let Some(base_url) = config.base_url.as_deref() {
            let base_url = normalize_base_url(base_url);
            probe_base_url_with_key(&base_url, config.probe_timeout, config.api_key.as_deref())
                .await?;
            let http = default_http_client_with_key(config.api_key.as_deref())?;
            let paths = config.paths.clone().or_else(|| OxidePaths::discover().ok());
            return Ok(Self::from_parts(
                base_url,
                http,
                paths,
                None,
                config.close_timeout,
            ));
        }
        let paths = match config.paths.clone() {
            Some(paths) => paths,
            None => OxidePaths::discover()?,
        };
        paths.ensure()?;
        // Reuse an already running server before taking the startup lock.
        if let Some(server) = pick_server(
            list_servers_with_options(&paths, config.probe_timeout, config.api_key.as_deref())
                .await?,
            config.port,
        ) {
            return attach_server(server, paths, &config);
        }
        let lock = StartupLock::acquire(
            &paths.run,
            config.lock_timeout,
            config.poll_interval,
            config.stale_lock_age,
        )
        .await?;
        // Another process may have finished spawning while we waited for the lock.
        if let Some(server) = pick_server(
            list_servers_with_options(&paths, config.probe_timeout, config.api_key.as_deref())
                .await?,
            config.port,
        ) {
            return attach_server(server, paths, &config);
        }
        // Validate the query locally so bad names fail before any process starts.
        let _resolved = paths.resolve_model(model)?;
        let bin = resolve_oxide_bin(config.bin.as_deref())?;
        let http = default_http_client_with_key(config.api_key.as_deref())?;
        let port = config.port;
        let host = config.host.trim();
        let host = if host.is_empty() { "127.0.0.1" } else { host };
        let bind = format!("{host}:{port}");
        let mut command = Command::new(&bin);
        command
            .arg("serve")
            .arg("--model")
            .arg(model)
            .arg("--host")
            .arg(host)
            .arg("--port")
            .arg(port.to_string());
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        // The stdin lifeline makes dropping our writer request a graceful stop.
        command.env("OXIDE_STDIN_LIFELINE", "1");
        command.env("OXIDE_HOME", &paths.home);
        if let Some(key) = config.api_key.as_deref() {
            command.env("OXIDE_API_KEY", key);
        }
        let mut child = command
            .spawn()
            .map_err(|error| ClientError::Spawn(format!("{} serve: {error}", bin.display())))?;
        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ClientError::Spawn("child stdin was not piped".into()));
        };
        let pid = child.id();
        let url_host = match host {
            "0.0.0.0" | "::" => "127.0.0.1",
            other => other,
        };
        let url_host = if url_host.contains(':') && !url_host.starts_with('[') {
            format!("[{url_host}]")
        } else {
            url_host.to_string()
        };
        let base_url = format!("http://{url_host}:{port}");
        let outcome = wait_ready(&mut child, &http, &paths, port, pid, &base_url, &config).await;
        match outcome {
            Ok(WaitOutcome::Ready) => {
                drop(lock);
                let owner = OwnedServer {
                    child,
                    stdin: Some(stdin),
                    pid,
                    port,
                };
                Ok(Self::from_parts(
                    base_url,
                    http,
                    Some(paths),
                    Some(owner),
                    config.close_timeout,
                ))
            }
            Ok(WaitOutcome::Exited(status)) => {
                drop(stdin);
                let found = wait_for_discovery_after_exit(&paths, &config).await;
                drop(lock);
                if let Some(server) = found {
                    attach_server(server, paths, &config)
                } else {
                    Err(ClientError::Startup(format!(
                        "oxide server on {bind} exited before becoming ready: {status}"
                    )))
                }
            }
            Ok(WaitOutcome::Timeout) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                drop(lock);
                Err(ClientError::Startup(format!(
                    "timed out waiting for oxide server on {bind}"
                )))
            }
            Err(error) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                drop(lock);
                Err(error)
            }
        }
    }

    /// Stops an owned server gracefully, or does nothing for an attached client.
    ///
    /// # Errors
    /// Returns errors while waiting for or killing the owned child.
    pub fn shutdown(&self) -> Result<(), ClientError> {
        shutdown_owned(&self.inner)
    }

    /// Alias for [`Client::shutdown`].
    ///
    /// # Errors
    /// Returns errors while waiting for or killing the owned child.
    pub fn close(&self) -> Result<(), ClientError> {
        self.shutdown()
    }
}

pub(crate) fn shutdown_owned(inner: &ClientInner) -> Result<(), ClientError> {
    let mut guard: MutexGuard<'_, Option<OwnedServer>> = inner
        .owner
        .lock()
        .map_err(|_| ClientError::Lock("ownership mutex is poisoned".into()))?;
    let Some(mut owned) = guard.take() else {
        return Ok(());
    };
    drop(guard);
    // Dropping stdin triggers the server's EOF lifeline.
    drop(owned.stdin.take());
    let deadline = Instant::now() + inner.close_timeout;
    let mut exited = false;
    loop {
        if owned.child.try_wait()?.is_some() {
            exited = true;
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        let wait = remaining.min(Duration::from_millis(10));
        if wait.is_zero() {
            break;
        }
        std::thread::sleep(wait);
    }
    if !exited {
        match owned.child.kill() {
            Ok(()) => {
                let _ = owned.child.wait();
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let _ = owned.child.try_wait();
            }
            Err(error) => {
                let _ = owned.child.try_wait();
                cleanup_runtime_file(inner.paths.as_ref(), owned.port, owned.pid);
                return Err(ClientError::Io(error));
            }
        }
    }
    cleanup_runtime_file(inner.paths.as_ref(), owned.port, owned.pid);
    Ok(())
}

pub(crate) fn cleanup_runtime_file(paths: Option<&OxidePaths>, port: u16, pid: u32) {
    let Some(paths) = paths else {
        return;
    };
    let path = runtime_file_path(paths, port);
    let Ok(bytes) = fs::read(&path) else {
        return;
    };
    let Ok(runtime) = serde_json::from_slice::<RuntimeInfo>(&bytes) else {
        return;
    };
    // Only remove a stale file that still belongs to the child we spawned.
    if runtime.pid == pid {
        let _ = fs::remove_file(path);
    }
}

fn attach_server(
    server: DiscoveredServer,
    paths: OxidePaths,
    config: &ClientConfig,
) -> Result<Client, ClientError> {
    let http = default_http_client_with_key(config.api_key.as_deref())?;
    Ok(Client::from_parts(
        server.base_url,
        http,
        Some(paths),
        None,
        config.close_timeout,
    ))
}

fn pick_server(
    mut servers: Vec<DiscoveredServer>,
    preferred_port: u16,
) -> Option<DiscoveredServer> {
    servers.sort_by_key(|server| (server.runtime.port != preferred_port, server.runtime.port));
    servers.into_iter().next()
}

async fn wait_ready(
    child: &mut Child,
    http: &reqwest::Client,
    paths: &OxidePaths,
    port: u16,
    pid: u32,
    base_url: &str,
    config: &ClientConfig,
) -> Result<WaitOutcome, ClientError> {
    let deadline = Instant::now() + config.startup_timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(WaitOutcome::Exited(status));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(WaitOutcome::Timeout);
        }
        let remaining = deadline.saturating_duration_since(now);
        let probe_timeout = remaining.min(config.probe_timeout);
        if !probe_timeout.is_zero() && runtime_matches(paths, port, pid) {
            if let Ok(meta) = probe_meta_with(http, base_url, probe_timeout).await {
                if meta.is_ready() {
                    // Re-check the child so a binding failure cannot claim another server.
                    if let Some(status) = child.try_wait()? {
                        return Ok(WaitOutcome::Exited(status));
                    }
                    return Ok(WaitOutcome::Ready);
                }
            }
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(WaitOutcome::Timeout);
        }
        let sleep = config
            .poll_interval
            .min(deadline.saturating_duration_since(now));
        if !sleep.is_zero() {
            tokio::time::sleep(sleep).await;
        }
    }
}

fn runtime_matches(paths: &OxidePaths, port: u16, pid: u32) -> bool {
    let path = runtime_file_path(paths, port);
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let Ok(runtime) = serde_json::from_slice::<RuntimeInfo>(&bytes) else {
        return false;
    };
    runtime.pid == pid && runtime.port == port
}

async fn wait_for_discovery_after_exit(
    paths: &OxidePaths,
    config: &ClientConfig,
) -> Option<DiscoveredServer> {
    let grace = config.startup_timeout.min(BIND_RACE_GRACE);
    let deadline = Instant::now() + grace;
    loop {
        if let Ok(servers) =
            list_servers_with_options(paths, config.probe_timeout, config.api_key.as_deref()).await
        {
            if let Some(server) = pick_server(servers, config.port) {
                return Some(server);
            }
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        let sleep = config
            .poll_interval
            .min(deadline.saturating_duration_since(now));
        if sleep.is_zero() {
            return None;
        }
        tokio::time::sleep(sleep).await;
    }
}

pub(crate) fn resolve_oxide_bin(explicit: Option<&Path>) -> Result<PathBuf, ClientError> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = std::env::var_os("OXIDE_BIN").filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    if let Ok(current) = std::env::current_exe() {
        if current
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == "oxide" || name == "oxide.exe")
        {
            return Ok(current);
        }
    }
    if let Some(found) = find_in_path("oxide") {
        return Ok(found);
    }
    Err(ClientError::Spawn(
        "could not find the oxide executable; set OXIDE_BIN or add oxide to PATH".into(),
    ))
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

struct StartupLock {
    path: PathBuf,
}

impl StartupLock {
    async fn acquire(
        run_dir: &Path,
        timeout: Duration,
        poll_interval: Duration,
        stale_age: Duration,
    ) -> Result<Self, ClientError> {
        fs::create_dir_all(run_dir)?;
        let path = run_dir.join("startup.lock");
        let deadline = Instant::now() + timeout;
        loop {
            if try_acquire_lock(&path)? {
                return Ok(Self { path });
            }
            if remove_stale_lock(&path, stale_age)? {
                continue;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(ClientError::Lock(format!(
                    "timed out waiting for {}",
                    path.display()
                )));
            }
            let sleep = poll_interval.min(deadline.saturating_duration_since(now));
            if !sleep.is_zero() {
                tokio::time::sleep(sleep).await;
            }
        }
    }
}

impl Drop for StartupLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn try_acquire_lock(path: &Path) -> Result<bool, ClientError> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(mut file) => {
            let pid = std::process::id();
            if let Err(error) = writeln!(file, "{pid}").and_then(|()| file.flush()) {
                let _ = fs::remove_file(path);
                return Err(ClientError::Io(error));
            }
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(ClientError::Io(error)),
    }
}

fn remove_stale_lock(path: &Path, stale_age: Duration) -> Result<bool, ClientError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(ClientError::Io(error)),
    };
    let text = String::from_utf8_lossy(&bytes);
    let first = text.lines().next().unwrap_or("").trim();
    let stale = if let Ok(pid) = first.parse::<u32>() {
        pid == 0 || !process_alive(pid)
    } else {
        let age = fs::metadata(path)
            .ok()
            .and_then(|metadata| metadata.modified().ok())
            .and_then(|modified| SystemTime::now().duration_since(modified).ok());
        age.is_some_and(|age| age >= stale_age)
    };
    if !stale {
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(ClientError::Io(error)),
    }
}

fn process_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    #[cfg(unix)]
    {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
    #[cfg(not(unix))]
    {
        true
    }
}
