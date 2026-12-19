//! Loopback UI host lifecycle.

use std::net::{Ipv4Addr, SocketAddr};

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{get, post};
use oxide_io::OxidePaths;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::auth::{self, MAX_BODY_BYTES};
use crate::complete;
use crate::control;
use crate::error::UiError;
use crate::proxy;
use crate::routes;
use crate::state::AppState;

/// Configuration for starting the loopback UI host.
#[derive(Debug, Clone, Default)]
pub struct UiHostConfig {
    /// Explicit Oxide paths; defaults to `OxidePaths::discover()`.
    pub paths: Option<OxidePaths>,
    /// Explicit inference server base URL; defaults to runtime discovery or `127.0.0.1:1234`.
    pub server_url: Option<String>,
    /// Optional loopback port; zero or `None` picks an ephemeral port.
    pub port: Option<u16>,
    /// Optional API key forwarded to the inference server.
    pub api_key: Option<String>,
    /// Optional server binary for interface-managed launches.
    pub bin: Option<std::path::PathBuf>,
}

/// Running UI host information and shutdown handle.
pub struct UiHostInfo {
    /// Bootstrap URL including the one-time token query parameter.
    pub url: String,
    /// Per-launch auth token.
    pub token: String,
    /// Bound loopback port.
    pub port: u16,
    base_url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for UiHostInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UiHostInfo")
            .field("url", &self.url)
            .field("port", &self.port)
            .field("local_url", &self.base_url)
            .finish_non_exhaustive()
    }
}

impl UiHostInfo {
    /// Clean local URL without the bootstrap token.
    #[must_use]
    pub fn local_url(&self) -> &str {
        &self.base_url
    }

    /// Opens the bootstrap URL in the default browser.
    ///
    /// # Errors
    /// Returns [`UiError::Browser`] when the platform launcher cannot be started.
    pub fn open_browser(&self) -> Result<(), UiError> {
        routes::open_in_browser(&self.url)
    }

    /// Stops the server gracefully and waits for the listener task.
    pub async fn shutdown(mut self) {
        if let Some(sender) = self.shutdown_tx.take() {
            let _ = sender.send(());
        }
        if let Some(join) = self.join.take() {
            let _ = join.await;
        }
    }
}

impl Drop for UiHostInfo {
    fn drop(&mut self) {
        if let Some(sender) = self.shutdown_tx.take() {
            let _ = sender.send(());
        }
    }
}

/// Entry point for starting the shared web UI host.
pub struct UiHost;

impl UiHost {
    /// Binds `127.0.0.1` on an ephemeral port (or the configured port) and starts serving.
    ///
    /// # Errors
    /// Returns [`UiError`] when paths, token generation, binding, storage or the upstream
    /// client configuration fail.
    pub async fn start(config: UiHostConfig) -> Result<UiHostInfo, UiError> {
        let paths = match config.paths {
            Some(paths) => paths,
            None => OxidePaths::discover()?,
        };
        paths.ensure()?;
        let token = auth::generate_token()?;
        let requested_port = config.port.unwrap_or(0);
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, requested_port));
        let listener = TcpListener::bind(address)
            .await
            .map_err(|source| UiError::Bind { address, source })?;
        let local = listener
            .local_addr()
            .map_err(|source| UiError::io(paths.home.clone(), source))?;
        let port = local.port();
        let state = AppState::new(
            port,
            token.clone(),
            &paths,
            config.server_url.as_deref(),
            config.api_key.as_deref(),
            config.bin.clone(),
        )?;
        // Frontend startup recovery converts stale streaming messages to interrupted.
        let _ = state.store.recover_all();
        let controller = state.controller.clone();
        let app = router(state);
        let base_url = format!("http://127.0.0.1:{port}");
        let url = format!("{base_url}/?token={token}");
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let join = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
            // A panel-started server belongs to this interface and stops with it.
            controller.shutdown().await;
        });
        Ok(UiHostInfo {
            url,
            token,
            port,
            base_url,
            shutdown_tx: Some(shutdown_tx),
            join: Some(join),
        })
    }
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(routes::index))
        .route("/index.html", get(routes::index))
        .route("/auth", get(routes::auth_redirect))
        .route("/app.js", get(routes::static_asset))
        .route("/markdown.js", get(routes::static_asset))
        .route("/styles.css", get(routes::static_asset))
        .route("/api/meta", get(proxy::proxy_meta))
        .route("/api/models", get(proxy::proxy_models))
        .route("/api/models/load", post(proxy::proxy_load))
        .route("/api/usage", get(proxy::proxy_usage))
        .route("/api/server/status", get(control::status))
        .route("/api/server/schema", get(control::schema))
        .route("/api/server/start", post(control::start))
        .route("/api/server/stop", post(control::stop))
        .route("/api/server/attach", post(control::attach))
        .route("/api/complete", post(complete::complete))
        .route(
            "/api/chats",
            get(routes::list_chats).post(routes::create_chat),
        )
        .route("/api/chats/recover", post(routes::recover_chats))
        .route(
            "/api/chats/{id}",
            get(routes::get_chat)
                .put(routes::save_chat)
                .delete(routes::delete_chat),
        )
        .route("/api/chats/{id}/interrupt", post(routes::interrupt_chat))
        .route(
            "/api/settings",
            get(routes::get_settings).put(routes::put_settings),
        )
        .route("/api/open-external", post(routes::open_external))
        .fallback(routes::fallback)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(state.clone(), auth::guard))
        .with_state(state)
}
