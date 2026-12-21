//! Desktop frontend host for Oxide.
//!
//! The window is a thin Tauri shell around the shared loopback UI host.

#![allow(dead_code)]
#![deny(unsafe_code)]

use oxide_client::{Client, ClientConfig};
use oxide_io::OxidePaths;
use oxide_ui::{UiHost, UiHostConfig, UiHostInfo};

#[cfg(feature = "desktop")]
mod shell;

/// Errors surfaced while starting or stopping the desktop host.
#[derive(Debug, thiserror::Error)]
pub enum GuiError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("paths error: {0}")]
    Paths(#[from] oxide_io::IoError),
    #[error("inference client error: {0}")]
    Client(#[from] oxide_client::ClientError),
    #[error("UI host error: {0}")]
    Ui(#[from] oxide_ui::UiError),
    #[error("model lookup error: {0}")]
    Model(#[from] oxide_io::ModelLookupError),
    #[error("{0}")]
    Usage(String),
}

/// Command-line options shared by `oxide gui` and the desktop binary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuiOptions {
    /// Model query to load when attaching to an existing server.
    pub model: Option<String>,
    /// Inference server port to attach to or spawn.
    pub port: Option<u16>,
    /// Explicit inference server URL to attach to.
    pub server: Option<String>,
    /// Optional API key for server requests and spawning.
    pub api_key: Option<String>,
}

impl GuiOptions {
    /// Parses `--model`, `--port` and `--server`.
    ///
    /// # Errors
    /// Returns a usage error for unknown flags or invalid ports.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, GuiError> {
        let mut options = Self::default();
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            let mut value = |name: &str| -> Result<String, GuiError> {
                iter.next()
                    .ok_or_else(|| GuiError::Usage(format!("{name} needs a value")))
            };
            match arg.as_str() {
                "--model" => options.model = Some(value("--model")?),
                "--server" => options.server = Some(value("--server")?),
                "--api-key" => options.api_key = Some(value("--api-key")?),
                "--port" => {
                    let text = value("--port")?;
                    let port = text
                        .parse::<u16>()
                        .map_err(|_| GuiError::Usage(format!("invalid port `{text}`")))?;
                    options.port = Some(port);
                }
                other => return Err(GuiError::Usage(format!("unknown argument `{other}`"))),
            }
        }
        Ok(options)
    }
}

/// A running UI host together with the inference client it proxies.
pub struct RunningHost {
    client: Client,
    info: UiHostInfo,
}

impl RunningHost {
    /// Connects to or spawns the inference server, then starts the UI host.
    ///
    /// # Errors
    /// Returns discovery, startup, model loading, or UI host errors.
    pub async fn start(options: &GuiOptions) -> Result<Self, GuiError> {
        let paths = OxidePaths::discover()?;
        paths.ensure()?;
        let api_key = options
            .api_key
            .clone()
            .or_else(|| std::env::var("OXIDE_API_KEY").ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        let mut config = ClientConfig::new()
            .with_paths(paths.clone())
            .with_port(options.port.unwrap_or(1234))
            .with_api_key(api_key.clone());
        if let Some(url) = options.server.as_deref() {
            config = config.with_base_url(url);
        }
        let client = if options.server.is_some() {
            Client::connect_or_spawn_with("", config).await?
        } else if let Some(query) = options.model.as_deref() {
            Client::connect_or_spawn_with(query, config).await?
        } else if let Some(found) = oxide_client::find_server_with_options(
            &paths,
            options.port,
            std::time::Duration::from_millis(500),
            api_key.as_deref(),
        )
        .await?
        {
            Client::attach_with_key(found.base_url, api_key.as_deref())?
        } else {
            let entries = paths.discover_models();
            let first = entries.first().ok_or_else(|| {
                GuiError::Usage("no local models found; pass --model or start oxide serve".into())
            })?;
            Client::connect_or_spawn_with(&first.name, config).await?
        };
        if let Some(query) = options.model.as_deref() {
            let resolved = paths.resolve_model(query)?;
            let want = resolved.path.display().to_string();
            let meta = client.meta().await?;
            let matches = meta
                .active()
                .is_some_and(|active| active.path == want && active.status != "error");
            if !matches {
                client.load_model(query, None, None).await?;
            }
        }
        let info = UiHost::start(UiHostConfig {
            paths: Some(paths),
            server_url: Some(client.server_url().to_string()),
            port: None,
            api_key,
            bin: None,
        })
        .await?;
        Ok(Self { client, info })
    }

    /// Bootstrap URL including the one-time token.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.info.url
    }

    /// Local UI origin without the token.
    #[must_use]
    pub fn local_url(&self) -> &str {
        self.info.local_url()
    }

    /// Stops the UI host, then stops an owned inference server.
    pub async fn shutdown(self) {
        self.info.shutdown().await;
        if let Err(error) = self.client.shutdown() {
            eprintln!("warning: {error}");
        }
    }
}

/// Entry point used by the desktop binary.
///
/// # Errors
/// Returns a startup error when the window or host cannot start.
pub fn run(options: GuiOptions) -> Result<(), GuiError> {
    #[cfg(feature = "desktop")]
    {
        shell::run(options)
    }
    #[cfg(not(feature = "desktop"))]
    {
        let _ = options;
        Err(GuiError::Usage(
            "desktop shell was not built; rebuild with default features".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontend_flags() {
        let options = GuiOptions::parse([
            "--model".to_string(),
            "qwen".to_string(),
            "--port".to_string(),
            "1234".to_string(),
        ])
        .unwrap();
        assert_eq!(options.model.as_deref(), Some("qwen"));
        assert_eq!(options.port, Some(1234));
        let with_key = GuiOptions::parse(["--api-key".to_string(), "secret".to_string()]).unwrap();
        assert_eq!(with_key.api_key.as_deref(), Some("secret"));
        assert!(GuiOptions::parse(["--port".to_string(), "nope".to_string()]).is_err());
        assert!(GuiOptions::parse(["--unknown".to_string()]).is_err());
    }
}
