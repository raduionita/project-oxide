//! Shared serve configuration used by the CLI and interface server panel.

use std::ffi::OsString;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::ClientError;

const REASONING_LEVELS: [&str; 6] = ["none", "low", "medium", "high", "xhigh", "max"];
const THINKING_MODES: [&str; 3] = ["on", "off", "auto"];

/// Complete configuration for an `oxide serve` process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServeConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_capacity")]
    pub capacity: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context: Option<String>,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub allow_reference_fallback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_metal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_dir: Option<PathBuf>,
    #[serde(default)]
    pub no_log: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default = "default_thinking")]
    pub thinking: String,
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            path: None,
            model: None,
            host: default_host(),
            port: default_port(),
            capacity: default_capacity(),
            max_context: None,
            seed: default_seed(),
            allow_reference_fallback: false,
            force_path: None,
            max_memory: None,
            max_metal: None,
            log_dir: None,
            no_log: false,
            draft: None,
            lora: None,
            reasoning: None,
            thinking: default_thinking(),
            api_key: None,
        }
    }
}

impl ServeConfig {
    /// Validates fields before spawning an owned server.
    ///
    /// # Errors
    /// Returns [`ClientError::Config`] for invalid combinations or values.
    pub fn validate(&self, owned: bool) -> Result<(), ClientError> {
        if self.path.is_some() && self.model.is_some() {
            return Err(ClientError::Config(
                "model and path cannot be used together".into(),
            ));
        }
        if self.host.trim().is_empty() {
            return Err(ClientError::Config("host is empty".into()));
        }
        if owned && self.port == 0 {
            return Err(ClientError::Config(
                "a managed server requires a fixed non-zero port".into(),
            ));
        }
        if self.capacity == 0 {
            return Err(ClientError::Config("capacity must be at least 1".into()));
        }
        if let Some(reasoning) = self.reasoning.as_deref() {
            let value = reasoning.trim().to_ascii_lowercase();
            let value = if value == "off" { "none" } else { &value };
            if !REASONING_LEVELS.contains(&value) {
                return Err(ClientError::Config(format!(
                    "invalid reasoning level `{reasoning}`; expected none, low, medium, high, xhigh or max"
                )));
            }
        }
        if !THINKING_MODES.contains(&self.thinking.trim().to_ascii_lowercase().as_str()) {
            return Err(ClientError::Config(format!(
                "invalid thinking mode `{}`; expected on, off or auto",
                self.thinking
            )));
        }
        for (name, value) in [
            ("max_context", self.max_context.as_deref()),
            ("max_memory", self.max_memory.as_deref()),
            ("max_metal", self.max_metal.as_deref()),
        ] {
            if let Some(value) = value {
                let value = value.trim();
                if value.is_empty()
                    || !value
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == '.' || ch == ' ')
                {
                    return Err(ClientError::Config(format!("invalid {name} `{value}`")));
                }
            }
        }
        Ok(())
    }

    /// Builds the `oxide serve` argument vector, excluding the executable.
    #[must_use]
    pub fn args(&self) -> Vec<OsString> {
        let mut args = vec![OsString::from("serve")];
        if let Some(path) = &self.path {
            args.push(path.as_os_str().to_os_string());
        }
        if let Some(model) = self
            .model
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--model".into());
            args.push(model.into());
        }
        args.push("--host".into());
        args.push(self.host.clone().into());
        args.push("--port".into());
        args.push(self.port.to_string().into());
        args.push("--capacity".into());
        args.push(self.capacity.to_string().into());
        args.push("--seed".into());
        args.push(self.seed.to_string().into());
        if let Some(value) = self
            .max_context
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--max-context".into());
            args.push(value.into());
        }
        if self.allow_reference_fallback {
            args.push("--allow-reference-fallback".into());
        }
        if let Some(value) = self
            .force_path
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--force-path".into());
            args.push(value.into());
        }
        if let Some(value) = self
            .max_memory
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--max-memory".into());
            args.push(value.into());
        }
        if let Some(value) = self
            .max_metal
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--max-metal".into());
            args.push(value.into());
        }
        if let Some(path) = &self.log_dir {
            args.push("--log-dir".into());
            args.push(path.as_os_str().to_os_string());
        }
        if self.no_log {
            args.push("--no-log".into());
        }
        if let Some(value) = self
            .draft
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--draft".into());
            args.push(value.into());
        }
        if let Some(value) = self
            .lora
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--lora".into());
            args.push(value.into());
        }
        if let Some(value) = self
            .reasoning
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--reasoning".into());
            args.push(value.into());
        }
        args.push("--thinking".into());
        args.push(self.thinking.clone().into());
        args
    }
}

fn default_host() -> String {
    "127.0.0.1".into()
}

fn default_port() -> u16 {
    1234
}

fn default_capacity() -> usize {
    4
}

fn default_seed() -> u64 {
    42
}

fn default_thinking() -> String {
    "on".into()
}
