use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::ChatError;
use crate::model::DEFAULT_REASONING;
use crate::util::atomic_write;

/// Current on-disk settings schema version.
pub const SETTINGS_VERSION: u32 = 1;

/// Frontend preferences persisted in `~/.oxide/settings.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default = "default_settings_version")]
    pub version: u32,
    #[serde(default)]
    pub last_model: Option<String>,
    #[serde(default = "default_reasoning")]
    pub reasoning: String,
    #[serde(default)]
    pub last_server_url: Option<String>,
    #[serde(default)]
    pub window_width: Option<u32>,
    #[serde(default)]
    pub window_height: Option<u32>,
    #[serde(default)]
    pub window_maximized: Option<bool>,
}

fn default_settings_version() -> u32 {
    SETTINGS_VERSION
}

fn default_reasoning() -> String {
    DEFAULT_REASONING.to_string()
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: SETTINGS_VERSION,
            last_model: None,
            reasoning: default_reasoning(),
            last_server_url: None,
            window_width: None,
            window_height: None,
            window_maximized: None,
        }
    }
}

impl Settings {
    /// Loads settings, falling back to defaults when missing, corrupt, or newer.
    pub fn load(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        let Ok(bytes) = fs::read(path) else {
            return Self::default();
        };
        let Ok(mut settings) = serde_json::from_slice::<Settings>(&bytes) else {
            return Self::default();
        };
        // Unknown future versions fall back to defaults instead of partial parsing.
        if settings.version != SETTINGS_VERSION {
            return Self::default();
        }
        if settings.reasoning.trim().is_empty() {
            settings.reasoning = default_reasoning();
        }
        settings
    }

    /// Saves settings atomically, creating parent directories if needed.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ChatError> {
        let path = path.as_ref();
        let mut normalized = self.clone();
        normalized.version = SETTINGS_VERSION;
        if normalized.reasoning.trim().is_empty() {
            normalized.reasoning = default_reasoning();
        }
        let mut bytes = serde_json::to_vec_pretty(&normalized)?;
        bytes.push(b'\n');
        atomic_write(path, &bytes)
    }

    /// Resolves the default settings path through `OxidePaths`.
    pub fn default_path() -> Result<PathBuf, ChatError> {
        Ok(oxide_io::OxidePaths::discover()?.settings)
    }

    /// Loads settings from the default path.
    pub fn load_default() -> Result<Self, ChatError> {
        Ok(Self::load(Self::default_path()?))
    }

    /// Saves settings to the default path.
    pub fn save_default(&self) -> Result<(), ChatError> {
        self.save(Self::default_path()?)
    }
}
