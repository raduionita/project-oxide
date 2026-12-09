//! Tauri adapter.
//!
//! The adapter is deliberately thin: both commands call the same [`Backend`] the
//! tests drive, so the window cannot behave differently from the protocol. Model
//! discovery is the same `OxidePaths::discover_models` the CLI uses, which keeps
//! the two frontends looking at one list.

use std::sync::Mutex;

use oxide_io::OxidePaths;
use tauri::State;

use crate::ipc::{Backend, Command, Event, ModelInfo, Snapshot};

/// Managed state behind the two commands.
pub struct Shell {
    backend: Mutex<Backend>,
}

impl Shell {
    /// Wraps a backend.
    #[must_use]
    pub fn new(backend: Backend) -> Self {
        Self {
            backend: Mutex::new(backend),
        }
    }
}

/// Applies one command and returns the resulting event.
///
/// # Errors
/// Returns the rejection text when the command is not valid in this state.
#[tauri::command]
fn command(state: State<'_, Shell>, command: Command) -> Result<Event, String> {
    let mut backend = state
        .backend
        .lock()
        .map_err(|_| "interface state is poisoned".to_string())?;
    backend.dispatch(command).map_err(|error| error.to_string())
}

/// Returns the current projection.
///
/// # Errors
/// Returns an error when the state lock is poisoned.
#[tauri::command]
fn snapshot(state: State<'_, Shell>) -> Result<Snapshot, String> {
    let backend = state
        .backend
        .lock()
        .map_err(|_| "interface state is poisoned".to_string())?;
    Ok(backend.snapshot())
}

/// The models the picker offers.
#[must_use]
pub fn discover_models() -> Vec<ModelInfo> {
    let Ok(paths) = OxidePaths::discover() else {
        return Vec::new();
    };
    paths
        .discover_models()
        .into_iter()
        .map(|entry| ModelInfo {
            path: entry.path.display().to_string(),
            name: entry.name,
            bytes: entry.size,
            quant: match entry.kind {
                oxide_io::StoreKind::Oxide => "repacked".to_string(),
                oxide_io::StoreKind::HuggingFace => "hf".to_string(),
            },
        })
        .collect()
}

/// Opens the window.
///
/// # Errors
/// Returns the runtime error from Tauri when the webview cannot start.
pub fn run() -> Result<(), tauri::Error> {
    let backend = Backend::new(discover_models());
    tauri::Builder::default()
        .manage(Shell::new(backend))
        .invoke_handler(tauri::generate_handler![command, snapshot])
        .run(tauri::generate_context!())
}
