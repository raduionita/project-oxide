//! Authenticated server control routes for the local UI.

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use oxide_client::{ServeConfig, ServerStatus};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::routes::api_error;
use crate::state::AppState;

/// Hostname and port pair offered when the panel opens.
#[derive(Debug, Deserialize, Default)]
pub struct StartRequest {
    /// Full serve configuration; defaults fill missing fields.
    #[serde(flatten)]
    pub config: ServeConfig,
    /// Model chosen from the local inventory, as an alternative to `config.model`.
    #[serde(default)]
    pub local_model: Option<String>,
}

/// Optional key supplied alongside an attach request.
#[derive(Debug, Deserialize, Default)]
pub struct AttachRequest {
    /// External inference server base URL.
    pub server: Option<String>,
    /// Write-only API key for that server.
    #[serde(default)]
    pub api_key: Option<String>,
}

/// Returns the live server status, refreshing discovery when idle.
pub(crate) async fn status(State(state): State<AppState>) -> Response {
    let status = state.refresh().await;
    Json(status_value(&state, status)).into_response()
}

/// Returns the schema describing every panel field.
pub(crate) async fn schema(State(state): State<AppState>) -> Response {
    Json(schema_value(&state)).into_response()
}

/// Starts an interface-owned server from a structured configuration.
pub(crate) async fn start(
    State(state): State<AppState>,
    Json(body): Json<StartRequest>,
) -> Response {
    let mut config = body.config;
    if let Some(local) = body.local_model.as_deref().map(str::trim) {
        if !local.is_empty() && config.model.is_none() && config.path.is_none() {
            if local.contains('/') && std::path::Path::new(local).is_dir() {
                config.path = Some(std::path::PathBuf::from(local));
            } else {
                config.model = Some(local.to_string());
            }
        }
    }
    if let Err(error) = config.validate(true) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_config", error.to_string());
    }
    let key = config.api_key.clone().filter(|key| !key.trim().is_empty());
    match state.controller.start(&config) {
        Ok(status) => {
            state.set_key(key.clone());
            state.set_target(status.base_url.as_deref(), key.as_deref());
            Json(status_value(&state, status)).into_response()
        }
        Err(error) => api_error(StatusCode::BAD_REQUEST, "start_failed", error.to_string()),
    }
}

/// Stops the interface-owned server when present.
pub(crate) async fn stop(State(state): State<AppState>) -> Response {
    match state.controller.stop().await {
        Ok(_) => {
            state.clear_target();
            Json(status_value(&state, ServerStatus::off())).into_response()
        }
        Err(error) => api_error(StatusCode::BAD_GATEWAY, "stop_failed", error.to_string()),
    }
}

/// Replaces the attach URL and key used for external servers.
pub(crate) async fn attach(
    State(state): State<AppState>,
    Json(body): Json<AttachRequest>,
) -> Response {
    let server = match body.server.as_deref().map(str::trim) {
        Some(value) if !value.is_empty() => Some(value.to_string()),
        _ => None,
    };
    let key = body.api_key.filter(|key| !key.trim().is_empty());
    state.set_key(key);
    let Some(server) = server else {
        return Json(status_value(&state, state.refresh().await)).into_response();
    };
    match state.attach(server).await {
        Ok(status) => Json(status_value(&state, status)).into_response(),
        Err(error) => api_error(StatusCode::BAD_REQUEST, "invalid_attach", error.to_string()),
    }
}

fn status_value(state: &AppState, status: ServerStatus) -> Value {
    let mut value = serde_json::to_value(&status).unwrap_or_else(|_| json!({"state": "off"}));
    if let Some(object) = value.as_object_mut() {
        object.insert("has_key".into(), json!(state.has_key()));
    }
    value
}

fn schema_value(state: &AppState) -> Value {
    let target = state
        .explicit()
        .map(|server| json!({"server": server, "explicit": true}))
        .unwrap_or(Value::Null);
    let mut models: Vec<Value> = state
        .paths
        .discover_models()
        .into_iter()
        .map(|model| {
            json!({
                "id": model.name,
                "path": model.path.to_string_lossy(),
                "size": model.size,
                "repo": model.repo_id,
            })
        })
        .collect();
    models.sort_by(|left, right| {
        left.get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .cmp(right.get("id").and_then(Value::as_str).unwrap_or_default())
    });
    json!({
        "defaults": ServeConfig::default(),
        "models": models,
        "target": target,
        "groups": serve_groups(),
        "reasoning_levels": crate::REASONING_LEVELS,
    })
}

fn serve_groups() -> Value {
    json!([
        {
            "title": "Model",
            "fields": [
                {"name": "model", "label": "Model", "kind": "model", "help": "Hugging Face repo or local name"},
                {"name": "path", "label": "Local path", "kind": "path", "help": "Explicit model directory"},
                {"name": "draft", "label": "Draft model", "kind": "text", "help": "Optional speculative draft"},
                {"name": "lora", "label": "LoRA adapter", "kind": "text", "help": "Optional adapter repo"}
            ]
        },
        {
            "title": "Server",
            "fields": [
                {"name": "host", "label": "Host", "kind": "text", "default": "127.0.0.1"},
                {"name": "port", "label": "Port", "kind": "number", "default": 1234},
                {"name": "capacity", "label": "Concurrent slots", "kind": "number", "default": 4},
                {"name": "max_context", "label": "Max context", "kind": "text", "help": "Empty auto-fits to memory"},
                {"name": "seed", "label": "Seed", "kind": "number", "default": 42}
            ]
        },
        {
            "title": "Reasoning",
            "fields": [
                {"name": "reasoning", "label": "Reasoning level", "kind": "reasoning"},
                {"name": "thinking", "label": "Thinking", "kind": "select", "options": ["on", "off", "auto"], "default": "on"}
            ]
        },
        {
            "title": "Limits",
            "fields": [
                {"name": "max_memory", "label": "Max memory", "kind": "text"},
                {"name": "max_metal", "label": "Max Metal memory", "kind": "text"},
                {"name": "allow_reference_fallback", "label": "Allow reference path", "kind": "toggle"},
                {"name": "force_path", "label": "Force path", "kind": "select", "options": ["", "qwen4", "reference"]}
            ]
        },
        {
            "title": "Logging",
            "fields": [
                {"name": "log_dir", "label": "Log directory", "kind": "path"},
                {"name": "no_log", "label": "Disable run logs", "kind": "toggle"}
            ]
        },
        {
            "title": "Security",
            "fields": [
                {"name": "api_key", "label": "API key", "kind": "password", "help": "Write-only, passed via environment"}
            ]
        }
    ])
}
