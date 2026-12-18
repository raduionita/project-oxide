//! Static assets, chat routes, settings routes and external link handling.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Redirect, Response};
use oxide_chats::{Chat, ChatError, SETTINGS_VERSION, Settings};
use serde::Deserialize;
use serde_json::json;

use crate::assets::{self, Asset};
use crate::error::UiError;
use crate::state::AppState;

/// Reasonings levels accepted by the UI and inference server.
pub const REASONING_LEVELS: &[&str] = &["none", "low", "medium", "high", "xhigh", "max"];

/// Builds a JSON API error response.
pub(crate) fn api_error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": kind,
                "code": kind,
            }
        })),
    )
        .into_response()
}

/// Maps storage errors onto HTTP API responses.
pub(crate) fn chat_error(error: ChatError) -> Response {
    match error {
        ChatError::InvalidId(_) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_chat_id",
            "chat id contains unsupported characters",
        ),
        ChatError::NotFound(id) => api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("chat {id} not found"),
        ),
        ChatError::MessageNotFound { message_id, .. } => api_error(
            StatusCode::NOT_FOUND,
            "message_not_found",
            format!("message {message_id} not found"),
        ),
        ChatError::NotAssistant { message_id, .. } => api_error(
            StatusCode::BAD_REQUEST,
            "not_assistant",
            format!("message {message_id} is not an assistant message"),
        ),
        ChatError::Conflict {
            expected,
            current_revision,
            current,
        } => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": {
                    "message": "chat was modified elsewhere; reload before saving",
                    "type": "conflict",
                    "code": "conflict",
                },
                "expected": expected,
                "current_revision": current_revision,
                "current": *current,
            })),
        )
            .into_response(),
        ChatError::Locked(id) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "chat_locked",
            format!("chat {id} is busy"),
        ),
        ChatError::UnsupportedVersion { found, supported } => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unsupported_version",
            format!("unsupported chat version {found}; supported version is {supported}"),
        ),
        ChatError::Corrupt { id, message } => api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "corrupt_chat",
            format!("corrupt chat {id}: {message}"),
        ),
        ChatError::Io { source, .. } => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "storage_error",
            format!("storage write failed: {source}"),
        ),
        ChatError::Paths(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "storage_error",
            format!("oxide paths failed: {error}"),
        ),
        ChatError::Json(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "storage_error",
            format!("json failed: {error}"),
        ),
    }
}

/// Validates a chat id before it reaches the store or filesystem.
#[must_use]
pub(crate) fn valid_chat_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Normalizes a reasoning effort label to its canonical form.
#[must_use]
pub(crate) fn normalize_reasoning(value: &str) -> Option<String> {
    let normalized = match value.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" => "none".to_string(),
        "minimal" | "low" => "low".to_string(),
        "med" | "medium" => "medium".to_string(),
        "high" => "high".to_string(),
        "xhigh" | "x-high" | "extra-high" => "xhigh".to_string(),
        "max" => "max".to_string(),
        _ => return None,
    };
    REASONING_LEVELS
        .contains(&normalized.as_str())
        .then_some(normalized)
}

fn invalid_chat_id() -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "invalid_chat_id",
        "chat id must be 1-128 ASCII letters, digits, '-' or '_'",
    )
}

fn asset_response(asset: Asset) -> Response {
    (
        StatusCode::OK,
        [(CONTENT_TYPE, asset.content_type)],
        asset.body,
    )
        .into_response()
}

/// Serves the main document.
pub(crate) async fn index() -> Response {
    assets::lookup("/").map_or_else(not_found, asset_response)
}

/// Redirects the bootstrap route to the clean document URL.
pub(crate) async fn auth_redirect() -> Response {
    Redirect::to("/").into_response()
}

/// Serves one explicit embedded asset or a 404.
pub(crate) async fn static_asset(uri: Uri) -> Response {
    let path = uri.path();
    // Traversal-shaped requests never touch the asset table.
    if path.contains("..") || path.contains('\\') || path.contains("%2e") || path.contains("%2E") {
        return not_found();
    }
    assets::lookup(path).map_or_else(not_found, asset_response)
}

/// Handles unknown routes while keeping API errors JSON-shaped.
pub(crate) async fn fallback(uri: Uri) -> Response {
    if uri.path().starts_with("/api/") {
        return api_error(StatusCode::NOT_FOUND, "not_found", "unknown API route");
    }
    static_asset(uri).await
}

fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        [(CONTENT_TYPE, "text/plain; charset=utf-8")],
        "not found",
    )
        .into_response()
}

/// Lists recent chats with skipped-file warnings.
pub(crate) async fn list_chats(State(state): State<AppState>) -> Response {
    match state.store.recent() {
        Ok(recent) => Json(json!({
            "chats": recent.chats,
            "warnings": recent.warnings,
        }))
        .into_response(),
        Err(error) => chat_error(error),
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CreateChatRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) content: Option<String>,
}

/// Creates an empty chat, or a chat seeded with a first user message.
pub(crate) async fn create_chat(
    State(state): State<AppState>,
    payload: Option<Json<CreateChatRequest>>,
) -> Response {
    let request = payload.map(|Json(value)| value).unwrap_or_default();
    let has_content = request
        .content
        .as_deref()
        .is_some_and(|content| !content.trim().is_empty());
    let result = if has_content {
        state.store.create_with_user(
            request.model.as_deref(),
            request.content.as_deref().unwrap_or(""),
        )
    } else {
        state.store.create_chat(request.model.as_deref())
    };
    match result {
        Ok(chat) => (StatusCode::CREATED, Json(chat)).into_response(),
        Err(error) => chat_error(error),
    }
}

/// Loads one chat.
pub(crate) async fn get_chat(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if !valid_chat_id(&id) {
        return invalid_chat_id();
    }
    match state.store.load(&id) {
        Ok(chat) => Json(chat).into_response(),
        Err(error) => chat_error(error),
    }
}

/// Saves one chat with optimistic revision checking.
pub(crate) async fn save_chat(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(mut chat): Json<Chat>,
) -> Response {
    if !valid_chat_id(&id) {
        return invalid_chat_id();
    }
    if chat.id != id {
        return api_error(
            StatusCode::BAD_REQUEST,
            "chat_id_mismatch",
            "body chat id must match the route",
        );
    }
    match state.store.save(&mut chat) {
        Ok(()) => Json(chat).into_response(),
        Err(error) => chat_error(error),
    }
}

/// Deletes one chat.
pub(crate) async fn delete_chat(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if !valid_chat_id(&id) {
        return invalid_chat_id();
    }
    match state.store.delete(&id) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(error) => chat_error(error),
    }
}

/// Cancels an active stream and marks leftover streaming messages interrupted.
pub(crate) async fn interrupt_chat(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    if !valid_chat_id(&id) {
        return invalid_chat_id();
    }
    let sender = state
        .active
        .lock()
        .ok()
        .and_then(|map| map.get(&id).cloned());
    if let Some(sender) = sender {
        let _ = sender.send(true);
    }
    match state.store.recover_interrupted(&id) {
        Ok(chat) => Json(chat).into_response(),
        Err(error) => chat_error(error),
    }
}

/// Recovers every interrupted chat.
pub(crate) async fn recover_chats(State(state): State<AppState>) -> Response {
    match state.store.recover_all() {
        Ok(recovery) => Json(json!({
            "chats": recovery.chats,
            "messages_interrupted": recovery.messages_interrupted,
            "warnings": recovery.warnings,
        }))
        .into_response(),
        Err(error) => chat_error(error),
    }
}

/// Loads frontend settings.
pub(crate) async fn get_settings(State(state): State<AppState>) -> Response {
    let settings = Settings::load(&state.settings_path);
    let mut value = serde_json::to_value(settings).unwrap_or_else(|_| json!({}));
    if let Some(object) = value.as_object_mut() {
        object.insert("_is_default".into(), json!(!state.settings_path.exists()));
    }
    Json(value).into_response()
}

/// Saves frontend settings after validating reasoning effort.
pub(crate) async fn put_settings(
    State(state): State<AppState>,
    Json(mut settings): Json<Settings>,
) -> Response {
    let reasoning = settings.reasoning.trim();
    let normalized = if reasoning.is_empty() {
        oxide_chats::DEFAULT_REASONING.to_string()
    } else {
        match normalize_reasoning(reasoning) {
            Some(value) => value,
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_reasoning",
                    "reasoning must be none, low, medium, high, xhigh or max",
                );
            }
        }
    };
    settings.version = SETTINGS_VERSION;
    settings.reasoning = normalized;
    match settings.save(&state.settings_path) {
        Ok(()) => Json(settings).into_response(),
        Err(error) => chat_error(error),
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenExternalRequest {
    pub(crate) url: String,
}

/// Validates an external URL for opening in the system browser.
pub(crate) fn validate_external_url(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 4096 {
        return Err("url length is out of range");
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("url contains whitespace or control characters");
    }
    let url = reqwest::Url::parse(trimmed).map_err(|_| "url is not valid")?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("only http and https urls can be opened");
    }
    if url.host_str().is_none() {
        return Err("url has no host");
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("url must not contain credentials");
    }
    Ok(url.to_string())
}

/// Opens one URL with the platform browser launcher without a shell.
pub(crate) fn open_in_browser(url: &str) -> Result<(), UiError> {
    #[cfg(target_os = "macos")]
    let mut command = std::process::Command::new("open");
    #[cfg(target_os = "linux")]
    let mut command = std::process::Command::new("xdg-open");
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    return Err(UiError::Browser(
        "no browser launcher on this platform".into(),
    ));
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        command
            .arg(url)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map(|_| ())
            .map_err(|error| UiError::Browser(error.to_string()))
    }
}

/// Opens an external http/https link in the default browser.
pub(crate) async fn open_external(Json(request): Json<OpenExternalRequest>) -> Response {
    let url = match validate_external_url(&request.url) {
        Ok(url) => url,
        Err(message) => {
            return api_error(StatusCode::BAD_REQUEST, "invalid_url", message);
        }
    };
    match open_in_browser(&url) {
        Ok(()) => Json(json!({"opened": true})).into_response(),
        Err(error) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "browser_error",
            error.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_ids_are_strict() {
        assert!(valid_chat_id("chat-1_abc"));
        assert!(!valid_chat_id(""));
        assert!(!valid_chat_id("../escape"));
        assert!(!valid_chat_id("a/b"));
        assert!(!valid_chat_id("bad.id"));
        assert!(!valid_chat_id(&"a".repeat(129)));
    }

    #[test]
    fn reasoning_levels_normalize_or_reject() {
        assert_eq!(normalize_reasoning(" High ").as_deref(), Some("high"));
        assert_eq!(normalize_reasoning("off").as_deref(), Some("none"));
        assert_eq!(normalize_reasoning("max").as_deref(), Some("max"));
        assert_eq!(normalize_reasoning("xhigh").as_deref(), Some("xhigh"));
        assert!(normalize_reasoning("extreme").is_none());
    }

    #[test]
    fn external_urls_allow_only_http_and_https() {
        assert_eq!(
            validate_external_url("https://example.com/docs?q=1").unwrap(),
            "https://example.com/docs?q=1"
        );
        assert_eq!(
            validate_external_url("http://example.com").unwrap(),
            "http://example.com/"
        );
        assert!(validate_external_url("javascript:alert(1)").is_err());
        assert!(validate_external_url("file:///etc/passwd").is_err());
        assert!(validate_external_url("data:text/html,hi").is_err());
        assert!(validate_external_url("-a").is_err());
        assert!(validate_external_url("https://user:pass@example.com").is_err());
        assert!(validate_external_url("https://example.com/\nfoo").is_err());
        assert!(validate_external_url("").is_err());
    }
}
