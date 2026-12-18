use std::time::Duration;

use reqwest::{Response, StatusCode};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::ClientError;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

/// Trims trailing slashes from a base URL.
pub(crate) fn normalize_base_url(base_url: &str) -> String {
    base_url.trim().trim_end_matches('/').to_owned()
}

/// Builds a loopback-friendly HTTP client without system proxy use.
pub(crate) fn build_http_client(connect_timeout: Duration) -> Result<reqwest::Client, ClientError> {
    build_http_client_with_key(connect_timeout, None)
}

/// Builds an HTTP client carrying optional bearer authentication.
pub(crate) fn build_http_client_with_key(
    connect_timeout: Duration,
    api_key: Option<&str>,
) -> Result<reqwest::Client, ClientError> {
    let mut builder = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(connect_timeout);
    if let Some(key) = api_key.filter(|key| !key.trim().is_empty()) {
        let mut headers = reqwest::header::HeaderMap::new();
        let value = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", key.trim()))
            .map_err(|_| {
                ClientError::Config("API key contains invalid header characters".into())
            })?;
        headers.insert(reqwest::header::AUTHORIZATION, value);
        builder = builder.default_headers(headers);
    }
    builder.build().map_err(ClientError::Http)
}

pub(crate) fn default_http_client_with_key(
    api_key: Option<&str>,
) -> Result<reqwest::Client, ClientError> {
    build_http_client_with_key(DEFAULT_CONNECT_TIMEOUT, api_key)
}

/// Converts a non-success response into a status error with the server message.
pub(crate) async fn ensure_success(response: Response) -> Result<Response, ClientError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    let message = extract_error_message(&body).unwrap_or_else(|| fallback_message(status, &body));
    Err(ClientError::HttpStatus {
        status: status.as_u16(),
        message,
    })
}

/// Reads a JSON response body with clear parse errors.
pub(crate) async fn parse_json<T: DeserializeOwned>(response: Response) -> Result<T, ClientError> {
    let text = response.text().await?;
    serde_json::from_str(&text).map_err(ClientError::Json)
}

fn fallback_message(status: StatusCode, body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        status
            .canonical_reason()
            .unwrap_or("request failed")
            .to_owned()
    } else {
        let compact = trimmed.replace(['\r', '\n'], " ");
        if compact.chars().count() > 400 {
            let head: String = compact.chars().take(400).collect();
            format!("{head}...")
        } else {
            compact
        }
    }
}

fn extract_error_message(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    for pointer in ["/error/message", "/error", "/message", "/detail"] {
        let Some(found) = value.pointer(pointer) else {
            continue;
        };
        if let Some(text) = found
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            return Some(text.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_nested_error_messages() {
        let body = r#"{"error":{"message":"model busy","type":"conflict"}}"#;
        assert_eq!(extract_error_message(body).as_deref(), Some("model busy"));
        assert_eq!(
            extract_error_message(r#"{"error":"denied"}"#).as_deref(),
            Some("denied")
        );
        assert_eq!(extract_error_message("plain text"), None);
    }

    #[test]
    fn base_url_trailing_slashes_are_trimmed() {
        assert_eq!(
            normalize_base_url(" http://127.0.0.1:1234/// "),
            "http://127.0.0.1:1234"
        );
    }
}
