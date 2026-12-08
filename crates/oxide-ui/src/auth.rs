//! Token auth, Host and Origin checks, and response security headers.

use axum::Json;
use axum::extract::{Request, State};
use axum::http::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
    ACCESS_CONTROL_MAX_AGE, AUTHORIZATION, CACHE_CONTROL, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE,
    COOKIE, HOST, ORIGIN, REFERRER_POLICY, SET_COOKIE, VARY,
};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::json;

use crate::error::UiError;
use crate::state::AppState;

/// Cookie carrying the per-launch browser token.
pub const COOKIE_NAME: &str = "oxide_ui";
/// Maximum JSON request body accepted by the UI host.
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Largest oversized body drained before returning 413 to authenticated clients.
const MAX_DRAIN_BYTES: u64 = 64 * 1024 * 1024;
/// Content-Security-Policy applied to every response.
pub const CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

/// Generates a 256-bit hex token without unsafe code.
pub(crate) fn generate_token() -> Result<String, UiError> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).map_err(|error| UiError::Random(error.to_string()))?;
    let mut token = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut token, "{byte:02x}");
    }
    Ok(token)
}

/// Compares two tokens without leaking a length or prefix timing signal.
pub(crate) fn secure_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    let mut diff = left.len() ^ right.len();
    let max = left.len().max(right.len());
    // Always touch every byte of the longer string.
    for index in 0..max {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        diff |= usize::from(a ^ b);
    }
    diff == 0
}

/// Checks that Host names loopback with the exact bound port.
pub(crate) fn host_is_valid(headers: &axum::http::HeaderMap, port: u16) -> bool {
    let values: Vec<_> = headers.get_all(HOST).iter().collect();
    if values.len() != 1 {
        return false;
    }
    let Ok(value) = values[0].to_str() else {
        return false;
    };
    host_value_is_valid(value, port)
}

pub(crate) fn host_value_is_valid(value: &str, port: u16) -> bool {
    let value = value.trim();
    let Some((host, port_text)) = value.rsplit_once(':') else {
        return false;
    };
    if port_text.is_empty() || !port_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    if port_text.parse::<u16>().ok() != Some(port) {
        return false;
    }
    ["127.0.0.1", "localhost", "[::1]"]
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
}

/// Checks that an Origin header matches the local UI origin.
pub(crate) fn origin_is_valid(origin: &str, port: u16) -> bool {
    let origin = origin.trim();
    ["127.0.0.1", "localhost"]
        .iter()
        .any(|host| origin.eq_ignore_ascii_case(&format!("http://{host}:{port}")))
}

fn header_authenticated(headers: &axum::http::HeaderMap, token: &str) -> bool {
    if let Some(value) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let value = value.trim();
        if let Some((scheme, candidate)) = value.split_once(' ') {
            if scheme.eq_ignore_ascii_case("bearer") && secure_eq(candidate.trim(), token) {
                return true;
            }
        }
        if secure_eq(value, token) {
            return true;
        }
    }
    headers
        .get("x-oxide-token")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|candidate| secure_eq(candidate.trim(), token))
}

fn cookie_token(headers: &axum::http::HeaderMap, token: &str) -> bool {
    for header in headers.get_all(COOKIE) {
        let Ok(value) = header.to_str() else {
            continue;
        };
        for pair in value.split(';') {
            let Some((name, candidate)) = pair.trim().split_once('=') else {
                continue;
            };
            if name.trim() == COOKIE_NAME && secure_eq(candidate.trim(), token) {
                return true;
            }
        }
    }
    false
}

fn query_token(query: Option<&str>) -> Option<&str> {
    let query = query?;
    for pair in query.split('&') {
        if let Some((key, value)) = pair.split_once('=') {
            if key == "token" {
                return Some(value);
            }
        }
    }
    None
}

/// Applies the standard security headers to a response.
pub(crate) fn apply_security_headers(response: &mut Response) {
    let headers = response.headers_mut();
    headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CONTENT_SECURITY_POLICY),
    );
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("DENY"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
}

fn reject(status: StatusCode, is_api: bool, kind: &str, message: &str) -> Response {
    let mut response = if is_api {
        (
            status,
            Json(json!({"error": {"message": message, "type": kind, "code": kind}})),
        )
            .into_response()
    } else {
        (
            status,
            [(CONTENT_TYPE, "text/plain; charset=utf-8")],
            message.to_string(),
        )
            .into_response()
    };
    apply_security_headers(&mut response);
    response
}

fn preflight(origin: &str) -> Response {
    let mut response = StatusCode::NO_CONTENT.into_response();
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(origin) {
        headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, value);
    }
    headers.insert(
        ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
    );
    headers.insert(
        ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type, Authorization, X-Oxide-Token"),
    );
    headers.insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("0"));
    headers.insert(VARY, HeaderValue::from_static("Origin"));
    apply_security_headers(&mut response);
    response
}

/// Middleware enforcing Host, Origin, token auth, body limit and headers.
pub(crate) async fn guard(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let is_api = path.starts_with("/api/");
    let headers = request.headers();

    // Every request must target the loopback UI origin and bound port.
    if !host_is_valid(headers, state.port) {
        return reject(
            StatusCode::BAD_REQUEST,
            is_api,
            "invalid_host",
            "Host must be loopback with the UI port",
        );
    }
    let content_length = headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());

    // Origin, when present, must always equal the UI origin.
    let origin_values: Vec<_> = headers.get_all(ORIGIN).iter().collect();
    let origin = if origin_values.is_empty() {
        None
    } else if origin_values.len() == 1 {
        match origin_values[0].to_str() {
            Ok(value) => Some(value),
            Err(_) => {
                return reject(
                    StatusCode::FORBIDDEN,
                    is_api,
                    "invalid_origin",
                    "Origin header is malformed",
                );
            }
        }
    } else {
        return reject(
            StatusCode::FORBIDDEN,
            is_api,
            "invalid_origin",
            "multiple Origin headers are not allowed",
        );
    };
    if let Some(origin) = origin {
        if !origin_is_valid(origin, state.port) {
            return reject(
                StatusCode::FORBIDDEN,
                is_api,
                "invalid_origin",
                "Origin does not match the UI origin",
            );
        }
    }
    if method == Method::OPTIONS {
        let Some(origin) = origin else {
            return reject(
                StatusCode::FORBIDDEN,
                is_api,
                "invalid_origin",
                "missing Origin header",
            );
        };
        return preflight(origin);
    }
    let requires_origin = !matches!(method, Method::GET | Method::HEAD);
    if requires_origin && origin.is_none() {
        return reject(
            StatusCode::FORBIDDEN,
            is_api,
            "invalid_origin",
            "missing Origin header",
        );
    }

    // Token comes from a header, the HttpOnly cookie, or the one-time bootstrap URL.
    let mut authenticated =
        header_authenticated(headers, &state.token) || cookie_token(headers, &state.token);
    let mut bootstrap = false;
    let is_bootstrap_path = path == "/" || path == "/auth";
    if matches!(method, Method::GET | Method::HEAD) && is_bootstrap_path {
        if let Some(token) = query_token(request.uri().query()) {
            if secure_eq(token, &state.token) {
                authenticated = true;
                bootstrap = true;
            }
        }
    }
    if !authenticated {
        let mut response = reject(
            StatusCode::UNAUTHORIZED,
            is_api,
            "unauthorized",
            "missing or invalid auth token",
        );
        response.headers_mut().insert(
            axum::http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer"),
        );
        return response;
    }

    // Oversized bodies are drained on authenticated requests so clients receive a clean 413.
    if let Some(length) = content_length.filter(|length| *length > MAX_BODY_BYTES as u64) {
        let mut response = reject(
            StatusCode::PAYLOAD_TOO_LARGE,
            is_api,
            "body_too_large",
            "request body exceeds the 4 MiB limit",
        );
        if length <= MAX_DRAIN_BYTES {
            let (_, body) = request.into_parts();
            let mut stream = body.into_data_stream();
            while stream.next().await.is_some() {}
        } else if let Ok(value) = HeaderValue::from_str("close") {
            response.headers_mut().insert(CONNECTION, value);
        }
        return response;
    }

    let mut response = next.run(request).await;
    if bootstrap {
        let cookie = format!(
            "{COOKIE_NAME}={}; HttpOnly; SameSite=Strict; Path=/",
            state.token
        );
        if let Ok(value) = HeaderValue::from_str(&cookie) {
            response.headers_mut().append(SET_COOKIE, value);
        }
    }
    apply_security_headers(&mut response);
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_comparison_handles_lengths_and_matches() {
        assert!(secure_eq("abc", "abc"));
        assert!(!secure_eq("abc", "abd"));
        assert!(!secure_eq("abc", "abcd"));
        assert!(!secure_eq("", "a"));
    }

    #[test]
    fn host_checks_require_loopback_and_the_bound_port() {
        assert!(host_value_is_valid("127.0.0.1:5555", 5555));
        assert!(host_value_is_valid("localhost:5555", 5555));
        assert!(host_value_is_valid("[::1]:5555", 5555));
        assert!(!host_value_is_valid("127.0.0.1", 5555));
        assert!(!host_value_is_valid("127.0.0.1:5556", 5555));
        assert!(!host_value_is_valid("evil.example:5555", 5555));
        assert!(!host_value_is_valid("127.0.0.1.evil:5555", 5555));
        assert!(!host_value_is_valid("127.0.0.1:notaport", 5555));
    }

    #[test]
    fn origin_checks_match_only_the_ui_origin() {
        assert!(origin_is_valid("http://127.0.0.1:5555", 5555));
        assert!(origin_is_valid("http://localhost:5555", 5555));
        assert!(!origin_is_valid("http://127.0.0.1:5556", 5555));
        assert!(!origin_is_valid("http://evil.example:5555", 5555));
        assert!(!origin_is_valid("https://127.0.0.1:5555", 5555));
        assert!(!origin_is_valid("null", 5555));
    }

    #[test]
    fn token_generation_is_hex_and_unique() {
        let first = generate_token().unwrap();
        let second = generate_token().unwrap();
        assert_eq!(first.len(), 64);
        assert!(first.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(first, second);
    }

    #[test]
    fn query_token_extracts_only_named_parameter() {
        assert_eq!(query_token(Some("a=1&token=abc&b=2")), Some("abc"));
        assert_eq!(query_token(Some("a=1")), None);
        assert_eq!(query_token(None), None);
        let _ = query_token(Some("token=abc"));
    }

    #[test]
    fn uri_path_has_no_authority_confusion() {
        let uri: axum::http::Uri = "/api/chats".parse().unwrap();
        assert_eq!(uri.path(), "/api/chats");
    }
}
