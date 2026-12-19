//! Proxy to the currently attached inference server.
//!
//! Only metadata, model listing/loading and usage are proxied here. Completion
//! streaming lives in `complete` because it adds chat persistence. No client
//! headers, cookies or auth tokens are forwarded upstream.

use std::time::Duration;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::{ACCEPT, CONTENT_TYPE};
use axum::http::{HeaderValue, StatusCode};
use axum::response::Response;
use serde_json::Value;

use crate::routes::api_error;
use crate::state::{AppState, Upstream};

const PROXY_TIMEOUT: Duration = Duration::from_secs(30);

fn upstream_failure(error: &reqwest::Error) -> Response {
    api_error(
        StatusCode::BAD_GATEWAY,
        "upstream_unavailable",
        format!("inference server unavailable: {error}"),
    )
}

fn offline() -> Response {
    api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_offline",
        "no inference server is running; start one from the server panel",
    )
}

fn json_passthrough(status: StatusCode, body: bytes::Bytes) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

async fn proxy_get(state: &AppState, endpoint: &str) -> Response {
    let Some(upstream) = state.ensure_upstream().await else {
        return offline();
    };
    forward_get(&upstream, endpoint).await
}

async fn forward_get(upstream: &Upstream, endpoint: &str) -> Response {
    let request = upstream
        .client
        .get(upstream.url(endpoint))
        .timeout(PROXY_TIMEOUT)
        .header(ACCEPT, "application/json");
    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => return upstream_failure(&error),
    };
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    match response.bytes().await {
        Ok(body) => json_passthrough(status, body),
        Err(error) => upstream_failure(&error),
    }
}

/// Proxies `GET /oxide/v1/meta`.
pub(crate) async fn proxy_meta(State(state): State<AppState>) -> Response {
    proxy_get(&state, "/oxide/v1/meta").await
}

/// Proxies `GET /oxide/v1/models`.
pub(crate) async fn proxy_models(State(state): State<AppState>) -> Response {
    proxy_get(&state, "/oxide/v1/models").await
}

/// Proxies `GET /oxide/v1/usage`.
pub(crate) async fn proxy_usage(State(state): State<AppState>) -> Response {
    proxy_get(&state, "/oxide/v1/usage").await
}

/// Proxies `POST /oxide/v1/models/load`.
pub(crate) async fn proxy_load(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    let Some(upstream) = state.ensure_upstream().await else {
        return offline();
    };
    let request = upstream
        .client
        .post(upstream.url("/oxide/v1/models/load"))
        .timeout(PROXY_TIMEOUT)
        .header(ACCEPT, "application/json")
        .header(CONTENT_TYPE, "application/json")
        .json(&body);
    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => return upstream_failure(&error),
    };
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    match response.bytes().await {
        Ok(body) => json_passthrough(status, body),
        Err(error) => upstream_failure(&error),
    }
}
