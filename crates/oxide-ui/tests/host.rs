use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use oxide_chats::{ChatStore, MessageState};
use oxide_io::OxidePaths;
use oxide_ui::{MAX_BODY_BYTES, UiHost, UiHostConfig, UiHostInfo};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

struct TempHome {
    paths: OxidePaths,
}

impl TempHome {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos());
        let root =
            std::env::temp_dir().join(format!("oxide-ui-{tag}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let paths = OxidePaths {
            home: root.clone(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        };
        paths.ensure().unwrap();
        Self { paths }
    }
}

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.paths.home);
    }
}

#[derive(Clone, Copy)]
enum CompleteMode {
    Success,
    Error400,
    MidstreamDrop,
}

#[derive(Clone)]
struct MockState {
    captured: Arc<Mutex<Vec<(String, HeaderMap)>>>,
    bodies: Arc<Mutex<Vec<Value>>>,
    mode: CompleteMode,
    required_auth: Option<String>,
}

impl MockState {
    fn record(&self, name: &str, headers: &HeaderMap) {
        self.captured
            .lock()
            .unwrap()
            .push((name.to_string(), headers.clone()));
    }

    fn record_body(&self, body: Value) {
        self.bodies.lock().unwrap().push(body);
    }
}

struct MockServer {
    base: String,
    state: MockState,
    shutdown: Option<oneshot::Sender<()>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl MockServer {
    fn captured_headers(&self) -> Vec<(String, HeaderMap)> {
        self.state.captured.lock().unwrap().clone()
    }

    fn bodies(&self) -> Vec<Value> {
        self.state.bodies.lock().unwrap().clone()
    }

    async fn stop(mut self) {
        if let Some(sender) = self.shutdown.take() {
            let _ = sender.send(());
        }
        if let Some(join) = self.join.take() {
            let _ = join.await;
        }
    }
}

async fn spawn_mock(mode: CompleteMode) -> MockServer {
    spawn_mock_on(0, mode).await
}

async fn spawn_mock_on(port: u16, mode: CompleteMode) -> MockServer {
    spawn_mock_auth_on(port, mode, None).await
}

async fn spawn_mock_auth(mode: CompleteMode, key: &str) -> MockServer {
    spawn_mock_auth_on(0, mode, Some(key.to_string())).await
}

async fn spawn_mock_auth_on(
    port: u16,
    mode: CompleteMode,
    required_auth: Option<String>,
) -> MockServer {
    let state = MockState {
        captured: Arc::new(Mutex::new(Vec::new())),
        bodies: Arc::new(Mutex::new(Vec::new())),
        mode,
        required_auth,
    };
    let app = Router::new()
        .route("/oxide/v1/meta", get(mock_meta))
        .route("/oxide/v1/models", get(mock_models))
        .route("/oxide/v1/usage", get(mock_usage))
        .route("/oxide/v1/models/load", post(mock_load))
        .route("/oxide/v1/complete", post(mock_complete))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            upstream_auth,
        ))
        .with_state(state.clone());
    let listener = TcpListener::bind(("127.0.0.1", port)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (shutdown, rx) = oneshot::channel::<()>();
    let join = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    MockServer {
        base: format!("http://127.0.0.1:{port}"),
        state,
        shutdown: Some(shutdown),
        join: Some(join),
    }
}

async fn upstream_auth(
    State(state): State<MockState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if let Some(expected) = state.required_auth.as_deref() {
        let provided = request
            .headers()
            .get("authorization")
            .and_then(|value| value.to_str().ok());
        if provided != Some(&format!("Bearer {expected}")) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": {"message": "missing upstream key"}})),
            )
                .into_response();
        }
    }
    next.run(request).await
}

async fn mock_meta(State(state): State<MockState>, headers: HeaderMap) -> Json<Value> {
    state.record("meta", &headers);
    Json(json!({
        "protocol": 1,
        "status": "ready",
        "phase": "ready",
        "model": {
            "id": "mock-model",
            "context": 8192,
            "reasoning": true,
            "reasoning_supported": true,
            "pinned": false,
            "status": "ready",
        },
        "pinned": false,
        "loading": null,
        "engine": {"slots": 0},
    }))
}

async fn mock_models(State(state): State<MockState>, headers: HeaderMap) -> Json<Value> {
    state.record("models", &headers);
    Json(json!({
        "models": [
            {"id": "mock-model", "name": "mock-model", "active": true, "available": true},
            {"id": "other-model", "name": "other-model", "active": false, "available": false}
        ],
        "active": "mock-model",
        "status": "ready",
        "pinned": false,
        "loading": null,
    }))
}

async fn mock_usage(State(state): State<MockState>, headers: HeaderMap) -> Json<Value> {
    state.record("usage", &headers);
    Json(json!({
        "model": "mock-model",
        "busy": 0,
        "last": {
            "pp_tps": 100.0,
            "ttft_ms": 12.5,
            "tg_tps": 42.0,
            "prompt_tokens": 7,
            "completion_tokens": 9,
        },
        "totals": {"requests": 1},
        "memory": {"ram_bytes": 1_048_576, "metal_bytes": 0},
        "live": {"active_requests": 0, "ram_bytes": 1_048_576, "metal_bytes": 0},
    }))
}

async fn mock_load(
    State(state): State<MockState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.record("load", &headers);
    state.record_body(body.clone());
    Json(json!({
        "status": "ready",
        "model": {"id": body.get("model").and_then(Value::as_str).unwrap_or("mock-model")},
        "loaded": {"id": body.get("model").cloned().unwrap_or(Value::Null)},
    }))
}

async fn mock_complete(
    State(state): State<MockState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    state.record("complete", &headers);
    state.record_body(body);
    if matches!(state.mode, CompleteMode::Error400) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "context limit exceeded: template failure"}})),
        )
            .into_response();
    }
    let (tx, rx) = mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(16);
    tokio::spawn(async move {
        let _ = tx
            .send(Ok(SseEvent::default().event("reasoning").data(
                r#"{"type":"reasoning","text":"think ","section":"reasoning"}"#,
            )))
            .await;
        if matches!(state.mode, CompleteMode::MidstreamDrop) {
            let _ = tx
                .send(Ok(SseEvent::default().event("content").data(
                    r#"{"type":"content","text":"partial ","section":"content"}"#,
                )))
                .await;
            drop(tx);
            return;
        }
        tokio::time::sleep(Duration::from_millis(60)).await;
        let _ = tx
            .send(Ok(SseEvent::default().event("reasoning").data(
                r#"{"type":"reasoning","text":"more","section":"reasoning"}"#,
            )))
            .await;
        let _ = tx
            .send(Ok(SseEvent::default().event("content").data(
                r#"{"type":"content","text":"Hello ","section":"content"}"#,
            )))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let _ = tx
            .send(Ok(SseEvent::default().event("content").data(
                r#"{"type":"content","text":"world","section":"content"}"#,
            )))
            .await;
        let usage = json!({
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "pp_tps": 111.5,
            "tg_tps": 22.5,
            "ttft_ms": 15.0,
        });
        let _ = tx
            .send(Ok(SseEvent::default()
                .event("usage")
                .data(json!({"type": "usage", "usage": usage}).to_string())))
            .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = tx
            .send(Ok(SseEvent::default().event("done").data(
                json!({
                    "type": "done",
                    "model": "mock-model",
                    "finish_reason": "stop",
                    "reason": "eos",
                    "usage": usage,
                })
                .to_string(),
            )))
            .await;
    });
    Sse::new(ReceiverStream::new(rx)).into_response()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

fn origin(info: &UiHostInfo) -> String {
    format!("http://127.0.0.1:{}", info.port)
}

fn authed_get(info: &UiHostInfo, path: &str) -> reqwest::RequestBuilder {
    client()
        .get(format!("{}{}", info.local_url(), path))
        .header("X-Oxide-Token", &info.token)
}

fn authed_post(info: &UiHostInfo, path: &str) -> reqwest::RequestBuilder {
    client()
        .post(format!("{}{}", info.local_url(), path))
        .header("X-Oxide-Token", &info.token)
        .header("Origin", origin(info))
}

fn authed_put(info: &UiHostInfo, path: &str) -> reqwest::RequestBuilder {
    client()
        .put(format!("{}{}", info.local_url(), path))
        .header("X-Oxide-Token", &info.token)
        .header("Origin", origin(info))
}

fn authed_delete(info: &UiHostInfo, path: &str) -> reqwest::RequestBuilder {
    client()
        .delete(format!("{}{}", info.local_url(), path))
        .header("X-Oxide-Token", &info.token)
        .header("Origin", origin(info))
}

async fn start_host(home: &TempHome, upstream: &str) -> UiHostInfo {
    UiHost::start(UiHostConfig {
        paths: Some(home.paths.clone()),
        server_url: Some(upstream.to_string()),
        port: Some(0),
        api_key: None,
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn auth_rejects_missing_or_wrong_tokens_and_bootstrap_sets_cookie() {
    let home = TempHome::new("auth");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;
    assert_eq!(info.local_url(), format!("http://127.0.0.1:{}", info.port));
    assert_eq!(
        info.url,
        format!("{}/?token={}", info.local_url(), info.token)
    );
    assert_eq!(info.token.len(), 64);
    let http = client();

    // Static and API requests are denied without the token.
    let response = http
        .get(format!("{}/api/chats", info.local_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
    let response = http
        .get(format!("{}/", info.local_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
    let response = client()
        .get(format!("{}/api/chats", info.local_url()))
        .header("X-Oxide-Token", "wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);
    let response = client()
        .get(format!("{}/api/chats", info.local_url()))
        .header("Authorization", format!("Bearer {}", info.token))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let response = client()
        .get(format!("{}/api/chats", info.local_url()))
        .header("Authorization", "Bearer wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);

    // Wrong bootstrap token is rejected.
    let response = http
        .get(format!("{}/?token=deadbeef", info.local_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);

    // Correct bootstrap token authenticates the document and sets the cookie.
    let response = http
        .get(format!("{}/?token={}", info.local_url(), info.token))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let cookie = response
        .headers()
        .get("set-cookie")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();
    assert!(cookie.contains(&format!("oxide_ui={}", info.token)));
    assert!(cookie.contains("HttpOnly"));
    assert!(cookie.contains("SameSite=Strict"));
    let body = response.text().await.unwrap();
    assert!(body.contains("<title>Oxide</title>"));

    // The cookie authenticates subsequent API calls.
    let response = client()
        .get(format!("{}/api/chats", info.local_url()))
        .header("Cookie", format!("oxide_ui={}", info.token))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let response = client()
        .get(format!("{}/api/chats", info.local_url()))
        .header("Cookie", "oxide_ui=wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);

    // /auth is an alternate bootstrap redirect with the same cookie.
    let response = http
        .get(format!("{}/auth?token={}", info.local_url(), info.token))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_redirection());
    assert_eq!(
        response
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok()),
        Some("/")
    );
    assert!(
        response
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|value| value.contains("HttpOnly"))
    );

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn origin_and_host_headers_are_validated() {
    let home = TempHome::new("origin");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;
    let http = client();

    // Host must be loopback with the exact bound port.
    let response = authed_get(&info, "/api/chats")
        .header("Host", format!("evil.example:{}", info.port))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let response = authed_get(&info, "/api/chats")
        .header("Host", "127.0.0.1")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let response = authed_get(&info, "/api/chats")
        .header("Host", format!("127.0.0.1:{}", info.port + 1))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);

    // Origin must match when present.
    let response = authed_get(&info, "/api/chats")
        .header("Origin", "http://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    let response = authed_get(&info, "/api/chats")
        .header("Origin", origin(&info))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);

    // Mutating requests require the matching Origin header.
    let response = http
        .post(format!("{}/api/chats", info.local_url()))
        .header("X-Oxide-Token", &info.token)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    let response = http
        .post(format!("{}/api/chats", info.local_url()))
        .header("X-Oxide-Token", &info.token)
        .header("Origin", "http://127.0.0.1:1")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    let response = authed_post(&info, "/api/chats")
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 201);

    // Preflight reflects only the exact local origin, never a wildcard.
    let response = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/api/chats", info.local_url()),
        )
        .header("Origin", origin(&info))
        .header("Access-Control-Request-Method", "POST")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 204);
    assert_eq!(
        response
            .headers()
            .get("access-control-allow-origin")
            .and_then(|value| value.to_str().ok()),
        Some(origin(&info).as_str())
    );
    let response = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/api/chats", info.local_url()),
        )
        .header("Origin", "http://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn security_headers_and_static_asset_whitelist_hold() {
    let home = TempHome::new("static");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;

    let response = authed_get(&info, "/").send().await.unwrap();
    assert_eq!(response.status(), 200);
    let headers = response.headers().clone();
    let csp = headers
        .get("content-security-policy")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert!(csp.contains("default-src 'self'"));
    assert!(csp.contains("script-src 'self'"));
    assert!(csp.contains("style-src 'self'"));
    assert!(csp.contains("connect-src 'self'"));
    assert!(csp.contains("img-src 'self' data:"));
    assert!(csp.contains("frame-ancestors 'none'"));
    assert!(csp.contains("base-uri 'none'"));
    assert!(csp.contains("form-action 'self'"));
    assert!(!csp.contains("unsafe-inline"));
    assert!(!csp.contains('*'));
    assert_eq!(
        headers
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        headers.get("referrer-policy").and_then(|v| v.to_str().ok()),
        Some("no-referrer")
    );
    assert_eq!(
        headers.get("cache-control").and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    assert_eq!(
        headers.get("x-frame-options").and_then(|v| v.to_str().ok()),
        Some("DENY")
    );

    for (path, content_type, marker) in [
        ("/app.js", "text/javascript", "/api/complete"),
        ("/markdown.js", "text/javascript", "escapeHtml"),
        ("/styles.css", "text/css", "--background: #15171A"),
        ("/index.html", "text/html", "<title>Oxide</title>"),
    ] {
        let response = authed_get(&info, path).send().await.unwrap();
        assert_eq!(response.status(), 200, "missing {path}");
        let header = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .to_string();
        assert!(header.contains(content_type), "{path} has {header}");
        let body = response.text().await.unwrap();
        assert!(body.contains(marker), "{path} lacks its marker");
    }

    let api = authed_get(&info, "/api/chats").send().await.unwrap();
    assert_eq!(
        api.headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );

    // Explicit asset map rejects unknown and traversal-shaped paths.
    for path in [
        "/Cargo.toml",
        "/assets/app.js",
        "/app.js/",
        "/../Cargo.toml",
        "/%2e%2e/Cargo.toml",
        "/..%2fCargo.toml",
    ] {
        let response = authed_get(&info, path).send().await.unwrap();
        assert_eq!(response.status(), 404, "path {path} should not exist");
        let body = response.text().await.unwrap();
        assert!(!body.contains("oxide-ui"));
    }

    let invalid = authed_post(&info, "/api/open-external")
        .json(&json!({"url": "javascript:alert(1)"}))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status(), 400);
    let invalid = authed_post(&info, "/api/open-external")
        .json(&json!({"url": "file:///etc/passwd"}))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status(), 400);

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn chat_routes_cover_crud_conflicts_recovery_and_settings() {
    let home = TempHome::new("chats");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;

    let created: Value = authed_post(&info, "/api/chats")
        .json(&json!({"model": "m1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let chat_id = created["id"].as_str().unwrap().to_string();
    assert_eq!(created["revision"], 1);
    assert_eq!(created["model"], "m1");

    let list: Value = authed_get(&info, "/api/chats")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["chats"].as_array().unwrap().len(), 1);
    assert_eq!(list["chats"][0]["id"], chat_id);
    assert_eq!(list["warnings"].as_array().unwrap().len(), 0);

    let loaded: Value = authed_get(&info, &format!("/api/chats/{chat_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(loaded["title"], "New chat");

    let mut fresh = loaded.clone();
    fresh["title"] = json!("renamed");
    let saved: Value = authed_put(&info, &format!("/api/chats/{chat_id}"))
        .json(&fresh)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved["revision"], 2);
    assert_eq!(saved["title"], "renamed");

    // A stale save returns 409 plus the current document.
    let stale = loaded;
    let response = authed_put(&info, &format!("/api/chats/{chat_id}"))
        .json(&stale)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 409);
    let conflict: Value = response.json().await.unwrap();
    assert_eq!(conflict["current"]["revision"], 2);
    assert_eq!(conflict["current"]["title"], "renamed");
    assert_eq!(conflict["expected"], 1);
    assert_eq!(conflict["current_revision"], 2);
    let after: Value = authed_get(&info, &format!("/api/chats/{chat_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after["title"], "renamed");
    assert_eq!(after["revision"], 2);

    // Invalid chat ids are rejected before touching the store.
    let bad = authed_get(&info, "/api/chats/bad.id").send().await.unwrap();
    assert_eq!(bad.status(), 400);
    let bad = authed_delete(&info, "/api/chats/..%2Fescape")
        .send()
        .await
        .unwrap();
    assert!(bad.status().is_client_error());

    // Streaming messages can be interrupted and recovered.
    let store = ChatStore::new(&home.paths.chats).unwrap();
    let streaming = store.create_with_user(None, "recover me").unwrap();
    let assistant = store
        .begin_assistant(&streaming.id, None, Some("high"))
        .unwrap();
    let interrupted: Value = authed_post(&info, &format!("/api/chats/{}/interrupt", streaming.id))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(interrupted["messages"][1]["state"], "interrupted");
    assert_eq!(interrupted["messages"][1]["id"], assistant.id);

    let second = store.create_with_user(None, "recover all").unwrap();
    store
        .begin_assistant(&second.id, None, Some("high"))
        .unwrap();
    let recovery: Value = authed_post(&info, "/api/chats/recover")
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(recovery["messages_interrupted"].as_u64().unwrap() >= 1);
    let recovered: Value = authed_get(&info, &format!("/api/chats/{}", second.id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(recovered["messages"][1]["state"], "interrupted");

    // Settings roundtrip and validation.
    let defaults: Value = authed_get(&info, "/api/settings")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(defaults["reasoning"], "high");
    assert_eq!(defaults["_is_default"], true);
    let saved: Value = authed_put(&info, "/api/settings")
        .json(&json!({"reasoning": "low", "last_model": "mock-model"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved["reasoning"], "low");
    assert_eq!(saved["last_model"], "mock-model");
    let reloaded: Value = authed_get(&info, "/api/settings")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reloaded["reasoning"], "low");
    assert_eq!(reloaded["_is_default"], false);
    assert!(home.paths.settings.is_file());
    let invalid = authed_put(&info, "/api/settings")
        .json(&json!({"reasoning": "extreme"}))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status(), 400);

    // Delete removes the chat and is idempotent only for the first call.
    let deleted = authed_delete(&info, &format!("/api/chats/{chat_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 204);
    let missing = authed_get(&info, &format!("/api/chats/{chat_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 404);
    let missing = authed_delete(&info, &format!("/api/chats/{chat_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 404);

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn request_body_limit_is_enforced() {
    let home = TempHome::new("limit");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;
    let big = "a".repeat(MAX_BODY_BYTES + 1024);
    let response = authed_put(&info, "/api/settings")
        .header("Content-Type", "application/json")
        .body(big)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 413);
    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn proxy_routes_forward_only_selected_endpoints_without_leaking_token() {
    let home = TempHome::new("proxy");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;

    let meta: Value = authed_get(&info, "/api/meta")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(meta["model"]["id"], "mock-model");
    let models: Value = authed_get(&info, "/api/models")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["active"], "mock-model");
    let usage: Value = authed_get(&info, "/api/usage")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["live"]["ram_bytes"], 1_048_576);
    let loaded: Value = authed_post(&info, "/api/models/load")
        .json(&json!({"model": "other-model"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(loaded["loaded"]["id"], "other-model");

    // Unknown API routes are not proxied.
    let unknown = authed_get(&info, "/api/v1/anything").send().await.unwrap();
    assert_eq!(unknown.status(), 404);

    let captured = mock.captured_headers();
    assert_eq!(captured.len(), 4);
    for (name, headers) in &captured {
        for forbidden in ["authorization", "cookie", "x-oxide-token", "origin"] {
            assert!(
                !headers.contains_key(forbidden),
                "{name} leaked {forbidden} upstream"
            );
        }
        for value in headers.values() {
            let text = value.to_str().unwrap_or_default();
            assert!(!text.contains(&info.token), "{name} leaked the UI token");
        }
    }
    assert_eq!(mock.bodies()[0]["model"], "other-model");

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn host_discovers_runtime_file_when_server_url_is_unset() {
    let home = TempHome::new("discover");
    let mock = spawn_mock(CompleteMode::Success).await;
    let port = mock.base.rsplit(':').next().unwrap();
    std::fs::write(
        home.paths.run.join(format!("server-{port}.json")),
        json!({"pid": 1, "port": port.parse::<u16>().unwrap(), "started_at": 5, "protocol": 1})
            .to_string(),
    )
    .unwrap();
    let info = UiHost::start(UiHostConfig {
        paths: Some(home.paths.clone()),
        server_url: None,
        port: Some(0),
        api_key: None,
    })
    .await
    .unwrap();
    let meta: Value = authed_get(&info, "/api/meta")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(meta["model"]["id"], "mock-model");
    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn complete_streams_incrementally_checkpoints_and_persists() {
    let home = TempHome::new("complete");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;

    let response = authed_post(&info, "/api/complete")
        .json(&json!({
            "content": "hi there",
            "model": "mock-model",
            "reasoning": "high",
            "settings": {"model": "mock-model", "reasoning": "high"},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("text/event-stream"))
    );
    let chat_id = response
        .headers()
        .get("x-oxide-chat-id")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();
    let message_id = response
        .headers()
        .get("x-oxide-message-id")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();

    let mut stream = response.bytes_stream();
    let mut chunks = Vec::new();
    while let Some(chunk) = stream.next().await {
        chunks.push(String::from_utf8_lossy(&chunk.unwrap()).into_owned());
    }
    assert!(
        chunks.len() >= 2,
        "expected incremental chunks, got {chunks:?}"
    );
    assert!(
        !chunks[0].contains("event: done"),
        "done should not arrive in the first chunk"
    );
    let all = chunks.join("");
    assert!(all.contains("event: start"));
    assert!(all.contains("event: reasoning"));
    assert!(all.contains("event: content"));
    assert!(all.contains("event: usage"));
    assert!(all.contains("event: done"));

    let store = ChatStore::new(&home.paths.chats).unwrap();
    let chat = store.load(&chat_id).unwrap();
    assert_eq!(chat.title, "hi there");
    assert_eq!(chat.messages.len(), 2);
    assert_eq!(chat.messages[0].content, "hi there");
    let assistant = &chat.messages[1];
    assert_eq!(assistant.id, message_id);
    assert_eq!(assistant.reasoning, "think more");
    assert_eq!(assistant.content, "Hello world");
    assert_eq!(assistant.state, MessageState::Complete);
    let usage = assistant.usage.as_ref().unwrap();
    assert_eq!(usage.pp_tps, Some(111.5));
    assert_eq!(usage.tg_tps, Some(22.5));
    assert_eq!(usage.ttft_ms, Some(15.0));
    assert_eq!(usage.prompt_tokens, 3);
    assert_eq!(usage.completion_tokens, 2);

    // Existing chats continue through the same route.
    let mut continued = authed_post(&info, "/api/complete")
        .json(&json!({
            "chat_id": chat_id,
            "content": "second turn",
            "model": "mock-model",
            "reasoning": "low",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(continued.status(), 200);
    let mut body = String::new();
    while let Some(chunk) = continued.chunk().await.unwrap() {
        body.push_str(&String::from_utf8_lossy(&chunk));
    }
    assert!(body.contains("event: done"));
    let updated = store.load(&chat_id).unwrap();
    assert_eq!(updated.messages.len(), 4);
    assert_eq!(updated.messages[2].content, "second turn");
    assert_eq!(updated.messages[3].content, "Hello world");

    // Stateless completion neither creates nor touches chats.
    let before = store.list_recent().unwrap().len();
    let stateless = authed_post(&info, "/api/complete")
        .json(&json!({"stateless": true, "content": "one off", "model": "mock-model"}))
        .send()
        .await
        .unwrap();
    assert_eq!(stateless.status(), 200);
    assert!(stateless.headers().get("x-oxide-chat-id").is_none());
    let stateless_body = stateless.text().await.unwrap();
    assert!(stateless_body.contains("event: content"));
    assert!(stateless_body.contains("event: done"));
    assert!(!stateless_body.contains("event: start"));
    assert_eq!(store.list_recent().unwrap().len(), before);

    let bodies = mock.bodies();
    let first = bodies
        .iter()
        .find(|body| body["messages"][0]["content"] == "hi there")
        .unwrap();
    assert_eq!(first["stream"], true);
    assert_eq!(first["reasoning_effort"], "high");
    assert_eq!(first["messages"][0]["role"], "user");
    let second = bodies
        .iter()
        .find(|body| {
            body["messages"][0]["content"] == "hi there"
                && body["messages"].as_array().unwrap().len() >= 3
        })
        .unwrap();
    assert_eq!(second["reasoning_effort"], "low");
    assert_eq!(second["messages"][0]["content"], "hi there");
    assert_eq!(second["messages"][1]["content"], "Hello world");
    assert_eq!(second["messages"][2]["content"], "second turn");
    let stateless_body_request = bodies
        .iter()
        .find(|body| body["messages"][0]["content"] == "one off")
        .unwrap();
    assert_eq!(stateless_body_request["reasoning_effort"], "high");

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn upstream_errors_mark_assistant_error_and_keep_history() {
    let home = TempHome::new("upstream-error");
    let mock = spawn_mock(CompleteMode::Error400).await;
    let info = start_host(&home, &mock.base).await;

    let response = authed_post(&info, "/api/complete")
        .json(&json!({"content": "too much context", "model": "mock-model", "reasoning": "high"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let chat_id = response
        .headers()
        .get("x-oxide-chat-id")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();
    let error: Value = response.json().await.unwrap();
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("context limit"));

    let store = ChatStore::new(&home.paths.chats).unwrap();
    let chat = store.load(&chat_id).unwrap();
    assert_eq!(chat.messages.len(), 2);
    assert_eq!(chat.messages[0].content, "too much context");
    assert_eq!(chat.messages[1].state, MessageState::Error);
    assert_eq!(chat.messages[1].content, "");
    assert!(
        chat.messages[1]
            .error
            .as_deref()
            .is_some_and(|value| value.contains("context limit"))
    );

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn client_disconnect_marks_partial_reply_interrupted() {
    let home = TempHome::new("disconnect");
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;

    let response = authed_post(&info, "/api/complete")
        .json(&json!({"content": "interrupt me", "model": "mock-model", "reasoning": "high"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let chat_id = response
        .headers()
        .get("x-oxide-chat-id")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();
    let mut stream = response.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(!first.is_empty());
    drop(stream);

    let store = ChatStore::new(&home.paths.chats).unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let mut final_state = None;
    while tokio::time::Instant::now() < deadline {
        let chat = store.load(&chat_id).unwrap();
        if let Some(assistant) = chat.messages.last() {
            if assistant.state == MessageState::Interrupted {
                final_state = Some(assistant.clone());
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let assistant = final_state.expect("assistant reply was not marked interrupted");
    assert!(
        assistant.reasoning.contains("think") || !assistant.content.is_empty(),
        "partial output was not checkpointed: {assistant:?}"
    );

    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn server_restart_midstream_keeps_partial_and_host_reconnects() {
    let home = TempHome::new("restart");
    let mock = spawn_mock(CompleteMode::MidstreamDrop).await;
    let port = mock
        .base
        .rsplit(':')
        .next()
        .unwrap()
        .parse::<u16>()
        .unwrap();
    let info = start_host(&home, &mock.base).await;

    let response = authed_post(&info, "/api/complete")
        .json(&json!({"content": "survive restart", "model": "mock-model", "reasoning": "low"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let chat_id = response
        .headers()
        .get("x-oxide-chat-id")
        .and_then(|value| value.to_str().ok())
        .unwrap()
        .to_string();
    let mut stream = response.bytes_stream();
    let _first = stream.next().await.unwrap().unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let store = ChatStore::new(&home.paths.chats).unwrap();
    let mut partial = None;
    while tokio::time::Instant::now() < deadline {
        let chat = store.load(&chat_id).unwrap();
        if let Some(assistant) = chat.messages.last() {
            if assistant.state == MessageState::Interrupted {
                partial = Some(assistant.clone());
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let partial = partial.expect("assistant was not marked interrupted after upstream drop");
    assert_eq!(partial.content, "partial ");
    mock.stop().await;

    let restarted = spawn_mock_on(port, CompleteMode::Success).await;
    let meta: Value = authed_get(&info, "/api/meta")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(meta["status"], "ready");
    let response = authed_post(&info, "/api/complete")
        .json(&json!({"content": "after restart", "model": "mock-model", "reasoning": "off"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = response.text().await.unwrap();
    assert!(body.contains("Hello ") && body.contains("done"), "{body}");

    info.shutdown().await;
    restarted.stop().await;
}

#[tokio::test]
async fn startup_recovery_marks_stale_streaming_messages_interrupted() {
    let home = TempHome::new("startup-recovery");
    let store = ChatStore::new(&home.paths.chats).unwrap();
    let chat = store.create_with_user(None, "stale").unwrap();
    store.begin_assistant(&chat.id, None, Some("high")).unwrap();
    let mock = spawn_mock(CompleteMode::Success).await;
    let info = start_host(&home, &mock.base).await;
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(loaded.messages[1].state, MessageState::Interrupted);
    let warnings = store.recent().unwrap().warnings;
    assert_eq!(warnings.len(), 0);
    info.shutdown().await;
    mock.stop().await;
}

#[tokio::test]
async fn authenticated_upstream_receives_api_key_on_proxy_and_complete() {
    let home = TempHome::new("upstream-auth");
    let mock = spawn_mock_auth(CompleteMode::Success, "upstream-secret").await;
    let info = UiHost::start(UiHostConfig {
        paths: Some(home.paths.clone()),
        server_url: Some(mock.base.clone()),
        port: Some(0),
        api_key: Some("upstream-secret".into()),
    })
    .await
    .unwrap();

    let meta = client()
        .get(format!("{}/api/meta", info.local_url()))
        .header("X-Oxide-Token", &info.token)
        .header("Origin", origin(&info))
        .send()
        .await
        .unwrap();
    assert_eq!(meta.status(), 200);
    let meta_body: Value = meta.json().await.unwrap();
    assert_eq!(meta_body["model"]["id"], "mock-model");

    let response = authed_post(&info, "/api/complete")
        .header("Accept", "text/event-stream")
        .json(&json!({"content": "hello", "reasoning": "xhigh", "stateless": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = response.text().await.unwrap();
    assert!(body.contains("event: done"), "{body}");

    let headers = mock.captured_headers();
    let meta_headers = headers
        .iter()
        .find(|(name, _)| name == "meta")
        .map(|(_, headers)| headers.clone())
        .expect("meta upstream call");
    assert_eq!(
        meta_headers
            .get("authorization")
            .and_then(|value| value.to_str().ok()),
        Some("Bearer upstream-secret")
    );
    let complete_headers = headers
        .iter()
        .find(|(name, _)| name == "complete")
        .map(|(_, headers)| headers.clone())
        .expect("complete upstream call");
    assert_eq!(
        complete_headers
            .get("authorization")
            .and_then(|value| value.to_str().ok()),
        Some("Bearer upstream-secret")
    );
    let bodies = mock.bodies();
    let complete = bodies
        .iter()
        .find(|body| body.get("reasoning_effort").is_some())
        .expect("completion body");
    assert_eq!(complete["reasoning_effort"], "xhigh");
    mock.stop().await;
}
