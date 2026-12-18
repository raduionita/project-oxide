use std::sync::Arc;

use oxide_serve::engine::{EngineConfig, Event, Generate};
use oxide_serve::{AppState, ChatTemplate, LoadDefaults, ServeConfig, Server, router};

fn reference_server() -> Server {
    let encode: oxide_serve::Encoder =
        Arc::new(|text: &str| text.bytes().map(u32::from).take(8).collect());
    let config = ServeConfig {
        engine: EngineConfig::default(),
        encode,
        model_name: "test-reference".into(),
        chat_template: ChatTemplate::Plain,
        bind: "127.0.0.1:0".parse().unwrap(),
        allow_reference_fallback: true,
        force_path: None,
        reasoning_default: None,
        thinking: oxide_serve::ThinkingMode::Auto,
        api_key: None,
    };
    Server::from_config(&config).expect("server")
}

#[tokio::test]
async fn supervisor_reports_ready_and_usage_timings() {
    let server = reference_server();
    let active = server.active().await.expect("ready");
    assert_eq!(active.meta.model_name, "test-reference");
    let mut request = Generate::new(vec![1, 2, 3], 4);
    request.request_id = "req-1".into();
    let (events, lease) = server.submit(&active, request).await.expect("submit");
    let mut done_stats = None;
    while let Ok(event) = events.recv_async().await {
        if let Event::Done { stats, .. } = event {
            done_stats = stats;
            break;
        }
    }
    let stats = done_stats.expect("stats");
    assert_eq!(stats.prompt_tokens, 3);
    lease.record(Some(&stats));
    drop(lease);
    let usage = server.usage().await;
    assert_eq!(usage["totals"]["requests"], 1);
    assert!(usage["last"]["ttft_ms"].as_f64().unwrap() >= 0.0);
    assert!(usage["last"]["pp_tps"].as_f64().unwrap() > 0.0);
    let ram = usage["memory"]["ram_bytes"].as_u64().unwrap_or(0);
    assert!(ram > 0);
}

#[tokio::test]
async fn switching_refuses_while_requests_are_active() {
    let server = reference_server();
    let active = server.active().await.expect("ready");
    let (events, lease) = server
        .submit(&active, Generate::new(vec![1, 2], 16))
        .await
        .expect("submit");
    let dir = std::env::temp_dir().join(format!("oxide-switch-busy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    let error = server
        .switch(&dir.display().to_string(), None, None)
        .await
        .expect_err("busy switch must refuse");
    assert_eq!(error.status, 409);
    assert_eq!(error.kind, "model_busy");
    drop(lease);
    let _ = events;
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn failed_load_moves_to_error_state() {
    let server = reference_server();
    let dir = std::env::temp_dir().join(format!("oxide-switch-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{not json").unwrap();
    let error = server
        .switch(&dir.display().to_string(), None, None)
        .await
        .expect_err("bad config must fail");
    assert_eq!(error.status, 503);
    assert_eq!(server.phase().await.label(), "error");
    let Err(error) = server.active().await else {
        panic!("no model should be active");
    };
    assert_eq!(error.status, 503);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn pinned_servers_refuse_model_changes() {
    let encode: oxide_serve::Encoder = Arc::new(|text: &str| text.bytes().map(u32::from).collect());
    let lora = std::env::temp_dir().join(format!("oxide-lora-pin-{}", std::process::id()));
    std::fs::create_dir_all(&lora).unwrap();
    std::fs::write(lora.join("adapter_config.json"), "{}").unwrap();
    std::fs::write(lora.join("adapter_model.safetensors"), b"").unwrap();
    let server = Server::from_loaded(
        oxide_serve::LoadedModel {
            engine: EngineConfig::default(),
            encode,
            decode: Arc::new(|ids: &[u32]| format!("{ids:?}")),
            model_name: "pinned".into(),
            chat_template: ChatTemplate::Plain,
            reference: true,
            context: 64,
            reasoning_supported: false,
            reasoning_default: oxide_serve::ReasoningLevel::Off,
            draft: None,
            lora: Some(lora.clone()),
            dir: std::env::temp_dir(),
        },
        "127.0.0.1:0".parse().unwrap(),
        Some(oxide_io::OxidePaths::discover().unwrap()),
        LoadDefaults {
            capacity: 2,
            max_context: 64,
            seed: 1,
            allow_reference_fallback: true,
            run_log: None,
            reasoning_default: None,
            thinking: oxide_serve::ThinkingMode::Auto,
        },
    )
    .expect("server");
    assert!(server.pinned().await);
    let other = std::env::temp_dir().join(format!("oxide-pin-other-{}", std::process::id()));
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("config.json"), "{}").unwrap();
    let error = server
        .switch(&other.display().to_string(), None, None)
        .await
        .expect_err("pinned refuses switch");
    assert_eq!(error.kind, "model_pinned");
    let meta = server.meta().await;
    assert_eq!(meta["pinned"], true);
    assert!(meta["model"]["lora"].as_str().is_some());
    let _ = std::fs::remove_dir_all(lora);
    let _ = std::fs::remove_dir_all(other);
}

#[tokio::test]
async fn metadata_catalog_and_routes_respond() {
    let server = reference_server();
    let state = AppState::from_server(server);
    let app = router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let meta: serde_json::Value = client
        .get(format!("{base}/oxide/v1/meta"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(meta["status"], "ready");
    let models: serde_json::Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["object"], "list");
    let bad = client
        .post(format!("{base}/oxide/v1/complete"))
        .json(
            &serde_json::json!({"model": "missing", "messages": [{"role":"user","content":"hi"}]}),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 404);
    task.abort();
}

#[test]
fn reasoning_levels_map_to_template_effort_and_budget() {
    let low = oxide_serve::http::ReasoningLevel::parse("LOW").unwrap();
    assert_eq!(low.label(), "low");
    assert_eq!(low.budget(), Some(512));
    let medium = oxide_serve::http::ReasoningLevel::parse("medium").unwrap();
    assert_eq!(medium.budget(), Some(1024));
    let high = oxide_serve::http::ReasoningLevel::parse("high").unwrap();
    assert_eq!(high.budget(), Some(4096));
    let off = oxide_serve::http::ReasoningLevel::parse("off").unwrap();
    assert_eq!(off.label(), "none");
    assert_eq!(off.budget(), None);
    assert!(oxide_serve::http::ReasoningLevel::parse("wild").is_none());
}

#[tokio::test]
async fn openai_anthropic_and_stateless_completion_dialects() {
    let server = reference_server();
    let app = router(AppState::from_server(server));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // OpenAI chat completions return the standard message envelope.
    let openai: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test-reference",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 3
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(openai["object"], "chat.completion");
    assert_eq!(openai["choices"][0]["message"]["role"], "assistant");

    // Anthropic messages keep the content block array and stop reason.
    let anthropic: serde_json::Value = client
        .post(format!("{base}/v1/messages"))
        .json(&serde_json::json!({
            "model": "test-reference",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 3
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anthropic["type"], "message");
    assert!(anthropic["content"].is_array());
    assert!(anthropic["stop_reason"].is_string());

    // Stateless completion streams named reasoning/content/usage/done events.
    let completion = client
        .post(format!("{base}/oxide/v1/complete"))
        .json(&serde_json::json!({
            "model": "test-reference",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 3,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(completion.status(), 200);
    let text = completion.text().await.unwrap();
    assert!(text.contains("event: content"), "{text}");
    assert!(text.contains("event: usage"), "{text}");
    assert!(text.contains("event: done"), "{text}");

    let usage: serde_json::Value = client
        .get(format!("{base}/oxide/v1/usage"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(usage["memory"]["ram_bytes"].as_u64().unwrap_or(0) > 0);
    task.abort();
}

#[tokio::test]
async fn auth_protects_routes_and_health_ready_stay_public() {
    let server = reference_server();
    server.set_api_key(Some("secret-key".into()));
    let app = router(AppState::from_server(server));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let health = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(health.status(), 200);
    let body: serde_json::Value = health.json().await.unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["protocol"], 1);
    assert!(body["pid"].is_number());

    let ready = client.get(format!("{base}/ready")).send().await.unwrap();
    assert_eq!(ready.status(), 200);
    let ready_body: serde_json::Value = ready.json().await.unwrap();
    assert_eq!(ready_body["ready"], true);

    let unauthorized = client
        .get(format!("{base}/oxide/v1/meta"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), 401);
    assert!(unauthorized.headers().get("www-authenticate").is_some());
    let error: serde_json::Value = unauthorized.json().await.unwrap();
    assert_eq!(error["error"]["code"], "unauthorized");

    let wrong = client
        .get(format!("{base}/oxide/v1/meta"))
        .bearer_auth("wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), 401);

    let bearer = client
        .get(format!("{base}/oxide/v1/meta"))
        .bearer_auth("secret-key")
        .send()
        .await
        .unwrap();
    assert_eq!(bearer.status(), 200);

    let x_key = client
        .get(format!("{base}/oxide/v1/meta"))
        .header("x-api-key", "secret-key")
        .send()
        .await
        .unwrap();
    assert_eq!(x_key.status(), 200);
    let meta: serde_json::Value = x_key.json().await.unwrap();
    let levels = meta["capabilities"]["reasoning_levels"].as_array().unwrap();
    assert_eq!(levels.len(), 6);
    assert!(meta["capabilities"]["reasoning_default"].is_string());
    assert_eq!(meta["capabilities"]["auth"], true);
    assert_eq!(meta["endpoints"]["health"], "/health");
    assert_eq!(meta["endpoints"]["ready"], "/ready");
    task.abort();
}

#[tokio::test]
async fn readiness_reports_not_ready_after_failed_load() {
    let server = reference_server();
    let app = router(AppState::from_server(server.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let dir = std::env::temp_dir().join(format!("oxide-ready-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{bad").unwrap();
    let _ = server
        .switch(&dir.display().to_string(), None, None)
        .await
        .expect_err("bad load");
    let response = reqwest::get(format!("http://{addr}/ready")).await.unwrap();
    assert_eq!(response.status(), 503);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["ready"], false);
    assert_eq!(body["status"], "error");
    let _ = std::fs::remove_dir_all(dir);
    task.abort();
}

#[tokio::test]
async fn reasoning_defaults_overrides_and_conflicts() {
    let encode: oxide_serve::Encoder = Arc::new(|text: &str| text.bytes().map(u32::from).collect());
    let server = Server::from_config(&ServeConfig {
        engine: EngineConfig::default(),
        encode,
        model_name: "reasoning-test".into(),
        chat_template: ChatTemplate::Qwen,
        bind: "127.0.0.1:0".parse().unwrap(),
        allow_reference_fallback: true,
        force_path: None,
        reasoning_default: Some(oxide_serve::ReasoningLevel::High),
        thinking: oxide_serve::ThinkingMode::On,
        api_key: None,
    })
    .expect("server");
    let app = router(AppState::from_server(server));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let send = |body: serde_json::Value| {
        client
            .post(format!("{base}/oxide/v1/complete"))
            .json(&body)
            .send()
    };

    let meta: serde_json::Value = client
        .get(format!("{base}/oxide/v1/meta"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(meta["capabilities"]["reasoning_default"], "high");
    assert_eq!(meta["capabilities"]["thinking"], "on");
    assert_eq!(meta["model"]["reasoning_default"], "high");

    let default = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(default.status(), 200);

    let conflict = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(conflict.status(), 400);
    let body: serde_json::Value = conflict.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("thinking is on")
    );

    let override_think = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
        "think": false,
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(override_think.status(), 200);

    let auto = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
        "thinking": "auto",
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(auto.status(), 200);

    let max_level = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "max",
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(max_level.status(), 200);

    let conflict_off = send(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "max",
        "think": false,
        "max_tokens": 2
    }))
    .await
    .unwrap();
    assert_eq!(conflict_off.status(), 400);
    task.abort();
}
