mod common;

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::Duration;

use oxide_client::{
    Client, ClientConfig, ClientError, CompletionEvent, CompletionRequest, RuntimeInfo,
};
use oxide_io::OxidePaths;

fn fast_config(paths: &OxidePaths, bin: Option<PathBuf>, port: u16) -> ClientConfig {
    let mut config = ClientConfig::new()
        .with_paths(paths.clone())
        .with_port(port)
        .with_probe_timeout(Duration::from_millis(150))
        .with_startup_timeout(Duration::from_secs(5))
        .with_lock_timeout(Duration::from_secs(5))
        .with_close_timeout(Duration::from_secs(2))
        .with_poll_interval(Duration::from_millis(20));
    if let Some(bin) = bin {
        config = config.with_bin(bin);
    }
    config
}

#[test]
fn helper_server_process() {
    let Ok(bind_text) = std::env::var("OXIDE_CLIENT_TEST_BIND") else {
        return;
    };
    let Ok(addr) = bind_text.parse::<std::net::SocketAddr>() else {
        return;
    };
    let model = std::env::var("OXIDE_CLIENT_TEST_MODEL").unwrap_or_else(|_| "Test/Model".into());
    let paths = OxidePaths::discover().unwrap();
    paths.ensure().unwrap();
    let server = common::TestServer::start_at(addr, &model).expect("helper server bind");
    let runtime =
        RuntimeInfo::for_current_process(server.port(), addr.to_string(), Some(model.clone()));
    let runtime_path = oxide_client::runtime_file_path(&paths, server.port());
    std::fs::write(&runtime_path, serde_json::to_vec(&runtime).unwrap()).unwrap();
    let shutdown = server.shutdown_handle();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin();
        let mut buffer = [0u8; 1];
        loop {
            match std::io::Read::read(&mut stdin, &mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
        shutdown.store(true, Ordering::SeqCst);
    });
    while !server.is_shutdown() && !server.crash_requested() {
        std::thread::sleep(Duration::from_millis(10));
    }
    if server.crash_requested() {
        std::process::exit(7);
    }
    drop(server);
    let _ = std::fs::remove_file(runtime_path);
}

#[tokio::test]
async fn attach_client_uses_typed_api_and_close_keeps_server_alive() {
    let dir = common::TempDir::new("oxide-attach");
    let paths = common::temp_paths(dir.path());
    let server = common::TestServer::start("Test/Model");
    let runtime_path = common::write_runtime_file(&paths, server.port(), "Test/Model");
    let config = fast_config(&paths, None, server.port());
    let client = Client::connect_or_spawn_with("Test/Model", config.clone())
        .await
        .unwrap();
    assert!(!client.is_owner());
    assert_eq!(client.server_url(), server.url());

    let meta = client.meta().await.unwrap();
    assert!(meta.is_ready());
    assert_eq!(meta.protocol, 1);
    assert_eq!(meta.active().unwrap().id, "Test/Model");

    let models = client.models().await.unwrap();
    assert_eq!(models.models.len(), 1);
    assert_eq!(models.models[0].id, "Test/Model");
    assert_eq!(models.active.as_deref(), Some("Test/Model"));

    let usage = client.usage().await.unwrap();
    assert_eq!(usage.model.as_deref(), Some("Test/Model"));
    assert_eq!(usage.memory.ram_bytes, 4096);
    assert_eq!(usage.live.metal_bytes, 8192);

    let loaded = client
        .load_model("Test/Model", Some("draft"), Some("lora"))
        .await
        .unwrap();
    assert_eq!(loaded.status, "ready");
    assert_eq!(loaded.loaded.as_ref().unwrap().id, "Test/Model");

    match client.load_model("fail", None, None).await {
        Err(ClientError::HttpStatus { status, message }) => {
            assert_eq!(status, 503);
            assert!(message.contains("load failed: bad checkpoint"));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    let request = CompletionRequest::user("hi")
        .with_model("Test/Model")
        .with_max_tokens(16)
        .with_reasoning_effort("off");
    let result = client.complete_once(request.clone()).await.unwrap();
    assert_eq!(result.reasoning, "thin ");
    assert_eq!(result.content, "hello");
    assert_eq!(result.finish_reason, "stop");
    assert_eq!(result.reason, "eos");
    assert_eq!(result.usage.total_tokens, 5);
    assert_eq!(result.usage.pp_tps, Some(12.5));

    let mut events = Vec::new();
    let streamed = client
        .complete(request, |event| events.push(event))
        .await
        .unwrap();
    assert_eq!(streamed.content, "hello");
    assert_eq!(streamed.reasoning, "thin ");
    assert_eq!(events.len(), 5);
    assert_eq!(events[0], CompletionEvent::Reasoning("thin ".into()));
    assert_eq!(events[1], CompletionEvent::Content("hel".into()));
    assert_eq!(events[2], CompletionEvent::Content("lo".into()));
    assert!(matches!(events[3], CompletionEvent::Usage(_)));
    assert!(matches!(events[4], CompletionEvent::Done(_)));

    match client
        .complete_once(CompletionRequest::new(Vec::new()))
        .await
    {
        Err(ClientError::HttpStatus { status, message }) => {
            assert_eq!(status, 400);
            assert!(message.contains("messages must not be empty"));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    let explicit = Client::connect_or_spawn_with("missing", config.with_base_url(server.url()))
        .await
        .unwrap();
    assert!(!explicit.is_owner());
    assert!(explicit.meta().await.unwrap().is_ready());
    explicit.shutdown().unwrap();
    assert!(explicit.meta().await.unwrap().is_ready());

    client.close().unwrap();
    assert!(!client.is_owner());
    assert!(runtime_path.exists());
    let checked = Client::new(server.url()).unwrap();
    assert!(checked.meta().await.unwrap().is_ready());
}

#[tokio::test]
async fn completion_channel_streams_and_cancels() {
    let server = common::TestServer::start("Test/Model");
    let client = Client::new(server.url()).unwrap();
    let mut channel = client.complete_channel(CompletionRequest::user("hi"));
    let mut events = Vec::new();
    while let Some(event) = channel.events.recv().await {
        events.push(event);
    }
    let result = channel.handle.await.unwrap().unwrap();
    assert_eq!(result.content, "hello");
    assert_eq!(result.reasoning, "thin ");
    assert_eq!(result.reason, "eos");
    assert_eq!(events.len(), 5);

    let channel = client.complete_channel(CompletionRequest::user("hi"));
    drop(channel.events);
    match channel.handle.await.unwrap() {
        Err(ClientError::Cancelled) => {}
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn owner_spawn_exits_gracefully_and_drop_stops_child() {
    let dir = common::TempDir::new("oxide-owner");
    let paths = common::temp_paths(dir.path());
    common::create_fake_model(&paths, "Test/Model");
    let script = common::write_fake_oxide(dir.path(), &std::env::current_exe().unwrap());
    let port = common::free_port();
    let config = fast_config(&paths, Some(script), port);
    let runtime_path = oxide_client::runtime_file_path(&paths, port);
    let expected_url = format!("http://127.0.0.1:{port}");

    let client = Client::connect_or_spawn_with("Test/Model", config.clone())
        .await
        .unwrap();
    assert!(client.is_owner());
    assert_eq!(client.server_url(), expected_url);
    assert!(client.meta().await.unwrap().is_ready());
    assert!(runtime_path.exists());

    client.shutdown().unwrap();
    assert!(!client.is_owner());
    assert!(!runtime_path.exists());
    assert!(
        Client::new(expected_url.clone())
            .unwrap()
            .meta()
            .await
            .is_err()
    );

    let second = Client::connect_or_spawn_with("Test/Model", config)
        .await
        .unwrap();
    assert!(second.is_owner());
    assert!(runtime_path.exists());
    drop(second);
    assert!(!runtime_path.exists());
    assert_eq!(
        oxide_client::list_servers(&paths).await.unwrap(),
        Vec::new()
    );
}

#[tokio::test]
async fn owner_crash_leaves_stale_file_that_discovery_cleans() {
    let dir = common::TempDir::new("oxide-crash");
    let paths = common::temp_paths(dir.path());
    common::create_fake_model(&paths, "Test/Model");
    let script = common::write_fake_oxide(dir.path(), &std::env::current_exe().unwrap());
    let port = common::free_port();
    let config = fast_config(&paths, Some(script), port);
    let runtime_path = oxide_client::runtime_file_path(&paths, port);

    let client = Client::connect_or_spawn_with("Test/Model", config.clone())
        .await
        .unwrap();
    assert!(client.is_owner());
    let runtime: RuntimeInfo =
        serde_json::from_slice(&std::fs::read(&runtime_path).unwrap()).unwrap();
    assert!(runtime.pid > 0);
    let status = Command::new("kill")
        .args(["-9", &runtime.pid.to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    wait_pid_dead(runtime.pid);
    assert!(runtime_path.exists());

    let servers = oxide_client::list_servers(&paths).await.unwrap();
    assert_eq!(servers, Vec::new());
    assert!(!runtime_path.exists());

    client.shutdown().unwrap();
    assert!(!client.is_owner());

    let recovered = Client::connect_or_spawn_with("Test/Model", config)
        .await
        .unwrap();
    assert!(recovered.is_owner());
    assert!(recovered.meta().await.unwrap().is_ready());
    recovered.shutdown().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_connect_or_spawn_has_one_owner() {
    let dir = common::TempDir::new("oxide-race");
    let paths = common::temp_paths(dir.path());
    common::create_fake_model(&paths, "Test/Model");
    let script = common::write_fake_oxide(dir.path(), &std::env::current_exe().unwrap());
    let port = common::free_port();
    let config = fast_config(&paths, Some(script), port);

    let (first, second) = tokio::join!(
        Client::connect_or_spawn_with("Test/Model", config.clone()),
        Client::connect_or_spawn_with("Test/Model", config.clone())
    );
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.server_url(), second.server_url());
    assert!(first.is_owner() ^ second.is_owner());
    let (owner, attached) = if first.is_owner() {
        (&first, &second)
    } else {
        (&second, &first)
    };
    attached.shutdown().unwrap();
    assert!(owner.meta().await.unwrap().is_ready());
    assert!(oxide_client::runtime_file_path(&paths, port).exists());
    owner.shutdown().unwrap();
    assert_eq!(
        oxide_client::list_servers(&paths).await.unwrap(),
        Vec::new()
    );
}

#[tokio::test]
async fn bind_failure_attaches_to_the_other_live_server() {
    let dir = common::TempDir::new("oxide-bind");
    let paths = common::temp_paths(dir.path());
    common::create_fake_model(&paths, "Test/Model");
    let server = common::TestServer::start("Test/Model");
    let script = common::write_bind_race_oxide(dir.path(), server.port(), "Test/Model");
    let config = fast_config(&paths, Some(script), server.port());
    let client = Client::connect_or_spawn_with("Test/Model", config)
        .await
        .unwrap();
    assert!(!client.is_owner());
    assert_eq!(client.server_url(), server.url());
    assert!(client.meta().await.unwrap().is_ready());
    client.shutdown().unwrap();
    assert!(
        Client::new(server.url())
            .unwrap()
            .meta()
            .await
            .unwrap()
            .is_ready()
    );
}

#[tokio::test]
async fn stale_runtime_file_is_removed_while_live_one_is_kept() {
    let dir = common::TempDir::new("oxide-stale");
    let paths = common::temp_paths(dir.path());
    let server = common::TestServer::start("Test/Model");
    let live_path = common::write_runtime_file(&paths, server.port(), "Test/Model");
    let dead_port = common::free_port();
    let dead_path = common::write_runtime_file(&paths, dead_port, "Dead");
    let servers = oxide_client::list_servers(&paths).await.unwrap();
    assert_eq!(servers.len(), 1);
    assert_eq!(servers[0].runtime.port, server.port());
    assert!(live_path.exists());
    assert!(!dead_path.exists());
}

fn wait_pid_dead(pid: u32) {
    for _ in 0..100 {
        let alive = Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .is_ok_and(|status| status.success());
        if !alive {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}
