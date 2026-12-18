use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use oxide_client::RuntimeInfo;
use oxide_io::OxidePaths;
use serde_json::{Value, json};

static NEXT: AtomicU64 = AtomicU64::new(0);

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{serial}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub struct TestServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    crash: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TestServer {
    pub fn start(model: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        Self::from_listener(listener, model)
    }

    pub fn start_at(addr: SocketAddr, model: &str) -> std::io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        Ok(Self::from_listener(listener, model))
    }

    fn from_listener(listener: TcpListener, model: &str) -> Self {
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let crash = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);
        let thread_crash = Arc::clone(&crash);
        let model = model.to_owned();
        let handle = thread::spawn(move || {
            accept_loop(&listener, &model, &thread_shutdown, &thread_crash);
        });
        Self {
            addr,
            shutdown,
            crash,
            handle: Some(handle),
        }
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    pub fn crash_requested(&self) -> bool {
        self.crash.load(Ordering::SeqCst)
    }

    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn temp_paths(dir: &Path) -> OxidePaths {
    let paths = OxidePaths {
        home: dir.to_path_buf(),
        models: dir.join("models"),
        cache: dir.join("cache"),
        logs: dir.join("logs"),
        chats: dir.join("chats"),
        run: dir.join("run"),
        settings: dir.join("settings.json"),
        hf_cache: dir.join("hf"),
    };
    paths.ensure().unwrap();
    paths
}

pub fn create_fake_model(paths: &OxidePaths, name: &str) -> PathBuf {
    let dir = paths.models.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    dir
}

pub fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

pub fn runtime_info(port: u16, bind: &str, model: &str) -> RuntimeInfo {
    RuntimeInfo::for_current_process(port, bind, Some(model.to_owned()))
}

pub fn write_runtime_file(paths: &OxidePaths, port: u16, model: &str) -> PathBuf {
    let runtime = runtime_info(port, &format!("127.0.0.1:{port}"), model);
    let path = oxide_client::runtime_file_path(paths, port);
    std::fs::create_dir_all(&paths.run).unwrap();
    std::fs::write(&path, serde_json::to_vec(&runtime).unwrap()).unwrap();
    path
}

pub fn write_fake_oxide(dir: &Path, exe: &Path) -> PathBuf {
    let script = dir.join("oxide");
    let quoted_exe = shell_quote(&exe.to_string_lossy());
    let body = format!(
        "#!/bin/sh\nhost=\"127.0.0.1\"\nport=\"\"\nmodel=\"\"\nwhile [ \"$#\" -gt 0 ]; do\n  case \"$1\" in\n    --host) host=\"$2\"; shift 2 ;;\n    --port) port=\"$2\"; shift 2 ;;\n    --model) model=\"$2\"; shift 2 ;;\n    *) shift ;;\n  esac\ndone\nbind=\"$host:$port\"\nOXIDE_CLIENT_TEST_BIND=\"$bind\" OXIDE_CLIENT_TEST_MODEL=\"$model\" exec {quoted_exe} helper_server_process --exact --nocapture\n"
    );
    std::fs::write(&script, body).unwrap();
    make_executable(&script);
    script
}

pub fn write_bind_race_oxide(dir: &Path, port: u16, model: &str) -> PathBuf {
    let script = dir.join("oxide-bind-race");
    let runtime = runtime_info(port, &format!("127.0.0.1:{port}"), model);
    let json = serde_json::to_string(&runtime).unwrap();
    let quoted_json = shell_quote(&json);
    let body = format!(
        "#!/bin/sh\nmkdir -p \"$OXIDE_HOME/run\"\nprintf '%s' {quoted_json} > \"$OXIDE_HOME/run/server-{port}.json\"\nexit 1\n"
    );
    std::fs::write(&script, body).unwrap();
    make_executable(&script);
    script
}

fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn make_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).unwrap();
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn accept_loop(listener: &TcpListener, model: &str, shutdown: &AtomicBool, crash: &AtomicBool) {
    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                handle_connection(&mut stream, model, crash);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(2));
            }
            Err(_) => break,
        }
    }
}

fn handle_connection(stream: &mut TcpStream, model: &str, crash: &AtomicBool) {
    let Some((method, path, body)) = read_request(stream) else {
        return;
    };
    let port = stream.local_addr().map_or(0, |addr| addr.port());
    if method == "GET" && path == "/oxide/v1/meta" {
        let body = meta_json(model, port).to_string();
        write_response(stream, 200, "application/json", body.as_bytes());
        return;
    }
    if method == "GET" && path == "/oxide/v1/models" {
        let body = json!({
            "models": [{
                "id": model,
                "name": model,
                "repo_id": model,
                "revision": null,
                "kind": "checkpoint",
                "size": 1024,
                "active": true,
                "available": true,
                "pinned": false
            }],
            "active": model,
            "status": "ready",
            "pinned": false,
            "loading": null
        })
        .to_string();
        write_response(stream, 200, "application/json", body.as_bytes());
        return;
    }
    if method == "GET" && path == "/oxide/v1/usage" {
        let body = json!({
            "model": model,
            "busy": 0,
            "last": null,
            "usage": null,
            "totals": {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prefill_ms": 0.0,
                "ttft_ms": 0.0,
                "decode_ms": 0.0,
                "total_ms": 0.0
            },
            "memory": {"ram_bytes": 4096, "metal_bytes": 8192, "sampled_at_ms": 1},
            "live": {"active_requests": 0, "ram_bytes": 4096, "metal_bytes": 8192},
            "counters": {
                "requests": 0,
                "refused": 0,
                "tokens": 0,
                "cache_hits": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prefill_nanos": 0,
                "decode_nanos": 0
            }
        })
        .to_string();
        write_response(stream, 200, "application/json", body.as_bytes());
        return;
    }
    if method == "POST" && path == "/oxide/v1/models/load" {
        let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let requested = request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(model);
        if requested == "fail" {
            let error = json!({"error": {"message": "load failed: bad checkpoint", "type": "model_load_failed"}});
            write_response(
                stream,
                503,
                "application/json",
                error.to_string().as_bytes(),
            );
            return;
        }
        let mut response = meta_json(requested, port);
        response["loaded"] = json!({"id": requested, "path": format!("/models/{requested}")});
        let body = response.to_string();
        write_response(stream, 200, "application/json", body.as_bytes());
        return;
    }
    if method == "POST" && path == "/oxide/v1/complete" {
        handle_complete(stream, model, &body);
        return;
    }
    if method == "POST" && path == "/test/crash" {
        crash.store(true, Ordering::SeqCst);
        write_response(stream, 200, "application/json", b"{}");
        return;
    }
    let error = json!({"error": {"message": "not found", "type": "not_found"}});
    write_response(
        stream,
        404,
        "application/json",
        error.to_string().as_bytes(),
    );
}

fn handle_complete(stream: &mut TcpStream, model: &str, body: &[u8]) {
    let request: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if messages == 0 {
        let error = json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}});
        write_response(
            stream,
            400,
            "application/json",
            error.to_string().as_bytes(),
        );
        return;
    }
    let streamed = request
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if streamed {
        let usage = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
        let segments = vec![
            ": keepalive\r\n\r\n".to_owned(),
            "event: reasoning\r\ndata: {\"type\":\"reasoning\",\"text\":\"thin \",\"section\":\"reasoning\"}\r\n\r\n".to_owned(),
            "event: ping\r\ndata: {\"ignored\":true}\r\n\r\n".to_owned(),
            "event: content\r\ndata: {\"type\":\"content\",\"text\":\"hel\",\"section\":\"content\"}\r\n\r\n".to_owned(),
            "event: content\r\ndata: {\"type\":\"content\",\"text\":\"lo\",\"section\":\"content\"}\r\n\r\n".to_owned(),
            format!(
                "event: usage\r\ndata: {}\r\n\r\n",
                json!({"type": "usage", "usage": usage})
            ),
            format!(
                "event: done\r\ndata: {}\r\n\r\n",
                json!({
                    "type": "done",
                    "model": model,
                    "finish_reason": "stop",
                    "reason": "eos",
                    "usage": usage
                })
            ),
        ];
        write_sse(stream, &segments);
        return;
    }
    let response = json!({
        "id": "cmpl-oxide",
        "object": "oxide.completion",
        "model": model,
        "reasoning": "thin ",
        "content": "hello",
        "finish_reason": "stop",
        "done": "eos",
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "pp_tps": 12.5,
            "tg_tps": 34.5,
            "ttft_ms": 1.5
        }
    });
    write_response(
        stream,
        200,
        "application/json",
        response.to_string().as_bytes(),
    );
}

fn meta_json(model: &str, port: u16) -> Value {
    json!({
        "protocol": 1,
        "version": "test",
        "status": "ready",
        "phase": "ready",
        "model": {
            "id": model,
            "path": "checkpoint",
            "template": "plain",
            "context": 8192,
            "reference": false,
            "reasoning": false,
            "reasoning_supported": false,
            "draft": null,
            "lora": null,
            "pinned": false,
            "status": "ready",
            "path_id": "test",
            "capacity": 4,
            "max_context": 8192
        },
        "loaded": null,
        "engine": {"path_id": "test", "capacity": 4, "slots": 0, "reference": false},
        "pinned": false,
        "port": port,
        "bind": format!("127.0.0.1:{port}"),
        "uptime_ms": 1,
        "capabilities": {
            "stateless_completion": true,
            "streaming": true,
            "switching": true,
            "reasoning_levels": ["off", "low", "medium", "high"],
            "openai": true,
            "anthropic": true,
            "ollama": true
        },
        "endpoints": {
            "complete": "/oxide/v1/complete",
            "meta": "/oxide/v1/meta",
            "models": "/oxide/v1/models",
            "load": "/oxide/v1/models/load",
            "usage": "/oxide/v1/usage"
        }
    })
}

fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut data = Vec::new();
    let mut buffer = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find_bytes(&data, b"\r\n\r\n") {
            break position + 4;
        }
        let count = stream.read(&mut buffer).ok()?;
        if count == 0 {
            return None;
        }
        data.extend_from_slice(&buffer[..count]);
    };
    let text = String::from_utf8_lossy(&data[..header_end]).into_owned();
    let mut lines = text.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.split('?').next()?.to_owned();
    let content_length = lines
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while data.len() < header_end + content_length {
        let count = stream.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        data.extend_from_slice(&buffer[..count]);
    }
    let end = (header_end + content_length).min(data.len());
    Some((method, path, data[header_end..end].to_vec()))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn write_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_sse(stream: &mut TcpStream, segments: &[String]) {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(header.as_bytes()).is_err() {
        return;
    }
    for segment in segments {
        if stream.write_all(segment.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();
        thread::sleep(Duration::from_millis(1));
    }
}
