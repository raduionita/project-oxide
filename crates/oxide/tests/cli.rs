use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxide-cli-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_fake_oxide(dir: &Path) -> PathBuf {
    let script = dir.join("fake_oxide.py");
    let body = r"#!/usr/bin/env python3
import http.server, json, os, signal, socketserver, sys, time
port = 4321
for i, arg in enumerate(sys.argv):
    if arg == '--port' and i + 1 < len(sys.argv):
        port = int(sys.argv[i + 1])
home = os.environ.get('OXIDE_HOME', os.path.expanduser('~/.oxide'))
run = os.path.join(home, 'run')
os.makedirs(run, exist_ok=True)
pid = os.getpid()
runtime = {
    'pid': pid,
    'port': port,
    'bind': f'127.0.0.1:{port}',
    'model': 'fake-model',
    'started_at': int(time.time()),
    'protocol': 1,
}
path = os.path.join(run, f'server-{port}.json')
tmp = path + '.tmp'
with open(tmp, 'w') as handle:
    json.dump(runtime, handle)
os.replace(tmp, path)
marker = os.environ.get('OXIDE_FAKE_MARKER')
if marker:
    with open(marker, 'w') as handle:
        json.dump({
            'argv': sys.argv[1:],
            'api_key': os.environ.get('OXIDE_API_KEY'),
        }, handle)
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == '/health':
            body = json.dumps({
                'status': 'ok',
                'protocol': 1,
                'version': 'test',
                'pid': pid,
                'uptime_ms': 1,
                'state': 'ready',
                'closing': False,
            }).encode()
        elif self.path == '/ready':
            body = json.dumps({'ready': True, 'status': 'ready', 'model': 'fake-model'}).encode()
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
socketserver.TCPServer.allow_reuse_address = True
server = socketserver.TCPServer(('127.0.0.1', port), Handler)
def stop(signum, frame):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    server.server_close()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
server.serve_forever()
";
    std::fs::write(&script, body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();
    }
    script
}

fn python_available() -> bool {
    Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}

fn oxide() -> Command {
    Command::new(env!("CARGO_BIN_EXE_oxide"))
}

#[test]
fn background_serve_passes_key_via_env_and_stop_verifies_health() {
    if !python_available() {
        return;
    }
    let dir = temp_dir("background");
    let home = dir.join("home");
    let fake = write_fake_oxide(&dir);
    let marker = dir.join("marker.json");
    let port = free_port();
    let output = oxide()
        .env("OXIDE_HOME", &home)
        .env("OXIDE_BIN", &fake)
        .env("OXIDE_FAKE_MARKER", &marker)
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--model",
            "fake",
            "--background",
            "--api-key",
            "top-secret",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("running in background"));
    assert!(!stdout.contains("top-secret"));
    let runtime_path = home.join(format!("run/server-{port}.json"));
    assert!(runtime_path.is_file());
    let runtime = std::fs::read_to_string(&runtime_path).unwrap();
    assert!(!runtime.contains("top-secret"));
    assert!(home.join(format!("logs/server-{port}.log")).is_file());
    let marker_value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&marker).unwrap()).unwrap();
    assert_eq!(marker_value["api_key"], "top-secret");
    let argv = marker_value["argv"].as_array().unwrap();
    assert!(!argv.iter().any(|arg| arg == "--api-key"));
    assert!(!argv.iter().any(|arg| arg == "top-secret"));

    let stopped = oxide()
        .env("OXIDE_HOME", &home)
        .arg("stop")
        .output()
        .unwrap();
    assert!(
        stopped.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&stopped.stderr)
    );
    assert!(String::from_utf8_lossy(&stopped.stdout).contains("stopped Oxide server"));
    assert!(!runtime_path.exists());
    let missing = oxide()
        .env("OXIDE_HOME", &home)
        .arg("stop")
        .output()
        .unwrap();
    assert!(missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stdout).contains("no running Oxide servers"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn background_quiet_and_stop_all_handle_multiple_servers() {
    if !python_available() {
        return;
    }
    let dir = temp_dir("stop-all");
    let home = dir.join("home");
    let fake = write_fake_oxide(&dir);
    let port_a = free_port();
    let port_b = free_port();
    for port in [port_a, port_b] {
        let output = oxide()
            .env("OXIDE_HOME", &home)
            .env("OXIDE_BIN", &fake)
            .args([
                "--quiet",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--model",
                "fake",
                "--background",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"");
        assert!(home.join(format!("run/server-{port}.json")).is_file());
    }
    let stopped = oxide()
        .env("OXIDE_HOME", &home)
        .args(["stop", "--all"])
        .output()
        .unwrap();
    assert!(
        stopped.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&stopped.stderr)
    );
    let stdout = String::from_utf8_lossy(&stopped.stdout);
    assert!(stdout.contains(&format!("port {port_a}")));
    assert!(stdout.contains(&format!("port {port_b}")));
    assert!(!home.join(format!("run/server-{port_a}.json")).exists());
    assert!(!home.join(format!("run/server-{port_b}.json")).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn foreground_serve_reports_startup_errors_and_quiet_keeps_stderr() {
    let dir = temp_dir("foreground");
    let home = dir.join("home");
    let output = oxide()
        .env("OXIDE_HOME", &home)
        .args([
            "--quiet",
            "serve",
            "--foreground",
            "--model",
            "definitely-missing-model",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(output.stdout, b"");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("error:"));
    assert!(stderr.contains("definitely-missing-model"));
    let _ = std::fs::remove_dir_all(&dir);
}
