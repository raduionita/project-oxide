//! `oxide-gui` — the desktop frontend.
//!
//! Without the `tauri-shell` feature the binary is a self-test of the IPC
//! protocol: it drives a scripted session and prints the event stream, which is
//! what `cargo run -p oxide-gui` does on a machine with no window server.

#[cfg(not(feature = "tauri-shell"))]
use oxide_gui::{Backend, Event, ModelInfo};

fn main() -> std::process::ExitCode {
    #[cfg(feature = "tauri-shell")]
    {
        match oxide_gui::tauri_shell::run() {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                std::process::ExitCode::FAILURE
            }
        }
    }
    #[cfg(not(feature = "tauri-shell"))]
    {
        selftest()
    }
}

#[cfg(not(feature = "tauri-shell"))]
fn selftest() -> std::process::ExitCode {
    let mut backend = Backend::new(vec![
        ModelInfo {
            path: "/models/qwen3.8-27b".to_string(),
            name: "qwen3.8-27b".to_string(),
            bytes: 18_000_000_000,
            quant: "4-bit".to_string(),
        },
        ModelInfo {
            path: "/models/qwen4-80b".to_string(),
            name: "qwen4-80b".to_string(),
            bytes: 42_000_000_000,
            quant: "4-bit".to_string(),
        },
    ]);
    let script = [
        r#"{"command":"refresh"}"#,
        r#"{"command":"set_context","tokens":131072}"#,
        r#"{"command":"pick_model","path":"/models/qwen4-80b"}"#,
        r#"{"command":"toggle_reasoning"}"#,
        r#"{"command":"send_prompt","text":"hello"}"#,
        r#"{"command":"cancel"}"#,
    ];
    for line in script {
        match backend.handle_json(line) {
            Ok(event) => {
                let kind = match serde_json::from_str::<Event>(&event) {
                    Ok(Event::Snapshot { snapshot }) => format!(
                        "snapshot rev {} · context {} · model {} · running {}",
                        snapshot.revision,
                        snapshot.context,
                        snapshot.model.as_deref().unwrap_or("none"),
                        snapshot.running
                    ),
                    Ok(Event::Warning { size, .. }) => format!("warning {size}"),
                    Ok(Event::Rejected { reason }) => format!("rejected {reason}"),
                    Err(error) => format!("undecodable event: {error}"),
                };
                println!("{line} -> {kind}");
            }
            Err(error) => {
                eprintln!("{line} -> error: {error}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    std::process::ExitCode::SUCCESS
}
