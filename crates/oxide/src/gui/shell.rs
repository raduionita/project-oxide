//! Tauri window hosting the shared loopback UI.

use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};

use super::{GuiError, GuiOptions, RunningHost};

/// Shutdown handle shared with Tauri run events.
struct Lifecycle {
    stop: Mutex<Option<Sender<()>>>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl Lifecycle {
    fn signal_stop(&self) {
        if let Ok(mut guard) = self.stop.lock() {
            guard.take();
        }
    }

    fn join(&self) {
        self.signal_stop();
        if let Ok(mut guard) = self.join.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

struct HostStart {
    url: String,
    stop: Sender<()>,
    join: JoinHandle<()>,
}

fn spawn_host(options: GuiOptions) -> Result<HostStart, String> {
    let (ready_tx, ready_rx): (Sender<Result<String, String>>, Receiver<_>) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let join = std::thread::Builder::new()
        .name("oxide-ui-host".into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = ready_tx.send(Err(format!("runtime: {error}")));
                    return;
                }
            };
            runtime.block_on(async move {
                match RunningHost::start(&options).await {
                    Ok(host) => {
                        let url = host.url().to_string();
                        let _ = ready_tx.send(Ok(url));
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = stop_rx.recv();
                        })
                        .await;
                        host.shutdown().await;
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.to_string()));
                    }
                }
            });
        })
        .map_err(|error| format!("failed to start host thread: {error}"))?;
    let url = match ready_rx.recv_timeout(Duration::from_secs(60)) {
        Ok(Ok(url)) => url,
        Ok(Err(error)) => {
            let _ = stop_tx.send(());
            let _ = join.join();
            return Err(error);
        }
        Err(error) => {
            let _ = stop_tx.send(());
            let _ = join.join();
            return Err(format!("timed out starting Oxide host: {error}"));
        }
    };
    Ok(HostStart {
        url,
        stop: stop_tx,
        join,
    })
}

fn error_window(app: &tauri::App, detail: &str) -> Result<(), GuiError> {
    eprintln!("oxide gui startup error: {detail}");
    WebviewWindowBuilder::new(app, "main", WebviewUrl::App("error.html".into()))
        .title("Oxide - startup error")
        .inner_size(640.0, 360.0)
        .min_inner_size(480.0, 280.0)
        .build()
        .map(|_| ())
        .map_err(|error| GuiError::Usage(format!("failed to open error window: {error}")))
}

/// Starts the Tauri window and keeps the host alive until exit.
///
/// # Errors
/// Returns a startup error when the window or UI host cannot be created.
pub fn run(options: GuiOptions) -> Result<(), GuiError> {
    let host = match spawn_host(options) {
        Ok(host) => Some(host),
        Err(error) => {
            // Keep the error detail in a thread-local handoff for setup.
            ERROR_DETAIL.with(|slot| *slot.borrow_mut() = Some(error));
            None
        }
    };
    let mut host = host;
    let has_host = host.is_some();
    let builder = tauri::Builder::default();
    let app = builder
        .setup(move |app| {
            if has_host {
                let host = host.take().expect("host checked");
                let url: tauri::Url = host
                    .url
                    .parse()
                    .map_err(|error| format!("invalid local UI URL: {error}"))?;
                let local_origin = url.origin().ascii_serialization();
                app.manage(Lifecycle {
                    stop: Mutex::new(Some(host.stop)),
                    join: Mutex::new(Some(host.join)),
                });
                WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                    .title("Oxide")
                    .inner_size(1280.0, 800.0)
                    .min_inner_size(960.0, 640.0)
                    .on_navigation(move |target| {
                        target.origin().ascii_serialization() == local_origin
                    })
                    .build()?;
                Ok(())
            } else {
                let detail = ERROR_DETAIL
                    .with(|slot| slot.borrow_mut().take())
                    .unwrap_or_else(|| "unknown startup error".into());
                error_window(app, &detail)?;
                Ok(())
            }
        })
        .build(tauri::generate_context!())
        .map_err(|error| GuiError::Usage(format!("failed to build window: {error}")))?;
    app.run(|handle, event| match event {
        RunEvent::WindowEvent {
            event: WindowEvent::CloseRequested { .. },
            ..
        } => {
            handle.state::<Lifecycle>().signal_stop();
        }
        RunEvent::Exit => {
            if let Some(state) = handle.try_state::<Lifecycle>() {
                state.join();
            }
        }
        _ => {}
    });
    Ok(())
}

thread_local! {
    static ERROR_DETAIL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}
