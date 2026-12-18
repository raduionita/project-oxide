//! `oxide-tui`: interactive terminal chat frontend and headless frame gate.

use std::process::ExitCode;

use oxide_tui::{DEFAULT_SERVER_PORT, HeadlessOptions, TuiOptions, run, run_headless};

const HELP: &str = "\
oxide-tui - terminal chat frontend for Oxide

USAGE:
  oxide-tui [--server URL | --port PORT] [--model MODEL] [--no-spawn]
  oxide-tui --headless [--tokens N] [--frames N] [--width N] [--height N] [--tps N]

OPTIONS:
  --server URL    attach to an existing server URL instead of discovering or spawning
  --port PORT     preferred discovery and spawn port (default 1234)
  --model MODEL   model query used when spawning a server (default: last used or first local model)
  --no-spawn      attach to an existing server, never spawn one
  --headless      run the deterministic render/stream cost gate and print JSON
  --tokens N      synthetic transcript tokens for --headless (default 20000)
  --frames N      timed frames for --headless (default 240)
  --width N       viewport width for --headless (default 160)
  --height N      viewport height for --headless (default 48)
  --tps N         streaming tokens per second for --headless (default 30)
  -h, --help      show this help
";

#[derive(Debug, Clone)]
struct Options {
    headless: bool,
    tokens: usize,
    frames: usize,
    width: u16,
    height: u16,
    tps: u32,
    server: Option<String>,
    port: u16,
    model: Option<String>,
    no_spawn: bool,
    help: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            headless: false,
            tokens: 20_000,
            frames: 240,
            width: 160,
            height: 48,
            tps: 30,
            server: None,
            port: DEFAULT_SERVER_PORT,
            model: None,
            no_spawn: false,
            help: false,
        }
    }
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        let value = |index: usize| -> Result<&str, String> {
            args.get(index + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{arg} needs a value"))
        };
        match arg {
            "-h" | "--help" => options.help = true,
            "--headless" => options.headless = true,
            "--no-spawn" => options.no_spawn = true,
            "--tokens" => {
                options.tokens = value(index)?
                    .parse()
                    .map_err(|_| "--tokens must be a number".to_string())?;
                index += 1;
            }
            "--frames" => {
                options.frames = value(index)?
                    .parse()
                    .map_err(|_| "--frames must be a number".to_string())?;
                index += 1;
            }
            "--width" => {
                options.width = value(index)?
                    .parse()
                    .map_err(|_| "--width must be a number".to_string())?;
                index += 1;
            }
            "--height" => {
                options.height = value(index)?
                    .parse()
                    .map_err(|_| "--height must be a number".to_string())?;
                index += 1;
            }
            "--tps" => {
                options.tps = value(index)?
                    .parse()
                    .map_err(|_| "--tps must be a number".to_string())?;
                index += 1;
            }
            "--server" => {
                options.server = Some(value(index)?.to_string());
                index += 1;
            }
            "--port" => {
                options.port = value(index)?
                    .parse()
                    .map_err(|_| "--port must be a number between 1 and 65535".to_string())?;
                if options.port == 0 {
                    return Err("--port must be between 1 and 65535".into());
                }
                index += 1;
            }
            "--model" => {
                options.model = Some(value(index)?.to_string());
                index += 1;
            }
            other => return Err(format!("unknown argument {other}")),
        }
        index += 1;
    }
    Ok(options)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = match parse(&args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!("run `oxide-tui --help` for usage");
            return ExitCode::from(2);
        }
    };
    if options.help {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if options.headless {
        let headless = HeadlessOptions {
            tokens: options.tokens,
            frames: options.frames,
            width: options.width,
            height: options.height,
            tps: options.tps,
        };
        return match run_headless(headless) {
            Ok(report) => {
                println!("{}", report.json());
                if report.passed() {
                    ExitCode::SUCCESS
                } else {
                    eprintln!("{}", report.failure_message());
                    ExitCode::FAILURE
                }
            }
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::from(2)
            }
        };
    }
    let tui_options = TuiOptions {
        server: options.server,
        port: options.port,
        model: options.model,
        no_spawn: options.no_spawn,
        oxide_bin: None,
    };
    match run(tui_options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
