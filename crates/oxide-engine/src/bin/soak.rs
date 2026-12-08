//! Runs the soak and exits non-zero if any invariant failed.
//!
//! ```text
//! cargo run --release -p oxide-engine --bin soak -- --hours 24
//! cargo run --release -p oxide-engine --bin soak -- --hours 0.01 --interval-ms 10
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use oxide_engine::{SoakConfig, soak, soak_directory};
use oxide_io::Bytes;

fn main() -> ExitCode {
    let mut config = SoakConfig::hours(24.0);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let parsed = match arg.as_str() {
            "--hours" => args.next().map_or_else(
                || Err("--hours needs a value".to_string()),
                |value| {
                    value
                        .parse::<f64>()
                        .map(|hours| {
                            config.duration = Duration::from_secs_f64((hours * 3600.0).max(0.0));
                        })
                        .map_err(|_| "--hours must be a number".to_string())
                },
            ),
            "--interval-ms" => args.next().map_or_else(
                || Err("--interval-ms needs a value".to_string()),
                |value| {
                    value
                        .parse::<u64>()
                        .map(|ms| config.interval = Duration::from_millis(ms))
                        .map_err(|_| "--interval-ms must be an integer".to_string())
                },
            ),
            "--dir" => args.next().map_or_else(
                || Err("--dir needs a value".to_string()),
                |dir| {
                    config.dir = PathBuf::from(dir);
                    Ok(())
                },
            ),
            "--seed" => args.next().map_or_else(
                || Err("--seed needs a value".to_string()),
                |value| {
                    value
                        .parse::<u64>()
                        .map(|seed| config.seed = seed)
                        .map_err(|_| "--seed must be an integer".to_string())
                },
            ),
            "--budget-gib" => args.next().map_or_else(
                || Err("--budget-gib needs a value".to_string()),
                |value| {
                    value
                        .parse::<f64>()
                        .map(|gib| config.budget = Bytes::from_gib(gib))
                        .map_err(|_| "--budget-gib must be a number".to_string())
                },
            ),
            other => Err(format!("unknown argument {other}")),
        };
        if let Err(error) = parsed {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    }
    println!("soak dir {}", soak_directory(&config).display());
    match soak(&config) {
        Ok(report) => {
            match serde_json::to_string_pretty(&report) {
                Ok(json) => println!("{json}"),
                Err(error) => {
                    eprintln!("error: cannot encode the report: {error}");
                    return ExitCode::FAILURE;
                }
            }
            if report.clean() {
                ExitCode::SUCCESS
            } else {
                eprintln!("soak failed: {:?}", report.violations);
                ExitCode::FAILURE
            }
        }
        Err(error) => {
            eprintln!("soak error: {error}");
            ExitCode::FAILURE
        }
    }
}
