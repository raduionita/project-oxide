//! `oxide-gui` desktop entry point.

use std::process::ExitCode;

use oxide_gui::{GuiOptions, run};

fn main() -> ExitCode {
    let options = match GuiOptions::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}
