//! `oxide-tui` — the terminal frontend.
//!
//! With no arguments it opens the interactive interface. `--headless` measures the
//! renderer against a synthetic 20 000-token transcript and exits non-zero if the
//! frame gate fails, which is what `cargo xtask tui-bench` runs.

use std::io::{self, Stdout};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use oxide_tui::state::{Action, RowKind};
use oxide_tui::{FRAME_MS, demo_state, render, render_cost, stream_cost};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

#[derive(Debug, Clone, Copy)]
struct Options {
    demo: bool,
    headless: bool,
    tokens: usize,
    frames: usize,
    width: u16,
    height: u16,
    tps: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            demo: false,
            headless: false,
            tokens: 20_000,
            frames: 120,
            width: 160,
            height: 48,
            tps: 30,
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
            "--demo" => options.demo = true,
            "--headless" => options.headless = true,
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
            return ExitCode::from(2);
        }
    };
    if options.headless {
        return headless(options);
    }
    match interactive(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn headless(options: Options) -> ExitCode {
    let mut state = demo_state(options.tokens);
    let cost = render_cost(&state, options.width, options.height, options.frames);
    let per_frame = cost.per_frame().as_secs_f64() * 1000.0;
    let over_budget = cost.overhead();
    let stream = stream_cost(&mut state, options.width, options.height, options.tps, 10);
    let overhead = stream.overhead();
    println!(
        "{{\"tokens\":{},\"frames\":{},\"width\":{},\"height\":{},\"per_frame_ms\":{per_frame:.4},\"fps\":{:.1},\"frame_budget\":{over_budget:.5},\"tps\":{},\"drawn\":{},\"overhead\":{overhead:.5}}}",
        options.tokens,
        options.frames,
        options.width,
        options.height,
        cost.fps(),
        options.tps,
        stream.drawn,
    );
    let budget_ok = per_frame < FRAME_MS;
    let overhead_ok = overhead < 0.01;
    if budget_ok && overhead_ok {
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "frame gate failed: {per_frame:.3} ms/frame (budget {FRAME_MS:.2} ms), \
             streaming overhead {:.3}% of a core at {} tok/s (limit 1%)",
            overhead * 100.0,
            options.tps
        );
        ExitCode::FAILURE
    }
}

fn interactive(options: Options) -> Result<(), String> {
    enable_raw_mode().map_err(|error| error.to_string())?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).map_err(|error| error.to_string())?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|error| error.to_string())?;
    let result = event_loop(&mut terminal, options);
    disable_raw_mode().ok();
    let mut stdout = io::stdout();
    let _ = execute!(stdout, LeaveAlternateScreen);
    result
}

/// A stand-in for a generation: appends demo words on a timer so the interface
/// can be exercised without a model.
struct DemoStream {
    words: Vec<&'static str>,
    cursor: usize,
    next: Instant,
}

impl DemoStream {
    fn new() -> Self {
        Self {
            words: vec![
                "streaming",
                "a",
                "synthetic",
                "answer",
                "so",
                "the",
                "panes",
                "update",
                "at",
                "frame",
                "rate",
                "and",
                "the",
                "renderer",
                "never",
                "touches",
                "more",
                "than",
                "the",
                "visible",
                "rows",
                "of",
                "the",
                "transcript",
            ],
            cursor: 0,
            next: Instant::now(),
        }
    }

    fn due(&mut self) -> bool {
        let now = Instant::now();
        if now >= self.next {
            self.next = now + Duration::from_millis(30);
            true
        } else {
            false
        }
    }

    fn next_word(&mut self) -> &'static str {
        let word = self.words[self.cursor % self.words.len()];
        self.cursor += 1;
        word
    }
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    options: Options,
) -> Result<(), String> {
    let mut state = if options.demo {
        demo_state(0)
    } else {
        let mut state = demo_state(0);
        state
            .transcript
            .push_line("no engine attached · run with --demo", RowKind::Event);
        state
    };
    let mut stream = DemoStream::new();
    let mut running = options.demo;
    loop {
        terminal
            .draw(|frame| render::draw(frame, &state))
            .map_err(|error| error.to_string())?;
        state.running = running;
        if running && stream.due() {
            let word = stream.next_word();
            state.push_answer(word);
            state.push_answer(" ");
            state.metrics.token(30.0);
            if stream.cursor > options.tokens {
                running = false;
                state.transcript.push_line("done", RowKind::Event);
            }
        }
        if !event::poll(Duration::from_millis(16)).map_err(|error| error.to_string())? {
            continue;
        }
        let event = event::read().map_err(|error| error.to_string())?;
        let Event::Key(key) = event else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match state.key(key) {
            Action::Quit => return Ok(()),
            Action::Cancel => running = false,
            Action::Submit(text) => {
                let mut prompt = String::new();
                prompt.push_str(&text);
                state.transcript.push_line(&prompt, RowKind::Prompt);
                running = true;
                stream = DemoStream::new();
            }
            Action::None => {}
        }
    }
}
