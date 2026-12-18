//! Oxide terminal chat frontend.
//!
//! The crate is split into a pure state model, a Ratatui renderer, a background
//! network/storage worker, and an interactive terminal loop. The binary supports
//! both the live chat app and a deterministic `--headless` frame-cost gate.

#![allow(
    dead_code,
    unused_imports,
    clippy::struct_excessive_bools,
    clippy::struct_field_names
)]
#![deny(unsafe_code)]

pub mod app;
pub mod headless;
pub mod layout;
pub mod palette;
pub mod render;
pub mod state;
pub mod transcript;
pub mod worker;

use std::time::{Duration, Instant};

use ratatui::Terminal;
use ratatui::backend::TestBackend;

pub use app::{TuiError, TuiOptions, connect_client, run, run_with, run_with_client};
pub use headless::{BENCH_REQUEST_ID, HeadlessOptions, HeadlessReport, local_state, run_headless};
pub use palette::{ColorMode, PALETTE, Palette, Rgb, Theme};
pub use state::{
    Action, AppState, Composer, DEFAULT_SERVER_PORT, DeltaKind, LinkState, ModelBadge, ModelRow,
    ModelSelector, Notice, NoticeKind, ReasoningLevel, ReasoningSelector, RunningTurn, TurnEnd,
    UsagePanel,
};
pub use transcript::{Row, RowKind, Transcript};

/// A 60 fps frame, in milliseconds.
pub const FRAME_MS: f64 = 1000.0 / 60.0;

/// A 60 fps frame interval for the interactive loop.
pub const FRAME_DURATION: Duration = Duration::from_micros(16_667);

/// The measured cost of drawing frames.
#[derive(Debug, Clone, Copy)]
pub struct RenderCost {
    /// Frames drawn.
    pub frames: usize,
    /// Time spent drawing them, excluding the settling frame.
    pub elapsed: Duration,
}

impl RenderCost {
    /// Mean time per frame.
    #[must_use]
    pub fn per_frame(&self) -> Duration {
        if self.frames == 0 {
            Duration::ZERO
        } else {
            self.elapsed / self.frames as u32
        }
    }

    /// Share of a 60 fps budget the frame consumes, as a fraction.
    #[must_use]
    pub fn overhead(&self) -> f64 {
        self.per_frame().as_secs_f64() * 1000.0 / FRAME_MS
    }

    /// Frames per second the renderer could sustain.
    #[must_use]
    pub fn fps(&self) -> f64 {
        let seconds = self.per_frame().as_secs_f64();
        if seconds == 0.0 {
            f64::INFINITY
        } else {
            1.0 / seconds
        }
    }
}

/// Draws `frames` frames of `state` and measures the cost.
///
/// The first draw is a settling frame and is not timed: it fills the buffer,
/// while every later draw diffs against the previous one.
#[must_use]
pub fn render_cost(state: &mut AppState, width: u16, height: u16, frames: usize) -> RenderCost {
    state.resize(width, height);
    let backend = TestBackend::new(width, height);
    let Ok(mut terminal) = Terminal::new(backend) else {
        return RenderCost {
            frames: 0,
            elapsed: Duration::ZERO,
        };
    };
    let theme = Theme::truecolor();
    let _ = terminal.draw(|frame| render::draw(frame, state, &theme));
    let started = Instant::now();
    for _ in 0..frames {
        let _ = terminal.draw(|frame| render::draw(frame, state, &theme));
    }
    RenderCost {
        frames,
        elapsed: started.elapsed(),
    }
}

/// The cost of keeping the interface live while a model streams.
#[derive(Debug, Clone, Copy)]
pub struct StreamCost {
    /// Frames the loop could have drawn.
    pub ticks: usize,
    /// Frames actually drawn, because the state changed.
    pub drawn: usize,
    /// CPU time spent drawing.
    pub cpu: Duration,
    /// Simulated wall-clock time of the stream.
    pub wall: Duration,
}

impl StreamCost {
    /// Share of one core the interface consumed while streaming.
    #[must_use]
    pub fn overhead(&self) -> f64 {
        let wall = self.wall.as_secs_f64();
        if wall == 0.0 {
            0.0
        } else {
            self.cpu.as_secs_f64() / wall
        }
    }
}

/// Simulates a stream and measures what the interface costs while it runs.
///
/// A frame is drawn only when streaming deltas arrived during that frame, which
/// mirrors the redraw batching in the interactive loop.
#[must_use]
pub fn stream_cost(
    state: &mut AppState,
    width: u16,
    height: u16,
    tokens_per_second: u32,
    seconds: u32,
) -> StreamCost {
    state.resize(width, height);
    let backend = TestBackend::new(width, height);
    let Ok(mut terminal) = Terminal::new(backend) else {
        return StreamCost {
            ticks: 0,
            drawn: 0,
            cpu: Duration::ZERO,
            wall: Duration::ZERO,
        };
    };
    let theme = Theme::truecolor();
    let ticks = 60usize.saturating_mul(seconds as usize);
    let interval = 1000.0 / f64::from(tokens_per_second.max(1));
    let tick_ms = FRAME_MS;
    let mut token_clock = 0.0f64;
    let mut total = Duration::ZERO;
    let mut drawn = 0usize;
    for _ in 0..ticks {
        token_clock += tick_ms;
        let mut dirty = false;
        while token_clock >= interval {
            token_clock -= interval;
            let _ = state.append_stream_delta(BENCH_REQUEST_ID, DeltaKind::Content, "word ");
            if state.running.is_some() {
                dirty = true;
            }
        }
        if dirty {
            let started = Instant::now();
            let _ = terminal.draw(|frame| render::draw(frame, state, &theme));
            total += started.elapsed();
            drawn += 1;
        }
    }
    StreamCost {
        ticks,
        drawn,
        cpu: total,
        wall: Duration::from_secs_f64(ticks as f64 * FRAME_MS / 1000.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_twenty_thousand_token_transcript_stays_fast_and_bounded() {
        let mut short = local_state(2_000, 160, 48);
        let mut long = local_state(20_000, 160, 48);
        let rows = long.transcript.len();
        let stored = long.transcript.stored_bytes();
        let raw_bytes: usize = long
            .messages
            .iter()
            .map(|message| message.content.len() + message.reasoning.len())
            .sum();
        println!("transcript: {rows} rows, {stored} cached bytes for {raw_bytes} raw bytes");
        assert!(rows > 500, "{rows} rows");
        assert!(raw_bytes > 100_000, "{raw_bytes} raw bytes");
        assert!(stored < 2 * 1024 * 1024, "cached rows used {stored} bytes");
        assert!(
            stored < raw_bytes.saturating_mul(4).max(1),
            "cached rows {stored} should stay near raw text {raw_bytes}"
        );

        let short_cost = render_cost(&mut short, 160, 48, 120);
        let long_cost = render_cost(&mut long, 160, 48, 120);
        println!(
            "2k: {:.3} ms/frame ({:.0} fps) · 20k: {:.3} ms/frame ({:.0} fps, {:.2}% of budget)",
            short_cost.per_frame().as_secs_f64() * 1000.0,
            short_cost.fps(),
            long_cost.per_frame().as_secs_f64() * 1000.0,
            long_cost.fps(),
            long_cost.overhead() * 100.0,
        );
        assert_eq!(long_cost.frames, 120);
        assert!(
            long_cost.per_frame().as_secs_f64() * 1000.0 < FRAME_MS,
            "frame took {:.2} ms, budget {FRAME_MS:.2} ms",
            long_cost.per_frame().as_secs_f64() * 1000.0
        );
        let ratio =
            long_cost.per_frame().as_secs_f64() / short_cost.per_frame().as_secs_f64().max(1e-9);
        assert!(
            ratio < 3.0,
            "frame cost scaled {ratio:.2}x with 10x the transcript"
        );
    }

    #[test]
    fn streaming_redraws_are_batched_to_frame_interval() {
        let mut state = local_state(20_000, 160, 48);
        let cost = stream_cost(&mut state, 160, 48, 30, 10);
        println!(
            "stream: {} tick(s), {} frame(s), {:.3} s CPU over {:.1} s = {:.3}% of a core",
            cost.ticks,
            cost.drawn,
            cost.cpu.as_secs_f64(),
            cost.wall.as_secs_f64(),
            cost.overhead() * 100.0,
        );
        assert_eq!(cost.ticks, 600);
        assert!(cost.drawn <= 302, "{} frames drawn", cost.drawn);
        assert!(cost.drawn >= 299, "{} frames drawn", cost.drawn);
        let limit = if cfg!(debug_assertions) { 0.15 } else { 0.01 };
        assert!(
            cost.overhead() < limit,
            "interface took {:.3}% of a core (limit {:.1}%)",
            cost.overhead() * 100.0,
            limit * 100.0
        );
        assert_eq!(stream_cost(&mut state, 80, 24, 0, 0).ticks, 0);
    }

    #[test]
    fn render_cost_zero_frames_is_zero() {
        let mut state = local_state(100, 80, 24);
        let cost = render_cost(&mut state, 80, 24, 0);
        assert!(cost.per_frame().is_zero());
        let one = render_cost(&mut state, 80, 24, 1);
        assert_eq!(one.frames, 1);
        assert!(one.per_frame().as_nanos() > 0);
    }
}
