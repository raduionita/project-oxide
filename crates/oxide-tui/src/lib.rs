//! The terminal interface.
//!
//! Two things are separated on purpose:
//!
//! - [`state`] holds what the interface knows. It is plain Rust: no terminal, no
//!   clock, and every mutation is a counter or an append.
//! - [`render`] draws one frame from that state, and reads only the rows its
//!   rectangle can show.
//!
//! The split is what makes the frame gate meaningful. [`render_cost`] drives the
//! real renderer against a [`ratatui::backend::TestBackend`] and reports both the
//! per-frame time and the fraction of a 60 fps budget it consumes, so "60 fps at
//! a 20k-token transcript; <1% CPU overhead" is a number, not a claim.

#![deny(unsafe_code)]

pub mod render;
pub mod state;

use std::time::{Duration, Instant};

use ratatui::Terminal;
use ratatui::backend::TestBackend;

pub use state::{
    AcceptanceRow, Action, AppState, ContextSlider, KvTiers, Metrics, ModelPicker, PromptEditor,
    Ring, Row, RowKind, Transcript,
};

/// A 60 fps frame, in milliseconds.
pub const FRAME_MS: f64 = 1000.0 / 60.0;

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
/// while every later draw diffs against the previous one, which is what a live
/// loop does.
#[must_use]
pub fn render_cost(state: &AppState, width: u16, height: u16, frames: usize) -> RenderCost {
    let backend = TestBackend::new(width, height);
    let Ok(mut terminal) = Terminal::new(backend) else {
        return RenderCost {
            frames: 0,
            elapsed: Duration::ZERO,
        };
    };
    let _ = terminal.draw(|frame| render::draw(frame, state));
    let started = Instant::now();
    for _ in 0..frames {
        let _ = terminal.draw(|frame| render::draw(frame, state));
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
/// A frame is drawn only when the state changed, which is what a real loop does:
/// repainting an unchanged frame sixty times a second would be work with no
/// visible result. The simulation advances a token clock at `tokens_per_second`
/// and a frame clock at 60 Hz, so the ratio is the CPU share the interface takes
/// from the engine, and it does not depend on sleeping in the test.
#[must_use]
pub fn stream_cost(
    state: &mut AppState,
    width: u16,
    height: u16,
    tokens_per_second: u32,
    seconds: u32,
) -> StreamCost {
    let backend = TestBackend::new(width, height);
    let Ok(mut terminal) = Terminal::new(backend) else {
        return StreamCost {
            ticks: 0,
            drawn: 0,
            cpu: Duration::ZERO,
            wall: Duration::ZERO,
        };
    };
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
            state.push_answer("word ");
            state.metrics.token(interval as f32);
            dirty = true;
        }
        if dirty {
            let started = Instant::now();
            let _ = terminal.draw(|frame| render::draw(frame, state));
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

/// Builds a state with a long synthetic transcript and plausible metrics.
///
/// Used by the frame benchmark and by `oxide-tui --demo`; the text is generated
/// rather than sampled so the benchmark does not depend on a model.
#[must_use]
pub fn demo_state(tokens: usize) -> AppState {
    let mut state = AppState::new(vec![
        "qwen3.8-27b-affine4".to_string(),
        "qwen4-80b-moe".to_string(),
        "devstral-24b".to_string(),
    ]);
    state.context.set(ContextSlider::SHORT);
    state.metrics.thermal = oxide_engine::ThermalState::Nominal;
    state.metrics.gpu_busy = 0.72;
    state.metrics.ssd_bytes_per_token = 1_048_576;
    state.metrics.stall_ms = 3.5;
    state.metrics.experts(8_192, 1_024);
    state.metrics.kv = KvTiers {
        gpu: 768,
        ram: 192,
        ssd: 64,
        page_bytes: 1 << 20,
    };
    let words = [
        "the",
        "engine",
        "streams",
        "experts",
        "from",
        "disk",
        "and",
        "keeps",
        "attention",
        "resident",
        "while",
        "the",
        "router",
        "picks",
        "two",
        "of",
        "many",
        "for",
        "each",
        "token",
    ];
    for index in 0..tokens {
        let word = words[index % words.len()];
        if index % 97 == 0 {
            state
                .transcript
                .push_line("reasoning: checking the plan again", RowKind::Reasoning);
        }
        state.transcript.push(&format!("{word} "), RowKind::Answer);
        state.metrics.token(9.0 + (index % 7) as f32);
        if index % 4 == 0 {
            let depth = 1 + index % oxide_engine::spec::MAX_DEPTH;
            state.metrics.cycle(depth, 1, 2);
        }
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gate: 60 fps at a 20 000-token transcript, with frame cost independent of
    /// transcript length.
    #[test]
    fn a_twenty_thousand_token_transcript_renders_at_sixty_fps() {
        let short = demo_state(2_000);
        let long = demo_state(20_000);
        let width = 160;
        let height = 48;

        let short_cost = render_cost(&short, width, height, 120);
        let long_cost = render_cost(&long, width, height, 120);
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
        // The viewport is bounded, so ten times the transcript must not cost ten
        // times the frame. A generous factor absorbs timer noise in debug builds.
        let ratio =
            long_cost.per_frame().as_secs_f64() / short_cost.per_frame().as_secs_f64().max(1e-9);
        assert!(
            ratio < 3.0,
            "frame cost scaled {ratio:.2}× with 10× the transcript"
        );
    }

    /// Gate: under 1% of a core while a 20k-token transcript streams.
    #[test]
    fn the_interface_costs_less_than_one_percent_of_a_core_while_streaming() {
        let mut state = demo_state(20_000);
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
        // Thirty tokens a second over ten seconds, plus at most one frame of
        // slack, is what may be drawn.
        assert!(cost.drawn <= 302, "{} frames drawn", cost.drawn);
        assert!(cost.drawn >= 299, "{} frames drawn", cost.drawn);
        // A debug build is several times slower and the test runner shares the
        // machine, so the 1% gate is enforced by the release binary
        // (`oxide-tui --headless`, which `cargo xtask tui-bench` runs). Here the
        // assertion only catches an algorithmic regression.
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
    fn the_demo_state_has_the_numbers_the_panels_expect() {
        let state = demo_state(500);
        assert_eq!(state.transcript.tokens(), 500 + 500u64.div_ceil(97));
        assert!(state.metrics.tps > 0.0);
        assert!(state.metrics.expert_hit() > 0.8);
        assert!(state.metrics.kv.total() > 1000);
        assert!(state.metrics.best_depth().is_some());
        assert_eq!(state.context.label(), "32K");
        assert_eq!(state.model.current(), Some("qwen3.8-27b-affine4"));
        assert!(render_cost(&state, 80, 24, 0).per_frame().is_zero());
        let one = render_cost(&state, 80, 24, 1);
        assert_eq!(one.frames, 1);
        assert!(one.per_frame().as_nanos() > 0);
    }
}
