//! Deterministic local state and the headless frame-cost gate.

use oxide_chats::{ChatSummary, Message, MessageState, Usage as ChatUsage};
use oxide_client::{ActiveModel, Meta, ModelInfo, ModelsResponse};

use crate::tui::state::{
    AppState, DEFAULT_SERVER_PORT, LinkState, ReasoningLevel, RunningTurn, UsagePanel,
};
use crate::tui::{FRAME_MS, render_cost, stream_cost};

/// Request id used by synthetic stream updates.
pub const BENCH_REQUEST_ID: u64 = 1;

/// Options for the headless frame-cost gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadlessOptions {
    /// Synthetic transcript tokens.
    pub tokens: usize,
    /// Timed frames to draw.
    pub frames: usize,
    /// `TestBackend` width.
    pub width: u16,
    /// `TestBackend` height.
    pub height: u16,
    /// Simulated token rate for the streaming cost check.
    pub tps: u32,
}

impl Default for HeadlessOptions {
    fn default() -> Self {
        Self {
            tokens: 20_000,
            frames: 240,
            width: 160,
            height: 48,
            tps: 30,
        }
    }
}

impl HeadlessOptions {
    /// Rejects dimensions and rates that cannot produce a meaningful gate.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err("width and height must be greater than zero".into());
        }
        if self.tokens == 0 {
            return Err("tokens must be greater than zero".into());
        }
        if self.tps == 0 {
            return Err("tps must be greater than zero".into());
        }
        Ok(())
    }
}

/// Result of the headless render and streaming measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadlessReport {
    /// Synthetic transcript tokens.
    pub tokens: usize,
    /// Timed render frames.
    pub frames: usize,
    /// Viewport width.
    pub width: u16,
    /// Viewport height.
    pub height: u16,
    /// Mean timed render frame cost in milliseconds.
    pub per_frame_ms: f64,
    /// Sustainable render frames per second.
    pub fps: f64,
    /// Fraction of the 60 fps frame budget used (1.0 is exactly on budget).
    pub frame_budget: f64,
    /// Simulated streaming token rate.
    pub tps: u32,
    /// Frames drawn while streaming.
    pub drawn: usize,
    /// Fraction of one core used while streaming.
    pub overhead: f64,
}

impl HeadlessReport {
    /// Whether both frame budget and streaming overhead gates passed.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.per_frame_ms < FRAME_MS && self.overhead < 0.01
    }

    /// One-line JSON payload consumed by `xtask tui-bench`.
    #[must_use]
    pub fn json(&self) -> String {
        format!(
            "{{\"tokens\":{},\"frames\":{},\"width\":{},\"height\":{},\"per_frame_ms\":{:.4},\"fps\":{:.1},\"frame_budget\":{:.5},\"tps\":{},\"drawn\":{},\"overhead\":{:.5}}}",
            self.tokens,
            self.frames,
            self.width,
            self.height,
            self.per_frame_ms,
            self.fps,
            self.frame_budget,
            self.tps,
            self.drawn,
            self.overhead
        )
    }

    /// Human-readable gate failure summary.
    #[must_use]
    pub fn failure_message(&self) -> String {
        format!(
            "frame gate failed: {:.3} ms/frame (budget {FRAME_MS:.2} ms), streaming overhead {:.3}% of a core at {} tok/s (limit 1%)",
            self.per_frame_ms,
            self.overhead * 100.0,
            self.tps
        )
    }
}

/// Builds deterministic local UI state with a large transcript.
///
/// This does not contact any server; it exercises the real renderer and
/// incremental streaming path used by the headless gate.
#[must_use]
pub fn local_state(tokens: usize, width: u16, height: u16) -> AppState {
    let mut state = AppState::new();
    state.resize(width, height);
    state.server_url = format!("http://127.0.0.1:{DEFAULT_SERVER_PORT}");
    state.server_owned = false;
    state.link = LinkState::Online;
    state.reasoning_level = ReasoningLevel::Medium;
    state.apply_meta(Meta {
        protocol: 1,
        version: "bench".into(),
        status: "ready".into(),
        phase: "ready".into(),
        model: Some(ActiveModel {
            id: "qwen-bench".into(),
            reasoning: true,
            reasoning_supported: true,
            status: "ready".into(),
            context: 32768,
            ..ActiveModel::default()
        }),
        capabilities: oxide_client::Capabilities {
            reasoning_levels: vec!["off".into(), "low".into(), "medium".into(), "high".into()],
            ..oxide_client::Capabilities::default()
        },
        ..Meta::default()
    });
    state.set_models(ModelsResponse {
        models: vec![ModelInfo {
            id: "qwen-bench".into(),
            name: "Qwen Bench".into(),
            kind: "checkpoint".into(),
            active: true,
            available: true,
            ..ModelInfo::default()
        }],
        active: Some("qwen-bench".into()),
        status: "ready".into(),
        pinned: false,
        loading: None,
    });
    state.usage = UsagePanel {
        pp_tps: Some(1850.0),
        ttft_ms: Some(38.0),
        tg_tps: Some(72.5),
        ram_bytes: Some(12 * 1024 * 1024 * 1024),
        metal_bytes: Some(8 * 1024 * 1024 * 1024),
        busy: 1,
        model: Some("qwen-bench".into()),
        requests: 12,
        prompt_tokens: 512,
        completion_tokens: 256,
    };
    state.active_chat_id = Some("chat-bench".into());
    state.active_title = "Benchmark transcript".into();
    state.set_sessions(vec![
        ChatSummary {
            id: "chat-bench".into(),
            title: "Benchmark transcript".into(),
            updated_at: 3,
            model: Some("qwen-bench".into()),
            message_count: 3,
        },
        ChatSummary {
            id: "chat-older".into(),
            title: "Older chat".into(),
            updated_at: 2,
            model: Some("qwen-bench".into()),
            message_count: 2,
        },
    ]);
    let words = [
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
        "router",
        "picks",
        "two",
        "of",
        "many",
        "for",
        "each",
        "token",
    ];
    let mut content = String::with_capacity(tokens.saturating_mul(7));
    for index in 0..tokens {
        if index > 0 {
            content.push(' ');
        }
        content.push_str(words[index % words.len()]);
    }
    let reasoning = "checking the plan again ".repeat(48);
    let mut user = Message::user("benchmark prompt");
    user.id = "bench-user".into();
    user.created_at = 1;
    user.updated_at = 1;
    let mut assistant = Message::assistant(Some("qwen-bench".into()), Some("medium".into()));
    assistant.id = "bench-assistant".into();
    assistant.reasoning = reasoning;
    assistant.content = content;
    assistant.created_at = 2;
    assistant.updated_at = 2;
    assistant.state = MessageState::Complete;
    assistant.usage = Some(ChatUsage {
        pp_tps: Some(1850.0),
        ttft_ms: Some(38.0),
        tg_tps: Some(72.5),
        prompt_tokens: 512,
        completion_tokens: tokens as u64,
        ram_bytes: Some(12 * 1024 * 1024 * 1024),
    });
    let mut streaming = Message::assistant(Some("qwen-bench".into()), Some("medium".into()));
    streaming.id = "bench-stream".into();
    streaming.created_at = 3;
    streaming.updated_at = 3;
    streaming.state = MessageState::Streaming;
    state.messages = vec![user, assistant, streaming];
    state.running = Some(RunningTurn {
        request_id: BENCH_REQUEST_ID,
        chat_id: "chat-bench".into(),
        message_id: "bench-stream".into(),
    });
    let wrap = state.transcript_text_width();
    state.transcript.rebuild(&state.messages, true, wrap);
    state.session_cursor = 0;
    state.scroll_back = 0;
    state
}

/// Runs the headless gate and returns its measurements.
pub fn run_headless(options: HeadlessOptions) -> Result<HeadlessReport, String> {
    options.validate()?;
    let mut state = local_state(options.tokens, options.width, options.height);
    let cost = render_cost(&mut state, options.width, options.height, options.frames);
    let stream = stream_cost(&mut state, options.width, options.height, options.tps, 10);
    Ok(HeadlessReport {
        tokens: options.tokens,
        frames: options.frames,
        width: options.width,
        height: options.height,
        per_frame_ms: cost.per_frame().as_secs_f64() * 1000.0,
        fps: cost.fps(),
        frame_budget: cost.overhead(),
        tps: options.tps,
        drawn: stream.drawn,
        overhead: stream.overhead(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_state_is_deterministic_and_has_sessions_and_usage() {
        let a = local_state(50, 120, 30);
        let b = local_state(50, 120, 30);
        assert_eq!(a.transcript.rows().len(), b.transcript.rows().len());
        assert_eq!(a.messages.len(), 3);
        assert_eq!(a.sessions.len(), 2);
        assert!(a.sessions[0].updated_at >= a.sessions[1].updated_at);
        assert!(a.usage.pp_tps.is_some());
        assert!(a.usage.ram_bytes.is_some());
    }

    #[test]
    fn headless_report_json_has_required_keys() {
        let report = run_headless(HeadlessOptions {
            tokens: 100,
            frames: 2,
            width: 80,
            height: 24,
            tps: 30,
        })
        .expect("report");
        let json = report.json();
        for key in [
            "\"tokens\":100",
            "\"frames\":2",
            "\"width\":80",
            "\"height\":24",
            "\"per_frame_ms\":",
            "\"fps\":",
            "\"frame_budget\":",
            "\"tps\":30",
            "\"drawn\":",
            "\"overhead\":",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
        assert!(!report.json().contains('\n'));
    }

    #[test]
    fn invalid_headless_options_fail() {
        assert!(
            HeadlessOptions {
                width: 0,
                ..HeadlessOptions::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HeadlessOptions {
                tokens: 0,
                ..HeadlessOptions::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HeadlessOptions {
                tps: 0,
                ..HeadlessOptions::default()
            }
            .validate()
            .is_err()
        );
    }
}
