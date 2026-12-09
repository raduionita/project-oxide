//! Drawing one frame.
//!
//! The layout is fixed: a status header, the stream pane, a sidebar of live
//! metrics, and the prompt footer. The only variable cost is the stream pane,
//! which draws exactly the rows its rectangle can show — the transcript is never
//! walked in full, so frame time is bounded by terminal size rather than by
//! conversation length.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Wrap};

use crate::state::{Action, AppState, RowKind};

/// Draws the whole frame.
pub fn draw(frame: &mut Frame<'_>, state: &AppState) {
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(3),
            Constraint::Length(3),
        ])
        .split(area);

    draw_header(frame, chunks[0], state);

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(40)])
        .split(chunks[1]);
    draw_stream(frame, body[0], state);
    draw_sidebar(frame, body[1], state);
    draw_footer(frame, chunks[2], state);
}

fn draw_header(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let model = state.model.current().unwrap_or("no model");
    let position = if state.model.models().is_empty() {
        "0/0".to_string()
    } else {
        format!("{}/{}", state.model.index() + 1, state.model.models().len())
    };
    let thermal = state.metrics.thermal;
    let status = if state.running { "running" } else { "idle" };
    let lines = vec![
        Line::from(vec![
            Span::styled(
                "oxide ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!("{model} ")),
            Span::styled(
                format!("[{position}]"),
                Style::default().fg(Color::DarkGray),
            ),
            Span::raw(" · "),
            Span::styled(status, Style::default().fg(Color::Green)),
            Span::raw(" · thermal "),
            Span::styled(
                thermal.as_str(),
                Style::default().fg(match thermal {
                    oxide_engine::ThermalState::Nominal => Color::Green,
                    oxide_engine::ThermalState::Fair => Color::Yellow,
                    oxide_engine::ThermalState::Serious | oxide_engine::ThermalState::Critical => {
                        Color::Red
                    }
                }),
            ),
        ]),
        Line::from(vec![
            Span::styled("context ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{} ", state.context.label()),
                Style::default().fg(Color::Cyan),
            ),
            Span::styled(
                format!(
                    "({}..{})",
                    state.context.min,
                    match state.context.max {
                        131_072 => "128K".to_string(),
                        other => other.to_string(),
                    }
                ),
                Style::default().fg(Color::DarkGray),
            ),
            Span::raw(" · "),
            Span::styled(
                if state.reasoning {
                    "reasoning shown"
                } else {
                    "reasoning collapsed"
                },
                Style::default().fg(Color::DarkGray),
            ),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::BOTTOM)),
        area,
    );
}

fn draw_stream(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let inner = area.inner(ratatui::layout::Margin::new(1, 1));
    let height = usize::from(inner.height.max(1));
    let rows = state
        .transcript
        .viewport(state.reasoning, height, state.scroll_back);
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(rows.len());
    for row in rows {
        let (marker, style) = match row.kind {
            RowKind::Prompt => ("› ", Style::default().fg(Color::Cyan)),
            RowKind::Reasoning => ("· ", Style::default().fg(Color::DarkGray)),
            RowKind::Answer => ("  ", Style::default()),
            RowKind::Event => ("! ", Style::default().fg(Color::Yellow)),
        };
        lines.push(Line::from(vec![
            Span::styled(marker, style),
            Span::styled(row.text, style),
        ]));
    }
    let title = format!(
        " stream · {} token(s){} ",
        state.transcript.tokens(),
        if state.scroll_back > 0 {
            format!(" · {} back", state.scroll_back)
        } else {
            String::new()
        }
    );
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(title)),
        area,
    );
}

fn draw_sidebar(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(11),
            Constraint::Length(7),
            Constraint::Length(8),
            Constraint::Length(7),
            Constraint::Min(3),
        ])
        .split(area);

    draw_acceptance(frame, chunks[0], state);
    draw_runtime(frame, chunks[1], state);
    draw_latency(frame, chunks[2], state);
    draw_memory(frame, chunks[3], state);
    draw_kv(frame, chunks[4], state);
}

fn draw_acceptance(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let mut lines = Vec::with_capacity(state.metrics.acceptance.len());
    for row in &state.metrics.acceptance {
        let rate = row.rate() * 100.0;
        lines.push(Line::from(vec![
            Span::styled(
                format!("d{:<2} ", row.depth),
                Style::default().fg(Color::DarkGray),
            ),
            Span::styled(
                format!("{rate:5.1}% "),
                Style::default().fg(if rate >= 60.0 {
                    Color::Green
                } else if rate >= 25.0 {
                    Color::Yellow
                } else {
                    Color::DarkGray
                }),
            ),
            Span::raw(format!("{:>5}/{:<5}", row.accepted, row.drafted)),
        ]));
    }
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" acceptance / depth "),
        ),
        area,
    );
}

fn draw_runtime(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let metrics = &state.metrics;
    let lines = vec![
        Line::from(vec![
            Span::styled("experts ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{:.1}%", metrics.expert_hit() * 100.0),
                Style::default().fg(Color::Cyan),
            ),
            Span::styled(
                format!(" hot {}/{}", metrics.hot, metrics.hot + metrics.cold),
                Style::default().fg(Color::DarkGray),
            ),
        ]),
        Line::from(vec![
            Span::styled("SSD ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{} B/token", metrics.ssd_bytes_per_token)),
            Span::raw(" · "),
            Span::styled("stall ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{:.1} ms", metrics.stall_ms)),
        ]),
        Line::from(vec![
            Span::styled("GPU ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{:.0}%", metrics.gpu_busy * 100.0),
                Style::default().fg(Color::Magenta),
            ),
            Span::raw(" · "),
            Span::styled("thermal ", Style::default().fg(Color::DarkGray)),
            Span::raw(metrics.thermal.as_str()),
        ]),
        Line::from(vec![
            Span::styled("tok/s ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{:.1}", metrics.tps),
                Style::default().fg(Color::Green),
            ),
            Span::raw(" · "),
            Span::styled("ITL ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{:.1} ms", metrics.itl_ms)),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" runtime ")),
        area,
    );
}

fn draw_latency(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let block = Block::default().borders(Borders::ALL).title(" latency ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(inner);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("tok/s peak {:.0}", state.metrics.tps_history.max()),
            Style::default().fg(Color::DarkGray),
        ))),
        rows[0],
    );
    frame.render_widget(
        Sparkline::default()
            .data(state.metrics.tps_history.spark())
            .max(100)
            .style(Style::default().fg(Color::Green)),
        rows[1],
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("ITL {:.1} ms", state.metrics.itl_ms),
            Style::default().fg(Color::DarkGray),
        ))),
        rows[2],
    );
    frame.render_widget(
        Sparkline::default()
            .data(state.metrics.itl_history.spark())
            .max(100)
            .style(Style::default().fg(Color::Yellow)),
        rows[3],
    );
}

fn draw_memory(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let block = Block::default().borders(Borders::ALL).title(" memory ");
    match &state.memory {
        Some(snapshot) => {
            let inner = block.inner(area);
            frame.render_widget(block, area);
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);
            frame.render_widget(
                Gauge::default()
                    .ratio(snapshot.load())
                    .label(format!("{:.0}%", snapshot.load() * 100.0))
                    .gauge_style(Style::default().fg(Color::Cyan)),
                rows[0],
            );
            let used = snapshot.used();
            let headroom = snapshot.headroom();
            frame.render_widget(
                Paragraph::new(vec![
                    Line::from(format!("used {used}")),
                    Line::from(format!("head {headroom}")),
                ])
                .wrap(Wrap { trim: true }),
                rows[1],
            );
        }
        None => frame.render_widget(Paragraph::new("no model loaded").block(block), area),
    }
}

fn draw_kv(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let kv = state.metrics.kv;
    let lines = vec![
        Line::from(vec![
            Span::styled("gpu ", Style::default().fg(Color::Green)),
            Span::raw(format!("{:>4} ", kv.gpu)),
            Span::styled("ram ", Style::default().fg(Color::Yellow)),
            Span::raw(format!("{:>4} ", kv.ram)),
            Span::styled("ssd ", Style::default().fg(Color::Red)),
            Span::raw(format!("{:>4}", kv.ssd)),
        ]),
        Line::from(vec![
            Span::styled("hit ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!("{:.0}%", kv.hit() * 100.0)),
            Span::raw(" · "),
            Span::raw(format!(
                "gpu {} · ssd {}",
                oxide_io::Bytes(kv.bytes(kv.gpu)),
                oxide_io::Bytes(kv.bytes(kv.ssd))
            )),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" kv tiers ")),
        area,
    );
}

fn draw_footer(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let cursor = if state.running { "…" } else { "█" };
    let lines = vec![
        Line::from(vec![
            Span::styled("› ", Style::default().fg(Color::Cyan)),
            Span::raw(state.prompt.text().to_string()),
            Span::styled(cursor, Style::default().fg(Color::Cyan)),
        ]),
        Line::from(Span::styled(
            "enter submit · pgup/pgdn scroll · ^r reasoning · ^n/^p model · ^c cancel · ^q quit",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::TOP)),
        area,
    );
}

/// Maps an [`Action`] to a status line the app can append to the stream.
#[must_use]
pub fn describe(action: &Action) -> Option<String> {
    match action {
        Action::Cancel => Some("cancelled".to_string()),
        Action::Quit => Some("quit".to_string()),
        Action::Submit(text) => Some(format!("submitted {} token(s)", text.len())),
        Action::None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AppState;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn text_of(terminal: &Terminal<TestBackend>) -> String {
        let buffer = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buffer.area.height {
            for x in 0..buffer.area.width {
                out.push_str(buffer[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn every_widget_is_on_screen_and_reasoning_collapses() {
        let mut state = AppState::new(vec!["qwen".to_string()]);
        state.push_reasoning("thinking about it ");
        state.push_answer("the answer is 42");
        state.metrics.token(12.5);
        state.metrics.experts(9, 1);
        state.metrics.kv = crate::state::KvTiers {
            gpu: 5,
            ram: 2,
            ssd: 1,
            page_bytes: 4096,
        };
        state.metrics.thermal = oxide_engine::ThermalState::Fair;
        state.prompt.insert_str("go");
        state.running = true;

        let mut terminal = Terminal::new(TestBackend::new(120, 44)).expect("terminal");
        terminal.draw(|frame| draw(frame, &state)).expect("draw");
        let screen = text_of(&terminal);
        for needle in [
            "oxide",
            "qwen",
            "thermal",
            "fair",
            "context",
            "stream",
            "acceptance",
            "d1",
            "experts",
            "SSD",
            "stall",
            "GPU",
            "latency",
            "tok/s",
            "memory",
            "kv tiers",
            "gpu",
            "the answer is 42",
            "thinking about it",
            "› go",
            "enter submit",
        ] {
            assert!(screen.contains(needle), "missing {needle:?} in\n{screen}");
        }

        state.toggle_reasoning();
        terminal.draw(|frame| draw(frame, &state)).expect("draw");
        let screen = text_of(&terminal);
        assert!(!screen.contains("thinking about it"));
        assert!(screen.contains("reasoning collapsed"));
        assert!(screen.contains("the answer is 42"));
        assert_eq!(describe(&Action::Cancel).as_deref(), Some("cancelled"));
        assert!(describe(&Action::None).is_none());
    }
}
