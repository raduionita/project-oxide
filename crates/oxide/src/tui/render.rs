//! Ratatui drawing for one frame.
//!
//! Every frame reads only the visible transcript window and pre-derived labels.
//! Layout geometry comes from [`crate::tui::layout`] so wrapping and drawing agree.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph};
use unicode_width::UnicodeWidthChar;

use crate::tui::layout;
use crate::tui::palette::Theme;
use crate::tui::state::{AppState, LinkState, ModelBadge, NoticeKind, ReasoningLevel, UsagePanel};
use crate::tui::transcript::{Row, RowKind};

/// Draws the full interface for one frame.
pub fn draw(frame: &mut Frame<'_>, state: &AppState, theme: &Theme) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }
    frame
        .buffer_mut()
        .set_style(area, Style::default().bg(theme.background).fg(theme.text));
    let metrics = layout::compute(area.width, area.height);
    if metrics.sessions_visible {
        let sessions = Rect::new(0, 0, metrics.sessions_width, area.height);
        draw_sessions(frame, sessions, state, theme);
    }
    let center = Rect::new(
        metrics.center_x,
        0,
        metrics
            .center_width
            .min(area.width.saturating_sub(metrics.center_x)),
        area.height,
    );
    if center.width > 0 {
        let header_height = metrics.header_height.min(center.height);
        let header = Rect::new(center.x, center.y, center.width, header_height);
        draw_header(frame, header, state, theme);
        let transcript_top = center.y.saturating_add(header_height);
        let transcript_height = metrics
            .transcript_height
            .min(center.height.saturating_sub(header_height));
        let transcript = Rect::new(center.x, transcript_top, center.width, transcript_height);
        draw_transcript(frame, transcript, state, theme);
        let composer_top = transcript_top.saturating_add(transcript_height);
        let composer_height = center
            .height
            .saturating_sub(header_height + transcript_height);
        let composer = Rect::new(center.x, composer_top, center.width, composer_height);
        draw_composer(frame, composer, state, theme);
    }
    if metrics.usage_visible {
        let usage_x = metrics.center_x.saturating_add(metrics.center_width);
        let usage_width = area.width.saturating_sub(usage_x).min(metrics.usage_width);
        let usage = Rect::new(usage_x, 0, usage_width, area.height);
        draw_usage(frame, usage, state, theme);
    }
    if state.model_selector.open {
        draw_model_selector(frame, area, state, theme);
    }
    if state.reasoning_selector.open {
        draw_reasoning_selector(frame, area, state, theme);
    }
}

fn draw_header(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    if area.height == 0 {
        return;
    }
    let model = state
        .active_model_label()
        .unwrap_or_else(|| "no model".into());
    let reasoning = if state.reasoning_supported {
        state.reasoning_level.label()
    } else {
        "Off (disabled)"
    };
    let link_style = match state.link {
        LinkState::Online => Style::default().fg(theme.success),
        LinkState::Connecting => Style::default().fg(theme.warning),
        LinkState::Reconnecting { .. } => Style::default().fg(theme.danger),
    };
    let ownership = if state.server_owned {
        "owned"
    } else {
        "attached"
    };
    let mut title_spans = vec![
        Span::styled(
            " oxide ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {} ", state.active_title),
            Style::default().fg(theme.text),
        ),
        Span::styled("· ", Style::default().fg(theme.border)),
    ];
    if state.running.is_some() {
        title_spans.push(Span::styled(
            "generating · ctrl-c stop ",
            Style::default().fg(theme.warning),
        ));
    } else {
        title_spans.push(Span::styled(
            format!("{} ", state.messages.len()),
            Style::default().fg(theme.muted),
        ));
    }
    let mut meta_spans = vec![
        Span::styled("model ", Style::default().fg(theme.muted)),
        Span::styled(format!("{model} "), Style::default().fg(theme.accent)),
        Span::styled("· reasoning ", Style::default().fg(theme.muted)),
        Span::styled(
            format!("{reasoning} "),
            Style::default().fg(theme.reasoning),
        ),
        Span::styled("· ", Style::default().fg(theme.border)),
        Span::styled(format!("{} ", state.link.label()), link_style),
        Span::styled(format!("· {ownership}"), Style::default().fg(theme.muted)),
    ];
    if state.server_pinned() {
        meta_spans.push(Span::styled(
            " · pinned",
            Style::default().fg(theme.warning),
        ));
    }
    if state.server_busy() {
        meta_spans.push(Span::styled(" · busy", Style::default().fg(theme.warning)));
    }
    let (status_text, status_color) = header_status(state, theme);
    let mut lines = vec![
        Line::from(title_spans),
        Line::from(meta_spans),
        Line::from(Span::styled(status_text, Style::default().fg(status_color))),
    ];
    lines.truncate(usize::from(area.height));
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme.background)),
        area,
    );
}

fn header_status(state: &AppState, theme: &Theme) -> (String, Color) {
    let offline = match &state.link {
        LinkState::Online => None,
        LinkState::Connecting => Some(("connecting to server...".to_string(), theme.warning)),
        LinkState::Reconnecting { detail } => Some((
            format!("server lost · reconnecting: {detail}"),
            theme.danger,
        )),
    };
    if let Some((mut text, color)) = offline {
        if let Some(notice) = &state.notice {
            if notice.kind == NoticeKind::Danger {
                text.push_str(" · ");
                text.push_str(&notice.text);
            }
        }
        return (text, color);
    }
    if let Some(notice) = &state.notice {
        let color = match notice.kind {
            NoticeKind::Info => theme.accent,
            NoticeKind::Success => theme.success,
            NoticeKind::Warning => theme.warning,
            NoticeKind::Danger => theme.danger,
        };
        return (notice.text.clone(), color);
    }
    if let Some(loading) = state
        .loading_model
        .as_deref()
        .or_else(|| state.meta.as_ref().and_then(|meta| meta.loading.as_deref()))
    {
        return (format!("loading model {loading}..."), theme.warning);
    }
    if let Some(error) = state
        .meta
        .as_ref()
        .and_then(|meta| meta.error.as_deref())
        .filter(|text| !text.is_empty())
    {
        return (format!("server error: {error}"), theme.danger);
    }
    if let Some(error) = &state.models_error {
        return (format!("models unavailable: {error}"), theme.warning);
    }
    if let Some(warning) = state.scan_warnings.first() {
        return (warning.clone(), theme.warning);
    }
    let ownership = if state.server_owned {
        "owned server"
    } else {
        "attached server"
    };
    (format!("{} · {ownership}", state.server_url), theme.muted)
}

fn draw_sessions(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(
            " sessions ",
            Style::default().fg(theme.accent),
        ));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let new_chat_style = if state.active_chat_id.is_none() {
        Style::default()
            .bg(theme.selection)
            .fg(theme.accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.accent)
    };
    let new_marker = if state.active_chat_id.is_none() {
        "*"
    } else {
        " "
    };
    let mut lines = vec![Line::from(Span::styled(
        format!(" {new_marker} New chat  ^N"),
        new_chat_style,
    ))];
    if state.sessions.is_empty() {
        lines.push(Line::from(Span::styled(
            "   no saved chats",
            Style::default().fg(theme.muted),
        )));
    } else {
        for (index, session) in state.sessions.iter().enumerate() {
            if lines.len() >= usize::from(inner.height) {
                break;
            }
            let active = state.active_chat_id.as_deref() == Some(session.id.as_str());
            let selected = index == state.session_cursor;
            let marker = if active { "* " } else { "  " };
            let style = if selected {
                Style::default().bg(theme.selection).fg(theme.text)
            } else if active {
                Style::default().fg(theme.text)
            } else {
                Style::default().fg(theme.muted)
            };
            lines.push(Line::from(Span::styled(
                format!(" {marker}{}", session.title),
                style,
            )));
        }
    }
    lines.truncate(usize::from(inner.height));
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_transcript(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let scroll_suffix = if state.scroll_back > 0 {
        format!(" · scrolled {}", state.scroll_back)
    } else {
        String::new()
    };
    let title = format!(
        " transcript · {} row(s){scroll_suffix} ",
        state.transcript.len()
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(title, Style::default().fg(theme.muted)));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let rows = state.visible_rows();
    if rows.is_empty() {
        let hint = if state.active_chat_id.is_none() && state.messages.is_empty() {
            "new chat · type a message and press enter"
        } else {
            "no transcript rows"
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                hint,
                Style::default().fg(theme.muted),
            ))),
            inner,
        );
        return;
    }
    let lines: Vec<Line<'static>> = rows.iter().map(|row| transcript_line(row, theme)).collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

fn transcript_line(row: &Row, theme: &Theme) -> Line<'static> {
    let (marker, marker_style, text_style) = match row.kind {
        RowKind::User => (
            "> ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
            Style::default().fg(theme.text),
        ),
        RowKind::Reasoning => (
            "· ",
            Style::default().fg(theme.reasoning),
            Style::default().fg(theme.reasoning),
        ),
        RowKind::Content => (
            "  ",
            Style::default().fg(theme.text),
            Style::default().fg(theme.text),
        ),
        RowKind::Error => (
            "! ",
            Style::default().fg(theme.danger),
            Style::default().fg(theme.danger),
        ),
        RowKind::Interrupted => (
            "! ",
            Style::default().fg(theme.warning),
            Style::default().fg(theme.warning),
        ),
        RowKind::Event => (
            "· ",
            Style::default().fg(theme.muted),
            Style::default().fg(theme.muted),
        ),
    };
    Line::from(vec![
        Span::styled(marker, marker_style),
        Span::styled(row.text.clone(), text_style),
    ])
}

fn draw_composer(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let title = if state.running.is_some() {
        " message · ctrl-c stop "
    } else {
        " message "
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(title, Style::default().fg(theme.accent)));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let width = usize::from(inner.width);
    let (lines, cursor_row, cursor_col) =
        composer_lines(state.composer.text(), state.composer.cursor(), width);
    let inner_height = usize::from(inner.height);
    let show_hint = inner_height >= 2;
    let text_rows = if show_hint {
        inner_height - 1
    } else {
        inner_height
    };
    let start = if lines.len() <= text_rows {
        0
    } else if cursor_row >= text_rows {
        (cursor_row + 1 - text_rows).min(lines.len() - text_rows)
    } else {
        0
    };
    let mut out = Vec::with_capacity(inner_height);
    for line in lines.iter().skip(start).take(text_rows) {
        out.push(Line::from(Span::styled(
            line.clone(),
            Style::default().fg(theme.text),
        )));
    }
    if show_hint {
        let hint = "enter send · shift-enter/ctrl-j newline · ^N new · ^Up/^Dn chats · ^M model · ^R reasoning · ^T thinking · ^Q quit";
        out.push(Line::from(Span::styled(
            hint,
            Style::default().fg(theme.muted),
        )));
    }
    frame.render_widget(Paragraph::new(out), inner);
    let modal_open = state.model_selector.open || state.reasoning_selector.open;
    if !modal_open && cursor_row >= start && cursor_row < start + text_rows {
        let x = inner
            .x
            .saturating_add(u16::try_from(cursor_col.min(width.saturating_sub(1))).unwrap_or(0));
        let y = inner
            .y
            .saturating_add(u16::try_from(cursor_row - start).unwrap_or(0));
        frame.set_cursor_position((x, y));
    }
}

/// Wraps composer text and reports the visual cursor position.
fn composer_lines(text: &str, cursor: usize, width: usize) -> (Vec<String>, usize, usize) {
    let width = width.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut line_width = 0usize;
    let mut cursor_position = (0usize, 0usize);
    for (index, ch) in text.char_indices() {
        if ch == '\n' {
            if cursor == index {
                cursor_position = (lines.len(), line_width);
            }
            lines.push(std::mem::take(&mut current));
            line_width = 0;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        let cell = UnicodeWidthChar::width(ch).unwrap_or(0);
        if cell > 0 && line_width > 0 && line_width + cell > width {
            lines.push(std::mem::take(&mut current));
            line_width = 0;
        }
        if cursor == index {
            cursor_position = (lines.len(), line_width);
        }
        current.push(ch);
        line_width += cell;
    }
    if cursor == text.len() {
        cursor_position = (lines.len(), line_width);
    }
    lines.push(current);
    (lines, cursor_position.0, cursor_position.1)
}

fn draw_usage(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(" usage ", Style::default().fg(theme.accent)));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let usage = &state.usage;
    let mut lines = vec![
        metric_line("PP", format_tps(usage.pp_tps), theme.accent, theme),
        metric_line("TTFT", format_ms(usage.ttft_ms), theme.accent, theme),
        metric_line("TG", format_tps(usage.tg_tps), theme.success, theme),
        metric_line("RAM", format_bytes(usage.ram_bytes), theme.text, theme),
        metric_line("Metal", format_bytes(usage.metal_bytes), theme.muted, theme),
    ];
    if usage.busy > 0 {
        lines.push(Line::from(vec![
            Span::styled("busy ", Style::default().fg(theme.muted)),
            Span::styled(usage.busy.to_string(), Style::default().fg(theme.warning)),
        ]));
    }
    let active_model = state.active_model_id();
    if let Some(model) = usage.model.as_deref().or(active_model.as_deref()) {
        lines.push(Line::from(Span::styled(
            format!("model {model}"),
            Style::default().fg(theme.muted),
        )));
    }
    lines.truncate(usize::from(inner.height));
    frame.render_widget(Paragraph::new(lines), inner);
}

fn metric_line(label: &str, value: String, color: Color, theme: &Theme) -> Line<'static> {
    let padded = format!("{label:<5}");
    Line::from(vec![
        Span::styled(padded, Style::default().fg(theme.muted)),
        Span::styled(value, Style::default().fg(color)),
    ])
}

fn format_tps(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.1} tok/s"),
        None => "--".into(),
    }
}

fn format_ms(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.1} ms"),
        None => "--".into(),
    }
}

fn format_bytes(value: Option<u64>) -> String {
    match value {
        Some(value) => oxide_io::Bytes(value).to_string(),
        None => "--".into(),
    }
}

fn centered(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width);
    let height = height.min(area.height);
    Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    )
}

fn draw_model_selector(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    let rows = state.model_rows();
    let desired_height = u16::try_from(rows.len())
        .unwrap_or(u16::MAX)
        .saturating_add(5)
        .min(area.height.saturating_sub(2).max(4));
    let rect = centered(area, 68.min(area.width), desired_height);
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.accent))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(
            " model selector ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let inner_height = usize::from(inner.height);
    let status = if let Some(error) = &state.model_selector.error {
        (error.clone(), theme.danger)
    } else if state.models_error.is_some() {
        (
            format!(
                "models unavailable: {}",
                state.models_error.as_deref().unwrap_or("")
            ),
            theme.danger,
        )
    } else if state.models.is_none() {
        ("loading models...".to_string(), theme.warning)
    } else if state.server_busy() {
        (
            "server busy: stop generation before switching".to_string(),
            theme.warning,
        )
    } else if state.server_pinned() {
        ("server pinned by adapters".to_string(), theme.warning)
    } else {
        ("select a model".to_string(), theme.muted)
    };
    let footer = "up/down move · enter load · esc close";
    let list_capacity = inner_height.saturating_sub(2).max(1);
    let start = if rows.len() <= list_capacity {
        0
    } else {
        state
            .model_selector
            .cursor
            .saturating_sub(list_capacity.saturating_sub(1))
            .min(rows.len() - list_capacity)
    };
    let mut lines = Vec::new();
    if inner_height >= 2 {
        let (status_text, status_color) = status;
        lines.push(Line::from(Span::styled(
            format!(" {status_text}"),
            Style::default().fg(status_color),
        )));
    }
    if rows.is_empty() {
        lines.push(Line::from(Span::styled(
            " no models found",
            Style::default().fg(theme.muted),
        )));
    } else {
        for (offset, row) in rows.iter().enumerate().skip(start).take(list_capacity) {
            let selected = offset == state.model_selector.cursor;
            let mut spans = vec![Span::styled(
                if selected { " > " } else { "   " },
                Style::default().fg(theme.accent),
            )];
            let name_style = if row.unavailable {
                Style::default().fg(theme.muted)
            } else if row.active {
                Style::default().fg(theme.success)
            } else {
                Style::default().fg(theme.text)
            };
            spans.push(Span::styled(
                row.name.clone(),
                if selected {
                    name_style.add_modifier(Modifier::BOLD)
                } else {
                    name_style
                },
            ));
            for badge in &row.badges {
                let color = badge_color(*badge, theme);
                spans.push(Span::styled(
                    format!(" [{}]", badge.label()),
                    Style::default().fg(color),
                ));
            }
            let style = if selected {
                Style::default().bg(theme.selection).fg(theme.text)
            } else {
                Style::default()
            };
            lines.push(Line::from(spans).style(style));
        }
    }
    lines.truncate(inner_height);
    frame.render_widget(Paragraph::new(lines), inner);
    if inner_height >= 2 {
        let footer_rect = Rect::new(
            inner.x,
            inner.y + inner.height.saturating_sub(1),
            inner.width,
            1,
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!(" {footer}"),
                Style::default().fg(theme.muted),
            ))),
            footer_rect,
        );
    }
}

fn badge_color(badge: ModelBadge, theme: &Theme) -> Color {
    match badge {
        ModelBadge::Active => theme.success,
        ModelBadge::Loading | ModelBadge::Busy => theme.warning,
        ModelBadge::Pinned => theme.accent,
        ModelBadge::Unavailable => theme.danger,
    }
}

fn draw_reasoning_selector(frame: &mut Frame<'_>, area: Rect, state: &AppState, theme: &Theme) {
    let rect = centered(area, 46.min(area.width), 9.min(area.height));
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.accent))
        .style(Style::default().bg(theme.surface))
        .title(Span::styled(
            " reasoning ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let mut lines = Vec::new();
    if !state.reasoning_supported {
        lines.push(Line::from(Span::styled(
            " disabled for this model (requires reasoning support)",
            Style::default().fg(theme.warning),
        )));
    }
    for (index, level) in ReasoningLevel::ALL.into_iter().enumerate() {
        let selected = index == state.reasoning_selector.cursor;
        let current = level == state.reasoning_level;
        let marker = if current { "* " } else { "  " };
        let text = format!(" {marker}{}", level.label());
        let style = if !state.reasoning_supported {
            Style::default().fg(theme.muted)
        } else if selected {
            Style::default().bg(theme.selection).fg(theme.text)
        } else {
            Style::default().fg(theme.text)
        };
        lines.push(Line::from(Span::styled(text, style)));
    }
    if lines.len() < usize::from(inner.height) {
        lines.push(Line::from(Span::styled(
            if state.reasoning_supported {
                " enter apply · esc close"
            } else {
                " esc close"
            },
            Style::default().fg(theme.muted),
        )));
    }
    lines.truncate(usize::from(inner.height));
    frame.render_widget(Paragraph::new(lines), inner);
}

/// Maps a usage panel snapshot to compact text for tests and tooling.
pub fn describe_usage(usage: &UsagePanel) -> String {
    format!(
        "PP {} TTFT {} TG {} RAM {}",
        format_tps(usage.pp_tps),
        format_ms(usage.ttft_ms),
        format_tps(usage.tg_tps),
        format_bytes(usage.ram_bytes)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::state::{AppState, NoticeKind, ReasoningLevel, ReasoningSelector};
    use oxide_chats::{ChatSummary, Message, MessageState};
    use oxide_client::{ActiveModel, ModelInfo, ModelsResponse, UsageSnapshot};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn render_text(state: &AppState, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
        terminal
            .draw(|frame| draw(frame, state, &Theme::truecolor()))
            .expect("draw");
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

    fn model(id: &str, name: &str, active: bool, available: bool, pinned: bool) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            name: name.into(),
            active,
            available,
            pinned,
            kind: "checkpoint".into(),
            size: 0,
            repo_id: None,
            revision: None,
            active_model_name: None,
        }
    }

    fn ready_state() -> AppState {
        let mut state = AppState::new();
        state.resize(160, 48);
        state.server_url = "http://127.0.0.1:1234".into();
        state.link = LinkState::Online;
        state.set_sessions(vec![
            ChatSummary {
                id: "c2".into(),
                title: "Second chat".into(),
                updated_at: 20,
                model: Some("model-a".into()),
                message_count: 2,
            },
            ChatSummary {
                id: "c1".into(),
                title: "First chat".into(),
                updated_at: 10,
                model: Some("model-a".into()),
                message_count: 1,
            },
        ]);
        state.active_chat_id = Some("c2".into());
        state.active_title = "Second chat".into();
        state.apply_meta(oxide_client::Meta {
            protocol: 1,
            status: "ready".into(),
            phase: "ready".into(),
            model: Some(ActiveModel {
                id: "model-a".into(),
                reasoning: true,
                reasoning_supported: true,
                status: "ready".into(),
                ..ActiveModel::default()
            }),
            ..oxide_client::Meta::default()
        });
        state.set_models(ModelsResponse {
            models: vec![model("model-a", "Model Alpha", true, true, false)],
            active: Some("model-a".into()),
            status: "ready".into(),
            pinned: false,
            loading: None,
        });
        let mut user = Message::user("hello there");
        user.id = "u1".into();
        let mut assistant = Message::assistant(Some("model-a".into()), None);
        assistant.id = "a1".into();
        assistant.reasoning = "thinking about the answer".into();
        assistant.content = "the answer is 42".into();
        assistant.state = MessageState::Complete;
        state.messages = vec![user, assistant];
        let wrap = state.transcript_text_width();
        state.transcript.rebuild(&state.messages, true, wrap);
        state.usage.pp_tps = Some(1111.0);
        state.usage.ttft_ms = Some(45.5);
        state.usage.tg_tps = Some(77.7);
        state.usage.ram_bytes = Some(3 * 1024 * 1024 * 1024);
        state.composer.insert_str("draft");
        state
    }

    #[test]
    fn layout_shows_sessions_transcript_composer_and_usage() {
        let state = ready_state();
        let screen = render_text(&state, 160, 48);
        for needle in [
            "oxide",
            "Second chat",
            "First chat",
            "Model Alpha",
            "reasoning",
            "hello there",
            "the answer is 42",
            "thinking about the answer",
            "PP",
            "1111.0 tok/s",
            "TTFT",
            "45.5 ms",
            "TG",
            "77.7 tok/s",
            "RAM",
            "3.0 GiB",
            "draft",
            "New chat",
        ] {
            assert!(screen.contains(needle), "missing {needle:?} in\n{screen}");
        }
        assert!(screen.contains("Second chat"));
        let first = screen.find("Second chat").expect("second");
        let first_chat = screen.find("First chat").expect("first");
        assert!(first < first_chat, "sessions must render recent to old");
    }

    #[test]
    fn selectors_show_all_model_states_and_disabled_reasoning() {
        let mut state = ready_state();
        state.set_models(ModelsResponse {
            models: vec![
                model("a", "Alpha", true, true, true),
                model("b", "Beta", false, true, false),
                model("c", "Gamma", false, false, false),
            ],
            active: Some("a".into()),
            status: "ready".into(),
            pinned: true,
            loading: Some("b".into()),
        });
        state.usage.busy = 1;
        state.model_selector.open = true;
        let screen = render_text(&state, 160, 48);
        for needle in [
            "[active]",
            "[loading]",
            "[busy]",
            "[pinned]",
            "[unavailable]",
        ] {
            assert!(screen.contains(needle), "missing {needle:?} in\n{screen}");
        }
        state.model_selector.open = false;
        state.reasoning_selector = ReasoningSelector {
            open: true,
            cursor: 0,
        };
        state.reasoning_supported = false;
        state.reasoning_level = ReasoningLevel::High;
        let screen = render_text(&state, 160, 48);
        for needle in ["Off", "Low", "Medium", "High", "disabled for this model"] {
            assert!(screen.contains(needle), "missing {needle:?} in\n{screen}");
        }
    }

    #[test]
    fn errors_and_server_loss_render_visible_labels() {
        let mut state = ready_state();
        let user = Message::user("broken");
        let assistant = Message::assistant(Some("model-a".into()), None);
        state.begin_turn(
            "c2".into(),
            "Second chat".into(),
            Some("model-a".into()),
            user,
            assistant,
            1,
        );
        state.append_stream_delta(1, crate::tui::state::DeltaKind::Content, "partial");
        state
            .finish_stream_error(1, "context limit reached".into())
            .expect("finish");
        state.set_notice(NoticeKind::Danger, "request failed");
        let screen = render_text(&state, 160, 48);
        assert!(screen.contains("error: context limit reached"), "{screen}");
        assert!(screen.contains("request failed"), "{screen}");
        state.set_link(LinkState::Reconnecting {
            detail: "connection refused".into(),
        });
        let screen = render_text(&state, 160, 48);
        assert!(screen.contains("server lost"), "{screen}");
        assert!(screen.contains("reconnecting"), "{screen}");
        assert!(screen.contains("connection refused"), "{screen}");
    }

    #[test]
    fn narrow_terminals_hide_panels_without_panicking() {
        let mut state = ready_state();
        state.resize(60, 20);
        let screen = render_text(&state, 60, 20);
        assert!(screen.contains("hello there"), "{screen}");
        assert!(screen.contains("the answer is 42"), "{screen}");
        state.resize(12, 5);
        let _ = render_text(&state, 12, 5);
        state.resize(1, 1);
        let _ = render_text(&state, 1, 1);
    }

    #[test]
    fn interrupted_label_renders() {
        let mut state = ready_state();
        let user = Message::user("stop me");
        let assistant = Message::assistant(Some("model-a".into()), None);
        state.begin_turn(
            "c2".into(),
            "Second chat".into(),
            Some("model-a".into()),
            user,
            assistant,
            2,
        );
        state.append_stream_delta(2, crate::tui::state::DeltaKind::Content, "partial");
        state.finish_stream_interrupted(2, None).expect("interrupt");
        let screen = render_text(&state, 160, 48);
        assert!(screen.contains("interrupted"), "{screen}");
        assert!(screen.contains("partial"), "{screen}");
    }

    #[test]
    fn usage_describe_formats_all_metrics() {
        let mut state = ready_state();
        state.apply_usage(&oxide_client::Usage {
            model: Some("model-a".into()),
            last: Some(UsageSnapshot {
                pp_tps: 12.0,
                ttft_ms: 3.0,
                tg_tps: 4.5,
                ..UsageSnapshot::default()
            }),
            ..oxide_client::Usage::default()
        });
        let text = describe_usage(&state.usage);
        assert!(text.contains("PP 12.0 tok/s"));
        assert!(text.contains("TTFT 3.0 ms"));
        assert!(text.contains("TG 4.5 tok/s"));
    }
}
