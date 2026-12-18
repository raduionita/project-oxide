//! Wrapped transcript rows with incremental streaming and visible-only reads.

use oxide_chats::{Message, MessageState, Role};
use unicode_width::UnicodeWidthChar;

/// What one display row is part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// The user's prompt.
    User,
    /// Model reasoning, collapsible.
    Reasoning,
    /// Visible answer text.
    Content,
    /// Error label.
    Error,
    /// Interrupted reply label.
    Interrupted,
    /// Generic notice or status row.
    Event,
}

impl RowKind {
    /// Stable name, used by snapshots and tests.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Reasoning => "reasoning",
            Self::Content => "content",
            Self::Error => "error",
            Self::Interrupted => "interrupted",
            Self::Event => "event",
        }
    }
}

/// One wrapped display row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// Rendered text, already wrapped to the transcript width.
    pub text: String,
    /// What this text belongs to.
    pub kind: RowKind,
}

#[derive(Debug, Clone, Copy, Default)]
struct LineState {
    open: bool,
    width: usize,
}

#[derive(Debug)]
struct StreamCursor {
    message_id: String,
    block: Option<RowKind>,
    line: LineState,
}

/// Cached, width-aware transcript rows.
#[derive(Debug)]
pub struct Transcript {
    width: usize,
    rows: Vec<Row>,
    streaming: Option<StreamCursor>,
}

/// Strips control bytes except newlines so model output cannot drive the terminal.
#[must_use]
pub fn sanitize_text(text: &str) -> String {
    text.chars()
        .filter(|&c| c == '\n' || !c.is_control())
        .collect()
}

fn display_width(text: &str) -> usize {
    text.chars()
        .map(|c| UnicodeWidthChar::width(c).unwrap_or(0))
        .sum()
}

/// Wraps text by display cell width, keeping wide characters intact.
fn push_text(
    rows: &mut Vec<Row>,
    kind: RowKind,
    text: &str,
    width: usize,
    state: &mut LineState,
) -> usize {
    let width = width.max(1);
    let before = rows.len();
    for ch in text.chars() {
        if ch == '\n' {
            // A newline closes the open line and starts a fresh one.
            if state.open {
                state.open = false;
                state.width = 0;
            } else {
                rows.push(Row {
                    kind,
                    text: String::new(),
                });
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        let cell = UnicodeWidthChar::width(ch).unwrap_or(0);
        if !state.open {
            rows.push(Row {
                kind,
                text: String::new(),
            });
            state.open = true;
            state.width = 0;
        }
        // Zero-width marks stay attached to the preceding cell.
        if cell > 0 && state.width > 0 && state.width + cell > width {
            rows.push(Row {
                kind,
                text: String::new(),
            });
            state.width = 0;
        }
        if let Some(last) = rows.last_mut() {
            last.text.push(ch);
        }
        state.width += cell;
    }
    rows.len().saturating_sub(before)
}

fn append_tag(rows: &mut Vec<Row>, kind: RowKind, text: &str, width: usize) -> usize {
    let mut line = LineState::default();
    push_text(rows, kind, text, width, &mut line)
}

fn infer_block(message: &Message, reasoning_visible: bool) -> Option<RowKind> {
    if !message.content.is_empty() {
        Some(RowKind::Content)
    } else if reasoning_visible && !message.reasoning.is_empty() {
        Some(RowKind::Reasoning)
    } else {
        None
    }
}

impl Transcript {
    /// Creates an empty transcript with a wrap width.
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            width: width.max(1),
            rows: Vec::new(),
            streaming: None,
        }
    }

    /// Current text wrap width.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows currently cached.
    #[must_use]
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Number of cached display rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the transcript has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Approximate heap use of cached rows, for memory checks.
    #[must_use]
    pub fn stored_bytes(&self) -> usize {
        self.rows
            .iter()
            .map(|row| row.text.capacity() + std::mem::size_of::<Row>())
            .sum()
    }

    /// Drops all cached rows.
    pub fn clear(&mut self) {
        self.rows.clear();
        self.streaming = None;
    }

    /// Rewraps every message for a width and reasoning visibility.
    pub fn rebuild(&mut self, messages: &[Message], reasoning_visible: bool, width: usize) {
        self.width = width.max(1);
        self.rows.clear();
        self.streaming = None;
        for message in messages {
            match message.role {
                Role::User => {
                    if !message.content.is_empty() {
                        let mut line = LineState::default();
                        push_text(
                            &mut self.rows,
                            RowKind::User,
                            &message.content,
                            self.width,
                            &mut line,
                        );
                    }
                }
                Role::Assistant => {
                    if !message.reasoning.is_empty() {
                        if reasoning_visible {
                            let mut line = LineState::default();
                            push_text(
                                &mut self.rows,
                                RowKind::Reasoning,
                                &message.reasoning,
                                self.width,
                                &mut line,
                            );
                        } else {
                            self.rows.push(Row {
                                kind: RowKind::Reasoning,
                                text: "thinking hidden (ctrl-t)".into(),
                            });
                        }
                    }
                    if !message.content.is_empty() {
                        let mut line = LineState::default();
                        push_text(
                            &mut self.rows,
                            RowKind::Content,
                            &message.content,
                            self.width,
                            &mut line,
                        );
                    }
                    match message.state {
                        MessageState::Interrupted => {
                            append_tag(
                                &mut self.rows,
                                RowKind::Interrupted,
                                &tag_text(message, true),
                                self.width,
                            );
                        }
                        MessageState::Error => {
                            append_tag(
                                &mut self.rows,
                                RowKind::Error,
                                &tag_text(message, false),
                                self.width,
                            );
                        }
                        MessageState::Complete | MessageState::Streaming => {}
                    }
                }
            }
        }
        if let Some(message) = messages.last() {
            if message.role == Role::Assistant && message.state == MessageState::Streaming {
                let block = infer_block(message, reasoning_visible);
                let line = block.map_or_else(LineState::default, |kind| {
                    let matches_last = self.rows.last().is_some_and(|row| row.kind == kind);
                    if matches_last {
                        let last = self.rows.last().map_or("", |row| row.text.as_str());
                        LineState {
                            open: true,
                            width: display_width(last),
                        }
                    } else {
                        LineState::default()
                    }
                });
                self.streaming = Some(StreamCursor {
                    message_id: message.id.clone(),
                    block,
                    line,
                });
            }
        }
    }

    /// Appends a whole block of text as new rows.
    pub fn append_block(&mut self, kind: RowKind, text: &str) -> usize {
        let mut line = LineState::default();
        push_text(&mut self.rows, kind, text, self.width, &mut line)
    }

    /// Prepares incremental streaming for an assistant message.
    pub fn begin_stream(&mut self, message_id: &str) {
        self.streaming = Some(StreamCursor {
            message_id: message_id.to_owned(),
            block: None,
            line: LineState::default(),
        });
    }

    /// Appends a streaming delta, wrapping only the affected tail.
    pub fn append_stream(&mut self, message_id: &str, kind: RowKind, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let width = self.width;
        let Some(cursor) = self.streaming.as_mut() else {
            return 0;
        };
        if cursor.message_id != message_id {
            return 0;
        }
        if cursor.block != Some(kind) {
            cursor.block = Some(kind);
            cursor.line = LineState::default();
        }
        push_text(&mut self.rows, kind, text, width, &mut cursor.line)
    }

    /// Stops streaming and appends the terminal error or interrupted label.
    pub fn finish_stream(
        &mut self,
        message_id: &str,
        state: MessageState,
        error: Option<&str>,
    ) -> usize {
        if self
            .streaming
            .as_ref()
            .is_some_and(|cursor| cursor.message_id == message_id)
        {
            self.streaming = None;
        }
        match state {
            MessageState::Interrupted => {
                let mut text = String::from("interrupted");
                if let Some(error) = error.filter(|text| !text.is_empty()) {
                    text.push_str(": ");
                    text.push_str(&sanitize_text(error));
                }
                append_tag(&mut self.rows, RowKind::Interrupted, &text, self.width)
            }
            MessageState::Error => {
                let mut text = String::from("error");
                if let Some(error) = error.filter(|text| !text.is_empty()) {
                    text.push_str(": ");
                    text.push_str(&sanitize_text(error));
                }
                append_tag(&mut self.rows, RowKind::Error, &text, self.width)
            }
            MessageState::Complete | MessageState::Streaming => 0,
        }
    }

    /// Returns only the rows in the visible window, oldest first.
    ///
    /// `back` is the number of rows scrolled away from the tail; zero follows
    /// new output.
    #[must_use]
    pub fn viewport(&self, height: usize, back: usize) -> &[Row] {
        if height == 0 || self.rows.is_empty() {
            return &[];
        }
        let max_back = self.rows.len().saturating_sub(height);
        let back = back.min(max_back);
        let end = self.rows.len() - back;
        let start = end.saturating_sub(height);
        &self.rows[start..end]
    }
}

fn tag_text(message: &Message, interrupted: bool) -> String {
    let label = if interrupted { "interrupted" } else { "error" };
    match message
        .error
        .as_deref()
        .filter(|text| !text.is_empty())
        .map(sanitize_text)
    {
        Some(error) => format!("{label}: {error}"),
        None => label.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assistant(id: &str, content: &str, reasoning: &str) -> Message {
        let mut message = Message::assistant(Some("model".into()), None);
        message.id = id.into();
        message.content = content.into();
        message.reasoning = reasoning.into();
        message.state = MessageState::Complete;
        message
    }

    fn user(id: &str, content: &str) -> Message {
        let mut message = Message::user(content);
        message.id = id.into();
        message
    }

    #[test]
    fn wide_characters_wrap_by_cells_without_splitting() {
        let mut transcript = Transcript::new(4);
        let added = transcript.append_block(RowKind::Content, "ab你好cd");
        assert_eq!(added, 2);
        assert_eq!(transcript.rows()[0].text, "ab你");
        assert_eq!(transcript.rows()[1].text, "好cd");
        for row in transcript.rows() {
            assert!(
                display_width(&row.text) <= 4,
                "row too wide: {:?}",
                row.text
            );
        }
    }

    #[test]
    fn explicit_newlines_keep_blank_lines() {
        let mut transcript = Transcript::new(10);
        transcript.append_block(RowKind::Content, "a\n\nb");
        let texts: Vec<&str> = transcript
            .rows()
            .iter()
            .map(|row| row.text.as_str())
            .collect();
        assert_eq!(texts, vec!["a", "", "b"]);
    }

    #[test]
    fn incremental_stream_matches_rebuild() {
        let chunks = ["hello ", "wide 你好 ", "world\n", "next line ", "tail"];
        let mut transcript = Transcript::new(8);
        transcript.begin_stream("m1");
        for chunk in chunks {
            transcript.append_stream("m1", RowKind::Content, chunk);
        }
        let streamed = transcript.rows().to_vec();
        let message = {
            let mut message = assistant("m1", &chunks.concat(), "");
            message.state = MessageState::Streaming;
            message
        };
        let mut rebuilt = Transcript::new(8);
        rebuilt.rebuild(&[message], true, 8);
        assert_eq!(streamed, rebuilt.rows().to_vec());
    }

    #[test]
    fn viewport_reads_only_the_tail_window_and_reasoning_collapses() {
        let mut messages = Vec::new();
        for index in 0..40 {
            messages.push(assistant(
                &format!("a{index}"),
                &format!("answer {index}"),
                &format!("reason {index}"),
            ));
        }
        let mut transcript = Transcript::new(40);
        transcript.rebuild(&messages, true, 40);
        let tail_last = transcript.viewport(4, 0).last().expect("tail").text.clone();
        assert_eq!(transcript.viewport(4, 0).len(), 4);
        assert!(tail_last.contains("answer 39"));
        transcript.rebuild(&messages, false, 40);
        assert!(
            transcript
                .rows()
                .iter()
                .all(|row| row.kind != RowKind::Reasoning || row.text.contains("hidden"))
        );
        assert!(
            !transcript
                .rows()
                .iter()
                .any(|row| row.text.contains("reason 39"))
        );
        let back_last = transcript.viewport(4, 2).last().expect("row").text.clone();
        assert_ne!(back_last, tail_last);
    }

    #[test]
    fn user_and_assistant_blocks_sanitize_control_bytes() {
        let messages = vec![user("u1", "\u{1b}[31mred"), assistant("a1", "ok\u{7}", "")];
        let mut transcript = Transcript::new(40);
        transcript.rebuild(&messages, true, 40);
        let text: String = transcript
            .rows()
            .iter()
            .map(|row| row.text.as_str())
            .collect();
        assert!(text.contains("[31mred"));
        assert!(!text.contains('\u{1b}'));
        assert!(!text.contains('\u{7}'));
    }
}
