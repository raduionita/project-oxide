use crate::error::ClientError;

/// One decoded server-sent event frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    /// Optional `event:` field.
    pub event: Option<String>,
    /// Joined `data:` payload lines.
    pub data: String,
}

/// Incremental server-sent events parser.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    event: Option<String>,
    data: String,
    has_data: bool,
    skip_lf: bool,
}

impl SseParser {
    /// Creates an empty parser.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a chunk of bytes and returns any complete frames.
    ///
    /// # Errors
    /// Returns [`ClientError::Sse`] when a line is not valid UTF-8.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, ClientError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        self.buffer.extend_from_slice(chunk);
        if self.skip_lf {
            if self.buffer.first() == Some(&b'\n') {
                self.buffer.remove(0);
            }
            self.skip_lf = false;
            if self.buffer.is_empty() {
                return Ok(Vec::new());
            }
        }
        let mut frames = Vec::new();
        let mut consumed = 0;
        while consumed < self.buffer.len() {
            let rest = &self.buffer[consumed..];
            let Some(pos) = rest.iter().position(|byte| matches!(byte, b'\n' | b'\r')) else {
                break;
            };
            let index = consumed + pos;
            let line = &self.buffer[consumed..index];
            match self.buffer[index] {
                b'\n' => {
                    process_line(
                        line,
                        &mut self.event,
                        &mut self.data,
                        &mut self.has_data,
                        &mut frames,
                    )?;
                    consumed = index + 1;
                }
                b'\r' => {
                    if index + 1 == self.buffer.len() {
                        process_line(
                            line,
                            &mut self.event,
                            &mut self.data,
                            &mut self.has_data,
                            &mut frames,
                        )?;
                        consumed = index + 1;
                        self.skip_lf = true;
                    } else if self.buffer[index + 1] == b'\n' {
                        process_line(
                            line,
                            &mut self.event,
                            &mut self.data,
                            &mut self.has_data,
                            &mut frames,
                        )?;
                        consumed = index + 2;
                    } else {
                        process_line(
                            line,
                            &mut self.event,
                            &mut self.data,
                            &mut self.has_data,
                            &mut frames,
                        )?;
                        consumed = index + 1;
                    }
                }
                _ => unreachable!(),
            }
        }
        if consumed > 0 {
            self.buffer.drain(..consumed);
        }
        Ok(frames)
    }

    /// Flushes a trailing line and pending event at end of stream.
    ///
    /// # Errors
    /// Returns [`ClientError::Sse`] when a final line is not valid UTF-8.
    pub fn finish(&mut self) -> Result<Vec<SseFrame>, ClientError> {
        let mut frames = Vec::new();
        if !self.buffer.is_empty() {
            let line = std::mem::take(&mut self.buffer);
            process_line(
                &line,
                &mut self.event,
                &mut self.data,
                &mut self.has_data,
                &mut frames,
            )?;
        }
        if let Some(frame) = dispatch(&mut self.event, &mut self.data, &mut self.has_data) {
            frames.push(frame);
        }
        self.skip_lf = false;
        Ok(frames)
    }
}

fn process_line(
    line: &[u8],
    event: &mut Option<String>,
    data: &mut String,
    has_data: &mut bool,
    frames: &mut Vec<SseFrame>,
) -> Result<(), ClientError> {
    let text = std::str::from_utf8(line)
        .map_err(|error| ClientError::Sse(format!("invalid UTF-8 line: {error}")))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.is_empty() {
        if let Some(frame) = dispatch(event, data, has_data) {
            frames.push(frame);
        }
        return Ok(());
    }
    // Comment lines start with a colon and carry no event payload.
    if text.starts_with(':') {
        return Ok(());
    }
    let (field, value) = match text.find(':') {
        Some(index) => (&text[..index], &text[index + 1..]),
        None => (text, ""),
    };
    let value = value.strip_prefix(' ').unwrap_or(value);
    match field {
        "event" => *event = Some(value.to_owned()),
        "data" => {
            if *has_data {
                data.push('\n');
            }
            data.push_str(value);
            *has_data = true;
        }
        _ => {}
    }
    Ok(())
}

fn dispatch(
    event: &mut Option<String>,
    data: &mut String,
    has_data: &mut bool,
) -> Option<SseFrame> {
    let frame = if *has_data {
        Some(SseFrame {
            event: event.take(),
            data: std::mem::take(data),
        })
    } else {
        *event = None;
        None
    };
    *has_data = false;
    data.clear();
    frame
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiple_events_and_multiline_data() {
        let mut parser = SseParser::new();
        let frames = parser
            .push(
                b"event: content\ndata: first\ndata: second\n\n: comment\n\nevent: done\ndata: {\"ok\":true}\n\n",
            )
            .unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].event.as_deref(), Some("content"));
        assert_eq!(frames[0].data, "first\nsecond");
        assert_eq!(frames[1].event.as_deref(), Some("done"));
        assert_eq!(frames[1].data, "{\"ok\":true}");
    }

    #[test]
    fn handles_crlf_chunk_boundaries_and_utf8_splits() {
        let mut parser = SseParser::new();
        let mut frames = parser.push(b"event: content\r").unwrap();
        assert_eq!(frames, Vec::new());
        frames.extend(parser.push(b"\ndata: hel").unwrap());
        assert_eq!(frames, Vec::new());
        let rest = "lo \u{00e9}\r\n\r\n".as_bytes();
        frames.extend(parser.push(&rest[..4]).unwrap());
        frames.extend(parser.push(&rest[4..]).unwrap());
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].data, "hello \u{00e9}");
        let split = "event: reasoning\r\ndata: {\"text\":\"caf\u{00e9}\"}\r\n\r\n".as_bytes();
        let mid = split.iter().position(|byte| *byte == 0xc3).unwrap() + 1;
        let mut frames = parser.push(&split[..mid]).unwrap();
        frames.extend(parser.push(&split[mid..]).unwrap());
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].event.as_deref(), Some("reasoning"));
    }

    #[test]
    fn ignores_unknown_fields_and_flushes_trailing_frame() {
        let mut parser = SseParser::new();
        let frames = parser
            .push(b"id: 7\nretry: 100\nevent: ping\ndata: tail")
            .unwrap();
        assert_eq!(frames, Vec::new());
        let frames = parser.finish().unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].event.as_deref(), Some("ping"));
        assert_eq!(frames[0].data, "tail");
    }

    #[test]
    fn comment_and_empty_events_do_not_dispatch() {
        let mut parser = SseParser::new();
        let frames = parser.push(b": keepalive\n\nevent: lonely\n\n").unwrap();
        assert_eq!(frames, Vec::new());
    }
}
