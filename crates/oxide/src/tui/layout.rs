//! Deterministic terminal geometry shared by state wrapping and rendering.

/// Fixed widths for the side panels.
const WIDE_BREAKPOINT: u16 = 100;
const MEDIUM_BREAKPOINT: u16 = 70;
const WIDE_SESSIONS: u16 = 27;
const MEDIUM_SESSIONS: u16 = 22;
const USAGE_WIDTH: u16 = 25;
const HEADER_HEIGHT: u16 = 3;
const WIDE_COMPOSER: u16 = 6;
const MEDIUM_COMPOSER: u16 = 5;
const COMPACT_COMPOSER: u16 = 3;

/// Resolved layout dimensions for one terminal size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutMetrics {
    /// Terminal width.
    pub width: u16,
    /// Terminal height.
    pub height: u16,
    /// Whether the session sidebar is shown.
    pub sessions_visible: bool,
    /// Session sidebar width.
    pub sessions_width: u16,
    /// Whether the usage sidebar is shown.
    pub usage_visible: bool,
    /// Usage sidebar width.
    pub usage_width: u16,
    /// Left edge of the center column.
    pub center_x: u16,
    /// Width of the center column.
    pub center_width: u16,
    /// Height of the status header.
    pub header_height: u16,
    /// Height of the transcript block including borders.
    pub transcript_height: u16,
    /// Height of the composer block including borders.
    pub composer_height: u16,
    /// Wrap width for transcript text after borders and markers.
    pub transcript_text_width: usize,
    /// Rows visible inside the transcript border.
    pub transcript_view_rows: usize,
}

/// Computes all layout dimensions for a terminal size.
#[must_use]
pub fn compute(width: u16, height: u16) -> LayoutMetrics {
    let sessions_visible = width >= MEDIUM_BREAKPOINT;
    let sessions_width = if width >= WIDE_BREAKPOINT {
        WIDE_SESSIONS
    } else if sessions_visible {
        MEDIUM_SESSIONS
    } else {
        0
    };
    let usage_visible = width >= WIDE_BREAKPOINT;
    let usage_width = if usage_visible { USAGE_WIDTH } else { 0 };
    let center_x = sessions_width.min(width);
    let center_width = width.saturating_sub(sessions_width.saturating_add(usage_width));
    let header_height = if height >= 3 {
        HEADER_HEIGHT.min(height - 2)
    } else if height == 2 {
        1
    } else {
        height
    };
    let desired_composer = if height >= 14 {
        WIDE_COMPOSER
    } else if height >= 9 {
        MEDIUM_COMPOSER
    } else {
        COMPACT_COMPOSER
    };
    let remaining = height.saturating_sub(header_height);
    let composer_cap = if height >= 3 {
        remaining.saturating_sub(1)
    } else {
        remaining
    };
    let composer_height = desired_composer.min(composer_cap);
    let transcript_height = height.saturating_sub(header_height.saturating_add(composer_height));
    let transcript_text_width = usize::from(center_width.saturating_sub(4).max(1));
    let transcript_view_rows = usize::from(transcript_height.saturating_sub(2).max(1));
    LayoutMetrics {
        width,
        height,
        sessions_visible,
        sessions_width,
        usage_visible,
        usage_width,
        center_x,
        center_width,
        header_height,
        transcript_height,
        composer_height,
        transcript_text_width,
        transcript_view_rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breakpoints_hide_panels_on_narrow_terminals() {
        let wide = compute(160, 48);
        assert!(wide.sessions_visible);
        assert!(wide.usage_visible);
        assert_eq!(wide.transcript_text_width, 104);
        let medium = compute(90, 30);
        assert!(medium.sessions_visible);
        assert!(!medium.usage_visible);
        let narrow = compute(50, 20);
        assert!(!narrow.sessions_visible);
        assert!(!narrow.usage_visible);
        assert_eq!(narrow.center_width, 50);
        let tiny = compute(4, 4);
        assert_eq!(tiny.transcript_height, 1);
        assert_eq!(tiny.composer_height, 1);
    }
}
