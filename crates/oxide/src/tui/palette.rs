//! Shared dark-charcoal palette with a 256-color fallback for terminals.
//!
//! Token values match `oxide-ui::palette` exactly; keeping them duplicated here
//! avoids a renderer dependency on the web host crate.

use ratatui::style::Color;

/// One sRGB color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
}

impl Rgb {
    /// Builds a color from channels.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Builds a color from a `0xRRGGBB` literal.
    #[must_use]
    pub const fn hex(code: u32) -> Self {
        Self {
            r: ((code >> 16) & 0xFF) as u8,
            g: ((code >> 8) & 0xFF) as u8,
            b: (code & 0xFF) as u8,
        }
    }

    /// Formats the color as uppercase `#RRGGBB`.
    #[must_use]
    pub fn css_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }
}

/// Complete dark-charcoal palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    /// Page background.
    pub background: Rgb,
    /// Base panel surface.
    pub surface: Rgb,
    /// Raised control surface.
    pub raised: Rgb,
    /// Borders and dividers.
    pub border: Rgb,
    /// Selected row background.
    pub selection: Rgb,
    /// Primary text.
    pub text: Rgb,
    /// Secondary text.
    pub muted: Rgb,
    /// Accent and focus.
    pub accent: Rgb,
    /// Success status.
    pub success: Rgb,
    /// Warning status.
    pub warning: Rgb,
    /// Danger and error status.
    pub danger: Rgb,
    /// Model reasoning text.
    pub reasoning: Rgb,
}

/// Oxide palette tokens.
pub const PALETTE: Palette = Palette {
    background: Rgb::hex(0x0015_171A),
    surface: Rgb::hex(0x001C_1F23),
    raised: Rgb::hex(0x0024_282D),
    border: Rgb::hex(0x0034_3A41),
    selection: Rgb::hex(0x002E_3A48),
    text: Rgb::hex(0x00E6_E8EB),
    muted: Rgb::hex(0x0099_A1AB),
    accent: Rgb::hex(0x007F_A8D9),
    success: Rgb::hex(0x007F_B58B),
    warning: Rgb::hex(0x00D6_A35C),
    danger: Rgb::hex(0x00D9_7C7C),
    reasoning: Rgb::hex(0x00B3_9BCB),
};

/// Terminal color capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// 24-bit RGB escape sequences.
    TrueColor,
    /// Indexed 256-color fallback.
    Ansi256,
}

impl ColorMode {
    /// Detects truecolor support from the environment, defaulting to 256 colors.
    #[must_use]
    pub fn detect() -> Self {
        if std::env::var_os("NO_COLOR").is_some() {
            return Self::Ansi256;
        }
        if let Ok(term) = std::env::var("COLORTERM") {
            let lowered = term.to_ascii_lowercase();
            if lowered.contains("truecolor") || lowered.contains("24bit") {
                return Self::TrueColor;
            }
        }
        Self::Ansi256
    }

    /// Maps one palette color into Ratatui's color type.
    #[must_use]
    pub fn color(self, rgb: Rgb) -> Color {
        match self {
            Self::TrueColor => Color::Rgb(rgb.r, rgb.g, rgb.b),
            Self::Ansi256 => Color::Indexed(nearest_xterm256(rgb)),
        }
    }
}

/// Resolved Ratatui colors for one color mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    /// Page background.
    pub background: Color,
    /// Base panel surface.
    pub surface: Color,
    /// Raised control surface.
    pub raised: Color,
    /// Borders and dividers.
    pub border: Color,
    /// Selected row background.
    pub selection: Color,
    /// Primary text.
    pub text: Color,
    /// Secondary text.
    pub muted: Color,
    /// Accent and focus.
    pub accent: Color,
    /// Success status.
    pub success: Color,
    /// Warning status.
    pub warning: Color,
    /// Danger and error status.
    pub danger: Color,
    /// Model reasoning text.
    pub reasoning: Color,
}

impl Theme {
    /// Builds a theme from a color mode.
    #[must_use]
    pub fn from_mode(mode: ColorMode) -> Self {
        Self {
            background: mode.color(PALETTE.background),
            surface: mode.color(PALETTE.surface),
            raised: mode.color(PALETTE.raised),
            border: mode.color(PALETTE.border),
            selection: mode.color(PALETTE.selection),
            text: mode.color(PALETTE.text),
            muted: mode.color(PALETTE.muted),
            accent: mode.color(PALETTE.accent),
            success: mode.color(PALETTE.success),
            warning: mode.color(PALETTE.warning),
            danger: mode.color(PALETTE.danger),
            reasoning: mode.color(PALETTE.reasoning),
        }
    }

    /// Truecolor theme.
    #[must_use]
    pub fn truecolor() -> Self {
        Self::from_mode(ColorMode::TrueColor)
    }

    /// 256-color fallback theme.
    #[must_use]
    pub fn ansi256() -> Self {
        Self::from_mode(ColorMode::Ansi256)
    }
}

/// Picks the nearest color in the xterm 6x6x6 cube or grayscale ramp.
fn nearest_xterm256(rgb: Rgb) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    fn distance(a: (i32, i32, i32), b: Rgb) -> i32 {
        let dr = a.0 - i32::from(b.r);
        let dg = a.1 - i32::from(b.g);
        let db = a.2 - i32::from(b.b);
        dr * dr + dg * dg + db * db
    }
    let mut best = (u8::MAX, i32::MAX);
    for (r_index, r) in LEVELS.into_iter().enumerate() {
        for (g_index, g) in LEVELS.into_iter().enumerate() {
            for (b_index, b) in LEVELS.into_iter().enumerate() {
                let index = 16 + (r_index * 36 + g_index * 6 + b_index) as u8;
                let dist = distance((i32::from(r), i32::from(g), i32::from(b)), rgb);
                if dist < best.1 {
                    best = (index, dist);
                }
            }
        }
    }
    for step in 0..24u8 {
        let value = 8 + step * 10;
        let index = 232 + step;
        let level = i32::from(value);
        let dist = distance((level, level, level), rgb);
        if dist < best.1 {
            best = (index, dist);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_matches_required_hex_values() {
        assert_eq!(PALETTE.background.css_hex(), "#15171A");
        assert_eq!(PALETTE.surface.css_hex(), "#1C1F23");
        assert_eq!(PALETTE.raised.css_hex(), "#24282D");
        assert_eq!(PALETTE.border.css_hex(), "#343A41");
        assert_eq!(PALETTE.selection.css_hex(), "#2E3A48");
        assert_eq!(PALETTE.text.css_hex(), "#E6E8EB");
        assert_eq!(PALETTE.muted.css_hex(), "#99A1AB");
        assert_eq!(PALETTE.accent.css_hex(), "#7FA8D9");
        assert_eq!(PALETTE.success.css_hex(), "#7FB58B");
        assert_eq!(PALETTE.warning.css_hex(), "#D6A35C");
        assert_eq!(PALETTE.danger.css_hex(), "#D97C7C");
        assert_eq!(PALETTE.reasoning.css_hex(), "#B39BCB");
    }

    #[test]
    fn truecolor_uses_exact_rgb_and_fallback_uses_indexed_colors() {
        let truecolor = Theme::truecolor();
        assert_eq!(truecolor.background, Color::Rgb(0x15, 0x17, 0x1A));
        assert_eq!(truecolor.text, Color::Rgb(0xE6, 0xE8, 0xEB));
        let fallback = Theme::ansi256();
        let tokens = [
            PALETTE.background,
            PALETTE.surface,
            PALETTE.accent,
            PALETTE.danger,
        ];
        for token in tokens {
            let Color::Indexed(index) = ColorMode::Ansi256.color(token) else {
                panic!("expected indexed color");
            };
            assert!(
                index >= 16,
                "fallback index {index} should avoid system colors"
            );
        }
        assert!(matches!(fallback.accent, Color::Indexed(_)));
    }
}
