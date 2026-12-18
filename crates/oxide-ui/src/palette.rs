//! Shared Oxide dark-charcoal palette.
//!
//! The same values drive the web stylesheet, the TUI renderer and contrast
//! tests, so there is one source of truth for every frontend.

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

    /// WCAG relative luminance.
    #[must_use]
    pub fn relative_luminance(self) -> f64 {
        let channel = |value: u8| {
            let value = f64::from(value) / 255.0;
            if value <= 0.040_45 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(self.r) + 0.7152 * channel(self.g) + 0.0722 * channel(self.b)
    }

    /// WCAG contrast ratio between two colors.
    #[must_use]
    pub fn contrast_ratio(self, other: Self) -> f64 {
        let left = self.relative_luminance();
        let right = other.relative_luminance();
        let (lighter, darker) = if left >= right {
            (left, right)
        } else {
            (right, left)
        };
        (lighter + 0.05) / (darker + 0.05)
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

/// Page background color.
pub const BACKGROUND: Rgb = PALETTE.background;
/// Base panel surface color.
pub const SURFACE: Rgb = PALETTE.surface;
/// Raised control surface color.
pub const RAISED: Rgb = PALETTE.raised;
/// Border and divider color.
pub const BORDER: Rgb = PALETTE.border;
/// Selection background color.
pub const SELECTION: Rgb = PALETTE.selection;
/// Primary text color.
pub const TEXT: Rgb = PALETTE.text;
/// Muted text color.
pub const MUTED: Rgb = PALETTE.muted;
/// Accent color.
pub const ACCENT: Rgb = PALETTE.accent;
/// Success color.
pub const SUCCESS: Rgb = PALETTE.success;
/// Warning color.
pub const WARNING: Rgb = PALETTE.warning;
/// Danger color.
pub const DANGER: Rgb = PALETTE.danger;
/// Reasoning color.
pub const REASONING: Rgb = PALETTE.reasoning;

/// Minimum WCAG AA contrast for normal text.
pub const AA_NORMAL: f64 = 4.5;

/// CSS custom property block matching [`PALETTE`].
pub const CSS_TOKENS: &str = "\
--background: #15171A;
--surface: #1C1F23;
--raised: #24282D;
--border: #343A41;
--selection: #2E3A48;
--text: #E6E8EB;
--muted: #99A1AB;
--accent: #7FA8D9;
--success: #7FB58B;
--warning: #D6A35C;
--danger: #D97C7C;
--reasoning: #B39BCB;";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_matches_required_hex_values() {
        assert_eq!(BACKGROUND.css_hex(), "#15171A");
        assert_eq!(SURFACE.css_hex(), "#1C1F23");
        assert_eq!(RAISED.css_hex(), "#24282D");
        assert_eq!(BORDER.css_hex(), "#343A41");
        assert_eq!(SELECTION.css_hex(), "#2E3A48");
        assert_eq!(TEXT.css_hex(), "#E6E8EB");
        assert_eq!(MUTED.css_hex(), "#99A1AB");
        assert_eq!(ACCENT.css_hex(), "#7FA8D9");
        assert_eq!(SUCCESS.css_hex(), "#7FB58B");
        assert_eq!(WARNING.css_hex(), "#D6A35C");
        assert_eq!(DANGER.css_hex(), "#D97C7C");
        assert_eq!(REASONING.css_hex(), "#B39BCB");
    }

    #[test]
    fn text_muted_and_accent_pass_wcag_aa_on_surfaces() {
        for surface in [BACKGROUND, SURFACE, RAISED] {
            for (name, foreground) in [
                ("text", TEXT),
                ("muted", MUTED),
                ("accent", ACCENT),
                ("reasoning", REASONING),
            ] {
                let ratio = foreground.contrast_ratio(surface);
                assert!(
                    ratio >= AA_NORMAL,
                    "{name} on {} has contrast {ratio:.2}",
                    surface.css_hex()
                );
            }
        }
        // Selection rows use primary text and accent; both stay above AA.
        assert!(TEXT.contrast_ratio(SELECTION) >= AA_NORMAL);
        assert!(ACCENT.contrast_ratio(SELECTION) >= AA_NORMAL);
    }

    #[test]
    fn contrast_ratio_is_symmetric_and_maximal_for_equal_colors() {
        assert!((TEXT.contrast_ratio(BACKGROUND) - BACKGROUND.contrast_ratio(TEXT)).abs() < 1e-9);
        assert!((TEXT.contrast_ratio(TEXT) - 1.0).abs() < 1e-9);
    }
}
