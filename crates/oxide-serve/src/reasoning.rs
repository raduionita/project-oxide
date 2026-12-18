//! Reasoning effort and thinking mode controls shared by HTTP and loading.

/// Reasoning effort selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningLevel {
    /// No reasoning block.
    Off,
    /// Short reasoning budget.
    Low,
    /// Moderate reasoning budget.
    Medium,
    /// Full reasoning budget.
    High,
    /// Extra-high reasoning budget.
    XHigh,
    /// Maximum budget, bounded by the request token limit.
    Max,
}

impl ReasoningLevel {
    /// All supported levels in ascending order.
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// Parses a case-insensitive effort label.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(Self::Off),
            "low" | "minimal" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" | "extra-high" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    /// Stable wire and template label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Token budget, absent when reasoning is off or bounded by the request limit.
    #[must_use]
    pub fn budget(self) -> Option<usize> {
        match self {
            Self::Off | Self::Max => None,
            Self::Low => Some(512),
            Self::Medium => Some(1024),
            Self::High => Some(4096),
            Self::XHigh => Some(8192),
        }
    }

    /// Budget bounded by the request generation limit.
    #[must_use]
    pub fn budget_for(self, max_tokens: usize) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Max => Some(max_tokens),
            other => other.budget().map(|budget| budget.min(max_tokens)),
        }
    }

    /// Relative ordering used to pick the highest available effort.
    #[must_use]
    pub fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::XHigh => 4,
            Self::Max => 5,
        }
    }
}

/// Server thinking mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingMode {
    /// Thinking enabled unless the request disables it.
    #[default]
    On,
    /// Thinking disabled.
    Off,
    /// Thinking follows the selected reasoning level.
    Auto,
}

impl ThinkingMode {
    /// Parses `on`, `off` or `auto`.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "on" | "true" | "enabled" => Some(Self::On),
            "off" | "false" | "disabled" => Some(Self::Off),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    /// Stable label for metadata.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

/// Resolves the effective level and whether thinking stays enabled.
///
/// # Errors
/// Returns an actionable conflict message when thinking and effort disagree.
pub fn resolve_thinking(
    explicit: Option<ReasoningLevel>,
    default: ReasoningLevel,
    mode: ThinkingMode,
    request_think: Option<bool>,
) -> Result<(ReasoningLevel, bool), String> {
    let level = explicit.unwrap_or(default);
    let mode = match request_think {
        Some(true) => ThinkingMode::On,
        Some(false) => ThinkingMode::Off,
        None => mode,
    };
    match mode {
        ThinkingMode::On if level == ReasoningLevel::Off => Err(
            "thinking is on with reasoning effort none; set thinking to auto or off, or send think=false"
                .into(),
        ),
        ThinkingMode::Off if explicit.is_some_and(|level| level != ReasoningLevel::Off) => Err(
            "thinking is off with a non-none reasoning effort; send think=true or use reasoning effort none"
                .into(),
        ),
        ThinkingMode::Off => Ok((ReasoningLevel::Off, false)),
        ThinkingMode::On => {
            if request_think == Some(true) && level == ReasoningLevel::Off {
                return Err("think=true conflicts with reasoning effort none".into());
            }
            Ok((level, true))
        }
        ThinkingMode::Auto => {
            if level == ReasoningLevel::Off {
                Ok((ReasoningLevel::Off, false))
            } else {
                Ok((level, true))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_levels_parse_aliases_and_budgets() {
        assert_eq!(ReasoningLevel::parse("off"), Some(ReasoningLevel::Off));
        assert_eq!(ReasoningLevel::parse("none"), Some(ReasoningLevel::Off));
        assert_eq!(
            ReasoningLevel::parse("medium"),
            Some(ReasoningLevel::Medium)
        );
        assert_eq!(ReasoningLevel::parse("xhigh"), Some(ReasoningLevel::XHigh));
        assert_eq!(ReasoningLevel::parse("max"), Some(ReasoningLevel::Max));
        assert_eq!(ReasoningLevel::XHigh.budget(), Some(8192));
        assert_eq!(ReasoningLevel::Max.budget_for(2048), Some(2048));
        assert!(ReasoningLevel::parse("extreme").is_none());
    }

    #[test]
    fn thinking_modes_validate_conflicts() {
        assert!(
            resolve_thinking(
                Some(ReasoningLevel::Off),
                ReasoningLevel::High,
                ThinkingMode::On,
                None
            )
            .is_err()
        );
        assert_eq!(
            resolve_thinking(
                Some(ReasoningLevel::Off),
                ReasoningLevel::High,
                ThinkingMode::Auto,
                None
            )
            .unwrap(),
            (ReasoningLevel::Off, false)
        );
        assert!(
            resolve_thinking(
                Some(ReasoningLevel::High),
                ReasoningLevel::High,
                ThinkingMode::Off,
                None
            )
            .is_err()
        );
        assert!(
            resolve_thinking(
                Some(ReasoningLevel::Off),
                ReasoningLevel::High,
                ThinkingMode::Off,
                Some(true)
            )
            .is_err()
        );
        assert_eq!(
            resolve_thinking(
                Some(ReasoningLevel::Off),
                ReasoningLevel::High,
                ThinkingMode::On,
                Some(false)
            )
            .unwrap(),
            (ReasoningLevel::Off, false)
        );
    }
}
