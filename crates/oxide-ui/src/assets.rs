//! Embedded web assets served by explicit path lookup.

/// One static asset embedded in the binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asset {
    /// Request path serving the asset.
    pub route: &'static str,
    /// MIME type.
    pub content_type: &'static str,
    /// UTF-8 body.
    pub body: &'static str,
}

/// Main document.
pub const INDEX_HTML: &str = include_str!("../assets/index.html");
/// Application module.
pub const APP_JS: &str = include_str!("../assets/app.js");
/// Markdown renderer module.
pub const MARKDOWN_JS: &str = include_str!("../assets/markdown.js");
/// Stylesheet.
pub const STYLES_CSS: &str = include_str!("../assets/styles.css");

/// Explicit static route table.
pub const ASSETS: &[Asset] = &[
    Asset {
        route: "/",
        content_type: "text/html; charset=utf-8",
        body: INDEX_HTML,
    },
    Asset {
        route: "/index.html",
        content_type: "text/html; charset=utf-8",
        body: INDEX_HTML,
    },
    Asset {
        route: "/app.js",
        content_type: "text/javascript; charset=utf-8",
        body: APP_JS,
    },
    Asset {
        route: "/markdown.js",
        content_type: "text/javascript; charset=utf-8",
        body: MARKDOWN_JS,
    },
    Asset {
        route: "/styles.css",
        content_type: "text/css; charset=utf-8",
        body: STYLES_CSS,
    },
];

/// Resolves a static path against the explicit asset table.
#[must_use]
pub fn lookup(path: &str) -> Option<Asset> {
    // Reject traversal-shaped paths before touching the explicit table.
    if path.contains("..") || path.contains('\\') || path.contains("%2e") || path.contains("%2E") {
        return None;
    }
    ASSETS.iter().find(|asset| asset.route == path).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assets_are_embedded_and_routable() {
        assert!(lookup("/").is_some());
        assert!(lookup("/index.html").is_some());
        assert!(lookup("/app.js").is_some());
        assert!(lookup("/markdown.js").is_some());
        assert!(lookup("/styles.css").is_some());
        assert_ne!(INDEX_HTML, "");
        assert_ne!(APP_JS, "");
        assert_ne!(MARKDOWN_JS, "");
        assert_ne!(STYLES_CSS, "");
    }

    #[test]
    fn reasoning_selector_offers_all_six_levels() {
        for level in ["none", "low", "medium", "high", "xhigh", "max"] {
            assert!(INDEX_HTML.contains(&format!("value=\"{level}\"")));
            assert!(APP_JS.contains(&format!("'{level}'")));
        }
        assert!(INDEX_HTML.contains("Reasoning: none"));
        assert!(APP_JS.contains("reasoning_default"));
        assert!(APP_JS.find("updateReasoningOptions").is_some());
    }

    #[test]
    fn unknown_and_traversal_paths_are_rejected() {
        assert!(lookup("/Cargo.toml").is_none());
        assert!(lookup("/../Cargo.toml").is_none());
        assert!(lookup("/assets/../app.js").is_none());
        assert!(lookup("/%2e%2e/Cargo.toml").is_none());
        assert!(lookup("/app.js/").is_none());
    }

    #[test]
    fn document_has_no_inline_scripts_or_styles() {
        let lower = INDEX_HTML.to_ascii_lowercase();
        assert!(lower.contains("<script type=\"module\" src=\"/app.js\"></script>"));
        assert!(!lower.contains("<style"));
        assert!(!lower.contains(" style="));
        assert!(!lower.contains("onclick="));
        assert!(!lower.contains("onload="));
        assert!(!lower.contains("javascript:"));
    }

    #[test]
    fn assets_have_no_remote_urls_or_cdn_references() {
        for asset in ASSETS {
            let lower = asset.body.to_ascii_lowercase();
            assert!(
                !lower.contains("http://") && !lower.contains("https://"),
                "{} contains an absolute URL",
                asset.route
            );
            assert!(
                !lower.contains("@import"),
                "{} imports remote CSS",
                asset.route
            );
            assert!(!lower.contains("cdn."), "{} references a CDN", asset.route);
            assert!(
                !lower.contains("//fonts.") && !lower.contains("googleapis"),
                "{} references remote fonts",
                asset.route
            );
        }
    }

    #[test]
    fn stylesheet_uses_exact_palette_tokens() {
        let upper = STYLES_CSS.to_ascii_uppercase();
        for token in crate::palette::CSS_TOKENS.lines() {
            let (name, value) = token.split_once(':').expect("token pair");
            assert!(
                upper.contains(&format!(
                    "{}: {}",
                    name.to_ascii_uppercase(),
                    value.trim().to_ascii_uppercase()
                )),
                "missing stylesheet token {name}"
            );
        }
    }

    #[test]
    fn assets_refuse_unsafe_patterns_and_cover_ui_requirements() {
        assert!(!APP_JS.contains("localStorage"));
        assert!(APP_JS.contains("/new"));
        assert!(APP_JS.contains("/api/chats"));
        assert!(APP_JS.contains("/api/complete"));
        assert!(APP_JS.contains("/api/models/load"));
        assert!(APP_JS.contains("/api/settings"));
        assert!(APP_JS.contains("/api/open-external"));
        assert!(APP_JS.contains("compositionstart"));
        assert!(APP_JS.contains("AbortController"));
        assert!(APP_JS.contains("replaceState"));
        assert!(MARKDOWN_JS.contains("escapeHtml"));
        assert!(MARKDOWN_JS.contains("safeUrl"));
        assert!(MARKDOWN_JS.contains("copy-code"));
        assert!(STYLES_CSS.contains("prefers-reduced-motion"));
        assert!(STYLES_CSS.contains("@media"));
    }
}
