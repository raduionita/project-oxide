# oxide-ui

## Purpose

`oxide-ui` is the shared frontend web host and design system for Oxide. It embeds the vanilla ES module web interface, serves it from a loopback-only HTTP host with per-launch token auth, persists chats and settings through `oxide-chats`, and proxies a fixed set of inference server endpoints including streaming stateless completion.

The crate is meant to be driven by `oxide web`, the Tauri shell, or tests. It does not implement the CLI command itself and never persists chats on the inference server.

## Responsibilities

- Bind the UI host to `127.0.0.1` on an ephemeral port or configured port.
- Generate a random 256-bit per-launch token and require it for every request.
- Validate `Host`, enforce matching `Origin` on mutating and API requests, and keep CORS restricted to the exact UI origin.
- Serve embedded assets from an explicit route table with no traversal and no remote dependencies.
- Apply a strict Content-Security-Policy and security headers to every response.
- Expose chat CRUD, recovery, interruption, and settings routes through `oxide-chats`.
- Proxy only `/oxide/v1/meta`, `/oxide/v1/models`, `/oxide/v1/models/load`, and `/oxide/v1/usage`, plus streaming completion through `/api/complete`.
- Checkpoint assistant replies while streaming and mark partial replies interrupted on cancel, disconnect, or startup recovery.
- Open external `http` and `https` links in the default browser through a validated host endpoint.
- Define shared dark-charcoal palette tokens as Rust constants and CSS custom properties.
- Provide a responsive, accessible web chat UI with sessions, model and reasoning selectors, Markdown rendering, windowed transcripts, and live usage polling.

## Architecture

`src/host.rs` owns `UiHost::start`, the router, and `UiHostInfo`. `src/state.rs` resolves the inference server URL from configuration or the newest `~/.oxide/run/server-<port>.json` runtime file, falling back to `http://127.0.0.1:1234`, and holds shared handler state.

`src/auth.rs` implements token generation, constant-time comparison, Host/Origin validation, CORS preflight, and security headers as Axum middleware. `src/routes.rs` owns static asset serving, chat and settings routes, recovery, interruption, and external link validation. `src/proxy.rs` forwards the fixed JSON endpoints with a 30 second timeout and never copies client headers upstream. `src/complete.rs` handles `/api/complete`: it persists turns, talks to `/oxide/v1/complete`, parses upstream SSE incrementally, throttles chat checkpoints, forwards SSE events, and records final or interrupted state.

`src/assets.rs` embeds `assets/index.html`, `assets/styles.css`, `assets/app.js`, and `assets/markdown.js` with `include_str!` and serves them through an explicit path map. `src/palette.rs` defines the shared color tokens and WCAG contrast helpers. `assets/app.js` and `assets/markdown.js` contain no framework, no inline script, no inline style, and no remote URL.

## Directory Structure

```text
crates/oxide-ui/
  Cargo.toml
  README.md
  assets/
    index.html      semantic app shell
    styles.css      palette tokens, responsive layout, reduced-motion rules
    app.js          chat state, SSE client, selectors, usage polling, windowing
    markdown.js     sanitized Markdown renderer with copyable code blocks
  src/
    lib.rs          public exports
    error.rs        UiError
    palette.rs      palette tokens, CSS tokens, contrast math and tests
    assets.rs       embedded asset table and asset checks
    auth.rs         token auth, Host/Origin checks, CSP and security headers
    state.rs        AppState, server URL normalization and runtime discovery
    routes.rs       static, chat, settings, interrupt, recovery, external links
    proxy.rs        fixed JSON endpoint proxy
    complete.rs     streaming completion, SSE parser, checkpoints, cancellation
    host.rs         UiHostConfig, UiHost, UiHostInfo and router assembly
  tests/
    host.rs         loopback integration tests with a mock inference server
```

## Public Interfaces

```rust
pub struct UiHostConfig {
    pub paths: Option<OxidePaths>,
    pub server_url: Option<String>,
    pub port: Option<u16>,
}

pub struct UiHostInfo {
    pub url: String,      // bootstrap URL including ?token=...
    pub token: String,    // per-launch auth token
    pub port: u16,
}

pub struct UiHost;

impl UiHost {
    pub async fn start(config: UiHostConfig) -> Result<UiHostInfo, UiError>;
}

impl UiHostInfo {
    pub fn local_url(&self) -> &str;                  // clean URL without token
    pub fn open_browser(&self) -> Result<(), UiError>;
    pub async fn shutdown(self);                      // graceful listener stop
}
```

`UiHostConfig::default()` uses discovered `OxidePaths`, runtime discovery or the default server URL, and port `0`. `server_url` must be a plain `http` base URL without credentials, query, or fragment. `UiHostInfo` sends the shutdown signal on drop when not explicitly shut down.

Other public exports:

- `palette::{Palette, Rgb, PALETTE, BACKGROUND, SURFACE, RAISED, BORDER, SELECTION, TEXT, MUTED, ACCENT, SUCCESS, WARNING, DANGER, REASONING, CSS_TOKENS, AA_NORMAL}`. `Rgb::{hex, css_hex, relative_luminance, contrast_ratio}` lets TUI and tests share the same tokens.
- `UiError`.
- `MAX_BODY_BYTES` (4 MiB), `COOKIE_NAME` (`oxide_ui`), `CONTENT_SECURITY_POLICY`, `REASONING_LEVELS`.
- `DEFAULT_SERVER_URL`, `discover_runtime_url`, `normalize_server_url`, `resolve_server_url`.

Example:

```rust
use oxide_ui::{UiHost, UiHostConfig};

let info = UiHost::start(UiHostConfig::default()).await?;
info.open_browser()?;
// Keep the process alive, then stop cleanly:
info.shutdown().await;
```

## HTTP Surface

All routes require authentication after bootstrap. The browser opens `UiHostInfo.url` (`/?token=...`), receives the `HttpOnly; SameSite=Strict; Path=/` cookie `oxide_ui`, and the page removes the query token with `history.replaceState`. Programmatic clients may send `Authorization: Bearer <token>` or `X-Oxide-Token: <token>`. `/auth?token=...` redirects to `/` while setting the same cookie. `Host` must name loopback (`127.0.0.1`, `localhost`, or `[::1]`) with the bound port. Mutating requests require an `Origin` equal to `http://127.0.0.1:<port>` or `http://localhost:<port>`; any provided `Origin` must match. OPTIONS preflight reflects only the exact origin and never emits a wildcard.

### Static routes

- `GET /` and `GET /index.html`: embedded application document.
- `GET /app.js`, `GET /markdown.js`, `GET /styles.css`: embedded assets with explicit MIME types.
- `GET /auth`: bootstrap redirect.
- Unknown paths return 404; traversal-shaped paths never reach a file lookup.

### Chat routes

- `GET /api/chats`: `{ "chats": [ChatSummary], "warnings": [ChatWarning] }` recent-first.
- `POST /api/chats`: creates a chat; optional body `{ "model": "...", "content": "..." }`; returns `201` with `Chat`.
- `GET /api/chats/{id}`: returns `Chat` or `404`.
- `PUT /api/chats/{id}`: optimistic save of `Chat`; returns updated `Chat`, or `409` with `{ "error": ..., "expected": n, "current_revision": m, "current": Chat }` on conflict.
- `DELETE /api/chats/{id}`: returns `204` or `404`.
- `POST /api/chats/{id}/interrupt`: cancels an active completion and converts streaming messages to interrupted; returns `Chat`.
- `POST /api/chats/recover`: recovers all stale streaming messages; returns `{ "chats": [...], "messages_interrupted": n, "warnings": [...] }`.

Chat ids must be 1 to 128 ASCII letters, digits, `-`, or `_`. Startup runs store recovery, and recent chat listings include warnings for skipped corrupt files.

### Settings routes

- `GET /api/settings`: loads `Settings` from `OxidePaths.settings`.
- `PUT /api/settings`: validates `reasoning` (`off`, `low`, `medium`, `high`), normalizes, saves, and returns `Settings`.

### Inference proxy routes

- `GET /api/meta` -> `GET /oxide/v1/meta`
- `GET /api/models` -> `GET /oxide/v1/models`
- `GET /api/usage` -> `GET /oxide/v1/usage`
- `POST /api/models/load` -> `POST /oxide/v1/models/load`
- `POST /api/complete`: streaming completion with optional chat persistence.

The proxy builds every upstream URL from the configured base and a fixed path. It forwards no client headers, cookies, or tokens upstream, disables redirects and proxies, and caps request bodies at 4 MiB.

### Completion route

`POST /api/complete` accepts:

```json
{
  "chat_id": "optional existing chat id",
  "content": "user message",
  "model": "optional model id",
  "reasoning": "off | low | medium | high",
  "max_tokens": 2048,
  "temperature": 0.7,
  "top_p": 0.95,
  "settings": { "model": "...", "reasoning": "high", "max_tokens": 2048, "temperature": 0.7, "top_p": 0.95 },
  "stateless": false,
  "messages": [{ "role": "user", "content": "optional stateless history" }]
}
```

- With `chat_id`, the user message is saved through `ChatStore::append_user_message` before submission, the assistant message is created with `begin_assistant`, and the chat history is sent upstream.
- Without `chat_id` and with persistence enabled, a chat is created lazily with `create_with_user`; the resolved `chat_id`, assistant `message_id`, and user message id are returned in `start` SSE data and `X-Oxide-Chat-Id`, `X-Oxide-Message-Id`, and `X-Oxide-User-Message-Id` response headers.
- With `stateless: true` or `persist: false`, no chat store files are touched. The body must not include `chat_id`; `messages` or `content` supplies the conversation.
- The upstream request body always uses `stream: true` and a validated `reasoning_effort` field.
- Upstream SSE events `reasoning`, `content`, `usage`, and `done` are forwarded incrementally. Pending deltas are checkpointed every 250 ms or 20 chunks using `append_assistant_delta`.
- On `done`, remaining deltas are flushed and the assistant message completes with parsed usage. On upstream error, the assistant is marked `error` and the response keeps the upstream status with a JSON error and persisted chat headers. On cancel, interrupt, or client disconnect, partial deltas are flushed and the assistant is marked `interrupted`.
- Only one active persisted completion per chat is allowed; a second request returns `409`.

### External links

`POST /api/open-external` accepts `{ "url": "..." }`. Only absolute `http` and `https` URLs with valid hosts and no credentials, whitespace, or control characters are accepted. The host launches the macOS `open` command with the URL as a direct argument and no shell. The web UI intercepts transcript link clicks and routes them through this endpoint so navigation stays inside the local UI.

## Design System

The palette tokens are exact and shared between `styles.css` (`:root` custom properties) and `palette.rs`:

| Token | Value |
| --- | --- |
| background | `#15171A` |
| surface | `#1C1F23` |
| raised | `#24282D` |
| border | `#343A41` |
| selection | `#2E3A48` |
| text | `#E6E8EB` |
| muted | `#99A1AB` |
| accent | `#7FA8D9` |
| success | `#7FB58B` |
| warning | `#D6A35C` |
| danger | `#D97C7C` |
| reasoning | `#B39BCB` |

`palette.rs` includes luminance and contrast helpers plus tests asserting WCAG AA contrast for text, muted, accent, and reasoning on background, surface, and raised surfaces, and for text and accent on selection.

## Web Interface

`assets/index.html`, `assets/app.js`, and `assets/markdown.js` implement the shared UI:

- Sessions sidebar sorted recent-to-old with selection, continuation, delete, skipped-file warnings, and lazy chat creation. `New Chat` and the exact trimmed `/new` command reset to a new unsaved chat without calling the API.
- Model selector with loading, busy, pinned, unavailable, and ready states driven by `/api/models` and `/api/models/load`. Reasoning selector disabled when the active model does not report reasoning support.
- Composer with Enter to send, Shift-Enter for a newline, IME composition guards (`compositionstart`, `compositionend`, `isComposing`, keyCode 229), disabled sending during generation, and a Stop button that aborts the fetch and calls the interrupt route.
- Streaming reasoning in a collapsible `<details>` block separate from Markdown content; message headers show Streaming, Interrupted, and Error labels plus error details.
- Sanitized Markdown in `markdown.js`: all text is escaped before markup is emitted, raw HTML is never trusted, fenced code blocks include copy buttons, and links are restricted to absolute `http` and `https` URLs validated by `URL`.
- Incremental rendering: streaming updates modify only the active assistant element through `requestAnimationFrame`-throttled in-place updates, never rebuilding the transcript per token.
- Long chat windowing: transcripts over 40 messages mount a 24-message tail window with a "Show earlier messages" control and `content-visibility` hints.
- Auto-scroll while streaming until the user scrolls away, with a "Jump to latest" control when detached.
- Header connection state covering startup, model loading, server lost, reconnecting, reconnected, and auth failure. Drafts are restored and history is kept on context-limit, template, and upstream errors.
- Usage panel with PP, TTFT, TG, RAM, token counts, and request totals, updated by stream usage events and 2 second `/api/usage` polling.
- Responsive layout for narrow widths, keyboard focus styles, ARIA labels/roles/live regions, and `prefers-reduced-motion` handling. No external fonts, CDNs, remote images, inline scripts, or inline styles are used. No auth token is stored in web storage.

## Security Model

- Every response gets `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'`.
- Every response gets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, and same-origin opener/resource policies.
- Tokens are compared without early exit over content, set as `HttpOnly; SameSite=Strict` cookies, accepted through bearer/header auth, and never forwarded upstream.
- Host and Origin checks reject non-loopback hosts, wrong ports, missing Origin on mutations, duplicate Origin headers, and foreign origins.
- Request bodies are limited to 4 MiB by middleware and `DefaultBodyLimit`.
- Chat ids and static paths are validated strictly; no arbitrary filesystem path or upstream URL is accepted from a request.

## Testing

Run:

```sh
cargo test -p oxide-ui
cargo clippy -p oxide-ui --all-targets -- -D warnings
node crates/oxide-ui/tests/markdown.mjs  # optional static sanitizer checks when Node is installed
```

`node crates/oxide-ui/tests/markdown.mjs` exercises hostile Markdown payloads against the real module. `tests/host.rs` starts real loopback hosts against an in-process mock inference server and covers:

- Missing and wrong token rejection, bearer auth, cookie bootstrap, `/auth` redirect, and `Set-Cookie` attributes.
- Host and Origin validation, missing Origin rejection, duplicate origin handling, and restricted preflight responses.
- CSP and security headers, cache headers, explicit asset routes, unknown paths, and traversal rejection.
- Chat CRUD, strict id rejection, PUT revision conflicts with current document, interrupt, recovery, startup recovery, and settings roundtrip/validation.
- Body limit enforcement (413).
- Proxy endpoint allowlist, upstream response passthrough, and no token/cookie/Origin leakage upstream.
- Runtime file discovery when no server URL is configured.
- Incremental SSE forwarding, chat checkpoint/persistence, usage mapping, existing chat continuation, stateless completion, upstream error state, and client disconnect marking partial replies interrupted.

Unit tests cover palette values and WCAG AA contrast, asset presence, no inline script/style, no remote URLs, CSS token exactness, SSE parser edge cases, URL normalization, runtime discovery, chat id rules, external URL validation, and auth helper logic.

## Invariants and Constraints

- `unsafe_code` is denied.
- The UI listener binds only `127.0.0.1`; the browser never loads remote assets.
- `oxide-ui` is the only writer of its chat and settings files through `oxide-chats`; `/oxide/v1/complete` stays stateless on the server.
- Mutating browser requests require the exact local Origin; CORS never uses a wildcard.
- Chat saves use optimistic revisions and report 409 conflicts instead of overwriting newer data.
- Streaming checkpoints are throttled, flushed before completion/interruption, and persist partial output before marking interrupted.
- The web UI keeps no auth token in localStorage or sessionStorage.
- Palette tokens and CSS custom properties must stay identical; tests enforce both.

## Consumers and Scope

- `oxide web` builds `UiHostConfig` (including optional `api_key`), calls `UiHost::start`, optionally calls `UiHostInfo::open_browser`, waits for exit, and calls `shutdown`. `oxide gui` starts the same host in-process.
- The Tauri shell can embed the same `UiHost` and load `UiHostInfo.url` in its window.
- The TUI mirrors the shared palette as Ratatui colors without depending on web assets.
- `oxide web`, TUI rendering, and Tauri windowing live in the single `oxide` binary crate; the UI host forwards an optional API key to the inference server and the browser offers the six reasoning levels (`none`, `low`, `medium`, `high`, `xhigh`, `max`) using server-advertised defaults.
