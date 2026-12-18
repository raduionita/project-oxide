# oxide-chats

## Purpose

`oxide-chats` owns frontend-side chat persistence and preferences for Oxide. Chats live as versioned JSON files under `~/.oxide/chats`, a derived `index.json` tracks recent-first summaries, and settings live in `~/.oxide/settings.json`. The crate is independent of the inference server and has no terminal, webview, or GPU dependencies.

## Responsibilities

- Define versioned `Chat`, `Message`, `Usage`, and `MessageState` schema types with JSON serialization.
- Create, load, save, update, delete, and list chats through `ChatStore`.
- Generate chat titles from the first user message.
- Write chat, index, and settings files atomically through a sibling temp file, `sync_all`, and rename.
- Serialize per-chat mutations with `<id>.lock` files and optimistic revision checks.
- Rebuild `index.json` when missing, corrupt, or stale while skipping corrupt and future chat files with warnings.
- Provide streaming checkpoints for user submissions and assistant replies, plus interrupted-message recovery on startup.
- Persist frontend preferences in `Settings` with tolerant loading.

## Architecture

`src/model.rs` defines the serializable chat schema, summaries, warnings, recovery report, assistant deltas, and title derivation. `src/store.rs` implements `ChatStore`, lock acquisition with stale lock reclamation, atomic scan and index refresh, transactional updates, and streaming helpers. `src/settings.rs` implements tolerant settings load and atomic save. `src/util.rs` holds time, identifier, and atomic write helpers. `src/error.rs` defines `ChatError`.

The store is a thin handle over a directory path. `ChatStore::default_store` resolves `OxidePaths::discover().chats`; `ChatStore::new(dir)` opens an explicit root for tests or alternate frontends. Settings use `Settings::load(path)` and `Settings::save(path)` for explicit paths plus `load_default` and `save_default` through `OxidePaths::discover().settings`.

## Directory Structure

```text
crates/oxide-chats/
  Cargo.toml
  README.md
  src/
    lib.rs        public exports and crate attributes
    error.rs      ChatError variants
    model.rs      schema types, title derivation, summaries, warnings
    settings.rs   Settings struct and default paths
    store.rs      ChatStore, indexing, locking, streaming helpers
    util.rs       timestamps, ids, atomic writes
  tests/
    common/mod.rs temp directory helper
    store.rs      storage, locking, conflict, recovery tests
    settings.rs   settings roundtrip and tolerant load tests
```

## Public Interfaces

- Model types: `Chat`, `Message`, `Role`, `Usage`, `MessageState`, `ChatSummary`, `ChatWarning`, `Recent`, `Recovery`, `AssistantDelta`.
- Constants and helpers: `CHAT_VERSION`, `NEW_CHAT_TITLE`, `DEFAULT_REASONING`, `derive_title`.
- Store: `ChatStore::{new, default_store, dir, create_chat, create_with_user, load, save, update, with_chat, delete, recent, list_recent, append_user_message, begin_assistant, set_assistant_checkpoint, append_assistant_delta, finish_assistant, complete_message, mark_interrupted, recover_interrupted, recover_all}`.
- Settings: `Settings::{load, save, default_path, load_default, save_default}` and `SETTINGS_VERSION`.
- Errors: `ChatError` with `NotFound`, `MessageNotFound`, `NotAssistant`, `InvalidId`, `UnsupportedVersion`, `Corrupt`, `Conflict`, `Locked`, `Io`, `Paths`, and `Json` variants.

## Core Concepts

### Versioned files

Each chat is `<chats-dir>/<id>.json` with `version: 1`. `Chat` carries `id`, `title`, timestamps in unix milliseconds, optional `model`, `reasoning`, `messages`, and a monotonic `revision`. Messages carry role, content, reasoning, model, reasoning effort, timestamps, optional `Usage`, `MessageState` (`complete`, `streaming`, `interrupted`, `error`), and optional error text. Chat ids are restricted to ASCII alphanumeric characters, `-`, and `_` to keep file paths safe.

### Optimistic revisions and conflicts

`ChatStore::save` locks the chat, inspects the existing file, and compares its revision to the caller revision. A missing file accepts revision zero and starts at revision one. A mismatch returns `ChatError::Conflict` with the current revision and a boxed copy of the current chat; the caller chat is left unchanged and the disk file is never overwritten.

### Transactional updates

`update` and `with_chat` acquire the chat lock, reload the latest file, run the callback, force the id and schema version, increment the revision, refresh `updated_at`, write atomically, and invalidate the index. `with_chat` also returns the callback result.

### Locking

Each chat uses `<id>.lock` created with `create_new` and removed on drop. Contention retries for a bounded time (400 attempts at 5 ms) before returning `ChatError::Locked`. A lock whose modification time is at least 60 seconds old is treated as stale and removed. Concurrent updates therefore serialize, while concurrent saves based on the same revision let exactly one writer win.

### Atomic writes

All persistence writes serialize first, then create a hidden sibling `.tmp-<pid>-<counter>`, write all bytes, call `sync_all`, and rename over the target. Failed writes clean up the temp file. Scans ignore hidden names, `index.json`, `.lock` files, and `.tmp-` names.

### Recent index and warnings

`recent` always scans chat files so listing correctness does not depend on index freshness. Entries sort by `updated_at` descending then `id` descending. The scan skips corrupt JSON, files whose embedded id does not match the file name, and unsupported/future versions, returning a `ChatWarning` for each skipped file. `recent` returns `Recent { chats, warnings }` and rebuilds `index.json` when it is missing, corrupt, or differs from the scan. `list_recent` returns only the summaries.

### Titles

`derive_title` trims and collapses whitespace, caps at 60 Unicode scalar values, and falls back to `New chat` when empty. `create_with_user` and the first `append_user_message` assign the derived title; later user messages do not rename the chat.

### Streaming lifecycle

1. `create_with_user` or `append_user_message` saves the user turn before submission.
2. `begin_assistant` appends an assistant message in `MessageState::Streaming` and saves a checkpoint.
3. `append_assistant_delta(chat_id, message_id, AssistantDelta)` appends reasoning/content and persists each delta; `set_assistant_checkpoint` writes a full content and reasoning snapshot.
4. `finish_assistant` or `complete_message` records usage and final state.
5. `mark_interrupted` flips one streaming assistant message to `Interrupted`. `recover_interrupted(id)` converts all streaming messages in one chat, and `recover_all` walks valid chats on startup and returns a `Recovery` report with skipped-file warnings. Calls are idempotent when nothing is streaming.

### Settings

`Settings` stores `version`, `last_model`, `reasoning` (default `high`), `last_server_url`, and optional window fields (`window_width`, `window_height`, `window_maximized`). `load` returns defaults for missing, corrupt, or non-current-version files and normalizes empty reasoning. `save` normalizes the version and reasoning and writes atomically.

## Testing

`tests/store.rs` covers title derivation, create/append/delete, id validation, optimistic conflicts, concurrent save winners, serialized concurrent updates, stale lock reclamation, corrupt and future-file warnings, recent ordering with index rebuild, streaming checkpoints, interruption, and full recovery. `tests/settings.rs` covers settings roundtrip, atomic save cleanup, missing/corrupt/future defaults, and sparse JSON tolerance.

## Invariants and Constraints

- `unsafe_code` is denied.
- Chat file format version is 1; future versions are never parsed as current data.
- Saves never overwrite a file whose revision differs from the caller revision.
- Temp files and lock files are ignored by listing and index logic.
- Every successful `save`, `with_chat`, `update`, or mutating streaming helper advances the revision and `updated_at`.
- Chat edits are scoped by per-chat lock files with stale lock cleanup.
- `index.json` is derived state and can always be rebuilt from chat files.
- Settings loading never fails; corrupt or future files fall back to defaults.

## Consumers

- TUI and web UI hosts use `ChatStore` for session listing, transcript loading, streaming checkpoints, cancellation, and startup recovery.
- Shared UI hosts serve settings routes through `Settings`.
- `oxide-client` and `oxide-gui` rely on `oxide-chats` only indirectly through the frontend hosts; the inference server and client never read chat files.
