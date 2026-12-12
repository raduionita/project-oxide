# 1.4.0 - Agent terminal (opencode/pi-class TUI)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 - Session protocol and shell

- [ ] Typed `Command`/`Event` for prompt, stream delta, reasoning delta, tool proposal/result, approval, cancel, model/context change and session save/resume; share the contract with the GUI where possible
- [ ] Append-only session log with exact replay and resume; terminal state is never the source of truth
- [ ] One process owns the engine; the TUI is a client that cannot bypass approval or cancellation
- [ ] Headless snapshot tests drive the protocol without a real terminal

## Step 2 - Conversation surface

- [ ] Streaming markdown and code with syntax highlighting, diffs and tool-output blocks; wrapping computed once on append
- [ ] Collapsible reasoning, tool calls and long outputs; drawing remains viewport-only
- [ ] File references (`@path`), slash commands, prompt history, multi-line editor, clipboard copy and export
- [ ] Token/context meter, model picker, context stops, and memory/thermal/spec panes as secondary views

## Step 3 - Agent workflow

- [ ] Tool proposal → diff/preview → explicit approve/reject; approval is a protocol event, not a keybinding side effect
- [ ] Prompt queue and mid-run steering; cancellation stays cooperative and exact
- [ ] Context compaction with a visible summary and rollback; session resume across restarts
- [ ] Branch or fork a session at any user turn; rewind restores the exact prior context
- [ ] Completion/approval notifications, optional bell/desktop alert; no silent background writes

## Step 4 - Workspace and accessibility

- [ ] Keyboard map for every action, discoverable help overlay, configurable theme and reduced motion
- [ ] Multi-session tabs/panes with independent scroll and model/context state
- [ ] Screen-reader-friendly plain mode and `--no-color`; model output cannot inject control bytes
- [ ] Export transcript as markdown/JSON; sessions stored under `~/.oxide/sessions`

## Step 5 - Performance and parity

- [ ] Measure 20k- and 128k-token sessions, streaming at 30 tok/s, approval dialogs and resize storms
- [ ] Keep frame cost O(viewport); memory bounded by the session log and configured history
- [ ] Re-run the `0.6.0` frame gate and add terminal-specific gates to CI
- [ ] Document the keymap and the session format
