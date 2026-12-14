# Update 1.4.0 - Agent terminal

**Status:** planned, backlog behind the model work.

## Specs

**Goal.** Turn `oxide-tui` from a metrics dashboard into the primary agent interface: a keyboard-first terminal that holds a long coding session, streams reasoning and answers, runs tools with explicit approval, manages context, and shows memory, thermal and speculative state without leaving the screen.

**Why a whole minor.** 0.6.0 proved the render budget and the dashboard, not the interaction model. An agent terminal needs a typed session protocol, persistent and resumable transcripts, tool approval and diffs, file references, prompt queueing and steering, and a layout that stays readable at 20k+ tokens. Those are product surfaces, not a patch to the dashboard.

**Builds on.** 0.5.0 speculation and cancellation, 0.6.0 TUI/GUI IPC, 0.7.0 governor and lease accounting, 1.0.0 memory plan and 1.1.0 expert-streaming metrics.

## Decisions

None recorded separately.

## Tasks

1. **Session protocol and shell.** Typed `Command`/`Event` for prompt, stream delta, reasoning delta, tool proposal and result, approval, cancel, model or context change and save/resume, shared with the GUI where possible. Append-only session log with exact replay and resume; terminal state is never the source of truth. One process owns the engine and the TUI cannot bypass approval or cancellation. Headless snapshot tests drive the protocol without a real terminal.
2. **Conversation surface.** Streaming markdown and code with syntax highlighting, diffs and tool-output blocks; wrapping computed once on append. Collapsible reasoning, tool calls and long outputs, with drawing kept to the viewport. `@path` file references, slash commands, prompt history, multi-line editor, clipboard copy and export. Token and context meter, model picker, context stops, and memory/thermal/spec panes as secondary views.
3. **Agent workflow.** Tool proposal, then diff or preview, then explicit approve or reject, as a protocol event rather than a keybinding side effect. Prompt queue and mid-run steering; cancellation stays cooperative and exact. Context compaction with a visible summary and rollback; session resume across restarts. Fork or rewind at any user turn, restoring the exact prior context. Completion and approval notifications, optional bell or desktop alert, no silent background writes.
4. **Workspace and accessibility.** A keymap covering every action with a discoverable help overlay, configurable theme and reduced motion. Multi-session tabs or panes with independent scroll and model/context state. Screen-reader-friendly plain mode and `--no-color`; model output cannot inject control bytes. Export transcript as markdown or JSON; sessions stored under `~/.oxide/sessions`.
5. **Performance and parity.** Measure 20k and 128k sessions at 30 tok/s, approval dialogs and resize storms. Keep frame cost O(viewport) and memory bounded by the session log and configured history. Re-run the 0.6.0 frame gate and add terminal gates to CI. Document the keymap and session format.

## Validation

Step gates:

- A recorded session replays exactly; cancel leaves a consistent transcript; malformed events are rejected, not rendered.
- 60 fps and under 1% of one core at a 20k-token session; no dropped keystrokes under load; every pane usable at 80x24.
- Approval cannot be bypassed by any command path; steering and cancel preserve a valid transcript; compaction is reversible; resume restores the same visible state.
- Every action reachable without a mouse; plain mode renders the full conversation; export round-trips.

Exit gates:

- [ ] 60 fps and under 1% of one core at 20k tokens on the release binary.
- [ ] Approval, cancel, steering and session-resume tests green.
- [ ] No regression in CLI, GUI IPC or any model path.
- [ ] `cargo xtask ci` green.
