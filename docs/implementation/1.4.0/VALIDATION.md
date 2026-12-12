# 1.4.0 - Agent terminal (opencode/pi-class TUI)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Step 1 gate

a recorded session replays exactly; cancel leaves a consistent transcript; malformed events are rejected, not rendered.

## Step 2 gate

60 fps and under 1% of one core at a 20k-token session; no dropped keystrokes under load; every pane remains usable at 80x24.

## Step 3 gate

approval cannot be bypassed by any command path; steering and cancel preserve a valid transcript; compaction is reversible; resume restores the same visible state.

## Step 4 gate

every action is reachable without a mouse; plain mode renders the full conversation; export round-trips.

## Exit gates

- [ ] 60 fps and under 1% CPU at 20k tokens on the release binary
- [ ] Approval, cancel, steering and session-resume tests green
- [ ] No regression in CLI, GUI IPC or any model path
- [ ] `cargo xtask ci` green
