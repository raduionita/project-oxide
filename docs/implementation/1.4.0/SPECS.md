# 1.4.0 - Agent terminal (opencode/pi-class TUI)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

turn `oxide-tui` from a metrics dashboard into the primary agent interface: a keyboard-first terminal that holds a long coding session, streams reasoning and answers, runs tools with explicit approval, manages context, and exposes memory/thermal/spec state without leaving the screen.

## Why a whole minor

`0.6.0` proved the render budget and the dashboard, not the interaction model. An agent terminal needs a typed session protocol, persistent/resumable transcripts, tool approval and diffs, file references, prompt queueing and steering, and a layout that stays readable at 20k+ tokens. Those are product surfaces, not a patch to the dashboard.

## Builds on

`0.5.0` speculation and cancellation, `0.6.0` TUI/GUI IPC, `0.7.0` governor and lease accounting, `1.0.0` memory plan, and `1.1.0` expert-streaming metrics.
