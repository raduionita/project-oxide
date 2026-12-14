# Update 1.2.3 - 64 GB resident arm for Flash-Next

**Status:** planned, part of the 1.2.x line.

## Specs

**Goal.** A resident Flash-Next arm for 64 GB machines with its own plan and fit verdict, beside the streamed 32 GB path.

## Decisions

None recorded separately.

## Tasks

- [ ] Build the 64 GB resident arm with its own plan and fit verdict.
- [ ] Add floors and bench rows for the arm.
- [ ] Report tok/s and RSS.

## Validation

- [ ] `model plan` shows the 64 GB arm fits before load.
- [ ] Floors and bench rows committed.
- [ ] No speed gate for this path; the Qwen4 gates in [1.0.6](UPDATE.1.0.6.md) are unaffected.
