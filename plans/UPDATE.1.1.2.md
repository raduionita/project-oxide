# Update 1.1.2 - Speculative decode for the 27B path

**Status:** planned, part of the 1.1.x line.

## Specs

**Goal.** Run n-gram and MTP candidates over the 27B path with exact verification of every accepted token.

## Decisions

None recorded separately. Inherits the 0.5.0 contract: exact verification is the default and approximate verifiers must be named.

## Tasks

- [ ] N-gram and MTP candidates over the 27B path.
- [ ] Exact verification of every accepted token.
- [ ] Report accept rate and speed.

## Validation

- [ ] Every accepted token is verified.
- [ ] `--spec 0` matches 1.1.1 bitwise.
- [ ] Accept rate and speed reported, not gated.
