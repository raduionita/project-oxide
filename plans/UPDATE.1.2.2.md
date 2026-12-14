# Update 1.2.2 - Hyper-connection fusions for Flash-Next

**Status:** planned, part of the 1.2.x line.

## Specs

**Goal.** Fuse the 4-stream hyper-connection path so the four streams stop round-tripping through separate elementwise kernels.

## Decisions

None recorded separately.

## Tasks

- [ ] Fuse the 4-stream hyper-connection path.
- [ ] Match the unfused path bitwise where claimed.
- [ ] Report speed and accept rate against 1.2.0.

## Validation

- [ ] The fused path matches the unfused path bitwise where claimed.
- [ ] Speed reported against 1.2.0, not gated.
