# Update 1.1.1 - MTP wiring for the 27B path

**Status:** planned, part of the 1.1.x line.

## Specs

**Goal.** Wire the 27B checkpoint's MTP head into the speculative path at depths 1 to 3, with exact verification and `--spec 0` identical to 1.1.0.

## Decisions

None recorded separately. Inherits 1.0.2's MTP contract: per-tensor head load, typed config, off by default, every accepted token verified.

## Tasks

- [ ] Wire MTP depth 1-3 for the 27B path.
- [ ] Run the exactness and quality checks for the MTP arm.
- [ ] `--spec 0` matches 1.1.0 bitwise.

## Validation

- [ ] `--spec 0` matches 1.1.0 bitwise.
- [ ] The MTP arm passes its exactness and quality checks.
- [ ] Accept rate and speed reported, not gated.
