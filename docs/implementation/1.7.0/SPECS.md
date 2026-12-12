# 1.7.0 - Future models and architecture expansion

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

Every new **architecture** gets its own `1.x.x` release starting at `1.7.x` (`1.3.x` is optimization, `1.4.x` the agent terminal, `1.5.x` adapters, `1.6.x` decision models), shaped as `## Release 1.x.x - <name>` with `### Update 1.x.0` and its patch updates below. Every new **variant** (fine-tune, quant, re-upload) is an `Update` patch in its parent release and is handled by fingerprint + quant dispatch.
