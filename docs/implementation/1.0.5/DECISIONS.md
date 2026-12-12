# 1.0.5 - DFlash2 implementation + compatibility

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Risks

- Tap identity is inferred from the SGLang stage capture. The acceptance floor is the backstop: a wrong tap lands near AL 1.
- The lattice edge term is weak on prose: measured AL 1.71 against 1.50 for a unary-only walk, so it stays, but the head quality gap is the real limiter and the speed work moves to 1.0.6.
- If block verify slips, the update still ships a correct, measurable draft and the speed gate moves to `1.0.6`.
