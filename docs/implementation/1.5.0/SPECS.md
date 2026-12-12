# 1.5.0 - Adapters (LoRA)

**Status:** planned | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Purpose

run one base checkpoint with many small task adapters, selected per request, without copying the base weights and without breaking the 32 GB floor. This is a capability update: it changes how every resident path is executed. Training is out of scope - Oxide serves adapters, it does not fit them.

## Prerequisite

`1.0.0`–`1.2.0` correct and `1.3.0` tagged, so the baseline exists before execution changes. It does not depend on `1.4.0` and may start as soon as the baseline is frozen.

## Builds on

the `1.0.0` memory contract, GDN kernels and expert streaming, the `1.1.0` dense path and `1.2.0` sparse attention. Because it postdates the baseline, it must first prove the adapter-free path is unchanged.

## Formats covered

PEFT LoRA and rsLoRA (`adapter_config.json` + `adapter_model.safetensors`) and MLX LoRA (`adapter_config.json` + `adapters.safetensors`). DoRA, LoHa, LoCon, DyLoRA, QALoRA and multi-adapter stacking are refused with a typed verdict in this update.

## Module placement

parsing in `oxide-io::adapter`, rank-update kernels in `oxide-ops`, `AdapterStore` and selection in `oxide-engine::adapter`, CLI verbs in `oxide-cli`, request field in `oxide-serve`. No new crate.
