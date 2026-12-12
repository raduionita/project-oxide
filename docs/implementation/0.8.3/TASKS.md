# 0.8.3 - Pre-1.0 base

**Status:** done | [Overview](../README.md) | [Specs](SPECS.md) | [Tasks](TASKS.md) | [Decisions](DECISIONS.md) | [Validation](VALIDATION.md)

## Steps

- [x] `GraphFlags` covers `hc_count`/`hc_lowrank`, partial rotary, MRoPE, output gate, MTP layers, the indexer, GDN head geometry and the PLE schedule (`qwen4_switches_are_in_the_key`); extended fields are skipped when absent so Qwen3 hashes stay stable
- [x] `ModelConfig` parses `vision_config`, `language_model_only` and `image_token_id`, unions top-level and nested `eos_token_id` arrays (`nested_text_config_keeps_both_stop_ids`), and exposes `eos_token_ids`, `is_multimodal` and `modality`
- [x] Vision and audio towers are classified before experts and excluded from census, estimate and pack (`vision_tensors_are_classified_before_experts`, `a_tight_cap_refuses_a_multimodal_checkpoint`)
- [x] `SlabReader` uses `pread` with bounds checks; `SlabIndex::load` no longer copies the payload twice, and `verify_with`, `read_tensor` and `read_expert` work from the file (`a_slab_written_to_disk_reads_back`)
- [x] `ReferenceModel` splits immutable weights (`Arc<Weights>`) from per-session caches and exposes `share()`; `oxide serve` loads once at startup and shares per request instead of rebuilding the checkpoint
- [x] `oxide serve` accepts a packed slab, takes stop tokens from the config, and `model pack` bundles `config.json` plus tokenizer files so a packed directory is self-contained
- [x] `MemoryLimits { max_process, max_metal }`, `EstimateInput.limits`, `LoadEstimate::refusal`, and `--max-memory`/`--max-metal` on `model plan` and `serve`; a cap that cannot hold the model refuses with the exact byte counts
- [x] `ChatTemplate::detect` reads `chat_template.jinja` first, then the `chat_template` string in `tokenizer_config.json`, classifies ChatML or Llama 3 by its markers, and `oxide serve` refuses a real checkpoint that ships neither instead of guessing (`the_qwen4_fixture_selects_chatml_from_its_jinja_file`)
- [x] `oxide run` and `oxide model generate` submit to the same slot engine as `oxide serve`; `model generate` keeps its raw id dump by reading `Event::Done.ids`, and `model conform` stays on `ReferenceModel` because it needs every row of logits
- [x] The model store mirrors `organization/model`: `model pack` defaults to `~/.oxide/models/qvonyx/<name>-oxide/`, and discovery reads one namespace level so `model list` reports `qvonyx/model`
- [x] `docs/qwen4-downloads.md` makes the multimodal 4-bit export the primary 1.0.0 source; its 2,271 text tensors are identical to the text-only export and the 333 vision tensors are excluded
- [x] `cargo xtask bench check` validates every matrix file in `tests/bench`, not only `0.3.0.json`
- [x] Workspace version is `0.8.3`; PLAN, CHANGELOG and the download manifest describe what 1.0.0 needs
