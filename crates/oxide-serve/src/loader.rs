//! Model loading shared by startup and live model switching.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use oxide_engine::qwen4::Qwen4Weights;
use oxide_engine::stats::RunLog;
use oxide_engine::{EngineError, Registry, RegistryKey};
use oxide_io::{ModelConfig, ModelFingerprint, Tokenizer};
use oxide_models::ReferenceConfig;

use crate::engine::{Decoder, Encoder, EngineConfig, SharedModel};
use crate::http::ChatTemplate;
use crate::reasoning::ReasoningLevel;

/// What to load and how.
#[derive(Clone)]
pub struct LoadRequest {
    /// Checkpoint directory or a single shard.
    pub path: PathBuf,
    /// Concurrent slots.
    pub capacity: usize,
    /// Requested context cap.
    pub max_context: usize,
    /// Sampling seed.
    pub seed: u64,
    /// Allow the generic reference path.
    pub allow_reference_fallback: bool,
    /// Optional draft checkpoint, pins the loaded model.
    pub draft: Option<PathBuf>,
    /// Optional `LoRA` adapter directory, pins the loaded model.
    pub lora: Option<PathBuf>,
    /// Optional append-only run log.
    pub run_log: Option<Arc<RunLog>>,
}

impl std::fmt::Debug for LoadRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadRequest")
            .field("path", &self.path)
            .field("capacity", &self.capacity)
            .field("max_context", &self.max_context)
            .field("draft", &self.draft)
            .field("lora", &self.lora)
            .finish_non_exhaustive()
    }
}

/// A fully loaded engine configuration ready to start serving.
pub struct LoadedModel {
    /// Engine actor settings.
    pub engine: EngineConfig,
    /// Text to token encoder used by the prompt templates.
    pub encode: Encoder,
    /// Decoder used for templates and prompt inspection.
    pub decode: Decoder,
    /// Display model name.
    pub model_name: String,
    /// Prompt template.
    pub chat_template: ChatTemplate,
    /// Whether the generic reference weights are in use.
    pub reference: bool,
    /// Effective context limit.
    pub context: usize,
    /// Whether the checkpoint supports reasoning effort.
    pub reasoning_supported: bool,
    /// Model reasoning default, or `none` when unsupported.
    pub reasoning_default: ReasoningLevel,
    /// Draft checkpoint that pinned this model.
    pub draft: Option<PathBuf>,
    /// `LoRA` adapter that pinned this model.
    pub lora: Option<PathBuf>,
    /// Checkpoint directory.
    pub dir: PathBuf,
}

impl std::fmt::Debug for LoadedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModel")
            .field("engine", &self.engine)
            .field("model_name", &self.model_name)
            .field("chat_template", &self.chat_template)
            .field("reference", &self.reference)
            .field("context", &self.context)
            .field("draft", &self.draft)
            .field("lora", &self.lora)
            .finish_non_exhaustive()
    }
}

/// Why a model could not be selected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoadError {
    /// The code path refused the checkpoint.
    #[error("no code path for `{arch}`: {detail}")]
    Unsupported {
        /// Model architecture.
        arch: String,
        /// Selection mismatch summary.
        detail: String,
    },
    /// The checkpoint is structurally unusable for this loader.
    #[error("{0}")]
    Invalid(String),
    /// An adapter or draft checkpoint was rejected.
    #[error("{0}")]
    Adapter(String),
    /// The engine reported an error.
    #[error("{0}")]
    Engine(String),
}

impl From<EngineError> for LoadError {
    fn from(error: EngineError) -> Self {
        Self::Engine(error.to_string())
    }
}

/// Directory holding a checkpoint when `path` names a shard.
#[must_use]
pub fn model_dir(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().unwrap_or(Path::new(".")).to_path_buf()
    }
}

fn is_gguf_path(path: &Path) -> bool {
    oxide_io::is_gguf_path(path)
}

fn load_gguf_model(request: &LoadRequest) -> Result<LoadedModel, LoadError> {
    let path = &request.path;
    if request.lora.is_some() {
        return Err(LoadError::Adapter(
            "LoRA adapters currently require an MLX checkpoint".into(),
        ));
    }
    if request.draft.is_some() {
        return Err(LoadError::Adapter(
            "GGUF targets do not use the GPU draft path yet".into(),
        ));
    }
    let file =
        oxide_io::GgufFile::open(path).map_err(|error| LoadError::Invalid(error.to_string()))?;
    let config = oxide_engine::qwen4::Qwen4Config::from_gguf(&file).map_err(|error| {
        LoadError::Unsupported {
            arch: file
                .string("general.architecture")
                .unwrap_or("unknown")
                .to_string(),
            detail: error.to_string(),
        }
    })?;
    let tokenizer = if file.metadata("tokenizer.ggml.tokens").is_some() {
        Some(
            oxide_io::Tokenizer::from_gguf(&file)
                .map_err(|error| LoadError::Invalid(format!("GGUF tokenizer: {error}")))?,
        )
    } else {
        oxide_io::Tokenizer::from_dir(&model_dir(path)).ok()
    };
    let (reasoning_open_token, reasoning_close_token) =
        tokenizer.as_ref().map_or((None, None), reasoning_markers);
    let encode: Encoder = match &tokenizer {
        Some(tokenizer) => {
            let tokenizer = tokenizer.clone();
            Arc::new(move |text: &str| tokenizer.encode(text).unwrap_or_default())
        }
        None => Arc::new(|text: &str| text.bytes().map(u32::from).collect()),
    };
    let decode: Decoder = match tokenizer {
        Some(tokenizer) => Arc::new(move |ids: &[u32]| {
            tokenizer
                .decode_skip_special(ids)
                .unwrap_or_else(|_| tokenizer.decode_lossy(ids))
        }),
        None => Arc::new(|ids: &[u32]| ids.iter().map(u32::to_string).collect()),
    };
    let context = request.max_context.min(config.max_context);
    let mut stop_tokens = vec![config.eos];
    if let Some(id) = file.uint("tokenizer.ggml.eos_token_id") {
        let id = id as u32;
        if !stop_tokens.contains(&id) {
            stop_tokens.push(id);
        }
    }
    let weights = oxide_engine::qwen4::Qwen4Weights::load_gguf(path)
        .map_err(|error| LoadError::Engine(error.to_string()))?;
    let weights = Arc::new(weights);
    let template = file
        .string("tokenizer.chat_template")
        .and_then(ChatTemplate::from_source)
        .or_else(|| ChatTemplate::detect(&model_dir(path)).map(|(template, _)| template))
        .unwrap_or(ChatTemplate::Qwen);
    let reasoning_supported = template == ChatTemplate::Qwen
        || reasoning_open_token.is_some()
        || reasoning_close_token.is_some();
    let name = format!(
        "{}/qwen4",
        path.file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("model")
    );
    let engine = EngineConfig {
        capacity: request.capacity,
        max_context: context,
        seed: request.seed,
        model: ReferenceConfig::tiny(),
        checkpoint: Some(model_dir(path)),
        slab: None,
        stop_tokens,
        decode: Arc::clone(&decode),
        path: "qwen4-gguf".to_string(),
        model_name: name.clone(),
        run_log: request.run_log.clone(),
        shared: Some(SharedModel::Qwen4(weights)),
        reasoning_open_token,
        reasoning_close_token,
        ..EngineConfig::default()
    };
    Ok(LoadedModel {
        engine,
        encode,
        decode,
        model_name: name,
        chat_template: template,
        reference: false,
        context,
        reasoning_supported,
        reasoning_default: detect_reasoning_default(&model_dir(path), reasoning_supported),
        draft: None,
        lora: None,
        dir: model_dir(path),
    })
}

/// Loads a checkpoint, its tokenizer, template, and optional adapters.
///
/// # Errors
/// Returns [`LoadError`] when the model is unsupported, malformed, or an adapter is invalid.
pub fn load_model(request: &LoadRequest) -> Result<LoadedModel, LoadError> {
    let path = &request.path;
    if !path.exists() {
        return Err(LoadError::Invalid(format!(
            "model path {} does not exist",
            path.display()
        )));
    }
    if is_gguf_path(path) {
        return load_gguf_model(request);
    }
    let dir = model_dir(path);
    let fingerprint =
        ModelFingerprint::from_path(path).map_err(|error| LoadError::Invalid(error.to_string()))?;
    let report = code_path_report(&fingerprint, request.allow_reference_fallback);
    if report.is_refused() {
        return Err(LoadError::Unsupported {
            arch: fingerprint.arch.clone(),
            detail: fingerprint.summary(),
        });
    }
    let Some(id) = report.chosen_id() else {
        return Err(LoadError::Invalid("selection produced no code path".into()));
    };
    if id != "reference/dense-attention/any@any/v1"
        && id != "moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1"
    {
        return Err(LoadError::Invalid(format!(
            "code path `{id}` is registered but not implemented yet"
        )));
    }
    let model_config = ModelConfig::from_dir(&dir).ok();
    let is_qwen4 = model_config
        .as_ref()
        .is_some_and(|model| model.model_type.contains("qwen4"));
    let tokenizer = Tokenizer::from_dir(&dir).ok();
    let (reasoning_open_token, reasoning_close_token) =
        tokenizer.as_ref().map_or((None, None), reasoning_markers);
    let real = model_config
        .as_ref()
        .is_some_and(|model| model.quantization.is_some());
    let slab = if path.extension().is_some_and(|ext| ext == "slab") {
        Some(path.clone())
    } else {
        let candidate = dir.join("model.slab");
        candidate.is_file().then_some(candidate)
    };
    if is_qwen4 && slab.is_some() {
        return Err(LoadError::Invalid(
            "Qwen4 slab loading is not implemented".into(),
        ));
    }
    if let Some(lora) = &request.lora {
        if !is_qwen4 {
            return Err(LoadError::Adapter(
                "LoRA adapters are only supported for Qwen4 checkpoints".into(),
            ));
        }
        if !lora.join("adapter_config.json").is_file()
            || !lora.join("adapter_model.safetensors").is_file()
        {
            return Err(LoadError::Adapter(format!(
                "{} is not a LoRA adapter directory",
                lora.display()
            )));
        }
    }
    if let Some(draft) = &request.draft {
        if !is_qwen4 {
            return Err(LoadError::Adapter(
                "speculative draft checkpoints are only supported for Qwen4 checkpoints".into(),
            ));
        }
        oxide_engine::dflash2::Dflash2Config::from_dir(draft)
            .map_err(|error| LoadError::Adapter(format!("draft checkpoint: {error}")))?;
    }
    if real {
        let model = model_config.as_ref().expect("real config");
        let reference = if is_qwen4 {
            ReferenceConfig::tiny()
        } else {
            ReferenceConfig::from_model_config(model)
                .map_err(|error| LoadError::Invalid(error.to_string()))?
        };
        let context = match model.max_position_embeddings {
            0 => request.max_context,
            limit => request.max_context.min(limit),
        };
        let mut stop_tokens = model.eos_token_ids();
        if stop_tokens.is_empty() {
            if let Some(id) = tokenizer
                .as_ref()
                .and_then(|tokenizer| tokenizer.token_to_id("<|im_end|>"))
            {
                stop_tokens.push(id);
            }
        }
        let name = format!(
            "{}/{}",
            dir.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("model"),
            fingerprint.arch
        );
        let encode: Encoder = match &tokenizer {
            Some(tokenizer) => {
                let tokenizer = tokenizer.clone();
                Arc::new(move |text: &str| tokenizer.encode(text).unwrap_or_default())
            }
            None => Arc::new(|text: &str| text.bytes().map(u32::from).collect()),
        };
        let decode: Decoder = match tokenizer {
            Some(tokenizer) => Arc::new(move |ids: &[u32]| {
                tokenizer
                    .decode_skip_special(ids)
                    .unwrap_or_else(|_| tokenizer.decode_lossy(ids))
            }),
            None => Arc::new(|ids: &[u32]| ids.iter().map(u32::to_string).collect()),
        };
        let shared = if is_qwen4 {
            // Adapters merge into the shared attention weights at load time.
            let weights = match &request.lora {
                Some(lora) => Qwen4Weights::load_with_lora(&dir, lora)
                    .map_err(|error| LoadError::Engine(error.to_string()))?,
                None => Qwen4Weights::load(&dir)
                    .map_err(|error| LoadError::Engine(error.to_string()))?,
            };
            // Fault the host PLE tables in after weight upload so cold prompts skip disk reads.
            if std::env::var_os("OXIDE_SKIP_PLE_PRELOAD").is_none() {
                weights.preload_ple_pages();
            }
            let weights = Arc::new(weights);
            if let Some(draft) = &request.draft {
                let config = oxide_engine::dflash2::Dflash2Config::from_dir(draft)
                    .map_err(|error| LoadError::Adapter(format!("draft checkpoint: {error}")))?;
                Some(SharedModel::Qwen4Spec {
                    weights,
                    taps: config.taps,
                    draft: draft.clone(),
                    depth: std::env::var("OXIDE_SPEC_DEPTH")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| config.block.saturating_sub(1).min(7).max(1)),
                })
            } else {
                Some(SharedModel::Qwen4(weights))
            }
        } else {
            None
        };
        let Some((template, _source)) = ChatTemplate::detect(&dir) else {
            return Err(LoadError::Invalid(format!(
                "{} ships no chat template",
                dir.display()
            )));
        };
        let engine = EngineConfig {
            capacity: request.capacity,
            max_context: context,
            seed: request.seed,
            model: reference,
            checkpoint: Some(dir.clone()),
            slab,
            stop_tokens,
            decode: Arc::clone(&decode),
            path: if is_qwen4 {
                "moe256x8-gdn".to_string()
            } else {
                "reference".to_string()
            },
            model_name: name.clone(),
            run_log: request.run_log.clone(),
            shared,
            reasoning_open_token,
            reasoning_close_token,
            ..EngineConfig::default()
        };
        let reasoning_supported = template == ChatTemplate::Qwen
            || reasoning_open_token.is_some()
            || reasoning_close_token.is_some();
        Ok(LoadedModel {
            engine,
            encode,
            decode,
            model_name: name,
            chat_template: template,
            reference: false,
            context,
            reasoning_supported,
            reasoning_default: detect_reasoning_default(&dir, reasoning_supported),
            draft: validate_path(request.draft.clone()),
            lora: validate_path(request.lora.clone()),
            dir,
        })
    } else {
        let vocab = ReferenceConfig::tiny().vocab as u32;
        let encode: Encoder = match &tokenizer {
            Some(tokenizer) => {
                let tokenizer = tokenizer.clone();
                Arc::new(move |text: &str| {
                    tokenizer.encode(text).map_or_else(
                        |_| Vec::new(),
                        |ids| ids.into_iter().map(|id| id % vocab).collect(),
                    )
                })
            }
            None => {
                Arc::new(|text: &str| text.bytes().map(|byte| u32::from(byte & 0x7f)).collect())
            }
        };
        let decode: Decoder = Arc::new(|tokens: &[u32]| {
            tokens.iter().fold(String::new(), |mut out, token| {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("<{token}>"));
                out
            })
        });
        let engine = EngineConfig {
            capacity: request.capacity,
            max_context: request.max_context,
            seed: request.seed,
            model: ReferenceConfig::tiny(),
            checkpoint: None,
            slab,
            stop_tokens: Vec::new(),
            decode: Arc::clone(&decode),
            path: "reference".to_string(),
            model_name: format!("reference-tiny/{}", fingerprint.arch),
            run_log: request.run_log.clone(),
            shared: None,
            ..EngineConfig::default()
        };
        Ok(LoadedModel {
            encode,
            decode,
            model_name: engine.model_name.clone(),
            engine,
            chat_template: ChatTemplate::Plain,
            reference: true,
            context: request.max_context,
            reasoning_supported: false,
            reasoning_default: ReasoningLevel::Off,
            draft: None,
            lora: None,
            dir,
        })
    }
}

fn detect_reasoning_default(dir: &Path, supported: bool) -> ReasoningLevel {
    if !supported {
        return ReasoningLevel::Off;
    }
    // Explicit metadata wins over template hints.
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
    ] {
        let Ok(text) = std::fs::read_to_string(dir.join(name)) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        if let Some(level) = explicit_effort(&value) {
            return level;
        }
    }
    let mut highest = None;
    for name in ["chat_template.jinja", "tokenizer_config.json"] {
        let Ok(text) = std::fs::read_to_string(dir.join(name)) else {
            continue;
        };
        for (needle, level) in [
            ("max", ReasoningLevel::Max),
            ("xhigh", ReasoningLevel::XHigh),
            ("high", ReasoningLevel::High),
            ("medium", ReasoningLevel::Medium),
            ("low", ReasoningLevel::Low),
            ("none", ReasoningLevel::Off),
            ("off", ReasoningLevel::Off),
        ] {
            let quoted =
                text.contains(&format!("'{needle}'")) || text.contains(&format!("\"{needle}\""));
            if quoted && highest.is_none_or(|current: ReasoningLevel| level.rank() > current.rank())
            {
                highest = Some(level);
            }
        }
    }
    highest.unwrap_or(ReasoningLevel::Max)
}

fn explicit_effort(value: &serde_json::Value) -> Option<ReasoningLevel> {
    for key in [
        "default_reasoning_effort",
        "reasoning_effort",
        "reasoning_default",
    ] {
        if let Some(text) = value.get(key).and_then(serde_json::Value::as_str) {
            if let Some(level) = ReasoningLevel::parse(text) {
                return Some(level);
            }
        }
    }
    if let Some(text) = value
        .get("text_config")
        .and_then(|config| config.get("reasoning_effort"))
        .and_then(serde_json::Value::as_str)
    {
        if let Some(level) = ReasoningLevel::parse(text) {
            return Some(level);
        }
    }
    None
}

fn validate_path(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|path| path.exists())
}

fn reasoning_markers(tokenizer: &Tokenizer) -> (Option<u32>, Option<u32>) {
    let special = |text: &str| {
        tokenizer
            .token_to_id(text)
            .filter(|id| tokenizer.is_special(*id))
    };
    (special("\u{3C}think\u{3E}"), special("\u{3C}/think\u{3E}"))
}

fn code_path_report(
    fingerprint: &ModelFingerprint,
    allow_reference_fallback: bool,
) -> oxide_engine::SelectionReport {
    Registry::builtin().select(&host_registry_key(fingerprint), allow_reference_fallback)
}

fn host_registry_key(fingerprint: &ModelFingerprint) -> RegistryKey {
    let (gpu_family, metal_major) = match oxide_metal::Device::system_default() {
        Ok(device) => (device.info().family.as_str().to_string(), 4),
        Err(_) => ("unknown".to_string(), 4),
    };
    RegistryKey::from_fingerprint(fingerprint, gpu_family, metal_major, os_major())
}

fn os_major() -> u32 {
    std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|version| {
            version
                .trim()
                .split('.')
                .next()
                .and_then(|major| major.parse().ok())
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_template_and_metadata_reasoning_defaults() {
        let root =
            std::env::temp_dir().join(format!("oxide-reason-default-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("chat_template.jinja"),
            "{% if effort not in ('xhigh', 'high', 'low', 'off') %}error{% endif %}",
        )
        .unwrap();
        assert_eq!(detect_reasoning_default(&root, true), ReasoningLevel::XHigh);
        std::fs::write(
            root.join("generation_config.json"),
            r#"{"reasoning_effort":"low"}"#,
        )
        .unwrap();
        assert_eq!(detect_reasoning_default(&root, true), ReasoningLevel::Low);
        assert_eq!(detect_reasoning_default(&root, false), ReasoningLevel::Off);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn falls_back_to_highest_level_without_hints() {
        let root =
            std::env::temp_dir().join(format!("oxide-reason-fallback-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(detect_reasoning_default(&root, true), ReasoningLevel::Max);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
