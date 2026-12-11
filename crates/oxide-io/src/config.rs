//! Typed view of an MLX `config.json`.
//!
//! Real checkpoints vary more than their documentation suggests, so unknown
//! fields are preserved and every optional field has a documented default.

use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::error::{IoError, Result};

/// Quantization block from `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: usize,
    pub bits: u8,
    #[serde(default)]
    pub mode: Option<Value>,
}

impl QuantizationConfig {
    /// Scheme name, defaulting to affine.
    #[must_use]
    pub fn mode_name(&self) -> String {
        match &self.mode {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Object(map)) => map
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("affine")
                .to_owned(),
            _ => "affine".to_owned(),
        }
    }
}

/// How a layer mixes tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Full self-attention; consumes KV cache.
    Attention,
    /// Recurrent / gated-DeltaNet / Mamba-style mixer; consumes fixed state.
    Recurrent,
}

impl std::fmt::Display for LayerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Attention => "attention",
            Self::Recurrent => "recurrent",
        })
    }
}

fn default_hidden() -> usize {
    0
}

/// Model configuration, tolerant of family-specific extras.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_hidden")]
    pub hidden_size: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Nemotron-style pattern, e.g. `"*M*M"` (`*` attention, `M` recurrent).
    #[serde(default)]
    pub hybrid_override_pattern: Option<String>,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_local_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    #[serde(default)]
    pub rope_scaling: Option<Value>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    /// Vision tower block, present on multimodal checkpoints.
    #[serde(default)]
    pub vision_config: Option<Value>,
    /// Whether the checkpoint carries a language model only.
    #[serde(default)]
    pub language_model_only: bool,
    /// Token the vision tower splices into the sequence.
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub linear_attn_config: Option<Value>,
    /// PLE / n-gram embedding width, when the model has a per-layer table.
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// Number of rows in the PLE / n-gram table.
    #[serde(default)]
    pub ngram_vocab_size_base: Option<usize>,
    /// Anything we do not model yet.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: Vec::new(),
            hidden_size: 0,
            intermediate_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 0,
            num_key_value_heads: None,
            head_dim: None,
            vocab_size: 0,
            max_position_embeddings: 0,
            layer_types: Vec::new(),
            hybrid_override_pattern: None,
            num_experts: None,
            num_local_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            tie_word_embeddings: false,
            quantization: None,
            rope_scaling: None,
            torch_dtype: None,
            eos_token_id: None,
            vision_config: None,
            language_model_only: false,
            image_token_id: None,
            linear_attn_config: None,
            ple_embed_dim: None,
            ngram_vocab_size_base: None,
            extra: serde_json::Map::new(),
        }
    }
}

/// Flattens the variants real checkpoints use.
///
/// Vision-language checkpoints (Qwen4-35B-A3B) nest the language model under
/// `text_config`; some exporters use `quantization_config` or `rope_parameters`;
/// others use `dtype` instead of `torch_dtype`. None of that should leak into
/// the rest of the engine.
fn normalize(root: Value) -> Value {
    let Value::Object(mut map) = root else {
        return root;
    };

    if let Some(Value::Object(text)) = map.get("text_config").cloned() {
        let mut merged = text;
        for key in [
            "architectures",
            "bos_token_id",
            "tie_word_embeddings",
            "vision_config",
            "language_model_only",
            "image_token_id",
        ] {
            if let Some(value) = map.get(key) {
                merged
                    .entry(key.to_owned())
                    .or_insert_with(|| value.clone());
            }
        }
        // Both levels can declare stop ids; the union is the real stop set.
        if let Some(top) = map.get("eos_token_id").cloned() {
            let eos = match merged.get("eos_token_id") {
                Some(text) => union_token_ids(text, &top),
                None => top,
            };
            merged.insert("eos_token_id".into(), eos);
        }
        if !merged.contains_key("rope_scaling") {
            if let Some(rope) = merged.get("rope_parameters").cloned() {
                merged.insert("rope_scaling".into(), rope);
            }
        }
        if !merged.contains_key("torch_dtype") {
            if let Some(dtype) = merged.get("dtype").cloned() {
                merged.insert("torch_dtype".into(), dtype);
            }
        }
        let quantization = map
            .get("quantization_config")
            .or_else(|| map.get("quantization"))
            .cloned();
        if let Some(quantization) = quantization {
            merged.entry("quantization").or_insert(quantization);
        }
        return Value::Object(merged);
    }

    if !map.contains_key("quantization") {
        let quantization = map
            .get("quantization_config")
            .or_else(|| map.get("quantization"))
            .cloned();
        if let Some(quantization) = quantization {
            map.insert("quantization".into(), quantization);
        }
    }
    Value::Object(map)
}

/// Whether a tensor belongs to the vision or audio tower, which Oxide skips.
#[must_use]
pub fn is_vision_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("visual")
        || lower.contains("vision_tower")
        || lower.contains("vision_model")
        || lower.contains("multi_modal_projector")
        || lower.contains("audio_tower")
        || lower.contains("video_tower")
}

/// Flattens a scalar or array token id field into ids.
fn token_ids(value: &Value) -> Vec<u32> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .into_iter()
            .collect(),
        Value::Array(items) => items.iter().flat_map(token_ids).collect(),
        _ => Vec::new(),
    }
}

/// Merges two stop-id fields without losing either declaration.
fn union_token_ids(a: &Value, b: &Value) -> Value {
    let mut ids = token_ids(a);
    for id in token_ids(b) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    match ids.as_slice() {
        [one] => Value::from(*one),
        _ => Value::Array(ids.into_iter().map(Value::from).collect()),
    }
}

impl ModelConfig {
    /// Reads `config.json` from a model directory.
    ///
    /// # Errors
    /// Returns [`IoError`] if the file is missing or malformed.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_path(dir.as_ref().join("config.json"))
    }

    /// Reads a config from an explicit path.
    ///
    /// # Errors
    /// Returns [`IoError`] if the file is missing or malformed.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| IoError::io(path, e))?;
        Self::from_slice(&bytes, path)
    }

    /// Parses a config from bytes.
    ///
    /// `origin` only names the source in error messages, which keeps the parser
    /// usable from a fuzz target and from an in-memory download.
    ///
    /// # Errors
    /// Returns [`IoError::Json`] when the bytes are not a JSON object that fits
    /// the schema.
    pub fn from_slice(bytes: &[u8], origin: &Path) -> Result<Self> {
        let value: Value = serde_json::from_slice(bytes).map_err(|source| IoError::Json {
            path: origin.to_path_buf(),
            source,
        })?;
        serde_json::from_value(normalize(value)).map_err(|source| IoError::Json {
            path: origin.to_path_buf(),
            source,
        })
    }

    /// Key/value head count.
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Per-head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Total routed experts (1 for dense models).
    #[must_use]
    pub fn experts(&self) -> usize {
        self.num_experts
            .or(self.num_local_experts)
            .unwrap_or(1)
            .max(1)
    }

    /// Experts activated per token.
    #[must_use]
    pub fn experts_per_tok(&self) -> usize {
        self.num_experts_per_tok
            .unwrap_or(1)
            .clamp(1, self.experts())
    }

    /// Whether the model routes tokens through experts.
    #[must_use]
    pub fn is_moe(&self) -> bool {
        self.experts() > 1
    }

    /// Layer kind at `index`.
    #[must_use]
    pub fn layer_kind(&self, index: usize) -> LayerKind {
        if let Some(kind) = self.layer_types.get(index) {
            let kind = kind.to_ascii_lowercase();
            if kind.contains("linear")
                || kind.contains("gdn")
                || kind.contains("delta")
                || kind.contains("mamba")
                || kind.contains("recurrent")
                || kind.contains("ssm")
            {
                return LayerKind::Recurrent;
            }
            return LayerKind::Attention;
        }
        if let Some(pattern) = &self.hybrid_override_pattern {
            if let Some(ch) = pattern.chars().nth(index) {
                if ch == 'M' || ch == 'm' {
                    return LayerKind::Recurrent;
                }
            }
        }
        LayerKind::Attention
    }

    /// Count of attention layers.
    #[must_use]
    pub fn attention_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&i| self.layer_kind(i) == LayerKind::Attention)
            .count()
    }

    /// Count of recurrent layers.
    #[must_use]
    pub fn recurrent_layers(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.attention_layers())
    }

    /// Every stop id the config declares, in declaration order.
    #[must_use]
    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        for id in self
            .eos_token_id
            .as_ref()
            .map(token_ids)
            .unwrap_or_default()
        {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    /// Whether the checkpoint carries a vision tower.
    #[must_use]
    pub fn is_multimodal(&self) -> bool {
        // The image token id lives in the vocab even on text-only exports.
        self.vision_config.is_some()
    }

    /// Modalities the checkpoint itself supports.
    #[must_use]
    pub fn modality(&self) -> &'static str {
        if self.is_multimodal() {
            "text+vision"
        } else {
            "text"
        }
    }

    /// Whether the model carries an n-gram / per-layer-embedding table.
    #[must_use]
    pub fn has_ple(&self) -> bool {
        self.extra
            .keys()
            .any(|k| k.contains("ple") || k.contains("per_layer"))
    }

    /// Rough total parameter count from architecture fields.
    #[must_use]
    pub fn params_estimate(&self) -> u64 {
        let h = self.hidden_size as u64;
        let v = self.vocab_size as u64;
        let mut params = v * h; // embeddings
        if !self.tie_word_embeddings {
            params += v * h;
        }
        for index in 0..self.num_hidden_layers {
            match self.layer_kind(index) {
                LayerKind::Attention => {
                    let heads = self.num_attention_heads as u64;
                    let kv = self.kv_heads() as u64;
                    let hd = self.head_dim() as u64;
                    params += heads * hd * h; // q
                    params += kv * hd * h * 2; // k, v
                    params += heads * hd * h; // o
                }
                LayerKind::Recurrent => {
                    // GDN/Mamba mixers are roughly 4× hidden² in projections.
                    params += 4 * h * h;
                }
            }
            let ff = self.intermediate_size as u64;
            if self.is_moe() {
                let experts = self.experts() as u64;
                let moe_ff = self.moe_intermediate_size.unwrap_or(self.intermediate_size) as u64;
                params += experts * 3 * h * moe_ff;
                if let Some(shared) = self.shared_expert_intermediate_size {
                    params += 3 * h * shared as u64;
                }
            } else {
                params += 3 * h * ff;
            }
        }
        params
    }

    /// Validates the fields Oxide depends on.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] when a required field is zero or inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 {
            return Err(IoError::Config("hidden_size is missing or zero".into()));
        }
        if self.num_hidden_layers == 0 {
            return Err(IoError::Config(
                "num_hidden_layers is missing or zero".into(),
            ));
        }
        if self.num_attention_heads == 0 {
            return Err(IoError::Config(
                "num_attention_heads is missing or zero".into(),
            ));
        }
        if self.kv_heads() == 0 {
            return Err(IoError::Config("num_key_value_heads is zero".into()));
        }
        if let Some(q) = &self.quantization {
            if q.bits == 0 || q.group_size == 0 {
                return Err(IoError::Config(
                    "quantization has zero bits or group_size".into(),
                ));
            }
        }
        Ok(())
    }

    /// Short human description, e.g. `qwen3_5 · 48L (12 attn / 36 rec) · 8 experts × 2`.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut parts = vec![
            if self.model_type.is_empty() {
                "unknown".to_owned()
            } else {
                self.model_type.clone()
            },
            format!(
                "{}L ({} attn / {} rec)",
                self.num_hidden_layers,
                self.attention_layers(),
                self.recurrent_layers()
            ),
        ];
        if self.is_moe() {
            parts.push(format!(
                "{} experts × {}",
                self.experts(),
                self.experts_per_tok()
            ));
        } else {
            parts.push("dense FFN".into());
        }
        parts.join(" · ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.kv_heads(), 0);
        assert_eq!(cfg.experts(), 1);
        assert!(!cfg.is_moe());
        assert_eq!(cfg.layer_kind(0), LayerKind::Attention);
    }

    #[test]
    fn layer_types_override_pattern() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{"hidden_size":2560,"num_attention_heads":20,"num_hidden_layers":4,
                "layer_types":["linear_attention","full_attention","linear_attention","full_attention"]}"#,
        )
        .unwrap();
        assert_eq!(cfg.layer_kind(0), LayerKind::Recurrent);
        assert_eq!(cfg.layer_kind(1), LayerKind::Attention);
        assert_eq!(cfg.recurrent_layers(), 2);
    }

    #[test]
    fn hybrid_pattern_is_honoured() {
        let cfg: ModelConfig =
            serde_json::from_str(r#"{"num_hidden_layers":3,"hybrid_override_pattern":"*M*"}"#)
                .unwrap();
        assert_eq!(cfg.layer_kind(0), LayerKind::Attention);
        assert_eq!(cfg.layer_kind(1), LayerKind::Recurrent);
    }

    #[test]
    fn quant_block_parses() {
        let cfg: ModelConfig =
            serde_json::from_str(r#"{"quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#)
                .unwrap();
        let q = cfg.quantization.unwrap();
        assert_eq!(q.bits, 4);
        assert_eq!(q.mode_name(), "affine");
    }

    #[test]
    fn validate_rejects_missing_shape() {
        assert!(ModelConfig::default().validate().is_err());
    }

    #[test]
    fn nested_text_config_keeps_both_stop_ids() {
        let json = include_str!("../../../tests/fixtures/qwen4-35b-a3b/config.json");
        let cfg = ModelConfig::from_slice(json.as_bytes(), Path::new("config.json")).unwrap();
        assert_eq!(cfg.eos_token_ids(), vec![248_044, 248_046]);
        assert_eq!(cfg.image_token_id, Some(248_056));
        assert!(cfg.is_multimodal());
        assert_eq!(cfg.modality(), "text+vision");
        assert!(cfg.vision_config.is_some());
    }

    #[test]
    fn a_scalar_stop_id_stays_a_single_id() {
        let cfg: ModelConfig = serde_json::from_str(r#"{"eos_token_id":151645}"#).unwrap();
        assert_eq!(cfg.eos_token_ids(), vec![151_645]);
        assert_eq!(cfg.modality(), "text");
    }

    #[test]
    fn duplicate_stop_ids_collapse() {
        let cfg: ModelConfig = serde_json::from_str(r#"{"eos_token_id":[7,7,9]}"#).unwrap();
        assert_eq!(cfg.eos_token_ids(), vec![7, 9]);
    }
}
