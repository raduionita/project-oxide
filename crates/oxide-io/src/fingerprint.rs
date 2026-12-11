//! Stable model fingerprints.
//!
//! A fingerprint answers "is this the same model variant?" without loading a
//! single weight. It combines the normalized config (architecture, layer
//! pattern, quant plan) with a census of the safetensors headers (tensor names,
//! dtypes, shapes, byte lengths). Repacking a checkpoint may change file names
//! and data offsets; neither changes the fingerprint.
//!
//! The hash is FNV-1a 64 over canonical JSON. It is a cache and diagnostics
//! key, not a security boundary: a collision between two genuinely different
//! variants is far below the noise floor for a handful of local checkpoints.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{LayerKind, ModelConfig};
use crate::error::{IoError, Result};
use crate::safetensors::SafetensorsHeader;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x1000_0000_01b3;

/// Shape-shifting structure of a model, independent of weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructureFingerprint {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: Option<usize>,
    pub num_layers: usize,
    pub attention_layers: usize,
    pub recurrent_layers: usize,
    /// One `A` or `R` per layer, in order. Distinguishes hybrid layouts.
    pub layer_pattern: String,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub moe: bool,
    pub ple: bool,
    pub tie_embeddings: bool,
    /// `RoPE` variant (`default`, `yarn`, `linear`, ...) when declared.
    pub rope: Option<String>,
    /// Switches that change the graph but not the shapes.
    #[serde(default)]
    pub graph: GraphFlags,
}

/// Execution switches that change the graph without changing tensor shapes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphFlags {
    /// Per-head QK normalization ahead of attention.
    pub qk_norm: bool,
    /// Bias terms on the attention projections.
    pub attention_bias: bool,
    /// Activation between the up and down projections.
    pub activation: Option<String>,
    /// Sliding attention window, when the checkpoint sets one.
    pub attention_window: Option<usize>,
    /// Shared expert branch beside the routed experts.
    pub shared_experts: bool,
    /// Hyper-connection streams, zero when the model has none.
    pub hyper_connections: usize,
    /// Times the layer stack runs, one for a plain transformer.
    pub loops: usize,
    /// `RoPE` base frequency as the config wrote it.
    pub rope_theta: Option<String>,
    /// Hyper-connection low-rank projection width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyper_connection_lowrank: Option<usize>,
    /// Fraction of each head that rotates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_rotary: Option<String>,
    /// Multimodal `RoPE` layout, e.g. `interleaved=true section=[11,11,10]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope: Option<String>,
    /// Gate applied to the attention output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gate: Option<String>,
    /// Multi-token-prediction layers beside the main stack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_layers: Option<usize>,
    /// Sparse-attention indexer geometry: budget/ratio/heads/kv/dim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexer: Option<String>,
    /// GDN mixer geometry: key heads/value heads/key dim/value dim/conv width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_mixer: Option<String>,
    /// PLE schedule and n-gram geometry: layers, conv width, ngram size, parts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple: Option<String>,
}

impl GraphFlags {
    /// Canonical 16 hex digest, for the registry key.
    #[must_use]
    pub fn digest(&self) -> String {
        // Fixed order, so the same flags always hash the same way.
        let mut text = String::new();
        let _ = write!(
            text,
            "qk_norm={} bias={} shared={} hyper={} loops={}",
            self.qk_norm,
            self.attention_bias,
            self.shared_experts,
            self.hyper_connections,
            self.loops
        );
        let _ = write!(
            text,
            " act={} window={} theta={}",
            self.activation.as_deref().unwrap_or("none"),
            self.attention_window
                .map_or_else(|| "none".to_string(), |w| w.to_string()),
            self.rope_theta.as_deref().unwrap_or("none")
        );
        // Extended switches only appear when a checkpoint declares them.
        let mut extended = Vec::new();
        if let Some(value) = self.hyper_connection_lowrank {
            extended.push(format!("hc_lowrank={value}"));
        }
        for (key, value) in [
            ("partial_rotary", self.partial_rotary.as_deref()),
            ("mrope", self.mrope.as_deref()),
            ("output_gate", self.output_gate.as_deref()),
            ("indexer", self.indexer.as_deref()),
            ("linear", self.linear_mixer.as_deref()),
            ("ple", self.ple.as_deref()),
        ] {
            if let Some(value) = value {
                extended.push(format!("{key}={value}"));
            }
        }
        if let Some(value) = self.mtp_layers {
            extended.push(format!("mtp={value}"));
        }
        if !extended.is_empty() {
            let _ = write!(text, " ext={}", extended.join(","));
        }
        let mut hash = FNV_OFFSET;
        feed(&mut hash, text.as_bytes());
        format!("{hash:016x}")
    }
}

/// Affine quantization plan, canonicalized.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantFingerprint {
    pub bits: u8,
    pub group_size: usize,
    pub mode: String,
}

/// Header census: what tensors exist, not where their bytes live.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorCensus {
    pub shards: usize,
    pub tensors: usize,
    /// Sum of logical tensor bytes.
    pub bytes: u64,
    /// Sum of shard file lengths (includes headers and padding).
    pub file_bytes: u64,
    /// Tensor count per dtype string.
    pub dtypes: BTreeMap<String, usize>,
    /// Vision or audio tensors skipped by the text engine.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub vision_tensors: usize,
    /// Bytes in skipped vision or audio tensors.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub vision_bytes: u64,
    /// FNV-1a over sorted `(name, dtype, shape, byte_len)` records.
    pub digest: String,
}

/// Serde helper that omits zero counters from older fingerprints.
fn is_zero<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// Everything that identifies a model variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFingerprint {
    /// Normalized `model_type`, e.g. `qwen3_5_text`.
    pub arch: String,
    pub structure: StructureFingerprint,
    /// `None` for unquantized checkpoints.
    pub quant: Option<QuantFingerprint>,
    pub tensors: TensorCensus,
    /// 16 lowercase hex digits.
    pub hash: String,
}

impl ModelFingerprint {
    /// Fingerprint a model directory or a single shard.
    ///
    /// Config-only directories are allowed: the census is empty and `shards`
    /// is zero, which keeps the three test fixtures fingerprintable before
    /// weights are downloaded.
    pub fn from_path(path: &Path) -> Result<Self> {
        let config = config_for(path)?;
        let shards = shard_paths(path)?;
        Self::from_config_and_shards(&config, &shards)
    }

    /// Fingerprints a config from bytes, without touching the filesystem.
    ///
    /// This is the parser surface a fuzz target can drive: config JSON in, a
    /// structure fingerprint or a typed error out.
    ///
    /// # Errors
    /// Returns [`IoError::Json`] when the config does not parse.
    pub fn from_config_slice(bytes: &[u8], origin: &Path) -> Result<Self> {
        let config = ModelConfig::from_slice(bytes, origin)?;
        Self::from_config_and_shards(&config, &[])
    }

    /// Fingerprint an already-parsed config plus a shard list.
    pub fn from_config_and_shards(config: &ModelConfig, shards: &[PathBuf]) -> Result<Self> {
        #[derive(Serialize)]
        struct Payload<'a> {
            arch: &'a str,
            structure: &'a StructureFingerprint,
            quant: &'a Option<QuantFingerprint>,
            tensors: &'a TensorCensus,
        }

        let structure = structure_of(config);
        let quant = config.quantization.as_ref().map(|quant| QuantFingerprint {
            bits: quant.bits,
            group_size: quant.group_size,
            mode: quant.mode_name(),
        });
        let tensors = census_of(shards)?;
        let payload = serde_json::to_vec(&Payload {
            arch: &config.model_type,
            structure: &structure,
            quant: &quant,
            tensors: &tensors,
        })
        .map_err(|error| IoError::Config(format!("fingerprint serialization: {error}")))?;
        let mut hash = FNV_OFFSET;
        feed(&mut hash, &payload);

        Ok(Self {
            arch: config.model_type.clone(),
            structure,
            quant,
            tensors,
            hash: format!("{hash:016x}"),
        })
    }

    /// One-line report for `model inspect` and registry logs.
    #[must_use]
    pub fn summary(&self) -> String {
        let quant = self.quant.as_ref().map_or_else(
            || "unquantized".to_string(),
            |quant| format!("{}-bit g{} {}", quant.bits, quant.group_size, quant.mode),
        );
        let vision = if self.tensors.vision_tensors > 0 {
            format!(
                " · vision {} tensor(s) / {} skipped",
                self.tensors.vision_tensors, self.tensors.vision_bytes
            )
        } else {
            String::new()
        };
        format!(
            "{} · {}L ({} attn / {} rec) · {quant} · graph {} · {} shard(s) · {} tensor(s){vision} · {}",
            self.arch,
            self.structure.num_layers,
            self.structure.attention_layers,
            self.structure.recurrent_layers,
            self.structure.graph.digest(),
            self.tensors.shards,
            self.tensors.tensors,
            self.hash,
        )
    }

    /// Short hash used in cache keys and logs.
    #[must_use]
    pub fn hash(&self) -> &str {
        &self.hash
    }
}

impl std::fmt::Display for ModelFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.hash)
    }
}

fn structure_of(config: &ModelConfig) -> StructureFingerprint {
    let layer_pattern = (0..config.num_hidden_layers)
        .map(|index| match config.layer_kind(index) {
            LayerKind::Attention => 'A',
            LayerKind::Recurrent => 'R',
        })
        .collect();
    StructureFingerprint {
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        moe_intermediate_size: config.moe_intermediate_size,
        num_layers: config.num_hidden_layers,
        attention_layers: config.attention_layers(),
        recurrent_layers: config.recurrent_layers(),
        layer_pattern,
        num_attention_heads: config.num_attention_heads,
        num_kv_heads: config.kv_heads(),
        head_dim: config.head_dim(),
        vocab_size: config.vocab_size,
        max_position_embeddings: config.max_position_embeddings,
        experts: config.experts(),
        experts_per_tok: config.experts_per_tok(),
        moe: config.is_moe(),
        ple: config.has_ple(),
        tie_embeddings: config.tie_word_embeddings,
        rope: rope_kind(config.rope_scaling.as_ref()),
        graph: graph_flags(config),
    }
}

/// Graph switches read from the config, with transformer defaults.
fn graph_flags(config: &ModelConfig) -> GraphFlags {
    let rope = config.rope_scaling.as_ref();
    let indexer = extra_usize(config, "indexer_budget").map(|budget| {
        format!(
            "{budget}/{}/{}/{}/{}",
            extra_usize(config, "indexer_compress_ratio").unwrap_or(0),
            extra_usize(config, "indexer_n_heads").unwrap_or(0),
            extra_usize(config, "indexer_kv_heads").unwrap_or(0),
            extra_usize(config, "indexer_head_dim").unwrap_or(0),
        )
    });
    let linear_mixer = extra_usize(config, "linear_num_key_heads").map(|keys| {
        format!(
            "{keys}/{}/{}/{}/{}",
            extra_usize(config, "linear_num_value_heads").unwrap_or(0),
            extra_usize(config, "linear_key_head_dim").unwrap_or(0),
            extra_usize(config, "linear_value_head_dim").unwrap_or(0),
            extra_usize(config, "linear_conv_kernel_dim").unwrap_or(0),
        )
    });
    let ple = config.extra.get("ple_layer_ids").map(|layers| {
        format!(
            "layers={} conv={} ngram={} parts={}",
            canonical_value(layers),
            extra_usize(config, "ple_conv_kernel_size").unwrap_or(0),
            extra_usize(config, "ngram_size").unwrap_or(0),
            extra_usize(config, "split_ngram_parts").unwrap_or(0),
        )
    });
    let mrope = rope
        .filter(|rope| {
            rope.get("mrope_interleaved").is_some() || rope.get("mrope_section").is_some()
        })
        .map(|rope| {
            format!(
                "interleaved={} section={}",
                rope.get("mrope_interleaved")
                    .and_then(Value::as_bool)
                    .map_or_else(|| "none".to_string(), |value| value.to_string()),
                rope.get("mrope_section")
                    .map_or_else(|| "none".to_string(), canonical_value),
            )
        });
    GraphFlags {
        qk_norm: extra_flag(config, "use_qk_norm"),
        // Some checkpoints name the same bias two ways.
        attention_bias: extra_flag(config, "attention_bias") || extra_flag(config, "qkv_bias"),
        activation: config
            .extra
            .get("hidden_act")
            .and_then(Value::as_str)
            .map(str::to_string),
        attention_window: extra_usize(config, "sliding_window").filter(|window| *window > 0),
        shared_experts: config.shared_expert_intermediate_size.is_some(),
        // Qwen4 writes `hc_count`; older configs used `hyper_connections`.
        hyper_connections: extra_usize(config, "hc_count")
            .or_else(|| extra_usize(config, "hyper_connections"))
            .unwrap_or(0),
        loops: extra_usize(config, "loop_count")
            .or_else(|| extra_usize(config, "num_loops"))
            .unwrap_or(1),
        rope_theta: config
            .extra
            .get("rope_theta")
            .or_else(|| rope.and_then(|rope| rope.get("rope_theta")))
            .map(canonical_value),
        hyper_connection_lowrank: extra_usize(config, "hc_lowrank"),
        partial_rotary: config
            .extra
            .get("partial_rotary_factor")
            .or_else(|| rope.and_then(|rope| rope.get("partial_rotary_factor")))
            .map(canonical_value),
        mrope,
        output_gate: config
            .extra
            .get("output_gate_type")
            .and_then(Value::as_str)
            .map(str::to_string),
        mtp_layers: extra_usize(config, "mtp_num_hidden_layers"),
        indexer,
        linear_mixer,
        ple,
    }
}

/// Boolean config switch, false when the key is absent.
fn extra_flag(config: &ModelConfig, key: &str) -> bool {
    config
        .extra
        .get(key)
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Unsigned config integer, None when the key is absent or not a number.
fn extra_usize(config: &ModelConfig, key: &str) -> Option<usize> {
    config
        .extra
        .get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
}

/// Numbers keep the shape the config wrote, so 1e6 stays distinct from 1000000.
fn canonical_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        other => other.to_string(),
    }
}

fn rope_kind(scaling: Option<&Value>) -> Option<String> {
    let scaling = scaling?;
    scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

fn census_of(shards: &[PathBuf]) -> Result<TensorCensus> {
    let mut census = TensorCensus::default();
    let mut records: Vec<(String, String, Vec<usize>, usize)> = Vec::new();

    for path in shards {
        let header = SafetensorsHeader::read_from(path)?;
        census.shards += 1;
        census.file_bytes += header.file_len();
        for (name, info) in header.tensors() {
            census.tensors += 1;
            // Multimodal towers are skipped, so they cannot change a text key.
            if crate::config::is_vision_tensor(name) {
                census.vision_tensors += 1;
                census.vision_bytes += info.byte_len() as u64;
                continue;
            }
            census.bytes += info.byte_len() as u64;
            *census.dtypes.entry(info.dtype.clone()).or_insert(0) += 1;
            records.push((
                name.clone(),
                info.dtype.clone(),
                info.shape.clone(),
                info.byte_len(),
            ));
        }
    }

    // Logical identity only: file order, shard names and data offsets are
    // deliberately excluded so a repack of the same weights matches.
    records.sort();
    let mut digest = FNV_OFFSET;
    for (name, dtype, shape, byte_len) in &records {
        feed(&mut digest, name.as_bytes());
        feed(&mut digest, b"\0");
        feed(&mut digest, dtype.as_bytes());
        feed(&mut digest, b"\0");
        for dim in shape {
            feed(&mut digest, &(*dim as u64).to_le_bytes());
        }
        feed(&mut digest, &(*byte_len as u64).to_le_bytes());
    }
    census.digest = format!("{digest:016x}");
    Ok(census)
}

fn feed(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn config_for(path: &Path) -> Result<ModelConfig> {
    if path.is_dir() {
        ModelConfig::from_dir(path)
    } else {
        let dir = path
            .parent()
            .ok_or_else(|| IoError::NotFound(path.to_path_buf()))?;
        ModelConfig::from_dir(dir)
    }
}

fn shard_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut shards = Vec::new();
    let entries = std::fs::read_dir(path).map_err(|error| IoError::io(path, error))?;
    for entry in entries {
        let entry = entry.map_err(|error| IoError::io(path, error))?;
        let candidate = entry.path();
        if candidate
            .extension()
            .is_some_and(|ext| ext == "safetensors")
        {
            shards.push(candidate);
        }
    }
    shards.sort();
    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name)
    }

    #[test]
    fn target_fixtures_are_stable_and_round_trip() {
        let mut hashes = Vec::new();
        for name in ["qwen3.8-27b", "qwen3.8-flash-next", "qwen4-35b-a3b"] {
            let first = ModelFingerprint::from_path(&fixture(name)).unwrap();
            let second = ModelFingerprint::from_path(&fixture(name)).unwrap();
            assert_eq!(first, second, "{name} fingerprint must be deterministic");
            let json = serde_json::to_string(&first).unwrap();
            let decoded: ModelFingerprint = serde_json::from_str(&json).unwrap();
            assert_eq!(first, decoded, "{name} fingerprint must round-trip");
            assert_eq!(first.tensors.shards, 0, "{name} fixture has no weights");
            assert_ne!(first.arch, "");
            hashes.push(first.hash);
        }
        hashes.sort();
        hashes.dedup();
        assert_eq!(hashes.len(), 3, "targets must not collide");
    }

    #[test]
    fn hybrid_layer_pattern_is_recorded() {
        let fingerprint = ModelFingerprint::from_path(&fixture("qwen3.8-27b")).unwrap();
        assert_eq!(fingerprint.structure.num_layers, 64);
        assert_eq!(fingerprint.structure.attention_layers, 16);
        assert_eq!(fingerprint.structure.recurrent_layers, 48);
        assert_eq!(fingerprint.structure.layer_pattern.len(), 64);
        assert!(fingerprint.structure.layer_pattern.contains('A'));
        assert!(fingerprint.structure.layer_pattern.contains('R'));
    }

    #[test]
    fn fingerprint_changes_with_tensor_shape() {
        let dir = std::env::temp_dir().join(format!("oxide-fingerprint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            br#"{"model_type":"test","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":1}"#,
        )
        .unwrap();
        write_shard(&dir.join("model.safetensors"), 2, 2);
        let before = ModelFingerprint::from_path(&dir).unwrap();
        assert_eq!(before.tensors.shards, 1);
        assert_eq!(before.tensors.tensors, 1);
        assert_eq!(before.tensors.bytes, 16);

        write_shard(&dir.join("model.safetensors"), 2, 3);
        let after = ModelFingerprint::from_path(&dir).unwrap();
        assert_ne!(before.hash, after.hash, "shape must change the hash");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn config_from(json: &str) -> ModelConfig {
        ModelConfig::from_slice(json.as_bytes(), Path::new("fuzz-config.json")).unwrap()
    }

    #[test]
    fn graph_flags_change_the_fingerprint() {
        let plain = config_from(
            r#"{"model_type":"qwen3","hidden_size":32,"num_attention_heads":4,"num_hidden_layers":2,"vocab_size":64}"#,
        );
        let qk = config_from(
            r#"{"model_type":"qwen3","hidden_size":32,"num_attention_heads":4,"num_hidden_layers":2,"vocab_size":64,"use_qk_norm":true}"#,
        );
        let a = ModelFingerprint::from_config_and_shards(&plain, &[]).unwrap();
        let b = ModelFingerprint::from_config_and_shards(&qk, &[]).unwrap();
        assert!(b.structure.graph.qk_norm);
        assert!(!a.structure.graph.qk_norm);
        assert_ne!(a.structure.graph.digest(), b.structure.graph.digest());
        assert_ne!(
            a.hash, b.hash,
            "a switch the path lacks must change the key"
        );
    }

    #[test]
    fn qwen4_switches_are_in_the_key() {
        let fingerprint = ModelFingerprint::from_path(&fixture("qwen4-35b-a3b")).unwrap();
        let graph = &fingerprint.structure.graph;
        assert_eq!(graph.hyper_connections, 4);
        assert_eq!(graph.hyper_connection_lowrank, Some(256));
        assert_eq!(graph.partial_rotary.as_deref(), Some("0.25"));
        assert_eq!(graph.output_gate.as_deref(), Some("sigmoid"));
        assert_eq!(graph.mtp_layers, Some(1));
        assert_eq!(graph.indexer.as_deref(), Some("2048/4/4/1/128"));
        assert_eq!(graph.linear_mixer.as_deref(), Some("16/32/128/128/4"));
        assert!(graph.mrope.as_deref().unwrap().contains("[11,11,10]"));
        assert!(graph.ple.as_deref().unwrap().contains("ngram=3"));
        assert!(fingerprint.structure.ple);
    }

    #[test]
    fn graph_digest_reads_every_switch() {
        let base = GraphFlags::default();
        let windowed = GraphFlags {
            attention_window: Some(4096),
            ..GraphFlags::default()
        };
        assert_ne!(base.digest(), windowed.digest());
        let looped = GraphFlags {
            loops: 2,
            ..GraphFlags::default()
        };
        assert_ne!(base.digest(), looped.digest());
        assert_eq!(base.digest(), GraphFlags::default().digest());
    }

    fn write_shard(path: &Path, rows: usize, cols: usize) {
        let len = rows * cols * 4;
        let header = serde_json::json!({
            "a": {
                "dtype": "F32",
                "shape": [rows, cols],
                "data_offsets": [0, len]
            }
        })
        .to_string();
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&vec![0u8; len]).unwrap();
    }
}
