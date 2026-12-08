//! Code-path registry and selection.
//!
//! Every executable path is registered against a key: model architecture,
//! structural variant, quantization plan, GPU family, Metal major and OS major.
//! Selection is deterministic and reported. When nothing matches, the engine
//! refuses with a field-level mismatch list instead of silently running a
//! slower path.
//!
//! Before the first model update lands, the registry contains only the generic
//! dense-attention reference path. Model updates register their optimized
//! paths here; the fastest available path is chosen once performance work
//! starts (Update 1.3.0).

use std::fmt::Write as _;

use oxide_io::{ModelFingerprint, StructureFingerprint};

/// Everything that determines whether a path may run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryKey {
    pub arch: String,
    pub variant: String,
    /// Digest of the graph switches, so a checkpoint that sets one the path lacks is refused.
    pub graph: String,
    pub quant_plan: String,
    pub gpu_family: String,
    pub metal_major: u32,
    pub os_major: u32,
}

impl RegistryKey {
    /// Build the key from a fingerprint plus host facts.
    pub fn from_fingerprint(
        fingerprint: &ModelFingerprint,
        gpu_family: impl Into<String>,
        metal_major: u32,
        os_major: u32,
    ) -> Self {
        Self {
            arch: fingerprint.arch.clone(),
            variant: structural_variant(&fingerprint.structure),
            graph: fingerprint.structure.graph.digest(),
            quant_plan: quant_plan(fingerprint),
            gpu_family: gpu_family.into(),
            metal_major,
            os_major,
        }
    }
}

/// Structural variant label used in registry keys.
///
/// Examples: `dense-attention`, `dense-gdn`, `moe256x8-gdn`,
/// `moe512x10-gdn`.
#[must_use]
pub fn structural_variant(structure: &StructureFingerprint) -> String {
    let mixer = if structure.recurrent_layers > 0 {
        "gdn"
    } else {
        "attention"
    };
    if structure.moe {
        format!(
            "moe{}x{}-{mixer}",
            structure.experts, structure.experts_per_tok
        )
    } else {
        format!("dense-{mixer}")
    }
}

/// Canonical quantization descriptor, e.g. `affine4-g64-affine` or `none`.
#[must_use]
pub fn quant_plan(fingerprint: &ModelFingerprint) -> String {
    fingerprint.quant.as_ref().map_or_else(
        || "none".to_string(),
        |quant| format!("affine{}-g{}-{}", quant.bits, quant.group_size, quant.mode),
    )
}

/// One executable path in the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodePath {
    /// Stable id, e.g. `qwen3.8-27b/dense-gdn/affine4-g64@apple9/v1`.
    pub id: String,
    /// Architecture this path implements, or `*` for the generic reference.
    pub arch: String,
    /// Structural variant, or `*`.
    pub variant: String,
    /// Accepted graph digests; `*` accepts any.
    pub graphs: Vec<String>,
    /// Accepted quant plans; `*` accepts any.
    pub quant_plans: Vec<String>,
    /// Accepted GPU families; `*` accepts any.
    pub gpu_families: Vec<String>,
    /// Minimum Metal major version.
    pub min_metal_major: u32,
    /// Minimum macOS major version.
    pub min_os_major: u32,
    /// True only for the generic dense-attention reference path.
    pub reference: bool,
    /// Update that introduces the path, e.g. `1.0.0`.
    pub update: String,
}

impl CodePath {
    /// The generic dense-attention reference path.
    #[must_use]
    pub fn reference() -> Self {
        Self {
            id: "reference/dense-attention/any@any/v1".into(),
            arch: "*".into(),
            variant: "dense-attention".into(),
            graphs: vec!["*".into()],
            quant_plans: vec!["*".into()],
            gpu_families: vec!["*".into()],
            min_metal_major: 0,
            min_os_major: 0,
            reference: true,
            update: "0.2.0".into(),
        }
    }

    /// The `Qwen4-35B-A3B` `MoE` + GDN runtime path.
    #[must_use]
    pub fn qwen4() -> Self {
        Self {
            id: "moe256x8-gdn/hc4+ple/affine4-g64-affine@apple9/v1".into(),
            arch: "qwen4_moe_text".into(),
            variant: "moe256x8-gdn".into(),
            graphs: vec!["b0cd2df66c5701a0".into()],
            quant_plans: vec!["affine4-g64-affine".into()],
            gpu_families: vec!["Apple9".into(), "Apple10".into()],
            min_metal_major: 4,
            min_os_major: 26,
            reference: false,
            update: "1.0.0".into(),
        }
    }

    /// Field-level reasons this path cannot serve `key`.
    #[must_use]
    pub fn mismatches(&self, key: &RegistryKey) -> Vec<Mismatch> {
        let mut out = Vec::new();
        if self.arch != "*" && self.arch != key.arch {
            out.push(Mismatch::new("arch", &key.arch, &self.arch));
        }
        if self.variant != "*" && self.variant != key.variant {
            out.push(Mismatch::new("variant", &key.variant, &self.variant));
        }
        // A flag the path does not implement is a refusal, never a silent fallback.
        if !self
            .graphs
            .iter()
            .any(|graph| graph == "*" || graph == &key.graph)
        {
            out.push(Mismatch::new("graph", &key.graph, &self.graphs.join("|")));
        }
        if !self
            .quant_plans
            .iter()
            .any(|plan| plan == "*" || plan == &key.quant_plan)
        {
            out.push(Mismatch::new(
                "quant_plan",
                &key.quant_plan,
                &self.quant_plans.join("|"),
            ));
        }
        if !self
            .gpu_families
            .iter()
            .any(|family| family == "*" || family == &key.gpu_family)
        {
            out.push(Mismatch::new(
                "gpu_family",
                &key.gpu_family,
                &self.gpu_families.join("|"),
            ));
        }
        if key.metal_major < self.min_metal_major {
            out.push(Mismatch::new(
                "metal_major",
                &key.metal_major.to_string(),
                &format!(">= {}", self.min_metal_major),
            ));
        }
        if key.os_major < self.min_os_major {
            out.push(Mismatch::new(
                "os_major",
                &key.os_major.to_string(),
                &format!(">= {}", self.min_os_major),
            ));
        }
        out
    }
}

/// One reason a path was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub field: &'static str,
    pub wanted: String,
    pub offered: String,
}

impl Mismatch {
    fn new(field: &'static str, wanted: &str, offered: &str) -> Self {
        Self {
            field,
            wanted: wanted.to_string(),
            offered: offered.to_string(),
        }
    }
}

/// Outcome of selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionKind {
    /// A non-reference path matched exactly.
    Exact,
    /// Only the generic reference path matched, and fallback was allowed.
    Fallback,
    /// Nothing can run this key.
    Refused,
}

/// Selection result plus the evidence behind it.
#[derive(Debug, Clone)]
pub struct SelectionReport {
    pub key: RegistryKey,
    pub chosen: Option<CodePath>,
    pub kind: SelectionKind,
    pub mismatches: Vec<Mismatch>,
}

impl SelectionReport {
    /// Whether execution must stop.
    #[must_use]
    pub fn is_refused(&self) -> bool {
        self.kind == SelectionKind::Refused
    }

    /// Chosen path id, if any.
    #[must_use]
    pub fn chosen_id(&self) -> Option<&str> {
        self.chosen.as_ref().map(|path| path.id.as_str())
    }

    /// Human-readable report for `oxide run` and logs.
    #[must_use]
    pub fn render(&self) -> String {
        let key = &self.key;
        let mut out = format!(
            "requested    arch={} variant={} quant={} gpu={} metal={} os={}\n",
            key.arch, key.variant, key.quant_plan, key.gpu_family, key.metal_major, key.os_major
        );
        match (&self.chosen, self.kind) {
            (Some(path), SelectionKind::Exact) => {
                let _ = writeln!(
                    out,
                    "selected     {} (exact, update {})",
                    path.id, path.update
                );
            }
            (Some(path), SelectionKind::Fallback) => {
                let _ = writeln!(
                    out,
                    "selected     {} (reference fallback, update {})",
                    path.id, path.update
                );
            }
            _ => {
                out.push_str("refused      no code path matches this model\n");
                for mismatch in &self.mismatches {
                    let _ = writeln!(
                        out,
                        "  {:<12} want {}, path offers {}",
                        mismatch.field, mismatch.wanted, mismatch.offered
                    );
                }
            }
        }
        out
    }
}

/// Registered paths, in deterministic order.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    paths: Vec<CodePath>,
}

impl Registry {
    /// The minimal registry shipped with Update 0.2.0.
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            paths: vec![CodePath::reference(), CodePath::qwen4()],
        }
    }

    /// Build a registry from explicit paths (tests, model updates).
    #[must_use]
    pub fn with(paths: Vec<CodePath>) -> Self {
        Self { paths }
    }

    /// Registered paths.
    #[must_use]
    pub fn paths(&self) -> &[CodePath] {
        &self.paths
    }

    /// Select a path for `key`.
    ///
    /// Order: exact non-reference match, then — only when
    /// `allow_reference_fallback` is set — the generic reference path, then
    /// refusal. On refusal the mismatch list describes the closest candidate.
    #[must_use]
    pub fn select(&self, key: &RegistryKey, allow_reference_fallback: bool) -> SelectionReport {
        let mut exact: Vec<&CodePath> = self
            .paths
            .iter()
            .filter(|path| !path.reference && path.mismatches(key).is_empty())
            .collect();
        exact.sort_by(|left, right| left.id.cmp(&right.id));
        if let Some(path) = exact.first() {
            return SelectionReport {
                key: key.clone(),
                chosen: Some((*path).clone()),
                kind: SelectionKind::Exact,
                mismatches: Vec::new(),
            };
        }

        if allow_reference_fallback {
            let mut fallback: Vec<&CodePath> = self
                .paths
                .iter()
                .filter(|path| path.reference && path.mismatches(key).is_empty())
                .collect();
            fallback.sort_by(|left, right| left.id.cmp(&right.id));
            if let Some(path) = fallback.first() {
                return SelectionReport {
                    key: key.clone(),
                    chosen: Some((*path).clone()),
                    kind: SelectionKind::Fallback,
                    mismatches: Vec::new(),
                };
            }
        } else if self
            .paths
            .iter()
            .any(|path| path.reference && path.mismatches(key).is_empty())
        {
            // The reference path matches but the caller did not opt in. Report
            // the missing flag instead of an empty mismatch list.
            return SelectionReport {
                key: key.clone(),
                chosen: None,
                kind: SelectionKind::Refused,
                mismatches: vec![Mismatch::new(
                    "fallback",
                    "--allow-reference-fallback",
                    "disabled",
                )],
            };
        }

        let best = self
            .paths
            .iter()
            .filter(|path| !path.reference)
            .min_by_key(|path| (path.mismatches(key).len(), path.id.clone()))
            .or_else(|| {
                self.paths
                    .iter()
                    .min_by_key(|path| (path.mismatches(key).len(), path.id.clone()))
            });
        let mismatches = best.map_or_else(
            || {
                vec![Mismatch::new(
                    "arch",
                    &key.arch,
                    "no path registered; Update 1.x adds model paths",
                )]
            },
            |path| path.mismatches(key),
        );
        SelectionReport {
            key: key.clone(),
            chosen: None,
            kind: SelectionKind::Refused,
            mismatches,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_io::GraphFlags;

    fn structure(recurrent: usize, experts: usize, top: usize) -> StructureFingerprint {
        StructureFingerprint {
            hidden_size: 2048,
            intermediate_size: 8192,
            moe_intermediate_size: None,
            num_layers: 64,
            attention_layers: 64 - recurrent,
            recurrent_layers: recurrent,
            layer_pattern: String::new(),
            num_attention_heads: 24,
            num_kv_heads: 4,
            head_dim: 256,
            vocab_size: 248_320,
            max_position_embeddings: 131_072,
            experts,
            experts_per_tok: top,
            moe: experts > 1,
            ple: false,
            tie_embeddings: false,
            rope: None,
            graph: GraphFlags::default(),
        }
    }

    fn key() -> RegistryKey {
        RegistryKey {
            arch: "qwen3_5_text".into(),
            variant: "dense-gdn".into(),
            graph: "0000000000000000".into(),
            quant_plan: "affine4-g64-affine".into(),
            gpu_family: "Apple9".into(),
            metal_major: 4,
            os_major: 27,
        }
    }

    #[test]
    fn matching_reference_without_fallback_reports_the_flag() {
        let mut key = key();
        key.arch = "reference".into();
        key.variant = "dense-attention".into();
        let report = Registry::builtin().select(&key, false);
        assert!(report.is_refused());
        assert_eq!(report.mismatches.len(), 1);
        assert_eq!(report.mismatches[0].field, "fallback");
        assert_eq!(report.mismatches[0].wanted, "--allow-reference-fallback");
        assert_eq!(report.mismatches[0].offered, "disabled");
    }

    fn path(id: &str, variant: &str, update: &str) -> CodePath {
        CodePath {
            id: id.into(),
            arch: "qwen3_5_text".into(),
            variant: variant.into(),
            graphs: vec!["*".into()],
            quant_plans: vec!["affine4-g64-affine".into()],
            gpu_families: vec!["Apple9".into(), "Apple10".into()],
            min_metal_major: 4,
            min_os_major: 26,
            reference: false,
            update: update.into(),
        }
    }

    #[test]
    fn variant_labels_follow_plan_naming() {
        assert_eq!(structural_variant(&structure(0, 1, 1)), "dense-attention");
        assert_eq!(structural_variant(&structure(48, 1, 1)), "dense-gdn");
        assert_eq!(structural_variant(&structure(30, 256, 8)), "moe256x8-gdn");
        assert_eq!(structural_variant(&structure(36, 512, 10)), "moe512x10-gdn");
    }

    #[test]
    fn a_graph_the_path_lacks_is_refused() {
        let mut key = key();
        key.graph = "1111111111111111".into();
        let mut served = path(
            "qwen3.5-27b/dense-gdn/affine4@apple9/v1",
            "dense-gdn",
            "1.1.0",
        );
        served.graphs = vec!["2222222222222222".into()];
        let registry = Registry::with(vec![served]);
        let report = registry.select(&key, false);
        assert!(report.is_refused());
        assert!(report.mismatches.iter().any(|m| m.field == "graph"));
    }

    #[test]
    fn exact_match_wins_over_reference() {
        let registry = Registry::with(vec![
            CodePath::reference(),
            path("qwen3.8-27b/dense-gdn/v1", "dense-gdn", "1.0.0"),
        ]);
        let report = registry.select(&key(), false);
        assert_eq!(report.kind, SelectionKind::Exact);
        assert_eq!(report.chosen_id(), Some("qwen3.8-27b/dense-gdn/v1"));
    }

    #[test]
    fn reference_is_only_used_when_allowed() {
        let registry = Registry::with(vec![CodePath::reference()]);
        assert_eq!(registry.select(&key(), false).kind, SelectionKind::Refused);
        let allowed = registry.select(&key(), true);
        // The reference path is dense-attention only.
        assert_eq!(allowed.kind, SelectionKind::Refused);
        assert_eq!(allowed.mismatches[0].field, "variant");

        let mut dense = key();
        dense.variant = "dense-attention".into();
        assert_eq!(registry.select(&dense, false).kind, SelectionKind::Refused);
        assert_eq!(registry.select(&dense, true).kind, SelectionKind::Fallback);
    }

    #[test]
    fn refusal_reports_every_field() {
        let registry = Registry::with(vec![path("qwen3.8-27b/dense-gdn/v1", "dense-gdn", "1.0.0")]);
        let mut host = key();
        host.quant_plan = "affine2-g64-affine".into();
        host.gpu_family = "Apple8".into();
        host.metal_major = 3;
        host.os_major = 15;
        let report = registry.select(&host, false);
        assert!(report.is_refused());
        let fields: Vec<_> = report
            .mismatches
            .iter()
            .map(|mismatch| mismatch.field)
            .collect();
        assert_eq!(
            fields,
            vec!["quant_plan", "gpu_family", "metal_major", "os_major"]
        );
        assert!(report.render().contains("refused"));
    }

    #[test]
    fn empty_registry_refuses_with_arch_detail() {
        let report = Registry::default().select(&key(), true);
        assert!(report.is_refused());
        assert_eq!(report.mismatches.len(), 1);
        assert_eq!(report.mismatches[0].field, "arch");
    }
}
