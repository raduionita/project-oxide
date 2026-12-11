//! Per-family residency strategies.
//!
//! A family declares which stores are resident, cacheable, streamed or
//! spillable, and the floor and cap every store must respect. The estimator
//! feeds the bytes; this module owns the policy.

use std::fmt;

use oxide_tensor::Bytes;

use crate::config::ModelConfig;
use crate::estimate::LoadEstimate;

/// Model family that decides the residency policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Dense transformer, no routing and no PLE table.
    Dense,
    /// Routed experts, no PLE table.
    Moe,
    /// Routed experts plus a stream-only PLE table.
    MoePle,
    /// Sparse or sliding-window attention with a dense FFN.
    SparseAttention,
    /// Multi-head latent attention with a compressed KV cache.
    Mla,
}

impl Family {
    /// Classifies a config, preferring the most specific family.
    #[must_use]
    pub fn detect(config: &ModelConfig) -> Self {
        let mut tags = String::from(&config.model_type);
        for arch in &config.architectures {
            tags.push(' ');
            tags.push_str(arch);
        }
        tags.make_ascii_lowercase();
        let mla = tags.contains("mla")
            || tags.contains("deepseek")
            || config.extra.contains_key("kv_lora_rank")
            || config.extra.contains_key("q_lora_rank");
        let sparse = tags.contains("sparse")
            || tags.contains("sliding")
            || config.extra.contains_key("sparse_attention_config")
            || config.extra.contains_key("sliding_window");
        if config.is_moe() {
            if config.has_ple()
                || config.ple_embed_dim.is_some()
                || config.ngram_vocab_size_base.is_some()
            {
                Self::MoePle
            } else {
                Self::Moe
            }
        } else if mla {
            Self::Mla
        } else if sparse {
            Self::SparseAttention
        } else {
            Self::Dense
        }
    }

    /// Short stable label for listings.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Moe => "moe",
            Self::MoePle => "moe-ple",
            Self::SparseAttention => "sparse-attention",
            Self::Mla => "mla",
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One memory store a strategy has to place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Store {
    /// Attention weights; resident on every family.
    AttentionWeights,
    /// Recurrent or GDN weights; resident on every family.
    RecurrentWeights,
    /// Embeddings, LM head, norms and shared blocks; resident.
    SharedWeights,
    /// Routed expert weights; cacheable or streamed.
    Experts,
    /// PLE / n-gram table; always streamed.
    Ple,
    /// Paged KV cache; spillable, never streamed during decode.
    Kv,
    /// Per-token scratch and recurrent state; resident.
    Scratch,
    /// Host caches and spill store; grows into measured headroom.
    Cache,
}

impl Store {
    /// Short label for diagnostics.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::AttentionWeights => "attention",
            Self::RecurrentWeights => "recurrent",
            Self::SharedWeights => "shared",
            Self::Experts => "experts",
            Self::Ple => "ple",
            Self::Kv => "kv",
            Self::Scratch => "scratch",
            Self::Cache => "cache",
        }
    }
}

/// How a store may be placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Pinned for the whole run.
    Resident,
    /// Admitted by policy and evicted under pressure.
    Cacheable,
    /// Read from SSD on demand; never resident.
    Streamed,
    /// Resident pages may be written to disk and reloaded.
    Spillable,
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Resident => "resident",
            Self::Cacheable => "cacheable",
            Self::Streamed => "streamed",
            Self::Spillable => "spillable",
        })
    }
}

/// Placement for one store, with its floor and cap in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorePlan {
    pub store: Store,
    pub tier: Tier,
    /// Bytes the store owns in total.
    pub bytes: Bytes,
    /// Bytes that must be resident for the run to start.
    pub floor: Bytes,
    /// Maximum bytes the store may hold at runtime.
    pub cap: Bytes,
}

impl StorePlan {
    fn new(store: Store, tier: Tier, bytes: Bytes, floor: Bytes, cap: Bytes) -> Self {
        let cap = cap.min(bytes);
        let floor = floor.min(cap);
        Self {
            store,
            tier,
            bytes,
            floor,
            cap,
        }
    }

    fn resident(store: Store, bytes: Bytes) -> Self {
        Self::new(store, Tier::Resident, bytes, bytes, bytes)
    }

    fn streamed(store: Store, bytes: Bytes) -> Self {
        Self::new(store, Tier::Streamed, bytes, Bytes::ZERO, Bytes::ZERO)
    }
}

/// Full placement for one model.
#[derive(Debug, Clone)]
pub struct ResidencyStrategy {
    pub family: Family,
    pub budget: Bytes,
    pub stores: Vec<StorePlan>,
}

impl ResidencyStrategy {
    /// Builds the strategy for an estimate.
    #[must_use]
    pub fn from_estimate(estimate: &LoadEstimate) -> Self {
        let weights = &estimate.weights;
        let family = Family::detect(&estimate.config);
        let mut stores = Vec::with_capacity(8);

        // Dense weights split by layer kind, so attention and recurrence are visible.
        stores.push(StorePlan::resident(
            Store::AttentionWeights,
            weights.attention,
        ));
        stores.push(StorePlan::resident(
            Store::RecurrentWeights,
            weights.recurrent,
        ));
        let shared = weights.shared() + weights.embeddings + weights.lm_head + weights.other;
        stores.push(StorePlan::resident(Store::SharedWeights, shared));

        if weights.experts > Bytes::ZERO {
            let tier = if estimate.expert_fraction >= 0.995 {
                Tier::Resident
            } else if estimate.resident_experts > Bytes::ZERO {
                Tier::Cacheable
            } else {
                Tier::Streamed
            };
            stores.push(StorePlan::new(
                Store::Experts,
                tier,
                weights.experts,
                estimate.resident_experts,
                estimate.expert_budget,
            ));
        }
        if weights.ple > Bytes::ZERO {
            stores.push(StorePlan::streamed(Store::Ple, weights.ple));
        }
        if estimate.kv > Bytes::ZERO {
            stores.push(StorePlan::new(
                Store::Kv,
                Tier::Spillable,
                estimate.kv,
                Bytes::ZERO,
                estimate.kv,
            ));
        }
        stores.push(StorePlan::resident(Store::Scratch, estimate.scratch));

        // Host caches and the spill store may use whatever the caps leave.
        let committed = stores
            .iter()
            .fold(Bytes::ZERO, |sum, plan| sum.saturating_add(plan.cap));
        let spare = estimate.budget.saturating_sub(committed);
        if spare > Bytes::ZERO {
            stores.push(StorePlan::new(
                Store::Cache,
                Tier::Spillable,
                spare,
                Bytes::ZERO,
                spare,
            ));
        }

        Self {
            family,
            budget: estimate.budget,
            stores,
        }
    }

    /// Plan for one store, when present.
    #[must_use]
    pub fn store(&self, store: Store) -> Option<&StorePlan> {
        self.stores.iter().find(|plan| plan.store == store)
    }

    /// Bytes that must fit before load.
    #[must_use]
    pub fn floor(&self) -> Bytes {
        self.stores
            .iter()
            .fold(Bytes::ZERO, |sum, plan| sum.saturating_add(plan.floor))
    }

    /// Bytes the strategy may hold at peak.
    #[must_use]
    pub fn cap(&self) -> Bytes {
        self.stores
            .iter()
            .fold(Bytes::ZERO, |sum, plan| sum.saturating_add(plan.cap))
    }

    /// Checks the invariants a strategy must satisfy.
    ///
    /// # Errors
    /// Returns a human-readable reason when a plan is inconsistent.
    pub fn validate(&self) -> Result<(), String> {
        for plan in &self.stores {
            if plan.floor > plan.cap {
                return Err(format!(
                    "{} floor {} exceeds cap {}",
                    plan.store.label(),
                    plan.floor,
                    plan.cap
                ));
            }
            if plan.cap > plan.bytes {
                return Err(format!(
                    "{} cap {} exceeds its {} bytes",
                    plan.store.label(),
                    plan.cap,
                    plan.bytes
                ));
            }
        }
        if self.floor() > self.budget {
            return Err(format!(
                "strategy floor {} exceeds budget {}",
                self.floor(),
                self.budget
            ));
        }
        Ok(())
    }
}

impl fmt::Display for ResidencyStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "residency    {} · floor {} of {} · cap {}",
            self.family,
            self.floor(),
            self.budget,
            self.cap()
        )?;
        for plan in &self.stores {
            writeln!(
                f,
                "  {:<10} {:>9} {:<10} floor {:>9} cap {:>9}",
                plan.store.label(),
                plan.bytes,
                plan.tier,
                plan.floor,
                plan.cap
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(json: &str) -> ModelConfig {
        serde_json::from_str(json).unwrap()
    }

    fn dense() -> ModelConfig {
        config(
            r#"{"model_type":"test_dense","hidden_size":256,"intermediate_size":512,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "head_dim":64,"vocab_size":1024}"#,
        )
    }

    fn moe(ple: bool) -> ModelConfig {
        let ple = if ple {
            r#","ple_embed_dim":32,"ngram_vocab_size_base":512"#
        } else {
            ""
        };
        config(&format!(
            r#"{{"model_type":"test_moe","hidden_size":256,"intermediate_size":512,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "head_dim":64,"vocab_size":1024,"num_experts":8,
                "num_experts_per_tok":2,"moe_intermediate_size":128{ple}}}"#
        ))
    }

    #[test]
    fn detects_the_five_families() {
        assert_eq!(Family::detect(&dense()), Family::Dense);
        assert_eq!(Family::detect(&moe(false)), Family::Moe);
        assert_eq!(Family::detect(&moe(true)), Family::MoePle);
        let mut sparse = dense();
        sparse.extra.insert("sliding_window".into(), 4096.into());
        assert_eq!(Family::detect(&sparse), Family::SparseAttention);
        let mut mla = dense();
        mla.model_type = "deepseek_v3".into();
        assert_eq!(Family::detect(&mla), Family::Mla);
    }

    fn estimate_for(cfg: &ModelConfig, budget: Bytes) -> LoadEstimate {
        let limits = crate::MemoryLimits::new(budget, None);
        let weights = crate::estimate::estimate_weights(cfg, None);
        let kv = crate::estimate::kv_bytes(cfg, 4096, 1);
        let scratch = crate::estimate::scratch_bytes(cfg, 1);
        let resident_required = weights.pinned() + kv + scratch;
        let expert_budget = budget.saturating_sub(resident_required);
        let resident_experts = weights.experts.min(expert_budget);
        let fraction = if weights.experts.0 == 0 {
            1.0
        } else {
            resident_experts.0 as f32 / weights.experts.0 as f32
        };
        LoadEstimate {
            model_name: "test".into(),
            model_path: std::path::PathBuf::new(),
            config: cfg.clone(),
            weights,
            vision: Bytes::ZERO,
            vision_tensors: 0,
            limits: Some(limits),
            context: 4096,
            ram: budget,
            kv,
            kv_by_context: std::collections::BTreeMap::new(),
            scratch,
            ple_resident: Bytes::ZERO,
            budget,
            resident_required,
            expert_budget,
            resident_experts,
            expert_fraction: fraction,
            predicted_hit: 1.0,
            predicted_tps: (1.0, 1.0),
            predicted_ttft_s: (1.0, 1.0),
            fit: crate::FitClass::Resident,
            confidence: crate::Confidence::Estimate,
            notes: Vec::new(),
        }
    }

    #[test]
    fn a_moe_ple_strategy_keeps_ple_streamed_and_experts_capped() {
        let estimate = estimate_for(&moe(true), Bytes::from_gib(8.0));
        let strategy = ResidencyStrategy::from_estimate(&estimate);
        assert_eq!(strategy.family, Family::MoePle);
        let ple = strategy.store(Store::Ple).unwrap();
        assert_eq!(ple.tier, Tier::Streamed);
        assert_eq!(ple.floor, Bytes::ZERO);
        assert_eq!(ple.cap, Bytes::ZERO);
        let experts = strategy.store(Store::Experts).unwrap();
        assert!(experts.floor <= experts.cap);
        assert!(experts.cap <= experts.bytes);
        strategy.validate().unwrap();
    }

    #[test]
    fn a_dense_strategy_has_no_expert_or_ple_store() {
        let estimate = estimate_for(&dense(), Bytes::from_gib(8.0));
        let strategy = ResidencyStrategy::from_estimate(&estimate);
        assert_eq!(strategy.family, Family::Dense);
        assert!(strategy.store(Store::Experts).is_none());
        assert!(strategy.store(Store::Ple).is_none());
        strategy.validate().unwrap();
    }

    #[test]
    fn floors_fit_the_budget_and_caps_never_exceed_bytes() {
        for (cfg, budget) in [
            (dense(), Bytes::from_gib(1.0)),
            (moe(false), Bytes::from_gib(1.0)),
            (moe(true), Bytes::from_gib(1.0)),
        ] {
            let estimate = estimate_for(&cfg, budget);
            let strategy = ResidencyStrategy::from_estimate(&estimate);
            strategy.validate().unwrap();
            assert!(strategy.floor() <= budget);
            for plan in &strategy.stores {
                assert!(plan.floor <= plan.cap);
                assert!(plan.cap <= plan.bytes);
            }
        }
    }
}
