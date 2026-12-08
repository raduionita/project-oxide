//! Per-module quantization plans.
//!
//! A checkpoint is never uniformly quantized in practice: the embedding table
//! and the head dominate quality, norms want full precision, and the MLP can
//! usually take fewer bits than attention. A [`QuantPlan`] says which scheme
//! every tensor gets, and refuses a plan whose group size cannot divide a
//! module's row width.
//!
//! Modules are classified from the tensor name rather than from a hand-written
//! table per checkpoint, so a new vocabulary (`q_proj`, `wq`, `attn.q`, ...)
//! only needs one entry in [`ModuleClass::classify`].

use crate::affine::{Affine, QuantError, values_per_word};

/// What kind of module a tensor implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModuleClass {
    /// Token embedding table.
    Embedding,
    /// Q/K/V/O projection.
    Attention,
    /// Gate/up/down MLP projection.
    Mlp,
    /// Output head (`lm_head` / untied embedding).
    Head,
    /// Normalization weight (`RMSNorm` scale).
    Norm,
    /// Anything the classifier does not recognize.
    Other,
}

impl ModuleClass {
    /// Classifies one tensor name.
    ///
    /// Matching is on the final path segment, so `layers.3.mlp.down_proj.weight`
    /// and `layers.3.w_down` land in the same class.
    #[must_use]
    pub fn classify(name: &str) -> Self {
        // Drop the parameter suffix first: `...q_proj.weight` is a q
        // projection, not a `weight` module.
        let stem = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".bias"))
            .unwrap_or(name);
        let leaf = stem.rsplit('.').next().unwrap_or(stem);
        let lower = leaf.to_ascii_lowercase();
        let tail = |suffix: &str| lower == suffix || lower.ends_with(&format!("_{suffix}"));

        if lower.contains("embed") || lower.contains("wte") {
            return Self::Embedding;
        }
        if lower == "lm_head" || tail("lm_head") || lower.contains("output_layer") {
            return Self::Head;
        }
        if tail("norm") || lower.ends_with("_ln") || lower == "ln_f" || lower.ends_with("layernorm")
        {
            return Self::Norm;
        }
        if tail("gate") || tail("up") || tail("down") || tail("down_proj") || tail("gate_proj") {
            // `w_gate`/`w_up`/`w_down`, `gate_proj`, `down_proj`.
            return Self::Mlp;
        }
        if matches!(lower.as_str(), "wq" | "wk" | "wv" | "wo")
            || tail("q")
            || tail("k")
            || tail("v")
            || tail("o")
            || tail("q_proj")
            || tail("k_proj")
            || tail("v_proj")
            || tail("o_proj")
            || tail("qkv")
        {
            return Self::Attention;
        }
        Self::Other
    }
}

/// How a tensor is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Full-precision `f32` (norms, and any module pinned out of quantization).
    F32,
    /// Block affine quantization.
    Affine(Affine),
}

impl Scheme {
    /// Convenience: affine at `bits` with `group_size`.
    ///
    /// # Errors
    /// Returns [`QuantError`] for an unsupported width or a zero group size.
    pub fn affine(bits: u8, group_size: usize) -> Result<Self, QuantError> {
        Ok(Self::Affine(Affine::new(bits, group_size)?))
    }

    /// Bits per value before the scale/bias side channel, `32` for `f32`.
    #[must_use]
    pub fn bits(self) -> u8 {
        match self {
            Self::F32 => 32,
            Self::Affine(affine) => affine.bits,
        }
    }

    /// Whether this scheme stores raw `f32`.
    #[must_use]
    pub fn is_f32(self) -> bool {
        matches!(self, Self::F32)
    }
}

/// A plan: one default scheme per class, plus name overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantPlan {
    class: [Scheme; 6],
    overrides: Vec<(String, Scheme)>,
}

impl QuantPlan {
    /// A plan whose default is `f32` everywhere until a class is set.
    #[must_use]
    pub fn full_precision() -> Self {
        Self {
            class: [Scheme::F32; 6],
            overrides: Vec::new(),
        }
    }

    /// A plan that quantizes every linear class to one scheme and keeps norms
    /// in `f32`.
    ///
    /// Embeddings and the head are included: an MLX-style checkpoint quantizes
    /// them too, and keeping them separate is what overrides are for.
    ///
    /// # Errors
    /// Returns [`QuantError`] for an unsupported width or group size.
    pub fn uniform(bits: u8, group_size: usize) -> Result<Self, QuantError> {
        let scheme = Scheme::affine(bits, group_size)?;
        let mut plan = Self::full_precision();
        for class in [
            ModuleClass::Embedding,
            ModuleClass::Attention,
            ModuleClass::Mlp,
            ModuleClass::Head,
            ModuleClass::Other,
        ] {
            plan.class[class as usize] = scheme;
        }
        Ok(plan)
    }

    /// Sets the scheme for one class. Returns `self` for chaining.
    #[must_use]
    pub fn with(mut self, class: ModuleClass, scheme: Scheme) -> Self {
        self.class[class as usize] = scheme;
        self
    }

    /// Pins one tensor (exact name or path suffix) to `scheme`, overriding its
    /// class.
    ///
    /// Overrides are consulted before the class table, so a plan can keep the
    /// first two layers at higher precision without a per-layer rule language.
    #[must_use]
    pub fn pin(mut self, name: impl Into<String>, scheme: Scheme) -> Self {
        self.overrides.push((name.into(), scheme));
        self
    }

    /// Scheme for one tensor name.
    #[must_use]
    pub fn scheme_for(&self, name: &str) -> Scheme {
        for (pattern, scheme) in &self.overrides {
            if name == pattern || name.ends_with(pattern.as_str()) {
                return *scheme;
            }
        }
        self.class[ModuleClass::classify(name) as usize]
    }

    /// Bits per value the plan gives a tensor, `32` for full precision.
    #[must_use]
    pub fn bits_for(&self, name: &str) -> u8 {
        self.scheme_for(name).bits()
    }

    /// Every affine scheme mentioned by the plan, deduplicated.
    #[must_use]
    pub fn affine_schemes(&self) -> Vec<Affine> {
        let mut schemes: Vec<Affine> = self
            .class
            .iter()
            .chain(self.overrides.iter().map(|(_, scheme)| scheme))
            .filter_map(|scheme| match scheme {
                Scheme::Affine(affine) => Some(*affine),
                Scheme::F32 => None,
            })
            .collect();
        schemes.sort_by_key(|affine| (affine.bits, affine.group_size));
        schemes.dedup();
        schemes
    }

    /// Checks that every affine group divides `cols`.
    ///
    /// # Errors
    /// Returns [`QuantError::Config`] naming the tensor and the offending
    /// geometry. A group that does not divide the row would make the last
    /// group of every row straddle into the next, which the packed layout
    /// cannot express.
    pub fn validate(&self, name: &str, cols: usize) -> Result<(), QuantError> {
        let Scheme::Affine(affine) = self.scheme_for(name) else {
            return Ok(());
        };
        if cols == 0 || cols % affine.group_size != 0 {
            return Err(QuantError::Config(format!(
                "{name}: {cols} columns do not divide into groups of {}",
                affine.group_size
            )));
        }
        // A kernel reads a group with a 16-byte (`uint4`) load, so the group
        // must be a whole number of those blocks.
        let per_word = values_per_word(affine.bits).unwrap_or(1);
        if affine.group_size % (4 * per_word) != 0 {
            return Err(QuantError::Config(format!(
                "{name}: group {} is not a multiple of {} (four {}-bit words); uint4 blocks would straddle groups",
                affine.group_size,
                4 * per_word,
                affine.bits
            )));
        }
        Ok(())
    }

    /// Bytes a `rows × cols` tensor occupies under this plan.
    ///
    /// The side channel is counted at `f32` precision, matching
    /// [`crate::Quantized::bytes`], so the number is the plan's honest
    /// footprint rather than the nominal bit width.
    #[must_use]
    pub fn bytes_for(&self, name: &str, rows: usize, cols: usize) -> u64 {
        let elements = (rows as u64) * (cols as u64);
        match self.scheme_for(name) {
            Scheme::F32 => elements * 4,
            Scheme::Affine(affine) => {
                let per_word = values_per_word(affine.bits).unwrap_or(1) as u64;
                let words = elements.div_ceil(per_word);
                let groups = elements.div_ceil(affine.group_size as u64);
                words * 4 + groups * 8
            }
        }
    }

    /// Bits per stored value for a `rows × cols` tensor, side channel included.
    #[must_use]
    pub fn effective_bits(&self, name: &str, rows: usize, cols: usize) -> f64 {
        let elements = (rows as u64) * (cols as u64);
        if elements == 0 {
            return 0.0;
        }
        self.bytes_for(name, rows, cols) as f64 * 8.0 / elements as f64
    }
}

impl Default for QuantPlan {
    fn default() -> Self {
        Self::full_precision()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_real_checkpoint_names() {
        for (name, want) in [
            ("model.embed_tokens.weight", ModuleClass::Embedding),
            ("token_embedding", ModuleClass::Embedding),
            ("layers.0.self_attn.q_proj.weight", ModuleClass::Attention),
            ("layers.0.self_attn.o_proj.weight", ModuleClass::Attention),
            ("layers.0.wq", ModuleClass::Attention),
            ("layers.0.mlp.down_proj.weight", ModuleClass::Mlp),
            ("layers.0.w_down", ModuleClass::Mlp),
            ("layers.0.input_layernorm.weight", ModuleClass::Norm),
            ("layers.0.attn_norm", ModuleClass::Norm),
            ("final_norm", ModuleClass::Norm),
            ("lm_head.weight", ModuleClass::Head),
            ("output_layer.weight", ModuleClass::Head),
        ] {
            assert_eq!(ModuleClass::classify(name), want, "{name}");
        }
    }

    #[test]
    fn a_heterogeneous_plan_routes_each_module() {
        let plan = QuantPlan::uniform(4, 64)
            .unwrap()
            .with(ModuleClass::Mlp, Scheme::affine(6, 40).unwrap())
            .with(ModuleClass::Head, Scheme::affine(8, 64).unwrap())
            .with(ModuleClass::Norm, Scheme::F32);

        assert_eq!(plan.bits_for("layers.0.self_attn.q_proj.weight"), 4);
        assert_eq!(plan.bits_for("layers.0.mlp.down_proj.weight"), 6);
        assert_eq!(plan.bits_for("lm_head.weight"), 8);
        assert_eq!(plan.bits_for("layers.0.input_layernorm.weight"), 32);
        assert_eq!(plan.bits_for("model.embed_tokens.weight"), 4);

        // A pin beats the class table, including for a whole-layer prefix.
        let pinned = plan.clone().pin(
            "layers.0.mlp.down_proj.weight",
            Scheme::affine(8, 64).unwrap(),
        );
        assert_eq!(pinned.bits_for("layers.0.mlp.down_proj.weight"), 8);
        assert_eq!(pinned.bits_for("layers.1.mlp.down_proj.weight"), 6);

        let schemes = plan.affine_schemes();
        assert_eq!(
            schemes,
            vec![
                Affine::new(4, 64).unwrap(),
                Affine::new(6, 40).unwrap(),
                Affine::new(8, 64).unwrap()
            ]
        );
    }

    #[test]
    fn unknown_modules_fall_back_to_other() {
        let plan = QuantPlan::uniform(4, 32).unwrap();
        assert_eq!(plan.bits_for("something.unrecognised"), 4);
        assert_eq!(
            QuantPlan::full_precision().bits_for("something.unrecognised"),
            32
        );
    }

    #[test]
    fn a_group_that_does_not_divide_cols_is_rejected() {
        let plan = QuantPlan::uniform(4, 64).unwrap();
        assert!(plan.validate("wq", 4096).is_ok());
        let bad = plan.validate("wq", 4090).unwrap_err();
        assert!(matches!(bad, QuantError::Config(message) if message.contains("4090")));

        // 2-bit needs groups of 64 values to fill four words.
        let narrow = QuantPlan::uniform(2, 16).unwrap();
        assert!(narrow.validate("wq", 128).is_err());
        assert!(
            QuantPlan::uniform(2, 64)
                .unwrap()
                .validate("wq", 128)
                .is_ok()
        );
    }

    #[test]
    fn effective_bits_match_the_storage_arithmetic() {
        let scheme = Affine::new(4, 64).unwrap();
        let plan = QuantPlan::uniform(4, 64).unwrap();
        let (rows, cols) = (64usize, 256usize);

        // The same tensor through the concrete quantizer.
        let values: Vec<f32> = (0..rows * cols).map(|value| value as f32 * 0.001).collect();
        let quantized = scheme.quantize(&values).unwrap();
        assert_eq!(
            plan.bytes_for("wq", rows, cols),
            quantized.bytes() as u64,
            "plan arithmetic must match the quantizer"
        );
        // 4 bits + 8 bytes per 64 values = 5 bits effective.
        let bits = plan.effective_bits("wq", rows, cols);
        assert!((bits - 5.0).abs() < 0.01, "{bits}");
    }

    #[test]
    fn full_precision_plans_cost_four_bytes_per_value() {
        let plan = QuantPlan::full_precision();
        assert_eq!(plan.bytes_for("wq", 8, 16), 8 * 16 * 4);
        assert_eq!(plan.effective_bits("wq", 8, 16), 32.0);
        assert_eq!(plan.affine_schemes(), Vec::<Affine>::new());
    }
}
