//! One memory snapshot, three frontends.
//!
//! The CLI, the TUI and the Tauri window all render [`MemorySnapshot`]; none of
//! them do their own arithmetic. The numbers come from the loader estimate
//! (what *will* be resident) plus the kernel's live headroom (what is actually
//! available right now).

use oxide_io::Bytes;
use oxide_io::{FitClass, LoadEstimate};
use oxide_metal::MemoryInfo;
use std::fmt;
use std::fmt::Write as _;

/// What the engine currently holds, by residency class.
#[derive(Debug, Clone)]
pub struct MemorySnapshot {
    /// Installed RAM.
    pub total: Bytes,
    /// Headroom reported by the kernel.
    pub available: Bytes,
    /// Share of RAM Oxide allows itself.
    pub budget: Bytes,
    /// Dense weights, embeddings, norms, `lm_head`.
    pub dense: Bytes,
    /// Expert weights with a resident slot.
    pub experts_resident: Bytes,
    /// Expert weights that must be read from SSD on demand.
    pub experts_streamed: Bytes,
    /// KV pages (and recurrent state) at the current context.
    pub kv: Bytes,
    /// PLE / n-gram table kept in RAM, zero when streamed.
    pub ple: Bytes,
    /// PLE / n-gram table read through the host row cache.
    pub ple_streamed: Bytes,
    /// Activations, logits and per-step scratch.
    pub scratch: Bytes,
    /// Context length this snapshot was computed for.
    pub context: u32,
    /// Residency verdict.
    pub fit: FitClass,
    /// Predicted decode throughput range, tok/s.
    pub predicted_tps: (f32, f32),
    /// Predicted expert-cache hit rate, 0..=1.
    pub hit: f32,
}

impl MemorySnapshot {
    /// Live-only snapshot: no model loaded.
    pub fn live(budget: Bytes) -> oxide_metal::Result<Self> {
        let info = MemoryInfo::read()?;
        Ok(Self {
            total: Bytes(info.total),
            available: Bytes(info.available),
            budget,
            dense: Bytes::ZERO,
            experts_resident: Bytes::ZERO,
            experts_streamed: Bytes::ZERO,
            kv: Bytes::ZERO,
            ple: Bytes::ZERO,
            ple_streamed: Bytes::ZERO,
            scratch: Bytes::ZERO,
            context: 0,
            fit: FitClass::Resident,
            predicted_tps: (0.0, 0.0),
            hit: 0.0,
        })
    }

    /// Snapshot for a model that is about to be loaded, or is loaded.
    #[must_use]
    pub fn from_estimate(estimate: &LoadEstimate) -> Self {
        let live = MemoryInfo::read().ok();
        // `model plan --ram 32G` sizes against a simulated machine, so the
        // snapshot must not report this host's 64 GiB as the total.
        let available = live
            .map_or(Bytes::ZERO, |m| Bytes(m.available))
            .min(estimate.ram);
        Self {
            total: estimate.ram,
            available,
            budget: estimate.budget,
            dense: estimate.weights.pinned(),
            experts_resident: estimate.resident_experts,
            experts_streamed: estimate
                .weights
                .experts
                .saturating_sub(estimate.resident_experts),
            kv: estimate.kv,
            ple: estimate.ple_resident,
            ple_streamed: estimate.weights.ple,
            scratch: estimate.scratch,
            context: estimate.context,
            fit: estimate.fit,
            predicted_tps: estimate.predicted_tps,
            hit: estimate.predicted_hit,
        }
    }

    /// Bytes committed by this plan.
    #[must_use]
    pub fn used(&self) -> Bytes {
        self.dense
            .saturating_add(self.experts_resident)
            .saturating_add(self.kv)
            .saturating_add(self.ple)
            .saturating_add(self.scratch)
    }

    /// Budget minus used, floored at zero.
    #[must_use]
    pub fn headroom(&self) -> Bytes {
        self.budget.saturating_sub(self.used())
    }

    /// Fraction of budget committed, 0..=1.
    #[must_use]
    pub fn load(&self) -> f64 {
        if self.budget.0 == 0 {
            0.0
        } else {
            (self.used().0 as f64 / self.budget.0 as f64).min(1.0)
        }
    }

    /// Multi-line rendering shared by every frontend.
    #[must_use]
    pub fn render(&self) -> String {
        const WIDTH: usize = 36;
        let load = self.load();
        let filled = (load * WIDTH as f64).round() as usize;
        let bar = format!(
            "{}{}",
            "#".repeat(filled.min(WIDTH)),
            "-".repeat(WIDTH.saturating_sub(filled))
        );
        let pct = load * 100.0;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "memory   {} budget · {} used · {} headroom ({pct:.0}%)",
            self.budget,
            self.used(),
            self.headroom()
        );
        let _ = writeln!(out, "         [{bar}]");
        let _ = writeln!(
            out,
            "         dense {} · experts {} resident / {} streamed (hit {:.0}%) · kv {} · ple {} resident / {} streamed · scratch {}",
            self.dense,
            self.experts_resident,
            self.experts_streamed,
            self.hit * 100.0,
            self.kv,
            self.ple,
            self.ple_streamed,
            self.scratch
        );
        let _ = write!(
            out,
            "         ram {} total · {} available · context {}",
            self.total,
            self.available,
            format_context(self.context)
        );
        out
    }
}

impl fmt::Display for MemorySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

/// Render a token count as `32K` / `128K` / `4096`.
#[must_use]
pub fn format_context(tokens: u32) -> String {
    if tokens == 0 {
        "none".to_string()
    } else if tokens >= 1024 && tokens % 1024 == 0 {
        format!("{}K", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

/// Owns the budget and hands out snapshots.
#[derive(Debug, Clone, Copy)]
pub struct MemoryLedger {
    budget: Bytes,
}

impl MemoryLedger {
    /// Create a ledger for a budget.
    #[must_use]
    pub fn new(budget: Bytes) -> Self {
        Self { budget }
    }

    /// The budget this ledger enforces.
    #[must_use]
    pub fn budget(&self) -> Bytes {
        self.budget
    }

    /// Machine state with no model loaded.
    pub fn live(&self) -> oxide_metal::Result<MemorySnapshot> {
        MemorySnapshot::live(self.budget)
    }

    /// Snapshot for an estimate.
    #[must_use]
    pub fn snapshot(&self, estimate: &LoadEstimate) -> MemorySnapshot {
        MemorySnapshot::from_estimate(estimate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> MemorySnapshot {
        MemorySnapshot {
            total: Bytes::from_gib(64.0),
            available: Bytes::from_gib(40.0),
            budget: Bytes::from_gib(27.2),
            dense: Bytes::from_gib(4.0),
            experts_resident: Bytes::from_gib(12.0),
            experts_streamed: Bytes::from_gib(18.0),
            kv: Bytes::from_gib(2.0),
            ple: Bytes::ZERO,
            ple_streamed: Bytes::ZERO,
            scratch: Bytes::from_gib(0.5),
            context: 32768,
            fit: FitClass::Partial {
                resident_fraction: 0.4,
            },
            predicted_tps: (4.0, 7.0),
            hit: 0.82,
        }
    }

    #[test]
    fn used_sums_resident_categories_only() {
        let s = snapshot();
        assert_eq!(s.used(), Bytes::from_gib(18.5));
        assert_eq!(s.headroom(), Bytes::from_gib(8.7));
    }

    #[test]
    fn load_is_clamped() {
        let mut s = snapshot();
        s.dense = Bytes::from_gib(100.0);
        assert!((s.load() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn render_mentions_streamed_experts() {
        let text = snapshot().render();
        assert!(text.contains("12.0 GiB resident"));
        assert!(text.contains("18.0 GiB streamed"));
        assert!(text.contains("context 32K"));
    }

    #[test]
    fn context_formatting() {
        assert_eq!(format_context(0), "none");
        assert_eq!(format_context(32768), "32K");
        assert_eq!(format_context(3000), "3000");
    }
}
