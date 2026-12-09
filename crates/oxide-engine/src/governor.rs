//! Thermal, pressure and accounting policy.
//!
//! Three independent signals reduce what the engine is allowed to do:
//!
//! - **Thermal state**, from `ProcessInfo.thermalState`: a hot machine trades
//!   speculation depth and batch size for sustained clocks. Adopting a hotter
//!   state is immediate; cooling requires several consecutive cooler readings so
//!   a single noisy sample cannot restart a thermal cycle.
//! - **Memory pressure**, from live headroom against the ledger budget. Eviction
//!   is ordered — experts first, then KV spill, then admission refusal — because
//!   experts are recoverable from SSD and KV pages cost a recompute.
//! - **Accounting**, [`MemoryAccount`], which keeps what the engine believes it
//!   has committed and reconciles it against a measured value. A soak run asserts
//!   that this drift returns to zero, which is what "no ledger drift" means.
//!
//! Everything here is a pure function of counters: no clocks, no environment, so
//! the policies can be tested by construction.

use std::cmp::Ordering;

use oxide_io::Bytes;

/// Apple's thermal states, in increasing severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ThermalState {
    /// No pressure.
    #[default]
    Nominal,
    /// Slightly reduced clocks.
    Fair,
    /// Heavily reduced clocks.
    Serious,
    /// Hardware is throttling.
    Critical,
}

impl ThermalState {
    /// Maps a raw `ProcessInfo.thermalState` value.
    #[must_use]
    pub fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Fair,
            2 => Self::Serious,
            3..=i32::MAX => Self::Critical,
            _ => Self::Nominal,
        }
    }

    /// Stable name, used in reports and the TUI.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }

    /// The next cooler state, if any.
    #[must_use]
    pub fn cooler(self) -> Option<Self> {
        match self {
            Self::Critical => Some(Self::Serious),
            Self::Serious => Some(Self::Fair),
            Self::Fair => Some(Self::Nominal),
            Self::Nominal => None,
        }
    }
}

/// What the engine may do at a thermal state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalPolicy {
    /// State this policy was derived from.
    pub state: ThermalState,
    /// Maximum speculative depth; `0` disables speculation.
    pub spec_depth: usize,
    /// Maximum concurrent decode slots.
    pub batch: usize,
    /// Pause between decode cycles, milliseconds.
    pub pause_ms: u64,
    /// Whether background work (prefetch, repack) should be deferred.
    pub shed_background: bool,
}

impl ThermalPolicy {
    /// The policy for a state.
    ///
    /// The numbers are deliberately conservative at the top: a fanless M4 at
    /// `Serious` has already lost more clock than speculation can win back.
    #[must_use]
    pub fn for_state(state: ThermalState) -> Self {
        match state {
            ThermalState::Nominal => Self {
                state,
                spec_depth: 6,
                batch: 8,
                pause_ms: 0,
                shed_background: false,
            },
            ThermalState::Fair => Self {
                state,
                spec_depth: 4,
                batch: 6,
                pause_ms: 0,
                shed_background: false,
            },
            ThermalState::Serious => Self {
                state,
                spec_depth: 2,
                batch: 4,
                pause_ms: 5,
                shed_background: true,
            },
            ThermalState::Critical => Self {
                state,
                spec_depth: 0,
                batch: 1,
                pause_ms: 50,
                shed_background: true,
            },
        }
    }
}

/// Live headroom, bucketed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Pressure {
    /// Nothing to do.
    #[default]
    None,
    /// Prefetch less, keep working.
    Warn,
    /// Evict aggressively before the next admission.
    Critical,
    /// The kernel is about to kill us; refuse work and shed everything reclaimable.
    Jetsam,
}

impl Pressure {
    /// Buckets headroom from a fraction of the ledger budget.
    #[must_use]
    pub fn from_fraction(fraction: f32) -> Self {
        if fraction < 0.02 {
            Self::Jetsam
        } else if fraction < 0.08 {
            Self::Critical
        } else if fraction < 0.15 {
            Self::Warn
        } else {
            Self::None
        }
    }

    /// Buckets `available` against `budget`.
    #[must_use]
    pub fn from_headroom(available: Bytes, budget: Bytes) -> Self {
        if budget.0 == 0 {
            return Self::None;
        }
        Self::from_fraction(available.0 as f32 / budget.0 as f32)
    }

    /// Stable name, used in reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Warn => "warn",
            Self::Critical => "critical",
            Self::Jetsam => "jetsam",
        }
    }
}

/// What to release before the next admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JetsamPlan {
    /// Resident expert slots to drop.
    pub evict_experts: usize,
    /// KV pages to spill.
    pub spill_kv_pages: usize,
    /// Whether new work must be refused until pressure drops.
    pub refuse_admission: bool,
}

impl JetsamPlan {
    /// The plan for a pressure level.
    #[must_use]
    pub fn for_pressure(pressure: Pressure, resident_experts: usize, kv_pages: usize) -> Self {
        let fraction = |whole: usize, permille: usize| -> usize {
            let scaled = whole.saturating_mul(permille) / 1000;
            if scaled == 0 && whole > 0 && permille > 0 {
                1
            } else {
                scaled
            }
        };
        match pressure {
            Pressure::None => Self::default(),
            Pressure::Warn => Self {
                evict_experts: fraction(resident_experts, 100),
                spill_kv_pages: 0,
                refuse_admission: false,
            },
            Pressure::Critical => Self {
                evict_experts: fraction(resident_experts, 250),
                spill_kv_pages: fraction(kv_pages, 250),
                refuse_admission: false,
            },
            Pressure::Jetsam => Self {
                evict_experts: resident_experts,
                spill_kv_pages: fraction(kv_pages, 500),
                refuse_admission: true,
            },
        }
    }

    /// Bytes this plan promises to release, given per-slot and per-page sizes.
    #[must_use]
    pub fn released(&self, expert_bytes: Bytes, page_bytes: Bytes) -> Bytes {
        Bytes(
            (self.evict_experts as u64).saturating_mul(expert_bytes.0)
                + (self.spill_kv_pages as u64).saturating_mul(page_bytes.0),
        )
    }
}

/// Thermal hysteresis: hot is adopted at once, cool needs a streak.
#[derive(Debug, Clone)]
pub struct Governor {
    state: ThermalState,
    cool_streak: usize,
    observations: u64,
    pressure: Pressure,
}

impl Default for Governor {
    fn default() -> Self {
        Self::new()
    }
}

impl Governor {
    /// Consecutive cooler readings needed to step down one level.
    pub const COOL_STREAK: usize = 3;

    /// A governor that starts at [`ThermalState::Nominal`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: ThermalState::Nominal,
            cool_streak: 0,
            observations: 0,
            pressure: Pressure::None,
        }
    }

    /// Current thermal state.
    #[must_use]
    pub fn state(&self) -> ThermalState {
        self.state
    }

    /// Current pressure bucket.
    #[must_use]
    pub fn pressure(&self) -> Pressure {
        self.pressure
    }

    /// Number of thermal observations.
    #[must_use]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// The policy in force.
    #[must_use]
    pub fn policy(&self) -> ThermalPolicy {
        ThermalPolicy::for_state(self.state)
    }

    /// Feeds one reading and returns the policy that now applies.
    pub fn observe_thermal(&mut self, state: ThermalState) -> ThermalPolicy {
        self.observations += 1;
        match state.cmp(&self.state) {
            // Hotter is believed immediately: the cost of being wrong is a
            // throttled run, the cost of waiting is a longer one.
            Ordering::Greater => {
                self.state = state;
                self.cool_streak = 0;
            }
            Ordering::Less => {
                self.cool_streak += 1;
                if self.cool_streak >= Self::COOL_STREAK {
                    self.state = self.state.cooler().unwrap_or(ThermalState::Nominal);
                    self.cool_streak = 0;
                }
            }
            Ordering::Equal => self.cool_streak = 0,
        }
        self.policy()
    }

    /// Feeds live headroom and returns the eviction plan it implies.
    pub fn observe_headroom(
        &mut self,
        available: Bytes,
        budget: Bytes,
        resident_experts: usize,
        kv_pages: usize,
    ) -> JetsamPlan {
        self.pressure = Pressure::from_headroom(available, budget);
        JetsamPlan::for_pressure(self.pressure, resident_experts, kv_pages)
    }
}

/// Signed `committed - measured`, saturating instead of wrapping.
fn signed_drift(committed: Bytes, measured: Bytes) -> i64 {
    if committed.0 >= measured.0 {
        i64::try_from(committed.0 - measured.0).unwrap_or(i64::MAX)
    } else {
        -i64::try_from(measured.0 - committed.0).unwrap_or(i64::MAX)
    }
}

/// What the engine believes it has committed, with a measured reconciliation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryAccount {
    budget: Bytes,
    committed: Bytes,
    measured: Option<Bytes>,
}

/// Why an accounting operation was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AccountError {
    /// The commit would exceed the budget.
    #[error("committing {need} would exceed the {budget} budget by {over}")]
    OverBudget {
        /// Bytes requested.
        need: Bytes,
        /// Budget.
        budget: Bytes,
        /// Bytes past the budget.
        over: Bytes,
    },
    /// A release larger than the committed total.
    #[error("releasing {want} from {committed} committed bytes")]
    Underflow {
        /// Bytes requested.
        want: Bytes,
        /// Bytes committed.
        committed: Bytes,
    },
}

impl MemoryAccount {
    /// A new account for `budget`.
    #[must_use]
    pub fn new(budget: Bytes) -> Self {
        Self {
            budget,
            committed: Bytes::ZERO,
            measured: None,
        }
    }

    /// The budget.
    #[must_use]
    pub fn budget(&self) -> Bytes {
        self.budget
    }

    /// What the engine believes it holds.
    #[must_use]
    pub fn committed(&self) -> Bytes {
        self.committed
    }

    /// Last measured value, if any.
    #[must_use]
    pub fn measured(&self) -> Option<Bytes> {
        self.measured
    }

    /// Reserves `bytes`.
    ///
    /// # Errors
    /// Returns [`AccountError::OverBudget`] rather than letting the engine grow
    /// past its budget; admission control refuses instead of swapping.
    pub fn commit(&mut self, bytes: Bytes) -> Result<(), AccountError> {
        let next = self.committed.0.saturating_add(bytes.0);
        if next > self.budget.0 {
            return Err(AccountError::OverBudget {
                need: bytes,
                budget: self.budget,
                over: Bytes(next - self.budget.0),
            });
        }
        self.committed = Bytes(next);
        Ok(())
    }

    /// Releases `bytes`.
    ///
    /// # Errors
    /// Returns [`AccountError::Underflow`] when the release exceeds what is
    /// committed, which means a caller released something twice.
    pub fn release(&mut self, bytes: Bytes) -> Result<(), AccountError> {
        if bytes.0 > self.committed.0 {
            return Err(AccountError::Underflow {
                want: bytes,
                committed: self.committed,
            });
        }
        self.committed = Bytes(self.committed.0 - bytes.0);
        Ok(())
    }

    /// Reconciles against a measurement and returns the signed drift in bytes.
    ///
    /// Positive drift means the engine believes it holds more than the
    /// measurement shows (a leak of accounting); negative means the reverse (an
    /// uncharged allocation).
    pub fn reconcile(&mut self, measured: Bytes) -> i64 {
        self.measured = Some(measured);
        signed_drift(self.committed, measured)
    }

    /// The drift from the last reconciliation, zero before the first.
    #[must_use]
    pub fn drift(&self) -> i64 {
        self.measured
            .map_or(0, |measured| signed_drift(self.committed, measured))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotter_is_immediate_and_cooler_needs_a_streak() {
        let mut governor = Governor::new();
        assert_eq!(governor.state(), ThermalState::Nominal);
        assert_eq!(
            governor.observe_thermal(ThermalState::Serious),
            ThermalPolicy::for_state(ThermalState::Serious)
        );
        // One cool reading changes nothing.
        assert_eq!(
            governor.observe_thermal(ThermalState::Fair),
            ThermalPolicy::for_state(ThermalState::Serious)
        );
        assert_eq!(
            governor.observe_thermal(ThermalState::Nominal),
            ThermalPolicy::for_state(ThermalState::Serious)
        );
        // The third consecutive cooler reading steps down one level, not to the
        // bottom: cooling is walked, never jumped.
        assert_eq!(
            governor.observe_thermal(ThermalState::Nominal),
            ThermalPolicy::for_state(ThermalState::Fair)
        );
        assert_eq!(governor.state(), ThermalState::Fair);
        // A hotter reading in the middle of a cool streak resets it.
        governor.observe_thermal(ThermalState::Nominal);
        governor.observe_thermal(ThermalState::Nominal);
        assert_eq!(
            governor.observe_thermal(ThermalState::Critical),
            ThermalPolicy::for_state(ThermalState::Critical)
        );
        assert_eq!(governor.observations(), 7);
    }

    #[test]
    fn thermal_policy_is_monotone() {
        let order = [
            ThermalState::Nominal,
            ThermalState::Fair,
            ThermalState::Serious,
            ThermalState::Critical,
        ];
        let policies: Vec<ThermalPolicy> =
            order.iter().map(|&s| ThermalPolicy::for_state(s)).collect();
        for pair in policies.windows(2) {
            assert!(pair[1].spec_depth <= pair[0].spec_depth);
            assert!(pair[1].batch <= pair[0].batch);
            assert!(pair[1].pause_ms >= pair[0].pause_ms);
        }
        assert_eq!(policies[3].spec_depth, 0, "critical must stop speculating");
        assert!(policies[3].shed_background);
        assert_eq!(ThermalState::from_raw(3), ThermalState::Critical);
        assert_eq!(ThermalState::from_raw(-1), ThermalState::Nominal);
    }

    #[test]
    fn pressure_buckets_and_eviction_are_ordered() {
        let budget = Bytes::from_gib(32.0);
        let at = |fraction: f64| Pressure::from_headroom(Bytes::from_gib(32.0 * fraction), budget);
        assert_eq!(at(0.50), Pressure::None);
        assert_eq!(at(0.10), Pressure::Warn);
        assert_eq!(at(0.05), Pressure::Critical);
        assert_eq!(at(0.01), Pressure::Jetsam);

        let plan = |pressure| JetsamPlan::for_pressure(pressure, 100, 1000);
        let none = plan(Pressure::None);
        let warn = plan(Pressure::Warn);
        let critical = plan(Pressure::Critical);
        let jetsam = plan(Pressure::Jetsam);
        assert_eq!(none, JetsamPlan::default());
        assert!(warn.evict_experts > 0 && warn.evict_experts < critical.evict_experts);
        assert!(critical.evict_experts < jetsam.evict_experts);
        assert!(critical.spill_kv_pages > 0);
        assert!(jetsam.refuse_admission && !critical.refuse_admission);
        // A one-slot cache still releases one slot rather than rounding to zero.
        assert_eq!(
            JetsamPlan::for_pressure(Pressure::Warn, 1, 1).evict_experts,
            1
        );
    }

    #[test]
    fn the_governor_reports_the_plan_for_live_headroom() {
        let mut governor = Governor::new();
        let plan = governor.observe_headroom(Bytes::from_gib(0.4), Bytes::from_gib(32.0), 64, 4096);
        assert_eq!(governor.pressure(), Pressure::Jetsam);
        assert!(plan.refuse_admission);
        assert_eq!(plan.evict_experts, 64);
        assert_eq!(plan.spill_kv_pages, 2048);
    }

    #[test]
    fn the_account_refuses_over_budget_and_reports_drift() {
        let mut account = MemoryAccount::new(Bytes::from_gib(8.0));
        account.commit(Bytes::from_gib(6.0)).expect("commit");
        assert_eq!(account.committed(), Bytes::from_gib(6.0));
        let error = account.commit(Bytes::from_gib(3.0)).expect_err("over");
        match error {
            AccountError::OverBudget { over, .. } => assert_eq!(over, Bytes::from_gib(1.0)),
            other @ AccountError::Underflow { .. } => panic!("unexpected {other:?}"),
        }
        // The refusal left the account untouched: no partial commit.
        assert_eq!(account.committed(), Bytes::from_gib(6.0));
        account.release(Bytes::from_gib(5.0)).expect("release");
        assert_eq!(account.measured(), None);
        assert_eq!(account.reconcile(Bytes::from_gib(1.0)), 0);
        assert_eq!(account.drift(), 0);
        assert_eq!(account.reconcile(Bytes::from_gib(2.0)), -1024 * 1024 * 1024);
        assert!(matches!(
            account.release(Bytes::from_gib(2.0)),
            Err(AccountError::Underflow { .. })
        ));
    }
}
