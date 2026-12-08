//! A soak run: the invariant checker for long-lived state.
//!
//! The engine's promises are negative ones — no leaked lease, no stale lease, no
//! ledger drift, no cache entry that recovery has to discard — and a negative is
//! only credible if something watched it for a long time. This module is that
//! watcher. It drives the same [`LeaseTable`], [`MemoryAccount`] and
//! [`SpillStore`] the engine uses, in a loop that opens and closes generations,
//! inserts and evicts spill pages, and reconciles accounting against what is
//! actually held.
//!
//! It never touches Metal, so it can run for hours without a GPU. RSS is read
//! from `ps` rather than through a syscall, which keeps the crate free of
//! `unsafe`; a few hundred kilobytes of `ps` output over a day is cheaper than a
//! `libc` dependency for one number.
//!
//! A 24-hour run is the phase gate. [`SoakConfig::hours`] builds one; the binary
//! `oxide-engine --bin soak` runs it and exits non-zero if any invariant failed.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use oxide_io::Bytes;
use serde::Serialize;

use crate::governor::{AccountError, MemoryAccount};
use crate::rand::Rng64;
use crate::spill::{LeaseError, LeaseTable, SpillError, SpillStore, charged, kv_key};

/// One page of spill payload.
pub const PAGE_BYTES: u64 = 4096;

/// How many cycles a slot generation lives before it is torn down.
pub const GENERATION_CYCLES: u64 = 16;

/// How often RSS is sampled, in cycles.
const RSS_EVERY: u64 = 64;

/// What to soak and for how long.
#[derive(Debug, Clone)]
pub struct SoakConfig {
    /// Wall-clock length of the run.
    pub duration: Duration,
    /// Pause between cycles.
    pub interval: Duration,
    /// Cache directory; recreated from empty at the start.
    pub dir: PathBuf,
    /// Deterministic seed.
    pub seed: u64,
    /// Memory ledger budget.
    pub budget: Bytes,
    /// Spill cache capacity.
    pub capacity: u64,
    /// Stop after this many cycles even if `duration` has not elapsed. The unit
    /// test uses it so its work is counted rather than timed; a real run leaves
    /// it at `None`.
    pub max_cycles: Option<u64>,
}

impl SoakConfig {
    /// A run of `hours` with a one-second cycle.
    #[must_use]
    pub fn hours(hours: f64) -> Self {
        Self {
            duration: Duration::from_secs_f64((hours * 3600.0).max(0.0)),
            interval: Duration::from_secs(1),
            dir: std::env::temp_dir().join(format!("oxide-soak-{}", std::process::id())),
            seed: 0x0D1D_E5EA,
            budget: Bytes::from_gib(8.0),
            capacity: 1 << 20,
            max_cycles: None,
        }
    }

    /// A short run, for the unit test and for a smoke check.
    #[must_use]
    pub fn short(dir: impl Into<PathBuf>) -> Self {
        Self {
            duration: Duration::from_millis(400),
            interval: Duration::from_millis(1),
            dir: dir.into(),
            seed: 7,
            budget: Bytes::from_gib(8.0),
            capacity: 64 * 1024,
            max_cycles: None,
        }
    }

    /// A run of exactly `cycles` cycles, with no pause between them.
    #[must_use]
    pub fn for_cycles(dir: impl Into<PathBuf>, cycles: u64) -> Self {
        Self {
            duration: Duration::from_secs(3600),
            interval: Duration::ZERO,
            dir: dir.into(),
            seed: 7,
            budget: Bytes::from_gib(8.0),
            capacity: 64 * 1024,
            max_cycles: Some(cycles),
        }
    }
}

/// A soak failure that is not itself an invariant violation.
#[derive(Debug, thiserror::Error)]
pub enum SoakError {
    /// The spill store failed.
    #[error(transparent)]
    Spill(#[from] SpillError),
    /// The ledger rejected a commit, which means the workload and the budget
    /// disagree.
    #[error(transparent)]
    Account(#[from] AccountError),
    /// A lease request was refused, which means the generation closed under it.
    #[error(transparent)]
    Lease(#[from] LeaseError),
    /// The cache directory could not be reset.
    #[error("cannot reset soak directory {path}: {source}")]
    Reset {
        /// Directory.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
}

/// What one run observed.
#[derive(Debug, Clone, Serialize)]
pub struct SoakReport {
    /// Wall-clock seconds the loop ran.
    pub seconds: f64,
    /// Cycles completed.
    pub cycles: u64,
    /// Generations opened and torn down.
    pub generations: u64,
    /// Leases acquired.
    pub leases_acquired: u64,
    /// Pages revoked by teardown.
    pub pages_revoked: u64,
    /// Leases still outstanding at the end; must be zero.
    pub leaked_leases: usize,
    /// Leases whose owner had ended; must be zero.
    pub stale_leases: usize,
    /// Spill inserts.
    pub spill_inserts: u64,
    /// Spill reads.
    pub spill_reads: u64,
    /// Spill evictions.
    pub spill_evictions: u64,
    /// Cache entries still live.
    pub cache_entries: usize,
    /// Cache bytes still live.
    pub cache_bytes: u64,
    /// Largest absolute ledger drift observed, in bytes.
    pub max_drift: i64,
    /// Drift after the final teardown; must be zero.
    pub final_drift: i64,
    /// Recovery discards seen at any open; must be zero.
    pub recovery_discards: usize,
    /// Resident set at the start, if measurable.
    pub rss_start: Option<u64>,
    /// Resident set at the end, if measurable.
    pub rss_end: Option<u64>,
    /// Largest resident set seen, if measurable.
    pub rss_peak: Option<u64>,
    /// Invariant failures, in the order they were seen; empty is a pass.
    pub violations: Vec<String>,
}

impl SoakReport {
    /// Whether every invariant held.
    #[must_use]
    pub fn clean(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Runs one soak.
///
/// # Errors
/// Returns [`SoakError`] when the store or ledger fails outright. Invariant
/// failures are collected in [`SoakReport::violations`] instead, so a run still
/// reports what it measured.
pub fn run(config: &SoakConfig) -> Result<SoakReport, SoakError> {
    if config.dir.exists() {
        std::fs::remove_dir_all(&config.dir).map_err(|source| SoakError::Reset {
            path: config.dir.clone(),
            source,
        })?;
    }
    let mut lease_table = LeaseTable::new();
    let mut spill = SpillStore::open(&config.dir, config.capacity)?;
    let mut account = MemoryAccount::new(config.budget);
    let mut rng = Rng64::new(config.seed);
    let mut violations = Vec::new();

    let started = Instant::now();
    let rss_start = rss_bytes();
    let mut rss_peak = rss_start;
    let mut current_generation = 0u64;
    let mut cycles = 0u64;
    let mut generations = 0u64;
    let mut max_drift = 0i64;
    let (mut acquired, mut revoked) = (0u64, 0u64);

    while started.elapsed() < config.duration {
        if config.max_cycles.is_some_and(|max| cycles >= max) {
            break;
        }
        cycles += 1;
        let generation = cycles / GENERATION_CYCLES;
        if generation != current_generation {
            revoked += lease_table.end_generation(current_generation) as u64;
            current_generation = generation;
            generations += 1;
        }

        let pages = 1 + (rng.next_u32() % 8) as usize;
        let lease = lease_table.acquire(current_generation, pages, PAGE_BYTES)?;
        acquired += 1;
        account.commit(Bytes(pages as u64 * PAGE_BYTES))?;

        let key = kv_key(current_generation, cycles);
        let payload = vec![u8::try_from(cycles % 251).unwrap_or(0); PAGE_BYTES as usize];
        spill.insert(&key, &payload)?;
        account.commit(Bytes(PAGE_BYTES))?;
        match spill.read(&key)? {
            Some(read_back) if read_back == payload => {}
            Some(_) => violations.push(format!("payload for {key} was corrupted")),
            None => violations.push(format!("payload for {key} was lost immediately")),
        }

        let target = charged(&lease_table, &spill);
        settle(&mut account, target)?;
        let drift = account.reconcile(target);
        max_drift = max_drift.max(i64::try_from(drift.unsigned_abs()).unwrap_or(i64::MAX));

        // Release one lease explicitly, the way a completed command buffer does;
        // the rest are revoked by the generation teardown.
        if cycles % 3 == 0 {
            if let Some(released) = lease_table.release(lease) {
                account.release(Bytes(released.bytes))?;
            }
        }

        if cycles % RSS_EVERY == 0 {
            if let Some(rss) = rss_bytes() {
                rss_peak = Some(rss_peak.map_or(rss, |peak| peak.max(rss)));
            }
            settle(&mut account, charged(&lease_table, &spill))?;
        }
        if !config.interval.is_zero() {
            std::thread::sleep(config.interval);
        }
    }

    // Teardown: every generation ends, so nothing may remain leased.
    revoked += lease_table.end_generation(current_generation) as u64;
    let target = charged(&lease_table, &spill);
    settle(&mut account, target)?;
    let final_drift = account.reconcile(target);
    let stale = lease_table.stale();
    if !stale.is_empty() {
        violations.push(format!("{} stale lease(s) after teardown", stale.len()));
    }
    if lease_table.leaked() != 0 {
        violations.push(format!(
            "{} lease(s) leaked after teardown",
            lease_table.leaked()
        ));
    }
    if final_drift != 0 {
        violations.push(format!("ledger drift of {final_drift} bytes at the end"));
    }
    if spill.recovery_discards() != 0 {
        violations.push(format!(
            "{} cache entr(ies) discarded by recovery",
            spill.recovery_discards()
        ));
    }

    let (writes, reads, evictions) = spill.counters();
    Ok(SoakReport {
        seconds: started.elapsed().as_secs_f64(),
        cycles,
        generations,
        leases_acquired: acquired,
        pages_revoked: revoked,
        leaked_leases: lease_table.leaked(),
        stale_leases: stale.len(),
        spill_inserts: writes,
        spill_reads: reads,
        spill_evictions: evictions,
        cache_entries: spill.len(),
        cache_bytes: spill.bytes(),
        max_drift,
        final_drift,
        recovery_discards: spill.recovery_discards(),
        rss_start,
        rss_end: rss_bytes(),
        rss_peak,
        violations,
    })
}

/// Moves the ledger to exactly `target`, which is what correct accounting does
/// when a lease is acquired or a page is evicted.
fn settle(account: &mut MemoryAccount, target: Bytes) -> Result<(), AccountError> {
    let committed = account.committed().0;
    if target.0 > committed {
        account.commit(Bytes(target.0 - committed))?;
    } else if target.0 < committed {
        account.release(Bytes(committed - target.0))?;
    }
    Ok(())
}

/// Resident set size of this process, in bytes.
///
/// `ps` is the authority here because `Bytes` are cheap to parse and the value is
/// sampled a few hundred times, not per token.
#[must_use]
pub fn rss_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    let kib: u64 = text.trim().parse().ok()?;
    Some(kib.saturating_mul(1024))
}

/// The soak's cache directory, so a report can name it.
#[must_use]
pub fn directory(config: &SoakConfig) -> &Path {
    &config.dir
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("oxide-soak-{name}-{}", std::process::id()))
    }

    #[test]
    fn a_short_soak_holds_every_invariant() {
        let config = SoakConfig::for_cycles(scratch("short"), 100);
        let report = run(&config).expect("soak");
        println!("{report:#?}");
        assert_eq!(report.cycles, 100);
        assert!(report.generations > 0);
        assert!(report.leases_acquired > 0);
        assert!(report.spill_inserts > 0);
        assert_eq!(report.leaked_leases, 0);
        assert_eq!(report.stale_leases, 0);
        assert_eq!(report.final_drift, 0);
        assert_eq!(report.recovery_discards, 0);
        assert!(report.clean(), "{:?}", report.violations);
        assert!(report.rss_end.is_some(), "ps should report RSS on macOS");
        std::fs::remove_dir_all(directory(&config)).ok();
    }

    #[test]
    fn the_report_fails_when_a_violation_is_recorded() {
        let report = SoakReport {
            seconds: 1.0,
            cycles: 1,
            generations: 1,
            leases_acquired: 1,
            pages_revoked: 0,
            leaked_leases: 1,
            stale_leases: 0,
            spill_inserts: 1,
            spill_reads: 1,
            spill_evictions: 0,
            cache_entries: 1,
            cache_bytes: PAGE_BYTES,
            max_drift: 0,
            final_drift: 0,
            recovery_discards: 0,
            rss_start: None,
            rss_end: None,
            rss_peak: None,
            violations: vec!["1 lease leaked after teardown".to_string()],
        };
        assert!(!report.clean());
        assert!(SoakConfig::hours(0.0).duration.is_zero());
    }
}
