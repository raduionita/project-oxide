//! Page leases and the SSD spill store.
//!
//! Two mechanisms keep memory honest under pressure, and both are pure host-side
//! bookkeeping so they can be soaked without a GPU:
//!
//! - [`LeaseTable`] hands out a lease for every page a command buffer or a
//!   streamed expert mapping holds. A lease is only valid for the generation that
//!   acquired it; [`LeaseTable::end_generation`] revokes the rest, so a slot that
//!   is torn down cannot leave a mapping alive behind it. The soak asserts
//!   [`LeaseTable::leaked`] is zero and [`LeaseTable::stale`] is empty.
//! - [`SpillStore`] is the only writer to the on-disk cache. It stores KV and
//!   expert payloads through [`oxide_io::Cache`], which already survives a crash,
//!   and evicts in insertion order so a bounded cache stays bounded.
//!
//! Nothing here waits on Metal. A lease is released by the completion handler in
//! the real pipeline; the soak releases explicitly, which is the same transition.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;

use oxide_io::{Bytes, Cache, IoError};

/// Identifies one outstanding lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(u64);

impl LeaseId {
    /// Raw value, for logs.
    #[must_use]
    pub fn raw(self) -> u64 {
        self.0
    }
}

/// One outstanding page lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lease {
    /// Identity.
    pub id: LeaseId,
    /// Slot or stream generation that owns the pages.
    pub owner: u64,
    /// Pages held.
    pub pages: usize,
    /// Bytes charged to the ledger.
    pub bytes: u64,
}

/// A lease request that cannot be honoured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LeaseError {
    /// The owner has already been torn down.
    #[error("owner {0} has ended; it cannot acquire new leases")]
    OwnerEnded(u64),
    /// A lease must hold at least one page.
    #[error("a lease must hold at least one page")]
    Empty,
    /// The page count overflows when converted to bytes.
    #[error("lease of {0} pages overflows")]
    Overflow(usize),
}

/// Outstanding page leases, keyed by identity and generation.
#[derive(Debug, Default)]
pub struct LeaseTable {
    next_id: u64,
    live: BTreeMap<LeaseId, Lease>,
    ended: BTreeSet<u64>,
    acquired: u64,
    released: u64,
    revoked: u64,
    rejected: u64,
}

impl LeaseTable {
    /// An empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Leases `pages` pages for `owner`, charging `page_bytes` each.
    ///
    /// # Errors
    /// Returns [`LeaseError::OwnerEnded`] when the generation is gone and
    /// [`LeaseError::Empty`] for a zero-page request.
    pub fn acquire(
        &mut self,
        owner: u64,
        pages: usize,
        page_bytes: u64,
    ) -> Result<LeaseId, LeaseError> {
        if pages == 0 {
            self.rejected += 1;
            return Err(LeaseError::Empty);
        }
        if self.ended.contains(&owner) {
            self.rejected += 1;
            return Err(LeaseError::OwnerEnded(owner));
        }
        let bytes = (pages as u64)
            .checked_mul(page_bytes)
            .ok_or(LeaseError::Overflow(pages))?;
        self.next_id += 1;
        let id = LeaseId(self.next_id);
        self.live.insert(
            id,
            Lease {
                id,
                owner,
                pages,
                bytes,
            },
        );
        self.acquired += 1;
        Ok(id)
    }

    /// Releases one lease, returning what it held.
    ///
    /// Releasing an unknown or already-released id returns `None`; that is a
    /// stale completion, not a panic, which is what a driver may deliver.
    pub fn release(&mut self, id: LeaseId) -> Option<Lease> {
        let lease = self.live.remove(&id)?;
        self.released += 1;
        Some(lease)
    }

    /// Ends a generation and revokes every lease it still holds.
    ///
    /// Returns the pages freed. This is the teardown path: after it, the
    /// generation can never acquire again.
    pub fn end_generation(&mut self, owner: u64) -> usize {
        self.ended.insert(owner);
        let expired: Vec<LeaseId> = self
            .live
            .values()
            .filter(|lease| lease.owner == owner)
            .map(|lease| lease.id)
            .collect();
        let mut pages = 0usize;
        for id in expired {
            if let Some(lease) = self.live.remove(&id) {
                pages += lease.pages;
                self.revoked += 1;
            }
        }
        pages
    }

    /// Leases still outstanding.
    #[must_use]
    pub fn leaked(&self) -> usize {
        self.live.len()
    }

    /// Leases whose owner has ended. Always empty if teardown is correct; the
    /// soak asserts it, which is how a regression would be caught.
    #[must_use]
    pub fn stale(&self) -> Vec<Lease> {
        self.live
            .values()
            .filter(|lease| self.ended.contains(&lease.owner))
            .copied()
            .collect()
    }

    /// Pages currently leased.
    #[must_use]
    pub fn pages(&self) -> usize {
        self.live.values().map(|lease| lease.pages).sum()
    }

    /// Bytes currently leased.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.live.values().map(|lease| lease.bytes).sum()
    }

    /// Counters: `(acquired, released, revoked, rejected)`.
    #[must_use]
    pub fn counters(&self) -> (u64, u64, u64, u64) {
        (self.acquired, self.released, self.revoked, self.rejected)
    }

    /// Owners that have been torn down.
    #[must_use]
    pub fn ended(&self) -> usize {
        self.ended.len()
    }
}

/// A spill store failure.
#[derive(Debug, thiserror::Error)]
pub enum SpillError {
    /// The cache refused the write or read.
    #[error(transparent)]
    Io(#[from] IoError),
    /// A capacity of zero would evict everything immediately.
    #[error("spill capacity must be non-zero")]
    EmptyCapacity,
    /// The payload alone exceeds the whole cache.
    #[error("payload of {bytes} bytes does not fit a {capacity}-byte cache")]
    TooLarge {
        /// Payload size.
        bytes: u64,
        /// Cache capacity.
        capacity: u64,
    },
}

/// Bounded, crash-safe KV and expert spill.
#[derive(Debug)]
pub struct SpillStore {
    cache: Cache,
    order: VecDeque<String>,
    capacity: u64,
    writes: u64,
    reads: u64,
    evictions: u64,
}

impl SpillStore {
    /// Opens the cache at `dir` and adopts whatever recovery kept.
    ///
    /// # Errors
    /// Returns [`SpillError::EmptyCapacity`] for a zero capacity.
    pub fn open(dir: impl Into<PathBuf>, capacity: u64) -> Result<Self, SpillError> {
        if capacity == 0 {
            return Err(SpillError::EmptyCapacity);
        }
        let cache = Cache::open(dir);
        let mut order = VecDeque::new();
        // Recovery may have dropped entries; the survivors are replayed in key
        // order so the eviction order is deterministic after a restart.
        let mut keys: Vec<String> = cache.index().entries.keys().cloned().collect();
        keys.sort();
        order.extend(keys);
        Ok(Self {
            cache,
            order,
            capacity,
            writes: 0,
            reads: 0,
            evictions: 0,
        })
    }

    /// Stores `bytes` under `key`, evicting oldest entries until it fits.
    ///
    /// # Errors
    /// Returns [`SpillError::TooLarge`] when the payload can never fit, or the
    /// I/O error from the cache.
    pub fn insert(&mut self, key: &str, bytes: &[u8]) -> Result<(), SpillError> {
        let size = bytes.len() as u64;
        if size > self.capacity {
            return Err(SpillError::TooLarge {
                bytes: size,
                capacity: self.capacity,
            });
        }
        while self.cache.index().bytes().saturating_add(size) > self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.cache.remove(&oldest)?;
            self.evictions += 1;
        }
        self.cache.insert(key, bytes)?;
        self.order.retain(|existing| existing != key);
        self.order.push_back(key.to_string());
        self.writes += 1;
        Ok(())
    }

    /// Reads a payload back.
    ///
    /// # Errors
    /// Returns the cache error when the entry no longer matches its manifest.
    pub fn read(&mut self, key: &str) -> Result<Option<Vec<u8>>, SpillError> {
        self.reads += 1;
        Ok(self.cache.read(key)?)
    }

    /// Removes one payload.
    ///
    /// # Errors
    /// Returns the cache error from the removal.
    pub fn remove(&mut self, key: &str) -> Result<bool, SpillError> {
        let removed = self.cache.remove(key)?;
        if removed {
            self.order.retain(|existing| existing != key);
        }
        Ok(removed)
    }

    /// Bytes currently stored.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.cache.index().bytes()
    }

    /// Entries currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.index().entries.len()
    }

    /// Whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Capacity.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Counters: `(writes, reads, evictions)`.
    #[must_use]
    pub fn counters(&self) -> (u64, u64, u64) {
        (self.writes, self.reads, self.evictions)
    }

    /// What recovery discarded when the store opened.
    #[must_use]
    pub fn recovery_discards(&self) -> usize {
        self.cache.recovery().discarded.len()
    }

    /// The underlying cache, for audits.
    #[must_use]
    pub fn cache(&self) -> &Cache {
        &self.cache
    }
}

/// A KV page spill: the bytes are opaque to this layer.
#[must_use]
pub fn kv_key(slot: u64, page: u64) -> String {
    format!("kv-{slot:016x}-{page:08x}")
}

/// Recomputes the total bytes the store should charge, for reconciliation.
#[must_use]
pub fn charged(leases: &LeaseTable, spill: &SpillStore) -> Bytes {
    Bytes(leases.bytes().saturating_add(spill.bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxide-spill-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        dir
    }

    #[test]
    fn leases_charge_pages_and_teardown_revokes_them() {
        let mut table = LeaseTable::new();
        assert_eq!(
            table.acquire(1, 0, 16),
            Err(LeaseError::Empty),
            "a zero-page lease is a bug, not a free lease"
        );
        let a = table.acquire(1, 4, 16).expect("lease");
        let _b = table.acquire(1, 2, 16).expect("lease");
        let c = table.acquire(2, 1, 16).expect("lease");
        assert_eq!(table.leaked(), 3);
        assert_eq!(table.pages(), 7);
        assert_eq!(table.bytes(), 7 * 16);
        assert_eq!(table.stale().len(), 0);

        let released = table.release(a).expect("release");
        assert_eq!(released.pages, 4);
        assert!(
            table.release(a).is_none(),
            "a double release is not a panic"
        );
        assert_eq!(table.end_generation(1), 2, "b is revoked");
        assert_eq!(table.leaked(), 1);
        assert_eq!(table.stale().len(), 0);
        assert_eq!(table.acquire(1, 1, 16), Err(LeaseError::OwnerEnded(1)));
        assert_eq!(table.release(c).expect("release").owner, 2);
        assert_eq!(table.leaked(), 0);
        assert_eq!(table.ended(), 1);
        let (acquired, released, revoked, rejected) = table.counters();
        assert_eq!((acquired, released, revoked, rejected), (3, 2, 1, 2));
        assert_eq!(LeaseId::raw(a), a.raw());
        assert_eq!(
            table.acquire(u64::MAX, usize::MAX, u64::MAX),
            Err(LeaseError::Overflow(usize::MAX))
        );
    }

    #[test]
    fn the_spill_store_round_trips_evicts_and_survives_a_reopen() {
        let dir = scratch("roundtrip");
        let mut store = SpillStore::open(&dir, 48).expect("store");
        store.insert("a", &[1u8; 16]).expect("a");
        store.insert("b", &[2u8; 16]).expect("b");
        store.insert("c", &[3u8; 16]).expect("c");
        assert_eq!(store.len(), 3);
        assert_eq!(store.read("b").expect("read"), Some(vec![2u8; 16]));
        // A fourth 16-byte page evicts the oldest.
        store.insert("d", &[4u8; 16]).expect("d");
        assert_eq!(store.len(), 3);
        assert!(store.read("a").expect("read").is_none());
        assert!(store.read("d").expect("read").is_some());
        assert_eq!(store.cache().recovery().discarded.len(), 0);
        let (writes, reads, evictions) = store.counters();
        assert_eq!((writes, reads, evictions), (4, 3, 1));

        store.remove("c").expect("remove");
        assert_eq!(store.len(), 2);
        drop(store);

        // Reopening sees exactly the entries that were written.
        let reopened = SpillStore::open(&dir, 64).expect("reopen");
        assert_eq!(reopened.len(), 2);
        assert_eq!(reopened.recovery_discards(), 0);

        let mut tiny = SpillStore::open(scratch("tiny"), 4).expect("tiny");
        assert!(matches!(
            tiny.insert("big", &[0u8; 5]),
            Err(SpillError::TooLarge { .. })
        ));
        assert!(matches!(
            SpillStore::open(scratch("zero"), 0),
            Err(SpillError::EmptyCapacity)
        ));
        assert!(tiny.is_empty());
        assert_eq!(tiny.capacity(), 4);
        assert_eq!(kv_key(7, 3), "kv-0000000000000007-00000003");
        let table = LeaseTable::new();
        assert_eq!(charged(&table, &reopened).0, reopened.bytes());
        fs::remove_dir_all(dir).ok();
    }
}
