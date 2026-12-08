//! Paged KV cache.
//!
//! The cache is a fixed pool of 64-token pages per layer. A sequence owns a
//! list of page ids (the block table); pages are never copied when a sequence
//! grows. Prefix sharing is by content hash: identical page contents under the
//! same model revision resolve to the same physical page, and a refcount keeps
//! it alive while any sequence refers to it.
//!
//! Phase 0.2.0 keeps the logic host-only and dtype-agnostic. GPU planes and
//! per-codec layouts land with the quantization update; the page geometry and
//! refcount rules are frozen here so a later kernel cannot change them.

use std::collections::HashMap;

/// Tokens per KV page. Fixed: the attention kernel reads whole pages.
pub const PAGE_TOKENS: usize = 64;

/// One layer's key and value geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KVCapacity {
    /// Model layers.
    pub layers: usize,
    /// KV heads per layer.
    pub kv_heads: usize,
    /// Elements per head.
    pub head_dim: usize,
    /// Bytes per element in the cache (2 = fp16/bf16, 1 = int8).
    pub element_bytes: usize,
}

impl KVCapacity {
    /// Bytes one page occupies across every layer (K and V planes together).
    #[must_use]
    pub fn bytes_per_page(&self) -> usize {
        2 * PAGE_TOKENS * self.layers * self.kv_heads * self.head_dim * self.element_bytes
    }

    /// Bytes per token across every layer (K and V).
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        2 * self.layers * self.kv_heads * self.head_dim * self.element_bytes
    }
}

/// A physical page and its sharing state.
#[derive(Debug, Clone)]
struct Page {
    tokens: usize,
    refs: usize,
    prefix: Option<u64>,
}

/// Allocation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KVError {
    /// No free page in the pool.
    #[error("KV pool exhausted: {requested} page(s) requested, {free} free")]
    Exhausted {
        /// Pages requested.
        requested: usize,
        /// Pages free at the time.
        free: usize,
    },

    /// A sequence id was opened twice.
    #[error("sequence {0} is already open")]
    DuplicateSequence(u64),

    /// A page was appended before the sequence was opened.
    #[error("sequence {0} is not open")]
    UnknownSequence(u64),

    /// A sequence asked for a page beyond its table.
    #[error("page index {index} out of range for sequence with {len} page(s)")]
    NoSuchPage {
        /// Requested index.
        index: usize,
        /// Sequence length in pages.
        len: usize,
    },

    /// A shared page cannot be written while another sequence owns it.
    #[error("page {page} is shared by {refs} sequences and cannot be appended")]
    SharedWrite {
        /// Page id.
        page: u32,
        /// Reference count.
        refs: usize,
    },
}

/// Result alias for KV operations.
pub type Result<T> = std::result::Result<T, KVError>;

/// Host-side paged KV pool.
#[derive(Debug)]
pub struct KVStore {
    capacity: KVCapacity,
    pages: Vec<Page>,
    free: Vec<u32>,
    /// Prefix hash → page id, for pages whose content is complete.
    index: HashMap<u64, u32>,
    /// Pages per sequence, keyed by sequence id.
    tables: HashMap<u64, Vec<u32>>,
}

impl KVStore {
    /// Create a pool with exactly `pages` physical pages.
    #[must_use]
    pub fn new(capacity: KVCapacity, pages: usize) -> Self {
        let mut free: Vec<u32> = (0..pages as u32).rev().collect();
        free.shrink_to_fit();
        let pages = (0..pages)
            .map(|_| Page {
                tokens: 0,
                refs: 0,
                prefix: None,
            })
            .collect();
        Self {
            capacity,
            pages,
            free,
            index: HashMap::new(),
            tables: HashMap::new(),
        }
    }

    /// Pool geometry.
    #[must_use]
    pub fn capacity(&self) -> KVCapacity {
        self.capacity
    }

    /// Free page count.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// Total page count.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.pages.len()
    }

    /// Begin a new sequence and return its id.
    pub fn open(&mut self, sequence: u64) -> Result<()> {
        if self.tables.contains_key(&sequence) {
            return Err(KVError::DuplicateSequence(sequence));
        }
        self.tables.insert(sequence, Vec::new());
        Ok(())
    }

    /// Append one page to a sequence, allocating it if needed.
    ///
    /// `prefix` is the content hash of the page once it is complete; passing
    /// `None` allocates a private page. A hit reuses the existing page and
    /// bumps its refcount.
    pub fn append(&mut self, sequence: u64, prefix: Option<u64>) -> Result<u32> {
        let page = match prefix {
            Some(hash) => {
                if let Some(&page) = self.index.get(&hash) {
                    self.pages[page as usize].refs += 1;
                    page
                } else {
                    let page = self.allocate(Some(hash))?;
                    self.index.insert(hash, page);
                    page
                }
            }
            None => self.allocate(None)?,
        };
        self.tables
            .get_mut(&sequence)
            .ok_or(KVError::UnknownSequence(sequence))?
            .push(page);
        Ok(page)
    }

    fn allocate(&mut self, prefix: Option<u64>) -> Result<u32> {
        let page = self.free.pop().ok_or(KVError::Exhausted {
            requested: 1,
            free: 0,
        })?;
        let slot = &mut self.pages[page as usize];
        slot.refs = 1;
        slot.tokens = PAGE_TOKENS;
        slot.prefix = prefix;
        Ok(page)
    }

    /// Page table of a sequence.
    #[must_use]
    pub fn table(&self, sequence: u64) -> Option<&[u32]> {
        self.tables.get(&sequence).map(Vec::as_slice)
    }

    /// Physical page id at `index` in a sequence.
    pub fn page_at(&self, sequence: u64, index: usize) -> Result<u32> {
        let table = self
            .tables
            .get(&sequence)
            .ok_or(KVError::NoSuchPage { index, len: 0 })?;
        table.get(index).copied().ok_or(KVError::NoSuchPage {
            index,
            len: table.len(),
        })
    }

    /// Reference count of a page (0 when free).
    #[must_use]
    pub fn refs(&self, page: u32) -> usize {
        self.pages.get(page as usize).map_or(0, |slot| slot.refs)
    }

    /// Release a sequence's pages. A page whose refcount reaches zero returns
    /// to the free list and its prefix entry is dropped.
    pub fn close(&mut self, sequence: u64) {
        let Some(table) = self.tables.remove(&sequence) else {
            return;
        };
        for page in table {
            let slot = &mut self.pages[page as usize];
            debug_assert!(slot.refs > 0);
            slot.refs -= 1;
            if slot.refs == 0 {
                if let Some(hash) = slot.prefix.take() {
                    if self.index.get(&hash) == Some(&page) {
                        self.index.remove(&hash);
                    }
                }
                slot.tokens = 0;
                self.free.push(page);
            }
        }
    }

    /// Whether every page has been returned (the pool is leak-free).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.free.len() == self.pages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity() -> KVCapacity {
        KVCapacity {
            layers: 2,
            kv_heads: 4,
            head_dim: 64,
            element_bytes: 2,
        }
    }

    #[test]
    fn bytes_per_token_matches_geometry() {
        assert_eq!(capacity().bytes_per_token(), 2 * 2 * 4 * 64 * 2);
        assert_eq!(
            capacity().bytes_per_page(),
            PAGE_TOKENS * capacity().bytes_per_token()
        );
    }

    #[test]
    fn prefix_hit_shares_and_refcounts() {
        let mut store = KVStore::new(capacity(), 8);
        store.open(1).unwrap();
        store.open(2).unwrap();
        let a = store.append(1, Some(42)).unwrap();
        let b = store.append(2, Some(42)).unwrap();
        assert_eq!(a, b);
        assert_eq!(store.refs(a), 2);
        assert_eq!(store.free_pages(), 7);

        store.close(1);
        assert_eq!(store.refs(a), 1);
        assert_eq!(store.free_pages(), 7);
        store.close(2);
        assert_eq!(store.refs(a), 0);
        assert_eq!(store.free_pages(), 8);
        assert!(store.is_closed());
    }

    #[test]
    fn distinct_prefixes_allocate_distinct_pages() {
        let mut store = KVStore::new(capacity(), 4);
        store.open(1).unwrap();
        let a = store.append(1, Some(1)).unwrap();
        let b = store.append(1, Some(2)).unwrap();
        assert_ne!(a, b);
        assert_eq!(store.table(1).unwrap(), &[a, b]);
    }

    #[test]
    fn exhaustion_is_reported_not_panicked() {
        let mut store = KVStore::new(capacity(), 1);
        store.open(1).unwrap();
        store.append(1, None).unwrap();
        let err = store.append(1, Some(9)).unwrap_err();
        assert_eq!(
            err,
            KVError::Exhausted {
                requested: 1,
                free: 0
            }
        );
    }

    #[test]
    fn page_lookup_reports_range() {
        let mut store = KVStore::new(capacity(), 4);
        store.open(1).unwrap();
        store.append(1, None).unwrap();
        assert!(store.page_at(1, 0).is_ok());
        assert_eq!(
            store.page_at(1, 3).unwrap_err(),
            KVError::NoSuchPage { index: 3, len: 1 }
        );
        assert_eq!(
            store.page_at(99, 0).unwrap_err(),
            KVError::NoSuchPage { index: 0, len: 0 }
        );
    }

    #[test]
    fn close_releases_everything() {
        let mut store = KVStore::new(capacity(), 4);
        store.open(1).unwrap();
        store.append(1, Some(1)).unwrap();
        store.append(1, Some(2)).unwrap();
        store.append(1, None).unwrap();
        assert_eq!(store.free_pages(), 1);
        store.close(1);
        assert_eq!(store.free_pages(), 4);
        assert!(store.is_closed());
    }
}
