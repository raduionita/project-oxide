//! Per-layer K/V planes on the GPU, with the host's paged block table.
//!
//! The plane storage is one `MTLBuffer` per layer per side (`K` and `V`), so a
//! layer's cache is contiguous and fully coalesced. Pages come from the host
//! [`KVStore`] allocator: it already owns the free list, prefix hashing and
//! refcounts, and a page index is a physical page number, which is exactly the
//! offset into a plane. Prefix sharing therefore shares GPU storage for free —
//! two sequences with the same prefix point at the same page and therefore at
//! the same bytes.
//!
//! Planes are byte-addressed. The element type (f32 today, an affine codec in
//! Update 0.3.0) is described by [`KVCapacity::element_bytes`], so the codec can
//! change without changing this allocator.

use oxide_metal::{Buffer, Device, MetalError};

use crate::kv::{KVCapacity, KVError, KVStore, PAGE_TOKENS};

/// Why a plane operation failed.
#[derive(Debug, thiserror::Error)]
pub enum GpuKvError {
    /// The block table refused the operation.
    #[error(transparent)]
    Table(#[from] KVError),

    /// A Metal allocation failed.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// A page write did not carry a whole page.
    #[error("{plane} page is {expected} byte(s), got {actual}")]
    PageBytes {
        /// Which side (`k` or `v`).
        plane: &'static str,
        /// Required byte length.
        expected: usize,
        /// Supplied byte length.
        actual: usize,
    },

    /// The sequence has no such page.
    #[error("sequence {sequence} has no page {page}")]
    NoPage {
        /// Sequence id.
        sequence: u64,
        /// Logical page index.
        page: usize,
    },
}

/// Result alias for plane operations.
pub type Result<T> = std::result::Result<T, GpuKvError>;

/// GPU-resident K and V planes backed by the host block table.
pub struct GpuKvPlanes {
    capacity: KVCapacity,
    store: KVStore,
    k: Vec<Buffer>,
    v: Vec<Buffer>,
}

impl std::fmt::Debug for GpuKvPlanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuKvPlanes")
            .field("capacity", &self.capacity)
            .field("pages", &self.store.total_pages())
            .field("free", &self.store.free_pages())
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl GpuKvPlanes {
    /// Allocate `pages` pages per layer on `device`.
    ///
    /// # Errors
    /// Returns [`GpuKvError::Metal`] when a plane cannot be allocated.
    pub fn new(device: &Device, capacity: KVCapacity, pages: usize) -> Result<Self> {
        let plane_bytes = capacity.bytes_per_page() / 2;
        let mut k = Vec::with_capacity(capacity.layers);
        let mut v = Vec::with_capacity(capacity.layers);
        for _ in 0..capacity.layers {
            k.push(device.allocate(plane_bytes * pages)?);
            v.push(device.allocate(plane_bytes * pages)?);
        }
        Ok(Self {
            capacity,
            store: KVStore::new(capacity, pages),
            k,
            v,
        })
    }

    /// Geometry this allocator was built for.
    #[must_use]
    pub fn capacity(&self) -> KVCapacity {
        self.capacity
    }

    /// Bytes allocated for one side (`K` or `V`) across every layer.
    #[must_use]
    pub fn plane_bytes(&self) -> usize {
        self.capacity.bytes_per_page() / 2 * self.store.total_pages()
    }

    /// Bytes allocated in total, both sides and every layer.
    #[must_use]
    pub fn bytes(&self) -> usize {
        2 * self.plane_bytes()
    }

    /// Pages in the pool.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.store.total_pages()
    }

    /// Pages not in use.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.store.free_pages()
    }

    /// The `K` plane buffer for a layer, for a command encoder to bind.
    #[must_use]
    pub fn k_buffer(&self, layer: usize) -> Option<&Buffer> {
        self.k.get(layer)
    }

    /// The `V` plane buffer for a layer.
    #[must_use]
    pub fn v_buffer(&self, layer: usize) -> Option<&Buffer> {
        self.v.get(layer)
    }

    /// Byte offset of a physical page inside a plane.
    #[must_use]
    pub fn page_offset(&self, physical: u32) -> usize {
        physical as usize * (self.capacity.bytes_per_page() / 2)
    }

    /// Opens a sequence with an empty table.
    ///
    /// # Errors
    /// Returns [`GpuKvError::Table`] when the sequence is already open.
    pub fn open(&mut self, sequence: u64) -> Result<()> {
        self.store.open(sequence)?;
        Ok(())
    }

    /// Appends one page to `sequence`, sharing a prefix page when `prefix` hits.
    ///
    /// # Errors
    /// Returns [`GpuKvError::Table`] when the sequence is unknown or the pool is
    /// exhausted.
    pub fn append(&mut self, sequence: u64, prefix: Option<u64>) -> Result<u32> {
        Ok(self.store.append(sequence, prefix)?)
    }

    /// Physical page numbers of a sequence.
    #[must_use]
    pub fn table(&self, sequence: u64) -> Option<&[u32]> {
        self.store.table(sequence)
    }

    /// Refcount of a physical page.
    #[must_use]
    pub fn refs(&self, physical: u32) -> usize {
        self.store.refs(physical)
    }

    /// Writes one page of `K` and `V` bytes for every layer.
    ///
    /// `k` and `v` are `layers × page_bytes`, packed layer after layer, which
    /// is the layout a fused attention kernel reads.
    ///
    /// # Errors
    /// Returns [`GpuKvError::PageBytes`] when a slice is not `layers ×
    /// page_bytes`, and [`GpuKvError::NoPage`] when the sequence has no such
    /// page.
    pub fn write_page(&mut self, sequence: u64, page: usize, k: &[u8], v: &[u8]) -> Result<()> {
        let physical = self.store.page_at(sequence, page)?;
        let page_bytes = self.capacity.bytes_per_page() / 2;
        let expected = page_bytes * self.capacity.layers;
        if k.len() != expected {
            return Err(GpuKvError::PageBytes {
                plane: "k",
                expected,
                actual: k.len(),
            });
        }
        if v.len() != expected {
            return Err(GpuKvError::PageBytes {
                plane: "v",
                expected,
                actual: v.len(),
            });
        }
        let offset = self.page_offset(physical);
        for (layer, buffer) in self.k.iter_mut().enumerate() {
            let start = layer * page_bytes;
            buffer.as_mut_slice()[offset..offset + page_bytes]
                .copy_from_slice(&k[start..start + page_bytes]);
        }
        for (layer, buffer) in self.v.iter_mut().enumerate() {
            let start = layer * page_bytes;
            buffer.as_mut_slice()[offset..offset + page_bytes]
                .copy_from_slice(&v[start..start + page_bytes]);
        }
        Ok(())
    }

    /// Reads one page back, in the same layout [`write_page`](Self::write_page)
    /// accepts.
    ///
    /// # Errors
    /// Returns [`GpuKvError::NoPage`] when the sequence has no such page.
    pub fn read_page(&self, sequence: u64, page: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        let physical = self.store.page_at(sequence, page)?;
        let page_bytes = self.capacity.bytes_per_page() / 2;
        let offset = self.page_offset(physical);
        let mut k = vec![0u8; page_bytes * self.capacity.layers];
        let mut v = vec![0u8; page_bytes * self.capacity.layers];
        for (layer, buffer) in self.k.iter().enumerate() {
            let start = layer * page_bytes;
            k[start..start + page_bytes]
                .copy_from_slice(&buffer.as_slice()[offset..offset + page_bytes]);
        }
        for (layer, buffer) in self.v.iter().enumerate() {
            let start = layer * page_bytes;
            v[start..start + page_bytes]
                .copy_from_slice(&buffer.as_slice()[offset..offset + page_bytes]);
        }
        Ok((k, v))
    }

    /// Token capacity of one plane, in tokens.
    #[must_use]
    pub fn capacity_tokens(&self) -> usize {
        self.store.total_pages() * PAGE_TOKENS
    }

    /// Closes a sequence, freeing pages whose refcount reaches zero.
    ///
    /// Unknown sequences are ignored, matching the host store.
    pub fn close(&mut self, sequence: u64) {
        self.store.close(sequence);
    }

    /// Whether every page has been returned.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.store.is_closed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity() -> KVCapacity {
        KVCapacity {
            layers: 2,
            kv_heads: 2,
            head_dim: 4,
            element_bytes: 4,
        }
    }

    fn pattern(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|index| seed.wrapping_add((index % 251) as u8))
            .collect()
    }

    fn device() -> Option<Device> {
        Device::system_default().ok()
    }

    #[test]
    fn geometry_matches_the_host_capacity() {
        let Some(device) = device() else {
            return;
        };
        let capacity = capacity();
        let planes = GpuKvPlanes::new(&device, capacity, 4).unwrap();
        assert_eq!(planes.total_pages(), 4);
        assert_eq!(planes.capacity_tokens(), 4 * PAGE_TOKENS);
        // `bytes_per_page` already counts both sides and every layer.
        assert_eq!(planes.bytes(), capacity.bytes_per_page() * 4);
        assert_eq!(planes.plane_bytes(), 4 * capacity.bytes_per_page() / 2);
        assert_eq!(planes.page_offset(2), 2 * capacity.bytes_per_page() / 2);
    }

    #[test]
    fn block_table_and_bytes_match_the_host_store() {
        let Some(device) = device() else {
            return;
        };
        let capacity = capacity();
        let mut planes = GpuKvPlanes::new(&device, capacity, 8).unwrap();
        let mut host = KVStore::new(capacity, 8);
        for sequence in [1u64, 2] {
            planes.open(sequence).unwrap();
            host.open(sequence).unwrap();
        }

        let page_bytes = capacity.bytes_per_page() / 2 * capacity.layers;
        // Sequence 1 owns two pages; sequence 2 shares the second by prefix.
        for (sequence, prefix, seed) in [(1u64, None, 1u8), (1, Some(0xA1), 11)] {
            let gpu = planes.append(sequence, prefix).unwrap();
            let cpu = host.append(sequence, prefix).unwrap();
            assert_eq!(gpu, cpu, "page allocator divergence");
            let page = planes.table(sequence).unwrap().len() - 1;
            planes
                .write_page(
                    sequence,
                    page,
                    &pattern(seed, page_bytes),
                    &pattern(9, page_bytes),
                )
                .unwrap();
        }
        let shared = planes.append(2, Some(0xA1)).unwrap();
        assert_eq!(shared, host.append(2, Some(0xA1)).unwrap());

        assert_eq!(planes.table(1), host.table(1));
        assert_eq!(planes.table(2), host.table(2));
        assert_eq!(planes.table(1).unwrap().len(), 2);
        assert_eq!(planes.table(2).unwrap(), &[shared]);
        assert_eq!(planes.refs(shared), 2);

        let (sharing, _) = planes.read_page(2, 0).unwrap();
        let (original, _) = planes.read_page(1, 1).unwrap();
        assert_eq!(sharing, original, "prefix sharing must share plane bytes");
        assert_eq!(sharing, pattern(11, page_bytes));
    }

    #[test]
    fn pages_round_trip_through_the_planes() {
        let Some(device) = device() else {
            return;
        };
        let capacity = capacity();
        let mut planes = GpuKvPlanes::new(&device, capacity, 4).unwrap();
        planes.open(9).unwrap();
        planes.append(9, None).unwrap();
        planes.append(9, None).unwrap();

        let page_bytes = capacity.bytes_per_page() / 2 * capacity.layers;
        let k = pattern(3, page_bytes);
        let v = pattern(200, page_bytes);
        planes.write_page(9, 1, &k, &v).unwrap();
        assert_eq!(planes.read_page(9, 1).unwrap(), (k.clone(), v.clone()));

        // Page 0 was never written and must still be zero.
        let (empty_k, empty_v) = planes.read_page(9, 0).unwrap();
        assert!(empty_k.iter().all(|&byte| byte == 0));
        assert!(empty_v.iter().all(|&byte| byte == 0));

        // A short write is refused rather than silently truncated.
        assert!(matches!(
            planes.write_page(9, 1, &k[..page_bytes / 2], &v),
            Err(GpuKvError::PageBytes { plane: "k", .. })
        ));
    }

    #[test]
    fn closing_releases_every_page() {
        let Some(device) = device() else {
            return;
        };
        let capacity = capacity();
        let mut planes = GpuKvPlanes::new(&device, capacity, 4).unwrap();
        planes.open(3).unwrap();
        planes.append(3, None).unwrap();
        planes.append(3, None).unwrap();
        assert_eq!(planes.free_pages(), 2);
        planes.close(3);
        assert_eq!(planes.free_pages(), 4);
        assert!(planes.is_closed());
    }
}
