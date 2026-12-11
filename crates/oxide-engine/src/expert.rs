//! Expert slot arena and streamed expert staging.
//!
//! The arena owns fixed 16 KiB GPU slots; the store maps `(layer, expert)` to
//! the first slot of its record and reads records in bounded chunks.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use oxide_io::{ExpertRecord, ExpertSlice, SlabIndex, SlabReader};

/// One GPU slot, matching the page size the slab packer uses.
pub const SLOT_BYTES: usize = 16 * 1024;

/// Expert store failure.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// The record is absent from the manifest.
    #[error("expert layer {layer} expert {expert} has no record")]
    Missing { layer: u16, expert: u16 },
    /// The arena cannot hold the record.
    #[error("expert layer {layer} expert {expert} needs {need} slots, {free} free")]
    NoSlots {
        layer: u16,
        expert: u16,
        need: usize,
        free: usize,
    },
    /// A chunk would exceed the declared maximum.
    #[error("chunk {len} exceeds max_buffer_length {max}")]
    Chunk { len: usize, max: usize },
    /// The chunk limit must be non-zero.
    #[error("max_buffer_length must be greater than zero")]
    ZeroChunk,
    /// The slab read failed.
    #[error(transparent)]
    Io(#[from] oxide_io::IoError),
}

/// Result alias for the expert store.
pub type Result<T> = std::result::Result<T, ExpertError>;

/// Key for one cached expert region.
type CacheKey = (u16, u16, u8);

/// Finds a key in an ARC list.
fn position(list: &VecDeque<(CacheKey, usize)>, key: CacheKey) -> Option<usize> {
    list.iter().position(|entry| entry.0 == key)
}

/// Removes a key from an ARC list and returns its byte length.
fn take(list: &mut VecDeque<(CacheKey, usize)>, key: CacheKey) -> Option<usize> {
    let position = position(list, key)?;
    list.remove(position).map(|entry| entry.1)
}

/// A bounded host-RAM expert cache with ARC admission.
#[derive(Debug)]
pub struct ExpertCache {
    max_bytes: usize,
    used: usize,
    target: usize,
    t1: VecDeque<(CacheKey, usize)>,
    t2: VecDeque<(CacheKey, usize)>,
    b1: VecDeque<(CacheKey, usize)>,
    b2: VecDeque<(CacheKey, usize)>,
    entries: HashMap<CacheKey, Vec<u8>>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ExpertCache {
    /// A cache that holds at most `max_bytes` of expert records.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used: 0,
            target: 0,
            t1: VecDeque::new(),
            t2: VecDeque::new(),
            b1: VecDeque::new(),
            b2: VecDeque::new(),
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Bytes currently held.
    #[must_use]
    pub fn used(&self) -> usize {
        self.used
    }

    /// Maximum bytes this cache will hold.
    #[must_use]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Drops every cached record and returns the bytes freed.
    pub fn clear(&mut self) -> usize {
        let freed = self.used;
        self.entries.clear();
        self.t1.clear();
        self.t2.clear();
        self.b1.clear();
        self.b2.clear();
        self.used = 0;
        self.target = 0;
        freed
    }

    /// Whether a region is resident, without touching the hit counters.
    #[must_use]
    pub fn contains(&self, layer: u16, expert: u16, region: u8) -> bool {
        self.entries.contains_key(&(layer, expert, region))
    }

    /// Counts a region that had to be read from the slab.
    pub fn record_miss(&mut self) {
        self.misses += 1;
    }

    /// Cache hits, misses and evictions since construction.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    /// Returns a cached record and marks it most recently used.
    pub fn get(&mut self, layer: u16, expert: u16) -> Option<&[u8]> {
        self.get_region(layer, expert, 0)
    }

    /// Returns one cached region and promotes it to the frequent list.
    pub fn get_region(&mut self, layer: u16, expert: u16, region: u8) -> Option<&[u8]> {
        let key = (layer, expert, region);
        if !self.entries.contains_key(&key) {
            self.misses += 1;
            return None;
        }
        self.hits += 1;
        // A second access moves the region from recent to frequent.
        if let Some(len) = take(&mut self.t1, key) {
            self.t2.push_back((key, len));
        } else if let Some(position) = position(&self.t2, key) {
            if let Some(entry) = self.t2.remove(position) {
                self.t2.push_back(entry);
            }
        }
        self.entries.get(&key).map(Vec::as_slice)
    }

    /// Inserts a record through ARC admission.
    ///
    /// Returns false when the record is larger than the whole cache.
    pub fn insert(&mut self, layer: u16, expert: u16, bytes: Vec<u8>) -> bool {
        self.insert_region(layer, expert, 0, bytes)
    }

    /// Inserts one region through ARC admission.
    ///
    /// Returns false when the region is larger than the whole cache.
    pub fn insert_region(&mut self, layer: u16, expert: u16, region: u8, bytes: Vec<u8>) -> bool {
        let len = bytes.len();
        if len > self.max_bytes {
            return false;
        }
        let key = (layer, expert, region);
        // Replace an existing region in place.
        if let Some(previous) = self.entries.remove(&key) {
            self.used -= previous.len();
            take(&mut self.t1, key);
            take(&mut self.t2, key);
        }
        // A ghost hit adapts the recent target and admits to the frequent list.
        if let Some(ghost) = take(&mut self.b1, key) {
            self.target = (self.target + ghost).min(self.max_bytes);
            self.t2.push_back((key, len));
        } else if let Some(ghost) = take(&mut self.b2, key) {
            self.target = self.target.saturating_sub(ghost);
            self.t2.push_back((key, len));
        } else {
            self.t1.push_back((key, len));
        }
        self.used += len;
        self.entries.insert(key, bytes);
        self.evict();
        true
    }

    /// Evicts resident regions until the byte budget fits, using ARC's target.
    fn evict(&mut self) {
        while self.used > self.max_bytes {
            let t1_bytes = self.t1.iter().map(|entry| entry.1).sum::<usize>();
            // Prefer the recent list when it exceeds the adaptive target.
            let from_t1 = t1_bytes > self.target && !self.t1.is_empty() || self.t2.is_empty();
            let entry = if from_t1 {
                self.t1.pop_front()
            } else {
                self.t2.pop_front()
            };
            let Some((key, len)) = entry else {
                break;
            };
            if self.entries.remove(&key).is_none() {
                continue;
            }
            self.used = self.used.saturating_sub(len);
            self.evictions += 1;
            if from_t1 {
                self.b1.push_back((key, len));
            } else {
                self.b2.push_back((key, len));
            }
            self.trim_ghosts();
        }
    }

    /// Keeps ghost lists within one cache worth of bytes.
    fn trim_ghosts(&mut self) {
        let mut ghost = self
            .b1
            .iter()
            .chain(self.b2.iter())
            .map(|entry| entry.1)
            .sum::<usize>();
        while ghost > self.max_bytes {
            let removed = if self.b1.len() >= self.b2.len() {
                self.b1.pop_front()
            } else {
                self.b2.pop_front()
            };
            match removed {
                Some((_, len)) => ghost -= len,
                None => break,
            }
        }
    }

    /// Reads a record from the slab, using the cache when it is present.
    ///
    /// # Errors
    /// Returns [`ExpertError`] when the record is missing or the read fails.
    pub fn load(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: u16,
        expert: u16,
    ) -> Result<Vec<u8>> {
        if let Some(bytes) = self.get(layer, expert) {
            return Ok(bytes.to_vec());
        }
        let bytes = index.read_expert(reader, layer, expert)?;
        self.insert(layer, expert, bytes.clone());
        Ok(bytes)
    }

    /// Reads one region through the cache.
    ///
    /// # Errors
    /// Returns [`ExpertError`] when the read fails.
    pub fn load_region(
        &mut self,
        reader: &SlabReader,
        layer: u16,
        expert: u16,
        region: u8,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>> {
        if let Some(bytes) = self.get_region(layer, expert, region) {
            return Ok(bytes.to_vec());
        }
        let bytes = reader.read(offset, len)?;
        self.insert_region(layer, expert, region, bytes.clone());
        Ok(bytes)
    }
}

/// Predicts the next token's routed experts from an EMA hot set and pair counts.
#[derive(Debug)]
pub struct ExpertPredictor {
    layers: usize,
    experts: usize,
    decay: f32,
    hot: Vec<Vec<f32>>,
    pairs: Vec<Vec<HashMap<u16, f32>>>,
    pending: Vec<Vec<u16>>,
    checks: u64,
    hits: u64,
    prefetched: u64,
}

impl ExpertPredictor {
    /// A predictor with one hot set and pair table per layer.
    #[must_use]
    pub fn new(layers: usize, experts: usize) -> Self {
        Self {
            layers,
            experts,
            decay: 0.9,
            hot: vec![vec![0.0; experts]; layers],
            pairs: (0..layers).map(|_| vec![HashMap::new(); experts]).collect(),
            pending: vec![Vec::new(); layers],
            checks: 0,
            hits: 0,
            prefetched: 0,
        }
    }

    /// Scores the previous guess and folds the observed set into the model.
    pub fn observe(&mut self, layer: usize, chosen: &[usize]) {
        if layer >= self.layers {
            return;
        }
        // A pending guess only counts once the layer has actually routed.
        let previous = std::mem::take(&mut self.pending[layer]);
        for expert in previous {
            self.checks += 1;
            if chosen.contains(&(expert as usize)) {
                self.hits += 1;
            }
        }
        // Decay the hot set so recent routing outweighs old counts.
        for value in &mut self.hot[layer] {
            *value *= self.decay;
        }
        for &expert in chosen {
            if let Some(value) = self.hot[layer].get_mut(expert) {
                *value += 1.0 - self.decay;
            }
        }
        // Co-activation counts are directional and decay with every token.
        for &left in chosen {
            for &right in chosen {
                if left != right {
                    let entry = self.pairs[layer][left].entry(right as u16).or_insert(0.0);
                    *entry = *entry * self.decay + 1.0;
                }
            }
        }
    }

    /// Picks the strongest experts that the layer did not route this token.
    pub fn predict(&mut self, layer: usize, chosen: &[usize], top: usize) -> Vec<u16> {
        if layer >= self.layers || top == 0 {
            return Vec::new();
        }
        let mut scores = vec![0.0f32; self.experts];
        for (expert, score) in scores.iter_mut().enumerate() {
            *score = 0.5 * self.hot[layer][expert];
        }
        // Average pair weight per source so a busy expert cannot dominate.
        for &source in chosen {
            let Some(table) = self.pairs[layer].get(source) else {
                continue;
            };
            let total = table.values().sum::<f32>();
            if total <= 0.0 {
                continue;
            }
            for (target, value) in table {
                if let Some(score) = scores.get_mut(*target as usize) {
                    *score += 0.5 * value / total;
                }
            }
        }
        // A rerouted expert cannot also be a prediction.
        for &expert in chosen {
            if let Some(score) = scores.get_mut(expert) {
                *score = f32::NEG_INFINITY;
            }
        }
        let mut ranked = (0..self.experts).collect::<Vec<_>>();
        ranked.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
        let picks = ranked
            .into_iter()
            .take(top)
            .map(|expert| expert as u16)
            .collect::<Vec<_>>();
        self.pending[layer].clone_from(&picks);
        picks
    }

    /// Prediction checks, hits and prefetched regions.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.checks, self.hits, self.prefetched)
    }

    /// Charges predicted prefetch regions to the predictor.
    pub fn record_prefetch(&mut self, regions: u64) {
        self.prefetched += regions;
    }
}

/// A contiguous run of slots owned by one expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub first: u32,
    pub slots: u32,
}

impl Placement {
    /// Slot indices in the run.
    pub fn range(self) -> std::ops::Range<u32> {
        self.first..self.first + self.slots
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Owner {
    layer: u16,
    expert: u16,
}

/// Fixed-size slot allocator with first-fit contiguous runs.
#[derive(Debug, Clone)]
pub struct ExpertArena {
    slot_bytes: usize,
    owners: Vec<Option<Owner>>,
}

impl ExpertArena {
    /// Arena with `slots` slots of [`SLOT_BYTES`].
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self::with_slot_bytes(slots, SLOT_BYTES)
    }

    /// Arena with an explicit slot size, mainly for tests.
    #[must_use]
    pub fn with_slot_bytes(slots: usize, slot_bytes: usize) -> Self {
        Self {
            slot_bytes: slot_bytes.max(1),
            owners: vec![None; slots],
        }
    }

    /// Bytes one slot holds.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Total slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.owners.len()
    }

    /// Slots currently free.
    #[must_use]
    pub fn free_slots(&self) -> usize {
        self.owners.iter().filter(|owner| owner.is_none()).count()
    }

    /// Slots needed for `bytes`.
    #[must_use]
    pub fn slots_for(&self, bytes: u64) -> usize {
        let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
        bytes.div_ceil(self.slot_bytes)
    }

    /// Allocates a contiguous run for one expert.
    ///
    /// # Errors
    /// Returns [`ExpertError::NoSlots`] when no run fits.
    pub fn allocate(&mut self, layer: u16, expert: u16, bytes: u64) -> Result<Placement> {
        let need = self.slots_for(bytes).max(1);
        let mut run = 0usize;
        for index in 0..self.owners.len() {
            if self.owners[index].is_none() {
                run += 1;
                if run == need {
                    let first = index + 1 - need;
                    let owner = Owner { layer, expert };
                    for slot in &mut self.owners[first..=index] {
                        *slot = Some(owner);
                    }
                    return Ok(Placement {
                        first: first as u32,
                        slots: need as u32,
                    });
                }
            } else {
                run = 0;
            }
        }
        Err(ExpertError::NoSlots {
            layer,
            expert,
            need,
            free: self.free_slots(),
        })
    }

    /// Releases every slot owned by one expert.
    pub fn release(&mut self, layer: u16, expert: u16) -> bool {
        let owner = Owner { layer, expert };
        let mut released = false;
        for slot in &mut self.owners {
            if *slot == Some(owner) {
                *slot = None;
                released = true;
            }
        }
        released
    }

    /// Releases every slot, ending a generation.
    pub fn clear(&mut self) {
        self.owners.fill(None);
    }
}

/// Streamed expert records with a slot table.
pub struct ExpertStore {
    arena: ExpertArena,
    records: Vec<ExpertRecord>,
    /// `(layer * stride) + expert` -> first slot, `u32::MAX` when absent.
    slot_of: Vec<u32>,
    slot_bits: Vec<u8>,
    stride: usize,
    max_buffer_length: u64,
}

impl ExpertStore {
    /// Builds the table from a slab manifest.
    ///
    /// # Errors
    /// Returns [`ExpertError::ZeroChunk`] when the chunk limit is zero.
    pub fn new(
        records: impl IntoIterator<Item = ExpertRecord>,
        arena: ExpertArena,
        max_buffer_length: u64,
    ) -> Result<Self> {
        if max_buffer_length == 0 {
            return Err(ExpertError::ZeroChunk);
        }
        let records: Vec<ExpertRecord> = records.into_iter().collect();
        Self::build(records, &[], arena, max_buffer_length)
    }

    /// Builds the table from a whole manifest, including stacked expert slices.
    ///
    /// # Errors
    /// Returns [`ExpertError::ZeroChunk`] when the chunk limit is zero.
    pub fn from_index(
        index: &SlabIndex,
        arena: ExpertArena,
        max_buffer_length: u64,
    ) -> Result<Self> {
        Self::build(
            index.experts.clone(),
            &index.expert_slices,
            arena,
            max_buffer_length,
        )
    }

    fn build(
        records: Vec<ExpertRecord>,
        slices: &[ExpertSlice],
        arena: ExpertArena,
        max_buffer_length: u64,
    ) -> Result<Self> {
        if max_buffer_length == 0 {
            return Err(ExpertError::ZeroChunk);
        }
        let max_layer = records
            .iter()
            .map(|record| record.layer)
            .chain(slices.iter().map(|slice| slice.layer))
            .max()
            .unwrap_or(0);
        let max_expert = records
            .iter()
            .map(|record| record.expert)
            .chain(slices.iter().map(|slice| slice.expert))
            .max()
            .unwrap_or(0);
        let stride = usize::from(max_expert) + 1;
        let slot_of = vec![u32::MAX; (usize::from(max_layer) + 1) * stride];
        let slot_bits = vec![0; arena.slots()];
        Ok(Self {
            arena,
            records,
            slot_of,
            slot_bits,
            stride,
            max_buffer_length,
        })
    }

    /// Arena backing the store.
    #[must_use]
    pub fn arena(&self) -> &ExpertArena {
        &self.arena
    }

    /// Records known to the store.
    #[must_use]
    pub fn records(&self) -> &[ExpertRecord] {
        &self.records
    }

    /// First slot for one expert, when staged.
    #[must_use]
    pub fn slot_of(&self, layer: u16, expert: u16) -> Option<u32> {
        let index = usize::from(layer) * self.stride + usize::from(expert);
        self.slot_of
            .get(index)
            .copied()
            .filter(|slot| *slot != u32::MAX)
    }

    /// Bits of the expert currently in this expert's first slot.
    #[must_use]
    pub fn bits_of(&self, layer: u16, expert: u16) -> Option<u8> {
        let slot = self.slot_of(layer, expert)?;
        self.slot_bits
            .get(slot as usize)
            .copied()
            .filter(|bits| *bits != 0)
    }

    /// Record for one expert.
    #[must_use]
    pub fn record(&self, layer: u16, expert: u16) -> Option<&ExpertRecord> {
        self.records
            .iter()
            .find(|record| record.layer == layer && record.expert == expert)
    }

    /// Stages one expert from the slab, in chunks bounded by the chunk limit.
    ///
    /// # Errors
    /// Returns [`ExpertError`] when the record is missing, the arena is full,
    /// or the read fails.
    pub fn stage(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        layer: u16,
        expert: u16,
    ) -> Result<Placement> {
        if self.slot_of(layer, expert).is_some() {
            return Err(ExpertError::Missing { layer, expert });
        }
        let slices: Vec<&oxide_io::ExpertSlice> = index
            .expert_slices
            .iter()
            .filter(|slice| slice.layer == layer && slice.expert == expert)
            .collect();
        // Stacked expert tensors arrive as slices, one per packed projection.
        if !slices.is_empty() {
            let bytes = slices.iter().map(|slice| slice.len).sum::<u64>();
            let bits = slices.iter().map(|slice| slice.bits).max().unwrap_or(0);
            let placement = self.arena.allocate(layer, expert, bytes)?;
            for slice in slices {
                let mut offset = 0u64;
                while offset < slice.len {
                    let len = (slice.len - offset).min(self.max_buffer_length);
                    reader.read(slice.offset + offset, len)?;
                    offset += len;
                }
            }
            let index = usize::from(layer) * self.stride + usize::from(expert);
            self.slot_of[index] = placement.first;
            for slot in placement.range() {
                if let Some(value) = self.slot_bits.get_mut(slot as usize) {
                    *value = bits;
                }
            }
            return Ok(placement);
        }
        let record = index
            .experts
            .iter()
            .find(|record| record.layer == layer && record.expert == expert)
            .ok_or(ExpertError::Missing { layer, expert })?;
        let placement = self.arena.allocate(layer, expert, record.len)?;
        let mut offset = 0u64;
        while offset < record.len {
            let len = (record.len - offset).min(self.max_buffer_length);
            reader.read(record.offset + offset, len)?;
            offset += len;
        }
        let index = usize::from(layer) * self.stride + usize::from(expert);
        self.slot_of[index] = placement.first;
        Ok(placement)
    }

    /// Marks one expert staged after the caller uploaded its chunks.
    ///
    /// # Errors
    /// Returns [`ExpertError`] when a chunk exceeds the chunk limit or the
    /// arena cannot hold the record.
    pub fn stage_chunks(
        &mut self,
        layer: u16,
        expert: u16,
        chunks: &[Vec<u8>],
    ) -> Result<Placement> {
        let bytes = chunks.iter().map(Vec::len).sum::<usize>();
        for chunk in chunks {
            if chunk.len() as u64 > self.max_buffer_length {
                return Err(ExpertError::Chunk {
                    len: chunk.len(),
                    max: self.max_buffer_length as usize,
                });
            }
        }
        let placement = self.arena.allocate(layer, expert, bytes as u64)?;
        let index = usize::from(layer) * self.stride + usize::from(expert);
        self.slot_of[index] = placement.first;
        Ok(placement)
    }

    /// Stages one expert through the host cache, in chunks bounded by the chunk limit.
    ///
    /// # Errors
    /// Returns [`ExpertError`] when the read fails, the arena is full, or a
    /// chunk exceeds the limit.
    pub fn stage_cached(
        &mut self,
        index: &SlabIndex,
        reader: &SlabReader,
        cache: &mut ExpertCache,
        layer: u16,
        expert: u16,
    ) -> Result<Placement> {
        let bytes = cache.load(index, reader, layer, expert)?;
        let max = self.max_buffer_length as usize;
        let chunks = bytes.chunks(max).map(<[u8]>::to_vec).collect::<Vec<_>>();
        self.stage_chunks(layer, expert, &chunks)
    }

    /// Frees one expert and clears its slot table entry.
    pub fn release(&mut self, layer: u16, expert: u16) -> bool {
        let index = usize::from(layer) * self.stride + usize::from(expert);
        if let Some(slot) = self.slot_of.get_mut(index) {
            *slot = u32::MAX;
        }
        self.arena.release(layer, expert)
    }

    /// Frees every expert and clears the table.
    pub fn clear(&mut self) {
        self.arena.clear();
        self.slot_of.fill(u32::MAX);
        self.slot_bits.fill(0);
    }
}

impl fmt::Debug for ExpertStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpertStore")
            .field("records", &self.records.len())
            .field("slots", &self.arena.slots())
            .field("max_buffer_length", &self.max_buffer_length)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(layer: u16, expert: u16, len: u64) -> ExpertRecord {
        ExpertRecord {
            layer,
            expert,
            offset: 0,
            len,
            checksum: 0,
        }
    }

    #[test]
    fn a_run_is_contiguous_and_released_in_place() {
        let mut arena = ExpertArena::new(8);
        let first = arena.allocate(0, 0, (SLOT_BYTES * 2 + 1) as u64).unwrap();
        assert_eq!(first, Placement { first: 0, slots: 3 });
        let second = arena.allocate(0, 1, SLOT_BYTES as u64).unwrap();
        assert_eq!(second, Placement { first: 3, slots: 1 });
        assert_eq!(arena.free_slots(), 4);
        assert!(arena.release(0, 0));
        assert_eq!(arena.free_slots(), 7);
        let reused = arena.allocate(0, 2, SLOT_BYTES as u64).unwrap();
        assert_eq!(reused.first, 0);
    }

    #[test]
    fn a_store_tracks_slot_of_per_expert() {
        let records = vec![record(0, 0, 100), record(0, 1, 200), record(1, 0, 300)];
        let mut store = ExpertStore::new(records, ExpertArena::new(4), 4096).unwrap();
        let a = store.stage_chunks(0, 0, &[vec![0; 100]]).unwrap();
        assert_eq!(store.slot_of(0, 0), Some(a.first));
        let b = store.stage_chunks(1, 0, &[vec![0; 300]]).unwrap();
        assert_eq!(store.slot_of(1, 0), Some(b.first));
        assert!(store.release(0, 0));
        assert_eq!(store.slot_of(0, 0), None);
        assert_eq!(store.slot_of(1, 0), Some(b.first));
    }

    #[test]
    fn chunks_are_bounded_by_max_buffer_length() {
        let records = vec![record(0, 0, 100)];
        let mut store = ExpertStore::new(records, ExpertArena::new(4), 16).unwrap();
        let error = store.stage_chunks(0, 0, &[vec![0; 17]]).unwrap_err();
        assert!(matches!(error, ExpertError::Chunk { len: 17, max: 16 }));
        assert_eq!(store.arena().free_slots(), 4);
    }

    #[test]
    fn a_full_arena_reports_the_shortfall_without_moving_entries() {
        let records = vec![record(0, 0, 100), record(0, 1, 100)];
        let mut store = ExpertStore::new(records, ExpertArena::new(1), 4096).unwrap();
        store.stage_chunks(0, 0, &[vec![0; 100]]).unwrap();
        let error = store.stage_chunks(0, 1, &[vec![0; 100]]).unwrap_err();
        match error {
            ExpertError::NoSlots { need, free, .. } => {
                assert_eq!(need, 1);
                assert_eq!(free, 0);
            }
            other => panic!("unexpected {other}"),
        }
        assert_eq!(store.slot_of(0, 1), None);
    }

    #[test]
    fn zero_chunk_limit_is_rejected() {
        let error = ExpertStore::new(Vec::new(), ExpertArena::new(1), 0).unwrap_err();
        assert!(matches!(error, ExpertError::ZeroChunk));
    }

    #[test]
    fn arc_admission_keeps_frequent_entries_against_a_scan() {
        let mut cache = ExpertCache::new(8);
        assert!(cache.insert(0, 0, vec![1u8; 4]));
        assert!(cache.get(0, 0).is_some());
        assert!(cache.insert(0, 1, vec![2u8; 4]));
        assert!(cache.insert(0, 2, vec![3u8; 4]));
        assert!(cache.get(0, 0).is_some(), "frequent entry was evicted");
        assert!(cache.get(0, 1).is_none(), "scan entry should be evicted");
        assert_eq!(cache.used(), 8);
    }

    #[test]
    fn the_cache_evicts_least_recently_used_records() {
        let mut cache = ExpertCache::new(8);
        assert!(cache.insert(0, 0, vec![1u8; 4]));
        assert!(cache.insert(0, 1, vec![2u8; 4]));
        assert!(cache.get(0, 0).is_some());
        assert!(cache.insert(0, 2, vec![3u8; 4]));
        assert!(cache.get(0, 1).is_none());
        assert!(cache.get(0, 0).is_some());
        assert_eq!(cache.used(), 8);
        assert_eq!(cache.stats(), (2, 1, 1));
        assert!(!cache.insert(0, 3, vec![4u8; 9]));
    }

    #[test]
    fn clearing_the_cache_frees_every_record() {
        let mut cache = ExpertCache::new(16);
        assert!(cache.insert(0, 0, vec![1u8; 4]));
        assert!(cache.insert(0, 1, vec![2u8; 4]));
        assert_eq!(cache.used(), 8);
        assert_eq!(cache.clear(), 8);
        assert_eq!(cache.used(), 0);
        assert!(cache.get(0, 0).is_none());
        assert!(cache.insert(0, 2, vec![3u8; 4]));
        assert_eq!(cache.used(), 4);
    }

    #[test]
    fn a_staged_expert_reads_from_the_slab_and_takes_a_slot() {
        let bytes = SLOT_BYTES as u64;
        let mut index = SlabIndex::new("tiny", bytes, Vec::new());
        index.experts.push(record(0, 0, 12));
        let dir = std::env::temp_dir().join(format!("oxide-expert-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.slab");
        index.write(&path, &vec![7u8; SLOT_BYTES]).unwrap();
        let (index, reader) = SlabIndex::open(&path).unwrap();
        let mut store = ExpertStore::new(index.experts.clone(), ExpertArena::new(2), 5).unwrap();
        let placement = store.stage(&index, &reader, 0, 0).unwrap();
        assert_eq!(placement, Placement { first: 0, slots: 1 });
        assert_eq!(store.slot_of(0, 0), Some(0));
        assert!(store.release(0, 0));
        assert_eq!(store.slot_of(0, 0), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clear_reconciles_the_arena_and_slot_table() {
        let records = vec![record(0, 0, 100), record(0, 1, 100)];
        let mut store = ExpertStore::new(records, ExpertArena::new(4), 4096).unwrap();
        store.stage_chunks(0, 0, &[vec![0; 100]]).unwrap();
        store.stage_chunks(0, 1, &[vec![0; 100]]).unwrap();
        assert_eq!(store.arena().free_slots(), 2);
        store.clear();
        assert_eq!(store.arena().free_slots(), 4);
        assert_eq!(store.slot_of(0, 0), None);
        assert_eq!(store.slot_of(0, 1), None);
    }

    #[test]
    fn slices_stage_as_one_expert() {
        let mut index = SlabIndex::new("sliced", 8, Vec::new());
        index.expert_slices.push(oxide_io::ExpertSlice {
            layer: 2,
            expert: 3,
            offset: 0,
            len: 4,
            bits: 4,
        });
        index.expert_slices.push(oxide_io::ExpertSlice {
            layer: 2,
            expert: 3,
            offset: 4,
            len: 4,
            bits: 4,
        });
        let dir = std::env::temp_dir().join(format!("oxide-slices-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sliced.slab");
        index.write(&path, &[1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let (index, reader) = SlabIndex::open(&path).unwrap();
        let mut store = ExpertStore::from_index(&index, ExpertArena::new(1), 4).unwrap();
        let placement = store.stage(&index, &reader, 2, 3).unwrap();
        assert_eq!(placement, Placement { first: 0, slots: 1 });
        assert_eq!(store.bits_of(2, 3), Some(4));
        assert_eq!(
            index.read_expert(&reader, 2, 3).unwrap(),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage_cached_reuses_a_host_record() {
        let mut index = SlabIndex::new("tiny", 12, Vec::new());
        index.experts.push(record(0, 0, 12));
        let dir = std::env::temp_dir().join(format!("oxide-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.slab");
        index.write(&path, &[5u8; 12]).unwrap();
        let (index, reader) = SlabIndex::open(&path).unwrap();
        let mut store = ExpertStore::new(index.experts.clone(), ExpertArena::new(1), 5).unwrap();
        let mut cache = ExpertCache::new(64);
        let first = store
            .stage_cached(&index, &reader, &mut cache, 0, 0)
            .unwrap();
        assert_eq!(store.slot_of(0, 0), Some(first.first));
        assert_eq!(cache.stats(), (0, 1, 0));
        assert!(store.release(0, 0));
        let again = store
            .stage_cached(&index, &reader, &mut cache, 0, 0)
            .unwrap();
        assert_eq!(again, first);
        assert_eq!(cache.stats(), (1, 1, 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn predictor_learns_which_expert_follows_which() {
        let mut predictor = ExpertPredictor::new(1, 16);
        for _ in 0..4 {
            predictor.observe(0, &[3, 7]);
            predictor.predict(0, &[3, 7], 1);
        }
        assert_eq!(predictor.predict(0, &[3], 2)[0], 7);
    }

    #[test]
    fn predictor_scores_its_pending_guess() {
        let mut predictor = ExpertPredictor::new(1, 16);
        predictor.observe(0, &[2, 5]);
        let guess = predictor.predict(0, &[2, 5], 1);
        assert_eq!(guess.len(), 1);
        let mut next = vec![2usize, 5];
        next.extend(guess.iter().map(|expert| *expert as usize));
        predictor.observe(0, &next);
        let (checks, hits, _) = predictor.stats();
        assert_eq!((checks, hits), (1, 1));
    }
}
