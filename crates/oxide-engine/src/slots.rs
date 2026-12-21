//! Slots, the 30 ms turn quantum, and the prefix cache.
//!
//! A slot is the unit of isolation. One request owns one slot, a slot owns its
//! own model state and token history, and nothing but the prefix cache is shared
//! between slots. The cache is keyed by **content** — the token prefix itself —
//! never by slot, so two requests that happen to share a system prompt share the
//! work of pre-filling it and nothing else.
//!
//! Decode runs in turn quanta: a slot gets up to [`TURN_QUANTUM`] of wall clock,
//! then the next slot runs. Short quanta keep first-token latency bounded when
//! several requests are in flight, which is the whole reason a server interleaves
//! them at all instead of finishing one request at a time.
//!
//! Two rules make the scheduler's behaviour testable rather than emergent:
//!
//! - **Admission happens between quanta only.** A decode step never observes a
//!   slot set that changed underneath it, so the scheduler cannot admit a request
//!   in the middle of a pass and leave the previous pass's bookkeeping stale.
//! - **Time is observed, not slept on.** The caller passes a clock, so a test can
//!   drive a thousand quanta in microseconds and a server can pass `Instant::now`.
//!
//! The scheduler is generic over the per-slot state `S`. It does not know what a
//! model is: the caller's `run` closure advances one slot and reports how much it
//! produced. That keeps this module free of Metal, weights and shapes.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use oxide_models::Checkpoint;

use crate::error::{EngineError, Result};

/// Wall-clock length of one decode turn.
pub const TURN_QUANTUM: Duration = Duration::from_millis(30);

/// Byte budget for cached prefix checkpoints.
pub const PREFIX_CACHE_BYTES: usize = 256 << 20;

/// Handle for one request's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(usize);

impl SlotId {
    /// Rebuilds a slot handle from its index.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        Self(index)
    }

    /// Slot index within the scheduler, for arrays indexed alongside it.
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Where a slot is in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// In the pool, owning no state.
    Free,
    /// Restoring or filling a prompt.
    Prefilling,
    /// Producing tokens.
    Decoding,
    /// Finished; waiting for the caller to [`Scheduler::finish`] or
    /// [`Scheduler::release`] it.
    Done,
}

/// How much of the quantum a slot used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotProgress {
    /// Tokens produced by this call.
    pub produced: usize,
    /// Whether the slot has nothing left to produce.
    pub finished: bool,
}

impl SlotProgress {
    /// Produced `produced` tokens and is still going.
    #[must_use]
    pub fn running(produced: usize) -> Self {
        Self {
            produced,
            finished: false,
        }
    }

    /// Produced its last token.
    #[must_use]
    pub fn finished() -> Self {
        Self {
            produced: 0,
            finished: true,
        }
    }
}

/// One request's slice of the engine.
#[derive(Debug)]
pub struct Slot<S> {
    id: SlotId,
    state: SlotState,
    tokens: Vec<u32>,
    prefilled: usize,
    attached: Option<Vec<u32>>,
    data: Option<S>,
}

impl<S> Slot<S> {
    /// This slot's handle.
    #[must_use]
    pub fn id(&self) -> SlotId {
        self.id
    }

    /// Lifecycle state.
    #[must_use]
    pub fn state(&self) -> SlotState {
        self.state
    }

    /// Tokens that are already in the KV cache, prompt first.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// How many leading tokens are already prefilled.
    #[must_use]
    pub fn prefilled(&self) -> usize {
        self.prefilled
    }

    /// Per-request state the caller supplied at admission.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for a free slot, which owns no state.
    pub fn data(&self) -> Result<&S> {
        self.data
            .as_ref()
            .ok_or_else(|| EngineError::Config("slot is free and owns no state".into()))
    }

    /// Mutable per-request state.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for a free slot.
    pub fn data_mut(&mut self) -> Result<&mut S> {
        self.data
            .as_mut()
            .ok_or_else(|| EngineError::Config("slot is free and owns no state".into()))
    }

    /// Records a token this slot has produced.
    pub fn push_token(&mut self, token: u32) {
        self.tokens.push(token);
        self.prefilled = self.tokens.len();
    }

    /// Number of tokens the slot holds, prompt and generated.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the slot holds no tokens yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Whether the slot can be scheduled now.
    fn schedulable(&self) -> bool {
        matches!(self.state, SlotState::Prefilling | SlotState::Decoding)
    }
}

/// A cached token prefix and the checkpoint that stands for it.
#[derive(Debug, Clone)]
struct CachedPrefix {
    tokens: Vec<u32>,
    checkpoint: Checkpoint,
    bytes: usize,
    refs: usize,
    touched: u64,
}

/// Content-addressed prefix checkpoints.
///
/// Entries are matched by comparing tokens, not by hashing. A hash would need a
/// collision story and this is not the hot path; the comparison is exact and the
/// cost is bounded by the number of cached prompts. Least recently used entries
/// past the byte budget are evicted once no live slot borrows them.
#[derive(Debug)]
struct PrefixCache {
    entries: Vec<CachedPrefix>,
    bytes: usize,
    budget: usize,
    clock: u64,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
            budget: PREFIX_CACHE_BYTES,
            clock: 0,
        }
    }
}

impl PrefixCache {
    /// Longest cached prefix of `prompt`, with its checkpoint.
    fn lookup(&mut self, prompt: &[u32]) -> Option<(Vec<u32>, Checkpoint)> {
        let mut best: Option<usize> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let usable = !entry.tokens.is_empty()
                && entry.tokens.len() <= prompt.len()
                && prompt.starts_with(&entry.tokens);
            if usable
                && best.is_none_or(|best_index| {
                    entry.tokens.len() > self.entries[best_index].tokens.len()
                })
            {
                best = Some(index);
            }
        }
        let index = best?;
        self.clock += 1;
        let entry = &mut self.entries[index];
        entry.refs += 1;
        entry.touched = self.clock;
        Some((entry.tokens.clone(), entry.checkpoint.clone()))
    }

    /// Stores a prefix for future requests.
    fn insert(&mut self, tokens: &[u32], checkpoint: Checkpoint) {
        if tokens.is_empty() {
            return;
        }
        let bytes = checkpoint.bytes().max(1);
        self.clock += 1;
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.tokens == tokens) {
            self.bytes -= entry.bytes;
            entry.checkpoint = checkpoint;
            entry.bytes = bytes;
            entry.touched = self.clock;
            self.bytes += bytes;
        } else {
            self.entries.push(CachedPrefix {
                tokens: tokens.to_vec(),
                checkpoint,
                bytes,
                refs: 0,
                touched: self.clock,
            });
            self.bytes += bytes;
        }
        self.evict();
    }

    /// Drops least recently used unborrowed entries until the budget holds.
    fn evict(&mut self) {
        while self.bytes > self.budget {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.refs == 0)
                .min_by_key(|(_, entry)| entry.touched)
                .map(|(index, _)| index);
            let Some(index) = victim else {
                break;
            };
            let removed = self.entries.remove(index);
            self.bytes -= removed.bytes;
        }
    }

    /// Drops one reference to the entry for `tokens`, if it exists.
    fn release(&mut self, tokens: &[u32]) {
        self.clock += 1;
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.tokens == tokens) {
            entry.refs = entry.refs.saturating_sub(1);
            entry.touched = self.clock;
        }
        self.evict();
    }
}

/// A slot that was just admitted.
#[derive(Debug, Clone)]
pub struct Admitted {
    /// The new slot.
    pub id: SlotId,
    /// How many leading prompt tokens were already cached.
    pub prefilled: usize,
    /// Checkpoint to restore instead of re-prefilling, when `prefilled > 0`.
    pub checkpoint: Option<Checkpoint>,
}

/// What one call to [`Scheduler::step`] did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StepReport {
    /// Slots that ran, in the order they ran.
    pub ran: Vec<SlotId>,
    /// Slots that reported they were finished.
    pub finished: Vec<SlotId>,
    /// Whether the quantum closed, either because time ran out or because every
    /// slot had a turn.
    pub quantum_closed: bool,
}

/// Owns the slots and hands them out in turn.
#[derive(Debug)]
pub struct Scheduler<S> {
    slots: Vec<Slot<S>>,
    capacity: usize,
    quantum: Duration,
    opened: Option<Instant>,
    cursor: usize,
    cache: PrefixCache,
}

impl<S> Scheduler<S> {
    /// Creates a scheduler with `capacity` slots and the standard quantum.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when `capacity` is zero.
    pub fn new(capacity: usize) -> Result<Self> {
        Self::with_quantum(capacity, TURN_QUANTUM)
    }

    /// Creates a scheduler with an explicit quantum, for tests and profiling.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when `capacity` is zero or the quantum is
    /// zero.
    pub fn with_quantum(capacity: usize, quantum: Duration) -> Result<Self> {
        if capacity == 0 {
            return Err(EngineError::Config(
                "a scheduler needs at least one slot".into(),
            ));
        }
        if quantum.is_zero() {
            return Err(EngineError::Config(
                "the turn quantum must be non-zero".into(),
            ));
        }
        let slots = (0..capacity)
            .map(|index| Slot {
                id: SlotId(index),
                state: SlotState::Free,
                tokens: Vec::new(),
                prefilled: 0,
                attached: None,
                data: None,
            })
            .collect();
        Ok(Self {
            slots,
            capacity,
            quantum,
            opened: None,
            cursor: 0,
            cache: PrefixCache::default(),
        })
    }

    /// Number of slots, busy or not.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Turn quantum.
    #[must_use]
    pub fn quantum(&self) -> Duration {
        self.quantum
    }

    /// Slots that are currently admitted.
    #[must_use]
    pub fn active(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state != SlotState::Free)
            .count()
    }

    /// Whether a quantum is in progress, in which case admission is refused until
    /// it closes.
    #[must_use]
    pub fn quantum_open(&self) -> bool {
        self.opened.is_some()
    }

    /// Number of cached prefixes still holding a reference.
    #[must_use]
    pub fn cached_prefixes(&self) -> usize {
        self.cache.entries.len()
    }

    /// Admits `prompt`, returning the slot and any prefix that was already
    /// computed. `data` is the request's own state; it is never shared.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when the prompt is empty, a quantum is
    /// open, or every slot is busy.
    pub fn admit(&mut self, prompt: &[u32], data: S) -> Result<Admitted> {
        if prompt.is_empty() {
            return Err(EngineError::Config(
                "a prompt needs at least one token".into(),
            ));
        }
        if self.quantum_open() {
            return Err(EngineError::Config(
                "admission is only possible between quanta".into(),
            ));
        }
        let index = self
            .slots
            .iter()
            .position(|slot| slot.state == SlotState::Free)
            .ok_or_else(|| {
                EngineError::Config(format!("no free slot: all {} are busy", self.capacity))
            })?;

        let (prefilled, checkpoint, attached) = match self.cache.lookup(prompt) {
            Some((prefix, checkpoint)) => (prefix.len(), Some(checkpoint), Some(prefix)),
            None => (0, None, None),
        };

        let slot = &mut self.slots[index];
        slot.state = SlotState::Prefilling;
        // The whole prompt is history; `prefilled` marks how much of the front
        // is already in the KV cache, so a restore only has to append the rest.
        slot.tokens.clear();
        slot.tokens.extend_from_slice(prompt);
        slot.prefilled = prefilled;
        slot.attached = attached;
        slot.data = Some(data);

        Ok(Admitted {
            id: slot.id,
            prefilled,
            checkpoint,
        })
    }

    /// Index of a slot in this scheduler.
    fn index_of(&self, id: SlotId) -> Result<usize> {
        self.slots
            .get(id.index())
            .filter(|slot| slot.id == id)
            .map(|_| id.index())
            .ok_or_else(|| EngineError::Config(format!("no slot {}", id.index())))
    }

    /// Borrows a slot.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when `id` is not a slot in this scheduler.
    pub fn slot(&self, id: SlotId) -> Result<&Slot<S>> {
        self.slots
            .get(id.index())
            .filter(|slot| slot.id == id)
            .ok_or_else(|| EngineError::Config(format!("no slot {}", id.index())))
    }

    /// Borrows a slot mutably.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when `id` is not a slot in this scheduler.
    pub fn slot_mut(&mut self, id: SlotId) -> Result<&mut Slot<S>> {
        self.slots
            .get_mut(id.index())
            .filter(|slot| slot.id == id)
            .ok_or_else(|| EngineError::Config(format!("no slot {}", id.index())))
    }

    /// Marks `id` as decoding. Call once the prompt is in the KV cache.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for an unknown or free slot.
    pub fn begin_decoding(&mut self, id: SlotId) -> Result<()> {
        let slot = self.slot_mut(id)?;
        if slot.state == SlotState::Free {
            return Err(EngineError::Config(format!("slot {} is free", id.index())));
        }
        slot.state = SlotState::Decoding;
        Ok(())
    }

    /// Runs one turn quantum over the active slots, round-robin from where the
    /// last quantum stopped.
    ///
    /// `clock` is called before each slot runs; `run` advances one slot and
    /// reports what it did. The quantum closes after the slot whose `run` call
    /// carries the elapsed time past [`Scheduler::quantum`], or once every slot
    /// has had a turn.
    pub fn step(
        &mut self,
        clock: &mut impl FnMut() -> Instant,
        mut run: impl FnMut(&mut Slot<S>) -> SlotProgress,
    ) -> StepReport {
        let opened = *self.opened.get_or_insert_with(&mut *clock);
        let mut report = StepReport::default();
        let total = self.slots.len();

        for _ in 0..total {
            let index = self.cursor % total;
            self.cursor = (index + 1) % total;
            if !self.slots[index].schedulable() {
                continue;
            }
            let progress = run(&mut self.slots[index]);
            let id = self.slots[index].id;
            report.ran.push(id);
            if progress.finished {
                self.slots[index].state = SlotState::Done;
                report.finished.push(id);
            }
            if clock().saturating_duration_since(opened) >= self.quantum {
                report.quantum_closed = true;
                break;
            }
        }

        // A quantum also closes when nothing is left to run: admission must not
        // wait for a deadline that no slot will ever reach, and a finished turn
        // must not leave the scheduler refusing requests.
        let idle = !self.slots.iter().any(Slot::schedulable);
        if report.ran.is_empty() || report.quantum_closed || idle {
            self.opened = None;
            report.quantum_closed = true;
        }
        report
    }

    /// Parks a finished slot's context in the prefix cache and frees it.
    ///
    /// The checkpoints, when present, are what a later request that starts with
    /// those tokens restores instead of re-prefilling.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for an unknown or free slot.
    pub fn finish(
        &mut self,
        id: SlotId,
        checkpoints: impl IntoIterator<Item = Checkpoint>,
    ) -> Result<()> {
        let index = self.index_of(id)?;
        if self.slots[index].state == SlotState::Free {
            return Err(EngineError::Config(format!("slot {} is free", id.index())));
        }
        let tokens = std::mem::take(&mut self.slots[index].tokens);
        let borrowed = self.slots[index].attached.take();
        if let Some(prefix) = borrowed {
            self.cache.release(&prefix);
        }
        for checkpoint in checkpoints {
            // A checkpoint can stand for a prefix shorter than the full slot.
            let len = checkpoint.position().min(tokens.len());
            if len > 0 {
                self.cache.insert(&tokens[..len], checkpoint);
            }
        }
        let slot = &mut self.slots[index];
        slot.state = SlotState::Free;
        slot.prefilled = 0;
        slot.attached = None;
        slot.data = None;
        Ok(())
    }

    /// Frees a slot without caching anything, and drops one reference to the
    /// prefix it was using.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] for an unknown or free slot.
    pub fn release(&mut self, id: SlotId) -> Result<()> {
        let index = self.index_of(id)?;
        if self.slots[index].state == SlotState::Free {
            return Err(EngineError::Config(format!("slot {} is free", id.index())));
        }
        let borrowed = self.slots[index].attached.take();
        if let Some(prefix) = borrowed {
            self.cache.release(&prefix);
        }
        let slot = &mut self.slots[index];
        slot.state = SlotState::Free;
        slot.prefilled = 0;
        slot.attached = None;
        slot.data = None;
        Ok(())
    }

    /// Runs admitted slots until none are left, returning each slot's final
    /// token list.
    ///
    /// This is the shape a server uses for one request: admit, step until done,
    /// finish. It is also how the tests drive several requests at once.
    ///
    /// # Errors
    /// Returns whatever `run` returns.
    pub fn drain(
        &mut self,
        clock: &mut impl FnMut() -> Instant,
        mut run: impl FnMut(&mut Slot<S>) -> SlotProgress,
    ) -> Result<VecDeque<SlotId>> {
        let mut order = VecDeque::new();
        loop {
            let report = self.step(clock, &mut run);
            if report.ran.is_empty() {
                break;
            }
            order.extend(report.ran);
            if self
                .slots
                .iter()
                .all(|slot| slot.state == SlotState::Free || slot.state == SlotState::Done)
            {
                break;
            }
        }
        Ok(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clock that advances 30 ms on every reading, so two readings close one
    /// quantum.
    fn ticking_clock() -> impl FnMut() -> Instant {
        let base = Instant::now();
        let mut ticks = 0u64;
        move || {
            ticks += 1;
            base + Duration::from_millis(ticks * 30)
        }
    }

    fn scheduler() -> Scheduler<u32> {
        Scheduler::new(4).expect("scheduler")
    }

    #[test]
    fn slots_are_handed_out_in_order_and_a_full_scheduler_refuses() {
        let mut scheduler = scheduler();
        let first = scheduler.admit(&[1, 2, 3], 10).expect("admit");
        assert_eq!(first.id.index(), 0);
        assert_eq!(first.prefilled, 0);
        assert!(first.checkpoint.is_none());

        scheduler.admit(&[4], 11).expect("admit");
        scheduler.admit(&[5], 12).expect("admit");
        scheduler.admit(&[6], 13).expect("admit");
        assert_eq!(scheduler.active(), 4);

        let error = scheduler.admit(&[7], 14).expect_err("full");
        assert!(
            matches!(error, EngineError::Config(ref message) if message.contains("no free slot")),
            "{error}"
        );

        // An empty prompt is never a request.
        assert!(scheduler.admit(&[], 15).is_err());
    }

    #[test]
    fn the_quantum_rotates_so_the_next_slot_starts_the_next_turn() {
        let mut scheduler = scheduler();
        let a = scheduler.admit(&[1], 0).expect("a").id;
        let b = scheduler.admit(&[2], 0).expect("b").id;

        let mut clock = ticking_clock();
        let mut run = |slot: &mut Slot<u32>| {
            slot.push_token(99);
            SlotProgress::running(1)
        };

        let first = scheduler.step(&mut clock, &mut run);
        // 30 ms ticks: the first reading opens the quantum, the second closes it.
        assert_eq!(first.ran, vec![a]);
        assert!(first.quantum_closed);
        assert!(!scheduler.quantum_open());

        let second = scheduler.step(&mut clock, &mut run);
        assert_eq!(
            second.ran,
            vec![b],
            "the turn starts where the last one stopped"
        );

        // Each slot saw exactly its own token.
        assert_eq!(scheduler.slot(a).expect("a").tokens(), &[1, 99]);
        assert_eq!(scheduler.slot(b).expect("b").tokens(), &[2, 99]);
    }

    #[test]
    fn admission_between_quanta_only() {
        let mut scheduler = scheduler();
        scheduler.admit(&[1], 0).expect("first");

        let mut clock = ticking_clock();
        let mut run = |_: &mut Slot<u32>| SlotProgress::running(1);
        let report = scheduler.step(&mut clock, &mut run);
        // Time ran out mid-quantum, so a quantum is not open afterwards.
        assert!(report.quantum_closed);

        // Reopen one and prove admission is refused while it is open.
        let mut pool = Scheduler::<u32>::new(4).expect("scheduler");
        pool.admit(&[1], 0).expect("first");
        let mut fast = {
            let base = Instant::now();
            let mut n = 0u64;
            move || {
                n += 1;
                base + Duration::from_millis(n)
            }
        };
        let mut idle = |slot: &mut Slot<u32>| {
            slot.push_token(0);
            SlotProgress::running(1)
        };
        // One ms per reading cannot close a 30 ms quantum in this 4-slot pass.
        let open = pool.step(&mut fast, &mut idle);
        assert!(!open.quantum_closed);
        assert!(pool.quantum_open());
        let error = pool.admit(&[9], 0).expect_err("mid-quantum");
        assert!(
            matches!(error, EngineError::Config(ref message) if message.contains("between quanta")),
            "{error}"
        );
    }

    #[test]
    fn a_cached_prefix_is_restored_instead_of_prefilled() {
        let mut scheduler = scheduler();
        let id = scheduler.admit(&[1, 2, 3, 4], 0).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        scheduler.slot_mut(id).expect("slot").push_token(5);
        // A real checkpoint, from a real model: a synthetic one would let the
        // restore path pass without proving anything about the payload.
        let mut model =
            oxide_models::ReferenceModel::random(oxide_models::ReferenceConfig::tiny(), 64, 7)
                .expect("model");
        model.prefill(&[1, 2, 3, 4, 5]).expect("prefill");
        let checkpoint = model.checkpoint();
        assert_eq!(checkpoint.position(), 5);
        scheduler.finish(id, [checkpoint.clone()]).expect("finish");
        assert_eq!(scheduler.active(), 0);
        assert_eq!(scheduler.cached_prefixes(), 1);

        // A prompt that starts with the cached tokens restores them.
        let hit = scheduler.admit(&[1, 2, 3, 4, 5, 6], 1).expect("admit");
        assert_eq!(hit.prefilled, 5);
        assert_eq!(hit.checkpoint.as_ref(), Some(&checkpoint));
        // The slot holds the whole prompt; only the first five are already in
        // the KV cache, and the sixth is what a prefill would have to append.
        let restored = scheduler.slot(hit.id).expect("slot");
        assert_eq!(restored.tokens(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(restored.prefilled(), 5);

        // A different prompt shares nothing.
        let miss = scheduler.admit(&[7, 8], 2).expect("admit");
        assert_eq!(miss.prefilled, 0);
        assert!(miss.checkpoint.is_none());

        // Releasing just drops the borrow; the content-addressed entry stays.
        scheduler.release(hit.id).expect("release");
        scheduler.release(miss.id).expect("release");
        assert_eq!(scheduler.cached_prefixes(), 1);
    }

    #[test]
    fn a_cached_prefix_survives_an_unrelated_release() {
        let mut scheduler = scheduler();
        let id = scheduler.admit(&[1, 2, 3], 0).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        let mut model =
            oxide_models::ReferenceModel::random(oxide_models::ReferenceConfig::tiny(), 64, 7)
                .expect("model");
        model.prefill(&[1, 2, 3]).expect("prefill");
        scheduler.finish(id, [model.checkpoint()]).expect("finish");
        assert_eq!(scheduler.cached_prefixes(), 1);

        // Another request comes and goes without touching the cached prefix.
        let other = scheduler.admit(&[9, 8], 1).expect("admit").id;
        scheduler.release(other).expect("release");
        assert_eq!(scheduler.cached_prefixes(), 1);

        let hit = scheduler.admit(&[1, 2, 3, 4], 2).expect("admit");
        assert_eq!(hit.prefilled, 3);
        assert!(hit.checkpoint.is_some());
    }

    #[test]
    fn prompt_and_turn_checkpoints_are_both_cached() {
        let mut scheduler = scheduler();
        let id = scheduler.admit(&[1, 2, 3, 4], 0).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        scheduler.slot_mut(id).expect("slot").push_token(5);
        scheduler.slot_mut(id).expect("slot").push_token(6);
        let mut model =
            oxide_models::ReferenceModel::random(oxide_models::ReferenceConfig::tiny(), 64, 7)
                .expect("model");
        model.prefill(&[1, 2, 3, 4]).expect("prefill");
        let prompt = model.checkpoint();
        model.prefill(&[5, 6]).expect("prefill");
        let turn = model.checkpoint();
        assert_eq!(prompt.position(), 4);
        assert_eq!(turn.position(), 6);
        scheduler.finish(id, [prompt, turn]).expect("finish");
        assert_eq!(scheduler.cached_prefixes(), 2);

        // The bare prompt restores its boundary; a longer prompt takes the turn.
        let repeat = scheduler.admit(&[1, 2, 3, 4], 1).expect("admit");
        assert_eq!(repeat.prefilled, 4);
        let extension = scheduler.admit(&[1, 2, 3, 4, 5, 6, 7], 2).expect("admit");
        assert_eq!(extension.prefilled, 6);
    }

    #[test]
    fn the_prefix_cache_evicts_least_recently_used_entries_over_budget() {
        let mut scheduler = scheduler();
        let checkpoint = |tokens: &[u32]| {
            let mut model =
                oxide_models::ReferenceModel::random(oxide_models::ReferenceConfig::tiny(), 64, 7)
                    .expect("model");
            model.prefill(tokens).expect("prefill");
            model.checkpoint()
        };
        let one = checkpoint(&[1, 2]);
        let two = checkpoint(&[3, 4]);
        let three = checkpoint(&[5, 6]);
        assert_eq!(one.bytes(), two.bytes());
        assert_eq!(two.bytes(), three.bytes());
        scheduler.cache.budget = one.bytes() * 2;

        let id = scheduler.admit(&[1, 2], 0).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        scheduler.finish(id, [one]).expect("finish");
        let id = scheduler.admit(&[3, 4], 1).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        scheduler.finish(id, [two]).expect("finish");
        assert_eq!(scheduler.cached_prefixes(), 2);

        // A third entry over budget drops the least recently used one.
        let id = scheduler.admit(&[5, 6], 2).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");
        scheduler.finish(id, [three]).expect("finish");
        assert_eq!(scheduler.cached_prefixes(), 2);
        let evicted = scheduler.admit(&[1, 2], 3).expect("admit");
        assert_eq!(evicted.prefilled, 0);
        scheduler.release(evicted.id).expect("release");
        let kept = scheduler.admit(&[3, 4], 4).expect("admit");
        assert_eq!(kept.prefilled, 2);
    }

    #[test]
    fn four_concurrent_requests_keep_their_state_and_tokens_to_themselves() {
        let mut scheduler: Scheduler<Vec<u32>> = Scheduler::new(4).expect("scheduler");
        let prompts: [Vec<u32>; 4] = [
            (0..4096).collect(),
            (4096..8192).collect(),
            (8192..12288).collect(),
            (12288..16384).collect(),
        ];

        let mut ids = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            let u32_index = u32::try_from(index).expect("index fits");
            let admitted = scheduler.admit(prompt, Vec::new()).expect("admit");
            scheduler.begin_decoding(admitted.id).expect("decode");
            ids.push((admitted.id, u32_index));
        }

        let mut run = |slot: &mut Slot<Vec<u32>>| {
            let own = slot.tokens().last().copied().expect("non-empty");
            let produced = own.wrapping_mul(2).wrapping_add(1);
            slot.push_token(produced);
            slot.data_mut().expect("data").push(produced);
            SlotProgress::running(1)
        };

        // Several quanta, so every slot is advanced more than once.
        for _ in 0..8 {
            let mut per_quantum = ticking_clock();
            scheduler.step(&mut per_quantum, &mut run);
        }

        for (index, (id, tag)) in ids.iter().enumerate() {
            let slot = scheduler.slot(*id).expect("slot");
            let history = slot.tokens();
            // The prompt is still exactly this request's prompt, in order.
            assert_eq!(&history[..4096], prompts[index].as_slice());
            // Every token this slot produced came from its own lineage.
            let mut previous = prompts[index][4095];
            for token in &history[4096..] {
                assert_eq!(*token, previous.wrapping_mul(2).wrapping_add(1));
                previous = *token;
            }
            // State is per-slot, and it agrees with the token history.
            let data = slot.data().expect("data");
            assert_eq!(data.len(), history.len() - 4096);
            assert_eq!(
                *data.last().expect("produced"),
                *history.last().expect("tokens")
            );
            assert_eq!(*tag, u32::try_from(index).expect("index"));
        }

        // No two prompts overlap, so no prefix is shared and nothing is cached.
        assert_eq!(scheduler.cached_prefixes(), 0);
    }

    #[test]
    fn a_finished_slot_is_reported_once_and_stops_running() {
        let mut scheduler = scheduler();
        let id = scheduler.admit(&[1], 0).expect("admit").id;
        scheduler.begin_decoding(id).expect("decode");

        let base = Instant::now();
        let mut calls = 0u32;
        let mut run = |_: &mut Slot<u32>| {
            calls += 1;
            SlotProgress::finished()
        };

        let mut clock = move || base;
        let report = scheduler.step(&mut clock, &mut run);
        assert_eq!(report.ran, vec![id]);
        assert_eq!(report.finished, vec![id]);
        assert_eq!(scheduler.slot(id).expect("slot").state(), SlotState::Done);

        // A done slot is skipped, and with nothing left the quantum closes.
        let after = scheduler.step(&mut clock, &mut run);
        assert_eq!(after.ran, Vec::new());
        assert!(after.quantum_closed);
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_zero_capacity_scheduler_is_refused() {
        assert!(Scheduler::<u32>::new(0).is_err());
        assert!(Scheduler::<u32>::with_quantum(2, Duration::ZERO).is_err());
    }
}
