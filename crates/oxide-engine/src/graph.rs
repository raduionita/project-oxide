//! Graph IR and static scheduling.
//!
//! A graph is a list of buffer declarations with explicit roles and a list of
//! nodes in execution order. Nothing is inferred at run time: the schedule —
//! which nodes run, in what order, and which scratch buffers share storage — is
//! computed once by [`Graph::schedule`] and then obeyed exactly.
//!
//! Roles are load-bearing:
//!
//! - [`BufferRole::Persistent`] is a weight. It is never written by the graph;
//!   the executor resolves it from the checkpoint by name.
//! - [`BufferRole::Output`] is the graph result (logits) and is written once.
//! - [`BufferRole::Scratch`] is an activation. Its lifetime is the interval
//!   between its first write and its last read, which is what lets the arena
//!   reuse storage between layers.
//!
//! Every node is a whole-tensor operation with named operand buffers, so a
//! later Metal backend maps one node to one command encoder step without
//! re-deriving aliasing rules.

use std::collections::BTreeMap;

/// Index of a buffer within a [`Graph`].
pub type BufferId = u32;

/// What a buffer is allowed to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferRole {
    /// Weight data supplied by the checkpoint; never written.
    Persistent,
    /// Graph result, written exactly once.
    Output,
    /// Activation storage, reused by the arena planner.
    Scratch,
}

/// A buffer declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    /// Human-readable name; for persistent buffers this is the tensor name.
    pub name: String,
    /// Role in the graph.
    pub role: BufferRole,
    /// Number of `f32` elements.
    pub len: usize,
}

/// One graph operation. Operands are buffer ids.
///
/// `Embedding` reads the token being scored and `Rope` reads the cache
/// position: this IR describes one decode step, which is the shape a model
/// graph has at inference time. Prefill repeats the graph per prompt token.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// `out = table[token]`.
    Embedding {
        /// Embedding table.
        table: BufferId,
        /// Destination, `hidden` wide.
        out: BufferId,
    },
    /// `out = x / sqrt(mean(x²) + eps) * weight`.
    RmsNorm {
        /// Input activation.
        x: BufferId,
        /// Norm weight.
        weight: BufferId,
        /// Stability epsilon.
        eps: f32,
        /// Destination.
        out: BufferId,
    },
    /// `out = weight · x`.
    MatMul {
        /// Weight matrix, `[rows, cols]` row-major.
        weight: BufferId,
        /// Input vector of `cols` elements.
        x: BufferId,
        /// Destination of `rows` elements.
        out: BufferId,
    },
    /// In-place `RoPE` at the current cache position.
    ///
    /// Rotation is per head: a vector of `heads * head_dim` is rotated as
    /// `heads` independent `head_dim` slices.
    Rope {
        /// Vector to rotate, `heads * head_dim` wide.
        x: BufferId,
        /// Head count in `x`.
        heads: usize,
        /// Elements per head; must be even.
        head_dim: usize,
        /// `RoPE` frequency base.
        theta: f32,
    },
    /// Append the current K/V to the layer cache, then attend over it.
    Attention {
        /// Queries for the current token.
        q: BufferId,
        /// Keys for the current token.
        k: BufferId,
        /// Values for the current token.
        v: BufferId,
        /// Cache slot (layer index).
        layer: usize,
        /// Query heads.
        heads: usize,
        /// Key/value heads.
        kv_heads: usize,
        /// Elements per head.
        head_dim: usize,
        /// Destination.
        out: BufferId,
    },
    /// `out = silu(gate) * up`.
    SiluMul {
        /// Gate projection.
        gate: BufferId,
        /// Up projection.
        up: BufferId,
        /// Destination (must differ from `gate` and `up`).
        out: BufferId,
    },
    /// `dst += src`.
    AddInplace {
        /// Accumulator.
        dst: BufferId,
        /// Value to add.
        src: BufferId,
    },
}

impl Op {
    /// Buffers this node reads.
    #[must_use]
    pub fn reads(&self) -> Vec<BufferId> {
        match self {
            Self::Embedding { table, .. } => vec![*table],
            Self::RmsNorm { x, weight, .. } => vec![*x, *weight],
            Self::MatMul { weight, x, .. } => vec![*weight, *x],
            Self::Rope { x, .. } => vec![*x],
            Self::Attention { q, k, v, .. } => vec![*q, *k, *v],
            Self::SiluMul { gate, up, .. } => vec![*gate, *up],
            Self::AddInplace { dst, src } => vec![*src, *dst],
        }
    }

    /// Buffers this node writes.
    #[must_use]
    pub fn writes(&self) -> Vec<BufferId> {
        match self {
            Self::Embedding { out, .. }
            | Self::RmsNorm { out, .. }
            | Self::MatMul { out, .. }
            | Self::Attention { out, .. }
            | Self::SiluMul { out, .. } => vec![*out],
            Self::Rope { x, .. } => vec![*x],
            Self::AddInplace { dst, .. } => vec![*dst],
        }
    }

    /// Buffers this node mutates in place (write plus read of the same id).
    #[must_use]
    pub fn mutates_in_place(&self) -> bool {
        matches!(self, Self::Rope { .. } | Self::AddInplace { .. })
    }
}

/// A labelled node.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Stable label used in errors and profiles, e.g. `layers.3.attn.q`.
    pub label: String,
    /// The operation.
    pub op: Op,
}

/// Why a graph was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    /// A node names a buffer that was never declared.
    #[error("node `{node}` references undeclared buffer {buffer}")]
    UnknownBuffer {
        /// Node label.
        node: String,
        /// Offending id.
        buffer: u32,
    },

    /// A node writes a weight.
    #[error("node `{node}` writes persistent buffer `{buffer}`")]
    WritesPersistent {
        /// Node label.
        node: String,
        /// Tensor name.
        buffer: String,
    },

    /// A scratch buffer was read before anything wrote it.
    #[error("node `{node}` reads `{buffer}` before it is written")]
    ReadBeforeWrite {
        /// Node label.
        node: String,
        /// Buffer name.
        buffer: String,
    },

    /// A scratch or output buffer is never produced.
    #[error("buffer `{0}` is declared but never written")]
    NeverWritten(String),

    /// The output buffer is written more than once.
    #[error("output buffer `{0}` is written more than once")]
    MultipleWrites(String),

    /// Two nodes use incompatible shapes for one buffer.
    #[error("buffer `{buffer}` has {actual} element(s) but node `{node}` needs {expected}")]
    LengthMismatch {
        /// Node label.
        node: String,
        /// Buffer name.
        buffer: String,
        /// Required length.
        expected: usize,
        /// Declared length.
        actual: usize,
    },
}

/// Result alias for graph construction.
pub type Result<T> = std::result::Result<T, GraphError>;

/// A declarative compute graph.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    buffers: Vec<BufferSpec>,
    nodes: Vec<Node>,
}

impl Graph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a buffer and returns its id.
    pub fn buffer(&mut self, spec: BufferSpec) -> BufferId {
        let id = self.buffers.len() as BufferId;
        self.buffers.push(spec);
        id
    }

    /// Appends a node.
    pub fn push(&mut self, label: impl Into<String>, op: Op) {
        self.nodes.push(Node {
            label: label.into(),
            op,
        });
    }

    /// Buffer declarations.
    #[must_use]
    pub fn buffers(&self) -> &[BufferSpec] {
        &self.buffers
    }

    /// Nodes in declaration (and execution) order.
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Looks up a buffer by name.
    #[must_use]
    pub fn buffer_id(&self, name: &str) -> Option<BufferId> {
        self.buffers
            .iter()
            .position(|spec| spec.name == name)
            .map(|index| index as BufferId)
    }

    /// Total element count over every scratch buffer, before arena reuse.
    #[must_use]
    pub fn scratch_naive_len(&self) -> usize {
        self.buffers
            .iter()
            .filter(|spec| spec.role == BufferRole::Scratch)
            .map(|spec| spec.len)
            .sum()
    }

    /// Validates roles, operands and shape agreement, then plans scratch reuse.
    ///
    /// The returned schedule is the complete execution plan: node order, the
    /// arena offset of every scratch buffer, and the arena size.
    ///
    /// # Errors
    /// Returns [`GraphError`] for undeclared operands, writes to weights,
    /// reads before writes, missing or duplicated outputs, and length
    /// mismatches.
    pub fn schedule(&self) -> Result<Schedule> {
        let mut written: Vec<bool> = vec![false; self.buffers.len()];
        let mut output_writes: BTreeMap<BufferId, usize> = BTreeMap::new();

        for node in &self.nodes {
            for id in node.op.writes() {
                let spec =
                    self.buffers
                        .get(id as usize)
                        .ok_or_else(|| GraphError::UnknownBuffer {
                            node: node.label.clone(),
                            buffer: id,
                        })?;
                match spec.role {
                    BufferRole::Persistent => {
                        return Err(GraphError::WritesPersistent {
                            node: node.label.clone(),
                            buffer: spec.name.clone(),
                        });
                    }
                    BufferRole::Output => {
                        let count = output_writes.entry(id).or_insert(0);
                        *count += 1;
                    }
                    BufferRole::Scratch => {}
                }
                if node.op.reads().contains(&id) && !written[id as usize] {
                    return Err(GraphError::ReadBeforeWrite {
                        node: node.label.clone(),
                        buffer: spec.name.clone(),
                    });
                }
                written[id as usize] = true;
            }

            for id in node.op.reads() {
                let spec =
                    self.buffers
                        .get(id as usize)
                        .ok_or_else(|| GraphError::UnknownBuffer {
                            node: node.label.clone(),
                            buffer: id,
                        })?;
                if spec.role == BufferRole::Scratch && !written[id as usize] {
                    return Err(GraphError::ReadBeforeWrite {
                        node: node.label.clone(),
                        buffer: spec.name.clone(),
                    });
                }
            }

            self.check_lengths(node)?;
        }

        for (id, spec) in self.buffers.iter().enumerate() {
            let produced = written[id];
            match spec.role {
                BufferRole::Scratch | BufferRole::Output if !produced => {
                    return Err(GraphError::NeverWritten(spec.name.clone()));
                }
                BufferRole::Output
                    if output_writes.get(&(id as BufferId)).copied().unwrap_or(0) > 1 =>
                {
                    return Err(GraphError::MultipleWrites(spec.name.clone()));
                }
                _ => {}
            }
        }

        Ok(self.plan_arena())
    }

    fn check_lengths(&self, node: &Node) -> Result<()> {
        let len = |id: BufferId| self.buffers[id as usize].len;
        let name = |id: BufferId| self.buffers[id as usize].name.clone();
        let mismatch = |id: BufferId, expected: usize| {
            if len(id) == expected {
                Ok(())
            } else {
                Err(GraphError::LengthMismatch {
                    node: node.label.clone(),
                    buffer: name(id),
                    expected,
                    actual: len(id),
                })
            }
        };
        match &node.op {
            Op::Embedding { out, .. } => mismatch(*out, len(*out)),
            Op::RmsNorm { x, weight, out, .. } => {
                mismatch(*weight, len(*x))?;
                mismatch(*out, len(*x))
            }
            Op::MatMul { weight, x, out } => {
                if len(*x) == 0 || len(*weight) % len(*x) != 0 {
                    return Err(GraphError::LengthMismatch {
                        node: node.label.clone(),
                        buffer: name(*weight),
                        expected: len(*weight),
                        actual: len(*x),
                    });
                }
                mismatch(*out, len(*weight) / len(*x))
            }
            Op::Rope {
                x, heads, head_dim, ..
            } => {
                if *head_dim == 0 || *heads == 0 || len(*x) != heads * head_dim {
                    return Err(GraphError::LengthMismatch {
                        node: node.label.clone(),
                        buffer: name(*x),
                        expected: heads * head_dim,
                        actual: len(*x),
                    });
                }
                if *head_dim % 2 != 0 {
                    return Err(GraphError::LengthMismatch {
                        node: node.label.clone(),
                        buffer: name(*x),
                        expected: len(*x) + 1,
                        actual: len(*x),
                    });
                }
                Ok(())
            }
            Op::Attention {
                q,
                k,
                v,
                heads,
                kv_heads,
                head_dim,
                out,
                ..
            } => {
                mismatch(*q, heads * head_dim)?;
                mismatch(*k, kv_heads * head_dim)?;
                mismatch(*v, kv_heads * head_dim)?;
                mismatch(*out, heads * head_dim)
            }
            Op::SiluMul { gate, up, out } => {
                mismatch(*up, len(*gate))?;
                mismatch(*out, len(*gate))
            }
            Op::AddInplace { dst, src } => mismatch(*src, len(*dst)),
        }
    }

    fn plan_arena(&self) -> Schedule {
        // Per-buffer event lists. A buffer rewritten once per layer has one
        // live range per write; treating it as a single range would span the
        // whole graph and defeat reuse.
        let mut writes: Vec<Vec<usize>> = vec![Vec::new(); self.buffers.len()];
        let mut reads: Vec<Vec<usize>> = vec![Vec::new(); self.buffers.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            for id in node.op.writes() {
                writes[id as usize].push(index);
            }
            for id in node.op.reads() {
                reads[id as usize].push(index);
            }
        }

        let mut intervals: Vec<(usize, usize, BufferId, usize)> = Vec::new();
        for (id, spec) in self.buffers.iter().enumerate() {
            if spec.role == BufferRole::Persistent || spec.len == 0 {
                continue;
            }
            if spec.role == BufferRole::Output {
                // The result is read after the last node: keep it live to the end.
                let start = writes[id].first().copied().unwrap_or(0);
                intervals.push((start, self.nodes.len(), id as BufferId, spec.len));
                continue;
            }
            for (position, &start) in writes[id].iter().enumerate() {
                let limit = writes[id]
                    .get(position + 1)
                    .copied()
                    .unwrap_or(self.nodes.len());
                let end = reads[id]
                    .iter()
                    .copied()
                    .filter(|&read| read >= start && read <= limit)
                    .max()
                    .unwrap_or(start);
                intervals.push((start, end, id as BufferId, spec.len));
            }
        }
        intervals.sort_by_key(|(start, end, id, _)| (*start, *end, *id));

        let mut live: Vec<ArenaSlot> = Vec::new();
        let mut free: Vec<(usize, usize)> = Vec::new(); // (offset, len)
        let mut placements: Vec<Segment> = Vec::with_capacity(intervals.len());
        let mut arena_len = 0usize;

        for (start, end, id, len) in intervals {
            // An in-place rewrite (`Rope`, dotted residual) reads the value
            // produced by the previous write at this same node. It must keep
            // that storage: switching offsets would make the read see a
            // buffer that was never written.
            if let Some(offset) = placements
                .iter()
                .rev()
                .find(|segment| segment.buffer == id && segment.end == start)
                .map(|segment| segment.offset)
            {
                if let Some(slot) = live.iter_mut().find(|slot| slot.offset == offset) {
                    slot.end = slot.end.max(end);
                }
                placements.push(Segment {
                    buffer: id,
                    start,
                    end,
                    offset,
                });
                continue;
            }

            // Storage whose last read is strictly before this write can be
            // reused: within a node, operands are read before the destination
            // is written, so a slot ending at `start` belongs to a read that
            // must still see its old contents.
            live.retain(|slot| {
                if slot.end < start {
                    free.push((slot.offset, slot.len));
                    false
                } else {
                    true
                }
            });
            coalesce(&mut free);

            let fit = free
                .iter()
                .position(|(_, free_len)| *free_len >= len)
                .map(|position| {
                    let (offset, free_len) = free.remove(position);
                    if free_len > len {
                        free.push((offset + len, free_len - len));
                        coalesce(&mut free);
                    }
                    offset
                });
            let offset = fit.unwrap_or_else(|| {
                let offset = arena_len;
                arena_len += len;
                offset
            });
            live.push(ArenaSlot { end, offset, len });
            placements.push(Segment {
                buffer: id,
                start,
                end,
                offset,
            });
        }

        Schedule {
            order: (0..self.nodes.len()).collect(),
            segments: placements,
            arena_len,
        }
    }
}

/// One occupied arena range while the planner sweeps writes in order.
#[derive(Debug)]
struct ArenaSlot {
    /// Last node that reads the storage.
    end: usize,
    /// Arena offset in `f32` elements.
    offset: usize,
    /// Length in `f32` elements.
    len: usize,
}

fn coalesce(free: &mut Vec<(usize, usize)>) {
    free.sort_unstable_by_key(|(offset, _)| *offset);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(free.len());
    for (offset, len) in free.drain(..) {
        if len == 0 {
            continue;
        }
        match merged.last_mut() {
            Some((last_offset, last_len)) if *last_offset + *last_len >= offset => {
                let end = (*last_offset + *last_len).max(offset + len);
                *last_len = end - *last_offset;
            }
            _ => merged.push((offset, len)),
        }
    }
    *free = merged;
}

/// One live range of a buffer: the nodes over which its storage is valid.
///
/// A buffer rewritten once per layer has one segment per write. The executor
/// switches to a segment's offset when its first node runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Buffer this range belongs to.
    pub buffer: BufferId,
    /// First node covered.
    pub start: usize,
    /// Last node covered.
    pub end: usize,
    /// Arena offset in `f32` elements.
    pub offset: usize,
}

/// A fixed execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    /// Node indices in execution order.
    pub order: Vec<usize>,
    /// Live ranges and the arena offset each occupies.
    pub segments: Vec<Segment>,
    /// Total arena length in `f32` elements.
    pub arena_len: usize,
}

impl Schedule {
    /// Arena offset of `buffer` while node `node` runs.
    #[must_use]
    pub fn offset_at(&self, buffer: BufferId, node: usize) -> Option<usize> {
        self.segments
            .iter()
            .find(|segment| {
                segment.buffer == buffer && segment.start <= node && node <= segment.end
            })
            .map(|segment| segment.offset)
    }

    /// Segments grouped by their first node, for the executor's per-node switch.
    #[must_use]
    pub fn starts(&self) -> Vec<Vec<(BufferId, usize)>> {
        let mut starts = vec![Vec::new(); self.order.len()];
        for segment in &self.segments {
            if let Some(slot) = starts.get_mut(segment.start) {
                slot.push((segment.buffer, segment.offset));
            }
        }
        starts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, role: BufferRole, len: usize) -> BufferSpec {
        BufferSpec {
            name: name.into(),
            role,
            len,
        }
    }

    #[test]
    fn chain_is_scheduled_and_arena_is_reused() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 8 * 8));
        let w1 = graph.buffer(spec("w1", BufferRole::Persistent, 8 * 8));
        let a = graph.buffer(spec("a", BufferRole::Scratch, 8));
        let b = graph.buffer(spec("b", BufferRole::Scratch, 8));
        let c = graph.buffer(spec("c", BufferRole::Scratch, 8));
        let out = graph.buffer(spec("logits", BufferRole::Output, 8));
        graph.push("embed", Op::Embedding { table, out: a });
        graph.push(
            "mm2",
            Op::MatMul {
                weight: w1,
                x: a,
                out: b,
            },
        );
        graph.push(
            "mm3",
            Op::MatMul {
                weight: w1,
                x: b,
                out: c,
            },
        );
        graph.push(
            "head",
            Op::MatMul {
                weight: w1,
                x: c,
                out,
            },
        );
        let schedule = graph.schedule().unwrap();
        assert_eq!(schedule.order, vec![0, 1, 2, 3]);
        assert!(
            schedule.arena_len <= graph.scratch_naive_len(),
            "a later node's output may reuse a buffer whose last read is over"
        );
        assert_eq!(graph.scratch_naive_len(), 24);
    }

    #[test]
    fn independent_scratch_buffers_share_storage() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 4 * 4));
        let w = graph.buffer(spec("w", BufferRole::Persistent, 4 * 4));
        let first = graph.buffer(spec("first", BufferRole::Scratch, 4));
        let second = graph.buffer(spec("second", BufferRole::Scratch, 4));
        let third = graph.buffer(spec("third", BufferRole::Scratch, 4));
        let out = graph.buffer(spec("out", BufferRole::Output, 4));
        graph.push("a", Op::Embedding { table, out: first });
        graph.push(
            "b",
            Op::MatMul {
                weight: w,
                x: first,
                out: second,
            },
        );
        graph.push(
            "c",
            Op::MatMul {
                weight: w,
                x: second,
                out: third,
            },
        );
        graph.push(
            "head",
            Op::MatMul {
                weight: w,
                x: third,
                out,
            },
        );
        let schedule = graph.schedule().unwrap();
        assert!(
            schedule.arena_len < graph.scratch_naive_len(),
            "arena {} should beat naive {}",
            schedule.arena_len,
            graph.scratch_naive_len()
        );
        let _ = out;
    }

    #[test]
    fn rejects_write_to_weight() {
        let mut graph = Graph::new();
        let w = graph.buffer(spec("w", BufferRole::Persistent, 4));
        graph.push(
            "bad",
            Op::RmsNorm {
                x: w,
                weight: w,
                eps: 1e-6,
                out: w,
            },
        );
        assert!(matches!(
            graph.schedule(),
            Err(GraphError::WritesPersistent { .. })
        ));
    }

    #[test]
    fn rejects_read_before_write() {
        let mut graph = Graph::new();
        let w = graph.buffer(spec("w", BufferRole::Persistent, 4));
        let scratch = graph.buffer(spec("s", BufferRole::Scratch, 4));
        graph.push(
            "norm",
            Op::RmsNorm {
                x: scratch,
                weight: w,
                eps: 1e-6,
                out: scratch,
            },
        );
        assert!(matches!(
            graph.schedule(),
            Err(GraphError::ReadBeforeWrite { .. })
        ));
    }

    #[test]
    fn live_ranges_of_different_buffers_never_alias() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 16));
        let w = graph.buffer(spec("w", BufferRole::Persistent, 16));
        let norm_w = graph.buffer(spec("norm_w", BufferRole::Persistent, 4));
        let x = graph.buffer(spec("x", BufferRole::Scratch, 4));
        let paused = graph.buffer(spec("paused", BufferRole::Scratch, 4));
        let later = graph.buffer(spec("later", BufferRole::Scratch, 4));
        let acc = graph.buffer(spec("acc", BufferRole::Scratch, 4));
        let out = graph.buffer(spec("out", BufferRole::Output, 4));
        graph.push("embed", Op::Embedding { table, out: x });
        graph.push(
            "keep",
            Op::MatMul {
                weight: w,
                x,
                out: paused,
            },
        );
        graph.push(
            "norm",
            Op::RmsNorm {
                x,
                weight: norm_w,
                eps: 1e-6,
                out: later,
            },
        );
        graph.push(
            "head",
            Op::MatMul {
                weight: w,
                x: later,
                out: acc,
            },
        );
        // `paused` is never read, so the schedule is fine; what matters is
        // that two different buffers live at the same node never share.
        graph.push(
            "use_paused",
            Op::AddInplace {
                dst: acc,
                src: paused,
            },
        );
        graph.push(
            "result",
            Op::RmsNorm {
                x: acc,
                weight: norm_w,
                eps: 1e-6,
                out,
            },
        );
        let schedule = graph.schedule().unwrap();
        for (index, node) in graph.nodes().iter().enumerate() {
            for id in node.op.reads().into_iter().chain(node.op.writes()) {
                let cover = |probe: BufferId| {
                    schedule
                        .segments
                        .iter()
                        .filter(|segment| {
                            segment.buffer == probe
                                && segment.start <= index
                                && index <= segment.end
                        })
                        .map(|segment| (segment.offset, graph.buffers()[probe as usize].len))
                        .collect::<Vec<_>>()
                };
                let mine = cover(id);
                for other in 0..graph.buffers().len() {
                    if other as BufferId == id
                        || graph.buffers()[other].role == BufferRole::Persistent
                    {
                        continue;
                    }
                    for (offset, len) in &mine {
                        for (other_offset, other_len) in cover(other as BufferId) {
                            let overlap =
                                *offset < other_offset + other_len && other_offset < offset + len;
                            assert!(
                                !overlap,
                                "node {index}: buffers {id} and {other} alias at node {index}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_length_mismatch() {
        let mut graph = Graph::new();
        let x = graph.buffer(spec("x", BufferRole::Output, 4));
        let w = graph.buffer(spec("w", BufferRole::Persistent, 4));
        let out = graph.buffer(spec("out", BufferRole::Output, 8));
        graph.push("mm", Op::MatMul { weight: w, x, out });
        assert!(matches!(
            graph.schedule(),
            Err(GraphError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn rejects_unknown_buffer() {
        let mut graph = Graph::new();
        graph.push(
            "mm",
            Op::MatMul {
                weight: 99,
                x: 98,
                out: 97,
            },
        );
        assert!(matches!(
            graph.schedule(),
            Err(GraphError::UnknownBuffer { .. })
        ));
    }
}
