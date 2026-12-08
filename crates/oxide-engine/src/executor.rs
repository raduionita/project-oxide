//! Graph executor over the CPU reference kernels.
//!
//! The executor obeys a [`Schedule`] exactly: nodes run in the planned order
//! and scratch buffers live at their planned arena offsets. Activations are
//! produced into a staging buffer and copied into the arena, which keeps the
//! arena layout honest without `unsafe` aliasing. The copy is the price of a
//! safe reference implementation; the Metal path writes straight into buffer
//! offsets and pays nothing.
//!
//! Weights are never copied: they are resolved from a [`WeightSource`] by
//! tensor name on every step, so a checkpoint that is memory-mapped stays
//! memory-mapped.

use oxide_ops as ops;

use crate::graph::{BufferId, BufferRole, Graph, GraphError, Op, Schedule};

/// Borrowing adapter: a [`oxide_models::ReferenceModel`] seen as weights.
///
/// Built per step so the session never stores a borrow of its own model.
#[derive(Clone, Copy)]
pub struct ModelWeights<'a>(pub &'a oxide_models::ReferenceModel);

impl WeightSource for ModelWeights<'_> {
    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.0.tensor_named(name)
    }
}

/// Anything that can hand out named `f32` weight slices.
pub trait WeightSource {
    /// Returns the flat data for `name`, or `None` when absent.
    fn tensor(&self, name: &str) -> Option<&[f32]>;
}

impl WeightSource for [(&str, &[f32])] {
    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, data)| *data)
    }
}

impl WeightSource for Vec<(&str, &[f32])> {
    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, data)| *data)
    }
}

impl WeightSource for Vec<(String, &[f32])> {
    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, data)| *data)
    }
}

impl WeightSource for Vec<(String, Vec<f32>)> {
    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, data)| data.as_slice())
    }
}

/// Per-layer `K`/`V` storage, appended one token at a time.
#[derive(Debug, Clone)]
pub struct DenseCache {
    kv_width: usize,
    capacity: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl DenseCache {
    /// Allocate `layers` empty caches holding up to `capacity` tokens.
    #[must_use]
    pub fn new(layers: usize, kv_width: usize, capacity: usize) -> Self {
        Self {
            kv_width,
            capacity,
            k: vec![Vec::with_capacity(capacity * kv_width); layers],
            v: vec![Vec::with_capacity(capacity * kv_width); layers],
            len: 0,
        }
    }

    /// Tokens currently cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Elements per key or value vector.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    /// Configured capacity in tokens.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Drop every token, keeping the allocations.
    pub fn reset(&mut self) {
        for plane in self.k.iter_mut().chain(self.v.iter_mut()) {
            plane.clear();
        }
        self.len = 0;
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) -> std::result::Result<(), ExecError> {
        if self.len >= self.capacity {
            return Err(ExecError::CacheFull {
                capacity: self.capacity,
            });
        }
        debug_assert_eq!(k.len(), self.kv_width);
        debug_assert_eq!(v.len(), self.kv_width);
        let (Some(keys), Some(values)) = (self.k.get_mut(layer), self.v.get_mut(layer)) else {
            return Err(ExecError::Layer { layer });
        };
        keys.extend_from_slice(k);
        values.extend_from_slice(v);
        Ok(())
    }

    /// Records that one more token is cached in every layer.
    fn advance(&mut self) {
        self.len += 1;
    }
}

/// Why a step failed.
#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    /// The graph did not validate.
    #[error(transparent)]
    Graph(#[from] GraphError),

    /// A persistent buffer had no matching weight.
    #[error("missing weight `{0}`")]
    MissingWeight(String),

    /// A weight slice had the wrong number of elements.
    #[error("weight `{name}` has {actual} element(s), graph declares {expected}")]
    WeightShape {
        /// Tensor name.
        name: String,
        /// Declared length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// A kernel rejected its operands.
    #[error("node `{node}`: {source}")]
    Op {
        /// Node label.
        node: String,
        /// Underlying op error.
        #[source]
        source: ops::OpError,
    },

    /// The attention layer index is not in the cache.
    #[error("attention layer {layer} is not in the cache")]
    Layer {
        /// Requested layer.
        layer: usize,
    },

    /// The cache reached its token capacity.
    #[error("KV cache is full at {capacity} tokens")]
    CacheFull {
        /// Capacity in tokens.
        capacity: usize,
    },

    /// The token id is outside the embedding table.
    #[error("token {token} is outside an embedding table of {rows} rows")]
    Token {
        /// Requested id.
        token: u32,
        /// Table rows.
        rows: usize,
    },
}

/// Result alias for execution.
pub type Result<T> = std::result::Result<T, ExecError>;

/// A validated graph plus its arena.
#[derive(Debug)]
pub struct Executor {
    graph: Graph,
    schedule: Schedule,
    /// Current arena offset of every buffer; switched at segment starts.
    current: Vec<usize>,
    node_starts: Vec<Vec<(BufferId, usize)>>,
    arena: Vec<f32>,
    staging: Vec<f32>,
}

impl Executor {
    /// Validate `graph`, plan its schedule and allocate the arena.
    ///
    /// # Errors
    /// Returns [`GraphError`] when the graph is malformed.
    pub fn new(graph: Graph) -> std::result::Result<Self, GraphError> {
        let schedule = graph.schedule()?;
        let arena = vec![0.0f32; schedule.arena_len];
        let longest = graph
            .buffers()
            .iter()
            .filter(|spec| spec.role != BufferRole::Persistent)
            .map(|spec| spec.len)
            .max()
            .unwrap_or(0);
        let node_starts = schedule.starts();
        let current = vec![0usize; graph.buffers().len()];
        Ok(Self {
            staging: vec![0.0f32; longest],
            graph,
            schedule,
            current,
            node_starts,
            arena,
        })
    }

    /// The graph being executed.
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// The frozen plan.
    #[must_use]
    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// Arena length in `f32` elements.
    #[must_use]
    pub fn arena_len(&self) -> usize {
        self.arena.len()
    }

    fn range(&self, id: BufferId) -> std::ops::Range<usize> {
        let spec = &self.graph.buffers()[id as usize];
        let offset = self.current[id as usize];
        offset..offset + spec.len
    }

    fn read(&self, id: BufferId) -> &[f32] {
        &self.arena[self.range(id)]
    }

    fn write(&mut self, id: BufferId, values: &[f32]) {
        let range = self.range(id);
        self.arena[range].copy_from_slice(values);
    }

    /// Scores one token at the current cache position.
    ///
    /// The graph is a decode-step graph: `Embedding` reads `token` and `Rope`
    /// reads the cache position, which is the number of tokens already cached.
    /// Runs are bit-identical for identical weights, token and cache state.
    ///
    /// # Errors
    /// Returns [`ExecError`] when a weight is missing or mis-shaped, a kernel
    /// rejects its operands, the token is out of range, or the cache is full.
    pub fn execute(
        &mut self,
        weights: &dyn WeightSource,
        token: u32,
        cache: &mut DenseCache,
    ) -> Result<Vec<f32>> {
        let position = cache.len();
        let order = self.schedule.order.clone();
        let mut logits: Option<Vec<f32>> = None;

        for node_index in order {
            let starts = self.node_starts[node_index].clone();
            for (id, offset) in starts {
                self.current[id as usize] = offset;
            }
            let node = &self.graph.nodes()[node_index];
            let op = node.op.clone();
            let label = node.label.clone();
            let failed = |source: ops::OpError| ExecError::Op {
                node: label.clone(),
                source,
            };

            match op {
                Op::Embedding { table, out } => {
                    let spec = &self.graph.buffers()[table as usize];
                    let width = self.graph.buffers()[out as usize].len;
                    let rows = spec.len.checked_div(width).unwrap_or(0);
                    if (token as usize) >= rows {
                        return Err(ExecError::Token { token, rows });
                    }
                    let data = weights
                        .tensor(&spec.name)
                        .ok_or_else(|| ExecError::MissingWeight(spec.name.clone()))?;
                    let mut stage = std::mem::take(&mut self.staging);
                    ops::embedding(&mut stage[..width], data, token as usize, width)
                        .map_err(failed)?;
                    self.write(out, &stage[..width]);
                    self.staging = stage;
                }
                Op::RmsNorm {
                    x,
                    weight,
                    eps,
                    out,
                } => {
                    let weight_name = self.graph.buffers()[weight as usize].name.clone();
                    let declared = self.graph.buffers()[weight as usize].len;
                    let data = weights
                        .tensor(&weight_name)
                        .ok_or_else(|| ExecError::MissingWeight(weight_name.clone()))?;
                    if data.len() != declared {
                        return Err(ExecError::WeightShape {
                            name: weight_name,
                            expected: declared,
                            actual: data.len(),
                        });
                    }
                    let len = self.graph.buffers()[out as usize].len;
                    let input = self.read(x).to_vec();
                    let mut stage = std::mem::take(&mut self.staging);
                    ops::rms_norm(&mut stage[..len], &input, data, eps).map_err(failed)?;
                    self.write(out, &stage[..len]);
                    self.staging = stage;
                }
                Op::MatMul { weight, x, out } => {
                    let weight_name = self.graph.buffers()[weight as usize].name.clone();
                    let declared = self.graph.buffers()[weight as usize].len;
                    let data = weights
                        .tensor(&weight_name)
                        .ok_or_else(|| ExecError::MissingWeight(weight_name.clone()))?;
                    if data.len() != declared {
                        return Err(ExecError::WeightShape {
                            name: weight_name,
                            expected: declared,
                            actual: data.len(),
                        });
                    }
                    let len = self.graph.buffers()[out as usize].len;
                    let input = self.read(x).to_vec();
                    let mut stage = std::mem::take(&mut self.staging);
                    ops::matvec(&mut stage[..len], data, &input).map_err(failed)?;
                    self.write(out, &stage[..len]);
                    self.staging = stage;
                }
                Op::Rope {
                    x,
                    heads,
                    head_dim,
                    theta,
                } => {
                    let range = self.range(x);
                    let vector = &mut self.arena[range];
                    for head in 0..heads {
                        let start = head * head_dim;
                        ops::rope(&mut vector[start..start + head_dim], position, theta)
                            .map_err(failed)?;
                    }
                }
                Op::Attention {
                    q,
                    k,
                    v,
                    layer,
                    heads,
                    kv_heads,
                    head_dim,
                    out,
                } => {
                    cache.append(layer, self.read(k), self.read(v))?;
                    let positions = cache.len() + 1;
                    let (Some(k_cache), Some(v_cache)) = (cache.k.get(layer), cache.v.get(layer))
                    else {
                        return Err(ExecError::Layer { layer });
                    };
                    let len = self.graph.buffers()[out as usize].len;
                    let queries = self.read(q).to_vec();
                    let mut stage = std::mem::take(&mut self.staging);
                    ops::attention(
                        &mut stage[..len],
                        &queries,
                        k_cache,
                        v_cache,
                        positions,
                        heads,
                        kv_heads,
                        head_dim,
                    )
                    .map_err(failed)?;
                    self.write(out, &stage[..len]);
                    self.staging = stage;
                }
                Op::SiluMul { gate, up, out } => {
                    let len = self.graph.buffers()[out as usize].len;
                    let gates = self.read(gate).to_vec();
                    let ups = self.read(up).to_vec();
                    let mut stage = std::mem::take(&mut self.staging);
                    ops::silu_mul(&mut stage[..len], &gates, &ups).map_err(failed)?;
                    self.write(out, &stage[..len]);
                    self.staging = stage;
                }
                Op::AddInplace { dst, src } => {
                    let source = self.read(src).to_vec();
                    let range = self.range(dst);
                    ops::add_inplace(&mut self.arena[range], &source).map_err(failed)?;
                }
            }
        }

        cache.advance();

        // Collect the output buffer(s); a valid graph has exactly one.
        for (id, spec) in self.graph.buffers().iter().enumerate() {
            if spec.role == BufferRole::Output {
                logits = Some(self.arena[self.range(id as BufferId)].to_vec());
            }
        }
        logits.ok_or_else(|| ExecError::Graph(GraphError::NeverWritten("logits".into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::BufferSpec;

    fn spec(name: &str, role: BufferRole, len: usize) -> BufferSpec {
        BufferSpec {
            name: name.into(),
            role,
            len,
        }
    }

    #[test]
    fn embedding_step_returns_the_table_row() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 2 * 2));
        let out = graph.buffer(spec("logits", BufferRole::Output, 2));
        graph.push("embed", Op::Embedding { table, out });
        let mut exec = Executor::new(graph).unwrap();
        let weights: Vec<(&str, &[f32])> = vec![("embed", &[1.0, 2.0, 3.0, 4.0])];
        let mut cache = DenseCache::new(0, 1, 1);
        assert_eq!(
            exec.execute(&weights, 1, &mut cache).unwrap(),
            vec![3.0, 4.0]
        );
        assert!(matches!(
            exec.execute(&weights, 2, &mut cache),
            Err(ExecError::Token { token: 2, rows: 2 })
        ));
    }

    #[test]
    fn output_length_is_declared_not_inferred() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 2 * 3));
        let out = graph.buffer(spec("logits", BufferRole::Output, 3));
        graph.push("embed", Op::Embedding { table, out });
        let mut exec = Executor::new(graph).unwrap();
        let weights: Vec<(&str, &[f32])> = vec![("embed", &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0])];
        let mut cache = DenseCache::new(0, 1, 1);
        assert_eq!(
            exec.execute(&weights, 1, &mut cache).unwrap(),
            vec![3.0, 4.0, 5.0]
        );
        assert_eq!(exec.arena_len(), 3, "the output lives in the arena");
    }

    #[test]
    fn missing_weight_is_reported_by_name() {
        let mut graph = Graph::new();
        let table = graph.buffer(spec("embed", BufferRole::Persistent, 4));
        let x = graph.buffer(spec("x", BufferRole::Scratch, 2));
        let w = graph.buffer(spec("w", BufferRole::Persistent, 4));
        let out = graph.buffer(spec("logits", BufferRole::Output, 2));
        graph.push("seed", Op::Embedding { table, out: x });
        graph.push("head", Op::MatMul { weight: w, x, out });
        let mut exec = Executor::new(graph).unwrap();
        let weights: Vec<(&str, &[f32])> = vec![("embed", &[1.0, 2.0, 3.0, 4.0])];
        let mut cache = DenseCache::new(0, 1, 1);
        assert!(matches!(
            exec.execute(&weights, 0, &mut cache),
            Err(ExecError::MissingWeight(name)) if name == "w"
        ));
    }
}
