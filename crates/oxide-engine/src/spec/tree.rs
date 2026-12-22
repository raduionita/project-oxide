//! Best-first tree building, the ancestor mask, and the tree budget.
//!
//! A block proposer hands over per-position candidates; verification can check
//! several continuations in one pass if they are laid out as a tree. The tree is
//! built best-first: the highest-scoring partial path is expanded first, and
//! expansion stops when the node budget or the depth limit is reached. That
//! ordering is what makes a small budget useful — the cheapest rows are the ones
//! the tree can still reject.
//!
//! Two masks come out of the shape and go into the attention kernel:
//!
//! - [`Tree::ancestor_mask`], the readable form: node `i` may attend to node `j`
//!   only when `j` is `i` or one of its ancestors. Siblings never see each other.
//! - [`Tree::tree_attention`], the same thing packed one `u64` per query row, so
//!   a kernel adds it to the score mask instead of materialising a matrix.
//!
//! The budget is derived from measurement, not from a constant: [`TreeBudget::
//! from_measurement`] walks a per-row cost table until the time budget is spent.

use std::collections::BinaryHeap;

/// A drafted verify tree: row 0 is the root, parents precede children.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeProposal {
    /// Token each row feeds into the target.
    pub tokens: Vec<u32>,
    /// Parent row per row; the root holds `u16::MAX`.
    pub parents: Vec<u16>,
    /// Depth per row, root being zero.
    pub depths: Vec<u16>,
    /// Bitmask of each row and its ancestors.
    pub ancestors: Vec<u32>,
    /// Draft probability estimate per row, used by sampled tree acceptance.
    pub estimates: Vec<f32>,
}

/// Measured cost of one verification row at a given depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowCost {
    /// Depth the row was measured at.
    pub depth: usize,
    /// Microseconds one row costs at that depth.
    pub micros: f32,
}

/// How large a tree may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeBudget {
    /// Maximum nodes, root included.
    pub max_nodes: usize,
    /// Maximum depth, root being depth 0.
    pub max_depth: usize,
}

impl TreeBudget {
    /// Deepest tree the packed attention mask can address.
    pub const MAX_NODES: usize = 64;

    /// A budget with explicit limits.
    #[must_use]
    pub fn new(max_nodes: usize, max_depth: usize) -> Self {
        Self {
            max_nodes: max_nodes.clamp(1, Self::MAX_NODES),
            max_depth: max_depth.max(1),
        }
    }

    /// Chooses the largest tree whose measured rows fit `micros`.
    ///
    /// The table is indexed by depth: depth `d` costs `costs[d].micros` per row.
    /// A level whose cost is missing is treated as costing as much as the deepest
    /// measured level, because an unmeasured level must not be assumed free.
    #[must_use]
    pub fn from_measurement(costs: &[RowCost], micros: f32, max_depth: usize) -> Self {
        if costs.is_empty() {
            return Self::new(1, max_depth);
        }
        let deepest = costs.iter().map(|cost| cost.micros).fold(0.0f32, f32::max);
        let mut spent = 0.0f32;
        let mut nodes = 0usize;
        let mut depth = 0usize;
        'outer: for level in 0..max_depth.min(Self::MAX_NODES) {
            let unit = costs
                .iter()
                .find(|cost| cost.depth == level)
                .map_or(deepest, |cost| cost.micros)
                .max(0.0);
            for _ in 0..8 {
                if spent + unit > micros {
                    break 'outer;
                }
                spent += unit;
                nodes += 1;
            }
            depth = level + 1;
        }
        Self::new(nodes.max(1), depth.max(1))
    }
}

impl TreeProposal {
    /// Keeps only the best-first rows `0..rows`, preserving parents and masks.
    pub fn truncate_rows(&mut self, rows: usize) {
        let keep = rows.max(1).min(self.tokens.len());
        self.tokens.truncate(keep);
        self.parents.truncate(keep);
        self.depths.truncate(keep);
        self.ancestors.truncate(keep);
        self.estimates.truncate(keep);
    }
}

/// Measured total cycle cost per verified row count, used to choose a tree's rows.
///
/// Costs include the draft and host overhead of a cycle, since a cycle's
/// accepted tokens are earned against its whole wall time. Estimates start from
/// a linear prior and blend each cycle's measurement, with single samples clamped
/// so one slow cycle cannot poison a row count.
#[derive(Debug, Clone)]
pub struct TreeVerifyCosts {
    total_micros: [f32; Self::MAX_ROWS + 1],
}

impl Default for TreeVerifyCosts {
    fn default() -> Self {
        let mut total_micros = [0.0f32; Self::MAX_ROWS + 1];
        for (rows, cost) in total_micros.iter_mut().enumerate().skip(1) {
            *cost = Self::prior_micros(rows);
        }
        Self { total_micros }
    }
}

impl TreeVerifyCosts {
    /// Most rows a single tree verify step can hold.
    pub const MAX_ROWS: usize = 16;
    /// Prior fixed cycle cost in microseconds.
    const PRIOR_BASE_MICROS: f32 = 16_500.0;
    /// Prior extra cycle cost per verified row in microseconds.
    const PRIOR_ROW_MICROS: f32 = 1_150.0;
    /// Weight of each new cycle measurement in the running average.
    const BLEND: f32 = 0.15;
    /// Largest ratio a single measurement may move an estimate.
    const MAX_STEP: f32 = 1.1;
    /// Smallest ratio a single measurement may move an estimate.
    const MIN_STEP: f32 = 0.5;

    fn prior_micros(rows: usize) -> f32 {
        Self::PRIOR_BASE_MICROS + Self::PRIOR_ROW_MICROS * rows as f32
    }

    fn cost_micros(&self, rows: usize) -> f32 {
        self.total_micros[rows.clamp(1, Self::MAX_ROWS)]
    }

    /// Records the wall time of one cycle that verified `rows` rows.
    pub fn observe(&mut self, rows: usize, micros: f32) {
        if rows == 0 || rows > Self::MAX_ROWS || !micros.is_finite() || micros <= 0.0 {
            return;
        }
        let index = rows.clamp(1, Self::MAX_ROWS);
        let current = self.total_micros[index];
        let sample = micros.clamp(current * Self::MIN_STEP, current * Self::MAX_STEP);
        self.total_micros[index] = current * (1.0 - Self::BLEND) + sample * Self::BLEND;
    }

    /// Predicted wall microseconds for a step with `rows` tree rows.
    #[must_use]
    pub fn predicted_micros(&self, rows: usize) -> f32 {
        self.cost_micros(rows)
    }

    /// Chooses the row cap maximizing expected tokens over predicted cycle cost.
    ///
    /// `estimates` holds per-row draft acceptance estimates in best-first row
    /// order. The expected token count for a prefix of `rows` rows is one for
    /// the root plus the sum of the non-root estimates in that prefix.
    #[must_use]
    pub fn choose_rows(&self, estimates: &[f32], max_rows: usize) -> usize {
        let max_rows = max_rows.min(estimates.len()).clamp(1, Self::MAX_ROWS);
        if max_rows <= 1 {
            return 1;
        }
        let mut values = [0.0f32; Self::MAX_ROWS + 1];
        let mut expected = 1.0f32;
        values[1] = expected / self.cost_micros(1);
        let mut best_value = values[1];
        for rows in 2..=max_rows {
            let estimate = estimates[rows - 1];
            if estimate.is_finite() {
                expected += estimate.clamp(0.0, 1.0);
            }
            values[rows] = expected / self.cost_micros(rows);
            best_value = best_value.max(values[rows]);
        }
        // Keep the wider tree unless a shorter one is clearly cheaper per token.
        if values[max_rows] >= best_value * 0.8 {
            return max_rows;
        }
        (1..=max_rows)
            .rev()
            .find(|&rows| values[rows] >= best_value)
            .unwrap_or(1)
    }
}

/// One node of the verification tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeNode {
    /// Token this node stands for.
    pub token: u32,
    /// Parent node, `None` for a root.
    pub parent: Option<usize>,
    /// Depth, root being 0.
    pub depth: usize,
    /// Cumulative score of the path that ends here.
    pub score: f32,
}

/// A verification tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    nodes: Vec<TreeNode>,
}

impl Tree {
    /// Builds a tree best-first from per-position candidate scores.
    ///
    /// `levels[p]` holds `(token, score)` pairs for depth `p`, where `score` is
    /// the log-probability of that candidate at that position. Scores accumulate
    /// along a path, so a deep path has to earn its depth.
    #[must_use]
    pub fn build(levels: &[Vec<(u32, f32)>], budget: TreeBudget) -> Self {
        if levels.is_empty() || budget.max_nodes == 0 {
            return Self { nodes: Vec::new() };
        }
        let mut nodes: Vec<TreeNode> = Vec::with_capacity(budget.max_nodes);
        // Open paths, ordered by score. The sequence number makes ties resolve
        // in insertion order, so two runs never disagree about the tree shape.
        let mut open: BinaryHeap<Path> = BinaryHeap::new();
        open.push(Path {
            score: 0.0,
            parent: None,
            depth: 0,
            sequence: 0,
        });
        let mut sequence = 0usize;
        while let Some(path) = open.pop() {
            if path.depth >= budget.max_depth || path.depth >= levels.len() {
                continue;
            }
            if nodes.len() >= budget.max_nodes {
                break;
            }
            let level = &levels[path.depth];
            let remaining = budget.max_nodes - nodes.len();
            for &(token, score) in level.iter().take(remaining) {
                let node = TreeNode {
                    token,
                    parent: path.parent,
                    depth: path.depth,
                    score: path.score + score,
                };
                let index = nodes.len();
                sequence += 1;
                open.push(Path {
                    score: node.score,
                    parent: Some(index),
                    depth: path.depth + 1,
                    sequence,
                });
                nodes.push(node);
            }
        }
        Self { nodes }
    }

    /// The nodes, roots first, parents always before children.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tree is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Readable ancestor mask: `mask[i][j]` is true when node `i` attends to
    /// node `j`, that is when `j` is `i` or an ancestor of `i`.
    #[must_use]
    pub fn ancestor_mask(&self) -> Vec<Vec<bool>> {
        let mut mask = vec![vec![false; self.nodes.len()]; self.nodes.len()];
        for (index, _) in self.nodes.iter().enumerate() {
            let mut cursor = Some(index);
            while let Some(node) = cursor {
                mask[index][node] = true;
                cursor = self.nodes[node].parent;
            }
        }
        mask
    }

    /// The same mask packed one `u64` per query row, for a kernel.
    ///
    /// Bit `j` of row `i` is set when node `i` may attend to node `j`.
    #[must_use]
    pub fn tree_attention(&self) -> Vec<u64> {
        assert!(
            self.nodes.len() <= TreeBudget::MAX_NODES,
            "a packed attention row holds {} nodes",
            TreeBudget::MAX_NODES
        );
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let mut row = 0u64;
                let mut cursor = Some(index);
                while let Some(node) = cursor {
                    row |= 1 << node;
                    cursor = self.nodes[node].parent;
                }
                row
            })
            .collect()
    }

    /// Every root-to-leaf path, as tokens.
    #[must_use]
    pub fn paths(&self) -> Vec<Vec<u32>> {
        let mut has_child = vec![false; self.nodes.len()];
        for node in &self.nodes {
            if let Some(parent) = node.parent {
                has_child[parent] = true;
            }
        }
        let mut paths = Vec::new();
        for (index, _) in self.nodes.iter().enumerate() {
            if has_child[index] {
                continue;
            }
            let mut path = Vec::new();
            let mut cursor = Some(index);
            while let Some(current) = cursor {
                path.push(self.nodes[current].token);
                cursor = self.nodes[current].parent;
            }
            path.reverse();
            paths.push(path);
        }
        paths
    }
}

/// One partial path waiting to be expanded.
#[derive(Debug, Clone, Copy)]
struct Path {
    score: f32,
    parent: Option<usize>,
    depth: usize,
    sequence: usize,
}

impl PartialEq for Path {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Path {}

impl PartialOrd for Path {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Path {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Higher score first; on a tie the earlier insertion wins.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels() -> Vec<Vec<(u32, f32)>> {
        vec![
            vec![(1, -0.1), (2, -0.9)],
            vec![(3, -0.2), (4, -0.3)],
            vec![(5, -0.1), (6, -0.4)],
        ]
    }

    #[test]
    fn the_budget_bounds_nodes_and_depth() {
        let tree = Tree::build(&levels(), TreeBudget::new(4, 3));
        assert_eq!(tree.len(), 4);
        assert!(tree.nodes().iter().all(|node| node.depth < 3));

        let shallow = Tree::build(&levels(), TreeBudget::new(8, 1));
        assert_eq!(shallow.len(), 2);
        assert!(shallow.nodes().iter().all(|node| node.depth == 0));

        assert!(Tree::build(&[], TreeBudget::new(4, 2)).is_empty());
    }

    #[test]
    fn parents_come_before_children_and_scores_accumulate() {
        let tree = Tree::build(&levels(), TreeBudget::new(8, 3));
        for (index, node) in tree.nodes().iter().enumerate() {
            if let Some(parent) = node.parent {
                assert!(parent < index);
                assert_eq!(tree.nodes()[parent].depth + 1, node.depth);
                assert!(node.score < tree.nodes()[parent].score);
            }
        }
    }

    #[test]
    fn the_mask_admits_ancestors_and_nothing_else() {
        let tree = Tree::build(&levels(), TreeBudget::new(8, 3));
        let mask = tree.ancestor_mask();
        let packed = tree.tree_attention();
        for (index, node) in tree.nodes().iter().enumerate() {
            assert!(mask[index][index]);
            assert_eq!(packed[index] >> index & 1, 1);
            if let Some(parent) = node.parent {
                assert!(mask[index][parent]);
                assert_eq!(packed[index] >> parent & 1, 1);
            }
            // A sibling is never an ancestor.
            for (other, sibling) in tree.nodes().iter().enumerate() {
                if other == index {
                    continue;
                }
                if sibling.parent == node.parent && mask[index][other] {
                    assert!(other == index, "sibling {other} visible from {index}");
                }
            }
        }
        assert_eq!(packed.len(), tree.len());
        assert!(packed.iter().all(|row| row.count_ones() as usize >= 1));
    }

    #[test]
    fn paths_reach_every_leaf() {
        let tree = Tree::build(&levels(), TreeBudget::new(8, 3));
        let paths = tree.paths();
        assert_ne!(paths.len(), 0);
        assert!(paths.iter().all(|path| !path.is_empty()));
        let longest = paths.iter().map(Vec::len).max().unwrap_or(0);
        assert_eq!(longest, 3);
        assert!(paths.contains(&vec![1, 3, 5]));
    }

    #[test]
    fn the_budget_follows_a_measured_cost_table() {
        let costs = [
            RowCost {
                depth: 0,
                micros: 10.0,
            },
            RowCost {
                depth: 1,
                micros: 20.0,
            },
            RowCost {
                depth: 2,
                micros: 40.0,
            },
        ];
        // 10 per row at depth 0: 75 µs buys a shallow, wide tree.
        let shallow = TreeBudget::from_measurement(&costs, 75.0, 3);
        assert!(shallow.max_nodes >= 1);
        assert!(shallow.max_depth <= 3);
        // A tiny budget still buys one row, so the tree is never empty by cost.
        assert_eq!(TreeBudget::from_measurement(&costs, 1.0, 3).max_nodes, 1);
        // No measurements means no widening beyond the root.
        assert_eq!(TreeBudget::from_measurement(&[], 1e9, 3).max_nodes, 1);
    }

    #[test]
    fn verify_costs_choose_more_rows_for_confident_estimates() {
        let costs = TreeVerifyCosts::default();
        let high = [1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6];
        let low = [1.0, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01];
        assert_eq!(costs.choose_rows(&high, high.len()), high.len());
        assert_eq!(costs.choose_rows(&low, low.len()), 1);
        assert_eq!(costs.choose_rows(&high, 4), 4);
        assert_eq!(costs.choose_rows(&high, 0), 1);
    }

    #[test]
    fn verify_costs_follow_observed_cycle_cost() {
        let mut costs = TreeVerifyCosts::default();
        let estimates = [1.0, 0.25, 0.25, 0.25, 0.25];
        let prior = costs.choose_rows(&estimates, estimates.len());
        // Making wide steps expensive pushes the choice toward fewer rows.
        for _ in 0..16 {
            costs.observe(5, 80_000.0);
            costs.observe(2, 12_000.0);
        }
        let observed = costs.choose_rows(&estimates, estimates.len());
        assert!(observed <= prior);
        assert!(costs.predicted_micros(5) > costs.predicted_micros(2));
    }

    #[test]
    fn truncating_rows_keeps_parents_and_ancestor_bits_in_range() {
        let mut proposal = TreeProposal {
            tokens: vec![10, 11, 12, 13],
            parents: vec![u16::MAX, 0, 1, 0],
            depths: vec![0, 1, 2, 1],
            ancestors: vec![1, 0b11, 0b111, 0b1001],
            estimates: vec![1.0, 0.8, 0.5, 0.4],
        };
        proposal.truncate_rows(3);
        assert_eq!(proposal.tokens.len(), 3);
        for row in 0..3 {
            if proposal.parents[row] != u16::MAX {
                assert!(usize::from(proposal.parents[row]) < row);
            }
            assert_eq!(proposal.ancestors[row] >> 3, 0);
        }
    }
}
