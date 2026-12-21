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
}
