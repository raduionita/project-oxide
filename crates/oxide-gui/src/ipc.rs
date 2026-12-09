//! Typed IPC between the window and the engine.
//!
//! The window never formats engine state itself. It sends a [`Command`] and
//! renders an [`Event`] whose shape is defined here, so the JSON crossing the
//! boundary is the only contract and it can be tested without a webview. That is
//! deliberate: a GUI test that needs a window tests the window manager, while a
//! test over these types tests the product.
//!
//! Every view is a flattened, display-ready projection of
//! [`oxide_engine::metrics`] — bytes already summed, rates already divided,
//! context already formatted — because doing that arithmetic twice, once in Rust
//! and once in JavaScript, is how two frontends drift apart.

use oxide_engine::metrics::format_context;
use oxide_engine::{MemorySnapshot, ThermalState, Tree};
use serde::{Deserialize, Serialize};

/// Download size at which the first-run warning appears: 20 GB.
pub const LARGE_DOWNLOAD_BYTES: u64 = 20 * 1000 * 1000 * 1000;

/// Memory widget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryView {
    /// Ledger budget.
    pub budget: u64,
    /// Bytes the plan commits.
    pub used: u64,
    /// Budget minus used.
    pub headroom: u64,
    /// Load fraction, `0.0..=1.0`.
    pub load: f64,
    /// Dense weights.
    pub dense: u64,
    /// Resident expert slots.
    pub experts_resident: u64,
    /// Streamed experts.
    pub experts_streamed: u64,
    /// KV pages.
    pub kv: u64,
    /// Scratch.
    pub scratch: u64,
    /// Context the snapshot was taken for.
    pub context: u32,
    /// Context as a label.
    pub context_label: String,
    /// Whether the plan fits.
    pub fits: bool,
    /// Predicted decode range.
    pub predicted_tps: (f32, f32),
    /// Predicted expert hit rate.
    pub hit: f32,
}

impl From<&MemorySnapshot> for MemoryView {
    fn from(snapshot: &MemorySnapshot) -> Self {
        Self {
            budget: snapshot.budget.0,
            used: snapshot.used().0,
            headroom: snapshot.headroom().0,
            load: snapshot.load(),
            dense: snapshot.dense.0,
            experts_resident: snapshot.experts_resident.0,
            experts_streamed: snapshot.experts_streamed.0,
            kv: snapshot.kv.0,
            scratch: snapshot.scratch.0,
            context: snapshot.context,
            context_label: format_context(snapshot.context),
            fits: snapshot.headroom().0 > 0,
            predicted_tps: snapshot.predicted_tps,
            hit: snapshot.hit,
        }
    }
}

/// One acceptance row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptanceView {
    /// Speculative depth.
    pub depth: usize,
    /// Accepted tokens.
    pub accepted: u64,
    /// Drafted tokens.
    pub drafted: u64,
    /// Acceptance rate.
    pub rate: f64,
}

/// Expert dashboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertView {
    /// Lookups that hit a resident slot.
    pub hot: u64,
    /// Lookups that read from SSD.
    pub cold: u64,
    /// Hit rate.
    pub hit: f64,
    /// SSD bytes per token.
    pub ssd_bytes_per_token: u64,
    /// Resident expert bytes.
    pub resident_bytes: u64,
    /// Streamed expert bytes.
    pub streamed_bytes: u64,
}

/// KV placement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvView {
    /// GPU pages.
    pub gpu: usize,
    /// Host pages.
    pub ram: usize,
    /// SSD pages.
    pub ssd: usize,
    /// Bytes per page.
    pub page_bytes: u64,
    /// GPU share.
    pub hit: f64,
}

/// One node of the spec tree, already placed for display.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeNodeView {
    /// Node index.
    pub id: usize,
    /// Parent index, `None` for a root.
    pub parent: Option<usize>,
    /// Depth.
    pub depth: usize,
    /// Token the node stands for.
    pub token: u32,
    /// Cumulative score.
    pub score: f32,
    /// Indented label the frontend prints as-is.
    pub label: String,
}

/// Spec-tree visualizer data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeView {
    /// Nodes, parents before children.
    pub nodes: Vec<TreeNodeView>,
    /// Root-to-leaf paths.
    pub paths: Vec<Vec<u32>>,
    /// Deepest node.
    pub depth: usize,
}

impl From<&Tree> for TreeView {
    fn from(tree: &Tree) -> Self {
        let nodes = tree
            .nodes()
            .iter()
            .enumerate()
            .map(|(id, node)| TreeNodeView {
                id,
                parent: node.parent,
                depth: node.depth,
                token: node.token,
                score: node.score,
                label: format!("{}{}", "  ".repeat(node.depth), node.token),
            })
            .collect();
        Self {
            nodes,
            paths: tree.paths(),
            depth: tree
                .nodes()
                .iter()
                .map(|node| node.depth)
                .max()
                .map_or(0, |depth| depth + 1),
        }
    }
}

/// A chat line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// `user`, `assistant` or `reasoning`.
    pub role: String,
    /// Text.
    pub text: String,
}

/// One complete projection of the interface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Monotonic revision, so the window can drop stale frames.
    pub revision: u64,
    /// Selected model, if any.
    pub model: Option<String>,
    /// Registered models.
    pub models: Vec<ModelInfo>,
    /// Whether a generation is in flight.
    pub running: bool,
    /// Context slider value.
    pub context: u32,
    /// Largest context the slider offers.
    pub context_max: u32,
    /// Memory widget.
    pub memory: Option<MemoryView>,
    /// Acceptance per depth.
    pub acceptance: Vec<AcceptanceView>,
    /// Expert dashboard.
    pub experts: ExpertView,
    /// KV placement.
    pub kv: KvView,
    /// Thermal state.
    pub thermal: String,
    /// GPU busy fraction.
    pub gpu_busy: f32,
    /// Throughput.
    pub tps: f32,
    /// Inter-token latency.
    pub itl_ms: f32,
    /// Spec tree, when one was produced.
    pub tree: Option<TreeView>,
    /// Chat lines.
    pub chat: Vec<ChatMessage>,
}

/// A model the window may load.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Path on disk.
    pub path: String,
    /// Display name.
    pub name: String,
    /// Size in bytes.
    pub bytes: u64,
    /// Quantisation label.
    pub quant: String,
}

/// What the window asks the engine to do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum Command {
    /// Move the context slider; the backend snaps it to a supported stop.
    SetContext {
        /// Requested tokens.
        tokens: u32,
    },
    /// Select a model by path.
    PickModel {
        /// Path on disk.
        path: String,
    },
    /// Send a prompt.
    SendPrompt {
        /// Prompt text.
        text: String,
    },
    /// Stop the running generation.
    Cancel,
    /// Show or hide reasoning.
    ToggleReasoning,
    /// Replace the spec tree with one built from these scores.
    ShowTree {
        /// Per-position `(token, score)` candidates.
        levels: Vec<Vec<(u32, f32)>>,
        /// Node budget.
        max_nodes: usize,
        /// Depth limit.
        max_depth: usize,
    },
    /// Ask for a fresh snapshot.
    Refresh,
}

/// What the engine tells the window.
///
/// A snapshot is deliberately inline rather than boxed: events are produced at
/// refresh rate, not decode rate, so one allocation per event would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    /// A complete state projection.
    Snapshot {
        /// The projection.
        snapshot: Snapshot,
    },
    /// The first-run warning, when a download is large enough to need one.
    Warning {
        /// Bytes the download will move.
        bytes: u64,
        /// Human-readable size.
        size: String,
        /// What to tell the user.
        message: String,
    },
    /// A rejected command.
    Rejected {
        /// Why.
        reason: String,
    },
}

/// Encoding and decoding failures at the IPC boundary.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IpcError {
    /// The command JSON did not decode.
    #[error("command does not decode: {0}")]
    Decode(String),
    /// A command was well-formed but not allowed in this state.
    #[error("{0}")]
    Rejected(String),
}

/// The window's server-side state.
#[derive(Debug)]
pub struct Backend {
    models: Vec<ModelInfo>,
    selected: usize,
    context: u32,
    context_max: u32,
    revision: u64,
    running: bool,
    reasoning: bool,
    memory: Option<MemorySnapshot>,
    acceptance: Vec<AcceptanceView>,
    experts: ExpertView,
    kv: KvView,
    thermal: ThermalState,
    gpu_busy: f32,
    tps: f32,
    itl_ms: f32,
    tree: Option<TreeView>,
    chat: Vec<ChatMessage>,
}

impl Backend {
    /// The context stops the slider offers.
    pub const STOPS: [u32; 2] = [32 * 1024, 128 * 1024];

    /// A backend over a model list, starting at the 32K stop.
    #[must_use]
    pub fn new(models: Vec<ModelInfo>) -> Self {
        Self {
            models,
            selected: 0,
            context: Self::STOPS[0],
            context_max: Self::STOPS[1],
            revision: 0,
            running: false,
            reasoning: true,
            memory: None,
            acceptance: (1..=oxide_engine::spec::MAX_DEPTH)
                .map(|depth| AcceptanceView {
                    depth,
                    accepted: 0,
                    drafted: 0,
                    rate: 0.0,
                })
                .collect(),
            experts: ExpertView {
                hot: 0,
                cold: 0,
                hit: 0.0,
                ssd_bytes_per_token: 0,
                resident_bytes: 0,
                streamed_bytes: 0,
            },
            kv: KvView {
                gpu: 0,
                ram: 0,
                ssd: 0,
                page_bytes: 0,
                hit: 0.0,
            },
            thermal: ThermalState::Nominal,
            gpu_busy: 0.0,
            tps: 0.0,
            itl_ms: 0.0,
            tree: None,
            chat: Vec::new(),
        }
    }

    /// Whether reasoning is currently visible.
    #[must_use]
    pub fn reasoning(&self) -> bool {
        self.reasoning
    }

    /// Installs a plan snapshot, the input of the memory widget.
    pub fn set_memory(&mut self, snapshot: MemorySnapshot) {
        self.memory = Some(snapshot);
        self.revision += 1;
    }

    /// Updates the live counters the dashboard reads.
    pub fn set_runtime(&mut self, thermal: ThermalState, gpu_busy: f32, tps: f32, itl_ms: f32) {
        self.thermal = thermal;
        self.gpu_busy = gpu_busy.clamp(0.0, 1.0);
        self.tps = tps.max(0.0);
        self.itl_ms = itl_ms.max(0.0);
        self.revision += 1;
    }

    /// Records one speculative cycle.
    pub fn cycle(&mut self, depth: usize, accepted: u64, drafted: u64) {
        if let Some(row) = self.acceptance.iter_mut().find(|row| row.depth == depth) {
            row.accepted += accepted;
            row.drafted += drafted;
            row.rate = if row.drafted == 0 {
                0.0
            } else {
                row.accepted as f64 / row.drafted as f64
            };
            self.revision += 1;
        }
    }

    /// Records expert and KV placement.
    pub fn placement(&mut self, hot: u64, cold: u64, kv: KvView, ssd_bytes_per_token: u64) {
        self.experts.hot += hot;
        self.experts.cold += cold;
        let total = self.experts.hot + self.experts.cold;
        self.experts.hit = if total == 0 {
            0.0
        } else {
            self.experts.hot as f64 / total as f64
        };
        self.experts.ssd_bytes_per_token = ssd_bytes_per_token;
        self.kv = kv;
        self.revision += 1;
    }

    /// Replaces the spec tree.
    pub fn set_tree(&mut self, tree: &Tree) {
        self.tree = Some(TreeView::from(tree));
        self.revision += 1;
    }

    /// The current projection.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            revision: self.revision,
            model: self
                .models
                .get(self.selected)
                .map(|model| model.name.clone()),
            models: self.models.clone(),
            running: self.running,
            context: self.context,
            context_max: self.context_max,
            memory: self.memory.as_ref().map(MemoryView::from),
            acceptance: self.acceptance.clone(),
            experts: self.experts.clone(),
            kv: self.kv.clone(),
            thermal: self.thermal.as_str().to_string(),
            gpu_busy: self.gpu_busy,
            tps: self.tps,
            itl_ms: self.itl_ms,
            tree: self.tree.clone(),
            chat: self.chat.clone(),
        }
    }

    /// Applies one command.
    ///
    /// # Errors
    /// Returns [`IpcError::Rejected`] for a command that makes no sense in the
    /// current state, such as cancelling an idle run.
    pub fn dispatch(&mut self, command: Command) -> Result<Event, IpcError> {
        self.revision += 1;
        match command {
            Command::SetContext { tokens } => {
                self.context = snap_context(tokens, self.context_max);
                Ok(self.snapshot_event())
            }
            Command::PickModel { path } => {
                let Some(index) = self.models.iter().position(|model| model.path == path) else {
                    return Err(IpcError::Rejected(format!("no model at {path}")));
                };
                self.selected = index;
                let bytes = self.models[index].bytes;
                if bytes >= LARGE_DOWNLOAD_BYTES {
                    return Ok(Event::Warning {
                        bytes,
                        size: size_label(bytes),
                        message: "This model is a large download. It will take a while and needs \
                                  free disk space; nothing is deleted from the Hugging Face cache."
                            .to_string(),
                    });
                }
                Ok(self.snapshot_event())
            }
            Command::SendPrompt { text } => {
                if text.trim().is_empty() {
                    return Err(IpcError::Rejected("empty prompt".to_string()));
                }
                if self.running {
                    return Err(IpcError::Rejected(
                        "a generation is already running".to_string(),
                    ));
                }
                self.chat.push(ChatMessage {
                    role: "user".to_string(),
                    text,
                });
                self.running = true;
                Ok(self.snapshot_event())
            }
            Command::Cancel => {
                if !self.running {
                    return Err(IpcError::Rejected("nothing to cancel".to_string()));
                }
                self.running = false;
                self.chat.push(ChatMessage {
                    role: "assistant".to_string(),
                    text: "[cancelled]".to_string(),
                });
                Ok(self.snapshot_event())
            }
            Command::ToggleReasoning => {
                self.reasoning = !self.reasoning;
                Ok(self.snapshot_event())
            }
            Command::ShowTree {
                levels,
                max_nodes,
                max_depth,
            } => {
                let budget = oxide_engine::TreeBudget::new(max_nodes, max_depth);
                let tree = Tree::build(&levels, budget);
                self.set_tree(&tree);
                Ok(self.snapshot_event())
            }
            Command::Refresh => Ok(self.snapshot_event()),
        }
    }

    /// Decodes a command from JSON and dispatches it, returning the JSON event.
    ///
    /// # Errors
    /// Returns [`IpcError::Decode`] for malformed JSON and the dispatch errors.
    pub fn handle_json(&mut self, json: &str) -> Result<String, IpcError> {
        let command: Command =
            serde_json::from_str(json).map_err(|error| IpcError::Decode(error.to_string()))?;
        let event = self.dispatch(command)?;
        serde_json::to_string(&event).map_err(|error| IpcError::Decode(error.to_string()))
    }

    fn snapshot_event(&self) -> Event {
        Event::Snapshot {
            snapshot: self.snapshot(),
        }
    }
}

/// Snaps a requested context to a supported stop.
#[must_use]
pub fn snap_context(tokens: u32, max: u32) -> u32 {
    // A request between two stops rounds *up* to the first that can hold it, so
    // asking for 100k on a machine that offers 32K/128K gets 128K rather than a
    // silent quarter of the request.
    let mut best = Backend::STOPS[0].min(max);
    for stop in Backend::STOPS {
        if stop <= max {
            best = stop;
            if tokens <= stop {
                return stop;
            }
        }
    }
    best
}

/// A human-readable byte count for the warning.
#[must_use]
pub fn size_label(bytes: u64) -> String {
    if bytes >= 1_000_000_000_000 {
        format!("{:.1} TB", bytes as f64 / 1e12)
    } else if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.1} MB", bytes as f64 / 1e6)
    }
}

/// The first-run warning, when a download crosses the threshold.
#[must_use]
pub fn download_warning(bytes: u64) -> Option<String> {
    if bytes < LARGE_DOWNLOAD_BYTES {
        None
    } else {
        Some(format!(
            "{} download; first token needs the weights on disk before it can start",
            size_label(bytes)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_engine::TreeBudget;

    fn backend() -> Backend {
        Backend::new(vec![
            ModelInfo {
                path: "/models/tiny".to_string(),
                name: "tiny".to_string(),
                bytes: 2_000_000_000,
                quant: "4-bit".to_string(),
            },
            ModelInfo {
                path: "/models/huge".to_string(),
                name: "huge".to_string(),
                bytes: 40_000_000_000,
                quant: "8-bit".to_string(),
            },
        ])
    }

    #[test]
    fn commands_and_events_round_trip_as_json() {
        let mut backend = backend();
        let event = backend
            .handle_json(r#"{"command":"set_context","tokens":100000}"#)
            .expect("context");
        let decoded: Event = serde_json::from_str(&event).expect("event");
        let Event::Snapshot { snapshot } = decoded else {
            panic!("expected a snapshot");
        };
        assert_eq!(snapshot.context, 128 * 1024);
        assert_eq!(snapshot.model.as_deref(), Some("tiny"));
        assert_eq!(snapshot.models.len(), 2);
        // Unknown commands are a decode error, never a silent no-op.
        assert!(matches!(
            backend.handle_json(r#"{"command":"explode"}"#),
            Err(IpcError::Decode(_))
        ));
        assert!(matches!(
            backend.handle_json("not json"),
            Err(IpcError::Decode(_))
        ));
    }

    #[test]
    fn the_context_slider_offers_exactly_the_two_stops() {
        assert_eq!(snap_context(0, Backend::STOPS[1]), 32 * 1024);
        assert_eq!(snap_context(31_000, Backend::STOPS[1]), 32 * 1024);
        assert_eq!(snap_context(32 * 1024, Backend::STOPS[1]), 32 * 1024);
        assert_eq!(snap_context(100_000, Backend::STOPS[1]), 128 * 1024);
        assert_eq!(snap_context(1_000_000, Backend::STOPS[1]), 128 * 1024);
        // A machine limited to 32K cannot be talked into 128K.
        assert_eq!(snap_context(128 * 1024, 32 * 1024), 32 * 1024);
    }

    #[test]
    fn a_large_download_raises_the_first_run_warning() {
        assert!(download_warning(19_999_999_999).is_none());
        let warning = download_warning(LARGE_DOWNLOAD_BYTES).expect("warning");
        assert!(warning.contains("20.0 GB"));
        let mut backend = backend();
        let event = backend
            .dispatch(Command::PickModel {
                path: "/models/huge".to_string(),
            })
            .expect("pick");
        match event {
            Event::Warning { bytes, size, .. } => {
                assert_eq!(bytes, 40_000_000_000);
                assert_eq!(size, "40.0 GB");
            }
            other => panic!("expected a warning, got {other:?}"),
        }
        // The small model selects silently.
        let event = backend
            .dispatch(Command::PickModel {
                path: "/models/tiny".to_string(),
            })
            .expect("pick");
        assert!(matches!(event, Event::Snapshot { .. }));
        assert!(matches!(
            backend.dispatch(Command::PickModel {
                path: "/models/missing".to_string()
            }),
            Err(IpcError::Rejected(_))
        ));
        assert_eq!(size_label(1_500_000), "1.5 MB");
        assert_eq!(size_label(2_500_000_000_000), "2.5 TB");
    }

    #[test]
    fn prompt_cancel_and_reasoning_follow_the_session_rules() {
        let mut backend = backend();
        assert!(matches!(
            backend.dispatch(Command::Cancel),
            Err(IpcError::Rejected(_))
        ));
        assert!(matches!(
            backend.dispatch(Command::SendPrompt {
                text: "   ".to_string()
            }),
            Err(IpcError::Rejected(_))
        ));
        backend
            .dispatch(Command::SendPrompt {
                text: "hello".to_string(),
            })
            .expect("send");
        assert!(matches!(
            backend.dispatch(Command::SendPrompt {
                text: "again".to_string()
            }),
            Err(IpcError::Rejected(_))
        ));
        assert!(backend.snapshot().running);
        backend.dispatch(Command::Cancel).expect("cancel");
        let snapshot = backend.snapshot();
        assert!(!snapshot.running);
        assert_eq!(snapshot.chat.len(), 2);
        assert_eq!(snapshot.chat[0].role, "user");
        assert!(backend.reasoning());
        backend.dispatch(Command::ToggleReasoning).expect("toggle");
        assert!(!backend.reasoning());
    }

    #[test]
    fn the_spec_tree_visualizer_places_every_node() {
        let levels = vec![
            vec![(10, -0.1), (11, -0.2)],
            vec![(20, -0.1), (21, -0.3)],
            vec![(30, -0.1)],
        ];
        let mut backend = backend();
        backend
            .dispatch(Command::ShowTree {
                levels: levels.clone(),
                max_nodes: 16,
                max_depth: 3,
            })
            .expect("tree");
        let tree = backend.snapshot().tree.expect("tree");
        assert_eq!(tree.depth, 3);
        assert!(tree.nodes.len() > 3);
        let root = &tree.nodes[0];
        assert_eq!(root.depth, 0);
        assert_eq!(root.parent, None);
        assert_eq!(root.label, "10");
        let child = tree
            .nodes
            .iter()
            .find(|node| node.depth == 1)
            .expect("child");
        assert!(child.label.starts_with("  2"));
        assert!(tree.paths.iter().all(|path| path.len() <= 3));
        // The view is a faithful projection of the engine's tree.
        let expected = Tree::build(&levels, TreeBudget::new(16, 3));
        assert_eq!(tree.nodes.len(), expected.len());
        assert_eq!(tree.paths, expected.paths());
    }

    #[test]
    fn the_snapshot_projects_memory_and_counters() {
        let mut backend = backend();
        backend.set_runtime(ThermalState::Fair, 1.5, 42.0, 23.8);
        backend.cycle(2, 3, 5);
        backend.placement(
            9,
            1,
            KvView {
                gpu: 8,
                ram: 2,
                ssd: 0,
                page_bytes: 4096,
                hit: 0.8,
            },
            1024,
        );
        let snapshot = backend.snapshot();
        assert_eq!(snapshot.thermal, "fair");
        assert_eq!(snapshot.gpu_busy, 1.0, "clamped");
        assert!((snapshot.tps - 42.0).abs() < 1e-4);
        assert_eq!(snapshot.acceptance[1].rate, 0.6);
        assert!((snapshot.experts.hit - 0.9).abs() < 1e-9);
        assert_eq!(snapshot.kv.gpu, 8);
        assert_eq!(snapshot.context_label(), "32K");
        assert!(download_warning(0).is_none());
        assert!(backend.dispatch(Command::Refresh).is_ok());
    }

    impl Snapshot {
        fn context_label(&self) -> String {
            format_context(self.context)
        }
    }
}
