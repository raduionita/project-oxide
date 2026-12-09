//! The TUI's state: everything one frame can read.
//!
//! The state is arranged so a frame touches a bounded amount of it. Transcript
//! rows are wrapped once, on append, and a frame reads only the tail window it
//! is about to draw — so a 20 000-token transcript costs the same per frame as a
//! 200-token one. The metrics histories are fixed-capacity rings for the same
//! reason, and the widgets below hold only counters and already-formatted labels
//! rather than engine state.

use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use oxide_engine::ThermalState;
use oxide_engine::metrics::format_context;

/// Longest display row before a new one starts, in characters.
pub const WRAP: usize = 96;

/// What a transcript row is part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// The user's prompt.
    Prompt,
    /// Model reasoning, collapsible.
    Reasoning,
    /// Visible answer.
    Answer,
    /// A status line (model loaded, cancelled, error).
    Event,
}

impl RowKind {
    /// Stable name, used by snapshots.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::Reasoning => "reasoning",
            Self::Answer => "answer",
            Self::Event => "event",
        }
    }
}

/// One wrapped display row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// Rendered text.
    pub text: String,
    /// What this text belongs to.
    pub kind: RowKind,
}

/// Append-only transcript.
///
/// Insertion wraps at [`WRAP`] characters and never rewrites earlier rows, which
/// is what keeps streaming O(1) per token.
#[derive(Debug, Default)]
pub struct Transcript {
    rows: Vec<Row>,
    tokens: u64,
}

impl Transcript {
    /// Rows currently stored.
    #[must_use]
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Tokens appended.
    #[must_use]
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Appends text for one token.
    pub fn push(&mut self, text: &str, kind: RowKind) {
        self.tokens += 1;
        let text = sanitize(text);
        let Some(last) = self.rows.last_mut() else {
            self.rows.push(Row { text, kind });
            return;
        };
        if last.kind != kind || last.text.chars().count() + text.chars().count() > WRAP {
            self.rows.push(Row { text, kind });
        } else {
            last.text.push_str(&text);
        }
    }

    /// Appends a whole line, always starting a new row.
    pub fn push_line(&mut self, text: &str, kind: RowKind) {
        self.tokens += 1;
        self.rows.push(Row {
            text: sanitize(text),
            kind,
        });
    }

    /// Number of rows that survive collapsing reasoning.
    #[must_use]
    pub fn visible_len(&self, reasoning: bool) -> usize {
        if reasoning {
            self.rows.len()
        } else {
            self.rows
                .iter()
                .filter(|row| row.kind != RowKind::Reasoning)
                .count()
        }
    }

    /// The last `height` visible rows, oldest first, for a viewport that ends
    /// `back` rows before the tail.
    #[must_use]
    pub fn viewport(&self, reasoning: bool, height: usize, back: usize) -> Vec<Row> {
        // Walking backwards from the tail costs O(height) and never scans the
        // transcript, which is the property the frame gate measures.
        let mut picked: VecDeque<&Row> = VecDeque::with_capacity(height);
        let mut skipped = 0usize;
        for row in self.rows.iter().rev() {
            if !reasoning && row.kind == RowKind::Reasoning {
                continue;
            }
            if skipped < back {
                skipped += 1;
                continue;
            }
            if picked.len() == height {
                break;
            }
            picked.push_front(row);
        }
        picked.into_iter().cloned().collect()
    }

    /// Drops everything; used when a new model is selected.
    pub fn clear(&mut self) {
        self.rows.clear();
        self.tokens = 0;
    }

    /// Rendered text of all rows, for tests and clipboard export.
    #[must_use]
    pub fn text(&self, reasoning: bool) -> String {
        let mut out = String::new();
        for row in &self.rows {
            if !reasoning && row.kind == RowKind::Reasoning {
                continue;
            }
            out.push_str(&row.text);
            out.push('\n');
        }
        out
    }
}

/// Drops control bytes so a model cannot write escape sequences into the frame.
fn sanitize(text: &str) -> String {
    text.chars()
        .filter(|&c| c == '\n' || !c.is_control())
        .collect()
}

/// A fixed-capacity history of one series.
#[derive(Debug, Clone)]
pub struct Ring {
    data: VecDeque<f32>,
    capacity: usize,
}

impl Ring {
    /// A ring holding at most `capacity` values.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            data: VecDeque::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
        }
    }

    /// Appends a value, dropping the oldest when full.
    pub fn push(&mut self, value: f32) {
        if self.data.len() == self.capacity {
            self.data.pop_front();
        }
        self.data.push_back(value);
    }

    /// Values, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = f32> + '_ {
        self.data.iter().copied()
    }

    /// Number of values held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the history is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Largest value, zero when empty.
    #[must_use]
    pub fn max(&self) -> f32 {
        self.data.iter().copied().fold(0.0, f32::max)
    }

    /// Sparkline data in `0..=100`, scaled to the largest value.
    #[must_use]
    pub fn spark(&self) -> Vec<u64> {
        let max = self.max();
        if max <= 0.0 {
            return self.data.iter().map(|_| 0).collect();
        }
        self.data
            .iter()
            .map(|value| ((value / max) * 100.0).round() as u64)
            .collect()
    }
}

/// Acceptance at one speculative depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AcceptanceRow {
    /// Depth this row counts.
    pub depth: usize,
    /// Drafted tokens verified.
    pub accepted: u64,
    /// Tokens drafted at this depth.
    pub drafted: u64,
}

impl AcceptanceRow {
    /// Acceptance rate, `0.0` when nothing was drafted.
    #[must_use]
    pub fn rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Where KV pages live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvTiers {
    /// Pages in GPU memory.
    pub gpu: usize,
    /// Pages in host RAM.
    pub ram: usize,
    /// Pages spilled to SSD.
    pub ssd: usize,
    /// Bytes per page.
    pub page_bytes: u64,
}

impl KvTiers {
    /// Total pages across tiers.
    #[must_use]
    pub fn total(&self) -> usize {
        self.gpu + self.ram + self.ssd
    }

    /// Bytes in one tier.
    #[must_use]
    pub fn bytes(&self, pages: usize) -> u64 {
        pages as u64 * self.page_bytes
    }

    /// Share of pages served from GPU memory, `0.0` when empty.
    #[must_use]
    pub fn hit(&self) -> f64 {
        if self.total() == 0 {
            0.0
        } else {
            self.gpu as f64 / self.total() as f64
        }
    }
}

/// Everything the metric panes read.
#[derive(Debug)]
pub struct Metrics {
    /// Latest decode throughput.
    pub tps: f32,
    /// Time since the previous token.
    pub itl_ms: f32,
    /// Throughput history for the sparkline.
    pub tps_history: Ring,
    /// Inter-token latency history for the sparkline.
    pub itl_history: Ring,
    /// Acceptance by depth, indexed by depth.
    pub acceptance: Vec<AcceptanceRow>,
    /// Expert lookups that hit a resident slot.
    pub hot: u64,
    /// Expert lookups that had to read from SSD.
    pub cold: u64,
    /// SSD bytes read per generated token.
    pub ssd_bytes_per_token: u64,
    /// Longest recent stall, milliseconds.
    pub stall_ms: f32,
    /// GPU busy fraction, `0.0..=1.0`.
    pub gpu_busy: f32,
    /// Thermal state from the governor.
    pub thermal: ThermalState,
    /// KV page placement.
    pub kv: KvTiers,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            tps: 0.0,
            itl_ms: 0.0,
            tps_history: Ring::new(60),
            itl_history: Ring::new(60),
            acceptance: (0..=oxide_engine::spec::MAX_DEPTH)
                .map(|depth| AcceptanceRow {
                    depth,
                    ..AcceptanceRow::default()
                })
                .collect(),
            hot: 0,
            cold: 0,
            ssd_bytes_per_token: 0,
            stall_ms: 0.0,
            gpu_busy: 0.0,
            thermal: ThermalState::Nominal,
            kv: KvTiers::default(),
        }
    }
}

impl Metrics {
    /// Records one accepted token.
    pub fn token(&mut self, itl_ms: f32) {
        self.itl_ms = itl_ms;
        self.itl_history.push(itl_ms);
        if itl_ms > 0.0 {
            let tps = 1000.0 / itl_ms;
            self.tps = tps;
            self.tps_history.push(tps);
        }
    }

    /// Records one speculative cycle at `depth`.
    pub fn cycle(&mut self, depth: usize, accepted: u64, drafted: u64) {
        if let Some(row) = self.acceptance.get_mut(depth) {
            row.accepted += accepted;
            row.drafted += drafted;
        }
    }

    /// Records expert lookups.
    pub fn experts(&mut self, hot: u64, cold: u64) {
        self.hot += hot;
        self.cold += cold;
    }

    /// Expert cache hit rate, `0.0` when no lookup happened.
    #[must_use]
    pub fn expert_hit(&self) -> f64 {
        let total = self.hot + self.cold;
        if total == 0 {
            0.0
        } else {
            self.hot as f64 / total as f64
        }
    }

    /// Best acceptance depth, if anything was drafted.
    #[must_use]
    pub fn best_depth(&self) -> Option<AcceptanceRow> {
        self.acceptance
            .iter()
            .filter(|row| row.drafted > 0)
            .max_by(|a, b| a.rate().total_cmp(&b.rate()).then(b.depth.cmp(&a.depth)))
            .copied()
    }
}

/// Model list and cursor.
#[derive(Debug, Clone, Default)]
pub struct ModelPicker {
    models: Vec<String>,
    selected: usize,
}

impl ModelPicker {
    /// A picker over `models`.
    #[must_use]
    pub fn new(models: Vec<String>) -> Self {
        Self {
            models,
            selected: 0,
        }
    }

    /// The list.
    #[must_use]
    pub fn models(&self) -> &[String] {
        &self.models
    }

    /// The selected model, if any.
    #[must_use]
    pub fn current(&self) -> Option<&str> {
        self.models.get(self.selected).map(String::as_str)
    }

    /// Index of the selected model.
    #[must_use]
    pub fn index(&self) -> usize {
        self.selected
    }

    /// Selects the next model, wrapping.
    pub fn select_next(&mut self) -> Option<&str> {
        if self.models.is_empty() {
            return None;
        }
        self.selected = (self.selected + 1) % self.models.len();
        self.current()
    }

    /// Selects the previous model, wrapping.
    pub fn select_previous(&mut self) -> Option<&str> {
        if self.models.is_empty() {
            return None;
        }
        self.selected = (self.selected + self.models.len() - 1) % self.models.len();
        self.current()
    }

    /// Adds a model and selects it.
    pub fn add(&mut self, model: impl Into<String>) {
        self.models.push(model.into());
        self.selected = self.models.len() - 1;
    }
}

/// A prompt being edited.
#[derive(Debug, Clone, Default)]
pub struct PromptEditor {
    text: String,
}

impl PromptEditor {
    /// The current text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether the editor is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Appends a character.
    pub fn insert(&mut self, c: char) {
        self.text.push(c);
    }

    /// Appends a string.
    pub fn insert_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Removes the last character.
    pub fn backspace(&mut self) {
        self.text.pop();
    }

    /// Takes the text, leaving the editor empty.
    pub fn take(&mut self) -> String {
        std::mem::take(&mut self.text)
    }

    /// Clears the editor.
    pub fn clear(&mut self) {
        self.text.clear();
    }
}

/// The context-length slider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextSlider {
    /// Smallest selectable context.
    pub min: u32,
    /// Largest selectable context.
    pub max: u32,
    /// Step between stops.
    pub step: u32,
    /// Current value.
    pub value: u32,
}

impl ContextSlider {
    /// A slider with explicit bounds; the value starts at `min`.
    #[must_use]
    pub fn new(min: u32, max: u32, step: u32) -> Self {
        let step = step.max(1);
        Self {
            min,
            max: max.max(min),
            step,
            value: min,
        }
    }

    /// The default 4K–128K slider.
    #[must_use]
    pub fn default_range() -> Self {
        Self::new(4096, 131_072, 4096)
    }

    /// The two documented stops.
    pub const SHORT: u32 = 32 * 1024;
    /// The large-context stop.
    pub const LONG: u32 = 128 * 1024;

    /// Sets a value, clamped and snapped to the step from `min`.
    pub fn set(&mut self, value: u32) {
        let clamped = value.clamp(self.min, self.max);
        let offset = clamped - self.min;
        let snapped = self.min + (offset / self.step) * self.step;
        self.value = snapped.min(self.max);
    }

    /// Moves one step up.
    pub fn increase(&mut self) {
        self.set(self.value.saturating_add(self.step));
    }

    /// Moves one step down.
    pub fn decrease(&mut self) {
        self.set(self.value.saturating_sub(self.step));
    }

    /// The value as a display label.
    #[must_use]
    pub fn label(&self) -> String {
        format_context(self.value)
    }

    /// Position in `0..=1`, for the gauge.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        if self.max == self.min {
            0.0
        } else {
            f64::from(self.value - self.min) / f64::from(self.max - self.min)
        }
    }
}

/// What a key press asked the app to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Nothing beyond a redraw.
    None,
    /// Submit the prompt.
    Submit(String),
    /// Cancel the running generation.
    Cancel,
    /// Quit.
    Quit,
}

/// Everything the frame renders.
#[derive(Debug)]
pub struct AppState {
    /// Conversation.
    pub transcript: Transcript,
    /// Metrics.
    pub metrics: Metrics,
    /// Memory snapshot, when a model plan is loaded.
    pub memory: Option<oxide_engine::MemorySnapshot>,
    /// Model list and cursor.
    pub model: ModelPicker,
    /// Prompt editor.
    pub prompt: PromptEditor,
    /// Context slider.
    pub context: ContextSlider,
    /// Whether reasoning rows are shown.
    pub reasoning: bool,
    /// Rows scrolled back from the tail; zero follows.
    pub scroll_back: usize,
    /// Whether a generation is in flight.
    pub running: bool,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            transcript: Transcript::default(),
            metrics: Metrics::default(),
            memory: None,
            model: ModelPicker::default(),
            prompt: PromptEditor::default(),
            context: ContextSlider::default_range(),
            reasoning: true,
            scroll_back: 0,
            running: false,
        }
    }
}

impl AppState {
    /// A state over a model list.
    #[must_use]
    pub fn new(models: Vec<String>) -> Self {
        Self {
            model: ModelPicker::new(models),
            ..Self::default()
        }
    }

    /// Appends a token to the answer.
    pub fn push_answer(&mut self, text: &str) {
        self.transcript.push(text, RowKind::Answer);
    }

    /// Appends a token to the reasoning pane.
    pub fn push_reasoning(&mut self, text: &str) {
        self.transcript.push(text, RowKind::Reasoning);
    }

    /// Toggles reasoning visibility.
    pub fn toggle_reasoning(&mut self) {
        self.reasoning = !self.reasoning;
    }

    /// Scrolls up by `rows`.
    pub fn scroll_up(&mut self, rows: usize) {
        self.scroll_back = self.scroll_back.saturating_add(rows);
    }

    /// Scrolls down; reaching the tail resumes following.
    pub fn scroll_down(&mut self, rows: usize) {
        self.scroll_back = self.scroll_back.saturating_sub(rows);
    }

    /// Follows the tail again.
    pub fn follow(&mut self) {
        self.scroll_back = 0;
    }

    /// Handles a key press.
    pub fn key(&mut self, key: KeyEvent) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c') if ctrl => Action::Cancel,
            KeyCode::Char('q') if ctrl => Action::Quit,
            KeyCode::Esc => Action::Cancel,
            KeyCode::Enter => {
                if self.prompt.is_empty() {
                    Action::None
                } else {
                    Action::Submit(self.prompt.take())
                }
            }
            KeyCode::Backspace => {
                self.prompt.backspace();
                Action::None
            }
            KeyCode::Char('r') if ctrl => {
                self.toggle_reasoning();
                Action::None
            }
            KeyCode::Char('n') if ctrl => {
                self.model.select_next();
                Action::None
            }
            KeyCode::Char('p') if ctrl => {
                self.model.select_previous();
                Action::None
            }
            KeyCode::PageUp => {
                self.scroll_up(10);
                Action::None
            }
            KeyCode::PageDown => {
                self.scroll_down(10);
                Action::None
            }
            KeyCode::Char(c) if !ctrl => {
                self.prompt.insert(c);
                Action::None
            }
            _ => Action::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_wrap_and_never_rewrite_history() {
        let mut transcript = Transcript::default();
        for _ in 0..100 {
            transcript.push("word ", RowKind::Answer);
        }
        assert!(transcript.rows().len() > 1);
        assert!(
            transcript
                .rows()
                .iter()
                .all(|row| row.text.chars().count() <= WRAP)
        );
        let before = transcript.rows()[0].clone();
        transcript.push("more", RowKind::Answer);
        assert_eq!(transcript.rows()[0], before);
        assert_eq!(transcript.tokens(), 101);
    }

    #[test]
    fn the_viewport_is_the_tail_and_collapsing_skips_reasoning() {
        let mut transcript = Transcript::default();
        for index in 0..50u32 {
            transcript.push_line(&format!("reason {index}"), RowKind::Reasoning);
            transcript.push_line(&format!("answer {index}"), RowKind::Answer);
        }
        let tail = transcript.viewport(true, 4, 0);
        assert_eq!(tail.len(), 4);
        assert_eq!(tail.last().expect("row").text, "answer 49");
        let collapsed = transcript.viewport(false, 4, 0);
        assert!(collapsed.iter().all(|row| row.kind != RowKind::Reasoning));
        assert_eq!(collapsed.last().expect("row").text, "answer 49");
        // Scrolling back moves the window, and never past the start.
        let back = transcript.viewport(true, 4, 6);
        assert_ne!(back.last().expect("row").text, "answer 49");
        assert!(transcript.viewport(true, 1000, 10_000).len() <= transcript.visible_len(true));
    }

    #[test]
    fn the_context_slider_snaps_and_reaches_both_stops() {
        let mut slider = ContextSlider::default_range();
        assert_eq!(slider.value, 4096);
        slider.set(ContextSlider::SHORT);
        assert_eq!(slider.value, 32 * 1024);
        assert_eq!(slider.label(), "32K");
        slider.set(ContextSlider::LONG);
        assert_eq!(slider.label(), "128K");
        slider.set(u32::MAX);
        assert_eq!(slider.value, slider.max);
        slider.set(0);
        assert_eq!(slider.value, slider.min);
        let mut slider = ContextSlider::default_range();
        slider.set(40_000);
        assert_eq!(slider.value, 36_864, "snapped down to the step");
        assert!((slider.fraction() - (36_864.0 - 4096.0) / (131_072.0 - 4096.0)).abs() < 1e-9);
        assert_eq!(
            ContextSlider::new(2048, 2048, 4096).fraction(),
            0.0,
            "a degenerate slider must not divide by zero"
        );
        slider.increase();
        assert_eq!(slider.value, 40_960);
        slider.decrease();
        assert_eq!(slider.value, 36_864);
        assert_eq!(ContextSlider::new(0, 0, 0).step, 1);
    }

    #[test]
    fn the_picker_wraps_and_the_editor_round_trips() {
        let mut picker = ModelPicker::new(vec!["a".to_string(), "b".to_string()]);
        assert_eq!(picker.current(), Some("a"));
        assert_eq!(picker.select_next(), Some("b"));
        assert_eq!(picker.select_next(), Some("a"));
        assert_eq!(picker.select_previous(), Some("b"));
        let mut empty = ModelPicker::default();
        assert!(empty.select_next().is_none());
        assert!(empty.select_previous().is_none());
        empty.add("c");
        assert_eq!(empty.current(), Some("c"));

        let mut editor = PromptEditor::default();
        assert!(editor.is_empty());
        editor.insert_str("hello");
        editor.insert('!');
        editor.backspace();
        assert_eq!(editor.text(), "hello");
        assert_eq!(editor.take(), "hello");
        assert!(editor.is_empty());
        editor.insert_str("x");
        editor.clear();
        assert!(editor.is_empty());
    }

    #[test]
    fn metrics_rates_are_derived_not_stored() {
        let mut metrics = Metrics::default();
        metrics.token(20.0);
        assert!((metrics.tps - 50.0).abs() < 1e-4);
        assert_eq!(metrics.itl_history.len(), 1);
        metrics.cycle(3, 2, 4);
        metrics.cycle(3, 1, 4);
        assert_eq!(metrics.acceptance[3].rate(), 3.0 / 8.0);
        assert_eq!(metrics.best_depth().expect("best").depth, 3);
        metrics.experts(8, 2);
        assert!((metrics.expert_hit() - 0.8).abs() < 1e-9);
        assert_eq!(Metrics::default().expert_hit(), 0.0);
        assert!(Metrics::default().best_depth().is_none());
        metrics.cycle(usize::MAX, 1, 1);
    }

    #[test]
    fn kv_tiers_report_placement() {
        let tiers = KvTiers {
            gpu: 6,
            ram: 2,
            ssd: 2,
            page_bytes: 1024,
        };
        assert_eq!(tiers.total(), 10);
        assert_eq!(tiers.bytes(tiers.ssd), 2048);
        assert!((tiers.hit() - 0.6).abs() < 1e-9);
        assert_eq!(KvTiers::default().hit(), 0.0);
    }

    #[test]
    fn keys_drive_the_editor_and_only_submit_visible_text() {
        let mut state = AppState::new(vec!["tiny".to_string()]);
        assert_eq!(state.key(KeyEvent::from(KeyCode::Enter)), Action::None);
        for c in "hi".chars() {
            state.key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
        assert_eq!(state.prompt.text(), "hi");
        assert_eq!(
            state.key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL)),
            Action::None
        );
        assert!(!state.reasoning);
        state.key(KeyEvent::from(KeyCode::PageUp));
        assert_eq!(state.scroll_back, 10);
        state.key(KeyEvent::from(KeyCode::PageDown));
        assert_eq!(state.scroll_back, 0);
        assert_eq!(
            state.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Action::Cancel
        );
        assert_eq!(
            state.key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL)),
            Action::Quit
        );
        assert_eq!(
            state.key(KeyEvent::from(KeyCode::Enter)),
            Action::Submit("hi".to_string())
        );
        assert!(state.prompt.is_empty());
        assert_eq!(state.key(KeyEvent::from(KeyCode::Esc)), Action::Cancel);
    }

    #[test]
    fn control_bytes_are_stripped_from_the_transcript() {
        let mut transcript = Transcript::default();
        transcript.push("\u{1b}[31mred", RowKind::Answer);
        assert_eq!(transcript.rows()[0].text, "[31mred");
        assert_eq!(transcript.rows()[0].kind.as_str(), "answer");
    }

    #[test]
    fn rings_hold_their_capacity_and_scale_to_the_maximum() {
        let mut ring = Ring::new(4);
        for value in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            ring.push(value);
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.iter().collect::<Vec<_>>(), vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(ring.max(), 6.0);
        assert_eq!(ring.spark(), vec![50, 67, 83, 100]);
        assert_eq!(Ring::new(2).spark(), Vec::<u64>::new());
        assert!(Ring::new(2).is_empty());
        let mut zero = Ring::new(2);
        zero.push(0.0);
        assert_eq!(zero.spark(), vec![0]);
        assert_eq!(Ring::new(0).len(), 0);
    }
}
