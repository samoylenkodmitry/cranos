//! Authoritative once-only tool completion events and bounded result-handle storage.
//!
//! Decouples tool side effects and UI events from model tokenization and context-window
//! continuation so both local chat and HTTP tool execution deliver each invocation's effects
//! exactly once, even when a large tool output exceeds remaining KV capacity.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

const MAX_STORED_RESULTS: usize = 16;
const MAX_STORE_BYTES: usize = 256 * 1024;
const MAX_PENDING_EVENTS: usize = 64;
const MAX_RECENT_COMMITTED: usize = 128;
const DEFAULT_SLICE_LIMIT: usize = 1_200;
const MAX_SLICE_LIMIT: usize = 8_192;

/// Typed UI/desktop side effect produced by an executed tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolUiEffect {
    /// Active power profile or thermal telemetry changed.
    PowerChanged,
    /// LoopCD mode label changed.
    LoopCdChanged { label: &'static str },
    /// Desktop accent RGB color changed.
    AccentRgbChanged([u8; 3]),
    /// Session maximum generation tokens changed.
    MaxTokensChanged(usize),
    /// CranScript canvas was drawn (`interactive` indicates live input handling).
    CanvasDirty { interactive: bool },
    /// Open fullscreen Cranpose demo on an optional tab (`gpu` requests RTX rendering).
    OpenDemo { tab: Option<String>, gpu: bool },
    /// Open or focus the live CranScript Compose Apps window.
    OpenComposeApp,
}

/// Authoritative completion event keyed by monotonic `invocation_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCompletionEvent {
    /// Unique monotonic invocation identifier allocated when execution commits.
    pub invocation_id: u64,
    /// Resolved tool name that produced these effects.
    pub tool_name: String,
    /// Ordered desktop/UI effects to apply once.
    pub effects: Vec<ToolUiEffect>,
}

/// One UTF-8-safe character slice read back from [`ToolResultStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultSlice {
    /// Stored result handle ID.
    pub id: u64,
    /// Tool name that produced the result.
    pub tool_name: String,
    /// Total character count of the full stored result.
    pub total_chars: usize,
    /// Starting character offset of `text`.
    pub offset: usize,
    /// Character count returned in `text`.
    pub returned_chars: usize,
    /// True when more characters remain beyond `offset + returned_chars`.
    pub has_more: bool,
    /// Sliced UTF-8 text.
    pub text: String,
}

struct StoredResult {
    id: u64,
    tool_name: String,
    text: String,
    total_chars: usize,
}

/// Bounded ring holding full tool outputs keyed by monotonic handle ID so oversized tool results
/// can be retrieved in slices without re-executing the tool.
#[derive(Default)]
pub struct ToolResultStore {
    next_id: u64,
    total_bytes: usize,
    entries: VecDeque<StoredResult>,
}

impl ToolResultStore {
    /// Creates an empty result store.
    pub const fn new() -> Self {
        Self {
            next_id: 0,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Stores `full_text` (truncated cleanly at a UTF-8 boundary only if a single result alone
    /// exceeds the entire store byte cap) and returns `(handle_id, compact_receipt)`.
    pub fn store(&mut self, tool_name: &str, mut full_text: String) -> (u64, String) {
        if full_text.len() > MAX_STORE_BYTES {
            let mut end = MAX_STORE_BYTES;
            while end > 0 && !full_text.is_char_boundary(end) {
                end -= 1;
            }
            full_text.truncate(end);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_STORED_RESULTS
                || self.total_bytes.saturating_add(full_text.len()) > MAX_STORE_BYTES)
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.text.len());
            }
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        let total_chars = full_text.chars().count();
        self.total_bytes = self.total_bytes.saturating_add(full_text.len());
        self.entries.push_back(StoredResult {
            id,
            tool_name: String::from(tool_name),
            text: full_text,
            total_chars,
        });
        let receipt = compact_receipt(id, tool_name, total_chars);
        (id, receipt)
    }

    /// Reads a bounded UTF-8 character slice from stored result `id`.
    pub fn read_slice(
        &self,
        id: u64,
        offset: usize,
        limit: usize,
    ) -> Result<ResultSlice, &'static str> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.id == id)
            .ok_or("result handle not found or evicted")?;
        let eff_limit = if limit == 0 {
            DEFAULT_SLICE_LIMIT
        } else {
            limit.min(MAX_SLICE_LIMIT)
        };
        if offset >= entry.total_chars {
            return Ok(ResultSlice {
                id: entry.id,
                tool_name: entry.tool_name.clone(),
                total_chars: entry.total_chars,
                offset: entry.total_chars,
                returned_chars: 0,
                has_more: false,
                text: String::new(),
            });
        }
        let mut iter = entry.text.char_indices().skip(offset);
        let start_byte = iter.next().map_or(entry.text.len(), |(b, _)| b);
        let mut count = 1usize;
        let mut end_byte = entry.text.len();
        for (b, _) in iter {
            if count >= eff_limit {
                end_byte = b;
                break;
            }
            count += 1;
        }
        let text = String::from(&entry.text[start_byte..end_byte]);
        let actual_chars = text.chars().count();
        let has_more = offset.saturating_add(actual_chars) < entry.total_chars;
        Ok(ResultSlice {
            id: entry.id,
            tool_name: entry.tool_name.clone(),
            total_chars: entry.total_chars,
            offset,
            returned_chars: actual_chars,
            has_more,
            text,
        })
    }

    /// Number of results currently retained in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no stored results are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Formats the compact continuation receipt pointing the model at `tool_result`.
pub fn compact_receipt(id: u64, tool_name: &str, total_chars: usize) -> String {
    format!(
        "[result #{id} from {tool_name} stored ({total_chars} chars); call tool_result({{\"id\":{id},\"offset\":0,\"limit\":{DEFAULT_SLICE_LIMIT}}}) to inspect without rerunning]"
    )
}

/// How an executed tool result should continue in the active model turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuationAction {
    /// The full tool result fits inside remaining KV context with reply reserve.
    FeedFull,
    /// The full result exceeded context; full output was stored under `handle_id` and the compact
    /// `receipt` fits so the turn continues without rerunning the tool.
    FeedReceipt { handle_id: u64, receipt: String },
    /// Even the compact receipt exceeded remaining context; full output was stored under
    /// `handle_id`, effects/accounting are still committed once, and the turn ends explicitly.
    EndTurnContextFull { handle_id: u64, receipt: String },
}

/// Chooses whether to feed the full tool result, feed a compact handle receipt, or end the turn
/// cleanly when KV capacity is exhausted.
pub fn plan_continuation<F>(
    max_seq_len: usize,
    kv_len: usize,
    full_delta_len: usize,
    store: &mut ToolResultStore,
    tool_name: &str,
    full_text: &str,
    encode_receipt_len: F,
) -> ContinuationAction
where
    F: FnOnce(&str) -> usize,
{
    if crate::continuation_fits(max_seq_len, kv_len, full_delta_len) {
        return ContinuationAction::FeedFull;
    }
    let (handle_id, receipt) = store.store(tool_name, String::from(full_text));
    let receipt_delta_len = encode_receipt_len(&receipt);
    if crate::continuation_fits(max_seq_len, kv_len, receipt_delta_len) {
        ContinuationAction::FeedReceipt { handle_id, receipt }
    } else {
        ContinuationAction::EndTurnContextFull { handle_id, receipt }
    }
}

/// Shared registry owning monotonic invocation IDs, once-only desktop effect delivery, and
/// oversized tool result storage.
#[derive(Default)]
pub struct ToolCompletionHub {
    next_invocation_id: u64,
    recent_committed: VecDeque<u64>,
    pending_events: VecDeque<ToolCompletionEvent>,
    results: ToolResultStore,
}

impl ToolCompletionHub {
    /// Creates an empty tool completion hub.
    pub const fn new() -> Self {
        Self {
            next_invocation_id: 0,
            recent_committed: VecDeque::new(),
            pending_events: VecDeque::new(),
            results: ToolResultStore::new(),
        }
    }

    /// Allocates a fresh monotonic invocation ID before committing effects.
    pub fn allocate_invocation(&mut self) -> u64 {
        self.next_invocation_id = self.next_invocation_id.saturating_add(1);
        self.next_invocation_id
    }

    /// Commits an executed tool invocation's UI effects exactly once.
    ///
    /// Allows out-of-order completion of concurrent async builds while rejecting `0` or any
    /// duplicate commit of an already-committed invocation ID.
    pub fn commit(
        &mut self,
        invocation_id: u64,
        tool_name: &str,
        effects: Vec<ToolUiEffect>,
    ) -> bool {
        if invocation_id == 0 || self.recent_committed.contains(&invocation_id) {
            return false;
        }
        if self.recent_committed.len() >= MAX_RECENT_COMMITTED {
            self.recent_committed.pop_front();
        }
        self.recent_committed.push_back(invocation_id);
        if !effects.is_empty() {
            if self.pending_events.len() >= MAX_PENDING_EVENTS {
                self.pending_events.pop_front();
            }
            self.pending_events.push_back(ToolCompletionEvent {
                invocation_id,
                tool_name: String::from(tool_name),
                effects,
            });
        }
        true
    }

    /// Drains all committed UI effect events for the desktop loop to consume once.
    pub fn drain_events(&mut self) -> Vec<ToolCompletionEvent> {
        self.pending_events.drain(..).collect()
    }

    /// Mutable access to the bounded oversized-result store.
    pub fn results_mut(&mut self) -> &mut ToolResultStore {
        &mut self.results
    }

    /// Read-only access to the bounded oversized-result store.
    pub fn results(&self) -> &ToolResultStore {
        &self.results
    }
}
