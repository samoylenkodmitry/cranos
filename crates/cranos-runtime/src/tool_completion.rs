#![forbid(unsafe_code)]
//! Authoritative once-only tool completion events, bounded result-handle storage,
//! and turn-level tool dispatch/continuation decisions.
//!
//! Decouples tool side effects and UI events from model tokenization and context-window
//! continuation so both local chat and HTTP tool execution deliver each invocation's effects
//! exactly once without silent eviction, replay, or silent output truncation.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

static NEXT_INVOCATION_ID: AtomicU64 = AtomicU64::new(1);

/// Default maximum number of stored oversized tool results in the ring.
pub const DEFAULT_MAX_STORED_RESULTS: usize = 16;
/// Default byte budget for retained oversized tool outputs (1 MiB covers all CranOS tools).
pub const DEFAULT_MAX_STORE_BYTES: usize = 1024 * 1024;
/// Maximum number of undelivered UI effect events (plus reserved in-flight invocations).
pub const MAX_PENDING_EVENTS: usize = 64;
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

/// Errors returned by [`ToolCompletionHub`] when reserving or committing an invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubError {
    /// Undelivered completion events plus in-flight reservations reached [`MAX_PENDING_EVENTS`].
    EventQueueFull,
    /// Ticket does not correspond to an active outstanding invocation on this hub.
    UnknownInvocation,
}

/// Linear, non-`Clone` capability ticket proving an invocation has reserved capacity on a
/// [`ToolCompletionHub`] and can commit or cancel its effects at most once.
#[derive(Debug, PartialEq, Eq)]
pub struct InvocationTicket {
    id: u64,
}

impl InvocationTicket {
    /// Returns the unique monotonic invocation ID owned by this ticket.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Authoritative completion event keyed by monotonic `invocation_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCompletionEvent {
    /// Unique monotonic invocation identifier allocated when execution began.
    pub invocation_id: u64,
    /// Resolved tool name that produced these effects.
    pub tool_name: String,
    /// Ordered desktop/UI effects to apply once.
    pub effects: Vec<ToolUiEffect>,
}

/// Borrowed UTF-8 character slice returned by [`ToolResultStore::read_slice_ref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultSliceRef<'a> {
    /// Stored result handle ID.
    pub id: u64,
    /// Tool name that produced the result.
    pub tool_name: &'a str,
    /// Total character count of the original unclipped tool output.
    pub original_chars: usize,
    /// Total character count actually retained in the store (`<= original_chars`).
    pub total_chars: usize,
    /// True when the single tool output alone exceeded the store's hard byte cap.
    pub truncated: bool,
    /// Starting character offset of `text`.
    pub offset: usize,
    /// Character count returned in `text`.
    pub returned_chars: usize,
    /// True when more retained characters remain beyond `offset + returned_chars`.
    pub has_more: bool,
    /// Sliced UTF-8 text.
    pub text: &'a str,
}

impl ResultSliceRef<'_> {
    /// Converts this borrowed slice into an owned [`ResultSlice`].
    pub fn to_owned(&self) -> ResultSlice {
        ResultSlice {
            id: self.id,
            tool_name: String::from(self.tool_name),
            original_chars: self.original_chars,
            total_chars: self.total_chars,
            truncated: self.truncated,
            offset: self.offset,
            returned_chars: self.returned_chars,
            has_more: self.has_more,
            text: String::from(self.text),
        }
    }
}

/// One UTF-8-safe character slice read back from [`ToolResultStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultSlice {
    /// Stored result handle ID.
    pub id: u64,
    /// Tool name that produced the result.
    pub tool_name: String,
    /// Total character count of the original unclipped tool output.
    pub original_chars: usize,
    /// Total character count actually retained in the store (`<= original_chars`).
    pub total_chars: usize,
    /// True when the single tool output alone exceeded the store's hard byte cap.
    pub truncated: bool,
    /// Starting character offset of `text`.
    pub offset: usize,
    /// Character count returned in `text`.
    pub returned_chars: usize,
    /// True when more retained characters remain beyond `offset + returned_chars`.
    pub has_more: bool,
    /// Sliced UTF-8 text.
    pub text: String,
}

struct StoredResult {
    id: u64,
    tool_name: String,
    text: Box<str>,
    original_chars: usize,
    stored_chars: usize,
    truncated: bool,
}

/// Bounded ring holding full tool outputs keyed by monotonic handle ID so oversized tool results
/// can be retrieved in slices without re-executing the tool.
///
/// Each entry is stored as an exact-capacity `Box<str>` so oversized temporary strings never
/// retain extra heap capacity after trimming. Any output exceeding `max_bytes` is explicitly
/// marked `truncated` in both the receipt and [`ResultSlice`].
pub struct ToolResultStore {
    next_id: u64,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    entries: VecDeque<StoredResult>,
}

impl Default for ToolResultStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolResultStore {
    /// Creates an empty result store with default entry and byte budgets.
    pub const fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_STORED_RESULTS, DEFAULT_MAX_STORE_BYTES)
    }

    /// Creates an empty result store with explicit entry and byte limits.
    pub const fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            next_id: 0,
            max_entries,
            max_bytes,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Stores `full_text` in an exact-capacity `Box<str>`, evicting oldest prior results as
    /// needed to honor `max_entries` and `max_bytes`, writes the compact receipt into
    /// `receipt_out` without extra intermediate formatting allocations, and returns `handle_id`.
    pub fn store_into(
        &mut self,
        tool_name: &str,
        full_text: String,
        receipt_out: &mut String,
    ) -> u64 {
        let original_chars = full_text.chars().count();
        let (stored, stored_chars, truncated): (Box<str>, usize, bool) =
            if full_text.len() > self.max_bytes {
                let mut end = self.max_bytes;
                while end > 0 && !full_text.is_char_boundary(end) {
                    end -= 1;
                }
                let prefix = &full_text[..end];
                let boxed = Box::<str>::from(prefix);
                let chars = boxed.chars().count();
                drop(full_text);
                (boxed, chars, true)
            } else {
                let boxed = full_text.into_boxed_str();
                (boxed, original_chars, false)
            };

        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries.max(1)
                || self.total_bytes.saturating_add(stored.len()) > self.max_bytes)
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.text.len());
            }
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        self.total_bytes = self.total_bytes.saturating_add(stored.len());
        self.entries.push_back(StoredResult {
            id,
            tool_name: String::from(tool_name),
            text: stored,
            original_chars,
            stored_chars,
            truncated,
        });
        write_compact_receipt_into(
            id,
            tool_name,
            stored_chars,
            original_chars,
            truncated,
            self.max_bytes,
            receipt_out,
        );
        id
    }

    /// Stores `full_text` in an exact-capacity `Box<str>`, evicting oldest prior results as
    /// needed to honor `max_entries` and `max_bytes`, and returns `(handle_id, compact_receipt)`.
    pub fn store(&mut self, tool_name: &str, full_text: String) -> (u64, String) {
        let mut receipt = String::new();
        let id = self.store_into(tool_name, full_text, &mut receipt);
        (id, receipt)
    }

    /// Reads a borrowed UTF-8 character slice from stored result `id` without allocating.
    pub fn read_slice_ref(
        &self,
        id: u64,
        offset: usize,
        limit: usize,
    ) -> Result<ResultSliceRef<'_>, &'static str> {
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
        if offset >= entry.stored_chars {
            return Ok(ResultSliceRef {
                id: entry.id,
                tool_name: entry.tool_name.as_str(),
                original_chars: entry.original_chars,
                total_chars: entry.stored_chars,
                truncated: entry.truncated,
                offset: entry.stored_chars,
                returned_chars: 0,
                has_more: false,
                text: "",
            });
        }
        // Pure-ASCII stored text has exact 1:1 char/byte correspondence, enabling O(1) slicing.
        let (text, actual_chars) = if entry.stored_chars == entry.text.len() {
            let end_byte = offset.saturating_add(eff_limit).min(entry.text.len());
            (&entry.text[offset..end_byte], end_byte - offset)
        } else {
            let mut iter = entry.text.char_indices().skip(offset);
            let start_byte = iter.next().map_or(entry.text.len(), |(b, _)| b);
            let end_byte = iter
                .nth(eff_limit.saturating_sub(1))
                .map_or(entry.text.len(), |(b, _)| b);
            let slice = &entry.text[start_byte..end_byte];
            let chars = slice.chars().count();
            (slice, chars)
        };
        let has_more = offset.saturating_add(actual_chars) < entry.stored_chars;
        Ok(ResultSliceRef {
            id: entry.id,
            tool_name: entry.tool_name.as_str(),
            original_chars: entry.original_chars,
            total_chars: entry.stored_chars,
            truncated: entry.truncated,
            offset,
            returned_chars: actual_chars,
            has_more,
            text,
        })
    }

    /// Reads a bounded UTF-8 character slice from stored result `id`.
    pub fn read_slice(
        &self,
        id: u64,
        offset: usize,
        limit: usize,
    ) -> Result<ResultSlice, &'static str> {
        self.read_slice_ref(id, offset, limit)
            .map(|slice| slice.to_owned())
    }

    /// Total UTF-8 bytes currently retained across all stored entries.
    pub fn retained_bytes(&self) -> usize {
        self.total_bytes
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

/// Formats the compact continuation receipt directly into `out`, reusing existing capacity.
pub fn write_compact_receipt_into(
    id: u64,
    tool_name: &str,
    stored_chars: usize,
    original_chars: usize,
    truncated: bool,
    max_bytes: usize,
    out: &mut String,
) {
    use crate::notices::push_u64_dec;
    out.clear();
    out.reserve(144 + tool_name.len());
    out.push_str("[result #");
    push_u64_dec(out, id);
    out.push_str(" from ");
    out.push_str(tool_name);
    out.push_str(" stored (");
    push_u64_dec(out, stored_chars as u64);
    if truncated {
        out.push('/');
        push_u64_dec(out, original_chars as u64);
        out.push_str(" chars, truncated to ");
        push_u64_dec(out, max_bytes as u64);
        out.push_str("B cap); call tool_result({\"id\":");
        push_u64_dec(out, id);
        out.push_str(",\"offset\":0,\"limit\":");
        push_u64_dec(out, DEFAULT_SLICE_LIMIT as u64);
        out.push_str("}) to inspect stored prefix without rerunning]");
    } else {
        out.push_str(" chars, complete); call tool_result({\"id\":");
        push_u64_dec(out, id);
        out.push_str(",\"offset\":0,\"limit\":");
        push_u64_dec(out, DEFAULT_SLICE_LIMIT as u64);
        out.push_str("}) to inspect without rerunning]");
    }
}

/// Formats the compact continuation receipt pointing the model at `tool_result`.
pub fn compact_receipt(
    id: u64,
    tool_name: &str,
    stored_chars: usize,
    original_chars: usize,
    truncated: bool,
    max_bytes: usize,
) -> String {
    let mut out = String::new();
    write_compact_receipt_into(
        id,
        tool_name,
        stored_chars,
        original_chars,
        truncated,
        max_bytes,
        &mut out,
    );
    out
}

/// How an executed tool result should continue in the active model turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuationAction {
    /// The full tool result fits inside remaining KV context with reply reserve.
    FeedFull,
    /// The full result exceeded context; output was stored under `handle_id` and the compact
    /// `receipt` fits so the turn continues without rerunning the tool.
    FeedReceipt { handle_id: u64, receipt: String },
    /// Even the compact receipt exceeded remaining context; output was stored under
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

/// Shared registry owning monotonic invocation tickets, once-only non-evicting desktop effect
/// delivery, and bounded oversized-result storage.
pub struct ToolCompletionHub {
    outstanding: [u64; MAX_PENDING_EVENTS],
    outstanding_len: usize,
    pending_events: VecDeque<ToolCompletionEvent>,
    results: ToolResultStore,
}

impl Default for ToolCompletionHub {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCompletionHub {
    /// Creates an empty tool completion hub.
    pub const fn new() -> Self {
        Self {
            outstanding: [0; MAX_PENDING_EVENTS],
            outstanding_len: 0,
            pending_events: VecDeque::new(),
            results: ToolResultStore::new(),
        }
    }

    /// Reserves an invocation slot before executing a tool so committed UI effects can never be
    /// silently evicted. Returns [`HubError::EventQueueFull`] if `MAX_PENDING_EVENTS` slots are
    /// already occupied by undelivered events plus active in-flight invocations.
    pub fn try_begin_invocation(&mut self) -> Result<InvocationTicket, HubError> {
        if self
            .pending_events
            .len()
            .saturating_add(self.outstanding_len)
            >= MAX_PENDING_EVENTS
        {
            return Err(HubError::EventQueueFull);
        }
        let id = NEXT_INVOCATION_ID.fetch_add(1, Ordering::Relaxed);
        self.outstanding[self.outstanding_len] = id;
        self.outstanding_len += 1;
        Ok(InvocationTicket { id })
    }

    fn take_outstanding(&mut self, id: u64) -> bool {
        let Some(pos) = self.outstanding[..self.outstanding_len]
            .iter()
            .position(|&x| x == id)
        else {
            return false;
        };
        self.outstanding_len -= 1;
        self.outstanding[pos] = self.outstanding[self.outstanding_len];
        true
    }

    /// Consumes `ticket` and commits its UI effects exactly once.
    ///
    /// Never evicts an undelivered event (capacity was reserved by [`Self::try_begin_invocation`])
    /// and never accepts an unknown, cancelled, or already-committed ticket.
    pub fn commit(
        &mut self,
        ticket: InvocationTicket,
        tool_name: &str,
        effects: Vec<ToolUiEffect>,
    ) -> Result<(), HubError> {
        if !self.take_outstanding(ticket.id) {
            return Err(HubError::UnknownInvocation);
        }
        if !effects.is_empty() {
            self.pending_events.push_back(ToolCompletionEvent {
                invocation_id: ticket.id,
                tool_name: String::from(tool_name),
                effects,
            });
        }
        Ok(())
    }

    /// Cancels an uncommitted invocation, releasing its reserved slot and emitting zero events.
    pub fn cancel_invocation(&mut self, ticket: InvocationTicket) -> bool {
        self.take_outstanding(ticket.id)
    }

    /// Delivers all committed UI effect events in order into `on_event` without extra `Vec` allocation.
    pub fn drain_events_with(&mut self, mut on_event: impl FnMut(ToolCompletionEvent)) {
        while let Some(ev) = self.pending_events.pop_front() {
            on_event(ev);
        }
    }

    /// Drains all committed UI effect events into `out`, reusing `out`'s existing vector allocation.
    pub fn drain_events_into(&mut self, out: &mut Vec<ToolCompletionEvent>) {
        out.clear();
        out.extend(self.pending_events.drain(..));
    }

    /// Drains all committed UI effect events for the desktop loop to consume once.
    pub fn drain_events(&mut self) -> Vec<ToolCompletionEvent> {
        let mut out = Vec::with_capacity(self.pending_events.len());
        self.drain_events_into(&mut out);
        out
    }

    /// Number of undelivered effect events currently queued.
    pub fn pending_count(&self) -> usize {
        self.pending_events.len()
    }

    /// Number of active uncommitted invocations currently holding reservations.
    pub fn outstanding_count(&self) -> usize {
        self.outstanding_len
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

/// Result of running a tool executor inside [`dispatch_turn_tool`].
#[derive(Debug, PartialEq, Eq)]
pub enum DispatchedTool<P, C> {
    /// Tool started an asynchronous job whose completion will later consume the ticket.
    PendingAsync(P),
    /// Tool completed synchronously with outcome `C`.
    Completed(C),
}

/// Outcome of turn-level tool dispatch after enforcing hop limits and hub capacity.
#[derive(Debug, PartialEq, Eq)]
pub enum TurnDispatchOutcome<T, P, C> {
    /// Rejected before execution because `tool_calls >= max_tool_hops`.
    RejectedHopLimit,
    /// Rejected before execution because undelivered effects reached [`MAX_PENDING_EVENTS`].
    RejectedQueueFull,
    /// Async job queued while retaining its reserved ticket `T`.
    PendingAsync { ticket: T, pending: P },
    /// Tool executed synchronously and returned `completed` alongside its reserved ticket `T`.
    Completed { ticket: T, completed: C },
}

/// Authoritative turn-level tool dispatch gate shared by `LlmSession` and host tests.
///
/// Enforces the per-turn tool hop limit and completion-hub queue reservation *before* invoking
/// `execute`, guaranteeing rejected calls never execute, never mutate `tool_calls`, and never emit
/// UI effects.
pub fn dispatch_turn_tool<T, P, C, B, E>(
    tool_calls: u32,
    max_tool_hops: u32,
    try_begin: B,
    execute: E,
) -> TurnDispatchOutcome<T, P, C>
where
    B: FnOnce() -> Result<T, HubError>,
    E: FnOnce() -> DispatchedTool<P, C>,
{
    if tool_calls >= max_tool_hops {
        return TurnDispatchOutcome::RejectedHopLimit;
    }
    let Ok(ticket) = try_begin() else {
        return TurnDispatchOutcome::RejectedQueueFull;
    };
    match execute() {
        DispatchedTool::PendingAsync(pending) => {
            TurnDispatchOutcome::PendingAsync { ticket, pending }
        }
        DispatchedTool::Completed(completed) => {
            TurnDispatchOutcome::Completed { ticket, completed }
        }
    }
}

/// Resolution of a speculative verification step that may have encountered a tool-call delimiter.
#[derive(Debug, PartialEq, Eq)]
pub enum SpeculativeToolStep<S> {
    /// Tool call executed or queued asynchronously; return this step result immediately.
    Return(S),
    /// Continue decoding with the resolved next token (sampled from `accepted` when rejected).
    Continue(u32),
}

/// Resolves a speculative verification step (`DFlash2` or `RouteCrack 2.0`) when `hit_tool` is
/// observed at accepted prefix length `accepted`.
///
/// If `dispatch_tool` accepts the tool call (`Some(step)`), returns [`SpeculativeToolStep::Return`].
/// If the tool call is rejected (e.g., hop limit or queue full -> `None`), samples the continuation
/// token from `sample_at_accepted(accepted)` instead of leaving `final_next == 0` or reading a
/// stale/final logits row.
pub fn resolve_speculative_tool_step<C, S, D, F>(
    hit_tool: bool,
    accepted: usize,
    final_next: u32,
    ctx: &mut C,
    dispatch_tool: D,
    sample_at_accepted: F,
) -> SpeculativeToolStep<S>
where
    D: FnOnce(&mut C) -> Option<S>,
    F: FnOnce(&mut C, usize) -> u32,
{
    if !hit_tool {
        return SpeculativeToolStep::Continue(final_next);
    }
    if let Some(step) = dispatch_tool(ctx) {
        SpeculativeToolStep::Return(step)
    } else {
        SpeculativeToolStep::Continue(sample_at_accepted(ctx, accepted))
    }
}
