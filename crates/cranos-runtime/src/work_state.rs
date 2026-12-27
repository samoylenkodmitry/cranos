#![forbid(unsafe_code)]
//! Explicit three-state unsaved-work tracking and separate logout-hold tracking (#415 point 68).
//!
//! Design invariants:
//! - Absence of a signal never proves `Saved`; an empty participant group, missing report, or
//!   legacy snapshot always resolves to `WorkState::Unknown`.
//! - `WorkState::Saved` requires complete coverage of all current participants with confirmed
//!   durable persistence at each participant's current revision.
//! - Pending writes, cancelled writes, failed flushes, stale save completions for older revisions,
//!   and volatile RAM-only copies can never establish `WorkState::Saved`.
//! - A crash or missing report preserves any earlier `WorkState::Unsaved` warning.
//! - `WorkState::Saved` never authorizes discarding a session by itself; warning and eviction
//!   policies remain separate decisions.
//! - `LogoutHold` (a request to delay logout/shutdown) is tracked separately from document work
//!   state and keeps any guest-supplied reason transient in RAM (never serialized or logged).

use alloc::string::String;
use alloc::vec::Vec;

const MAX_RECYCLED_STRINGS: usize = 16;

/// Whether a document, application, or container is known to hold unsaved work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkState {
    /// Every current participant opted into the contract and confirmed durable persistence at its
    /// current revision.
    Saved,
    /// Default state: empty group, missing report, legacy snapshot, or at least one participant
    /// that does not speak a durable-save contract.
    #[default]
    Unknown,
    /// At least one participant has unconfirmed edits, a pending/cancelled/failed/volatile save,
    /// or exited abnormally while holding unsaved state.
    Unsaved,
}

impl WorkState {
    /// Joins two states in the three-state lattice (`Unsaved` dominates, `Unknown` prevents `Saved`).
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unsaved, _) | (_, Self::Unsaved) => Self::Unsaved,
            (Self::Saved, Self::Saved) => Self::Saved,
            _ => Self::Unknown,
        }
    }

    /// Combines all participant states. An empty set resolves to [`Self::Unknown`].
    pub fn combine(states: impl IntoIterator<Item = Self>) -> Self {
        let mut iter = states.into_iter();
        let Some(first) = iter.next() else {
            return Self::Unknown;
        };
        iter.fold(first, Self::join)
    }

    /// Stable wire/API label (`"saved"`, `"unknown"`, or `"unsaved"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Saved => "saved",
            Self::Unknown => "unknown",
            Self::Unsaved => "unsaved",
        }
    }

    /// Whether a lost-copy notice may omit the "unsaved text is gone" warning.
    pub const fn may_skip_unsaved_warning(self) -> bool {
        matches!(self, Self::Saved)
    }

    /// A `Saved` report never authorizes discarding a live or kept session by itself.
    pub const fn authorizes_discard(self) -> bool {
        false
    }
}

/// Outcome of one save attempt issued for a specific [`SaveToken`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveOutcome {
    /// Confirmed durable write and flush to persistent storage.
    Durable,
    /// Stored only in volatile RAM (lost on power off or reboot); never proves `Saved`.
    Volatile,
    /// Cancelled before durable confirmation.
    Cancelled,
    /// Disk write or flush failed.
    Failed,
}

/// Ties a save completion back to the exact participant launch instance, revision, and attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveToken {
    pub instance_id: u64,
    pub revision: u64,
    pub attempt_id: u64,
}

/// Revision-aware durable-save tracker for one native document or capture participant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentWork {
    instance_id: u64,
    revision: u64,
    durable_revision: Option<u64>,
    volatile_revision: Option<u64>,
    next_attempt_id: u64,
    inline_pending: Option<SaveToken>,
    extra_pending: Vec<SaveToken>,
    known_baseline: bool,
    crashed: bool,
    crashed_unsaved: bool,
}

impl DocumentWork {
    /// Participant with unknown initial provenance (starts `Unknown`).
    pub const fn new_unknown(instance_id: u64) -> Self {
        Self {
            instance_id,
            revision: 1,
            durable_revision: None,
            volatile_revision: None,
            next_attempt_id: 1,
            inline_pending: None,
            extra_pending: Vec::new(),
            known_baseline: false,
            crashed: false,
            crashed_unsaved: false,
        }
    }

    /// Participant opened from an unmodified durable file or read-only bundled template (`Saved`).
    pub const fn new_clean(instance_id: u64) -> Self {
        Self {
            instance_id,
            revision: 1,
            durable_revision: Some(1),
            volatile_revision: None,
            next_attempt_id: 1,
            inline_pending: None,
            extra_pending: Vec::new(),
            known_baseline: true,
            crashed: false,
            crashed_unsaved: false,
        }
    }

    /// Participant created in memory with unpersisted content (`Unsaved`).
    pub const fn new_unsaved(instance_id: u64) -> Self {
        Self {
            instance_id,
            revision: 1,
            durable_revision: None,
            volatile_revision: None,
            next_attempt_id: 1,
            inline_pending: None,
            extra_pending: Vec::new(),
            known_baseline: true,
            crashed: false,
            crashed_unsaved: false,
        }
    }

    /// Monotonic launch/document instance identifier.
    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Current monotonic content revision.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Last revision confirmed durable on persistent storage, if any.
    pub const fn durable_revision(&self) -> Option<u64> {
        self.durable_revision
    }

    /// Last revision written to volatile RAM only, if any.
    pub const fn volatile_revision(&self) -> Option<u64> {
        self.volatile_revision
    }

    /// Records a user edit, bumping the revision and making the document `Unsaved`.
    pub fn edit(&mut self) -> u64 {
        self.revision = self.revision.saturating_add(1);
        self.known_baseline = true;
        self.revision
    }

    /// Starts a save attempt for the current revision and returns a unique one-shot [`SaveToken`].
    pub fn begin_save(&mut self) -> SaveToken {
        let attempt_id = self.next_attempt_id;
        self.next_attempt_id = self.next_attempt_id.saturating_add(1).max(1);
        let token = SaveToken {
            instance_id: self.instance_id,
            revision: self.revision,
            attempt_id,
        };
        if self.inline_pending.is_none() {
            self.inline_pending = Some(token);
        } else {
            self.extra_pending.push(token);
        }
        token
    }

    /// Applies the completion of `token`, consuming the exact pending attempt once.
    ///
    /// Returns `false` and ignores the completion when `token` does not match an active pending
    /// attempt on this participant (e.g. a delayed reply from an earlier launch with a reused app
    /// ID, or a duplicate/late completion for an attempt that was already cancelled or failed).
    pub fn finish_save(&mut self, token: SaveToken, outcome: SaveOutcome) -> bool {
        if token.instance_id != self.instance_id {
            return false;
        }
        if self.inline_pending == Some(token) {
            self.inline_pending = self.extra_pending.pop();
        } else {
            let Some(idx) = self
                .extra_pending
                .iter()
                .position(|&pending| pending == token)
            else {
                return false;
            };
            self.extra_pending.swap_remove(idx);
        }
        match outcome {
            SaveOutcome::Durable => {
                if token.revision <= self.revision {
                    let prev = self.durable_revision.unwrap_or(0);
                    self.durable_revision = Some(prev.max(token.revision));
                    self.known_baseline = true;
                }
            }
            SaveOutcome::Volatile => {
                if token.revision <= self.revision {
                    let prev = self.volatile_revision.unwrap_or(0);
                    self.volatile_revision = Some(prev.max(token.revision));
                    // Retargeting/saving to a volatile RAM-only destination invalidates any prior
                    // durable proof until a fresh durable save confirms the current revision.
                    self.durable_revision = None;
                    self.known_baseline = true;
                }
            }
            SaveOutcome::Cancelled | SaveOutcome::Failed => {}
        }
        true
    }

    /// Marks abnormal termination; preserves any earlier `Unsaved` state (including in-flight
    /// saves) and never proves `Saved`.
    pub fn mark_crashed(&mut self) {
        if self.state() == WorkState::Unsaved {
            self.crashed_unsaved = true;
        }
        self.crashed = true;
        self.inline_pending = None;
        self.extra_pending.clear();
    }

    /// Computes the current [`WorkState`] for this document.
    pub fn state(&self) -> WorkState {
        if self.crashed_unsaved || self.inline_pending.is_some() || !self.extra_pending.is_empty() {
            return WorkState::Unsaved;
        }
        if !self.crashed
            && self.known_baseline
            && matches!(self.durable_revision, Some(rev) if rev == self.revision)
        {
            return WorkState::Saved;
        }
        if !self.known_baseline && self.durable_revision.is_none() && self.revision == 1 {
            return WorkState::Unknown;
        }
        if self.crashed && matches!(self.durable_revision, Some(rev) if rev == self.revision) {
            // A crash with no newer edits still leaves post-crash state unknown rather than Saved.
            return WorkState::Unknown;
        }
        WorkState::Unsaved
    }
}

/// Initial work contract for a participant joining a [`ContainerWork`] group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticipantInit {
    /// Foreign/legacy app with no explicit durable-save contract (always `Unknown` unless unsaved).
    Opaque,
    /// Native participant with unknown initial provenance.
    ExplicitUnknown,
    /// Native participant opened clean from durable storage.
    ExplicitClean,
    /// Native participant created with unsaved content in memory.
    ExplicitUnsaved,
}

enum ParticipantKind {
    Explicit(DocumentWork),
    Opaque { unsaved_observed: bool },
}

struct Participant {
    app_id: String,
    instance_id: u64,
    kind: ParticipantKind,
}

impl Participant {
    fn state(&self) -> WorkState {
        match &self.kind {
            ParticipantKind::Explicit(doc) => doc.state(),
            ParticipantKind::Opaque {
                unsaved_observed: true,
            } => WorkState::Unsaved,
            ParticipantKind::Opaque {
                unsaved_observed: false,
            } => WorkState::Unknown,
        }
    }
}

/// Immutable work state captured atomically at the same revision as frozen memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedWork {
    pub state: WorkState,
    pub group_revision: u64,
}

/// Tracks all active participants inside one container or shared guest.
#[derive(Default)]
pub struct ContainerWork {
    participants: Vec<Participant>,
    recycled_ids: Vec<String>,
    group_revision: u64,
    crashed_state: Option<WorkState>,
}

impl ContainerWork {
    /// Creates an empty container tracker (starts [`WorkState::Unknown`]).
    pub const fn new() -> Self {
        Self {
            participants: Vec::new(),
            recycled_ids: Vec::new(),
            group_revision: 0,
            crashed_state: None,
        }
    }

    fn bump(&mut self) {
        self.group_revision = self.group_revision.saturating_add(1);
    }

    /// Monotonic revision of this container's work state (matches [`CapturedWork::group_revision`]).
    pub const fn group_revision(&self) -> u64 {
        self.group_revision
    }

    /// Number of currently active participants.
    pub fn active_count(&self) -> usize {
        self.participants.len()
    }

    /// Number of active participants currently reporting [`WorkState::Unsaved`].
    pub fn unsaved_count(&self) -> usize {
        self.participants
            .iter()
            .filter(|p| p.state() == WorkState::Unsaved)
            .count()
    }

    /// Registers a new launch with a unique active `instance_id` (safe when `app_id` is reused).
    ///
    /// Returns `false` without altering state if `instance_id` is already active in this container.
    pub fn register_launch(
        &mut self,
        app_id: impl Into<String>,
        instance_id: u64,
        init: ParticipantInit,
    ) -> bool {
        if self
            .participants
            .iter()
            .any(|p| p.instance_id == instance_id)
        {
            return false;
        }
        self.push_participant(app_id.into(), instance_id, init);
        true
    }

    /// Registers a launch from `&str`, recycling cleared internal string buffers after prior exits.
    pub fn register_launch_str(
        &mut self,
        app_id: &str,
        instance_id: u64,
        init: ParticipantInit,
    ) -> bool {
        if self
            .participants
            .iter()
            .any(|p| p.instance_id == instance_id)
        {
            return false;
        }
        let owned = match self.recycled_ids.pop() {
            Some(mut reused) => {
                reused.clear();
                reused.push_str(app_id);
                reused
            }
            None => String::from(app_id),
        };
        self.push_participant(owned, instance_id, init);
        true
    }

    fn push_participant(&mut self, app_id: String, instance_id: u64, init: ParticipantInit) {
        let kind = match init {
            ParticipantInit::Opaque => ParticipantKind::Opaque {
                unsaved_observed: false,
            },
            ParticipantInit::ExplicitUnknown => {
                ParticipantKind::Explicit(DocumentWork::new_unknown(instance_id))
            }
            ParticipantInit::ExplicitClean => {
                ParticipantKind::Explicit(DocumentWork::new_clean(instance_id))
            }
            ParticipantInit::ExplicitUnsaved => {
                ParticipantKind::Explicit(DocumentWork::new_unsaved(instance_id))
            }
        };
        self.participants.push(Participant {
            app_id,
            instance_id,
            kind,
        });
        self.bump();
    }

    /// Records an edit on an explicit participant identified by `instance_id`.
    pub fn edit(&mut self, instance_id: u64) -> Option<u64> {
        let p = self
            .participants
            .iter_mut()
            .find(|p| p.instance_id == instance_id)?;
        let ParticipantKind::Explicit(doc) = &mut p.kind else {
            return None;
        };
        let rev = doc.edit();
        self.bump();
        Some(rev)
    }

    /// Marks an opaque participant as having observed unsaved state (sticky until clean exit).
    pub fn mark_opaque_unsaved(&mut self, instance_id: u64) -> bool {
        let Some(p) = self
            .participants
            .iter_mut()
            .find(|p| p.instance_id == instance_id)
        else {
            return false;
        };
        let ParticipantKind::Opaque { unsaved_observed } = &mut p.kind else {
            return false;
        };
        *unsaved_observed = true;
        self.bump();
        true
    }

    /// Begins a save on an explicit participant identified by `instance_id`.
    pub fn begin_save(&mut self, instance_id: u64) -> Option<SaveToken> {
        let p = self
            .participants
            .iter_mut()
            .find(|p| p.instance_id == instance_id)?;
        let ParticipantKind::Explicit(doc) = &mut p.kind else {
            return None;
        };
        let token = doc.begin_save();
        self.bump();
        Some(token)
    }

    /// Applies a save completion only if the exact `(instance_id, revision)` participant is active.
    pub fn finish_save(&mut self, token: SaveToken, outcome: SaveOutcome) -> bool {
        let Some(p) = self
            .participants
            .iter_mut()
            .find(|p| p.instance_id == token.instance_id)
        else {
            return false;
        };
        let ParticipantKind::Explicit(doc) = &mut p.kind else {
            return false;
        };
        if !doc.finish_save(token, outcome) {
            return false;
        }
        self.bump();
        true
    }

    /// Handles participant termination.
    ///
    /// Clean exit removes the participant from the group. Abnormal exit (`clean == false`)
    /// preserves any earlier `Unsaved` warning (including in-flight saves) and prevents a crash
    /// from upgrading the container to `Saved`.
    pub fn exit_participant(&mut self, instance_id: u64, clean: bool) -> bool {
        let Some(idx) = self
            .participants
            .iter()
            .position(|p| p.instance_id == instance_id)
        else {
            return false;
        };
        if !clean {
            let before = self.participants[idx].state();
            if let ParticipantKind::Explicit(doc) = &mut self.participants[idx].kind {
                doc.mark_crashed();
            }
            let after = self.participants[idx].state();
            // A crash never proves Saved: record at least Unknown, or Unsaved if observed.
            let crashed = match before.join(after) {
                WorkState::Unsaved => WorkState::Unsaved,
                WorkState::Unknown | WorkState::Saved => WorkState::Unknown,
            };
            self.crashed_state = Some(match self.crashed_state {
                Some(prev) => prev.join(crashed),
                None => crashed,
            });
        }
        let mut removed = self.participants.remove(idx);
        if self.recycled_ids.len() < MAX_RECYCLED_STRINGS {
            removed.app_id.clear();
            self.recycled_ids.push(removed.app_id);
        }
        self.bump();
        true
    }

    /// Visits active participants currently reporting [`WorkState::Unsaved`] with zero allocations.
    pub fn for_each_unsaved_app_id<'a>(&'a self, mut visit: impl FnMut(&'a str)) {
        for p in &self.participants {
            if p.state() == WorkState::Unsaved {
                visit(p.app_id.as_str());
            }
        }
    }

    /// Populates `out` with active participants currently reporting [`WorkState::Unsaved`] without allocating.
    pub fn write_unsaved_app_ids<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.clear();
        self.for_each_unsaved_app_id(|id| out.push(id));
    }

    /// Names of active participants currently reporting [`WorkState::Unsaved`].
    pub fn unsaved_app_ids(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(self.unsaved_count());
        self.write_unsaved_app_ids(&mut out);
        out
    }

    /// Aggregate [`WorkState`] across all current participants (empty group -> `Unknown`).
    pub fn state(&self) -> WorkState {
        let live = WorkState::combine(self.participants.iter().map(Participant::state));
        match self.crashed_state {
            None => live,
            Some(crashed) if self.participants.is_empty() => crashed,
            Some(crashed) => live.join(crashed),
        }
    }

    /// Captures an immutable [`CapturedWork`] bound to the current `group_revision`.
    pub fn capture(&self) -> CapturedWork {
        CapturedWork {
            state: self.state(),
            group_revision: self.group_revision,
        }
    }
}

struct ActiveHold {
    cookie: u32,
    sender_id: u64,
    reason: Option<String>,
}

/// Transient logout/shutdown delay requests (e.g. D-Bus `Inhibit`), separate from [`WorkState`].
///
/// Neither holding nor releasing a logout hold proves whether documents are dirty or saved.
/// Guest-supplied reasons stay transient in memory and must not be written to persistent logs or
/// unencrypted snapshot metadata.
pub struct LogoutHold {
    next_cookie: u32,
    holds: Vec<ActiveHold>,
    recycled_reasons: Vec<String>,
}

impl Default for LogoutHold {
    fn default() -> Self {
        Self::new()
    }
}

impl LogoutHold {
    pub const fn new() -> Self {
        Self {
            next_cookie: 1,
            holds: Vec::new(),
            recycled_reasons: Vec::new(),
        }
    }

    /// Registers a logout hold for `sender_id` and returns a non-zero cookie.
    pub fn acquire(&mut self, sender_id: u64, reason: Option<String>) -> u32 {
        let cookie = self.next_cookie;
        self.next_cookie = self.next_cookie.wrapping_add(1).max(1);
        self.holds.push(ActiveHold {
            cookie,
            sender_id,
            reason,
        });
        cookie
    }

    /// Registers a logout hold from a borrowed optional reason, recycling released reason buffers.
    pub fn acquire_str(&mut self, sender_id: u64, reason: Option<&str>) -> u32 {
        let owned = reason.map(|text| match self.recycled_reasons.pop() {
            Some(mut reused) => {
                reused.clear();
                reused.push_str(text);
                reused
            }
            None => String::from(text),
        });
        self.acquire(sender_id, owned)
    }

    fn recycle_reason(&mut self, reason: Option<String>) {
        if let Some(mut text) = reason
            && self.recycled_reasons.len() < MAX_RECYCLED_STRINGS
        {
            text.clear();
            self.recycled_reasons.push(text);
        }
    }

    /// Releases a previously acquired cookie.
    pub fn release(&mut self, cookie: u32) -> bool {
        let Some(idx) = self.holds.iter().position(|h| h.cookie == cookie) else {
            return false;
        };
        let removed = self.holds.swap_remove(idx);
        self.recycle_reason(removed.reason);
        true
    }

    /// Releases every hold owned by `sender_id` (e.g. on D-Bus `NameOwnerChanged` disconnect).
    pub fn release_sender(&mut self, sender_id: u64) -> usize {
        let mut released = 0usize;
        let mut idx = 0usize;
        while idx < self.holds.len() {
            if self.holds[idx].sender_id == sender_id {
                let removed = self.holds.swap_remove(idx);
                self.recycle_reason(removed.reason);
                released += 1;
            } else {
                idx += 1;
            }
        }
        released
    }

    /// Whether any logout delay hold is currently active.
    pub fn is_held(&self) -> bool {
        !self.holds.is_empty()
    }

    /// Visits transient in-memory reasons with zero allocations.
    pub fn for_each_transient_reason<'a>(&'a self, mut visit: impl FnMut(&'a str)) {
        for hold in &self.holds {
            if let Some(reason) = hold.reason.as_deref() {
                visit(reason);
            }
        }
    }

    /// Populates `out` with transient in-memory reasons without allocating in steady state.
    pub fn write_transient_reasons<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.clear();
        self.for_each_transient_reason(|reason| out.push(reason));
    }

    /// Transient in-memory reasons for live UI display only (never persist or log).
    pub fn transient_reasons(&self) -> Vec<&str> {
        let mut out = Vec::new();
        self.write_transient_reasons(&mut out);
        out
    }
}

/// Decision for freeing RAM caches before admitting a new unpersisted capture of `incoming_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvictionPlan {
    /// Drop cached RAM bytes from these indices (every index has `WorkState::Saved`) so the new
    /// capture fits within the RAM budget.
    DropSavedCaches(Vec<usize>),
    /// Even after freeing every `Saved` cache, remaining `Unsaved` / `Unknown` entries leave no
    /// room; existing unsaved captures must be preserved and the new capture rejected.
    PreserveUnsaved,
}

/// Plans cached RAM buffer evictions into a caller-owned `out_drop_indices` buffer without extra allocations.
///
/// Returns `true` when `incoming_bytes` can be admitted (with exact indices populated in
/// `out_drop_indices`), or `false` when unsaved/unknown entries must be preserved.
pub fn plan_ram_eviction_into(
    entries: &[(WorkState, usize)],
    incoming_bytes: usize,
    limit_bytes: usize,
    out_drop_indices: &mut Vec<usize>,
) -> bool {
    out_drop_indices.clear();
    let (mut used, saved_sum) = entries.iter().fold((0usize, 0usize), |(u, s), &(st, b)| {
        (
            u.saturating_add(b),
            if st == WorkState::Saved && b > 0 {
                s.saturating_add(b)
            } else {
                s
            },
        )
    });
    if used
        .saturating_sub(saved_sum)
        .saturating_add(incoming_bytes)
        > limit_bytes
    {
        return false;
    }
    if used.saturating_add(incoming_bytes) <= limit_bytes {
        return true;
    }
    for (idx, &(state, bytes)) in entries.iter().enumerate() {
        if used.saturating_add(incoming_bytes) <= limit_bytes {
            break;
        }
        if state == WorkState::Saved && bytes > 0 {
            used = used.saturating_sub(bytes);
            out_drop_indices.push(idx);
        }
    }
    used.saturating_add(incoming_bytes) <= limit_bytes
}

/// Plans which cached RAM buffers may be dropped to admit `incoming_bytes` within `limit_bytes`.
///
/// Only entries with [`WorkState::Saved`] and non-zero cached RAM bytes may drop their RAM copy.
/// An unsaved or unknown capture is never evicted to make room for a newer capture.
pub fn plan_ram_eviction(
    entries: &[(WorkState, usize)],
    incoming_bytes: usize,
    limit_bytes: usize,
) -> EvictionPlan {
    let mut to_drop = Vec::new();
    if plan_ram_eviction_into(entries, incoming_bytes, limit_bytes, &mut to_drop) {
        EvictionPlan::DropSavedCaches(to_drop)
    } else {
        EvictionPlan::PreserveUnsaved
    }
}

/// Snapshot rendered by [`write_status_json_into`] for `/desktop/work_state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkStatusSnapshot {
    pub editor_state: WorkState,
    pub editor_revision: u64,
    pub durable_revision: Option<u64>,
    pub volatile_revision: Option<u64>,
    pub volatile_ram: bool,
    pub captures_state: WorkState,
    pub native_state: WorkState,
}

/// Streams `/desktop/work_state` summary JSON into `out` without temporary string allocations.
pub fn write_status_json_into(snapshot: &WorkStatusSnapshot, out: &mut String) {
    out.clear();
    out.reserve(160);
    out.push_str("{\"editor\":{\"state\":\"");
    out.push_str(snapshot.editor_state.as_str());
    out.push_str("\",\"revision\":");
    crate::notices::push_u64_dec(out, snapshot.editor_revision);
    out.push_str(",\"durable_revision\":");
    match snapshot.durable_revision {
        Some(v) => crate::notices::push_u64_dec(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"volatile_revision\":");
    match snapshot.volatile_revision {
        Some(v) => crate::notices::push_u64_dec(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"volatile_ram\":");
    out.push_str(if snapshot.volatile_ram {
        "true"
    } else {
        "false"
    });
    out.push_str("},\"captures\":\"");
    out.push_str(snapshot.captures_state.as_str());
    out.push_str("\",\"native\":\"");
    out.push_str(snapshot.native_state.as_str());
    out.push_str("\"}");
}
