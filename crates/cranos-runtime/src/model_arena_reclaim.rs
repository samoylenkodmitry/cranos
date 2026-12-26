#![forbid(unsafe_code)]

//! Non-blocking model-arena reclamation state machine and shared-card VA partition invariants.
//!
//! Coordinates asynchronous GPU weights-window teardown (`CardClose` / `CardGive`) with host
//! physical Model Arena ownership so unloading a multi-gigabyte model never stalls Core 0 while
//! guaranteeing no guest VM or subsequent model can receive physical frames before both the GPU
//! worker and hardware IOMMU confirm the read-only weights window is unmapped.

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::openai_sse::push_u64_dec;

/// Base GPU virtual address for shared-card queues, kernel code, staging, and RW VRAM/sysmem slabs.
pub const CARD_VA_BASE: u64 = 0x20_0000_0000;
/// Base GPU virtual address reserved exclusively for read-only IOMMU `ReadWindow` mappings.
/// Disjoint from `[CARD_VA_BASE, CARD_WINDOW_VA_BASE)` so RW VRAM/sysmem slabs never reuse a
/// virtual address or GMMU PDE previously mapped read-only for host weights.
pub const CARD_WINDOW_VA_BASE: u64 = 0x80_0000_0000;
/// Exclusive upper bound of the 40-bit shared-card GPU virtual address space (`1 TiB`).
pub const CARD_VA_LIMIT: u64 = 1u64 << 40;
/// Minimum alignment and trailing guard gap between shared-card GPU VA allocations (`2 MiB`).
pub const CARD_VA_ALIGN: u64 = 2u64 << 20;

/// Result of polling a non-blocking shared-GPU `CardClose` teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardLeavePoll {
    /// Teardown is still waiting for the GPU service to confirm worker close.
    Pending,
    /// The GPU service explicitly confirmed worker close (or the service VM exited/idled).
    Confirmed,
    /// The teardown deadline expired before the GPU service confirmed worker close.
    TimedOut,
}

impl CardLeavePoll {
    /// Returns `true` once teardown has reached a terminal state (confirmed or timed out).
    pub const fn is_done(self) -> bool {
        !matches!(self, Self::Pending)
    }

    /// Returns `true` only when the GPU service explicitly confirmed worker close.
    pub const fn is_confirmed(self) -> bool {
        matches!(self, Self::Confirmed)
    }

    /// Returns `true` when the teardown poll exited due to deadline expiry without confirmation.
    pub const fn is_timed_out(self) -> bool {
        matches!(self, Self::TimedOut)
    }

    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Confirmed => "confirmed",
            Self::TimedOut => "timed_out",
        }
    }
}

/// Lifecycle state of the host physical Model Arena during model unload and GPU teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArenaReclaimState {
    /// No asynchronous GPU teardown is in flight; the Model Arena may be acquired or returned to guests.
    Idle,
    /// Shared compute teardown (`CardClose` / weights-window unmap) is running asynchronously.
    /// Physical Model Arena pages MUST remain pinned and unavailable to guests and new models.
    DrainingGpu {
        /// Whether an IOMMU read-only weights window was active when teardown began.
        weights_window_open: bool,
    },
    /// Hardware IOMMU failed to confirm `ReadWindow` removal; affected pages stay pinned until reboot.
    Quarantined,
}

impl ModelArenaReclaimState {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::DrainingGpu { .. } => "draining_gpu",
            Self::Quarantined => "quarantined",
        }
    }
}

/// Synchronous per-step latency breakdown recorded on `POST /models/unload` and UI unload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnloadTimingBreakdown {
    /// Time spent stopping/dropping GPU model handles and host buffers on Core 0 (microseconds).
    pub gpu_drop_us: u64,
    /// Time spent initiating (or synchronously completing) shared weights-window teardown (microseconds).
    pub win_close_us: u64,
    /// Time spent releasing (or pinning/deferring) the host physical Model Arena (microseconds).
    pub arena_us: u64,
    /// Whether GPU teardown and host Model Arena release were deferred off Core 0.
    pub deferred: bool,
}

impl UnloadTimingBreakdown {
    /// Writes a compact JSON representation of this unload breakdown into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"gpu_drop_us\":");
        push_u64_dec(out, self.gpu_drop_us);
        out.push_str(",\"win_close_us\":");
        push_u64_dec(out, self.win_close_us);
        out.push_str(",\"arena_us\":");
        push_u64_dec(out, self.arena_us);
        out.push_str(",\"deferred\":");
        out.push_str(if self.deferred { "true" } else { "false" });
        out.push('}');
    }
}

/// Background completion timings emitted once an asynchronous shared-card teardown finishes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncReclaimTiming {
    /// Elapsed time waiting for the GPU service to unmap/close the worker and IOMMU window (microseconds).
    pub gpu_unmap_us: u64,
    /// Elapsed time returning the host physical Model Arena to the unified frame pool (microseconds).
    pub arena_release_us: u64,
    /// Total end-to-end background reclaim latency from unload initiation to arena release (microseconds).
    pub total_us: u64,
    /// True only when the GPU service confirmed `CardClose` cleanup before the deadline.
    pub service_confirmed: bool,
    /// True when the `CardClose` poll deadline expired without service-side confirmation.
    pub timed_out: bool,
    /// True if the IOMMU failed to confirm window close and the weights pages were quarantined.
    pub quarantined: bool,
}

impl AsyncReclaimTiming {
    /// Writes a compact JSON representation of this async reclaim timing into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        let push_bool = |buf: &mut String, v: bool| buf.push_str(if v { "true" } else { "false" });
        out.clear();
        out.push_str("{\"gpu_unmap_us\":");
        push_u64_dec(out, self.gpu_unmap_us);
        out.push_str(",\"arena_release_us\":");
        push_u64_dec(out, self.arena_release_us);
        out.push_str(",\"total_us\":");
        push_u64_dec(out, self.total_us);
        out.push_str(",\"service_confirmed\":");
        push_bool(out, self.service_confirmed);
        out.push_str(",\"timed_out\":");
        push_bool(out, self.timed_out);
        out.push_str(",\"quarantined\":");
        push_bool(out, self.quarantined);
        out.push('}');
    }
}

/// Pure, host-testable coordinator enforcing Model Arena page safety across async GPU teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelArenaReclaimCoordinator {
    state: ModelArenaReclaimState,
    pinned_bytes: usize,
    service_confirmed: bool,
    timed_out: bool,
}

impl Default for ModelArenaReclaimCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelArenaReclaimCoordinator {
    /// Creates a new coordinator in the [`ModelArenaReclaimState::Idle`] state.
    pub const fn new() -> Self {
        Self {
            state: ModelArenaReclaimState::Idle,
            pinned_bytes: 0,
            service_confirmed: false,
            timed_out: false,
        }
    }

    /// Returns the current reclamation state.
    pub const fn state(&self) -> ModelArenaReclaimState {
        self.state
    }

    /// Returns `true` if the most recent GPU teardown was confirmed by the GPU service.
    pub const fn service_confirmed(&self) -> bool {
        self.service_confirmed
    }

    /// Returns `true` if the most recent GPU teardown ended on deadline expiry without service confirmation.
    pub const fn timed_out(&self) -> bool {
        self.timed_out
    }

    /// Returns `true` while physical Model Arena pages MUST stay pinned and must NOT be given to
    /// guest VMs or reused by a new model load.
    pub const fn is_arena_pinned(&self) -> bool {
        !matches!(self.state, ModelArenaReclaimState::Idle)
    }

    /// Returns `true` only when a new model load may safely call `acquire_model_arena`.
    pub const fn can_acquire_model_arena(&self) -> bool {
        matches!(self.state, ModelArenaReclaimState::Idle)
    }

    /// Returns `true` only when physical Model Arena frames may be returned to guest VM pools.
    pub const fn can_release_pages_to_guests(&self) -> bool {
        matches!(self.state, ModelArenaReclaimState::Idle)
    }

    /// Returns the byte count currently pinned by an active drain or permanent quarantine.
    pub const fn pinned_bytes(&self) -> usize {
        self.pinned_bytes
    }

    /// Begins releasing `arena_bytes` of host Model Arena memory.
    ///
    /// When `async_gpu_teardown` is `true`, transitions to [`ModelArenaReclaimState::DrainingGpu`]
    /// and keeps `arena_bytes` pinned until [`Self::finish_gpu_teardown`] confirms both GPU unmap
    /// and IOMMU close. When `false` and `iommu_closed` is `true`, releases immediately.
    pub fn begin_release(
        &mut self,
        arena_bytes: usize,
        weights_window_open: bool,
        async_gpu_teardown: bool,
        iommu_closed_now: bool,
    ) -> ModelArenaReclaimState {
        if matches!(self.state, ModelArenaReclaimState::Quarantined) {
            return self.state;
        }
        if async_gpu_teardown {
            self.pinned_bytes = self.pinned_bytes.max(arena_bytes);
            self.service_confirmed = false;
            self.timed_out = false;
            self.state = ModelArenaReclaimState::DrainingGpu {
                weights_window_open,
            };
            return self.state;
        }
        if weights_window_open && !iommu_closed_now {
            self.pinned_bytes = self.pinned_bytes.max(arena_bytes.max(1));
            self.service_confirmed = false;
            self.timed_out = false;
            self.state = ModelArenaReclaimState::Quarantined;
            return self.state;
        }
        self.pinned_bytes = 0;
        self.service_confirmed = true;
        self.timed_out = false;
        self.state = ModelArenaReclaimState::Idle;
        self.state
    }

    /// Completes an in-flight asynchronous GPU teardown given the terminal [`CardLeavePoll`]
    /// result and hardware IOMMU revocation status.
    ///
    /// Keeps the arena pinned in [`ModelArenaReclaimState::DrainingGpu`] if `leave` is still
    /// [`CardLeavePoll::Pending`]. Records [`Self::service_confirmed`] vs [`Self::timed_out`]
    /// explicitly so deadline expiry is never mistaken for confirmed service cleanup, and
    /// transitions permanently to [`ModelArenaReclaimState::Quarantined`] whenever an open
    /// weights window could not be closed by the hardware IOMMU.
    pub fn finish_gpu_teardown(
        &mut self,
        leave: CardLeavePoll,
        iommu_closed: bool,
    ) -> ModelArenaReclaimState {
        if !leave.is_done() {
            return self.state;
        }
        match self.state {
            ModelArenaReclaimState::Idle => ModelArenaReclaimState::Idle,
            ModelArenaReclaimState::Quarantined => ModelArenaReclaimState::Quarantined,
            ModelArenaReclaimState::DrainingGpu {
                weights_window_open,
            } => {
                self.service_confirmed = leave.is_confirmed();
                self.timed_out = leave.is_timed_out();
                if weights_window_open && !iommu_closed {
                    self.pinned_bytes = self.pinned_bytes.max(1);
                    self.state = ModelArenaReclaimState::Quarantined;
                } else {
                    self.pinned_bytes = 0;
                    self.state = ModelArenaReclaimState::Idle;
                }
                self.state
            }
        }
    }

    /// Writes a compact JSON status snapshot of the arena reclaim coordinator into `out` with zero
    /// heap allocations once `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        let push_bool = |buf: &mut String, v: bool| buf.push_str(if v { "true" } else { "false" });
        out.clear();
        out.push_str("{\"state\":\"");
        out.push_str(self.state.as_str());
        out.push_str("\",\"pinned_bytes\":");
        push_u64_dec(out, self.pinned_bytes as u64);
        out.push_str(",\"arena_pinned\":");
        push_bool(out, self.is_arena_pinned());
        out.push_str(",\"service_confirmed\":");
        push_bool(out, self.service_confirmed);
        out.push_str(",\"timed_out\":");
        push_bool(out, self.timed_out);
        out.push('}');
    }
}

/// Allocation partition class within the shared-card GPU virtual address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedVaKind {
    /// Fixed channel queues, local memory, code memory, staging, and RW VRAM/shared sysmem slabs.
    RwMemory,
    /// Read-only IOMMU `ReadWindow` covering host model weights.
    ReadWindow,
}

impl SharedVaKind {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RwMemory => "rw_memory",
            Self::ReadWindow => "read_window",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VaReservation {
    id: u32,
    kind: SharedVaKind,
    va: u64,
    span: u64,
}

/// Pure mirror of the shared compute worker's partitioned GPU VA allocator used to verify that
/// `ReadWindow` and RW VRAM/sysmem slabs stay strictly disjoint across model switches and leave
/// zero dangling spans after unload.
#[derive(Clone, Debug, Default)]
pub struct SharedVaPartitionTracker {
    next_id: u32,
    // Maintained strictly sorted by `va` so first-fit gap search runs in O(log N + K)
    // within the target partition without scanning unrelated partitions.
    active: Vec<VaReservation>,
}

impl SharedVaPartitionTracker {
    /// Creates an empty VA partition tracker.
    pub const fn new() -> Self {
        Self {
            next_id: 0,
            active: Vec::new(),
        }
    }

    /// Creates an empty VA partition tracker with pre-reserved slot capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            next_id: 0,
            active: Vec::with_capacity(capacity),
        }
    }

    /// Allocates a 2 MiB-aligned GPU VA range with a 2 MiB trailing guard gap inside the partition
    /// matching `kind`, returning `(id, va)`.
    pub fn alloc(&mut self, kind: SharedVaKind, bytes: u64) -> Option<(u32, u64)> {
        if bytes == 0 {
            return None;
        }
        let aligned = bytes.checked_next_multiple_of(CARD_VA_ALIGN)?;
        let span = aligned.checked_add(CARD_VA_ALIGN)?;
        let (part_base, part_limit) = match kind {
            SharedVaKind::RwMemory => (CARD_VA_BASE, CARD_WINDOW_VA_BASE),
            SharedVaKind::ReadWindow => (CARD_WINDOW_VA_BASE, CARD_VA_LIMIT),
        };
        if span > part_limit.saturating_sub(part_base) {
            return None;
        }
        let start_idx = self.active.partition_point(|e| e.va < part_base);
        let max_start = part_limit - span;
        let mut cand = part_base;
        let mut insert_idx = start_idx;
        while insert_idx < self.active.len() {
            let entry = self.active[insert_idx];
            if entry.va >= part_limit || cand + span <= entry.va {
                break;
            }
            let entry_end = entry.va + entry.span;
            if entry_end > cand {
                cand = entry_end.checked_next_multiple_of(CARD_VA_ALIGN)?;
                if cand > max_start {
                    return None;
                }
            }
            insert_idx += 1;
        }
        if cand > max_start {
            return None;
        }
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = self.next_id;
        self.active.insert(
            insert_idx,
            VaReservation {
                id,
                kind,
                va: cand,
                span,
            },
        );
        Some((id, cand))
    }

    /// Releases a previously allocated GPU VA reservation by `id`.
    pub fn free(&mut self, id: u32) -> bool {
        if let Some(pos) = self.active.iter().position(|e| e.id == id) {
            self.active.remove(pos);
            true
        } else {
            false
        }
    }

    /// Releases every active reservation (modeling `CardClose` worker teardown).
    pub fn close_all(&mut self) {
        self.active.clear();
    }

    /// Number of currently active GPU VA reservations.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Populates `out` with active `(kind, va..va+span)` ranges with zero heap allocations once
    /// `out` has capacity.
    pub fn active_ranges_into(&self, out: &mut Vec<(SharedVaKind, Range<u64>)>) {
        out.clear();
        out.extend(self.active.iter().map(|e| (e.kind, e.va..(e.va + e.span))));
    }

    /// Active `(kind, va..va+span)` ranges currently mapped.
    pub fn active_ranges(&self) -> Vec<(SharedVaKind, Range<u64>)> {
        let mut out = Vec::with_capacity(self.active.len());
        self.active_ranges_into(&mut out);
        out
    }
}
