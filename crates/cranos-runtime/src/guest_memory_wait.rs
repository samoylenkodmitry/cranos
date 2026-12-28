//! Pause-and-resume state machine for Linux guest containers that encounter sparse-frame OOM.
//!
//! Matches Windows UEFI `waits_for_memory` semantics: when an interactive Linux container cannot
//! allocate a 2 MiB sparse frame on a demand-RAM or CoW fault, its faulting vCPU parks without
//! advancing `RIP`, sibling vCPUs quiesce without busy-spinning, a desktop panel names the
//! container, and execution resumes seamlessly as soon as free guest RAM returns — or aborts
//! cleanly with zero leaks if the user closes/cancels the paused container.
//!
//! A device of the guest also writes into its memory. A disk request without a free block stays in the queue of the
//! guest, and a call into CranOS runs again after the pause. The processors stop at [`ROOM_FOR_DEVICES`], so this
//! seldom happens.
//!
//! The storage service takes the memory that the programs leave. It stands still at [`ROOM_FOR_ENDS`], so the person can
//! still end a program. The desktop can wait for an answer of the service, so its processors look for memory
//! themselves. [`PausedClock`] keeps the requests of the programs alive meanwhile.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Poll interval while a paused Linux guest waits for free memory (`10 ms`, matching UEFI).
pub const MEMORY_WAIT_POLL_NS: u64 = 10_000_000;

/// Smallest free guest RAM with which a paused guest can go on (one `2 MiB` block).
pub const SPARSE_FRAME_BYTES: usize = 2 << 20;

/// The processors of a guest leave this memory to its devices, to the services of CranOS and to programs that end.
pub const ROOM_FOR_DEVICES: usize = 64 << 20;

/// With this much free memory a program goes on. The distance keeps it from a stop after each single block.
pub const ROOM_TO_GO_ON: usize = ROOM_FOR_DEVICES + (16 << 20);

/// The storage service leaves this memory to the programs that end. Its file cache would take all of it.
pub const ROOM_FOR_ENDS: usize = ROOM_FOR_DEVICES / 4 * 3;

/// A program that the person ends leaves only this memory. It needs a few blocks for its end, and then it frees all of
/// its own. The same holds for the storage service when it closes its volumes.
pub const ROOM_FOR_SERVICES: usize = ROOM_FOR_DEVICES / 2;

/// A guest that looks for memory itself does it in this distance.
pub const LOOK_NS: u64 = 5_000_000;

/// CranOS can often free memory by itself, for example the kept memory of a closed program. The desktop asks the person
/// only after this time.
pub const ASKS_AFTER_NS: u64 = 500_000_000;

/// Eligibility inputs deciding whether a Linux VM may pause with a user-facing memory panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryWaitEligibility {
    /// Whether this VM occupies an application SMP slot (rather than GPU service).
    pub is_app_slot: bool,
    /// Whether this VM owns an interactive desktop window binding.
    pub has_surface: bool,
    /// Whether the window is currently hidden (e.g., background `prepare.rs` base preparation).
    pub hidden: bool,
    /// Whether the guest allocates demand-paged / CoW 2 MiB sparse frames.
    pub has_sparse_ram: bool,
    /// Whether this VM is a host infrastructure service (`gpu-service` or `storage-service`).
    pub is_infra_service: bool,
    /// This guest is the storage service. The programs wait for its files.
    pub serves_disks: bool,
    /// The person ends this program, or the storage service closes its volumes.
    pub ends: bool,
}

impl MemoryWaitEligibility {
    /// The services are no programs.
    #[inline]
    pub const fn is_program(self) -> bool {
        self.is_app_slot && self.has_sparse_ram && !self.is_infra_service
    }

    /// The free memory that the processors of this guest leave to others. The graphics service cannot wait, so it takes
    /// all that it needs.
    #[inline]
    pub const fn leaves(self) -> usize {
        match (self.is_program(), self.ends) {
            (true, false) => ROOM_FOR_DEVICES,
            (true, true) => ROOM_FOR_SERVICES,
            (false, false) if self.serves_disks => ROOM_FOR_ENDS,
            (false, true) if self.serves_disks => ROOM_FOR_SERVICES,
            (false, _) => 0,
        }
    }

    /// Returns `true` for the storage service and for visible, user-facing sparse Linux application containers.
    #[inline]
    pub const fn can_pause(self) -> bool {
        self.has_sparse_ram && self.serves_disks
            || self.is_program() && self.has_surface && !self.hidden
    }
}

/// Current lifecycle phase of [`GuestMemoryWait`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryWaitPhase {
    /// Guest vCPUs are executing normally.
    Running,
    /// Guest is paused waiting for at least one sparse 2 MiB block to become free.
    WaitingForMemory {
        /// Monotonic timestamp (ns) when this pause began.
        paused_since_ns: u64,
        /// Next scheduled poll timestamp (ns) for re-checking free guest RAM.
        next_check_ns: u64,
    },
    /// Guest was cancelled/closed (e.g., user clicked "End It" or stopped the container).
    Cancelled,
}

/// Host supervisor action produced by [`GuestMemoryWait`] transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryWaitAction {
    /// No state transition needed.
    None,
    /// Newly paused on OOM: freeze/quiesce vCPUs and display the memory-wait panel.
    EnterPause,
    /// Still waiting for free memory: keep vCPUs parked and panel visible.
    StayPaused,
    /// Sufficient free memory returned (or guest can no longer grow): dismiss panel and resume.
    Resume,
    /// Guest was cancelled: dismiss panel and abort cleanly without resuming guest instructions.
    AbortCleanly,
}

/// Pure pause/wait/resume/cancel state machine for a sparse Linux guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestMemoryWait {
    phase: MemoryWaitPhase,
    min_resume_bytes: usize,
    poll_interval_ns: u64,
    total_pauses: u64,
    total_resumes: u64,
    total_wait_ns: u64,
}

impl GuestMemoryWait {
    /// Creates a new memory-wait tracker with explicit resume threshold and poll interval.
    #[inline]
    pub const fn new(min_resume_bytes: usize, poll_interval_ns: u64) -> Self {
        let min_bytes = if min_resume_bytes == 0 {
            SPARSE_FRAME_BYTES
        } else {
            min_resume_bytes
        };
        Self {
            phase: MemoryWaitPhase::Running,
            min_resume_bytes: min_bytes,
            poll_interval_ns,
            total_pauses: 0,
            total_resumes: 0,
            total_wait_ns: 0,
        }
    }

    /// Creates a memory-wait tracker for a Linux program with a `10 ms` poll.
    #[inline]
    pub const fn default_linux() -> Self {
        Self::new(ROOM_TO_GO_ON, MEMORY_WAIT_POLL_NS)
    }

    /// A Linux program goes on earlier while the person ends it.
    #[inline]
    pub const fn set_ending(&mut self, ends: bool) {
        self.min_resume_bytes = if ends {
            ROOM_FOR_SERVICES + SPARSE_FRAME_BYTES
        } else {
            ROOM_TO_GO_ON
        };
    }

    /// The wait is so long that the person has to know about it.
    #[inline]
    pub const fn asks(&self, now_ns: u64) -> bool {
        match self.phase {
            MemoryWaitPhase::WaitingForMemory {
                paused_since_ns, ..
            } => now_ns.saturating_sub(paused_since_ns) >= ASKS_AFTER_NS,
            _ => false,
        }
    }

    /// Returns the current phase.
    #[inline]
    pub const fn phase(&self) -> MemoryWaitPhase {
        self.phase
    }

    /// Returns `true` while the guest is paused waiting for memory.
    #[inline]
    pub const fn is_waiting(&self) -> bool {
        matches!(self.phase, MemoryWaitPhase::WaitingForMemory { .. })
    }

    /// Returns `true` if the guest was cancelled while running or paused.
    #[inline]
    pub const fn is_cancelled(&self) -> bool {
        matches!(self.phase, MemoryWaitPhase::Cancelled)
    }

    /// Minimum free RAM bytes required before resuming.
    #[inline]
    pub const fn min_resume_bytes(&self) -> usize {
        self.min_resume_bytes
    }

    /// Total number of OOM pause episodes entered.
    #[inline]
    pub const fn total_pauses(&self) -> u64 {
        self.total_pauses
    }

    /// Total number of successful resumes after memory returned.
    #[inline]
    pub const fn total_resumes(&self) -> u64 {
        self.total_resumes
    }

    /// Cumulative nanoseconds spent paused waiting for memory across completed pauses.
    #[inline]
    pub const fn total_wait_ns(&self) -> u64 {
        self.total_wait_ns
    }

    /// Handles a sparse-frame OOM fault at monotonic timestamp `now_ns`.
    ///
    /// Idempotent when already paused (e.g., when multiple vCPUs fault simultaneously).
    pub fn on_oom_fault(&mut self, now_ns: u64) -> MemoryWaitAction {
        match self.phase {
            MemoryWaitPhase::Running => {
                self.phase = MemoryWaitPhase::WaitingForMemory {
                    paused_since_ns: now_ns,
                    next_check_ns: now_ns.saturating_add(self.poll_interval_ns),
                };
                self.total_pauses = self.total_pauses.saturating_add(1);
                MemoryWaitAction::EnterPause
            }
            MemoryWaitPhase::WaitingForMemory { .. } => MemoryWaitAction::StayPaused,
            MemoryWaitPhase::Cancelled => MemoryWaitAction::AbortCleanly,
        }
    }

    /// Polls whether a paused guest can resume given current `free_bytes` and `can_grow`.
    ///
    /// Resumes immediately as soon as `free_bytes >= min_resume_bytes` (or `!can_grow`) so
    /// closing another program unblocks the paused guest without waiting for the next timer tick.
    pub fn poll(&mut self, now_ns: u64, free_bytes: usize, can_grow: bool) -> MemoryWaitAction {
        match self.phase {
            MemoryWaitPhase::Running => MemoryWaitAction::None,
            MemoryWaitPhase::Cancelled => MemoryWaitAction::AbortCleanly,
            MemoryWaitPhase::WaitingForMemory {
                paused_since_ns,
                next_check_ns,
            } => {
                if !can_grow || free_bytes >= self.min_resume_bytes {
                    self.total_wait_ns = self
                        .total_wait_ns
                        .saturating_add(now_ns.saturating_sub(paused_since_ns));
                    self.total_resumes = self.total_resumes.saturating_add(1);
                    self.phase = MemoryWaitPhase::Running;
                    return MemoryWaitAction::Resume;
                }
                if now_ns >= next_check_ns {
                    self.phase = MemoryWaitPhase::WaitingForMemory {
                        paused_since_ns,
                        next_check_ns: now_ns.saturating_add(self.poll_interval_ns),
                    };
                }
                MemoryWaitAction::StayPaused
            }
        }
    }

    /// Cancels the guest cleanly (e.g., user clicked "End It" or stopped the container).
    pub fn cancel(&mut self) -> MemoryWaitAction {
        self.phase = MemoryWaitPhase::Cancelled;
        MemoryWaitAction::AbortCleanly
    }
}

/// The clock for the time limits of a service. It stops while the service stands still without memory, so a request does
/// not fail only because of this pause. Each processor can read it. One at a time stops it or lets it go on.
#[derive(Debug)]
pub struct PausedClock {
    /// The length of all pauses while the clock runs. With [`STANDS`]: the time that it shows in the pause. One word
    /// holds both, so a reader beside [`PausedClock::go_on`] cannot count a pause twice.
    state: AtomicU64,
    /// The length of all pauses before this one.
    before_ns: AtomicU64,
}

const STANDS: u64 = 1 << 63;

impl PausedClock {
    pub const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            before_ns: AtomicU64::new(0),
        }
    }

    pub fn stop(&self, now_ns: u64) {
        let paused = self.state.load(Ordering::Acquire);
        if paused & STANDS == 0 {
            self.before_ns.store(paused, Ordering::Release);
            let shows = now_ns.saturating_sub(paused);
            self.state.store(STANDS | shows, Ordering::Release);
        }
    }

    pub fn go_on(&self, now_ns: u64) {
        let state = self.state.load(Ordering::Acquire);
        if state & STANDS != 0 {
            let paused = now_ns.saturating_sub(state & !STANDS);
            self.state.store(paused, Ordering::Release);
        }
    }

    /// The length of the pause until now. None: the service works.
    pub fn stands_ns(&self, now_ns: u64) -> Option<u64> {
        let state = self.state.load(Ordering::Acquire);
        (state & STANDS != 0).then(|| {
            let shows = state & !STANDS;
            now_ns.saturating_sub(shows + self.before_ns.load(Ordering::Acquire))
        })
    }

    /// The time of this clock at the time `now_ns` of the computer.
    pub fn time(&self, now_ns: u64) -> u64 {
        let state = self.state.load(Ordering::Acquire);
        if state & STANDS != 0 {
            state & !STANDS
        } else {
            now_ns.saturating_sub(state)
        }
    }
}

impl Default for PausedClock {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free `SeqCst` bitmask tracking which guest vCPUs parked specifically due to OOM wait.
///
/// Paired with an `AtomicBool` memory-wait flag using Dekker `SeqCst` ordering:
/// - Parking vCPU: `mask.mark(vcpu_id)` (`SeqCst`), then re-checks `memory_wait.load(SeqCst)`.
///   If already cleared, calls `mask.clear(vcpu_id)` and continues without halting.
/// - Resuming BSP: `memory_wait.store(false, SeqCst)`, unfreezes VM, then `mask.take_all()`
///   (`SeqCst`) and wakes every vCPU bit present in the drained mask.
///
/// Legitimately guest-halted or `WaitingSipi` vCPUs are never added to this mask and are
/// therefore never spuriously woken on resume.
pub struct ParkedVcpuMask(AtomicU32);

impl ParkedVcpuMask {
    /// Creates an empty parked-vCPU bitmask.
    #[inline]
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Marks `vcpu_id` (`0..32`) as parked on memory wait using `SeqCst` ordering.
    /// Out-of-range vCPU IDs are ignored safely.
    #[inline]
    pub fn mark(&self, vcpu_id: u8) {
        if vcpu_id < 32 {
            self.0.fetch_or(1u32 << vcpu_id, Ordering::SeqCst);
        }
    }

    /// Clears `vcpu_id` (`0..32`) when a Dekker re-check sees resume already happened.
    #[inline]
    pub fn clear(&self, vcpu_id: u8) {
        if vcpu_id < 32 {
            self.0.fetch_and(!(1u32 << vcpu_id), Ordering::SeqCst);
        }
    }

    /// Atomically drains and returns all parked vCPU bits using `SeqCst` ordering.
    #[inline]
    pub fn take_all(&self) -> u32 {
        self.0.swap(0, Ordering::SeqCst)
    }

    /// Reads the current parked bitmask snapshot.
    #[inline]
    pub fn snapshot(&self) -> u32 {
        self.0.load(Ordering::Acquire)
    }

    /// Returns `true` when no vCPUs are marked parked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.snapshot() == 0
    }

    /// Returns the number of vCPUs currently marked parked.
    #[inline]
    pub fn count(&self) -> u32 {
        self.snapshot().count_ones()
    }
}

impl Default for ParkedVcpuMask {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
