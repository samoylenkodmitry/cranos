#![forbid(unsafe_code)]

//! Production atomic synchronization state machines shared by the dedicated AP
//! GPU-service micro-VM (`smp.rs`, `svm_mmio.rs`) and its host integration tests.
//!
//! Two strict concurrency invariants are enforced here:
//! 1. [`ApBlkMailbox`]: once BSP aborts the proxy on teardown/cancellation,
//!    `ABORTED` stays sticky until an explicit `reset()` on the next launch.
//!    The AP consumes `DONE_OK`/`DONE_ERR` via `compare_exchange` so it can
//!    never clobber a concurrent `ABORTED` back to `IDLE`.
//! 2. [`DedicatedApGate`]: releasing a dedicated AP back to `smp::parallel_run`
//!    requires a two-step handshake (`Done -> Releasing -> Pooled`) where the AP
//!    snapshots `DISPATCH.epoch` *before* acknowledging `Pooled`, preventing
//!    BSP from dispatching a `parallel_run` or spawning a new AP task before the
//!    AP is safely observing the epoch counter again.

use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering, fence};

/// Lock-free single-slot state machine for proxying AP `virtio-blk` reads to BSP.
pub struct ApBlkMailbox {
    state: AtomicU8,
}

impl ApBlkMailbox {
    const IDLE: u8 = 0;
    const PENDING: u8 = 1;
    const DONE_OK: u8 = 2;
    const DONE_ERR: u8 = 3;
    const ABORTED: u8 = 4;

    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(Self::IDLE),
        }
    }

    /// Resets the mailbox to `IDLE` before spawning a new dedicated AP session.
    #[inline]
    pub fn reset(&self) {
        self.state.store(Self::IDLE, Ordering::Release);
    }

    /// Aborts any in-flight or future AP block read until [`Self::reset`].
    #[inline]
    pub fn abort(&self) {
        self.state.store(Self::ABORTED, Ordering::Release);
    }

    /// Returns `true` when BSP has a pending read waiting to be serviced.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::PENDING
    }

    /// Returns `true` when the mailbox is in the sticky `ABORTED` state.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::ABORTED
    }

    /// Returns `true` when [`Self::poll_result`] has a result.
    #[inline]
    pub fn has_reply(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            Self::DONE_OK | Self::DONE_ERR | Self::ABORTED
        )
    }

    /// Called on the AP to transition `IDLE -> PENDING` after publishing request fields.
    /// Returns `false` if already aborted or busy.
    #[inline]
    pub fn submit(&self) -> bool {
        self.state
            .compare_exchange(
                Self::IDLE,
                Self::PENDING,
                Ordering::Release,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Called on BSP to transition `PENDING -> DONE_OK | DONE_ERR` after finishing I/O.
    /// Does not overwrite `ABORTED`.
    #[inline]
    pub fn complete(&self, ok: bool) -> bool {
        let next = if ok { Self::DONE_OK } else { Self::DONE_ERR };
        self.state
            .compare_exchange(Self::PENDING, next, Ordering::Release, Ordering::Acquire)
            .is_ok()
    }

    /// Polled on the AP after [`Self::submit`].
    ///
    /// Returns:
    /// - `None` while still `PENDING`
    /// - `Some(true)` on `DONE_OK` (atomically transitioning `DONE_OK -> IDLE` only if not aborted)
    /// - `Some(false)` on `DONE_ERR` or sticky `ABORTED` (preserving `ABORTED` if BSP aborted concurrently)
    #[inline]
    pub fn poll_result(&self) -> Option<bool> {
        match self.state.load(Ordering::Acquire) {
            Self::DONE_OK => {
                // Only return to IDLE if BSP did not concurrently store ABORTED.
                let clean = self
                    .state
                    .compare_exchange(
                        Self::DONE_OK,
                        Self::IDLE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok();
                Some(clean)
            }
            Self::DONE_ERR => {
                let _ = self.state.compare_exchange(
                    Self::DONE_ERR,
                    Self::IDLE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                Some(false)
            }
            Self::ABORTED => Some(false),
            _ => None,
        }
    }
}

impl Default for ApBlkMailbox {
    fn default() -> Self {
        Self::new()
    }
}

/// The hand-over of a reply between the desktop core and the CPUs of a guest that wait for it.
///
/// The desktop core stores a reply. Then it asks [`Self::is_taken`]. A CPU first ends its wait. Then
/// it looks for a reply once more. So at least one side sees the other.
#[derive(Default)]
pub struct ReplyWait(AtomicU32);

impl ReplyWait {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// A CPU of the guest waits. It takes the reply that the desktop core stored. The other side
    /// leaves the reply to it.
    #[inline]
    pub fn is_taken(&self) -> bool {
        fence(Ordering::SeqCst);
        self.0.load(Ordering::SeqCst) != 0
    }

    /// CPU 0 of the guest also looks for replies. It takes one only when no CPU waits.
    #[inline]
    pub fn is_free(&self, has_reply: bool) -> bool {
        has_reply && !self.is_taken()
    }

    /// The CPU waits while `goes_on` returns `true`. `has_news` looks for a reply, or for a request
    /// that another CPU ended. `take` gives the replies to the guest and returns `false` when this
    /// CPU has nothing more to wait for.
    pub fn wait(
        &self,
        goes_on: impl Fn() -> bool,
        has_news: impl Fn() -> bool,
        mut take: impl FnMut() -> bool,
    ) {
        self.0.fetch_add(1, Ordering::SeqCst);
        while goes_on() {
            if !has_news() {
                core::hint::spin_loop();
            } else if !take() {
                break;
            }
        }
        self.0.fetch_sub(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if has_news() {
            take();
        }
    }
}

/// Tells whether CPU 0 of a guest looks at its devices now. `other` names the reasons that come without
/// a hint. The look takes the hint back, also when there is another reason. A hint that stays set keeps a
/// halted CPU awake. Without `can_inject` the hint waits for the next turn.
#[inline]
pub fn look_at_devices(hint: &AtomicBool, can_inject: bool, other: impl FnOnce() -> bool) -> bool {
    can_inject && (hint.swap(false, Ordering::AcqRel) | other())
}

/// Two-phase atomic handoff/handback gate for reserving one physical AP core
/// exclusively for a dedicated VM and safely returning it to `smp::parallel_run`.
pub struct DedicatedApGate {
    state: AtomicU8,
}

impl DedicatedApGate {
    const POOLED: u8 = 0;
    const RUNNING: u8 = 1;
    const DONE: u8 = 2;
    const RELEASING: u8 = 3;

    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(Self::POOLED),
        }
    }

    /// Returns `true` when the AP is reserved away from `smp::parallel_run`.
    /// Remains `true` through `Releasing` until the AP explicitly acknowledges `Pooled`.
    #[inline]
    pub fn is_reserved(&self) -> bool {
        self.state.load(Ordering::Acquire) != Self::POOLED
    }

    /// Returns `true` when the dedicated AP is currently running or waiting to finish.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::RUNNING
    }

    /// Returns `true` once the AP has exited its dedicated function and stopped its timer.
    #[inline]
    pub fn is_done(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            Self::DONE | Self::RELEASING | Self::POOLED
        )
    }

    /// Called on BSP to reserve the AP (`POOLED -> RUNNING`).
    /// Rejects reuse until the prior session's AP handback completes (`POOLED`).
    #[inline]
    pub fn try_claim(&self) -> bool {
        self.state
            .compare_exchange(
                Self::POOLED,
                Self::RUNNING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Reverts a freshly claimed slot (`RUNNING -> POOLED`) on BSP only when the AP
    /// was never dispatched a function pointer (`fn_ptr == 0`).
    #[inline]
    pub fn cancel_unstarted(&self) -> bool {
        self.state
            .compare_exchange(
                Self::RUNNING,
                Self::POOLED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Called on AP after exiting `VMRUN`, restoring `EFER`/`HSAVE`, and stopping its timer.
    #[inline]
    pub fn mark_ap_done(&self) -> bool {
        self.state
            .compare_exchange(
                Self::RUNNING,
                Self::DONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Called on BSP once [`Self::is_done`] is observed to start handback (`DONE -> RELEASING`).
    #[inline]
    pub fn begin_release(&self) -> bool {
        self.state
            .compare_exchange(
                Self::DONE,
                Self::RELEASING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Polled on AP after [`Self::mark_ap_done`] to learn when BSP initiated release.
    #[inline]
    pub fn is_releasing(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::RELEASING
    }

    /// Called on AP **after** seeing [`Self::is_releasing`] and snapshotting `DISPATCH.epoch`.
    /// Transitions `RELEASING -> POOLED` so BSP may safely include this AP in `parallel_run`
    /// or claim it for a subsequent dedicated session.
    #[inline]
    pub fn acknowledge_handback(&self) -> bool {
        self.state
            .compare_exchange(
                Self::RELEASING,
                Self::POOLED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }
}

impl Default for DedicatedApGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Sentinel rank indicating a physical CPU slot does not participate in the current
/// `smp::parallel_run` dispatch (reserved for a dedicated VM or above `max_workers`).
pub const UNASSIGNED_WORKER_RANK: u8 = u8::MAX;

/// Maximum number of physical CPU slots tracked by a `u64` reservation bitmask.
pub const MAX_SPARSE_SLOTS: usize = 64;

const PACKED_EPOCH_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;

/// Deterministic dense worker-rank assignment across non-contiguous free physical cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseDispatchPlan {
    /// Total participating workers (`1..=max_workers`), always including BSP (`slot 0 -> wid 0`).
    pub worker_count: usize,
    /// Bitmask of participating AP slots (`bit s` set for `s in 1..64` iff slot `s` runs work).
    pub ap_slot_mask: u64,
    /// Per-slot dense worker ID (`0..worker_count`), or [`UNASSIGNED_WORKER_RANK`] if excluded.
    pub slot_ranks: [u8; MAX_SPARSE_SLOTS],
}

/// Counts unreserved physical AP cores (`1..phys_cores`) in O(1) using `count_ones`.
#[inline]
pub const fn count_available_ap_slots(phys_cores: usize, reserved_ap_mask: u64) -> usize {
    let phys = if phys_cores < 1 {
        1
    } else if phys_cores > MAX_SPARSE_SLOTS {
        MAX_SPARSE_SLOTS
    } else {
        phys_cores
    };
    let phys_mask = if phys == MAX_SPARSE_SLOTS {
        u64::MAX
    } else {
        (1u64 << phys) - 1
    };
    ((!reserved_ap_mask) & phys_mask & !1u64).count_ones() as usize
}

/// Plans dense worker ranks `0..worker_count` across BSP (`slot 0`) and every unreserved physical
/// AP core (`1..phys_cores`), skipping arbitrary sparse holes in `reserved_ap_mask`.
///
/// Must be called fresh from live `DedicatedApGate::is_reserved()` state on every `parallel_run`
/// dispatch so dynamic VM reservations and releases take effect immediately.
#[inline]
pub fn plan_sparse_parallel_workers(
    phys_cores: usize,
    max_workers: usize,
    reserved_ap_mask: u64,
) -> SparseDispatchPlan {
    let phys = phys_cores.clamp(1, MAX_SPARSE_SLOTS);
    let limit = max_workers.clamp(1, phys);
    let mut slot_ranks = [UNASSIGNED_WORKER_RANK; MAX_SPARSE_SLOTS];
    slot_ranks[0] = 0;
    let mut worker_count = 1usize;
    let mut ap_slot_mask = 0u64;

    let phys_mask = if phys == MAX_SPARSE_SLOTS {
        u64::MAX
    } else {
        (1u64 << phys) - 1
    };
    let mut avail = (!reserved_ap_mask) & phys_mask & !1u64;
    while worker_count < limit && avail != 0 {
        let slot = avail.trailing_zeros() as usize;
        let bit = 1u64 << slot;
        avail &= avail - 1;
        slot_ranks[slot] = worker_count as u8;
        ap_slot_mask |= bit;
        worker_count += 1;
    }

    SparseDispatchPlan {
        worker_count,
        ap_slot_mask,
        slot_ranks,
    }
}

/// Packs `(epoch, rank)` into one `u64` word (`(epoch << 8) | rank`) for atomic per-slot
/// publication before `DISPATCH.epoch` advances.
#[inline]
pub const fn pack_slot_assignment(epoch: u64, rank: u8) -> u64 {
    ((epoch & PACKED_EPOCH_MASK) << 8) | (rank as u64)
}

/// Unpacks `(epoch, rank)` from a word created by [`pack_slot_assignment`].
#[inline]
pub const fn unpack_slot_assignment(packed: u64) -> (u64, u8) {
    (packed >> 8, (packed & 0xFF) as u8)
}

/// Computes a logical L3 cache domain ID from `apic_id` and the CPUID cache-sharing count
/// (`(eax[25:14]) + 1` from AMD leaf `0x8000_001D` or Intel leaf `0x04` for cache level 3).
///
/// Falls back to domain `0` when `sharing_threads <= 1`.
#[inline]
pub const fn l3_domain_from_sharing_threads(apic_id: u32, sharing_threads: u32) -> u32 {
    if sharing_threads <= 1 {
        return 0;
    }
    let shift = sharing_threads.next_power_of_two().trailing_zeros();
    if shift >= 32 { 0 } else { apic_id >> shift }
}

/// Selects up to `count` free physical AP slots from `available_slots` (ordered in preference
/// order, typically top-down `(slot, l3_domain)`), packing them into the fewest distinct L3 cache
/// domains so multi-vCPU VMs and services share one L3/CCX instead of straddling inter-CCX fabric.
///
/// Rules:
/// - For `count == 1`, picks `available_slots[0]` (preserves top-down single-AP allocation).
/// - When one or more L3 domains have at least `count` free slots, picks the domain with the
///   highest `slot` index (keeping lower slots near BSP free for desktop/audio/`parallel_run`).
/// - Otherwise repeatedly picks the remaining domain with the most free slots (tie-breaking by
///   highest `slot` index) until `count` slots are collected.
pub fn select_clustered_ap_slots(
    available_slots: &[(usize, u32)],
    count: usize,
    out: &mut [usize],
) -> usize {
    let want = count.min(available_slots.len()).min(out.len());
    if want == 0 {
        return 0;
    }
    if want == 1 {
        out[0] = available_slots[0].0;
        return 1;
    }

    // Collect distinct L3 domains: `(domain_id, free_count, max_slot)`.
    let mut domains = [(0u32, 0usize, 0usize); MAX_SPARSE_SLOTS];
    let mut domain_count = 0usize;
    for &(slot, domain) in available_slots {
        if let Some(entry) = domains[..domain_count]
            .iter_mut()
            .find(|(d, _, _)| *d == domain)
        {
            entry.1 += 1;
            if slot > entry.2 {
                entry.2 = slot;
            }
        } else if domain_count < MAX_SPARSE_SLOTS {
            domains[domain_count] = (domain, 1, slot);
            domain_count += 1;
        }
    }

    let mut picked = 0usize;

    // Fast path: a single L3 domain can satisfy the entire request. Prefer the domain with the
    // highest max slot so lower cores near BSP remain available.
    if let Some(&(best_domain, _, _)) = domains[..domain_count]
        .iter()
        .filter(|(_, free, _)| *free >= want)
        .max_by_key(|(_, _, max_slot)| *max_slot)
    {
        for &(slot, domain) in available_slots {
            if domain == best_domain {
                out[picked] = slot;
                picked += 1;
                if picked == want {
                    break;
                }
            }
        }
        return picked;
    }

    // Spillover path: cover `want` using the largest available domains first (fewest CCXs),
    // breaking ties by highest max slot.
    let mut used = [false; MAX_SPARSE_SLOTS];
    while picked < want {
        let Some((best_idx, &(best_domain, _, _))) = domains[..domain_count]
            .iter()
            .enumerate()
            .filter(|(i, _)| !used[*i])
            .max_by_key(|(_, (_, free, max_slot))| (*free, *max_slot))
        else {
            break;
        };
        used[best_idx] = true;
        for &(slot, domain) in available_slots {
            if domain == best_domain {
                out[picked] = slot;
                picked += 1;
                if picked == want {
                    break;
                }
            }
        }
    }
    picked
}

/// Resolves an AP's worker rank for `seen_epoch` from its atomically loaded packed slot word.
///
/// Returns `Some(rank)` **only** when the packed epoch matches `seen_epoch` exactly, `rank` is
/// not [`UNASSIGNED_WORKER_RANK`], and `1 <= rank < active_workers`. This prevents a delayed idle
/// AP that observed epoch `N` from executing epoch `N + 1`'s newly published rank twice or
/// running on non-work epoch bumps (such as `start_dedicated_aps` or `suspend_aps`).
#[inline]
pub const fn resolve_slot_assignment(
    seen_epoch: u64,
    packed: u64,
    active_workers: usize,
) -> Option<usize> {
    let (assigned_epoch, rank) = unpack_slot_assignment(packed);
    if assigned_epoch != (seen_epoch & PACKED_EPOCH_MASK) || rank == UNASSIGNED_WORKER_RANK {
        return None;
    }
    let r = rank as usize;
    if r > 0 && r < active_workers {
        Some(r)
    } else {
        None
    }
}
