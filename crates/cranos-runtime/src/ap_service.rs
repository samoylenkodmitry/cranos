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
    pub fn reset(&self) {
        self.state.store(Self::IDLE, Ordering::Release);
    }

    /// Aborts any in-flight or future AP block read until [`Self::reset`].
    pub fn abort(&self) {
        self.state.store(Self::ABORTED, Ordering::Release);
    }

    /// Returns `true` when BSP has a pending read waiting to be serviced.
    pub fn has_pending(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::PENDING
    }

    /// Returns `true` when the mailbox is in the sticky `ABORTED` state.
    pub fn is_aborted(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::ABORTED
    }

    /// Returns `true` when [`Self::poll_result`] has a result.
    pub fn has_reply(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            Self::DONE_OK | Self::DONE_ERR | Self::ABORTED
        )
    }

    /// Called on the AP to transition `IDLE -> PENDING` after publishing request fields.
    /// Returns `false` if already aborted or busy.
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
    pub fn is_taken(&self) -> bool {
        fence(Ordering::SeqCst);
        self.0.load(Ordering::SeqCst) != 0
    }

    /// CPU 0 of the guest also looks for replies. It takes one only when no CPU waits.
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
    pub fn is_reserved(&self) -> bool {
        self.state.load(Ordering::Acquire) != Self::POOLED
    }

    /// Returns `true` when the dedicated AP is currently running or waiting to finish.
    pub fn is_active(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::RUNNING
    }

    /// Returns `true` once the AP has exited its dedicated function and stopped its timer.
    pub fn is_done(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            Self::DONE | Self::RELEASING | Self::POOLED
        )
    }

    /// Called on BSP to reserve the AP (`POOLED -> RUNNING`).
    /// Rejects reuse until the prior session's AP handback completes (`POOLED`).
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
    pub fn is_releasing(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::RELEASING
    }

    /// Called on AP **after** seeing [`Self::is_releasing`] and snapshotting `DISPATCH.epoch`.
    /// Transitions `RELEASING -> POOLED` so BSP may safely include this AP in `parallel_run`
    /// or claim it for a subsequent dedicated session.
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
