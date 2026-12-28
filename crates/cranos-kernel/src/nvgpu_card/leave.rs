use cranos_runtime::iommu_domain::ReadWindow;
use cranos_runtime::model_arena_reclaim::CardLeavePoll;

use crate::cpu;
use crate::gpu_bridge;

use super::state::CARD_LEAVE_TIMEOUT_MS;

/// Non-blocking teardown handle for a detached [`super::SharedCardState`].
///
/// Drops every shared-memory handle immediately so `CardLink::leave()` can send `CardClose`,
/// then polls [`gpu_bridge::card_leave_poll`] before closing any active IOMMU [`ReadWindow`].
pub struct SharedCardLeaveJob {
    window: Option<ReadWindow>,
    deadline_ns: u64,
    done: bool,
    leave_outcome: CardLeavePoll,
    quarantined: bool,
}

impl SharedCardLeaveJob {
    pub(super) fn new_with_window(window: Option<ReadWindow>, deadline_ns: u64) -> Self {
        Self {
            window,
            deadline_ns,
            done: false,
            leave_outcome: CardLeavePoll::Pending,
            quarantined: false,
        }
    }

    /// Starts a non-blocking `CardClose` poll for an already-detached `CardLink` (no IOMMU window).
    pub fn start_link_only() -> Self {
        gpu_bridge::card_leave_start();
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_LEAVE_TIMEOUT_MS * 1_000_000);
        Self::new_with_window(None, deadline_ns)
    }

    /// Returns the terminal `CardClose` poll outcome (distinguishing service confirmation from timeout).
    pub fn leave_outcome(&self) -> CardLeavePoll {
        self.leave_outcome
    }

    /// Returns `true` if IOMMU `ReadWindow` close failed and weights pages were quarantined.
    pub fn quarantined(&self) -> bool {
        self.quarantined
    }

    /// Preserves any associated IOMMU window and extended deadline when deduplicating a second
    /// leave handle onto an already active [`SharedCardLeaveJob`].
    pub fn merge_from(&mut self, other: &mut Self) {
        if self.window.is_none() {
            self.window = other.window.take();
        }
        self.deadline_ns = self.deadline_ns.max(other.deadline_ns);
    }

    /// Marks this handle disarmed after handing ownership of the in-flight `CardClose` to an
    /// existing coordinator so dropping it never blocks Core 0.
    pub fn disarm(&mut self) {
        self.window = None;
        self.done = true;
    }

    /// Advances non-blocking `CardClose` teardown; returns `true` once closed (or timed out)
    /// and any associated IOMMU weights window has been closed or quarantined.
    pub fn poll(&mut self) -> bool {
        if self.done {
            return true;
        }
        let outcome = gpu_bridge::card_leave_poll(self.deadline_ns);
        if !outcome.is_done() {
            return false;
        }
        self.leave_outcome = outcome;
        if let Some(window) = self.window.take()
            && !crate::iommu::close_gpu_read_window()
        {
            crate::mem::quarantine_model_weights(window);
            self.quarantined = true;
        }
        self.done = true;
        true
    }
}

impl Drop for SharedCardLeaveJob {
    fn drop(&mut self) {
        if !self.done {
            self.leave_outcome = gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            if let Some(window) = self.window.take()
                && !crate::iommu::close_gpu_read_window()
            {
                crate::mem::quarantine_model_weights(window);
                self.quarantined = true;
            }
            self.done = true;
        }
    }
}
