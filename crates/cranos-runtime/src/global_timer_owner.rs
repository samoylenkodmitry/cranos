#![forbid(unsafe_code)]

//! Single-owner coordination for guest-wide timer deadlines across multi-vCPU UEFI guests.
//!
//! Global device timers (HPET, e1000, guest deadline, agent work) only need one physical host
//! LAPIC timer armed at or before the earliest global deadline. Assigning ownership to one vCPU
//! avoids N-way simultaneous host timer exits and VM-lock contention on 2–4+ vCPU Windows guests
//! while preserving zero-delay wakeups whenever another vCPU arms an earlier deadline.

/// Tracks which guest vCPU currently has a host timer armed for global device deadlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalTimerOwner {
    owner: Option<u8>,
    armed_ns: u64,
}

impl Default for GlobalTimerOwner {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalTimerOwner {
    /// Creates an unowned timer tracker.
    #[inline]
    pub const fn new() -> Self {
        Self {
            owner: None,
            armed_ns: u64::MAX,
        }
    }

    /// Returns the lowest active vCPU index that should own periodic peripheral polling.
    ///
    /// Keeps vCPU 0 as primary whenever it is active; when vCPU 0 is halted, selects the single
    /// lowest non-halted AP instead of letting every running AP poll in parallel.
    #[inline]
    pub const fn primary_running_vcpu(vcpu: usize, halted_mask: u32, count: usize) -> usize {
        if count == 0 {
            return 0;
        }
        let all_mask = if count >= 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        let active = ((!halted_mask) | (1u32 << (vcpu & 31))) & all_mask;
        if active == 0 {
            0
        } else {
            active.trailing_zeros() as usize
        }
    }

    /// Clears ownership when the owning vCPU re-acquires the guest lock.
    #[inline]
    pub fn on_enter_lock(&mut self, vcpu: usize) {
        if self.owner == Some(vcpu as u8) {
            self.owner = None;
            self.armed_ns = u64::MAX;
        }
    }

    /// Returns `true` when `deadline_ns` is not yet covered by any armed host timer.
    #[inline]
    pub const fn needs_cover(&self, deadline_ns: u64) -> bool {
        self.owner.is_none() || deadline_ns < self.armed_ns
    }

    /// Claims ownership for a vCPU entering `VMRUN` if `global_dl_ns` is uncovered or earlier
    /// than the currently armed global timer. Returns `Some(dl)` when this vCPU must arm its host
    /// timer for `dl`, or `None` when another vCPU already covers `dl`.
    #[inline]
    pub fn claim_for_vmrun(&mut self, vcpu: usize, global_dl_ns: Option<u64>) -> Option<u64> {
        let dl = global_dl_ns?;
        if self.needs_cover(dl) {
            self.owner = Some(vcpu as u8);
            self.armed_ns = dl;
            Some(dl)
        } else {
            None
        }
    }

    /// Records that `vcpu` is entering `Halted` with a host alarm set at or before `until_ns`.
    #[inline]
    pub fn note_halted(&mut self, vcpu: usize, until_ns: u64) {
        if until_ns < u64::MAX && self.needs_cover(until_ns) {
            self.owner = Some(vcpu as u8);
            self.armed_ns = until_ns;
        }
    }

    /// When a vCPU leaves the lock via preemption (not entering `VMRUN` or `Halted`) and a global
    /// deadline is uncovered, returns one running sibling vCPU to wake so it can arm the timer
    /// immediately.
    #[inline]
    pub const fn handoff_on_preempt(
        &self,
        vcpu: usize,
        global_dl_ns: Option<u64>,
        halted_mask: u32,
        count: usize,
    ) -> Option<usize> {
        let Some(dl) = global_dl_ns else {
            return None;
        };
        if !self.needs_cover(dl) {
            return None;
        }
        if count == 0 {
            return None;
        }
        let all_mask = if count >= 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        let others = (!halted_mask) & all_mask & !(1u32 << (vcpu & 31));
        if others == 0 {
            None
        } else {
            Some(others.trailing_zeros() as usize)
        }
    }

    /// Returns the currently recorded owner vCPU and armed deadline, if any.
    #[inline]
    pub const fn current(&self) -> Option<(u8, u64)> {
        match self.owner {
            Some(id) => Some((id, self.armed_ns)),
            None => None,
        }
    }
}
