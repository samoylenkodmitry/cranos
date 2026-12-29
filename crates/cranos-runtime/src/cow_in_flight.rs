//! Deduplicates concurrent 2 MiB Copy-on-Write write faults across guest vCPUs (#415).
//!
//! Without in-flight tracking, sibling vCPUs faulting simultaneously on the same read-only
//! snapshot chunk each allocate a 2 MiB frame and copy 2 MiB over DRAM in parallel, only for
//! the losers to discard their frame when `commit_cow_frame` reports the chunk was already
//! upgraded. Tracking one in-flight chunk index per vCPU lets colliding vCPUs wait off-lock
//! for the winning copy without wasting memory bandwidth or frames.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::mp_table::MAX_VM_VCPUS;

const EMPTY: u32 = u32::MAX;

/// RAII guard that releases a vCPU's in-flight CoW chunk claim on drop.
#[must_use]
pub struct CowClaimGuard<'a> {
    slot: Option<&'a AtomicU32>,
}

impl Drop for CowClaimGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            slot.store(EMPTY, Ordering::Release);
        }
    }
}

/// Per-VM table of 2 MiB CoW chunk indices currently being copied off-lock.
///
/// Each vCPU handles at most one nested page fault at a time, so a fixed-size array indexed by
/// `vcpu_id` requires zero heap allocation. Callers must invoke [`Self::try_claim`] while
/// holding the guest NPT lock so at most one vCPU claims any chunk, and should drop the
/// returned [`CowClaimGuard`] after `commit_cow_frame` while still holding the NPT lock (or on
/// any error/OOM path before parking or returning).
pub struct CowInFlight {
    slots: [AtomicU32; MAX_VM_VCPUS],
}

impl Default for CowInFlight {
    fn default() -> Self {
        Self::new()
    }
}

impl CowInFlight {
    /// Creates an empty in-flight CoW tracker with no claimed chunks.
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicU32::new(EMPTY) }; MAX_VM_VCPUS],
        }
    }

    /// Attempts to claim `chunk_idx` for `vcpu_id` while holding the guest NPT lock.
    ///
    /// Returns `Ok(guard)` if no sibling vCPU is currently copying `chunk_idx`; dropping
    /// `guard` clears `vcpu_id`'s slot. Returns `Err(owner)` if vCPU `owner` already holds
    /// the in-flight claim for `chunk_idx`.
    ///
    /// Out-of-range `vcpu_id` or sentinel `u32::MAX` falls back to an inert `Ok` guard so
    /// callers never stall.
    pub fn try_claim(
        &self,
        vcpu_id: usize,
        chunk_idx: u32,
        vcpu_count: usize,
    ) -> Result<CowClaimGuard<'_>, usize> {
        if chunk_idx == EMPTY || vcpu_id >= MAX_VM_VCPUS {
            return Ok(CowClaimGuard { slot: None });
        }
        let limit = vcpu_count.min(MAX_VM_VCPUS);
        for (owner, slot) in self.slots.iter().enumerate().take(limit) {
            if owner != vcpu_id && slot.load(Ordering::Acquire) == chunk_idx {
                return Err(owner);
            }
        }
        self.slots[vcpu_id].store(chunk_idx, Ordering::Release);
        Ok(CowClaimGuard {
            slot: Some(&self.slots[vcpu_id]),
        })
    }

    /// Spins until `owner` finishes copying `chunk_idx` or `stop` becomes `true`.
    ///
    /// Returns `true` when `owner` released `chunk_idx`, or `false` if `stop` fired first.
    pub fn wait_until_clear(&self, owner: usize, chunk_idx: u32, stop: &AtomicBool) -> bool {
        if owner >= MAX_VM_VCPUS || chunk_idx == EMPTY {
            return true;
        }
        while self.slots[owner].load(Ordering::Acquire) == chunk_idx {
            if stop.load(Ordering::Acquire) {
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }
}
