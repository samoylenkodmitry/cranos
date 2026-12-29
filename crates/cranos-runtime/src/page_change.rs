//! The order in which CranOS gives a page of a running guest another place (#415).
//!
//! A processor inside the guest keeps old entries of the page table in its TLB. Suppose that the new entry
//! comes at once. Then one processor writes to the new place while another one still reads the old place. So
//! CranOS takes the old entry away first. It waits until each processor inside the guest left or flushed its
//! TLB. The new entry comes last.
//!
//! The wait is short: [`Inside`] covers only the run of the guest. A processor needs no lock to leave. So the
//! caller can hold the lock of the page table. Two callers never wait for each other, because both are outside.

use core::sync::atomic::Ordering;

#[cfg(not(test))]
use core::{hint::spin_loop, sync::atomic::AtomicU64};
#[cfg(test)]
use tests::{AtomicU64, spin_loop};

const OUTSIDE: u64 = u64::MAX;

/// Counts the changes of the page table of one guest.
///
/// The count advances by 2 for a plain shootdown (`leave_old`) and by 1 on `begin_commit` / 1 on
/// `end_commit`, so an odd value marks an active page-table commit window while an even value marks
/// a quiescent generation. A second word records permanent teardown (`stopping`) so lock-free
/// re-entry stops cleanly on guest exit or warm reset.
pub struct Changes(AtomicU64, AtomicU64);

/// One processor of the guest: the last change that it knew when it went into the guest.
pub struct Inside(AtomicU64);

impl Default for Changes {
    fn default() -> Self {
        Self::new()
    }
}

impl Changes {
    pub const fn new() -> Self {
        Self(AtomicU64::new(0), AtomicU64::new(0))
    }

    /// The number of the newest change.
    pub fn newest(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    /// Returns `true` once teardown/reset has frozen lock-free re-entry until `clear_stopping`.
    pub fn is_stopping(&self) -> bool {
        self.1.load(Ordering::SeqCst) != 0
    }

    /// Re-enables lock-free re-entry before a fresh boot or warm reset starts running vCPUs.
    pub fn clear_stopping(&self) {
        self.1.store(0, Ordering::SeqCst);
    }

    /// The caller took entries away. After this call no processor uses them. `interrupt` makes a processor
    /// leave the guest. The caller itself is outside. Returns the number of the change.
    pub fn leave_old<'a>(
        &self,
        processors: impl Iterator<Item = &'a Inside> + Clone,
        mut interrupt: impl FnMut(usize),
    ) -> u64 {
        let change = self.0.fetch_add(2, Ordering::SeqCst) + 2;
        for (index, _) in processors
            .clone()
            .enumerate()
            .filter(|(_, processor)| processor.is_before(change))
        {
            interrupt(index);
        }
        for processor in processors {
            while processor.is_before(change) {
                spin_loop();
            }
        }
        change
    }

    /// Begins a page-table commit window (odd generation) and waits until every running processor
    /// has left the guest. Pair every call with [`Self::end_commit`] after PTE publication + fence.
    pub fn begin_commit<'a>(
        &self,
        processors: impl Iterator<Item = &'a Inside> + Clone,
        mut interrupt: impl FnMut(usize),
    ) -> u64 {
        let change = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        for (index, _) in processors
            .clone()
            .enumerate()
            .filter(|(_, processor)| processor.is_before(change))
        {
            interrupt(index);
        }
        for processor in processors {
            while processor.is_before(change) {
                spin_loop();
            }
        }
        change
    }

    /// Ends the active page-table commit window (advances odd -> even generation) so sibling
    /// processors waiting in [`Inside::reenter_after_shootdown`] may flush their TLB and resume.
    pub fn end_commit(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    /// Marks the guest as stopping/resetting and kicks every processor out of the guest so none
    /// re-enter lock-free until [`Self::clear_stopping`].
    pub fn leave_for_stop<'a>(
        &self,
        processors: impl Iterator<Item = &'a Inside> + Clone,
        interrupt: impl FnMut(usize),
    ) -> u64 {
        self.1.store(1, Ordering::SeqCst);
        self.leave_old(processors, interrupt)
    }
}

impl Default for Inside {
    fn default() -> Self {
        Self::new()
    }
}

impl Inside {
    pub const fn new() -> Self {
        Self(AtomicU64::new(OUTSIDE))
    }

    /// The processor goes into the guest. `known` is the last change for which it flushed its TLB. Returns
    /// `true` when it must flush again as its first step in the guest. An interrupt from now on must end the
    /// run, so the caller keeps interrupts off.
    #[must_use]
    pub fn enter(&self, changes: &Changes, known: &mut u64) -> bool {
        // The other side raises the count and then reads this word. This side writes the word and then reads
        // the count. So at least one side sees the other one. Both orders must be `SeqCst`.
        self.0.store(*known, Ordering::SeqCst);
        let newest = changes.newest();
        let is_new = newest != *known;
        if is_new {
            *known = newest;
            self.0.store(newest, Ordering::Release);
        }
        is_new
    }

    /// Re-enters the guest without holding the VM lock after stepping outside for a page-table
    /// shootdown. Spins through any active `begin_commit..end_commit` window, re-checks under a
    /// Dekker `SeqCst` pair so a racing commit can never overlap guest execution, and returns
    /// `Some(need_tlb_flush)` once safely back inside or `None` if teardown/reset started (leaving
    /// this processor outside).
    #[must_use]
    pub fn reenter_after_shootdown(&self, changes: &Changes, known: &mut u64) -> Option<bool> {
        loop {
            while (changes.0.load(Ordering::SeqCst) & 1) != 0 {
                spin_loop();
            }
            if changes.is_stopping() {
                return None;
            }
            self.0.store(*known, Ordering::SeqCst);
            let newest = changes.0.load(Ordering::SeqCst);
            if changes.is_stopping() {
                self.leave();
                return None;
            }
            if (newest & 1) != 0 {
                self.leave();
                continue;
            }
            let is_new = newest != *known;
            if is_new {
                *known = newest;
                self.0.store(newest, Ordering::Release);
            }
            return Some(is_new);
        }
    }

    /// The processor left the guest. It calls this before it takes a lock.
    pub fn leave(&self) {
        self.0.store(OUTSIDE, Ordering::Release);
    }

    fn is_before(&self, change: u64) -> bool {
        self.0.load(Ordering::SeqCst) < change
    }
}

/// Gives one `entry` of the table a new value and returns the old one. No processor may use the old value when
/// `leave_old` returns, see [`Changes::leave_old`].
pub fn replace(entry: &AtomicU64, new: u64, leave_old: impl FnOnce()) -> u64 {
    let old = entry.swap(0, Ordering::SeqCst);
    leave_old();
    entry.store(new, Ordering::Release);
    old
}

#[cfg(test)]
mod tests;
