//! Allocation-free, bounded waiter-table futex implementation for `hermit-abi`.
//!
//! Matches `hermit-abi-0.5.3` (`sys_futex_wait` / `sys_futex_wake`):
//! - Serializes expected-value recheck and waiter registration against wakes so
//!   no wake is lost and wakes on an unchanged word (or ABA) still release waiters.
//! - Resolves timeout versus wake exactly once under the table lock, returning
//!   the exact count of waiters woken and freeing slots immediately on return.
//! - Zero heap allocation, zero TLS dependency, zero logging recursion.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering, fence};

/// Flag for [`FutexTable::wait`] indicating `timeout` is relative to `now_ns`.
pub const FUTEX_RELATIVE_TIMEOUT: u32 = 1;
/// Invalid argument (`hermit_abi::errno::EINVAL`).
pub const EINVAL: i32 = 22;
/// Timed out (`hermit_abi::errno::ETIMEDOUT`).
pub const ETIMEDOUT: i32 = 110;

const NSEC_PER_SEC: u128 = 1_000_000_000;

const STATE_FREE: u8 = 0;
const STATE_WAITING: u8 = 1;
const STATE_WOKEN: u8 = 2;

/// Layout-compatible with `hermit_abi::timespec` (`tv_sec: i64, tv_nsec: i32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i32,
}

struct WaiterSlot {
    state: AtomicU8,
    addr: UnsafeCell<usize>,
    seq: UnsafeCell<u64>,
}

impl WaiterSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(STATE_FREE),
            addr: UnsafeCell::new(0),
            seq: UnsafeCell::new(0),
        }
    }
}

// Fair FIFO ticket spinlock preventing cross-CCX/CCD starvation under heavy
// multi-core contention (e.g., a hot `waiting_on()` poller alongside `wait()`).
struct TableLock {
    next_ticket: AtomicU32,
    now_serving: AtomicU32,
}

impl TableLock {
    const fn new() -> Self {
        Self {
            next_ticket: AtomicU32::new(0),
            now_serving: AtomicU32::new(0),
        }
    }

    #[inline]
    fn lock(&self) {
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        while self.now_serving.load(Ordering::Acquire) != ticket {
            core::hint::spin_loop();
        }
        // Full barrier so store-then-wake / load-then-wait pairs stay ordered on weak memory models.
        fence(Ordering::SeqCst);
    }

    #[inline]
    fn unlock(&self) {
        let next = self.now_serving.load(Ordering::Relaxed).wrapping_add(1);
        self.now_serving.store(next, Ordering::Release);
    }
}

/// Fixed-capacity futex wait queue shared across cores.
pub struct FutexTable<const N: usize> {
    active_wait_ops: AtomicU32,
    lock: TableLock,
    next_seq: UnsafeCell<u64>,
    occupied: UnsafeCell<usize>,
    waiting_total: UnsafeCell<usize>,
    high_water: UnsafeCell<usize>,
    free_hint: UnsafeCell<usize>,
    slots: [WaiterSlot; N],
}

// SAFETY: All interior mutable fields (`next_seq`, `occupied`, `waiting_total`,
// `high_water`, `free_hint`, `slot.addr`, `slot.seq`) are accessed exclusively
// while holding `self.lock`, and `active_wait_ops` + `slot.state` are atomic.
unsafe impl<const N: usize> Sync for FutexTable<N> {}

struct WaitOpGuard<'a>(&'a AtomicU32);

impl Drop for WaitOpGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl<const N: usize> FutexTable<N> {
    pub const fn new() -> Self {
        Self {
            active_wait_ops: AtomicU32::new(0),
            lock: TableLock::new(),
            next_seq: UnsafeCell::new(1),
            occupied: UnsafeCell::new(0),
            waiting_total: UnsafeCell::new(0),
            high_water: UnsafeCell::new(0),
            free_hint: UnsafeCell::new(0),
            slots: [const { WaiterSlot::new() }; N],
        }
    }

    /// Parks the caller while `*address == expected`, until woken by [`Self::wake`]
    /// (returns `0`) or until `timeout` elapses (returns `-ETIMEDOUT`).
    ///
    /// Returns `-EINVAL` if `address` is null or unaligned, `flags` contains unknown
    /// bits, or `timeout` has a negative/out-of-range component.
    ///
    /// # Safety
    /// If `address` is non-null and 4-byte aligned, it must be valid for atomic `u32`
    /// reads for the duration of the call.
    pub unsafe fn wait<F>(
        &self,
        address: *const u32,
        expected: u32,
        timeout: Option<Timespec>,
        flags: u32,
        now_ns: F,
    ) -> i32
    where
        F: Fn() -> u64,
    {
        if address.is_null() || !(address as usize).is_multiple_of(core::mem::align_of::<u32>()) {
            return -EINVAL;
        }
        if (flags & !FUTEX_RELATIVE_TIMEOUT) != 0 {
            return -EINVAL;
        }
        let deadline_ns = match timeout {
            None => None,
            Some(ts) => {
                if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
                    return -EINVAL;
                }
                let ts_ns = (ts.tv_sec as u128) * NSEC_PER_SEC + (ts.tv_nsec as u128);
                if (flags & FUTEX_RELATIVE_TIMEOUT) != 0 {
                    Some(u128::from(now_ns()) + ts_ns)
                } else {
                    Some(ts_ns)
                }
            }
        };

        let word = unsafe { &*(address as *const AtomicU32) };
        if word.load(Ordering::Acquire) != expected {
            return 0;
        }

        // Dekker publish before re-reading `word` so a concurrent `wake` cannot miss this waiter.
        self.active_wait_ops.fetch_add(1, Ordering::SeqCst);
        let _wait_guard = WaitOpGuard(&self.active_wait_ops);
        let key = address as usize;

        // Register a slot atomically with the expected-value recheck under `self.lock`.
        let slot_idx = loop {
            self.lock.lock();
            if word.load(Ordering::SeqCst) != expected {
                self.lock.unlock();
                return 0;
            }
            if let Some(deadline) = deadline_ns
                && u128::from(now_ns()) >= deadline
            {
                self.lock.unlock();
                return -ETIMEDOUT;
            }
            if let Some(idx) = self.alloc_slot_locked(key) {
                self.lock.unlock();
                break idx;
            }
            self.lock.unlock();
            core::hint::spin_loop();
        };

        // Spin outside `self.lock` until woken or deadline elapses.
        loop {
            if self.slots[slot_idx].state.load(Ordering::Acquire) == STATE_WOKEN {
                let _ = self.finish_waiter(slot_idx);
                return 0;
            }
            if let Some(deadline) = deadline_ns
                && u128::from(now_ns()) >= deadline
            {
                let woken = self.finish_waiter(slot_idx);
                return if woken { 0 } else { -ETIMEDOUT };
            }
            core::hint::spin_loop();
        }
    }

    /// Wakes up to `count` waiters registered on `address` (FIFO order).
    /// Returns the actual number of waiters woken, or `-EINVAL` on invalid arguments.
    pub fn wake(&self, address: *const u32, count: i32) -> i32 {
        if address.is_null()
            || !(address as usize).is_multiple_of(core::mem::align_of::<u32>())
            || count < 0
        {
            return -EINVAL;
        }
        if count == 0 {
            return 0;
        }

        // Dekker check paired with `wait`'s `SeqCst` increment before its `word` recheck.
        fence(Ordering::SeqCst);
        if self.active_wait_ops.load(Ordering::SeqCst) == 0 {
            return 0;
        }

        let key = address as usize;
        self.lock.lock();
        let waiting_total = unsafe { *self.waiting_total.get() };
        if waiting_total == 0 {
            self.lock.unlock();
            return 0;
        }
        let hw = unsafe { *self.high_water.get() };
        let limit = count as usize;
        let mut woken = 0i32;

        if limit >= hw || limit >= waiting_total {
            for slot in &self.slots[..hw] {
                if slot.state.load(Ordering::Relaxed) == STATE_WAITING
                    && unsafe { *slot.addr.get() } == key
                {
                    slot.state.store(STATE_WOKEN, Ordering::Release);
                    woken = woken.saturating_add(1);
                }
            }
        } else if limit == 1 {
            let mut best_idx: Option<usize> = None;
            let mut best_seq = u64::MAX;
            for (idx, slot) in self.slots[..hw].iter().enumerate() {
                if slot.state.load(Ordering::Relaxed) == STATE_WAITING
                    && unsafe { *slot.addr.get() } == key
                {
                    let seq = unsafe { *slot.seq.get() };
                    if seq < best_seq {
                        best_seq = seq;
                        best_idx = Some(idx);
                    }
                }
            }
            if let Some(idx) = best_idx {
                self.slots[idx].state.store(STATE_WOKEN, Ordering::Release);
                woken = 1;
            }
        } else if limit <= 16 {
            let mut best = [(u64::MAX, 0usize); 16];
            let mut best_len = 0usize;
            for (idx, slot) in self.slots[..hw].iter().enumerate() {
                if slot.state.load(Ordering::Relaxed) == STATE_WAITING
                    && unsafe { *slot.addr.get() } == key
                {
                    let seq = unsafe { *slot.seq.get() };
                    if best_len < limit || seq < best[best_len - 1].0 {
                        let mut pos = best_len.min(limit - 1);
                        if best_len < limit {
                            best_len += 1;
                        }
                        while pos > 0 && seq < best[pos - 1].0 {
                            best[pos] = best[pos - 1];
                            pos -= 1;
                        }
                        best[pos] = (seq, idx);
                    }
                }
            }
            for &(_, idx) in &best[..best_len] {
                self.slots[idx].state.store(STATE_WOKEN, Ordering::Release);
                woken = woken.saturating_add(1);
            }
        } else {
            while woken < count {
                let mut best_idx: Option<usize> = None;
                let mut best_seq = u64::MAX;
                for (idx, slot) in self.slots[..hw].iter().enumerate() {
                    if slot.state.load(Ordering::Relaxed) == STATE_WAITING
                        && unsafe { *slot.addr.get() } == key
                    {
                        let seq = unsafe { *slot.seq.get() };
                        if seq < best_seq {
                            best_seq = seq;
                            best_idx = Some(idx);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                self.slots[idx].state.store(STATE_WOKEN, Ordering::Release);
                woken = woken.saturating_add(1);
            }
        }

        unsafe {
            *self.waiting_total.get() = waiting_total.saturating_sub(woken as usize);
        }
        self.lock.unlock();
        woken
    }

    /// Number of currently occupied waiter slots (for diagnostics and leak assertions).
    pub fn active_waiters(&self) -> usize {
        self.lock.lock();
        let count = unsafe { *self.occupied.get() };
        self.lock.unlock();
        count
    }

    /// Number of `STATE_WAITING` waiters currently parked on `address`.
    pub fn waiting_on(&self, address: *const u32) -> usize {
        fence(Ordering::SeqCst);
        if self.active_wait_ops.load(Ordering::SeqCst) == 0 {
            return 0;
        }
        let key = address as usize;
        self.lock.lock();
        if unsafe { *self.waiting_total.get() } == 0 {
            self.lock.unlock();
            return 0;
        }
        let hw = unsafe { *self.high_water.get() };
        let mut count = 0usize;
        for slot in &self.slots[..hw] {
            if slot.state.load(Ordering::Relaxed) == STATE_WAITING
                && unsafe { *slot.addr.get() } == key
            {
                count += 1;
            }
        }
        self.lock.unlock();
        count
    }

    fn alloc_slot_locked(&self, key: usize) -> Option<usize> {
        let occupied = unsafe { *self.occupied.get() };
        if occupied >= N {
            return None;
        }
        let start = unsafe { *self.free_hint.get() }.min(N);
        let idx = (start..N)
            .chain(0..start)
            .find(|&i| self.slots[i].state.load(Ordering::Relaxed) == STATE_FREE)?;
        let slot = &self.slots[idx];
        let seq = unsafe {
            let s = *self.next_seq.get();
            *self.next_seq.get() = s.wrapping_add(1).max(1);
            s
        };
        unsafe {
            *slot.addr.get() = key;
            *slot.seq.get() = seq;
            *self.occupied.get() = occupied + 1;
            *self.waiting_total.get() += 1;
            let hw = self.high_water.get();
            if idx + 1 > *hw {
                *hw = idx + 1;
            }
            *self.free_hint.get() = if idx + 1 < N { idx + 1 } else { 0 };
        }
        slot.state.store(STATE_WAITING, Ordering::Release);
        Some(idx)
    }

    fn finish_waiter(&self, idx: usize) -> bool {
        self.lock.lock();
        let slot = &self.slots[idx];
        let woken = slot.state.load(Ordering::Acquire) == STATE_WOKEN;
        unsafe {
            *slot.addr.get() = 0;
            *slot.seq.get() = 0;
        }
        slot.state.store(STATE_FREE, Ordering::Release);
        unsafe {
            let occ = self.occupied.get();
            *occ = (*occ).saturating_sub(1);
            if !woken {
                let wt = self.waiting_total.get();
                *wt = (*wt).saturating_sub(1);
            }
            let hint = self.free_hint.get();
            if idx < *hint {
                *hint = idx;
            }
            let hw = self.high_water.get();
            if idx + 1 == *hw {
                let mut next_hw = *hw;
                while next_hw > 0
                    && self.slots[next_hw - 1].state.load(Ordering::Relaxed) == STATE_FREE
                {
                    next_hw -= 1;
                }
                *hw = next_hw;
            }
        }
        self.lock.unlock();
        woken
    }
}

impl<const N: usize> Default for FutexTable<N> {
    fn default() -> Self {
        Self::new()
    }
}
