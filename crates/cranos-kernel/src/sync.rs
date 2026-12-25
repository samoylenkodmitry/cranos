//! Real atomic spinlocks for low-level cross-core synchronization between BSP and AP cores.
//!
//! Used for short, non-blocking critical sections (such as legacy `0xCF8`/`0xCFC` PCI
//! config ports and AP-accessible bridges) where spinning directly without futex parking
//! is required.

use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicU64, Ordering};

/// Fair FIFO ticket spinlock packed into one `AtomicU64`
/// (upper 32 bits = `next_ticket`, lower 32 bits = `now_serving`) so
/// cross-CCX/CCD cores cannot starve each other under heavy contention.
#[derive(Default)]
pub struct SpinMutex<T> {
    tickets: AtomicU64,
    data: UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for SpinMutex<T> {}
unsafe impl<T: Send> Send for SpinMutex<T> {}

pub struct SpinMutexGuard<'a, T> {
    mutex: &'a SpinMutex<T>,
    // Keep the guard `!Send` so it always unlocks on its acquiring core, while
    // allowing `&SpinMutexGuard<'_, T>` across cores only when `T: Sync`.
    _not_send: PhantomData<*const ()>,
}

// SAFETY: Sharing `&SpinMutexGuard<'_, T>` only exposes `&T` via `Deref`, which is
// sound whenever `T: Sync` (matching `std::sync::MutexGuard`).
unsafe impl<T: Sync> Sync for SpinMutexGuard<'_, T> {}

impl<T> SpinMutex<T> {
    pub const fn new(data: T) -> Self {
        Self {
            tickets: AtomicU64::new(0),
            data: UnsafeCell::new(data),
        }
    }

    #[inline]
    pub fn lock(&self) -> SpinMutexGuard<'_, T> {
        let prev = self.tickets.fetch_add(1u64 << 32, Ordering::Relaxed);
        let ticket = (prev >> 32) as u32;
        while (self.tickets.load(Ordering::Acquire) as u32) != ticket {
            core::hint::spin_loop();
        }
        SpinMutexGuard {
            mutex: self,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn try_lock(&self) -> Option<SpinMutexGuard<'_, T>> {
        let cur = self.tickets.load(Ordering::Relaxed);
        let serving = cur as u32;
        let next = (cur >> 32) as u32;
        if serving != next {
            return None;
        }
        let desired = (u64::from(next.wrapping_add(1)) << 32) | u64::from(serving);
        self.tickets
            .compare_exchange(cur, desired, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| SpinMutexGuard {
                mutex: self,
                _not_send: PhantomData,
            })
    }

    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

impl<T> Deref for SpinMutexGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.mutex.data.get() }
    }
}

impl<T> DerefMut for SpinMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.mutex.data.get() }
    }
}

impl<T> Drop for SpinMutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Advance only the lower 32-bit `now_serving` field with explicit 32-bit wrap
        // so `u32::MAX -> 0` never carries into `next_ticket`.
        let mut cur = self.mutex.tickets.load(Ordering::Relaxed);
        loop {
            let next = cur & 0xFFFF_FFFF_0000_0000;
            let serving = u64::from((cur as u32).wrapping_add(1));
            match self.mutex.tickets.compare_exchange_weak(
                cur,
                next | serving,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Serializes legacy x86 PCI Type-1 (`0xCF8`/`0xCFC`) config-space accesses across BSP
/// (e.g. AMD SMN temperature sensor in `power.rs`) and AP cores (passthrough GPU config).
pub static PCI_CF8_LOCK: SpinMutex<()> = SpinMutex::new(());
