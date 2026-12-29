//! Real atomic spinlocks for low-level cross-core synchronization between BSP and AP cores.
//!
//! Used for short, non-blocking critical sections (such as legacy `0xCF8`/`0xCFC` PCI
//! config ports and AP-accessible bridges) where spinning directly without futex parking
//! is required.

use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicU32, Ordering};

/// Places hot cross-core synchronization primitives on dedicated 64-byte cache lines so
/// sibling cores never bounce unrelated read-mostly fields or per-vCPU counters.
#[repr(align(64))]
#[derive(Default)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Fair FIFO ticket spinlock with separate `next` and `serving` `AtomicU32` counters so
/// cross-CCX/CCD cores cannot starve each other under contention and unlock compiles to a
/// single release store without a `LOCK CMPXCHG` retry loop.
#[derive(Default)]
pub struct SpinMutex<T> {
    next: AtomicU32,
    serving: AtomicU32,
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
            next: AtomicU32::new(0),
            serving: AtomicU32::new(0),
            data: UnsafeCell::new(data),
        }
    }

    #[inline]
    pub fn lock(&self) -> SpinMutexGuard<'_, T> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        while self.serving.load(Ordering::Acquire) != ticket {
            core::hint::spin_loop();
        }
        SpinMutexGuard {
            mutex: self,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn try_lock(&self) -> Option<SpinMutexGuard<'_, T>> {
        let serving = self.serving.load(Ordering::Acquire);
        if self.next.load(Ordering::Relaxed) != serving {
            return None;
        }
        self.next
            .compare_exchange(
                serving,
                serving.wrapping_add(1),
                Ordering::Acquire,
                Ordering::Relaxed,
            )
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
        // Only the lock holder writes `serving`, so a plain release store wakes the next ticket
        // without contending on `next` via a `LOCK CMPXCHG` retry loop.
        let next_serving = self.mutex.serving.load(Ordering::Relaxed).wrapping_add(1);
        self.mutex.serving.store(next_serving, Ordering::Release);
    }
}

/// Serializes legacy x86 PCI Type-1 (`0xCF8`/`0xCFC`) config-space accesses across BSP
/// (e.g. AMD SMN temperature sensor in `power.rs`) and AP cores (passthrough GPU config).
pub static PCI_CF8_LOCK: SpinMutex<()> = SpinMutex::new(());
