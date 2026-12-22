//! Real atomic spinlocks for low-level cross-core synchronization between BSP and AP cores.
//!
//! Used for short, non-blocking critical sections (such as legacy `0xCF8`/`0xCFC` PCI
//! config ports and AP-accessible bridges) where spinning directly without futex parking
//! is required.

use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, Ordering};

pub struct SpinMutex<T> {
    locked: AtomicBool,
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
            locked: AtomicBool::new(false),
            data: UnsafeCell::new(data),
        }
    }

    #[inline]
    pub fn lock(&self) -> SpinMutexGuard<'_, T> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
        SpinMutexGuard {
            mutex: self,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn try_lock(&self) -> Option<SpinMutexGuard<'_, T>> {
        self.locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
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
        self.mutex.locked.store(false, Ordering::Release);
    }
}

/// Serializes legacy x86 PCI Type-1 (`0xCF8`/`0xCFC`) config-space accesses across BSP
/// (e.g. AMD SMN temperature sensor in `power.rs`) and AP cores (passthrough GPU config).
pub static PCI_CF8_LOCK: SpinMutex<()> = SpinMutex::new(());
