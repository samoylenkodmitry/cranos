//! Work of a guest on another core for the desktop core.
//!
//! A guest runs on a core of the pool, so the desktop goes on beside it. The guest calls [`on_desktop`] for a
//! part of CranOS that only the desktop core may use, such as a drive.
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::Poll;

use crate::read_later::read_later;
use crate::smp;
use crate::sync::SpinMutex;
use crate::{core_tls, nvme};

const READ_NS: u64 = 1_000_000;
const BETWEEN_LOOKS_NS: u64 = 100_000;

fn sleep(ns: u64) {
    let ticks = u64::from(smp::ap_lapic_ticks_per_ms()) * ns / 1_000_000;
    if ticks > 0 {
        smp::arm_ap_oneshot_timer_ticks(ticks as u32);
        smp::enter_deep_idle_sti();
        smp::restore_ap_periodic_timer();
    }
}

struct Call {
    work: *mut (dyn FnMut() + 'static),
    done: *const AtomicBool,
}

// SAFETY: `on_desktop` takes only work that can go to another core.
unsafe impl Send for Call {}

static CALLS: SpinMutex<Vec<Call>> = SpinMutex::new(Vec::new());
static HAS_CALLS: AtomicBool = AtomicBool::new(false);

/// Runs the work on the desktop core and waits for its end. The caller holds no lock that the desktop uses.
pub fn on_desktop<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    if core_tls::is_bsp() {
        return work();
    }
    let (mut work, mut result) = (Some(work), None);
    let mut call = || result = work.take().map(|work| work());
    let done = AtomicBool::new(false);
    let call: *mut (dyn FnMut() + '_) = &mut call;
    // SAFETY: only the lifetime changes. This function leaves after the last use of both pointers.
    let work = unsafe {
        core::mem::transmute::<*mut (dyn FnMut() + '_), *mut (dyn FnMut() + 'static)>(call)
    };
    {
        let mut calls = CALLS.lock();
        calls.push(Call { work, done: &done });
        HAS_CALLS.store(true, Ordering::Release);
    }
    smp::wake_bsp();
    while !done.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    result.expect("the desktop core did the work")
}

/// Runs a reader of a disk like [`on_desktop`]. The desktop goes on while a slow disk works. The reader can run
/// many times.
pub fn read_on_desktop<T: Send>(mut reader: impl FnMut() -> T + Send) -> T {
    // The desktop core runs the guest, so nobody else can wait for the disk.
    if core_tls::is_bsp() {
        return reader();
    }
    let mut read: Pin<Box<dyn Future<Output = T> + Send + '_>> = Box::pin(read_later(reader));
    let mut wait = READ_NS;
    loop {
        if let Poll::Ready(result) = on_desktop(|| nvme::poll_for(&mut read, wait)) {
            return result;
        }
        wait = 0;
        sleep(BETWEEN_LOOKS_NS);
    }
}

/// The desktop core does the work that other cores wait for.
pub fn serve_calls() {
    while HAS_CALLS.load(Ordering::Acquire) {
        let calls = {
            let mut guard = CALLS.lock();
            HAS_CALLS.store(false, Ordering::Release);
            core::mem::take(&mut *guard)
        };
        if calls.is_empty() {
            return;
        }
        for call in calls {
            // SAFETY: the other core waits for `done`, so both places are still there.
            unsafe {
                (*call.work)();
                (*call.done).store(true, Ordering::Release);
            }
        }
    }
}
