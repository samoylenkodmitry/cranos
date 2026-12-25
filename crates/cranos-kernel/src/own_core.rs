//! Runs a guest on a core of its own, so the desktop goes on beside it.
//!
//! The desktop core polls [`run`]. It gives the work to a free core and waits for the end of the work. The
//! work calls [`on_desktop`] for a part of CranOS that only the desktop core may use, such as a drive.
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::{Pin, pin};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use crate::read_later::read_later;
use crate::smp::{self, ApHandle};
use crate::sync::SpinMutex;
use crate::{core_tls, cpu, nvme, svm_smp};

/// The other programs keep at least so many cores.
const FOR_PROGRAMS: usize = 3;
/// A key or a packet for the guest wakes no core, so the guest looks for them after this time.
const LONGEST_REST_NS: u64 = 1_000_000;
/// The desktop core gives this time to the first look at a read of the guest. Most reads end in it.
const READ_NS: u64 = 1_000_000;
/// The desktop goes on for this time before its next look at a slow read.
const BETWEEN_LOOKS_NS: u64 = 100_000;

/// The time at which the work goes on when nothing happens before.
pub struct Rest(AtomicU64);

impl Rest {
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// The core of the work can sleep until this time. The desktop core does its other work.
    pub async fn until(&self, ns: u64) {
        self.0.store(ns, Ordering::Release);
        cranos_runtime::checkpoint().await;
    }
}

struct Job<'a, F: Future> {
    work: Pin<&'a mut F>,
    rest: &'a Rest,
    /// Nobody waits for the result any more.
    stop: &'a AtomicBool,
    result: Option<F::Output>,
}

/// The core that runs the work. The memory of the work must stay until this core has left it.
struct Running<'a> {
    core: ApHandle,
    stop: &'a AtomicBool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        while !smp::is_ap_done(self.core) {
            serve_calls();
            core::hint::spin_loop();
        }
        smp::release_dedicated_ap_handle(self.core);
        let _ = svm_smp::ensure_pool_workers_for_demand();
    }
}

/// Runs the work to its end. Without a free core the desktop core runs it in its polls.
pub async fn run<F>(rest: &Rest, work: F) -> F::Output
where
    F: Future + Send,
    F::Output: Send,
{
    let work = pin!(work);
    let Some(core) = free_core().await else {
        crate::kprintln!("[own-core] no core is free, the desktop core runs the guest");
        return work.await;
    };
    let stop = AtomicBool::new(false);
    let mut job = Job { work, rest, stop: &stop, result: None };
    let running = Running { core, stop: &stop };
    // SAFETY: `job` lies in this pinned future. `Running` waits for the core before the future goes away, and
    // nobody else uses `job` before that.
    unsafe { smp::start_dedicated_aps(&[(core, enter::<F>, (&raw mut job).cast())]) };
    while !smp::is_ap_done(core) {
        cranos_runtime::checkpoint().await;
    }
    drop(running);
    job.result.take().expect("the core ends with the work")
}

async fn free_core() -> Option<ApHandle> {
    if svm_smp::shared_pool_capacity_aps() <= FOR_PROGRAMS {
        return None;
    }
    let _claim = svm_smp::reclaim_pool_aps_for_dedicated(1).await;
    smp::alloc_dedicated_ap()
}

extern "C" fn enter<F: Future>(job: *mut ()) {
    // SAFETY: see `run`.
    let job = unsafe { &mut *job.cast::<Job<'_, F>>() };
    cpu::reload_page_tables();
    let mut context = Context::from_waker(Waker::noop());
    while !job.stop.load(Ordering::Acquire) {
        if let Poll::Ready(result) = job.work.as_mut().poll(&mut context) {
            job.result = Some(result);
            break;
        }
        let until = job.rest.0.swap(0, Ordering::AcqRel);
        sleep(until.saturating_sub(cpu::now_nanos()).min(LONGEST_REST_NS));
    }
    smp::wake_bsp();
}

fn sleep(ns: u64) {
    let ticks = u64::from(smp::ap_lapic_ticks_per_ms()) * ns / 1_000_000;
    if ticks > 0 {
        smp::arm_ap_oneshot_timer_ticks(ticks as u32);
        smp::enter_deep_idle_sti();
        smp::restore_ap_periodic_timer();
    }
}

/// Work of another core for the desktop core. Both pointers stay valid until `done` is true.
struct Call {
    work: *mut (dyn FnMut() + 'static),
    done: *const AtomicBool,
}

// SAFETY: `on_desktop` takes only work that can go to another core.
unsafe impl Send for Call {}

static CALLS: SpinMutex<Vec<Call>> = SpinMutex::new(Vec::new());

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
    let work = unsafe { core::mem::transmute::<*mut (dyn FnMut() + '_), *mut (dyn FnMut() + 'static)>(call) };
    CALLS.lock().push(Call { work, done: &done });
    smp::wake_bsp();
    while !done.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    result.expect("the desktop core did the work")
}

/// Runs a reader of a disk like [`on_desktop`]. The desktop goes on while a slow disk works. The reader can run
/// many times.
pub fn read_on_desktop<T: Send>(mut reader: impl FnMut() -> T + Send) -> T {
    // The guest has no core of its own, so nobody else can wait for the disk.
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
    loop {
        let calls = core::mem::take(&mut *CALLS.lock());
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
