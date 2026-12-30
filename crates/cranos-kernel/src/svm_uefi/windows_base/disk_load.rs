use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, Waker};

use crate::cpu;
use crate::kprintln;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::system::Missing;

use super::super::api::UefiVmLaunchConfig;
use super::super::stored;
use super::state::{BASE, EMPTY_NS};

type Load = Pin<Box<dyn Future<Output = Result<(), Missing>> + Send>>;

static LOAD: SpinMutex<Option<Load>> = SpinMutex::new(None);
static HAS_LOAD: AtomicBool = AtomicBool::new(false);

pub(in super::super) fn is_loading() -> bool {
    HAS_LOAD.load(Ordering::Acquire)
}

pub(super) fn start_load(prep: UefiVmLaunchConfig) {
    *LOAD.lock() = Some(Box::pin(stored::disk::load(prep)));
    HAS_LOAD.store(true, Ordering::Release);
}

pub(super) fn step_load() {
    if !HAS_LOAD.load(Ordering::Acquire) {
        return;
    }
    // The load looks at the programs that wait and at the memory, so it runs without a lock.
    let Some(mut load) = LOAD.lock().take() else {
        HAS_LOAD.store(false, Ordering::Release);
        return;
    };
    let Poll::Ready(result) = load.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        *LOAD.lock() = Some(load);
        return;
    };
    HAS_LOAD.store(false, Ordering::Release);
    let mut base = BASE.lock();
    base.next_look_ns = 0;
    let Err(why) = result else { return };
    kprintln!("[windows-base] no Windows from the disk: {}", why.text());
    match why {
        // The next copy takes the place of a useless one.
        Missing::NoCopy | Missing::Useless(_) | Missing::Unfit => {}
        // The copy on the disk is good. Nobody waits, so it can come later.
        Missing::NotNow(_) if base.wanted.is_none() => {
            base.disk_asked = false;
            base.next_load_ns = cpu::now_nanos() + EMPTY_NS;
        }
        Missing::NotNow(_) => {}
    }
}
