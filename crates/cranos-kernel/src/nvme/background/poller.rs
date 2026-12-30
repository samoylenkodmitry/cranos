use core::sync::atomic::Ordering;

use super::super::{NVME_CTRLS, cpu};
use super::state::{ANSWERED, BUSY, LAST_LOOK_NS, NEXT_STEP};

pub(crate) fn poll() -> bool {
    let now = cpu::now_nanos();
    if !BUSY.load(Ordering::Acquire) && now < NEXT_STEP.load(Ordering::Acquire) {
        return false;
    }
    let mut busy = false;
    let mut completed = false;
    let mut next = u64::MAX;
    let ctrls = &raw mut NVME_CTRLS;
    for controller in unsafe { &mut *ctrls } {
        completed |= controller.reap();
        busy |= controller.bulk.is_busy();
        let submitted_io = controller.background.command.is_some();
        let pending_io = controller.progress_io();
        let submitted_admin = controller.background.admin.is_some();
        let pending_admin = controller.progress_admin();
        let pending = pending_io || pending_admin;
        busy |= pending;
        completed |= (submitted_io && !pending_io) || (submitted_admin && !pending_admin);
        if !pending {
            let _ = controller.recover();
            next = next.min(controller.next_step(now));
        }
    }
    BUSY.store(busy, Ordering::Release);
    NEXT_STEP.store(next, Ordering::Release);
    if completed {
        ANSWERED.store(true, Ordering::Release);
    }
    completed
}

pub(crate) fn is_busy() -> bool {
    BUSY.load(Ordering::Acquire)
}

// Returns true when the desktop core has more to do for the disks, so it must not sleep now.
pub(crate) fn ready_before_idle() -> bool {
    if ANSWERED.swap(false, Ordering::AcqRel) {
        return true;
    }
    if !BUSY.load(Ordering::Acquire) {
        return false;
    }
    // A load of saved memory sends its next requests in the next pass.
    let ctrls = &raw const NVME_CTRLS;
    if unsafe { &*ctrls }
        .iter()
        .any(|controller| controller.bulk.is_busy())
    {
        return true;
    }
    let end = cpu::now_nanos() + LAST_LOOK_NS;
    loop {
        if poll() {
            ANSWERED.store(false, Ordering::Release);
            return true;
        }
        if cpu::now_nanos() >= end {
            return false;
        }
        core::hint::spin_loop();
    }
}
