use alloc::{string::String, vec::Vec};

use crate::cpu;

use super::super::spawn::execute_automated_rollback;
use super::super::state::supervisor;
use super::restart::{poll_boot_autostart, poll_due_restarts};
use super::step::step_one_service;

// Cooperatively ticks boot service autostart, due crash-restart backoffs, and active persistent
// Ring-3 driver services. Returns `true` ONLY when active work (boot queue, due restart, startup
// burst, or pending/in-flight IPC) needs immediate continuation without entering HLT idle.
pub(crate) fn poll() -> bool {
    let mut sup = supervisor();
    let now_ns = cpu::now_nanos();
    let mut busy = false;

    poll_boot_autostart(&mut sup, &mut busy);
    poll_due_restarts(&mut sup, now_ns, &mut busy);

    // Round-robin step running services without allocating a key vector on every tick.
    let total = sup.services.len();
    if total == 0 {
        return busy;
    }
    let start_idx = sup.rr_cursor % total;
    sup.rr_cursor = sup.rr_cursor.wrapping_add(1);

    let sup_inner = &mut *sup;
    let teardown_scratch = &mut sup_inner.teardown_scratch;
    let mut pending_rollbacks: Vec<(String, u64)> = Vec::new();
    for svc in sup_inner.services[start_idx..].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }
    for svc in sup_inner.services[..start_idx].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }

    drop(sup);

    // Execute automated watchdog rollbacks strictly outside the `SERVICES` lock to preserve the
    // `SERVICES -> HOST` lock ordering and keep ESP FAT32 persistence lock-free.
    for (name, watchdog_ns) in pending_rollbacks {
        if execute_automated_rollback(&name, watchdog_ns) {
            busy = true;
        }
    }

    busy
}
