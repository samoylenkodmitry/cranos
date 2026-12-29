use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_should_pump_wait, gpu_bridge_wait_deadline_ns,
};
use cranos_runtime::model_arena_reclaim::CardLeavePoll;

use crate::gpu_bridge::display::reset_drm_scanout_state;
use crate::gpu_bridge::state::{ServiceState, lock_state, notify_service_tx_ready};

use super::service_refs::release_ref_locked;

/// Begins non-blocking `CardClose` teardown; poll completion with [`card_leave_poll`].
pub fn card_leave_start() {
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            svc.card_link.leave();
            if svc.card_link.has_message() {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        notify_service_tx_ready();
    }
}

/// Advances non-blocking `CardClose` teardown; returns [`CardLeavePoll::Confirmed`] once the
/// GPU service confirms worker close (or exits/idles), [`CardLeavePoll::TimedOut`] if
/// `deadline_ns` expires before confirmation, or [`CardLeavePoll::Pending`] while still draining.
/// Releases the GPU-service reference once teardown reaches a terminal state.
pub fn card_leave_poll(deadline_ns: u64) -> CardLeavePoll {
    let mut wake_now = false;
    let confirmed = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let had = svc.card_link.pending_message();
                if svc.card_link.is_closed() || !svc.service_vm_alive {
                    true
                } else {
                    if !had && svc.card_link.has_message() {
                        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                        wake_now = true;
                    }
                    false
                }
            }
            ServiceState::Idle => true,
        }
    };
    if wake_now {
        notify_service_tx_ready();
    }
    let outcome = if confirmed {
        CardLeavePoll::Confirmed
    } else if crate::cpu::now_nanos() >= deadline_ns {
        CardLeavePoll::TimedOut
    } else {
        return CardLeavePoll::Pending;
    };
    let (released, started_stopping) = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.card_ref_held => {
                svc.card_ref_held = false;
                let (started, should_reset) = release_ref_locked(svc);
                if should_reset {
                    reset_drm_scanout_state();
                    *guard = ServiceState::Idle;
                }
                (true, started)
            }
            _ => (false, false),
        }
    };
    if started_stopping {
        notify_service_tx_ready();
    }
    if released {
        crate::prepare::look_again();
    }
    outcome
}

/// Closes the active compute-worker session, waiting for all shared memory uses to end and
/// `CardClose` to complete before releasing the GPU-service reference.
pub fn card_leave(timeout_ms: u64) -> CardLeavePoll {
    card_leave_start();
    let now0 = crate::cpu::now_nanos();
    let deadline = gpu_bridge_wait_deadline_ns(now0, timeout_ms);
    let mut last_pump = now0;
    loop {
        let outcome = card_leave_poll(deadline);
        if outcome.is_done() {
            return outcome;
        }
        let now = crate::cpu::now_nanos();
        if gpu_bridge_should_pump_wait(now, last_pump, 4_000_000) {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            last_pump = now;
        }
        crate::tools::tick_gpu_service_once();
        core::hint::spin_loop();
    }
}
