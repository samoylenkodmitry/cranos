use cranos_runtime::card_link::{
    CardAnswer, CardError, CardMemory, MemoryKind as CardMemoryKind, OpenCard,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_should_pump_wait, gpu_bridge_wait_deadline_ns,
};
use cranos_runtime::venus_bridge::VenusBridge;

use crate::gpu_bridge::state::{ServiceState, lock_state, lock_state_ro, notify_service_tx_ready};

use super::link_teardown::card_leave;

/// Returns `true` when a healthy GPU-service micro-VM is ready for compute-worker RPCs.
pub fn is_card_service_ready() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && !svc.stopping
                && svc.bridge.as_ref().is_some_and(VenusBridge::is_service_ready)
    )
}

/// Returns `true` when the compute-worker card link is currently open and usable.
pub fn is_card_link_open() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.service_vm_alive && svc.card_link.is_open()
    )
}

/// Returns `true` when no service is active or the compute-worker card link was lost.
pub fn card_is_lost() -> bool {
    match &*lock_state_ro() {
        ServiceState::Idle => true,
        ServiceState::Active(svc) => !svc.service_vm_alive || svc.card_link.is_lost(),
    }
}

/// Returns `true` when no service is active or the compute-worker card link is fully closed.
pub fn is_card_link_closed() -> bool {
    match &*lock_state_ro() {
        ServiceState::Idle => true,
        ServiceState::Active(svc) => !svc.service_vm_alive || svc.card_link.is_closed(),
    }
}

/// Polls once for a pending compute-worker `CardLink` answer without blocking Core 0.
/// Returns `None` while the worker has not yet replied and `deadline_ns` has not passed.
pub fn card_poll_answer(deadline_ns: u64) -> Option<Result<CardAnswer, CardError>> {
    let step = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if let Some(ans) = svc.card_link.answer() {
                    Some(ans)
                } else if !svc.service_vm_alive {
                    Some(Err(CardError::Lost))
                } else {
                    let _ = svc.card_link.has_message();
                    None
                }
            }
            ServiceState::Idle => Some(Err(CardError::Lost)),
        }
    };
    if step.is_some() {
        return step;
    }
    if crate::cpu::now_nanos() >= deadline_ns {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            svc.card_link.timed_out();
        }
        return Some(Err(CardError::Lost));
    }
    None
}

fn wait_card_answer(timeout_ms: u64) -> Result<CardAnswer, CardError> {
    let now0 = crate::cpu::now_nanos();
    let deadline = gpu_bridge_wait_deadline_ns(now0, timeout_ms);
    let mut last_pump = now0;
    loop {
        if let Some(ans) = card_poll_answer(deadline) {
            return ans;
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

/// Starts an asynchronous `CardOpen` RPC on the active GPU-service micro-VM without blocking
/// Core 0. Poll completion with [`card_poll_answer`]; on failure or early abort call
/// [`super::card_leave_start`] / [`super::card_leave_poll`] (or [`card_leave`]) to release the
/// service ref.
pub fn card_open_start() -> Result<(), CardError> {
    crate::kept_cards::end_prepared();
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive
            || svc.stopping
            || crate::fb::is_bar1_teardown_suspended()
            || !svc
                .bridge
                .as_ref()
                .is_some_and(VenusBridge::is_service_ready)
        {
            return Err(CardError::Lost);
        }
        if !svc.card_link.is_closed() {
            return Err(CardError::Busy);
        }
        svc.card_link.open()?;
        if !svc.card_ref_held {
            svc.card_ref_held = true;
            svc.refcount += 1;
        }
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Opens a compute-worker card session on the active GPU-service micro-VM, holding a service
/// reference until [`card_leave`] completes so closing the last Venus app cannot stop the VM.
pub fn card_open(timeout_ms: u64) -> Result<OpenCard, CardError> {
    card_open_start()?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Open(card)) => Ok(card),
        Ok(_) => {
            card_leave(2_000);
            Err(CardError::Lost)
        }
        Err(err) => {
            card_leave(2_000);
            Err(err)
        }
    }
}

/// Starts an asynchronous `CardTake` RPC without blocking Core 0; poll via [`card_poll_answer`].
pub fn card_take_start(kind: CardMemoryKind, bytes: u64) -> Result<(), CardError> {
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive {
            return Err(CardError::Lost);
        }
        svc.card_link.take(kind, bytes)?;
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Requests a card VRAM or shared-RAM allocation from the active compute worker.
pub fn card_take(
    kind: CardMemoryKind,
    bytes: u64,
    timeout_ms: u64,
) -> Result<CardMemory, CardError> {
    card_take_start(kind, bytes)?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Taken(mem)) => Ok(mem),
        Ok(_) => Err(CardError::Lost),
        Err(err) => Err(err),
    }
}

/// Starts an asynchronous `CardGive` RPC without blocking Core 0; poll via [`card_poll_answer`].
pub fn card_give_start(id: u32) -> Result<(), CardError> {
    {
        let mut guard = lock_state();
        let ServiceState::Active(svc) = &mut *guard else {
            return Err(CardError::Lost);
        };
        if !svc.service_vm_alive {
            return Err(CardError::Lost);
        }
        svc.card_link.give(id)?;
        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
    }
    notify_service_tx_ready();
    Ok(())
}

/// Returns a previously allocated card or shared-RAM block to the active compute worker.
pub fn card_give(id: u32, timeout_ms: u64) -> Result<(), CardError> {
    card_give_start(id)?;
    match wait_card_answer(timeout_ms) {
        Ok(CardAnswer::Given) => Ok(()),
        Ok(_) => Err(CardError::Lost),
        Err(err) => Err(err),
    }
}
