use crate::vr_runtime::{self};
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::card_link::{
    CardAnswer, CardError, CardMemory, MemoryKind as CardMemoryKind, OpenCard,
};
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    gpu_bridge_should_pump_wait, gpu_bridge_wait_deadline_ns,
};
use cranos_runtime::service_log::ServiceSerialRing;
use cranos_runtime::venus_bridge::{GuestNptAction, VenusBridge};

use crate::sync::SpinMutex;

use super::display::*;
use super::state::*;

pub(super) fn close_client_actions(grant: ClientGrant) -> Vec<GuestNptAction> {
    let mut detached_vr_game = false;
    let actions = match &mut *lock_state() {
        ServiceState::Active(svc) => {
            svc.client_bindings.retain(|&(_, g)| g != grant);
            for slot in &mut svc.client_slots {
                if *slot == Some(grant) {
                    *slot = None;
                }
            }
            svc.nvenc.close_client(grant);
            svc.vr_bus.close_client(grant);
            svc.vr_bus_peers.retain(|p| p.grant != grant);
            if svc.vr_bus_attached == Some(grant) {
                svc.vr_bus_attached = None;
                for other in &mut svc.vr_bus_peers {
                    other.last_session_epoch = 0;
                }
                detached_vr_game = true;
            }
            let actions = svc
                .bridge
                .as_mut()
                .and_then(|b| b.close_client(grant).ok())
                .unwrap_or_default();
            drain_venus_invalidations(svc);
            actions
        }
        ServiceState::Idle => Vec::new(),
    };
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
    notify_service_tx_ready();
    actions
}

pub(super) fn release_host_vr_ref_for(instance_id: u64) {
    let mut wake_tx = false;
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                svc.host_vr_refs = svc.host_vr_refs.saturating_sub(1);
                if svc.host_vr_refs == 0
                    && svc.service_vm_alive
                    && svc.host_nvenc.has_any_live_state()
                {
                    let before = svc.host_nvenc.service_tx_count();
                    svc.host_nvenc.begin_teardown_all();
                    if svc.host_nvenc.service_tx_count() > before {
                        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                        wake_tx = true;
                    }
                }
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if wake_tx || started_stopping {
        notify_service_tx_ready();
    }
}

pub(super) fn begin_service_stop(svc: &mut ActiveService) -> bool {
    if svc.stopping {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    svc.host_teardown_start_ns = Some(now_ns);
    if svc.service_vm_alive {
        if let Some(generation) = svc
            .bar1_generation
            .or_else(crate::fb::active_service_bar1_generation)
        {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        }
        if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
            if svc.host_nvenc.has_any_live_state() {
                svc.host_nvenc.begin_teardown_all();
            }
            if !svc.card_link.is_closed() {
                svc.card_link.leave();
                let _ = svc.card_link.has_message();
            }
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        } else if let Some(bridge) = svc.bridge.as_mut() {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
    }
    svc.stopping = true;
    true
}

pub(super) fn release_ref_locked(svc: &mut ActiveService) -> (bool, bool) {
    svc.refcount = svc.refcount.saturating_sub(1);
    let mut started_stopping = false;
    if svc.refcount == 0 {
        // Keep a healthy GPU-service VM resident whenever it owns the host's physical
        // display GPU — including during `ProbingSuspended` before `OP_HELLO` or BSP
        // BAR1 verification completes! Stopping and running PCIe FLR on Turing resets
        // PDISP (eDP/HDMI scanout) and leaves the physical panel permanently dark even
        // after GFW devinit restores CPU BAR1 writes. Keeping it resident lets startup
        // finish cleanly, restores live BAR1 scanout, and eliminates cold GPU start.
        let keep_resident = svc.service_vm_alive
            && svc.failed.is_none()
            && crate::fb::service_owns_physical_display();
        if !keep_resident {
            started_stopping = begin_service_stop(svc);
        }
    }
    (started_stopping, svc.refcount == 0 && !svc.service_vm_alive)
}

/// Explicitly stops an idle resident GPU-service micro-VM when zero clients remain attached.
/// Refuses to stop a healthy display-owning GPU-service unless `force` is `true`, because
/// tearing it down runs PCIe FLR on Turing and resets `PDISP` (blanking eDP/HDMI until reboot).
/// With `force` the closed programs lose the card that they keep, so they start new.
pub fn stop_idle_service(force: bool) -> Result<bool, String> {
    crate::kept_cards::end_prepared();
    let started_stopping = {
        let mut guard = lock_state();
        let (started, should_reset) = match &mut *guard {
            ServiceState::Idle => return Ok(false),
            ServiceState::Active(svc) => {
                let kept = svc.bridge.as_ref().map_or(0, VenusBridge::parked_count);
                if svc.refcount > kept {
                    return Err(String::from(
                        "GPU service has active clients; close them first",
                    ));
                }
                if !force && kept > 0 {
                    return Err(String::from(
                        "closed programs keep the graphics card; end them first, or pass force=true to start them new",
                    ));
                }
                if !force
                    && svc.service_vm_alive
                    && svc.failed.is_none()
                    && crate::fb::service_owns_physical_display()
                {
                    return Err(String::from(
                        "refusing to stop display-owning GPU-service (PCIe FLR blanks physical panel); pass force=true to override",
                    ));
                }
                let started = begin_service_stop(svc);
                (started, !svc.service_vm_alive)
            }
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
        started
    };
    if started_stopping {
        notify_service_tx_ready();
    }
    Ok(started_stopping)
}

pub(super) fn release_client_ref_for(instance_id: u64) {
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if started_stopping {
        notify_service_tx_ready();
    }
}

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

pub(super) fn wait_card_answer(timeout_ms: u64) -> Result<CardAnswer, CardError> {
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
/// [`card_leave_start`] / [`card_leave_poll`] (or [`card_leave`]) to release the service ref.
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
pub fn card_leave_poll(deadline_ns: u64) -> cranos_runtime::model_arena_reclaim::CardLeavePoll {
    use cranos_runtime::model_arena_reclaim::CardLeavePoll;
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

pub(super) static SERVICE_SERIAL: SpinMutex<ServiceSerialRing> =
    SpinMutex::new(ServiceSerialRing::new());

/// Clears the GPU-service serial ring at the start of a fresh micro-VM boot.
pub fn reset_service_serial() {
    SERVICE_SERIAL.lock().reset();
}

/// Feeds raw UART bytes emitted by the running GPU-service micro-VM, echoing critical
/// kernel alerts (such as `NVRM: Xid` MMU faults) immediately to CranOS's console log.
pub fn push_service_serial(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let mut alerts = Vec::new();
    {
        let mut ring = SERVICE_SERIAL.lock();
        ring.push_bytes(bytes, &mut alerts);
    }
    for line in alerts {
        crate::kprintln!("[gpu-service/dmesg] {line}");
    }
}

/// Returns recent completed console lines emitted by the GPU-service micro-VM.
pub fn recent_service_serial_lines() -> Vec<String> {
    SERVICE_SERIAL.lock().recent_lines()
}

/// Closes the active compute-worker session, waiting for all shared memory uses to end and
/// `CardClose` to complete before releasing the GPU-service reference.
pub fn card_leave(timeout_ms: u64) -> cranos_runtime::model_arena_reclaim::CardLeavePoll {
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
