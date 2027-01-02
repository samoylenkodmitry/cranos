use cranos_runtime::guest::{SlotState, Turn};

use crate::cpu;

use super::slots::{APP_SLOTS, gpu_service_slot, guests, storage_service_slot};

// Poll one runnable job per desktop pass. An idle X11 client cannot suppress
// a compiler or another app. Every guest restores the host before yielding.
pub fn poll_guest() -> bool {
    crate::gpu_bridge::poll_waiting_fences();
    let dedicated_ap = crate::gpu_bridge::is_service_dedicated_ap();
    let mut serviced_ap_bsp = false;
    if dedicated_ap || crate::gpu_bridge::is_direct_gpu_active() {
        crate::gpu_bridge::drain_pending_fb_updates();
    }
    if dedicated_ap {
        if crate::svm::gpu_service_ap_needs_bsp_tick() {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                serviced_ap_bsp = true;
            }
        } else if !crate::gpu_bridge::is_service_ready() {
            serviced_ap_bsp = true;
        }
    }
    for (index, service) in crate::storage_bridge::services().iter().enumerate() {
        let mut storage = storage_service_slot(index);
        if storage.busy() && service.needs_poll() {
            storage.tick(cpu::now_nanos);
            serviced_ap_bsp = true;
        }
    }
    if crate::svm_smp::any_smp_app_pending() {
        let mut jobs = guests();
        crate::svm_smp::for_each_pending_smp_app_instance(|smp_id| {
            for slot in jobs.apps.iter_mut() {
                if slot.running_id() == Some(smp_id) {
                    slot.tick(cpu::now_nanos);
                    serviced_ap_bsp = true;
                    break;
                }
            }
        });
    }
    let slot_ids = {
        let jobs = guests();
        let mut ids = [None; APP_SLOTS + 1];
        for (i, slot) in jobs.apps.iter().enumerate() {
            ids[i] = slot.running_id();
        }
        ids[APP_SLOTS] = jobs.build.running_id();
        ids
    };
    let mut slot_states = [SlotState::Idle; APP_SLOTS + 1];
    for (i, id) in slot_ids.into_iter().enumerate() {
        let Some(id) = id else { continue };
        let app = i < APP_SLOTS;
        if crate::live_window::sleeping(id, app) {
            continue;
        }
        slot_states[i] = if app && crate::gpu_bridge::guest_has_ready_reply_for_instance(id) {
            SlotState::GpuReplyReady
        } else {
            SlotState::Runnable
        };
    }
    let gpu_busy = gpu_service_slot().busy() && !dedicated_ap;
    let service_needs_poll = gpu_busy && crate::gpu_bridge::service_needs_poll();
    let service_has_urgent_tx = gpu_busy && crate::gpu_bridge::has_urgent_service_work();
    let turn = guests().picker.pick(
        gpu_busy,
        service_needs_poll,
        service_has_urgent_tx,
        &slot_states,
    );
    match turn {
        Some(Turn::GpuService) => {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                return true;
            }
            serviced_ap_bsp
        }
        Some(Turn::Guest(i)) => {
            let mut jobs = guests();
            if i < APP_SLOTS {
                let slot = &mut jobs.apps[i];
                slot.tick(cpu::now_nanos);
                // Only cancel a suspended guest. The regular slot drop releases
                // its NPT before the lease confirms any outstanding revocations.
                if let Some(id) = slot.running_id()
                    && let Some(hit) = crate::gpu_bridge::pending_cancel_probe(id)
                    && slot.cancel(id, || ())
                {
                    crate::gpu_bridge::record_probe_cancel(hit);
                }
            } else {
                jobs.build.tick(cpu::now_nanos);
            }
            true
        }
        None => serviced_ap_bsp,
    }
}
