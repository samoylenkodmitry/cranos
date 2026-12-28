//! On-demand GPU-service micro-VM lifecycle manager and multi-client Venus bridge coordinator
//! (Option A, Milestone 4b).
//!
//! Zero Linux runs at rest. When the first Venus-enabled Linux app launches:
//! 1. CranOS verifies AMD-Vi is not quarantined, probes IVRS, unloads bare-metal GSP/Qwen4 state,
//!    and boots the single on-demand Linux GPU-service micro-VM in the reserved 4th arena slot.
//! 2. Once the GPU-service VM brings up NVIDIA + `cranos_gpu_service` on `0xD000_5000` (IRQ 3)
//!    and completes `OP_HELLO`, each parallel app guest acquires an isolated [`ClientGrant`]
//!    (`OP_CLIENT_OPEN` forks an isolated `virglrenderer` worker per app guest).
//! 3. When the last Venus app guest exits (or is cancelled), all app-guest NPT blob mappings are
//!    retired before signalling the GPU-service micro-VM to exit and run AMD-Vi DMA drain + FLR,
//!    restoring bare-metal GPU ownership with zero Linux left running.

mod card_rpc;
mod display;
mod leases;
pub mod parking;
mod state;
mod transport;
mod vr_bus;

pub use card_rpc::{
    card_give, card_give_start, card_is_lost, card_leave, card_leave_poll, card_leave_start,
    card_open, card_open_start, card_poll_answer, card_take, card_take_start, is_card_link_closed,
    is_card_link_open, is_card_service_ready, push_service_serial, recent_service_serial_lines,
    reset_service_serial, stop_idle_service,
};
pub use display::{
    bar1_race_selftest_json, confirm_guest_npt_unmapped, copy_frame, display_inventory_epoch,
    display_outputs_snapshot, last_venus_present_ns, pop_guest_completion_into_vec,
    present_drm_displays_if_active, quarantine_guest_npt_unmap, request_display_mode,
    request_display_refresh, status_json, submit_guest_cmd, take_display_mode_result,
    take_last_error,
};
pub use leases::{
    HostVrServiceLease, VenusClientLease, acquire_host_vr_service, acquire_venus_client,
    active_venus_client_count, arm_cancel_probe, attach_service_backing, desktop_status,
    free_client_places, guest_has_ready_reply_for_instance, guest_needs_wakeup, guest_reply_epoch,
    has_active_clients, has_service_tx, has_urgent_service_work, host_nvenc_alloc_slot,
    host_nvenc_encode_slot, host_nvenc_free_slot, host_nvenc_init, host_nvenc_shutdown,
    host_nvenc_write_slot_rows, is_host_nvenc_available, is_service_ready, is_service_stopping,
    notify_service_vm_exited_for, nvenc_budget_state, pending_cancel_probe, pop_host_nvenc_event,
    record_probe_cancel, retain_containers, service_port_ready, service_tx_epoch,
    take_ready_shaders, update_service_bar1, waits_for_shaders,
};
pub use state::{
    VenusGuestInfo, acquire_direct_gpu, arm_service_hypercall_wake, clear_service_hypercall_wake,
    drain_pending_fb_updates, enable_service_hypercall, has_guest_work_for_grant,
    has_pending_fb_updates, has_service_hypercall_wake, is_direct_gpu_active,
    is_service_dedicated_ap, is_service_hypercall_active, is_service_stopping_for,
    leave_direct_gpu, prewarm_service_if_idle, record_active_service_bar1_generation,
    reset_service_ipi_skipped, service_ipi_skipped, service_vcpu0_needs_wake,
    set_service_dedicated_ap, set_service_polling, set_service_wake_apic, set_smp_client_polling,
    set_smp_client_wake_apic, set_smp_client_wake_target, update_direct_gpu_bar1,
    wake_smp_client_vcpu,
};
pub use transport::{
    drain_guest_nvenc_tx_into, drain_guest_vr_bus_tx_into, drain_service_tx_into,
    drain_service_tx_into_raw, has_guest_nvenc_tx, has_guest_vr_bus_tx, has_vr_bus_clients,
    poll_waiting_fences, push_guest_nvenc_rx, push_guest_vr_bus_rx, push_service_rx,
    push_service_rx_raw, service_needs_poll,
};
pub use vr_bus::pump_vr_bus;
