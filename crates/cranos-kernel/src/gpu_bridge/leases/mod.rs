mod host_nvenc;
mod lifecycle;
mod shaders;
mod status;
mod venus;

pub use host_nvenc::{
    HostVrServiceLease, acquire_host_vr_service, host_nvenc_alloc_slot, host_nvenc_encode_slot,
    host_nvenc_free_slot, host_nvenc_init, host_nvenc_shutdown, host_nvenc_write_slot_rows,
    is_host_nvenc_available, pop_host_nvenc_event,
};
pub use lifecycle::{
    attach_service_backing, is_service_stopping, notify_service_vm_exited_for, update_service_bar1,
};
pub(super) use shaders::READY_SHADERS;
pub use shaders::{retain_containers, take_ready_shaders, waits_for_shaders};
pub(super) use status::DisplayCancel;
pub use status::{
    active_venus_client_count, arm_cancel_probe, desktop_status, free_client_places,
    guest_has_ready_reply_for_instance, guest_needs_wakeup, guest_reply_epoch, has_active_clients,
    has_service_tx, has_urgent_service_work, is_service_ready, nvenc_budget_state,
    pending_cancel_probe, record_probe_cancel, service_port_ready, service_tx_epoch,
};
pub(super) use venus::AcquireGuard;
pub use venus::{VenusClientLease, acquire_venus_client};
