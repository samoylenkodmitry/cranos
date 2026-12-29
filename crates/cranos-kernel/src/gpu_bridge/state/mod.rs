mod direct_gpu;
mod hints;
mod service;
mod telemetry;
mod wake;

pub(super) use direct_gpu::DIRECT_GPU_OWNER;
pub use direct_gpu::{
    acquire_direct_gpu, drain_pending_fb_updates, is_direct_gpu_active, is_service_stopping_for,
    leave_direct_gpu, prewarm_service_if_idle, record_active_service_bar1_generation,
    update_direct_gpu_bar1,
};
pub use hints::has_guest_work_for_grant;
pub(super) use hints::{
    FENCE_POLL_QUIET_UNTIL_NS, GUEST_HINTS_OVERFLOW, GUEST_NVENC_READY_GENS,
    GUEST_VR_BUS_READY_GENS, HOST_SLOT_ACTIVE_WRITERS, LAST_RENDERER_DRAIN,
    SERVICE_ACTIVE_CLIENTS_HINT, SERVICE_HC_WAKE_ARMED, SERVICE_READY_HINT, SERVICE_STOPPING_HINT,
    SERVICE_TX_HINT, SERVICE_VENUS_CLIENT_COUNT, SERVICE_WAITING_FENCES_HINT, VR_BUS_CLIENT_COUNT,
    guest_slot_ready, lock_state, lock_state_ro,
};
pub use service::VenusGuestInfo;
pub(super) use service::{
    ActiveService, MAX_VENUS_CLIENTS, ServiceState, VENUS_CLIENT_QUOTA_BYTES, VENUS_SHM_BYTES,
    VENUS_SHM_GUEST_BASE, VrBusPeerState, drain_venus_invalidations, grantable_service_bar1,
    live_nvenc_resource, maybe_begin_renderer_drain, refill_service_tx_buf,
};
pub use wake::{
    arm_service_hypercall_wake, clear_service_hypercall_wake, enable_service_hypercall,
    has_pending_fb_updates, has_service_hypercall_wake, is_service_dedicated_ap,
    is_service_hypercall_active, reset_service_ipi_skipped, service_ipi_skipped,
    service_vcpu0_needs_wake, set_service_dedicated_ap, set_service_polling, set_service_wake_apic,
    set_smp_client_polling, set_smp_client_wake_apic, set_smp_client_wake_target,
    wake_smp_client_vcpu,
};
pub(super) use wake::{
    has_any_smp_client_apic, notify_service_tx_ready, notify_smp_clients_with_ready_work,
};
