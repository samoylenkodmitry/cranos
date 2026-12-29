mod channels;
mod consts;
mod reservation;
mod slab;
mod stats;
mod table;

pub use channels::{
    SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, any_smp_app_pending,
    for_each_pending_smp_app_instance, waits_for_disk,
};
pub(super) use channels::{SMP_VFS_PENDING, any_other_smp_app_pending, has_disk_request};
pub(crate) use consts::SmpSlot;
pub(super) use consts::{
    BASE_MISC1_INTERCEPTS, HALT_POLL_MAX_US, HALT_POLL_START_US, INTERCEPT_VINTR, LAPIC_BASE,
    LAPIC_END, SERVICE_WAIT_US, V_IRQ_ARM, VMEXIT_VINTR, VcpuDmaPages,
};
pub(crate) use reservation::SmpVcpuReservation;
pub(super) use reservation::{ReservationMode, ensure_vcpu_dma_pages};
pub(crate) use slab::ChunkedSlab;
pub(super) use stats::{
    AtomicExitStats, ExitStat, LocalExitCounts, PAGE_WAITS, SMP_EXIT_STATS, SMP_SVC_EXIT_STATS,
};
pub(crate) use stats::{
    clear_smp_service_stats_flag, exit_stats_snap, page_waits_snap, record_ipi_skipped,
    smp_service_exit_stats_snap,
};
pub(super) use table::{SMP_SVC_DONE, SMP_SVC_STATS_READY, app_slot_entry, try_app_slot_entry};
pub use table::{
    active_app_surface, give_order, release_smp_app_slot, save_order, set_background, set_ending,
    set_still, try_acquire_smp_app_slot, waits_for_memory, works_now,
};
pub(crate) use table::{
    is_smp_service_active, is_smp_service_done, release_smp_slot_for, try_acquire_smp_slot_for,
    wake_app_vcpu0,
};
