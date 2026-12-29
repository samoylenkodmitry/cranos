//! Multi-vCPU AP-core AMD `SVM` execution engine for Linux guest applications.
//!
//! Runs `2..=8` guest vCPUs concurrently on dedicated physical AP cores reserved via
//! [`crate::smp::alloc_dedicated_ap`], leaving Core 0 (BSP) free for CranOS desktop,
//! network, USB, storage, and host-side proxy service. Works identically for both
//! Shared Venus (`render=venus+vcpus=N`) and Exclusive Direct-GPU (`render=direct+vcpus=N`).

mod channels;
pub(crate) mod direct_vfs;
mod launch;
mod pool;
mod shared;
mod slots;
mod snapshot;
mod vcpu;
mod vcpu_loop;

use channels::{BspPendingVfs, wake_vcpu_mask};
pub(crate) use launch::{SmpRunArgs, run_smp_guest};
pub(crate) use pool::{
    Attached, PooledGuest, Turn, core_waits_json, ensure_pool_workers_for_demand,
    reap_drained_workers, reap_drained_workers_if_any, vcpu_pool_stats_json, wake_sleeper,
    wake_vm_vcpu as wake_processor, wanted_clock,
};
pub use pool::{
    LlmComputePoolClaim, guests_run, reclaim_idle_pool_aps_nonblocking,
    reclaim_pool_aps_for_dedicated, shared_pool_capacity_aps,
};
pub(crate) use shared::SmpDevices;
use shared::SmpShared;
use slots::SMP_VFS_PENDING;
pub(crate) use slots::{
    ChunkedSlab, SmpSlot, SmpVcpuReservation, clear_smp_service_stats_flag, exit_stats_snap,
    is_smp_service_active, is_smp_service_done, page_waits_snap, record_ipi_skipped,
    release_smp_slot_for, smp_service_exit_stats_snap, try_acquire_smp_slot_for, wake_app_vcpu0,
};
pub use slots::{
    SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, active_app_surface, any_smp_app_pending,
    for_each_pending_smp_app_instance, give_order, release_smp_app_slot, save_order,
    set_background, set_ending, set_still, try_acquire_smp_app_slot, waits_for_disk,
    waits_for_memory, works_now,
};
pub(crate) use snapshot::SmpSnapshotCaptureCfg;
pub(crate) use vcpu::ApHostTimer;
use vcpu::{ApHostContext, VcpuExecContext, VcpuSliceResult};
use vcpu_loop::run_vcpu_slice;
