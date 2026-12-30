use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::storage_bridge::Service;

#[derive(Default)]
pub(in crate::svm) struct RunGuestExtras {
    pub(in crate::svm) asked_ns: u64,
    pub(in crate::svm) demand_premap: Option<(u64, usize)>,
    pub(in crate::svm) storage_service: Option<(
        &'static Service,
        Vec<cranos_runtime::storage_service::LeasedPartitionSlot>,
    )>,
    pub(in crate::svm) snapshot_capture: Option<String>,
    pub(in crate::svm) smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(in crate::svm) snapshot_restore: Option<(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
    pub(in crate::svm) builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    pub(in crate::svm) builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
}
