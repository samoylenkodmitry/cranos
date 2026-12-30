use alloc::string::String;

use cranos_runtime::storage_rpc::FreezeVfsAction;
use cranos_runtime::vm_snapshot::SnapshotImage;

pub(crate) struct SmpSnapshotCaptureCfg {
    pub app_key: String,
    pub image: SnapshotImage,
    /// Without copies the guest still writes its files before CranOS ends it.
    pub copies: bool,
}

pub(in crate::svm_smp) struct PooledCaptureArgs<'a> {
    pub(in crate::svm_smp) copy: bool,
    pub(in crate::svm_smp) saved_home: Option<u64>,
    pub(in crate::svm_smp) vfs_action: FreezeVfsAction,
    pub(in crate::svm_smp) capture_cfg: Option<&'a SmpSnapshotCaptureCfg>,
    pub(in crate::svm_smp) t0: u64,
}
