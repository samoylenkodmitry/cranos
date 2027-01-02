use alloc::string::String;
use alloc::sync::Arc;

use crate::gpu_bridge::VenusGuestInfo;
use crate::svm::hw::{DisplayBar1InnerGuard, SvmProbePages};
use crate::svm::vm_exec::LocalVenusPump;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::Window;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::surface::Binding;

use super::super::vmcb_init::VmcbInitState;

pub(in crate::svm::guest_run) struct SingleVcpuArgs<'a> {
    pub(in crate::svm::guest_run) display_inner_guard: Option<DisplayBar1InnerGuard>,
    pub(in crate::svm::guest_run) pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    pub(in crate::svm::guest_run) dynamic_npt: Option<crate::npt::NptTable>,
    pub(in crate::svm::guest_run) mmio_bus: crate::svm_mmio::MmioBus<'a>,
    pub(in crate::svm::guest_run) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(in crate::svm::guest_run) pages: &'static SvmProbePages,
    pub(in crate::svm::guest_run) mem: Arc<GuestMemTable>,
    pub(in crate::svm::guest_run) sparse_vm_id: Option<SparseVmId>,
    pub(in crate::svm::guest_run) window: Option<Window>,
    pub(in crate::svm::guest_run) surface: Option<Binding>,
    pub(in crate::svm::guest_run) gpu_service_ctrl: bool,
    pub(in crate::svm::guest_run) direct_gpu: bool,
    pub(in crate::svm::guest_run) venus_grant: Option<VenusGuestInfo>,
    pub(in crate::svm::guest_run) cooperative: bool,
    pub(in crate::svm::guest_run) linux_gdt: bool,
    pub(in crate::svm::guest_run) input_events: &'a [u64],
    pub(in crate::svm::guest_run) max_exits: u32,
    pub(in crate::svm::guest_run) deadline_ns: Option<u64>,
    pub(in crate::svm::guest_run) dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    pub(in crate::svm::guest_run) snapshot_capture: Option<String>,
    pub(in crate::svm::guest_run) smp_snapshot_capture:
        Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(in crate::svm::guest_run) init: VmcbInitState,
}
