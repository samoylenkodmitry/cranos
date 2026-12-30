use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::Window;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::surface::Binding;

use crate::gpu_bridge::VenusGuestInfo;
use crate::guest_volume::Volume;
use crate::storage_bridge::Service;
use crate::svm::hw::{DisplayBar1InnerGuard, SvmProbePages};
use crate::svm::vm_exec::LocalVenusPump;

use super::super::single_vcpu::{SingleVcpuArgs, run_single_vcpu};
use super::super::smp_exec::{GuestExecOutcome, SmpExecArgs, run_smp_vcpus};
use super::super::vmcb_init::VmcbInitState;

// Field order preserves async cancellation drop order:
//   1. `display_inner_guard` -> 2. `pci_rt` -> 3. `dynamic_npt` -> 4. `mmio_bus`.
pub(super) struct ExecDispatchArgs<'a> {
    pub(super) display_inner_guard: Option<DisplayBar1InnerGuard>,
    pub(super) pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    pub(super) dynamic_npt: Option<crate::npt::NptTable>,
    pub(super) mmio_bus: crate::svm_mmio::MmioBus<'a>,
    pub(super) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(super) smp_vcpus: Option<(
        crate::svm_smp::SmpVcpuReservation,
        Option<crate::svm_mmio::GuestDiskFile>,
    )>,
    pub(super) pages: &'static SvmProbePages,
    pub(super) mem: Arc<GuestMemTable>,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) vmcb_init: VmcbInitState,
    pub(super) entry_gpa: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) window: Option<Window>,
    pub(super) surface: Option<Binding>,
    pub(super) direct_gpu: bool,
    pub(super) gpu_service_ctrl: bool,
    pub(super) storage_service: Option<&'static Service>,
    pub(super) venus_grant: Option<VenusGuestInfo>,
    pub(super) input_events: &'a [u64],
    pub(super) bsp_volume: Option<Volume>,
    pub(super) asked_ns: u64,
    pub(super) cooperative: bool,
    pub(super) linux_gdt: bool,
    pub(super) max_exits: u32,
    pub(super) deadline_ns: Option<u64>,
    pub(super) dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    pub(super) snapshot_capture: Option<String>,
    pub(super) smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(super) snapshot_restore: Option<(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
}

pub(super) async fn dispatch_vcpu_exec<'a>(
    args: ExecDispatchArgs<'a>,
) -> Result<GuestExecOutcome<'a>, String> {
    if let Some((reservation, bsp_blk_ro)) = args.smp_vcpus {
        run_smp_vcpus(SmpExecArgs {
            display_inner_guard: args.display_inner_guard,
            pci_rt: args.pci_rt,
            dynamic_npt: args.dynamic_npt,
            mmio_bus: args.mmio_bus,
            reservation,
            bsp_blk_ro,
            pages: args.pages,
            mem: args.mem,
            sparse_vm_id: args.sparse_vm_id,
            npt_root_pa: args.vmcb_init.npt_root_pa,
            entry_gpa: args.entry_gpa,
            initial_rsi: args.initial_rsi,
            initial_rsp: args.initial_rsp,
            now_tsc: args.vmcb_init.now_tsc,
            window: args.window,
            surface: args.surface,
            direct_gpu: args.direct_gpu,
            gpu_service_ctrl: args.gpu_service_ctrl,
            storage_service: args.storage_service,
            venus_grant: args.venus_grant,
            input_events: args.input_events,
            bsp_volume: args.bsp_volume,
            asked_ns: args.asked_ns,
            snapshot_capture: args.smp_snapshot_capture,
            snapshot_restore: args.snapshot_restore,
        })
        .await
    } else {
        run_single_vcpu(SingleVcpuArgs {
            display_inner_guard: args.display_inner_guard,
            pci_rt: args.pci_rt,
            dynamic_npt: args.dynamic_npt,
            mmio_bus: args.mmio_bus,
            local_venus_pump: args.local_venus_pump,
            pages: args.pages,
            mem: args.mem,
            sparse_vm_id: args.sparse_vm_id,
            window: args.window,
            surface: args.surface,
            gpu_service_ctrl: args.gpu_service_ctrl,
            direct_gpu: args.direct_gpu,
            venus_grant: args.venus_grant,
            cooperative: args.cooperative,
            linux_gdt: args.linux_gdt,
            input_events: args.input_events,
            max_exits: args.max_exits,
            deadline_ns: args.deadline_ns,
            dedicated_ap: args.dedicated_ap,
            snapshot_capture: args.snapshot_capture,
            smp_snapshot_capture: args.smp_snapshot_capture,
            init: args.vmcb_init,
        })
        .await
    }
}
