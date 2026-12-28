mod guest_state;
mod host_state;
mod instr;
mod msr_ap;
mod probe;

pub(super) use guest_state::{
    ContainerStageConfig, OvmfCowEptLayout, ShadowMsrMap, ZygoteStageConfig,
    format_vtx_probe_err_fields, merge_json_object, vtx_enter_guest,
};
pub use guest_state::{VtxGuestRegs, VtxProbeReport};
pub(super) use host_state::{
    DescriptorTableReg, IrqDisableGuard, VmxRootGuard, capture_host_state, load_gdtr, load_idtr,
    read_cr0, read_cr4, read_gdtr, read_idtr, write_cr0, write_cr4,
};
pub(super) use instr::{AlignedPage4K, alloc_zeroed_page_4k};
pub use instr::{
    InveptKind, InvvpidKind, VmxInstrError, VmxRegion, invept, invvpid, vmclear, vmptrld, vmread,
    vmwrite, vmxoff, vmxon,
};
pub(super) use msr_ap::{
    GuestSyscallMsrGuard, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, is_canonical_addr,
};
pub(super) use probe::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, MAX_EPT_TABLE_PAGES,
    PROGRAM_VTX_LINUX_CMDLINE, PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU, VTX_GUEST_KERNEL_ID,
    VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_BZIMAGE_BYTES, VTX_LINUX_MAX_INITRD_BYTES,
    VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, VTX_PROBE_MAX_EXITS,
    VTX_PROBE_MAX_IO_BYTES, allocate_vpid, build_vtx_program_zygote_cmdline,
    release_vpid_after_invvpid, vtx_program_stored_base_identity,
};
pub use probe::{VtxProbe, is_supported, probe, virt_status_json};
