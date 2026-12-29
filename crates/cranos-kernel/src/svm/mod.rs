//! Minimal bare-metal AMD `SVM` (`VMRUN` + `NPT`) Type-1 hypervisor scaffold (Track D).
//!
//! Enables on-demand disposable legacy micro-VMs with zero always-on Linux daemon:
//! - Probes `CPUID 0x8000_0001` (`SVM`) and `0x8000_000A` (`NASID`, `NPT`, `NRIPS`).
//! - Checks `MSR_VM_CR` (`0xC001_0114` `SVMDIS`) without touching AMD-only MSRs on Intel.
//! - Builds a 4-level AMD `NPT` nested page table and 4 KiB `VMCB` (AMD APM Vol 2 App B).
//! - Executes a verified opt-in `VMRUN` guest (`mov eax, 19; add eax, 23; vmmcall`)
//!   inside `clgi; vmrun; stgi` and restores `EFER.SVME` cleanly afterward.

mod guest_run;
mod hw;
mod hypercalls;
pub(crate) mod linux_base;
mod linux_launch;
mod probes;
mod services;
mod storage_guest;
mod vm_exec;

pub(crate) use cranos_runtime::guest::Window;
pub(crate) use cranos_runtime::surface::{
    MAX_SURFACE_H as MAX_VM_WINDOW_H, MAX_SURFACE_W as MAX_VM_WINDOW_W,
};
use hw::{PROGRAM_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE_ONE_CPU};
use hypercalls::MAX_INITRD_BYTES;
use services::{OWN_KERNEL_ID, read_vm_boot_asset, workspace_job_ex};

pub use guest_run::run_candidate_kernel_guest;
pub(crate) use hw::{
    AP_GPU_BLK_CHANNEL, ControlPagesLease, GPU_SERVICE_LINUX_CMDLINE, HostXsaveCaps, LAST_WINDOW_H,
    LAST_WINDOW_PRESENTS, LAST_WINDOW_W, SvmProbePages, Uart16550, XsaveState, execute_vmrun_regs,
    get_or_alloc_pages, handle_guest_xsetbv, probe_host_xsave_avx, rd_u16, rd_u32, rd_u64, rdmsr,
    read_seg, read_vmcb_decode_assist_insn, require_svm_caps, run_vmrun_with_state, wr_u8, wr_u32,
    wr_u64, write_seg, wrmsr,
};
pub use hw::{
    DisposableGuestRam, GuestRegs, VmExecOutput, gpu_service_ap_needs_bsp_tick,
    has_active_vr_guest, is_supported, probe, quiesce_for_warm_handoff, run_vmrun_probe,
};
pub(crate) use hypercalls::{
    DecodedVfsHypercall, EFER_LMA, EFER_LME, EFER_NXE, EFER_SVME, HC_AUDIO_RECV, HC_AUDIO_SEND,
    HC_CANCEL_ON_DISPLAY, HC_CANCEL_ON_UNMAP, HC_CLIPBOARD_GET, HC_CLIPBOARD_POLL,
    HC_CLIPBOARD_PUT, HC_CLOCK, HC_GPU_SVC_RECV, HC_GPU_SVC_SEND, HC_NET_RECV, HC_NET_SEND,
    HC_OPEN_INBOX_POLL, HC_OPEN_INBOX_READ, HC_SHUTDOWN, HC_SURFACE_META, HC_USB_NET_RECV,
    HC_USB_NET_SEND, HC_VENUS_PRESENT, HC_VFS_RO, HC_WINDOW_MARK, HC_WINDOW_META_V2,
    HC_WINDOW_POLL_EVENT, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT, HC_WINDOW_PRESENT_GVA,
    HC_WINDOW_PRESENT_V2, HC_WINDOW_XRGB_GVA, INTERCEPT_XSETBV, MSR_EFER, MSR_VM_HSAVE_PA,
    SAVE_CPL, SAVE_CR0, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_CSTAR, SAVE_DR6, SAVE_DR7,
    SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_FS_BASE, SAVE_G_PAT, SAVE_GDTR, SAVE_GS,
    SAVE_GS_BASE, SAVE_IDTR, SAVE_KERNEL_GS_BASE, SAVE_LDTR, SAVE_LSTAR, SAVE_RAX, SAVE_RFLAGS,
    SAVE_RIP, SAVE_RSP, SAVE_SFMASK, SAVE_SPEC_CTRL, SAVE_SS, SAVE_STAR, SAVE_TR, V_INTR_MASKING,
    VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_CR2, VMCB_CLEAN_CRX, VMCB_CLEAN_INTERCEPTS,
    VMCB_CLEAN_NP, VMCB_CLEAN_TPR_IRQ, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1,
    VMCB_EXITINFO2, VMCB_EXITINTINFO, VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INT_SHADOW,
    VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA,
    VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NEXT_RIP, VMCB_NP_ENABLE, VMCB_TLB_CONTROL,
    VMCB_TSC_OFFSET, VMEXIT_CPUID, VMEXIT_HLT, VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI,
    VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL, VMEXIT_XSETBV, active_single_vcpu_surface,
    decode_vfs_ro_hypercall, fill_alpha_opaque_swar, give_order, handle_clipboard_get,
    handle_clipboard_poll, handle_clipboard_put, handle_gpu_svc_recv, handle_gpu_svc_send,
    handle_open_inbox_poll, handle_open_inbox_read, handle_storage_svc_hello,
    handle_storage_svc_recv, handle_storage_svc_send, handle_vfs_ro_hypercall,
    handle_window_meta_v2, handle_window_present_v2, handle_zygote_event, handle_zygote_hello,
    handle_zygote_recv, inject_user_page_fault, pending_device_irq, save_order, write_vfs_ro_reply,
};
#[cfg(feature = "wgpu-custom")]
pub use linux_launch::exec_workspace_in_linux_vm_with_volumes;
pub use linux_launch::{
    OpenHandoff, Session, TestCard, boot_linux_bzimage_from_ext4, run_installed_with_handoff,
    run_installed_with_handoff_mode,
};
pub use probes::{
    run_long_mode_probe, run_pci_passthrough_probe, run_venus_probe, run_virtio_probe,
    run_window_probe,
};
pub(crate) use services::{GRAPHICS_IMAGE, GRAPHICS_KERNEL_PATH};
pub use services::{GUEST_TOOLS, run_gpu_service_vm, workspace_job_with_volumes};
pub use storage_guest::{
    StorageGuest, capture_linux_snapshot_http, restore_linux_snapshot_http, run_storage_service_vm,
    run_zygote_group_vm, status_json,
};
