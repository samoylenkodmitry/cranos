mod clipboard_inbox;
mod consts;
mod gpu_svc;
mod guest_io;
mod snap_order;
mod storage_svc;
mod vfs_ro;
mod window_v2;
mod zygote;

pub(crate) use clipboard_inbox::{
    handle_clipboard_get, handle_clipboard_poll, handle_clipboard_put, handle_open_inbox_poll,
    handle_open_inbox_read,
};
pub(crate) use consts::{
    EFER_LMA, EFER_LME, EFER_NXE, EFER_SVME, HC_AUDIO_RECV, HC_AUDIO_SEND, HC_CANCEL_ON_DISPLAY,
    HC_CANCEL_ON_UNMAP, HC_CLIPBOARD_GET, HC_CLIPBOARD_POLL, HC_CLIPBOARD_PUT, HC_CLOCK,
    HC_GPU_SVC_RECV, HC_GPU_SVC_SEND, HC_NET_RECV, HC_NET_SEND, HC_OPEN_INBOX_POLL,
    HC_OPEN_INBOX_READ, HC_SHUTDOWN, HC_SURFACE_META, HC_USB_NET_RECV, HC_USB_NET_SEND,
    HC_VENUS_PRESENT, HC_VFS_RO, HC_WINDOW_MARK, HC_WINDOW_META_V2, HC_WINDOW_POLL_EVENT,
    HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT, HC_WINDOW_PRESENT_GVA, HC_WINDOW_PRESENT_V2,
    HC_WINDOW_XRGB_GVA, INTERCEPT_XSETBV, MSR_EFER, MSR_VM_HSAVE_PA, SAVE_CPL, SAVE_CR0, SAVE_CR2,
    SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_CSTAR, SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES,
    SAVE_FS, SAVE_FS_BASE, SAVE_G_PAT, SAVE_GDTR, SAVE_GS, SAVE_GS_BASE, SAVE_IDTR,
    SAVE_KERNEL_GS_BASE, SAVE_LDTR, SAVE_LSTAR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_RSP,
    SAVE_SFMASK, SAVE_SPEC_CTRL, SAVE_SS, SAVE_STAR, SAVE_TR, V_INTR_MASKING, VMCB_CLEAN,
    VMCB_CLEAN_ALL, VMCB_CLEAN_CR2, VMCB_CLEAN_CRX, VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_NP,
    VMCB_CLEAN_TPR_IRQ, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2,
    VMCB_EXITINTINFO, VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INT_SHADOW, VMCB_INTERCEPT_EXCEPTIONS,
    VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3,
    VMCB_NEXT_RIP, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, VMCB_TSC_OFFSET, VMEXIT_CPUID, VMEXIT_HLT,
    VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL,
    VMEXIT_XSETBV,
};
pub(super) use consts::{
    MAX_BZIMAGE_BYTES, MAX_GUEST_TSC_CYCLES, MAX_INITRD_BYTES, MAX_NPT_PD_PAGES, MAX_SERIAL_BYTES,
    MSR_VM_CR, SHARED_FB_GPA, VM_CR_SVMDIS, WORKSPACE_LINUX_CMDLINE,
};
pub(crate) use cranos_runtime::surface::{
    MAX_SURFACE_H as MAX_VM_WINDOW_H, MAX_SURFACE_W as MAX_VM_WINDOW_W,
};
pub(crate) use gpu_svc::{handle_gpu_svc_recv, handle_gpu_svc_send};
pub(crate) use guest_io::{inject_user_page_fault, pending_device_irq};
pub(super) use snap_order::{
    SINGLE_VCPU_SAVE_ORDER, SINGLE_VCPU_SNAP_SURFACE, SingleVcpuSnapGuard,
};
pub(crate) use snap_order::{active_single_vcpu_surface, give_order, save_order};
pub(crate) use storage_svc::{
    handle_storage_svc_hello, handle_storage_svc_recv, handle_storage_svc_send,
};
pub(crate) use vfs_ro::{
    DecodedVfsHypercall, decode_vfs_ro_hypercall, handle_vfs_ro_hypercall, write_vfs_ro_reply,
};
pub(crate) use window_v2::{
    fill_alpha_opaque_swar, handle_window_meta_v2, handle_window_present_v2,
};
pub(crate) use zygote::{handle_zygote_event, handle_zygote_hello, handle_zygote_recv};
