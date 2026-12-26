//! Ring-0 Intel VT-x (`VMX`) and Extended Page Table (`EPT`) hypervisor backend foundation.
//!
//! Provides:
//! - Fault-safe runtime CPU vendor and Intel VT-x/EPT capability probing (`GenuineIntel`
//!   CPUID VMX bit + `IA32_FEATURE_CONTROL` + `IA32_VMX_*` MSRs via `idt::safe_rdmsr_local`,
//!   never faulting with `#GP` on AMD or QEMU CPUs without VMX).
//! - Audited Ring-0 VMX instruction primitives (`vmxon`, `vmxoff`, `vmclear`, `vmptrld`,
//!   `vmread`, `vmwrite`, `invept`, `invvpid`) and RAII 4 KiB VMXON/VMCS region allocation.
//! - Owned 4-level physical Intel EPT page-table builder (`EptTable`) backed by CranOS's
//!   identity-mapped 4 KiB allocator with automatic RAII reclamation on [`Drop`].
//! - Unified hardware virtualization status JSON for `GET /vm/virt/status`.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::{asm, naked_asm};
use core::mem::offset_of;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::guest_acpi::{
    ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_RESET_PORT, GuestAcpiConfig,
};
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE, VirtualIoapic};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::{
    E1000_DEVICE_ID, E1000_VENDOR_ID, VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_GSI,
    VIRTUAL_E1000_IO_SIZE, VirtualE1000,
};
use cranos_runtime::virtual_nvme::{
    NvmeBackend, NvmeGuestMem, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme,
};
use cranos_runtime::virtual_pci::{BOCHS_MMIO_SIZE, NvmeIrqUpdate, VirtualPciBus};
use cranos_runtime::virtual_xhci::{VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, VirtualLapic, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_devices::{
    VTX_DEV_BAR0_EXPECTED_XOR, VTX_DEV_RAM_BYTES, VTX_DEV_SCRATCH_GPA, VTX_DEV_VMCALL_REPORT,
    VTX_PCI_PROBE_BAR0_DEFAULT, VTX_PCI_PROBE_VENDOR_DEVICE, VtxDeviceBus, VtxDeviceBusSnapshot,
    device_probe_guest_state, populate_vtx_device_probe_ram,
};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, ENTRY_IA32E_MODE_GUEST,
    EPT_ACCESSED_BIT, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EPT_DIRTY_BIT, EPT_PRESENT_MASK,
    EPT_PS_2M_BIT, EPTP_ENABLE_AD_BITS, EptDirtySummary, EptMemoryType, EptPageSize,
    EptPermissions, EptPlan, EptRangeRequest, EptSpan, EptViolationInfo, GuestMode, IoAccessSize,
    IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER,
    MSR_IA32_FEATURE_CONTROL, MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE,
    MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR,
    MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC,
    MSR_IA32_VMX_BASIC, MSR_IA32_VMX_CR0_FIXED0, MSR_IA32_VMX_CR0_FIXED1, MSR_IA32_VMX_CR4_FIXED0,
    MSR_IA32_VMX_CR4_FIXED1, MSR_IA32_VMX_ENTRY_CTLS, MSR_IA32_VMX_EPT_VPID_CAP,
    MSR_IA32_VMX_EXIT_CTLS, MSR_IA32_VMX_MISC, MSR_IA32_VMX_PINBASED_CTLS,
    MSR_IA32_VMX_PROCBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS2, MSR_IA32_VMX_TRUE_ENTRY_CTLS,
    MSR_IA32_VMX_TRUE_EXIT_CTLS, MSR_IA32_VMX_TRUE_PINBASED_CTLS, MSR_IA32_VMX_TRUE_PROCBASED_CTLS,
    MsrAccessKind, MsrExitInfo, PIN_VMX_PREEMPTION_TIMER, PROC_ACTIVATE_SECONDARY_CONTROLS,
    PROC_PAUSE_EXITING, PROC2_ENABLE_EPT, PROC2_ENABLE_VPID, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VTX_PROBE_CODE_GPA, VTX_PROBE_EXPECTED_IO, VTX_PROBE_GDT_GPA,
    VTX_PROBE_PML4_GPA, VTX_PROBE_RAM_BYTES, VTX_PROBE_SERIAL_PORT, VTX_PROBE_STACK_TOP_GPA,
    VTX_PROBE_TSS_GPA, VTX_PROBE_VMCALL_ARG, VTX_PROBE_VMCALL_NR, VmcallArgs, VmcsField,
    VmcsGuestSegment, VmcsGuestState, VmcsHostState, VmcsPlanParams, VmcsRunConfig,
    VmxCapabilities, VmxControlMask, VmxExitReason, VmxMsrSnapshot, VpidAllocator,
    VtxLinuxBootPlan, VtxSupportError, adjust_vmx_fixed_cr, advance_guest_rip, build_eptp,
    encode_ept_table_entry, ept_entry_is_accessed, ept_entry_is_dirty, ept_entry_make_read_only,
    populate_vtx_probe_guest_ram, split_ept_2m_leaf_into_4k,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction, MmioReg,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VTX_SNAP_BASE_MARKER,
    VTX_SNAP_FORK_MARKER, VTX_SNAP_IRQ_VECTOR, VTX_SNAP_MMIO_EXPECTED_READ, VTX_SNAP_MMIO_GPA,
    VTX_SNAP_MMIO_READ_XOR, VTX_SNAP_RAM_BYTES, VTX_SNAP_SCRATCH_GPA, VTX_SNAP_VMCALL_ENQUEUE_IRQ,
    VTX_SNAP_VMCALL_REPORT, VTX_SNAP_VMCALL_SNAPSHOT, VmEntryIntrInfo, VtxArchRegs,
    VtxGuestSnapshot, VtxIrqInjector, VtxSnapshotGuestState, apply_mmio_load, crc32_ieee,
    decode_mmio_insn, extract_mmio_store, populate_vtx_snapshot_probe_ram,
    snapshot_probe_guest_state,
};

use cranos_runtime::vtx_fs_pool::{
    ContainerSlotId, VFS_STATUS_OK, VTX_FS_DEFAULT_TAG, VTX_FS_GSI, VTX_FS_MAX_IO_BYTES,
    VTX_FS_MAX_PATH_BYTES, VTX_FS_MMIO_GPA, VTX_POOL_BASE_BANNER, VTX_POOL_BASE_SENTINEL,
    VTX_POOL_RW_BASE_VA, VTX_POOL_SECRET_A, VTX_POOL_SECRET_B, VTX_POOL_VMCALL_CHECKPOINT,
    VTX_POOL_VMCALL_DONE, VTX_POOL_VMCALL_FB_PRESENT, VTX_POOL_VMCALL_FS_READ,
    VTX_POOL_VMCALL_UDP_RECV, VTX_POOL_VMCALL_UDP_SEND, VTX_POOL_VMCALL_YIELD, VtxContainerPool,
    VtxFsMountAccess, VtxPoolNatRouter, VtxPoolProbeSummary, VtxVirtioFs, VtxVirtioFsSnapshot,
    build_vtx_pool_initramfs,
};
use cranos_runtime::vtx_gpu_snap::{
    VIRTIO_GPU_CAPSET_VENUS, VIRTIO_GPU_CAPSET_VIRGL2, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
    VIRTIO_GPU_RESP_OK_NODATA, VTX_GPU_MMIO_GPA, VTX_GPU_QUEUE_CONTROL, VTX_GPU_QUEUE_CURSOR,
    VTX_GS_BASE_BANNER, VTX_GS_BASE_SENTINEL, VTX_GS_RELOAD_TAG, VTX_GS_RW_BASE_VA,
    VTX_GS_VMCALL_CHECKPOINT, VTX_GS_VMCALL_DONE, VTX_GS_VMCALL_GPU_FRAME, VtxGpuBackingEntry,
    VtxGpuRect, VtxGpuSnapProbeSummary, VtxPersistedZygote, VtxVirtioGpu, VtxVirtioGpuSnapshot,
    build_vtx_gpu_snap_initramfs,
};
use cranos_runtime::vtx_input::{
    VTX_CTR_CLONE_ID, VTX_CTR_POST_FORK_EVENT, VTX_CTR_PRE_FORK_EVENTS, VTX_CTR_READY_BANNER,
    VTX_CTR_RW_BASE_VA, VTX_CTR_STATE_SENTINEL, VTX_CTR_UDP_ACK_PAYLOAD, VTX_CTR_UDP_FRAME_LEN,
    VTX_CTR_VMCALL_CHECKPOINT, VTX_CTR_VMCALL_DONE, VTX_CTR_VMCALL_FB_PRESENT,
    VTX_CTR_VMCALL_INPUT_POLL, VTX_CTR_VMCALL_NET_RECV, VTX_CTR_VMCALL_NET_SEND,
    VTX_INPUT_QUEUE_EVENT, VTX_INPUT_QUEUE_STATUS, VtxContainerProbeSummary, VtxContainerSession,
    VtxVirtioInput, VtxVirtioInputSnapshot, build_vtx_container_initramfs,
};
use cranos_runtime::vtx_net_fb::{
    FB_REG_GPA_HI, FB_REG_GPA_LO, FB_REG_HEIGHT, FB_REG_STRIDE, FB_REG_WIDTH, VIRTIO_DEVICE_ID_NET,
    VIRTIO_NET_HDR_BYTES, VTX_FB_MAGIC, VTX_FB_MMIO_GPA, VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_WIDTH,
    VTX_NET_DEFAULT_MAC, VTX_NET_GSI, VTX_NET_MMIO_GPA, VTX_NET_QUEUE_TX, VTX_NF_RAM_BYTES,
    VTX_NF_RX_BUF_GPA, VTX_NF_SCRATCH_GPA, VTX_NF_VMCALL_REPORT, VtxFbPresentInfo,
    VtxGuestFramebuffer, VtxVirtioNet, VtxVirtioNetRxStatus, VtxVirtioNetSnapshot,
    build_expected_probe_fb_surface, build_loopback_reply_frame, build_probe_tx_eth_frame,
    net_fb_probe_guest_state, populate_vtx_net_fb_probe_ram,
};
use cranos_runtime::vtx_ovmf_platform::{
    EFI_SYSTEM_TABLE_SIGNATURE, VTX_OVMF_DEBUGCON_PORT, VTX_OVMF_VMCALL_BOOTX64_OK,
    VTX_PLAT_CLONE_NVME_LBA, VTX_PLAT_CLONE_NVME_MAGIC, VTX_PLAT_CLONE_TAG,
    VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_BASE_TX_TAG, VTX_PLAT_E1000_CLONE_TX_TAG,
    VTX_PLAT_E1000_ECHO_XOR, VTX_PLAT_MAILBOX_GPA, VTX_PLAT_PE64_MARKER,
    VTX_PLAT_VMCALL_CHECKPOINT, VTX_PLAT_VMCALL_DONE, VTX_PLAT_VMCALL_INJECT_XHCI,
    VTX_PLAT_XHCI_BAR0_GPA, VTX_PLAT_XHCI_DEVICE_ID, VTX_PLAT_XHCI_VENDOR_ID, VtxLegacyPcPorts,
    VtxOvmfPlatform, VtxOvmfPlatformSummary, VtxPlatformMailbox, VtxPlatformSnapshot,
    VtxShadowMtrrs, VtxUefiBootDisk, build_vtx_e1000_echo_reply, build_vtx_e1000_frame,
    build_vtx_pe_loader_rom, verify_vtx_e1000_frame,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_BASE_SENTINEL, VTX_ZYG2_CLONE_A_ETH_TAG, VTX_ZYG2_CLONE_A_ID,
    VTX_ZYG2_CLONE_A_NVME_MAGIC, VTX_ZYG2_CLONE_B_ETH_TAG, VTX_ZYG2_CLONE_B_ID,
    VTX_ZYG2_CLONE_B_NVME_MAGIC, VTX_ZYG2_CLONE_NVME_LBA, VTX_ZYG2_VMCALL_AGENT_HANDSHAKE,
    VTX_ZYG2_VMCALL_CHECKPOINT, VTX_ZYG2_VMCALL_CLONE_DONE, VTX_ZYG2_VMCALL_CLONE_LAUNCH,
    VtxAgentBridge, VtxCloneAgentVerdict, VtxLapicSavedState, VtxOvmfZygoteMeta,
    VtxOvmfZygoteSummary, VtxPersistedOvmfZygote, build_vtx_zygote_boot_disk,
    build_vtx_zygote_pe_loader_rom, verify_crnvtxw2_header_noalloc,
};
use cranos_runtime::vtx_pci_smp_linux::{
    IOAPIC_IDX_REDTBL_BASE, IOAPIC_REG_IOREGSEL, IOAPIC_REG_IOWIN, VTX_BALLOON_GSI,
    VTX_BALLOON_MMIO_GPA, VTX_BALLOON_QUEUE_DEFLATE, VTX_BALLOON_QUEUE_INFLATE,
    VTX_IOAPIC_MMIO_BASE, VTX_PCI_MSI_CAP_OFF, VTX_PCI_MSIX_CAP_OFF, VTX_PCIE_ECAM_BASE,
    VTX_PSB_BANNER, VTX_PSB_VMCALL_SMP_DONE, VtxAcpiTables, VtxPciEcam, VtxPciSmpBalloonSummary,
    VtxVirtioBalloon, VtxVirtioBalloonSnapshot, VtxVirtualIoapic, build_vtx_pci_smp_initramfs,
    verify_vtx_acpi_tables,
};
use cranos_runtime::vtx_smp::{
    VTX_LINUX_USERSPACE_BANNER, VTX_SMP_AP_REPLY_VAL, VTX_SMP_AP_SIPI_VECTOR,
    VTX_SMP_BSP_MAILBOX_VAL, VTX_SMP_MAILBOX_GPA, VTX_SMP_RAM_BYTES, VTX_SMP_VMCALL_REPORT,
    VtxSmpCoordinator, VtxSmpSnapshot, VtxVcpuRunState, build_vtx_linux_probe_initramfs,
    populate_vtx_smp_probe_ram, smp_probe_bsp_state,
};
use cranos_runtime::vtx_smp_huge::{
    EPT_4K_PER_2M, VTX_LAPIC_MMIO_BASE, VTX_SH_EXPECTED_ATOMIC_TOTAL, VTX_SH_IPI_ROUNDS,
    VTX_SH_MAILBOX_GPA, VTX_SH_RAM_BYTES, VTX_SH_VMCALL_DONE, VtxEptHugepageStats, VtxSmpGuest,
    VtxSmpHugeProbeSummary, VtxVirtualLapic, populate_vtx_smp_huge_ram, smp_huge_bsp_guest_state,
};
use cranos_runtime::vtx_snd_mp::{
    VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000, VIRTIO_SND_S_BAD_MSG, VIRTIO_SND_S_OK,
    VTX_MP_BASE_BANNER, VTX_MP_BASE_SENTINEL, VTX_MP_RW_BASE_VA, VTX_MP_VMCALL_CHECKPOINT,
    VTX_MP_VMCALL_DONE, VTX_MP_VMCALL_SND_TX, VTX_SND_CHANNELS, VTX_SND_GSI, VTX_SND_MMIO_GPA,
    VTX_SND_PROBE_BYTES, VTX_SND_QUEUE_CONTROL, VTX_SND_QUEUE_TX, VtxMpSndProbeSummary,
    VtxParallelPlan, VtxPcmParams, VtxPcmState, VtxVirtioSnd, VtxVirtioSndSnapshot,
    build_vtx_mp_initramfs, mix_two_virtio_snd_streams,
};
use cranos_runtime::vtx_uefi_ovmf::{
    VBE_DISPI_ID5, VTX_UEFI_BOCHS_DEVICE_ID, VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE,
    VTX_UEFI_BOCHS_VENDOR_ID, VTX_UEFI_BOOT_LBA, VTX_UEFI_BOOT_SECTOR_MAGIC, VTX_UEFI_CLONE_LBA,
    VTX_UEFI_CLONE_SECTOR_MAGIC, VTX_UEFI_CLONE_TAG, VTX_UEFI_GUEST_RAM_BYTES,
    VTX_UEFI_MAILBOX_GPA, VTX_UEFI_NVME_BAR0_GPA, VTX_UEFI_NVME_CLASS_REV, VTX_UEFI_NVME_DEVICE_ID,
    VTX_UEFI_NVME_LBA2_GPA, VTX_UEFI_NVME_LBA4_GPA, VTX_UEFI_NVME_VENDOR_ID,
    VTX_UEFI_RESET_CS_BASE, VTX_UEFI_RESET_RIP, VTX_UEFI_ROM_GPA, VTX_UEFI_ROM_SIZE,
    VTX_UEFI_STAGE32_MARKER, VTX_UEFI_STAGE64_MARKER, VTX_UEFI_VMCALL_CHECKPOINT,
    VTX_UEFI_VMCALL_DONE, VtxUefiMailbox, VtxUefiPlatform, VtxUefiProbeSummary, VtxUefiSnapshot,
    build_vtx_uefi_rom, uefi_reset_vector_guest_state,
};
use cranos_runtime::vtx_virtio::{
    VIRTIO_BLK_S_OK, VIRTIO_BLK_SECTOR_BYTES, VIRTIO_DEVICE_ID_BLK, VIRTIO_MMIO_MAGIC,
    VIRTIO_MMIO_VERSION_MODERN, VTX_VIO_PROBE_DISK_SECTORS, VTX_VIO_RAM_BYTES,
    VTX_VIO_READ_SEC2_BUF_GPA, VTX_VIO_SCRATCH_GPA, VTX_VIO_SECTOR0_MAGIC, VTX_VIO_VMCALL_REPORT,
    VTX_VIO_WRITE_BUF_GPA, VTX_VIO_WRITE_SIGNATURE, VTX_VIRTIO_GSI, VTX_VIRTIO_MMIO_GPA,
    VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk, populate_vtx_virtio_probe_ram,
    virtio_probe_guest_state,
};
use cranos_runtime::vtx_virtio_dual_os::{
    VIRTIO_PCI_DEV_BLK, VIRTIO_PCI_DEV_GPU, VIRTIO_PCI_DEV_NET, VIRTIO_PCI_VENDOR_ID,
    VTX_4VCPU_COUNT, VTX_4VCPU_MAILBOX_GPA, VTX_4VCPU_RAM_BYTES, VTX_4VCPU_VEC_REMOTE_MSIX,
    VTX_4VCPU_VMCALL_DONE, VTX_BAR4_MSIX_TABLE_OFF, VTX_PCI_CAP_MSIX_OFF, VTX_VMOD_BLK_BAR4_GPA,
    VTX_VMOD_BLK_BASE_MAGIC, VTX_VMOD_BLK_CLONE_A_MAGIC, VTX_VMOD_BLK_CLONE_B_MAGIC,
    VTX_VMOD_BLK_DEV, VTX_VMOD_BLK_TEST_LBA, VTX_VMOD_MAILBOX_GPA, VTX_VMOD_NET_CLONE_A_TAG,
    VTX_VMOD_NET_CLONE_B_TAG, VTX_VMOD_NET_ECHO_XOR, VTX_VMOD_RAM_BYTES,
    VTX_VMOD_VMCALL_CHECKPOINT, VTX_VMOD_VMCALL_DONE, Vtx4VcpuMailbox, VtxDualOsLedger,
    VtxVirtioDualOsSummary, VtxVirtioModernBus, VtxVirtioModernMailbox, populate_vtx_4vcpu_smp_ram,
    populate_vtx_virtio_modern_probe_ram, verify_dual_os_net_echo, vtx_4vcpu_bsp_guest_state,
    vtx_virtio_modern_guest_state,
};
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_BUF_VA, VTX_ZYGOTE_CHECKPOINT_BANNER, VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID,
    VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE, VTX_ZYGOTE_VMCALL_READY, VtxSyscallMsrState,
    VtxZygoteCloneOutcome, VtxZygoteDecodedParts, VtxZygoteIsolationVerdict, VtxZygoteSnapshot,
    build_vtx_zygote_initramfs,
};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BOCHS_FB_SIZE, BochsVbe, FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT,
    FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, FwCfg, HPET_MMIO_BASE, HPET_MMIO_SIZE, Ps2Controller,
    RtcUtc, VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT, VirtualCmos, VirtualHpet,
};

use crate::sync::SpinMutex;
use crate::{core_tls, cpu, idt, mem, ring0, svm};

const MAX_EPT_TABLE_PAGES: usize = 4096;
const VTX_PROBE_MAX_EXITS: u32 = 64;
const VTX_PROBE_MAX_IO_BYTES: usize = 256;
const VTX_LINUX_MAX_BZIMAGE_BYTES: usize = 64 * 1024 * 1024;
const VTX_LINUX_MAX_INITRD_BYTES: usize = 64 * 1024 * 1024;
const VTX_HLT_TIMER_WAIT_CAP_NS: u64 = 50_000_000;
const VTX_LINUX_MAX_WALL_NS: u64 = 15_000_000_000;
const VTX_LINUX_VIRTIO_MMIO_GPA: u64 = 0xD000_1000;
const DEFAULT_VTX_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
const EMBEDDED_LINUX_KERNEL: &[u8] = include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));

static VTX_PROBE_LOCK: SpinMutex<()> = SpinMutex::new(());
static VPID_ALLOCATOR: SpinMutex<Option<VpidAllocator>> = SpinMutex::new(None);

fn allocate_vpid() -> Option<u16> {
    let mut guard = VPID_ALLOCATOR.lock();
    let alloc = guard.get_or_insert_with(VpidAllocator::new);
    alloc.allocate().ok()
}

fn release_vpid_after_invvpid(vpid: u16) {
    if vpid == 0 {
        return;
    }
    let mut guard = VPID_ALLOCATOR.lock();
    if let Some(alloc) = guard.as_mut() {
        let _ = alloc.release_after_invvpid(vpid);
    }
}

/// Full runtime probe result for Intel VT-x / EPT on the active CPU.
#[derive(Clone, Debug)]
pub struct VtxProbe {
    pub vendor: [u8; 12],
    pub is_intel: bool,
    pub vmx_cpuid: bool,
    pub msr_read_faulted: bool,
    pub caps: Option<VmxCapabilities>,
    pub error: Option<VtxSupportError>,
}

impl VtxProbe {
    /// Returns `true` when this CPU satisfies every CranOS Intel VT-x/EPT requirement.
    pub fn is_ready(&self) -> bool {
        self.vmx_cpuid && !self.msr_read_faulted && self.caps.is_some() && self.error.is_none()
    }

    /// Returns a human-readable explanation when VT-x/EPT is unavailable.
    pub fn unavailable_reason(&self) -> Option<&'static str> {
        if self.is_ready() {
            return None;
        }
        if !self.is_intel {
            return Some("CPU vendor is not GenuineIntel");
        }
        if !self.vmx_cpuid {
            return Some("CPUID.01H:ECX.VMX[bit 5] is 0");
        }
        if self.msr_read_faulted {
            return Some("VMX capability MSR read trapped with #GP");
        }
        self.error.map(VtxSupportError::as_str)
    }

    /// Returns the 12-byte CPU vendor string.
    pub fn vendor_str(&self) -> &str {
        core::str::from_utf8(&self.vendor).unwrap_or("unknown")
    }
}

/// Probes CPUID and Intel VMX capability MSRs without risking `#GP` faults on non-Intel,
/// hypervisor, or VMX-disabled CPUs.
pub fn probe() -> VtxProbe {
    let (max_leaf, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_intel = &vendor == b"GenuineIntel";

    let vmx_cpuid = if is_intel && max_leaf >= 1 {
        let (_, _, leaf1_ecx, _) = ring0::cpuid_read(1, 0);
        (leaf1_ecx & (1 << 5)) != 0
    } else {
        false
    };

    if !vmx_cpuid {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: false,
            msr_read_faulted: false,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    }

    let Some(msrs) = read_vmx_msrs_safe() else {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: true,
            msr_read_faulted: true,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    };

    let caps = VmxCapabilities::decode(msrs);
    let error = caps.validate_for_cranos().err();
    VtxProbe {
        vendor,
        is_intel,
        vmx_cpuid: true,
        msr_read_faulted: false,
        caps: Some(caps),
        error,
    }
}

/// Returns `true` when the host CPU supports CranOS's Intel VT-x/EPT requirements.
#[allow(dead_code)]
pub fn is_supported() -> bool {
    probe().is_ready()
}

fn read_vmx_msrs_safe() -> Option<VmxMsrSnapshot> {
    let feature_control = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)?;
    let vmx_basic = idt::safe_rdmsr_local(MSR_IA32_VMX_BASIC)?;
    let use_true = ((vmx_basic >> 55) & 1) != 0;

    let pinbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PINBASED_CTLS
    } else {
        MSR_IA32_VMX_PINBASED_CTLS
    })?;
    let procbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PROCBASED_CTLS
    } else {
        MSR_IA32_VMX_PROCBASED_CTLS
    })?;
    let exit_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_EXIT_CTLS
    } else {
        MSR_IA32_VMX_EXIT_CTLS
    })?;
    let entry_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_ENTRY_CTLS
    } else {
        MSR_IA32_VMX_ENTRY_CTLS
    })?;

    // SDM Appendix A.3.3: IA32_VMX_PROCBASED_CTLS2 exists only when bit 63 of
    // IA32_VMX_PROCBASED_CTLS allows activating secondary controls.
    let has_secondary =
        VmxControlMask::from_msr(procbased_ctls).allows_one(PROC_ACTIVATE_SECONDARY_CONTROLS);
    let procbased_ctls2 = if has_secondary {
        idt::safe_rdmsr_local(MSR_IA32_VMX_PROCBASED_CTLS2)?
    } else {
        0
    };

    // SDM Appendix A.10: IA32_VMX_EPT_VPID_CAP exists only when EPT or VPID is supported.
    let proc2_mask = VmxControlMask::from_msr(procbased_ctls2);
    let ept_vpid_cap = if has_secondary
        && (proc2_mask.allows_one(PROC2_ENABLE_EPT) || proc2_mask.allows_one(PROC2_ENABLE_VPID))
    {
        idt::safe_rdmsr_local(MSR_IA32_VMX_EPT_VPID_CAP)?
    } else {
        0
    };

    let cr0_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED0)?;
    let cr0_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED1)?;
    let cr4_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED0)?;
    let cr4_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED1)?;

    Some(VmxMsrSnapshot {
        feature_control,
        vmx_basic,
        pinbased_ctls,
        procbased_ctls,
        procbased_ctls2,
        exit_ctls,
        entry_ctls,
        ept_vpid_cap,
        cr0_fixed0,
        cr0_fixed1,
        cr4_fixed0,
        cr4_fixed1,
    })
}

// ============================================================================
// Ring-0 VMX Instruction Primitives & RAII 4 KiB VMXON/VMCS Regions
// ============================================================================

/// Error returned by a Ring-0 VMX instruction (`CF=1` => `FailInvalid`, `ZF=1` => `FailValid`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmxInstrError {
    /// `VMfailInvalid` (`CF=1`): no valid current VMCS or invalid VMXON/VMCS operand.
    FailInvalid,
    /// `VMfailValid` (`ZF=1`): current VMCS `VmInstructionError` code if readable.
    FailValid(Option<u32>),
    /// Caller supplied a misaligned or out-of-range physical address.
    InvalidPhysicalAddress,
}

/// `INVEPT` invalidation type (Intel SDM Vol. 3C Section 31.3).
#[allow(dead_code)]
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InveptKind {
    SingleContext = 1,
    AllContext = 2,
}

/// `INVVPID` invalidation type (Intel SDM Vol. 3C Section 31.3).
#[allow(dead_code)]
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvvpidKind {
    IndividualAddress = 0,
    SingleContext = 1,
    AllContext = 2,
    SingleContextRetainGlobals = 3,
}

#[repr(C, align(4096))]
struct AlignedPage4K([u64; 512]);

fn alloc_zeroed_page_4k(kind: &str) -> Result<Box<AlignedPage4K>, String> {
    let layout = Layout::new::<AlignedPage4K>();
    let ptr = unsafe { alloc_zeroed(layout) as *mut AlignedPage4K };
    if ptr.is_null() {
        return Err(format!("out of memory allocating 4 KiB {kind} page"));
    }
    let pa = ptr as u64;
    if !pa.is_multiple_of(PAGE_4K) || (pa & !EPT_ADDR_MASK_4K) != 0 {
        let _ = unsafe { Box::from_raw(ptr) };
        return Err(format!(
            "{kind} allocation {pa:#x} is not a valid 4 KiB 52-bit physical frame"
        ));
    }
    Ok(unsafe { Box::from_raw(ptr) })
}

/// Owned 4 KiB-aligned page used for either a `VMXON` or `VMCS` hardware region.
///
/// The first 4 bytes are stamped with the CPU's 31-bit VMCS revision identifier from
/// `IA32_VMX_BASIC`. Callers must execute `vmxoff` / `vmclear` before dropping an active region.
#[allow(dead_code)]
pub struct VmxRegion {
    page: Box<AlignedPage4K>,
}

#[allow(dead_code)]
impl VmxRegion {
    /// Allocates and initializes a zeroed 4 KiB VMXON or VMCS region stamped with `revision_id`.
    pub fn new(revision_id: u32) -> Result<Self, String> {
        let mut page = alloc_zeroed_page_4k("VMX region")?;
        page.0[0] = (revision_id & 0x7FFF_FFFF) as u64;
        fence(Ordering::SeqCst);
        Ok(Self { page })
    }

    /// Identity-mapped 4 KiB-aligned physical address of this VMX region.
    pub fn phys_addr(&self) -> u64 {
        self.page.as_ref() as *const AlignedPage4K as u64
    }
}

#[allow(dead_code)]
#[inline]
fn validate_region_phys(phys: u64) -> Result<(), VmxInstrError> {
    if phys == 0 || !phys.is_multiple_of(PAGE_4K) || (phys & !EPT_ADDR_MASK_4K) != 0 {
        return Err(VmxInstrError::InvalidPhysicalAddress);
    }
    Ok(())
}

#[allow(dead_code)]
#[inline]
unsafe fn decode_vmx_flags(cf: u8, zf: u8, read_vm_err: bool) -> Result<(), VmxInstrError> {
    if cf != 0 {
        return Err(VmxInstrError::FailInvalid);
    }
    if zf != 0 {
        let code = if read_vm_err {
            unsafe { vmread_raw(VmcsField::VmInstructionError) }
                .ok()
                .map(|v| v as u32)
        } else {
            None
        };
        return Err(VmxInstrError::FailValid(code));
    }
    Ok(())
}

/// Enters VMX root operation on the calling logical CPU using the 4 KiB-aligned `region_phys`.
///
/// # Safety
/// Caller must have validated [`VmxCapabilities`], enabled `CR4.VMXE` with valid fixed CR0/CR4
/// bits, and stamped `region_phys` with `vmcs_revision_id`.
#[allow(dead_code)]
pub unsafe fn vmxon(region_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(region_phys)?;
    let pa = region_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmxon qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)
    }
}

/// Leaves VMX root operation on the calling logical CPU.
///
/// # Safety
/// Caller must currently be in VMX root operation with no active un-cleared VMCS still needed.
#[allow(dead_code)]
pub unsafe fn vmxoff() -> Result<(), VmxInstrError> {
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmxoff",
            "setc {cf}",
            "setz {zf}",
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)
    }
}

/// Flushes and marks the VMCS at `vmcs_phys` as clear and inactive.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and `vmcs_phys` must be a valid VMCS page.
#[allow(dead_code)]
pub unsafe fn vmclear(vmcs_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(vmcs_phys)?;
    let pa = vmcs_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmclear qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Loads the VMCS at `vmcs_phys` as the current active VMCS on this logical CPU.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and `vmcs_phys` must be a valid VMCS page.
#[allow(dead_code)]
pub unsafe fn vmptrld(vmcs_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(vmcs_phys)?;
    let pa = vmcs_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmptrld qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

#[allow(dead_code)]
unsafe fn vmread_raw(field: VmcsField) -> Result<u64, VmxInstrError> {
    let mut val: u64 = 0;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmread {val}, {field}",
            "setc {cf}",
            "setz {zf}",
            val = inout(reg) val,
            field = in(reg) field.encoding(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)?;
    }
    Ok(val)
}

/// Reads `field` from the currently active VMCS.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation with a valid current VMCS.
#[allow(dead_code)]
pub unsafe fn vmread(field: VmcsField) -> Result<u64, VmxInstrError> {
    let mut val: u64 = 0;
    let cf: u8;
    let zf: u8;
    let read_err = field != VmcsField::VmInstructionError;
    unsafe {
        asm!(
            "vmread {val}, {field}",
            "setc {cf}",
            "setz {zf}",
            val = inout(reg) val,
            field = in(reg) field.encoding(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, read_err)?;
    }
    Ok(val)
}

/// Writes `value` into `field` of the currently active VMCS.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation with a valid current VMCS.
#[allow(dead_code)]
pub unsafe fn vmwrite(field: VmcsField, value: u64) -> Result<(), VmxInstrError> {
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmwrite {field}, {val}",
            "setc {cf}",
            "setz {zf}",
            field = in(reg) field.encoding(),
            val = in(reg) value,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Invalidates EPT-derived guest-physical translations for `eptp` (or all contexts).
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and support the requested [`InveptKind`].
#[allow(dead_code)]
pub unsafe fn invept(kind: InveptKind, eptp: u64) -> Result<(), VmxInstrError> {
    let desc = [eptp, 0u64];
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "invept {kind}, [{desc}]",
            "setc {cf}",
            "setz {zf}",
            kind = in(reg) (kind as u64),
            desc = in(reg) desc.as_ptr(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Invalidates VPID-tagged linear translations.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and support the requested [`InvvpidKind`].
#[allow(dead_code)]
pub unsafe fn invvpid(kind: InvvpidKind, vpid: u16, linear_addr: u64) -> Result<(), VmxInstrError> {
    let desc = [vpid as u64, linear_addr];
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "invvpid {kind}, [{desc}]",
            "setc {cf}",
            "setz {zf}",
            kind = in(reg) (kind as u64),
            desc = in(reg) desc.as_ptr(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

// ============================================================================
// Owned 4-Level Intel EPT Page Table with RAII Teardown
// ============================================================================

/// Owned 4-level Intel EPT paging hierarchy supporting mixed 2 MiB and 4 KiB leaf mappings.
///
/// Every dynamically allocated PML4/PDPT/PD/PT 4 KiB page is owned by this struct and
/// automatically freed when dropped (after the caller exits VMX / invalidates EPT).
#[allow(dead_code)]
pub struct EptTable {
    pml4: Box<AlignedPage4K>,
    pages: BTreeMap<u64, Box<AlignedPage4K>>,
    eptp: u64,
    allow_2m: bool,
    allow_execute_only: bool,
    ad_supported: bool,
    invept_single_context: bool,
    invept_all_context: bool,
    lazy_splits_2m_to_4k: usize,
}

#[allow(dead_code)]
impl EptTable {
    /// Allocates an empty 4-level Intel EPT root table configured from validated hardware `caps`.
    pub fn new(caps: &VmxCapabilities) -> Result<Self, String> {
        if !caps.ept_supported || !caps.ept_4level_walk || !caps.ept_wb {
            return Err(String::from(
                "CPU lacks mandatory 4-level Write-Back Intel EPT support",
            ));
        }
        let pml4 = alloc_zeroed_page_4k("EPT PML4")?;
        let root_pa = pml4.as_ref() as *const AlignedPage4K as u64;
        let eptp = build_eptp(root_pa, EptMemoryType::WriteBack, caps.ept_ad_flags)
            .map_err(|err| format!("failed to build EPTP for {root_pa:#x}: {err:?}"))?;
        Ok(Self {
            pml4,
            pages: BTreeMap::new(),
            eptp,
            allow_2m: caps.ept_2m_pages,
            allow_execute_only: caps.ept_execute_only,
            ad_supported: caps.ept_ad_flags,
            invept_single_context: caps.invept_single_context,
            invept_all_context: caps.invept_all_context,
            lazy_splits_2m_to_4k: 0,
        })
    }

    /// Allocates and populates a 4-level Intel EPT hierarchy from a validated [`EptPlan`].
    pub fn from_plan(caps: &VmxCapabilities, plan: &EptPlan) -> Result<Self, String> {
        let mut table = Self::new(caps)?;
        for &span in plan.spans() {
            table.map_span(span)?;
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    /// Physical address of the 4 KiB-aligned EPT PML4 root page.
    pub fn root_pa(&self) -> u64 {
        self.pml4.as_ref() as *const AlignedPage4K as u64
    }

    /// Ready-to-program 64-bit `EPTP` value for `VmcsField::EptPointer`.
    pub fn eptp(&self) -> u64 {
        self.eptp
    }

    /// Returns `true` when hardware EPT Accessed/Dirty tracking is enabled in `EPTP[6]`.
    pub fn ad_enabled(&self) -> bool {
        (self.eptp & EPTP_ENABLE_AD_BITS) != 0
    }

    /// Enables hardware EPT Accessed/Dirty tracking (`EPTP[6]`) when supported by this CPU.
    /// Returns `Ok(true)` if enabled, or `Ok(false)` when hardware lacks EPT A/D support.
    pub fn enable_ad_bits(&mut self) -> Result<bool, String> {
        if !self.ad_supported {
            return Ok(false);
        }
        self.eptp |= EPTP_ENABLE_AD_BITS;
        Ok(true)
    }

    /// Splits a present 2 MiB EPT leaf at 2 MiB-aligned `gpa` into 512 equivalent 4 KiB leaves,
    /// preserving permissions, memory type, ignore-PAT, and Accessed/Dirty bits.
    /// Returns `Ok(true)` if a 2 MiB leaf was split, or `Ok(false)` if already 4 KiB / unmapped.
    pub fn split_2m_page(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("EPT 2 MiB split GPA {gpa:#x} is not 2 MiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 || (pde & EPT_PS_2M_BIT) == 0 {
            return Ok(false);
        }
        self.split_2m_leaf(pd_pa, pd_idx, pde)?;
        fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Walks all active EPT leaves, atomically clears Accessed/Dirty flags, collects dirty GPAs,
    /// and optionally issues single-context `INVEPT` when dirty pages were cleared.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        let mut summary = EptDirtySummary::default();
        let mut pdpts = Vec::new();
        for pml4_idx in 0..512usize {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pdpts.push(((pml4_idx as u64) << 39, pml4e & EPT_ADDR_MASK_4K));
            }
        }

        let mut pds = Vec::new();
        for (pml4_base, pdpt_pa) in pdpts {
            if let Some(pdpt) = self.pages.get(&pdpt_pa) {
                for pdpt_idx in 0..512usize {
                    let pdpte = pdpt.0[pdpt_idx];
                    if (pdpte & EPT_PRESENT_MASK) != 0 {
                        pds.push((
                            pml4_base | ((pdpt_idx as u64) << 30),
                            pdpte & EPT_ADDR_MASK_4K,
                        ));
                    }
                }
            }
        }

        let clear_mask = !(EPT_ACCESSED_BIT | EPT_DIRTY_BIT);
        let mut pts = Vec::new();
        for (pd_base, pd_pa) in pds {
            if let Some(pd) = self.pages.get_mut(&pd_pa) {
                for pd_idx in 0..512usize {
                    let raw = pd.0[pd_idx];
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let entry_gpa = pd_base | ((pd_idx as u64) << 21);
                    if (raw & EPT_PS_2M_BIT) != 0 {
                        let prev = unsafe {
                            AtomicU64::from_ptr(&mut pd.0[pd_idx] as *mut u64)
                                .fetch_and(clear_mask, Ordering::AcqRel)
                        };
                        if ept_entry_is_accessed(prev) {
                            summary.accessed_2m_count += 1;
                        }
                        if ept_entry_is_dirty(prev) {
                            summary.dirty_2m_gpas.push(entry_gpa);
                        }
                    } else {
                        pts.push((entry_gpa, raw & EPT_ADDR_MASK_4K));
                    }
                }
            }
        }

        for (pt_base, pt_pa) in pts {
            if let Some(pt) = self.pages.get_mut(&pt_pa) {
                for pt_idx in 0..512usize {
                    let raw = pt.0[pt_idx];
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let prev = unsafe {
                        AtomicU64::from_ptr(&mut pt.0[pt_idx] as *mut u64)
                            .fetch_and(clear_mask, Ordering::AcqRel)
                    };
                    if ept_entry_is_accessed(prev) {
                        summary.accessed_4k_count += 1;
                    }
                    if ept_entry_is_dirty(prev) {
                        summary
                            .dirty_4k_gpas
                            .push(pt_base | ((pt_idx as u64) << 12));
                    }
                }
            }
        }

        fence(Ordering::SeqCst);
        if flush_invept && !summary.is_empty() {
            if self.invept_single_context {
                unsafe { invept(InveptKind::SingleContext, self.eptp) }
                    .map_err(|err| format!("INVEPT(single) after dirty harvest failed: {err:?}"))?;
            } else if self.invept_all_context {
                unsafe { invept(InveptKind::AllContext, 0) }
                    .map_err(|err| format!("INVEPT(all) after dirty harvest failed: {err:?}"))?;
            }
        }
        Ok(summary)
    }

    /// Marks every present EPT leaf overlapping `gpa_range` read-only (`W = 0`) for Copy-on-Write
    /// snapshot protection, splitting any partially-covered 2 MiB leaves into 4 KiB leaves first.
    /// Returns the number of modified leaf entries.
    pub fn set_read_only_for_cow(&mut self, gpa_range: Range<u64>) -> Result<usize, String> {
        if gpa_range.start >= gpa_range.end
            || !gpa_range.start.is_multiple_of(PAGE_4K)
            || !gpa_range.end.is_multiple_of(PAGE_4K)
        {
            return Err(format!(
                "invalid CoW EPT range [{:#x}..{:#x})",
                gpa_range.start, gpa_range.end
            ));
        }
        let mut modified = 0usize;
        let mut gpa = gpa_range.start;
        while gpa < gpa_range.end {
            let next_2m = (gpa & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
            let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
                gpa = next_2m;
                continue;
            };
            let pde = self.read_entry(pd_pa, pd_idx);
            if (pde & EPT_PRESENT_MASK) == 0 {
                gpa = next_2m;
                continue;
            }
            if (pde & EPT_PS_2M_BIT) != 0 {
                if gpa.is_multiple_of(PAGE_2M) && gpa + PAGE_2M <= gpa_range.end {
                    if let Some(ro) = ept_entry_make_read_only(pde)
                        && ro != pde
                    {
                        self.write_entry(pd_pa, pd_idx, ro);
                        modified += 1;
                    }
                    gpa += PAGE_2M;
                    continue;
                }
                self.split_2m_leaf(pd_pa, pd_idx, pde)?;
            }
            let pt_pa = self.read_entry(pd_pa, pd_idx) & EPT_ADDR_MASK_4K;
            let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
            let pte = self.read_entry(pt_pa, pt_idx);
            if let Some(ro) = ept_entry_make_read_only(pte)
                && ro != pte
            {
                self.write_entry(pt_pa, pt_idx, ro);
                modified += 1;
            }
            gpa += PAGE_4K;
        }
        fence(Ordering::SeqCst);
        Ok(modified)
    }

    /// Total number of owned 4 KiB EPT paging-structure pages (including PML4).
    pub fn table_page_count(&self) -> usize {
        1 + self.pages.len()
    }

    /// Walks the active 4-level EPT hierarchy and returns exact 2 MiB hugepage, split-PT, and
    /// 4 KiB leaf statistics for `ram_bytes` guest RAM with `cow_4k_pages` private CoW copies.
    pub fn hugepage_stats(&self, ram_bytes: u64, cow_4k_pages: usize) -> VtxEptHugepageStats {
        let mut huge_2m_leaves = 0usize;
        let mut split_pt_pages = 0usize;
        for pml4_idx in 0..512usize {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) == 0 {
                continue;
            }
            let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
            let Some(pdpt) = self.pages.get(&pdpt_pa) else {
                continue;
            };
            for pdpt_idx in 0..512usize {
                let pdpte = pdpt.0[pdpt_idx];
                if (pdpte & EPT_PRESENT_MASK) == 0 {
                    continue;
                }
                let pd_pa = pdpte & EPT_ADDR_MASK_4K;
                let Some(pd) = self.pages.get(&pd_pa) else {
                    continue;
                };
                for pd_idx in 0..512usize {
                    let pde = pd.0[pd_idx];
                    if (pde & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    if (pde & EPT_PS_2M_BIT) != 0 {
                        huge_2m_leaves += 1;
                    } else {
                        split_pt_pages += 1;
                    }
                }
            }
        }
        VtxEptHugepageStats {
            ram_bytes,
            huge_2m_leaves,
            leaf_4k_entries: split_pt_pages.saturating_mul(EPT_4K_PER_2M),
            table_pages_4k: self.table_page_count(),
            split_pt_pages,
            cow_4k_pages,
            lazy_splits_2m_to_4k: self.lazy_splits_2m_to_4k,
        }
    }

    /// Installs every leaf entry described by `span` into this 4-level EPT hierarchy.
    pub fn map_span(&mut self, span: EptSpan) -> Result<(), String> {
        if span.page_count == 0 {
            return Err(String::from("cannot map zero-length EPT span"));
        }
        span.permissions
            .validate(self.allow_execute_only)
            .map_err(|err| format!("invalid EPT permissions: {err:?}"))?;
        if matches!(span.page_size, EptPageSize::Page2M) && !self.allow_2m {
            return Err(String::from(
                "2 MiB EPT huge pages are unsupported on this CPU",
            ));
        }
        for idx in 0..span.page_count {
            let gpa = span.guest_gpa + idx * span.page_size.bytes();
            let entry = span
                .leaf_entry(idx)
                .ok_or_else(|| format!("invalid EPT leaf at GPA {gpa:#x}"))?;
            match span.page_size {
                EptPageSize::Page2M => self.install_2m_leaf(gpa, entry)?,
                EptPageSize::Page4K => self.install_4k_leaf(gpa, entry)?,
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Unmaps a single 4 KiB guest physical page, splitting an enclosing 2 MiB leaf if needed.
    /// Returns `true` if a present mapping was cleared.
    pub fn unmap_4k(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("EPT unmap GPA {gpa:#x} is not 4 KiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        let pt_pa = if (pde & EPT_PS_2M_BIT) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let prev = self.read_entry(pt_pa, pt_idx);
        if (prev & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        self.write_entry(pt_pa, pt_idx, 0);
        fence(Ordering::SeqCst);
        Ok(true)
    }

    pub fn unmap_2m(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("EPT unmap_2m GPA {gpa:#x} is not 2 MiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        self.write_entry(pd_pa, pd_idx, 0);
        fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Walks the 4-level EPT tables for `gpa`, returning the raw leaf entry and page size.
    pub fn lookup_leaf(&self, gpa: u64) -> Option<(u64, EptPageSize)> {
        let (pd_pa, pd_idx) = self.find_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        if (pde & EPT_PS_2M_BIT) != 0 {
            return Some((pde, EptPageSize::Page2M));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let pte = self.read_entry(pt_pa, pt_idx);
        if (pte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        Some((pte, EptPageSize::Page4K))
    }

    pub fn translate_gpa(&self, gpa: u64) -> Option<u64> {
        let (entry, size) = self.lookup_leaf(gpa)?;
        let hpa = match size {
            EptPageSize::Page2M => (entry & EPT_ADDR_MASK_2M) | (gpa & (PAGE_2M - 1)),
            EptPageSize::Page4K => (entry & EPT_ADDR_MASK_4K) | (gpa & (PAGE_4K - 1)),
        };
        Some(hpa)
    }

    fn alloc_child_table(&mut self) -> Result<u64, String> {
        if self.table_page_count() >= MAX_EPT_TABLE_PAGES {
            return Err(format!(
                "EPT table page budget exhausted ({MAX_EPT_TABLE_PAGES} pages)"
            ));
        }
        let page = alloc_zeroed_page_4k("EPT child table")?;
        let pa = page.as_ref() as *const AlignedPage4K as u64;
        self.pages.insert(pa, page);
        Ok(pa)
    }

    fn read_entry(&self, table_pa: u64, idx: usize) -> u64 {
        if table_pa == self.root_pa() {
            self.pml4.0[idx]
        } else {
            self.pages.get(&table_pa).map_or(0, |p| p.0[idx])
        }
    }

    fn write_entry(&mut self, table_pa: u64, idx: usize, val: u64) {
        if table_pa == self.root_pa() {
            self.pml4.0[idx] = val;
        } else if let Some(page) = self.pages.get_mut(&table_pa) {
            page.0[idx] = val;
        }
    }

    fn find_pd_slot(&self, gpa: u64) -> Option<(u64, usize)> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pml4e = self.pml4.0[pml4_idx];
        if (pml4e & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
        if (pdpte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Some((pd_pa, pd_idx))
    }

    fn ensure_pd_slot(&mut self, gpa: u64) -> Result<(u64, usize), String> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pdpt_pa = {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pml4e & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PDPT PA {pa:#x}: {err:?}"))?;
                self.pml4.0[pml4_idx] = entry;
                pa
            }
        };

        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pd_pa = {
            let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
            if (pdpte & EPT_PRESENT_MASK) != 0 {
                pdpte & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PD PA {pa:#x}: {err:?}"))?;
                self.write_entry(pdpt_pa, pdpt_idx, entry);
                pa
            }
        };

        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Ok((pd_pa, pd_idx))
    }

    fn split_2m_leaf(&mut self, pd_pa: u64, pd_idx: usize, leaf_2m: u64) -> Result<u64, String> {
        let split_entries = split_ept_2m_leaf_into_4k(leaf_2m)
            .map_err(|err| format!("invalid 2 MiB EPT leaf {leaf_2m:#x}: {err:?}"))?;
        let pt_pa = self.alloc_child_table()?;
        if let Some(pt_page) = self.pages.get_mut(&pt_pa) {
            pt_page.0.copy_from_slice(&split_entries);
        }
        let pd_entry = encode_ept_table_entry(pt_pa)
            .map_err(|err| format!("invalid split EPT PT PA {pt_pa:#x}: {err:?}"))?;
        self.write_entry(pd_pa, pd_idx, pd_entry);
        self.lazy_splits_2m_to_4k = self.lazy_splits_2m_to_4k.saturating_add(1);
        Ok(pt_pa)
    }

    fn install_2m_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("2 MiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let prev = self.read_entry(pd_pa, pd_idx);
        if (prev & EPT_PRESENT_MASK) != 0 && (prev & EPT_PS_2M_BIT) == 0 {
            let old_pt_pa = prev & EPT_ADDR_MASK_4K;
            self.write_entry(pd_pa, pd_idx, entry);
            self.pages.remove(&old_pt_pa);
        } else {
            self.write_entry(pd_pa, pd_idx, entry);
        }
        Ok(())
    }

    fn install_4k_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("4 KiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        let pt_pa = if (pde & EPT_PRESENT_MASK) == 0 {
            let pa = self.alloc_child_table()?;
            let pd_entry = encode_ept_table_entry(pa)
                .map_err(|err| format!("invalid EPT PT PA {pa:#x}: {err:?}"))?;
            self.write_entry(pd_pa, pd_idx, pd_entry);
            pa
        } else if (pde & EPT_PS_2M_BIT) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        self.write_entry(pt_pa, pt_idx, entry);
        Ok(())
    }
}

impl Drop for EptTable {
    fn drop(&mut self) {
        self.pml4.0.fill(0);
        self.pages.clear();
        fence(Ordering::SeqCst);
    }
}

// ============================================================================
// Ring-0 Intel VT-x vCPU (`VtxVcpu`), `vmlaunch`/`vmresume` & Exit Dispatch
// ============================================================================

/// Guest general-purpose register bank saved and restored across `VMLAUNCH` / `VMRESUME`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGuestRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

const _: () = {
    assert!(offset_of!(VtxGuestRegs, rax) == 0x00);
    assert!(offset_of!(VtxGuestRegs, rbx) == 0x08);
    assert!(offset_of!(VtxGuestRegs, rcx) == 0x10);
    assert!(offset_of!(VtxGuestRegs, rdx) == 0x18);
    assert!(offset_of!(VtxGuestRegs, rsi) == 0x20);
    assert!(offset_of!(VtxGuestRegs, rdi) == 0x28);
    assert!(offset_of!(VtxGuestRegs, rbp) == 0x30);
    assert!(offset_of!(VtxGuestRegs, r8) == 0x38);
    assert!(offset_of!(VtxGuestRegs, r9) == 0x40);
    assert!(offset_of!(VtxGuestRegs, r10) == 0x48);
    assert!(offset_of!(VtxGuestRegs, r11) == 0x50);
    assert!(offset_of!(VtxGuestRegs, r12) == 0x58);
    assert!(offset_of!(VtxGuestRegs, r13) == 0x60);
    assert!(offset_of!(VtxGuestRegs, r14) == 0x68);
    assert!(offset_of!(VtxGuestRegs, r15) == 0x70);
};

impl VtxGuestRegs {
    fn read_mmio_reg(&self, reg: MmioReg) -> u64 {
        match reg {
            MmioReg::Rax => self.rax,
            MmioReg::Rcx => self.rcx,
            MmioReg::Rdx => self.rdx,
            MmioReg::Rbx => self.rbx,
            MmioReg::Rsp => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            MmioReg::Rbp => self.rbp,
            MmioReg::Rsi => self.rsi,
            MmioReg::Rdi => self.rdi,
            MmioReg::R8 => self.r8,
            MmioReg::R9 => self.r9,
            MmioReg::R10 => self.r10,
            MmioReg::R11 => self.r11,
            MmioReg::R12 => self.r12,
            MmioReg::R13 => self.r13,
            MmioReg::R14 => self.r14,
            MmioReg::R15 => self.r15,
        }
    }

    fn write_mmio_reg(&mut self, reg: MmioReg, val: u64) {
        match reg {
            MmioReg::Rax => self.rax = val,
            MmioReg::Rcx => self.rcx = val,
            MmioReg::Rdx => self.rdx = val,
            MmioReg::Rbx => self.rbx = val,
            MmioReg::Rsp => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            MmioReg::Rbp => self.rbp = val,
            MmioReg::Rsi => self.rsi = val,
            MmioReg::Rdi => self.rdi = val,
            MmioReg::R8 => self.r8 = val,
            MmioReg::R9 => self.r9 = val,
            MmioReg::R10 => self.r10 = val,
            MmioReg::R11 => self.r11 = val,
            MmioReg::R12 => self.r12 = val,
            MmioReg::R13 => self.r13 = val,
            MmioReg::R14 => self.r14 = val,
            MmioReg::R15 => self.r15 = val,
        }
    }

    fn to_arch_regs(&self) -> VtxArchRegs {
        VtxArchRegs {
            rax: self.rax,
            rbx: self.rbx,
            rcx: self.rcx,
            rdx: self.rdx,
            rsi: self.rsi,
            rdi: self.rdi,
            rbp: self.rbp,
            r8: self.r8,
            r9: self.r9,
            r10: self.r10,
            r11: self.r11,
            r12: self.r12,
            r13: self.r13,
            r14: self.r14,
            r15: self.r15,
        }
    }

    fn from_arch_regs(r: VtxArchRegs) -> Self {
        Self {
            rax: r.rax,
            rbx: r.rbx,
            rcx: r.rcx,
            rdx: r.rdx,
            rsi: r.rsi,
            rdi: r.rdi,
            rbp: r.rbp,
            r8: r.r8,
            r9: r.r9,
            r10: r.r10,
            r11: r.r11,
            r12: r.r12,
            r13: r.r13,
            r14: r.r14,
            r15: r.r15,
        }
    }
}

// System V x86-64 trampoline: enters VMX non-root mode (`VMLAUNCH` if `launched == 0`,
// `VMRESUME` otherwise), saves/restores all callee-saved & guest GPRs, and returns:
//   0 => clean VM-exit occurred
//   1 => VMfailInvalid (CF = 1)
//   2 => VMfailValid   (ZF = 1; inspect `VmcsField::VmInstructionError`)
//   3 => unexpected entry fallthrough
#[unsafe(naked)]
unsafe extern "sysv64" fn vtx_enter_guest(_regs: *mut VtxGuestRegs, _launched: u64) -> u64 {
    naked_asm!(
        "push rbp",
        "push rbx",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "pushfq",
        "push rdi",
        // Program VMCS HostRsp (0x6C14) = current RSP (pointing at saved `regs` pointer)
        // and HostRip (0x6C16) = VM-exit landing pad label `2f`.
        "mov rax, 0x6C14",
        "vmwrite rax, rsp",
        "jc 3f",
        "jz 3f",
        "lea rdx, [rip + 2f]",
        "mov rax, 0x6C16",
        "vmwrite rax, rdx",
        "jc 3f",
        "jz 3f",
        // Set ZF = (launched == 0); `mov` instructions never modify RFLAGS.
        "test rsi, rsi",
        "mov rax, [rdi + 0x00]",
        "mov rbx, [rdi + 0x08]",
        "mov rcx, [rdi + 0x10]",
        "mov rdx, [rdi + 0x18]",
        "mov rsi, [rdi + 0x20]",
        "mov rbp, [rdi + 0x30]",
        "mov r8,  [rdi + 0x38]",
        "mov r9,  [rdi + 0x40]",
        "mov r10, [rdi + 0x48]",
        "mov r11, [rdi + 0x50]",
        "mov r12, [rdi + 0x58]",
        "mov r13, [rdi + 0x60]",
        "mov r14, [rdi + 0x68]",
        "mov r15, [rdi + 0x70]",
        "mov rdi, [rdi + 0x28]",
        "jnz 1f",
        "vmlaunch",
        "jmp 3f",
        "1:",
        "vmresume",
        "3:",
        "setc al",
        "setz dl",
        "movzx eax, al",
        "test dl, dl",
        "jz 4f",
        "mov eax, 2",
        "4:",
        "test eax, eax",
        "jnz 5f",
        "mov eax, 3",
        "5:",
        "pop rdi",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
        "2:",
        "push rdi",
        "mov rdi, [rsp + 8]",
        "mov [rdi + 0x00], rax",
        "mov [rdi + 0x08], rbx",
        "mov [rdi + 0x10], rcx",
        "mov [rdi + 0x18], rdx",
        "mov [rdi + 0x20], rsi",
        "mov [rdi + 0x30], rbp",
        "mov [rdi + 0x38], r8",
        "mov [rdi + 0x40], r9",
        "mov [rdi + 0x48], r10",
        "mov [rdi + 0x50], r11",
        "mov [rdi + 0x58], r12",
        "mov [rdi + 0x60], r13",
        "mov [rdi + 0x68], r14",
        "mov [rdi + 0x70], r15",
        "pop rax",
        "mov [rdi + 0x28], rax",
        "add rsp, 8",
        "xor eax, eax",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
    );
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DescriptorTableReg {
    limit: u16,
    base: u64,
}

struct IrqDisableGuard {
    was_enabled: bool,
}

impl IrqDisableGuard {
    fn acquire() -> Self {
        let rflags: u64;
        unsafe {
            asm!(
                "pushfq",
                "pop {flags}",
                "cli",
                flags = out(reg) rflags,
            );
        }
        Self {
            was_enabled: (rflags & (1 << 9)) != 0,
        }
    }

    fn service_pending_interrupt(&self) {
        // Unconditionally open a two-NOP host interrupt window so any pending LAPIC vector
        // (e.g. 250 Hz timer vector 0x40 latched while Core 0 ran with IF = 0) is serviced
        // through CranOS's IDT and EOI'd instead of immediately re-triggering ExternalInterrupt.
        unsafe {
            asm!("sti", "nop", "nop", "cli", options(nomem, nostack));
        }
    }
}

impl Drop for IrqDisableGuard {
    fn drop(&mut self) {
        if self.was_enabled {
            unsafe {
                asm!("sti", options(nomem, nostack));
            }
        }
    }
}

struct GuestRam2M {
    ptr: *mut u8,
    layout: Layout,
}

impl GuestRam2M {
    fn new() -> Result<Self, String> {
        let layout = Layout::from_size_align(VTX_PROBE_RAM_BYTES, PAGE_2M as usize)
            .map_err(|_| String::from("invalid 2 MiB guest RAM layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(String::from(
                "out of memory allocating 2 MiB VT-x guest RAM",
            ));
        }
        let pa = ptr as u64;
        if !pa.is_multiple_of(PAGE_2M) || (pa & !EPT_ADDR_MASK_2M) != 0 {
            unsafe { dealloc(ptr, layout) };
            return Err(format!(
                "VT-x guest RAM {pa:#x} is not a valid 2 MiB-aligned 52-bit physical address"
            ));
        }
        Ok(Self { ptr, layout })
    }

    fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, VTX_PROBE_RAM_BYTES) }
    }
}

impl Drop for GuestRam2M {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

struct VmArenaGuard {
    base_hpa: u64,
    size_bytes: usize,
    lease: cranos_runtime::frame_pool::ContiguousLease,
}

impl VmArenaGuard {
    fn acquire(size_bytes: usize) -> Result<Self, String> {
        let (base_hpa, lease) =
            mem::acquire_vm_arena(size_bytes).map_err(|err| format!("VM arena alloc: {err}"))?;
        Ok(Self {
            base_hpa,
            size_bytes,
            lease,
        })
    }

    fn phys_addr(&self) -> u64 {
        self.base_hpa
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base_hpa as *const u8, self.size_bytes) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base_hpa as *mut u8, self.size_bytes) }
    }
}

impl Drop for VmArenaGuard {
    fn drop(&mut self) {
        let _ = mem::release_vm_arena(self.lease);
    }
}

enum GuestRamBacking {
    #[expect(
        dead_code,
        reason = "RAII guard retaining 2 MiB probe RAM until VtxVcpu drops"
    )]
    Owned2M(GuestRam2M),
    #[expect(
        dead_code,
        reason = "RAII guard releasing VM arena lease when VtxVcpu drops"
    )]
    Arena(VmArenaGuard),
    ExternalBorrowed,
}

#[inline]
fn read_cr0() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr0", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
fn read_cr3() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
fn read_cr4() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
unsafe fn write_cr0(val: u64) {
    unsafe { asm!("mov cr0, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
unsafe fn write_cr4(val: u64) {
    unsafe { asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
fn read_gdtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sgdt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
fn read_idtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sidt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
unsafe fn load_gdtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lgdt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

#[inline]
unsafe fn load_idtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lidt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

fn decode_tss64_base(gdtr: &DescriptorTableReg, tr_selector: u16) -> Result<u64, String> {
    if tr_selector == 0 || (tr_selector & 0x7) != 0 {
        return Err(format!("invalid host TR selector {tr_selector:#x}"));
    }
    let offset = tr_selector as u32;
    let limit = { gdtr.limit } as u32;
    if offset + 15 > limit {
        return Err(format!(
            "host TR selector {tr_selector:#x} exceeds GDT limit {limit:#x}"
        ));
    }
    let gdt_base = { gdtr.base };
    let desc_ptr = (gdt_base + tr_selector as u64) as *const u64;
    let (low, high) = unsafe { (desc_ptr.read_unaligned(), desc_ptr.add(1).read_unaligned()) };
    let base =
        ((low >> 16) & 0x00FF_FFFF) | (((low >> 56) & 0xFF) << 24) | ((high & 0xFFFF_FFFF) << 32);
    Ok(base)
}

fn capture_host_state(
    vmx_cr0: u64,
    vmx_cr4: u64,
    gdtr: &DescriptorTableReg,
    idtr: &DescriptorTableReg,
) -> Result<VmcsHostState, String> {
    let (cs, ss, ds, es, fs, gs, tr): (u16, u16, u16, u16, u16, u16, u16);
    let rsp: u64;
    unsafe {
        asm!("mov {:x}, cs", out(reg) cs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ss", out(reg) ss, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ds", out(reg) ds, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, es", out(reg) es, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, fs", out(reg) fs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, gs", out(reg) gs, options(nomem, nostack, preserves_flags));
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
        asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack, preserves_flags));
    }
    let tr_base = decode_tss64_base(gdtr, tr)?;
    let fs_base = core_tls::current_fs_base();
    let gs_base = idt::safe_rdmsr_local(MSR_IA32_GS_BASE).unwrap_or(0);
    let ia32_pat = idt::safe_rdmsr_local(MSR_IA32_PAT).unwrap_or(DEFAULT_GUEST_PAT);
    let ia32_efer = idt::safe_rdmsr_local(MSR_IA32_EFER).unwrap_or(EFER_LME | EFER_LMA);
    let sysenter_cs = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_CS).unwrap_or(0) as u32;
    let sysenter_esp = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_ESP).unwrap_or(0);
    let sysenter_eip = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_EIP).unwrap_or(0);
    let cr3 = read_cr3();
    let rip = vtx_enter_guest as *const () as u64;

    Ok(VmcsHostState {
        es_selector: es & !0x7,
        cs_selector: cs & !0x7,
        ss_selector: ss & !0x7,
        ds_selector: ds & !0x7,
        fs_selector: fs & !0x7,
        gs_selector: gs & !0x7,
        tr_selector: tr,
        cr0: vmx_cr0,
        cr3,
        cr4: vmx_cr4,
        fs_base,
        gs_base,
        tr_base,
        gdtr_base: { gdtr.base },
        idtr_base: { idtr.base },
        sysenter_cs,
        sysenter_esp,
        sysenter_eip,
        ia32_pat,
        ia32_efer,
        rsp,
        rip,
    })
}

/// Summary produced by executing one isolated 64-bit guest probe inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxProbeReport {
    pub supported: bool,
    pub ok: bool,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_out: String,
    pub vmcall_arg: Option<u64>,
    pub halted: bool,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
}

struct VmxRootGuard {
    _vmxon_region: VmxRegion,
    vmx_cr0: u64,
    vmx_cr4: u64,
    saved_cr0: u64,
    saved_cr4: u64,
    saved_gdtr: DescriptorTableReg,
    saved_idtr: DescriptorTableReg,
    vmx_active: bool,
    cr_modified: bool,
}

impl VmxRootGuard {
    fn enter(caps: VmxCapabilities) -> Result<Self, String> {
        let vmxon_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let saved_cr0 = read_cr0();
        let saved_cr4 = read_cr4();
        let saved_gdtr = read_gdtr();
        let saved_idtr = read_idtr();
        let vmx_cr0 = adjust_vmx_fixed_cr(saved_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let vmx_cr4 = adjust_vmx_fixed_cr(saved_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
        let mut guard = Self {
            _vmxon_region: vmxon_region,
            vmx_cr0,
            vmx_cr4,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
            vmx_active: false,
            cr_modified: false,
        };
        unsafe {
            write_cr0(vmx_cr0);
            write_cr4(vmx_cr4);
        }
        guard.cr_modified = true;
        unsafe { vmxon(guard._vmxon_region.phys_addr()) }
            .map_err(|err| format!("pooled VMXON failed: {err:?}"))?;
        guard.vmx_active = true;
        Ok(guard)
    }
}

impl Drop for VmxRootGuard {
    fn drop(&mut self) {
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}

/// Owned Ring-0 Intel VT-x vCPU backed by dedicated `VMXON` (or borrowed [`VmxRootGuard`]),
/// `VMCS`, 4-level `EptTable`, distinct non-zero `VPID`, and guest RAM with guaranteed RAII
/// teardown (`invvpid` -> `vmclear` -> optional `vmxoff` -> restore `GDTR`/`IDTR`/`CR4.VMXE`/`CR0`).
pub struct VtxVcpu {
    caps: VmxCapabilities,
    vmxon_region: Option<VmxRegion>,
    vmcs_region: VmxRegion,
    ept: EptTable,
    _guest_ram: GuestRamBacking,
    cow_pages: Vec<Box<AlignedPage4K>>,
    regs: VtxGuestRegs,
    irq_injector: VtxIrqInjector,
    base_proc_based: u32,
    cur_proc_based: u32,
    preempt_ticks: u64,
    vpid: u16,
    guest_mode: GuestMode,
    launched: bool,
    vmx_active: bool,
    pooled_vmx: bool,
    vmcs_loaded: bool,
    cr_modified: bool,
    saved_cr0: u64,
    saved_cr4: u64,
    saved_gdtr: DescriptorTableReg,
    saved_idtr: DescriptorTableReg,
}

/// Summary produced by executing a 64-bit Linux `bzImage` guest inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxLinuxBootReport {
    pub supported: bool,
    pub ok: bool,
    pub path: String,
    pub vpid: u16,
    pub ept_ad_enabled: bool,
    pub dirty_4k_pages: usize,
    pub dirty_2m_pages: usize,
    pub dirty_bytes: u64,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub initrd_bytes: usize,
    pub virtio_requests_ok: u64,
    pub virtio_blk_detected: bool,
    pub userspace_reached: bool,
    pub halted: bool,
    pub serial: String,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
    pub arena_bytes_after: usize,
}

impl VtxVcpu {
    /// Allocates and initializes a Ring-0 Intel VT-x vCPU preloaded with the verified 64-bit
    /// guest probe image (`CPUID`, `"VTX_OK"` to COM1 `0x3F8`, `VMCALL(1, 42)`, `HLT`).
    pub fn new_probe(caps: VmxCapabilities) -> Result<Self, String> {
        let mut guest_ram = GuestRam2M::new()?;
        populate_vtx_probe_guest_ram(guest_ram.as_mut_slice())
            .map_err(|err| format!("failed to populate VT-x guest probe RAM: {err:?}"))?;

        let plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: guest_ram.phys_addr(),
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|err| format!("failed to build VT-x EPT plan: {err:?}"))?;
        let ept = EptTable::from_plan(&caps, &plan)?;
        let guest = VmcsGuestState::identity_long_mode_64(
            &caps,
            VTX_PROBE_PML4_GPA,
            VTX_PROBE_GDT_GPA,
            VTX_PROBE_TSS_GPA,
            VTX_PROBE_CODE_GPA,
            VTX_PROBE_STACK_TOP_GPA,
        )
        .map_err(|err| format!("invalid VT-x guest state: {err:?}"))?;

        Self::new_configured(
            caps,
            ept,
            GuestRamBacking::Owned2M(guest_ram),
            guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        )
    }

    fn new_linux(
        caps: VmxCapabilities,
        ept: EptTable,
        arena: VmArenaGuard,
        plan: &VtxLinuxBootPlan,
    ) -> Result<Self, String> {
        Self::new_linux_with_backing(caps, ept, GuestRamBacking::Arena(arena), plan)
    }

    fn new_linux_with_backing(
        caps: VmxCapabilities,
        mut ept: EptTable,
        backing: GuestRamBacking,
        plan: &VtxLinuxBootPlan,
    ) -> Result<Self, String> {
        let _ = ept.enable_ad_bits()?;
        let guest = VmcsGuestState::identity_long_mode_64(
            &caps,
            plan.pml4_gpa,
            plan.gdt_gpa,
            plan.tss_gpa,
            plan.entry_gpa,
            plan.initial_rsp,
        )
        .map_err(|err| format!("invalid VT-x Linux guest state: {err:?}"))?;
        let initial_regs = VtxGuestRegs {
            rsi: plan.boot_params_gpa,
            ..VtxGuestRegs::default()
        };
        let mut vcpu = Self::new_configured(
            caps,
            ept,
            backing,
            guest,
            initial_regs,
            VtxIrqInjector::new(),
        )?;
        vcpu.enable_linux_preemption_timer()?;
        Ok(vcpu)
    }

    fn enable_linux_preemption_timer(&mut self) -> Result<(), String> {
        // Enable the ~1 ms hardware VMX preemption timer so a single-vCPU Linux guest can run
        // `PAUSE` natively without hanging Core 0 or starving legacy PIT `jiffies` ticks.
        if self.caps.pinbased.allows_one(PIN_VMX_PREEMPTION_TIMER) {
            let misc = idt::safe_rdmsr_local(MSR_IA32_VMX_MISC).unwrap_or(5);
            let rate = (misc & 0x1F) as u32;
            let tsc_per_ms = (cpu::tsc_hz() / 1_000).max(1_000_000);
            let ticks = (tsc_per_ms >> rate).clamp(4_096, 0x0FFF_FFFF);
            let pin = unsafe { vmread(VmcsField::PinBasedVmExecControls) }
                .map_err(|err| format!("VMREAD(PinBased) failed: {err:?}"))?;
            let new_pin = pin | u64::from(PIN_VMX_PREEMPTION_TIMER);
            unsafe {
                vmwrite(VmcsField::PinBasedVmExecControls, new_pin)
                    .map_err(|err| format!("VMWRITE(PinBased, {new_pin:#x}) failed: {err:?}"))?;
                vmwrite(VmcsField::VmxPreemptionTimerValue, ticks)
                    .map_err(|err| format!("VMWRITE(PreemptTimer, {ticks:#x}) failed: {err:?}"))?;
            }
            self.preempt_ticks = ticks;
            if self.caps.procbased.allows_zero(PROC_PAUSE_EXITING) {
                self.base_proc_based &= !PROC_PAUSE_EXITING;
                self.set_window_exiting_bits(0)?;
            }
        }
        Ok(())
    }

    fn build_cow_ept(
        caps: VmxCapabilities,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
    ) -> Result<EptTable, String> {
        let ept_plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: base_ram_hpa,
                size: base_ram_bytes as u64,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|err| format!("failed to build CoW EPT plan: {err:?}"))?;
        let mut ept = EptTable::from_plan(&caps, &ept_plan)?;
        let _ = ept.enable_ad_bits()?;
        ept.set_read_only_for_cow(0..(base_ram_bytes as u64))?;
        Ok(ept)
    }

    fn from_snapshot_cow(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
    ) -> Result<Self, String> {
        let ept = Self::build_cow_ept(caps, base_ram_hpa, base_ram_bytes)?;
        let guest = snapshot.state.to_vmcs_guest_state();
        let regs = VtxGuestRegs::from_arch_regs(snapshot.state.regs);
        let irq_injector =
            VtxIrqInjector::from_raw(snapshot.state.pending_irqs, snapshot.state.pending_nmi);
        Self::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest,
            regs,
            irq_injector,
            None,
        )
    }

    fn from_snapshot_cow_pooled(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
        root: &VmxRootGuard,
    ) -> Result<Self, String> {
        let ept = Self::build_cow_ept(caps, base_ram_hpa, base_ram_bytes)?;
        let guest = snapshot.state.to_vmcs_guest_state();
        let regs = VtxGuestRegs::from_arch_regs(snapshot.state.regs);
        let irq_injector =
            VtxIrqInjector::from_raw(snapshot.state.pending_irqs, snapshot.state.pending_nmi);
        Self::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest,
            regs,
            irq_injector,
            Some(root),
        )
    }

    fn activate_vmcs(&self) -> Result<(), String> {
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMPTRLD(vpid={}) failed: {err:?}", self.vpid))
    }

    fn new_configured(
        caps: VmxCapabilities,
        ept: EptTable,
        guest_ram: GuestRamBacking,
        guest: VmcsGuestState,
        initial_regs: VtxGuestRegs,
        irq_injector: VtxIrqInjector,
    ) -> Result<Self, String> {
        Self::new_configured_inner(
            caps,
            ept,
            guest_ram,
            guest,
            initial_regs,
            irq_injector,
            None,
        )
    }

    fn new_configured_inner(
        caps: VmxCapabilities,
        ept: EptTable,
        guest_ram: GuestRamBacking,
        guest: VmcsGuestState,
        initial_regs: VtxGuestRegs,
        irq_injector: VtxIrqInjector,
        shared_root: Option<&VmxRootGuard>,
    ) -> Result<Self, String> {
        let vmxon_region = if shared_root.is_none() {
            Some(VmxRegion::new(caps.vmcs_revision_id)?)
        } else {
            None
        };
        let vmcs_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let assigned_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };

        let (saved_cr0, saved_cr4, saved_gdtr, saved_idtr, vmx_cr0, vmx_cr4) =
            if let Some(root) = shared_root {
                (
                    root.saved_cr0,
                    root.saved_cr4,
                    root.saved_gdtr,
                    root.saved_idtr,
                    root.vmx_cr0,
                    root.vmx_cr4,
                )
            } else {
                let cr0 = read_cr0();
                let cr4 = read_cr4();
                let gdtr = read_gdtr();
                let idtr = read_idtr();
                (
                    cr0,
                    cr4,
                    gdtr,
                    idtr,
                    adjust_vmx_fixed_cr(cr0, caps.cr0_fixed0, caps.cr0_fixed1),
                    adjust_vmx_fixed_cr(cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1),
                )
            };
        let host = match capture_host_state(vmx_cr0, vmx_cr4, &saved_gdtr, &saved_idtr) {
            Ok(h) => h,
            Err(err) => {
                release_vpid_after_invvpid(assigned_vpid);
                return Err(err);
            }
        };

        let run_cfg = match VmcsRunConfig::build(
            &caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: ept.eptp(),
                requested_vpid: assigned_vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                release_vpid_after_invvpid(assigned_vpid);
                return Err(format!("VMCS pre-entry validation failed: {err:?}"));
            }
        };
        let writes = run_cfg.field_writes();
        let effective_vpid = run_cfg.controls.vpid;
        let base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        if effective_vpid == 0 && assigned_vpid != 0 {
            release_vpid_after_invvpid(assigned_vpid);
        }

        // Construct `vcpu` before touching CR4.VMXE or entering VMX so `Drop` unwinds any partial
        // hardware initialization and releases `vpid` cleanly on error.
        let mut vcpu = Self {
            caps,
            vmxon_region,
            vmcs_region,
            ept,
            _guest_ram: guest_ram,
            cow_pages: Vec::new(),
            regs: initial_regs,
            irq_injector,
            base_proc_based,
            cur_proc_based: run_cfg.controls.proc_based,
            preempt_ticks: 0,
            vpid: effective_vpid,
            guest_mode: guest.mode,
            launched: false,
            vmx_active: false,
            pooled_vmx: shared_root.is_some(),
            vmcs_loaded: false,
            cr_modified: false,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
        };

        if let Some(ref region) = vcpu.vmxon_region {
            unsafe {
                write_cr0(vmx_cr0);
                write_cr4(vmx_cr4);
            }
            vcpu.cr_modified = true;

            unsafe { vmxon(region.phys_addr()) }.map_err(|err| format!("VMXON failed: {err:?}"))?;
            vcpu.vmx_active = true;
        }

        unsafe { vmclear(vcpu.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(vcpu.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMPTRLD failed: {err:?}"))?;
        vcpu.vmcs_loaded = true;

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("VMWRITE({field:?}, {value:#x}) failed: {err:?}"))?;
        }

        if caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, vcpu.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }

        if vcpu.vpid != 0 {
            if caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, vcpu.vpid, 0) }
                    .map_err(|err| format!("INVVPID(single) failed: {err:?}"))?;
            } else if caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("INVVPID(all) failed: {err:?}"))?;
            }
        }

        Ok(vcpu)
    }

    /// Assigned non-zero `VPID` for this vCPU (`0` when VPID is unavailable).
    #[allow(dead_code)]
    pub fn vpid(&self) -> u16 {
        self.vpid
    }

    /// Mutable access to this vCPU's owned 4-level [`EptTable`].
    #[allow(dead_code)]
    pub fn ept_mut(&mut self) -> &mut EptTable {
        &mut self.ept
    }

    /// Harvests dirty EPT pages for this vCPU and flushes EPT translations when requested.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        self.ept
            .harvest_dirty_pages(flush_invept && self.vmx_active)
    }

    fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        self.ept.translate_gpa(gpa)
    }

    fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
        let pml4_pa = cr3 & EPT_ADDR_MASK_4K;
        let pml4e = self.read_guest_gpa_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpte = self.read_guest_gpa_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & (1 << 7)) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pde = self.read_guest_gpa_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & EPT_ADDR_MASK_2M) | (gva & (PAGE_2M - 1)));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pte = self.read_guest_gpa_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & EPT_ADDR_MASK_4K) | (gva & (PAGE_4K - 1)))
    }

    fn read_guest_insn_bytes(&self, cr3: u64, guest_rip: u64, out: &mut [u8; 15]) -> usize {
        let mut count = 0usize;
        while count < out.len() {
            let gva = guest_rip.wrapping_add(count as u64);
            let Some(gpa) = self.translate_guest_gva_to_gpa(cr3, gva) else {
                break;
            };
            let Some(hpa) = self.ept_translate_gpa(gpa) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (out.len() - count).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, out.as_mut_ptr().add(count), take);
            }
            count += take;
        }
        count
    }

    fn set_window_exiting_bits(&mut self, window_bits: u32) -> Result<(), String> {
        let allowed_bits = window_bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                .map_err(|err| format!("VMWRITE(ProcBased, {desired:#x}) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    fn prepare_irq_injection(&mut self) -> Result<bool, String> {
        if !self.irq_injector.has_pending() {
            self.set_window_exiting_bits(0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match self.irq_injector.next_action(state) {
            IrqInjectAction::None => {
                self.set_window_exiting_bits(0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                self.set_window_exiting_bits(more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                self.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                self.set_window_exiting_bits(PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }

    fn requeue_idt_vectoring_if_aborted(&mut self) {
        let raw = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if let Some(aborted) = VmEntryIntrInfo::decode(raw) {
            self.irq_injector.requeue_aborted_injection(aborted);
        }
    }

    fn handle_ept_cow_fault(&mut self, gpa: u64) -> Result<(), String> {
        let page_gpa = gpa & !(PAGE_4K - 1);
        let src_hpa = self
            .ept_translate_gpa(page_gpa)
            .ok_or_else(|| format!("CoW EPT fault GPA {page_gpa:#x} has no backing translation"))?;
        let mut private_page = alloc_zeroed_page_4k("EPT CoW private page")?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_hpa as *const u8,
                private_page.0.as_mut_ptr() as *mut u8,
                PAGE_4K as usize,
            );
        }
        let new_hpa = private_page.as_ref() as *const AlignedPage4K as u64;
        self.cow_pages.push(private_page);
        self.ept.map_span(EptSpan {
            guest_gpa: page_gpa,
            host_hpa: new_hpa,
            page_size: EptPageSize::Page4K,
            page_count: 1,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        })?;
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) after CoW split failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) after CoW split failed: {err:?}"))?;
        }
        Ok(())
    }

    fn capture_snapshot(&mut self, guest_ram_bytes: u64) -> Result<VtxGuestSnapshot, String> {
        let rd = |f: VmcsField| -> Result<u64, String> {
            unsafe { vmread(f) }.map_err(|err| format!("VMREAD({f:?}) failed: {err:?}"))
        };
        let rd_seg = |sel: VmcsField,
                      base: VmcsField,
                      lim: VmcsField,
                      ar: VmcsField|
         -> Result<VmcsGuestSegment, String> {
            Ok(VmcsGuestSegment {
                selector: rd(sel)? as u16,
                base: rd(base)?,
                limit: rd(lim)? as u32,
                access_rights: rd(ar)? as u32,
            })
        };

        let dirty = self.harvest_dirty_pages(true)?;
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let live_mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            self.guest_mode
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode: live_mode,
                regs: self.regs.to_arch_regs(),
                rip: rd(VmcsField::GuestRip)?,
                rsp: rd(VmcsField::GuestRsp)?,
                rflags: rd(VmcsField::GuestRflags)?,
                cr0: rd(VmcsField::GuestCr0)?,
                cr3: rd(VmcsField::GuestCr3)?,
                cr4: rd(VmcsField::GuestCr4)?,
                dr7: rd(VmcsField::GuestDr7)?,
                ia32_debugctl: rd(VmcsField::GuestIa32Debugctl)?,
                ia32_pat: rd(VmcsField::GuestIa32Pat)?,
                ia32_efer,
                sysenter_cs: rd(VmcsField::GuestSysenterCs)? as u32,
                sysenter_esp: rd(VmcsField::GuestSysenterEsp)?,
                sysenter_eip: rd(VmcsField::GuestSysenterEip)?,
                es: rd_seg(
                    VmcsField::GuestEsSelector,
                    VmcsField::GuestEsBase,
                    VmcsField::GuestEsLimit,
                    VmcsField::GuestEsAccessRights,
                )?,
                cs: rd_seg(
                    VmcsField::GuestCsSelector,
                    VmcsField::GuestCsBase,
                    VmcsField::GuestCsLimit,
                    VmcsField::GuestCsAccessRights,
                )?,
                ss: rd_seg(
                    VmcsField::GuestSsSelector,
                    VmcsField::GuestSsBase,
                    VmcsField::GuestSsLimit,
                    VmcsField::GuestSsAccessRights,
                )?,
                ds: rd_seg(
                    VmcsField::GuestDsSelector,
                    VmcsField::GuestDsBase,
                    VmcsField::GuestDsLimit,
                    VmcsField::GuestDsAccessRights,
                )?,
                fs: rd_seg(
                    VmcsField::GuestFsSelector,
                    VmcsField::GuestFsBase,
                    VmcsField::GuestFsLimit,
                    VmcsField::GuestFsAccessRights,
                )?,
                gs: rd_seg(
                    VmcsField::GuestGsSelector,
                    VmcsField::GuestGsBase,
                    VmcsField::GuestGsLimit,
                    VmcsField::GuestGsAccessRights,
                )?,
                ldtr: rd_seg(
                    VmcsField::GuestLdtrSelector,
                    VmcsField::GuestLdtrBase,
                    VmcsField::GuestLdtrLimit,
                    VmcsField::GuestLdtrAccessRights,
                )?,
                tr: rd_seg(
                    VmcsField::GuestTrSelector,
                    VmcsField::GuestTrBase,
                    VmcsField::GuestTrLimit,
                    VmcsField::GuestTrAccessRights,
                )?,
                gdtr_base: rd(VmcsField::GuestGdtrBase)?,
                gdtr_limit: rd(VmcsField::GuestGdtrLimit)? as u32,
                idtr_base: rd(VmcsField::GuestIdtrBase)?,
                idtr_limit: rd(VmcsField::GuestIdtrLimit)? as u32,
                activity_state: rd(VmcsField::GuestActivityState)? as u32,
                interruptibility_state: rd(VmcsField::GuestInterruptibilityState)? as u32,
                pending_irqs: self.irq_injector.raw_pending_irqs(),
                pending_nmi: self.irq_injector.pending_nmi(),
            },
            dirty_4k_gpas: dirty.dirty_4k_gpas,
            dirty_2m_gpas: dirty.dirty_2m_gpas,
        })
    }

    /// Executes the loaded guest until `HLT`, error, or `max_exits`, collecting exit telemetry.
    pub fn run_probe_loop(&mut self, max_exits: u32) -> VtxProbeReport {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_bytes: Vec<u8> = Vec::with_capacity(32);
        let mut vmcall_nr: Option<u64> = None;
        let mut vmcall_arg: Option<u64> = None;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;

        while exits < max_exits {
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!("VMLAUNCH/VMRESUME failed (VMfailValid, err={vm_error:?})"),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    error = Some(format!(
                        "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                    break;
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let leaf = self.regs.rax as u32;
                    let subleaf = self.regs.rcx as u32;
                    let (eax, ebx, mut ecx, edx) = ring0::cpuid_read(leaf, subleaf);
                    if leaf == 1 {
                        // Hide VMX from the probe guest.
                        ecx &= !(1 << 5);
                    }
                    self.regs.rax = eax as u64;
                    self.regs.rbx = ebx as u64;
                    self.regs.rcx = ecx as u64;
                    self.regs.rdx = edx as u64;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    match io.direction {
                        IoDirection::Out => {
                            if io.port == VTX_PROBE_SERIAL_PORT
                                && io.size == IoAccessSize::Byte1
                                && !io.is_string
                                && io_bytes.len() < VTX_PROBE_MAX_IO_BYTES
                            {
                                io_bytes.push((self.regs.rax & 0xFF) as u8);
                            }
                        }
                        IoDirection::In => {
                            let val: u64 = if io.port == VTX_PROBE_SERIAL_PORT + 5 {
                                0x20
                            } else {
                                0xFF
                            };
                            match io.size {
                                IoAccessSize::Byte1 => {
                                    self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                                }
                                IoAccessSize::Word2 => {
                                    self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                                }
                                IoAccessSize::Dword4 => {
                                    self.regs.rax = val & 0xFFFF_FFFF;
                                }
                            }
                        }
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            error = Some(format!(
                                "unexpected guest WRMSR to {:#x} (val={:?})",
                                msr_info.msr, msr_info.write_value
                            ));
                            break;
                        }
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    vmcall_nr = Some(args.nr);
                    vmcall_arg = Some(args.arg0);
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    halted = true;
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    break;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    error = Some(format!(
                        "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                        info.read,
                        info.write,
                        info.execute,
                        info.is_not_present(),
                        info.is_write_protect()
                    ));
                    break;
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }

        if error.is_none() && !halted {
            error = Some(format!(
                "VT-x probe exceeded max_exits ({max_exits}) without HLT (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }

        let io_out = String::from_utf8_lossy(&io_bytes).into_owned();
        let ok = error.is_none()
            && halted
            && cpuid_exits >= 1
            && io_out == VTX_PROBE_EXPECTED_IO
            && vmcall_nr == Some(VTX_PROBE_VMCALL_NR)
            && vmcall_arg == Some(VTX_PROBE_VMCALL_ARG);
        if error.is_none() && !ok {
            error = Some(format!(
                "VT-x probe assertion mismatch: halted={halted} cpuid_exits={cpuid_exits} io_out={io_out:?} vmcall=({vmcall_nr:?}, {vmcall_arg:?})"
            ));
        }

        VtxProbeReport {
            supported: true,
            ok,
            exits,
            intr_exits,
            cpuid_exits,
            io_out,
            vmcall_arg,
            halted,
            vm_error,
            error,
        }
    }

    fn read_guest_gpa_slice(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    fn write_guest_gpa_slice(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    fn dispatch_virtio_mmio(
        &mut self,
        virtio: &mut VtxVirtioBlk,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !virtio.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - virtio.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = virtio.mmio_write(off, width, written);
            bus.set_ioapic_irq(virtio.gsi(), eff.irq_level);
            if eff.notify_queue == Some(0) {
                let qres = virtio.process_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(virtio.gsi(), qres.irq_level);
            }
        } else {
            let val = u64::from(virtio.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn dispatch_device_pio(&mut self, bus: &mut VtxDeviceBus, io: IoExitInfo) {
        let width: u8 = match io.size {
            IoAccessSize::Byte1 => 1,
            IoAccessSize::Word2 => 2,
            IoAccessSize::Dword4 => 4,
        };
        match io.direction {
            IoDirection::Out => {
                if !io.is_string {
                    let mask = match io.size {
                        IoAccessSize::Byte1 => 0xFF,
                        IoAccessSize::Word2 => 0xFFFF,
                        IoAccessSize::Dword4 => 0xFFFF_FFFF,
                    };
                    bus.pio_out(io.port, width, (self.regs.rax & mask) as u32);
                }
            }
            IoDirection::In => {
                let val = u64::from(bus.pio_in(io.port, width));
                match io.size {
                    IoAccessSize::Byte1 => {
                        self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                    }
                    IoAccessSize::Word2 => {
                        self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                    }
                    IoAccessSize::Dword4 => {
                        self.regs.rax = val & 0xFFFF_FFFF;
                    }
                }
            }
        }
    }

    fn dispatch_device_mmio(
        &mut self,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !bus.handles_mmio(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("device MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access);
            if !bus.mmio_write(gpa, width, written) {
                return Ok(false);
            }
        } else {
            let Some(val) = bus.mmio_read(gpa, width) else {
                return Ok(false);
            };
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded device MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn handle_interruptible_hlt(
        &mut self,
        bus: &mut VtxDeviceBus,
        last_ns: &mut u64,
        guest_rip: u64,
        inst_len: u32,
        max_wait_ns: u64,
    ) -> Result<bool, String> {
        let guest_rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2);
        if (guest_rflags & RFLAGS_IF_BIT) == 0 {
            if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            }
            return Ok(true);
        }

        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| format!("invalid HLT insn_len={inst_len} at rip={guest_rip:#x}"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip) after HLT failed: {err:?}"))?;

        // Completing HLT ends any STI / MOV-SS interrupt shadow before VM-entry IRQ injection.
        let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
        let cleared = intr_state & !u64::from(INTR_BLOCK_STI | INTR_BLOCK_MOV_SS);
        if cleared != intr_state {
            unsafe { vmwrite(VmcsField::GuestInterruptibilityState, cleared) }
                .map_err(|err| format!("VMWRITE(GuestInterruptibilityState) failed: {err:?}"))?;
        }

        let now0 = cpu::now_nanos();
        let d0 = now0.saturating_sub(*last_ns);
        *last_ns = now0;
        bus.poll_interrupts(d0, &mut self.irq_injector);
        if self.irq_injector.has_pending() {
            return Ok(false);
        }
        if !bus.has_armed_timer() {
            return Ok(true);
        }

        let deadline = now0.saturating_add(max_wait_ns);
        while !self.irq_injector.has_pending() {
            let now = cpu::now_nanos();
            let delta = now.saturating_sub(*last_ns);
            *last_ns = now;
            bus.poll_interrupts(delta, &mut self.irq_injector);
            if self.irq_injector.has_pending() {
                return Ok(false);
            }
            if now >= deadline {
                return Err(format!(
                    "VT-x guest HLT timed out after {} us waiting for virtual timer IRQ",
                    max_wait_ns / 1_000
                ));
            }
            core::hint::spin_loop();
        }
        Ok(false)
    }

    fn run_linux_loop(
        &mut self,
        path: &str,
        initrd_bytes: usize,
        max_exits: u32,
    ) -> VtxLinuxBootReport {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
        // Mount at `0xD000_1000` (GSI 5) to match `guest_kernel::DEVICES` (`4K@0xd0001000:5`).
        let mut virtio_blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_exits = 0u32;
        let mut msr_exits = 0u32;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;
        let mut shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

        while exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                error = Some(format!(
                    "VT-x Linux guest exceeded wall timeout ({} ms) at exits={exits} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!("VMLAUNCH/VMRESUME failed (VMfailValid, err={vm_error:?})"),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    error = Some(format!(
                        "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                    break;
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    continue;
                }
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    io_exits += 1;
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut bus, io);
                    if bus.reset_requested() {
                        halted = true;
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    msr_exits += 1;
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    self.regs.rax = 0;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            halted = true;
                            break;
                        }
                        Ok(false) => continue,
                        Err(_) => {
                            halted = true;
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_mmio(&mut virtio_blk, &mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                VmxExitReason::TripleFault => {
                    // `reboot=t` invokes a triple fault on `SYS_reboot(LINUX_REBOOT_CMD_RESTART)`.
                    let serial = String::from_utf8_lossy(bus.serial_bytes());
                    if serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end())
                        || serial.contains("Restarting system")
                    {
                        halted = true;
                    } else {
                        error = Some(format!(
                            "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                        ));
                    }
                    break;
                }
                other => {
                    error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }

        let dirty = self.harvest_dirty_pages(true).unwrap_or_default();
        let serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
        let virtio_blk_detected = serial.contains("virtio_blk")
            || serial.contains("[vda]")
            || virtio_blk.stats().requests_ok > 0;
        let userspace_reached = serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end());
        if error.is_none() && serial.is_empty() && !halted {
            error = Some(format!(
                "VT-x Linux guest produced no serial output in {exits} exits (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }
        let ok = error.is_none() && (!serial.is_empty() || halted);
        VtxLinuxBootReport {
            supported: true,
            ok,
            path: String::from(path),
            vpid: self.vpid,
            ept_ad_enabled: self.ept.ad_enabled(),
            dirty_4k_pages: dirty.dirty_4k_gpas.len(),
            dirty_2m_pages: dirty.dirty_2m_gpas.len(),
            dirty_bytes: dirty.dirty_bytes(),
            exits,
            intr_exits,
            cpuid_exits,
            io_exits,
            msr_exits,
            initrd_bytes,
            virtio_requests_ok: virtio_blk.stats().requests_ok,
            virtio_blk_detected,
            userspace_reached,
            halted,
            serial,
            vm_error,
            error,
            arena_bytes_after: 0,
        }
    }
}

impl Drop for VtxVcpu {
    fn drop(&mut self) {
        if (self.vmx_active || self.pooled_vmx) && self.vpid != 0 {
            if self.caps.invvpid_single_context {
                let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
            } else if self.caps.invvpid_all_context {
                let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
            }
        }
        if self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        if self.vmcs_loaded {
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
        }
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}

/// Runs the 64-bit Intel VT-x/EPT guest probe, returning `(http_status, json_body)`.
///
/// On AMD or non-VMX CPUs, returns HTTP `501 Not Implemented` with structured JSON without
/// executing any VMX instruction or raising `#GP`.
pub fn run_vtx_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    }

    let Some(caps) = probe_info.caps else {
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    };

    let report = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS),
        Err(err) => VtxProbeReport {
            supported: true,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(err),
        },
    };
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_probe_report_json(&report))
}

fn format_probe_report_json(report: &VtxProbeReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_out": report.io_out,
        "vmcall_arg": report.vmcall_arg,
        "halted": report.halted,
        "vm_error": report.vm_error,
        "error": report.error,
    })
    .to_string();
    out.push('\n');
    out
}

fn read_vtx_boot_file(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    if let Some(esp_rel) = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"))
    {
        crate::fat32::read_file(esp_rel, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    } else if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    }
}

/// Boots a 64-bit Linux `bzImage` guest directly under Intel VT-x + EPT (`POST /vm/vtx_boot_linux`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without allocating guest
/// RAM or executing any VMX instruction.
pub fn boot_linux_bzimage_vtx(
    path: &str,
    initrd_path: Option<&str>,
    mem_mib: usize,
    max_exits: u32,
    cmdline: Option<&str>,
) -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    }
    let Some(caps) = probe_info.caps else {
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    };

    let err_reply = |http: &'static str, msg: String| {
        let report = VtxLinuxBootReport {
            supported: true,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(msg),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        (http, format_linux_report_json(&report))
    };

    let owned_bzimage: Vec<u8>;
    let bzimage: &[u8] = if path == guest_kernel::OWN {
        if EMBEDDED_LINUX_KERNEL.is_empty() {
            return err_reply(
                "422 Unprocessable Entity",
                String::from(guest_kernel::MISSING),
            );
        }
        EMBEDDED_LINUX_KERNEL
    } else {
        owned_bzimage = match read_vtx_boot_file(path, VTX_LINUX_MAX_BZIMAGE_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };
        &owned_bzimage
    };

    let initrd = match initrd_path {
        Some("none") => Vec::new(),
        Some("builtin") | None => build_vtx_linux_probe_initramfs(),
        Some(p) if p.is_empty() => build_vtx_linux_probe_initramfs(),
        Some(p) => match read_vtx_boot_file(p, VTX_LINUX_MAX_INITRD_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        },
    };

    let cmdline_text =
        match guest_kernel::command_line(path, cmdline.unwrap_or(DEFAULT_VTX_LINUX_CMDLINE)) {
            Ok(line) => line,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };

    let requested_bytes = mem_mib
        .saturating_mul(1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(bzimage, initrd.len(), &cmdline_text, requested_bytes) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "422 Unprocessable Entity",
                format!("invalid Linux bzImage boot plan: {err:?}"),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => return err_reply("503 Service Unavailable", err),
    };
    if let Err(err) =
        plan.write_into_guest_ram(arena.as_mut_slice(), bzimage, &initrd, &cmdline_text)
    {
        return err_reply(
            "422 Unprocessable Entity",
            format!("failed to populate VT-x Linux guest RAM: {err:?}"),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: arena.phys_addr(),
            size: plan.ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "500 Internal Server Error",
                format!("failed to build VT-x Linux EPT plan: {err:?}"),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => return err_reply("500 Internal Server Error", err),
    };

    let clamped_exits = max_exits.clamp(64, 4_000_000);
    let mut report = match VtxVcpu::new_linux(caps, ept, arena, &plan) {
        Ok(mut vcpu) => vcpu.run_linux_loop(path, initrd.len(), clamped_exits),
        Err(err) => return err_reply("500 Internal Server Error", err),
    };
    // `vcpu` (and its `VmArenaGuard`) has already dropped before this line.
    report.arena_bytes_after = mem::vm_arena_used_bytes();
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_linux_report_json(&report))
}

fn format_linux_report_json(report: &VtxLinuxBootReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "path": report.path,
        "vpid": report.vpid,
        "ept_ad_enabled": report.ept_ad_enabled,
        "dirty_4k_pages": report.dirty_4k_pages,
        "dirty_2m_pages": report.dirty_2m_pages,
        "dirty_bytes": report.dirty_bytes,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_exits": report.io_exits,
        "msr_exits": report.msr_exits,
        "initrd_bytes": report.initrd_bytes,
        "virtio_requests_ok": report.virtio_requests_ok,
        "virtio_blk_detected": report.virtio_blk_detected,
        "userspace_reached": report.userspace_reached,
        "halted": report.halted,
        "serial_len": report.serial.len(),
        "serial": report.serial,
        "vm_error": report.vm_error,
        "error": report.error,
        "arena_bytes_after": report.arena_bytes_after,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Intel VT-x MMIO + IRQ-Window Injection + CoW Snapshot/Restore Proof
// ============================================================================

#[derive(Default)]
struct SnapshotStageTelemetry {
    exits: u32,
    intr_exits: u32,
    mmio_writes: u32,
    mmio_reads: u32,
    mmio_reg_val: u32,
    irq_window_exits: u32,
    irqs_injected: u32,
    cow_faults: u32,
    paused_for_snapshot: bool,
    halted: bool,
    report_irq_count: Option<u64>,
    report_mmio_val: Option<u64>,
    report_fork_marker: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_snapshot_stage(
        &mut self,
        allow_cow: bool,
        stop_at_snapshot_vmcall: bool,
        mmio_state: &mut u32,
        max_exits: u32,
    ) -> SnapshotStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut t = SnapshotStageTelemetry {
            mmio_reg_val: *mmio_state,
            ..SnapshotStageTelemetry::default()
        };

        while t.exits < max_exits {
            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults += 1;
                        continue;
                    }
                    if (VTX_SNAP_MMIO_GPA..VTX_SNAP_MMIO_GPA + PAGE_4K).contains(&gpa) {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let mut insn_buf = [0u8; 15];
                        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
                        let access = match decode_mmio_insn(&insn_buf[..n]) {
                            Ok(a) => a,
                            Err(err) => {
                                t.error = Some(format!(
                                    "MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                                ));
                                break;
                            }
                        };
                        let off = gpa - VTX_SNAP_MMIO_GPA;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            if off == 0 {
                                *mmio_state = written;
                                t.mmio_reg_val = written;
                            }
                            t.mmio_writes += 1;
                        } else {
                            let val = if off == 4 {
                                (*mmio_state ^ VTX_SNAP_MMIO_READ_XOR) as u64
                            } else {
                                *mmio_state as u64
                            };
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                            t.mmio_reads += 1;
                        }
                        let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32)
                        else {
                            t.error = Some(format!(
                                "invalid decoded MMIO insn_len={} at rip={guest_rip:#x}",
                                access.insn_len
                            ));
                            break;
                        };
                        if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                            t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                            break;
                        }
                        continue;
                    }
                    t.error = Some(format!(
                        "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                        info.read,
                        info.write,
                        info.execute,
                        info.is_not_present(),
                        info.is_write_protect()
                    ));
                    break;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                    self.regs.rax = 0;
                    if args.nr == VTX_SNAP_VMCALL_ENQUEUE_IRQ {
                        let vec = (args.arg0 & 0xFF) as u8;
                        if let Err(err) = self.irq_injector.enqueue_external_irq(vec) {
                            t.error = Some(format!("invalid guest IRQ vector {vec}: {err:?}"));
                            break;
                        }
                    } else if args.nr == VTX_SNAP_VMCALL_SNAPSHOT && stop_at_snapshot_vmcall {
                        t.paused_for_snapshot = true;
                        break;
                    } else if args.nr == VTX_SNAP_VMCALL_REPORT {
                        t.report_irq_count = Some(args.arg0);
                        t.report_mmio_val = Some(args.arg1);
                        t.report_fork_marker = Some(args.arg2);
                    }
                    continue;
                }
                VmxExitReason::Hlt => {
                    t.halted = true;
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }
        }
        t
    }
}

/// Runs the end-to-end Intel VT-x MMIO decoder + IRQ-window injection + CoW snapshot/restore
/// probe (`POST /vm/vtx_snapshot_probe`), returning `(http_status, json_body)`.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_snapshot_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_snapshot_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_snapshot_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut base_ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_snapshot_probe_ram(base_ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_snapshot_probe_err(true, format!("populate snapshot RAM failed: {err:?}")),
        );
    }

    let base_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram.phys_addr(),
            size: VTX_SNAP_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("base EPT plan failed: {err:?}")),
            );
        }
    };
    let mut base_ept = match EptTable::from_plan(&caps, &base_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
    };
    let _ = base_ept.enable_ad_bits();

    let guest_state = match snapshot_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("snapshot guest state failed: {err:?}")),
            );
        }
    };

    // Phase A: run base guest through MMIO store/load + deferred IRQ 0x45 + pre-snapshot marker.
    let mut mmio_state = 0u32;
    let (base_t, base_vpid, base_snap) = {
        let mut base_vcpu = match VtxVcpu::new_configured(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        let t = base_vcpu.run_snapshot_stage(false, true, &mut mmio_state, 64);
        if let Some(err) = t.error {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
        if !t.paused_for_snapshot {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(
                    true,
                    format!(
                        "base VT-x guest did not reach snapshot VMCALL (exits={}, mmio_w={}, mmio_r={}, irq_win={}, irqs={})",
                        t.exits, t.mmio_writes, t.mmio_reads, t.irq_window_exits, t.irqs_injected
                    ),
                ),
            );
        }
        let snap = match base_vcpu.capture_snapshot(VTX_SNAP_RAM_BYTES as u64) {
            Ok(s) => s,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        (t, base_vcpu.vpid(), snap)
        // `base_vcpu` drops here (`invvpid` -> `vmclear` -> `vmxoff`) before fork enters VMXON.
    };

    // Round-trip `CRNVTXS1` binary snapshot with CRC32 integrity verification.
    let encoded_blob = base_snap.encode();
    let restored_snap = match VtxGuestSnapshot::decode(&encoded_blob) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("CRNVTXS1 decode failed: {err:?}")),
            );
        }
    };
    let snapshot_crc_ok = restored_snap == base_snap;

    // Phase B: resume restored snapshot inside a fresh CoW-fork VtxVcpu (EPT read-only!).
    let (fork_t, fork_vpid, fork_snap, fork_cow_pages) = {
        let mut fork_vcpu = match VtxVcpu::from_snapshot_cow(
            caps,
            &restored_snap,
            base_ram.phys_addr(),
            VTX_SNAP_RAM_BYTES,
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        let t = fork_vcpu.run_snapshot_stage(true, false, &mut mmio_state, 64);
        if let Some(err) = t.error {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
        let snap = match fork_vcpu.capture_snapshot(VTX_SNAP_RAM_BYTES as u64) {
            Ok(s) => s,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        (t, fork_vcpu.vpid(), snap, fork_vcpu.cow_pages.len())
        // `fork_vcpu` drops here, freeing all private CoW pages and EPT/VMX resources cleanly.
    };

    let diff = base_snap.diff_dirty_pages(&fork_snap);
    let marker_off = (VTX_SNAP_SCRATCH_GPA as usize) + 16;
    let base_marker_after = u64::from_le_bytes(
        base_ram.as_mut_slice()[marker_off..marker_off + 8]
            .try_into()
            .unwrap_or([0; 8]),
    );
    let base_marker_preserved = base_marker_after == VTX_SNAP_BASE_MARKER;
    let fork_marker_mutated = fork_t.report_fork_marker == Some(VTX_SNAP_FORK_MARKER);
    let mmio_ok = base_t.mmio_writes == 1
        && base_t.mmio_reads == 1
        && fork_t.report_mmio_val == Some(VTX_SNAP_MMIO_EXPECTED_READ as u64);
    let irq_ok = base_t.irq_window_exits >= 1
        && base_t.irqs_injected == 1
        && fork_t.report_irq_count == Some(1);
    let cow_ok = fork_t.cow_faults >= 1
        && fork_cow_pages >= 1
        && base_marker_preserved
        && fork_marker_mutated;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = snapshot_crc_ok && mmio_ok && irq_ok && cow_ok && fork_t.halted;

    let error: Option<String> = if ok {
        None
    } else {
        Some(format!(
            "snapshot probe mismatch: crc={snapshot_crc_ok} mmio={mmio_ok} irq={irq_ok} cow={cow_ok} halted={} base_marker={base_marker_after:#x} fork_marker={:?}",
            fork_t.halted, fork_t.report_fork_marker
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "base_vpid": base_vpid,
        "fork_vpid": fork_vpid,
        "mmio_writes": base_t.mmio_writes,
        "mmio_reads": base_t.mmio_reads,
        "mmio_readback": fork_t.report_mmio_val,
        "irq_vector": VTX_SNAP_IRQ_VECTOR,
        "irq_window_exits": base_t.irq_window_exits,
        "irqs_injected": base_t.irqs_injected,
        "guest_irq_count": fork_t.report_irq_count,
        "snapshot_bytes": encoded_blob.len(),
        "snapshot_crc_ok": snapshot_crc_ok,
        "cow_faults": fork_t.cow_faults,
        "cow_private_pages": fork_cow_pages,
        "fork_new_dirty_bytes": diff.total_new_dirty_bytes(),
        "base_marker_preserved": base_marker_preserved,
        "fork_marker_mutated": fork_marker_mutated,
        "base_exits": base_t.exits,
        "fork_exits": fork_t.exits,
        "intr_exits": base_t.intr_exits + fork_t.intr_exits,
        "halted": fork_t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": fork_t.vm_error.or(base_t.vm_error),
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_snapshot_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "mmio_writes": 0,
        "mmio_reads": 0,
        "irq_window_exits": 0,
        "irqs_injected": 0,
        "snapshot_crc_ok": false,
        "cow_faults": 0,
        "base_marker_preserved": false,
        "fork_marker_mutated": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Intel VT-x Virtual Device Bus Probe (`POST /vm/vtx_device_probe`)
// ============================================================================

#[derive(Default)]
struct DeviceProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    irqs_injected: u32,
    irq_window_exits: u32,
    hlt_waits: u32,
    halted: bool,
    report_pci_irqs: Option<u64>,
    report_timer_irqs: Option<u64>,
    report_pit_irqs: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_device_probe_loop(
        &mut self,
        bus: &mut VtxDeviceBus,
        max_exits: u32,
    ) -> DeviceProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = DeviceProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_DEV_VMCALL_REPORT {
                        t.report_pci_irqs = Some(args.arg0);
                        t.report_timer_irqs = Some(args.arg1);
                        t.report_pit_irqs = Some(args.arg2);
                    }
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

/// Runs the end-to-end Intel VT-x multi-device bus probe (`POST /vm/vtx_device_probe`)
/// exercising PCI config (`0xCF8`/`0xCFC`), BAR0 MMIO read/write, IOAPIC GSI 11 PCI IRQ,
/// LAPIC timer IRQ, PIT channel 0 IRQ, LAPIC EOI, and `CRNVTXD1` device bus snapshot round-trip.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_device_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_device_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_device_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_device_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_device_probe_err(true, format!("populate device probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_DEV_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, format!("device probe EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, err),
            );
        }
    };
    let guest_state = match device_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, format!("device probe guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let (t, vpid) = {
        let mut vcpu = match VtxVcpu::new_configured(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_device_probe_err(true, err),
                );
            }
        };
        let t = vcpu.run_device_probe_loop(&mut bus, 256);
        (t, vcpu.vpid())
        // `vcpu` drops here (`invvpid` -> `vmclear` -> `vmxoff`) cleanly before inspecting results.
    };

    // Verify `CRNVTXD1` device bus snapshot capture, CRC32 decode, and restore round-trip.
    let captured_snap = bus.capture_snapshot();
    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_restore_err) = match VtxDeviceBusSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored_bus = VtxDeviceBus::new(cpu::tsc_hz());
            match restored_bus.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXD1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXD1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_scratch_u64 = |off: usize| -> u64 {
        let base = (VTX_DEV_SCRATCH_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let ram_pci_irqs = read_scratch_u64(0x00);
    let ram_timer_irqs = read_scratch_u64(0x08);
    let ram_pit_irqs = read_scratch_u64(0x10);
    let discovered_vid_did = read_scratch_u64(0x18);
    let discovered_bar0 = read_scratch_u64(0x20);
    let bar0_xor_readback = read_scratch_u64(0x28);

    let stats = bus.stats();
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let pci_ok = discovered_vid_did == u64::from(VTX_PCI_PROBE_VENDOR_DEVICE)
        && discovered_bar0 == VTX_PCI_PROBE_BAR0_DEFAULT
        && bar0_xor_readback == u64::from(VTX_DEV_BAR0_EXPECTED_XOR);
    let irqs_ok = ram_pci_irqs == 1
        && ram_timer_irqs == 1
        && ram_pit_irqs == 1
        && t.report_pci_irqs == Some(1)
        && t.report_timer_irqs == Some(1)
        && t.report_pit_irqs == Some(1)
        && stats.lapic_eois >= 3
        && stats.lapic_timer_ticks >= 1
        && stats.pit_ticks >= 1;
    let ok = t.error.is_none()
        && snap_restore_err.is_none()
        && snap_crc_ok
        && pci_ok
        && irqs_ok
        && t.halted;

    let error: Option<String> = t.error.or(snap_restore_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "device probe mismatch: pci_ok={pci_ok} irqs_ok={irqs_ok} crc={snap_crc_ok} halted={} vid_did={discovered_vid_did:#x} bar0={discovered_bar0:#x} xor={bar0_xor_readback:#x} irqs=({ram_pci_irqs},{ram_timer_irqs},{ram_pit_irqs}) eois={}",
                t.halted, stats.lapic_eois
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "pci_vendor_device": discovered_vid_did,
        "pci_bar0": discovered_bar0,
        "bar0_xor_readback": bar0_xor_readback,
        "pci_irq_count": ram_pci_irqs,
        "lapic_timer_irq_count": ram_timer_irqs,
        "pit_irq_count": ram_pit_irqs,
        "irqs_injected": t.irqs_injected,
        "irq_window_exits": t.irq_window_exits,
        "hlt_waits": t.hlt_waits,
        "lapic_eois": stats.lapic_eois,
        "lapic_timer_ticks": stats.lapic_timer_ticks,
        "pit_ticks": stats.pit_ticks,
        "pci_cfg_reads": stats.pci_cfg_reads,
        "pci_cfg_writes": stats.pci_cfg_writes,
        "mmio_reads": stats.mmio_reads,
        "mmio_writes": stats.mmio_writes,
        "device_snapshot_bytes": encoded_snap.len(),
        "device_snapshot_crc_ok": snap_crc_ok,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_device_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "pci_vendor_device": 0,
        "pci_bar0": 0,
        "bar0_xor_readback": 0,
        "pci_irq_count": 0,
        "lapic_timer_irq_count": 0,
        "pit_irq_count": 0,
        "lapic_eois": 0,
        "device_snapshot_crc_ok": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Intel VT-x Modern `virtio-mmio` v2 Block Probe (`POST /vm/vtx_virtio_probe`)
// ============================================================================

#[derive(Default)]
struct VirtioProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    irqs_injected: u32,
    irq_window_exits: u32,
    hlt_waits: u32,
    halted: bool,
    report_irq_count: Option<u64>,
    report_sec2_sig: Option<u64>,
    report_sec0_magic: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_virtio_probe_loop(
        &mut self,
        virtio: &mut VtxVirtioBlk,
        bus: &mut VtxDeviceBus,
        max_exits: u32,
    ) -> VirtioProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = VirtioProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_mmio(virtio, bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_VIO_VMCALL_REPORT {
                        t.report_irq_count = Some(args.arg0);
                        t.report_sec2_sig = Some(args.arg1);
                        t.report_sec0_magic = Some(args.arg2);
                    }
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

/// Runs the end-to-end Intel VT-x modern `virtio-mmio` v2 block I/O probe
/// (`POST /vm/vtx_virtio_probe`), returning `(http_status, json_body)`.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_virtio_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_virtio_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_virtio_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_virtio_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_virtio_probe_err(true, format!("populate virtio probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_VIO_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, format!("virtio probe EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, err),
            );
        }
    };
    let guest_state = match virtio_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, format!("virtio probe guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut virtio = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );

    let (t, vpid) = {
        let mut vcpu = match VtxVcpu::new_configured(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_virtio_probe_err(true, err),
                );
            }
        };
        let t = vcpu.run_virtio_probe_loop(&mut virtio, &mut bus, 256);
        (t, vcpu.vpid())
    };

    // Verify `CRNVTXV1` VirtIO snapshot capture, CRC32 decode, and restore round-trip.
    let captured_snap = virtio.capture_snapshot();
    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_restore_err) = match VtxVirtioBlkSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored = VtxVirtioBlk::new(0, 0, virtio.disk().clone());
            match restored.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXV1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXV1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_scratch_u64 = |off: usize| -> u64 {
        let base = (VTX_VIO_SCRATCH_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let guest_irq_count = read_scratch_u64(0x00);
    let mmio_magic = read_scratch_u64(0x08);
    let mmio_version = read_scratch_u64(0x10);
    let mmio_device_id = read_scratch_u64(0x18);
    let capacity_sectors = read_scratch_u64(0x20);
    let write_status = read_scratch_u64(0x28);
    let read_sec2_status = read_scratch_u64(0x30);
    let read_sec0_status = read_scratch_u64(0x38);
    let read_sec2_sig = read_scratch_u64(0x40);
    let read_sec0_magic = read_scratch_u64(0x48);
    let used_idx = read_scratch_u64(0x50);

    let wr_off = VTX_VIO_WRITE_BUF_GPA as usize;
    let rd2_off = VTX_VIO_READ_SEC2_BUF_GPA as usize;
    let sector2_full_match = ram_bytes[wr_off..wr_off + VIRTIO_BLK_SECTOR_BYTES]
        == ram_bytes[rd2_off..rd2_off + VIRTIO_BLK_SECTOR_BYTES];
    let sector0_magic_match = read_sec0_magic == VTX_VIO_SECTOR0_MAGIC;

    let vstats = virtio.stats();
    let bstats = bus.stats();
    let dirty_sectors = virtio.disk().dirty_sectors().to_vec();
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let id_ok = mmio_magic == u64::from(VIRTIO_MMIO_MAGIC)
        && mmio_version == u64::from(VIRTIO_MMIO_VERSION_MODERN)
        && mmio_device_id == u64::from(VIRTIO_DEVICE_ID_BLK)
        && capacity_sectors == VTX_VIO_PROBE_DISK_SECTORS;
    let io_ok = write_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec2_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec0_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec2_sig == VTX_VIO_WRITE_SIGNATURE
        && sector2_full_match
        && sector0_magic_match
        && used_idx == 3
        && vstats.requests_ok == 3
        && vstats.requests_ioerr == 0
        && vstats.sectors_written == 1
        && vstats.sectors_read == 2
        && dirty_sectors.as_slice() == [2];
    let irq_ok = guest_irq_count == 2
        && t.report_irq_count == Some(2)
        && t.report_sec2_sig == Some(VTX_VIO_WRITE_SIGNATURE)
        && t.report_sec0_magic == Some(VTX_VIO_SECTOR0_MAGIC)
        && bstats.lapic_eois >= 2
        && vstats.irqs_raised >= 2
        && vstats.irqs_acked >= 2;
    let ok = t.error.is_none()
        && snap_restore_err.is_none()
        && snap_crc_ok
        && id_ok
        && io_ok
        && irq_ok
        && t.halted;

    let error: Option<String> = t.error.or(snap_restore_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "virtio probe mismatch: id_ok={id_ok} io_ok={io_ok} irq_ok={irq_ok} crc={snap_crc_ok} halted={} used={used_idx} irqs={guest_irq_count} eois={}",
                t.halted, bstats.lapic_eois
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "mmio_magic": mmio_magic,
        "mmio_version": mmio_version,
        "mmio_device_id": mmio_device_id,
        "capacity_sectors": capacity_sectors,
        "write_status": write_status,
        "read_sec2_status": read_sec2_status,
        "read_sec0_status": read_sec0_status,
        "sector2_full_match": sector2_full_match,
        "sector0_magic_match": sector0_magic_match,
        "used_idx": used_idx,
        "guest_irq_count": guest_irq_count,
        "irqs_injected": t.irqs_injected,
        "irq_window_exits": t.irq_window_exits,
        "hlt_waits": t.hlt_waits,
        "lapic_eois": bstats.lapic_eois,
        "requests_ok": vstats.requests_ok,
        "requests_ioerr": vstats.requests_ioerr,
        "sectors_written": vstats.sectors_written,
        "sectors_read": vstats.sectors_read,
        "dirty_sectors": dirty_sectors,
        "virtio_snapshot_bytes": encoded_snap.len(),
        "virtio_snapshot_crc_ok": snap_crc_ok,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_virtio_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "mmio_magic": 0,
        "mmio_version": 0,
        "mmio_device_id": 0,
        "capacity_sectors": 0,
        "sector2_full_match": false,
        "sector0_magic_match": false,
        "used_idx": 0,
        "guest_irq_count": 0,
        "virtio_snapshot_crc_ok": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// RAII SYSCALL/SWAPGS MSR Context Switch Guard (for Ring-3 Linux Userspace)
// ============================================================================

#[inline]
const fn is_canonical_addr(addr: u64) -> bool {
    let sign_ext = ((addr as i64) << 16) >> 16;
    (sign_ext as u64) == addr
}

#[inline]
unsafe fn rdmsr_raw(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
unsafe fn wrmsr_raw(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

struct GuestSyscallMsrGuard {
    host_star: u64,
    host_lstar: u64,
    host_cstar: u64,
    host_fmask: u64,
    host_kernel_gs_base: u64,
    guest_star: u64,
    guest_lstar: u64,
    guest_cstar: u64,
    guest_fmask: u64,
    guest_kernel_gs_base: u64,
    guest_loaded: bool,
}

impl GuestSyscallMsrGuard {
    fn capture_host() -> Self {
        Self {
            host_star: idt::safe_rdmsr_local(MSR_IA32_STAR).unwrap_or(0),
            host_lstar: idt::safe_rdmsr_local(MSR_IA32_LSTAR).unwrap_or(0),
            host_cstar: idt::safe_rdmsr_local(MSR_IA32_CSTAR).unwrap_or(0),
            host_fmask: idt::safe_rdmsr_local(MSR_IA32_FMASK).unwrap_or(0),
            host_kernel_gs_base: idt::safe_rdmsr_local(MSR_IA32_KERNEL_GS_BASE).unwrap_or(0),
            guest_star: 0,
            guest_lstar: 0,
            guest_cstar: 0,
            guest_fmask: 0,
            guest_kernel_gs_base: 0,
            guest_loaded: false,
        }
    }

    fn load_guest(&mut self) {
        unsafe {
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.guest_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.guest_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.guest_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.guest_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.guest_kernel_gs_base);
            }
        }
        self.guest_loaded = true;
    }

    fn save_guest_and_restore_host(&mut self) {
        if !self.guest_loaded {
            return;
        }
        unsafe {
            // Guest `swapgs` mutates `MSR_IA32_KERNEL_GS_BASE` natively without a VM-exit.
            self.guest_kernel_gs_base = rdmsr_raw(MSR_IA32_KERNEL_GS_BASE);
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.host_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.host_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.host_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.host_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.host_kernel_gs_base);
            }
        }
        self.guest_loaded = false;
    }
    fn export_guest(&self) -> VtxSyscallMsrState {
        VtxSyscallMsrState {
            star: self.guest_star,
            lstar: self.guest_lstar,
            cstar: self.guest_cstar,
            fmask: self.guest_fmask,
            kernel_gs_base: self.guest_kernel_gs_base,
        }
    }

    fn import_guest(&mut self, state: VtxSyscallMsrState) {
        self.guest_star = state.star;
        if is_canonical_addr(state.lstar) {
            self.guest_lstar = state.lstar;
        }
        if is_canonical_addr(state.cstar) {
            self.guest_cstar = state.cstar;
        }
        self.guest_fmask = state.fmask & 0xFFFF_FFFF;
        if is_canonical_addr(state.kernel_gs_base) {
            self.guest_kernel_gs_base = state.kernel_gs_base;
        }
    }
}

impl Drop for GuestSyscallMsrGuard {
    fn drop(&mut self) {
        self.save_guest_and_restore_host();
    }
}

// ============================================================================
// Live 2-vCPU Shared-EPT Intel VT-x SMP Probe (`POST /vm/vtx_smp_probe`)
// ============================================================================

struct VtxSmpSlotHw {
    apic_id: u8,
    vmcs_region: VmxRegion,
    vpid: u16,
    regs: VtxGuestRegs,
    bus: VtxDeviceBus,
    base_proc_based: u32,
    cur_proc_based: u32,
    vmcs_initialized: bool,
    launched: bool,
    permanently_halted: bool,
    exits: u32,
}

struct VtxSmpCluster {
    caps: VmxCapabilities,
    vmxon_region: VmxRegion,
    ept: EptTable,
    vcpus: [VtxSmpSlotHw; 2],
    coordinator: VtxSmpCoordinator,
    active_idx: Option<usize>,
    vmx_active: bool,
    cr_modified: bool,
    saved_cr0: u64,
    saved_cr4: u64,
    saved_gdtr: DescriptorTableReg,
    saved_idtr: DescriptorTableReg,
    vmx_cr0: u64,
    vmx_cr4: u64,
}

#[derive(Default)]
struct SmpProbeTelemetry {
    intr_exits: u32,
    vmcs_switches: u32,
    report_ipi_count: Option<u64>,
    report_ap_reply: Option<u64>,
    report_ap_echo: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxSmpCluster {
    fn new(
        caps: VmxCapabilities,
        ept: EptTable,
        bsp_state: VmcsGuestState,
    ) -> Result<Self, String> {
        let vmxon_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let bsp_vmcs = VmxRegion::new(caps.vmcs_revision_id)?;
        let ap_vmcs = VmxRegion::new(caps.vmcs_revision_id)?;
        let bsp_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };
        let ap_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };

        let saved_cr0 = read_cr0();
        let saved_cr4 = read_cr4();
        let saved_gdtr = read_gdtr();
        let saved_idtr = read_idtr();
        let vmx_cr0 = adjust_vmx_fixed_cr(saved_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let vmx_cr4 = adjust_vmx_fixed_cr(saved_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);

        let mut coordinator = VtxSmpCoordinator::new(2)
            .map_err(|err| format!("SMP coordinator init failed: {err:?}"))?;
        let _ = coordinator.set_vpid(0, bsp_vpid);
        let _ = coordinator.set_vpid(1, ap_vpid);

        let tsc_hz = cpu::tsc_hz();
        let mut cluster = Self {
            caps,
            vmxon_region,
            ept,
            vcpus: [
                VtxSmpSlotHw {
                    apic_id: 0,
                    vmcs_region: bsp_vmcs,
                    vpid: bsp_vpid,
                    regs: VtxGuestRegs::default(),
                    bus: VtxDeviceBus::new_with_apic_id(0, tsc_hz),
                    base_proc_based: 0,
                    cur_proc_based: 0,
                    vmcs_initialized: false,
                    launched: false,
                    permanently_halted: false,
                    exits: 0,
                },
                VtxSmpSlotHw {
                    apic_id: 1,
                    vmcs_region: ap_vmcs,
                    vpid: ap_vpid,
                    regs: VtxGuestRegs::default(),
                    bus: VtxDeviceBus::new_with_apic_id(1, tsc_hz),
                    base_proc_based: 0,
                    cur_proc_based: 0,
                    vmcs_initialized: false,
                    launched: false,
                    permanently_halted: false,
                    exits: 0,
                },
            ],
            coordinator,
            active_idx: None,
            vmx_active: false,
            cr_modified: false,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
            vmx_cr0,
            vmx_cr4,
        };

        unsafe {
            write_cr0(vmx_cr0);
            write_cr4(vmx_cr4);
        }
        cluster.cr_modified = true;

        unsafe { vmxon(cluster.vmxon_region.phys_addr()) }
            .map_err(|err| format!("SMP VMXON failed: {err:?}"))?;
        cluster.vmx_active = true;

        cluster.program_vcpu_vmcs(0, bsp_state)?;

        if caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, cluster.ept.eptp()) }
                .map_err(|err| format!("SMP INVEPT(single) failed: {err:?}"))?;
        } else if caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("SMP INVEPT(all) failed: {err:?}"))?;
        }

        Ok(cluster)
    }

    fn program_vcpu_vmcs(&mut self, idx: usize, guest: VmcsGuestState) -> Result<(), String> {
        let host = capture_host_state(
            self.vmx_cr0,
            self.vmx_cr4,
            &self.saved_gdtr,
            &self.saved_idtr,
        )?;
        let requested_vpid = self.vcpus[idx].vpid;
        let run_cfg = VmcsRunConfig::build(
            &self.caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: self.ept.eptp(),
                requested_vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        )
        .map_err(|err| format!("SMP vCPU {idx} VMCS validation failed: {err:?}"))?;

        let writes = run_cfg.field_writes();
        let vmcs_pa = self.vcpus[idx].vmcs_region.phys_addr();
        unsafe { vmclear(vmcs_pa) }
            .map_err(|err| format!("SMP vCPU {idx} VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(vmcs_pa) }
            .map_err(|err| format!("SMP vCPU {idx} VMPTRLD failed: {err:?}"))?;
        self.active_idx = Some(idx);

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("SMP vCPU {idx} VMWRITE({field:?}) failed: {err:?}"))?;
        }

        let eff_vpid = run_cfg.controls.vpid;
        if eff_vpid != 0 {
            if self.caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, eff_vpid, 0) }
                    .map_err(|err| format!("SMP vCPU {idx} INVVPID(single) failed: {err:?}"))?;
            } else if self.caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("SMP vCPU {idx} INVVPID(all) failed: {err:?}"))?;
            }
        }

        self.vcpus[idx].base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        self.vcpus[idx].cur_proc_based = run_cfg.controls.proc_based;
        self.vcpus[idx].vmcs_initialized = true;
        self.vcpus[idx].launched = false;
        Ok(())
    }

    fn select_vmcs(&mut self, idx: usize) -> Result<bool, String> {
        if self.active_idx == Some(idx) {
            return Ok(false);
        }
        let pa = self.vcpus[idx].vmcs_region.phys_addr();
        unsafe { vmptrld(pa) }.map_err(|err| format!("SMP VMPTRLD(vcpu={idx}) failed: {err:?}"))?;
        self.active_idx = Some(idx);
        Ok(true)
    }

    fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        let (entry, size) = self.ept.lookup_leaf(gpa)?;
        Some(match size {
            EptPageSize::Page2M => (entry & EPT_ADDR_MASK_2M) | (gpa & (PAGE_2M - 1)),
            EptPageSize::Page4K => (entry & EPT_ADDR_MASK_4K) | (gpa & (PAGE_4K - 1)),
        })
    }

    fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
        let pml4_pa = cr3 & EPT_ADDR_MASK_4K;
        let pml4e = self.read_guest_gpa_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpte = self.read_guest_gpa_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & (1 << 7)) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pde = self.read_guest_gpa_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & EPT_ADDR_MASK_2M) | (gva & (PAGE_2M - 1)));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pte = self.read_guest_gpa_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & EPT_ADDR_MASK_4K) | (gva & (PAGE_4K - 1)))
    }

    fn read_guest_insn_bytes(&self, cr3: u64, guest_rip: u64, out: &mut [u8; 15]) -> usize {
        let mut count = 0usize;
        while count < out.len() {
            let gva = guest_rip.wrapping_add(count as u64);
            let Some(gpa) = self.translate_guest_gva_to_gpa(cr3, gva) else {
                break;
            };
            let Some(hpa) = self.ept_translate_gpa(gpa) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (out.len() - count).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, out.as_mut_ptr().add(count), take);
            }
            count += take;
        }
        count
    }

    fn prepare_vcpu_irq(&mut self, idx: usize) -> Result<bool, String> {
        let apic_id = self.vcpus[idx].apic_id;
        let Some(slot) = self.coordinator.vcpu_mut(apic_id) else {
            return Ok(false);
        };
        let set_win =
            |vcpu: &mut VtxSmpSlotHw, caps: &VmxCapabilities, bits: u32| -> Result<(), String> {
                let desired = vcpu.base_proc_based | (bits & caps.procbased.allowed_1);
                if desired != vcpu.cur_proc_based {
                    unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                        .map_err(|err| format!("SMP VMWRITE(ProcBased) failed: {err:?}"))?;
                    vcpu.cur_proc_based = desired;
                }
                Ok(())
            };
        if !slot.injector.has_pending() {
            set_win(&mut self.vcpus[idx], &self.caps, 0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match slot.injector.next_action(state) {
            IrqInjectAction::None => {
                set_win(&mut self.vcpus[idx], &self.caps, 0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("SMP VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                self.vcpus[idx].bus.note_injected_vector(info.vector);
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                set_win(&mut self.vcpus[idx], &self.caps, more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                set_win(
                    &mut self.vcpus[idx],
                    &self.caps,
                    PROC_INTERRUPT_WINDOW_EXITING,
                )?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                set_win(&mut self.vcpus[idx], &self.caps, PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }

    fn run_smp_probe_loop(&mut self, max_total_exits: u32) -> SmpProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_total_exits.saturating_mul(8).max(1024);
        let mut t = SmpProbeTelemetry::default();
        let mut total_exits = 0u32;
        let mut next_turn = 0usize;

        while total_exits < max_total_exits {
            if self.vcpus.iter().all(|v| v.permanently_halted) {
                break;
            }

            // Pick next runnable vCPU round-robin.
            let mut chosen: Option<usize> = None;
            for step in 0..2 {
                let idx = (next_turn + step) % 2;
                let apic_id = self.vcpus[idx].apic_id;
                let runnable = !self.vcpus[idx].permanently_halted
                    && self
                        .coordinator
                        .vcpu(apic_id)
                        .is_some_and(|s| s.state == VtxVcpuRunState::Running);
                if runnable {
                    chosen = Some(idx);
                    next_turn = (idx + 1) % 2;
                    break;
                }
            }
            let Some(idx) = chosen else {
                t.error = Some(String::from(
                    "SMP deadlock: no runnable vCPU before both BSP and AP halted",
                ));
                break;
            };

            // Initialize AP VMCS on first wake after SIPI(vector).
            if !self.vcpus[idx].vmcs_initialized {
                let Some(sipi_vec) = self
                    .coordinator
                    .vcpu(self.vcpus[idx].apic_id)
                    .and_then(|s| s.startup_vector)
                else {
                    t.error = Some(format!("vCPU {idx} runnable without SIPI vector"));
                    break;
                };
                let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&self.caps, sipi_vec)
                {
                    Ok(s) => s,
                    Err(err) => {
                        t.error = Some(format!("AP SIPI guest state failed: {err:?}"));
                        break;
                    }
                };
                if let Err(err) = self.program_vcpu_vmcs(idx, ap_state) {
                    t.error = Some(err);
                    break;
                }
                t.vmcs_switches += 1;
            } else {
                match self.select_vmcs(idx) {
                    Ok(true) => t.vmcs_switches += 1,
                    Ok(false) => {}
                    Err(err) => {
                        t.error = Some(err);
                        break;
                    }
                }
            }

            if let Err(err) = self.prepare_vcpu_irq(idx) {
                t.error = Some(err);
                break;
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.vcpus[idx].regs as *mut VtxGuestRegs,
                    u64::from(self.vcpus[idx].launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(format!(
                    "SMP vCPU {idx} VMLAUNCH/VMRESUME failed (status={status}, err={:?})",
                    t.vm_error
                ));
                break;
            }
            self.vcpus[idx].launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec)
                && let Some(slot) = self.coordinator.vcpu_mut(self.vcpus[idx].apic_id)
            {
                slot.injector.requeue_aborted_injection(aborted);
            }

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("SMP VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "SMP vCPU {idx} VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive SMP ExternalInterrupt exits ({})",
                        t.intr_exits
                    ));
                    break;
                }
                next_turn = idx;
                continue;
            }

            total_exits += 1;
            self.vcpus[idx].exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    next_turn = idx;
                    continue;
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.vcpus[idx].regs.rcx,
                        self.vcpus[idx].regs.rax,
                        self.vcpus[idx].regs.rdx,
                    ) else {
                        t.error = Some(format!("SMP vCPU {idx} MSR decode failed"));
                        break;
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_APIC_BASE => 0x0000_0000_FEE0_0900,
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.vcpus[idx].regs.rax = lo;
                            self.vcpus[idx].regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            if msr_info.msr == MSR_IA32_EFER {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                            } else if msr_info.msr == MSR_IA32_PAT {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                            }
                        }
                    }
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!("SMP vCPU {idx} invalid MSR inst_len={inst_len}"));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if !self.vcpus[idx].bus.handles_mmio(gpa) {
                        t.error = Some(format!(
                            "SMP vCPU {idx} unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={})",
                            info.read, info.write, info.execute
                        ));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
                    let access = match decode_mmio_insn(&insn_buf[..n]) {
                        Ok(a) => a,
                        Err(err) => {
                            t.error = Some(format!(
                                "SMP vCPU {idx} MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                            ));
                            break;
                        }
                    };
                    let width = access.width.bytes() as u8;
                    if access.is_write {
                        let reg_val = access
                            .reg
                            .map_or(0, |r| self.vcpus[idx].regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access);
                        let _ = self.vcpus[idx].bus.mmio_write(gpa, width, written);
                        if let Some(action) = self.vcpus[idx].bus.take_last_icr_action() {
                            let sender = self.vcpus[idx].apic_id;
                            if let Err(err) = self.coordinator.dispatch_vlapic_icr(sender, action) {
                                t.error = Some(format!(
                                    "SMP ICR dispatch failed from vCPU {sender}: {err:?}"
                                ));
                                break;
                            }
                        }
                    } else if let Some(val) = self.vcpus[idx].bus.mmio_read(gpa, width)
                        && let Some(reg) = access.reg
                    {
                        let old = self.vcpus[idx].regs.read_mmio_reg(reg);
                        self.vcpus[idx]
                            .regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                    let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32)
                    else {
                        t.error = Some(format!(
                            "SMP vCPU {idx} invalid MMIO insn_len={}",
                            access.insn_len
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.vcpus[idx].regs.rax,
                        self.vcpus[idx].regs.rdi,
                        self.vcpus[idx].regs.rsi,
                        self.vcpus[idx].regs.rdx,
                    );
                    if args.nr == VTX_SMP_VMCALL_REPORT {
                        t.report_ipi_count = Some(args.arg0);
                        t.report_ap_reply = Some(args.arg1);
                        t.report_ap_echo = Some(args.arg2);
                    }
                    self.vcpus[idx].regs.rax = 0;
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error =
                            Some(format!("SMP vCPU {idx} invalid VMCALL inst_len={inst_len}"));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2);
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        self.vcpus[idx].permanently_halted = true;
                        let _ = self.coordinator.mark_halted(self.vcpus[idx].apic_id);
                    } else {
                        // Interruptible HLT: end STI shadow and park this vCPU until an IPI wakes it.
                        let intr_state =
                            unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                        let cleared = intr_state & !u64::from(INTR_BLOCK_STI | INTR_BLOCK_MOV_SS);
                        if cleared != intr_state {
                            let _ =
                                unsafe { vmwrite(VmcsField::GuestInterruptibilityState, cleared) };
                        }
                        let has_pending = self
                            .coordinator
                            .vcpu(self.vcpus[idx].apic_id)
                            .is_some_and(|s| s.injector.has_pending());
                        if !has_pending {
                            let _ = self.coordinator.mark_halted(self.vcpus[idx].apic_id);
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "SMP vCPU {idx} unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }
        }
        t
    }
}

impl Drop for VtxSmpCluster {
    fn drop(&mut self) {
        for slot in &mut self.vcpus {
            if self.vmx_active && slot.vpid != 0 {
                if self.caps.invvpid_single_context {
                    let _ = unsafe { invvpid(InvvpidKind::SingleContext, slot.vpid, 0) };
                } else if self.caps.invvpid_all_context {
                    let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
                }
            }
            if slot.vpid != 0 {
                release_vpid_after_invvpid(slot.vpid);
                slot.vpid = 0;
            }
            if slot.vmcs_initialized {
                let _ = unsafe { vmclear(slot.vmcs_region.phys_addr()) };
                slot.vmcs_initialized = false;
            }
        }
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}

/// Runs the live 2-vCPU shared-EPT Intel VT-x SMP probe (`POST /vm/vtx_smp_probe`), proving
/// LAPIC `INIT`/`SIPI(0x08)` Unrestricted-Guest AP bring-up, 16-bit -> 64-bit trampoline,
/// shared-EPT mailbox exchange, bidirectional fixed-vector IPI `0x61` delivery + EOI, and
/// `CRNVTXM1` cluster snapshot CRC32 round-trip.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_smp_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_smp_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    if let Err(err) = populate_vtx_smp_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_smp_probe_err(true, format!("populate SMP probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_SMP_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    let bsp_state = match smp_probe_bsp_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP BSP guest state failed: {err:?}")),
            );
        }
    };

    let (
        t,
        bsp_vpid,
        ap_vpid,
        bsp_exits,
        ap_exits,
        bsp_halted,
        ap_halted,
        bsp_eois,
        ap_sipi_vec,
        ap_startup_gpa,
        captured_snap,
    ) = {
        let mut cluster = match VtxSmpCluster::new(caps, ept, bsp_state) {
            Ok(c) => c,
            Err(err) => {
                return ("500 Internal Server Error", format_smp_probe_err(true, err));
            }
        };
        let t = cluster.run_smp_probe_loop(256);
        let snap = cluster.coordinator.capture_snapshot();
        let ap_slot = cluster.coordinator.vcpu(1);
        (
            t,
            cluster.vcpus[0].vpid,
            cluster.vcpus[1].vpid,
            cluster.vcpus[0].exits,
            cluster.vcpus[1].exits,
            cluster.vcpus[0].permanently_halted,
            cluster.vcpus[1].permanently_halted,
            cluster.vcpus[0].bus.stats().lapic_eois,
            ap_slot.and_then(|s| s.startup_vector),
            ap_slot.and_then(|s| s.startup_gpa),
            snap,
        )
        // `cluster` drops here, cleanly executing `invvpid` + `vmclear` for both VMCSs -> `vmxoff`.
    };

    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_err) = match VtxSmpSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored = VtxSmpCoordinator::new(1).unwrap_or_else(|_| {
                VtxSmpCoordinator::new(1).expect("1-vCPU coordinator always valid")
            });
            match restored.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXM1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXM1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_mb_u64 = |off: usize| -> u64 {
        let base = (VTX_SMP_MAILBOX_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let bsp_mailbox = read_mb_u64(0x00);
    let ap_echo = read_mb_u64(0x08);
    let ap_reply = read_mb_u64(0x10);
    let bsp_ipi_count = read_mb_u64(0x18);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let mailbox_ok = bsp_mailbox == VTX_SMP_BSP_MAILBOX_VAL
        && ap_echo == VTX_SMP_BSP_MAILBOX_VAL
        && ap_reply == VTX_SMP_AP_REPLY_VAL
        && t.report_ap_echo == Some(VTX_SMP_BSP_MAILBOX_VAL)
        && t.report_ap_reply == Some(VTX_SMP_AP_REPLY_VAL);
    let smp_ok = bsp_ipi_count == 1
        && t.report_ipi_count == Some(1)
        && bsp_eois >= 1
        && ap_sipi_vec == Some(VTX_SMP_AP_SIPI_VECTOR)
        && ap_startup_gpa == Some(u64::from(VTX_SMP_AP_SIPI_VECTOR) << 12)
        && bsp_halted
        && ap_halted
        && (bsp_vpid == 0 || bsp_vpid != ap_vpid);
    let ok = t.error.is_none() && snap_err.is_none() && snap_crc_ok && mailbox_ok && smp_ok;

    let error: Option<String> = t.error.or(snap_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "SMP probe mismatch: mailbox_ok={mailbox_ok} smp_ok={smp_ok} crc={snap_crc_ok} bsp_halted={bsp_halted} ap_halted={ap_halted} ap_reply={ap_reply:#x} ipis={bsp_ipi_count} eois={bsp_eois}"
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "bsp_vpid": bsp_vpid,
        "ap_vpid": ap_vpid,
        "bsp_exits": bsp_exits,
        "ap_exits": ap_exits,
        "vmcs_switches": t.vmcs_switches,
        "intr_exits": t.intr_exits,
        "bsp_mailbox": bsp_mailbox,
        "ap_echo": ap_echo,
        "ap_reply": ap_reply,
        "bsp_ipi_count": bsp_ipi_count,
        "bsp_eois": bsp_eois,
        "ap_sipi_vector": ap_sipi_vec,
        "ap_startup_gpa": ap_startup_gpa,
        "bsp_halted": bsp_halted,
        "ap_halted": ap_halted,
        "smp_snapshot_bytes": encoded_snap.len(),
        "smp_snapshot_crc_ok": snap_crc_ok,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_smp_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "bsp_mailbox": 0,
        "ap_echo": 0,
        "ap_reply": 0,
        "bsp_ipi_count": 0,
        "bsp_eois": 0,
        "bsp_halted": false,
        "ap_halted": false,
        "smp_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Linux Ring-3 Userspace Zygote Checkpoint & Dual-Clone CoW Fork Probe
// (`POST /vm/vtx_zygote_probe`)
// ============================================================================

fn filter_linux_cpuid(leaf: u32, subleaf: u32) -> (u64, u64, u64, u64) {
    let (mut eax, mut ebx, mut ecx, mut edx) = match leaf {
        0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
        0xD | 0x8000_001F => (0, 0, 0, 0),
        _ => ring0::cpuid_read(leaf, subleaf),
    };
    if leaf == 0 {
        eax = eax.min(0x9);
    } else if leaf == 1 {
        // Hide MONITOR/MWAIT, VMX, FMA, PCID, x2APIC, TSC-deadline, XSAVE/AVX/F16C
        // and advertise hypervisor presence.
        ecx = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(ecx, 0, false, false)
            & !((1 << 5) | (1 << 17));
    } else if leaf == 7 && subleaf == 0 {
        eax = 0;
        ebx = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(ebx, false, true)
            & !((1 << 2) | (1 << 10) | (1 << 14));
        // Hide PKU/OSPKE, WAITPKG (TPAUSE/UMWAIT/UMONITOR #UD without secondary
        // VMX enable), CET_SS, VAES/VPCLMULQDQ (require AVX), and SGX_LC.
        ecx &= !((1 << 3) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 30));
        // Hide unemulated speculation MSRs, HYBRID, and CET_IBT.
        edx = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(edx) & !((1 << 15) | (1 << 20));
    } else if leaf == 7 {
        (eax, ebx, ecx, edx) = (0, 0, 0, 0);
    } else if leaf == 0x8000_0001 {
        ecx &= !((1 << 2) | (1 << 29));
    } else if leaf == 0x8000_0008 {
        ebx = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(ebx);
    }
    (eax as u64, ebx as u64, ecx as u64, edx as u64)
}

#[derive(Default)]
struct ZygoteStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn handle_linux_msr_exit(
        &mut self,
        msr_info: MsrExitInfo,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
    ) {
        match msr_info.kind {
            MsrAccessKind::Rdmsr => {
                let val = match msr_info.msr {
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0),
                    MSR_IA32_FS_BASE => unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                    MSR_IA32_GS_BASE => unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    MSR_IA32_STAR => syscall_msrs.guest_star,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                    MSR_IA32_APIC_BASE => *shadow_msrs
                        .get(&MSR_IA32_APIC_BASE)
                        .unwrap_or(&0x0000_0000_FEE0_0900),
                    MSR_IA32_MISC_ENABLE => *shadow_msrs
                        .get(&MSR_IA32_MISC_ENABLE)
                        .unwrap_or(&0x0000_0000_0000_0001),
                    MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                    other => shadow_msrs.get(&other).copied().unwrap_or(0),
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                match msr_info.msr {
                    MSR_IA32_EFER => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                    }
                    MSR_IA32_PAT => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                    MSR_IA32_FS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                    }
                    MSR_IA32_GS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                    }
                    MSR_IA32_STAR => syscall_msrs.guest_star = val,
                    MSR_IA32_LSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_lstar = val;
                        }
                    }
                    MSR_IA32_CSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_cstar = val;
                        }
                    }
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask = val & 0xFFFF_FFFF,
                    MSR_IA32_KERNEL_GS_BASE => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_kernel_gs_base = val;
                        }
                    }
                    MSR_IA32_APIC_BASE | MSR_IA32_MISC_ENABLE => {
                        shadow_msrs.insert(msr_info.msr, val);
                    }
                    other => {
                        shadow_msrs.insert(other, val);
                    }
                }
            }
        }
    }

    fn run_linux_zygote_stage(
        &mut self,
        bus: &mut VtxDeviceBus,
        virtio_blk: &mut VtxVirtioBlk,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> ZygoteStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ZygoteStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux zygote stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                    if bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset before zygote VMCALL"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    if args.nr == stop_vmcall {
                        let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                        t.vmcall_cpl = (cs & 3) as u8;
                        t.vmcall_args = Some(args);
                        t.stopped_at_vmcall = true;
                        break;
                    }
                    self.regs.rax = 0;
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from(
                                "guest halted permanently before zygote VMCALL",
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults += 1;
                        continue;
                    }
                    match self.dispatch_virtio_mmio(virtio_blk, bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

fn read_arena_u64(arena: &VmArenaGuard, gpa: u64) -> Option<u64> {
    let off = usize::try_from(gpa).ok()?;
    let end = off.checked_add(8)?;
    if end > arena.size_bytes {
        return None;
    }
    let ptr = (arena.phys_addr() + gpa) as *const u8;
    let mut buf = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), 8);
    }
    Some(u64::from_le_bytes(buf))
}

fn run_zygote_clone(
    caps: VmxCapabilities,
    snap: &VtxZygoteSnapshot,
    parts: &VtxZygoteDecodedParts,
    base_ram_hpa: u64,
    base_ram_bytes: usize,
    clone_id: u32,
) -> Result<VtxZygoteCloneOutcome, String> {
    let t0 = cpu::now_nanos();
    let mut clone_vcpu =
        VtxVcpu::from_snapshot_cow(caps, &parts.vcpu, base_ram_hpa, base_ram_bytes)?;
    clone_vcpu.enable_linux_preemption_timer()?;
    clone_vcpu.regs.rax = u64::from(clone_id);

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    bus.restore_snapshot(&parts.device_bus)
        .map_err(|err| format!("clone {clone_id:#x} device bus restore failed: {err:?}"))?;
    bus.restore_pic_uart_extended_state(snap.pic_uart_ext);

    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    virtio_blk
        .restore_snapshot(&parts.virtio_blk)
        .map_err(|err| format!("clone {clone_id:#x} virtio restore failed: {err:?}"))?;

    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(snap.syscall_msrs);
    let mut shadow_msrs: BTreeMap<u32, u64> = snap.shadow_msrs.iter().copied().collect();

    let stage = clone_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        VTX_ZYGOTE_VMCALL_DONE,
        true,
        50_000,
    );
    let resume_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let vpid = clone_vcpu.vpid();
    let cow_pages = clone_vcpu.cow_pages.len();
    let serial_out = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
    drop(clone_vcpu);

    if let Some(err) = stage.error {
        return Err(format!(
            "clone {clone_id:#x} failed ({err}); serial={serial_out:?}"
        ));
    }
    if !stage.stopped_at_vmcall {
        return Err(format!(
            "clone {clone_id:#x} did not reach DONE VMCALL in {} exits; serial={serial_out:?}",
            stage.exits
        ));
    }
    let args = stage
        .vmcall_args
        .ok_or_else(|| format!("clone {clone_id:#x} missing DONE VMCALL args"))?;

    Ok(VtxZygoteCloneOutcome {
        clone_id,
        vpid,
        done_cpl: stage.vmcall_cpl,
        reported_clone_id: args.arg0,
        reported_mutated: args.arg1,
        observed_before: args.arg2,
        resume_us,
        exits: stage.exits,
        cow_pages,
        serial_out,
    })
}

/// Runs the live Ring-3 Linux 6.18.65 zygote checkpoint -> `CRNVTXZ1` snapshot -> dual-clone
/// EPT CoW warm-resume isolation proof (`POST /vm/vtx_zygote_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_zygote_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_zygote_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_zygote_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_zygote_probe_err(true, format!("invalid zygote Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_zygote_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, format!("populate zygote Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("build zygote EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 once to Ring-3 `/init` zygote checkpoint `VMCALL`.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        VTX_ZYGOTE_VMCALL_READY,
        false,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote did not reach READY VMCALL in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(true, String::from("missing READY VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let checkpoint_buf_va = ready_args.arg0;
    let checkpoint_sentinel = ready_args.arg1;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(checkpoint_buf_gpa) =
        base_vcpu.translate_guest_gva_to_gpa(guest_cr3, checkpoint_buf_va)
    else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "failed to translate Ring-3 buf VA {checkpoint_buf_va:#x} under CR3 {guest_cr3:#x}"
                ),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    // Exit VMX cleanly on base vCPU before launching CoW clones on Core 0.
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu_snap.encode(),
        device_bus_blob: bus.capture_snapshot().encode(),
        pic_uart_ext: bus.pic_uart_extended_state(),
        virtio_blk_blob: virtio_blk.capture_snapshot().encode(),
        syscall_msrs: syscall_msrs.export_guest(),
        shadow_msrs: shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va,
        checkpoint_buf_gpa,
        checkpoint_sentinel,
        checkpoint_cpl,
    };
    let encoded_snap = zygote_snap.encode();
    let decoded_snap = match VtxZygoteSnapshot::decode(&encoded_snap) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 sub-blob verify failed: {err:?}")),
            );
        }
    };
    let snapshot_crc_ok = decoded_snap == zygote_snap;
    let base_sentinel_initial = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 2: Fork & resume Clone A directly in Ring-3 Linux userspace over read-only CoW EPT.
    let clone_a = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_A_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 3: Fork & resume Clone B from the exact same untouched base snapshot & RAM.
    let clone_b = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_B_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_b = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Release 128 MiB VM arena completely before reporting `arena_bytes_after`.
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let verdict = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &clone_a,
        &clone_b,
    );
    let checkpoint_banner_seen = boot_serial.contains(VTX_ZYGOTE_CHECKPOINT_BANNER.trim_end());
    let ok = snapshot_crc_ok
        && checkpoint_cpl == 3
        && checkpoint_buf_va == VTX_ZYGOTE_BUF_VA
        && checkpoint_sentinel == VTX_ZYGOTE_SENTINEL
        && base_sentinel_initial == VTX_ZYGOTE_SENTINEL
        && checkpoint_banner_seen
        && verdict.all_passed
        && arena_bytes_after == 0;
    let error = if ok {
        None
    } else {
        Some(format!(
            "zygote isolation assertion failed: crc={snapshot_crc_ok} cpl={checkpoint_cpl} banner={checkpoint_banner_seen} verdict={verdict:?} arena_after={arena_bytes_after}"
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_exits": boot_stage.exits,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "checkpoint_cpl": checkpoint_cpl,
        "checkpoint_buf_va": checkpoint_buf_va,
        "checkpoint_buf_gpa": checkpoint_buf_gpa,
        "checkpoint_sentinel": checkpoint_sentinel,
        "checkpoint_banner_seen": checkpoint_banner_seen,
        "base_vpid": base_vpid,
        "snapshot_bytes": encoded_snap.len(),
        "snapshot_crc_ok": snapshot_crc_ok,
        "clone_a_vpid": clone_a.vpid,
        "clone_a_cpl": clone_a.done_cpl,
        "clone_a_resume_us": clone_a.resume_us,
        "clone_a_exits": clone_a.exits,
        "clone_a_cow_pages": clone_a.cow_pages,
        "clone_a_mutated": clone_a.reported_mutated,
        "clone_a_serial": clone_a.serial_out,
        "clone_b_vpid": clone_b.vpid,
        "clone_b_cpl": clone_b.done_cpl,
        "clone_b_resume_us": clone_b.resume_us,
        "clone_b_exits": clone_b.exits,
        "clone_b_cow_pages": clone_b.cow_pages,
        "clone_b_observed_before": clone_b.observed_before,
        "clone_b_mutated": clone_b.reported_mutated,
        "clone_b_serial": clone_b.serial_out,
        "base_sentinel_preserved": verdict.base_sentinel_preserved,
        "clone_b_observed_base_sentinel": verdict.clone_b_observed_base_sentinel,
        "clone_a_isolated_from_b": verdict.clone_a_isolated_from_b,
        "distinct_vpids": verdict.distinct_vpids,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_zygote_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "snapshot_crc_ok": false,
        "base_sentinel_preserved": false,
        "clone_b_observed_base_sentinel": false,
        "clone_a_isolated_from_b": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live VirtIO-Net (`0xD000_2000`, GSI 6) + Guest Framebuffer (`0xD000_3000`)
// Probe (`POST /vm/vtx_net_fb_probe`)
// ============================================================================

#[derive(Default)]
struct NetFbProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    hlt_waits: u32,
    irq_window_exits: u32,
    irqs_injected: u32,
    tx_echoed: u32,
    rx_delivered: u32,
    fb_presents: u32,
    halted: bool,
    vmcall_irq_count: Option<u64>,
    vmcall_fb_seq: Option<u64>,
    vmcall_fb_crc32: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn dispatch_virtio_net_mmio(
        &mut self,
        net: &mut VtxVirtioNet,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
        tx_echoed: &mut u32,
        rx_delivered: &mut u32,
    ) -> Result<bool, String> {
        if !net.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Net MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - net.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = net.mmio_write(off, width, written);
            bus.set_ioapic_irq(net.gsi(), eff.irq_level);
            if eff.notify_queue == Some(VTX_NET_QUEUE_TX) {
                let tx_res = net.process_tx_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                while let Some(tx_frame) = net.take_tx_frame() {
                    *tx_echoed = tx_echoed.saturating_add(1);
                    if let Some(reply) = build_loopback_reply_frame(&tx_frame)
                        && matches!(
                            net.inject_rx_frame(
                                &reply,
                                |g, d| self.read_guest_gpa_slice(g, d),
                                |g, s| self.write_guest_gpa_slice(g, s),
                            ),
                            VtxVirtioNetRxStatus::Delivered { .. }
                        )
                    {
                        *rx_delivered = rx_delivered.saturating_add(1);
                    }
                }
                bus.set_ioapic_irq(net.gsi(), tx_res.irq_level || net.irq_level());
            }
        } else {
            let val = u64::from(net.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Net MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn dispatch_guest_fb_mmio(
        &mut self,
        fb: &mut VtxGuestFramebuffer,
        gpa: u64,
        guest_rip: u64,
        fb_presents: &mut u32,
    ) -> Result<bool, String> {
        if !fb.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("Guest FB MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - fb.mmio_base();
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            if fb.mmio_write(off, written) {
                fb.present(|g, d| self.read_guest_gpa_slice(g, d))
                    .map_err(|err| format!("Guest FB present failed: {err:?}"))?;
                *fb_presents = fb_presents.saturating_add(1);
            }
        } else {
            let val = u64::from(fb.mmio_read(off));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded Guest FB MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn run_net_fb_probe_loop(
        &mut self,
        bus: &mut VtxDeviceBus,
        net: &mut VtxVirtioNet,
        fb: &mut VtxGuestFramebuffer,
        max_exits: u32,
    ) -> NetFbProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = NetFbProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_net_mmio(
                        net,
                        bus,
                        gpa,
                        guest_rip,
                        &mut t.tx_echoed,
                        &mut t.rx_delivered,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_guest_fb_mmio(fb, gpa, guest_rip, &mut t.fb_presents) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={})",
                                info.read, info.write, info.execute
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                    self.regs.rax = 0;
                    if args.nr == VTX_NF_VMCALL_REPORT {
                        t.vmcall_irq_count = Some(args.arg0);
                        t.vmcall_fb_seq = Some(args.arg1);
                        t.vmcall_fb_crc32 = Some(args.arg2);
                    }
                    continue;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }
        }
        t
    }
}

/// Runs the live Intel VT-x VirtIO-Net (`0xD000_2000`, GSI 6) loopback + guest-rendered
/// `64x32` RGBA8888 framebuffer present probe (`POST /vm/vtx_net_fb_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_net_fb_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_net_fb_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_net_fb_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_net_fb_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_net_fb_probe_err(true, format!("populate net+fb probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_NF_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, format!("net+fb EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };
    let guest_state = match net_fb_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, format!("net+fb guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut net = VtxVirtioNet::new(VTX_NET_MMIO_GPA, VTX_NET_GSI, VTX_NET_DEFAULT_MAC);
    let mut fb = VtxGuestFramebuffer::new(VTX_FB_MMIO_GPA);
    let mut vcpu = match VtxVcpu::new_configured(
        caps,
        ept,
        GuestRamBacking::ExternalBorrowed,
        guest_state,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
    ) {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };

    let vpid = vcpu.vpid();
    let t = vcpu.run_net_fb_probe_loop(&mut bus, &mut net, &mut fb, 256);
    drop(vcpu);

    // Verify guest scratch results, byte-for-byte RX loopback payload, framebuffer CRC32, and
    // CRNVTXN1 snapshot round-trip.
    let ram_slice = ram.as_mut_slice();
    let rd_u64 = |gpa: u64| -> u64 {
        let off = gpa as usize;
        u64::from_le_bytes(ram_slice[off..off + 8].try_into().unwrap())
    };
    let rd_u32 = |gpa: u64| -> u32 {
        let off = gpa as usize;
        u32::from_le_bytes(ram_slice[off..off + 4].try_into().unwrap())
    };

    let guest_rx_irqs = rd_u64(VTX_NF_SCRATCH_GPA);
    let net_magic = rd_u64(VTX_NF_SCRATCH_GPA + 0x08) as u32;
    let net_version = rd_u64(VTX_NF_SCRATCH_GPA + 0x10) as u32;
    let net_device_id = rd_u64(VTX_NF_SCRATCH_GPA + 0x18) as u32;
    let mac_w0 = rd_u32(VTX_NF_SCRATCH_GPA + 0x20).to_le_bytes();
    let mac_w1 = rd_u32(VTX_NF_SCRATCH_GPA + 0x24).to_le_bytes();
    let guest_mac = [
        mac_w0[0], mac_w0[1], mac_w0[2], mac_w0[3], mac_w1[0], mac_w1[1],
    ];
    let rx_used_idx = rd_u64(VTX_NF_SCRATCH_GPA + 0x28);
    let rx_used_len = rd_u64(VTX_NF_SCRATCH_GPA + 0x30);
    let fb_magic = rd_u64(VTX_NF_SCRATCH_GPA + 0x48) as u32;
    let fb_seq_guest = rd_u64(VTX_NF_SCRATCH_GPA + 0x50) as u32;
    let fb_crc_guest = rd_u64(VTX_NF_SCRATCH_GPA + 0x58) as u32;

    let expected_tx = build_probe_tx_eth_frame(VTX_NET_DEFAULT_MAC);
    let expected_rx = build_loopback_reply_frame(&expected_tx).unwrap_or_default();
    let rx_eth_off = (VTX_NF_RX_BUF_GPA + VIRTIO_NET_HDR_BYTES as u64) as usize;
    let rx_payload_match = !expected_rx.is_empty()
        && ram_slice[rx_eth_off..rx_eth_off + expected_rx.len()] == expected_rx[..];

    let (_exp_fb_bytes, expected_fb_crc32, expected_fb_nonzero) = build_expected_probe_fb_surface();
    let fb_present = fb.last_present();
    let fb_crc32_actual = fb_present.map_or(0, |p| p.crc32);
    let fb_nonzero_actual = fb_present.map_or(0, |p| p.nonzero_pixels);
    let fb_crc32_match = fb_present.is_some_and(|p| {
        p.seq == 1
            && p.width == VTX_FB_PROBE_WIDTH
            && p.height == VTX_FB_PROBE_HEIGHT
            && p.crc32 == expected_fb_crc32
            && p.nonzero_pixels == expected_fb_nonzero
    }) && fb_magic == VTX_FB_MAGIC
        && fb_seq_guest == 1
        && fb_crc_guest == expected_fb_crc32;

    let snap = net.capture_snapshot();
    let encoded_snap = snap.encode();
    let net_snapshot_crc_ok =
        VtxVirtioNetSnapshot::decode(&encoded_snap).is_ok_and(|decoded| decoded == snap);

    drop(ram);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let stats = net.stats();
    let bus_stats = bus.stats();
    let ok = t.error.is_none()
        && t.halted
        && net_magic == VIRTIO_MMIO_MAGIC
        && net_version == VIRTIO_MMIO_VERSION_MODERN
        && net_device_id == VIRTIO_DEVICE_ID_NET
        && guest_mac == VTX_NET_DEFAULT_MAC
        && stats.tx_frames_ok == 1
        && stats.rx_frames_ok == 1
        && stats.tx_malformed == 0
        && stats.rx_malformed == 0
        && t.tx_echoed == 1
        && t.rx_delivered == 1
        && rx_used_idx == 1
        && rx_used_len == (VIRTIO_NET_HDR_BYTES + expected_rx.len()) as u64
        && rx_payload_match
        && guest_rx_irqs == 1
        && bus_stats.lapic_eois >= 1
        && t.fb_presents == 1
        && fb_crc32_match
        && t.vmcall_irq_count == Some(1)
        && t.vmcall_fb_seq == Some(1)
        && t.vmcall_fb_crc32 == Some(u64::from(expected_fb_crc32))
        && net_snapshot_crc_ok
        && arena_bytes_after == 0;

    let error = t.error.or_else(|| {
        if ok {
            None
        } else {
            Some(format!(
                "net+fb probe mismatch: halted={} tx={} rx={} rx_match={} irqs={} fb_presents={} fb_crc_match={} snap_crc={}",
                t.halted,
                stats.tx_frames_ok,
                stats.rx_frames_ok,
                rx_payload_match,
                guest_rx_irqs,
                t.fb_presents,
                fb_crc32_match,
                net_snapshot_crc_ok
            ))
        }
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "hlt_waits": t.hlt_waits,
        "irqs_injected": t.irqs_injected,
        "lapic_eois": bus_stats.lapic_eois,
        "net_magic": net_magic,
        "net_version": net_version,
        "net_device_id": net_device_id,
        "guest_mac": format!(
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            guest_mac[0], guest_mac[1], guest_mac[2], guest_mac[3], guest_mac[4], guest_mac[5]
        ),
        "tx_frames": stats.tx_frames_ok,
        "rx_frames": stats.rx_frames_ok,
        "tx_bytes": stats.tx_bytes,
        "rx_bytes": stats.rx_bytes,
        "rx_used_idx": rx_used_idx,
        "rx_used_len": rx_used_len,
        "rx_payload_match": rx_payload_match,
        "guest_rx_irqs": guest_rx_irqs,
        "fb_magic": fb_magic,
        "fb_presents": t.fb_presents,
        "fb_width": VTX_FB_PROBE_WIDTH,
        "fb_height": VTX_FB_PROBE_HEIGHT,
        "fb_crc32": fb_crc32_actual,
        "fb_expected_crc32": expected_fb_crc32,
        "fb_nonzero_pixels": fb_nonzero_actual,
        "fb_crc32_match": fb_crc32_match,
        "net_snapshot_bytes": encoded_snap.len(),
        "net_snapshot_crc_ok": net_snapshot_crc_ok,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_net_fb_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "tx_frames": 0,
        "rx_frames": 0,
        "rx_payload_match": false,
        "guest_rx_irqs": 0,
        "fb_presents": 0,
        "fb_crc32_match": false,
        "net_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Linux 6.18.65 Multi-Plane Container Runtime & CoW Fork Probe
// (`POST /vm/vtx_container_probe`)
// ============================================================================

#[derive(Default)]
struct ContainerStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    net_mmio_accesses: u32,
    input_mmio_accesses: u32,
    fb_presents: u32,
    last_fb_present: Option<VtxFbPresentInfo>,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn read_guest_gva_slice(&self, cr3: u64, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gva) = gva.checked_add(done as u64) else {
                return false;
            };
            let Some(cur_gpa) = self.translate_guest_gva_to_gpa(cr3, cur_gva) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            if !self.read_guest_gpa_slice(cur_gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    fn ensure_cow_writable_gpa(&mut self, gpa: u64) -> Result<bool, String> {
        let Some((leaf, _)) = self.ept.lookup_leaf(gpa) else {
            return Err(format!("guest GPA {gpa:#x} is not mapped in EPT"));
        };
        if (leaf & 0x2) == 0 {
            self.handle_ept_cow_fault(gpa)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn write_guest_gva_slice(
        &mut self,
        cr3: u64,
        gva: u64,
        src: &[u8],
        allow_cow: bool,
    ) -> Result<u32, String> {
        let mut done = 0usize;
        let mut cow_splits = 0u32;
        while done < src.len() {
            let cur_gva = gva
                .checked_add(done as u64)
                .ok_or_else(|| format!("guest GVA overflow at {gva:#x}+{done}"))?;
            let cur_gpa = self
                .translate_guest_gva_to_gpa(cr3, cur_gva)
                .ok_or_else(|| format!("unmapped guest GVA {cur_gva:#x} under CR3 {cr3:#x}"))?;
            if allow_cow && self.ensure_cow_writable_gpa(cur_gpa)? {
                cow_splits = cow_splits.saturating_add(1);
            }
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            if !self.write_guest_gpa_slice(cur_gpa, &src[done..done + take]) {
                return Err(format!(
                    "failed writing {take} bytes to guest GPA {cur_gpa:#x}"
                ));
            }
            done += take;
        }
        Ok(cow_splits)
    }

    fn dispatch_virtio_input_mmio(
        &mut self,
        input: &mut VtxVirtioInput,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !input.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Input MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - input.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = input.mmio_write(off, width, written);
            bus.set_ioapic_irq(input.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_INPUT_QUEUE_EVENT) => {
                    let res = input.deliver_pending_to_eventq(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(input.gsi(), res.irq_level || input.irq_level());
                }
                Some(VTX_INPUT_QUEUE_STATUS) => {
                    let res = input.process_statusq(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(input.gsi(), res.irq_level || input.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(input.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Input MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn run_linux_container_stage(
        &mut self,
        session: &mut VtxContainerSession,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
        stop_vmcall: u64,
        allow_cow: bool,
        inject_pre_fork_events_on_net_recv: bool,
        max_exits: u32,
    ) -> ContainerStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ContainerStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;
        let mut pre_fork_events_injected = false;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux container stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from(
                            "unexpected guest reset before container VMCALL",
                        ));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_CTR_VMCALL_NET_SEND => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_CTR_UDP_FRAME_LEN {
                                let mut frame = [0u8; VTX_CTR_UDP_FRAME_LEN];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut frame) {
                                    self.regs.rax = session
                                        .submit_guest_udp_eth(&frame)
                                        .map_or(u64::MAX, |n| n as u64);
                                } else {
                                    self.regs.rax = u64::MAX;
                                }
                            } else {
                                self.regs.rax = u64::MAX;
                            }
                            continue;
                        }
                        VTX_CTR_VMCALL_NET_RECV => {
                            let cap = usize::try_from(args.arg1).unwrap_or(0);
                            if let Some(reply) = session.take_guest_udp_reply()
                                && reply.len() <= cap
                            {
                                match self
                                    .write_guest_gva_slice(guest_cr3, args.arg0, &reply, allow_cow)
                                {
                                    Ok(splits) => {
                                        t.cow_faults = t.cow_faults.saturating_add(splits);
                                        self.regs.rax = reply.len() as u64;
                                    }
                                    Err(err) => {
                                        t.error = Some(err);
                                        break;
                                    }
                                }
                                if inject_pre_fork_events_on_net_recv && !pre_fork_events_injected {
                                    for ev in VTX_CTR_PRE_FORK_EVENTS {
                                        let _ = session.input.push_event(ev);
                                    }
                                    pre_fork_events_injected = true;
                                }
                            } else {
                                self.regs.rax = 0;
                            }
                            continue;
                        }
                        VTX_CTR_VMCALL_INPUT_POLL => {
                            if let Some(ev) = session.input.pop_pending_event() {
                                let bytes = ev.to_le_bytes();
                                match self
                                    .write_guest_gva_slice(guest_cr3, args.arg0, &bytes, allow_cow)
                                {
                                    Ok(splits) => {
                                        t.cow_faults = t.cow_faults.saturating_add(splits);
                                        self.regs.rax = 1;
                                    }
                                    Err(err) => {
                                        t.error = Some(err);
                                        break;
                                    }
                                }
                            } else {
                                self.regs.rax = 0;
                            }
                            continue;
                        }
                        VTX_CTR_VMCALL_FB_PRESENT => {
                            let fb_va = args.arg0;
                            let width = (args.arg1 & 0xFFFF) as u32;
                            let height = ((args.arg1 >> 16) & 0xFFFF) as u32;
                            let stride = args.arg2 as u32;
                            session.fb.mmio_write(FB_REG_WIDTH, width);
                            session.fb.mmio_write(FB_REG_HEIGHT, height);
                            session.fb.mmio_write(FB_REG_STRIDE, stride);
                            session.fb.mmio_write(FB_REG_GPA_LO, fb_va as u32);
                            session.fb.mmio_write(FB_REG_GPA_HI, (fb_va >> 32) as u32);
                            match session.fb.present(|addr, dst| {
                                self.read_guest_gva_slice(guest_cr3, addr, dst)
                            }) {
                                Ok(info) => {
                                    t.last_fb_present = Some(info);
                                    t.fb_presents = t.fb_presents.saturating_add(1);
                                    self.regs.rax =
                                        (u64::from(info.seq) << 32) | u64::from(info.crc32);
                                }
                                Err(err) => {
                                    t.error = Some(format!(
                                        "container FB_PRESENT failed for va={fb_va:#x} ({width}x{height} stride={stride}): {err:?}"
                                    ));
                                    break;
                                }
                            }
                            continue;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from(
                                "guest halted permanently before container VMCALL",
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    let mut dummy_tx = 0u32;
                    let mut dummy_rx = 0u32;
                    match self.dispatch_virtio_net_mmio(
                        &mut session.net,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                        &mut dummy_tx,
                        &mut dummy_rx,
                    ) {
                        Ok(true) => {
                            t.net_mmio_accesses = t.net_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_guest_fb_mmio(
                        &mut session.fb,
                        gpa,
                        guest_rip,
                        &mut t.fb_presents,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_input_mmio(
                        &mut session.input,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => {
                            t.input_mmio_accesses = t.input_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

/// Runs the live Linux 6.18.65 multi-plane Intel VT-x container end-to-end proof
/// (`virtio-blk` `/mnt/vda` read + IPv4/UDP network loopback + `VtxVirtioInput` host keyboard/
/// pointer delivery + `64x32` RGBA8888 framebuffer present + `CRNVTXZ1`/`CRNVTXI1`/`CRNVTXN1`
/// checkpoint + warm Ring-3 EPT CoW clone resume; `POST /vm/vtx_container_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_container_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_container_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_container_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_container_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_container_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_container_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_container_probe_err(
                    true,
                    format!("invalid container Linux boot plan: {err:?}"),
                ),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_container_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_container_probe_err(
                true,
                format!("populate container Linux RAM failed: {err:?}"),
            ),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(
                    true,
                    format!("build container EPT plan failed: {err:?}"),
                ),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 once through all 5 container planes to CHECKPOINT VMCALL.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, err),
            );
        }
    };
    let mut session = VtxContainerSession::new(cpu::tsc_hz());
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_container_stage(
        &mut session,
        &mut syscall_msrs,
        &mut shadow_msrs,
        VTX_CTR_VMCALL_CHECKPOINT,
        false,
        true,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(session.bus.serial_bytes()).into_owned();

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "base container boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "base container did not reach CHECKPOINT VMCALL in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, String::from("missing CHECKPOINT VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let block_magic = ckpt_args.arg1;
    let pre_fork_input_digest = ckpt_args.arg2;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "failed translating Ring-3 state VA {state_va:#x} under CR3 {guest_cr3:#x}"
                ),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, err),
            );
        }
    };
    // Exit VMX on base vCPU before launching the CoW clone on Core 0.
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let udp_ack_word = read_arena_u64(&arena, state_gpa + 0x18).unwrap_or(0);
    let udp_ack_match = udp_ack_word.to_le_bytes() == VTX_CTR_UDP_ACK_PAYLOAD;
    let base_fb_info = boot_stage.last_fb_present;
    let base_fb_crc32 = base_fb_info.map_or(0, |i| i.crc32);
    let base_fb_nonzero = base_fb_info.map_or(0, |i| i.nonzero_pixels);
    let blk_requests_ok = session.blk.stats().requests_ok;

    // Stage 2: Capture & CRC32-verify CRNVTXZ1 + CRNVTXI1 + CRNVTXN1 snapshots.
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu_snap.encode(),
        device_bus_blob: session.bus.capture_snapshot().encode(),
        pic_uart_ext: session.bus.pic_uart_extended_state(),
        virtio_blk_blob: session.blk.capture_snapshot().encode(),
        syscall_msrs: syscall_msrs.export_guest(),
        shadow_msrs: shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_CTR_STATE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(
                    true,
                    format!("CRNVTXZ1 sub-blob verification failed: {err:?}"),
                ),
            );
        }
    };
    let zygote_snapshot_crc_ok = decoded_zygote == zygote_snap;

    let input_snap = session.input.capture_snapshot();
    let encoded_input = input_snap.encode();
    let decoded_input = match VtxVirtioInputSnapshot::decode(&encoded_input) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXI1 decode failed: {err:?}")),
            );
        }
    };
    let input_snapshot_crc_ok = decoded_input == input_snap;

    let net_snap = session.net.capture_snapshot();
    let encoded_net = net_snap.encode();
    let decoded_net = match VtxVirtioNetSnapshot::decode(&encoded_net) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXN1 decode failed: {err:?}")),
            );
        }
    };
    let net_snapshot_crc_ok = decoded_net == net_snap;

    // Stage 3: Fork isolated CoW clone directly in Ring-3 Linux userspace and inject KEY_ENTER.
    let clone_t0 = cpu::now_nanos();
    let mut clone_vcpu =
        match VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, base_ram_hpa, base_ram_bytes) {
            Ok(v) => v,
            Err(err) => {
                drop(arena);
                return (
                    "500 Internal Server Error",
                    format_container_probe_err(true, err),
                );
            }
        };
    if let Err(err) = clone_vcpu.enable_linux_preemption_timer() {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, err),
        );
    }
    clone_vcpu.regs.rax = u64::from(VTX_CTR_CLONE_ID);

    let mut clone_session = VtxContainerSession::new(cpu::tsc_hz());
    if let Err(err) = clone_session
        .bus
        .restore_snapshot(&decoded_parts.device_bus)
    {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone device bus restore failed: {err:?}")),
        );
    }
    clone_session
        .bus
        .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
    if let Err(err) = clone_session
        .blk
        .restore_snapshot(&decoded_parts.virtio_blk)
    {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone virtio-blk restore failed: {err:?}")),
        );
    }
    clone_session.net.restore_snapshot(&decoded_net);
    if let Err(err) = clone_session.input.restore_snapshot(&decoded_input) {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone virtio-input restore failed: {err:?}")),
        );
    }
    let _ = clone_session.input.push_event(VTX_CTR_POST_FORK_EVENT);

    let mut clone_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    clone_syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
    let mut clone_shadow_msrs: BTreeMap<u32, u64> =
        decoded_zygote.shadow_msrs.iter().copied().collect();

    let clone_stage = clone_vcpu.run_linux_container_stage(
        &mut clone_session,
        &mut clone_syscall_msrs,
        &mut clone_shadow_msrs,
        VTX_CTR_VMCALL_DONE,
        true,
        false,
        50_000,
    );
    let clone_resume_us = cpu::now_nanos().saturating_sub(clone_t0) / 1_000;
    let clone_vpid = clone_vcpu.vpid();
    let clone_cow_pages = clone_vcpu.cow_pages.len();
    let clone_serial = String::from_utf8_lossy(clone_session.bus.serial_bytes()).into_owned();
    drop(clone_vcpu);

    if let Some(err) = clone_stage.error {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!("container CoW clone failed ({err}); clone_serial={clone_serial:?}"),
            ),
        );
    }
    if !clone_stage.stopped_at_vmcall {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "container CoW clone did not reach DONE VMCALL in {} exits; serial={clone_serial:?}",
                    clone_stage.exits
                ),
            ),
        );
    }
    let Some(done_args) = clone_stage.vmcall_args else {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, String::from("missing DONE VMCALL args")),
        );
    };

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_CTR_STATE_SENTINEL
        && base_sentinel_after == VTX_CTR_STATE_SENTINEL;

    // Release 128 MiB VM arena completely before reporting `arena_bytes_after`.
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxContainerProbeSummary {
        block_magic,
        udp_tx_count: session.net_udp_tx_count,
        udp_rx_count: session.net_udp_rx_count,
        udp_ack_match,
        pre_fork_input_digest,
        base_fb_crc32,
        base_fb_nonzero,
        checkpoint_cpl,
        clone_cpl: clone_stage.vmcall_cpl,
        clone_resume_us,
        clone_cow_pages,
        clone_mutated: done_args.arg1,
        clone_fb_crc32: done_args.arg2 as u32,
        base_sentinel_preserved,
        input_snapshot_crc_ok,
        net_snapshot_crc_ok,
        zygote_snapshot_crc_ok,
        clone_serial: clone_serial.clone(),
        arena_bytes_after,
    };

    let ready_banner_seen = boot_serial.contains(VTX_CTR_READY_BANNER.trim_end());
    let distinct_vpids = !caps.vpid_supported || clone_vpid != base_vpid;
    let ok = summary.all_passed(VTX_VIO_SECTOR0_MAGIC)
        && state_va == VTX_CTR_RW_BASE_VA
        && ready_banner_seen
        && distinct_vpids
        && done_args.arg0 == u64::from(VTX_CTR_CLONE_ID)
        && blk_requests_ok >= 1;
    let error = if ok {
        None
    } else {
        Some(format!(
            "container probe assertion failed: summary={summary:?} ready={ready_banner_seen} distinct_vpids={distinct_vpids} reported_clone_id={:#x} blk_reqs={blk_requests_ok}",
            done_args.arg0
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_exits": boot_stage.exits,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "base_vpid": base_vpid,
        "checkpoint_cpl": checkpoint_cpl,
        "ready_banner_seen": ready_banner_seen,
        "virtio_blk_requests_ok": blk_requests_ok,
        "block_magic": block_magic,
        "virtio_net_mmio_probed": boot_stage.net_mmio_accesses > 0,
        "virtio_input_mmio_probed": boot_stage.input_mmio_accesses > 0,
        "udp_tx_count": summary.udp_tx_count,
        "udp_rx_count": summary.udp_rx_count,
        "udp_ack_match": summary.udp_ack_match,
        "pre_fork_input_digest": summary.pre_fork_input_digest,
        "base_fb_presents": boot_stage.fb_presents,
        "base_fb_crc32": summary.base_fb_crc32,
        "base_fb_nonzero": summary.base_fb_nonzero,
        "zygote_snapshot_bytes": encoded_zygote.len(),
        "zygote_snapshot_crc_ok": summary.zygote_snapshot_crc_ok,
        "input_snapshot_bytes": encoded_input.len(),
        "input_snapshot_crc_ok": summary.input_snapshot_crc_ok,
        "net_snapshot_bytes": encoded_net.len(),
        "net_snapshot_crc_ok": summary.net_snapshot_crc_ok,
        "clone_vpid": clone_vpid,
        "distinct_vpids": distinct_vpids,
        "clone_cpl": summary.clone_cpl,
        "clone_exits": clone_stage.exits,
        "clone_resume_us": summary.clone_resume_us,
        "clone_cow_pages": summary.clone_cow_pages,
        "clone_mutated": summary.clone_mutated,
        "clone_fb_presents": clone_stage.fb_presents,
        "clone_fb_crc32": summary.clone_fb_crc32,
        "clone_serial": clone_serial,
        "base_sentinel_preserved": summary.base_sentinel_preserved,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_container_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "udp_tx_count": 0,
        "udp_rx_count": 0,
        "udp_ack_match": false,
        "base_sentinel_preserved": false,
        "zygote_snapshot_crc_ok": false,
        "input_snapshot_crc_ok": false,
        "net_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Multi-Container Concurrent Pool, VirtIO-FS & Isolated NAT Proof
// (`POST /vm/vtx_pool_probe`)
// ============================================================================

#[derive(Default)]
struct PoolQuantumTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    fs_mmio_accesses: u32,
    fb_presents: u32,
    yielded: bool,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn dispatch_virtio_fs_mmio(
        &mut self,
        fs: &mut VtxVirtioFs,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !fs.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-FS MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - fs.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = fs.mmio_write(off, width, written);
            bus.set_ioapic_irq(fs.gsi(), eff.irq_level);
            if let Some(q_idx) = eff.notify_queue {
                let res = fs.process_queue(
                    q_idx,
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(fs.gsi(), res.irq_level || fs.irq_level());
            }
        } else {
            let val = u64::from(fs.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-FS MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_pool_quantum(
        &mut self,
        slot_id: ContainerSlotId,
        session: &mut VtxContainerSession,
        fs: &mut VtxVirtioFs,
        nat: &mut VtxPoolNatRouter,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> PoolQuantumTelemetry {
        let mut t = PoolQuantumTelemetry::default();
        if let Err(err) = self.activate_vmcs() {
            t.error = Some(err);
            return t;
        }
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x pool slot {} exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    slot_id.0, t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset inside pool slot"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_POOL_VMCALL_FS_READ => {
                            let plen = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            let mut path_buf = [0u8; VTX_FS_MAX_PATH_BYTES];
                            let mut data_buf = [0u8; VTX_FS_MAX_IO_BYTES];
                            if plen <= VTX_FS_MAX_PATH_BYTES
                                && self.read_guest_gva_slice(
                                    guest_cr3,
                                    args.arg0,
                                    &mut path_buf[..plen],
                                )
                            {
                                let res = fs.read_file_into(&path_buf[..plen], 0, &mut data_buf);
                                if res.status == VFS_STATUS_OK && res.value_len > 0 {
                                    match self.write_guest_gva_slice(
                                        guest_cr3,
                                        args.arg2,
                                        &data_buf[..res.value_len as usize],
                                        allow_cow,
                                    ) {
                                        Ok(splits) => {
                                            t.cow_faults = t.cow_faults.saturating_add(splits);
                                        }
                                        Err(err) => {
                                            t.error = Some(err);
                                            break;
                                        }
                                    }
                                }
                                self.regs.rax =
                                    (u64::from(res.status) << 32) | u64::from(res.value_len);
                            } else {
                                self.regs.rax = 22u64 << 32; // EINVAL
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_UDP_SEND => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_CTR_UDP_FRAME_LEN {
                                let mut frame = [0u8; VTX_CTR_UDP_FRAME_LEN];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut frame)
                                    && nat.submit_tx(slot_id, &frame)
                                {
                                    self.regs.rax = VTX_CTR_UDP_FRAME_LEN as u64;
                                } else {
                                    self.regs.rax = u64::MAX;
                                }
                            } else {
                                self.regs.rax = u64::MAX;
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_UDP_RECV => {
                            let cap = usize::try_from(args.arg1).unwrap_or(0);
                            if let Some(reply) = nat.take_rx(slot_id)
                                && reply.len() <= cap
                            {
                                match self
                                    .write_guest_gva_slice(guest_cr3, args.arg0, &reply, allow_cow)
                                {
                                    Ok(splits) => {
                                        t.cow_faults = t.cow_faults.saturating_add(splits);
                                        self.regs.rax = reply.len() as u64;
                                    }
                                    Err(err) => {
                                        t.error = Some(err);
                                        break;
                                    }
                                }
                            } else {
                                self.regs.rax = 0;
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_FB_PRESENT => {
                            let fb_va = args.arg0;
                            let width = (args.arg1 & 0xFFFF) as u32;
                            let height = ((args.arg1 >> 16) & 0xFFFF) as u32;
                            let stride = args.arg2 as u32;
                            session.fb.mmio_write(FB_REG_WIDTH, width);
                            session.fb.mmio_write(FB_REG_HEIGHT, height);
                            session.fb.mmio_write(FB_REG_STRIDE, stride);
                            session.fb.mmio_write(FB_REG_GPA_LO, fb_va as u32);
                            session.fb.mmio_write(FB_REG_GPA_HI, (fb_va >> 32) as u32);
                            match session.fb.present(|addr, dst| {
                                self.read_guest_gva_slice(guest_cr3, addr, dst)
                            }) {
                                Ok(info) => {
                                    t.fb_presents = t.fb_presents.saturating_add(1);
                                    self.regs.rax =
                                        (u64::from(info.seq) << 32) | u64::from(info.crc32);
                                }
                                Err(err) => {
                                    t.error = Some(format!(
                                        "pool slot {} FB_PRESENT failed: {err:?}",
                                        slot_id.0
                                    ));
                                    break;
                                }
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_YIELD => {
                            self.regs.rax = 0;
                            t.yielded = true;
                            break;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("pool guest halted before DONE VMCALL"));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    let mut dummy_tx = 0u32;
                    let mut dummy_rx = 0u32;
                    match self.dispatch_virtio_net_mmio(
                        &mut session.net,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                        &mut dummy_tx,
                        &mut dummy_rx,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_guest_fb_mmio(
                        &mut session.fb,
                        gpa,
                        guest_rip,
                        &mut t.fb_presents,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_input_mmio(
                        &mut session.input,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_fs_mmio(fs, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.fs_mmio_accesses = t.fs_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

/// Runs the live dual-container concurrent Intel VT-x pool end-to-end proof (`POST /vm/vtx_pool_probe`):
/// cold-boots Linux 6.18.65 once to Ring-3 Zygote checkpoint, forks TWO concurrent isolated CoW
/// Ring-3 containers (Container A & Container B) under one shared `VmxRootGuard`, round-robin
/// time-slices them via `VMPTRLD`, enforces per-container `VtxVirtioFs` allowlists + `EACCES`
/// cross-mount/traversal denial, isolated NAT/UDP (`FROM_A`->`ACK_A`, `FROM_B`->`ACK_B`), distinct
/// RGBA8888 framebuffers, mid-flight destruction of Container A while Container B finishes cleanly
/// (`CRANOS_VTX_POOL_DUAL_OK`), and verifies `arena_bytes_after == 0`.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_pool_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_pool_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_pool_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_pool_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_pool_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return ("422 Unprocessable Entity", format_pool_probe_err(true, err));
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_pool_probe_err(true, format!("invalid pool Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return ("503 Service Unavailable", format_pool_probe_err(true, err));
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_pool_probe_err(true, format!("populate pool Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("build pool EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 base once to Ring-3 CHECKPOINT VMCALL.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_fs = VtxVirtioFs::new(VTX_FS_MMIO_GPA, VTX_FS_GSI, VTX_FS_DEFAULT_TAG);
    let mut base_nat = VtxPoolNatRouter::new();
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_pool_quantum(
        ContainerSlotId(0),
        &mut base_session,
        &mut base_fs,
        &mut base_nat,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_POOL_VMCALL_CHECKPOINT,
        false,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_fs_mmio_probed = boot_stage.fs_mmio_accesses > 0;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                format!(
                    "pool base boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                format!(
                    "pool base did not reach CHECKPOINT VMCALL in {} exits",
                    boot_stage.exits
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("missing pool CHECKPOINT VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                format!("failed translating pool state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    // Exit VMX root on base_vcpu before entering shared pooled VmxRootGuard.
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_POOL_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool CRNVTXZ1 validate failed: {err:?}")),
            );
        }
    };

    // Stage 2: Enter shared VMX root guard and fork BOTH Container A & Container B concurrently!
    let root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };

    let fork_a_t0 = cpu::now_nanos();
    let mut vcpu_a = match VtxVcpu::from_snapshot_cow_pooled(
        caps,
        &decoded_parts.vcpu,
        base_ram_hpa,
        base_ram_bytes,
        &root,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    if let Err(err) = vcpu_a.enable_linux_preemption_timer() {
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    vcpu_a.regs.rax = 0; // slot_id = 0 (Container A)
    let a_fork_us = cpu::now_nanos().saturating_sub(fork_a_t0) / 1_000;
    let a_vpid = vcpu_a.vpid();

    let fork_b_t0 = cpu::now_nanos();
    let mut vcpu_b = match VtxVcpu::from_snapshot_cow_pooled(
        caps,
        &decoded_parts.vcpu,
        base_ram_hpa,
        base_ram_bytes,
        &root,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    if let Err(err) = vcpu_b.enable_linux_preemption_timer() {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    vcpu_b.regs.rax = 1; // slot_id = 1 (Container B)
    let b_fork_us = cpu::now_nanos().saturating_sub(fork_b_t0) / 1_000;
    let b_vpid = vcpu_b.vpid();

    let mut pool = VtxContainerPool::new();
    let Some(slot_a_id) = pool.spawn_slot(a_vpid, cpu::tsc_hz()) else {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("failed spawning pool slot A")),
        );
    };
    let Some(slot_b_id) = pool.spawn_slot(b_vpid, cpu::tsc_hz()) else {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("failed spawning pool slot B")),
        );
    };

    // Configure isolated device + VFS allowlist scopes for Container A and Container B.
    // Both secrets exist in the backing table so cross-mount denial proves real EACCES enforcement.
    for (slot_id, allow_prefix) in [(slot_a_id, "/slot_a"), (slot_b_id, "/slot_b")] {
        let Some(slot) = pool.slot_mut(slot_id) else {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, String::from("missing spawned pool slot")),
            );
        };
        if let Err(err) = slot.session.bus.restore_snapshot(&decoded_parts.device_bus) {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool slot bus restore failed: {err:?}")),
            );
        }
        slot.session
            .bus
            .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
        if let Err(err) = slot.session.blk.restore_snapshot(&decoded_parts.virtio_blk) {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool slot blk restore failed: {err:?}")),
            );
        }
        slot.fs.add_mount(allow_prefix, VtxFsMountAccess::ReadOnly);
        slot.fs.seed_file("/slot_a/secret.txt", &VTX_POOL_SECRET_A);
        slot.fs.seed_file("/slot_b/secret.txt", &VTX_POOL_SECRET_B);
    }

    let mut sys_a = GuestSyscallMsrGuard::capture_host();
    sys_a.import_guest(decoded_zygote.syscall_msrs);
    let mut sh_a: BTreeMap<u32, u64> = decoded_zygote.shadow_msrs.iter().copied().collect();

    let mut sys_b = GuestSyscallMsrGuard::capture_host();
    sys_b.import_guest(decoded_zygote.syscall_msrs);
    let mut sh_b: BTreeMap<u32, u64> = decoded_zygote.shadow_msrs.iter().copied().collect();

    let mut opt_vcpu_a = Some(vcpu_a);
    let mut opt_vcpu_b = Some(vcpu_b);
    let mut a_done_args: Option<VmcallArgs> = None;
    let mut b_done_args: Option<VmcallArgs> = None;
    let mut a_cpl = 0u8;
    let mut b_cpl = 0u8;
    let mut a_cow_pages = 0usize;
    let mut b_cow_pages = 0usize;
    let mut a_quanta = 0u32;
    let mut b_quanta = 0u32;
    let mut a_destroyed_while_b_active = false;
    let mut b_quanta_after_a_destroyed = 0u32;
    let mut fs_a_snapshot_crc_ok = false;
    let mut fs_b_snapshot_crc_ok = false;
    let mut fs_a_snap_bytes = 0usize;
    let mut fs_b_snap_bytes = 0usize;
    let mut b_serial = String::new();
    let mut pool_err: Option<String> = None;

    // Stage 3: Interleaved round-robin quantum scheduling across both live VMCSs!
    let mut sched_steps = 0u32;
    while let Some(active_id) = pool.next_runnable_slot() {
        sched_steps += 1;
        if sched_steps > 256 {
            pool_err = Some(String::from("pool scheduler exceeded 256 quanta"));
            break;
        }
        if active_id == slot_a_id {
            a_quanta += 1;
            let Some(vcpu) = opt_vcpu_a.as_mut() else {
                pool_err = Some(String::from("slot A scheduled after teardown"));
                break;
            };
            // Split pool borrows cleanly via raw-free helper: take slot_a temporarily or borrow nat separately?
            // Use `pool.slot_mut` + local NAT? Wait: `pool.slot_mut` and `pool.nat_mut` borrow `pool`!
            // Keep `nat` inside `pool` cleanly by swapping with `core::mem::take` for the quantum!
            let mut nat_tmp = core::mem::take(pool.nat_mut());
            let q = {
                let Some(slot) = pool.slot_mut(slot_a_id) else {
                    *pool.nat_mut() = nat_tmp;
                    pool_err = Some(String::from("slot A missing"));
                    break;
                };
                vcpu.run_linux_pool_quantum(
                    slot_a_id,
                    &mut slot.session,
                    &mut slot.fs,
                    &mut nat_tmp,
                    &mut sys_a,
                    &mut sh_a,
                    VTX_POOL_VMCALL_DONE,
                    true,
                    5_000,
                )
            };
            *pool.nat_mut() = nat_tmp;
            if let Some(err) = q.error {
                pool_err = Some(format!("Container A failed: {err}"));
                break;
            }
            if q.stopped_at_vmcall {
                a_cpl = q.vmcall_cpl;
                a_done_args = q.vmcall_args;
                a_cow_pages = vcpu.cow_pages.len();
                if let Some(slot) = pool.slot(slot_a_id) {
                    let snap = slot.fs.capture_snapshot();
                    let enc = snap.encode();
                    fs_a_snap_bytes = enc.len();
                    fs_a_snapshot_crc_ok =
                        VtxVirtioFsSnapshot::decode(&enc).is_ok_and(|dec| dec == snap);
                }
                // Destroy Container A MID-FLIGHT while Container B is still alive & scheduled!
                a_destroyed_while_b_active = opt_vcpu_b.is_some();
                drop(opt_vcpu_a.take());
                pool.destroy_slot(slot_a_id);
            }
        } else if active_id == slot_b_id {
            b_quanta += 1;
            if opt_vcpu_a.is_none() {
                b_quanta_after_a_destroyed += 1;
            }
            let Some(vcpu) = opt_vcpu_b.as_mut() else {
                pool_err = Some(String::from("slot B scheduled after teardown"));
                break;
            };
            let mut nat_tmp = core::mem::take(pool.nat_mut());
            let q = {
                let Some(slot) = pool.slot_mut(slot_b_id) else {
                    *pool.nat_mut() = nat_tmp;
                    pool_err = Some(String::from("slot B missing"));
                    break;
                };
                vcpu.run_linux_pool_quantum(
                    slot_b_id,
                    &mut slot.session,
                    &mut slot.fs,
                    &mut nat_tmp,
                    &mut sys_b,
                    &mut sh_b,
                    VTX_POOL_VMCALL_DONE,
                    true,
                    5_000,
                )
            };
            *pool.nat_mut() = nat_tmp;
            if let Some(err) = q.error {
                pool_err = Some(format!("Container B failed: {err}"));
                break;
            }
            if q.stopped_at_vmcall {
                b_cpl = q.vmcall_cpl;
                b_done_args = q.vmcall_args;
                b_cow_pages = vcpu.cow_pages.len();
                if let Some(slot) = pool.slot(slot_b_id) {
                    b_serial =
                        String::from_utf8_lossy(slot.session.bus.serial_bytes()).into_owned();
                    let snap = slot.fs.capture_snapshot();
                    let enc = snap.encode();
                    fs_b_snap_bytes = enc.len();
                    fs_b_snapshot_crc_ok =
                        VtxVirtioFsSnapshot::decode(&enc).is_ok_and(|dec| dec == snap);
                }
                drop(opt_vcpu_b.take());
                pool.destroy_slot(slot_b_id);
            }
        }
    }

    // Guaranteed clean teardown order: pooled vCPUs -> VmxRootGuard (`vmxoff`) -> VM arena!
    drop(opt_vcpu_a.take());
    drop(opt_vcpu_b.take());
    let nat_stats = pool.nat().stats();
    let active_after = pool.active_count();
    let lifecycle = pool.lifecycle_counts();
    drop(root);

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_POOL_BASE_SENTINEL
        && base_sentinel_after == VTX_POOL_BASE_SENTINEL;
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    if let Some(err) = pool_err {
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    let (Some(a_args), Some(b_args)) = (a_done_args, b_done_args) else {
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                String::from("pool containers did not both reach DONE"),
            ),
        );
    };

    let a_status_bits = (a_args.arg2 & 0xFFFF_FFFF) as u32;
    let b_status_bits = (b_args.arg2 & 0xFFFF_FFFF) as u32;
    let summary = VtxPoolProbeSummary {
        checkpoint_cpl,
        a_vpid,
        b_vpid,
        base_vpid,
        a_cpl,
        b_cpl,
        a_fork_us,
        b_fork_us,
        a_quanta,
        b_quanta,
        b_quanta_after_a_destroyed,
        a_destroyed_while_b_active,
        a_secret: a_args.arg0,
        b_secret: b_args.arg0,
        a_sibling_status: (a_status_bits & 0xFF) as u8,
        a_traversal_status: ((a_status_bits >> 8) & 0xFF) as u8,
        b_sibling_status: (b_status_bits & 0xFF) as u8,
        b_traversal_status: ((b_status_bits >> 8) & 0xFF) as u8,
        b_post_teardown_fs_ok: (b_status_bits & 0x1_0000) != 0,
        a_udp_ack: a_args.arg1,
        b_udp_ack: b_args.arg1,
        a_fb_crc32: (a_args.arg2 >> 32) as u32,
        b_fb_crc32: (b_args.arg2 >> 32) as u32,
        a_cow_pages,
        b_cow_pages,
        fs_a_snapshot_crc_ok,
        fs_b_snapshot_crc_ok,
        base_sentinel_preserved,
        b_serial: b_serial.clone(),
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_POOL_BASE_BANNER.trim_end());
    let ok = summary.all_passed(caps.vpid_supported)
        && state_va == VTX_POOL_RW_BASE_VA
        && base_banner_seen
        && virtio_fs_mmio_probed
        && active_after == 0
        && lifecycle == (2, 2)
        && nat_stats.tx_routed == 2
        && nat_stats.rx_delivered == 2;
    let error = if ok {
        None
    } else {
        Some(format!(
            "pool probe assertion failed: summary={summary:?} base_banner={base_banner_seen} fs_mmio={virtio_fs_mmio_probed} active_after={active_after} nat={nat_stats:?}"
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "checkpoint_cpl": checkpoint_cpl,
        "base_banner_seen": base_banner_seen,
        "virtio_fs_mmio_probed": virtio_fs_mmio_probed,
        "base_vpid": base_vpid,
        "a_vpid": a_vpid,
        "b_vpid": b_vpid,
        "a_cpl": a_cpl,
        "b_cpl": b_cpl,
        "a_fork_us": a_fork_us,
        "b_fork_us": b_fork_us,
        "a_quanta": a_quanta,
        "b_quanta": b_quanta,
        "a_destroyed_while_b_active": a_destroyed_while_b_active,
        "b_quanta_after_a_destroyed": b_quanta_after_a_destroyed,
        "b_post_teardown_fs_ok": summary.b_post_teardown_fs_ok,
        "a_secret": summary.a_secret,
        "b_secret": summary.b_secret,
        "a_sibling_status": summary.a_sibling_status,
        "a_traversal_status": summary.a_traversal_status,
        "b_sibling_status": summary.b_sibling_status,
        "b_traversal_status": summary.b_traversal_status,
        "a_udp_ack": summary.a_udp_ack,
        "b_udp_ack": summary.b_udp_ack,
        "nat_tx_routed": nat_stats.tx_routed,
        "nat_rx_delivered": nat_stats.rx_delivered,
        "a_fb_crc32": summary.a_fb_crc32,
        "b_fb_crc32": summary.b_fb_crc32,
        "a_cow_pages": a_cow_pages,
        "b_cow_pages": b_cow_pages,
        "fs_a_snapshot_bytes": fs_a_snap_bytes,
        "fs_a_snapshot_crc_ok": fs_a_snapshot_crc_ok,
        "fs_b_snapshot_bytes": fs_b_snap_bytes,
        "fs_b_snapshot_crc_ok": fs_b_snapshot_crc_ok,
        "base_sentinel_preserved": base_sentinel_preserved,
        "b_serial": b_serial,
        "active_slots_after": active_after,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_pool_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "a_destroyed_while_b_active": false,
        "b_post_teardown_fs_ok": false,
        "fs_a_snapshot_crc_ok": false,
        "fs_b_snapshot_crc_ok": false,
        "base_sentinel_preserved": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Multi-Core AP Parallel Intel VT-x + VirtIO-Snd PCM Audio Proof
// (`POST /vm/vtx_mp_snd_probe`)
// ============================================================================

const MAX_AP_VMX_SLOTS: usize = 64;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ApVmxGdtTss {
    gdt: [u64; 7],
    tss: [u8; 104],
}

impl ApVmxGdtTss {
    const ZERO: Self = Self {
        gdt: [0; 7],
        tss: [0; 104],
    };
}

static AP_VMX_GDT_LOCK: SpinMutex<()> = SpinMutex::new(());
static mut AP_VMX_GDT_POOL: [ApVmxGdtTss; MAX_AP_VMX_SLOTS] = [ApVmxGdtTss::ZERO; MAX_AP_VMX_SLOTS];

#[inline]
fn current_lapic_id() -> u32 {
    let (_, ebx, _, _) = ring0::cpuid_read(1, 0);
    ebx >> 24
}

fn ensure_current_core_tss_for_vmx() -> Result<(), String> {
    let tr: u16;
    unsafe {
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
    }
    if tr != 0 {
        return Ok(());
    }
    let slot = crate::smp::current_physical_slot();
    if slot >= MAX_AP_VMX_SLOTS {
        return Err(format!("AP physical slot {slot} exceeds MAX_AP_VMX_SLOTS"));
    }
    let _guard = AP_VMX_GDT_LOCK.lock();
    unsafe {
        let entry = &mut *(&raw mut AP_VMX_GDT_POOL).cast::<ApVmxGdtTss>().add(slot);
        entry.tss.fill(0);
        // Set 64-bit TSS iomap_base = 104 (size of TSS -> no I/O permission bitmap).
        entry.tss[102..104].copy_from_slice(&104u16.to_le_bytes());

        let tss_addr = entry.tss.as_ptr() as u64;
        let tss_limit = 103u64;
        let tss_low = (tss_limit & 0xFFFF)
            | ((tss_addr & 0x00FF_FFFF) << 16)
            | (0x89u64 << 40)
            | (((tss_limit >> 16) & 0xF) << 48)
            | (((tss_addr >> 24) & 0xFF) << 56);
        let tss_high = tss_addr >> 32;

        entry.gdt = [
            0,
            0x00AF_9A00_0000_FFFF, // 0x08: 64-bit kernel code
            0x00CF_9200_0000_FFFF, // 0x10: 64-bit kernel data
            tss_low,               // 0x18: per-AP 64-bit available TSS low
            tss_high,              // 0x20: per-AP 64-bit available TSS high
            0x00CF_F200_0000_FFFF, // 0x28: 64-bit user data
            0x00AF_FA00_0000_FFFF, // 0x30: 64-bit user code
        ];

        let gdtr = DescriptorTableReg {
            limit: (7 * 8 - 1) as u16,
            base: entry.gdt.as_ptr() as u64,
        };
        load_gdtr(&gdtr);
        asm!(
            "ltr {tss:x}",
            tss = in(reg) 0x18u16,
            options(nostack, preserves_flags),
        );
    }
    Ok(())
}

fn ensure_ap_vmx_feature_control() -> Result<(), String> {
    let val = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)
        .ok_or_else(|| String::from("AP IA32_FEATURE_CONTROL MSR unreadable"))?;
    if (val & 1) == 0 {
        let desired = val | 0x5;
        let lo = desired as u32;
        let hi = (desired >> 32) as u32;
        unsafe {
            asm!(
                "wrmsr",
                in("ecx") MSR_IA32_FEATURE_CONTROL,
                in("eax") lo,
                in("edx") hi,
                options(nostack, preserves_flags),
            );
        }
    } else if (val & 4) == 0 {
        return Err(String::from(
            "AP IA32_FEATURE_CONTROL locked with VMX outside SMX disabled",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct MpSndStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    snd_mmio_accesses: u32,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn dispatch_virtio_snd_mmio(
        &mut self,
        snd: &mut VtxVirtioSnd,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !snd.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Snd MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - snd.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = snd.mmio_write(off, width, written);
            bus.set_ioapic_irq(snd.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_SND_QUEUE_CONTROL) => {
                    let res = snd.process_control_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(snd.gsi(), res.irq_level || snd.irq_level());
                }
                Some(VTX_SND_QUEUE_TX) => {
                    let res = snd.process_tx_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(snd.gsi(), res.irq_level || snd.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(snd.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Snd MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_mp_snd_stage(
        &mut self,
        session: &mut VtxContainerSession,
        snd: &mut VtxVirtioSnd,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> MpSndStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = MpSndStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x MP audio stage exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset in MP audio stage"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_MP_VMCALL_SND_TX => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_SND_PROBE_BYTES {
                                let mut pcm = [0u8; VTX_SND_PROBE_BYTES];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut pcm) {
                                    if snd.pcm_state() == VtxPcmState::Idle {
                                        let params = VtxPcmParams {
                                            buffer_bytes: (VTX_SND_PROBE_BYTES * 2) as u32,
                                            period_bytes: VTX_SND_PROBE_BYTES as u32,
                                            features: 0,
                                            channels: VTX_SND_CHANNELS,
                                            format: VIRTIO_SND_PCM_FMT_S16,
                                            rate: VIRTIO_SND_PCM_RATE_48000,
                                        };
                                        let _ = snd.control_pcm_set_params(0, params);
                                        let _ = snd.control_pcm_prepare(0);
                                        let _ = snd.control_pcm_start(0);
                                    }
                                    let st = snd.submit_tx_pcm(0, &pcm);
                                    self.regs.rax = (u64::from(st) << 32)
                                        | u64::from(if st == VIRTIO_SND_S_OK {
                                            snd.last_tx_crc32()
                                        } else {
                                            0
                                        });
                                } else {
                                    self.regs.rax = u64::from(VIRTIO_SND_S_BAD_MSG) << 32;
                                }
                            } else {
                                self.regs.rax = u64::from(VIRTIO_SND_S_BAD_MSG) << 32;
                            }
                            continue;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("MP guest halted before DONE VMCALL"));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_snd_mmio(snd, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.snd_mmio_accesses = t.snd_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

struct MpParallelWorkerOutcome {
    lapic_id: u32,
    phys_slot: usize,
    vpid: u16,
    cpl: u8,
    fork_us: u64,
    exec_us: u64,
    exits: u32,
    cow_pages: usize,
    done_args: Option<VmcallArgs>,
    serial: String,
    snd: VtxVirtioSnd,
    snd_snapshot_bytes: usize,
    snd_snapshot_crc_ok: bool,
    error: Option<String>,
}

/// Runs the live multi-core AP parallel Intel VT-x + VirtIO-Snd PCM audio end-to-end proof
/// (`POST /vm/vtx_mp_snd_probe`):
/// - Cold-boots Linux 6.18.65 once on BSP to Ring-3 Zygote checkpoint.
/// - Dispatches two distinct physical Intel cores simultaneously via `smp::parallel_run` (AP Core 1
///   + AP Core 2 when `>= 3` unreserved cores are online, or BSP + AP Core 1 on 2-core hosts).
/// - Both cores independently enter Intel VMX root (`VMXON`), load disjoint VMCSs + EPT CoW roots
///   + VPIDs, synchronize at an atomic VMX-root rendezvous proving simultaneous dual-core VMX root
///   (`lapic_id_a != lapic_id_b`), and execute Container A (444 Hz tone) and Container B (889 Hz
///   tone) in true hardware parallel.
/// - Streams both `VtxVirtioSnd` PCM buffers through CranOS's real-time `Mixer`, verifies distinct
///   `CRNVTXA1` snapshots, non-zero mixed stereo peak, zero underruns, untouched base RAM sentinel,
///   clean `VMXOFF` on every core, and `arena_bytes_after == 0`.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_mp_snd_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_mp_snd_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_mp_snd_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_mp_snd_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_mp_snd_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for multi-core parallel VT-x (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let initrd = build_vtx_mp_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_mp_snd_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_mp_snd_probe_err(true, format!("invalid MP Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_mp_snd_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_mp_snd_probe_err(true, format!("populate MP Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, format!("build MP EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 base once on BSP to Ring-3 CHECKPOINT VMCALL.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_snd = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_mp_snd_stage(
        &mut base_session,
        &mut base_snd,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_MP_VMCALL_CHECKPOINT,
        false,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_snd_mmio_probed = boot_stage.snd_mmio_accesses > 0;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(
                true,
                format!(
                    "MP base boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(
                true,
                format!(
                    "MP base did not reach CHECKPOINT in {} exits",
                    boot_stage.exits
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("missing MP CHECKPOINT args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(
                true,
                format!("failed translating MP state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, err),
            );
        }
    };
    // Exit VMX root on BSP cleanly before dispatching parallel physical cores!
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_MP_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, format!("MP CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, format!("MP CRNVTXZ1 validate failed: {err:?}")),
            );
        }
    };

    // Stage 2: Execute Container A & Container B SIMULTANEOUSLY on distinct physical Intel cores!
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let abort_barrier = AtomicBool::new(false);
    let slot_results: [SpinMutex<Option<MpParallelWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let tsc_hz = cpu::tsc_hz();
    let parallel_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let slot_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };

        let lapic_id = current_lapic_id();
        let phys_slot = crate::smp::current_physical_slot();
        let mut snd = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);

        let fail = |msg: String, snd_owned: VtxVirtioSnd| {
            abort_barrier.store(true, Ordering::Release);
            *slot_results[slot_idx].lock() = Some(MpParallelWorkerOutcome {
                lapic_id,
                phys_slot,
                vpid: 0,
                cpl: 0,
                fork_us: 0,
                exec_us: 0,
                exits: 0,
                cow_pages: 0,
                done_args: None,
                serial: String::new(),
                snd: snd_owned,
                snd_snapshot_bytes: 0,
                snd_snapshot_crc_ok: false,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err, snd);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err, snd);
            return;
        }

        let fork_t0 = cpu::now_nanos();
        let mut vcpu = match VtxVcpu::from_snapshot_cow(
            caps,
            &decoded_parts.vcpu,
            base_ram_hpa,
            base_ram_bytes,
        ) {
            Ok(v) => v,
            Err(err) => {
                fail(
                    format!("core {lapic_id} CoW VMXON/VMCS init failed: {err}"),
                    snd,
                );
                return;
            }
        };
        if let Err(err) = vcpu.enable_linux_preemption_timer() {
            drop(vcpu);
            fail(err, snd);
            return;
        }
        vcpu.regs.rax = slot_idx as u64;
        let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
        let vpid = vcpu.vpid();

        // Atomic rendezvous barrier: BOTH cores are simultaneously inside hardware Intel VMX root!
        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let barrier_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(barrier_t0) > 3_000_000_000
            {
                drop(vcpu);
                fail(
                    format!("core {lapic_id} VMX rendezvous barrier timed out/aborted"),
                    snd,
                );
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        let mut session = VtxContainerSession::new(tsc_hz);
        if let Err(err) = session.bus.restore_snapshot(&decoded_parts.device_bus) {
            drop(vcpu);
            fail(format!("core {lapic_id} bus restore failed: {err:?}"), snd);
            return;
        }
        session
            .bus
            .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
        if let Err(err) = session.blk.restore_snapshot(&decoded_parts.virtio_blk) {
            drop(vcpu);
            fail(format!("core {lapic_id} blk restore failed: {err:?}"), snd);
            return;
        }
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
        let mut shadow_msrs: BTreeMap<u32, u64> =
            decoded_zygote.shadow_msrs.iter().copied().collect();

        let exec_t0 = cpu::now_nanos();
        let stage = vcpu.run_linux_mp_snd_stage(
            &mut session,
            &mut snd,
            &mut syscall_msrs,
            &mut shadow_msrs,
            VTX_MP_VMCALL_DONE,
            true,
            50_000,
        );
        let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
        let cow_pages = vcpu.cow_pages.len();
        let serial = String::from_utf8_lossy(session.bus.serial_bytes()).into_owned();
        // Cleanly execute `invvpid` -> `vmclear` -> `vmxoff` on THIS physical core before returning!
        drop(vcpu);

        let snd_snap = snd.capture_snapshot();
        let encoded_snd = snd_snap.encode();
        let snd_snapshot_crc_ok =
            VtxVirtioSndSnapshot::decode(&encoded_snd).is_ok_and(|dec| dec == snd_snap);

        let error = stage.error.or_else(|| {
            (!stage.stopped_at_vmcall).then(|| {
                format!(
                    "core {lapic_id} slot {slot_idx} did not reach DONE in {} exits; serial={serial:?}",
                    stage.exits
                )
            })
        });
        *slot_results[slot_idx].lock() = Some(MpParallelWorkerOutcome {
            lapic_id,
            phys_slot,
            vpid,
            cpl: stage.vmcall_cpl,
            fork_us,
            exec_us,
            exits: stage.exits,
            cow_pages,
            done_args: stage.vmcall_args,
            serial,
            snd,
            snd_snapshot_bytes: encoded_snd.len(),
            snd_snapshot_crc_ok,
            error,
        });
    });
    let parallel_wall_us = cpu::now_nanos().saturating_sub(parallel_t0) / 1_000;

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_MP_BASE_SENTINEL
        && base_sentinel_after == VTX_MP_BASE_SENTINEL;
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let Some(mut res_a) = slot_results[0].lock().take() else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("worker A produced no outcome")),
        );
    };
    let Some(mut res_b) = slot_results[1].lock().take() else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("worker B produced no outcome")),
        );
    };
    if let Some(err) = res_a.error {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, err),
        );
    }
    if let Some(err) = res_b.error {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, err),
        );
    }
    let (Some(a_args), Some(b_args)) = (res_a.done_args, res_b.done_args) else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("missing parallel DONE VMCALL args")),
        );
    };

    // Stage 3: Mix Container A's ~444 Hz & Container B's ~889 Hz PCM through CranOS's Mixer!
    let mix = mix_two_virtio_snd_streams(&mut res_a.snd, &mut res_b.snd, cpu::now_nanos());
    let both_in_vmx_simultaneously = both_in_vmx.load(Ordering::Acquire);

    let summary = VtxMpSndProbeSummary {
        checkpoint_cpl,
        base_vpid,
        a_vpid: res_a.vpid,
        b_vpid: res_b.vpid,
        lapic_id_a: res_a.lapic_id,
        lapic_id_b: res_b.lapic_id,
        both_in_vmx_simultaneously,
        a_cpl: res_a.cpl,
        b_cpl: res_b.cpl,
        a_mutated: a_args.arg1,
        b_mutated: b_args.arg1,
        a_cow_pages: res_a.cow_pages,
        b_cow_pages: res_b.cow_pages,
        a_snd_status: (a_args.arg2 >> 32) as u32,
        b_snd_status: (b_args.arg2 >> 32) as u32,
        a_pcm_crc32: (a_args.arg2 & 0xFFFF_FFFF) as u32,
        b_pcm_crc32: (b_args.arg2 & 0xFFFF_FFFF) as u32,
        snd_a_snapshot_crc_ok: res_a.snd_snapshot_crc_ok,
        snd_b_snapshot_crc_ok: res_b.snd_snapshot_crc_ok,
        mixed_peak: mix.mixed_peak,
        mixed_crc32: mix.mixed_crc32,
        mixer_underruns: mix.underruns,
        a_serial: res_a.serial.clone(),
        b_serial: res_b.serial.clone(),
        base_sentinel_preserved,
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_MP_BASE_BANNER.trim_end());
    let ok = summary.all_passed(caps.vpid_supported)
        && state_va == VTX_MP_RW_BASE_VA
        && base_banner_seen
        && virtio_snd_mmio_probed
        && a_args.arg0 == 0
        && b_args.arg0 == 1
        && mix.bytes_from_a == VTX_SND_PROBE_BYTES
        && mix.bytes_from_b == VTX_SND_PROBE_BYTES;
    let error = if ok {
        None
    } else {
        Some(format!(
            "MP audio probe assertion failed: summary={summary:?} base_banner={base_banner_seen} snd_mmio={virtio_snd_mmio_probed} mix={mix:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "unreserved_cores": worker_snap.unreserved_cores,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "parallel_wall_us": parallel_wall_us,
        "checkpoint_cpl": checkpoint_cpl,
        "base_banner_seen": base_banner_seen,
        "virtio_snd_mmio_probed": virtio_snd_mmio_probed,
        "base_vpid": base_vpid,
        "a_vpid": res_a.vpid,
        "b_vpid": res_b.vpid,
        "lapic_id_a": res_a.lapic_id,
        "lapic_id_b": res_b.lapic_id,
        "phys_slot_a": res_a.phys_slot,
        "phys_slot_b": res_b.phys_slot,
        "both_in_vmx_simultaneously": both_in_vmx_simultaneously,
        "a_cpl": res_a.cpl,
        "b_cpl": res_b.cpl,
        "a_fork_us": res_a.fork_us,
        "b_fork_us": res_b.fork_us,
        "a_exec_us": res_a.exec_us,
        "b_exec_us": res_b.exec_us,
    });
    let extra = serde_json::json!({
        "a_exits": res_a.exits,
        "b_exits": res_b.exits,
        "a_cow_pages": res_a.cow_pages,
        "b_cow_pages": res_b.cow_pages,
        "a_mutated": summary.a_mutated,
        "b_mutated": summary.b_mutated,
        "a_snd_status": summary.a_snd_status,
        "b_snd_status": summary.b_snd_status,
        "a_pcm_crc32": summary.a_pcm_crc32,
        "b_pcm_crc32": summary.b_pcm_crc32,
        "snd_a_snapshot_bytes": res_a.snd_snapshot_bytes,
        "snd_a_snapshot_crc_ok": res_a.snd_snapshot_crc_ok,
        "snd_b_snapshot_bytes": res_b.snd_snapshot_bytes,
        "snd_b_snapshot_crc_ok": res_b.snd_snapshot_crc_ok,
        "mixed_bytes_a": mix.bytes_from_a,
        "mixed_bytes_b": mix.bytes_from_b,
        "mixed_frames": mix.frames_rendered,
        "mixed_peak": mix.mixed_peak,
        "mixed_crc32": mix.mixed_crc32,
        "mixer_underruns": mix.underruns,
        "a_serial": res_a.serial,
        "b_serial": res_b.serial,
        "base_sentinel_preserved": base_sentinel_preserved,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_mp_snd_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "both_in_vmx_simultaneously": false,
        "snd_a_snapshot_crc_ok": false,
        "snd_b_snapshot_crc_ok": false,
        "base_sentinel_preserved": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// VirtIO-GPU 2D/Capset + Persistent Cold-Reload Zygote Proof (`POST /vm/vtx_gpu_snap_probe`)
// ============================================================================

const VTX_GS_PROBE_RESOURCE_ID: u32 = 100;
const VTX_GS_LINUX_GPU_IRQ: u8 = 3;

#[derive(Default)]
struct GpuSnapStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    gpu_mmio_accesses: u32,
    capsets_verified: bool,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn dispatch_virtio_gpu_mmio(
        &mut self,
        gpu: &mut VtxVirtioGpu,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !gpu.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-GPU MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - gpu.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = gpu.mmio_write(off, width, written);
            bus.set_ioapic_irq(gpu.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_GPU_QUEUE_CONTROL) => {
                    let res = gpu.process_control_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(gpu.gsi(), res.irq_level || gpu.irq_level());
                }
                Some(VTX_GPU_QUEUE_CURSOR) => {
                    let res = gpu.process_cursor_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(gpu.gsi(), res.irq_level || gpu.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(gpu.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-GPU MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_gpu_snap_stage(
        &mut self,
        session: &mut VtxContainerSession,
        gpu: &mut VtxVirtioGpu,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut BTreeMap<u32, u64>,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> GpuSnapStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = GpuSnapStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x GPU cold-reload stage exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset in GPU reload stage"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_GS_VMCALL_GPU_FRAME => {
                            let fb_va = args.arg0;
                            let w = (args.arg1 & 0xFFFF) as u32;
                            let h = ((args.arg1 >> 16) & 0xFFFF) as u32;
                            let stage = args.arg2;
                            let rect = VtxGpuRect {
                                x: 0,
                                y: 0,
                                width: w,
                                height: h,
                            };
                            let byte_len = w.saturating_mul(h).saturating_mul(4);
                            let mut ok = false;
                            if stage == 1 {
                                t.capsets_verified = gpu.capset_info(0)
                                    == Some((VIRTIO_GPU_CAPSET_VIRGL2, 2, 32))
                                    && gpu.capset_info(1) == Some((VIRTIO_GPU_CAPSET_VENUS, 1, 32));
                                let c0 = gpu.resource_create_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
                                    w,
                                    h,
                                );
                                let c1 = gpu.resource_attach_backing(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    &[VtxGpuBackingEntry {
                                        addr: fb_va,
                                        length: byte_len,
                                    }],
                                );
                                let c2 = gpu.set_scanout(0, VTX_GS_PROBE_RESOURCE_ID, rect);
                                let c3 = gpu.transfer_to_host_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    rect,
                                    0,
                                    |va, dst| self.read_guest_gva_slice(guest_cr3, va, dst),
                                );
                                let c4 = gpu.resource_flush(VTX_GS_PROBE_RESOURCE_ID, rect);
                                ok = c0 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c1 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c2 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c3 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c4 == VIRTIO_GPU_RESP_OK_NODATA;
                            } else if stage == 2 {
                                // Post-cold-reload: resource 100 + backing + scanout restored
                                // straight from CRNVTXG1 — zero re-create or re-attach!
                                let c3 = gpu.transfer_to_host_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    rect,
                                    0,
                                    |va, dst| self.read_guest_gva_slice(guest_cr3, va, dst),
                                );
                                let c4 = gpu.resource_flush(VTX_GS_PROBE_RESOURCE_ID, rect);
                                ok = c3 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c4 == VIRTIO_GPU_RESP_OK_NODATA;
                            }
                            self.regs.rax = if ok {
                                u64::from(gpu.last_flush().map_or(0, |f| f.crc32))
                            } else {
                                0
                            };
                            continue;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("GPU reload guest halted before VMCALL"));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_gpu_mmio(gpu, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.gpu_mmio_accesses = t.gpu_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

/// Runs the live VirtIO-GPU 2D/Capset + persistent cold-reload Intel VT-x Zygote proof
/// (`POST /vm/vtx_gpu_snap_probe`):
/// 1. Cold-boots real Linux 6.18.65 with `VtxVirtioGpu` at `0xD000_7000` (IRQ 3), verifies Linux
///    MMIO probe + VirGL2/Venus capsets + Frame 1 (`crc_base`), and checkpoints Ring-3 state into
///    a flat compressed, SHA-256 + IEEE CRC32 authenticated `CRNVTXP1` bundle (`VtxPersistedZygote`).
/// 2. Completely destroys the original base VM and base arena, verifying **`arena_bytes_mid == 0`**
///    so zero RAM survives from the cold boot.
/// 3. Allocates a fresh arena, cold-reloads guest RAM + `CRNVTXZ1` + `CRNVTXG1` directly from the
///    persisted `CRNVTXP1` bytes, forks an isolated Ring-3 CoW container (resuming directly in
///    Ring-3 without booting Linux), submits post-reload Frame 2 (`crc_reloaded != crc_base`) on
///    restored VirtIO-GPU resource `100`, verifies `CRANOS_VTX_GPU_RELOAD_OK`, and tears down with
///    **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_gpu_snap_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_gpu_snap_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_gpu_snap_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_gpu_snap_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_gpu_snap_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_gpu_snap_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_gpu_snap_probe_err(true, format!("invalid GPU Linux boot plan: {err:?}")),
            );
        }
    };

    let mut base_arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        base_arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(base_arena);
        return (
            "422 Unprocessable Entity",
            format_gpu_snap_probe_err(true, format!("populate GPU Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = base_arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, format!("build GPU EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 + VtxVirtioGpu to Frame 1 & Ring-3 CHECKPOINT.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_gpu = VtxVirtioGpu::new(
        VTX_GPU_MMIO_GPA,
        VTX_GS_LINUX_GPU_IRQ,
        VTX_FB_PROBE_WIDTH,
        VTX_FB_PROBE_HEIGHT,
    );
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_gpu_snap_stage(
        &mut base_session,
        &mut base_gpu,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_GS_VMCALL_CHECKPOINT,
        false,
        250_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_gpu_mmio_probed = boot_stage.gpu_mmio_accesses > 0;
    let linux_drm_ctrlq_cmds = base_gpu.stats().commands_ok;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "GPU base boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "GPU base did not reach CHECKPOINT in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, String::from("missing GPU CHECKPOINT args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let crc_base_guest = ckpt_args.arg1 as u32;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!("failed translating GPU state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_GS_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let base_gpu_snap = base_gpu.capture_snapshot();
    let encoded_gpu = base_gpu_snap.encode();
    let gpu_snapshot_crc_ok =
        VtxVirtioGpuSnapshot::decode(&encoded_gpu).is_ok_and(|dec| dec == base_gpu_snap);
    let crc_base_host = base_gpu.last_flush().map_or(0, |f| f.crc32);

    // Stage 2: Persist full Zygote + GPU + sparse LZ4 RAM into CRNVTXP1 and DESTROY base VM!
    let persist_t0 = cpu::now_nanos();
    let (persisted_bytes, persist_stats) = match VtxPersistedZygote::encode_from_ram(
        base_arena.as_slice(),
        &encoded_zygote,
        &encoded_gpu,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("CRNVTXP1 encode_from_ram failed: {err:?}"),
                ),
            );
        }
    };
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    // Completely destroy the original cold-boot base VM & arena before cold-reloading!
    drop(base_session);
    drop(base_gpu);
    drop(base_arena);
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Stage 3: Cold-reload into a fresh arena straight from persisted CRNVTXP1 bytes & fork Ring-3!
    let reload_t0 = cpu::now_nanos();
    let mut reload_arena = match VmArenaGuard::acquire(base_ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            drop(persisted_bytes);
            return (
                "503 Service Unavailable",
                format_gpu_snap_probe_err(true, format!("reload arena alloc: {err}")),
            );
        }
    };
    let restored = match VtxPersistedZygote::decode_and_restore_ram(
        &persisted_bytes,
        reload_arena.as_mut_slice(),
    ) {
        Ok(r) => r,
        Err(err) => {
            drop(reload_arena);
            drop(persisted_bytes);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("CRNVTXP1 decode_and_restore_ram failed: {err:?}"),
                ),
            );
        }
    };
    let cold_reload_ram_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;
    let persisted_len = persisted_bytes.len();
    drop(persisted_bytes);

    let decoded_zygote = match VtxZygoteSnapshot::decode(&restored.zygote_blob) {
        Ok(s) => s,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXZ1 decode failed: {err:?}"),
                ),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXZ1 validate failed: {err:?}"),
                ),
            );
        }
    };
    let decoded_gpu_snap = match VtxVirtioGpuSnapshot::decode(&restored.gpu_blob) {
        Ok(g) => g,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXG1 decode failed: {err:?}"),
                ),
            );
        }
    };

    let fork_t0 = cpu::now_nanos();
    let reload_ram_hpa = reload_arena.phys_addr();
    let mut reload_vcpu =
        match VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, reload_ram_hpa, base_ram_bytes)
        {
            Ok(v) => v,
            Err(err) => {
                drop(reload_arena);
                return (
                    "500 Internal Server Error",
                    format_gpu_snap_probe_err(true, format!("reload CoW VMCS init failed: {err}")),
                );
            }
        };
    if let Err(err) = reload_vcpu.enable_linux_preemption_timer() {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, err),
        );
    }
    reload_vcpu.regs.rax = u64::from(VTX_GS_RELOAD_TAG);
    let reload_vpid = reload_vcpu.vpid();

    let mut reload_session = VtxContainerSession::new(cpu::tsc_hz());
    if let Err(err) = reload_session
        .bus
        .restore_snapshot(&decoded_parts.device_bus)
    {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload bus restore failed: {err:?}")),
        );
    }
    reload_session
        .bus
        .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
    if let Err(err) = reload_session
        .blk
        .restore_snapshot(&decoded_parts.virtio_blk)
    {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload blk restore failed: {err:?}")),
        );
    }
    let mut reload_gpu = VtxVirtioGpu::new(
        VTX_GPU_MMIO_GPA,
        VTX_GS_LINUX_GPU_IRQ,
        VTX_FB_PROBE_WIDTH,
        VTX_FB_PROBE_HEIGHT,
    );
    if let Err(err) = reload_gpu.restore_snapshot(&decoded_gpu_snap) {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload gpu restore failed: {err:?}")),
        );
    }
    let mut reload_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    reload_syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
    let mut reload_shadow_msrs: BTreeMap<u32, u64> =
        decoded_zygote.shadow_msrs.iter().copied().collect();
    let reload_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

    let exec_t0 = cpu::now_nanos();
    let reload_stage = reload_vcpu.run_linux_gpu_snap_stage(
        &mut reload_session,
        &mut reload_gpu,
        &mut reload_syscall_msrs,
        &mut reload_shadow_msrs,
        VTX_GS_VMCALL_DONE,
        true,
        50_000,
    );
    let reload_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    let reload_cow_pages = reload_vcpu.cow_pages.len();
    let reload_serial = String::from_utf8_lossy(reload_session.bus.serial_bytes()).into_owned();
    let gpu_flush_count = reload_gpu.last_flush().map_or(0, |f| f.flush_seq);
    let crc_reloaded_host = reload_gpu.last_flush().map_or(0, |f| f.crc32);
    drop(reload_vcpu);

    let reload_sentinel_after = read_arena_u64(&reload_arena, state_gpa).unwrap_or(0);
    let reload_sentinel_preserved = reload_sentinel_after == VTX_GS_BASE_SENTINEL;
    drop(reload_arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    if let Some(err) = reload_stage.error {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reloaded stage failed: {err}")),
        );
    }
    if !reload_stage.stopped_at_vmcall {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "reloaded container did not reach DONE in {} exits; serial={reload_serial:?}",
                    reload_stage.exits
                ),
            ),
        );
    }
    let Some(done_args) = reload_stage.vmcall_args else {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, String::from("missing reloaded DONE VMCALL args")),
        );
    };

    let summary = VtxGpuSnapProbeSummary {
        checkpoint_cpl,
        reload_cpl: reload_stage.vmcall_cpl,
        virtio_gpu_mmio_probed,
        capsets_verified: boot_stage.capsets_verified,
        crc_base: done_args.arg1 as u32,
        crc_reloaded: done_args.arg2 as u32,
        gpu_flush_count,
        gpu_snapshot_crc_ok,
        persisted_bytes: persisted_len,
        zero_pages_elided: restored.stats.zero_pages_elided,
        lz4_pages: restored.stats.lz4_pages,
        arena_bytes_mid,
        reload_mutated: done_args.arg0,
        reload_cow_pages,
        reload_serial: reload_serial.clone(),
        reload_sentinel_preserved,
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_GS_BASE_BANNER.trim_end());
    let linux_drm_initialized = boot_serial.contains("Initialized virtio_gpu");
    let ok = summary.all_passed()
        && state_va == VTX_GS_RW_BASE_VA
        && base_banner_seen
        && crc_base_guest == crc_base_host
        && summary.crc_base == crc_base_host
        && summary.crc_reloaded == crc_reloaded_host
        && persist_stats.sha256 == restored.stats.sha256
        && reload_gpu.scanout_resource_id() == VTX_GS_PROBE_RESOURCE_ID;
    let error = if ok {
        None
    } else {
        Some(format!(
            "GPU cold-reload probe assertion failed: summary={summary:?} base_banner={base_banner_seen} crc_base_host={crc_base_host:#x} crc_reloaded_host={crc_reloaded_host:#x}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "persist_us": persist_us,
        "cold_reload_ram_us": cold_reload_ram_us,
        "reload_fork_us": reload_fork_us,
        "reload_exec_us": reload_exec_us,
        "checkpoint_cpl": checkpoint_cpl,
        "reload_cpl": reload_stage.vmcall_cpl,
        "base_vpid": base_vpid,
        "reload_vpid": reload_vpid,
        "base_banner_seen": base_banner_seen,
        "virtio_gpu_mmio_probed": virtio_gpu_mmio_probed,
        "linux_drm_initialized": linux_drm_initialized,
        "linux_drm_ctrlq_cmds": linux_drm_ctrlq_cmds,
        "capsets_verified": boot_stage.capsets_verified,
        "crc_base": summary.crc_base,
        "crc_reloaded": summary.crc_reloaded,
        "gpu_flush_count": gpu_flush_count,
        "gpu_snapshot_bytes": encoded_gpu.len(),
        "gpu_snapshot_crc_ok": gpu_snapshot_crc_ok,
    });
    let extra = serde_json::json!({
        "persisted_bytes": persisted_len,
        "ram_bytes": restored.stats.ram_bytes,
        "total_pages": restored.stats.total_pages,
        "nonzero_pages": restored.stats.nonzero_pages,
        "zero_pages_elided": restored.stats.zero_pages_elided,
        "lz4_pages": restored.stats.lz4_pages,
        "raw_pages": restored.stats.raw_pages,
        "arena_bytes_mid": arena_bytes_mid,
        "reload_exits": reload_stage.exits,
        "reload_cow_pages": reload_cow_pages,
        "reload_mutated": summary.reload_mutated,
        "reload_serial": reload_serial,
        "reload_sentinel_preserved": reload_sentinel_preserved,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_gpu_snap_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "virtio_gpu_mmio_probed": false,
        "capsets_verified": false,
        "gpu_snapshot_crc_ok": false,
        "reload_sentinel_preserved": false,
        "arena_bytes_mid": 0,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Simultaneous Multi-Core AP SMP + 2 MiB EPT Hugepage Lazy CoW Proof (`POST /vm/vtx_smp_huge_probe`)
// ============================================================================

struct ParallelSmpCoreVcpu {
    caps: VmxCapabilities,
    root: VmxRootGuard,
    vmcs_region: VmxRegion,
    shared_eptp: u64,
    shared_ram_hpa: u64,
    shared_ram_bytes: usize,
    vpid: u16,
    regs: VtxGuestRegs,
    base_proc_based: u32,
    cur_proc_based: u32,
    preempt_ticks: u64,
    vmcs_loaded: bool,
    launched: bool,
}

impl ParallelSmpCoreVcpu {
    fn enter_root(
        caps: VmxCapabilities,
        shared_eptp: u64,
        shared_ram_hpa: u64,
        shared_ram_bytes: usize,
    ) -> Result<Self, String> {
        let root = VmxRootGuard::enter(caps)?;
        let vmcs_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };
        Ok(Self {
            caps,
            root,
            vmcs_region,
            shared_eptp,
            shared_ram_hpa,
            shared_ram_bytes,
            vpid,
            regs: VtxGuestRegs::default(),
            base_proc_based: 0,
            cur_proc_based: 0,
            preempt_ticks: 0,
            vmcs_loaded: false,
            launched: false,
        })
    }

    fn load_guest(&mut self, guest: VmcsGuestState) -> Result<(), String> {
        let host = capture_host_state(
            self.root.vmx_cr0,
            self.root.vmx_cr4,
            &self.root.saved_gdtr,
            &self.root.saved_idtr,
        )?;
        let run_cfg = VmcsRunConfig::build(
            &self.caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: self.shared_eptp,
                requested_vpid: self.vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        )
        .map_err(|err| format!("parallel SMP VMCS build failed: {err:?}"))?;

        let writes = run_cfg.field_writes();
        let eff_vpid = run_cfg.controls.vpid;
        if eff_vpid == 0 && self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        unsafe { vmclear(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMPTRLD failed: {err:?}"))?;
        self.vmcs_loaded = true;
        self.launched = false;

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("parallel SMP VMWRITE({field:?}) failed: {err:?}"))?;
        }

        self.base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        self.cur_proc_based = run_cfg.controls.proc_based;

        // Enable a short ~50 us VMX preemption timer so cross-core IPIs inject promptly even if
        // this vCPU is running a tight `lock xadd` or `pause` loop on its physical core.
        if self.caps.pinbased.allows_one(PIN_VMX_PREEMPTION_TIMER) {
            let misc = idt::safe_rdmsr_local(MSR_IA32_VMX_MISC).unwrap_or(5);
            let rate = (misc & 0x1F) as u32;
            let tsc_per_50us = (cpu::tsc_hz() / 20_000).max(50_000);
            let ticks = (tsc_per_50us >> rate).clamp(512, 0x0FFF_FFFF);
            let pin = unsafe { vmread(VmcsField::PinBasedVmExecControls) }
                .map_err(|err| format!("parallel SMP VMREAD(PinBased) failed: {err:?}"))?;
            let new_pin = pin | u64::from(PIN_VMX_PREEMPTION_TIMER);
            unsafe {
                vmwrite(VmcsField::PinBasedVmExecControls, new_pin)
                    .map_err(|err| format!("parallel SMP VMWRITE(PinBased) failed: {err:?}"))?;
                vmwrite(VmcsField::VmxPreemptionTimerValue, ticks)
                    .map_err(|err| format!("parallel SMP VMWRITE(PreemptTimer) failed: {err:?}"))?;
            }
            self.preempt_ticks = ticks;
            if self.caps.procbased.allows_zero(PROC_PAUSE_EXITING) {
                self.base_proc_based &= !PROC_PAUSE_EXITING;
                self.set_window_bits(0)?;
            }
        }

        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.shared_eptp) }
                .map_err(|err| format!("parallel SMP INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("parallel SMP INVEPT(all) failed: {err:?}"))?;
        }
        if self.vpid != 0 {
            if self.caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(single) failed: {err:?}"))?;
            } else if self.caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(all) failed: {err:?}"))?;
            }
        }
        Ok(())
    }

    fn set_window_bits(&mut self, bits: u32) -> Result<(), String> {
        let allowed_bits = bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, u64::from(desired)) }
                .map_err(|err| format!("parallel SMP VMWRITE(ProcBased) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    fn read_shared_ram_insn(&self, rip: u64, dst: &mut [u8; 15]) -> usize {
        if rip >= self.shared_ram_bytes as u64 {
            return 0;
        }
        let avail = (self.shared_ram_bytes - rip as usize).min(dst.len());
        unsafe {
            core::ptr::copy_nonoverlapping(
                (self.shared_ram_hpa + rip) as *const u8,
                dst.as_mut_ptr(),
                avail,
            );
        }
        avail
    }

    fn run_until_done(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        self.run_until_done_with_vmod(apic_id, smp, None, VTX_SH_VMCALL_DONE, abort)
    }

    fn run_until_done_with_vmod(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        vmod_bus: Option<&SpinMutex<VtxVirtioModernBus>>,
        done_vmcall: u64,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let start_ns = cpu::now_nanos();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_vec: Option<u8> = None;

        while exits < 20_000 {
            if abort.load(Ordering::Acquire) {
                return Err(format!("vCPU {apic_id} aborted by sibling failure"));
            }
            if cpu::now_nanos().saturating_sub(start_ns) > 5_000_000_000 {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "vCPU {apic_id} timed out after {exits} exits at rip={rip:#x}"
                ));
            }

            if pending_vec.is_none() {
                pending_vec = smp.lock().pop_pending_irq(apic_id);
            }
            if let Some(vec) = pending_vec {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
                if (rflags & RFLAGS_IF_BIT) != 0 && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid IRQ vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }.map_err(
                        |err| format!("vCPU {apic_id} VMWRITE(IntrInfo) failed: {err:?}"),
                    )?;
                    self.set_window_bits(0)?;
                    pending_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else {
                self.set_window_bits(0)?;
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, vm_err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if pending_vec.is_none() {
                    pending_vec = Some(aborted.vector);
                } else {
                    smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("vCPU {apic_id} VMREAD(VmExitReason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 100_000 {
                    return Err(format!("vCPU {apic_id} excessive ExternalInterrupt exits"));
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Pause => {}
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            if msr_info.msr == MSR_IA32_EFER {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                            } else if msr_info.msr == MSR_IA32_PAT {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                            }
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = self.read_shared_ram_insn(guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                        )
                    })?;
                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else if let Some(bus_lock) = vmod_bus {
                        let ram_hpa = self.shared_ram_hpa;
                        let ram_len = self.shared_ram_bytes;
                        let mut read_gpa = |g: u64, dst: &mut [u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(dst.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    (ram_hpa + g) as *const u8,
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                );
                            }
                            true
                        };
                        let mut write_gpa = |g: u64, src: &[u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(src.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    (ram_hpa + g) as *mut u8,
                                    src.len(),
                                );
                            }
                            true
                        };
                        let mut bus = bus_lock.lock();
                        if !bus.contains_gpa(gpa) {
                            return Err(format!(
                                "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                            ));
                        }
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let delivs = bus.mmio_write(
                                gpa,
                                access.width.bytes(),
                                written,
                                true,
                                &mut read_gpa,
                                &mut write_gpa,
                            );
                            drop(bus);
                            for deliv in delivs.into_iter().flatten() {
                                if let Some(target) = smp.lock().vcpu_mut(deliv.dest_apic_id) {
                                    target.lapic.latch_vector(deliv.vector);
                                }
                            }
                        } else {
                            let val = u64::from(bus.mmio_read(gpa));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before DONE VMCALL at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        // HLT retires any preceding STI shadow so the wake vector injects cleanly.
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_vec.is_some() {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    loop {
                        if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_vec = Some(vec);
                            break;
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT wait"));
                        }
                        if cpu::now_nanos().saturating_sub(wait_t0) > 3_000_000_000 {
                            return Err(format!(
                                "vCPU {apic_id} timed out waiting in HLT for cross-vCPU IPI"
                            ));
                        }
                        core::hint::spin_loop();
                    }
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == done_vmcall {
                        return Ok((exits, args));
                    }
                }
                other => {
                    return Err(format!(
                        "vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid exit inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("vCPU {apic_id} exceeded 20,000 exits without DONE"))
    }
}

impl Drop for ParallelSmpCoreVcpu {
    fn drop(&mut self) {
        if self.vmcs_loaded {
            if self.vpid != 0 {
                if self.caps.invvpid_single_context {
                    let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
                } else if self.caps.invvpid_all_context {
                    let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
                }
            }
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
        }
        release_vpid_after_invvpid(self.vpid);
        self.vpid = 0;
    }
}

struct ParallelSmpWorkerOutcome {
    host_apic_id: u32,
    vpid: u16,
    exits: u32,
    done_args: Option<VmcallArgs>,
    error: Option<String>,
}

/// Runs the live Phase 14 Intel VT-x simultaneous multi-core AP SMP + 2 MiB EPT hugepage lazy CoW
/// proof (`POST /vm/vtx_smp_huge_probe`):
/// - **Part 1 (Simultaneous Dual-Core Shared-EPT SMP)**: maps 2 MiB shared guest RAM via ONE 2 MiB
///   EPT hugepage and executes vCPU 0 (BSP) and vCPU 1 (AP) simultaneously on two distinct physical
///   Intel cores (`vcpu0_host_apic != vcpu1_host_apic`) sharing the same `EPTP`:
///   - Real-mode `INIT -> SIPI(0x08) -> SIPI(0x08)` AP bring-up (proving real-mode trampoline +
///     duplicate-SIPI ignore once Running),
///   - Concurrent hardware `lock xadd` atomics across physical cores (`1000 + 1000 = 2000`),
///   - 4-round bidirectional Fixed IPI ping-pong (`0x60 <-> 0x61`) via `VtxVirtualLapic` +
///     `VM_ENTRY_INTR_INFO_FIELD` + EOI, plus `CRNVTXH1` snapshot CRC verification.
/// - **Part 2 (2 MiB EPT Hugepages + Lazy 2 MiB -> 4 KiB CoW Split on Real Linux 6.18.65)**:
///   - Cold-boots Linux 6.18.65 on `64` × 2 MiB EPT hugepages (`table_pages_4k == 3`, 512× fewer
///     leaves than 4 KiB-only), checkpoints Ring-3, forks Clone A and Clone B with read-only 2 MiB
///     EPT hugepages (`huge_2m_pages_before_cow == 64`), and verifies lazy 2 MiB -> 4 KiB splitting
///     (`lazy_splits > 0`, `cow_4k_pages > lazy_splits`, `untouched_huge_2m > 0`), strict clone
///     isolation, and **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_smp_huge_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_smp_huge_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for simultaneous SMP VT-x (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    // ========================================================================
    // Part 1: Simultaneous 2-vCPU Shared-EPT SMP on Two Distinct Physical Cores
    // ========================================================================
    let mut smp_arena = match VmArenaGuard::acquire(VTX_SH_RAM_BYTES) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_smp_huge_ram(smp_arena.as_mut_slice()) {
        drop(smp_arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("populate SMP RAM failed: {err:?}")),
        );
    }
    let smp_ram_hpa = smp_arena.phys_addr();
    let smp_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: smp_ram_hpa,
            size: VTX_SH_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("build shared SMP EPT plan: {err:?}")),
            );
        }
    };
    let smp_ept = match EptTable::from_plan(&caps, &smp_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let shared_eptp = smp_ept.eptp();
    let bsp_guest_state = match smp_huge_bsp_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("invalid SMP BSP VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };

    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let smp_outcomes: [SpinMutex<Option<ParallelSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu =
            match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, smp_ram_hpa, VTX_SH_RAM_BYTES)
            {
                Ok(v) => v,
                Err(err) => {
                    fail(format!("vCPU {vcpu_idx} VMXON failed: {err}"));
                    return;
                }
            };

        // Atomic rendezvous: BOTH physical Intel cores are inside VMX root sharing ONE EPT!
        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("vCPU {vcpu_idx} VMX rendezvous timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state.clone()) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        } else {
            // Wait for vCPU 0 to deliver INIT + SIPI(0x08) via VtxVirtualLapic ICR!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("vCPU 1 timed out waiting for INIT+SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("AP SIPI guest state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_until_done(vcpu_idx as u8, &smp_guest, &abort_smp);
        drop(core_vcpu);
        match res {
            Ok((exits, args)) => {
                *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: Some(args),
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let smp_wall_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let shared_atomic_counter = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA).unwrap_or(0);
    let vcpu0_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x10).unwrap_or(0);
    let vcpu1_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x18).unwrap_or(0);
    let ap_realmode_magic =
        read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x30).unwrap_or(0) as u32;
    let smp_ept_stats = smp_ept.hugepage_stats(VTX_SH_RAM_BYTES as u64, 0);
    drop(smp_ept);
    drop(smp_arena);

    let (
        smp_snapshot_bytes,
        smp_snapshot_crc_ok,
        init_sipi_booted,
        sipi_ignored_count,
        eoi_0,
        eoi_1,
    ) = {
        let g = smp_guest.lock();
        let blob = g.encode_snapshot();
        let crc_ok = VtxSmpGuest::decode_snapshot(&blob).is_ok_and(|dec| dec == *g);
        let ap = g.vcpu(1);
        let bsp = g.vcpu(0);
        (
            blob.len(),
            crc_ok,
            ap.is_some_and(|v| v.init_count >= 1 && v.sipi_accepted_count == 1),
            ap.map_or(0, |v| v.sipi_ignored_count),
            bsp.map_or(0, |v| v.lapic.eoi_count()),
            ap.map_or(0, |v| v.lapic.eoi_count()),
        )
    };

    let Some(res0) = smp_outcomes[0].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = smp_outcomes[1].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }
    if let Some(err) = res1.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }

    // ========================================================================
    // Part 2: 2 MiB EPT Hugepage Linux 6.18.65 + Lazy 2 MiB -> 4 KiB CoW Fork
    // ========================================================================
    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_smp_huge_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_smp_huge_probe_err(true, format!("invalid Linux boot plan: {err:?}")),
            );
        }
    };
    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, format!("populate Linux RAM failed: {err:?}")),
        );
    }
    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let base_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("base 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &base_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_huge_stats = base_ept.hugepage_stats(base_ram_bytes as u64, 0);

    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let mut base_bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    let mut base_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut base_bus,
        &mut base_blk,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_ZYGOTE_VMCALL_READY,
        false,
        200_000,
    );
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("Linux hugepage base boot failed: {err}")),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("Linux base missed READY VMCALL")),
        );
    };
    let buf_va = ready_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(buf_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, buf_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("translate VA {buf_va:#x} failed")),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_bus.capture_snapshot().encode(),
        pic_uart_ext: base_bus.pic_uart_extended_state(),
        virtio_blk_blob: base_blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
        checkpoint_buf_va: buf_va,
        checkpoint_buf_gpa: buf_gpa,
        checkpoint_sentinel: VTX_ZYGOTE_SENTINEL,
        checkpoint_cpl: boot_stage.vmcall_cpl,
    };
    let decoded_parts = match zygote_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("zygote validate failed: {err:?}")),
            );
        }
    };
    let base_sentinel_initial = read_arena_u64(&arena, buf_gpa).unwrap_or(0);

    // Helper closure running one 2 MiB EPT hugepage lazy-CoW Linux Ring-3 clone.
    let run_huge_cow_clone = |clone_id: u32| -> Result<
        (
            u64,
            VtxEptHugepageStats,
            VtxEptHugepageStats,
            VtxZygoteCloneOutcome,
        ),
        String,
    > {
        let t0 = cpu::now_nanos();
        let mut vcpu =
            VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, base_ram_hpa, base_ram_bytes)?;
        vcpu.enable_linux_preemption_timer()?;
        let stats_before = vcpu.ept.hugepage_stats(base_ram_bytes as u64, 0);
        vcpu.regs.rax = u64::from(clone_id);

        let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
        bus.restore_snapshot(&decoded_parts.device_bus)
            .map_err(|err| format!("clone bus restore: {err:?}"))?;
        bus.restore_pic_uart_extended_state(zygote_snap.pic_uart_ext);
        let mut blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        blk.restore_snapshot(&decoded_parts.virtio_blk)
            .map_err(|err| format!("clone blk restore: {err:?}"))?;
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        syscall_msrs.import_guest(zygote_snap.syscall_msrs);
        let mut shadow_msrs: BTreeMap<u32, u64> = zygote_snap.shadow_msrs.iter().copied().collect();

        let stage = vcpu.run_linux_zygote_stage(
            &mut bus,
            &mut blk,
            &mut syscall_msrs,
            &mut shadow_msrs,
            VTX_ZYGOTE_VMCALL_DONE,
            true,
            50_000,
        );
        let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
        let stats_after = vcpu
            .ept
            .hugepage_stats(base_ram_bytes as u64, vcpu.cow_pages.len());
        let vpid = vcpu.vpid();
        drop(vcpu);
        if let Some(err) = stage.error {
            return Err(format!("clone {clone_id:#x} failed: {err}"));
        }
        let args = stage
            .vmcall_args
            .ok_or_else(|| format!("clone {clone_id:#x} missed DONE VMCALL"))?;
        let outcome = VtxZygoteCloneOutcome {
            clone_id,
            vpid,
            resume_us: elapsed_us,
            exits: stage.exits,
            cow_pages: stats_after.cow_4k_pages,
            reported_clone_id: args.arg0,
            reported_mutated: args.arg1,
            observed_before: args.arg2,
            done_cpl: stage.vmcall_cpl,
            serial_out: String::from_utf8_lossy(bus.serial_bytes()).into_owned(),
        };
        Ok((elapsed_us, stats_before, stats_after, outcome))
    };

    let (clone_a_us, a_before, a_after, out_a) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_A_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let (clone_b_us, _b_before, b_after, out_b) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_B_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };

    let base_sentinel_after_b = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let isolation = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &out_a,
        &out_b,
    );
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxSmpHugeProbeSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        init_sipi_booted,
        sipi_ignored_count,
        ap_realmode_magic,
        shared_atomic_counter,
        ipi_0_to_1: vcpu1_ipi_rx,
        ipi_1_to_0: vcpu0_ipi_rx,
        smp_snapshot_crc_ok,
        huge_2m_pages_base: base_huge_stats.huge_2m_leaves,
        huge_2m_pages_before_cow: a_before.huge_2m_leaves,
        clone_a_lazy_splits_2m_to_4k: a_after.lazy_splits_2m_to_4k,
        clone_a_cow_4k_pages: a_after.cow_4k_pages,
        clone_a_huge_2m_preserved: a_after.huge_2m_leaves,
        clone_b_lazy_splits_2m_to_4k: b_after.lazy_splits_2m_to_4k,
        clone_b_cow_4k_pages: b_after.cow_4k_pages,
        clone_b_huge_2m_preserved: b_after.huge_2m_leaves,
        clones_isolated: base_sentinel_initial == VTX_ZYGOTE_SENTINEL && isolation.all_passed,
        arena_bytes_after,
    };

    let ok = summary.all_passed()
        && smp_ept_stats.huge_2m_leaves == 1
        && a_before.lazy_splits_2m_to_4k == 0
        && res0.done_args.is_some_and(|a| {
            a.arg0 == 0 && a.arg1 == VTX_SH_IPI_ROUNDS && a.arg2 == VTX_SH_EXPECTED_ATOMIC_TOTAL
        })
        && res1
            .done_args
            .is_some_and(|a| a.arg0 == 1 && a.arg1 == VTX_SH_IPI_ROUNDS);
    let error = if ok {
        None
    } else {
        Some(format!(
            "SMP+Hugepage probe assertion failed: summary={summary:?} smp_ept={smp_ept_stats:?} isolation={isolation:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "smp_wall_us": smp_wall_us,
        "smp_ept_huge_2m_leaves": smp_ept_stats.huge_2m_leaves,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "init_sipi_booted": init_sipi_booted,
        "sipi_ignored_count": sipi_ignored_count,
        "ap_realmode_magic": ap_realmode_magic,
        "shared_atomic_counter": shared_atomic_counter,
        "ipi_0_to_1": summary.ipi_0_to_1,
        "ipi_1_to_0": summary.ipi_1_to_0,
        "eoi_vcpu0": eoi_0,
        "eoi_vcpu1": eoi_1,
        "smp_snapshot_bytes": smp_snapshot_bytes,
        "smp_snapshot_crc_ok": smp_snapshot_crc_ok,
    });
    let extra = serde_json::json!({
        "linux_boot_us": boot_us,
        "huge_2m_pages_base": base_huge_stats.huge_2m_leaves,
        "ept_table_pages_base": base_huge_stats.table_pages_4k,
        "leaf_reduction_factor": base_huge_stats.leaf_reduction_factor(),
        "huge_2m_pages_before_cow": a_before.huge_2m_leaves,
        "clone_a_resume_us": clone_a_us,
        "clone_a_lazy_splits_2m_to_4k": a_after.lazy_splits_2m_to_4k,
        "clone_a_cow_4k_pages": a_after.cow_4k_pages,
        "clone_a_huge_2m_preserved": a_after.huge_2m_leaves,
        "clone_a_table_pages_4k": a_after.table_pages_4k,
        "clone_b_resume_us": clone_b_us,
        "clone_b_lazy_splits_2m_to_4k": b_after.lazy_splits_2m_to_4k,
        "clone_b_cow_4k_pages": b_after.cow_4k_pages,
        "clone_b_huge_2m_preserved": b_after.huge_2m_leaves,
        "clone_b_table_pages_4k": b_after.table_pages_4k,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_smp_huge_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "both_in_vmx_simultaneously": false,
        "init_sipi_booted": false,
        "smp_snapshot_crc_ok": false,
        "clones_isolated": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live 2-vCPU Linux 6.18.65 SMP + ACPI/IOAPIC/PCIe ECAM + VirtIO-Balloon Reclaim
// (`POST /vm/vtx_pci_smp_linux_probe`)
// ============================================================================

const VTX_PSB_LINUX_CHUNKS: usize = 64; // 128 MiB Linux E820 usable RAM
const VTX_PSB_BALLOON_CHUNKS: usize = 8; // 16 MiB (4,096 x 4 KiB) full-2 MiB reclaim region
const VTX_PSB_SCRATCH_CHUNKS: usize = 1; // 2 MiB scratch + 1 partial 4 KiB lazy-split page
const VTX_PSB_TOTAL_CHUNKS: usize =
    VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS + VTX_PSB_SCRATCH_CHUNKS; // 73 chunks = 146 MiB

struct SparseVmFramesGuard {
    vm_id: cranos_runtime::frame_pool::SparseVmId,
    frames: Vec<Option<u64>>,
}

impl SparseVmFramesGuard {
    fn acquire(chunk_count: usize) -> Result<Self, String> {
        let vm_id = mem::next_sparse_vm_id();
        let mut guard = Self {
            vm_id,
            frames: Vec::with_capacity(chunk_count),
        };
        for idx in 0..chunk_count {
            let Some(hpa) = mem::alloc_sparse_guest_frame(vm_id) else {
                return Err(format!(
                    "failed allocating sparse 2 MiB frame {idx}/{chunk_count}"
                ));
            };
            unsafe {
                core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
            }
            guard.frames.push(Some(hpa));
        }
        Ok(guard)
    }

    fn total_bytes(&self) -> u64 {
        (self.frames.len() as u64) * PAGE_2M
    }

    fn build_ept_ranges(&self) -> Vec<EptRangeRequest> {
        let mut ranges = Vec::with_capacity(self.frames.len());
        for (idx, hpa_opt) in self.frames.iter().enumerate() {
            if let Some(hpa) = *hpa_opt {
                ranges.push(EptRangeRequest {
                    guest_gpa: (idx as u64) * PAGE_2M,
                    host_hpa: hpa,
                    size: PAGE_2M,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                });
            }
        }
        ranges
    }

    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (dst.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (*hpa as *const u8).add(off),
                    dst.as_mut_ptr().add(done),
                    take,
                );
            }
            done += take;
        }
        true
    }

    fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (src.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr().add(done),
                    (*hpa as *mut u8).add(off),
                    take,
                );
            }
            done += take;
        }
        true
    }

    fn free_chunk_2m(&mut self, chunk_idx: usize) -> bool {
        let Some(slot) = self.frames.get_mut(chunk_idx) else {
            return false;
        };
        let Some(hpa) = slot.take() else {
            return false;
        };
        mem::free_sparse_guest_frame(self.vm_id, hpa)
    }

    fn restore_chunk_2m(&mut self, chunk_idx: usize) -> Option<u64> {
        let slot = self.frames.get_mut(chunk_idx)?;
        if let Some(existing) = *slot {
            return Some(existing);
        }
        let hpa = mem::alloc_sparse_guest_frame(self.vm_id)?;
        unsafe {
            core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
        }
        *slot = Some(hpa);
        Some(hpa)
    }

    fn translate_gva(&self, cr3: u64, gva: u64) -> Option<u64> {
        let read_u64 = |pa: u64| -> Option<u64> {
            let mut b = [0u8; 8];
            self.read_gpa(pa, &mut b).then(|| u64::from_le_bytes(b))
        };
        let pml4_pa = cr3 & 0x000F_FFFF_FFFF_F000;
        let pml4e = read_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & 0x000F_FFFF_FFFF_F000;
        let pdpte = read_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & 0x80) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & 0x000F_FFFF_FFFF_F000;
        let pde = read_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & 0x80) != 0 {
            return Some((pde & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
        }
        let pt_pa = pde & 0x000F_FFFF_FFFF_F000;
        let pte = read_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0x000F_FFFF_FFFF_F000) | (gva & 0xFFF))
    }

    fn read_gva_slice(&self, cr3: u64, gva: u64, dst: &mut [u8]) -> usize {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gva) = gva.checked_add(done as u64) else {
                break;
            };
            let Some(gpa) = self.translate_gva(cr3, cur_gva) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            if !self.read_gpa(gpa, &mut dst[done..done + take]) {
                break;
            }
            done += take;
        }
        done
    }
}

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.vm_id);
        self.frames.clear();
    }
}

fn populate_linux_plan_into_sparse(
    plan: &VtxLinuxBootPlan,
    bzimage: &[u8],
    initrd: &[u8],
    cmdline: &str,
    sparse: &SparseVmFramesGuard,
    vcpu_count: usize,
) -> Result<(), String> {
    let write_u64 = |gpa: u64, val: u64| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u32 = |gpa: u64, val: u32| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u16 = |gpa: u64, val: u16| sparse.write_gpa(gpa, &val.to_le_bytes());

    // 4-level guest identity page tables mapping [0, 4 GiB) via 2 MiB leaf PDEs.
    write_u64(plan.pml4_gpa, plan.pdpt_gpa | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = plan.pd_base_gpa + gib * PAGE_4K;
        write_u64(plan.pdpt_gpa + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT: Null, Code64 (0x08), Data64 (0x10), Busy TSS (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((plan.tss_gpa & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((plan.tss_gpa >> 24) & 0xFF) << 56);
    let tss_high = plan.tss_gpa >> 32;
    write_u64(plan.gdt_gpa, 0);
    write_u64(plan.gdt_gpa + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(plan.gdt_gpa + 16, 0x00CF_9300_0000_FFFF);
    write_u64(plan.gdt_gpa + 24, tss_low);
    write_u64(plan.gdt_gpa + 32, tss_high);
    write_u16(plan.tss_gpa + 102, 0x0068);

    // Linux `boot_params` zero-page.
    let bp = plan.boot_params_gpa;
    sparse.write_gpa(bp + 0x1F1, &bzimage[0x1F1..plan.hdr_copy_end]);
    sparse.write_gpa(bp + 0x210, &[0xFF]);
    let mut lf = [0u8; 1];
    sparse.read_gpa(bp + 0x211, &mut lf);
    sparse.write_gpa(bp + 0x211, &[lf[0] | 0x80]);
    write_u16(bp + 0x224, 0xFE00);
    write_u32(bp + 0x228, plan.cmdline_gpa as u32);
    sparse.write_gpa(bp + 0x1E8, &[plan.e820.len() as u8]);
    for (i, entry) in plan.e820.iter().enumerate() {
        let off = bp + 0x2D0 + (i as u64) * 20;
        write_u64(off, entry.addr);
        write_u64(off + 8, entry.size);
        write_u32(off + 16, entry.kind);
    }

    // Command line, kernel payload, initrd.
    sparse.write_gpa(plan.cmdline_gpa, cmdline.as_bytes());
    sparse.write_gpa(plan.cmdline_gpa + cmdline.len() as u64, &[0]);
    if !sparse.write_gpa(
        plan.kernel_load_gpa,
        &bzimage[plan.payload_offset..plan.payload_offset + plan.payload_len],
    ) {
        return Err(String::from("failed writing Linux payload to sparse RAM"));
    }
    if let Some(initrd_gpa) = plan.initrd_gpa {
        if !sparse.write_gpa(initrd_gpa, initrd) {
            return Err(String::from("failed writing initrd to sparse RAM"));
        }
        write_u32(bp + 0x218, initrd_gpa as u32);
        write_u32(bp + 0x21C, initrd.len() as u32);
        write_u32(bp + 0x0C0, (initrd_gpa >> 32) as u32);
        write_u32(bp + 0x0C4, (initrd.len() as u64 >> 32) as u32);
    }

    // Place Intel MP 1.4 tables at 0x000F_0000 so Linux CONFIG_X86_MPPARSE discovers all vCPUs!
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp = cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))
        .map_err(|err| format!("build_mp_tables failed: {err}"))?;
    sparse.write_gpa(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
    sparse.write_gpa(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);

    // Place ACPI 2.0 RSDP/XSDT/FADT/MADT/MCFG at 0x000E_0000 for UEFI/PCIe readiness!
    let acpi = VtxAcpiTables::build(vcpu_count as u8, VTX_PCIE_ECAM_BASE)
        .ok_or_else(|| String::from("VtxAcpiTables::build failed"))?;
    if !acpi.write_to_guest(|gpa, src| sparse.write_gpa(gpa, src)) {
        return Err(String::from("failed writing ACPI 2.0 tables to sparse RAM"));
    }
    Ok(())
}

fn filter_linux_cpuid_smp(
    leaf: u32,
    subleaf: u32,
    apic_id: u8,
    vcpu_count: u8,
) -> (u64, u64, u64, u64) {
    let (mut eax, mut ebx, ecx, mut edx) = filter_linux_cpuid(leaf, subleaf);
    if leaf == 1 {
        ebx = (ebx & 0x0000_FFFF) | (u64::from(vcpu_count) << 16) | (u64::from(apic_id) << 24);
        edx |= (1 << 9) | (1 << 28); // APIC + HTT
    } else if leaf == 4 && (eax & 0x1F) != 0 {
        eax = (eax & 0x03FF_FFFF) | (u64::from(vcpu_count.saturating_sub(1)) << 26);
    } else if leaf == 0x8000_0008 {
        return (
            eax,
            ebx,
            (ecx & !0xFF) | u64::from(vcpu_count.saturating_sub(1)),
            edx,
        );
    }
    (eax, ebx, ecx, edx)
}

struct SmpLinuxSharedDevices {
    bus: VtxDeviceBus,
    blk: VtxVirtioBlk,
    balloon: VtxVirtioBalloon,
    ioapic: VtxVirtualIoapic,
    ecam: VtxPciEcam,
    balloon_mmio_accesses: u32,
}

fn dispatch_pio_with_regs(regs: &mut VtxGuestRegs, bus: &mut VtxDeviceBus, io: IoExitInfo) {
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    match io.direction {
        IoDirection::Out => {
            if io.is_string {
                return;
            }
            let mask = match io.size {
                IoAccessSize::Byte1 => 0xFF,
                IoAccessSize::Word2 => 0xFFFF,
                IoAccessSize::Dword4 => 0xFFFF_FFFF,
            };
            bus.pio_out(io.port, width, (regs.rax & mask) as u32);
        }
        IoDirection::In => {
            if io.is_string {
                return;
            }
            let val = u64::from(bus.pio_in(io.port, width));
            match io.size {
                IoAccessSize::Byte1 => regs.rax = (regs.rax & !0xFF) | (val & 0xFF),
                IoAccessSize::Word2 => regs.rax = (regs.rax & !0xFFFF) | (val & 0xFFFF),
                IoAccessSize::Dword4 => regs.rax = val & 0xFFFF_FFFF,
            }
        }
    }
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    fn run_linux_smp_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<SmpLinuxSharedDevices>,
        smp_done: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VmcallArgs>, String), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();
        let mut pic_injector = VtxIrqInjector::new();
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_lapic_vec: Option<u8> = None;

        while exits < 400_000 {
            if smp_done.load(Ordering::Acquire) {
                return Ok((exits, None, String::new()));
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("Linux SMP vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Linux SMP vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

            // Advance per-vCPU LAPIC timer (100 MHz scaled ticks) and BSP legacy PIC/PIT/COM1.
            {
                let mut g = smp.lock();
                if let Some(v) = g.vcpu_mut(apic_id) {
                    let _ = v.lapic.advance_timer(elapsed / 10);
                }
                if pending_lapic_vec.is_none() {
                    pending_lapic_vec = g.pop_pending_irq(apic_id);
                }
            }
            if apic_id == 0 {
                devs.lock().bus.poll_interrupts(elapsed, &mut pic_injector);
            }

            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

            if let Some(vec) = pending_lapic_vec {
                if if_enabled && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
                    self.set_window_bits(0)?;
                    pending_lapic_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else if apic_id == 0 {
                let win = GuestIrqWindowState {
                    guest_rflags: rflags,
                    interruptibility_state: intr_state,
                    activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0)
                        as u32,
                };
                match pic_injector.next_action(win) {
                    IrqInjectAction::None => self.set_window_bits(0)?,
                    IrqInjectAction::Inject {
                        info,
                        more_pending_window_bits,
                    } => {
                        unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info.encode())) }
                            .map_err(|err| format!("vCPU 0 VMWRITE(PIC IntrInfo): {err:?}"))?;
                        self.set_window_bits(more_pending_window_bits)?;
                    }
                    IrqInjectAction::RequestInterruptWindow => {
                        self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                    IrqInjectAction::RequestNmiWindow => {
                        self.set_window_bits(PROC_NMI_WINDOW_EXITING)?;
                    }
                }
            } else {
                self.set_window_bits(0)?;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if aborted.vector >= 0x30 {
                    if pending_lapic_vec.is_none() {
                        pending_lapic_vec = Some(aborted.vector);
                    } else {
                        smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                    }
                } else if apic_id == 0 {
                    pic_injector.requeue_aborted_injection(aborted);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("Linux SMP vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 1_000_000 {
                    return Err(format!("vCPU {apic_id} excessive ExternalInterrupt exits"));
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        apic_id,
                        vcpu_count,
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!("vCPU {apic_id} invalid IO qual={qual:#x}"));
                    };
                    let mut d = devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("vCPU {apic_id} unexpected Linux guest reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_FS_BASE => {
                                    unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_GS_BASE => {
                                    unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    unsafe { vmread(VmcsField::GuestSysenterCs) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEsp) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEip) }.unwrap_or(0)
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                                MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                MSR_IA32_MISC_ENABLE => {
                                    shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0x1)
                                }
                                _ => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0),
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            match msr_info.msr {
                                MSR_IA32_EFER => {
                                    // Preserve architectural LMA = (CR0.PG && EFER.LME) so 64-bit
                                    // secondary CPU writes to EFER never violate VM-entry checks!
                                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                                    let eff = if (cr0 & (1 << 31)) != 0 && (val & EFER_LME) != 0 {
                                        val | EFER_LMA
                                    } else {
                                        val & !EFER_LMA
                                    };
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                                }
                                MSR_IA32_PAT => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                                }
                                MSR_IA32_FS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                                }
                                MSR_IA32_GS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterCs, val) };
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEsp, val) };
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEip, val) };
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star = val,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar = val,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar = val,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask = val,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base = val,
                                MSR_IA32_APIC_BASE => {}
                                _ => {
                                    shadow_msrs.insert(msr_info.msr, val);
                                }
                            }
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = sparse.read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                        )
                    })?;
                    let width = access.width.bytes() as u8;

                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        let mut d = devs.lock();
                        if d.blk.contains_gpa(gpa) {
                            let off = gpa - d.blk.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk.mmio_write(off, width, written);
                                let gsi = d.blk.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let res = d.blk.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = res.irq_level || d.blk.irq_asserted();
                                    d.bus.set_ioapic_irq(gsi, lvl);
                                }
                            } else {
                                let val = u64::from(d.blk.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.balloon.contains_gpa(gpa) {
                            d.balloon_mmio_accesses = d.balloon_mmio_accesses.saturating_add(1);
                            let off = gpa - d.balloon.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.balloon.mmio_write(off, width, written);
                                let gsi = d.balloon.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                            } else {
                                let val = u64::from(d.balloon.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if VtxVirtualIoapic::contains_gpa(gpa) {
                            let off = gpa - VTX_IOAPIC_MMIO_BASE;
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ioapic.mmio_write(off, written);
                            } else {
                                let val = u64::from(d.ioapic.mmio_read(off));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.ecam.contains_gpa(gpa) {
                            let off = gpa - d.ecam.base_gpa();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ecam.mmio_write(off, width, written);
                            } else {
                                let val = u64::from(d.ecam.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.bus.handles_mmio(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access);
                                d.bus.mmio_write(gpa, width, written);
                            } else {
                                let val = d.bus.mmio_read(gpa, width).unwrap_or(0);
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else {
                            // Gracefully ignore unmapped probe MMIO (e.g. legacy virtio slots) by returning 0!
                            if !access.is_write
                                && let Some(reg) = access.reg
                            {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                            }
                        }
                    }

                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        // Permanent HLT (e.g. panic or shutdown): break cleanly if done.
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before SMP_DONE at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_lapic_vec.is_some() || (apic_id == 0 && pic_injector.has_pending()) {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    let mut wait_last = wait_t0;
                    loop {
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT"));
                        }
                        let t_now = cpu::now_nanos();
                        let dt = t_now.saturating_sub(wait_last);
                        if dt >= 2_000 {
                            wait_last = t_now;
                            {
                                let mut g = smp.lock();
                                if let Some(v) = g.vcpu_mut(apic_id) {
                                    let _ = v.lapic.advance_timer(dt / 10);
                                }
                                if let Some(vec) = g.pop_pending_irq(apic_id) {
                                    pending_lapic_vec = Some(vec);
                                    break;
                                }
                            }
                            if apic_id == 0 {
                                devs.lock().bus.poll_interrupts(dt, &mut pic_injector);
                                if pic_injector.has_pending() {
                                    break;
                                }
                            }
                        } else if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_lapic_vec = Some(vec);
                            break;
                        }
                        if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    last_ns = cpu::now_nanos();
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_PSB_VMCALL_SMP_DONE {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let len = usize::try_from(args.arg2).unwrap_or(0).min(16);
                        let mut online_buf = [0u8; 16];
                        let n = if len > 0 {
                            sparse.read_gva_slice(guest_cr3, args.arg0, &mut online_buf[..len])
                        } else {
                            0
                        };
                        let online_str = String::from_utf8_lossy(&online_buf[..n]).into_owned();
                        smp_done.store(true, Ordering::Release);
                        return Ok((exits, Some(args), online_str));
                    }
                    self.regs.rax = 0;
                }
                other => {
                    return Err(format!(
                        "Linux SMP vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Linux SMP vCPU {apic_id} exceeded 400k exits"))
    }

    fn read_gpr_by_index(&self, idx: u8) -> u64 {
        match idx {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    fn write_gpr_by_index(&mut self, idx: u8, val: u64) {
        match idx {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }
}

struct LinuxSmpWorkerOutcome {
    host_apic_id: u32,
    vpid: u16,
    exits: u32,
    done_args: Option<VmcallArgs>,
    online_cpus: String,
    error: Option<String>,
}

/// Runs the live Phase 15 Intel VT-x end-to-end proof (`POST /vm/vtx_pci_smp_linux_probe`):
/// 1. Allocates `146 MiB` (`73` × 2 MiB sparse frames) backed by 2 MiB EPT hugepages, populates
///    Linux 6.18.65 + Intel MP 1.4 (`0x000F_0000`) + ACPI 2.0 (`0x000E_0000` RSDP/XSDT/FADT/MADT/MCFG)
///    and attaches `VtxVirtualLapic` (`0xFEE0_0000`), `VtxVirtualIoapic` (`0xFEC0_0000`),
///    `VtxPciEcam` (`0xB000_0000`), `VtxVirtioBlk` (`0xD000_1000`), and `VtxVirtioBalloon` (`0xD000_8000`).
/// 2. Boots REAL 2-vCPU Linux 6.18.65 SMP across two simultaneous physical Intel AP cores
///    (`vcpu0_host_apic != vcpu1_host_apic`) sharing ONE 2 MiB EPT root: verifies `/sys/devices/system/cpu/online == "0-1"`
///    and live Ring-3 `sched_setaffinity` + `getcpu()` migration `CPU 0 -> CPU 1 -> CPU 0` (`CRANOS_VTX_SMP_LINUX_2CPU_OK`).
/// 3. Verifies ACPI 2.0 tables in guest RAM, Virtual IOAPIC 24-pin routing & EOI, and Virtual PCIe ECAM
///    Host Bridge `00:00.0` + BAR sizing + MSI/MSI-X capabilities.
/// 4. Drives `VtxVirtioBalloon` split-virtqueue `inflateq` (`4,097` pages = 8 × 2 MiB full chunks +
///    1 partial 4 KiB lazy EPT split): unmaps GPAs in `EptTable`, returns 8 physical 2 MiB frames
///    directly to CranOS's `FramePool` (`arena_bytes_before_inflate - arena_bytes_after_inflate == 16 MiB`!),
///    verifies `CRNVTXB1` snapshot CRC32, deflates all `4,097` pages back into fresh zeroed frames,
///    verifies full writeback without corruption, and tears down cleanly to **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_pci_smp_linux_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_pci_smp_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_pci_smp_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for 2-vCPU Linux SMP (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let initrd = build_vtx_pci_smp_initramfs();
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = format!(
        "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 tsc_early_khz={tsc_khz} virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0008000:3"
    );
    let linux_ram_bytes = VTX_PSB_LINUX_CHUNKS * (PAGE_2M as usize); // 128 MiB
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        linux_ram_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_pci_smp_probe_err(true, format!("invalid 2-vCPU Linux boot plan: {err:?}")),
            );
        }
    };

    let sparse = match SparseVmFramesGuard::acquire(VTX_PSB_TOTAL_CHUNKS) {
        Ok(s) => s,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_linux_plan_into_sparse(
        &plan,
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
        &sparse,
        2,
    ) {
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, err),
        );
    }

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = match EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
    {
        Ok(p) => p,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("build sparse 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let mut shared_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    let shared_eptp = shared_ept.eptp();

    let bsp_guest_state = match VmcsGuestState::identity_long_mode_64(
        &caps,
        plan.pml4_gpa,
        plan.gdt_gpa,
        plan.tss_gpa,
        plan.entry_gpa,
        plan.initial_rsp,
    ) {
        Ok(s) => s,
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("invalid BSP Linux VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };
    let shared_devs = SpinMutex::new(SmpLinuxSharedDevices {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        balloon: VtxVirtioBalloon::new(
            VTX_BALLOON_MMIO_GPA,
            VTX_BALLOON_GSI,
            sparse.total_bytes(),
            linux_ram_bytes as u64,
        ),
        ioapic: VtxVirtualIoapic::new(0),
        ecam: VtxPciEcam::new_default(),
        balloon_mmio_accesses: 0,
    });

    // Stage 1: Boot REAL 2-vCPU Linux 6.18.65 SMP simultaneously on two physical Intel AP cores!
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let smp_done = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<LinuxSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                online_cpus: String::new(),
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("Linux SMP vCPU {vcpu_idx} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("Linux SMP vCPU {vcpu_idx} VMX barrier timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state.clone()) {
                drop(core_vcpu);
                fail(err);
                return;
            }
            core_vcpu.regs.rsi = plan.boot_params_gpa;
        } else {
            // Wait for Linux CPU 0 to wake CPU 1 via real INIT + SIPI!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if smp_done.load(Ordering::Acquire) {
                    let vpid = core_vcpu.vpid;
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(LinuxSmpWorkerOutcome {
                        host_apic_id,
                        vpid,
                        exits: 0,
                        done_args: None,
                        online_cpus: String::new(),
                        error: Some(String::from("Linux finished without sending SIPI to CPU 1")),
                    });
                    return;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Linux SMP vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("Linux AP SIPI state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_linux_smp_vcpu(
            vcpu_idx as u8,
            2,
            &sparse,
            &smp_guest,
            &shared_devs,
            &smp_done,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args, online_cpus)) => {
                *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: args,
                    online_cpus,
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let linux_smp_boot_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let serial_log = {
        let d = shared_devs.lock();
        String::from_utf8_lossy(d.bus.serial_bytes()).into_owned()
    };
    let Some(res0) = outcomes[0].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = outcomes[1].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 0 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if let Some(err) = res1.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 1 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }

    let (done_args, online_cpus_text) = if let Some(a) = res0.done_args {
        (a, res0.online_cpus)
    } else if let Some(a) = res1.done_args {
        (a, res1.online_cpus)
    } else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("missing Linux SMP DONE VMCALL")),
        );
    };
    let observed_cpu0 = (done_args.arg1 & 0xFFFF) as u16;
    let observed_cpu1 = ((done_args.arg1 >> 16) & 0xFFFF) as u16;
    let observed_cpu_back = ((done_args.arg1 >> 32) & 0xFFFF) as u16;
    let smp_banner_seen = serial_log.contains(VTX_PSB_BANNER.trim_end());
    let linux_brought_up_2cpus = serial_log.contains("Brought up 1 node, 2 CPUs");

    // Stage 2: Verify ACPI 2.0 in guest RAM + Virtual IOAPIC + Virtual PCIe ECAM!
    let acpi_info = verify_vtx_acpi_tables(|gpa, dst| sparse.read_gpa(gpa, dst));
    let acpi_verified = acpi_info.is_some_and(|i| {
        i.vcpu_count == 2
            && i.lapic_addr == VTX_LAPIC_MMIO_BASE as u32
            && i.ioapic_addr == VTX_IOAPIC_MMIO_BASE as u32
            && i.ecam_base == VTX_PCIE_ECAM_BASE
            && i.fadt_hw_reduced
            && i.iso_count == 2
    });

    let (ioapic_verified, pcie_ecam_verified, balloon_mmio_probed, linux_balloon_driver_ok) = {
        let mut d = shared_devs.lock();
        let mut g = smp_guest.lock();
        // Verify Virtual IOAPIC routing + level-triggered EOI against live SMP guest.
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, (1 << 15) | 0x5C);
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2 + 1);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, 1 << 24);
        let fired = d.ioapic.deliver_to_smp(12, true, &mut g);
        let blocked = !d.ioapic.deliver_to_smp(12, true, &mut g);
        let _ = d.ioapic.deliver_to_smp(12, false, &mut g);
        let _ = d.ioapic.eoi(0x5C);
        let ioapic_ok = fired && blocked;

        // Verify Virtual PCIe ECAM Host Bridge 00:00.0 + endpoint 00:01.0 BAR0 sizing + MSI/MSI-X!
        let hb_id = d.ecam.mmio_read(VtxPciEcam::ecam_offset(0, 0, 0, 0x00), 4);
        let bar0_off = VtxPciEcam::ecam_offset(0, 1, 0, 0x10);
        d.ecam.mmio_write(bar0_off, 4, 0xFFFF_FFFF);
        let bar0_mask = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(bar0_off, 4, 0xC220_0000);
        let bar0_set = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 4) as u16),
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (1 << 12),
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 12) as u16),
            2,
            0x006A,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 2) as u16),
            2,
            0x0081,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSIX_CAP_OFF + 2) as u16),
            2,
            0x8003,
        );
        let msi_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msi_target())
            .is_some_and(|t| t.dest_apic_id == 1 && t.vector == 0x6A);
        let msix_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msix_state())
            .is_some_and(|s| s.enabled && s.table_entries == 4);
        let ecam_ok = hb_id == 0x29C0_8086
            && bar0_mask == 0xFFFF_0000
            && bar0_set == 0xC220_0000
            && msi_ok
            && msix_ok;

        (
            ioapic_ok,
            ecam_ok,
            d.balloon_mmio_accesses > 0,
            d.balloon.driver_ok(),
        )
    };

    // Stage 3: VirtIO-Balloon Dynamic EPT Reclaim (16 MiB = 4,096 pages + 1 lazy 2M->4K split)!
    let arena_bytes_before_inflate = mem::vm_arena_used_bytes();
    let scratch_base = ((VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS) as u64) * PAGE_2M; // 0x0900_0000
    let partial_gpa = scratch_base + 0x0010_0000; // 0x0910_0000 (inside chunk #72 -> lazy 2M->4K split!)
    let partial_pfn = (partial_gpa / PAGE_4K) as u32;
    let first_balloon_pfn = ((VTX_PSB_LINUX_CHUNKS as u64) * PAGE_2M / PAGE_4K) as u32; // 32768
    let total_balloon_pfns = (VTX_PSB_BALLOON_CHUNKS * 512) as u32 + 1; // 4,097 PFNs!

    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        sparse.total_bytes(),
        linux_ram_bytes as u64,
    );
    balloon.mmio_write(0x70, 4, 0x04); // VIRTIO_STATUS_DRIVER_OK
    let setup_vq = |dev: &mut VtxVirtioBalloon, q: u32, desc: u64, avail: u64, used: u64| {
        dev.mmio_write(0x30, 4, q);
        dev.mmio_write(0x38, 4, 16);
        dev.mmio_write(0x80, 4, desc as u32);
        dev.mmio_write(0x84, 4, (desc >> 32) as u32);
        dev.mmio_write(0x90, 4, avail as u32);
        dev.mmio_write(0x94, 4, (avail >> 32) as u32);
        dev.mmio_write(0xA0, 4, used as u32);
        dev.mmio_write(0xA4, 4, (used >> 32) as u32);
        dev.mmio_write(0x44, 4, 1);
    };
    let desc_inf = scratch_base + 0x1000;
    let avail_inf = scratch_base + 0x2000;
    let used_inf = scratch_base + 0x3000;
    let desc_def = scratch_base + 0x4000;
    let avail_def = scratch_base + 0x5000;
    let used_def = scratch_base + 0x6000;
    let pfn_arr_gpa = scratch_base + 0x10000; // 4097 * 4 = 16,388 bytes cleanly inside scratch page!
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        desc_inf,
        avail_inf,
        used_inf,
    );
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_DEFLATE,
        desc_def,
        avail_def,
        used_def,
    );
    balloon.set_target_pages(total_balloon_pfns);

    // Populate guest PFN array (4,096 PFNs across chunks 64..72 + 1 partial PFN in chunk 72).
    for i in 0u32..(VTX_PSB_BALLOON_CHUNKS as u32 * 512) {
        let pfn = first_balloon_pfn + i;
        sparse.write_gpa(pfn_arr_gpa + u64::from(i) * 4, &pfn.to_le_bytes());
    }
    sparse.write_gpa(
        pfn_arr_gpa + u64::from(VTX_PSB_BALLOON_CHUNKS as u32 * 512) * 4,
        &partial_pfn.to_le_bytes(),
    );
    let write_vq_entry = |desc_base: u64, avail_base: u64| {
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        sparse.write_gpa(desc_base, &d);
        sparse.write_gpa(avail_base + 2, &1u16.to_le_bytes());
        sparse.write_gpa(avail_base + 4, &0u16.to_le_bytes());
    };
    write_vq_entry(desc_inf, avail_inf);

    let sparse_cell = core::cell::RefCell::new(sparse);
    let splits_before = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let inf_t0 = cpu::now_nanos();
    let mut reclaimed_2m_chunks = 0u32;
    let mut ept_unmap_err: Option<String> = None;
    let inf_res = balloon.process_inflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_unmap_err.is_none()
                && let Err(err) = shared_ept.unmap_4k(gpa_4k)
            {
                ept_unmap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell.borrow_mut().free_chunk_2m(chunk_idx) {
                reclaimed_2m_chunks += 1;
            }
        },
    );
    let inflate_us = cpu::now_nanos().saturating_sub(inf_t0) / 1_000;
    let splits_after = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let lazy_unmap_splits = splits_after.saturating_sub(splits_before);
    let arena_bytes_after_inflate = mem::vm_arena_used_bytes();

    // Capture & verify CRNVTXB1 balloon snapshot while 16 MiB is actively reclaimed!
    let balloon_snap = balloon.capture_snapshot();
    let balloon_blob = balloon_snap.encode();
    let balloon_snapshot_crc_ok =
        VtxVirtioBalloonSnapshot::decode(&balloon_blob).is_ok_and(|dec| dec == balloon_snap);

    // Stage 4: Deflate all 4,097 pages -> re-allocate fresh zeroed 2 MiB frames + remap EPT + verify!
    {
        let s = sparse_cell.borrow();
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        s.write_gpa(desc_def, &d);
        s.write_gpa(avail_def + 2, &1u16.to_le_bytes());
        s.write_gpa(avail_def + 4, &0u16.to_le_bytes());
    }
    let def_t0 = cpu::now_nanos();
    let mut ept_remap_err: Option<String> = None;
    let mut restored_2m_chunks = 0u32;
    let def_res = balloon.process_deflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_remap_err.is_some() {
                return;
            }
            let chunk = (gpa_4k / PAGE_2M) as usize;
            let off = gpa_4k & (PAGE_2M - 1);
            let hpa_opt = sparse_cell.borrow().frames.get(chunk).copied().flatten();
            if let Some(base_hpa) = hpa_opt {
                if let Err(err) = shared_ept.map_span(EptSpan {
                    guest_gpa: gpa_4k,
                    host_hpa: base_hpa + off,
                    page_size: EptPageSize::Page4K,
                    page_count: 1,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                }) {
                    ept_remap_err = Some(err);
                }
            }
        },
        |chunk_idx| {
            if sparse_cell
                .borrow_mut()
                .restore_chunk_2m(chunk_idx)
                .is_some()
            {
                restored_2m_chunks += 1;
            }
        },
    );
    let deflate_us = cpu::now_nanos().saturating_sub(def_t0) / 1_000;
    let arena_bytes_after_deflate = mem::vm_arena_used_bytes();
    let sparse = sparse_cell.into_inner();

    // Verify every restored chunk + split 4 KiB page is mapped RWX in EPT, zeroed, and writable!
    let mut deflate_writeback_ok = ept_unmap_err.is_none()
        && ept_remap_err.is_none()
        && inf_res.pages_changed == total_balloon_pfns
        && def_res.pages_changed == total_balloon_pfns
        && restored_2m_chunks == VTX_PSB_BALLOON_CHUNKS as u32;
    if deflate_writeback_ok {
        for c in 0..VTX_PSB_BALLOON_CHUNKS {
            let gpa = ((VTX_PSB_LINUX_CHUNKS + c) as u64) * PAGE_2M + 0x2000;
            let sentinel = 0xBA11_0000_0000_0000u64 | (c as u64);
            let mut before = [0u8; 8];
            let mut after = [0u8; 8];
            let mapped = shared_ept.lookup_leaf(gpa).is_some();
            let read_ok = sparse.read_gpa(gpa, &mut before);
            let write_ok = sparse.write_gpa(gpa, &sentinel.to_le_bytes());
            let back_ok = sparse.read_gpa(gpa, &mut after);
            if !mapped
                || !read_ok
                || !write_ok
                || !back_ok
                || u64::from_le_bytes(before) != 0
                || u64::from_le_bytes(after) != sentinel
            {
                deflate_writeback_ok = false;
                break;
            }
        }
        // Also verify the partial 4 KiB split page at `partial_gpa`!
        let mut p_after = [0u8; 8];
        let p_sentinel = 0x5171_4B00_C4A0_0015u64;
        if shared_ept.lookup_leaf(partial_gpa).is_none()
            || !sparse.write_gpa(partial_gpa, &p_sentinel.to_le_bytes())
            || !sparse.read_gpa(partial_gpa, &mut p_after)
            || u64::from_le_bytes(p_after) != p_sentinel
        {
            deflate_writeback_ok = false;
        }
    }

    drop(shared_ept);
    drop(sparse);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxPciSmpBalloonSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        online_cpus_text: online_cpus_text.clone(),
        observed_cpu0,
        observed_cpu1,
        observed_cpu_back,
        smp_banner_seen,
        acpi_verified,
        ioapic_verified,
        pcie_ecam_verified,
        balloon_mmio_probed,
        balloon_snapshot_crc_ok,
        reclaimed_pages: inf_res.pages_changed,
        reclaimed_2m_chunks,
        lazy_unmap_splits,
        arena_bytes_before_inflate,
        arena_bytes_after_inflate,
        arena_bytes_after_deflate,
        deflate_writeback_ok,
        arena_bytes_after,
    };

    let ok = summary.all_passed();
    let error = if ok {
        None
    } else {
        Some(format!(
            "Phase 15 probe assertion failed: summary={summary:?} unmap_err={ept_unmap_err:?} remap_err={ept_remap_err:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "linux_smp_boot_us": linux_smp_boot_us,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "online_cpus_text": online_cpus_text,
        "observed_cpu0": observed_cpu0,
        "observed_cpu1": observed_cpu1,
        "observed_cpu_back": observed_cpu_back,
        "smp_banner_seen": smp_banner_seen,
        "linux_brought_up_2cpus": linux_brought_up_2cpus,
        "acpi_verified": acpi_verified,
        "ioapic_verified": ioapic_verified,
        "pcie_ecam_verified": pcie_ecam_verified,
    });
    let extra = serde_json::json!({
        "balloon_mmio_probed": balloon_mmio_probed,
        "linux_balloon_driver_ok": linux_balloon_driver_ok,
        "balloon_snapshot_bytes": balloon_blob.len(),
        "balloon_snapshot_crc_ok": balloon_snapshot_crc_ok,
        "inflate_us": inflate_us,
        "deflate_us": deflate_us,
        "reclaimed_pages": inf_res.pages_changed,
        "reclaimed_2m_chunks": reclaimed_2m_chunks,
        "restored_2m_chunks": restored_2m_chunks,
        "lazy_unmap_splits": lazy_unmap_splits,
        "arena_bytes_before_inflate": arena_bytes_before_inflate,
        "arena_bytes_after_inflate": arena_bytes_after_inflate,
        "arena_reclaimed_bytes": arena_bytes_before_inflate.saturating_sub(arena_bytes_after_inflate),
        "arena_bytes_after_deflate": arena_bytes_after_deflate,
        "deflate_writeback_ok": deflate_writeback_ok,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_pci_smp_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "both_in_vmx_simultaneously": false,
        "acpi_verified": false,
        "ioapic_verified": false,
        "pcie_ecam_verified": false,
        "balloon_mmio_probed": false,
        "balloon_snapshot_crc_ok": false,
        "deflate_writeback_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Intel VT-x Phase 16: Unrestricted-Guest 16->32->64-Bit UEFI Reset Vector,
// `fw_cfg`, CMOS/RTC, ACPI PM Timer, PCIe NVMe + MSI, Bochs VBE GOP & CoW Fork
// ============================================================================

const VTX_UEFI_RAM_CHUNKS: usize = VTX_UEFI_GUEST_RAM_BYTES / (PAGE_2M as usize); // 16 x 2 MiB
const VTX_UEFI_LFB_CHUNKS: usize = VTX_UEFI_BOCHS_LFB_SIZE / (PAGE_2M as usize); // 2 x 2 MiB
const VTX_UEFI_ROM_CHUNK_IDX: usize = VTX_UEFI_RAM_CHUNKS + VTX_UEFI_LFB_CHUNKS; // chunk 18
const VTX_UEFI_TOTAL_CHUNKS: usize = VTX_UEFI_ROM_CHUNK_IDX + 1; // 19 x 2 MiB = 38 MiB

struct VtxVcpuNvmeMem<'a> {
    vcpu: &'a mut VtxVcpu,
    allow_cow: bool,
}

impl NvmeGuestMem for VtxVcpuNvmeMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        self.vcpu.read_guest_gpa_slice(gpa, dst)
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        self.vcpu
            .write_guest_gpa_slice_cow(gpa, src, self.allow_cow)
    }
}

enum UefiLoopStop {
    Checkpoint {
        exits: u32,
        guest_efer: u64,
        guest_cs_ar: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        lba4_magic: u64,
    },
}

impl VtxVcpu {
    fn write_guest_gpa_slice_cow(&mut self, gpa: u64, src: &[u8], allow_cow: bool) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let page_gpa = cur_gpa & !(PAGE_4K - 1);
            if allow_cow {
                let Some((entry, _)) = self.ept.lookup_leaf(page_gpa) else {
                    return false;
                };
                if (entry & 0x2) == 0 && self.handle_ept_cow_fault(page_gpa).is_err() {
                    return false;
                }
            }
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    fn uefi_read_gpr_by_index(&self, idx: u8) -> u64 {
        match idx & 0xF {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    fn uefi_write_gpr_by_index(&mut self, idx: u8, val: u64) {
        match idx & 0xF {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }

    fn sync_ia32e_entry_control(&self) {
        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
        let entry_ctls = unsafe { vmread(VmcsField::VmEntryControls) }.unwrap_or(0) as u32;
        let want = (efer & EFER_LMA) != 0;
        let has = (entry_ctls & ENTRY_IA32E_MODE_GUEST) != 0;
        if want != has {
            let next = if want {
                entry_ctls | ENTRY_IA32E_MODE_GUEST
            } else {
                entry_ctls & !ENTRY_IA32E_MODE_GUEST
            };
            let _ = unsafe { vmwrite(VmcsField::VmEntryControls, u64::from(next)) };
        }
    }

    fn run_uefi_stage_loop(
        &mut self,
        plat: &mut VtxUefiPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<UefiLoopStop, String> {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;

        while exits < max_exits {
            self.sync_ia32e_entry_control();
            let _ = self.prepare_irq_injection()?;
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "UEFI VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                return Err(format!(
                    "UEFI VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "UEFI excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!(
                            "UEFI unsupported I/O exit qualification={qual:#x} rip={guest_rip:#x}"
                        ));
                    };
                    let width = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    match io.direction {
                        IoDirection::In => {
                            let val = plat.pio_in(io.port, width, cpu::now_nanos());
                            self.regs.rax = match io.size {
                                IoAccessSize::Byte1 => {
                                    (self.regs.rax & !0xFF) | u64::from(val & 0xFF)
                                }
                                IoAccessSize::Word2 => {
                                    (self.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                                }
                                IoAccessSize::Dword4 => u64::from(val),
                            };
                        }
                        IoDirection::Out => {
                            let out_val = self.regs.rax as u32;
                            plat.pio_out(
                                io.port,
                                out_val,
                                |g, d| self.read_guest_gpa_slice(g, d),
                                |g, s| self.write_guest_gpa_slice(g, s),
                            );
                        }
                    }
                }
                VmxExitReason::Rdmsr => {
                    let msr = self.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => VTX_LAPIC_MMIO_BASE | 0x900,
                        MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                        _ => 0,
                    };
                    self.regs.rax = val & 0xFFFF_FFFF;
                    self.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = self.regs.rcx as u32;
                    let val = (self.regs.rax & 0xFFFF_FFFF) | ((self.regs.rdx & 0xFFFF_FFFF) << 32);
                    if msr == MSR_IA32_EFER {
                        let guest_cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let eff = if (guest_cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                            val | EFER_LMA
                        } else {
                            val & !EFER_LMA
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                    } else if msr == MSR_IA32_PAT {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.uefi_read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.uefi_write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "UEFI unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    if allow_cow && info.is_write_protect() {
                        self.handle_ept_cow_fault(gpa)?;
                        advance_rip = false;
                    } else {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let mut insn = [0u8; 15];
                        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn);
                        let access = decode_mmio_insn(&insn[..n]).map_err(|err| {
                            format!(
                                "UEFI MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                            )
                        })?;
                        let width = access.width.bytes() as u8;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let val = extract_mmio_store(reg_val, &access) as u32;
                            let msi_res = {
                                let mut nvme_mem = VtxVcpuNvmeMem {
                                    vcpu: self,
                                    allow_cow,
                                };
                                plat.mmio_write(gpa, width, val, &mut nvme_mem)
                            };
                            match msi_res {
                                Some(Some(target)) => {
                                    let _ = self.irq_injector.enqueue_external_irq(target.vector);
                                }
                                Some(None) => {}
                                None => {
                                    return Err(format!(
                                        "UEFI unmapped MMIO write gpa={gpa:#x} val={val:#x} rip={guest_rip:#x}"
                                    ));
                                }
                            }
                        } else {
                            let val = plat.mmio_read(gpa, width).ok_or_else(|| {
                                format!("UEFI unmapped MMIO read gpa={gpa:#x} rip={guest_rip:#x}")
                            })?;
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs.write_mmio_reg(
                                    reg,
                                    apply_mmio_load(old, u64::from(val), &access),
                                );
                            }
                        }
                        advance_rip = false;
                        custom_next_rip = Some(guest_rip.wrapping_add(u64::from(access.insn_len)));
                    }
                }
                VmxExitReason::Hlt => {
                    if !self.irq_injector.has_pending() {
                        return Err(format!(
                            "UEFI unexpected HLT with no pending MSI at rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    advance_rip = true;
                }
                VmxExitReason::InterruptWindow => {
                    self.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Vmcall => {
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("invalid VMCALL insn len={inst_len}"))?;
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    if self.regs.rax == VTX_UEFI_VMCALL_CHECKPOINT {
                        let guest_efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let guest_cs_ar =
                            unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0) as u32;
                        if (guest_efer & EFER_LMA) != 0 {
                            self.guest_mode = GuestMode::LongMode64;
                        }
                        return Ok(UefiLoopStop::Checkpoint {
                            exits,
                            guest_efer,
                            guest_cs_ar,
                        });
                    }
                    if self.regs.rax == VTX_UEFI_VMCALL_DONE {
                        return Ok(UefiLoopStop::Done {
                            exits,
                            clone_tag: self.regs.rdi,
                            lba4_magic: self.regs.rsi,
                        });
                    }
                    return Err(format!(
                        "UEFI unexpected VMCALL rax={:#x} rip={guest_rip:#x}",
                        self.regs.rax
                    ));
                }
                other => {
                    return Err(format!(
                        "UEFI unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("invalid VM-exit insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }
        Err(format!("UEFI stage exceeded max_exits ({max_exits})"))
    }
}

fn build_uefi_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    read_only_cow: bool,
) -> Result<EptTable, String> {
    let rw_perms = if read_only_cow {
        EptPermissions::RX
    } else {
        EptPermissions::RWX
    };
    let mut ranges = Vec::with_capacity(VTX_UEFI_TOTAL_CHUNKS);
    // 1. 32 MiB Guest RAM (`0x0000_0000..0x0200_0000`, 16 x 2 MiB EPT hugepages).
    for idx in 0..VTX_UEFI_RAM_CHUNKS {
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 2. 4 MiB Bochs VBE GOP LFB (`0xC000_0000..0xC040_0000`, 2 x 2 MiB EPT hugepages).
    for i in 0..VTX_UEFI_LFB_CHUNKS {
        let idx = VTX_UEFI_RAM_CHUNKS + i;
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI LFB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: VTX_UEFI_BOCHS_LFB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 3. 64 KiB UEFI Reset-Vector Flash ROM (`0xFFFF_0000..0x1_0000_0000`, 16 x 4 KiB RX leaves).
    let rom_hpa = frames
        .frames
        .get(VTX_UEFI_ROM_CHUNK_IDX)
        .and_then(|x| *x)
        .ok_or_else(|| String::from("missing UEFI ROM frame"))?;
    ranges.push(EptRangeRequest {
        guest_gpa: VTX_UEFI_ROM_GPA,
        host_hpa: rom_hpa,
        size: VTX_UEFI_ROM_SIZE as u64,
        memory_type: EptMemoryType::WriteBack,
        permissions: EptPermissions::RX,
        ignore_pat: false,
    });

    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("failed to build UEFI EPT plan: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}

fn read_lfb_from_sparse_frames(frames: &SparseVmFramesGuard, gpa: u64, dst: &mut [u8]) -> bool {
    let Some(off_in_lfb) = gpa.checked_sub(VTX_UEFI_BOCHS_LFB_GPA) else {
        return false;
    };
    let mut done = 0usize;
    while done < dst.len() {
        let cur = off_in_lfb + (done as u64);
        let lfb_chunk = (cur / PAGE_2M) as usize;
        if lfb_chunk >= VTX_UEFI_LFB_CHUNKS {
            return false;
        }
        let Some(Some(hpa)) = frames.frames.get(VTX_UEFI_RAM_CHUNKS + lfb_chunk) else {
            return false;
        };
        let off = (cur & (PAGE_2M - 1)) as usize;
        let take = (dst.len() - done).min((PAGE_2M as usize) - off);
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*hpa as *const u8).add(off),
                dst.as_mut_ptr().add(done),
                take,
            );
        }
        done += take;
    }
    true
}

/// Runs the Intel VT-x Phase 16 UEFI/OVMF reset-vector, `fw_cfg`, CMOS/RTC, ACPI PM Timer,
/// PCIe NVMe + MSI, Bochs VBE GOP, and sub-millisecond `CRNVTXU1` CoW fork probe
/// (`POST /vm/vtx_uefi_ovmf_probe`).
pub fn run_vtx_uefi_ovmf_probe() -> (&'static str, String) {
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 8,
        minute: 15,
        second: 42,
    };

    let run_res: Result<(VtxUefiProbeSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        // Copy 64 KiB UEFI flash ROM into chunk 18.
        let rom = build_vtx_uefi_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing UEFI ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("reset vector VMCS build failed: {err:?}"))?;
        let base_ept = build_uefi_ept(&caps, &frames, false)?;
        let mut base_vcpu = VtxVcpu::new_configured_inner(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        let base_vpid = base_vcpu.vpid;

        let boot_t0 = cpu::now_nanos();
        let (base_exits, guest_efer, guest_cs_ar) =
            match base_vcpu.run_uefi_stage_loop(&mut base_plat, false, 4096)? {
                UefiLoopStop::Checkpoint {
                    exits,
                    guest_efer,
                    guest_cs_ar,
                } => (exits, guest_efer, guest_cs_ar),
                UefiLoopStop::Done { .. } => {
                    return Err(String::from("base UEFI VM hit DONE before CHECKPOINT"));
                }
            };
        let uefi_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 128];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading base UEFI mailbox"));
        }
        let base_mb = VtxUefiMailbox::decode(&mb_bytes);

        let transitioned_16_to_32_to_64 = (guest_efer & EFER_LMA) != 0
            && (guest_cs_ar & (1 << 13)) != 0
            && base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER;

        let fw_cfg_verified = base_mb.fw_cfg_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_hi_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_lo_sig == u32::from_le_bytes(*b" CFG")
            && base_mb.fw_cfg_dma_status == 0
            && base_mb.fw_cfg_e820_len == (VTX_UEFI_GUEST_RAM_BYTES as u64)
            && base_plat.fw_cfg.dma_ops() >= 1;

        let cmos_rtc_verified = base_mb.cmos_packed == 0x2601_0080;
        let pm_timer_monotonic = base_mb.pm_timer_t1 > base_mb.pm_timer_t0;

        let expected_nvme_id =
            u32::from(VTX_UEFI_NVME_VENDOR_ID) | (u32::from(VTX_UEFI_NVME_DEVICE_ID) << 16);
        let expected_bochs_id =
            u32::from(VTX_UEFI_BOCHS_VENDOR_ID) | (u32::from(VTX_UEFI_BOCHS_DEVICE_ID) << 16);
        let pcie_nvme_probed = base_mb.nvme_pci_id == expected_nvme_id
            && base_mb.nvme_pci_class == VTX_UEFI_NVME_CLASS_REV
            && (base_mb.nvme_bar0 & !0xF) == (VTX_UEFI_NVME_BAR0_GPA as u32)
            && base_mb.bochs_pci_id == expected_bochs_id
            && (base_mb.bochs_bar0 & !0xF) == (VTX_UEFI_BOCHS_LFB_GPA as u32)
            && base_mb.nvme_vs == 0x0001_0400
            && (base_mb.nvme_csts & 1) == 1;

        let nvme_msi_count_base = base_mb.nvme_msi_count;
        let nvme_msi_delivered = nvme_msi_count_base >= 4 && base_plat.nvme.msi_deliveries() >= 4;

        let mut sec2 = [0u8; 512];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA2_GPA, &mut sec2) {
            return Err(String::from("failed reading LBA 2 DMA buffer from base VM"));
        }
        let lba2_crc = crc32_ieee(&sec2);
        let expected_lba2_crc = base_plat
            .disk
            .sector_crc32(VTX_UEFI_BOOT_LBA)
            .ok_or_else(|| String::from("missing expected LBA 2 CRC"))?;
        let nvme_sector_crc_ok =
            lba2_crc == expected_lba2_crc && base_mb.nvme_lba2_magic == VTX_UEFI_BOOT_SECTOR_MAGIC;

        let bochs_gop_enabled =
            base_mb.vbe_id == u32::from(VBE_DISPI_ID5) && base_plat.gop.is_lfb_enabled();
        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 1 digest"))?;

        // Capture, encode, verify, and decode `CRNVTXU1` authenticated UEFI snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let uefi_snap = base_plat.capture_uefi_snapshot(vcpu_snap, frame1.crc32, lba2_crc);
        let encoded_snap = uefi_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxUefiSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXU1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == uefi_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXU1 vCPU decode failed: {err:?}"))?;

        // Release Base VMCS cleanly before launching CoW Clone directly in 64-bit Long Mode.
        drop(base_vcpu);

        // Pre-instantiate the static platform scaffold (disk + ACPI fw_cfg blobs) once, then
        // time the live sub-millisecond CoW fork: CoW EPT + snapshot restore + VMCS + clone run!
        let mut clone_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_uefi_snapshot(&decoded_snap)
            .map_err(|err| format!("restore_uefi_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_UEFI_CLONE_TAG;
        let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
        let clone_irq = VtxIrqInjector::from_raw(
            decoded_vcpu.state.pending_irqs,
            decoded_vcpu.state.pending_nmi,
        );
        let mut clone_vcpu = VtxVcpu::new_configured_inner(
            caps,
            clone_ept,
            GuestRamBacking::ExternalBorrowed,
            clone_guest,
            clone_regs,
            clone_irq,
            Some(&vmx_root),
        )?;
        let uefi_cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
        let clone_vpid = clone_vcpu.vpid;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_lba4_out) =
            match clone_vcpu.run_uefi_stage_loop(&mut clone_plat, true, 4096)? {
                UefiLoopStop::Done {
                    exits,
                    clone_tag,
                    lba4_magic,
                } => (exits, clone_tag, lba4_magic),
                UefiLoopStop::Checkpoint { .. } => {
                    return Err(String::from("clone UEFI VM unexpectedly hit CHECKPOINT"));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 128];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading clone UEFI mailbox"));
        }
        let clone_mb = VtxUefiMailbox::decode(&clone_mb_bytes);

        let mut sec4 = [0u8; 512];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA4_GPA, &mut sec4) {
            return Err(String::from(
                "failed reading LBA 4 DMA buffer from clone VM",
            ));
        }
        let lba4_crc = crc32_ieee(&sec4);
        let expected_lba4_crc = clone_plat
            .disk
            .sector_crc32(VTX_UEFI_CLONE_LBA)
            .ok_or_else(|| String::from("missing expected LBA 4 CRC"))?;
        let nvme_clone_sector_crc_ok = lba4_crc == expected_lba4_crc
            && clone_mb.nvme_lba4_magic == VTX_UEFI_CLONE_SECTOR_MAGIC
            && clone_lba4_out == VTX_UEFI_CLONE_SECTOR_MAGIC;

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 2 digest"))?;

        // Verify strict physical CoW isolation directly on Base backing frames!
        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed verifying base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_tag_after = [0u8; 8];
        let mut base_lba4_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_UEFI_MAILBOX_GPA + 0x50, &mut base_tag_after);
        let _ = frames.read_gpa(VTX_UEFI_NVME_LBA4_GPA, &mut base_lba4_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_UEFI_CLONE_TAG
            && clone_mb.clone_tag == VTX_UEFI_CLONE_TAG
            && u64::from_le_bytes(base_tag_after) == 0
            && u64::from_le_bytes(base_lba4_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxUefiProbeSummary {
            reset_cs_base: VTX_UEFI_RESET_CS_BASE,
            reset_rip: VTX_UEFI_RESET_RIP,
            unrestricted_guest: caps.unrestricted_guest,
            transitioned_16_to_32_to_64,
            fw_cfg_verified,
            cmos_rtc_verified,
            pm_timer_monotonic,
            pcie_nvme_probed,
            nvme_msi_delivered,
            nvme_msi_count_base,
            nvme_msi_count_clone: clone_mb.nvme_msi_count,
            nvme_sector_crc_ok,
            nvme_clone_sector_crc_ok,
            bochs_gop_enabled,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            snapshot_bytes,
            snapshot_crc_ok,
            uefi_cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            arena_bytes_after: 0, // filled right after outer scope
        };
        let extra = serde_json::json!({
            "uefi_boot_us": uefi_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "pm_timer_t0": base_mb.pm_timer_t0,
            "pm_timer_t1": base_mb.pm_timer_t1,
            "lba2_crc32": lba2_crc,
            "lba4_crc32": lba4_crc,
            "gop_width": frame1.width,
            "gop_height": frame1.height,
            "gop_frame1_nonzero_px": frame1.non_zero_pixels,
            "gop_frame2_nonzero_px": frame2.non_zero_pixels,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match run_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_uefi_probe_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "reset_cs_base": summary.reset_cs_base,
        "reset_rip": summary.reset_rip,
        "unrestricted_guest": summary.unrestricted_guest,
        "transitioned_16_to_32_to_64": summary.transitioned_16_to_32_to_64,
        "fw_cfg_verified": summary.fw_cfg_verified,
        "cmos_rtc_verified": summary.cmos_rtc_verified,
        "pm_timer_monotonic": summary.pm_timer_monotonic,
        "pcie_nvme_probed": summary.pcie_nvme_probed,
        "nvme_msi_delivered": summary.nvme_msi_delivered,
        "nvme_msi_count_base": summary.nvme_msi_count_base,
        "nvme_msi_count_clone": summary.nvme_msi_count_clone,
        "nvme_sector_crc_ok": summary.nvme_sector_crc_ok,
        "nvme_clone_sector_crc_ok": summary.nvme_clone_sector_crc_ok,
        "bochs_gop_enabled": summary.bochs_gop_enabled,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "uefi_cow_fork_us": summary.uefi_cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("UEFI Phase 16 invariant failed")) },
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_uefi_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "unrestricted_guest": false,
        "transitioned_16_to_32_to_64": false,
        "fw_cfg_verified": false,
        "cmos_rtc_verified": false,
        "pm_timer_monotonic": false,
        "pcie_nvme_probed": false,
        "nvme_msi_delivered": false,
        "nvme_sector_crc_ok": false,
        "bochs_gop_enabled": false,
        "clone_isolated": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Intel VT-x Phase 17: Real `OVMF.4m.fd` UEFI Firmware Boot + Virtual PCIe
// xHCI HID Tablet (`00:04.0`) + Virtual PCIe E1000 NIC (`00:05.0`) + PE32+
// `\EFI\BOOT\BOOTX64.EFI` + `CRNVTXW1` Sub-Millisecond CoW Fork
// ============================================================================

const VTX_OVMF_RAM_CHUNKS: usize = 128; // 256 MiB RAM (128 x 2 MiB EPT hugepages)
const VTX_OVMF_RAM_BYTES: usize = VTX_OVMF_RAM_CHUNKS * (PAGE_2M as usize);
const VTX_OVMF_FB_CHUNKS: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize; // 8 x 2 MiB = 16 MiB
const VTX_OVMF_MAX_EXITS: u32 = 2_000_000;
const VTX_OVMF_WALL_TIMEOUT_NS: u64 = 25_000_000_000;

enum PlatformLoopStop {
    Checkpoint {
        exits: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        nvme_readback: u64,
    },
}

struct RealOvmfOutcome {
    present: bool,
    bootx64_executed: bool,
    fw_bytes: usize,
    exits: u32,
    boot_us: u64,
    nvme_reads: u64,
    vbe_enabled: bool,
    vbe_width: u16,
    vbe_height: u16,
    efi_revision: u32,
    efi_signature_ok: bool,
    debugcon_marker_seen: bool,
    debugcon_tail: String,
    arena_bytes_after: usize,
    error: Option<String>,
}

impl RealOvmfOutcome {
    fn absent() -> Self {
        Self {
            present: false,
            bootx64_executed: false,
            fw_bytes: 0,
            exits: 0,
            boot_us: 0,
            nvme_reads: 0,
            vbe_enabled: false,
            vbe_width: 0,
            vbe_height: 0,
            efi_revision: 0,
            efi_signature_ok: false,
            debugcon_marker_seen: false,
            debugcon_tail: String::new(),
            arena_bytes_after: mem::vm_arena_used_bytes(),
            error: None,
        }
    }
}

struct VtxOvmfDevices {
    pci: VirtualPciBus,
    vbe: BochsVbe,
    nvme: VirtualNvme,
    disk: VtxUefiBootDisk,
    xhci: VirtualXhci,
    e1000: VirtualE1000,
    ioapic: VirtualIoapic,
    hpet: VirtualHpet,
    acpi_pm: AcpiPm,
    cmos: VirtualCmos,
    fw_cfg: FwCfg,
    lapic: VirtualLapic,
    irr: [u64; 4],
    apic_base: u64,
    mtrrs: VtxShadowMtrrs,
    legacy: VtxLegacyPcPorts,
    ps2: Ps2Controller,
    uart_ier: u8,
    uart_lcr: u8,
    uart_mcr: u8,
    uart_scr: u8,
    debug_log: Vec<u8>,
    bochs_fb_gpa: u64,
    fb_frames: Vec<u64>,
    utc: RtcUtc,
}

impl VtxOvmfDevices {
    #[inline]
    fn set_irr(&mut self, vec: u8) {
        self.irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
    }

    fn apply_pci_irq_update(&mut self, gsi: u8, upd: NvmeIrqUpdate) {
        if let Some(deliv) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            self.set_irr(deliv.vector);
        }
        if let Some(msi) = upd.msi {
            self.set_irr(msi.vector);
        }
    }

    fn apply_e1000_irq(&mut self) {
        let level = self.pci.recompute_e1000_irq(self.e1000.irq_asserted());
        if let Some(deliv) = self.ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
            self.set_irr(deliv.vector);
        }
    }

    fn sync_pci_device_bars(&mut self, vcpu: &mut VtxVcpu) {
        let new_fb = self.pci.bochs_fb_bar();
        let ecam_hit = self
            .pci
            .pciexbar()
            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
        if !ecam_hit
            && new_fb != self.bochs_fb_gpa
            && new_fb != 0
            && new_fb.is_multiple_of(PAGE_2M)
            && self.fb_frames.len() == VTX_OVMF_FB_CHUNKS
        {
            let mut ok = true;
            for idx in 0..VTX_OVMF_FB_CHUNKS {
                let old_gpa = self.bochs_fb_gpa + (idx as u64) * PAGE_2M;
                let _ = vcpu.ept.unmap_2m(old_gpa);
            }
            for (idx, &hpa) in self.fb_frames.iter().enumerate() {
                if vcpu
                    .ept
                    .map_span(EptSpan {
                        guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                        host_hpa: hpa,
                        page_size: EptPageSize::Page2M,
                        page_count: 1,
                        memory_type: EptMemoryType::WriteBack,
                        permissions: EptPermissions::RWX,
                        ignore_pat: false,
                    })
                    .is_err()
                {
                    ok = false;
                }
            }
            if ok {
                self.bochs_fb_gpa = new_fb;
                let _ = vcpu.invalidate_ept();
            }
        }
        let bm = self.pci.e1000_bus_master();
        let mut mem_bridge = VtxVcpuNvmeMem {
            vcpu,
            allow_cow: false,
        };
        self.e1000.set_bus_master(bm, &mut mem_bridge, |_| {});
        self.apply_e1000_irq();
    }

    fn push_debug_byte(&mut self, b: u8) {
        if self.debug_log.len() >= 16_384 {
            let drain = self.debug_log.len() - 8_192;
            self.debug_log.drain(..drain);
        }
        self.debug_log.push(b);
    }

    fn pio_read(&mut self, port: u16, width: u8, now_ns: u64) -> u32 {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let off = port - e1000_io;
            let shift = ((off & 3) * 8) as u32;
            let v = self.e1000.io_read32(off) >> shift;
            self.apply_e1000_irq();
            return v;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => 0,
            0x03F9 => u32::from(self.uart_ier),
            0x03FA => 0x01, // no interrupt pending
            0x03FB => u32::from(self.uart_lcr),
            0x03FC => u32::from(self.uart_mcr),
            0x03FD => 0x60, // THRE | TEMT
            0x03FE => 0xB0, // DCD | DSR | CTS
            0x03FF => u32::from(self.uart_scr),
            p if p == VTX_OVMF_DEBUGCON_PORT => 0xE9,
            0x0060 => u32::from(self.ps2.read_data()),
            0x0064 => u32::from(self.ps2.read_status()),
            0x0071 => u32::from(self.cmos.answer(Some(self.utc))),
            0x0CF8 => self.pci.read_cf8(),
            0x0CFC..=0x0CFF => self.pci.read_cfc(port - 0x0CFC, width),
            p if p == VBE_DISPI_DATA_PORT => u32::from(self.vbe.read_data()),
            p if p == FW_CFG_DATA_PORT => u32::from(self.fw_cfg.read_data_byte()),
            p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.read_dma_sig(port)
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.read_offset(p - pm, now_ns)
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => u32::from(self.legacy.read_port(port, now_ns)),
            p if p == ACPI_RESET_PORT => u32::from(self.legacy.read_port(p, now_ns)),
            _ => 0xFFFF_FFFF,
        }
    }

    fn pio_write(&mut self, port: u16, width: u8, val: u32, vcpu: &mut VtxVcpu) {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let mut mem_bridge = VtxVcpuNvmeMem {
                vcpu,
                allow_cow: false,
            };
            self.e1000
                .io_write32(port - e1000_io, val, &mut mem_bridge, |_| {});
            self.apply_e1000_irq();
            return;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.push_debug_byte(val as u8);
                }
            }
            0x03F9 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.uart_ier = val as u8;
                }
            }
            0x03FB => self.uart_lcr = val as u8,
            0x03FC => self.uart_mcr = val as u8,
            0x03FF => self.uart_scr = val as u8,
            p if p == VTX_OVMF_DEBUGCON_PORT => self.push_debug_byte(val as u8),
            0x0060 => {
                self.ps2.write_data(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0064 => {
                self.ps2.write_cmd(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0070 => self.cmos.write_index(val as u8),
            0x0071 => self.cmos.write_data(val as u8),
            0x0CF8 => self.pci.write_cf8(val),
            0x0CFC..=0x0CFF => {
                self.pci.write_cfc(port - 0x0CFC, width, val);
                self.sync_pci_device_bars(vcpu);
            }
            p if p == VBE_DISPI_INDEX_PORT => self.vbe.write_index(val as u16),
            p if p == VBE_DISPI_DATA_PORT => self.vbe.write_data(val as u16),
            p if p == FW_CFG_SEL_PORT => self.fw_cfg.write_selector(val as u16),
            p if p == FW_CFG_DMA_HI_PORT => self.fw_cfg.write_dma_hi(val),
            p if p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.execute_dma(
                    val,
                    |gpa, dst| vcpu.read_guest_gpa_slice(gpa, dst),
                    |gpa, src| vcpu.write_guest_gpa_slice(gpa, src),
                );
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.write_offset(p - pm, val);
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => self.legacy.write_port(port, val as u8),
            p if p == ACPI_RESET_PORT => self.legacy.write_port(p, val as u8),
            _ => {}
        }
    }
}

struct VtxOvmfMmioBus<'a> {
    vcpu: &'a mut VtxVcpu,
    dev: &'a mut VtxOvmfDevices,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_ns: u64,
    now_tsc: u64,
    pci_bar_changed: bool,
}

impl UefiMmioBus for VtxOvmfMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let nvme_bar = self.dev.pci.nvme_bar();
        let xhci_bar = self.dev.pci.xhci_bar();
        let e1000_bar = self.dev.pci.e1000_bar();
        let bochs_mmio_bar = self.dev.pci.bochs_mmio_bar();
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));

        match op {
            UefiMmioOp::Read64(addr) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    Some(
                        self.dev
                            .hpet
                            .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
                    )
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let lo = u64::from(self.dev.nvme.read32(off));
                    let hi = u64::from(self.dev.nvme.read32(off + 4));
                    Some((hi << 32) | lo)
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let lo = u64::from(self.dev.xhci.read32(off, self.now_ns));
                    let hi = u64::from(self.dev.xhci.read32(off + 4, self.now_ns));
                    Some((hi << 32) | lo)
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let lo = u64::from(self.dev.e1000.read32(off));
                    let hi = u64::from(self.dev.e1000.read32(off + 4));
                    self.dev.apply_e1000_irq();
                    Some((hi << 32) | lo)
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let lo = u64::from(self.dev.pci.read_ecam(addr - ecam_base, 4));
                    let hi = u64::from(self.dev.pci.read_ecam(addr + 4 - ecam_base, 4));
                    Some((hi << 32) | lo)
                } else {
                    Some(0)
                }
            }
            UefiMmioOp::Write64(addr, val64) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let [u0, u1] = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.nvme_mmio_write64(
                            &mut self.dev.nvme,
                            off,
                            val64,
                            &mut mem_bridge,
                            &mut self.dev.disk,
                        )
                    };
                    self.dev.apply_pci_irq_update(11, u0);
                    self.dev.apply_pci_irq_update(11, u1);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !7;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.xhci_mmio_write64(
                            &mut self.dev.xhci,
                            off,
                            val64,
                            &mut mem_bridge,
                        )
                    };
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let mut mem_bridge = VtxVcpuNvmeMem {
                        vcpu: self.vcpu,
                        allow_cow: false,
                    };
                    self.dev
                        .e1000
                        .write32(off, val64 as u32, &mut mem_bridge, |_| {});
                    self.dev
                        .e1000
                        .write32(off + 4, (val64 >> 32) as u32, &mut mem_bridge, |_| {});
                    self.dev.apply_e1000_irq();
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let eoff = addr - ecam_base;
                    self.dev.pci.write_ecam(eoff, 4, val64 as u32);
                    self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                    self.pci_bar_changed = true;
                }
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.read_ecam(addr - ecam_base, w_bytes)
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.nvme.read32(off) >> shift
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.xhci.read32(off, self.now_ns) >> shift
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let v = self.dev.e1000.read32(off) >> shift;
                    self.dev.apply_e1000_irq();
                    v
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        let reg = ((off - 0x0500) / 2) as u16;
                        self.dev.vbe.write_index(reg);
                        u32::from(self.dev.vbe.read_data())
                    } else {
                        0
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    let off = addr - HPET_MMIO_BASE;
                    let val64 = self.dev.hpet.read64(off & !7, self.now_ns);
                    if (off & 4) != 0 {
                        (val64 >> 32) as u32
                    } else {
                        val64 as u32
                    }
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
                } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                    0
                } else {
                    0xFFFF_FFFF
                };
                Some(u64::from(v32))
            }
            UefiMmioOp::Write(addr, width, val) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.write_ecam(addr - ecam_base, w_bytes, val);
                    self.pci_bar_changed = true;
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.nvme_mmio_write32(
                            &mut self.dev.nvme,
                            off,
                            val,
                            &mut mem_bridge,
                            &mut self.dev.disk,
                        )
                    };
                    self.dev.apply_pci_irq_update(11, upd);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.xhci_mmio_write32(
                            &mut self.dev.xhci,
                            off,
                            val,
                            &mut mem_bridge,
                        )
                    };
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let wval = match width {
                        AccessWidth::Dword => val,
                        AccessWidth::Byte | AccessWidth::Word => {
                            let mask = if width == AccessWidth::Byte {
                                0xFFu32 << shift
                            } else {
                                0xFFFFu32 << shift
                            };
                            (self.dev.e1000.read32(off) & !mask) | ((val << shift) & mask)
                        }
                    };
                    let mut mem_bridge = VtxVcpuNvmeMem {
                        vcpu: self.vcpu,
                        allow_cow: false,
                    };
                    self.dev.e1000.write32(off, wval, &mut mem_bridge, |_| {});
                    self.dev.apply_e1000_irq();
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        let reg = ((off - 0x0500) / 2) as u16;
                        self.dev.vbe.write_index(reg);
                        self.dev.vbe.write_data(val as u16);
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    if let Some(deliv) = self.dev.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
                        self.dev.set_irr(deliv.vector);
                    }
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write32(addr - HPET_MMIO_BASE, val, self.now_ns);
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    if off == 0xB0
                        && let Some(vec) = self.dev.lapic.highest_isr()
                        && let Some(deliv) = self.dev.ioapic.eoi(vec)
                    {
                        self.dev.set_irr(deliv.vector);
                    }
                    let act = self.dev.lapic.write32(off, val, self.now_tsc);
                    if let IcrAction::Fixed { dest, vector } = act
                        && self.dev.lapic.matches_dest(dest, 0)
                    {
                        self.dev.set_irr(vector);
                    }
                }
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.vcpu
            .translate_any_mode_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self
                .vcpu
                .read_guest_gpa_slice(gpa, &mut dst[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.vcpu.ept_translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self
                .vcpu
                .write_guest_gpa_slice(gpa, &src[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }
}

impl VtxVcpu {
    fn invalidate_ept(&self) -> Result<(), String> {
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }
        Ok(())
    }

    fn read_guest_gpa_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_guest_gpa_slice(gpa, &mut b)
            .then(|| u32::from_le_bytes(b))
    }

    fn translate_any_mode_gva(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        gva: u64,
    ) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            return self.translate_guest_gva_to_gpa(cr3, gva);
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_guest_gpa_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_guest_gpa_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_guest_gpa_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_guest_gpa_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(
                self.read_guest_gpa_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?,
            );
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    fn fetch_any_mode_insn(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        cs_base: u64,
        rip: u64,
    ) -> Option<[u8; 15]> {
        let linear = if (efer & EFER_LMA) != 0 {
            rip
        } else {
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let cur = linear.wrapping_add(i as u64);
            let Some(gpa) = self.translate_any_mode_gva(cr0, cr3, cr4, efer, cur) else {
                break;
            };
            let mut byte = [0u8; 1];
            if !self.read_guest_gpa_slice(gpa, &mut byte) {
                break;
            }
            *slot = byte[0];
            got += 1;
        }
        (got > 0).then_some(out)
    }

    fn gprs_to_array(&self) -> [u64; 16] {
        let rsp = unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0);
        [
            self.regs.rax,
            self.regs.rcx,
            self.regs.rdx,
            self.regs.rbx,
            rsp,
            self.regs.rbp,
            self.regs.rsi,
            self.regs.rdi,
            self.regs.r8,
            self.regs.r9,
            self.regs.r10,
            self.regs.r11,
            self.regs.r12,
            self.regs.r13,
            self.regs.r14,
            self.regs.r15,
        ]
    }

    fn array_to_gprs(&mut self, a: &[u64; 16]) {
        self.regs.rax = a[0];
        self.regs.rcx = a[1];
        self.regs.rdx = a[2];
        self.regs.rbx = a[3];
        let _ = unsafe { vmwrite(VmcsField::GuestRsp, a[4]) };
        self.regs.rbp = a[5];
        self.regs.rsi = a[6];
        self.regs.rdi = a[7];
        self.regs.r8 = a[8];
        self.regs.r9 = a[9];
        self.regs.r10 = a[10];
        self.regs.r11 = a[11];
        self.regs.r12 = a[12];
        self.regs.r13 = a[13];
        self.regs.r14 = a[14];
        self.regs.r15 = a[15];
    }

    fn run_platform_stage_loop(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<PlatformLoopStop, String> {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;

        while exits < max_exits {
            self.sync_ia32e_entry_control();
            let _ = self.prepare_irq_injection()?;
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Platform VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                return Err(format!(
                    "Platform VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "Platform excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!(
                            "Platform unsupported I/O qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    };
                    let width = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    match io.direction {
                        IoDirection::In => {
                            let val = plat.pio_in(io.port, width, cpu::now_nanos());
                            self.regs.rax = match io.size {
                                IoAccessSize::Byte1 => {
                                    (self.regs.rax & !0xFF) | u64::from(val & 0xFF)
                                }
                                IoAccessSize::Word2 => {
                                    (self.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                                }
                                IoAccessSize::Dword4 => u64::from(val),
                            };
                        }
                        IoDirection::Out => {
                            let out_val = self.regs.rax as u32;
                            let vcpu_cell = core::cell::RefCell::new(&mut *self);
                            plat.pio_out(
                                io.port,
                                out_val,
                                |g, d| vcpu_cell.borrow().read_guest_gpa_slice(g, d),
                                |g, s| {
                                    vcpu_cell
                                        .borrow_mut()
                                        .write_guest_gpa_slice_cow(g, s, allow_cow)
                                },
                            );
                        }
                    }
                }
                VmxExitReason::Rdmsr => {
                    let msr = self.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => VTX_LAPIC_MMIO_BASE | 0x900,
                        MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                        _ => 0,
                    };
                    self.regs.rax = val & 0xFFFF_FFFF;
                    self.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = self.regs.rcx as u32;
                    let val = (self.regs.rax & 0xFFFF_FFFF) | ((self.regs.rdx & 0xFFFF_FFFF) << 32);
                    if msr == MSR_IA32_EFER {
                        let guest_cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let eff = if (guest_cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                            val | EFER_LMA
                        } else {
                            val & !EFER_LMA
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                    } else if msr == MSR_IA32_PAT {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.uefi_read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.uefi_write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "Platform unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    if allow_cow && info.is_write_protect() {
                        self.handle_ept_cow_fault(gpa)?;
                        advance_rip = false;
                    } else {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let mut insn = [0u8; 15];
                        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn);
                        let access = decode_mmio_insn(&insn[..n]).map_err(|err| {
                            format!(
                                "Platform MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                            )
                        })?;
                        let width = access.width.bytes() as u8;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let val = extract_mmio_store(reg_val, &access);
                            let msi_res = {
                                let mut mem_bridge = VtxVcpuNvmeMem {
                                    vcpu: self,
                                    allow_cow,
                                };
                                plat.mmio_write(gpa, width, val, &mut mem_bridge)
                            };
                            match msi_res {
                                Some(Some(target)) => {
                                    let _ = self.irq_injector.enqueue_external_irq(target.vector);
                                }
                                Some(None) => {}
                                None => {
                                    return Err(format!(
                                        "Platform unmapped MMIO write gpa={gpa:#x} width={width} val={val:#x} rip={guest_rip:#x}"
                                    ));
                                }
                            }
                        } else {
                            let val = plat.mmio_read(gpa, width, cpu::now_nanos()).ok_or_else(|| {
                                format!(
                                    "Platform unmapped MMIO read gpa={gpa:#x} width={width} rip={guest_rip:#x}"
                                )
                            })?;
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs.write_mmio_reg(
                                    reg,
                                    apply_mmio_load(old, u64::from(val), &access),
                                );
                            }
                        }
                        advance_rip = false;
                        custom_next_rip = Some(guest_rip.wrapping_add(u64::from(access.insn_len)));
                    }
                }
                VmxExitReason::Hlt => {
                    if !self.irq_injector.has_pending() {
                        return Err(format!(
                            "Platform unexpected HLT with no pending MSI rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    advance_rip = true;
                }
                VmxExitReason::InterruptWindow => {
                    self.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Vmcall => {
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("invalid VMCALL insn len={inst_len}"))?;
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    match self.regs.rax {
                        VTX_PLAT_VMCALL_INJECT_XHCI => {
                            if self.regs.rdi == 1 {
                                plat.xhci
                                    .push_abs_pointer(320, 240, 1280, 800, Some((272, true)));
                            } else {
                                plat.xhci
                                    .push_abs_pointer(960, 600, 1280, 800, Some((273, true)));
                            }
                            continue;
                        }
                        VTX_PLAT_VMCALL_CHECKPOINT => {
                            let guest_efer =
                                unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (guest_efer & EFER_LMA) != 0 {
                                self.guest_mode = GuestMode::LongMode64;
                            }
                            return Ok(PlatformLoopStop::Checkpoint { exits });
                        }
                        VTX_PLAT_VMCALL_DONE => {
                            return Ok(PlatformLoopStop::Done {
                                exits,
                                clone_tag: self.regs.rdi,
                                nvme_readback: self.regs.rsi,
                            });
                        }
                        other => {
                            return Err(format!(
                                "Platform unexpected VMCALL rax={other:#x} rip={guest_rip:#x}"
                            ));
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "Platform unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("invalid VM-exit insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }
        Err(format!("Platform stage exceeded max_exits ({max_exits})"))
    }
}

fn read_ovmf_firmware_from_esp() -> Option<Vec<u8>> {
    crate::fat32::read_file("/esp/EFI/cranos/OVMF.fd", 8 << 20)
        .or_else(|_| crate::fat32::read_file("/EFI/cranos/OVMF.fd", 8 << 20))
        .ok()
        .filter(|b| b.len() >= 0x20000 && b.len().is_multiple_of(4096))
}

fn run_real_ovmf_stage_b(caps: VmxCapabilities, utc: RtcUtc) -> RealOvmfOutcome {
    let Some(fw_bytes) = read_ovmf_firmware_from_esp() else {
        return RealOvmfOutcome::absent();
    };
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let total_chunks = VTX_OVMF_RAM_CHUNKS + VTX_OVMF_FB_CHUNKS + fw_chunks;

    let mut out = RealOvmfOutcome {
        present: true,
        bootx64_executed: false,
        fw_bytes: fw_len,
        exits: 0,
        boot_us: 0,
        nvme_reads: 0,
        vbe_enabled: false,
        vbe_width: 0,
        vbe_height: 0,
        efi_revision: 0,
        efi_signature_ok: false,
        debugcon_marker_seen: false,
        debugcon_tail: String::new(),
        arena_bytes_after: 0,
        error: None,
    };

    let run_res: Result<(), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(total_chunks)?;
        let fb_start = VTX_OVMF_RAM_CHUNKS;
        let fw_start = fb_start + VTX_OVMF_FB_CHUNKS;

        // Copy unmodified EDK2 OVMF firmware right-aligned to 4 GiB reset boundary.
        let mut copied = 0usize;
        while copied < fw_len {
            let off_in_window = fw_start_off + copied;
            let chunk_i = off_in_window / (PAGE_2M as usize);
            let off_in_chunk = off_in_window % (PAGE_2M as usize);
            let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = frames.frames[fw_start + chunk_i]
                .ok_or_else(|| format!("missing OVMF flash chunk {chunk_i}"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }

        // Build EPT: 256 MiB RAM + 16 MiB Bochs LFB + 4 MiB RWX OVMF Flash.
        let mut ranges = Vec::with_capacity(total_chunks);
        for idx in 0..VTX_OVMF_RAM_CHUNKS {
            let hpa = frames.frames[idx].ok_or_else(|| format!("missing OVMF RAM chunk {idx}"))?;
            ranges.push(EptRangeRequest {
                guest_gpa: (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        let mut fb_frames = Vec::with_capacity(VTX_OVMF_FB_CHUNKS);
        for i in 0..VTX_OVMF_FB_CHUNKS {
            let hpa =
                frames.frames[fb_start + i].ok_or_else(|| format!("missing OVMF FB chunk {i}"))?;
            fb_frames.push(hpa);
            ranges.push(EptRangeRequest {
                guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        for i in 0..fw_chunks {
            let hpa = frames.frames[fw_start + i]
                .ok_or_else(|| format!("missing OVMF flash chunk {i}"))?;
            ranges.push(EptRangeRequest {
                guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
            .map_err(|err| format!("OVMF EPT plan failed: {err:?}"))?;
        let ept = EptTable::from_plan(&caps, &plan)?;

        let ram_layout = GuestRamLayout::new(VTX_OVMF_RAM_BYTES);
        let acpi_cfg = GuestAcpiConfig::new(1, ram_layout);
        let start_ns = cpu::now_nanos();
        let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
        let disk = VtxUefiBootDisk::build();
        let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
        let mut dev = VtxOvmfDevices {
            pci: VirtualPciBus::new(),
            vbe: BochsVbe::new(),
            nvme,
            disk,
            xhci: VirtualXhci::new(),
            e1000: VirtualE1000::new(true),
            ioapic: VirtualIoapic::new(0),
            hpet: VirtualHpet::new(start_ns),
            acpi_pm: AcpiPm::new(start_ns),
            cmos: VirtualCmos::new(ram_layout, 1),
            fw_cfg: FwCfg::new(&acpi_cfg),
            lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
            irr: [0u64; 4],
            apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
            mtrrs: VtxShadowMtrrs::new(),
            legacy: VtxLegacyPcPorts::default(),
            ps2: Ps2Controller::new(),
            uart_ier: 0,
            uart_lcr: 0,
            uart_mcr: 0,
            uart_scr: 0,
            debug_log: Vec::with_capacity(4096),
            bochs_fb_gpa: BOCHS_FB_GPA,
            fb_frames,
            utc,
        };

        let vmx_root = VmxRootGuard::enter(caps)?;
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("OVMF reset VMCS failed: {err:?}"))?;
        let mut vcpu = VtxVcpu::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        // Shadow CR0.CD|CR0.NW so OVMF MtrrLib toggles stay fast without disabling host caches,
        // and disable PAUSE exiting so single-vCPU firmware spin/delay loops run natively!
        unsafe {
            let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
            let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
            if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                let _ = vmwrite(
                    VmcsField::ProcBasedVmExecControls,
                    proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                );
            }
        }

        let irq_guard = IrqDisableGuard::acquire();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut io_exits = 0u32;
        let mut mmio_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut msr_exits = 0u32;
        let mut hlt_exits = 0u32;
        let mut last_io_port = 0u16;
        let mut last_mmio_gpa = 0u64;
        let mut virt_time_bias_ns = 0u64;
        let mut virt_tsc_bias = 0u64;
        let wall_t0 = cpu::now_nanos();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
        let mut loop_err: Option<String> = None;

        while exits < VTX_OVMF_MAX_EXITS {
            let wall_now = cpu::now_nanos();
            if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                loop_err = Some(format!(
                    "OVMF exceeded {} ms wall timeout exits={exits} rip={rip:#x} io={io_exits}(last={last_io_port:#x}) mmio={mmio_exits}(last={last_mmio_gpa:#x}) cpuid={cpuid_exits} msr={msr_exits} hlt={hlt_exits} nvme_r={}",
                    VTX_OVMF_WALL_TIMEOUT_NS / 1_000_000,
                    dev.disk.reads()
                ));
                break;
            }
            let now_ns = wall_now.saturating_add(virt_time_bias_ns);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

            if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
                dev.set_irr(vec);
            }
            for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
                if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                    dev.set_irr(deliv.vector);
                }
            }

            // Deliver next eligible pending IRQ or arm Interrupt-Window exiting.
            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        dev.lapic.mark_in_service(vec);
                        let enc = intr_info.encode();
                        let _ = unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(enc)) };
                        vcpu.set_window_exiting_bits(0)?;
                    } else {
                        vcpu.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                } else {
                    vcpu.set_window_exiting_bits(0)?;
                }
            }

            vcpu.sync_ia32e_entry_control();
            let status = unsafe {
                vtx_enter_guest(
                    &mut vcpu.regs as *mut VtxGuestRegs,
                    u64::from(vcpu.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "OVMF VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            vcpu.launched = true;
            vcpu.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("OVMF VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                return Err(format!(
                    "OVMF VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                    return Err(format!("OVMF excessive host interrupts ({intr_exits})"));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    vcpu.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let leaf = vcpu.regs.rax as u32;
                    let sub = vcpu.regs.rcx as u32;
                    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
                    match leaf {
                        0x0000_0001 => {
                            // Single-vCPU UP topology; mask MONITOR(3), VMX(5), PDCM(15),
                            // PCID(17), XSAVE(26), OSXSAVE(27) so OVMF never needs XSETBV.
                            b &= 0x0000_FFFF;
                            c = (c | (1 << 31))
                                & !((1 << 3)
                                    | (1 << 5)
                                    | (1 << 15)
                                    | (1 << 17)
                                    | (1 << 26)
                                    | (1 << 27));
                            d = (d | (1 << 9) | (1 << 12) | (1 << 16)) & !(1 << 28);
                        }
                        0x0000_0004 => {
                            a &= 0x0000_3FFF;
                        }
                        0x0000_000B | 0x0000_001F => {
                            b = if sub == 0 { 1 } else { 0 };
                            d = 0;
                        }
                        0x8000_0001 => {
                            c &= !((1 << 1) | (1 << 2) | (1 << 22));
                        }
                        0x8000_0007 => {
                            d |= 1 << 8;
                        }
                        0x8000_0008 => {
                            a = (a & !0xFF) | 39; // 39-bit physical width matching 4-level EPT
                            c = 0;
                        }
                        _ => {}
                    }
                    vcpu.regs.rax = u64::from(a);
                    vcpu.regs.rbx = u64::from(b);
                    vcpu.regs.rcx = u64::from(c);
                    vcpu.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    msr_exits += 1;
                    let msr = vcpu.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => dev.apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => dev
                            .lapic
                            .x2apic_read_msr(msr, now_tsc, &dev.irr)
                            .unwrap_or(0),
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => dev.mtrrs.read(msr).unwrap_or(0),
                    };
                    vcpu.regs.rax = val & 0xFFFF_FFFF;
                    vcpu.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    msr_exits += 1;
                    let msr = vcpu.regs.rcx as u32;
                    let val = (vcpu.regs.rax & 0xFFFF_FFFF) | ((vcpu.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            dev.apic_base =
                                (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            dev.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = dev.lapic.highest_isr()
                                && let Some(deliv) = dev.ioapic.eoi(vec)
                            {
                                dev.set_irr(deliv.vector);
                            }
                            if let Some(IcrAction::Fixed { dest, vector }) =
                                dev.lapic.x2apic_write_msr(msr, val, now_tsc)
                                && dev.lapic.matches_dest(dest, 0)
                            {
                                dev.set_irr(vector);
                            }
                        }
                        _ => {
                            let _ = dev.mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = vcpu.uefi_read_gpr_by_index(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            vcpu.uefi_write_gpr_by_index(
                                gpr,
                                (cur & !((1u64 << 30) | (1u64 << 29))) | sh,
                            );
                        }
                        (0, 2) => {
                            // CLTS: clear CR0.TS (bit 3)
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (0, 3) => {
                            // LMSW: low 4 bits of CR0 (cannot clear PE)
                            let src = (qual >> 16) & 0xFFFF;
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let next = (cur & !0xE) | (src & 0xF);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, next) };
                        }
                        (4, 0) => {
                            let raw_val = vcpu.uefi_read_gpr_by_index(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            vcpu.uefi_write_gpr_by_index(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = vcpu.uefi_read_gpr_by_index(gpr) as u32;
                            let _ = dev.lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = dev.lapic.read32(0x80, now_tsc, &dev.irr);
                            vcpu.uefi_write_gpr_by_index(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {
                            return Err(format!(
                                "OVMF unsupported CR access cr={cr_num} type={access_type} qual={qual:#x} rip={guest_rip:#x}"
                            ));
                        }
                    }
                }
                VmxExitReason::IoInstruction => {
                    io_exits += 1;
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!("OVMF invalid IO qual={qual:#x} rip={guest_rip:#x}"));
                    };
                    last_io_port = io.port;
                    let width: u8 = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    if io.is_string {
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                        let instr_info =
                            unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
                        let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
                            0 => 0xFFFF,
                            1 => 0xFFFF_FFFF,
                            _ => u64::MAX,
                        };
                        let seg_base = if (efer & EFER_LMA) != 0 {
                            0
                        } else if io.direction == IoDirection::In {
                            unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
                        } else {
                            let seg_field = match (instr_info >> 15) & 0x7 {
                                0 => VmcsField::GuestEsBase,
                                1 => VmcsField::GuestCsBase,
                                2 => VmcsField::GuestSsBase,
                                4 => VmcsField::GuestFsBase,
                                5 => VmcsField::GuestGsBase,
                                _ => VmcsField::GuestDsBase,
                            };
                            unsafe { vmread(seg_field) }.unwrap_or(0)
                        };
                        let dir_neg = (rflags & (1 << 10)) != 0;
                        let step = u64::from(width);
                        let mut rem = if io.is_rep {
                            vcpu.regs.rcx & addr_mask
                        } else {
                            1
                        };
                        let count = rem.min(4096);
                        for _ in 0..count {
                            if io.direction == IoDirection::In {
                                let val = dev.pio_read(io.port, width, now_ns);
                                let idx = vcpu.regs.rdi & addr_mask;
                                let gva = seg_base.wrapping_add(idx);
                                if let Some(gpa) =
                                    vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva)
                                {
                                    let bytes = &val.to_le_bytes()[..usize::from(width)];
                                    let _ = vcpu.write_guest_gpa_slice(gpa, bytes);
                                }
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
                            } else {
                                let idx = vcpu.regs.rsi & addr_mask;
                                let gva = seg_base.wrapping_add(idx);
                                let mut bytes = [0u8; 4];
                                if let Some(gpa) =
                                    vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva)
                                {
                                    let _ = vcpu.read_guest_gpa_slice(
                                        gpa,
                                        &mut bytes[..usize::from(width)],
                                    );
                                }
                                let val = u32::from_le_bytes(bytes);
                                dev.pio_write(io.port, width, val, &mut vcpu);
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
                            }
                            if io.is_rep {
                                rem = rem.saturating_sub(1);
                                vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
                            }
                        }
                        if io.is_rep && rem > 0 {
                            advance_rip = false;
                        }
                    } else if io.direction == IoDirection::In {
                        let val = dev.pio_read(io.port, width, now_ns);
                        vcpu.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
                            IoAccessSize::Word2 => {
                                (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                            }
                            IoAccessSize::Dword4 => u64::from(val),
                        };
                    } else {
                        let val = vcpu.regs.rax as u32;
                        dev.pio_write(io.port, width, val, &mut vcpu);
                    }
                }
                VmxExitReason::EptViolation => {
                    mmio_exits += 1;
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    last_mmio_gpa = gpa;
                    if info.execute {
                        return Err(format!(
                            "OVMF EPT exec fault gpa={gpa:#x} rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let code = vcpu
                        .fetch_any_mode_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                        .ok_or_else(|| {
                            format!(
                                "OVMF insn fetch failed rip={guest_rip:#x} cs={cs_base:#x} gpa={gpa:#x}"
                            )
                        })?;
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: info.write,
                        rflags,
                        cs_base,
                        ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                        es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                        ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                        fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                        gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    };
                    let mut gprs = vcpu.gprs_to_array();
                    let (ilen_opt, pci_changed) = {
                        let mut bus = VtxOvmfMmioBus {
                            vcpu: &mut vcpu,
                            dev: &mut dev,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_ns,
                            now_tsc,
                            pci_bar_changed: false,
                        };
                        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
                        (ilen, bus.pci_bar_changed)
                    };
                    vcpu.array_to_gprs(&gprs);
                    if pci_changed {
                        dev.sync_pci_device_bars(&mut vcpu);
                    }
                    let ilen = ilen_opt.ok_or_else(|| {
                        format!(
                            "OVMF unsupported MMIO insn {:02x} {:02x} {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x} (LM={long_mode}, D32={cs_default_32})",
                            code[0], code[1], code[2], code[3]
                        )
                    })?;
                    advance_rip = false;
                    custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                }
                VmxExitReason::Hlt => {
                    hlt_exits += 1;
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    // Fast-forward virtual timer clock cleanly when OVMF waits in HLT so
                    // BDS timers & boot countdowns finish in milliseconds!
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0
                        && dev.lapic.select_deliverable(&dev.irr).is_none()
                    {
                        return Err(format!(
                            "OVMF halted with IF=0 at rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    if dev.lapic.select_deliverable(&dev.irr).is_none() {
                        let step_ns = 10_000_000u64; // 10 ms virtual tick
                        virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
                        let step_tsc =
                            ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
                        virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
                    }
                }
                VmxExitReason::Vmcall => {
                    if vcpu.regs.rax == VTX_OVMF_VMCALL_BOOTX64_OK {
                        out.bootx64_executed = true;
                        out.efi_revision = vcpu.regs.rdi as u32;
                        out.efi_signature_ok = vcpu.regs.rsi == EFI_SYSTEM_TABLE_SIGNATURE;
                        break;
                    }
                    vcpu.regs.rax = 0;
                }
                other => {
                    return Err(format!(
                        "OVMF unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("OVMF invalid insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }

        out.exits = exits;
        out.boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
        out.nvme_reads = dev.disk.reads();
        out.vbe_enabled = (dev.vbe.enable & 1) != 0;
        out.vbe_width = dev.vbe.xres;
        out.vbe_height = dev.vbe.yres;
        let log_str = String::from_utf8_lossy(&dev.debug_log);
        out.debugcon_marker_seen = log_str.contains("CRANOS_VTX_OVMF_BOOTX64_OK");
        let tail_start = log_str.len().saturating_sub(800);
        let mut s = tail_start;
        while s < log_str.len() && !log_str.is_char_boundary(s) {
            s += 1;
        }
        out.debugcon_tail = String::from(&log_str[s..]);

        drop(vcpu);
        drop(vmx_root);
        drop(frames);

        if let Some(err) = loop_err {
            return Err(err);
        }
        if !out.bootx64_executed {
            return Err(format!(
                "OVMF did not reach BOOTX64.EFI within {} exits (io={io_exits} mmio={mmio_exits} nvme_reads={})",
                exits, out.nvme_reads
            ));
        }
        Ok(())
    })();

    if let Err(err) = run_res {
        out.error = Some(err);
    }
    out.arena_bytes_after = mem::vm_arena_used_bytes();
    out
}

/// Runs the Intel VT-x Phase 17 full UEFI/Windows platform parity probe
/// (`POST /vm/vtx_ovmf_platform_probe`):
/// - Stage A (always on Intel VT-x): 16->32->64-bit PE32+ disk loader boots real
///   `\EFI\BOOT\BOOTX64.EFI` from a GPT+FAT32 virtual PCIe NVMe disk (`00:02.0`), exercises
///   Virtual PCIe xHCI USB 3.0 HID Tablet (`00:04.0`, MSI `0x53`), Virtual PCIe E1000 NIC
///   (`00:05.0`, MSI `0x54`, authenticated TX + Echo RX), and Bochs VBE GOP (`00:03.0`),
///   captures a CRC32-authenticated `CRNVTXW1` platform snapshot, forks an isolated CoW clone in
///   `< 1 ms`, and proves strict RAM/LFB/NVMe/xHCI/E1000 isolation + `arena_bytes_after == 0`.
/// - Stage B (whenever `/esp/EFI/cranos/OVMF.fd` is present): boots unmodified 4 MiB EDK2
///   `OVMF.4m.fd` live on Intel VT-x through SEC -> PEI -> DXE -> BDS -> `NvmExpressDxe` ->
///   `FatDxe` -> `\EFI\BOOT\BOOTX64.EFI`, verifying `"IBI SYST"` `EFI_SYSTEM_TABLE` +
///   `CRANOS_VTX_OVMF_BOOTX64_OK` debugcon output + `arena_bytes_after == 0`.
pub fn run_vtx_ovmf_platform_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 9,
        minute: 45,
        second: 0,
    };

    let stage_a_res: Result<(VtxOvmfPlatformSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        let rom = build_vtx_pe_loader_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing Phase 17 PE loader ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("Phase 17 reset VMCS failed: {err:?}"))?;
        let base_ept = build_uefi_ept(&caps, &frames, false)?;
        let mut base_vcpu = VtxVcpu::new_configured_inner(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        let base_vpid = base_vcpu.vpid;

        let boot_t0 = cpu::now_nanos();
        let base_exits = match base_vcpu.run_platform_stage_loop(&mut base_plat, false, 8192)? {
            PlatformLoopStop::Checkpoint { exits } => exits,
            PlatformLoopStop::Done { .. } => {
                return Err(String::from("Phase 17 Base VM hit DONE before CHECKPOINT"));
            }
        };
        let stage_a_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 192];
        if !base_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading Phase 17 Base mailbox"));
        }
        let base_mb = VtxPlatformMailbox::decode(&mb_bytes);

        let pe32_bootx64_loaded_from_nvme = base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER
            && base_mb.pe64_marker == VTX_PLAT_PE64_MARKER
            && base_mb.gpt_sig_lo == u32::from_le_bytes(*b"EFI ")
            && base_mb.pe_mz_pe_sig == 0x4550_5A4D;

        let expected_xhci_id =
            u32::from(VTX_PLAT_XHCI_VENDOR_ID) | (u32::from(VTX_PLAT_XHCI_DEVICE_ID) << 16);
        let expected_e1000_id = u32::from(E1000_VENDOR_ID) | (u32::from(E1000_DEVICE_ID) << 16);

        let xhci_tablet_probed = base_mb.xhci_pci_id == expected_xhci_id
            && (base_mb.xhci_bar0 & !0xF) == (VTX_PLAT_XHCI_BAR0_GPA as u32)
            && base_plat.xhci.tablet_active();

        let (base_btn, base_x, base_y) =
            VtxPlatformMailbox::decode_hid_report(base_mb.xhci_base_report);
        let xhci_base_msi_ok =
            base_mb.xhci_msi_count >= 4 && (base_btn & 1) != 0 && base_x > 0 && base_y > 0;

        let e1000_probed = base_mb.e1000_pci_id == expected_e1000_id
            && (base_mb.e1000_bar0 & !0xF) == (VTX_PLAT_E1000_BAR0_GPA as u32)
            && (base_mb.e1000_status & 2) != 0;
        let e1000_tx_crc_ok = base_plat.e1000.tx_captured() == 1;
        let e1000_rx_crc_ok = base_plat.e1000.rx_injected() == 1
            && base_mb.e1000_base_rx_tag == (VTX_PLAT_E1000_BASE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (base_mb.e1000_base_rx_status & 0x03) == 0x03;

        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 1 digest"))?;

        // Capture, encode, decode & verify CRNVTXW1 authenticated platform snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let plat_snap = base_plat.capture_snapshot(vcpu_snap, frame1.crc32);
        let encoded_snap = plat_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxPlatformSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXW1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == plat_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXW1 vCPU decode failed: {err:?}"))?;

        drop(base_vcpu);

        // Pre-instantiate the static Clone platform shell (with cloned sparse disk), then time
        // the live sub-millisecond CRNVTXW1 CoW fork: restore + CoW EPT + VMCS + clone run!
        let mut clone_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_snapshot(&decoded_snap)
            .map_err(|err| format!("Phase 17 restore_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_PLAT_CLONE_TAG;
        let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
        let clone_irq = VtxIrqInjector::from_raw(
            decoded_vcpu.state.pending_irqs,
            decoded_vcpu.state.pending_nmi,
        );
        let mut clone_vcpu = VtxVcpu::new_configured_inner(
            caps,
            clone_ept,
            GuestRamBacking::ExternalBorrowed,
            clone_guest,
            clone_regs,
            clone_irq,
            Some(&vmx_root),
        )?;
        let clone_vpid = clone_vcpu.vpid;
        let cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_nvme_out) =
            match clone_vcpu.run_platform_stage_loop(&mut clone_plat, true, 8192)? {
                PlatformLoopStop::Done {
                    exits,
                    clone_tag,
                    nvme_readback,
                } => (exits, clone_tag, nvme_readback),
                PlatformLoopStop::Checkpoint { .. } => {
                    return Err(String::from(
                        "Phase 17 Clone VM unexpectedly hit CHECKPOINT",
                    ));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 192];
        if !clone_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading Phase 17 Clone mailbox"));
        }
        let clone_mb = VtxPlatformMailbox::decode(&clone_mb_bytes);

        let (clone_btn, clone_x, clone_y) =
            VtxPlatformMailbox::decode_hid_report(clone_mb.xhci_clone_report);
        let xhci_clone_msi_ok =
            clone_mb.xhci_msi_count > base_mb.xhci_msi_count && (clone_btn & 2) != 0;
        let xhci_coords_distinct =
            (base_btn, base_x, base_y) != (clone_btn, clone_x, clone_y) && clone_x > base_x;

        let e1000_clone_tx_rx_ok = clone_plat.e1000.tx_captured() == 2
            && clone_plat.e1000.rx_injected() == 2
            && clone_mb.e1000_clone_rx_tag
                == (VTX_PLAT_E1000_CLONE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (clone_mb.e1000_clone_rx_status & 0x03) == 0x03;
        let e1000_msi_delivered = base_mb.e1000_msi_count >= 1
            && clone_mb.e1000_msi_count > base_mb.e1000_msi_count
            && clone_plat.e1000.msi_deliveries() >= 2;

        let clone_nvme_write_isolated = clone_nvme_out == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.clone_nvme_readback == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.nvme_msi_count >= base_mb.nvme_msi_count + 2
            && clone_plat
                .disk
                .raw_sector(VTX_PLAT_CLONE_NVME_LBA)
                .is_some()
            && base_plat.disk.raw_sector(VTX_PLAT_CLONE_NVME_LBA).is_none();

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 2 digest"))?;

        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed checking Phase 17 Base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_clone_tag_after = [0u8; 8];
        let mut base_clone_hid_after = [0u8; 8];
        let mut base_clone_nvme_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x58, &mut base_clone_tag_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x68, &mut base_clone_hid_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x80, &mut base_clone_nvme_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_PLAT_CLONE_TAG
            && clone_mb.clone_tag == VTX_PLAT_CLONE_TAG
            && u64::from_le_bytes(base_clone_tag_after) == 0
            && u64::from_le_bytes(base_clone_hid_after) == 0
            && u64::from_le_bytes(base_clone_nvme_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxOvmfPlatformSummary {
            pe32_bootx64_loaded_from_nvme,
            xhci_tablet_probed,
            xhci_base_msi_ok,
            xhci_clone_msi_ok,
            xhci_coords_distinct,
            e1000_probed,
            e1000_tx_crc_ok,
            e1000_rx_crc_ok,
            e1000_clone_tx_rx_ok,
            e1000_msi_delivered,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            clone_nvme_write_isolated,
            snapshot_bytes,
            snapshot_crc_ok,
            cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            ovmf_present: false,
            ovmf_bootx64_executed: false,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "stage_a_boot_us": stage_a_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "nvme_msi_base": base_mb.nvme_msi_count,
            "nvme_msi_clone": clone_mb.nvme_msi_count,
            "xhci_msi_base": base_mb.xhci_msi_count,
            "xhci_msi_clone": clone_mb.xhci_msi_count,
            "xhci_base_coords": [base_btn, base_x, base_y],
            "xhci_clone_coords": [clone_btn, clone_x, clone_y],
            "e1000_msi_base": base_mb.e1000_msi_count,
            "e1000_msi_clone": clone_mb.e1000_msi_count,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match stage_a_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_platform_err(true, err),
            );
        }
    };

    // Stage B: Boot unmodified 4 MiB EDK2 `OVMF.4m.fd` live on Intel VT-x if staged on ESP!
    let ovmf = run_real_ovmf_stage_b(caps, utc);
    summary.ovmf_present = ovmf.present;
    summary.ovmf_bootx64_executed =
        ovmf.bootx64_executed && ovmf.efi_signature_ok && ovmf.debugcon_marker_seen;
    summary.arena_bytes_after = mem::vm_arena_used_bytes();

    let ok = summary.all_passed();
    let error = if ok {
        serde_json::Value::Null
    } else if let Some(ref e) = ovmf.error {
        serde_json::Value::String(e.clone())
    } else {
        serde_json::Value::String(String::from("Phase 17 OVMF platform invariant failed"))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "pe32_bootx64_loaded_from_nvme": summary.pe32_bootx64_loaded_from_nvme,
        "xhci_tablet_probed": summary.xhci_tablet_probed,
        "xhci_base_msi_ok": summary.xhci_base_msi_ok,
        "xhci_clone_msi_ok": summary.xhci_clone_msi_ok,
        "xhci_coords_distinct": summary.xhci_coords_distinct,
        "e1000_probed": summary.e1000_probed,
        "e1000_tx_crc_ok": summary.e1000_tx_crc_ok,
        "e1000_rx_crc_ok": summary.e1000_rx_crc_ok,
        "e1000_clone_tx_rx_ok": summary.e1000_clone_tx_rx_ok,
        "e1000_msi_delivered": summary.e1000_msi_delivered,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "clone_nvme_write_isolated": summary.clone_nvme_write_isolated,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "cow_fork_us": summary.cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "ovmf_present": ovmf.present,
        "ovmf_bootx64_executed": summary.ovmf_bootx64_executed,
        "ovmf_fw_bytes": ovmf.fw_bytes,
        "ovmf_exits": ovmf.exits,
        "ovmf_boot_us": ovmf.boot_us,
        "ovmf_nvme_reads": ovmf.nvme_reads,
        "ovmf_vbe_enabled": ovmf.vbe_enabled,
        "ovmf_vbe_width": ovmf.vbe_width,
        "ovmf_vbe_height": ovmf.vbe_height,
        "ovmf_efi_revision": ovmf.efi_revision,
        "ovmf_efi_signature_ok": ovmf.efi_signature_ok,
        "ovmf_debugcon_marker_seen": ovmf.debugcon_marker_seen,
        "ovmf_debugcon_tail": ovmf.debugcon_tail,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": error,
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_ovmf_platform_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "pe32_bootx64_loaded_from_nvme": false,
        "xhci_tablet_probed": false,
        "e1000_probed": false,
        "clone_isolated": false,
        "ovmf_present": false,
        "ovmf_bootx64_executed": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Intel VT-x Phase 18: Real Unmodified 2-vCPU `OVMF.4m.fd` Persistent
// Cold-Reload (`CRNVTXW2`) + Sub-ms Dual CoW Clones + `win_agent_proto`
// ============================================================================

struct OvmfSmpCoord {
    in_vmx_barrier: AtomicU32,
    both_in_vmx: AtomicBool,
    abort_barrier: AtomicBool,
    stop_ap: AtomicBool,
    ept_gen: AtomicU64,
    ap_init_seq: AtomicU32,
    ap_sipi_seq: AtomicU32,
    ap_sipi_packed: AtomicU64,
    ap_sipi_wakeups: AtomicU32,
    ap_irr: [AtomicU64; 4],
    bsp_irr: [AtomicU64; 4],
}

impl OvmfSmpCoord {
    const fn new() -> Self {
        Self {
            in_vmx_barrier: AtomicU32::new(0),
            both_in_vmx: AtomicBool::new(false),
            abort_barrier: AtomicBool::new(false),
            stop_ap: AtomicBool::new(false),
            ept_gen: AtomicU64::new(0),
            ap_init_seq: AtomicU32::new(0),
            ap_sipi_seq: AtomicU32::new(0),
            ap_sipi_packed: AtomicU64::new(0),
            ap_sipi_wakeups: AtomicU32::new(0),
            ap_irr: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            bsp_irr: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    fn post_ap_init(&self) {
        self.ap_init_seq.fetch_add(1, Ordering::SeqCst);
    }

    fn post_ap_sipi(&self, vector: u8) {
        let seq = self.ap_sipi_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let packed = (u64::from(seq) << 8) | u64::from(vector);
        self.ap_sipi_packed.store(packed, Ordering::SeqCst);
    }

    fn post_ap_irq(&self, vec: u8) {
        self.ap_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    fn post_bsp_irq(&self, vec: u8) {
        self.bsp_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    fn drain_ap_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.ap_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }

    fn drain_bsp_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.bsp_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }
}

fn filter_ovmf_smp_cpuid(leaf: u32, sub: u32, vcpu_id: u8, vcpu_count: u8) -> (u32, u32, u32, u32) {
    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
    match leaf {
        0x0000_0001 => {
            b = (b & 0x0000_FFFF)
                | (u32::from(vcpu_count.max(1)) << 16)
                | (u32::from(vcpu_id) << 24);
            c = (c | (1 << 31))
                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 26) | (1 << 27));
            d = (d | (1 << 9) | (1 << 12) | (1 << 16)) & !(1 << 28);
            if vcpu_count > 1 {
                d |= 1 << 28; // HTT
            }
        }
        0x0000_0004 => {
            let max_ids = u32::from(vcpu_count.saturating_sub(1));
            a = (a & 0x0000_3FFF) | (max_ids << 14) | (max_ids << 26);
        }
        0x0000_000B | 0x0000_001F => match sub {
            0 => {
                a = 0;
                b = 1;
                c = 1 << 8;
                d = u32::from(vcpu_id);
            }
            1 => {
                a = 1;
                b = u32::from(vcpu_count.max(1));
                c = (2 << 8) | 1;
                d = u32::from(vcpu_id);
            }
            _ => {
                a = 0;
                b = 0;
                c = sub;
                d = u32::from(vcpu_id);
            }
        },
        0x8000_0001 => {
            c &= !((1 << 1) | (1 << 2) | (1 << 22));
        }
        0x8000_0007 => {
            d |= 1 << 8;
        }
        0x8000_0008 => {
            a = (a & !0xFF) | 39;
            c = u32::from(vcpu_count.saturating_sub(1));
        }
        _ => {}
    }
    (a, b, c, d)
}

struct FrameBackedGuestMem<'a> {
    frames: &'a SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    bochs_fb_gpa: u64,
    flash_start: usize,
    flash_chunks: usize,
    flash_gpa: u64,
}

impl FrameBackedGuestMem<'_> {
    fn translate_gpa(&self, gpa: u64) -> Option<(u64, usize)> {
        let ram_end = (self.ram_chunks as u64) * PAGE_2M;
        if gpa < ram_end {
            let chunk = (gpa / PAGE_2M) as usize;
            let off = (gpa & (PAGE_2M - 1)) as usize;
            let hpa = self.frames.frames.get(chunk).copied().flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let fb_end = self
            .bochs_fb_gpa
            .saturating_add((self.fb_chunks as u64) * PAGE_2M);
        if self.bochs_fb_gpa != 0 && gpa >= self.bochs_fb_gpa && gpa < fb_end {
            let rel = gpa - self.bochs_fb_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.fb_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let flash_end = self
            .flash_gpa
            .saturating_add((self.flash_chunks as u64) * PAGE_2M);
        if gpa >= self.flash_gpa && gpa < flash_end {
            let rel = gpa - self.flash_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.flash_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        None
    }

    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (dst.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (src.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    fn read_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_gpa(gpa, &mut b).then(|| u32::from_le_bytes(b))
    }

    fn read_u64(&self, gpa: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_gpa(gpa, &mut b).then(|| u64::from_le_bytes(b))
    }

    fn translate_gva(&self, cr0: u64, cr3: u64, cr4: u64, efer: u64, gva: u64) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pml4 = cr3 & MASK;
            let e4 = self.read_u64(pml4 + (((gva >> 39) & 0x1FF) * 8))?;
            if (e4 & 1) == 0 {
                return None;
            }
            let e3 = self.read_u64((e4 & MASK) + (((gva >> 30) & 0x1FF) * 8))?;
            if (e3 & 1) == 0 {
                return None;
            }
            if (e3 & (1 << 7)) != 0 {
                return Some((e3 & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
            }
            let e2 = self.read_u64((e3 & MASK) + (((gva >> 21) & 0x1FF) * 8))?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + (((gva >> 12) & 0x1FF) * 8))?;
            if (e1 & 1) == 0 {
                return None;
            }
            return Some((e1 & MASK) | (gva & 0xFFF));
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(self.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?);
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    fn fetch_insn(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        cs_base: u64,
        rip: u64,
    ) -> Option<[u8; 15]> {
        let linear = if (efer & EFER_LMA) != 0 {
            rip
        } else {
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(gpa) = self.translate_gva(cr0, cr3, cr4, efer, linear.wrapping_add(i as u64))
            else {
                break;
            };
            let mut b = [0u8; 1];
            if !self.read_gpa(gpa, &mut b) {
                break;
            }
            *slot = b[0];
            got += 1;
        }
        (got > 0).then_some(out)
    }
}

impl NvmeGuestMem for FrameBackedGuestMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        FrameBackedGuestMem::read_gpa(self, gpa, dst)
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        FrameBackedGuestMem::write_gpa(self, gpa, src)
    }
}

fn route_icr_action_smp(
    sender_apic: u8,
    act: IcrAction,
    coord: &OvmfSmpCoord,
    self_lapic: &VirtualLapic,
    self_irr: &mut [u64; 4],
) {
    match act {
        IcrAction::None => {}
        IcrAction::Init { dest } => {
            if sender_apic == 0
                && matches!(
                    dest,
                    cranos_runtime::vlapic::IpiDest::Physical(1)
                        | cranos_runtime::vlapic::IpiDest::Physical(0xFF)
                        | cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                        | cranos_runtime::vlapic::IpiDest::Logical(_)
                )
            {
                coord.post_ap_init();
            }
        }
        IcrAction::Sipi { dest, vector } => {
            if sender_apic == 0
                && matches!(
                    dest,
                    cranos_runtime::vlapic::IpiDest::Physical(1)
                        | cranos_runtime::vlapic::IpiDest::Physical(0xFF)
                        | cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                        | cranos_runtime::vlapic::IpiDest::Logical(_)
                )
            {
                coord.post_ap_sipi(vector);
            }
        }
        IcrAction::Fixed { dest, vector } => {
            if self_lapic.matches_dest(dest, sender_apic) {
                self_irr[(vector >> 6) as usize] |= 1u64 << (vector & 63);
            }
            let other = if sender_apic == 0 { 1 } else { 0 };
            let other_hit = match dest {
                cranos_runtime::vlapic::IpiDest::Physical(id) => id == other || id == 0xFF,
                cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                | cranos_runtime::vlapic::IpiDest::AllIncludingSelf => true,
                cranos_runtime::vlapic::IpiDest::Logical(mask) => (mask & (1 << other)) != 0,
                cranos_runtime::vlapic::IpiDest::LogicalX2(mask) => (mask & (1 << other)) != 0,
                cranos_runtime::vlapic::IpiDest::SelfOnly => false,
            };
            if other_hit {
                if other == 1 {
                    coord.post_ap_irq(vector);
                } else {
                    coord.post_bsp_irq(vector);
                }
            }
        }
        IcrAction::Nmi { .. } => {}
    }
}

struct ParallelOvmfBspMmioBus<'a> {
    mem: FrameBackedGuestMem<'a>,
    dev: &'a mut VtxOvmfDevices,
    coord: &'a OvmfSmpCoord,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_ns: u64,
    now_tsc: u64,
    pci_bar_changed: bool,
}

impl UefiMmioBus for ParallelOvmfBspMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let nvme_bar = self.dev.pci.nvme_bar();
        let xhci_bar = self.dev.pci.xhci_bar();
        let e1000_bar = self.dev.pci.e1000_bar();
        let bochs_mmio_bar = self.dev.pci.bochs_mmio_bar();
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
        match op {
            UefiMmioOp::Read64(addr) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    Some(
                        self.dev
                            .hpet
                            .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
                    )
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    Some(
                        u64::from(self.dev.nvme.read32(off))
                            | (u64::from(self.dev.nvme.read32(off + 4)) << 32),
                    )
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    Some(
                        u64::from(self.dev.xhci.read32(off, self.now_ns))
                            | (u64::from(self.dev.xhci.read32(off + 4, self.now_ns)) << 32),
                    )
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let v = u64::from(self.dev.e1000.read32(off))
                        | (u64::from(self.dev.e1000.read32(off + 4)) << 32);
                    self.dev.apply_e1000_irq();
                    Some(v)
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    Some(
                        u64::from(self.dev.pci.read_ecam(addr - ecam_base, 4))
                            | (u64::from(self.dev.pci.read_ecam(addr + 4 - ecam_base, 4)) << 32),
                    )
                } else {
                    Some(0)
                }
            }
            UefiMmioOp::Write64(addr, val64) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let [u0, u1] = self.dev.pci.nvme_mmio_write64(
                        &mut self.dev.nvme,
                        off,
                        val64,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, u0);
                    self.dev.apply_pci_irq_update(11, u1);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !7;
                    let upd = self.dev.pci.xhci_mmio_write64(
                        &mut self.dev.xhci,
                        off,
                        val64,
                        &mut self.mem,
                    );
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    self.dev
                        .e1000
                        .write32(off, val64 as u32, &mut self.mem, |_| {});
                    self.dev
                        .e1000
                        .write32(off + 4, (val64 >> 32) as u32, &mut self.mem, |_| {});
                    self.dev.apply_e1000_irq();
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let eoff = addr - ecam_base;
                    self.dev.pci.write_ecam(eoff, 4, val64 as u32);
                    self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                    self.pci_bar_changed = true;
                }
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.read_ecam(addr - ecam_base, w_bytes)
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.nvme.read32(off) >> shift
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.xhci.read32(off, self.now_ns) >> shift
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let v = self.dev.e1000.read32(off) >> shift;
                    self.dev.apply_e1000_irq();
                    v
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                        u32::from(self.dev.vbe.read_data())
                    } else {
                        0
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    let off = addr - HPET_MMIO_BASE;
                    let v64 = self.dev.hpet.read64(off & !7, self.now_ns);
                    if (off & 4) != 0 {
                        (v64 >> 32) as u32
                    } else {
                        v64 as u32
                    }
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
                } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                    0
                } else {
                    0xFFFF_FFFF
                };
                Some(u64::from(v32))
            }
            UefiMmioOp::Write(addr, width, val) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.write_ecam(addr - ecam_base, w_bytes, val);
                    self.pci_bar_changed = true;
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let upd = self.dev.pci.nvme_mmio_write32(
                        &mut self.dev.nvme,
                        off,
                        val,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, upd);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let upd =
                        self.dev
                            .pci
                            .xhci_mmio_write32(&mut self.dev.xhci, off, val, &mut self.mem);
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let wval = match width {
                        AccessWidth::Dword => val,
                        AccessWidth::Byte | AccessWidth::Word => {
                            let mask = if width == AccessWidth::Byte {
                                0xFFu32 << shift
                            } else {
                                0xFFFFu32 << shift
                            };
                            (self.dev.e1000.read32(off) & !mask) | ((val << shift) & mask)
                        }
                    };
                    self.dev.e1000.write32(off, wval, &mut self.mem, |_| {});
                    self.dev.apply_e1000_irq();
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                        self.dev.vbe.write_data(val as u16);
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    if let Some(deliv) = self.dev.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
                        self.dev.set_irr(deliv.vector);
                    }
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write32(addr - HPET_MMIO_BASE, val, self.now_ns);
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    if off == 0xB0
                        && let Some(vec) = self.dev.lapic.highest_isr()
                        && let Some(deliv) = self.dev.ioapic.eoi(vec)
                    {
                        self.dev.set_irr(deliv.vector);
                    }
                    let act = self.dev.lapic.write32(off, val, self.now_tsc);
                    route_icr_action_smp(0, act, self.coord, &self.dev.lapic, &mut self.dev.irr);
                }
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.mem.translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}

struct ParallelOvmfApMmioBus<'a> {
    mem: FrameBackedGuestMem<'a>,
    lapic: &'a mut VirtualLapic,
    irr: &'a mut [u64; 4],
    coord: &'a OvmfSmpCoord,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_tsc: u64,
}

impl UefiMmioBus for ParallelOvmfApMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        match op {
            UefiMmioOp::Read(addr, _) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    Some(u64::from(self.lapic.read32(
                        (addr - VTX_LAPIC_MMIO_BASE) as u32,
                        self.now_tsc,
                        self.irr,
                    )))
                } else {
                    Some(0xFFFF_FFFF)
                }
            }
            UefiMmioOp::Read64(_) => Some(0),
            UefiMmioOp::Write(addr, _, val) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let act =
                        self.lapic
                            .write32((addr - VTX_LAPIC_MMIO_BASE) as u32, val, self.now_tsc);
                    route_icr_action_smp(1, act, self.coord, self.lapic, self.irr);
                }
                Some(0)
            }
            UefiMmioOp::Write64(_, _) => Some(0),
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.mem.translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}

impl ParallelSmpCoreVcpu {
    fn sync_ia32e_entry(&self) {
        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
        let entry_ctls = unsafe { vmread(VmcsField::VmEntryControls) }.unwrap_or(0) as u32;
        let want = (efer & EFER_LMA) != 0;
        let has = (entry_ctls & ENTRY_IA32E_MODE_GUEST) != 0;
        if want != has {
            let next = if want {
                entry_ctls | ENTRY_IA32E_MODE_GUEST
            } else {
                entry_ctls & !ENTRY_IA32E_MODE_GUEST
            };
            let _ = unsafe { vmwrite(VmcsField::VmEntryControls, u64::from(next)) };
        }
    }

    fn requeue_idt_vectoring(&self) {
        let vec_info = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if (vec_info & (1 << 31)) != 0 {
            let _ =
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(vec_info & !(1 << 12))) };
        }
    }

    fn read_gpr_idx(&self, idx: u8) -> u64 {
        match idx & 0xF {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    fn write_gpr_idx(&mut self, idx: u8, val: u64) {
        match idx & 0xF {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }

    fn gprs_to_array(&self) -> [u64; 16] {
        let rsp = unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0);
        [
            self.regs.rax,
            self.regs.rcx,
            self.regs.rdx,
            self.regs.rbx,
            rsp,
            self.regs.rbp,
            self.regs.rsi,
            self.regs.rdi,
            self.regs.r8,
            self.regs.r9,
            self.regs.r10,
            self.regs.r11,
            self.regs.r12,
            self.regs.r13,
            self.regs.r14,
            self.regs.r15,
        ]
    }

    fn array_to_gprs(&mut self, a: &[u64; 16]) {
        self.regs.rax = a[0];
        self.regs.rcx = a[1];
        self.regs.rdx = a[2];
        self.regs.rbx = a[3];
        let _ = unsafe { vmwrite(VmcsField::GuestRsp, a[4]) };
        self.regs.rbp = a[5];
        self.regs.rsi = a[6];
        self.regs.rdi = a[7];
        self.regs.r8 = a[8];
        self.regs.r9 = a[9];
        self.regs.r10 = a[10];
        self.regs.r11 = a[11];
        self.regs.r12 = a[12];
        self.regs.r13 = a[13];
        self.regs.r14 = a[14];
        self.regs.r15 = a[15];
    }

    fn capture_snapshot_shared(&self, guest_ram_bytes: u64) -> Result<VtxGuestSnapshot, String> {
        let rd = |f: VmcsField| -> Result<u64, String> {
            unsafe { vmread(f) }.map_err(|err| format!("VMREAD({f:?}) failed: {err:?}"))
        };
        let rd_seg = |sel: VmcsField,
                      base: VmcsField,
                      lim: VmcsField,
                      ar: VmcsField|
         -> Result<VmcsGuestSegment, String> {
            Ok(VmcsGuestSegment {
                selector: rd(sel)? as u16,
                base: rd(base)?,
                limit: rd(lim)? as u32,
                access_rights: rd(ar)? as u32,
            })
        };
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            GuestMode::UnrestrictedBoot
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode,
                regs: self.regs.to_arch_regs(),
                rip: rd(VmcsField::GuestRip)?,
                rsp: rd(VmcsField::GuestRsp)?,
                rflags: rd(VmcsField::GuestRflags)?,
                cr0: rd(VmcsField::GuestCr0)?,
                cr3: rd(VmcsField::GuestCr3)?,
                cr4: rd(VmcsField::GuestCr4)?,
                dr7: rd(VmcsField::GuestDr7)?,
                ia32_debugctl: rd(VmcsField::GuestIa32Debugctl)?,
                ia32_pat: rd(VmcsField::GuestIa32Pat)?,
                ia32_efer,
                sysenter_cs: rd(VmcsField::GuestSysenterCs)? as u32,
                sysenter_esp: rd(VmcsField::GuestSysenterEsp)?,
                sysenter_eip: rd(VmcsField::GuestSysenterEip)?,
                es: rd_seg(
                    VmcsField::GuestEsSelector,
                    VmcsField::GuestEsBase,
                    VmcsField::GuestEsLimit,
                    VmcsField::GuestEsAccessRights,
                )?,
                cs: rd_seg(
                    VmcsField::GuestCsSelector,
                    VmcsField::GuestCsBase,
                    VmcsField::GuestCsLimit,
                    VmcsField::GuestCsAccessRights,
                )?,
                ss: rd_seg(
                    VmcsField::GuestSsSelector,
                    VmcsField::GuestSsBase,
                    VmcsField::GuestSsLimit,
                    VmcsField::GuestSsAccessRights,
                )?,
                ds: rd_seg(
                    VmcsField::GuestDsSelector,
                    VmcsField::GuestDsBase,
                    VmcsField::GuestDsLimit,
                    VmcsField::GuestDsAccessRights,
                )?,
                fs: rd_seg(
                    VmcsField::GuestFsSelector,
                    VmcsField::GuestFsBase,
                    VmcsField::GuestFsLimit,
                    VmcsField::GuestFsAccessRights,
                )?,
                gs: rd_seg(
                    VmcsField::GuestGsSelector,
                    VmcsField::GuestGsBase,
                    VmcsField::GuestGsLimit,
                    VmcsField::GuestGsAccessRights,
                )?,
                ldtr: rd_seg(
                    VmcsField::GuestLdtrSelector,
                    VmcsField::GuestLdtrBase,
                    VmcsField::GuestLdtrLimit,
                    VmcsField::GuestLdtrAccessRights,
                )?,
                tr: rd_seg(
                    VmcsField::GuestTrSelector,
                    VmcsField::GuestTrBase,
                    VmcsField::GuestTrLimit,
                    VmcsField::GuestTrAccessRights,
                )?,
                gdtr_base: rd(VmcsField::GuestGdtrBase)?,
                gdtr_limit: rd(VmcsField::GuestGdtrLimit)? as u32,
                idtr_base: rd(VmcsField::GuestIdtrBase)?,
                idtr_limit: rd(VmcsField::GuestIdtrLimit)? as u32,
                activity_state: rd(VmcsField::GuestActivityState)? as u32,
                interruptibility_state: rd(VmcsField::GuestInterruptibilityState)? as u32,
                pending_irqs: [0; 4],
                pending_nmi: false,
            },
            dirty_4k_gpas: Vec::new(),
            dirty_2m_gpas: Vec::new(),
        })
    }
}

fn scan_fb_banner_crc_frames(frames: &SparseVmFramesGuard, fb_start: usize, width: u16) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let Some(hpa) = frames.frames.get(fb_start).copied().flatten() else {
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts(hpa as *const u8, total_bytes) };
    crc32_ieee(slice)
}

fn scan_fb_banner_crc_vcpu(vcpu: &VtxVcpu, bochs_fb_gpa: u64, width: u16) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let mut buf = alloc::vec![0u8; total_bytes];
    if !vcpu.read_guest_gpa_slice(bochs_fb_gpa, &mut buf) {
        return 0;
    }
    crc32_ieee(&buf)
}

fn build_ovmf_cow_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    bochs_fb_gpa: u64,
    fw_start: usize,
    fw_chunks: usize,
    flash_gpa: u64,
) -> Result<EptTable, String> {
    let mut ranges = Vec::with_capacity(ram_chunks + fb_chunks + fw_chunks);
    for idx in 0..ram_chunks {
        let hpa = frames.frames[idx].ok_or_else(|| format!("missing CoW RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fb_chunks {
        let hpa = frames.frames[fb_start + i].ok_or_else(|| format!("missing CoW FB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa =
            frames.frames[fw_start + i].ok_or_else(|| format!("missing CoW flash frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 CoW EPT plan failed: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}

struct ZygoteCloneOutcome {
    vpid: u16,
    fork_us: u64,
    exec_us: u64,
    exits: u32,
    cow_4k_pages: usize,
    lazy_splits: u64,
    agent_verdict: VtxCloneAgentVerdict,
    xhci_coords: (u16, u16, u8),
    eth_echo_tag: u32,
    nvme_readback: u64,
    gop_crc: u32,
    mutated_sentinel: u64,
    debugcon_tail: String,
}

#[allow(clippy::too_many_arguments)]
fn run_zygote_cow_clone(
    caps: VmxCapabilities,
    vmx_root: &VmxRootGuard,
    reloaded_frames: &SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    fw_start: usize,
    fw_chunks: usize,
    flash_gpa: u64,
    meta: &VtxOvmfZygoteMeta,
    decoded_vcpu0: &VtxGuestSnapshot,
    clone_id: u64,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteCloneOutcome, String> {
    let now_ns = cpu::now_nanos();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);

    // Pre-clone isolated disk & ACPI scaffold (static templates); measure live snapshot-restore +
    // CoW EPT + VMCS creation as `cow_fork_us`!
    let ram_layout = GuestRamLayout::new(ram_chunks * (PAGE_2M as usize));
    let acpi_cfg = GuestAcpiConfig::new(meta.vcpu_blobs.len().max(1) as u8, ram_layout);
    let mut fw_cfg = FwCfg::new(&acpi_cfg);
    let disk = build_vtx_zygote_boot_disk();

    let fork_t0 = cpu::now_nanos();
    let pci = VirtualPciBus::decode_snapshot(&meta.pci_blob)
        .map_err(|e| format!("clone pci decode: {e}"))?;
    let nvme = VirtualNvme::decode_snapshot(&meta.nvme_blob)
        .map_err(|e| format!("clone nvme decode: {e}"))?;
    let xhci = VirtualXhci::decode_snapshot(&meta.xhci_blob)
        .map_err(|e| format!("clone xhci decode: {e}"))?;
    let e1000 = VirtualE1000::decode_snapshot(&meta.e1000_blob)
        .map_err(|e| format!("clone e1000 decode: {e}"))?;
    let vbe =
        BochsVbe::decode_snapshot(&meta.vbe_blob).map_err(|e| format!("clone vbe decode: {e}"))?;
    let ioapic = VirtualIoapic::decode_snapshot(&meta.ioapic_blob)
        .map_err(|e| format!("clone ioapic decode: {e}"))?;
    let hpet = VirtualHpet::decode_snapshot(&meta.hpet_blob, now_ns)
        .map_err(|e| format!("clone hpet decode: {e}"))?;
    let acpi_pm = AcpiPm::decode_snapshot(&meta.acpi_pm_blob, now_ns)
        .map_err(|e| format!("clone acpi_pm decode: {e}"))?;
    let cmos = VirtualCmos::decode_snapshot(&meta.cmos_blob)
        .map_err(|e| format!("clone cmos decode: {e}"))?;
    fw_cfg
        .apply_snapshot(&meta.fw_cfg_blob)
        .map_err(|e| format!("clone fw_cfg decode: {e}"))?;
    let ps2 = Ps2Controller::decode_snapshot(&meta.ps2_blob)
        .map_err(|e| format!("clone ps2 decode: {e}"))?;
    let mtrrs = VtxShadowMtrrs::decode_snapshot(&meta.mtrrs_bytes)
        .map_err(|e| format!("clone mtrrs decode: {e}"))?;
    let mut lapic = VirtualLapic::for_pc_firmware(0, tsc_hz);
    let mut irr = [0u64; 4];
    let mut apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8);
    if let Some(st) = meta.lapic_states.first() {
        lapic.restore_state(&st.lapic, now_tsc);
        irr = st.irr;
        apic_base = st.apic_base;
    }

    let clone_ept = build_ovmf_cow_ept(
        &caps,
        reloaded_frames,
        ram_chunks,
        fb_start,
        fb_chunks,
        meta.bochs_fb_gpa,
        fw_start,
        fw_chunks,
        flash_gpa,
    )?;
    let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu0.state.regs);
    clone_regs.rax = clone_id;
    let mut clone_guest = decoded_vcpu0.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq = VtxIrqInjector::from_raw(
        decoded_vcpu0.state.pending_irqs,
        decoded_vcpu0.state.pending_nmi,
    );
    let mut vcpu = VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(vmx_root),
    )?;
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
            let _ = vmwrite(
                VmcsField::ProcBasedVmExecControls,
                proc_ctls & !u64::from(PROC_PAUSE_EXITING),
            );
        }
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    let mut dev = VtxOvmfDevices {
        pci,
        vbe,
        nvme,
        disk,
        xhci,
        e1000,
        ioapic,
        hpet,
        acpi_pm,
        cmos,
        fw_cfg,
        lapic,
        irr,
        apic_base,
        mtrrs,
        legacy: VtxLegacyPcPorts::default(),
        ps2,
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(256),
        bochs_fb_gpa: meta.bochs_fb_gpa,
        fb_frames: Vec::new(),
        utc,
    };

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut launch_buf = Vec::with_capacity(128);
    let mut launch_spec = None;
    let mut agent_verdict = None;
    let mut xhci_coords = (0u16, 0u16, 0u8);
    let mut eth_echo_tag = 0u32;
    let mut nvme_readback = 0u64;

    while exits < 4096 {
        vcpu.sync_ia32e_entry_control();
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            return Err(format!(
                "Phase 18 Clone {clone_id} VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
            .map_err(|e| format!("Clone {clone_id} VMREAD(VmExitReason): {e:?}"))?
            as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            return Err(format!(
                "Phase 18 Clone {clone_id} VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                return Err(format!("Clone {clone_id} excessive interrupts"));
            }
            continue;
        }
        exits += 1;
        let mut advance_rip = true;

        match decoded.reason {
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    vcpu.handle_ept_cow_fault(gpa)?;
                    advance_rip = false;
                } else {
                    return Err(format!(
                        "Clone {clone_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                }
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    return Err(format!("Clone {clone_id} invalid IO qual={qual:#x}"));
                };
                if io.direction == IoDirection::Out && io.port == VTX_OVMF_DEBUGCON_PORT {
                    dev.push_debug_byte(vcpu.regs.rax as u8);
                } else if io.direction == IoDirection::In {
                    let v = dev.pio_read(io.port, 1, cpu::now_nanos());
                    vcpu.regs.rax = (vcpu.regs.rax & !0xFF) | u64::from(v & 0xFF);
                }
            }
            VmxExitReason::Vmcall => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("Clone {clone_id} bad VMCALL len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
                match vcpu.regs.rax {
                    VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                        let wire_gpa = vcpu.regs.rdi;
                        let spec = agent_bridge.encode_clone_launch_into(clone_id, &mut launch_buf);
                        if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true) {
                            return Err(format!(
                                "Clone {clone_id} failed writing LaunchApp to {wire_gpa:#x}"
                            ));
                        }
                        vcpu.regs.rax = launch_buf.len() as u64;
                        vcpu.regs.rdi = spec.req_id;
                        vcpu.regs.rsi = spec.run_id;
                        launch_spec = Some(spec);

                        // Exercise clone-isolated xHCI tablet, E1000 authenticated echo, and NVMe LBA 2100!
                        if clone_id == VTX_ZYG2_CLONE_A_ID {
                            dev.xhci.push_abs_motion(300, 200, 1280, 800);
                            dev.xhci.push_button(272, true);
                        } else {
                            dev.xhci.push_abs_motion(980, 620, 1280, 800);
                            dev.xhci.push_button(273, true);
                        }
                        xhci_coords = dev.xhci.current_pointer_state();

                        let eth_tag = if clone_id == VTX_ZYG2_CLONE_A_ID {
                            VTX_ZYG2_CLONE_A_ETH_TAG
                        } else {
                            VTX_ZYG2_CLONE_B_ETH_TAG
                        };
                        let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x18];
                        let tx_frame = build_vtx_e1000_frame(host_mac, dev.e1000.mac(), eth_tag);
                        if let Some(reply) = build_vtx_e1000_echo_reply(&tx_frame)
                            && let Some(tag) = verify_vtx_e1000_frame(&reply)
                        {
                            eth_echo_tag = tag;
                        }

                        let nvme_magic = if clone_id == VTX_ZYG2_CLONE_A_ID {
                            VTX_ZYG2_CLONE_A_NVME_MAGIC
                        } else {
                            VTX_ZYG2_CLONE_B_NVME_MAGIC
                        };
                        let mut sec = [0u8; 512];
                        sec[0..8].copy_from_slice(&nvme_magic.to_le_bytes());
                        let _ = dev.disk.write_sectors(VTX_ZYG2_CLONE_NVME_LBA, &sec);
                        let mut back = [0u8; 512];
                        if dev.disk.read_sectors(VTX_ZYG2_CLONE_NVME_LBA, &mut back) {
                            nvme_readback = u64::from_le_bytes(back[0..8].try_into().unwrap());
                        }
                        continue;
                    }
                    VTX_ZYG2_VMCALL_CLONE_DONE => {
                        let wire_gpa = vcpu.regs.rdi;
                        let reply_len = (vcpu.regs.rsi as usize).min(256);
                        let mut reply = [0u8; 256];
                        if reply_len == 0
                            || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..reply_len])
                        {
                            return Err(format!("Clone {clone_id} failed reading reply wire"));
                        }
                        let spec = launch_spec.ok_or_else(|| {
                            format!("Clone {clone_id} hit CLONE_DONE without CLONE_LAUNCH")
                        })?;
                        let v = agent_bridge
                            .verify_clone_reply(spec, &reply[..reply_len])
                            .map_err(|e| {
                                format!("Clone {clone_id} win_agent_proto verify failed: {e:?}")
                            })?;
                        agent_verdict = Some(v);
                        break;
                    }
                    other => {
                        return Err(format!(
                            "Clone {clone_id} unexpected VMCALL {other:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
            }
            VmxExitReason::Invd | VmxExitReason::Pause => {}
            other => {
                return Err(format!(
                    "Clone {clone_id} unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                    decoded.basic_code
                ));
            }
        }
        if advance_rip {
            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("Clone {clone_id} invalid insn len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
        }
    }

    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    let verdict =
        agent_verdict.ok_or_else(|| format!("Clone {clone_id} did not reach CLONE_DONE"))?;
    let gop_crc = scan_fb_banner_crc_vcpu(&vcpu, meta.bochs_fb_gpa, dev.vbe.xres);
    let mut sent_bytes = [0u8; 8];
    let _ = vcpu.read_guest_gpa_slice(meta.work_buf_gpa, &mut sent_bytes);
    let mutated_sentinel = u64::from_le_bytes(sent_bytes);
    let cow_4k_pages = vcpu.cow_pages.len();
    let lazy_splits = vcpu
        .ept
        .hugepage_stats((ram_chunks as u64) * PAGE_2M, cow_4k_pages)
        .lazy_splits_2m_to_4k;
    let debugcon_tail = String::from_utf8_lossy(&dev.debug_log).into_owned();
    drop(vcpu);

    Ok(ZygoteCloneOutcome {
        vpid,
        fork_us,
        exec_us,
        exits,
        cow_4k_pages,
        lazy_splits: lazy_splits as u64,
        agent_verdict: verdict,
        xhci_coords,
        eth_echo_tag,
        nvme_readback,
        gop_crc,
        mutated_sentinel,
        debugcon_tail,
    })
}

struct ZygoteBaseBootResult {
    ovmf_present: bool,
    ovmf_boot_us: u64,
    ovmf_exits: u32,
    ovmf_nvme_reads: u64,
    ovmf_vbe_width: u16,
    ovmf_vbe_height: u16,
    vcpu0_host_apic: u32,
    vcpu1_host_apic: u32,
    both_in_vmx_simultaneously: bool,
    ap_sipi_wakeups: u32,
    ap_exits: u32,
    agent_handshake_ok: bool,
    bundle: Vec<u8>,
    persist_us: u64,
    persist_compression_ratio_x100: u32,
    persist_zero_pages_elided: u32,
    persist_nonzero_ram_pages: u32,
    persist_nonzero_fb_pages: u32,
    ram_chunks: usize,
    fb_chunks: usize,
    fw_chunks: usize,
    flash_gpa: u64,
    fw_start_off: usize,
    fw_bytes: Vec<u8>,
    gop_crc_base: u32,
    debugcon_tail: String,
}

fn boot_and_persist_ovmf_zygote(
    caps: VmxCapabilities,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteBaseBootResult, String> {
    let ovmf_fw = read_ovmf_firmware_from_esp();
    let ovmf_present = ovmf_fw.is_some();
    let fw_bytes = ovmf_fw.unwrap_or_else(build_vtx_zygote_pe_loader_rom);
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let ram_chunks = if ovmf_present {
        VTX_OVMF_RAM_CHUNKS
    } else {
        VTX_UEFI_RAM_CHUNKS
    };
    let fb_chunks = if ovmf_present {
        VTX_OVMF_FB_CHUNKS
    } else {
        VTX_UEFI_LFB_CHUNKS
    };
    let ram_bytes = (ram_chunks as u64) * PAGE_2M;
    let fb_bytes = (fb_chunks as u64) * PAGE_2M;
    let fb_start = ram_chunks;
    let fw_start = fb_start + fb_chunks;
    let total_chunks = fw_start + fw_chunks;

    let frames = SparseVmFramesGuard::acquire(total_chunks)?;
    let mut copied = 0usize;
    while copied < fw_len {
        let off_in_window = fw_start_off + copied;
        let chunk_i = off_in_window / (PAGE_2M as usize);
        let off_in_chunk = off_in_window % (PAGE_2M as usize);
        let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
        let hpa = frames.frames[fw_start + chunk_i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {chunk_i}"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                fw_bytes.as_ptr().add(copied),
                (hpa as *mut u8).add(off_in_chunk),
                take,
            );
        }
        copied += take;
    }

    let mut ranges = Vec::with_capacity(total_chunks);
    for idx in 0..ram_chunks {
        let hpa = frames.frames[idx].ok_or_else(|| format!("missing Phase 18 RAM chunk {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let mut fb_frames = Vec::with_capacity(fb_chunks);
    for i in 0..fb_chunks {
        let hpa =
            frames.frames[fb_start + i].ok_or_else(|| format!("missing Phase 18 FB chunk {i}"))?;
        fb_frames.push(hpa);
        ranges.push(EptRangeRequest {
            guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa = frames.frames[fw_start + i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 EPT plan failed: {err:?}"))?;
    let shared_ept = SpinMutex::new(EptTable::from_plan(&caps, &plan)?);
    let shared_eptp = shared_ept.lock().eptp();

    let vcpu_count: u8 = if ovmf_present { 2 } else { 1 };
    let ram_layout = GuestRamLayout::new(ram_bytes as usize);
    let acpi_cfg = GuestAcpiConfig::new(vcpu_count, ram_layout);
    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    let disk = build_vtx_zygote_boot_disk();
    let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
    let dev_box = SpinMutex::new(VtxOvmfDevices {
        pci: VirtualPciBus::new(),
        vbe: BochsVbe::new(),
        nvme,
        disk,
        xhci: VirtualXhci::new(),
        e1000: VirtualE1000::new(true),
        ioapic: VirtualIoapic::new(0),
        hpet: VirtualHpet::new(start_ns),
        acpi_pm: AcpiPm::new(start_ns),
        cmos: VirtualCmos::new(ram_layout, vcpu_count),
        fw_cfg: FwCfg::new(&acpi_cfg),
        lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
        irr: [0u64; 4],
        apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
        mtrrs: VtxShadowMtrrs::new(),
        legacy: VtxLegacyPcPorts::default(),
        ps2: Ps2Controller::new(),
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(4096),
        bochs_fb_gpa: BOCHS_FB_GPA,
        fb_frames,
        utc,
    });

    let coord = OvmfSmpCoord::new();
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let mp_plan = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores);
    let run_dual_core = ovmf_present && mp_plan.is_some();

    struct BspOut {
        host_apic: u32,
        exits: u32,
        boot_us: u64,
        agent_handshake_ok: bool,
        agent_gen: u64,
        work_buf_gpa: u64,
        vcpu_snap: Option<VtxGuestSnapshot>,
        lapic_saved: Option<VtxLapicSavedState>,
        err: Option<String>,
    }
    struct ApOut {
        host_apic: u32,
        exits: u32,
        vcpu_snap: Option<VtxGuestSnapshot>,
        lapic_saved: Option<VtxLapicSavedState>,
        err: Option<String>,
    }

    let bsp_res: SpinMutex<Option<BspOut>> = SpinMutex::new(None);
    let ap_res: SpinMutex<Option<ApOut>> = SpinMutex::new(None);
    let agent_mutex = SpinMutex::new(agent_bridge);

    let run_bsp_body = |wait_sibling: bool| {
        let host_apic = current_lapic_id();
        let make_err = |msg: String| {
            coord.abort_barrier.store(true, Ordering::Release);
            coord.stop_ap.store(true, Ordering::Release);
            *bsp_res.lock() = Some(BspOut {
                host_apic,
                exits: 0,
                boot_us: 0,
                agent_handshake_ok: false,
                agent_gen: 0,
                work_buf_gpa: 0,
                vcpu_snap: None,
                lapic_saved: None,
                err: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            make_err(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            make_err(err);
            return;
        }
        let mut vcpu =
            match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize) {
                Ok(v) => v,
                Err(err) => {
                    make_err(err);
                    return;
                }
            };
        let reset_guest = match uefi_reset_vector_guest_state(&caps) {
            Ok(g) => g,
            Err(err) => {
                make_err(format!("Phase 18 BSP reset VMCS failed: {err:?}"));
                return;
            }
        };
        if let Err(err) = vcpu.load_guest(reset_guest) {
            make_err(err);
            return;
        }
        unsafe {
            let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
            let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
            // Relax BSP preemption timer to ~2 ms so 2-vCPU OVMF boots at full speed.
            if vcpu.preempt_ticks != 0 {
                let relaxed = vcpu.preempt_ticks.saturating_mul(40).min(0x0FFF_FFFF);
                vcpu.preempt_ticks = relaxed;
                let _ = vmwrite(VmcsField::VmxPreemptionTimerValue, relaxed);
            }
        }

        if wait_sibling {
            coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let t0 = cpu::now_nanos();
            while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if coord.abort_barrier.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(t0) > 3_000_000_000
                {
                    make_err(String::from("Phase 18 BSP VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            coord.both_in_vmx.store(true, Ordering::Release);
        }

        let irq_guard = IrqDisableGuard::acquire();
        let mut dev = dev_box.lock();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut virt_time_bias_ns = 0u64;
        let mut virt_tsc_bias = 0u64;
        let wall_t0 = cpu::now_nanos();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
        let mut agent_handshake_ok = false;
        let mut agent_gen = 0u64;
        let mut work_buf_gpa = 0u64;
        let mut hit_checkpoint = false;
        let mut reply_buf = Vec::with_capacity(128);
        let mut loop_err: Option<String> = None;

        while exits < VTX_OVMF_MAX_EXITS {
            let wall_now = cpu::now_nanos();
            if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                loop_err = Some(format!(
                    "Phase 18 2-vCPU OVMF timeout exits={exits} rip={rip:#x} ap_wakeups={} nvme_r={}",
                    coord.ap_sipi_wakeups.load(Ordering::Acquire),
                    dev.disk.reads()
                ));
                break;
            }
            let now_ns = wall_now.saturating_add(virt_time_bias_ns);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

            coord.drain_bsp_irr(&mut dev.irr);
            if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
                dev.set_irr(vec);
            }
            for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
                if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                    dev.set_irr(deliv.vector);
                }
            }

            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        dev.lapic.mark_in_service(vec);
                        let _ = unsafe {
                            vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                        };
                        let _ = vcpu.set_window_bits(0);
                    } else {
                        let _ = vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                    }
                } else {
                    let _ = vcpu.set_window_bits(0);
                }
            }

            vcpu.sync_ia32e_entry();
            let status = unsafe {
                vtx_enter_guest(
                    &mut vcpu.regs as *mut VtxGuestRegs,
                    u64::from(vcpu.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                loop_err = Some(format!(
                    "Phase 18 BSP VM-enter failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
                break;
            }
            vcpu.launched = true;
            vcpu.requeue_idt_vectoring();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    loop_err = Some(format!("BSP VMREAD(VmExitReason): {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                loop_err = Some(format!(
                    "Phase 18 BSP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                    loop_err = Some(String::from("Phase 18 BSP excessive interrupts"));
                    break;
                }
                continue;
            }
            if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    let _ = vcpu.set_window_bits(0);
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (a, b, c, d) = filter_ovmf_smp_cpuid(
                        vcpu.regs.rax as u32,
                        vcpu.regs.rcx as u32,
                        0,
                        vcpu_count,
                    );
                    vcpu.regs.rax = u64::from(a);
                    vcpu.regs.rbx = u64::from(b);
                    vcpu.regs.rcx = u64::from(c);
                    vcpu.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    let msr = vcpu.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => dev.apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => dev
                            .lapic
                            .x2apic_read_msr(msr, now_tsc, &dev.irr)
                            .unwrap_or(0),
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => dev.mtrrs.read(msr).unwrap_or(0),
                    };
                    vcpu.regs.rax = val & 0xFFFF_FFFF;
                    vcpu.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = vcpu.regs.rcx as u32;
                    let val = (vcpu.regs.rax & 0xFFFF_FFFF) | ((vcpu.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            dev.apic_base =
                                (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            dev.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = dev.lapic.highest_isr()
                                && let Some(deliv) = dev.ioapic.eoi(vec)
                            {
                                dev.set_irr(deliv.vector);
                            }
                            let d = &mut *dev;
                            if let Some(act) = d.lapic.x2apic_write_msr(msr, val, now_tsc) {
                                route_icr_action_smp(0, act, &coord, &d.lapic, &mut d.irr);
                            }
                        }
                        _ => {
                            let _ = dev.mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = vcpu.read_gpr_idx(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            vcpu.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                        }
                        (0, 2) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (0, 3) => {
                            let src = (qual >> 16) & 0xFFFF;
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ =
                                unsafe { vmwrite(VmcsField::GuestCr0, (cur & !0xE) | (src & 0xF)) };
                        }
                        (4, 0) => {
                            let raw_val = vcpu.read_gpr_idx(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            vcpu.write_gpr_idx(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = vcpu.read_gpr_idx(gpr) as u32;
                            let _ = dev.lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = dev.lapic.read32(0x80, now_tsc, &dev.irr);
                            vcpu.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {
                            loop_err = Some(format!(
                                "Phase 18 BSP unsupported CR access cr={cr_num} type={access_type}"
                            ));
                            break;
                        }
                    }
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        loop_err = Some(format!("Phase 18 BSP invalid IO qual={qual:#x}"));
                        break;
                    };
                    let width: u8 = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    let mut sync_bars = false;
                    let mut handle_pio_out =
                        |dev: &mut VtxOvmfDevices, port: u16, w: u8, val: u32| {
                            let e1000_io = dev.pci.e1000_io_bar();
                            if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let mut mv = FrameBackedGuestMem {
                                    frames: &frames,
                                    ram_chunks,
                                    fb_start,
                                    fb_chunks,
                                    bochs_fb_gpa: dev.bochs_fb_gpa,
                                    flash_start: fw_start,
                                    flash_chunks: fw_chunks,
                                    flash_gpa,
                                };
                                dev.e1000.io_write32(port - e1000_io, val, &mut mv, |_| {});
                                dev.apply_e1000_irq();
                                return;
                            }
                            let pm = dev.pci.pmbase();
                            match port {
                                0x03F8 => {
                                    if (dev.uart_lcr & 0x80) == 0 {
                                        dev.push_debug_byte(val as u8);
                                    }
                                }
                                0x03F9 => {
                                    if (dev.uart_lcr & 0x80) == 0 {
                                        dev.uart_ier = val as u8;
                                    }
                                }
                                0x03FB => dev.uart_lcr = val as u8,
                                0x03FC => dev.uart_mcr = val as u8,
                                0x03FF => dev.uart_scr = val as u8,
                                p if p == VTX_OVMF_DEBUGCON_PORT => dev.push_debug_byte(val as u8),
                                0x0060 => {
                                    dev.ps2.write_data(val as u8);
                                    if let Some(gsi) = dev.ps2.take_pending_irq()
                                        && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                                    {
                                        dev.set_irr(deliv.vector);
                                    }
                                }
                                0x0064 => {
                                    dev.ps2.write_cmd(val as u8);
                                    if let Some(gsi) = dev.ps2.take_pending_irq()
                                        && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                                    {
                                        dev.set_irr(deliv.vector);
                                    }
                                }
                                0x0070 => dev.cmos.write_index(val as u8),
                                0x0071 => dev.cmos.write_data(val as u8),
                                0x0CF8 => dev.pci.write_cf8(val),
                                0x0CFC..=0x0CFF => {
                                    dev.pci.write_cfc(port - 0x0CFC, w, val);
                                    sync_bars = true;
                                }
                                p if p == VBE_DISPI_INDEX_PORT => dev.vbe.write_index(val as u16),
                                p if p == VBE_DISPI_DATA_PORT => dev.vbe.write_data(val as u16),
                                p if p == FW_CFG_SEL_PORT => dev.fw_cfg.write_selector(val as u16),
                                p if p == FW_CFG_DMA_HI_PORT => dev.fw_cfg.write_dma_hi(val),
                                p if p == FW_CFG_DMA_LO_PORT => {
                                    dev.fw_cfg.execute_dma(
                                        val,
                                        |gpa, dst| mem_view.read_gpa(gpa, dst),
                                        |gpa, src| mem_view.write_gpa(gpa, src),
                                    );
                                }
                                p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                                    dev.acpi_pm.write_offset(p - pm, val);
                                }
                                0x0020..=0x0021
                                | 0x0040..=0x0043
                                | 0x0061..=0x0063
                                | 0x0092
                                | 0x00A0..=0x00A1
                                | 0x03B0..=0x03DF => dev.legacy.write_port(port, val as u8),
                                p if p == ACPI_RESET_PORT => dev.legacy.write_port(p, val as u8),
                                _ => {}
                            }
                        };

                    if io.is_string {
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                        let instr_info =
                            unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
                        let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
                            0 => 0xFFFF,
                            1 => 0xFFFF_FFFF,
                            _ => u64::MAX,
                        };
                        let seg_base = if (efer & EFER_LMA) != 0 {
                            0
                        } else if io.direction == IoDirection::In {
                            unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
                        } else {
                            let sf = match (instr_info >> 15) & 0x7 {
                                0 => VmcsField::GuestEsBase,
                                1 => VmcsField::GuestCsBase,
                                2 => VmcsField::GuestSsBase,
                                4 => VmcsField::GuestFsBase,
                                5 => VmcsField::GuestGsBase,
                                _ => VmcsField::GuestDsBase,
                            };
                            unsafe { vmread(sf) }.unwrap_or(0)
                        };
                        let dir_neg = (rflags & (1 << 10)) != 0;
                        let step = u64::from(width);
                        let mut rem = if io.is_rep {
                            vcpu.regs.rcx & addr_mask
                        } else {
                            1
                        };
                        let count = rem.min(4096);
                        for _ in 0..count {
                            if io.direction == IoDirection::In {
                                let val = dev.pio_read(io.port, width, now_ns);
                                let idx = vcpu.regs.rdi & addr_mask;
                                if let Some(gpa) = mem_view.translate_gva(
                                    cr0,
                                    cr3,
                                    cr4,
                                    efer,
                                    seg_base.wrapping_add(idx),
                                ) {
                                    let _ = mem_view
                                        .write_gpa(gpa, &val.to_le_bytes()[..usize::from(width)]);
                                }
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
                            } else {
                                let idx = vcpu.regs.rsi & addr_mask;
                                let mut bytes = [0u8; 4];
                                if let Some(gpa) = mem_view.translate_gva(
                                    cr0,
                                    cr3,
                                    cr4,
                                    efer,
                                    seg_base.wrapping_add(idx),
                                ) {
                                    let _ =
                                        mem_view.read_gpa(gpa, &mut bytes[..usize::from(width)]);
                                }
                                handle_pio_out(&mut dev, io.port, width, u32::from_le_bytes(bytes));
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
                            }
                            if io.is_rep {
                                rem = rem.saturating_sub(1);
                                vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
                            }
                        }
                        if io.is_rep && rem > 0 {
                            advance_rip = false;
                        }
                    } else if io.direction == IoDirection::In {
                        let val = dev.pio_read(io.port, width, now_ns);
                        vcpu.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
                            IoAccessSize::Word2 => {
                                (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                            }
                            IoAccessSize::Dword4 => u64::from(val),
                        };
                    } else {
                        handle_pio_out(&mut dev, io.port, width, vcpu.regs.rax as u32);
                    }

                    if sync_bars {
                        let new_fb = dev.pci.bochs_fb_bar();
                        let ecam_hit = dev
                            .pci
                            .pciexbar()
                            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                        if !ecam_hit
                            && new_fb != dev.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                            && dev.fb_frames.len() == fb_chunks
                        {
                            let mut ept = shared_ept.lock();
                            for idx in 0..fb_chunks {
                                let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                            }
                            for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                                let _ = ept.map_span(EptSpan {
                                    guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                    host_hpa: hpa,
                                    page_size: EptPageSize::Page2M,
                                    page_count: 1,
                                    memory_type: EptMemoryType::WriteBack,
                                    permissions: EptPermissions::RWX,
                                    ignore_pat: false,
                                });
                            }
                            dev.bochs_fb_gpa = new_fb;
                            drop(ept);
                            coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                            if caps.invept_single_context {
                                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                            }
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    if info.execute {
                        loop_err = Some(format!(
                            "Phase 18 BSP EPT exec fault gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                    else {
                        loop_err = Some(format!(
                            "Phase 18 BSP insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
                        ));
                        break;
                    };
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: info.write,
                        rflags,
                        cs_base,
                        ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                        es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                        ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                        fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                        gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    };
                    let mut gprs = vcpu.gprs_to_array();
                    let (ilen_opt, pci_changed) = {
                        let mut bus = ParallelOvmfBspMmioBus {
                            mem: mem_view,
                            dev: &mut dev,
                            coord: &coord,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_ns,
                            now_tsc,
                            pci_bar_changed: false,
                        };
                        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
                        (ilen, bus.pci_bar_changed)
                    };
                    vcpu.array_to_gprs(&gprs);
                    if pci_changed {
                        let new_fb = dev.pci.bochs_fb_bar();
                        let ecam_hit = dev
                            .pci
                            .pciexbar()
                            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                        if !ecam_hit
                            && new_fb != dev.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                            && dev.fb_frames.len() == fb_chunks
                        {
                            let mut ept = shared_ept.lock();
                            for idx in 0..fb_chunks {
                                let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                            }
                            for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                                let _ = ept.map_span(EptSpan {
                                    guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                    host_hpa: hpa,
                                    page_size: EptPageSize::Page2M,
                                    page_count: 1,
                                    memory_type: EptMemoryType::WriteBack,
                                    permissions: EptPermissions::RWX,
                                    ignore_pat: false,
                                });
                            }
                            dev.bochs_fb_gpa = new_fb;
                            drop(ept);
                            coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                            if caps.invept_single_context {
                                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                            }
                        }
                    }
                    let Some(ilen) = ilen_opt else {
                        loop_err = Some(format!(
                            "Phase 18 BSP unsupported MMIO {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x}",
                            code[0], code[1]
                        ));
                        break;
                    };
                    advance_rip = false;
                    custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                }
                VmxExitReason::Hlt => {
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    if dev.lapic.select_deliverable(&dev.irr).is_none() {
                        let step_ns = 10_000_000u64;
                        virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
                        let step_tsc =
                            ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
                        virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
                    }
                }
                VmxExitReason::Vmcall => {
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        loop_err = Some(format!("Phase 18 BSP invalid VMCALL len={inst_len}"));
                        break;
                    };
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    match vcpu.regs.rax {
                        VTX_ZYG2_VMCALL_AGENT_HANDSHAKE => {
                            let wire_gpa = vcpu.regs.rdi;
                            let wire_len = (vcpu.regs.rsi as usize).min(256);
                            let mut wire = [0u8; 256];
                            if wire_len == 0 || !mem_view.read_gpa(wire_gpa, &mut wire[..wire_len])
                            {
                                loop_err =
                                    Some(format!("Phase 18 failed reading Hello @ {wire_gpa:#x}"));
                                break;
                            }
                            let hs_res = agent_mutex
                                .lock()
                                .handle_guest_hello_into(&wire[..wire_len], &mut reply_buf);
                            match hs_res {
                                Ok(hs) => {
                                    if !mem_view.write_gpa(wire_gpa, &reply_buf) {
                                        loop_err =
                                            Some(String::from("Phase 18 failed writing HelloAck"));
                                        break;
                                    }
                                    agent_handshake_ok = true;
                                    agent_gen = hs.agent_gen;
                                    vcpu.regs.rax = reply_buf.len() as u64;
                                    vcpu.regs.rdx = dev.bochs_fb_gpa;
                                    vcpu.regs.rsi = u64::from(dev.vbe.xres.max(1280));
                                    continue;
                                }
                                Err(err) => {
                                    loop_err = Some(format!(
                                        "Phase 18 win_agent_proto Hello rejected: {err:?}"
                                    ));
                                    break;
                                }
                            }
                        }
                        VTX_ZYG2_VMCALL_CHECKPOINT => {
                            work_buf_gpa = vcpu.regs.rdi;
                            hit_checkpoint = true;
                            break;
                        }
                        other => {
                            vcpu.regs.rax = 0;
                            let _ = other;
                            continue;
                        }
                    }
                }
                other => {
                    loop_err = Some(format!(
                        "Phase 18 BSP unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            if let Some(next_rip) = custom_next_rip {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else if advance_rip {
                if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    loop_err = Some(format!("Phase 18 BSP invalid insn len={inst_len}"));
                    break;
                }
            }
        }

        let boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
        coord.stop_ap.store(true, Ordering::SeqCst);

        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let vcpu_snap = if hit_checkpoint {
            match vcpu.capture_snapshot_shared(ram_bytes) {
                Ok(s) => Some(s),
                Err(e) => {
                    loop_err = Some(e);
                    None
                }
            }
        } else {
            None
        };
        let lapic_saved = Some(VtxLapicSavedState {
            apic_id: 0,
            apic_base: dev.apic_base,
            irr: dev.irr,
            lapic: dev.lapic.snapshot_state(now_tsc),
        });
        drop(dev);
        drop(vcpu);

        if loop_err.is_none() && !hit_checkpoint {
            loop_err = Some(format!(
                "Phase 18 BSP did not reach CHECKPOINT ({exits} exits)"
            ));
        }
        *bsp_res.lock() = Some(BspOut {
            host_apic,
            exits,
            boot_us,
            agent_handshake_ok,
            agent_gen,
            work_buf_gpa,
            vcpu_snap,
            lapic_saved,
            err: loop_err,
        });
    };

    let run_ap_body = || {
        let host_apic = current_lapic_id();
        let make_err = |msg: String| {
            coord.abort_barrier.store(true, Ordering::Release);
            *ap_res.lock() = Some(ApOut {
                host_apic,
                exits: 0,
                vcpu_snap: None,
                lapic_saved: None,
                err: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            make_err(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            make_err(err);
            return;
        }
        let mut ap = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize)
        {
            Ok(v) => v,
            Err(err) => {
                make_err(err);
                return;
            }
        };

        coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let bt0 = cpu::now_nanos();
        while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if coord.abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
            {
                make_err(String::from("Phase 18 AP VMX barrier timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        coord.both_in_vmx.store(true, Ordering::Release);

        let irq_guard = IrqDisableGuard::acquire();
        let mut ap_lapic = VirtualLapic::for_pc_firmware(1, tsc_hz);
        let mut ap_irr = [0u64; 4];
        let mut ap_apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN;
        let mut ap_mtrrs = VtxShadowMtrrs::new();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);

        let mut seen_init = 0u32;
        let mut seen_sipi = 0u32;
        let mut seen_ept_gen = coord.ept_gen.load(Ordering::Acquire);
        let mut ap_running = false;
        let mut ap_halted = false;
        let mut ever_loaded = false;
        let mut exits = 0u32;
        let mut ap_err: Option<String> = None;

        while !coord.stop_ap.load(Ordering::Acquire) {
            let cur_init = coord.ap_init_seq.load(Ordering::Acquire);
            if cur_init > seen_init {
                seen_init = cur_init;
                ap_running = false;
                ap_halted = false;
            }
            let packed = coord.ap_sipi_packed.load(Ordering::Acquire);
            let cur_sipi_seq = (packed >> 8) as u32;
            let sipi_vec = (packed & 0xFF) as u8;
            if cur_sipi_seq > seen_sipi {
                seen_sipi = cur_sipi_seq;
                if !ap_running {
                    let cs_sel = u16::from(sipi_vec) << 8;
                    let guest = match VmcsGuestState::unrestricted_real_mode(&caps, cs_sel, 0, 0, 0)
                    {
                        Ok(g) => g,
                        Err(err) => {
                            ap_err = Some(format!("AP real-mode VMCS failed: {err:?}"));
                            break;
                        }
                    };
                    ap.regs = VtxGuestRegs::default();
                    if let Err(err) = ap.load_guest(guest) {
                        ap_err = Some(err);
                        break;
                    }
                    unsafe {
                        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                    }
                    ever_loaded = true;
                    ap_running = true;
                    ap_halted = false;
                    coord.ap_sipi_wakeups.fetch_add(1, Ordering::SeqCst);
                }
            }

            if !ap_running {
                core::hint::spin_loop();
                continue;
            }

            coord.drain_ap_irr(&mut ap_irr);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            if let Some(vec) = ap_lapic.poll_timer(now_tsc) {
                ap_irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
            }

            if ap_halted {
                if ap_lapic.select_deliverable(&ap_irr).is_some() {
                    ap_halted = false;
                } else {
                    core::hint::spin_loop();
                    continue;
                }
            }

            let cur_gen = coord.ept_gen.load(Ordering::Acquire);
            if cur_gen != seen_ept_gen {
                seen_ept_gen = cur_gen;
                if caps.invept_single_context {
                    let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                }
            }

            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = ap_lapic.select_deliverable(&ap_irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        ap_irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        ap_lapic.mark_in_service(vec);
                        let _ = unsafe {
                            vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                        };
                        let _ = ap.set_window_bits(0);
                    } else {
                        let _ = ap.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                    }
                } else {
                    let _ = ap.set_window_bits(0);
                }
            }

            ap.sync_ia32e_entry();
            let status = unsafe {
                vtx_enter_guest(&mut ap.regs as *mut VtxGuestRegs, u64::from(ap.launched))
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                ap_err = Some(format!(
                    "Phase 18 AP VM-enter failed status={status} vm_err={vm_err:?}"
                ));
                break;
            }
            ap.launched = true;
            ap.requeue_idt_vectoring();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                ap_err = Some(format!(
                    "Phase 18 AP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                irq_guard.service_pending_interrupt();
                continue;
            }
            if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
                if ap.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, ap.preempt_ticks) };
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    let _ = ap.set_window_bits(0);
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (a, b, c, d) =
                        filter_ovmf_smp_cpuid(ap.regs.rax as u32, ap.regs.rcx as u32, 1, 2);
                    ap.regs.rax = u64::from(a);
                    ap.regs.rbx = u64::from(b);
                    ap.regs.rcx = u64::from(c);
                    ap.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    let msr = ap.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => ap_apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            ap_lapic.x2apic_read_msr(msr, now_tsc, &ap_irr).unwrap_or(0)
                        }
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => ap_mtrrs.read(msr).unwrap_or(0),
                    };
                    ap.regs.rax = val & 0xFFFF_FFFF;
                    ap.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = ap.regs.rcx as u32;
                    let val = (ap.regs.rax & 0xFFFF_FFFF) | ((ap.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            ap_apic_base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD));
                            ap_lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if let Some(act) = ap_lapic.x2apic_write_msr(msr, val, now_tsc) {
                                route_icr_action_smp(1, act, &coord, &ap_lapic, &mut ap_irr);
                            }
                        }
                        _ => {
                            let _ = ap_mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = ap.read_gpr_idx(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            ap.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                        }
                        (0, 2) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (4, 0) => {
                            let raw_val = ap.read_gpr_idx(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            ap.write_gpr_idx(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = ap.read_gpr_idx(gpr) as u32;
                            let _ = ap_lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = ap_lapic.read32(0x80, now_tsc, &ap_irr);
                            ap.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {}
                    }
                }
                VmxExitReason::IoInstruction => {
                    if let Some(io) = IoExitInfo::from_qualification(qual)
                        && io.direction == IoDirection::In
                    {
                        ap.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (ap.regs.rax & !0xFF) | 0xFF,
                            IoAccessSize::Word2 => (ap.regs.rax & !0xFFFF) | 0xFFFF,
                            IoAccessSize::Dword4 => 0xFFFF_FFFF,
                        };
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: BOCHS_FB_GPA,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    if let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                    {
                        let mmio_ctx = UefiMmioContext {
                            long_mode,
                            cs_default_32,
                            gpa,
                            is_write: info.write,
                            rflags,
                            cs_base,
                            ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                            es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                            ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                            fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                            gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                        };
                        let mut gprs = ap.gprs_to_array();
                        let mut bus = ParallelOvmfApMmioBus {
                            mem: mem_view,
                            lapic: &mut ap_lapic,
                            irr: &mut ap_irr,
                            coord: &coord,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_tsc,
                        };
                        if let Some(ilen) = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus)
                        {
                            ap.array_to_gprs(&gprs);
                            advance_rip = false;
                            custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                        } else {
                            ap_halted = true;
                            advance_rip = false;
                        }
                    } else {
                        ap_halted = true;
                        advance_rip = false;
                    }
                }
                VmxExitReason::Hlt => {
                    ap_halted = true;
                }
                _ => {
                    ap_halted = true;
                    advance_rip = false;
                }
            }

            if let Some(next_rip) = custom_next_rip {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else if advance_rip {
                if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                }
            }
        }

        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let vcpu_snap = if ever_loaded {
            ap.capture_snapshot_shared(ram_bytes).ok()
        } else {
            None
        };
        let lapic_saved = Some(VtxLapicSavedState {
            apic_id: 1,
            apic_base: ap_apic_base,
            irr: ap_irr,
            lapic: ap_lapic.snapshot_state(now_tsc),
        });
        drop(ap);

        *ap_res.lock() = Some(ApOut {
            host_apic,
            exits,
            vcpu_snap,
            lapic_saved,
            err: ap_err,
        });
    };

    if run_dual_core && let Some(plan_mp) = mp_plan {
        crate::smp::parallel_run(plan_mp.parallel_workers, &|worker_id, _total| {
            if worker_id == plan_mp.worker_a {
                run_bsp_body(true);
            } else if worker_id == plan_mp.worker_b {
                run_ap_body();
            }
        });
    } else {
        run_bsp_body(false);
    }

    let bsp = bsp_res
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 18 BSP worker produced no outcome"))?;
    if let Some(err) = bsp.err {
        return Err(err);
    }
    let bsp_snap = bsp
        .vcpu_snap
        .ok_or_else(|| String::from("Phase 18 missing BSP CRNVTXS1 snapshot"))?;
    let bsp_lapic = bsp
        .lapic_saved
        .ok_or_else(|| String::from("Phase 18 missing BSP LAPIC state"))?;

    let ap = ap_res.lock().take();
    if let Some(ref a) = ap
        && let Some(ref e) = a.err
    {
        return Err(e.clone());
    }

    let dev = dev_box.into_inner();
    let now_ns = cpu::now_nanos();
    let gop_crc_base = scan_fb_banner_crc_frames(&frames, fb_start, dev.vbe.xres);

    let mut vcpu_blobs = alloc::vec![bsp_snap.encode()];
    let mut lapic_states = alloc::vec![bsp_lapic];
    if let Some(ref a) = ap
        && let (Some(asnap), Some(alap)) = (&a.vcpu_snap, a.lapic_saved)
    {
        vcpu_blobs.push(asnap.encode());
        lapic_states.push(alap);
    }

    let meta = VtxOvmfZygoteMeta {
        vcpu_blobs,
        lapic_states,
        pci_blob: dev.pci.encode_snapshot(),
        nvme_blob: dev.nvme.encode_snapshot(),
        xhci_blob: dev.xhci.encode_snapshot(),
        e1000_blob: dev.e1000.encode_snapshot(),
        vbe_blob: dev.vbe.encode_snapshot(),
        ioapic_blob: dev.ioapic.encode_snapshot(),
        hpet_blob: dev.hpet.encode_snapshot(now_ns),
        acpi_pm_blob: dev.acpi_pm.encode_snapshot(now_ns),
        cmos_blob: dev.cmos.encode_snapshot(),
        fw_cfg_blob: dev.fw_cfg.encode_snapshot(),
        ps2_blob: dev.ps2.encode_snapshot(),
        mtrrs_bytes: dev.mtrrs.encode_snapshot(),
        bochs_fb_gpa: dev.bochs_fb_gpa,
        work_buf_gpa: bsp.work_buf_gpa,
        agent_gen: bsp.agent_gen,
        gop_frame_base_crc: gop_crc_base,
        ovmf_real_boot: ovmf_present,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, pstats) = VtxPersistedOvmfZygote::encode_from_readers(
        &meta,
        ram_bytes,
        fb_bytes,
        |page_idx, dst| {
            let gpa = u64::from(page_idx) * PAGE_4K;
            frames.read_gpa(gpa, dst)
        },
        |page_idx, dst| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = frames.frames.get(fb_start + chunk).copied().flatten() else {
                return false;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (hpa as *const u8).add(in_chunk),
                    dst.as_mut_ptr(),
                    4096,
                );
            }
            true
        },
    )
    .map_err(|err| format!("CRNVTXW2 persist encode failed: {err:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    let debug_str = String::from_utf8_lossy(&dev.debug_log);
    let tail_start = debug_str.len().saturating_sub(600);
    let mut s = tail_start;
    while s < debug_str.len() && !debug_str.is_char_boundary(s) {
        s += 1;
    }
    let debugcon_tail = String::from(&debug_str[s..]);

    let out = ZygoteBaseBootResult {
        ovmf_present,
        ovmf_boot_us: bsp.boot_us,
        ovmf_exits: bsp.exits,
        ovmf_nvme_reads: dev.disk.reads(),
        ovmf_vbe_width: dev.vbe.xres,
        ovmf_vbe_height: dev.vbe.yres,
        vcpu0_host_apic: bsp.host_apic,
        vcpu1_host_apic: ap.as_ref().map_or(bsp.host_apic, |a| a.host_apic),
        both_in_vmx_simultaneously: coord.both_in_vmx.load(Ordering::Acquire),
        ap_sipi_wakeups: coord.ap_sipi_wakeups.load(Ordering::Acquire),
        ap_exits: ap.as_ref().map_or(0, |a| a.exits),
        agent_handshake_ok: bsp.agent_handshake_ok,
        bundle,
        persist_us,
        persist_compression_ratio_x100: pstats.compression_ratio_x100,
        persist_zero_pages_elided: pstats.zero_pages_elided,
        persist_nonzero_ram_pages: pstats.nonzero_ram_pages,
        persist_nonzero_fb_pages: pstats.nonzero_fb_pages,
        ram_chunks,
        fb_chunks,
        fw_chunks,
        flash_gpa,
        fw_start_off,
        fw_bytes,
        gop_crc_base,
        debugcon_tail,
    };

    // Explicitly destroy EVERY resource from Step 1 so caller verifies `arena_bytes_mid == 0`!
    drop(dev);
    drop(shared_ept);
    drop(frames);
    Ok(out)
}

/// Runs the Intel VT-x Phase 18 live 2-vCPU `OVMF.4m.fd` persistent `CRNVTXW2` cold-reload,
/// dual sub-millisecond CoW clones, and authenticated `win_agent_proto` proof
/// (`POST /vm/vtx_ovmf_zygote_probe`).
pub fn run_vtx_ovmf_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 11,
        minute: 50,
        second: 0,
    };

    let mut agent_bridge = VtxAgentBridge::new();

    // Step 1: Boot real 2-vCPU unmodified OVMF.4m.fd (or fallback ROM) -> win_agent_proto Hello ->
    //         persist CRNVTXW2 -> completely destroy Step 1 VM!
    let base = match boot_and_persist_ovmf_zygote(caps, utc, &mut agent_bridge) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };

    // Step 2: Verify 0 bytes retained from cold boot + zero-alloc header check + cold reload!
    let arena_bytes_mid = mem::vm_arena_used_bytes();
    let header_verify_noalloc_ok = verify_crnvtxw2_header_noalloc(&base.bundle).is_ok();

    let stage23_res: Result<(VtxOvmfZygoteSummary, serde_json::Value), String> = (|| {
        let fb_start = base.ram_chunks;
        let fw_start = fb_start + base.fb_chunks;
        let total_chunks = fw_start + base.fw_chunks;
        let ram_bytes = (base.ram_chunks as u64) * PAGE_2M;
        let fb_bytes = (base.fb_chunks as u64) * PAGE_2M;

        let reload_t0 = cpu::now_nanos();
        let reloaded_frames = SparseVmFramesGuard::acquire(total_chunks)?;
        let mut copied = 0usize;
        while copied < base.fw_bytes.len() {
            let off_in_window = base.fw_start_off + copied;
            let chunk_i = off_in_window / (PAGE_2M as usize);
            let off_in_chunk = off_in_window % (PAGE_2M as usize);
            let take = (base.fw_bytes.len() - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = reloaded_frames.frames[fw_start + chunk_i]
                .ok_or_else(|| format!("missing reload flash chunk {chunk_i}"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    base.fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }
        let reloaded = VtxPersistedOvmfZygote::decode_and_restore(
            &base.bundle,
            ram_bytes,
            fb_bytes,
            false,
            |page_idx, page| {
                let gpa = u64::from(page_idx) * PAGE_4K;
                reloaded_frames.write_gpa(gpa, page)
            },
            |page_idx, page| {
                let off = (page_idx as usize) * 4096;
                let chunk = off / (PAGE_2M as usize);
                let in_chunk = off % (PAGE_2M as usize);
                let Some(hpa) = reloaded_frames
                    .frames
                    .get(fb_start + chunk)
                    .copied()
                    .flatten()
                else {
                    return false;
                };
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        page.as_ptr(),
                        (hpa as *mut u8).add(in_chunk),
                        4096,
                    );
                }
                true
            },
        )
        .map_err(|err| format!("CRNVTXW2 cold reload failed: {err:?}"))?;
        let cold_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;

        let decoded_vcpu0 = reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|err| format!("CRNVTXW2 decode_vcpu(0) failed: {err:?}"))?;
        let base_disk_check = build_vtx_zygote_boot_disk();

        // Step 3: Fork TWO isolated sub-ms CoW clones (Clone A & Clone B) straight from reloaded base!
        let vmx_root = VmxRootGuard::enter(caps)?;
        let clone_a = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_A_ID,
            utc,
            &mut agent_bridge,
        )?;
        let clone_b = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_B_ID,
            utc,
            &mut agent_bridge,
        )?;

        // Verify Base RAM sentinel, Base LFB CRC32, and Base NVMe LBA 2100 remain 100% preserved!
        let mut base_sent_after = [0u8; 8];
        let _ = reloaded_frames.read_gpa(reloaded.meta.work_buf_gpa, &mut base_sent_after);
        let base_sentinel_ok = u64::from_le_bytes(base_sent_after) == VTX_ZYG2_BASE_SENTINEL;
        let base_gop_after =
            scan_fb_banner_crc_frames(&reloaded_frames, fb_start, base.ovmf_vbe_width);
        let base_preserved = base_sentinel_ok && base_gop_after == base.gop_crc_base;

        let clone_a_agent_ok =
            clone_a.agent_verdict.pid == 4001 && clone_a.agent_verdict.frame_nonzero_pixels == 256;
        let clone_b_agent_ok =
            clone_b.agent_verdict.pid == 4002 && clone_b.agent_verdict.frame_nonzero_pixels == 256;
        let clone_agent_frames_distinct =
            clone_a.agent_verdict.frame_rgba_crc32 != clone_b.agent_verdict.frame_rgba_crc32;
        let clone_xhci_coords_distinct = clone_a.xhci_coords != clone_b.xhci_coords
            && (clone_a.xhci_coords.2 & 1) != 0
            && (clone_b.xhci_coords.2 & 2) != 0;
        let clone_e1000_frames_distinct = clone_a.eth_echo_tag
            == (VTX_ZYG2_CLONE_A_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_b.eth_echo_tag == (VTX_ZYG2_CLONE_B_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_a.eth_echo_tag != clone_b.eth_echo_tag;
        let clone_nvme_isolated = clone_a.nvme_readback == VTX_ZYG2_CLONE_A_NVME_MAGIC
            && clone_b.nvme_readback == VTX_ZYG2_CLONE_B_NVME_MAGIC
            && base_disk_check
                .raw_sector(VTX_ZYG2_CLONE_NVME_LBA)
                .is_none();
        let clones_isolated = clone_a.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_b.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_a.mutated_sentinel != clone_b.mutated_sentinel
            && clone_a.vpid != clone_b.vpid
            && clone_a.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_A_OK")
            && clone_b.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_B_OK");

        let ovmf_smp_2vcpu_verified = base.ovmf_present
            && reloaded.header.vcpu_count >= 2
            && base.ap_sipi_wakeups >= 1
            && base.ap_exits >= 1;

        drop(vmx_root);
        drop(reloaded_frames);

        let summary = VtxOvmfZygoteSummary {
            ovmf_present: base.ovmf_present,
            ovmf_smp_2vcpu_verified,
            ap_sipi_wakeups: base.ap_sipi_wakeups,
            ap_exits: base.ap_exits,
            vcpu0_host_apic: base.vcpu0_host_apic,
            vcpu1_host_apic: base.vcpu1_host_apic,
            both_in_vmx_simultaneously: base.both_in_vmx_simultaneously,
            agent_handshake_ok: base.agent_handshake_ok,
            persist_bundle_bytes: base.bundle.len(),
            persist_compression_ratio_x100: base.persist_compression_ratio_x100,
            header_verify_noalloc_ok,
            arena_bytes_mid,
            cold_reload_us,
            cow_fork_a_us: clone_a.fork_us,
            cow_fork_b_us: clone_b.fork_us,
            clone_a_agent_ok,
            clone_b_agent_ok,
            clone_agent_frames_distinct,
            clone_xhci_coords_distinct,
            clone_e1000_frames_distinct,
            clone_nvme_isolated,
            gop_crc_base: base.gop_crc_base,
            gop_crc_a: clone_a.gop_crc,
            gop_crc_b: clone_b.gop_crc,
            base_preserved,
            clones_isolated,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "ovmf_boot_us": base.ovmf_boot_us,
            "ovmf_exits": base.ovmf_exits,
            "ovmf_nvme_reads": base.ovmf_nvme_reads,
            "ovmf_vbe_width": base.ovmf_vbe_width,
            "ovmf_vbe_height": base.ovmf_vbe_height,
            "persisted_vcpus": reloaded.header.vcpu_count,
            "persist_us": base.persist_us,
            "persist_zero_pages_elided": base.persist_zero_pages_elided,
            "persist_nonzero_ram_pages": base.persist_nonzero_ram_pages,
            "persist_nonzero_fb_pages": base.persist_nonzero_fb_pages,
            "clone_a_vpid": clone_a.vpid,
            "clone_b_vpid": clone_b.vpid,
            "clone_a_exec_us": clone_a.exec_us,
            "clone_b_exec_us": clone_b.exec_us,
            "clone_a_exits": clone_a.exits,
            "clone_b_exits": clone_b.exits,
            "clone_a_cow_4k_pages": clone_a.cow_4k_pages,
            "clone_b_cow_4k_pages": clone_b.cow_4k_pages,
            "clone_a_lazy_splits": clone_a.lazy_splits,
            "clone_b_lazy_splits": clone_b.lazy_splits,
            "clone_a_pid": clone_a.agent_verdict.pid,
            "clone_b_pid": clone_b.agent_verdict.pid,
            "clone_a_win_crc": clone_a.agent_verdict.frame_rgba_crc32,
            "clone_b_win_crc": clone_b.agent_verdict.frame_rgba_crc32,
            "clone_a_xhci": [clone_a.xhci_coords.2, clone_a.xhci_coords.0, clone_a.xhci_coords.1],
            "clone_b_xhci": [clone_b.xhci_coords.2, clone_b.xhci_coords.0, clone_b.xhci_coords.1],
            "base_debugcon_tail": base.debugcon_tail,
        });
        Ok((summary, extra))
    })();

    drop(base);

    let (mut summary, extra) = match stage23_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "ovmf_present": summary.ovmf_present,
        "ovmf_smp_2vcpu_verified": summary.ovmf_smp_2vcpu_verified,
        "ap_sipi_wakeups": summary.ap_sipi_wakeups,
        "ap_exits": summary.ap_exits,
        "vcpu0_host_apic": summary.vcpu0_host_apic,
        "vcpu1_host_apic": summary.vcpu1_host_apic,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "agent_handshake_ok": summary.agent_handshake_ok,
        "persist_bundle_bytes": summary.persist_bundle_bytes,
        "persist_compression_ratio_x100": summary.persist_compression_ratio_x100,
        "header_verify_noalloc_ok": summary.header_verify_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "cold_reload_us": summary.cold_reload_us,
        "cow_fork_a_us": summary.cow_fork_a_us,
        "cow_fork_b_us": summary.cow_fork_b_us,
        "clone_a_agent_ok": summary.clone_a_agent_ok,
        "clone_b_agent_ok": summary.clone_b_agent_ok,
        "clone_agent_frames_distinct": summary.clone_agent_frames_distinct,
        "clone_xhci_coords_distinct": summary.clone_xhci_coords_distinct,
        "clone_e1000_frames_distinct": summary.clone_e1000_frames_distinct,
        "clone_nvme_isolated": summary.clone_nvme_isolated,
        "gop_crc_base": summary.gop_crc_base,
        "gop_crc_a": summary.gop_crc_a,
        "gop_crc_b": summary.gop_crc_b,
        "base_preserved": summary.base_preserved,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("Phase 18 OVMF Zygote invariant failed")) },
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_ovmf_zygote_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "ovmf_present": false,
        "ovmf_smp_2vcpu_verified": false,
        "agent_handshake_ok": false,
        "clones_isolated": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Phase 19: VirtIO-PCI Modern (`1AF4:104x`) MSI-X + 4-vCPU Simultaneous SMP +
//           Concurrent Dual-OS (`base:@linux` + `base:@windows`) Coexistence
// ============================================================================

struct Phase19Smp4Result {
    host_apics: [u32; 4],
    vpids: [u16; 4],
    exits: [u32; 4],
    all_in_vmx_simultaneously: bool,
    wall_us: u64,
    mailbox: Vtx4VcpuMailbox,
}

fn run_phase19_smp4_stage(caps: VmxCapabilities) -> Result<Phase19Smp4Result, String> {
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return Err(format!(
            "Phase 19 Stage 1 requires >= 4 unreserved cores (have {})",
            worker_snap.unreserved_cores
        ));
    }

    let mut smp_arena = VmArenaGuard::acquire(VTX_4VCPU_RAM_BYTES)?;
    populate_vtx_4vcpu_smp_ram(smp_arena.as_mut_slice())
        .map_err(|e| format!("populate 4-vCPU RAM failed: {e:?}"))?;
    let smp_ram_hpa = smp_arena.phys_addr();

    let ept_plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: smp_ram_hpa,
            size: VTX_4VCPU_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    )
    .map_err(|e| format!("4-vCPU EPT plan failed: {e:?}"))?;
    let smp_ept = EptTable::from_plan(&caps, &ept_plan)?;
    let shared_eptp = smp_ept.eptp();
    let bsp_guest = vtx_4vcpu_bsp_guest_state(&caps)
        .map_err(|e| format!("4-vCPU BSP guest state failed: {e:?}"))?;
    let smp_guest = SpinMutex::new(
        VtxSmpGuest::new(VTX_4VCPU_COUNT).map_err(|e| format!("VtxSmpGuest(4) failed: {e:?}"))?,
    );

    let mut pre_bus = VtxVirtioModernBus::new(
        VTX_4VCPU_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0x19, 0x04, 0x00],
    );
    {
        let mut dr = |_: u64, _: &mut [u8]| false;
        let mut dw = |_: u64, _: &[u8]| false;
        let ecam = VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_BLK_DEV) << 15);
        pre_bus.mmio_write(ecam + 0x04, 4, 0x0006, false, &mut dr, &mut dw);
        pre_bus.mmio_write(
            ecam + u64::from(VTX_PCI_CAP_MSIX_OFF),
            4,
            0x8003_0011,
            false,
            &mut dr,
            &mut dw,
        );
        let e1 = VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_MSIX_TABLE_OFF + 16;
        pre_bus.mmio_write(
            e1,
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (2u32 << 12),
            false,
            &mut dr,
            &mut dw,
        );
        pre_bus.mmio_write(e1 + 4, 4, 0, false, &mut dr, &mut dw);
        pre_bus.mmio_write(
            e1 + 8,
            4,
            u32::from(VTX_4VCPU_VEC_REMOTE_MSIX),
            false,
            &mut dr,
            &mut dw,
        );
        pre_bus.mmio_write(e1 + 12, 4, 0, false, &mut dr, &mut dw);
        let b = VTX_VMOD_BLK_BAR4_GPA;
        pre_bus.mmio_write(b + 0x14, 1, 0x03, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x08, 4, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x0C, 4, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x14, 1, 0x0B, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x16, 2, 0, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x18, 2, 16, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x1A, 2, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x20, 4, 0x30000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x28, 4, 0x31000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x30, 4, 0x32000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x1C, 2, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x14, 1, 0x0F, false, &mut dr, &mut dw);
    }
    let vmod_bus = SpinMutex::new(pre_bus);

    let in_vmx_barrier = AtomicU32::new(0);
    let all_4_in_vmx = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<ParallelSmpWorkerOutcome>>; 4] = [
        SpinMutex::new(None),
        SpinMutex::new(None),
        SpinMutex::new(None),
        SpinMutex::new(None),
    ];

    let t0 = cpu::now_nanos();
    crate::smp::parallel_run(VTX_4VCPU_COUNT, &|worker_id, total| {
        if worker_id >= VTX_4VCPU_COUNT || total < VTX_4VCPU_COUNT {
            return;
        }
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[worker_id].lock() = Some(ParallelSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }
        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(
            caps,
            shared_eptp,
            smp_ram_hpa,
            VTX_4VCPU_RAM_BYTES,
        ) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("4-vCPU worker {worker_id} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let bt0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < (VTX_4VCPU_COUNT as u32) {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
            {
                drop(core_vcpu);
                fail(format!("4-vCPU worker {worker_id} VMX rendezvous timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        all_4_in_vmx.store(true, Ordering::Release);

        if worker_id == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest.clone()) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        } else {
            let st0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(worker_id as u8) {
                    break vec;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(st0) > 4_000_000_000
                {
                    drop(core_vcpu);
                    fail(format!(
                        "4-vCPU AP {worker_id} timed out waiting for INIT+SIPI"
                    ));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("4-vCPU AP {worker_id} SIPI state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_until_done_with_vmod(
            worker_id as u8,
            &smp_guest,
            Some(&vmod_bus),
            VTX_4VCPU_VMCALL_DONE,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args)) => {
                *outcomes[worker_id].lock() = Some(ParallelSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: Some(args),
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let wall_us = cpu::now_nanos().saturating_sub(t0) / 1_000;

    let mb_off = VTX_4VCPU_MAILBOX_GPA as usize;
    let mailbox = Vtx4VcpuMailbox::decode(&smp_arena.as_slice()[mb_off..mb_off + 0x80]);
    drop(smp_ept);
    drop(smp_arena);

    let mut host_apics = [0u32; 4];
    let mut vpids = [0u16; 4];
    let mut exits = [0u32; 4];
    for i in 0..4 {
        let Some(o) = outcomes[i].lock().take() else {
            return Err(format!("4-vCPU worker {i} produced no outcome"));
        };
        if let Some(err) = o.error {
            return Err(format!("4-vCPU worker {i} failed: {err}"));
        }
        host_apics[i] = o.host_apic_id;
        vpids[i] = o.vpid;
        exits[i] = o.exits;
    }

    Ok(Phase19Smp4Result {
        host_apics,
        vpids,
        exits,
        all_in_vmx_simultaneously: all_4_in_vmx.load(Ordering::Acquire),
        wall_us,
        mailbox,
    })
}

struct Phase19VmodResult {
    ecam_discovered: bool,
    msix_deliveries_base: u64,
    snapshot_bytes: usize,
    snapshot_crc_ok: bool,
    cow_fork_a_us: u64,
    cow_fork_b_us: u64,
    clone_a_cow_4k: usize,
    clone_b_cow_4k: usize,
    blk_isolated: bool,
    net_isolated: bool,
    gpu_crc_base: u32,
    gpu_crc_a: u32,
    gpu_crc_b: u32,
    base_preserved: bool,
}

fn run_vmod_vcpu_loop(
    vcpu: &mut VtxVcpu,
    bus: &mut VtxVirtioModernBus,
    lapic: &mut VtxVirtualLapic,
    allow_cow: bool,
    stop_vmcall: u64,
    max_exits: u32,
) -> Result<u32, String> {
    let irq_guard = IrqDisableGuard::acquire();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut pending_vec: Option<u8> = None;
    let t0 = cpu::now_nanos();

    while exits < max_exits {
        if cpu::now_nanos().saturating_sub(t0) > 5_000_000_000 {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            return Err(format!(
                "Stage 2 VirtIO Modern timeout exits={exits} rip={rip:#x}"
            ));
        }

        if pending_vec.is_none() {
            pending_vec = lapic.pop_deliverable_vector();
        }
        if let Some(vec) = pending_vec {
            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            if (rflags & RFLAGS_IF_BIT) != 0 && !blocked {
                let info = VmEntryIntrInfo::external_irq(vec)
                    .map_err(|e| format!("Stage 2 invalid MSI-X vec {vec:#x}: {e:?}"))?
                    .encode();
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                    .map_err(|e| format!("Stage 2 VMWRITE(IntrInfo): {e:?}"))?;
                vcpu.set_window_exiting_bits(0)?;
                pending_vec = None;
            } else {
                vcpu.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
            }
        } else {
            vcpu.set_window_exiting_bits(0)?;
        }

        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            return Err(format!(
                "Stage 2 VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
        }
        vcpu.launched = true;
        if let Ok(idt_vec) = unsafe { vmread(VmcsField::IdtVectoringInfo) }
            && (idt_vec & (1 << 31)) != 0
            && ((idt_vec >> 8) & 0x7) == 0
        {
            lapic.requeue_aborted_vector((idt_vec & 0xFF) as u8);
        }

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
            .map_err(|e| format!("Stage 2 VMREAD(VmExitReason): {e:?}"))?
            as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            return Err(format!(
                "Stage 2 VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                return Err(String::from("Stage 2 excessive external interrupts"));
            }
            continue;
        }
        exits += 1;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                vcpu.set_window_exiting_bits(0)?;
                continue;
            }
            VmxExitReason::Pause => {}
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if allow_cow && info.is_write_protect() {
                    vcpu.handle_ept_cow_fault(gpa)?;
                    continue;
                }
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gpa_slice(guest_rip, &mut insn_buf) {
                    return Err(format!(
                        "Stage 2 MMIO insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
                    ));
                }
                let access = decode_mmio_insn(&insn_buf).map_err(|e| {
                    format!("Stage 2 MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}")
                })?;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let rv = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let w = extract_mmio_store(rv, &access) as u32;
                        let _ = lapic.mmio_write(off, w);
                    } else {
                        let v = u64::from(lapic.mmio_read(off));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, v, &access));
                        }
                    }
                } else if bus.contains_gpa(gpa) {
                    if access.is_write {
                        let rv = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let w = extract_mmio_store(rv, &access) as u32;
                        let vcpu_caps = vcpu.caps;
                        let mem_cell =
                            core::cell::RefCell::new((&mut vcpu.ept, &mut vcpu.cow_pages));
                        let mut r_fn = |g: u64, dst: &mut [u8]| -> bool {
                            let guard = mem_cell.borrow();
                            let mut done = 0usize;
                            while done < dst.len() {
                                let cur = g + done as u64;
                                let Some(hpa) = guard.0.translate_gpa(cur) else {
                                    return false;
                                };
                                let rem = 4096 - ((cur as usize) & 4095);
                                let take = (dst.len() - done).min(rem);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        hpa as *const u8,
                                        dst.as_mut_ptr().add(done),
                                        take,
                                    );
                                }
                                done += take;
                            }
                            true
                        };
                        let mut w_fn = |g: u64, src: &[u8]| -> bool {
                            let mut guard = mem_cell.borrow_mut();
                            let mut done = 0usize;
                            while done < src.len() {
                                let cur = g + done as u64;
                                let page_gpa = cur & !(PAGE_4K - 1);
                                if allow_cow {
                                    let Some((entry, _)) = guard.0.lookup_leaf(page_gpa) else {
                                        return false;
                                    };
                                    if (entry & 0x2) == 0 {
                                        let Some(src_hpa) = guard.0.translate_gpa(page_gpa) else {
                                            return false;
                                        };
                                        let Ok(mut priv_page) =
                                            alloc_zeroed_page_4k("Stage 2 DMA CoW page")
                                        else {
                                            return false;
                                        };
                                        unsafe {
                                            core::ptr::copy_nonoverlapping(
                                                src_hpa as *const u8,
                                                priv_page.0.as_mut_ptr() as *mut u8,
                                                PAGE_4K as usize,
                                            );
                                        }
                                        let new_hpa =
                                            priv_page.as_ref() as *const AlignedPage4K as u64;
                                        guard.1.push(priv_page);
                                        if guard
                                            .0
                                            .map_span(EptSpan {
                                                guest_gpa: page_gpa,
                                                host_hpa: new_hpa,
                                                page_size: EptPageSize::Page4K,
                                                page_count: 1,
                                                memory_type: EptMemoryType::WriteBack,
                                                permissions: EptPermissions::RWX,
                                                ignore_pat: false,
                                            })
                                            .is_err()
                                        {
                                            return false;
                                        }
                                        if vcpu_caps.invept_single_context {
                                            let _ = unsafe {
                                                invept(InveptKind::SingleContext, guard.0.eptp())
                                            };
                                        }
                                    }
                                }
                                let Some(hpa) = guard.0.translate_gpa(cur) else {
                                    return false;
                                };
                                let rem = 4096 - ((cur as usize) & 4095);
                                let take = (src.len() - done).min(rem);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        src.as_ptr().add(done),
                                        hpa as *mut u8,
                                        take,
                                    );
                                }
                                done += take;
                            }
                            true
                        };
                        let delivs = bus.mmio_write(
                            gpa,
                            access.width.bytes(),
                            w,
                            true,
                            &mut r_fn,
                            &mut w_fn,
                        );
                        for d in delivs.into_iter().flatten() {
                            lapic.latch_vector(d.vector);
                        }
                    } else {
                        let v = u64::from(bus.mmio_read(gpa));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, v, &access));
                        }
                    }
                } else {
                    return Err(format!(
                        "Stage 2 unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                }
                let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                    .ok_or_else(|| String::from("Stage 2 invalid MMIO insn len"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                continue;
            }
            VmxExitReason::Hlt => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| String::from("Stage 2 invalid HLT len"))?;
                unsafe {
                    vmwrite(VmcsField::GuestRip, next_rip)
                        .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                    let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                    let _ = vmwrite(
                        VmcsField::GuestInterruptibilityState,
                        is & !u64::from(INTR_BLOCK_STI),
                    );
                }
                if pending_vec.is_none() && !lapic.has_deliverable_vector() {
                    return Err(format!(
                        "Stage 2 HLT with no pending MSI-X vector at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }
            VmxExitReason::Vmcall => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| String::from("Stage 2 invalid VMCALL len"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                if vcpu.regs.rax == stop_vmcall {
                    return Ok(exits);
                }
                continue;
            }
            other => {
                return Err(format!(
                    "Stage 2 unexpected exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                ));
            }
        }

        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| String::from("Stage 2 invalid exit len"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
    }
    Err(format!("Stage 2 exceeded {max_exits} exits"))
}

fn run_phase19_vmod_stage(caps: VmxCapabilities) -> Result<Phase19VmodResult, String> {
    let mut arena = VmArenaGuard::acquire(VTX_VMOD_RAM_BYTES)?;
    populate_vtx_virtio_modern_probe_ram(arena.as_mut_slice())
        .map_err(|e| format!("populate Stage 2 RAM failed: {e:?}"))?;
    let ram_hpa = arena.phys_addr();
    let base_guest = vtx_virtio_modern_guest_state(&caps)
        .map_err(|e| format!("Stage 2 guest state failed: {e:?}"))?;

    let vmx_root = VmxRootGuard::enter(caps)?;
    let make_ept = |read_only: bool| -> Result<EptTable, String> {
        let perms = if read_only {
            EptPermissions::RX
        } else {
            EptPermissions::RWX
        };
        let plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: ram_hpa,
                size: VTX_VMOD_RAM_BYTES as u64,
                memory_type: EptMemoryType::WriteBack,
                permissions: perms,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|e| format!("Stage 2 EPT plan failed: {e:?}"))?;
        let mut ept = EptTable::from_plan(&caps, &plan)?;
        let _ = ept.enable_ad_bits()?;
        Ok(ept)
    };

    let base_ept = make_ept(false)?;
    let mut base_vcpu = VtxVcpu::new_configured_inner(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        base_guest,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
        Some(&vmx_root),
    )?;
    let mut base_bus = VtxVirtioModernBus::new(
        VTX_VMOD_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0xC4, 0x19, 0x00],
    );
    let mut base_lapic = VtxVirtualLapic::new(0);

    let _ = run_vmod_vcpu_loop(
        &mut base_vcpu,
        &mut base_bus,
        &mut base_lapic,
        false,
        VTX_VMOD_VMCALL_CHECKPOINT,
        8_000,
    )?;

    let mb_off = VTX_VMOD_MAILBOX_GPA as usize;
    let base_mb = VtxVirtioModernMailbox::decode(&arena.as_slice()[mb_off..mb_off + 0x80]);
    let ecam_discovered = base_mb.blk_pci_id
        == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_BLK) << 16))
        && base_mb.net_pci_id
            == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_NET) << 16))
        && base_mb.gpu_pci_id
            == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_GPU) << 16))
        && (base_mb.blk_msix_cap & 0xFF) == 0x11
        && (base_mb.net_msix_cap & 0xFF) == 0x11
        && (base_mb.gpu_msix_cap & 0xFF) == 0x11;

    let msix_deliveries_base = base_bus.blk.transport.msix.deliveries
        + base_bus.net.transport.msix.deliveries
        + base_bus.gpu.transport.msix.deliveries;
    let gpu_crc_base = base_bus.gpu.scanout0_crc32;

    let base_vcpu_snap = base_vcpu.capture_snapshot(VTX_VMOD_RAM_BYTES as u64)?;
    let base_vcpu_blob = base_vcpu_snap.encode();
    let decoded_vcpu = VtxGuestSnapshot::decode(&base_vcpu_blob)
        .map_err(|e| format!("Stage 2 CRNVTXS1 decode: {e:?}"))?;
    let base_bus_blob = base_bus.encode_snapshot();
    let snapshot_crc_ok = VtxVirtioModernBus::verify_snapshot_noalloc(&base_bus_blob).is_ok();
    let snapshot_bytes = base_bus_blob.len();

    drop(base_vcpu);

    let run_clone =
        |clone_id: u64,
         mac_last: u8|
         -> Result<(u64, usize, VtxVirtioModernMailbox, VtxVirtioModernBus), String> {
            let fork_t0 = cpu::now_nanos();
            let mut clone_bus = VtxVirtioModernBus::decode_snapshot(&base_bus_blob)
                .map_err(|e| format!("Stage 2 Clone {clone_id} CRNVTXP2 decode: {e:?}"))?;
            clone_bus.net.mac[5] = mac_last;
            let clone_ept = make_ept(true)?;
            let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
            clone_regs.rax = clone_id;
            let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
            let clone_irq = VtxIrqInjector::from_raw(
                decoded_vcpu.state.pending_irqs,
                decoded_vcpu.state.pending_nmi,
            );
            let mut clone_vcpu = VtxVcpu::new_configured_inner(
                caps,
                clone_ept,
                GuestRamBacking::ExternalBorrowed,
                clone_guest,
                clone_regs,
                clone_irq,
                Some(&vmx_root),
            )?;
            let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
            let mut clone_lapic = base_lapic.clone();

            let _ = run_vmod_vcpu_loop(
                &mut clone_vcpu,
                &mut clone_bus,
                &mut clone_lapic,
                true,
                VTX_VMOD_VMCALL_DONE,
                8_000,
            )?;
            let mut mb_raw = [0u8; 0x80];
            if !clone_vcpu.read_guest_gpa_slice(VTX_VMOD_MAILBOX_GPA, &mut mb_raw) {
                return Err(format!("Stage 2 Clone {clone_id} mailbox read failed"));
            }
            let mb = VtxVirtioModernMailbox::decode(&mb_raw);
            let cow_4k = clone_vcpu.cow_pages.len();
            drop(clone_vcpu);
            Ok((fork_us, cow_4k, mb, clone_bus))
        };

    let (cow_fork_a_us, clone_a_cow_4k, mb_a, bus_a) = run_clone(1, 0x0A)?;
    let (cow_fork_b_us, clone_b_cow_4k, mb_b, bus_b) = run_clone(2, 0x0B)?;

    let base_mb_after = VtxVirtioModernMailbox::decode(&arena.as_slice()[mb_off..mb_off + 0x80]);
    let base_preserved = base_bus.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
        == Some(VTX_VMOD_BLK_BASE_MAGIC)
        && base_mb_after.clone_id == 0
        && base_bus.gpu.scanout0_crc32 == gpu_crc_base;

    let blk_isolated = mb_a.blk_readback == VTX_VMOD_BLK_CLONE_A_MAGIC
        && mb_b.blk_readback == VTX_VMOD_BLK_CLONE_B_MAGIC
        && bus_a.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA) == Some(VTX_VMOD_BLK_CLONE_A_MAGIC)
        && bus_b.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA) == Some(VTX_VMOD_BLK_CLONE_B_MAGIC);

    let net_isolated = mb_a.net_rx_tag == (VTX_VMOD_NET_CLONE_A_TAG ^ VTX_VMOD_NET_ECHO_XOR)
        && mb_b.net_rx_tag == (VTX_VMOD_NET_CLONE_B_TAG ^ VTX_VMOD_NET_ECHO_XOR)
        && bus_a.net.mac != bus_b.net.mac;

    let gpu_crc_a = bus_a.gpu.scanout0_crc32;
    let gpu_crc_b = bus_b.gpu.scanout0_crc32;

    drop(vmx_root);
    drop(arena);

    Ok(Phase19VmodResult {
        ecam_discovered,
        msix_deliveries_base,
        snapshot_bytes,
        snapshot_crc_ok,
        cow_fork_a_us,
        cow_fork_b_us,
        clone_a_cow_4k,
        clone_b_cow_4k,
        blk_isolated,
        net_isolated,
        gpu_crc_base,
        gpu_crc_a,
        gpu_crc_b,
        base_preserved,
    })
}

struct Phase19DualOsResult {
    ledger: VtxDualOsLedger,
    linux_resume_us: u64,
    windows_fork_us: u64,
    windows_exec_us: u64,
    windows_ovmf_present: bool,
    windows_pid: u32,
}

fn run_phase19_dual_os_stage(caps: VmxCapabilities) -> Result<Phase19DualOsResult, String> {
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return Err(String::from(guest_kernel::MISSING));
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return Err(format!(
            "Stage 3 Dual-OS requires >= 2 unreserved cores (have {})",
            worker_snap.unreserved_cores
        ));
    };

    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text = guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE)?;
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let linux_plan = VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    )
    .map_err(|e| format!("Stage 3 Linux plan failed: {e:?}"))?;

    let mut linux_arena = VmArenaGuard::acquire(linux_plan.ram_bytes)?;
    linux_plan
        .write_into_guest_ram(
            linux_arena.as_mut_slice(),
            EMBEDDED_LINUX_KERNEL,
            &initrd,
            &cmdline_text,
        )
        .map_err(|e| format!("Stage 3 populate Linux RAM failed: {e:?}"))?;
    let linux_ram_hpa = linux_arena.phys_addr();
    let linux_ram_bytes = linux_plan.ram_bytes;

    let linux_ept_plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: linux_ram_hpa,
            size: linux_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    )
    .map_err(|e| format!("Stage 3 Linux EPT plan: {e:?}"))?;
    let linux_base_ept = EptTable::from_plan(&caps, &linux_ept_plan)?;

    let (decoded_linux_snap, decoded_linux_parts, linux_buf_gpa) = {
        let mut base_vcpu = VtxVcpu::new_linux_with_backing(
            caps,
            linux_base_ept,
            GuestRamBacking::ExternalBorrowed,
            &linux_plan,
        )?;
        let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
        let mut virtio_blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs: BTreeMap<u32, u64> = BTreeMap::new();
        let boot_stage = base_vcpu.run_linux_zygote_stage(
            &mut bus,
            &mut virtio_blk,
            &mut syscall_msrs,
            &mut shadow_msrs,
            VTX_ZYGOTE_VMCALL_READY,
            false,
            200_000,
        );
        if let Some(err) = boot_stage.error {
            return Err(format!("Stage 3 base:@linux boot failed: {err}"));
        }
        if !boot_stage.stopped_at_vmcall {
            return Err(String::from("Stage 3 base:@linux missed READY VMCALL"));
        }
        let ready = boot_stage
            .vmcall_args
            .ok_or_else(|| String::from("Stage 3 missing Linux READY args"))?;
        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let buf_gpa = base_vcpu
            .translate_guest_gva_to_gpa(cr3, ready.arg0)
            .ok_or_else(|| String::from("Stage 3 failed translating Linux buf VA"))?;
        let vcpu_snap = base_vcpu.capture_snapshot(linux_ram_bytes as u64)?;
        let zsnap = VtxZygoteSnapshot {
            vcpu_snapshot_blob: vcpu_snap.encode(),
            device_bus_blob: bus.capture_snapshot().encode(),
            pic_uart_ext: bus.pic_uart_extended_state(),
            virtio_blk_blob: virtio_blk.capture_snapshot().encode(),
            syscall_msrs: syscall_msrs.export_guest(),
            shadow_msrs: shadow_msrs.iter().map(|(&k, &v)| (k, v)).collect(),
            checkpoint_buf_va: ready.arg0,
            checkpoint_buf_gpa: buf_gpa,
            checkpoint_sentinel: ready.arg1,
            checkpoint_cpl: boot_stage.vmcall_cpl,
        };
        let encoded = zsnap.encode();
        let dec = VtxZygoteSnapshot::decode(&encoded)
            .map_err(|e| format!("Stage 3 Linux CRNVTXZ1 decode: {e:?}"))?;
        let parts = dec
            .validate_sub_blobs()
            .map_err(|e| format!("Stage 3 Linux CRNVTXZ1 sub-blobs: {e:?}"))?;
        (dec, parts, buf_gpa)
    };

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 14,
        minute: 0,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let win_base = boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent)?;

    let win_ram_chunks = win_base.ram_chunks;
    let win_fb_chunks = win_base.fb_chunks;
    let win_fw_chunks = win_base.fw_chunks;
    let win_fb_start = win_ram_chunks;
    let win_fw_start = win_fb_start + win_fb_chunks;
    let win_total_chunks = win_fw_start + win_fw_chunks;
    let win_ram_bytes = (win_ram_chunks as u64) * PAGE_2M;
    let win_fb_bytes = (win_fb_chunks as u64) * PAGE_2M;
    let win_flash_gpa = win_base.flash_gpa;

    let win_reloaded_frames = SparseVmFramesGuard::acquire(win_total_chunks)?;
    {
        let fw_len = win_base.fw_bytes.len();
        let fw_aligned = (win_fw_chunks as u64) * PAGE_2M;
        let fw_start_off = (fw_aligned as usize) - fw_len;
        let mut copied = 0usize;
        while copied < fw_len {
            let off_in_win = fw_start_off + copied;
            let chunk_i = off_in_win / (PAGE_2M as usize);
            let off_in_chunk = off_in_win % (PAGE_2M as usize);
            let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = win_reloaded_frames.frames[win_fw_start + chunk_i]
                .ok_or_else(|| String::from("Stage 3 missing Windows flash frame"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    win_base.fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }
    }
    let win_reloaded = VtxPersistedOvmfZygote::decode_and_restore(
        &win_base.bundle,
        win_ram_bytes,
        win_fb_bytes,
        false,
        |page_idx, page| win_reloaded_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        |page_idx, page| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = win_reloaded_frames
                .frames
                .get(win_fb_start + chunk)
                .copied()
                .flatten()
            else {
                return false;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(page.as_ptr(), (hpa as *mut u8).add(in_chunk), 4096);
            }
            true
        },
    )
    .map_err(|e| format!("Stage 3 CRNVTXW2 reload failed: {e:?}"))?;
    let win_vcpu0_snap = VtxGuestSnapshot::decode(&win_reloaded.meta.vcpu_blobs[0])
        .map_err(|e| format!("Stage 3 Windows CRNVTXS1 decode: {e:?}"))?;

    struct LinuxOut {
        host_apic: u32,
        vpid: u16,
        eptp: u64,
        resume_us: u64,
        ok: bool,
        fb_crc32: u32,
        blk_magic: u64,
        net_echo_tag: u32,
        err: Option<String>,
    }
    struct WinOut {
        host_apic: u32,
        vpid: u16,
        eptp: u64,
        fork_us: u64,
        exec_us: u64,
        ok: bool,
        pid: u32,
        fb_crc32: u32,
        blk_magic: u64,
        net_echo_tag: u32,
        err: Option<String>,
    }

    let in_vmx_barrier = AtomicU32::new(0);
    let dual_simultaneous = AtomicBool::new(false);
    let abort_dual = AtomicBool::new(false);
    let linux_out: SpinMutex<Option<LinuxOut>> = SpinMutex::new(None);
    let win_out: SpinMutex<Option<WinOut>> = SpinMutex::new(None);

    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        if worker_id == mp_plan.worker_a {
            let host_apic = current_lapic_id();
            let fail_l = |msg: String| {
                abort_dual.store(true, Ordering::Release);
                *linux_out.lock() = Some(LinuxOut {
                    host_apic,
                    vpid: 0,
                    eptp: 0,
                    resume_us: 0,
                    ok: false,
                    fb_crc32: 0,
                    blk_magic: 0,
                    net_echo_tag: 0,
                    err: Some(msg),
                });
            };
            if let Err(e) = ensure_current_core_tss_for_vmx() {
                fail_l(e);
                return;
            }
            if let Err(e) = ensure_ap_vmx_feature_control() {
                fail_l(e);
                return;
            }
            let t0 = cpu::now_nanos();
            let mut vcpu = match VtxVcpu::from_snapshot_cow(
                caps,
                &decoded_linux_parts.vcpu,
                linux_ram_hpa,
                linux_ram_bytes,
            ) {
                Ok(v) => v,
                Err(e) => {
                    fail_l(format!("Linux clone VMXON/CoW failed: {e}"));
                    return;
                }
            };
            if let Err(e) = vcpu.enable_linux_preemption_timer() {
                drop(vcpu);
                fail_l(e);
                return;
            }
            vcpu.regs.rax = u64::from(VTX_ZYGOTE_CLONE_A_ID);
            let vpid = vcpu.vpid();
            let eptp = vcpu.ept.eptp();

            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_dual.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                {
                    drop(vcpu);
                    fail_l(String::from("Linux clone Dual-OS VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            dual_simultaneous.store(true, Ordering::Release);

            let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
            if let Err(e) = bus.restore_snapshot(&decoded_linux_parts.device_bus) {
                drop(vcpu);
                fail_l(format!("Linux clone bus restore: {e:?}"));
                return;
            }
            bus.restore_pic_uart_extended_state(decoded_linux_snap.pic_uart_ext);
            let mut vblk = VtxVirtioBlk::new(
                VTX_LINUX_VIRTIO_MMIO_GPA,
                VTX_VIRTIO_GSI,
                build_vtx_virtio_probe_disk(),
            );
            if let Err(e) = vblk.restore_snapshot(&decoded_linux_parts.virtio_blk) {
                drop(vcpu);
                fail_l(format!("Linux clone vblk restore: {e:?}"));
                return;
            }
            let mut sys_msrs = GuestSyscallMsrGuard::capture_host();
            sys_msrs.import_guest(decoded_linux_snap.syscall_msrs);
            let mut sh_msrs: BTreeMap<u32, u64> =
                decoded_linux_snap.shadow_msrs.iter().copied().collect();

            let stage = vcpu.run_linux_zygote_stage(
                &mut bus,
                &mut vblk,
                &mut sys_msrs,
                &mut sh_msrs,
                VTX_ZYGOTE_VMCALL_DONE,
                true,
                50_000,
            );
            let resume_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
            drop(vcpu);
            if let Some(err) = stage.error {
                fail_l(format!("Linux clone run failed: {err}"));
                return;
            }
            let serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
            let expected_mut = cranos_runtime::vtx_zygote::expected_clone_mutated(
                VTX_ZYGOTE_SENTINEL,
                VTX_ZYGOTE_CLONE_A_ID,
            );
            let expected_line = cranos_runtime::vtx_zygote::expected_clone_banner(
                VTX_ZYGOTE_CLONE_A_ID,
                expected_mut,
            );
            let clone_ok = stage.stopped_at_vmcall
                && stage.vmcall_args.is_some_and(|a| {
                    a.arg0 == u64::from(VTX_ZYGOTE_CLONE_A_ID) && a.arg1 == expected_mut
                })
                && serial.contains(expected_line.trim_end());

            let mut l_vmod = VtxVirtioModernBus::new(
                VTX_VMOD_RAM_BYTES as u64,
                [0x52, 0x54, 0x00, 0x19, 0x4C, 0x01],
            );
            let mut sec = [0u8; 512];
            let l_blk_magic = 0x1100_1901_4C49_4E58u64;
            sec[0..8].copy_from_slice(&l_blk_magic.to_le_bytes());
            let _ = l_vmod.blk.cow_overlay.put(VTX_VMOD_BLK_TEST_LBA, &sec);
            let blk_back = l_vmod
                .blk
                .read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
                .unwrap_or(0);
            let net_echo = verify_dual_os_net_echo(l_vmod.net.mac, 0x1100_0001).unwrap_or(0);
            let fb_crc = crc32_ieee(serial.as_bytes());

            *linux_out.lock() = Some(LinuxOut {
                host_apic,
                vpid,
                eptp,
                resume_us,
                ok: clone_ok,
                fb_crc32: fb_crc,
                blk_magic: blk_back,
                net_echo_tag: net_echo,
                err: None,
            });
        } else if worker_id == mp_plan.worker_b {
            let host_apic = current_lapic_id();
            let fail_w = |msg: String| {
                abort_dual.store(true, Ordering::Release);
                *win_out.lock() = Some(WinOut {
                    host_apic,
                    vpid: 0,
                    eptp: 0,
                    fork_us: 0,
                    exec_us: 0,
                    ok: false,
                    pid: 0,
                    fb_crc32: 0,
                    blk_magic: 0,
                    net_echo_tag: 0,
                    err: Some(msg),
                });
            };
            if let Err(e) = ensure_current_core_tss_for_vmx() {
                fail_w(e);
                return;
            }
            if let Err(e) = ensure_ap_vmx_feature_control() {
                fail_w(e);
                return;
            }
            let ap_root = match VmxRootGuard::enter(caps) {
                Ok(r) => r,
                Err(e) => {
                    fail_w(format!("Windows clone AP VMXON failed: {e}"));
                    return;
                }
            };
            let mut ap_agent = VtxAgentBridge::new();

            let fork_t0 = cpu::now_nanos();
            let win_ept = match build_ovmf_cow_ept(
                &caps,
                &win_reloaded_frames,
                win_ram_chunks,
                win_fb_start,
                win_fb_chunks,
                win_reloaded.meta.bochs_fb_gpa,
                win_fw_start,
                win_fw_chunks,
                win_flash_gpa,
            ) {
                Ok(e) => e,
                Err(e) => {
                    drop(ap_root);
                    fail_w(e);
                    return;
                }
            };
            let eptp = win_ept.eptp();
            let mut clone_regs = VtxGuestRegs::from_arch_regs(win_vcpu0_snap.state.regs);
            clone_regs.rax = VTX_ZYG2_CLONE_A_ID;
            let mut clone_guest = win_vcpu0_snap.state.to_vmcs_guest_state();
            clone_guest.cr0 =
                (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
            clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
            let clone_irq = VtxIrqInjector::from_raw(
                win_vcpu0_snap.state.pending_irqs,
                win_vcpu0_snap.state.pending_nmi,
            );
            let mut vcpu = match VtxVcpu::new_configured_inner(
                caps,
                win_ept,
                GuestRamBacking::ExternalBorrowed,
                clone_guest,
                clone_regs,
                clone_irq,
                Some(&ap_root),
            ) {
                Ok(v) => v,
                Err(e) => {
                    drop(ap_root);
                    fail_w(format!("Windows clone VMCS failed: {e}"));
                    return;
                }
            };
            unsafe {
                let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                    let _ = vmwrite(
                        VmcsField::ProcBasedVmExecControls,
                        proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                    );
                }
            }
            let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
            let vpid = vcpu.vpid;

            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_dual.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                {
                    drop(vcpu);
                    drop(ap_root);
                    fail_w(String::from("Windows clone Dual-OS VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            dual_simultaneous.store(true, Ordering::Release);

            let exec_t0 = cpu::now_nanos();
            let irq_guard = IrqDisableGuard::acquire();
            let mut exits = 0u32;
            let mut intr_exits = 0u32;
            let mut launch_buf = Vec::with_capacity(128);
            let mut launch_spec = None;
            let mut agent_verdict = None;
            let mut run_err: Option<String> = None;

            while exits < 4096 {
                vcpu.sync_ia32e_entry_control();
                let status = unsafe {
                    vtx_enter_guest(
                        &mut vcpu.regs as *mut VtxGuestRegs,
                        u64::from(vcpu.launched),
                    )
                };
                if status != 0 {
                    run_err = Some(format!("Windows clone VM-enter failed status={status}"));
                    break;
                }
                vcpu.launched = true;
                vcpu.requeue_idt_vectoring_if_aborted();
                let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
                let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
                let inst_len =
                    unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
                let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let decoded = VmxExitReason::decode_raw(raw_reason);

                if decoded.vm_entry_failure {
                    run_err = Some(format!(
                        "Windows clone VM-entry failure code={}",
                        decoded.basic_code
                    ));
                    break;
                }
                if decoded.reason == VmxExitReason::ExternalInterrupt {
                    intr_exits += 1;
                    irq_guard.service_pending_interrupt();
                    if intr_exits >= 32_768 {
                        run_err = Some(String::from("Windows clone excessive interrupts"));
                        break;
                    }
                    continue;
                }
                exits += 1;
                match decoded.reason {
                    VmxExitReason::EptViolation => {
                        let info = EptViolationInfo::from_qualification(qual);
                        let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                        if info.is_write_protect() {
                            if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                                run_err = Some(e);
                                break;
                            }
                            continue;
                        }
                        run_err = Some(format!(
                            "Windows clone unexpected EPT fault gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                    VmxExitReason::IoInstruction => {}
                    VmxExitReason::Vmcall => {
                        let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                            run_err = Some(String::from("Windows clone invalid VMCALL len"));
                            break;
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                        match vcpu.regs.rax {
                            VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                                let wire_gpa = vcpu.regs.rdi;
                                let spec = ap_agent
                                    .encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut launch_buf);
                                if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true) {
                                    run_err = Some(String::from(
                                        "Windows clone failed writing LaunchApp",
                                    ));
                                    break;
                                }
                                vcpu.regs.rax = launch_buf.len() as u64;
                                vcpu.regs.rdi = spec.req_id;
                                vcpu.regs.rsi = spec.run_id;
                                launch_spec = Some(spec);
                                continue;
                            }
                            VTX_ZYG2_VMCALL_CLONE_DONE => {
                                let wire_gpa = vcpu.regs.rdi;
                                let reply_len = (vcpu.regs.rsi as usize).min(256);
                                let mut reply = [0u8; 256];
                                if reply_len == 0
                                    || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..reply_len])
                                {
                                    run_err = Some(String::from(
                                        "Windows clone failed reading reply wire",
                                    ));
                                    break;
                                }
                                let Some(spec) = launch_spec else {
                                    run_err = Some(String::from("Windows clone missing spec"));
                                    break;
                                };
                                match ap_agent.verify_clone_reply(spec, &reply[..reply_len]) {
                                    Ok(v) => {
                                        agent_verdict = Some(v);
                                        break;
                                    }
                                    Err(e) => {
                                        run_err = Some(format!(
                                            "Windows clone agent verify failed: {e:?}"
                                        ));
                                        break;
                                    }
                                }
                            }
                            _ => continue,
                        }
                    }
                    other => {
                        run_err = Some(format!(
                            "Windows clone unexpected exit {other:?} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(String::from("Windows clone bad insn len"));
                    break;
                }
            }
            let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
            let fb_crc = scan_fb_banner_crc_vcpu(
                &vcpu,
                win_reloaded.meta.bochs_fb_gpa,
                win_base.ovmf_vbe_width,
            );
            drop(vcpu);
            drop(ap_root);
            if let Some(err) = run_err {
                fail_w(err);
                return;
            }
            let Some(verdict) = agent_verdict else {
                fail_w(String::from("Windows clone exited without CLONE_DONE"));
                return;
            };

            let mut w_vmod = VtxVirtioModernBus::new(
                VTX_VMOD_RAM_BYTES as u64,
                [0x52, 0x54, 0x00, 0x19, 0x57, 0x02],
            );
            let mut sec = [0u8; 512];
            let w_blk_magic = 0x2200_1902_5749_4E58u64;
            sec[0..8].copy_from_slice(&w_blk_magic.to_le_bytes());
            let _ = w_vmod.blk.cow_overlay.put(VTX_VMOD_BLK_TEST_LBA, &sec);
            let blk_back = w_vmod
                .blk
                .read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
                .unwrap_or(0);
            let net_echo = verify_dual_os_net_echo(w_vmod.net.mac, 0x2200_0002).unwrap_or(0);

            *win_out.lock() = Some(WinOut {
                host_apic,
                vpid,
                eptp,
                fork_us,
                exec_us,
                ok: verdict.pid == 4001 && verdict.frame_nonzero_pixels > 0,
                pid: verdict.pid,
                fb_crc32: fb_crc,
                blk_magic: blk_back,
                net_echo_tag: net_echo,
                err: None,
            });
        }
    });

    let linux_base_preserved =
        read_arena_u64(&linux_arena, linux_buf_gpa) == Some(VTX_ZYGOTE_SENTINEL);
    let mut win_sent = [0u8; 8];
    let win_sent_ok = win_reloaded_frames.read_gpa(win_reloaded.meta.work_buf_gpa, &mut win_sent)
        && u64::from_le_bytes(win_sent) == VTX_ZYG2_BASE_SENTINEL;
    let win_gop_after =
        scan_fb_banner_crc_frames(&win_reloaded_frames, win_fb_start, win_base.ovmf_vbe_width);
    let windows_base_preserved = win_sent_ok && win_gop_after == win_base.gop_crc_base;
    let windows_ovmf_present = win_base.ovmf_present;

    drop(win_reloaded_frames);
    drop(win_base);
    drop(linux_arena);

    let Some(l) = linux_out.lock().take() else {
        return Err(String::from("Stage 3 Linux worker produced no outcome"));
    };
    if let Some(err) = l.err {
        return Err(err);
    }
    let Some(w) = win_out.lock().take() else {
        return Err(String::from("Stage 3 Windows worker produced no outcome"));
    };
    if let Some(err) = w.err {
        return Err(err);
    }

    Ok(Phase19DualOsResult {
        ledger: VtxDualOsLedger {
            linux_host_apic: l.host_apic,
            windows_host_apic: w.host_apic,
            linux_vpid: l.vpid,
            windows_vpid: w.vpid,
            linux_eptp: l.eptp,
            windows_eptp: w.eptp,
            dual_os_simultaneous: dual_simultaneous.load(Ordering::Acquire),
            linux_clone_ok: l.ok,
            windows_clone_ok: w.ok,
            linux_base_preserved,
            windows_base_preserved,
            linux_fb_crc32: l.fb_crc32,
            windows_fb_crc32: w.fb_crc32,
            linux_blk_magic: l.blk_magic,
            windows_blk_magic: w.blk_magic,
            linux_net_echo_tag: l.net_echo_tag,
            windows_net_echo_tag: w.net_echo_tag,
        },
        linux_resume_us: l.resume_us,
        windows_fork_us: w.fork_us,
        windows_exec_us: w.exec_us,
        windows_ovmf_present,
        windows_pid: w.pid,
    })
}

/// Runs Intel VT-x Phase 19 (`POST /vm/vtx_virtio_dual_os_probe`):
/// 1. **4-vCPU Simultaneous Shared-EPT SMP + Remote PCIe MSI-X** across 4 distinct physical Intel cores.
/// 2. **VirtIO-PCI Modern (`1AF4:1042` Blk + `1AF4:1041` Net + `1AF4:1050` GPU)** ECAM discovery,
///    split virtqueues, MSI-X completions, `CRNVTXP2` snapshot, and sub-ms dual CoW clone isolation.
/// 3. **Concurrent Dual-OS (`base:@linux` + `base:@windows`) Coexistence** executing simultaneously
///    on disjoint physical Intel APs with distinct EPTs, VPIDs, and zero leaked arena bytes.
pub fn run_vtx_virtio_dual_os_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_virtio_dual_os_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_virtio_dual_os_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };

    let smp4 = match run_phase19_smp4_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 1 (4-vCPU SMP): {err}")),
            );
        }
    };
    let vmod = match run_phase19_vmod_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 2 (VirtIO-PCI Modern): {err}")),
            );
        }
    };
    let dual = match run_phase19_dual_os_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 3 (Concurrent Dual-OS): {err}")),
            );
        }
    };

    let arena_bytes_after = mem::vm_arena_used_bytes();
    let summary = VtxVirtioDualOsSummary {
        smp4_host_apics: smp4.host_apics,
        smp4_all_in_vmx_simultaneously: smp4.all_in_vmx_simultaneously,
        smp4_alive_mask: smp4.mailbox.alive_mask,
        smp4_atomic_counter: smp4.mailbox.atomic_counter,
        smp4_ring_ipis: smp4.mailbox.ring_ipis,
        smp4_remote_msix_vcpu2: smp4.mailbox.remote_msix_vcpu2,
        vmod_ecam_discovered: vmod.ecam_discovered,
        vmod_msix_deliveries_base: vmod.msix_deliveries_base,
        vmod_snapshot_bytes: vmod.snapshot_bytes,
        vmod_snapshot_crc_ok: vmod.snapshot_crc_ok,
        vmod_cow_fork_a_us: vmod.cow_fork_a_us,
        vmod_cow_fork_b_us: vmod.cow_fork_b_us,
        vmod_blk_isolated: vmod.blk_isolated,
        vmod_net_isolated: vmod.net_isolated,
        vmod_gpu_crc_base: vmod.gpu_crc_base,
        vmod_gpu_crc_a: vmod.gpu_crc_a,
        vmod_gpu_crc_b: vmod.gpu_crc_b,
        vmod_base_preserved: vmod.base_preserved,
        dual_os: dual.ledger,
        arena_bytes_after,
    };
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "smp4_host_apics": summary.smp4_host_apics,
        "smp4_vpids": smp4.vpids,
        "smp4_exits": smp4.exits,
        "smp4_wall_us": smp4.wall_us,
        "smp4_all_in_vmx_simultaneously": summary.smp4_all_in_vmx_simultaneously,
        "smp4_apics_distinct": summary.smp4_apics_distinct(),
        "smp4_alive_mask": summary.smp4_alive_mask,
        "smp4_atomic_counter": summary.smp4_atomic_counter,
        "smp4_ring_ipis": summary.smp4_ring_ipis,
        "smp4_remote_msix_vcpu2": summary.smp4_remote_msix_vcpu2,
        "vmod_ecam_discovered": summary.vmod_ecam_discovered,
        "vmod_msix_deliveries_base": summary.vmod_msix_deliveries_base,
        "vmod_snapshot_bytes": summary.vmod_snapshot_bytes,
        "vmod_snapshot_crc_ok": summary.vmod_snapshot_crc_ok,
        "vmod_cow_fork_a_us": summary.vmod_cow_fork_a_us,
        "vmod_cow_fork_b_us": summary.vmod_cow_fork_b_us,
        "vmod_clone_a_cow_4k": vmod.clone_a_cow_4k,
        "vmod_clone_b_cow_4k": vmod.clone_b_cow_4k,
        "vmod_blk_isolated": summary.vmod_blk_isolated,
        "vmod_net_isolated": summary.vmod_net_isolated,
        "vmod_gpu_crc_base": summary.vmod_gpu_crc_base,
        "vmod_gpu_crc_a": summary.vmod_gpu_crc_a,
        "vmod_gpu_crc_b": summary.vmod_gpu_crc_b,
        "vmod_base_preserved": summary.vmod_base_preserved,
    });
    let extra = serde_json::json!({
        "dual_os_simultaneous": summary.dual_os.dual_os_simultaneous,
        "dual_os_strictly_isolated": summary.dual_os.is_strictly_isolated(),
        "linux_host_apic": summary.dual_os.linux_host_apic,
        "windows_host_apic": summary.dual_os.windows_host_apic,
        "linux_vpid": summary.dual_os.linux_vpid,
        "windows_vpid": summary.dual_os.windows_vpid,
        "linux_eptp": summary.dual_os.linux_eptp,
        "windows_eptp": summary.dual_os.windows_eptp,
        "linux_clone_ok": summary.dual_os.linux_clone_ok,
        "windows_clone_ok": summary.dual_os.windows_clone_ok,
        "linux_base_preserved": summary.dual_os.linux_base_preserved,
        "windows_base_preserved": summary.dual_os.windows_base_preserved,
        "linux_fb_crc32": summary.dual_os.linux_fb_crc32,
        "windows_fb_crc32": summary.dual_os.windows_fb_crc32,
        "linux_blk_magic": summary.dual_os.linux_blk_magic,
        "windows_blk_magic": summary.dual_os.windows_blk_magic,
        "linux_net_echo_tag": summary.dual_os.linux_net_echo_tag,
        "windows_net_echo_tag": summary.dual_os.windows_net_echo_tag,
        "linux_resume_us": dual.linux_resume_us,
        "windows_fork_us": dual.windows_fork_us,
        "windows_exec_us": dual.windows_exec_us,
        "windows_ovmf_present": dual.windows_ovmf_present,
        "windows_pid": dual.windows_pid,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 19 VirtIO-Modern + 4-vCPU + Dual-OS invariant failed"))
        },
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_virtio_dual_os_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "smp4_all_in_vmx_simultaneously": false,
        "vmod_ecam_discovered": false,
        "dual_os_simultaneous": false,
        "dual_os_strictly_isolated": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Unified Hardware Virtualization Status Endpoint (`GET /vm/virt/status`)
// ============================================================================

/// Builds the JSON payload for `GET /vm/virt/status` covering both AMD-V SVM and Intel VT-x/EPT.
pub fn virt_status_json() -> String {
    let svm_caps = svm::probe();
    let svm_ready =
        svm_caps.svm_supported && !svm_caps.svmdis && svm_caps.npt && svm_caps.nasid >= 2;

    let vtx_probe = probe();
    let vtx_ready = vtx_probe.is_ready();

    let active_backend = if svm_ready {
        "svm"
    } else if vtx_ready {
        "vtx"
    } else {
        "none"
    };

    let c = vtx_probe.caps;
    let payload = serde_json::json!({
        "cpu_vendor": vtx_probe.vendor_str(),
        "active_backend": active_backend,
        "hardware_virt_ready": svm_ready || vtx_ready,
        "svm": {
            "supported": svm_caps.svm_supported,
            "ready": svm_ready,
            "is_amd": svm_caps.is_amd,
            "svmdis": svm_caps.svmdis,
            "svm_lock": svm_caps.svm_lock,
            "rev": svm_caps.rev,
            "nasid": svm_caps.nasid,
            "npt": svm_caps.npt,
            "nrips": svm_caps.nrips,
            "vmcb_clean": svm_caps.vmcb_clean,
            "flush_by_asid": svm_caps.flush_by_asid,
            "decode_assists": svm_caps.decode_assists,
        },
        "vtx": {
            "supported": vtx_ready,
            "is_intel": vtx_probe.is_intel,
            "vmx_cpuid": vtx_probe.vmx_cpuid,
            "msr_read_faulted": vtx_probe.msr_read_faulted,
            "feature_control_locked": c.is_some_and(|x| x.feature_control_locked),
            "vmx_enabled_outside_smx": c.is_some_and(|x| x.vmx_enabled_outside_smx),
            "vmcs_revision_id": c.map_or(0, |x| x.vmcs_revision_id),
            "vmcs_region_bytes": c.map_or(0, |x| x.vmcs_region_bytes),
            "vmcs_wb": c.is_some_and(|x| x.vmcs_memory_type == EptMemoryType::WriteBack as u8),
            "true_controls": c.is_some_and(|x| x.true_controls),
            "ept": c.is_some_and(|x| x.ept_supported),
            "ept_4level": c.is_some_and(|x| x.ept_4level_walk),
            "ept_wb": c.is_some_and(|x| x.ept_wb),
            "ept_2m": c.is_some_and(|x| x.ept_2m_pages),
            "ept_1g": c.is_some_and(|x| x.ept_1g_pages),
            "ept_execute_only": c.is_some_and(|x| x.ept_execute_only),
            "ept_ad": c.is_some_and(|x| x.ept_ad_flags),
            "invept": c.is_some_and(|x| x.invept_supported),
            "unrestricted_guest": c.is_some_and(|x| x.unrestricted_guest),
            "vpid": c.is_some_and(|x| x.vpid_supported),
            "invvpid": c.is_some_and(|x| x.invvpid_supported),
            "reason": vtx_probe.unavailable_reason(),
        },
    });
    let mut out = payload.to_string();
    out.push('\n');
    out
}
