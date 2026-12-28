//! Pure AMD-Vi (`IVRS`) and Intel VT-d (`DMAR`) IOMMU register definitions, command-ring
//! encoders, event-ring/fault-record decoders, and hardware summary types.

use alloc::vec::Vec;

pub use cranos_runtime::iommu_domain::{
    ADDR_MASK_4K, BootDisplayEvidence, DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, DTE_FLAG_IR,
    DTE_FLAG_IW, DmarDrhd, DmarTable, DriverMsiSlotTable, FlrResult, GUEST_GPU_DOMID,
    IommuEventLog, IommuHardware, IsolationSession, MAX_DRIVER_IOPT_PT_PAGES, MAX_IOPT_PD_PAGES,
    MAX_READ_WINDOW_PD_PAGES, MsiAttachError, PAGE_SIZE_2M, PAGE_SIZE_4K, PCI_CMD_INTX_DISABLE,
    PCI_CMD_MEM_SPACE, PciDeviceTarget, PciFuncInfo, PciFunctionReservationTable, PciInterruptCap,
    PciMmioBarInfo, PciMsiCapability, PciMsiConfigIo, PciMsixCapability, PciMsixTableIo,
    QuarantineReason, READ_WINDOW_GPA, RamDisposition, ReadWindow, TeardownOutcome, TeardownReset,
    VtdDriverUnitConfig, VtdRegSnapshot, attach_and_verify_pci_msi, attach_and_verify_pci_msix,
    branch_iopt_entry, disable_and_verify_pci_msi, disable_and_verify_pci_msix,
    is_io_page_fault_for_device, isolated_v1_dte, leaf_2m_pde, leaf_4k_pte, parse_dmar,
    parse_pci_interrupt_capability, parse_pci_msix_capability_optional, passthrough_dte,
    quiesce_pci_command, select_vtd_drhd_index_for_bdf_with_bridges, validate_driver_dma_span,
    validate_driver_pci_target_with_boot_display, validate_vtd_driver_dma_hpa_width,
    validate_vtd_unit_for_driver_isolation, vtd_context_passthrough, vtd_context_slpt,
    vtd_frcd_matches_devid, vtd_gcmd_base_from_gsts, vtd_root_entry, vtd_slpt_branch,
    vtd_slpt_leaf_4k,
};

/// AMD-Vi MMIO offset: Device Table Base Address Register.
pub const AMD_MMIO_DEV_TABLE_OFFSET: u64 = 0x0000;
/// AMD-Vi MMIO offset: Command Buffer Base Address Register.
pub const AMD_MMIO_CMD_BUF_OFFSET: u64 = 0x0008;
/// AMD-Vi MMIO offset: Event Log Base Address Register.
pub const AMD_MMIO_EVT_BUF_OFFSET: u64 = 0x0010;
/// AMD-Vi MMIO offset: Control Register.
pub const AMD_MMIO_CONTROL_OFFSET: u64 = 0x0018;
/// AMD-Vi MMIO offset: Extended Feature Register.
pub const AMD_MMIO_EXT_FEATURES_OFFSET: u64 = 0x0030;
/// AMD-Vi MMIO offset: Command Buffer Head Pointer.
pub const AMD_MMIO_CMD_HEAD_OFFSET: u64 = 0x2000;
/// AMD-Vi MMIO offset: Command Buffer Tail Pointer.
pub const AMD_MMIO_CMD_TAIL_OFFSET: u64 = 0x2008;
/// AMD-Vi MMIO offset: Event Log Head Pointer.
pub const AMD_MMIO_EVT_HEAD_OFFSET: u64 = 0x2010;
/// AMD-Vi MMIO offset: Event Log Tail Pointer.
pub const AMD_MMIO_EVT_TAIL_OFFSET: u64 = 0x2018;
/// AMD-Vi MMIO offset: Status Register.
pub const AMD_MMIO_STATUS_OFFSET: u64 = 0x2020;

/// Uncached MMIO aperture size mapped for an AMD-Vi IOMMU unit (`16 KiB`).
pub const AMD_MMIO_MAP_BYTES: u64 = 0x4000;
/// Full 65,536-entry AMD-Vi Device Table size (`2 MiB`, 32 B per DeviceID).
pub const AMD_DEV_TABLE_BYTES: usize = 2 << 20;
/// Command and event ring buffer size (`8 KiB`, 512 entries * 16 B).
pub const AMD_RING_BYTES: usize = 8192;
/// Ring-length exponent field encoding 512 entries (`2^9`) in bits `[59:56]`.
pub const AMD_RING_LEN_FIELD_512: u64 = 0x9 << 56;

/// AMD-Vi Control bit 0: `IommuEn`.
pub const AMD_CONTROL_IOMMU_EN: u64 = 1 << 0;
/// AMD-Vi Control bit 2: `EventLogEn`.
pub const AMD_CONTROL_EVT_LOG_EN: u64 = 1 << 2;
/// AMD-Vi Control bit 12: `CmdBufEn`.
pub const AMD_CONTROL_CMDBUF_EN: u64 = 1 << 12;
/// Mask of AMD-Vi control bits owned by CranOS isolation enable/disable.
pub const AMD_CONTROL_MANAGED_MASK: u64 =
    AMD_CONTROL_IOMMU_EN | AMD_CONTROL_EVT_LOG_EN | AMD_CONTROL_CMDBUF_EN;

/// AMD-Vi command opcode `0x01`: `COMPLETION_WAIT`.
pub const AMD_CMD_COMPL_WAIT: u32 = 0x01;
/// AMD-Vi `COMPLETION_WAIT` store flag (`s = 1`).
pub const AMD_CMD_COMPL_WAIT_STORE: u32 = 1 << 0;
/// AMD-Vi command opcode `0x02`: `INVALIDATE_DEVTAB_ENTRY`.
pub const AMD_CMD_INV_DEV_ENTRY: u32 = 0x02;
/// AMD-Vi command opcode `0x03`: `INVALIDATE_IOMMU_PAGES`.
pub const AMD_CMD_INV_IOMMU_PAGES: u32 = 0x03;
/// AMD-Vi all-address invalidation operand (`0x7FFF_FFFF_FFFF_F000`).
pub const AMD_CMD_INV_ALL_ADDR: u64 = 0x7FFF_FFFF_FFFF_F000;
/// AMD-Vi `INVALIDATE_IOMMU_PAGES` size (`S = 1`) + PDE (`PDE = 1`) bits.
pub const AMD_CMD_INV_PAGES_SIZE_PDE: u32 = 0x03;

/// Intel VT-d register offset: Version (`VER_REG`).
pub const VTD_REG_VER: u64 = 0x00;
/// Intel VT-d register offset: Capability (`CAP_REG`).
pub const VTD_REG_CAP: u64 = 0x08;
/// Intel VT-d register offset: Extended Capability (`ECAP_REG`).
pub const VTD_REG_ECAP: u64 = 0x10;
/// Intel VT-d register offset: Global Command (`GCMD_REG`).
pub const VTD_REG_GCMD: u64 = 0x18;
/// Intel VT-d register offset: Global Status (`GSTS_REG`).
pub const VTD_REG_GSTS: u64 = 0x1C;
/// Intel VT-d register offset: Root Table Address (`RTADDR_REG`).
pub const VTD_REG_RTADDR: u64 = 0x20;
/// Intel VT-d register offset: Context Command (`CCMD_REG`).
pub const VTD_REG_CCMD: u64 = 0x28;
/// Intel VT-d register offset: Fault Status (`FSTS_REG`).
pub const VTD_REG_FSTS: u64 = 0x34;
/// Intel VT-d register offset: Fault Event Control (`FECTL_REG`).
pub const VTD_REG_FECTL: u64 = 0x38;

/// Intel VT-d `GCMD.TE` (Translation Enable).
pub const VTD_GCMD_TE: u32 = 1 << 31;
/// Intel VT-d `GSTS.TES` (Translation Enable Status).
pub const VTD_GSTS_TES: u32 = 1 << 31;
/// Intel VT-d `GCMD.SRTP` (Set Root Table Pointer).
pub const VTD_GCMD_SRTP: u32 = 1 << 30;
/// Intel VT-d `GSTS.RTPS` (Root Table Pointer Status).
pub const VTD_GSTS_RTPS: u32 = 1 << 30;
/// Intel VT-d `GCMD.WBF` (Write Buffer Flush).
pub const VTD_GCMD_WBF: u32 = 1 << 27;
/// Intel VT-d `GSTS.WBFS` (Write Buffer Flush Status).
pub const VTD_GSTS_WBFS: u32 = 1 << 27;
/// Intel VT-d `CCMD.ICC` (Invalidate Context-Cache).
pub const VTD_CCMD_ICC: u64 = 1 << 63;
/// Intel VT-d `CCMD.CIRG = 01b` (Global Context Invalidation).
pub const VTD_CCMD_CIRG_GLOBAL: u64 = 1 << 61;
/// Intel VT-d `IOTLB.IVT` (Invalidate IOTLB).
pub const VTD_IOTLB_IVT: u64 = 1 << 63;
/// Intel VT-d `IOTLB.IIRG = 01b` (Global IOTLB Invalidation).
pub const VTD_IOTLB_IIRG_GLOBAL: u64 = 1 << 60;
/// Intel VT-d `IOTLB.DW` (Drain Writes).
pub const VTD_IOTLB_DRAIN_WRITES: u64 = 1 << 49;
/// Intel VT-d `IOTLB.DR` (Drain Reads).
pub const VTD_IOTLB_DRAIN_READS: u64 = 1 << 48;
/// Intel VT-d `FECTL.IM` (Interrupt Mask).
pub const VTD_FECTL_IM: u32 = 1 << 31;
/// Intel VT-d `FSTS` write-1-to-clear status bits mask.
pub const VTD_FSTS_CLEAR_MASK: u32 = 0x7D;

/// NVIDIA `NV_PMC_BOOT_0` BAR0 register offset.
pub const NV_PMC_BOOT_0: u64 = 0x0000_0000;

/// QEMU `edu` diagnostic device BAR0 register offsets and DMA flags.
pub const EDU_REG_ID: u64 = 0x00;
/// QEMU `edu` liveness inversion register offset.
pub const EDU_REG_LIVENESS: u64 = 0x04;
/// QEMU `edu` DMA source address register offset.
pub const EDU_REG_DMA_SRC: u64 = 0x80;
/// QEMU `edu` DMA destination address register offset.
pub const EDU_REG_DMA_DST: u64 = 0x88;
/// QEMU `edu` DMA byte count register offset.
pub const EDU_REG_DMA_CNT: u64 = 0x90;
/// QEMU `edu` DMA command register offset.
pub const EDU_REG_DMA_CMD: u64 = 0x98;
/// QEMU `edu` internal DMA scratch buffer offset.
pub const EDU_DMA_BUF_OFFSET: u64 = 0x4_0000;
/// QEMU `edu` DMA start trigger bit.
pub const EDU_DMA_CMD_START: u64 = 1 << 0;
/// QEMU `edu` DMA direction bit (`1` = device to RAM).
pub const EDU_DMA_CMD_FROM_DEV: u64 = 1 << 1;

/// Hardware summary of one Intel VT-d `DRHD` remapping unit probed from ACPI `DMAR`.
#[derive(Clone, Debug)]
pub struct VtdUnitInfo {
    /// Parsed ACPI `DMAR` DRHD descriptor.
    pub drhd: DmarDrhd,
    /// Snapshotted MMIO capability/status registers.
    pub regs: VtdRegSnapshot,
}

/// Hardware summary of firmware Intel VT-d ACPI `DMAR` discovery and MMIO register snapshots.
#[derive(Clone, Debug)]
pub struct VtdInfo {
    /// Parsed ACPI `DMAR` table.
    pub table: DmarTable,
    /// Probed DRHD units paired with live MMIO register snapshots.
    pub units: Vec<VtdUnitInfo>,
}

/// Hardware summary of the first ACPI `IVRS` `IVHD` AMD-Vi unit.
#[derive(Clone, Debug)]
pub struct IommuInfo {
    /// Total length of the firmware `IVRS` table in bytes.
    pub ivrs_len: usize,
    /// Primary `IVHD` block type byte (`0x10`, `0x11`, `0x40`).
    pub ivhd_type: u8,
    /// PCI DeviceID (`(bus << 8) | (dev << 3) | func`) of the IOMMU function.
    pub devid: u16,
    /// PCI capability offset of the AMD-Vi secure-device capability.
    pub cap_off: u8,
    /// Physical MMIO base address of the IOMMU control aperture.
    pub mmio_base: u64,
    /// Supported virtual address width in bits.
    pub va_bits: u8,
    /// Supported physical address width in bits.
    pub pa_bits: u8,
    /// Whether the Extended Feature Register (`0x30`) is advertised.
    pub efr_supported: bool,
    /// Snapshot of MMIO Control register (`0x18`).
    pub ctrl: u64,
    /// Snapshot of MMIO Status register (`0x2020`).
    pub status: u64,
    /// Snapshot of MMIO Extended Feature register (`0x30`, or `0` when unsupported).
    pub efr: u64,
    /// Whether QEMU AMD-Vi devfn quirk matching is active.
    pub qemu_amdvi_devfn_quirk: bool,
    /// Discovered PCI functions of the primary NVIDIA GPU slot.
    pub gpu_funcs: Vec<PciFuncInfo>,
}

/// Hardware-validated MMIO BAR window discovered on an unclaimed non-boot-critical PCI function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbedPciBar {
    /// BAR index (`0..6`).
    pub bar_index: u8,
    /// Physical base address assigned by firmware.
    pub phys_base: u64,
    /// Decoded power-of-two BAR aperture size in bytes.
    pub size: u64,
}

/// Encodes the AMD-Vi Device Table Base Address Register value for a 2 MiB device table.
pub const fn encode_amd_dev_table_reg(dev_table_pa: u64) -> u64 {
    dev_table_pa | (((AMD_DEV_TABLE_BYTES >> 12) - 1) as u64)
}

/// Encodes an AMD-Vi 512-entry Command or Event Ring Base Address Register value.
pub const fn encode_amd_ring_base_reg(ring_pa: u64) -> u64 {
    ring_pa | AMD_RING_LEN_FIELD_512
}

/// Encodes a 16-byte AMD-Vi `INVALIDATE_DEVTAB_ENTRY` command for `devid`.
pub const fn encode_amd_inv_dev_entry(devid: u16) -> [u32; 4] {
    [devid as u32, AMD_CMD_INV_DEV_ENTRY << 28, 0, 0]
}

/// Encodes a 16-byte AMD-Vi `INVALIDATE_IOMMU_PAGES` all-address command for `domid`.
pub const fn encode_amd_inv_all_pages(domid: u16) -> [u32; 4] {
    [
        0,
        (AMD_CMD_INV_IOMMU_PAGES << 28) | (domid as u32),
        (AMD_CMD_INV_ALL_ADDR as u32) | AMD_CMD_INV_PAGES_SIZE_PDE,
        (AMD_CMD_INV_ALL_ADDR >> 32) as u32,
    ]
}

/// Encodes a 16-byte AMD-Vi `COMPLETION_WAIT` store command writing `seq` to `sem_pa`.
pub const fn encode_amd_compl_wait(sem_pa: u64, seq: u64) -> [u32; 4] {
    [
        (sem_pa as u32) | AMD_CMD_COMPL_WAIT_STORE,
        (AMD_CMD_COMPL_WAIT << 28) | ((sem_pa >> 32) as u32),
        seq as u32,
        (seq >> 32) as u32,
    ]
}

/// Advances an AMD-Vi command-ring tail byte offset by one 16-byte command entry.
pub const fn amd_cmd_tail_next(cmd_tail: u32) -> u32 {
    (cmd_tail + 16) & ((AMD_RING_BYTES as u32) - 1)
}

/// Computes the number of pending 16-byte entries in an AMD-Vi event ring from raw head/tail registers.
pub const fn amd_event_ring_count(evt_head_reg: u64, evt_tail_reg: u64) -> u32 {
    let head = (evt_head_reg & 0x7FF0) as u32;
    let tail = (evt_tail_reg & 0x7FF0) as u32;
    let ring_mask = (AMD_RING_BYTES as u32) - 1;
    (tail.wrapping_sub(head) & ring_mask) / 16
}

/// Computes the byte offset within the AMD-Vi event ring for pending entry `index`.
pub const fn amd_event_ring_entry_offset(evt_head_reg: u64, index: u32) -> u64 {
    let head = (evt_head_reg & 0x7FF0) as u32;
    let ring_mask = (AMD_RING_BYTES as u32) - 1;
    (head.wrapping_add(index * 16) & ring_mask) as u64
}

/// Encodes the Intel VT-d global IOTLB invalidation command word with optional read/write drain.
pub const fn encode_vtd_global_iotlb_inv(drain_writes: bool, drain_reads: bool) -> u64 {
    let mut val = VTD_IOTLB_IVT | VTD_IOTLB_IIRG_GLOBAL;
    if drain_writes {
        val |= VTD_IOTLB_DRAIN_WRITES;
    }
    if drain_reads {
        val |= VTD_IOTLB_DRAIN_READS;
    }
    val
}

/// Encodes the Intel VT-d global context-cache invalidation command word.
pub const fn encode_vtd_global_context_inv() -> u64 {
    VTD_CCMD_ICC | VTD_CCMD_CIRG_GLOBAL
}

/// Encodes the Intel VT-d legacy root-table address register (`TTM = 00b`).
pub const fn encode_vtd_rtaddr_legacy(root_pa: u64) -> u64 {
    root_pa & ADDR_MASK_4K
}

/// Returns `true` when the 128-bit Intel VT-d `FRCD` fault record has its `F` (Fault) bit set.
pub const fn vtd_frcd_is_fault_valid(rec: [u32; 4]) -> bool {
    ((rec[3] >> 31) & 1) != 0
}

/// Encodes a PCI DeviceID into the lock-free `ACTIVE_DRIVER_BDF` atomic tag (`bit 31` valid).
pub const fn encode_active_bdf(devid: u16) -> u32 {
    0x8000_0000 | (devid as u32)
}

/// Decodes a lock-free `ACTIVE_DRIVER_BDF` atomic tag back into `Some((bus, dev, func))`.
pub const fn decode_active_bdf(raw: u32) -> Option<(u8, u8, u8)> {
    if (raw & 0x8000_0000) == 0 {
        return None;
    }
    let bus = ((raw >> 8) & 0xFF) as u8;
    let dev = ((raw >> 3) & 0x1F) as u8;
    let func = (raw & 0x7) as u8;
    Some((bus, dev, func))
}
