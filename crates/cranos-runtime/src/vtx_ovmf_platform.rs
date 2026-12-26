#![forbid(unsafe_code)]
//! Pure-safe Intel VT-x Phase 17 OVMF / Windows-parity UEFI Platform:
//!
//! - [`VtxPcieXhci`]: Virtual PCIe xHCI USB 3.0 HID Absolute Tablet (`00:04.0`, Class `0C:03:30`,
//!   BAR0 `0xC102_0000`, PCI MSI `0x05`) reusing [`crate::virtual_xhci::VirtualXhci`] with zero
//!   steady-state heap allocations,
//! - [`VtxPcieE1000`]: Virtual PCIe Intel 82540EM Gigabit NIC (`00:05.0`, `8086:100E`, Class
//!   `02:00:00`, BAR0 `0xC104_0000`, I/O BAR `0xC040`, PCI MSI `0x05`) reusing
//!   [`crate::virtual_e1000::VirtualE1000`] with zero steady-state heap allocations,
//! - [`VtxUefiBootDisk`]: Sparse 34.2 MiB GPT + FAT32 NVMe disk image containing a real
//!   position-independent PE32+ x86-64 UEFI application (`\EFI\BOOT\BOOTX64.EFI`) bootable by
//!   both unmodified EDK2 `OVMF.4m.fd` (`NvmExpressDxe` + `FatDxe`) and our self-contained
//!   16->32->64-bit reset-vector PE32+ loader ROM (`build_vtx_pe_loader_rom`),
//! - [`VtxPlatformSnapshot`] (`CRNVTXW1`): IEEE CRC32-authenticated full-platform checkpoint
//!   covering `CRNVTXS1` vCPU state + NVMe + Bochs GOP + xHCI + E1000 + `fw_cfg` + CMOS + LAPIC
//!   for sub-millisecond Intel VT-x CoW cloning.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::virtual_e1000::{
    E1000_DEVICE_ID, E1000_REVISION_ID, E1000_SUBSYS_DEVICE_ID, E1000_SUBSYS_VENDOR_ID,
    E1000_VENDOR_ID, VIRTUAL_E1000_BAR0_GPA, VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_IO_BAR,
    VIRTUAL_E1000_IO_SIZE, VirtualE1000, ethernet_crc32,
};
use crate::virtual_nvme::{NVME_SECTOR_BYTES, NvmeBackend, NvmeGuestMem, NvmeNamespaceSpec};
use crate::virtual_xhci::{VIRTUAL_XHCI_BAR0_GPA, VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use crate::vtx_mmio::{VtxGuestSnapshot, crc32_ieee};
use crate::vtx_pci_smp_linux::{
    PciMsiTarget, VTX_IOAPIC_MMIO_BASE, VTX_PCI_MSI_CAP_OFF, VTX_PCIE_ECAM_BASE, VtxPciEcam,
    VtxPciFunction, VtxVirtualIoapic,
};
use crate::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxVirtualLapic};
use crate::vtx_uefi_ovmf::{
    VBE_ENABLE_LFB, VBE_REG_BPP, VBE_REG_ENABLE, VBE_REG_XRES, VBE_REG_YRES,
    VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE, VTX_UEFI_GOP_BPP, VTX_UEFI_GOP_HEIGHT,
    VTX_UEFI_GOP_WIDTH, VTX_UEFI_NVME_ACQ_GPA, VTX_UEFI_NVME_ASQ_GPA, VTX_UEFI_NVME_BAR0_GPA,
    VTX_UEFI_NVME_BDF, VTX_UEFI_NVME_IOCQ1_GPA, VTX_UEFI_NVME_IOSQ1_GPA, VTX_UEFI_NVME_MSI_VECTOR,
    VTX_UEFI_ROM_GPA, VTX_UEFI_ROM_SIZE, VtxAcpiPmTimer, VtxBochsGop, VtxBochsGopState, VtxCmosRtc,
    VtxFwCfg, bochs_gop_pci_function, nvme_pci_function,
};
use crate::win_platform::{
    FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, RtcUtc,
    VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT,
};

// ============================================================================
// Constants & Guest Physical Address Map
// ============================================================================

/// PCIe BDF for Virtual xHCI USB 3.0 HID Tablet (`00:04.0`).
pub const VTX_PLAT_XHCI_BDF: (u8, u8, u8) = (0, 4, 0);
/// PCIe BDF for Virtual E1000 Gigabit NIC (`00:05.0`).
pub const VTX_PLAT_E1000_BDF: (u8, u8, u8) = (0, 5, 0);

/// PCIe Vendor ID for Virtual xHCI (`0x1B36`).
pub const VTX_PLAT_XHCI_VENDOR_ID: u16 = 0x1B36;
/// PCIe Device ID for Virtual xHCI (`0x000D`).
pub const VTX_PLAT_XHCI_DEVICE_ID: u16 = 0x000D;
/// PCIe Class/SubClass/ProgIF/Rev for xHCI USB 3.0 (`0C:03:30`).
pub const VTX_PLAT_XHCI_CLASS_REV: u32 = 0x0C03_3001;

/// PCIe Class/SubClass/ProgIF/Rev for Intel 82540EM Gigabit Ethernet (`02:00:00`, rev 3).
pub const VTX_PLAT_E1000_CLASS_REV: u32 = 0x0200_0000 | (E1000_REVISION_ID as u32);

/// Virtual PCIe xHCI BAR0 MMIO GPA (`0xC102_0000`).
pub const VTX_PLAT_XHCI_BAR0_GPA: u64 = VIRTUAL_XHCI_BAR0_GPA;
/// Virtual PCIe xHCI BAR0 MMIO size (`16 KiB`).
pub const VTX_PLAT_XHCI_BAR0_SIZE: u64 = VIRTUAL_XHCI_BAR0_SIZE;

/// Virtual PCIe E1000 BAR0 MMIO GPA (`0xC104_0000`).
pub const VTX_PLAT_E1000_BAR0_GPA: u64 = VIRTUAL_E1000_BAR0_GPA;
/// Virtual PCIe E1000 BAR0 MMIO size (`128 KiB`).
pub const VTX_PLAT_E1000_BAR0_SIZE: u64 = VIRTUAL_E1000_BAR0_SIZE;
/// Virtual PCIe E1000 I/O BAR port (`0xC040`).
pub const VTX_PLAT_E1000_IO_BAR: u16 = VIRTUAL_E1000_IO_BAR;

/// Guest IDT vector assigned to PCIe xHCI MSI completions (`0x53`).
pub const VTX_PLAT_XHCI_MSI_VECTOR: u8 = 0x53;
/// Guest IDT vector assigned to PCIe E1000 MSI completions (`0x54`).
pub const VTX_PLAT_E1000_MSI_VECTOR: u8 = 0x54;

/// Total sectors of the sparse GPT + FAT32 UEFI boot disk (`70_000` sectors ≈ 34.2 MiB).
pub const VTX_UEFI_DISK_TOTAL_SECTORS: u64 = 70_000;
/// First LBA of the GPT EFI System Partition (`LBA 34`).
pub const VTX_UEFI_ESP_START_LBA: u64 = 34;
/// FAT32 reserved sector count inside the ESP (`32`).
pub const VTX_UEFI_FAT32_RESERVED: u16 = 32;
/// FAT32 FAT table length in sectors (`546` sectors -> covers `69_888` cluster entries).
pub const VTX_UEFI_FAT32_FAT_SECTORS: u32 = 546;
/// First data cluster LBA (Cluster 2 = Root directory): `34 + 32 + 2 * 546 = 1158`.
pub const VTX_UEFI_FAT32_DATA_LBA: u64 = VTX_UEFI_ESP_START_LBA
    + (VTX_UEFI_FAT32_RESERVED as u64)
    + 2 * (VTX_UEFI_FAT32_FAT_SECTORS as u64);
/// Cluster index assigned to `\EFI\BOOT\BOOTX64.EFI` (`Cluster 5`).
pub const VTX_UEFI_BOOTX64_CLUSTER: u32 = 5;
/// First LBA of `\EFI\BOOT\BOOTX64.EFI` (`1158 + (5 - 2) = 1161`).
pub const VTX_UEFI_BOOTX64_LBA: u64 =
    VTX_UEFI_FAT32_DATA_LBA + ((VTX_UEFI_BOOTX64_CLUSTER - 2) as u64);
/// Maximum file size of the self-contained PE32+ `\EFI\BOOT\BOOTX64.EFI` (8 KiB = 16 sectors).
pub const VTX_UEFI_BOOTX64_SECTORS: u32 = 16;
/// Total file bytes of `\EFI\BOOT\BOOTX64.EFI` (`8192` bytes).
pub const VTX_UEFI_BOOTX64_BYTES: usize = (VTX_UEFI_BOOTX64_SECTORS as usize) * 512;

/// Guest RAM load address for the PE32+ image (`ImageBase = 0x0040_0000`).
pub const VTX_PLAT_PE_IMAGE_BASE: u64 = 0x0040_0000;
/// PE32+ `.text` section RVA & `AddressOfEntryPoint` (`0x1000`).
pub const VTX_PLAT_PE_ENTRY_RVA: u32 = 0x1000;
/// PE32+ entry point linear GPA when loaded at `ImageBase` (`0x0040_1000`).
pub const VTX_PLAT_PE_ENTRY_GPA: u64 = VTX_PLAT_PE_IMAGE_BASE + (VTX_PLAT_PE_ENTRY_RVA as u64);

/// Guest RAM mailbox base GPA (`0x0009_0000`).
pub const VTX_PLAT_MAILBOX_GPA: u64 = 0x0009_0000;
/// Guest RAM DMA scratch base for xHCI structures (`0x0006_0000`).
pub const VTX_PLAT_XHCI_MEM_GPA: u64 = 0x0006_0000;
/// Guest RAM DMA scratch base for E1000 rings & buffers (`0x0007_0000`).
pub const VTX_PLAT_E1000_MEM_GPA: u64 = 0x0007_0000;
/// Guest RAM NVMe scratch buffer for clone write/readback test (`0x0005_3000`).
pub const VTX_PLAT_CLONE_NVME_WR_GPA: u64 = 0x0005_3000;
/// Guest RAM NVMe scratch buffer for clone readback verification (`0x0005_4000`).
pub const VTX_PLAT_CLONE_NVME_RD_GPA: u64 = 0x0005_4000;
/// Unused NVMe LBA used for isolated clone write + readback verification (`LBA 2000`).
pub const VTX_PLAT_CLONE_NVME_LBA: u64 = 2000;

/// PE32+ execution marker written by `BOOTX64.EFI` (`"PE64"`).
pub const VTX_PLAT_PE64_MARKER: u32 = 0x3436_4550;
/// Clone NVMe sector write/readback sentinel (`"CLNVME17"`).
pub const VTX_PLAT_CLONE_NVME_MAGIC: u64 = 0x3731_454D_564E_4C43;
/// Distinct clone tag injected in `RAX` on `CRNVTXW1` CoW fork resume (`"WIN1"`).
pub const VTX_PLAT_CLONE_TAG: u64 = 0x5749_4E31;

/// EFI System Table signature (`"IBI SYST"`, `0x5453_5953_2049_4249`).
pub const EFI_SYSTEM_TABLE_SIGNATURE: u64 = 0x5453_5953_2049_4249;
/// Hypercall `RAX` emitted by `BOOTX64.EFI` when launched by unmodified EDK2 `OVMF.4m.fd`.
pub const VTX_OVMF_VMCALL_BOOTX64_OK: u64 = 0x5545_0010;
/// Hypercall `RAX` requesting host to inject xHCI HID absolute tablet event (`RDI = 1|2`).
pub const VTX_PLAT_VMCALL_INJECT_XHCI: u64 = 0x5545_0011;
/// Hypercall `RAX` signaling pre-fork checkpoint inside `BOOTX64.EFI`.
pub const VTX_PLAT_VMCALL_CHECKPOINT: u64 = 0x5545_0012;
/// Hypercall `RAX` signaling CoW clone completion inside `BOOTX64.EFI`.
pub const VTX_PLAT_VMCALL_DONE: u64 = 0x5545_0013;

/// Base xHCI tablet pointer coordinates `(320, 240)` on `1280x800` with left button pressed.
pub const VTX_PLAT_XHCI_BASE_XY: (u32, u32) = (320, 240);
/// Clone xHCI tablet pointer coordinates `(960, 600)` on `1280x800` with right button pressed.
pub const VTX_PLAT_XHCI_CLONE_XY: (u32, u32) = (960, 600);

/// Custom EtherType for authenticated E1000 loopback probes (`0xC4A7`).
pub const VTX_PLAT_ETHERTYPE: u16 = 0xC4A7;
/// Base E1000 TX frame payload tag.
pub const VTX_PLAT_E1000_BASE_TX_TAG: u32 = 0xBA5E_0001;
/// Base E1000 host echo reply tag (`tx_tag ^ 0xA5A5_5A5A`).
pub const VTX_PLAT_E1000_ECHO_XOR: u32 = 0xA5A5_5A5A;
/// Clone E1000 TX frame payload tag.
pub const VTX_PLAT_E1000_CLONE_TX_TAG: u32 = 0xC10E_0002;
/// Authenticated probe Ethernet frame length (64 bytes without FCS).
pub const VTX_PLAT_E1000_FRAME_LEN: usize = 64;

/// `CRNVTXW1` full UEFI+NVMe+GOP+xHCI+E1000 snapshot magic bytes.
pub const VTX_PLATFORM_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXW1";
/// `CRNVTXW1` snapshot format version.
pub const VTX_PLATFORM_SNAPSHOT_VERSION: u32 = 1;

/// QEMU / EDK2 OVMF debugcon I/O port (`0x402`).
pub const VTX_OVMF_DEBUGCON_PORT: u16 = 0x0402;

const MAX_E1000_CAPTURE_BYTES: usize = 1536;
const ROM_OFF_STAGE64: u16 = 0xE000;
const ROM_OFF_STAGE16: u16 = 0xF000;
const ROM_OFF_STAGE32: u16 = 0xF100;
const ROM_OFF_NVME_ISR: u16 = 0xFD00;
const ROM_OFF_GDTR: u16 = 0xFE00;
const ROM_OFF_GDT: u16 = 0xFE10;
const ROM_OFF_RESET: u16 = 0xFFF0;

// ============================================================================
// PCIe ECAM Descriptors & Zero-Alloc `VtxPcieXhci` / `VtxPcieE1000` Adapters
// ============================================================================

/// Creates the PCIe ECAM descriptor for Virtual xHCI USB 3.0 at `00:04.0` (`1B36:000D`,
/// Class `0C:03:30`, 16 KiB BAR0 at `bar0_gpa`, 64-bit MSI + MSI-X capable).
pub const fn xhci_pci_function(bar0_gpa: u32) -> VtxPciFunction {
    VtxPciFunction {
        bus: VTX_PLAT_XHCI_BDF.0,
        dev: VTX_PLAT_XHCI_BDF.1,
        func: VTX_PLAT_XHCI_BDF.2,
        vendor_id: VTX_PLAT_XHCI_VENDOR_ID,
        device_id: VTX_PLAT_XHCI_DEVICE_ID,
        command: 0x0006, // Memory Space + Bus Master
        status: 0x0010,  // Capabilities List
        class_rev: VTX_PLAT_XHCI_CLASS_REV,
        header_type: 0x00,
        subsystem_vendor_id: VTX_PLAT_XHCI_VENDOR_ID,
        subsystem_id: VTX_PLAT_XHCI_DEVICE_ID,
        irq_line: 10,
        irq_pin: 1,
        bars: [bar0_gpa & !0xF, 0, 0, 0, 0, 0],
        bar_sizes: [VTX_PLAT_XHCI_BAR0_SIZE as u32, 0, 0, 0, 0, 0],
        bar_flags: [0x0, 0, 0, 0, 0, 0],
        bar_sizing_mask: 0,
        has_msi: true,
        msi_ctrl: 1 << 7,
        msi_addr_lo: 0,
        msi_addr_hi: 0,
        msi_data: 0,
        has_msix: true,
        msix_ctrl: 3,
        msix_table_off: 0x0000_2000,
        msix_pba_off: 0x0000_3000,
    }
}

/// Creates the PCIe ECAM descriptor for Intel 82540EM Gigabit Ethernet at `00:05.0` (`8086:100E`,
/// Class `02:00:00`, 128 KiB BAR0 MMIO at `bar0_gpa`, 8-byte BAR2 I/O at `io_bar`, MSI capable).
pub const fn e1000_pci_function(bar0_gpa: u32, io_bar: u32) -> VtxPciFunction {
    VtxPciFunction {
        bus: VTX_PLAT_E1000_BDF.0,
        dev: VTX_PLAT_E1000_BDF.1,
        func: VTX_PLAT_E1000_BDF.2,
        vendor_id: E1000_VENDOR_ID,
        device_id: E1000_DEVICE_ID,
        command: 0x0007, // I/O + Memory + Bus Master
        status: 0x0010,  // Capabilities List
        class_rev: VTX_PLAT_E1000_CLASS_REV,
        header_type: 0x00,
        subsystem_vendor_id: E1000_SUBSYS_VENDOR_ID,
        subsystem_id: E1000_SUBSYS_DEVICE_ID,
        irq_line: 11,
        irq_pin: 1,
        bars: [bar0_gpa & !0xF, 0, (io_bar & !0x3) | 1, 0, 0, 0],
        bar_sizes: [
            VTX_PLAT_E1000_BAR0_SIZE as u32,
            0,
            VIRTUAL_E1000_IO_SIZE as u32,
            0,
            0,
            0,
        ],
        bar_flags: [0x0, 0, 0x1, 0, 0, 0], // BAR2 = I/O Space
        bar_sizing_mask: 0,
        has_msi: true,
        msi_ctrl: 1 << 7,
        msi_addr_lo: 0,
        msi_addr_hi: 0,
        msi_data: 0,
        has_msix: false,
        msix_ctrl: 0,
        msix_table_off: 0,
        msix_pba_off: 0,
    }
}

/// Zero-allocation Virtual PCIe xHCI USB 3.0 HID Tablet adapter wrapping [`VirtualXhci`] with PCI
/// MSI delivery tracking.
#[derive(Clone, Debug)]
pub struct VtxPcieXhci {
    xhci: VirtualXhci,
    bar0_gpa: u64,
    bar0_size: u64,
    last_event_posts: u64,
    msi_deliveries: u64,
    mmio_accesses: u64,
}

impl Default for VtxPcieXhci {
    fn default() -> Self {
        Self::new(VTX_PLAT_XHCI_BAR0_GPA)
    }
}

impl VtxPcieXhci {
    /// Creates a Virtual PCIe xHCI controller mapped at `bar0_gpa`.
    pub fn new(bar0_gpa: u64) -> Self {
        Self {
            xhci: VirtualXhci::new(),
            bar0_gpa,
            bar0_size: VTX_PLAT_XHCI_BAR0_SIZE,
            last_event_posts: 0,
            msi_deliveries: 0,
            mmio_accesses: 0,
        }
    }

    /// Returns `true` when `gpa` falls inside this xHCI BAR0 aperture.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.bar0_gpa && gpa < self.bar0_gpa.saturating_add(self.bar0_size)
    }

    /// Returns `true` once Slot 1 HID Absolute Tablet is addressed and EP1 IN is configured.
    pub const fn tablet_active(&self) -> bool {
        self.xhci.tablet_active()
    }

    /// Returns total HID reports DMA-delivered to EP1 IN.
    pub const fn total_reports(&self) -> u64 {
        self.xhci.total_reports()
    }

    /// Returns total xHCI command TRBs processed.
    pub const fn total_commands(&self) -> u64 {
        self.xhci.total_commands()
    }

    /// Returns total PCI MSI interrupts emitted by this xHCI adapter.
    pub const fn msi_deliveries(&self) -> u64 {
        self.msi_deliveries
    }

    /// Returns total xHCI MMIO accesses processed.
    pub const fn mmio_accesses(&self) -> u64 {
        self.mmio_accesses
    }

    /// Returns current `(abs_x, abs_y, buttons)` HID tablet coordinate state.
    pub const fn current_pointer_state(&self) -> (u16, u16, u8) {
        self.xhci.current_pointer_state()
    }

    /// Queues an absolute tablet coordinate `(x, y)` within `frame_w x frame_h` and optional
    /// evdev button edge (`272`=left, `273`=right, `274`=middle) with **zero heap allocations**.
    #[inline]
    pub fn push_abs_pointer(
        &mut self,
        x: u32,
        y: u32,
        frame_w: u32,
        frame_h: u32,
        evdev_button: Option<(u32, bool)>,
    ) {
        self.xhci.push_abs_motion(x, y, frame_w, frame_h);
        if let Some((code, pressed)) = evdev_button {
            self.xhci.push_button(code, pressed);
        }
    }

    /// Flushes queued HID reports into waiting EP1 IN TRBs with **zero heap allocations**,
    /// returning `Some(PciMsiTarget)` when a new Transfer Event triggers PCI MSI.
    #[inline]
    pub fn flush_reports<M: NvmeGuestMem>(
        &mut self,
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> Option<PciMsiTarget> {
        self.xhci.flush_pending_reports(mem);
        self.poll_msi(pci_func)
    }

    /// Performs a 32-bit xHCI BAR0 MMIO read at `gpa` (zero allocations).
    #[inline]
    pub fn mmio_read32(&mut self, gpa: u64, now_ns: u64) -> u32 {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let Some(off) = gpa.checked_sub(self.bar0_gpa) else {
            return 0;
        };
        if off >= self.bar0_size {
            return 0;
        }
        self.xhci.read32(off, now_ns)
    }

    /// Performs a 32-bit xHCI BAR0 MMIO write at `gpa` (zero allocations), returning
    /// `Some(PciMsiTarget)` when a new Event Ring TRB triggers PCI MSI.
    #[inline]
    pub fn mmio_write32<M: NvmeGuestMem>(
        &mut self,
        gpa: u64,
        val: u32,
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> Option<PciMsiTarget> {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let off = gpa.checked_sub(self.bar0_gpa)?;
        if off >= self.bar0_size {
            return None;
        }
        self.xhci.write32(off, val, mem);
        self.poll_msi(pci_func)
    }

    /// Performs a 64-bit atomic xHCI BAR0 MMIO write at `gpa` (zero allocations).
    #[inline]
    pub fn mmio_write64<M: NvmeGuestMem>(
        &mut self,
        gpa: u64,
        val: u64,
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> Option<PciMsiTarget> {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let off = gpa.checked_sub(self.bar0_gpa)?;
        if off >= self.bar0_size {
            return None;
        }
        self.xhci.write64(off, val, mem);
        self.poll_msi(pci_func)
    }

    #[inline]
    fn poll_msi(&mut self, pci_func: Option<&VtxPciFunction>) -> Option<PciMsiTarget> {
        let posts = self.xhci.interrupting_event_posts();
        if posts > self.last_event_posts {
            self.last_event_posts = posts;
            if self.xhci.irq_asserted()
                && let Some(target) = pci_func.and_then(VtxPciFunction::msi_target)
            {
                self.msi_deliveries = self.msi_deliveries.saturating_add(1);
                return Some(target);
            }
        }
        None
    }

    /// Encodes xHCI state for `CRNVTXW1` snapshots.
    pub fn encode_state(&self) -> Vec<u8> {
        self.xhci.encode_snapshot()
    }

    /// Restores xHCI state from a `CRNVTXW1` snapshot payload.
    pub fn restore_state(
        &mut self,
        bytes: &[u8],
        last_event_posts: u64,
        msi_deliveries: u64,
    ) -> Result<(), &'static str> {
        self.xhci = VirtualXhci::decode_snapshot(bytes)?;
        self.last_event_posts = last_event_posts;
        self.msi_deliveries = msi_deliveries;
        Ok(())
    }
}

/// Zero-allocation Virtual PCIe Intel 82540EM Gigabit Ethernet adapter wrapping [`VirtualE1000`]
/// with inline TX capture buffer and PCI MSI edge tracking.
#[derive(Clone, Debug)]
pub struct VtxPcieE1000 {
    e1000: VirtualE1000,
    bar0_gpa: u64,
    bar0_size: u64,
    io_bar: u16,
    last_tx_buf: [u8; MAX_E1000_CAPTURE_BYTES],
    last_tx_len: usize,
    tx_captured: u64,
    rx_injected: u64,
    msi_deliveries: u64,
    irq_was_high: bool,
    mmio_accesses: u64,
}

impl Default for VtxPcieE1000 {
    fn default() -> Self {
        Self::new(VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_IO_BAR)
    }
}

impl VtxPcieE1000 {
    /// Creates a link-up Virtual PCIe E1000 NIC with bus-mastering enabled at `bar0_gpa` /
    /// `io_bar`.
    pub fn new(bar0_gpa: u64, io_bar: u16) -> Self {
        let mut e1000 = VirtualE1000::new(true);
        // Enable PCI Bus Master cleanly using a no-op guest memory stub.
        struct NoMem;
        impl NvmeGuestMem for NoMem {
            fn read_gpa(&self, _gpa: u64, _dst: &mut [u8]) -> bool {
                false
            }
            fn write_gpa(&mut self, _gpa: u64, _src: &[u8]) -> bool {
                false
            }
        }
        e1000.set_bus_master(true, &mut NoMem, |_| {});
        Self {
            e1000,
            bar0_gpa,
            bar0_size: VTX_PLAT_E1000_BAR0_SIZE,
            io_bar,
            last_tx_buf: [0u8; MAX_E1000_CAPTURE_BYTES],
            last_tx_len: 0,
            tx_captured: 0,
            rx_injected: 0,
            msi_deliveries: 0,
            irq_was_high: false,
            mmio_accesses: 0,
        }
    }

    /// Returns `true` when `gpa` falls inside this E1000 BAR0 aperture.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.bar0_gpa && gpa < self.bar0_gpa.saturating_add(self.bar0_size)
    }

    /// Returns `true` when `port` falls inside this E1000 I/O BAR aperture.
    pub const fn contains_io_port(&self, port: u16) -> bool {
        port >= self.io_bar && port < self.io_bar.saturating_add(VIRTUAL_E1000_IO_SIZE)
    }

    /// Returns the NIC's 6-byte hardware MAC address.
    pub const fn mac(&self) -> [u8; 6] {
        self.e1000.mac()
    }

    /// Returns the most recently transmitted guest Ethernet frame slice (zero allocations).
    pub fn last_tx_frame(&self) -> &[u8] {
        &self.last_tx_buf[..self.last_tx_len]
    }

    /// Returns total guest TX frames captured.
    pub const fn tx_captured(&self) -> u64 {
        self.tx_captured
    }

    /// Returns total RX frames injected into the guest RX ring.
    pub const fn rx_injected(&self) -> u64 {
        self.rx_injected
    }

    /// Returns total PCI MSI deliveries emitted by this E1000 adapter.
    pub const fn msi_deliveries(&self) -> u64 {
        self.msi_deliveries
    }

    /// Returns total E1000 MMIO accesses serviced.
    pub const fn mmio_accesses(&self) -> u64 {
        self.mmio_accesses
    }

    /// Performs a 32-bit E1000 BAR0 MMIO read at `gpa` (zero allocations; reading `ICR` clears
    /// the latched IRQ edge).
    #[inline]
    pub fn mmio_read32(&mut self, gpa: u64) -> u32 {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let Some(off) = gpa.checked_sub(self.bar0_gpa) else {
            return 0;
        };
        if off >= self.bar0_size {
            return 0;
        }
        let val = self.e1000.read32(off);
        self.irq_was_high = self.e1000.irq_asserted();
        val
    }

    /// Performs a 32-bit E1000 BAR0 MMIO write at `gpa` with **zero heap allocations**, capturing
    /// any transmitted frame into the inline buffer and returning `(tx_emitted, msi_target)`.
    #[inline]
    pub fn mmio_write32<M: NvmeGuestMem>(
        &mut self,
        gpa: u64,
        val: u32,
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> (bool, Option<PciMsiTarget>) {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let Some(off) = gpa.checked_sub(self.bar0_gpa) else {
            return (false, None);
        };
        if off >= self.bar0_size {
            return (false, None);
        }
        let mut emitted = false;
        let last_buf = &mut self.last_tx_buf;
        let last_len = &mut self.last_tx_len;
        let tx_count = &mut self.tx_captured;
        self.e1000.write32(off, val, mem, |frame| {
            let take = frame.len().min(MAX_E1000_CAPTURE_BYTES);
            last_buf[..take].copy_from_slice(&frame[..take]);
            *last_len = take;
            *tx_count = tx_count.saturating_add(1);
            emitted = true;
        });
        let msi = self.poll_msi(pci_func);
        (emitted, msi)
    }

    /// Performs a 32-bit E1000 I/O BAR read (`io_bar..io_bar+8`, zero allocations).
    #[inline]
    pub fn io_read32(&mut self, port: u16) -> u32 {
        let Some(off) = port.checked_sub(self.io_bar) else {
            return 0;
        };
        let val = self.e1000.io_read32(off);
        self.irq_was_high = self.e1000.irq_asserted();
        val
    }

    /// Performs a 32-bit E1000 I/O BAR write (`io_bar..io_bar+8`, zero allocations).
    #[inline]
    pub fn io_write32<M: NvmeGuestMem>(
        &mut self,
        port: u16,
        val: u32,
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> (bool, Option<PciMsiTarget>) {
        let Some(off) = port.checked_sub(self.io_bar) else {
            return (false, None);
        };
        let mut emitted = false;
        let last_buf = &mut self.last_tx_buf;
        let last_len = &mut self.last_tx_len;
        let tx_count = &mut self.tx_captured;
        self.e1000.io_write32(off, val, mem, |frame| {
            let take = frame.len().min(MAX_E1000_CAPTURE_BYTES);
            last_buf[..take].copy_from_slice(&frame[..take]);
            *last_len = take;
            *tx_count = tx_count.saturating_add(1);
            emitted = true;
        });
        let msi = self.poll_msi(pci_func);
        (emitted, msi)
    }

    /// Injects one Ethernet frame into the guest RX ring via DMA with **zero heap allocations**,
    /// returning `(accepted, msi_target)`.
    #[inline]
    pub fn receive_frame<M: NvmeGuestMem>(
        &mut self,
        frame: &[u8],
        mem: &mut M,
        pci_func: Option<&VtxPciFunction>,
    ) -> (bool, Option<PciMsiTarget>) {
        let ok = self.e1000.receive_frame(frame, mem);
        if ok {
            self.rx_injected = self.rx_injected.saturating_add(1);
        }
        let msi = self.poll_msi(pci_func);
        (ok, msi)
    }

    #[inline]
    fn poll_msi(&mut self, pci_func: Option<&VtxPciFunction>) -> Option<PciMsiTarget> {
        let now_high = self.e1000.irq_asserted();
        let rising = now_high && !self.irq_was_high;
        self.irq_was_high = now_high;
        if rising && let Some(target) = pci_func.and_then(VtxPciFunction::msi_target) {
            self.msi_deliveries = self.msi_deliveries.saturating_add(1);
            return Some(target);
        }
        None
    }

    /// Encodes E1000 state for `CRNVTXW1` snapshots.
    pub fn encode_state(&self) -> Vec<u8> {
        self.e1000.encode_snapshot()
    }

    /// Restores E1000 state from a `CRNVTXW1` snapshot payload.
    pub fn restore_state(
        &mut self,
        bytes: &[u8],
        tx_captured: u64,
        rx_injected: u64,
        msi_deliveries: u64,
    ) -> Result<(), &'static str> {
        self.e1000 = VirtualE1000::decode_snapshot(bytes)?;
        self.irq_was_high = self.e1000.irq_asserted();
        self.tx_captured = tx_captured;
        self.rx_injected = rx_injected;
        self.msi_deliveries = msi_deliveries;
        Ok(())
    }
}

/// Builds a 64-byte authenticated Ethernet II frame (`EtherType 0xC4A7`, `tag` at bytes `14..18`,
/// deterministic pattern at `18..60`, IEEE CRC32 over bytes `0..60` at `60..64`) with zero
/// heap allocations.
pub fn build_vtx_e1000_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    tag: u32,
) -> [u8; VTX_PLAT_E1000_FRAME_LEN] {
    let mut frame = [0u8; VTX_PLAT_E1000_FRAME_LEN];
    frame[0..6].copy_from_slice(&dst_mac);
    frame[6..12].copy_from_slice(&src_mac);
    frame[12..14].copy_from_slice(&VTX_PLAT_ETHERTYPE.to_be_bytes());
    frame[14..18].copy_from_slice(&tag.to_le_bytes());
    let mut seed = tag ^ 0x51A7_1700;
    for b in &mut frame[18..60] {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (seed >> 24) as u8;
    }
    let crc = ethernet_crc32(&frame[0..60]);
    frame[60..64].copy_from_slice(&crc.to_le_bytes());
    frame
}

/// Verifies a 64-byte authenticated Ethernet II frame (`EtherType 0xC4A7` + IEEE CRC32) and
/// returns its embedded 32-bit payload tag, or `None` if malformed or corrupted.
pub fn verify_vtx_e1000_frame(frame: &[u8]) -> Option<u32> {
    if frame.len() < VTX_PLAT_E1000_FRAME_LEN {
        return None;
    }
    if u16::from_be_bytes([frame[12], frame[13]]) != VTX_PLAT_ETHERTYPE {
        return None;
    }
    let expected = u32::from_le_bytes([frame[60], frame[61], frame[62], frame[63]]);
    let actual = ethernet_crc32(&frame[0..60]);
    if expected != actual {
        return None;
    }
    Some(u32::from_le_bytes([
        frame[14], frame[15], frame[16], frame[17],
    ]))
}

/// Builds the host's authenticated echo reply frame from a validated guest TX frame by swapping
/// MAC addresses and XORing the payload tag with [`VTX_PLAT_E1000_ECHO_XOR`] (zero allocations).
pub fn build_vtx_e1000_echo_reply(tx_frame: &[u8]) -> Option<[u8; VTX_PLAT_E1000_FRAME_LEN]> {
    let tag = verify_vtx_e1000_frame(tx_frame)?;
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    dst_mac.copy_from_slice(&tx_frame[6..12]);
    src_mac.copy_from_slice(&tx_frame[0..6]);
    Some(build_vtx_e1000_frame(
        dst_mac,
        src_mac,
        tag ^ VTX_PLAT_E1000_ECHO_XOR,
    ))
}

// ============================================================================
// Sparse 34.2 MiB GPT + FAT32 NVMe Boot Disk & Real PE32+ `\EFI\BOOT\BOOTX64.EFI`
// ============================================================================

/// Validated PE32+ x86-64 UEFI Application header metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pe32PlusInfo {
    pub machine: u16,
    pub optional_magic: u16,
    pub subsystem: u16,
    pub entry_rva: u32,
    pub image_base: u64,
    pub size_of_image: u32,
    pub text_rva: u32,
    pub text_raw_off: u32,
    pub text_raw_size: u32,
}

/// Validates a PE32+ x86-64 `EFI_APPLICATION` binary fail-closed (no panics on arbitrary bytes).
pub fn parse_pe32_plus_header(pe: &[u8]) -> Result<Pe32PlusInfo, &'static str> {
    if pe.len() < 0x180 {
        return Err("PE32+ image too short");
    }
    if &pe[0..2] != b"MZ" {
        return Err("missing MZ DOS header");
    }
    let lfanew = u32::from_le_bytes([pe[0x3C], pe[0x3D], pe[0x3E], pe[0x3F]]) as usize;
    if lfanew < 0x40
        || lfanew
            .checked_add(24 + 240 + 40)
            .is_none_or(|e| e > pe.len())
    {
        return Err("invalid e_lfanew offset");
    }
    if &pe[lfanew..lfanew + 4] != b"PE\0\0" {
        return Err("missing PE signature");
    }
    let coff = lfanew + 4;
    let machine = u16::from_le_bytes([pe[coff], pe[coff + 1]]);
    if machine != 0x8664 {
        return Err("PE machine is not x86-64 (0x8664)");
    }
    let num_sections = u16::from_le_bytes([pe[coff + 2], pe[coff + 3]]);
    let opt_size = u16::from_le_bytes([pe[coff + 16], pe[coff + 17]]) as usize;
    if num_sections == 0 || opt_size < 112 {
        return Err("invalid COFF section count or optional header size");
    }
    let opt = coff + 20;
    let sec_start = opt + opt_size;
    if sec_start.checked_add(40).is_none_or(|e| e > pe.len()) {
        return Err("PE section table truncated");
    }
    let optional_magic = u16::from_le_bytes([pe[opt], pe[opt + 1]]);
    if optional_magic != 0x020B {
        return Err("optional header magic is not PE32+ (0x020B)");
    }
    let entry_rva = u32::from_le_bytes([pe[opt + 16], pe[opt + 17], pe[opt + 18], pe[opt + 19]]);
    let image_base = u64::from_le_bytes([
        pe[opt + 24],
        pe[opt + 25],
        pe[opt + 26],
        pe[opt + 27],
        pe[opt + 28],
        pe[opt + 29],
        pe[opt + 30],
        pe[opt + 31],
    ]);
    let size_of_image =
        u32::from_le_bytes([pe[opt + 56], pe[opt + 57], pe[opt + 58], pe[opt + 59]]);
    let subsystem = u16::from_le_bytes([pe[opt + 68], pe[opt + 69]]);
    if subsystem != 10 {
        return Err("PE subsystem is not EFI_APPLICATION (10)");
    }

    let text_rva = u32::from_le_bytes([
        pe[sec_start + 12],
        pe[sec_start + 13],
        pe[sec_start + 14],
        pe[sec_start + 15],
    ]);
    let text_raw_size = u32::from_le_bytes([
        pe[sec_start + 16],
        pe[sec_start + 17],
        pe[sec_start + 18],
        pe[sec_start + 19],
    ]);
    let text_raw_off = u32::from_le_bytes([
        pe[sec_start + 20],
        pe[sec_start + 21],
        pe[sec_start + 22],
        pe[sec_start + 23],
    ]);
    let raw_end = (text_raw_off as usize)
        .checked_add(text_raw_size as usize)
        .ok_or("PE section bounds overflow")?;
    if text_raw_size == 0 || raw_end > pe.len() {
        return Err("PE .text section out of file bounds");
    }
    if entry_rva < text_rva || entry_rva >= text_rva.saturating_add(text_raw_size) {
        return Err("PE entry point outside .text section");
    }
    Ok(Pe32PlusInfo {
        machine,
        optional_magic,
        subsystem,
        entry_rva,
        image_base,
        size_of_image,
        text_rva,
        text_raw_off,
        text_raw_size,
    })
}

/// Sparse 34.2 MiB GPT + FAT32 virtual NVMe boot disk containing a real PE32+
/// `\EFI\BOOT\BOOTX64.EFI`. Untouched sectors read as zero with zero heap allocations.
#[derive(Clone, Debug)]
pub struct VtxUefiBootDisk {
    total_sectors: u64,
    sectors: BTreeMap<u64, [u8; 512]>,
    reads: u64,
    writes: u64,
}

impl VtxUefiBootDisk {
    /// Builds the deterministic 34.2 MiB GPT + FAT32 disk with valid GPT CRC32s, valid FAT32
    /// BPB/FSInfo/FAT1/FAT2 (`>= 65525` clusters), `/EFI/BOOT/BOOTX64.EFI`, and backup GPT.
    pub fn build() -> Self {
        Self::build_with_bootx64(build_vtx_bootx64_efi())
    }

    /// Builds the deterministic 34.2 MiB GPT + FAT32 disk populated with a caller-provided
    /// [`VTX_UEFI_BOOTX64_BYTES`]-byte PE32+ `\EFI\BOOT\BOOTX64.EFI` binary.
    pub fn build_with_bootx64(bootx64: Vec<u8>) -> Self {
        let total = VTX_UEFI_DISK_TOTAL_SECTORS;
        let esp_start = VTX_UEFI_ESP_START_LBA;
        let esp_end = total - 34;
        let esp_sectors = (esp_end - esp_start + 1) as u32;
        assert_eq!(bootx64.len(), VTX_UEFI_BOOTX64_BYTES);

        let mut sectors = BTreeMap::<u64, [u8; 512]>::new();

        // 1. LBA 0: GPT Protective MBR (partition type 0xEE, boot signature 0x55AA).
        let mut mbr = [0u8; 512];
        mbr[446 + 4] = 0xEE;
        mbr[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
        mbr[446 + 12..446 + 16].copy_from_slice(&((total - 1) as u32).to_le_bytes());
        mbr[510] = 0x55;
        mbr[511] = 0xAA;
        sectors.insert(0, mbr);

        // 2. Partition Entry Array (128 entries x 128 B = 16 KiB = 32 sectors; only Entry 0 set).
        //    EFI System Partition Type GUID: C12A7328-F81F-11D2-BA4B-00A0C93EC93B
        let mut part_array = vec![0u8; 128 * 128];
        let esp_type_guid: [u8; 16] = [
            0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E,
            0xC9, 0x3B,
        ];
        let esp_part_guid: [u8; 16] = [
            0x43, 0x52, 0x41, 0x4E, 0x17, 0x00, 0x20, 0x26, 0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6,
            0xF7, 0x01,
        ];
        part_array[0..16].copy_from_slice(&esp_type_guid);
        part_array[16..32].copy_from_slice(&esp_part_guid);
        part_array[32..40].copy_from_slice(&esp_start.to_le_bytes());
        part_array[40..48].copy_from_slice(&esp_end.to_le_bytes());
        // UTF-16LE Partition Name: "CRANOS_ESP"
        for (i, ch) in "CRANOS_ESP".encode_utf16().enumerate() {
            let off = 56 + i * 2;
            part_array[off..off + 2].copy_from_slice(&ch.to_le_bytes());
        }
        let entries_crc = crc32_ieee(&part_array);
        let mut part_sec0 = [0u8; 512];
        part_sec0.copy_from_slice(&part_array[0..512]);
        sectors.insert(2, part_sec0);
        sectors.insert(total - 33, part_sec0);

        // 3. Primary GPT Header (LBA 1) & Backup GPT Header (LBA total - 1).
        let disk_guid: [u8; 16] = [
            0x43, 0x52, 0x41, 0x4E, 0x55, 0x45, 0x46, 0x49, 0x17, 0x00, 0x20, 0x26, 0xAA, 0xBB,
            0xCC, 0x17,
        ];
        let make_gpt = |my_lba: u64, alt_lba: u64, entries_lba: u64| -> [u8; 512] {
            let mut h = [0u8; 512];
            h[0..8].copy_from_slice(b"EFI PART");
            h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
            h[12..16].copy_from_slice(&92u32.to_le_bytes());
            h[24..32].copy_from_slice(&my_lba.to_le_bytes());
            h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
            h[40..48].copy_from_slice(&esp_start.to_le_bytes());
            h[48..56].copy_from_slice(&esp_end.to_le_bytes());
            h[56..72].copy_from_slice(&disk_guid);
            h[72..80].copy_from_slice(&entries_lba.to_le_bytes());
            h[80..84].copy_from_slice(&128u32.to_le_bytes());
            h[84..88].copy_from_slice(&128u32.to_le_bytes());
            h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
            let hdr_crc = crc32_ieee(&h[0..92]);
            h[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
            h
        };
        sectors.insert(1, make_gpt(1, total - 1, 2));
        sectors.insert(total - 1, make_gpt(total - 1, 1, total - 33));

        // 4. FAT32 VBR (LBA 34) + Backup VBR (LBA 40) + FSInfo (LBA 35).
        let mut vbr = [0u8; 512];
        vbr[0..3].copy_from_slice(&[0xEB, 0x58, 0x90]);
        vbr[3..11].copy_from_slice(b"CRANOS17");
        vbr[11..13].copy_from_slice(&512u16.to_le_bytes()); // bytes/sector
        vbr[13] = 1; // sectors/cluster = 1 (512 B clusters -> >=65525 clusters = strict FAT32!)
        vbr[14..16].copy_from_slice(&VTX_UEFI_FAT32_RESERVED.to_le_bytes());
        vbr[16] = 2; // 2 FATs
        vbr[21] = 0xF8; // fixed disk
        vbr[24..26].copy_from_slice(&63u16.to_le_bytes());
        vbr[26..28].copy_from_slice(&255u16.to_le_bytes());
        vbr[28..32].copy_from_slice(&(esp_start as u32).to_le_bytes());
        vbr[32..36].copy_from_slice(&esp_sectors.to_le_bytes());
        vbr[36..40].copy_from_slice(&VTX_UEFI_FAT32_FAT_SECTORS.to_le_bytes());
        vbr[44..48].copy_from_slice(&2u32.to_le_bytes()); // RootCluster = 2
        vbr[48..50].copy_from_slice(&1u16.to_le_bytes()); // FSInfo = 1
        vbr[50..52].copy_from_slice(&6u16.to_le_bytes()); // BackupBootSector = 6
        vbr[64] = 0x80;
        vbr[66] = 0x29;
        vbr[67..71].copy_from_slice(&0x2026_0017u32.to_le_bytes());
        vbr[71..82].copy_from_slice(b"CRANOS_UEFI");
        vbr[82..90].copy_from_slice(b"FAT32   ");
        vbr[510] = 0x55;
        vbr[511] = 0xAA;
        sectors.insert(esp_start, vbr);
        sectors.insert(esp_start + 6, vbr);

        let mut fsi = [0u8; 512];
        fsi[0..4].copy_from_slice(&0x4161_5252u32.to_le_bytes());
        fsi[484..488].copy_from_slice(&0x6141_7272u32.to_le_bytes());
        fsi[488..492].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        fsi[492..496].copy_from_slice(&32u32.to_le_bytes());
        fsi[510] = 0x55;
        fsi[511] = 0xAA;
        sectors.insert(esp_start + 1, fsi);

        // 5. FAT1 (LBA 66) & FAT2 (LBA 612): sector 0 holds clusters 0..127.
        let mut fat0 = [0u8; 512];
        let set_fat_entry = |sec: &mut [u8; 512], cl: u32, val: u32| {
            let off = (cl as usize) * 4;
            sec[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        set_fat_entry(&mut fat0, 0, 0x0FFF_FFF8);
        set_fat_entry(&mut fat0, 1, 0x0FFF_FFFF);
        set_fat_entry(&mut fat0, 2, 0x0FFF_FFFF); // Root dir
        set_fat_entry(&mut fat0, 3, 0x0FFF_FFFF); // /EFI
        set_fat_entry(&mut fat0, 4, 0x0FFF_FFFF); // /EFI/BOOT
        for i in 0..VTX_UEFI_BOOTX64_SECTORS {
            let cl = VTX_UEFI_BOOTX64_CLUSTER + i;
            let next = if i + 1 == VTX_UEFI_BOOTX64_SECTORS {
                0x0FFF_FFFF
            } else {
                cl + 1
            };
            set_fat_entry(&mut fat0, cl, next);
        }
        let fat1_lba = esp_start + u64::from(VTX_UEFI_FAT32_RESERVED);
        let fat2_lba = fat1_lba + u64::from(VTX_UEFI_FAT32_FAT_SECTORS);
        sectors.insert(fat1_lba, fat0);
        sectors.insert(fat2_lba, fat0);

        // 6. FAT32 Directories (Clusters 2, 3, 4).
        let make_dirent = |name: &[u8; 11], attr: u8, cluster: u32, size: u32| -> [u8; 32] {
            let mut e = [0u8; 32];
            e[0..11].copy_from_slice(name);
            e[11] = attr;
            e[20..22].copy_from_slice(&((cluster >> 16) as u16).to_le_bytes());
            e[26..28].copy_from_slice(&(cluster as u16).to_le_bytes());
            e[28..32].copy_from_slice(&size.to_le_bytes());
            e
        };
        let mut root_dir = [0u8; 512];
        root_dir[0..32].copy_from_slice(&make_dirent(b"CRANOS_UEFI", 0x08, 0, 0));
        root_dir[32..64].copy_from_slice(&make_dirent(b"EFI        ", 0x10, 3, 0));
        sectors.insert(VTX_UEFI_FAT32_DATA_LBA, root_dir);

        let mut efi_dir = [0u8; 512];
        efi_dir[0..32].copy_from_slice(&make_dirent(b".          ", 0x10, 3, 0));
        efi_dir[32..64].copy_from_slice(&make_dirent(b"..         ", 0x10, 0, 0));
        efi_dir[64..96].copy_from_slice(&make_dirent(b"BOOT       ", 0x10, 4, 0));
        sectors.insert(VTX_UEFI_FAT32_DATA_LBA + 1, efi_dir);

        let mut boot_dir = [0u8; 512];
        boot_dir[0..32].copy_from_slice(&make_dirent(b".          ", 0x10, 4, 0));
        boot_dir[32..64].copy_from_slice(&make_dirent(b"..         ", 0x10, 3, 0));
        boot_dir[64..96].copy_from_slice(&make_dirent(
            b"BOOTX64 EFI",
            0x20,
            VTX_UEFI_BOOTX64_CLUSTER,
            bootx64.len() as u32,
        ));
        sectors.insert(VTX_UEFI_FAT32_DATA_LBA + 2, boot_dir);

        // 7. `\EFI\BOOT\BOOTX64.EFI` data clusters (`5..5+16`).
        let (chunks, _) = bootx64.as_chunks::<512>();
        for (i, chunk) in chunks.iter().enumerate() {
            sectors.insert(VTX_UEFI_BOOTX64_LBA + (i as u64), *chunk);
        }

        Self {
            total_sectors: total,
            sectors,
            reads: 0,
            writes: 0,
        }
    }

    /// Returns the raw LBA 1 GPT header slice for deterministic NVMe namespace ID derivation.
    pub fn gpt_lba1(&self) -> &[u8] {
        self.sectors.get(&1).map(|s| s.as_slice()).unwrap_or(&[])
    }

    /// Returns the raw 512-byte sector at `lba`, or `None` if untouched/zero.
    pub fn raw_sector(&self, lba: u64) -> Option<&[u8; 512]> {
        self.sectors.get(&lba)
    }

    /// Returns the number of populated non-zero sectors stored sparsely.
    pub fn stored_sector_count(&self) -> usize {
        self.sectors.len()
    }

    /// Returns total sector read calls serviced.
    pub const fn reads(&self) -> u64 {
        self.reads
    }

    /// Returns total sector write calls serviced.
    pub const fn writes(&self) -> u64 {
        self.writes
    }

    /// Builds a deterministic [`NvmeNamespaceSpec`] bound to this GPT disk.
    pub fn namespace_spec(&self) -> NvmeNamespaceSpec {
        NvmeNamespaceSpec::from_backing_and_gpt(
            self.total_sectors,
            b"cranos-vtx-ovmf-nvme0",
            Some(self.gpt_lba1()),
        )
    }

    /// Parses GPT -> ESP FAT32 -> `/EFI/BOOT/BOOTX64.EFI` and validates its PE32+ header.
    pub fn verify_gpt_fat32_bootx64(&self) -> Result<(u64, Pe32PlusInfo), &'static str> {
        let lba1 = self.sectors.get(&1).ok_or("missing GPT header at LBA 1")?;
        if &lba1[0..8] != b"EFI PART" {
            return Err("invalid GPT signature");
        }
        let mut hdr_copy = [0u8; 92];
        hdr_copy.copy_from_slice(&lba1[0..92]);
        let stored_crc =
            u32::from_le_bytes([hdr_copy[16], hdr_copy[17], hdr_copy[18], hdr_copy[19]]);
        hdr_copy[16..20].fill(0);
        if crc32_ieee(&hdr_copy) != stored_crc {
            return Err("GPT header CRC32 mismatch");
        }
        let part0 = self.sectors.get(&2).ok_or("missing GPT entry array")?;
        let esp_start = u64::from_le_bytes(part0[32..40].try_into().unwrap());
        let vbr = self.sectors.get(&esp_start).ok_or("missing FAT32 VBR")?;
        if &vbr[82..90] != b"FAT32   " || vbr[510] != 0x55 || vbr[511] != 0xAA {
            return Err("invalid FAT32 VBR");
        }
        let rsvd = u16::from_le_bytes([vbr[14], vbr[15]]) as u64;
        let fats = u64::from(vbr[16]);
        let fat_sz = u32::from_le_bytes([vbr[36], vbr[37], vbr[38], vbr[39]]) as u64;
        let data_lba = esp_start + rsvd + fats * fat_sz;

        let find_entry = |dir_cl: u32, target: &[u8; 11]| -> Option<(u32, u32)> {
            let sec = self.sectors.get(&(data_lba + u64::from(dir_cl - 2)))?;
            let (entries, _) = sec.as_chunks::<32>();
            for e in entries {
                if &e[0..11] == target {
                    let hi = u16::from_le_bytes([e[20], e[21]]) as u32;
                    let lo = u16::from_le_bytes([e[26], e[27]]) as u32;
                    let sz = u32::from_le_bytes([e[28], e[29], e[30], e[31]]);
                    return Some(((hi << 16) | lo, sz));
                }
            }
            None
        };
        let (efi_cl, _) = find_entry(2, b"EFI        ").ok_or("missing /EFI dir")?;
        let (boot_cl, _) = find_entry(efi_cl, b"BOOT       ").ok_or("missing /EFI/BOOT dir")?;
        let (file_cl, file_sz) =
            find_entry(boot_cl, b"BOOTX64 EFI").ok_or("missing BOOTX64.EFI")?;
        let file_lba = data_lba + u64::from(file_cl - 2);
        let sec_count = (file_sz as usize).div_ceil(512);
        let mut pe = vec![0u8; sec_count * 512];
        for i in 0..sec_count {
            if let Some(s) = self.sectors.get(&(file_lba + i as u64)) {
                pe[i * 512..(i + 1) * 512].copy_from_slice(s);
            }
        }
        pe.truncate(file_sz as usize);
        let info = parse_pe32_plus_header(&pe)?;
        Ok((file_lba, info))
    }
}

impl NvmeBackend for VtxUefiBootDisk {
    fn total_sectors(&self) -> u64 {
        self.total_sectors
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        if !dst.len().is_multiple_of(NVME_SECTOR_BYTES as usize) {
            return false;
        }
        let count = (dst.len() / (NVME_SECTOR_BYTES as usize)) as u64;
        if lba
            .checked_add(count)
            .is_none_or(|e| e > self.total_sectors)
        {
            return false;
        }
        let (chunks, _) = dst.as_chunks_mut::<512>();
        for (i, chunk) in chunks.iter_mut().enumerate() {
            if let Some(src) = self.sectors.get(&(lba + i as u64)) {
                chunk.copy_from_slice(src);
            } else {
                chunk.fill(0);
            }
        }
        self.reads = self.reads.saturating_add(1);
        true
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        if !src.len().is_multiple_of(NVME_SECTOR_BYTES as usize) {
            return false;
        }
        let count = (src.len() / (NVME_SECTOR_BYTES as usize)) as u64;
        if lba
            .checked_add(count)
            .is_none_or(|e| e > self.total_sectors)
        {
            return false;
        }
        let (chunks, _) = src.as_chunks::<512>();
        for (i, chunk) in chunks.iter().enumerate() {
            self.sectors.insert(lba + i as u64, *chunk);
        }
        self.writes = self.writes.saturating_add(1);
        true
    }
}

// ============================================================================
// Complete 5-Device UEFI Platform & `CRNVTXW1` Authenticated Snapshot
// ============================================================================

/// Complete Intel VT-x Phase 17 UEFI Platform bridging PCIe ECAM (`00:00.0` Host Bridge,
/// `00:02.0` NVMe, `00:03.0` Bochs GOP, `00:04.0` xHCI HID Tablet, `00:05.0` E1000 NIC),
/// `VtxFwCfg`, CMOS/RTC, ACPI PM Timer, Virtual LAPIC, and Virtual IOAPIC.
#[derive(Clone, Debug)]
pub struct VtxOvmfPlatform {
    /// PCIe ECAM configuration space (`0xB000_0000`).
    pub ecam: VtxPciEcam,
    /// Virtual Local APIC (`0xFEE0_0000`).
    pub lapic: VtxVirtualLapic,
    /// Virtual IOAPIC (`0xFEC0_0000`).
    pub ioapic: VtxVirtualIoapic,
    /// Zero-alloc QEMU-compatible `fw_cfg`.
    pub fw_cfg: VtxFwCfg,
    /// Zero-alloc CMOS/RTC.
    pub cmos: VtxCmosRtc,
    /// Zero-alloc ACPI PM Timer.
    pub pm_timer: VtxAcpiPmTimer,
    /// Zero-alloc Bochs VBE GOP display (`00:03.0`).
    pub gop: VtxBochsGop,
    /// Virtual PCIe NVMe 1.4 controller (`00:02.0`).
    pub nvme: crate::virtual_nvme::VirtualNvme,
    /// Sparse GPT + FAT32 + PE32+ `\EFI\BOOT\BOOTX64.EFI` disk backing NVMe.
    pub disk: VtxUefiBootDisk,
    /// Virtual PCIe xHCI USB 3.0 HID Absolute Tablet (`00:04.0`).
    pub xhci: VtxPcieXhci,
    /// Virtual PCIe Intel 82540EM Gigabit Ethernet (`00:05.0`).
    pub e1000: VtxPcieE1000,
    nvme_last_cqe_posts: u64,
    nvme_msi_deliveries: u64,
}

impl VtxOvmfPlatform {
    /// Constructs a full 5-device Intel VT-x UEFI platform backed by [`VtxUefiBootDisk::build`].
    pub fn new(ram_bytes: usize, start_ns: u64, utc: RtcUtc) -> Self {
        let mut ecam = VtxPciEcam::new_default();
        let _ = ecam.register_function(nvme_pci_function(VTX_UEFI_NVME_BAR0_GPA as u32));
        let _ = ecam.register_function(bochs_gop_pci_function(
            VTX_UEFI_BOCHS_LFB_GPA as u32,
            VTX_UEFI_BOCHS_LFB_SIZE as u32,
        ));
        let _ = ecam.register_function(xhci_pci_function(VTX_PLAT_XHCI_BAR0_GPA as u32));
        let _ = ecam.register_function(e1000_pci_function(
            VTX_PLAT_E1000_BAR0_GPA as u32,
            u32::from(VTX_PLAT_E1000_IO_BAR),
        ));
        let disk = VtxUefiBootDisk::build();
        let nvme =
            crate::virtual_nvme::VirtualNvme::new_namespace_specs(vec![disk.namespace_spec()]);
        Self {
            ecam,
            lapic: VtxVirtualLapic::new(0),
            ioapic: VtxVirtualIoapic::new(0),
            fw_cfg: VtxFwCfg::new(ram_bytes, 1),
            cmos: VtxCmosRtc::new(ram_bytes, 1, utc),
            pm_timer: VtxAcpiPmTimer::new(start_ns),
            gop: VtxBochsGop::new(VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE),
            nvme,
            disk,
            xhci: VtxPcieXhci::new(VTX_PLAT_XHCI_BAR0_GPA),
            e1000: VtxPcieE1000::new(VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_IO_BAR),
            nvme_last_cqe_posts: 0,
            nvme_msi_deliveries: 0,
        }
    }

    /// Returns total NVMe PCI MSI deliveries emitted.
    pub const fn nvme_msi_deliveries(&self) -> u64 {
        self.nvme_msi_deliveries
    }

    /// Services a guest I/O port read (`IN`) with zero heap allocations.
    pub fn pio_in(&mut self, port: u16, width: u8, now_ns: u64) -> u32 {
        if self.e1000.contains_io_port(port) {
            return self.e1000.io_read32(port);
        }
        match port {
            FW_CFG_DATA_PORT => u32::from(self.fw_cfg.read_data_byte()),
            FW_CFG_DMA_HI_PORT | FW_CFG_DMA_LO_PORT => self.fw_cfg.read_dma_sig(port),
            crate::vtx_uefi_ovmf::VTX_CMOS_DATA_PORT => u32::from(self.cmos.read_data()),
            VBE_DISPI_DATA_PORT => u32::from(self.gop.read_data()),
            VTX_OVMF_DEBUGCON_PORT => 0xE9,
            p if VtxAcpiPmTimer::contains_port(p) => self.pm_timer.read_port(p, now_ns),
            _ => match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            },
        }
    }

    /// Services a guest I/O port write (`OUT`) with zero heap allocations.
    pub fn pio_out<R, W>(&mut self, port: u16, val: u32, read_mem: R, write_mem: W)
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        match port {
            FW_CFG_SEL_PORT => self.fw_cfg.write_selector(val as u16),
            FW_CFG_DMA_HI_PORT => self.fw_cfg.write_dma_hi(val),
            FW_CFG_DMA_LO_PORT => {
                let _ = self.fw_cfg.execute_dma(val, read_mem, write_mem);
            }
            crate::vtx_uefi_ovmf::VTX_CMOS_INDEX_PORT => self.cmos.write_index(val as u8),
            crate::vtx_uefi_ovmf::VTX_CMOS_DATA_PORT => self.cmos.write_data(val as u8),
            VBE_DISPI_INDEX_PORT => self.gop.write_index(val as u16),
            VBE_DISPI_DATA_PORT => self.gop.write_data(val as u16),
            p if VtxAcpiPmTimer::contains_port(p) => self.pm_timer.write_port(p, val),
            _ => {}
        }
    }

    /// Services a guest MMIO read across ECAM, NVMe, xHCI, E1000, LAPIC, and IOAPIC (zero allocs).
    pub fn mmio_read(&mut self, gpa: u64, width: u8, now_ns: u64) -> Option<u32> {
        if self.ecam.contains_gpa(gpa) {
            return Some(self.ecam.mmio_read(gpa - self.ecam.base_gpa(), width));
        }
        if (VTX_UEFI_NVME_BAR0_GPA
            ..VTX_UEFI_NVME_BAR0_GPA + crate::vtx_uefi_ovmf::VTX_UEFI_NVME_BAR0_SIZE)
            .contains(&gpa)
        {
            return Some(self.nvme.read32(gpa - VTX_UEFI_NVME_BAR0_GPA));
        }
        if self.xhci.contains_gpa(gpa) {
            return Some(self.xhci.mmio_read32(gpa, now_ns));
        }
        if self.e1000.contains_gpa(gpa) {
            return Some(self.e1000.mmio_read32(gpa));
        }
        if VtxVirtualLapic::contains_gpa(gpa) {
            return Some(self.lapic.mmio_read(gpa - VTX_LAPIC_MMIO_BASE));
        }
        if VtxVirtualIoapic::contains_gpa(gpa) {
            return Some(self.ioapic.mmio_read(gpa - VTX_IOAPIC_MMIO_BASE));
        }
        None
    }

    /// Services a guest MMIO write across ECAM, NVMe, xHCI, E1000, LAPIC, and IOAPIC.
    /// When the guest transmits an authenticated Ethernet frame over E1000, immediately injects
    /// the authenticated echo reply into the guest RX ring (zero allocations!).
    /// Returns `Some(msi_target)` when mapped, or `None` if `gpa` is unmapped.
    pub fn mmio_write<M: NvmeGuestMem>(
        &mut self,
        gpa: u64,
        width: u8,
        val: u64,
        mem: &mut M,
    ) -> Option<Option<PciMsiTarget>> {
        if self.ecam.contains_gpa(gpa) {
            self.ecam
                .mmio_write(gpa - self.ecam.base_gpa(), width, val as u32);
            return Some(None);
        }
        if (VTX_UEFI_NVME_BAR0_GPA
            ..VTX_UEFI_NVME_BAR0_GPA + crate::vtx_uefi_ovmf::VTX_UEFI_NVME_BAR0_SIZE)
            .contains(&gpa)
        {
            self.nvme.write32(
                gpa - VTX_UEFI_NVME_BAR0_GPA,
                val as u32,
                mem,
                &mut self.disk,
            );
            let posts = self.nvme.interrupting_cqe_posts();
            let mut msi = None;
            if posts > self.nvme_last_cqe_posts {
                self.nvme_last_cqe_posts = posts;
                if self.nvme.irq_asserted() {
                    let pci_fn = self.ecam.find_func(
                        VTX_UEFI_NVME_BDF.0,
                        VTX_UEFI_NVME_BDF.1,
                        VTX_UEFI_NVME_BDF.2,
                    );
                    if let Some(target) = pci_fn.and_then(VtxPciFunction::msi_target) {
                        self.nvme_msi_deliveries = self.nvme_msi_deliveries.saturating_add(1);
                        self.lapic.latch_vector(target.vector);
                        msi = Some(target);
                    }
                }
            }
            return Some(msi);
        }
        if self.xhci.contains_gpa(gpa) {
            let pci_fn = self.ecam.find_func(
                VTX_PLAT_XHCI_BDF.0,
                VTX_PLAT_XHCI_BDF.1,
                VTX_PLAT_XHCI_BDF.2,
            );
            let msi = if width == 8 {
                self.xhci.mmio_write64(gpa, val, mem, pci_fn)
            } else {
                self.xhci.mmio_write32(gpa, val as u32, mem, pci_fn)
            };
            if let Some(target) = msi {
                self.lapic.latch_vector(target.vector);
            }
            return Some(msi);
        }
        if self.e1000.contains_gpa(gpa) {
            let pci_fn = self.ecam.find_func(
                VTX_PLAT_E1000_BDF.0,
                VTX_PLAT_E1000_BDF.1,
                VTX_PLAT_E1000_BDF.2,
            );
            let (tx_emitted, mut msi) = self.e1000.mmio_write32(gpa, val as u32, mem, pci_fn);
            if tx_emitted
                && let Some(reply) = build_vtx_e1000_echo_reply(self.e1000.last_tx_frame())
            {
                let (_, rx_msi) = self.e1000.receive_frame(&reply, mem, pci_fn);
                if msi.is_none() {
                    msi = rx_msi;
                }
            }
            if let Some(target) = msi {
                self.lapic.latch_vector(target.vector);
            }
            return Some(msi);
        }
        if VtxVirtualLapic::contains_gpa(gpa) {
            let _ = self.lapic.mmio_write(gpa - VTX_LAPIC_MMIO_BASE, val as u32);
            return Some(None);
        }
        if VtxVirtualIoapic::contains_gpa(gpa) {
            self.ioapic
                .mmio_write(gpa - VTX_IOAPIC_MMIO_BASE, val as u32);
            return Some(None);
        }
        None
    }

    /// Captures a complete CRC32-authenticated `CRNVTXW1` platform snapshot.
    pub fn capture_snapshot(
        &self,
        vcpu: VtxGuestSnapshot,
        gop_frame1_crc: u32,
    ) -> VtxPlatformSnapshot {
        let cap_msi = |bdf: (u8, u8, u8)| -> PciMsiSavedState {
            match self.ecam.find_func(bdf.0, bdf.1, bdf.2) {
                Some(f) => PciMsiSavedState {
                    ctrl: f.msi_ctrl,
                    addr_lo: f.msi_addr_lo,
                    addr_hi: f.msi_addr_hi,
                    data: f.msi_data,
                },
                None => PciMsiSavedState::default(),
            }
        };
        VtxPlatformSnapshot {
            vcpu_blob: vcpu.encode(),
            nvme_blob: self.nvme.encode_snapshot(),
            xhci_blob: self.xhci.encode_state(),
            e1000_blob: self.e1000.encode_state(),
            fw_cfg_selector: self.fw_cfg.selector(),
            fw_cfg_offset: self.fw_cfg.offset() as u64,
            fw_cfg_dma_hi: self.fw_cfg.dma_addr_hi(),
            cmos_index: self.cmos.index(),
            cmos_binary: self.cmos.is_binary(),
            gop_state: self.gop.state(),
            nvme_msi: cap_msi(VTX_UEFI_NVME_BDF),
            xhci_msi: cap_msi(VTX_PLAT_XHCI_BDF),
            e1000_msi: cap_msi(VTX_PLAT_E1000_BDF),
            nvme_last_cqe_posts: self.nvme_last_cqe_posts,
            nvme_msi_deliveries: self.nvme_msi_deliveries,
            xhci_last_event_posts: self.xhci.last_event_posts,
            xhci_msi_deliveries: self.xhci.msi_deliveries,
            e1000_tx_captured: self.e1000.tx_captured,
            e1000_rx_injected: self.e1000.rx_injected,
            e1000_msi_deliveries: self.e1000.msi_deliveries,
            lapic_svr: self.lapic.mmio_read(0x0F0),
            lapic_tpr: self.lapic.mmio_read(0x080),
            gop_frame1_crc,
        }
    }

    /// Restores every device register, MSI capability, and queue ring from a verified `CRNVTXW1`
    /// snapshot so a CoW clone resumes seamlessly in 64-bit Long Mode.
    pub fn restore_snapshot(&mut self, snap: &VtxPlatformSnapshot) -> Result<(), &'static str> {
        self.fw_cfg.restore_cursor(
            snap.fw_cfg_selector,
            snap.fw_cfg_offset as usize,
            snap.fw_cfg_dma_hi,
        );
        self.cmos.restore_state(snap.cmos_index, snap.cmos_binary);
        self.gop.restore_state(snap.gop_state);
        self.nvme = crate::virtual_nvme::VirtualNvme::decode_snapshot(&snap.nvme_blob)?;
        self.nvme_last_cqe_posts = snap.nvme_last_cqe_posts;
        self.nvme_msi_deliveries = snap.nvme_msi_deliveries;
        self.xhci.restore_state(
            &snap.xhci_blob,
            snap.xhci_last_event_posts,
            snap.xhci_msi_deliveries,
        )?;
        self.e1000.restore_state(
            &snap.e1000_blob,
            snap.e1000_tx_captured,
            snap.e1000_rx_injected,
            snap.e1000_msi_deliveries,
        )?;
        for (bdf, msi) in [
            (VTX_UEFI_NVME_BDF, snap.nvme_msi),
            (VTX_PLAT_XHCI_BDF, snap.xhci_msi),
            (VTX_PLAT_E1000_BDF, snap.e1000_msi),
        ] {
            let base = VtxPciEcam::ecam_offset(bdf.0, bdf.1, bdf.2, VTX_PCI_MSI_CAP_OFF as u16);
            self.ecam.mmio_write(base + 4, 4, msi.addr_lo);
            self.ecam.mmio_write(base + 8, 4, msi.addr_hi);
            self.ecam.mmio_write(base + 12, 4, u32::from(msi.data));
            self.ecam.mmio_write(base, 4, u32::from(msi.ctrl) << 16);
        }
        let _ = self.lapic.mmio_write(0x0F0, snap.lapic_svr);
        let _ = self.lapic.mmio_write(0x080, snap.lapic_tpr);
        Ok(())
    }
}

/// Saved PCI MSI capability registers for one PCIe endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PciMsiSavedState {
    pub ctrl: u16,
    pub addr_lo: u32,
    pub addr_hi: u32,
    pub data: u16,
}

/// Errors returned when decoding or authenticating a `CRNVTXW1` platform snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxPlatformSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    TruncatedBody,
    InvalidVcpuSnapshot,
    InvalidNvmeSnapshot,
    InvalidXhciSnapshot,
    InvalidE1000Snapshot,
}

/// Full CRC32-authenticated `CRNVTXW1` Intel VT-x UEFI + NVMe + GOP + xHCI + E1000 snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPlatformSnapshot {
    pub vcpu_blob: Vec<u8>,
    pub nvme_blob: Vec<u8>,
    pub xhci_blob: Vec<u8>,
    pub e1000_blob: Vec<u8>,
    pub fw_cfg_selector: u16,
    pub fw_cfg_offset: u64,
    pub fw_cfg_dma_hi: u32,
    pub cmos_index: u8,
    pub cmos_binary: bool,
    pub gop_state: VtxBochsGopState,
    pub nvme_msi: PciMsiSavedState,
    pub xhci_msi: PciMsiSavedState,
    pub e1000_msi: PciMsiSavedState,
    pub nvme_last_cqe_posts: u64,
    pub nvme_msi_deliveries: u64,
    pub xhci_last_event_posts: u64,
    pub xhci_msi_deliveries: u64,
    pub e1000_tx_captured: u64,
    pub e1000_rx_injected: u64,
    pub e1000_msi_deliveries: u64,
    pub lapic_svr: u32,
    pub lapic_tpr: u32,
    pub gop_frame1_crc: u32,
}

impl VtxPlatformSnapshot {
    /// Serializes this snapshot into the CRC32-authenticated `CRNVTXW1` format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            200 + self.vcpu_blob.len()
                + self.nvme_blob.len()
                + self.xhci_blob.len()
                + self.e1000_blob.len(),
        );
        out.extend_from_slice(&VTX_PLATFORM_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_PLATFORM_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.fw_cfg_selector.to_le_bytes());
        out.push(self.cmos_index);
        out.push(u8::from(self.cmos_binary));
        out.extend_from_slice(&self.fw_cfg_offset.to_le_bytes());
        out.extend_from_slice(&self.fw_cfg_dma_hi.to_le_bytes());
        for v in [
            self.gop_state.index,
            self.gop_state.xres,
            self.gop_state.yres,
            self.gop_state.bpp,
            self.gop_state.enable,
            self.gop_state.virt_width,
            self.gop_state.virt_height,
            self.gop_state.x_offset,
            self.gop_state.y_offset,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for m in [self.nvme_msi, self.xhci_msi, self.e1000_msi] {
            out.extend_from_slice(&m.ctrl.to_le_bytes());
            out.extend_from_slice(&m.addr_lo.to_le_bytes());
            out.extend_from_slice(&m.addr_hi.to_le_bytes());
            out.extend_from_slice(&m.data.to_le_bytes());
        }
        for v in [
            self.nvme_last_cqe_posts,
            self.nvme_msi_deliveries,
            self.xhci_last_event_posts,
            self.xhci_msi_deliveries,
            self.e1000_tx_captured,
            self.e1000_rx_injected,
            self.e1000_msi_deliveries,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.lapic_svr.to_le_bytes());
        out.extend_from_slice(&self.lapic_tpr.to_le_bytes());
        out.extend_from_slice(&self.gop_frame1_crc.to_le_bytes());
        for b in [
            &self.vcpu_blob,
            &self.nvme_blob,
            &self.xhci_blob,
            &self.e1000_blob,
        ] {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.vcpu_blob);
        out.extend_from_slice(&self.nvme_blob);
        out.extend_from_slice(&self.xhci_blob);
        out.extend_from_slice(&self.e1000_blob);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and authenticates a `CRNVTXW1` snapshot fail-closed, verifying IEEE CRC32 and
    /// every embedded vCPU/NVMe/xHCI/E1000 snapshot.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxPlatformSnapshotError> {
        const FIXED_HDR: usize = 8 + 4 + 2 + 1 + 1 + 8 + 4 + 18 + 36 + 56 + 12 + 16;
        if bytes.len() < FIXED_HDR + 4 {
            return Err(VtxPlatformSnapshotError::TooShort);
        }
        let body = &bytes[..bytes.len() - 4];
        let expected = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        let actual = crc32_ieee(body);
        if expected != actual {
            return Err(VtxPlatformSnapshotError::CrcMismatch { expected, actual });
        }
        if body[0..8] != VTX_PLATFORM_SNAPSHOT_MAGIC {
            return Err(VtxPlatformSnapshotError::BadMagic);
        }
        let version = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
        if version != VTX_PLATFORM_SNAPSHOT_VERSION {
            return Err(VtxPlatformSnapshotError::UnsupportedVersion(version));
        }

        let mut cur = 12usize;
        let rd_u16 = |c: &mut usize| -> u16 {
            let v = u16::from_le_bytes([body[*c], body[*c + 1]]);
            *c += 2;
            v
        };
        let rd_u32 = |c: &mut usize| -> u32 {
            let v = u32::from_le_bytes([body[*c], body[*c + 1], body[*c + 2], body[*c + 3]]);
            *c += 4;
            v
        };
        let rd_u64 = |c: &mut usize| -> u64 {
            let v = u64::from_le_bytes([
                body[*c],
                body[*c + 1],
                body[*c + 2],
                body[*c + 3],
                body[*c + 4],
                body[*c + 5],
                body[*c + 6],
                body[*c + 7],
            ]);
            *c += 8;
            v
        };
        let rd_msi = |c: &mut usize| -> PciMsiSavedState {
            PciMsiSavedState {
                ctrl: rd_u16(c),
                addr_lo: rd_u32(c),
                addr_hi: rd_u32(c),
                data: rd_u16(c),
            }
        };

        let fw_cfg_selector = rd_u16(&mut cur);
        let cmos_index = body[cur];
        cur += 1;
        let cmos_binary = body[cur] != 0;
        cur += 1;
        let fw_cfg_offset = rd_u64(&mut cur);
        let fw_cfg_dma_hi = rd_u32(&mut cur);
        let gop_state = VtxBochsGopState {
            index: rd_u16(&mut cur),
            xres: rd_u16(&mut cur),
            yres: rd_u16(&mut cur),
            bpp: rd_u16(&mut cur),
            enable: rd_u16(&mut cur),
            virt_width: rd_u16(&mut cur),
            virt_height: rd_u16(&mut cur),
            x_offset: rd_u16(&mut cur),
            y_offset: rd_u16(&mut cur),
        };
        let nvme_msi = rd_msi(&mut cur);
        let xhci_msi = rd_msi(&mut cur);
        let e1000_msi = rd_msi(&mut cur);
        let nvme_last_cqe_posts = rd_u64(&mut cur);
        let nvme_msi_deliveries = rd_u64(&mut cur);
        let xhci_last_event_posts = rd_u64(&mut cur);
        let xhci_msi_deliveries = rd_u64(&mut cur);
        let e1000_tx_captured = rd_u64(&mut cur);
        let e1000_rx_injected = rd_u64(&mut cur);
        let e1000_msi_deliveries = rd_u64(&mut cur);
        let lapic_svr = rd_u32(&mut cur);
        let lapic_tpr = rd_u32(&mut cur);
        let gop_frame1_crc = rd_u32(&mut cur);

        let vcpu_len = rd_u32(&mut cur) as usize;
        let nvme_len = rd_u32(&mut cur) as usize;
        let xhci_len = rd_u32(&mut cur) as usize;
        let e1000_len = rd_u32(&mut cur) as usize;

        let total = cur
            .checked_add(vcpu_len)
            .and_then(|n| n.checked_add(nvme_len))
            .and_then(|n| n.checked_add(xhci_len))
            .and_then(|n| n.checked_add(e1000_len));
        if total != Some(body.len()) {
            return Err(VtxPlatformSnapshotError::TruncatedBody);
        }

        let vcpu_blob = body[cur..cur + vcpu_len].to_vec();
        cur += vcpu_len;
        let nvme_blob = body[cur..cur + nvme_len].to_vec();
        cur += nvme_len;
        let xhci_blob = body[cur..cur + xhci_len].to_vec();
        cur += xhci_len;
        let e1000_blob = body[cur..cur + e1000_len].to_vec();

        if VtxGuestSnapshot::decode(&vcpu_blob).is_err() {
            return Err(VtxPlatformSnapshotError::InvalidVcpuSnapshot);
        }
        if crate::virtual_nvme::VirtualNvme::decode_snapshot(&nvme_blob).is_err() {
            return Err(VtxPlatformSnapshotError::InvalidNvmeSnapshot);
        }
        if VirtualXhci::decode_snapshot(&xhci_blob).is_err() {
            return Err(VtxPlatformSnapshotError::InvalidXhciSnapshot);
        }
        if VirtualE1000::decode_snapshot(&e1000_blob).is_err() {
            return Err(VtxPlatformSnapshotError::InvalidE1000Snapshot);
        }

        Ok(Self {
            vcpu_blob,
            nvme_blob,
            xhci_blob,
            e1000_blob,
            fw_cfg_selector,
            fw_cfg_offset,
            fw_cfg_dma_hi,
            cmos_index,
            cmos_binary,
            gop_state,
            nvme_msi,
            xhci_msi,
            e1000_msi,
            nvme_last_cqe_posts,
            nvme_msi_deliveries,
            xhci_last_event_posts,
            xhci_msi_deliveries,
            e1000_tx_captured,
            e1000_rx_injected,
            e1000_msi_deliveries,
            lapic_svr,
            lapic_tpr,
            gop_frame1_crc,
        })
    }

    /// Decodes the embedded `CRNVTXS1` guest CPU/VMCS snapshot.
    pub fn decode_vcpu(&self) -> Result<VtxGuestSnapshot, VtxPlatformSnapshotError> {
        VtxGuestSnapshot::decode(&self.vcpu_blob)
            .map_err(|_| VtxPlatformSnapshotError::InvalidVcpuSnapshot)
    }
}

// ============================================================================
// Shadow MTRRs & Minimal Legacy PC Ports for Unmodified EDK2 `OVMF.4m.fd` Boot
// ============================================================================

/// Zero-allocation Shadow MTRR state so unmodified EDK2 `OVMF.4m.fd` `MtrrLib` configures cache
/// attributes cleanly on Intel VT-x without `#GP`.
#[derive(Clone, Copy, Debug)]
pub struct VtxShadowMtrrs {
    def_type: u64,
    var_base: [u64; 8],
    var_mask: [u64; 8],
    fixed: [u64; 11],
}

impl Default for VtxShadowMtrrs {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxShadowMtrrs {
    /// Creates default WB-enabled MTRR state (`IA32_MTRR_DEF_TYPE = 0xC06`).
    pub const fn new() -> Self {
        Self {
            def_type: 0x0C06,
            var_base: [0; 8],
            var_mask: [0; 8],
            fixed: [0x0606_0606_0606_0606; 11],
        }
    }

    const fn fixed_idx(msr: u32) -> Option<usize> {
        match msr {
            0x250 => Some(0),
            0x258 => Some(1),
            0x259 => Some(2),
            0x268..=0x26F => Some(3 + (msr - 0x268) as usize),
            _ => None,
        }
    }

    /// Reads an MTRR MSR (`0xFE`, `0x200..=0x20F`, `0x250..=0x26F`, `0x2FF`), returning `None`
    /// for non-MTRR MSRs.
    pub fn read(&self, msr: u32) -> Option<u64> {
        match msr {
            0x00FE => Some(0x0508), // 8 var MTRRs, fixed + WC supported
            0x02FF => Some(self.def_type),
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                Some(if (msr & 1) == 0 {
                    self.var_base[idx]
                } else {
                    self.var_mask[idx]
                })
            }
            _ => Self::fixed_idx(msr).map(|i| self.fixed[i]),
        }
    }

    /// Writes an MTRR MSR, returning `true` when handled.
    pub fn write(&mut self, msr: u32, val: u64) -> bool {
        match msr {
            0x02FF => {
                self.def_type = val;
                true
            }
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    self.var_base[idx] = val;
                } else {
                    self.var_mask[idx] = val;
                }
                true
            }
            _ => {
                if let Some(i) = Self::fixed_idx(msr) {
                    self.fixed[i] = val;
                    true
                } else {
                    false
                }
            }
        }
    }
    /// Serializes all shadow MTRR registers into a fixed 224-byte buffer (zero allocations).
    pub fn encode_snapshot(&self) -> [u8; 224] {
        let mut out = [0u8; 224];
        out[0..8].copy_from_slice(&self.def_type.to_le_bytes());
        let mut off = 8;
        for &v in &self.var_base {
            out[off..off + 8].copy_from_slice(&v.to_le_bytes());
            off += 8;
        }
        for &v in &self.var_mask {
            out[off..off + 8].copy_from_slice(&v.to_le_bytes());
            off += 8;
        }
        for &v in &self.fixed {
            out[off..off + 8].copy_from_slice(&v.to_le_bytes());
            off += 8;
        }
        out
    }

    /// Restores shadow MTRR registers from a 224-byte buffer produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != 224 {
            return Err("invalid VtxShadowMtrrs snapshot length");
        }
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        };
        let def_type = u64_at(0);
        let mut var_base = [0u64; 8];
        let mut var_mask = [0u64; 8];
        let mut fixed = [0u64; 11];
        for (i, slot) in var_base.iter_mut().enumerate() {
            *slot = u64_at(8 + i * 8);
        }
        for (i, slot) in var_mask.iter_mut().enumerate() {
            *slot = u64_at(72 + i * 8);
        }
        for (i, slot) in fixed.iter_mut().enumerate() {
            *slot = u64_at(136 + i * 8);
        }
        Ok(Self {
            def_type,
            var_base,
            var_mask,
            fixed,
        })
    }
}

/// Minimal zero-allocation legacy PC port state (PIC/PIT/A20/VGA retrace) required during
/// unmodified EDK2 `OVMF.4m.fd` PEI/DXE initialization.
#[derive(Clone, Copy, Debug, Default)]
pub struct VtxLegacyPcPorts {
    a20: u8,
    port61: u8,
    vga_retrace: u8,
    pic_imr: [u8; 2],
}

impl VtxLegacyPcPorts {
    /// Reads one legacy PC I/O port (`0x20..0x21`, `0x40..0x43`, `0x60..0x64`, `0x92`,
    /// `0xA0..0xA1`, `0x3B0..0x3DF`).
    pub fn read_port(&mut self, port: u16, now_ns: u64) -> u8 {
        match port {
            0x0021 => self.pic_imr[0],
            0x00A1 => self.pic_imr[1],
            0x0040..=0x0042 => ((now_ns >> 10) & 0xFF) as u8,
            0x0061 => {
                self.port61 ^= 0x10; // toggle refresh bit so PIT calibration loops never hang
                self.port61 | 0x20
            }
            0x0064 => 0x00, // PS/2 controller idle
            0x0092 => self.a20 | 0x02,
            0x03DA => {
                self.vga_retrace ^= 0x09;
                self.vga_retrace
            }
            _ => 0xFF,
        }
    }

    /// Writes one legacy PC I/O port.
    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x0021 => self.pic_imr[0] = val,
            0x00A1 => self.pic_imr[1] = val,
            0x0061 => self.port61 = val & 0x0F,
            0x0092 => self.a20 = val,
            _ => {}
        }
    }
}

// ============================================================================
// Parsed Mailbox & Phase 17 Pass/Fail Verdict
// ============================================================================

/// Parsed 192-byte guest RAM mailbox produced by `\EFI\BOOT\BOOTX64.EFI`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPlatformMailbox {
    pub stage32_marker: u32,
    pub stage64_marker: u32,
    pub pe64_marker: u32,
    pub gpt_sig_lo: u32,
    pub pe_mz_pe_sig: u32,
    pub xhci_pci_id: u32,
    pub xhci_bar0: u32,
    pub e1000_pci_id: u32,
    pub e1000_bar0: u32,
    pub e1000_status: u32,
    pub nvme_msi_count: u64,
    pub xhci_msi_count: u64,
    pub e1000_msi_count: u64,
    pub clone_tag: u64,
    pub xhci_base_report: [u8; 8],
    pub xhci_clone_report: [u8; 8],
    pub e1000_base_rx_tag: u32,
    pub e1000_base_rx_status: u32,
    pub e1000_clone_rx_tag: u32,
    pub e1000_clone_rx_status: u32,
    pub clone_nvme_readback: u64,
}

impl VtxPlatformMailbox {
    /// Decodes the 192-byte mailbox read from [`VTX_PLAT_MAILBOX_GPA`].
    pub fn decode(buf: &[u8; 192]) -> Self {
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                buf[o],
                buf[o + 1],
                buf[o + 2],
                buf[o + 3],
                buf[o + 4],
                buf[o + 5],
                buf[o + 6],
                buf[o + 7],
            ])
        };
        let mut xhci_base = [0u8; 8];
        let mut xhci_clone = [0u8; 8];
        xhci_base.copy_from_slice(&buf[0x60..0x68]);
        xhci_clone.copy_from_slice(&buf[0x68..0x70]);
        Self {
            stage32_marker: u32_at(0x00),
            stage64_marker: u32_at(0x04),
            pe64_marker: u32_at(0x08),
            gpt_sig_lo: u32_at(0x0C),
            pe_mz_pe_sig: u32_at(0x10),
            xhci_pci_id: u32_at(0x14),
            xhci_bar0: u32_at(0x18),
            e1000_pci_id: u32_at(0x1C),
            e1000_bar0: u32_at(0x20),
            e1000_status: u32_at(0x24),
            nvme_msi_count: u64_at(0x40),
            xhci_msi_count: u64_at(0x48),
            e1000_msi_count: u64_at(0x50),
            clone_tag: u64_at(0x58),
            xhci_base_report: xhci_base,
            xhci_clone_report: xhci_clone,
            e1000_base_rx_tag: u32_at(0x70),
            e1000_base_rx_status: u32_at(0x74),
            e1000_clone_rx_tag: u32_at(0x78),
            e1000_clone_rx_status: u32_at(0x7C),
            clone_nvme_readback: u64_at(0x80),
        }
    }

    /// Extracts `(buttons, abs_x, abs_y)` from an 8-byte mailbox HID report slot.
    pub const fn decode_hid_report(slot: [u8; 8]) -> (u8, u16, u16) {
        let buttons = slot[0];
        let x = u16::from_le_bytes([slot[1], slot[2]]);
        let y = u16::from_le_bytes([slot[3], slot[4]]);
        (buttons, x, y)
    }
}

/// Complete verification summary for `POST /vm/vtx_ovmf_platform_probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxOvmfPlatformSummary {
    pub pe32_bootx64_loaded_from_nvme: bool,
    pub xhci_tablet_probed: bool,
    pub xhci_base_msi_ok: bool,
    pub xhci_clone_msi_ok: bool,
    pub xhci_coords_distinct: bool,
    pub e1000_probed: bool,
    pub e1000_tx_crc_ok: bool,
    pub e1000_rx_crc_ok: bool,
    pub e1000_clone_tx_rx_ok: bool,
    pub e1000_msi_delivered: bool,
    pub gop_frame1_crc: u32,
    pub gop_frame2_crc: u32,
    pub base_frame1_preserved: bool,
    pub clone_nvme_write_isolated: bool,
    pub snapshot_bytes: usize,
    pub snapshot_crc_ok: bool,
    pub cow_fork_us: u64,
    pub clone_cow_4k_pages: usize,
    pub clone_isolated: bool,
    pub ovmf_present: bool,
    pub ovmf_bootx64_executed: bool,
    pub arena_bytes_after: usize,
}

impl VtxOvmfPlatformSummary {
    /// Returns `true` iff every Intel VT-x Phase 17 invariant passed (including real `OVMF.4m.fd`
    /// execution whenever `/EFI/cranos/OVMF.fd` is present on `esp0`).
    pub const fn all_passed(&self) -> bool {
        self.pe32_bootx64_loaded_from_nvme
            && self.xhci_tablet_probed
            && self.xhci_base_msi_ok
            && self.xhci_clone_msi_ok
            && self.xhci_coords_distinct
            && self.e1000_probed
            && self.e1000_tx_crc_ok
            && self.e1000_rx_crc_ok
            && self.e1000_clone_tx_rx_ok
            && self.e1000_msi_delivered
            && self.gop_frame1_crc != 0
            && self.gop_frame2_crc != 0
            && self.gop_frame1_crc != self.gop_frame2_crc
            && self.base_frame1_preserved
            && self.clone_nvme_write_isolated
            && self.snapshot_bytes > 0
            && self.snapshot_crc_ok
            && self.cow_fork_us < 1000
            && self.clone_cow_4k_pages > 0
            && self.clone_isolated
            && (!self.ovmf_present || self.ovmf_bootx64_executed)
            && self.arena_bytes_after == 0
    }
}

// ============================================================================
// Position-Independent PE32+ `\EFI\BOOT\BOOTX64.EFI` & 16->32->64 PE Loader ROM
// ============================================================================

#[derive(Default)]
struct Asm64 {
    code: Vec<u8>,
    mmio_offsets: Vec<usize>,
}

impl Asm64 {
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn mov_rax_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rdi_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBF]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rsi_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBE]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rsp_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBC]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_eax_imm32(&mut self, v: u32) {
        self.emit(&[0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_ecx_imm32(&mut self, v: u32) {
        self.emit(&[0xB9]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_dx_imm16(&mut self, port: u16) {
        self.emit(&[0x66, 0xBA]);
        self.emit(&port.to_le_bytes());
    }

    fn store_u32_mem(&mut self, gpa: u64, val: u32) {
        self.mov_rdi_imm64(gpa);
        self.mov_eax_imm32(val);
        self.emit(&[0x89, 0x07]);
    }

    fn store_u64_mem(&mut self, gpa: u64, val: u64) {
        self.mov_rdi_imm64(gpa);
        self.mov_rax_imm64(val);
        self.emit(&[0x48, 0x89, 0x07]);
    }

    fn store_eax_at(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.emit(&[0x89, 0x07]);
    }

    fn store_rax_at(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.emit(&[0x48, 0x89, 0x07]);
    }

    fn mmio_write_u32(&mut self, gpa: u64, val: u32) {
        self.mov_rdi_imm64(gpa);
        self.mov_eax_imm32(val);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x89, 0x07]); // mov [rdi], eax
    }

    fn mmio_write_u64(&mut self, gpa: u64, val: u64) {
        self.mov_rdi_imm64(gpa);
        self.mov_rax_imm64(val);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x48, 0x89, 0x07]); // mov [rdi], rax
    }

    fn mmio_read_u32_to_eax(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x8B, 0x07]); // mov eax, [rdi]
    }

    fn write_vbe_reg(&mut self, idx: u16, val: u16) {
        self.mov_dx_imm16(VBE_DISPI_INDEX_PORT);
        self.mov_eax_imm32(u32::from(idx));
        self.emit(&[0x66, 0xEF]);
        self.mov_dx_imm16(VBE_DISPI_DATA_PORT);
        self.mov_eax_imm32(u32::from(val));
        self.emit(&[0x66, 0xEF]);
    }

    fn wait_msi(&mut self) {
        self.emit(&[0xFB, 0x90, 0xFA]); // sti; nop; cli
    }

    fn emit_msi_isr(&mut self, counter_gpa: u64) {
        self.emit(&[0x50, 0x57]); // push rax; push rdi
        self.mov_rdi_imm64(counter_gpa);
        self.emit(&[0x48, 0xFF, 0x07]); // inc qword ptr [rdi]
        self.mov_rdi_imm64(VTX_LAPIC_MMIO_BASE + 0xB0);
        self.emit(&[0x31, 0xC0]); // xor eax, eax
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x89, 0x07]); // mov [rdi], eax (LAPIC EOI)
        self.emit(&[0x5F, 0x58, 0x48, 0xCF]); // pop rdi; pop rax; iretq
    }
}

/// Builds the real 8 KiB position-independent PE32+ x86-64 UEFI application
/// (`\EFI\BOOT\BOOTX64.EFI`):
/// - When launched by unmodified EDK2 `OVMF.4m.fd` (`RDX = EFI_SYSTEM_TABLE*` with `"IBI SYST"`),
///   prints `CRANOS_VTX_OVMF_BOOTX64_OK\n` to debugcon `0x402` and invokes
///   `VMCALL(VTX_OVMF_VMCALL_BOOTX64_OK, rdi=FirmwareRevision, rsi=Signature)`.
/// - When launched by [`build_vtx_pe_loader_rom`] (`RDX == 0`), drives PCIe xHCI (`00:04.0`),
///   PCIe E1000 (`00:05.0`), Bochs VBE GOP (`00:03.0`), and PCIe NVMe (`00:02.0`) through both
///   pre-fork Base and post-`CRNVTXW1` CoW Clone phases with real PCI MSI vectors `0x52`/`0x53`/`0x54`.
pub fn build_vtx_bootx64_efi() -> Vec<u8> {
    let (text, _mmio_offs) = build_bootx64_text_section();
    let max_text = VTX_UEFI_BOOTX64_BYTES - 0x200;
    assert!(
        text.len() <= max_text,
        "BOOTX64.EFI .text ({} B) exceeded {} B",
        text.len(),
        max_text
    );

    let mut pe = vec![0u8; VTX_UEFI_BOOTX64_BYTES];
    // DOS Header
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());

    // PE Signature + COFF Header (0x40..0x58)
    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    pe[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    pe[0x46..0x48].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    pe[0x54..0x56].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader = 240
    pe[0x56..0x58].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // PE32+ Optional Header (0x58..0x148)
    let opt = 0x58usize;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    pe[opt + 4..opt + 8].copy_from_slice(&(max_text as u32).to_le_bytes()); // SizeOfCode
    pe[opt + 16..opt + 20].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 20..opt + 24].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes()); // BaseOfCode
    pe[opt + 24..opt + 32].copy_from_slice(&VTX_PLAT_PE_IMAGE_BASE.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment = 4 KiB
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment = 512 B
    pe[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage = 12 KiB
    pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders = 512 B
    pe[opt + 68..opt + 70].copy_from_slice(&10u16.to_le_bytes()); // Subsystem = EFI_APPLICATION
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes = 16

    // Section Header #1: `.text` (0x148..0x170)
    let sec = opt + 240;
    pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    pe[sec + 8..sec + 12].copy_from_slice(&(max_text as u32).to_le_bytes()); // VirtualSize
    pe[sec + 12..sec + 16].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes()); // VirtualAddress
    pe[sec + 16..sec + 20].copy_from_slice(&(max_text as u32).to_le_bytes()); // SizeOfRawData
    pe[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
    pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE|EXEC|READ (strict W^X for EDK2)

    pe[0x200..0x200 + text.len()].copy_from_slice(&text);
    pe
}

/// Returns byte offsets (relative to `0x200` inside `BOOTX64.EFI`) of every emitted MMIO
/// instruction inside `BOOTX64.EFI` for host decode verification.
pub fn bootx64_mmio_instruction_offsets() -> Vec<usize> {
    let (_text, offs) = build_bootx64_text_section();
    offs
}

fn build_bootx64_text_section() -> (Vec<u8>, Vec<usize>) {
    let mut a = Asm64::default();
    let mb = VTX_PLAT_MAILBOX_GPA;

    // Entry point: `EFI_STATUS EFIAPI EfiMain(EFI_HANDLE ImageHandle [RCX], EFI_SYSTEM_TABLE *SystemTable [RDX])`
    // 100% position-independent! Check if RDX == 0 (self-hosted ROM loader) vs OVMF SystemTable.
    a.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    let jz_self_hosted_pos = a.code.len();
    a.emit(&[0x0F, 0x84, 0, 0, 0, 0]); // jz rel32 (patched below)

    // --- Real OVMF.4m.fd Branch ---
    // Verify SystemTable->Hdr.Signature ([rdx]) == "IBI SYST" (`0x5453_5953_2049_4249`).
    a.emit(&[0x48, 0x8B, 0x32]); // mov rsi, [rdx]
    a.mov_rax_imm64(EFI_SYSTEM_TABLE_SIGNATURE);
    a.emit(&[0x48, 0x39, 0xC6]); // cmp rsi, rax
    let jne_ovmf_ret_pos = a.code.len();
    a.emit(&[0x75, 0]); // jne rel8
    // Print "CRANOS_VTX_OVMF_BOOTX64_OK\n" to QEMU debugcon port 0x402.
    a.mov_dx_imm16(VTX_OVMF_DEBUGCON_PORT);
    for &ch in b"CRANOS_VTX_OVMF_BOOTX64_OK\n" {
        a.emit(&[0xB0, ch, 0xEE]); // mov al, ch; out dx, al
    }
    // Load SystemTable->FirmwareRevision ([rdx + 0x20]) into edi, keep signature in rsi.
    a.emit(&[0x8B, 0x7A, 0x20]); // mov edi, [rdx + 0x20]
    a.mov_rax_imm64(VTX_OVMF_VMCALL_BOOTX64_OK);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall
    let ovmf_ret_target = a.code.len();
    a.code[jne_ovmf_ret_pos + 1] = (ovmf_ret_target - (jne_ovmf_ret_pos + 2)) as u8;
    a.emit(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    // --- Self-Hosted 5-Device UEFI Platform + CoW Fork Branch ---
    let self_hosted_off = a.code.len();
    let jz_rel = (self_hosted_off - (jz_self_hosted_pos + 6)) as i32;
    a.code[jz_self_hosted_pos + 2..jz_self_hosted_pos + 6].copy_from_slice(&jz_rel.to_le_bytes());

    // Mark PE32+ entry execution (`"PE64"`).
    a.store_u32_mem(mb + 0x08, VTX_PLAT_PE64_MARKER);

    // Emit 3 PCI MSI ISRs at the end of `.text` (fixed offsets from VTX_PLAT_PE_ENTRY_GPA).
    // We jump over the ISRs right here so we know their exact entry addresses cleanly!
    let jmp_over_isrs = a.code.len();
    a.emit(&[0xE9, 0, 0, 0, 0]); // jmp rel32
    let isr_nvme_gpa = VTX_PLAT_PE_ENTRY_GPA + (a.code.len() as u64);
    a.emit_msi_isr(mb + 0x40);
    let isr_xhci_gpa = VTX_PLAT_PE_ENTRY_GPA + (a.code.len() as u64);
    a.emit_msi_isr(mb + 0x48);
    let isr_e1000_gpa = VTX_PLAT_PE_ENTRY_GPA + (a.code.len() as u64);
    a.emit_msi_isr(mb + 0x50);
    let after_isrs = a.code.len();
    let jmp_rel = (after_isrs - (jmp_over_isrs + 5)) as i32;
    a.code[jmp_over_isrs + 1..jmp_over_isrs + 5].copy_from_slice(&jmp_rel.to_le_bytes());

    // Install 64-bit IDT gates for NVMe (0x52), xHCI (0x53), E1000 (0x54) at 0x0003_0000.
    for (vec, isr_gpa) in [
        (VTX_UEFI_NVME_MSI_VECTOR, isr_nvme_gpa),
        (VTX_PLAT_XHCI_MSI_VECTOR, isr_xhci_gpa),
        (VTX_PLAT_E1000_MSI_VECTOR, isr_e1000_gpa),
    ] {
        let gate_lo = (isr_gpa & 0xFFFF)
            | (0x0018u64 << 16)
            | (0x8E00u64 << 32)
            | (((isr_gpa >> 16) & 0xFFFF) << 48);
        let gate_hi = isr_gpa >> 32;
        let slot = 0x0003_0000u64 + u64::from(vec) * 16;
        a.store_u64_mem(slot, gate_lo);
        a.store_u64_mem(slot + 8, gate_hi);
    }

    // 1. Discover & configure PCIe MSI for xHCI (00:04.0 -> vec 0x53) & E1000 (00:05.0 -> vec 0x54).
    let xhci_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_PLAT_XHCI_BDF.0,
            VTX_PLAT_XHCI_BDF.1,
            VTX_PLAT_XHCI_BDF.2,
            0,
        );
    let e1000_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_PLAT_E1000_BDF.0,
            VTX_PLAT_E1000_BDF.1,
            VTX_PLAT_E1000_BDF.2,
            0,
        );
    let msi_off = VTX_PCI_MSI_CAP_OFF as u64;

    a.mmio_read_u32_to_eax(xhci_ecam);
    a.store_eax_at(mb + 0x14);
    a.mmio_read_u32_to_eax(xhci_ecam + 0x10);
    a.store_eax_at(mb + 0x18);
    a.mmio_write_u32(xhci_ecam + msi_off + 4, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(xhci_ecam + msi_off + 8, 0);
    a.mmio_write_u32(
        xhci_ecam + msi_off + 12,
        u32::from(VTX_PLAT_XHCI_MSI_VECTOR),
    );
    a.mmio_write_u32(xhci_ecam + msi_off, 0x0081_0005);

    a.mmio_read_u32_to_eax(e1000_ecam);
    a.store_eax_at(mb + 0x1C);
    a.mmio_read_u32_to_eax(e1000_ecam + 0x10);
    a.store_eax_at(mb + 0x20);
    a.mmio_write_u32(e1000_ecam + msi_off + 4, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(e1000_ecam + msi_off + 8, 0);
    a.mmio_write_u32(
        e1000_ecam + msi_off + 12,
        u32::from(VTX_PLAT_E1000_MSI_VECTOR),
    );
    a.mmio_write_u32(e1000_ecam + msi_off, 0x0081_0005);

    // 2. Initialize Virtual PCIe xHCI (`0xC102_0000`) & bring up Slot 1 HID Absolute Tablet!
    // Layout inside VTX_PLAT_XHCI_MEM_GPA (`0x0006_0000`):
    //   +0x0000: DCBAA (slot 1 -> +0x0100)
    //   +0x0100: Output Device Context (Slot 1)
    //   +0x0400: Input Context
    //   +0x0800: Command Ring
    //   +0x0C00: ERST (1 entry -> +0x1000, size=64)
    //   +0x1000: Event Ring
    //   +0x1800: EP0 Ring
    //   +0x1C00: EP1 IN Transfer Ring
    //   +0x2000: HID Report Buffer 1 (Base)
    //   +0x2100: HID Report Buffer 2 (Clone)
    let xm = VTX_PLAT_XHCI_MEM_GPA;
    let dcbaa = xm;
    let out_dc = xm + 0x0100;
    let in_ctx = xm + 0x0400;
    let cmd_ring = xm + 0x0800;
    let erst = xm + 0x0C00;
    let ev_ring = xm + 0x1000;
    let ep0_ring = xm + 0x1800;
    let ep1_ring = xm + 0x1C00;
    let hid_buf1 = xm + 0x2000;
    let hid_buf2 = xm + 0x2100;
    let xh = VTX_PLAT_XHCI_BAR0_GPA;

    a.store_u64_mem(dcbaa + 8, out_dc);
    a.store_u64_mem(erst, ev_ring);
    a.store_u32_mem(erst + 8, 64);

    a.mmio_write_u32(xh + 0x78, 1); // CONFIG: MaxSlotsEn = 1
    a.mmio_write_u64(xh + 0x70, dcbaa); // DCBAAP
    a.mmio_write_u64(xh + 0x58, cmd_ring | 1); // CRCR (RCS=1)
    a.mmio_write_u32(xh + 0x1028, 1); // ERSTSZ0 = 1
    a.mmio_write_u64(xh + 0x1038, ev_ring); // ERDP0
    a.mmio_write_u64(xh + 0x1030, erst); // ERSTBA0
    a.mmio_write_u32(xh + 0x1020, 2); // IMAN0: IE=1
    a.mmio_write_u32(xh + 0x40, 0x5); // USBCMD: RS | INTE (fires PortStatusChange MSI #1!)
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3); // IMAN0: clear IP (RW1C) | keep IE
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 16) | 8); // ERDP0: advance + clear EHB

    // Cmd TRB 0: Enable Slot (type=9, C=1)
    a.store_u32_mem(cmd_ring + 12, (9 << 10) | 1);
    a.mmio_write_u32(xh + 0x2000, 0); // DB0
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3);
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 32) | 8);

    // Input Context for Address Device + Configure Endpoint (AddFlags = Slot|EP0|EP1_IN = 0xB)
    a.store_u32_mem(in_ctx + 4, 0x0000_000B); // ICC AddFlags: bit0(Slot), bit1(EP0), bit3(EP1 IN)
    a.store_u32_mem(in_ctx + 32, 3 << 27); // Slot Context ContextEntries = 3
    a.store_u64_mem(in_ctx + 64 + 8, ep0_ring | 1); // EP0 TR Dequeue Ptr
    a.store_u64_mem(in_ctx + 128 + 8, ep1_ring | 1); // EP1 IN (DCI 3) TR Dequeue Ptr

    // Cmd TRB 1: Address Device (type=11, slot=1, C=1)
    a.store_u64_mem(cmd_ring + 16, in_ctx);
    a.store_u32_mem(cmd_ring + 16 + 12, (1 << 24) | (11 << 10) | 1);
    a.mmio_write_u32(xh + 0x2000, 0);
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3);
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 48) | 8);

    // Cmd TRB 2: Configure Endpoint (type=12, slot=1, C=1) -> activates Slot 1 HID Tablet!
    a.store_u64_mem(cmd_ring + 32, in_ctx);
    a.store_u32_mem(cmd_ring + 32 + 12, (1 << 24) | (12 << 10) | 1);
    a.mmio_write_u32(xh + 0x2000, 0);
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3);
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 64) | 8);

    // Post Base EP1 IN Normal TRB 0 -> request host pointer injection #1 -> ring DB1(DCI=3) -> MSI!
    a.store_u64_mem(ep1_ring, hid_buf1);
    a.store_u32_mem(ep1_ring + 8, 6);
    a.store_u32_mem(ep1_ring + 12, (1 << 10) | (1 << 5) | 1); // NORMAL | IOC | C
    a.mov_rax_imm64(VTX_PLAT_VMCALL_INJECT_XHCI);
    a.mov_rdi_imm64(1);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall (host pushes Base abs pointer + left click)
    a.mmio_write_u32(xh + 0x2004, 3); // DB1 target=3 (EP1 IN) -> DMA writes report + fires MSI!
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3);
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 80) | 8);
    // Copy 8 bytes of hid_buf1 into mailbox + 0x60.
    a.mov_rdi_imm64(hid_buf1);
    a.emit(&[0x48, 0x8B, 0x07]); // mov rax, [rdi]
    a.store_rax_at(mb + 0x60);

    // 3. Initialize Virtual PCIe E1000 (`0xC104_0000`) & exchange Authenticated Ethernet Frame 1!
    // Layout inside VTX_PLAT_E1000_MEM_GPA (`0x0007_0000`):
    //   +0x0000: RX Desc Ring (4 x 16 B)
    //   +0x0100: TX Desc Ring (4 x 16 B)
    //   +0x1000: RX Buf 0 (Base echo reply)
    //   +0x1800: RX Buf 1 (Clone echo reply)
    //   +0x2000: RX Buf 2
    //   +0x2800: RX Buf 3
    //   +0x3000: TX Buf 0 (Base frame, pre-built inline)
    //   +0x3800: TX Buf 1 (Clone frame, pre-built inline)
    let em = VTX_PLAT_E1000_MEM_GPA;
    let rx_ring = em;
    let tx_ring = em + 0x0100;
    let rx_buf0 = em + 0x1000;
    let rx_buf1 = em + 0x1800;
    let rx_buf2 = em + 0x2000;
    let rx_buf3 = em + 0x2800;
    let tx_buf0 = em + 0x3000;
    let tx_buf1 = em + 0x3800;
    let e1 = VTX_PLAT_E1000_BAR0_GPA;

    a.mmio_read_u32_to_eax(e1 + 0x08); // STATUS
    a.store_eax_at(mb + 0x24);
    for (i, buf) in [rx_buf0, rx_buf1, rx_buf2, rx_buf3].into_iter().enumerate() {
        a.store_u64_mem(rx_ring + (i as u64) * 16, buf);
    }
    a.mmio_write_u32(e1 + 0x00D0, 0x81); // IMS = ICR_TXDW | ICR_RXT0
    a.mmio_write_u32(e1 + 0x2800, rx_ring as u32); // RDBAL
    a.mmio_write_u32(e1 + 0x2804, 0); // RDBAH
    a.mmio_write_u32(e1 + 0x2808, 128); // RDLEN (8 descriptors, 128-byte aligned per 82540EM)
    a.mmio_write_u32(e1 + 0x2810, 0); // RDH
    a.mmio_write_u32(e1 + 0x2818, 3); // RDT
    a.mmio_write_u32(e1 + 0x0100, 0x0400_800A); // RCTL = EN|UPE|BAM|SECRC

    a.mmio_write_u32(e1 + 0x3800, tx_ring as u32); // TDBAL
    a.mmio_write_u32(e1 + 0x3804, 0); // TDBAH
    a.mmio_write_u32(e1 + 0x3808, 128); // TDLEN (8 descriptors, 128-byte aligned per 82540EM)
    a.mmio_write_u32(e1 + 0x3810, 0); // TDH
    a.mmio_write_u32(e1 + 0x3818, 0); // TDT
    a.mmio_write_u32(e1 + 0x0400, 0x0000_000A); // TCTL = EN|PSP

    // Populate authenticated Base TX Frame 1 at tx_buf0 (8 x 8-byte stores = 64 bytes).
    let default_mac = VirtualE1000::new(true).mac();
    let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x01];
    let base_tx = build_vtx_e1000_frame(host_mac, default_mac, VTX_PLAT_E1000_BASE_TX_TAG);
    for (i, chunk) in base_tx.as_chunks::<8>().0.iter().enumerate() {
        a.store_u64_mem(tx_buf0 + (i as u64) * 8, u64::from_le_bytes(*chunk));
    }
    // Legacy TX Desc 0: addr=tx_buf0, len=64, cmd=EOP|IFCS|RS (0x0B)
    a.store_u64_mem(tx_ring, tx_buf0);
    a.store_u64_mem(
        tx_ring + 8,
        (VTX_PLAT_E1000_FRAME_LEN as u64) | (0x0Bu64 << 24),
    );
    a.mmio_write_u32(e1 + 0x3818, 1); // TDT = 1 -> TX + Host Echo RX + PCI MSI 0x54!
    a.wait_msi();
    a.mmio_read_u32_to_eax(e1 + 0x00C0); // Read ICR to clear E1000 interrupt!
    // Copy RX Echo tag ([rx_buf0 + 14]) & RX Desc 0 status byte ([rx_ring + 12]) to mailbox!
    a.mov_rdi_imm64(rx_buf0 + 14);
    a.emit(&[0x8B, 0x07]); // mov eax, [rdi]
    a.store_eax_at(mb + 0x70);
    a.mov_rdi_imm64(rx_ring + 12);
    a.emit(&[0x8B, 0x07]); // mov eax, [rdi]
    a.store_eax_at(mb + 0x74);

    // 4. Program Bochs VBE GOP (1280x800x32) & render UEFI Frame 1 into LFB `0xC000_0000`.
    a.write_vbe_reg(VBE_REG_ENABLE, 0);
    a.write_vbe_reg(VBE_REG_XRES, VTX_UEFI_GOP_WIDTH);
    a.write_vbe_reg(VBE_REG_YRES, VTX_UEFI_GOP_HEIGHT);
    a.write_vbe_reg(VBE_REG_BPP, VTX_UEFI_GOP_BPP);
    a.write_vbe_reg(VBE_REG_ENABLE, VBE_ENABLE_LFB);
    a.mov_rdi_imm64(VTX_UEFI_BOCHS_LFB_GPA);
    for color in [0x000F_172Au32, 0x001D_4ED8, 0x0002_84C7, 0x00E2_E8F0] {
        a.mov_eax_imm32(color);
        a.mov_ecx_imm32(u32::from(VTX_UEFI_GOP_WIDTH) * 200);
        a.emit(&[0xF3, 0xAB]); // rep stosd
    }

    // 5. Checkpoint Hypercall -> Hypervisor snapshots `CRNVTXW1` & CoW forks Clone directly here!
    a.mov_rax_imm64(VTX_PLAT_VMCALL_CHECKPOINT);
    a.mov_rdi_imm64(1);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall

    // --- 6. Post-Checkpoint CoW Clone Path (runs ONLY in Clone in 64-bit Long Mode!) ---
    a.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax (preserve clone_tag)
    a.store_rax_at(mb + 0x58);

    // 6a. Clone-only xHCI HID Absolute Tablet event #2 via PCI MSI 0x53!
    a.store_u64_mem(ep1_ring + 16, hid_buf2);
    a.store_u32_mem(ep1_ring + 16 + 8, 6);
    a.store_u32_mem(ep1_ring + 16 + 12, (1 << 10) | (1 << 5) | 1);
    a.mov_rax_imm64(VTX_PLAT_VMCALL_INJECT_XHCI);
    a.mov_rdi_imm64(2);
    a.emit(&[0x0F, 0x01, 0xC1]); // host pushes Clone abs pointer + right click
    a.mmio_write_u32(xh + 0x2004, 3);
    a.wait_msi();
    a.mmio_write_u32(xh + 0x1020, 3);
    a.mmio_write_u64(xh + 0x1038, (ev_ring + 96) | 8);
    a.mov_rdi_imm64(hid_buf2);
    a.emit(&[0x48, 0x8B, 0x07]);
    a.store_rax_at(mb + 0x68);

    // 6b. Clone-only E1000 TX + Host Echo RX Frame 2 via PCI MSI 0x54!
    let clone_tx = build_vtx_e1000_frame(host_mac, default_mac, VTX_PLAT_E1000_CLONE_TX_TAG);
    for (i, chunk) in clone_tx.as_chunks::<8>().0.iter().enumerate() {
        a.store_u64_mem(tx_buf1 + (i as u64) * 8, u64::from_le_bytes(*chunk));
    }
    a.store_u64_mem(tx_ring + 16, tx_buf1);
    a.store_u64_mem(
        tx_ring + 24,
        (VTX_PLAT_E1000_FRAME_LEN as u64) | (0x0Bu64 << 24),
    );
    a.mmio_write_u32(e1 + 0x3818, 2); // TDT = 2 -> TX2 + RX2 + PCI MSI 0x54!
    a.wait_msi();
    a.mmio_read_u32_to_eax(e1 + 0x00C0); // clear ICR
    a.mov_rdi_imm64(rx_buf1 + 14);
    a.emit(&[0x8B, 0x07]);
    a.store_eax_at(mb + 0x78);
    a.mov_rdi_imm64(rx_ring + 16 + 12);
    a.emit(&[0x8B, 0x07]);
    a.store_eax_at(mb + 0x7C);

    // 6c. Clone-only NVMe WRITE + READBACK on LBA 2000 via PCI MSI 0x52 (isolated from Base disk)!
    // ROM used I/O SQ1 slots 0..3 (tail=3); Clone uses slots 3 & 4 (tail=4, tail=5).
    let nv = VTX_UEFI_NVME_BAR0_GPA;
    a.store_u64_mem(VTX_PLAT_CLONE_NVME_WR_GPA, VTX_PLAT_CLONE_NVME_MAGIC);
    let sq_wr = VTX_UEFI_NVME_IOSQ1_GPA + 3 * 64;
    a.store_u32_mem(sq_wr, (20 << 16) | 0x01); // NVM WRITE, CID=20
    a.store_u32_mem(sq_wr + 4, 1); // NSID=1
    a.store_u64_mem(sq_wr + 24, VTX_PLAT_CLONE_NVME_WR_GPA);
    a.store_u32_mem(sq_wr + 40, VTX_PLAT_CLONE_NVME_LBA as u32);
    a.mmio_write_u32(nv + 0x1008, 4); // I/O SQ1 tail = 4
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 4); // I/O CQ1 head = 4

    let sq_rd = VTX_UEFI_NVME_IOSQ1_GPA + 4 * 64;
    a.store_u32_mem(sq_rd, (21 << 16) | 0x02); // NVM READ, CID=21
    a.store_u32_mem(sq_rd + 4, 1); // NSID=1
    a.store_u64_mem(sq_rd + 24, VTX_PLAT_CLONE_NVME_RD_GPA);
    a.store_u32_mem(sq_rd + 40, VTX_PLAT_CLONE_NVME_LBA as u32);
    a.mmio_write_u32(nv + 0x1008, 5); // I/O SQ1 tail = 5
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 5); // I/O CQ1 head = 5
    a.mov_rdi_imm64(VTX_PLAT_CLONE_NVME_RD_GPA);
    a.emit(&[0x48, 0x8B, 0x07]); // mov rax, [rdi]
    a.store_rax_at(mb + 0x80);
    a.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax (nvme_readback)

    // 6d. Clone-only Bochs VBE GOP Frame 2 banner (top 8 rows = 10 CoW LFB pages).
    a.mov_rdi_imm64(VTX_UEFI_BOCHS_LFB_GPA);
    a.mov_eax_imm32(0x00F5_9E0B);
    a.mov_ecx_imm32(u32::from(VTX_UEFI_GOP_WIDTH) * 8);
    a.emit(&[0xF3, 0xAB]);

    // 6e. Signal Clone Done (`RAX = VTX_PLAT_VMCALL_DONE`, `RDI = clone_tag`, `RSI = nvme_readback`).
    a.emit(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    a.mov_rax_imm64(VTX_PLAT_VMCALL_DONE);
    a.emit(&[0x0F, 0x01, 0xC1]);
    a.emit(&[0xFA, 0xF4]); // cli; hlt

    (a.code, a.mmio_offsets)
}

/// Builds the 64 KiB self-contained 16->32->64-bit UEFI PE32+ disk-loader ROM (`0xFFFF_0000`):
/// transitions hardware 16-bit Real Mode (`0xFFFF_FFF0`) -> 32-bit Protected Mode -> 64-bit Long
/// Mode, initializes Virtual PCIe NVMe (`00:02.0`), reads GPT LBA 1 + ESP FAT32 +
/// `\EFI\BOOT\BOOTX64.EFI` into `0x0040_0000`, verifies `"MZ"` / `"PE\0\0"`, maps `.text` to
/// `0x0040_1000`, and jumps directly to `BOOTX64.EFI` (`AddressOfEntryPoint`).
pub fn build_vtx_pe_loader_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; VTX_UEFI_ROM_SIZE];

    // 1. Hardware Reset Vector at 0xFFF0: cli; cld; jmp near 0xF000
    let r = usize::from(ROM_OFF_RESET);
    rom[r] = 0xFA;
    rom[r + 1] = 0xFC;
    rom[r + 2] = 0xE9;
    let rel16 = ROM_OFF_STAGE16.wrapping_sub(ROM_OFF_RESET.wrapping_add(5));
    rom[r + 3..r + 5].copy_from_slice(&rel16.to_le_bytes());

    // 2. GDTR + Accessed=1 GDT at 0xFE00 / 0xFE10
    let gdtr_off = usize::from(ROM_OFF_GDTR);
    let gdt_linear = (VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_GDT);
    rom[gdtr_off..gdtr_off + 2].copy_from_slice(&0x001Fu16.to_le_bytes());
    rom[gdtr_off + 2..gdtr_off + 6].copy_from_slice(&gdt_linear.to_le_bytes());
    let gdt_entries: [u64; 4] = [
        0x0000_0000_0000_0000,
        0x00CF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00AF_9B00_0000_FFFF,
    ];
    let gdt_off = usize::from(ROM_OFF_GDT);
    for (idx, desc) in gdt_entries.iter().enumerate() {
        rom[gdt_off + idx * 8..gdt_off + (idx + 1) * 8].copy_from_slice(&desc.to_le_bytes());
    }

    // 3. Stage 1 (16-bit Real Mode at 0xF000)
    let mut s1 = Vec::new();
    s1.extend_from_slice(&[0x66, 0x2E, 0x0F, 0x01, 0x16]);
    s1.extend_from_slice(&ROM_OFF_GDTR.to_le_bytes());
    s1.extend_from_slice(&[0x0F, 0x20, 0xC0, 0x66, 0x83, 0xC8, 0x01, 0x0F, 0x22, 0xC0]);
    s1.extend_from_slice(&[0x66, 0xEA]);
    s1.extend_from_slice(&((VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_STAGE32)).to_le_bytes());
    s1.extend_from_slice(&0x0008u16.to_le_bytes());
    let s1_off = usize::from(ROM_OFF_STAGE16);
    rom[s1_off..s1_off + s1.len()].copy_from_slice(&s1);

    // 4. Stage 2 (32-bit Protected Mode at 0xF100 -> 4 GiB 2 MiB A/D-preset identity PTs -> 64-bit)
    let mut s2 = Vec::new();
    s2.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]);
    s2.extend_from_slice(&[0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, 0x8E, 0xE0, 0x8E, 0xE8]);
    s2.push(0xBC);
    s2.extend_from_slice(&0x0008_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0xC7, 0x05]);
    s2.extend_from_slice(&(VTX_PLAT_MAILBOX_GPA as u32).to_le_bytes());
    s2.extend_from_slice(&crate::vtx_uefi_ovmf::VTX_UEFI_STAGE32_MARKER.to_le_bytes());
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x31, 0xC0]);
    s2.push(0xB9);
    s2.extend_from_slice(&0x0000_1800u32.to_le_bytes());
    s2.extend_from_slice(&[0xF3, 0xAB]);
    for (addr, val) in [
        (0x0002_0000u32, 0x0002_1023u32),
        (0x0002_1000u32, 0x0002_2023u32),
        (0x0002_1008u32, 0x0002_3023u32),
        (0x0002_1010u32, 0x0002_4023u32),
        (0x0002_1018u32, 0x0002_5023u32),
    ] {
        s2.extend_from_slice(&[0xC7, 0x05]);
        s2.extend_from_slice(&addr.to_le_bytes());
        s2.extend_from_slice(&val.to_le_bytes());
    }
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_2000u32.to_le_bytes());
    s2.push(0xB8);
    s2.extend_from_slice(&0x0000_00E3u32.to_le_bytes());
    s2.push(0xB9);
    s2.extend_from_slice(&2048u32.to_le_bytes());
    let pd_loop = s2.len();
    s2.extend_from_slice(&[0x89, 0x07, 0xC7, 0x47, 0x04, 0x00, 0x00, 0x00, 0x00]);
    s2.push(0x05);
    s2.extend_from_slice(&0x0020_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x83, 0xC7, 0x08, 0x49]);
    let rel8 = (pd_loop as isize) - ((s2.len() + 2) as isize);
    s2.extend_from_slice(&[0x75, rel8 as i8 as u8]);
    s2.extend_from_slice(&[0x0F, 0x20, 0xE0, 0x83, 0xC8, 0x20, 0x0F, 0x22, 0xE0]);
    s2.push(0xB8);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x22, 0xD8]);
    s2.push(0xB9);
    s2.extend_from_slice(&0xC000_0080u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x32, 0x0D, 0x00, 0x01, 0x00, 0x00, 0x0F, 0x30]);
    s2.extend_from_slice(&[
        0x0F, 0x20, 0xC0, 0x0D, 0x00, 0x00, 0x00, 0x80, 0x0F, 0x22, 0xC0,
    ]);
    s2.push(0xEA);
    s2.extend_from_slice(&((VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_STAGE64)).to_le_bytes());
    s2.extend_from_slice(&0x0018u16.to_le_bytes());
    let s2_off = usize::from(ROM_OFF_STAGE32);
    rom[s2_off..s2_off + s2.len()].copy_from_slice(&s2);

    // 5. ROM NVMe MSI ISR at 0xFD00
    let mut isr = Asm64::default();
    isr.emit_msi_isr(VTX_PLAT_MAILBOX_GPA + 0x40);
    let isr_off = usize::from(ROM_OFF_NVME_ISR);
    rom[isr_off..isr_off + isr.code.len()].copy_from_slice(&isr.code);

    // 6. Stage 3 (64-bit PE32+ Loader at 0xE000)
    let mut a = Asm64::default();
    let mb = VTX_PLAT_MAILBOX_GPA;
    a.mov_rsp_imm64(0x0008_0000);
    a.store_u32_mem(mb + 0x04, crate::vtx_uefi_ovmf::VTX_UEFI_STAGE64_MARKER);

    // Install initial IDT with NVMe MSI vector 0x52 -> 0xFFFF_FD00 and enable LAPIC SVR.
    let rom_isr = VTX_UEFI_ROM_GPA + u64::from(ROM_OFF_NVME_ISR);
    let gate_lo = (rom_isr & 0xFFFF)
        | (0x0018u64 << 16)
        | (0x8E00u64 << 32)
        | (((rom_isr >> 16) & 0xFFFF) << 48);
    let idt_nvme = 0x0003_0000u64 + u64::from(VTX_UEFI_NVME_MSI_VECTOR) * 16;
    a.store_u64_mem(idt_nvme, gate_lo);
    a.store_u64_mem(idt_nvme + 8, rom_isr >> 32);
    a.store_u64_mem(mb + 0x100, 0x0FFF | (0x0003_0000u64 << 16));
    a.store_u32_mem(mb + 0x108, 0);
    a.mov_rax_imm64(mb + 0x100);
    a.emit(&[0x0F, 0x01, 0x18]); // lidt [rax]
    a.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0xF0, 0x0000_01FF);

    // Enable PCIe NVMe (`00:02.0`) MSI vector 0x52 and initialize Admin + I/O queues.
    let nvme_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
            0,
        );
    let msi_off = VTX_PCI_MSI_CAP_OFF as u64;
    a.mmio_write_u32(nvme_ecam + msi_off + 4, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(nvme_ecam + msi_off + 8, 0);
    a.mmio_write_u32(
        nvme_ecam + msi_off + 12,
        u32::from(VTX_UEFI_NVME_MSI_VECTOR),
    );
    a.mmio_write_u32(nvme_ecam + msi_off, 0x0081_0005);

    let nv = VTX_UEFI_NVME_BAR0_GPA;
    a.mmio_write_u32(nv + 0x24, 0x000F_000F);
    a.mmio_write_u32(nv + 0x28, VTX_UEFI_NVME_ASQ_GPA as u32);
    a.mmio_write_u32(nv + 0x2C, 0);
    a.mmio_write_u32(nv + 0x30, VTX_UEFI_NVME_ACQ_GPA as u32);
    a.mmio_write_u32(nv + 0x34, 0);
    a.mmio_write_u32(nv + 0x14, 0x0046_0001);

    // Admin Cmd 0: Create I/O CQ 1; Admin Cmd 1: Create I/O SQ 1
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA, (1 << 16) | 0x05);
    a.store_u64_mem(VTX_UEFI_NVME_ASQ_GPA + 24, VTX_UEFI_NVME_IOCQ1_GPA);
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA + 40, (15 << 16) | 1);
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA + 44, 0x3);
    a.mmio_write_u32(nv + 0x1000, 1);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 1);

    let asq1 = VTX_UEFI_NVME_ASQ_GPA + 64;
    a.store_u32_mem(asq1, (2 << 16) | 0x01);
    a.store_u64_mem(asq1 + 24, VTX_UEFI_NVME_IOSQ1_GPA);
    a.store_u32_mem(asq1 + 40, (15 << 16) | 1);
    a.store_u32_mem(asq1 + 44, (1 << 16) | 1);
    a.mmio_write_u32(nv + 0x1000, 2);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 2);

    // I/O Cmd 0: Read GPT Header (LBA 1 -> 0x0005_0000) and record "EFI " in mailbox + 0x0C.
    let sq0 = VTX_UEFI_NVME_IOSQ1_GPA;
    a.store_u32_mem(sq0, (10 << 16) | 0x02);
    a.store_u32_mem(sq0 + 4, 1);
    a.store_u64_mem(sq0 + 24, 0x0005_0000);
    a.store_u32_mem(sq0 + 40, 1);
    a.mmio_write_u32(nv + 0x1008, 1);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 1);
    a.mov_rdi_imm64(0x0005_0000);
    a.emit(&[0x8B, 0x07]);
    a.store_eax_at(mb + 0x0C);

    // I/O Cmd 1 & 2: Read `\EFI\BOOT\BOOTX64.EFI` (16 sectors = 8 KiB) via NVMe PRP1+PRP2 into
    // `0x0040_0000..0x0040_2000` (8 sectors at 0x40_0000 + 8 sectors at 0x40_1000, 4 KiB each!).
    let sq1 = VTX_UEFI_NVME_IOSQ1_GPA + 64;
    a.store_u32_mem(sq1, (11 << 16) | 0x02);
    a.store_u32_mem(sq1 + 4, 1);
    a.store_u64_mem(sq1 + 24, VTX_PLAT_PE_IMAGE_BASE);
    a.store_u32_mem(sq1 + 40, VTX_UEFI_BOOTX64_LBA as u32);
    a.store_u32_mem(sq1 + 48, 7); // NLB = 7 -> 8 sectors = 4096 B
    a.mmio_write_u32(nv + 0x1008, 2);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 2);

    let sq2 = VTX_UEFI_NVME_IOSQ1_GPA + 128;
    a.store_u32_mem(sq2, (12 << 16) | 0x02);
    a.store_u32_mem(sq2 + 4, 1);
    a.store_u64_mem(sq2 + 24, VTX_PLAT_PE_IMAGE_BASE + 0x1000);
    a.store_u32_mem(sq2 + 40, (VTX_UEFI_BOOTX64_LBA + 8) as u32);
    a.store_u32_mem(sq2 + 48, 7); // next 8 sectors = 4096 B
    a.mmio_write_u32(nv + 0x1008, 3);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 3);

    // Record `MZ` (low 16) + `PE` (high 16) from PE32+ header in mailbox + 0x10 (`0x4550_5A4D`).
    a.mov_rdi_imm64(VTX_PLAT_PE_IMAGE_BASE);
    a.emit(&[0x0F, 0xB7, 0x07]); // movzx eax, word ptr [rdi] ("MZ")
    a.mov_rdi_imm64(VTX_PLAT_PE_IMAGE_BASE + 0x40);
    a.emit(&[0x0F, 0xB7, 0x1F]); // movzx ebx, word ptr [rdi] ("PE")
    a.emit(&[0xC1, 0xE3, 0x10]); // shl ebx, 16
    a.emit(&[0x09, 0xD8]); // or eax, ebx
    a.store_eax_at(mb + 0x10);

    // Map PE32+ `.text` from raw file offset `0x0040_0200` -> `0x0040_1000` (copy backwards since
    // [0x40_0200..0x40_2000) overlaps [0x40_1000..0x40_2E00)!).
    let text_bytes = (VTX_UEFI_BOOTX64_BYTES - 0x200) as u64;
    a.mov_rsi_imm64(VTX_PLAT_PE_IMAGE_BASE + 0x200 + text_bytes - 1);
    a.mov_rdi_imm64(VTX_PLAT_PE_ENTRY_GPA + text_bytes - 1);
    a.mov_ecx_imm32(text_bytes as u32);
    a.emit(&[0xFD, 0xF3, 0xA4, 0xFC]); // std; rep movsb; cld

    // Jump into PE32+ `AddressOfEntryPoint` (`0x0040_1000`) with RCX=0, RDX=0!
    a.emit(&[0x31, 0xC9, 0x31, 0xD2]); // xor ecx, ecx; xor edx, edx
    a.mov_rax_imm64(VTX_PLAT_PE_ENTRY_GPA);
    a.emit(&[0xFF, 0xE0]); // jmp rax

    let max_s3 = usize::from(ROM_OFF_STAGE16 - ROM_OFF_STAGE64);
    assert!(
        a.code.len() <= max_s3,
        "PE loader Stage 3 ({} B) exceeded {} B",
        a.code.len(),
        max_s3
    );
    let s3_off = usize::from(ROM_OFF_STAGE64);
    rom[s3_off..s3_off + a.code.len()].copy_from_slice(&a.code);
    rom
}
