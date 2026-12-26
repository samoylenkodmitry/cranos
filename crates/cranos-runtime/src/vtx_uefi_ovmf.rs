#![forbid(unsafe_code)]
//! Pure-safe Intel VT-x Phase 16 UEFI/OVMF firmware platform foundation:
//!
//! - Zero-allocation steady-state QEMU-compatible `fw_cfg` (`0x510`/`0x511`/`0x514`/`0x518`),
//! - CMOS/RTC (`0x70`/`0x71`) & ACPI PM Timer (`0x608`, 3.579545 MHz 24-bit monotonic),
//! - Virtual PCIe NVMe (`00:02.0`, Class `01:08:02`, BAR0 `0xD002_0000`, PCI MSI `0x05`) reusing
//!   [`crate::virtual_nvme::VirtualNvme`],
//! - Virtual PCIe Bochs VBE GOP Display (`00:03.0`, `1234:1111`, BAR0 LFB `0xC000_0000`, VBE DISPI
//!   `0x01CE`/`0x01CF`) reusing [`crate::win_platform::BochsVbe`],
//! - Unrestricted-Guest 16-bit hardware reset vector (`0xFFFF_FFF0`) -> 32-bit Protected Mode ->
//!   64-bit Long Mode self-contained UEFI stage firmware ROM (`build_vtx_uefi_rom`),
//! - CRC32-authenticated UEFI checkpoint & sub-millisecond CoW fork snapshot (`CRNVTXU1`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::guest_acpi::{
    ACPI_PM_TMR_PORT, ACPI_PM1A_EVT_PORT, GuestAcpiConfig, build_fw_cfg_e820, build_guest_acpi,
};
use crate::guest_memory::GuestRamLayout;
use crate::virtual_nvme::{
    NVME_SECTOR_BYTES, NvmeBackend, NvmeGuestMem, NvmeNamespaceSpec, VirtualNvme,
};
use crate::vtx_ept::{
    CR0_ET, CR0_NE, CR4_VMXE, GuestMode, VmcsGuestSegment, VmcsGuestState, VmcsValidationError,
    VmxCapabilities, VtxSupportError, adjust_guest_cr0, adjust_vmx_fixed_cr,
};
use crate::vtx_mmio::{VtxGuestSnapshot, crc32_ieee};
use crate::vtx_pci_smp_linux::{
    PciMsiTarget, VTX_PCIE_ECAM_BASE, VtxPciEcam, VtxPciFunction, VtxVirtualIoapic,
};
use crate::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxVirtualLapic};
use crate::win_platform::{
    AcpiPm, BochsVbe, FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT,
    RtcUtc, VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT, VirtualCmos,
};

// ============================================================================
// Constants & Guest Physical Address Map
// ============================================================================

/// Base guest physical address of the 64 KiB UEFI firmware ROM (`0xFFFF_0000..=0xFFFF_FFFF`).
pub const VTX_UEFI_ROM_GPA: u64 = 0xFFFF_0000;
/// Size of the UEFI firmware ROM aperture (64 KiB).
pub const VTX_UEFI_ROM_SIZE: usize = 64 * 1024;
/// Hardware power-on x86 reset CS selector (`0xF000`).
pub const VTX_UEFI_RESET_CS_SEL: u16 = 0xF000;
/// Hardware power-on x86 hidden CS base (`0xFFFF_0000`).
pub const VTX_UEFI_RESET_CS_BASE: u64 = 0xFFFF_0000;
/// Hardware power-on x86 reset IP (`0xFFF0`, linear `0xFFFF_FFF0`).
pub const VTX_UEFI_RESET_RIP: u64 = 0xFFF0;

/// Guest RAM size for the UEFI probe (32 MiB = 16 x 2 MiB EPT hugepages; exercises CMOS `>16 MiB`).
pub const VTX_UEFI_GUEST_RAM_BYTES: usize = 32 * 1024 * 1024;
/// Bochs VBE GOP Linear Framebuffer GPA (`0xC000_0000`).
pub const VTX_UEFI_BOCHS_LFB_GPA: u64 = 0xC000_0000;
/// Mapped Bochs VBE GOP Linear Framebuffer size (4 MiB = 2 x 2 MiB EPT hugepages, covers 1280x800x32).
pub const VTX_UEFI_BOCHS_LFB_SIZE: usize = 4 * 1024 * 1024;
/// Virtual PCIe NVMe BAR0 MMIO base GPA (`0xD002_0000`, 16 KiB).
pub const VTX_UEFI_NVME_BAR0_GPA: u64 = 0xD002_0000;
/// Virtual PCIe NVMe BAR0 MMIO size (16 KiB).
pub const VTX_UEFI_NVME_BAR0_SIZE: u64 = 0x4000;

/// PCIe BDF for Virtual NVMe (`00:02.0`).
pub const VTX_UEFI_NVME_BDF: (u8, u8, u8) = (0, 2, 0);
/// PCIe BDF for Bochs VBE GOP (`00:03.0`).
pub const VTX_UEFI_BOCHS_BDF: (u8, u8, u8) = (0, 3, 0);

/// PCIe Vendor ID for Virtual NVMe (`0x1B36` QEMU/CranOS PCIe).
pub const VTX_UEFI_NVME_VENDOR_ID: u16 = 0x1B36;
/// PCIe Device ID for Virtual NVMe (`0x0010`).
pub const VTX_UEFI_NVME_DEVICE_ID: u16 = 0x0010;
/// PCIe Class/SubClass/ProgIF/Rev for NVMe (`01:08:02`, rev 0).
pub const VTX_UEFI_NVME_CLASS_REV: u32 = 0x0108_0200;

/// PCIe Vendor ID for Bochs VBE GOP (`0x1234`).
pub const VTX_UEFI_BOCHS_VENDOR_ID: u16 = 0x1234;
/// PCIe Device ID for Bochs VBE GOP (`0x1111`).
pub const VTX_UEFI_BOCHS_DEVICE_ID: u16 = 0x1111;
/// PCIe Class/SubClass/ProgIF/Rev for VGA/GOP Display (`03:00:00`).
pub const VTX_UEFI_BOCHS_CLASS_REV: u32 = 0x0300_0000;

/// Guest IDT vector assigned to PCIe NVMe MSI completions (`0x52`).
pub const VTX_UEFI_NVME_MSI_VECTOR: u8 = 0x52;

/// CMOS index I/O port (`0x70`).
pub const VTX_CMOS_INDEX_PORT: u16 = 0x0070;
/// CMOS data I/O port (`0x71`).
pub const VTX_CMOS_DATA_PORT: u16 = 0x0071;
/// ACPI PM1a Event base port (`0x600`).
pub const VTX_ACPI_PM_BASE_PORT: u16 = ACPI_PM1A_EVT_PORT;
/// ACPI PM Timer 24-bit 3.579545 MHz port (`0x608`).
pub const VTX_ACPI_PM_TMR_PORT: u16 = ACPI_PM_TMR_PORT;

/// VBE DISPI register indices.
pub const VBE_REG_ID: u16 = 0x0;
/// VBE DISPI X resolution register index.
pub const VBE_REG_XRES: u16 = 0x1;
/// VBE DISPI Y resolution register index.
pub const VBE_REG_YRES: u16 = 0x2;
/// VBE DISPI bits-per-pixel register index.
pub const VBE_REG_BPP: u16 = 0x3;
/// VBE DISPI enable register index.
pub const VBE_REG_ENABLE: u16 = 0x4;
/// VBE DISPI enabled + linear framebuffer bitmask (`0x0041`).
pub const VBE_ENABLE_LFB: u16 = 0x0041;
/// Expected Bochs VBE DISPI ID5 (`0xB0C5`).
pub const VBE_DISPI_ID5: u16 = 0xB0C5;

/// UEFI GOP probe horizontal resolution (`1280`).
pub const VTX_UEFI_GOP_WIDTH: u16 = 1280;
/// UEFI GOP probe vertical resolution (`800`).
pub const VTX_UEFI_GOP_HEIGHT: u16 = 800;
/// UEFI GOP probe bits per pixel (`32`).
pub const VTX_UEFI_GOP_BPP: u16 = 32;

/// Guest RAM mailbox base GPA (`0x0009_0000`).
pub const VTX_UEFI_MAILBOX_GPA: u64 = 0x0009_0000;
/// Guest RAM `fw_cfg` DMA descriptor GPA (`0x0009_1000`).
pub const VTX_UEFI_FW_CFG_DESC_GPA: u64 = 0x0009_1000;
/// Guest RAM `fw_cfg` E820 DMA target GPA (`0x000A_0000`).
pub const VTX_UEFI_FW_CFG_E820_GPA: u64 = 0x000A_0000;
/// Guest RAM NVMe Admin SQ GPA (`0x0004_0000`).
pub const VTX_UEFI_NVME_ASQ_GPA: u64 = 0x0004_0000;
/// Guest RAM NVMe Admin CQ GPA (`0x0004_1000`).
pub const VTX_UEFI_NVME_ACQ_GPA: u64 = 0x0004_1000;
/// Guest RAM NVMe I/O SQ1 GPA (`0x0004_2000`).
pub const VTX_UEFI_NVME_IOSQ1_GPA: u64 = 0x0004_2000;
/// Guest RAM NVMe I/O CQ1 GPA (`0x0004_3000`).
pub const VTX_UEFI_NVME_IOCQ1_GPA: u64 = 0x0004_3000;
/// Guest RAM NVMe Identify Controller buffer GPA (`0x0005_0000`).
pub const VTX_UEFI_NVME_IDENT_GPA: u64 = 0x0005_0000;
/// Guest RAM NVMe Boot Sector (LBA 2) DMA buffer GPA (`0x0005_1000`).
pub const VTX_UEFI_NVME_LBA2_GPA: u64 = 0x0005_1000;
/// Guest RAM NVMe Clone Sector (LBA 4) DMA buffer GPA (`0x0005_2000`).
pub const VTX_UEFI_NVME_LBA4_GPA: u64 = 0x0005_2000;

/// Stage 1 -> Stage 2 32-bit Protected Mode marker (`"MP12"`).
pub const VTX_UEFI_STAGE32_MARKER: u32 = 0x3231_504D;
/// Stage 2 -> Stage 3 64-bit Long Mode marker (`"LM64"`).
pub const VTX_UEFI_STAGE64_MARKER: u32 = 0x3436_4D4C;
/// Hypercall `RAX` signaling UEFI pre-clone checkpoint after Frame 1 + NVMe LBA 2.
pub const VTX_UEFI_VMCALL_CHECKPOINT: u64 = 0x5545_0001;
/// Hypercall `RAX` signaling cloned UEFI guest finished Frame 2 + NVMe LBA 4.
pub const VTX_UEFI_VMCALL_DONE: u64 = 0x5545_0002;
/// Distinct clone tag passed in `RAX` when resuming the CoW clone directly in 64-bit Long Mode.
pub const VTX_UEFI_CLONE_TAG: u64 = 0x5545_4649;

/// Deterministic magic prefix in LBA 2 (UEFI boot payload sector).
pub const VTX_UEFI_BOOT_LBA: u64 = 2;
/// Deterministic magic prefix in LBA 4 (UEFI CoW clone payload sector).
pub const VTX_UEFI_CLONE_LBA: u64 = 4;
/// Deterministic 8-byte header written at offset 0 of LBA 2.
pub const VTX_UEFI_BOOT_SECTOR_MAGIC: u64 = 0x4352_414E_5545_4649;
/// Deterministic 8-byte header written at offset 0 of LBA 4.
pub const VTX_UEFI_CLONE_SECTOR_MAGIC: u64 = 0x434C_4F4E_454E_564D;
/// Default deterministic virtual NVMe disk sector count (256 sectors = 128 KiB).
pub const VTX_UEFI_NVME_DISK_SECTORS: u64 = 256;

/// `CRNVTXU1` UEFI snapshot magic bytes.
pub const VTX_UEFI_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXU1";
/// `CRNVTXU1` UEFI snapshot format version.
pub const VTX_UEFI_SNAPSHOT_VERSION: u32 = 1;

/// Maximum single `fw_cfg` DMA transfer length (16 MiB) preventing host DoS.
pub const VTX_FW_CFG_MAX_DMA_LEN: usize = 16 * 1024 * 1024;
/// `fw_cfg` selector for `"QEMU"` signature.
pub const FW_CFG_SEL_SIGNATURE: u16 = 0x0000;
/// `fw_cfg` selector for feature bitmap (`0x03` = traditional + DMA).
pub const FW_CFG_SEL_ID: u16 = 0x0001;
/// `fw_cfg` selector for vCPU count.
pub const FW_CFG_SEL_NB_CPUS: u16 = 0x0005;
/// `fw_cfg` selector for maximum vCPU count.
pub const FW_CFG_SEL_MAX_CPUS: u16 = 0x000F;
/// `fw_cfg` selector for file directory blob.
pub const FW_CFG_SEL_FILE_DIR: u16 = 0x0019;
/// First selector assigned to named `fw_cfg` files (`etc/e820` = `0x0020`).
pub const FW_CFG_SEL_FILE_FIRST: u16 = 0x0020;

const FW_CFG_DMA_CTL_ERROR: u32 = 0x01;
const FW_CFG_DMA_CTL_READ: u32 = 0x02;
const FW_CFG_DMA_CTL_SKIP: u32 = 0x04;
const FW_CFG_DMA_CTL_SELECT: u32 = 0x08;
const FW_CFG_DMA_CTL_WRITE: u32 = 0x10;

const ROM_OFF_STAGE64: u16 = 0xE000;
const ROM_OFF_STAGE16: u16 = 0xF000;
const ROM_OFF_STAGE32: u16 = 0xF100;
const ROM_OFF_MSI_ISR: u16 = 0xFD00;
const ROM_OFF_GDTR: u16 = 0xFE00;
const ROM_OFF_GDT: u16 = 0xFE10;
const ROM_OFF_RESET: u16 = 0xFFF0;

const DEFAULT_GUEST_PAT: u64 = 0x0007_0406_0007_0406;
const VMCS_LINK_POINTER_NONE: u64 = u64::MAX;

// ============================================================================
// Unrestricted-Guest x86 Hardware Reset Vector VMCS Builder (`0xFFFF_FFF0`)
// ============================================================================

/// Builds a validated Intel VT-x Unrestricted-Guest 16-bit Real Mode VMCS state positioned at
/// the x86 power-on hardware reset vector (`CS.selector = 0xF000`, `CS.base = 0xFFFF_0000`,
/// `RIP = 0xFFF0`, linear `0xFFFF_FFF0`, `CR0.PE = 0`, `CR0.PG = 0`, `IA32_EFER = 0`).
pub const fn uefi_reset_vector_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    if !caps.unrestricted_guest {
        return Err(VmcsValidationError::UnsupportedCapability(
            VtxSupportError::MissingUnrestrictedGuest,
        ));
    }
    let cr0 = match adjust_guest_cr0(CR0_ET | CR0_NE, caps.cr0_fixed0, caps.cr0_fixed1, true) {
        Ok(v) => v,
        Err(_) => return Err(VmcsValidationError::InvalidGuestControlRegister("cr0")),
    };
    let cr4 = adjust_vmx_fixed_cr(CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
    let data = VmcsGuestSegment::real16_data(0);
    let reset_cs = VmcsGuestSegment {
        selector: VTX_UEFI_RESET_CS_SEL,
        base: VTX_UEFI_RESET_CS_BASE,
        limit: 0xFFFF,
        access_rights: 0x009B,
    };
    let state = VmcsGuestState {
        mode: GuestMode::UnrestrictedBoot,
        es: data,
        cs: reset_cs,
        ss: data,
        ds: data,
        fs: data,
        gs: data,
        ldtr: VmcsGuestSegment::unusable(),
        tr: VmcsGuestSegment::busy_tss64(0, 0, 0xFFFF),
        gdtr_base: 0,
        gdtr_limit: 0xFFFF,
        idtr_base: 0,
        idtr_limit: 0x03FF,
        cr0,
        cr3: 0,
        cr4,
        dr7: 0x400,
        rsp: 0,
        rip: VTX_UEFI_RESET_RIP,
        rflags: 0x2,
        ia32_debugctl: 0,
        ia32_pat: DEFAULT_GUEST_PAT,
        ia32_efer: 0,
        sysenter_cs: 0,
        sysenter_esp: 0,
        sysenter_eip: 0,
        activity_state: 0,
        interruptibility_state: 0,
        pending_debug_exceptions: 0,
        vmcs_link_pointer: VMCS_LINK_POINTER_NONE,
    };
    match state.validate(caps) {
        Ok(()) => Ok(state),
        Err(err) => Err(err),
    }
}

// ============================================================================
// Zero-Allocation Steady-State QEMU-Compatible `VtxFwCfg` (`0x510`..`0x51B`)
// ============================================================================

/// Outcome of one `VtxFwCfg::execute_dma` transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwCfgDmaResult {
    pub ok: bool,
    pub bytes_transferred: usize,
    pub status: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VtxFwCfgFile {
    select: u16,
    name: String,
    data: Vec<u8>,
}

/// QEMU-compatible `fw_cfg` device (`0x510` selector, `0x511` data, `0x514`/`0x518` DMA) whose
/// steady-state selector, data-port, and DMA paths perform **zero heap allocations**.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxFwCfg {
    selector: u16,
    offset: usize,
    dma_addr_hi: u32,
    sig_blob: [u8; 4],
    id_blob: [u8; 4],
    vcpu_blob: [u8; 2],
    files: Vec<VtxFwCfgFile>,
    file_dir_blob: Vec<u8>,
    bytes_read: u64,
    dma_ops: u64,
    dma_errors: u64,
}

impl VtxFwCfg {
    /// Builds a `VtxFwCfg` pre-populated with OVMF-standard `etc/e820`, `etc/acpi/tables`,
    /// `etc/acpi/rsdp`, and `etc/table-loader` blobs generated by [`crate::guest_acpi`].
    pub fn new(ram_bytes: usize, vcpu_count: u8) -> Self {
        let ram = GuestRamLayout::new(ram_bytes);
        let acpi_cfg = GuestAcpiConfig::new(vcpu_count.max(1), ram);
        let bundle = build_guest_acpi(&acpi_cfg);
        let mut fc = Self {
            selector: 0,
            offset: 0,
            dma_addr_hi: 0,
            sig_blob: *b"QEMU",
            id_blob: 0x03u32.to_le_bytes(),
            vcpu_blob: u16::from(vcpu_count.max(1)).to_le_bytes(),
            files: Vec::with_capacity(4),
            file_dir_blob: Vec::new(),
            bytes_read: 0,
            dma_ops: 0,
            dma_errors: 0,
        };
        fc.add_file("etc/e820", build_fw_cfg_e820(ram));
        fc.add_file("etc/acpi/tables", bundle.tables);
        fc.add_file("etc/acpi/rsdp", bundle.rsdp);
        fc.add_file("etc/table-loader", bundle.table_loader);
        fc
    }

    /// Appends a named `fw_cfg` file entry and rebuilds the big-endian directory table.
    pub fn add_file(&mut self, name: &str, data: Vec<u8>) -> u16 {
        let select = FW_CFG_SEL_FILE_FIRST.saturating_add(self.files.len() as u16);
        self.files.push(VtxFwCfgFile {
            select,
            name: String::from(name),
            data,
        });
        self.rebuild_dir();
        select
    }

    fn rebuild_dir(&mut self) {
        self.file_dir_blob.clear();
        self.file_dir_blob.reserve(4 + self.files.len() * 64);
        self.file_dir_blob
            .extend_from_slice(&(self.files.len() as u32).to_be_bytes());
        for f in &self.files {
            self.file_dir_blob
                .extend_from_slice(&(f.data.len() as u32).to_be_bytes());
            self.file_dir_blob
                .extend_from_slice(&f.select.to_be_bytes());
            self.file_dir_blob.extend_from_slice(&0u16.to_be_bytes());
            let mut name_buf = [0u8; 56];
            let nb = f.name.as_bytes();
            let n = nb.len().min(55);
            name_buf[..n].copy_from_slice(&nb[..n]);
            self.file_dir_blob.extend_from_slice(&name_buf);
        }
    }

    /// Returns the selector assigned to a named file, if present.
    pub fn find_file_selector(&self, name: &str) -> Option<u16> {
        self.files.iter().find(|f| f.name == name).map(|f| f.select)
    }

    /// Returns the raw byte slice of a named file, if present.
    pub fn file_bytes(&self, name: &str) -> Option<&[u8]> {
        self.files
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.data.as_slice())
    }

    /// Returns the number of registered `fw_cfg` files.
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Returns the current selector.
    pub const fn selector(&self) -> u16 {
        self.selector
    }

    /// Returns the current byte cursor offset.
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the latched high 32 bits of the DMA descriptor address.
    pub const fn dma_addr_hi(&self) -> u32 {
        self.dma_addr_hi
    }

    /// Returns total bytes read through `fw_cfg` (port I/O + DMA).
    pub const fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Returns total successful DMA operations completed.
    pub const fn dma_ops(&self) -> u64 {
        self.dma_ops
    }

    /// Returns total rejected/failed DMA operations.
    pub const fn dma_errors(&self) -> u64 {
        self.dma_errors
    }

    /// Restores selector/cursor/DMA cursor state from a snapshot.
    pub fn restore_cursor(&mut self, selector: u16, offset: usize, dma_addr_hi: u32) {
        self.selector = selector;
        self.offset = offset;
        self.dma_addr_hi = dma_addr_hi;
    }

    /// Selects a `fw_cfg` item via port `0x510` and resets the cursor to 0 (zero allocations).
    #[inline]
    pub fn write_selector(&mut self, sel: u16) {
        self.selector = sel;
        self.offset = 0;
    }

    #[inline]
    fn current_slice(&self) -> &[u8] {
        match self.selector {
            FW_CFG_SEL_SIGNATURE => &self.sig_blob,
            FW_CFG_SEL_ID => &self.id_blob,
            FW_CFG_SEL_NB_CPUS | FW_CFG_SEL_MAX_CPUS => &self.vcpu_blob,
            FW_CFG_SEL_FILE_DIR => &self.file_dir_blob,
            s if s >= FW_CFG_SEL_FILE_FIRST => {
                let idx = usize::from(s - FW_CFG_SEL_FILE_FIRST);
                self.files
                    .get(idx)
                    .map(|f| f.data.as_slice())
                    .unwrap_or(&[])
            }
            _ => &[],
        }
    }

    /// Reads one byte from port `0x511` and advances the cursor (zero allocations).
    #[inline]
    pub fn read_data_byte(&mut self) -> u8 {
        let slice = self.current_slice();
        let b = slice.get(self.offset).copied().unwrap_or(0);
        self.offset = self.offset.saturating_add(1);
        self.bytes_read = self.bytes_read.saturating_add(1);
        b
    }

    /// Reads the EDK2-expected big-endian DMA signature from ports `0x514` (`"QEMU"`) and
    /// `0x518` (`" CFG"`) (zero allocations).
    #[inline]
    pub const fn read_dma_sig(&self, port: u16) -> u32 {
        match port {
            FW_CFG_DMA_HI_PORT => u32::from_le_bytes(*b"QEMU"),
            FW_CFG_DMA_LO_PORT => u32::from_le_bytes(*b" CFG"),
            _ => 0,
        }
    }

    /// Latches the high 32-bit big-endian DMA descriptor address written to port `0x514`.
    #[inline]
    pub fn write_dma_hi(&mut self, val_be: u32) {
        self.dma_addr_hi = val_be.swap_bytes();
    }

    /// Executes a `FW_CFG_DMA_ACCESS` descriptor when the guest writes the low 32 bits to port
    /// `0x518`, using a stack chunk buffer with **zero heap allocations**.
    pub fn execute_dma<R, W>(
        &mut self,
        lo_be: u32,
        mut read_mem: R,
        mut write_mem: W,
    ) -> FwCfgDmaResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let desc_gpa = (u64::from(self.dma_addr_hi) << 32) | u64::from(lo_be.swap_bytes());
        self.dma_addr_hi = 0;
        let mut raw = [0u8; 16];
        if !read_mem(desc_gpa, &mut raw) {
            self.dma_errors = self.dma_errors.saturating_add(1);
            return FwCfgDmaResult {
                ok: false,
                bytes_transferred: 0,
                status: FW_CFG_DMA_CTL_ERROR,
            };
        }
        let control = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let length = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        let addr = u64::from_be_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if (control & FW_CFG_DMA_CTL_SELECT) != 0 {
            self.write_selector((control >> 16) as u16);
        }

        // Reject host-write attempts or oversized lengths fail-closed.
        if (control & FW_CFG_DMA_CTL_WRITE) != 0 || length > VTX_FW_CFG_MAX_DMA_LEN {
            self.dma_errors = self.dma_errors.saturating_add(1);
            let _ = write_mem(desc_gpa, &FW_CFG_DMA_CTL_ERROR.to_be_bytes());
            return FwCfgDmaResult {
                ok: false,
                bytes_transferred: 0,
                status: FW_CFG_DMA_CTL_ERROR,
            };
        }

        let mut status = 0u32;
        let mut transferred = 0usize;
        if (control & FW_CFG_DMA_CTL_SKIP) != 0 {
            self.offset = self.offset.saturating_add(length);
        } else if (control & FW_CFG_DMA_CTL_READ) != 0 {
            let mut chunk_buf = [0u8; 256];
            let mut rem = length;
            let mut dst_gpa = addr;
            let mut cur_off = self.offset;
            while rem > 0 {
                let take = rem.min(chunk_buf.len());
                let src = self.current_slice();
                if cur_off < src.len() {
                    let avail = (src.len() - cur_off).min(take);
                    chunk_buf[..avail].copy_from_slice(&src[cur_off..cur_off + avail]);
                    if avail < take {
                        chunk_buf[avail..take].fill(0);
                    }
                } else {
                    chunk_buf[..take].fill(0);
                }
                let Some(next_gpa) = dst_gpa.checked_add(take as u64) else {
                    status = FW_CFG_DMA_CTL_ERROR;
                    break;
                };
                if !write_mem(dst_gpa, &chunk_buf[..take]) {
                    status = FW_CFG_DMA_CTL_ERROR;
                    break;
                }
                dst_gpa = next_gpa;
                cur_off = cur_off.saturating_add(take);
                transferred = transferred.saturating_add(take);
                rem -= take;
            }
            self.offset = cur_off;
            self.bytes_read = self.bytes_read.saturating_add(transferred as u64);
        }

        if status == 0 {
            self.dma_ops = self.dma_ops.saturating_add(1);
        } else {
            self.dma_errors = self.dma_errors.saturating_add(1);
        }
        let _ = write_mem(desc_gpa, &status.to_be_bytes());
        FwCfgDmaResult {
            ok: status == 0,
            bytes_transferred: transferred,
            status,
        }
    }
}

// ============================================================================
// Virtual CMOS/RTC (`0x70`/`0x71`) & ACPI PM Timer (`0x608`) — Reusing win_platform
// ============================================================================

/// Zero-allocation CMOS/RTC wrapper reusing [`VirtualCmos`] (`0x70`/`0x71`) with deterministic
/// OVMF memory sizing and snapshot support.
#[derive(Clone, Debug)]
pub struct VtxCmosRtc {
    inner: VirtualCmos,
    index: u8,
    binary: bool,
    utc: RtcUtc,
    reads: u64,
}

impl VtxCmosRtc {
    /// Creates a CMOS/RTC controller for `ram_bytes` guest RAM and `vcpu_count` vCPUs anchored at
    /// `utc`.
    pub const fn new(ram_bytes: usize, vcpu_count: u8, utc: RtcUtc) -> Self {
        let ram = GuestRamLayout::new(ram_bytes);
        Self {
            inner: VirtualCmos::new(ram, vcpu_count),
            index: 0,
            binary: false,
            utc,
            reads: 0,
        }
    }

    /// Writes the CMOS index register (port `0x70`, zero allocations).
    #[inline]
    pub fn write_index(&mut self, val: u8) {
        self.index = val & 0x7F;
        self.inner.write_index(val);
    }

    /// Writes the CMOS data register (port `0x71`, zero allocations).
    #[inline]
    pub fn write_data(&mut self, val: u8) {
        if self.index == 0x0B {
            self.binary = (val & 0x04) != 0;
        }
        self.inner.write_data(val);
    }

    /// Reads the selected CMOS/RTC register (port `0x71`, zero allocations).
    #[inline]
    pub fn read_data(&mut self) -> u8 {
        self.reads = self.reads.saturating_add(1);
        self.inner.read_data(self.utc)
    }

    /// Returns the latched CMOS index.
    pub const fn index(&self) -> u8 {
        self.index
    }

    /// Returns whether RTC binary mode (`Reg B` bit 2) is active.
    pub const fn is_binary(&self) -> bool {
        self.binary
    }

    /// Returns total CMOS data reads serviced.
    pub const fn reads(&self) -> u64 {
        self.reads
    }

    /// Restores CMOS index and binary-mode state from a snapshot.
    pub fn restore_state(&mut self, index: u8, binary: bool) {
        self.write_index(0x0B);
        self.write_data(if binary { 0x06 } else { 0x02 });
        self.write_index(index);
    }
}

/// Zero-allocation ACPI PM1/PM-Timer wrapper reusing [`AcpiPm`] (`0x600..=0x60F`, `0x608`
/// 3.579545 MHz 24-bit monotonic counter).
#[derive(Clone, Debug)]
pub struct VtxAcpiPmTimer {
    inner: AcpiPm,
    reads: u64,
    last_ticks: u32,
}

impl VtxAcpiPmTimer {
    /// Creates an ACPI PM Timer anchored at `start_ns`.
    pub const fn new(start_ns: u64) -> Self {
        Self {
            inner: AcpiPm::new(start_ns),
            reads: 0,
            last_ticks: 0,
        }
    }

    /// Returns `true` when `port` falls inside the ACPI PM1/PM-Timer range `0x600..0x610`.
    pub const fn contains_port(port: u16) -> bool {
        port >= VTX_ACPI_PM_BASE_PORT && port < VTX_ACPI_PM_BASE_PORT + 0x10
    }

    /// Reads an ACPI PM register (`0x608` returns 24-bit 3.579545 MHz counter, zero allocations).
    #[inline]
    pub fn read_port(&mut self, port: u16, now_ns: u64) -> u32 {
        let val = self.inner.read(port, now_ns);
        if port == VTX_ACPI_PM_TMR_PORT {
            self.reads = self.reads.saturating_add(1);
            self.last_ticks = val & 0x00FF_FFFF;
        }
        val
    }

    /// Writes an ACPI PM register (`0x600..0x610`, zero allocations).
    #[inline]
    pub fn write_port(&mut self, port: u16, val: u32) {
        self.inner.write(port, val);
    }

    /// Returns monotonic elapsed nanoseconds recorded by this PM timer.
    pub const fn elapsed_ns(&self, now_ns: u64) -> u64 {
        self.inner.elapsed_ns(now_ns)
    }

    /// Returns total PM Timer reads serviced.
    pub const fn reads(&self) -> u64 {
        self.reads
    }

    /// Returns the most recent 24-bit PM Timer reading.
    pub const fn last_ticks(&self) -> u32 {
        self.last_ticks
    }
}

// ============================================================================
// Virtual PCIe Bochs VBE GOP (`00:03.0`, `1234:1111`, LFB `0xC000_0000`)
// ============================================================================

/// Creates the PCIe ECAM function descriptor for Bochs VBE GOP at `00:03.0` (`1234:1111`).
pub const fn bochs_gop_pci_function(lfb_bar0: u32, lfb_size: u32) -> VtxPciFunction {
    VtxPciFunction {
        bus: VTX_UEFI_BOCHS_BDF.0,
        dev: VTX_UEFI_BOCHS_BDF.1,
        func: VTX_UEFI_BOCHS_BDF.2,
        vendor_id: VTX_UEFI_BOCHS_VENDOR_ID,
        device_id: VTX_UEFI_BOCHS_DEVICE_ID,
        command: 0x0007, // I/O + Memory + Bus Master
        status: 0x0000,
        class_rev: VTX_UEFI_BOCHS_CLASS_REV,
        header_type: 0x00,
        subsystem_vendor_id: 0x1AF4,
        subsystem_id: 0x1100,
        irq_line: 0,
        irq_pin: 0,
        bars: [lfb_bar0 & !0xF, 0, 0, 0, 0, 0],
        bar_sizes: [lfb_size, 0, 0, 0, 0, 0],
        bar_flags: [0x8, 0, 0, 0, 0, 0], // 32-bit prefetchable LFB
        bar_sizing_mask: 0,
        has_msi: false,
        msi_ctrl: 0,
        msi_addr_lo: 0,
        msi_addr_hi: 0,
        msi_data: 0,
        has_msix: false,
        msix_ctrl: 0,
        msix_table_off: 0,
        msix_pba_off: 0,
    }
}

/// Summary of one zero-allocation streaming Bochs GOP Linear Framebuffer scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxGopFrameDigest {
    pub width: u16,
    pub height: u16,
    pub bpp: u16,
    pub byte_len: usize,
    pub crc32: u32,
    pub non_zero_pixels: u32,
}

/// Snapshot of Bochs VBE DISPI register state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxBochsGopState {
    pub index: u16,
    pub xres: u16,
    pub yres: u16,
    pub bpp: u16,
    pub enable: u16,
    pub virt_width: u16,
    pub virt_height: u16,
    pub x_offset: u16,
    pub y_offset: u16,
}

/// Zero-allocation Bochs VBE GOP controller reusing [`BochsVbe`] (`0x01CE`/`0x01CF`).
#[derive(Clone, Debug)]
pub struct VtxBochsGop {
    vbe: BochsVbe,
    index: u16,
    lfb_gpa: u64,
    lfb_size: usize,
    reg_writes: u64,
}

impl Default for VtxBochsGop {
    fn default() -> Self {
        Self::new(VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE)
    }
}

impl VtxBochsGop {
    /// Creates a Bochs VBE GOP display backed by linear framebuffer `[lfb_gpa, lfb_gpa + lfb_size)`.
    pub const fn new(lfb_gpa: u64, lfb_size: usize) -> Self {
        Self {
            vbe: BochsVbe::new(),
            index: 0,
            lfb_gpa,
            lfb_size,
            reg_writes: 0,
        }
    }

    /// Writes the VBE DISPI index port (`0x01CE`, zero allocations).
    #[inline]
    pub fn write_index(&mut self, idx: u16) {
        self.index = idx;
        self.vbe.write_index(idx);
    }

    /// Reads the VBE DISPI data port (`0x01CF`, zero allocations).
    #[inline]
    pub fn read_data(&self) -> u16 {
        if self.index == 0xA {
            (self.lfb_size >> 16) as u16
        } else {
            self.vbe.read_data()
        }
    }

    /// Writes the VBE DISPI data port (`0x01CF`, zero allocations).
    #[inline]
    pub fn write_data(&mut self, val: u16) {
        self.reg_writes = self.reg_writes.saturating_add(1);
        self.vbe.write_data(val);
    }

    /// Returns `true` when VBE linear framebuffer mode (`ENABLE | LFB_ENABLED`) is active at 32 bpp.
    pub const fn is_lfb_enabled(&self) -> bool {
        (self.vbe.enable & VBE_ENABLE_LFB) == VBE_ENABLE_LFB && self.vbe.bpp == 32
    }

    /// Returns the configured Linear Framebuffer GPA.
    pub const fn lfb_gpa(&self) -> u64 {
        self.lfb_gpa
    }

    /// Returns the configured Linear Framebuffer aperture size in bytes.
    pub const fn lfb_size(&self) -> usize {
        self.lfb_size
    }

    /// Returns the total VBE data register writes performed.
    pub const fn reg_writes(&self) -> u64 {
        self.reg_writes
    }

    /// Captures the exact VBE register state for `CRNVTXU1` snapshots.
    pub const fn state(&self) -> VtxBochsGopState {
        VtxBochsGopState {
            index: self.index,
            xres: self.vbe.xres,
            yres: self.vbe.yres,
            bpp: self.vbe.bpp,
            enable: self.vbe.enable,
            virt_width: self.vbe.virt_width,
            virt_height: self.vbe.virt_height,
            x_offset: self.vbe.x_offset,
            y_offset: self.vbe.y_offset,
        }
    }

    /// Restores exact VBE register state from a `CRNVTXU1` snapshot.
    pub fn restore_state(&mut self, st: VtxBochsGopState) {
        self.write_index(VBE_REG_XRES);
        self.write_data(st.xres);
        self.write_index(VBE_REG_YRES);
        self.write_data(st.yres);
        self.write_index(VBE_REG_BPP);
        self.write_data(st.bpp);
        self.write_index(0x6);
        self.write_data(st.virt_width);
        self.write_index(0x7);
        self.write_data(st.virt_height);
        self.write_index(0x8);
        self.write_data(st.x_offset);
        self.write_index(0x9);
        self.write_data(st.y_offset);
        self.write_index(VBE_REG_ENABLE);
        self.write_data(st.enable);
        self.write_index(st.index);
    }

    /// Computes a streaming IEEE CRC32 and non-zero pixel count over the active LFB frame with
    /// **zero heap allocations**.
    pub fn scan_lfb_digest<R>(&self, mut read_gpa: R) -> Option<VtxGopFrameDigest>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if !self.is_lfb_enabled() {
            return None;
        }
        let pixels = usize::from(self.vbe.xres).checked_mul(usize::from(self.vbe.yres))?;
        let byte_len = pixels.checked_mul(4)?;
        if byte_len == 0 || byte_len > self.lfb_size {
            return None;
        }
        let mut buf = [0u8; 4096];
        let mut crc: u32 = 0xFFFF_FFFF;
        let mut non_zero_pixels = 0u32;
        let mut done = 0usize;
        while done < byte_len {
            let take = (byte_len - done).min(buf.len());
            if !read_gpa(self.lfb_gpa + (done as u64), &mut buf[..take]) {
                return None;
            }
            crc = crc32_ieee_update(crc, &buf[..take]);
            let (chunks, _) = buf[..take].as_chunks::<4>();
            for px in chunks {
                if u32::from_le_bytes(*px) != 0 {
                    non_zero_pixels = non_zero_pixels.saturating_add(1);
                }
            }
            done += take;
        }
        Some(VtxGopFrameDigest {
            width: self.vbe.xres,
            height: self.vbe.yres,
            bpp: self.vbe.bpp,
            byte_len,
            crc32: !crc,
            non_zero_pixels,
        })
    }
}

#[inline]
fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

// ============================================================================
// Virtual PCIe NVMe (`00:02.0`, `01:08:02`, BAR0 `0xD002_0000`, PCI MSI)
// ============================================================================

/// Creates the PCIe ECAM function descriptor for Virtual NVMe at `00:02.0` (`01:08:02`, MSI +
/// MSI-X capable, 16 KiB BAR0 at `bar0_gpa`).
pub const fn nvme_pci_function(bar0_gpa: u32) -> VtxPciFunction {
    VtxPciFunction {
        bus: VTX_UEFI_NVME_BDF.0,
        dev: VTX_UEFI_NVME_BDF.1,
        func: VTX_UEFI_NVME_BDF.2,
        vendor_id: VTX_UEFI_NVME_VENDOR_ID,
        device_id: VTX_UEFI_NVME_DEVICE_ID,
        command: 0x0006, // Memory Space + Bus Master
        status: 0x0010,  // Capabilities List present
        class_rev: VTX_UEFI_NVME_CLASS_REV,
        header_type: 0x00,
        subsystem_vendor_id: VTX_UEFI_NVME_VENDOR_ID,
        subsystem_id: 0x0010,
        irq_line: 11,
        irq_pin: 1,
        bars: [bar0_gpa & !0xF, 0, 0, 0, 0, 0],
        bar_sizes: [VTX_UEFI_NVME_BAR0_SIZE as u32, 0, 0, 0, 0, 0],
        bar_flags: [0x0, 0, 0, 0, 0, 0],
        bar_sizing_mask: 0,
        has_msi: true,
        msi_ctrl: 1 << 7, // 64-bit address capable
        msi_addr_lo: 0,
        msi_addr_hi: 0,
        msi_data: 0,
        has_msix: true,
        msix_ctrl: 3, // 4 MSI-X vectors
        msix_table_off: 0x0000_2000,
        msix_pba_off: 0x0000_3000,
    }
}

/// Deterministic in-memory NVMe namespace backing implementing [`NvmeBackend`] with zero-alloc
/// steady-state reads and writes.
#[derive(Clone, Debug)]
pub struct VtxNvmeRamDisk {
    sectors: u64,
    data: Vec<u8>,
    reads: u64,
    writes: u64,
}

impl VtxNvmeRamDisk {
    /// Creates a deterministic UEFI probe NVMe disk pre-populated with:
    /// - LBA 1: valid GPT header signature (`"EFI PART"`),
    /// - LBA 2: UEFI boot payload sector (prefixed with [`VTX_UEFI_BOOT_SECTOR_MAGIC`]),
    /// - LBA 4: UEFI CoW clone payload sector (prefixed with [`VTX_UEFI_CLONE_SECTOR_MAGIC`]).
    pub fn new_uefi_probe_disk() -> Self {
        let sectors = VTX_UEFI_NVME_DISK_SECTORS;
        let mut data = vec![0u8; (sectors * NVME_SECTOR_BYTES) as usize];
        // LBA 1: GPT signature
        let lba1 = NVME_SECTOR_BYTES as usize;
        data[lba1..lba1 + 8].copy_from_slice(b"EFI PART");
        data[lba1 + 8..lba1 + 12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        data[lba1 + 56..lba1 + 72].copy_from_slice(&[
            0x43, 0x52, 0x41, 0x4E, 0x55, 0x45, 0x46, 0x49, 0x16, 0x00, 0x20, 0x26, 0xAA, 0xBB,
            0xCC, 0xDD,
        ]);
        // LBA 2: Deterministic Boot Sector payload
        let lba2 = (VTX_UEFI_BOOT_LBA * NVME_SECTOR_BYTES) as usize;
        fill_deterministic_sector(
            &mut data[lba2..lba2 + 512],
            VTX_UEFI_BOOT_SECTOR_MAGIC,
            0x2A,
        );
        // LBA 4: Deterministic Clone Sector payload
        let lba4 = (VTX_UEFI_CLONE_LBA * NVME_SECTOR_BYTES) as usize;
        fill_deterministic_sector(
            &mut data[lba4..lba4 + 512],
            VTX_UEFI_CLONE_SECTOR_MAGIC,
            0x6D,
        );
        Self {
            sectors,
            data,
            reads: 0,
            writes: 0,
        }
    }

    /// Returns the expected IEEE CRC32 of sector `lba`.
    pub fn sector_crc32(&self, lba: u64) -> Option<u32> {
        let start = (lba.checked_mul(NVME_SECTOR_BYTES)?) as usize;
        let slice = self.data.get(start..start + NVME_SECTOR_BYTES as usize)?;
        Some(crc32_ieee(slice))
    }

    /// Returns the raw LBA 1 GPT slice for stable NVMe namespace identity derivation.
    pub fn gpt_lba1(&self) -> &[u8] {
        let start = NVME_SECTOR_BYTES as usize;
        &self.data[start..start + NVME_SECTOR_BYTES as usize]
    }

    /// Returns total sector read calls serviced.
    pub const fn reads(&self) -> u64 {
        self.reads
    }

    /// Returns total sector write calls serviced.
    pub const fn writes(&self) -> u64 {
        self.writes
    }
}

fn fill_deterministic_sector(dst: &mut [u8], magic: u64, seed: u8) {
    dst[..8].copy_from_slice(&magic.to_le_bytes());
    let mut state = magic ^ (u64::from(seed) * 0x0101_0101_0101_0101);
    for byte in &mut dst[8..] {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *byte = (state >> 56) as u8;
    }
}

impl NvmeBackend for VtxNvmeRamDisk {
    fn total_sectors(&self) -> u64 {
        self.sectors
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        let Some(off) = lba.checked_mul(NVME_SECTOR_BYTES) else {
            return false;
        };
        let Some(start) = usize::try_from(off).ok() else {
            return false;
        };
        let Some(end) = start.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = self.data.get(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        self.reads = self.reads.saturating_add(1);
        true
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        let Some(off) = lba.checked_mul(NVME_SECTOR_BYTES) else {
            return false;
        };
        let Some(start) = usize::try_from(off).ok() else {
            return false;
        };
        let Some(end) = start.checked_add(src.len()) else {
            return false;
        };
        let Some(dst) = self.data.get_mut(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        self.writes = self.writes.saturating_add(1);
        true
    }
}

/// Virtual PCIe NVMe 1.4 wrapper around [`VirtualNvme`] with PCI MSI completion tracking.
#[derive(Clone, Debug)]
pub struct VtxPcieNvme {
    nvme: VirtualNvme,
    bar0_gpa: u64,
    bar0_size: u64,
    last_cqe_posts: u64,
    msi_deliveries: u64,
    mmio_accesses: u64,
}

impl VtxPcieNvme {
    /// Creates a Virtual PCIe NVMe controller for `disk` mapped at `bar0_gpa`.
    pub fn new_for_disk(disk: &VtxNvmeRamDisk, bar0_gpa: u64) -> Self {
        let spec = NvmeNamespaceSpec::from_backing_and_gpt(
            disk.total_sectors(),
            b"cranos-vtx-uefi-nvme0",
            Some(disk.gpt_lba1()),
        );
        Self {
            nvme: VirtualNvme::new_namespace_specs(vec![spec]),
            bar0_gpa,
            bar0_size: VTX_UEFI_NVME_BAR0_SIZE,
            last_cqe_posts: 0,
            msi_deliveries: 0,
            mmio_accesses: 0,
        }
    }

    /// Returns `true` when `gpa` falls inside this NVMe BAR0 MMIO aperture.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.bar0_gpa && gpa < self.bar0_gpa.saturating_add(self.bar0_size)
    }

    /// Returns the BAR0 base GPA.
    pub const fn bar0_gpa(&self) -> u64 {
        self.bar0_gpa
    }

    /// Returns total MSI completion deliveries emitted.
    pub const fn msi_deliveries(&self) -> u64 {
        self.msi_deliveries
    }

    /// Returns total NVMe MMIO accesses processed.
    pub const fn mmio_accesses(&self) -> u64 {
        self.mmio_accesses
    }

    /// Returns total interrupting CQE posts recorded by the underlying [`VirtualNvme`].
    pub const fn interrupting_cqe_posts(&self) -> u64 {
        self.nvme.interrupting_cqe_posts()
    }

    /// Performs a 32-bit NVMe BAR0 MMIO read at `gpa` (zero allocations).
    #[inline]
    pub fn mmio_read32(&mut self, gpa: u64) -> u32 {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let Some(off) = gpa.checked_sub(self.bar0_gpa) else {
            return 0;
        };
        if off >= self.bar0_size {
            return 0;
        }
        self.nvme.read32(off)
    }

    /// Performs a 32-bit NVMe BAR0 MMIO write at `gpa`, returning `Some(PciMsiTarget)` whenever a
    /// new completion CQE triggers PCI MSI delivery according to `pci_func`.
    pub fn mmio_write32<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        gpa: u64,
        val: u32,
        mem: &mut M,
        backend: &mut B,
        pci_func: Option<&VtxPciFunction>,
    ) -> Option<PciMsiTarget> {
        self.mmio_accesses = self.mmio_accesses.saturating_add(1);
        let off = gpa.checked_sub(self.bar0_gpa)?;
        if off >= self.bar0_size {
            return None;
        }
        self.nvme.write32(off, val, mem, backend);
        let posts = self.nvme.interrupting_cqe_posts();
        if posts > self.last_cqe_posts {
            self.last_cqe_posts = posts;
            if self.nvme.irq_asserted()
                && let Some(target) = pci_func.and_then(VtxPciFunction::msi_target)
            {
                self.msi_deliveries = self.msi_deliveries.saturating_add(1);
                return Some(target);
            }
        }
        None
    }

    /// Encodes the underlying NVMe controller state for `CRNVTXU1` snapshotting.
    pub fn encode_nvme_state(&self) -> Vec<u8> {
        self.nvme.encode_snapshot()
    }

    /// Restores the NVMe controller from a `CRNVTXU1` snapshot payload.
    pub fn restore_nvme_state(
        &mut self,
        bytes: &[u8],
        last_cqe_posts: u64,
        msi_deliveries: u64,
    ) -> Result<(), &'static str> {
        self.nvme = VirtualNvme::decode_snapshot(bytes)?;
        self.last_cqe_posts = last_cqe_posts;
        self.msi_deliveries = msi_deliveries;
        Ok(())
    }
}

// ============================================================================
// Cohesive Intel VT-x UEFI Platform & `CRNVTXU1` Authenticated Snapshot
// ============================================================================

/// Complete pure-safe Intel VT-x UEFI platform bridging `fw_cfg`, CMOS/RTC, ACPI PM Timer,
/// PCIe ECAM (`00:00.0` Host Bridge, `00:02.0` NVMe, `00:03.0` Bochs GOP), Virtual LAPIC, and
/// Virtual IOAPIC.
#[derive(Clone, Debug)]
pub struct VtxUefiPlatform {
    /// PCIe ECAM configuration window (`0xB000_0000`).
    pub ecam: VtxPciEcam,
    /// Virtual Local APIC (`0xFEE0_0000`).
    pub lapic: VtxVirtualLapic,
    /// Virtual IOAPIC (`0xFEC0_0000`).
    pub ioapic: VtxVirtualIoapic,
    /// Zero-alloc QEMU-compatible `fw_cfg` (`0x510`..`0x51B`).
    pub fw_cfg: VtxFwCfg,
    /// CMOS/RTC (`0x70`/`0x71`).
    pub cmos: VtxCmosRtc,
    /// ACPI PM Timer (`0x600`..`0x60F`, `0x608` 3.579545 MHz).
    pub pm_timer: VtxAcpiPmTimer,
    /// Bochs VBE GOP display (`0x01CE`/`0x01CF`, LFB `0xC000_0000`).
    pub gop: VtxBochsGop,
    /// Virtual PCIe NVMe 1.4 controller (`00:02.0`, BAR0 `0xD002_0000`).
    pub nvme: VtxPcieNvme,
    /// Deterministic NVMe backing disk.
    pub disk: VtxNvmeRamDisk,
}

impl VtxUefiPlatform {
    /// Builds a complete UEFI platform for `ram_bytes` guest RAM anchored at `start_ns` and `utc`.
    pub fn new(ram_bytes: usize, start_ns: u64, utc: RtcUtc) -> Self {
        let mut ecam = VtxPciEcam::new_default();
        let _ = ecam.register_function(nvme_pci_function(VTX_UEFI_NVME_BAR0_GPA as u32));
        let _ = ecam.register_function(bochs_gop_pci_function(
            VTX_UEFI_BOCHS_LFB_GPA as u32,
            VTX_UEFI_BOCHS_LFB_SIZE as u32,
        ));
        let disk = VtxNvmeRamDisk::new_uefi_probe_disk();
        let nvme = VtxPcieNvme::new_for_disk(&disk, VTX_UEFI_NVME_BAR0_GPA);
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
        }
    }

    /// Handles a guest I/O port read (`IN`), performing **zero heap allocations**.
    pub fn pio_in(&mut self, port: u16, width: u8, now_ns: u64) -> u32 {
        match port {
            FW_CFG_DATA_PORT => u32::from(self.fw_cfg.read_data_byte()),
            FW_CFG_DMA_HI_PORT | FW_CFG_DMA_LO_PORT => self.fw_cfg.read_dma_sig(port),
            VTX_CMOS_DATA_PORT => u32::from(self.cmos.read_data()),
            VBE_DISPI_DATA_PORT => u32::from(self.gop.read_data()),
            p if VtxAcpiPmTimer::contains_port(p) => self.pm_timer.read_port(p, now_ns),
            _ => match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            },
        }
    }

    /// Handles a guest I/O port write (`OUT`), executing `fw_cfg` DMA with **zero heap
    /// allocations** when port `0x518` is written.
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
            VTX_CMOS_INDEX_PORT => self.cmos.write_index(val as u8),
            VTX_CMOS_DATA_PORT => self.cmos.write_data(val as u8),
            VBE_DISPI_INDEX_PORT => self.gop.write_index(val as u16),
            VBE_DISPI_DATA_PORT => self.gop.write_data(val as u16),
            p if VtxAcpiPmTimer::contains_port(p) => self.pm_timer.write_port(p, val),
            _ => {}
        }
    }

    /// Handles an MMIO read across PCIe ECAM, NVMe BAR0, LAPIC, and IOAPIC (zero allocations).
    pub fn mmio_read(&mut self, gpa: u64, width: u8) -> Option<u32> {
        if self.ecam.contains_gpa(gpa) {
            return Some(self.ecam.mmio_read(gpa - self.ecam.base_gpa(), width));
        }
        if self.nvme.contains_gpa(gpa) {
            return Some(self.nvme.mmio_read32(gpa));
        }
        if VtxVirtualLapic::contains_gpa(gpa) {
            return Some(self.lapic.mmio_read(gpa - VTX_LAPIC_MMIO_BASE));
        }
        if VtxVirtualIoapic::contains_gpa(gpa) {
            return Some(
                self.ioapic
                    .mmio_read(gpa - crate::vtx_pci_smp_linux::VTX_IOAPIC_MMIO_BASE),
            );
        }
        None
    }

    /// Handles an MMIO write across PCIe ECAM, NVMe BAR0, LAPIC, and IOAPIC, returning
    /// `Some(PciMsiTarget)` whenever NVMe posts an interrupting completion targeting PCI MSI.
    pub fn mmio_write<M: NvmeGuestMem>(
        &mut self,
        gpa: u64,
        width: u8,
        val: u32,
        mem: &mut M,
    ) -> Option<Option<PciMsiTarget>> {
        if self.ecam.contains_gpa(gpa) {
            self.ecam.mmio_write(gpa - self.ecam.base_gpa(), width, val);
            return Some(None);
        }
        if self.nvme.contains_gpa(gpa) {
            let pci_fn = self.ecam.find_func(
                VTX_UEFI_NVME_BDF.0,
                VTX_UEFI_NVME_BDF.1,
                VTX_UEFI_NVME_BDF.2,
            );
            let msi = self
                .nvme
                .mmio_write32(gpa, val, mem, &mut self.disk, pci_fn);
            if let Some(target) = msi {
                self.lapic.latch_vector(target.vector);
            }
            return Some(msi);
        }
        if VtxVirtualLapic::contains_gpa(gpa) {
            let _ = self.lapic.mmio_write(gpa - VTX_LAPIC_MMIO_BASE, val);
            return Some(None);
        }
        if VtxVirtualIoapic::contains_gpa(gpa) {
            self.ioapic
                .mmio_write(gpa - crate::vtx_pci_smp_linux::VTX_IOAPIC_MMIO_BASE, val);
            return Some(None);
        }
        None
    }

    /// Captures a `CRNVTXU1` snapshot combining CPU/VMCS state and every UEFI platform device.
    pub fn capture_uefi_snapshot(
        &self,
        vcpu: VtxGuestSnapshot,
        gop_frame1_crc: u32,
        nvme_boot_sector_crc: u32,
    ) -> VtxUefiSnapshot {
        let nvme_fn = self.ecam.find_func(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
        );
        VtxUefiSnapshot {
            vcpu_blob: vcpu.encode(),
            nvme_blob: self.nvme.encode_nvme_state(),
            fw_cfg_selector: self.fw_cfg.selector(),
            fw_cfg_offset: self.fw_cfg.offset() as u64,
            fw_cfg_dma_hi: self.fw_cfg.dma_addr_hi(),
            cmos_index: self.cmos.index(),
            cmos_binary: self.cmos.is_binary(),
            gop_state: self.gop.state(),
            nvme_msi_ctrl: nvme_fn.map_or(0, |f| f.msi_ctrl),
            nvme_msi_addr_lo: nvme_fn.map_or(0, |f| f.msi_addr_lo),
            nvme_msi_addr_hi: nvme_fn.map_or(0, |f| f.msi_addr_hi),
            nvme_msi_data: nvme_fn.map_or(0, |f| f.msi_data),
            nvme_last_cqe_posts: self.nvme.last_cqe_posts,
            nvme_msi_deliveries: self.nvme.msi_deliveries,
            lapic_svr: self.lapic.mmio_read(0x0F0),
            lapic_tpr: self.lapic.mmio_read(0x080),
            gop_frame1_crc,
            nvme_boot_sector_crc,
        }
    }

    /// Restores every UEFI device register and NVMe controller state from a verified `CRNVTXU1`
    /// snapshot so a forked CoW clone can immediately resume in 64-bit UEFI Long Mode.
    pub fn restore_uefi_snapshot(&mut self, snap: &VtxUefiSnapshot) -> Result<(), &'static str> {
        self.fw_cfg.restore_cursor(
            snap.fw_cfg_selector,
            snap.fw_cfg_offset as usize,
            snap.fw_cfg_dma_hi,
        );
        self.cmos.restore_state(snap.cmos_index, snap.cmos_binary);
        self.gop.restore_state(snap.gop_state);
        self.nvme.restore_nvme_state(
            &snap.nvme_blob,
            snap.nvme_last_cqe_posts,
            snap.nvme_msi_deliveries,
        )?;
        // Restore PCIe NVMe MSI capability programming via ECAM writes.
        let msi_base = VtxPciEcam::ecam_offset(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
            crate::vtx_pci_smp_linux::VTX_PCI_MSI_CAP_OFF as u16,
        );
        self.ecam.mmio_write(msi_base + 4, 4, snap.nvme_msi_addr_lo);
        self.ecam.mmio_write(msi_base + 8, 4, snap.nvme_msi_addr_hi);
        self.ecam
            .mmio_write(msi_base + 12, 4, u32::from(snap.nvme_msi_data));
        self.ecam
            .mmio_write(msi_base, 4, u32::from(snap.nvme_msi_ctrl) << 16);
        let _ = self.lapic.mmio_write(0x0F0, snap.lapic_svr);
        let _ = self.lapic.mmio_write(0x080, snap.lapic_tpr);
        Ok(())
    }
}

/// Errors returned when decoding or verifying a `CRNVTXU1` UEFI snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxUefiSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    TruncatedBody,
    InvalidVcpuSnapshot,
    InvalidNvmeSnapshot,
}

/// Complete CRC32-authenticated `CRNVTXU1` Intel VT-x UEFI checkpoint snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxUefiSnapshot {
    pub vcpu_blob: Vec<u8>,
    pub nvme_blob: Vec<u8>,
    pub fw_cfg_selector: u16,
    pub fw_cfg_offset: u64,
    pub fw_cfg_dma_hi: u32,
    pub cmos_index: u8,
    pub cmos_binary: bool,
    pub gop_state: VtxBochsGopState,
    pub nvme_msi_ctrl: u16,
    pub nvme_msi_addr_lo: u32,
    pub nvme_msi_addr_hi: u32,
    pub nvme_msi_data: u16,
    pub nvme_last_cqe_posts: u64,
    pub nvme_msi_deliveries: u64,
    pub lapic_svr: u32,
    pub lapic_tpr: u32,
    pub gop_frame1_crc: u32,
    pub nvme_boot_sector_crc: u32,
}

impl VtxUefiSnapshot {
    /// Serializes this snapshot into the CRC32-authenticated `CRNVTXU1` wire format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.vcpu_blob.len() + self.nvme_blob.len());
        out.extend_from_slice(&VTX_UEFI_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_UEFI_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.fw_cfg_selector.to_le_bytes());
        out.push(self.cmos_index);
        out.push(u8::from(self.cmos_binary));
        out.extend_from_slice(&self.fw_cfg_offset.to_le_bytes());
        out.extend_from_slice(&self.fw_cfg_dma_hi.to_le_bytes());
        out.extend_from_slice(&self.gop_state.index.to_le_bytes());
        out.extend_from_slice(&self.gop_state.xres.to_le_bytes());
        out.extend_from_slice(&self.gop_state.yres.to_le_bytes());
        out.extend_from_slice(&self.gop_state.bpp.to_le_bytes());
        out.extend_from_slice(&self.gop_state.enable.to_le_bytes());
        out.extend_from_slice(&self.gop_state.virt_width.to_le_bytes());
        out.extend_from_slice(&self.gop_state.virt_height.to_le_bytes());
        out.extend_from_slice(&self.gop_state.x_offset.to_le_bytes());
        out.extend_from_slice(&self.gop_state.y_offset.to_le_bytes());
        out.extend_from_slice(&self.nvme_msi_ctrl.to_le_bytes());
        out.extend_from_slice(&self.nvme_msi_addr_lo.to_le_bytes());
        out.extend_from_slice(&self.nvme_msi_addr_hi.to_le_bytes());
        out.extend_from_slice(&self.nvme_msi_data.to_le_bytes());
        out.extend_from_slice(&self.nvme_last_cqe_posts.to_le_bytes());
        out.extend_from_slice(&self.nvme_msi_deliveries.to_le_bytes());
        out.extend_from_slice(&self.lapic_svr.to_le_bytes());
        out.extend_from_slice(&self.lapic_tpr.to_le_bytes());
        out.extend_from_slice(&self.gop_frame1_crc.to_le_bytes());
        out.extend_from_slice(&self.nvme_boot_sector_crc.to_le_bytes());
        out.extend_from_slice(&(self.vcpu_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.nvme_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.vcpu_blob);
        out.extend_from_slice(&self.nvme_blob);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and validates a `CRNVTXU1` snapshot, verifying IEEE CRC32, embedded `CRNVTXS1`
    /// vCPU state, and embedded `VirtualNvme` controller state fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxUefiSnapshotError> {
        const FIXED_HDR: usize = 8 + 4 + 2 + 1 + 1 + 8 + 4 + 18 + 12 + 16 + 16 + 8;
        if bytes.len() < FIXED_HDR + 4 {
            return Err(VtxUefiSnapshotError::TooShort);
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
            return Err(VtxUefiSnapshotError::CrcMismatch { expected, actual });
        }
        if body[0..8] != VTX_UEFI_SNAPSHOT_MAGIC {
            return Err(VtxUefiSnapshotError::BadMagic);
        }
        let version = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
        if version != VTX_UEFI_SNAPSHOT_VERSION {
            return Err(VtxUefiSnapshotError::UnsupportedVersion(version));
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
        let nvme_msi_ctrl = rd_u16(&mut cur);
        let nvme_msi_addr_lo = rd_u32(&mut cur);
        let nvme_msi_addr_hi = rd_u32(&mut cur);
        let nvme_msi_data = rd_u16(&mut cur);
        let nvme_last_cqe_posts = rd_u64(&mut cur);
        let nvme_msi_deliveries = rd_u64(&mut cur);
        let lapic_svr = rd_u32(&mut cur);
        let lapic_tpr = rd_u32(&mut cur);
        let gop_frame1_crc = rd_u32(&mut cur);
        let nvme_boot_sector_crc = rd_u32(&mut cur);
        let vcpu_len = rd_u32(&mut cur) as usize;
        let nvme_len = rd_u32(&mut cur) as usize;

        if cur
            .checked_add(vcpu_len)
            .and_then(|n| n.checked_add(nvme_len))
            != Some(body.len())
        {
            return Err(VtxUefiSnapshotError::TruncatedBody);
        }
        let vcpu_blob = body[cur..cur + vcpu_len].to_vec();
        cur += vcpu_len;
        let nvme_blob = body[cur..cur + nvme_len].to_vec();

        // Fail-closed validation of nested vCPU and NVMe snapshots.
        if VtxGuestSnapshot::decode(&vcpu_blob).is_err() {
            return Err(VtxUefiSnapshotError::InvalidVcpuSnapshot);
        }
        if VirtualNvme::decode_snapshot(&nvme_blob).is_err() {
            return Err(VtxUefiSnapshotError::InvalidNvmeSnapshot);
        }

        Ok(Self {
            vcpu_blob,
            nvme_blob,
            fw_cfg_selector,
            fw_cfg_offset,
            fw_cfg_dma_hi,
            cmos_index,
            cmos_binary,
            gop_state,
            nvme_msi_ctrl,
            nvme_msi_addr_lo,
            nvme_msi_addr_hi,
            nvme_msi_data,
            nvme_last_cqe_posts,
            nvme_msi_deliveries,
            lapic_svr,
            lapic_tpr,
            gop_frame1_crc,
            nvme_boot_sector_crc,
        })
    }

    /// Decodes the embedded `CRNVTXS1` guest CPU/VMCS snapshot.
    pub fn decode_vcpu(&self) -> Result<VtxGuestSnapshot, VtxUefiSnapshotError> {
        VtxGuestSnapshot::decode(&self.vcpu_blob)
            .map_err(|_| VtxUefiSnapshotError::InvalidVcpuSnapshot)
    }
}

// ============================================================================
// Self-Contained 16->32->64-Bit UEFI Reset-Vector Firmware ROM (`0xFFFF_0000`)
// ============================================================================

/// Parsed guest RAM mailbox produced by the UEFI Stage 16->32->64-bit probe firmware.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxUefiMailbox {
    pub stage32_marker: u32,
    pub stage64_marker: u32,
    pub fw_cfg_sig: u32,
    pub fw_cfg_dma_hi_sig: u32,
    pub fw_cfg_dma_lo_sig: u32,
    pub fw_cfg_dma_status: u32,
    pub cmos_packed: u32,
    pub pm_timer_t0: u32,
    pub pm_timer_t1: u32,
    pub nvme_pci_id: u32,
    pub nvme_pci_class: u32,
    pub nvme_bar0: u32,
    pub bochs_pci_id: u32,
    pub bochs_bar0: u32,
    pub nvme_vs: u32,
    pub nvme_csts: u32,
    pub nvme_msi_count: u64,
    pub nvme_lba2_magic: u64,
    pub clone_tag: u64,
    pub vbe_id: u32,
    pub fw_cfg_e820_len: u64,
    pub nvme_lba4_magic: u64,
}

impl VtxUefiMailbox {
    /// Decodes the 128-byte UEFI probe mailbox slice read from [`VTX_UEFI_MAILBOX_GPA`].
    pub fn decode(buf: &[u8; 128]) -> Self {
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
        Self {
            stage32_marker: u32_at(0x00),
            stage64_marker: u32_at(0x04),
            fw_cfg_sig: u32_at(0x08),
            fw_cfg_dma_hi_sig: u32_at(0x0C),
            fw_cfg_dma_lo_sig: u32_at(0x10),
            fw_cfg_dma_status: u32_at(0x14),
            cmos_packed: u32_at(0x18),
            pm_timer_t0: u32_at(0x1C),
            pm_timer_t1: u32_at(0x20),
            nvme_pci_id: u32_at(0x24),
            nvme_pci_class: u32_at(0x28),
            nvme_bar0: u32_at(0x2C),
            bochs_pci_id: u32_at(0x30),
            bochs_bar0: u32_at(0x34),
            nvme_vs: u32_at(0x38),
            nvme_csts: u32_at(0x3C),
            nvme_msi_count: u64_at(0x40),
            nvme_lba2_magic: u64_at(0x48),
            clone_tag: u64_at(0x50),
            vbe_id: u32_at(0x58),
            fw_cfg_e820_len: u64_at(0x60),
            nvme_lba4_magic: u64_at(0x68),
        }
    }
}

/// Summary metrics and pass/fail verdict for `POST /vm/vtx_uefi_ovmf_probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxUefiProbeSummary {
    pub reset_cs_base: u64,
    pub reset_rip: u64,
    pub unrestricted_guest: bool,
    pub transitioned_16_to_32_to_64: bool,
    pub fw_cfg_verified: bool,
    pub cmos_rtc_verified: bool,
    pub pm_timer_monotonic: bool,
    pub pcie_nvme_probed: bool,
    pub nvme_msi_delivered: bool,
    pub nvme_msi_count_base: u64,
    pub nvme_msi_count_clone: u64,
    pub nvme_sector_crc_ok: bool,
    pub nvme_clone_sector_crc_ok: bool,
    pub bochs_gop_enabled: bool,
    pub gop_frame1_crc: u32,
    pub gop_frame2_crc: u32,
    pub base_frame1_preserved: bool,
    pub snapshot_bytes: usize,
    pub snapshot_crc_ok: bool,
    pub uefi_cow_fork_us: u64,
    pub clone_cow_4k_pages: usize,
    pub clone_isolated: bool,
    pub arena_bytes_after: usize,
}

impl VtxUefiProbeSummary {
    /// Returns `true` iff every Intel VT-x Phase 16 UEFI, NVMe, GOP, and CoW invariant passed.
    pub const fn all_passed(&self) -> bool {
        self.reset_cs_base == VTX_UEFI_RESET_CS_BASE
            && self.reset_rip == VTX_UEFI_RESET_RIP
            && self.unrestricted_guest
            && self.transitioned_16_to_32_to_64
            && self.fw_cfg_verified
            && self.cmos_rtc_verified
            && self.pm_timer_monotonic
            && self.pcie_nvme_probed
            && self.nvme_msi_delivered
            && self.nvme_msi_count_base >= 4
            && self.nvme_msi_count_clone > self.nvme_msi_count_base
            && self.nvme_sector_crc_ok
            && self.nvme_clone_sector_crc_ok
            && self.bochs_gop_enabled
            && self.gop_frame1_crc != 0
            && self.gop_frame2_crc != 0
            && self.gop_frame1_crc != self.gop_frame2_crc
            && self.base_frame1_preserved
            && self.snapshot_bytes > 0
            && self.snapshot_crc_ok
            && self.uefi_cow_fork_us < 1000
            && self.clone_cow_4k_pages > 0
            && self.clone_isolated
            && self.arena_bytes_after == 0
    }
}

/// Builds the 64 KiB UEFI flash ROM image mapped at `0xFFFF_0000..=0xFFFF_FFFF` containing:
/// - True 16-bit x86 hardware reset vector (`0xFFFF_FFF0`),
/// - Stage 1 (16-bit Real Mode -> GDTR -> `CR0.PE=1` -> 32-bit far jump),
/// - Stage 2 (32-bit Protected Mode -> 4-level 4 GiB identity page tables -> PAE -> EFER.LME ->
///   `CR0.PG=1` -> 64-bit far jump),
/// - Stage 3 (64-bit UEFI Long Mode -> IDT + LAPIC SVR -> `fw_cfg` + DMA -> CMOS/RTC + ACPI PM
///   Timer -> PCIe ECAM NVMe + Bochs GOP -> NVMe Admin/I/O + MSI `0x52` + LBA 2 -> 1280x800x32
///   Bochs GOP Frame 1 -> checkpoint `VMCALL` -> post-fork CoW clone LBA 4 + MSI + Frame 2 ->
///   done `VMCALL`).
pub fn build_vtx_uefi_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; VTX_UEFI_ROM_SIZE];

    // 1. Hardware Reset Vector at 0xFFF0 (`0xFFFF_FFF0`): cli; cld; jmp near 0xF000
    let r = usize::from(ROM_OFF_RESET);
    rom[r] = 0xFA; // cli
    rom[r + 1] = 0xFC; // cld
    rom[r + 2] = 0xE9; // jmp near rel16
    let rel16 = ROM_OFF_STAGE16.wrapping_sub(ROM_OFF_RESET.wrapping_add(5));
    rom[r + 3..r + 5].copy_from_slice(&rel16.to_le_bytes());

    // 2. GDTR Pointer at 0xFE00 & 4-entry GDT at 0xFE10 (`0xFFFF_FE10`)
    let gdtr_off = usize::from(ROM_OFF_GDTR);
    let gdt_linear = (VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_GDT);
    rom[gdtr_off..gdtr_off + 2].copy_from_slice(&0x001Fu16.to_le_bytes());
    rom[gdtr_off + 2..gdtr_off + 6].copy_from_slice(&gdt_linear.to_le_bytes());

    let gdt_off = usize::from(ROM_OFF_GDT);
    let gdt_entries: [u64; 4] = [
        0x0000_0000_0000_0000, // 0x00: Null
        0x00CF_9B00_0000_FFFF, // 0x08: 32-bit flat code (D=1, L=0, G=1, Accessed=1 for RO ROM)
        0x00CF_9300_0000_FFFF, // 0x10: flat data (RW, Accessed=1 for RO ROM)
        0x00AF_9B00_0000_FFFF, // 0x18: 64-bit long-mode code (D=0, L=1, G=1, Accessed=1 for RO ROM)
    ];
    for (idx, desc) in gdt_entries.iter().enumerate() {
        let pos = gdt_off + idx * 8;
        rom[pos..pos + 8].copy_from_slice(&desc.to_le_bytes());
    }

    // 3. Stage 1 (16-bit Real Mode at 0xF000): o32 lgdt [cs:0xFE00]; CR0.PE=1; jmp 0x08:0xFFFF_F100
    let mut s1 = Vec::new();
    s1.extend_from_slice(&[0x66, 0x2E, 0x0F, 0x01, 0x16]);
    s1.extend_from_slice(&ROM_OFF_GDTR.to_le_bytes());
    s1.extend_from_slice(&[0x0F, 0x20, 0xC0]); // mov eax, cr0
    s1.extend_from_slice(&[0x66, 0x83, 0xC8, 0x01]); // or eax, 1
    s1.extend_from_slice(&[0x0F, 0x22, 0xC0]); // mov cr0, eax
    s1.extend_from_slice(&[0x66, 0xEA]); // jmp far ptr16:32
    let stage32_linear = (VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_STAGE32);
    s1.extend_from_slice(&stage32_linear.to_le_bytes());
    s1.extend_from_slice(&0x0008u16.to_le_bytes());
    assert!(s1.len() <= 0x100);
    let s1_off = usize::from(ROM_OFF_STAGE16);
    rom[s1_off..s1_off + s1.len()].copy_from_slice(&s1);

    // 4. Stage 2 (32-bit Protected Mode at 0xF100): segments, 4 GiB 2 MiB identity PT, PAE, EFER.LME, CR0.PG, jmp 0x18:0xFFFF_F200
    let mut s2 = Vec::new();
    s2.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]); // mov ax, 0x10
    s2.extend_from_slice(&[0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, 0x8E, 0xE0, 0x8E, 0xE8]); // ds/es/ss/fs/gs
    s2.push(0xBC); // mov esp, 0x0008_0000
    s2.extend_from_slice(&0x0008_0000u32.to_le_bytes());
    // mov dword ptr [VTX_UEFI_MAILBOX_GPA], VTX_UEFI_STAGE32_MARKER
    s2.extend_from_slice(&[0xC7, 0x05]);
    s2.extend_from_slice(&(VTX_UEFI_MAILBOX_GPA as u32).to_le_bytes());
    s2.extend_from_slice(&VTX_UEFI_STAGE32_MARKER.to_le_bytes());
    // Zero 0x20000..0x26000 (6 pages = 0x1800 dwords)
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    s2.push(0xB9);
    s2.extend_from_slice(&0x0000_1800u32.to_le_bytes());
    s2.extend_from_slice(&[0xF3, 0xAB]); // rep stosd
    // PML4[0] = 0x21023; PDPT[0..4] = 0x22023..0x25023 (Present | RW | Accessed)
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
    // Fill 2048 x 2 MiB identity PDEs (0..4 GiB) at 0x22000..0x25FFF (Present | RW | A | D | PS)
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_2000u32.to_le_bytes());
    s2.push(0xB8);
    s2.extend_from_slice(&0x0000_00E3u32.to_le_bytes());
    s2.push(0xB9);
    s2.extend_from_slice(&2048u32.to_le_bytes());
    let pd_loop = s2.len();
    s2.extend_from_slice(&[0x89, 0x07]); // mov [edi], eax
    s2.extend_from_slice(&[0xC7, 0x47, 0x04, 0x00, 0x00, 0x00, 0x00]); // mov dword [edi+4], 0
    s2.push(0x05);
    s2.extend_from_slice(&0x0020_0000u32.to_le_bytes()); // add eax, 2 MiB
    s2.extend_from_slice(&[0x83, 0xC7, 0x08]); // add edi, 8
    s2.push(0x49); // dec ecx
    let rel8 = (pd_loop as isize) - ((s2.len() + 2) as isize);
    s2.extend_from_slice(&[0x75, rel8 as i8 as u8]); // jnz pd_loop
    // CR4 |= PAE (0x20)
    s2.extend_from_slice(&[0x0F, 0x20, 0xE0, 0x83, 0xC8, 0x20, 0x0F, 0x22, 0xE0]);
    // CR3 = 0x20000
    s2.push(0xB8);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x22, 0xD8]);
    // IA32_EFER |= LME (0x100)
    s2.push(0xB9);
    s2.extend_from_slice(&0xC000_0080u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x32]); // rdmsr
    s2.extend_from_slice(&[0x0D, 0x00, 0x01, 0x00, 0x00]); // or eax, 0x100
    s2.extend_from_slice(&[0x0F, 0x30]); // wrmsr
    // CR0 |= PG (0x8000_0000)
    s2.extend_from_slice(&[0x0F, 0x20, 0xC0]);
    s2.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0x80]);
    s2.extend_from_slice(&[0x0F, 0x22, 0xC0]);
    // Far jump to 64-bit Long Mode (`0x0018:0xFFFF_F200`)
    s2.push(0xEA);
    let stage64_linear = (VTX_UEFI_ROM_GPA as u32) + u32::from(ROM_OFF_STAGE64);
    s2.extend_from_slice(&stage64_linear.to_le_bytes());
    s2.extend_from_slice(&0x0018u16.to_le_bytes());
    assert!(s2.len() <= 0x100);
    let s2_off = usize::from(ROM_OFF_STAGE32);
    rom[s2_off..s2_off + s2.len()].copy_from_slice(&s2);

    // 5. 64-bit NVMe MSI ISR at 0xFD00 (`0xFFFF_FD00`)
    let mut isr = Vec::new();
    isr.push(0x50); // push rax
    isr.push(0x57); // push rdi
    // mov rdi, VTX_UEFI_MAILBOX_GPA + 0x40
    isr.extend_from_slice(&[0x48, 0xBF]);
    isr.extend_from_slice(&(VTX_UEFI_MAILBOX_GPA + 0x40).to_le_bytes());
    isr.extend_from_slice(&[0x48, 0xFF, 0x07]); // inc qword ptr [rdi]
    // mov rdi, LAPIC EOI (0xFEE0_00B0); xor eax, eax; mov [rdi], eax
    isr.extend_from_slice(&[0x48, 0xBF]);
    isr.extend_from_slice(&(VTX_LAPIC_MMIO_BASE + 0xB0).to_le_bytes());
    isr.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    isr.extend_from_slice(&[0x89, 0x07]); // mov dword ptr [rdi], eax
    isr.push(0x5F); // pop rdi
    isr.push(0x58); // pop rax
    isr.extend_from_slice(&[0x48, 0xCF]); // iretq
    assert!(isr.len() <= 0x100);
    let isr_off = usize::from(ROM_OFF_MSI_ISR);
    rom[isr_off..isr_off + isr.len()].copy_from_slice(&isr);

    // 6. Stage 3 (64-bit UEFI Long Mode at 0xE000..0xEFFF)
    let s3 = build_stage64_code();
    let max_s3 = usize::from(ROM_OFF_STAGE16 - ROM_OFF_STAGE64);
    assert!(
        s3.len() <= max_s3,
        "UEFI Stage 3 code ({} bytes) exceeded budget ({} bytes)",
        s3.len(),
        max_s3
    );
    let s3_off = usize::from(ROM_OFF_STAGE64);
    rom[s3_off..s3_off + s3.len()].copy_from_slice(&s3);
    rom
}

/// Returns the byte offsets inside [`build_vtx_uefi_rom`] of every emitted 64-bit MMIO instruction
/// in Stage 3 and the MSI ISR so host tests can verify 100% decode compatibility with
/// [`crate::vtx_mmio::decode_mmio_insn`].
pub fn uefi_rom_mmio_instruction_offsets() -> Vec<usize> {
    let mut c = Stage64Asm::default();
    emit_stage64_program(&mut c);
    let base = usize::from(ROM_OFF_STAGE64);
    let mut offsets: Vec<usize> = c.mmio_offsets.into_iter().map(|o| base + o).collect();
    // Plus the `mov [rdi], eax` EOI inside the MSI ISR at offset +27.
    offsets.push(usize::from(ROM_OFF_MSI_ISR) + 27);
    offsets
}

#[derive(Default)]
struct Stage64Asm {
    code: Vec<u8>,
    mmio_offsets: Vec<usize>,
}

impl Stage64Asm {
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
        self.emit(&[0x89, 0x07]); // mov [rdi], eax
    }

    fn store_u64_mem(&mut self, gpa: u64, val: u64) {
        self.mov_rdi_imm64(gpa);
        self.mov_rax_imm64(val);
        self.emit(&[0x48, 0x89, 0x07]); // mov [rdi], rax
    }

    fn store_eax_at(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.emit(&[0x89, 0x07]); // mov [rdi], eax
    }

    fn store_rax_at(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.emit(&[0x48, 0x89, 0x07]); // mov [rdi], rax
    }

    fn mmio_write_u32(&mut self, gpa: u64, val: u32) {
        self.mov_rdi_imm64(gpa);
        self.mov_eax_imm32(val);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x89, 0x07]); // mov [rdi], eax
    }

    fn mmio_read_u32_to_eax(&mut self, gpa: u64) {
        self.mov_rdi_imm64(gpa);
        self.mmio_offsets.push(self.code.len());
        self.emit(&[0x8B, 0x07]); // mov eax, [rdi]
    }

    fn write_vbe_reg(&mut self, idx: u16, val: u16) {
        self.mov_dx_imm16(VBE_DISPI_INDEX_PORT);
        self.mov_eax_imm32(u32::from(idx));
        self.emit(&[0x66, 0xEF]); // out dx, ax
        self.mov_dx_imm16(VBE_DISPI_DATA_PORT);
        self.mov_eax_imm32(u32::from(val));
        self.emit(&[0x66, 0xEF]); // out dx, ax
    }

    fn read_cmos_to_al(&mut self, reg: u8) {
        self.mov_dx_imm16(VTX_CMOS_INDEX_PORT);
        self.mov_eax_imm32(u32::from(reg));
        self.emit(&[0xEE]); // out dx, al
        self.mov_dx_imm16(VTX_CMOS_DATA_PORT);
        self.emit(&[0xEC]); // in al, dx
    }

    fn wait_msi(&mut self) {
        // `sti` opens IF=1 with a 1-instruction shadow; `nop` retires that shadow so
        // `PROC_INTERRUPT_WINDOW_EXITING` delivers the queued NVMe PCI MSI vector before `cli`.
        self.emit(&[0xFB, 0x90, 0xFA]); // sti; nop; cli
    }
}

fn build_stage64_code() -> Vec<u8> {
    let mut a = Stage64Asm::default();
    emit_stage64_program(&mut a);
    a.code
}

fn emit_stage64_program(a: &mut Stage64Asm) {
    let mb = VTX_UEFI_MAILBOX_GPA;
    a.mov_rsp_imm64(0x0008_0000);
    // 1. Mark Stage 3 64-bit Long Mode entry (`"LM64"`).
    a.store_u32_mem(mb + 0x04, VTX_UEFI_STAGE64_MARKER);

    // 2. Install 64-bit IDT at 0x0003_0000 with vector 0x52 -> 0xFFFF_FD00, and enable LAPIC SVR.
    let isr_addr = VTX_UEFI_ROM_GPA + u64::from(ROM_OFF_MSI_ISR);
    let gate_lo = (isr_addr & 0xFFFF)
        | (0x0018u64 << 16)
        | (0x8E00u64 << 32)
        | (((isr_addr >> 16) & 0xFFFF) << 48);
    let gate_hi = isr_addr >> 32;
    let idt_entry_gpa = 0x0003_0000u64 + u64::from(VTX_UEFI_NVME_MSI_VECTOR) * 16;
    a.store_u64_mem(idt_entry_gpa, gate_lo);
    a.store_u64_mem(idt_entry_gpa + 8, gate_hi);
    // 10-byte IDTR descriptor at mb + 0x100: limit=0x0FFF, base=0x0003_0000
    a.store_u64_mem(mb + 0x100, 0x0FFF | (0x0003_0000u64 << 16));
    a.store_u32_mem(mb + 0x108, 0);
    a.mov_rax_imm64(mb + 0x100);
    a.emit(&[0x0F, 0x01, 0x18]); // lidt [rax]
    a.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0xF0, 0x0000_01FF); // LAPIC SVR software enable

    // 3. Probe QEMU fw_cfg (`0x510`/`0x511` signature `"QEMU"`, `0x514`/`0x518` DMA sig + `etc/e820` DMA).
    a.mov_dx_imm16(FW_CFG_SEL_PORT);
    a.mov_eax_imm32(u32::from(FW_CFG_SEL_SIGNATURE));
    a.emit(&[0x66, 0xEF]); // out dx, ax
    a.mov_dx_imm16(FW_CFG_DATA_PORT);
    a.mov_rdi_imm64(mb + 0x08);
    for off in 0u8..4 {
        a.emit(&[0xEC]); // in al, dx
        a.emit(&[0x88, 0x47, off]); // mov [rdi + off], al
    }
    a.mov_dx_imm16(FW_CFG_DMA_HI_PORT);
    a.emit(&[0xED]); // in eax, dx ("QEMU")
    a.store_eax_at(mb + 0x0C);
    a.mov_dx_imm16(FW_CFG_DMA_LO_PORT);
    a.emit(&[0xED]); // in eax, dx (" CFG")
    a.store_eax_at(mb + 0x10);
    // Write 16-byte big-endian FW_CFG_DMA_ACCESS for `etc/e820` (selector 0x0020, 20 bytes -> 0xA0000)
    let ctl =
        ((u32::from(FW_CFG_SEL_FILE_FIRST) << 16) | FW_CFG_DMA_CTL_SELECT | FW_CFG_DMA_CTL_READ)
            .to_be();
    let len_be = 20u32.to_be();
    let addr_be = VTX_UEFI_FW_CFG_E820_GPA.to_be();
    a.store_u32_mem(VTX_UEFI_FW_CFG_DESC_GPA, ctl);
    a.store_u32_mem(VTX_UEFI_FW_CFG_DESC_GPA + 4, len_be);
    a.store_u64_mem(VTX_UEFI_FW_CFG_DESC_GPA + 8, addr_be);
    a.mov_dx_imm16(FW_CFG_DMA_HI_PORT);
    a.mov_eax_imm32(0);
    a.emit(&[0xEF]); // out dx, eax
    a.mov_dx_imm16(FW_CFG_DMA_LO_PORT);
    a.mov_eax_imm32((VTX_UEFI_FW_CFG_DESC_GPA as u32).swap_bytes());
    a.emit(&[0xEF]); // out dx, eax (trigger DMA!)
    // Record DMA status & E820[0].length
    a.mov_rdi_imm64(VTX_UEFI_FW_CFG_DESC_GPA);
    a.emit(&[0x8B, 0x07]); // mov eax, [rdi]
    a.store_eax_at(mb + 0x14);
    a.mov_rdi_imm64(VTX_UEFI_FW_CFG_E820_GPA + 8);
    a.emit(&[0x48, 0x8B, 0x07]); // mov rax, [rdi]
    a.store_rax_at(mb + 0x60);

    // 4. Probe CMOS/RTC (`0x0D`, `0x34`, `0x35`, `0x09`) & ACPI PM Timer (`0x608`).
    a.mov_rdi_imm64(mb + 0x18);
    for (idx, reg) in [0x0Du8, 0x34, 0x35, 0x09].into_iter().enumerate() {
        a.read_cmos_to_al(reg);
        a.emit(&[0x88, 0x47, idx as u8]); // mov [rdi + idx], al
    }
    a.mov_dx_imm16(VTX_ACPI_PM_TMR_PORT);
    a.emit(&[0xED]); // in eax, dx -> t0
    a.store_eax_at(mb + 0x1C);
    // Spin & issue 4 port-0x80 delays so the 3.579545 MHz PM timer strictly advances.
    a.mov_dx_imm16(0x0080);
    for _ in 0..4 {
        a.emit(&[0xEC]); // in al, dx
    }
    a.mov_dx_imm16(VTX_ACPI_PM_TMR_PORT);
    a.emit(&[0xED]); // in eax, dx -> t1
    a.store_eax_at(mb + 0x20);

    // 5. Discover PCIe NVMe (`00:02.0`) & Bochs GOP (`00:03.0`) over ECAM (`0xB000_0000`).
    let nvme_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
            0,
        );
    let bochs_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_BOCHS_BDF.0,
            VTX_UEFI_BOCHS_BDF.1,
            VTX_UEFI_BOCHS_BDF.2,
            0,
        );
    a.mmio_read_u32_to_eax(nvme_ecam);
    a.store_eax_at(mb + 0x24);
    a.mmio_read_u32_to_eax(nvme_ecam + 0x08);
    a.store_eax_at(mb + 0x28);
    a.mmio_read_u32_to_eax(nvme_ecam + 0x10);
    a.store_eax_at(mb + 0x2C);
    // Program NVMe PCI MSI capability (`0x50`) targeting LAPIC 0, vector 0x52.
    let msi_off = crate::vtx_pci_smp_linux::VTX_PCI_MSI_CAP_OFF as u64;
    a.mmio_write_u32(nvme_ecam + msi_off + 4, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(nvme_ecam + msi_off + 8, 0);
    a.mmio_write_u32(
        nvme_ecam + msi_off + 12,
        u32::from(VTX_UEFI_NVME_MSI_VECTOR),
    );
    a.mmio_write_u32(nvme_ecam + msi_off, 0x0081_0005); // MSI Enable | 64-bit capable
    // Discover Bochs VBE GOP (`00:03.0`).
    a.mmio_read_u32_to_eax(bochs_ecam);
    a.store_eax_at(mb + 0x30);
    a.mmio_read_u32_to_eax(bochs_ecam + 0x10);
    a.store_eax_at(mb + 0x34);

    // 6. Initialize NVMe controller (`0xD002_0000`) & read LBA 2 via Admin/I/O queues + PCI MSI!
    let nv = VTX_UEFI_NVME_BAR0_GPA;
    a.mmio_read_u32_to_eax(nv + 0x08); // VS
    a.store_eax_at(mb + 0x38);
    a.mmio_write_u32(nv + 0x24, 0x000F_000F); // AQA: 16-entry ASQ & ACQ
    a.mmio_write_u32(nv + 0x28, VTX_UEFI_NVME_ASQ_GPA as u32);
    a.mmio_write_u32(nv + 0x2C, 0);
    a.mmio_write_u32(nv + 0x30, VTX_UEFI_NVME_ACQ_GPA as u32);
    a.mmio_write_u32(nv + 0x34, 0);
    a.mmio_write_u32(nv + 0x14, 0x0046_0001); // CC: IOCQES=4, IOSQES=6, EN=1
    a.mmio_read_u32_to_eax(nv + 0x1C); // CSTS (RDY=1)
    a.store_eax_at(mb + 0x3C);

    // Admin Cmd 0: Identify Controller (opcode=0x06, CID=1, CNS=1, PRP1=0x50000)
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA, (1 << 16) | 0x06);
    a.store_u64_mem(VTX_UEFI_NVME_ASQ_GPA + 24, VTX_UEFI_NVME_IDENT_GPA);
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA + 40, 1);
    a.mmio_write_u32(nv + 0x1000, 1); // Admin SQ0 tail = 1
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 1); // Admin CQ0 head = 1

    // Admin Cmd 1: Create I/O CQ 1 (opcode=0x05, CID=2, PRP1=0x43000, QSIZE=15, QID=1, PC|IEN=3)
    let asq1 = VTX_UEFI_NVME_ASQ_GPA + 64;
    a.store_u32_mem(asq1, (2 << 16) | 0x05);
    a.store_u64_mem(asq1 + 24, VTX_UEFI_NVME_IOCQ1_GPA);
    a.store_u32_mem(asq1 + 40, (15 << 16) | 1);
    a.store_u32_mem(asq1 + 44, 0x3);
    a.mmio_write_u32(nv + 0x1000, 2);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 2);

    // Admin Cmd 2: Create I/O SQ 1 (opcode=0x01, CID=3, PRP1=0x42000, QSIZE=15, QID=1, CQID=1|PC)
    let asq2 = VTX_UEFI_NVME_ASQ_GPA + 128;
    a.store_u32_mem(asq2, (3 << 16) | 0x01);
    a.store_u64_mem(asq2 + 24, VTX_UEFI_NVME_IOSQ1_GPA);
    a.store_u32_mem(asq2 + 40, (15 << 16) | 1);
    a.store_u32_mem(asq2 + 44, (1 << 16) | 1);
    a.mmio_write_u32(nv + 0x1000, 3);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 3);

    // I/O Cmd 0: NVM READ LBA 2 (1 sector = 512 bytes -> 0x51000)
    a.store_u32_mem(VTX_UEFI_NVME_IOSQ1_GPA, (10 << 16) | 0x02);
    a.store_u32_mem(VTX_UEFI_NVME_IOSQ1_GPA + 4, 1); // NSID = 1
    a.store_u64_mem(VTX_UEFI_NVME_IOSQ1_GPA + 24, VTX_UEFI_NVME_LBA2_GPA);
    a.store_u32_mem(VTX_UEFI_NVME_IOSQ1_GPA + 40, VTX_UEFI_BOOT_LBA as u32);
    a.mmio_write_u32(nv + 0x1008, 1); // I/O SQ1 tail = 1
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 1); // I/O CQ1 head = 1
    // Copy first 8 bytes of LBA 2 into mailbox + 0x48
    a.mov_rdi_imm64(VTX_UEFI_NVME_LBA2_GPA);
    a.emit(&[0x48, 0x8B, 0x07]); // mov rax, [rdi]
    a.store_rax_at(mb + 0x48);

    // 7. Program Bochs VBE GOP (1280 x 800 x 32 bpp) & draw UEFI Frame 1 into LFB `0xC000_0000`.
    a.write_vbe_reg(VBE_REG_ENABLE, 0);
    a.write_vbe_reg(VBE_REG_XRES, VTX_UEFI_GOP_WIDTH);
    a.write_vbe_reg(VBE_REG_YRES, VTX_UEFI_GOP_HEIGHT);
    a.write_vbe_reg(VBE_REG_BPP, VTX_UEFI_GOP_BPP);
    a.write_vbe_reg(VBE_REG_ENABLE, VBE_ENABLE_LFB);
    a.mov_dx_imm16(VBE_DISPI_INDEX_PORT);
    a.mov_eax_imm32(u32::from(VBE_REG_ID));
    a.emit(&[0x66, 0xEF]);
    a.mov_dx_imm16(VBE_DISPI_DATA_PORT);
    a.emit(&[0x31, 0xC0, 0x66, 0xED]); // xor eax, eax; in ax, dx
    a.store_eax_at(mb + 0x58);

    // Paint 4 distinct 200-row bands (1280 * 200 = 256,000 dwords each) across 1280x800 LFB.
    a.mov_rdi_imm64(VTX_UEFI_BOCHS_LFB_GPA);
    for color in [0x001E_3A8Au32, 0x0025_63EB, 0x000E_A5E9, 0x00F8_FAFC] {
        a.mov_eax_imm32(color);
        a.mov_ecx_imm32(u32::from(VTX_UEFI_GOP_WIDTH) * 200);
        a.emit(&[0xF3, 0xAB]); // rep stosd
    }

    // 8. Checkpoint hypercall (Base VM captures `CRNVTXU1` here; Clone resumes right after!).
    a.mov_rax_imm64(VTX_UEFI_VMCALL_CHECKPOINT);
    a.mov_rdi_imm64(1);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall

    // 9. Post-checkpoint Clone Path (runs directly in 64-bit Long Mode with RAX = clone_tag!).
    a.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax
    a.store_rax_at(mb + 0x50); // mailbox.clone_tag = RAX

    // I/O Cmd 1: NVM READ LBA 4 (clone payload sector -> 0x52000) via PCI MSI!
    let iosq_1 = VTX_UEFI_NVME_IOSQ1_GPA + 64;
    a.store_u32_mem(iosq_1, (11 << 16) | 0x02);
    a.store_u32_mem(iosq_1 + 4, 1); // NSID = 1
    a.store_u64_mem(iosq_1 + 24, VTX_UEFI_NVME_LBA4_GPA);
    a.store_u32_mem(iosq_1 + 40, VTX_UEFI_CLONE_LBA as u32);
    a.mmio_write_u32(nv + 0x1008, 2); // I/O SQ1 tail = 2
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 2); // I/O CQ1 head = 2
    // Copy LBA 4 magic into mailbox + 0x68 and RSI.
    a.mov_rdi_imm64(VTX_UEFI_NVME_LBA4_GPA);
    a.emit(&[0x48, 0x8B, 0x07]); // mov rax, [rdi]
    a.store_rax_at(mb + 0x68);
    a.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax

    // Render UEFI Frame 2 emerald accent banner (top 8 rows = 10,240 pixels = 10 CoW pages).
    a.mov_rdi_imm64(VTX_UEFI_BOCHS_LFB_GPA);
    a.mov_eax_imm32(0x0010_B981);
    a.mov_ecx_imm32(u32::from(VTX_UEFI_GOP_WIDTH) * 8);
    a.emit(&[0xF3, 0xAB]); // rep stosd

    // Signal Clone Done hypercall (`RAX = VTX_UEFI_VMCALL_DONE`, `RDI = clone_tag`, `RSI = lba4_magic`).
    a.emit(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    a.mov_rax_imm64(VTX_UEFI_VMCALL_DONE);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall
    a.emit(&[0xFA, 0xF4]); // cli; hlt
}
