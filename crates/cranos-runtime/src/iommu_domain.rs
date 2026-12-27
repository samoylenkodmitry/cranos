//! Hardware-independent AMD-Vi domain lifecycle state machine and v1 descriptor encoders.
//!
//! Enforces strict attach, teardown, and quarantine invariants so PCIe GPU functions cannot
//! issue DMA after guest RAM is released or after Device Table Entries (DTEs) return to
//! passthrough:
//! 1. Quiesce DMA (`Bus Master = 0`, `INTx Disable = 1`, `Transactions Pending = 0`) on every
//!    attached slot function before switching DTEs on attach.
//! 2. Fail closed on attach if `COMPLETION_WAIT` times out: attempt rollback; if rollback flush
//!    also times out, quarantine the domain and guest RAM permanently until reboot.
//! 3. On teardown or `Drop`, quiesce every function and optionally FLR all FLR-capable functions
//!    while AMD-Vi still confines DMA to the guest span. If quiesce, FLR, or detach
//!    `COMPLETION_WAIT` fails, stop immediately, keep AMD-Vi confining the slot, keep the domain
//!    lock poisoned, and quarantine the guest RAM span instead of returning it to the allocator.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::gpu_protocol::{
    push_bdf_hex, push_hex_u8_0x2, push_hex_u16_lower4, push_hex_u64_prefixed,
};
use crate::openai_sse::push_u64_dec;

/// 4 KiB AMD-Vi v1 Level-1 leaf page size (used by per-driver PCI DMA domains).
pub const PAGE_SIZE_4K: usize = 4096;
/// 2 MiB AMD-Vi v1 leaf page size.
pub const PAGE_SIZE_2M: usize = 2 << 20;
/// Maximum number of 4 KiB IO Page Directory pages (16 * 512 * 2 MiB = 16 GiB).
pub const MAX_IOPT_PD_PAGES: usize = 16;
/// Maximum contiguous guest RAM span mapped by one 2 MiB IO page table.
pub const MAX_IOPT_BYTES: usize = MAX_IOPT_PD_PAGES * 512 * PAGE_SIZE_2M;
/// Maximum number of 4 KiB Level-1 IO Page Table pages for one isolated driver
/// (`9 * 512 * 4 KiB = 18 MiB` IOVA window covering `[DRIVER_DMA_IOVA_BASE, DRIVER_DMA_IOVA_BASE + 16 MiB)`).
pub const MAX_DRIVER_IOPT_PT_PAGES: usize = 9;
/// Maximum contiguous DMA buffer mapped for one isolated Ring-3 PCI driver (16 MiB).
pub const MAX_DRIVER_IOPT_BYTES: usize = 16 << 20;
/// Non-zero IOVA base for isolated per-driver DMA buffers so null-pointer DMA always faults.
pub const DRIVER_DMA_IOVA_BASE: u64 = 0x0001_0000;

/// AMD-Vi passthrough domain ID assigned to host devices.
pub const PASSTHROUGH_DOMID: u64 = 0x00FF;
/// AMD-Vi isolated domain ID assigned to the GPU-service VM.
pub const GUEST_GPU_DOMID: u16 = 1;
/// AMD-Vi isolated domain ID assigned to an isolated native PCI driver.
pub const DRIVER_PCI_DOMID: u16 = 2;

/// PCI Command register bit 0: I/O Space Enable.
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
/// PCI Command register bit 1: Memory Space Enable.
pub const PCI_CMD_MEM_SPACE: u16 = 1 << 1;
/// PCI Command register bit 2: Bus Master Enable (controls device-initiated DMA).
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
/// PCI Command register bit 10: Legacy INTx Interrupt Disable.
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;

/// AMD-Vi DTE Valid bit.
pub const DTE_FLAG_V: u64 = 1 << 0;
/// AMD-Vi DTE Translation Valid bit.
pub const DTE_FLAG_TV: u64 = 1 << 1;
/// AMD-Vi DTE/PTE Force Coherent bit (ensures non-snooped PCIe DMA snoops CPU caches).
pub const DTE_FLAG_FC: u64 = 1 << 60;
/// AMD-Vi DTE/PTE I/O Read permission bit.
pub const DTE_FLAG_IR: u64 = 1 << 61;
/// AMD-Vi DTE/PTE I/O Write permission bit.
pub const DTE_FLAG_IW: u64 = 1 << 62;
/// AMD-Vi DTE SysMgt = 11b (bits 105:104).
pub const DTE_SYSMGT_ALL: u64 = 3 << 40;
/// AMD-Vi DTE legacy interrupt pass-through flags.
pub const DTE_INT_BYPASS: u64 =
    (1 << 56) | (1 << 57) | (1 << 58) | (1 << 60) | (1 << 62) | (1 << 63);
/// 4 KiB physical address mask for AMD-Vi table pointers.
pub const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;

/// Discovered PCI function on the host NVIDIA GPU slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciFuncInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub flr_supported: bool,
}

impl PciFuncInfo {
    /// Returns the 16-bit PCI requester / AMD-Vi DeviceID (`bus << 8 | dev << 3 | func`).
    pub const fn devid(self) -> u16 {
        ((self.bus as u16) << 8) | ((self.dev as u16) << 3) | (self.func as u16)
    }
}

/// Outcome of a PCIe Function-Level Reset on one PCI function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlrResult {
    pub vendor: u16,
    pub device: u16,
    pub elapsed_ms: u64,
    pub trans_pending_cleared: bool,
}

/// Reset action executed while AMD-Vi still confines the GPU slot during teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeardownReset {
    /// Silence Bus Master and drain pending transactions without issuing PCIe FLR.
    QuiesceOnly,
    /// Silence Bus Master, drain pending transactions, and FLR every FLR-capable slot function.
    FlrSupportedFuncs,
}

/// Whether the guest RAM span covered by an AMD-Vi domain may safely be returned for reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamDisposition {
    /// DMA drained, reset finished, passthrough DTEs flushed, and IO page tables cleared.
    Reusable,
    /// Isolation could not be safely retired; AMD-Vi stays active and RAM must remain quarantined.
    Quarantine,
}

/// Failure cause that permanently quarantined an AMD-Vi domain and its guest RAM span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuarantineReason {
    AttachRollbackFailed,
    TeardownQuiesceFailed,
    TeardownFlrFailed,
    DetachWaitTimedOut,
}

/// Snapshot of AMD-Vi hardware event-log entries observed during teardown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IommuEventLog {
    pub count: u32,
    pub first: Option<[u32; 4]>,
}

/// Telemetry emitted when releasing an active AMD-Vi GPU isolation domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolationSummary {
    pub domid: u16,
    pub mapped_mib: usize,
    pub devids: Vec<u16>,
    pub attach_wait_ok: bool,
    pub detach_wait_ok: bool,
    pub quiesce_ok: bool,
    pub flr_attempted: usize,
    pub flr_ok: bool,
    pub cmd_restored: bool,
    pub ram_disposition: RamDisposition,
    pub quarantine_reason: Option<QuarantineReason>,
    pub evt_count: u32,
    pub first_evt: Option<[u32; 4]>,
}

/// Per-function FLR outcome recorded during domain teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncFlrOutcome {
    pub func: PciFuncInfo,
    pub result: Result<FlrResult, String>,
}

/// Complete telemetry and per-function FLR results returned by domain teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeardownOutcome {
    pub summary: IsolationSummary,
    pub flr_outcomes: Vec<FuncFlrOutcome>,
}

#[cold]
fn err_pci_bdf_msg(prefix: &str, bus: u8, dev: u8, func: u8, suffix: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + 12 + suffix.len());
    s.push_str(prefix);
    push_bdf_hex(&mut s, bus, dev, func);
    s.push_str(suffix);
    s
}

#[cold]
fn err_hex_range_msg(prefix: &str, a: u64, mid: &str, b: u64, suffix: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + mid.len() + suffix.len() + 40);
    s.push_str(prefix);
    push_hex_u64_prefixed(&mut s, a);
    s.push_str(mid);
    push_hex_u64_prefixed(&mut s, b);
    s.push_str(suffix);
    s
}

#[cold]
fn err_pci_isolation_refusal(target: PciDeviceTarget, reason: &str) -> String {
    let mut s = String::with_capacity(56 + reason.len());
    s.push_str("refusing driver PCI isolation on ");
    push_bdf_hex(&mut s, target.bus, target.dev, target.func);
    s.push_str(" (");
    push_hex_u16_lower4(&mut s, target.vendor);
    s.push(':');
    push_hex_u16_lower4(&mut s, target.device);
    s.push_str("): ");
    s.push_str(reason);
    s
}

#[cold]
fn err_virtio_gpu_refusal_hex(
    target: PciDeviceTarget,
    detail: &str,
    a: u64,
    mid: &str,
    b: Option<(u64, &str, u64)>,
) -> String {
    let mut s = String::with_capacity(96 + detail.len());
    s.push_str("refusing secondary virtio-gpu ");
    push_bdf_hex(&mut s, target.bus, target.dev, target.func);
    s.push_str(": ");
    s.push_str(detail);
    push_hex_u64_prefixed(&mut s, a);
    s.push_str(mid);
    if let Some((x, sep, y)) = b {
        push_hex_u64_prefixed(&mut s, x);
        s.push_str(sep);
        push_hex_u64_prefixed(&mut s, y);
    }
    s
}

#[cold]
fn err_invalid_apic_id(target_apic_id: u32) -> String {
    let mut s = String::with_capacity(80);
    s.push_str("target LAPIC ID ");
    push_u64_dec(&mut s, u64::from(target_apic_id));
    s.push_str(" is outside valid physical xAPIC destinations (0..=254)");
    s
}

#[cold]
fn err_invalid_msi_vector(kind: &str, vector: u8) -> String {
    let mut s = String::with_capacity(48);
    s.push_str("invalid host ");
    s.push_str(kind);
    s.push_str(" IDT vector ");
    push_hex_u8_0x2(&mut s, vector);
    s
}

#[cold]
fn err_invalid_host_addr_width(host_addr_width: u8) -> String {
    let mut s = String::with_capacity(80);
    s.push_str("Intel VT-d host address width ");
    push_u64_dec(&mut s, u64::from(host_addr_width));
    s.push_str(" outside supported 39..=64 range");
    s
}

/// Computes the DMA-silenced PCI Command value while keeping Memory/IO decode intact.
pub const fn quiesce_pci_command(current: u16) -> u16 {
    (current & !PCI_CMD_BUS_MASTER) | PCI_CMD_INTX_DISABLE
}

/// Selects the single FLR-capable primary GPU function (`func == 0 && flr_supported`) from a
/// physical multi-function GPU slot without heap allocation on success.
pub fn primary_flr_passthrough_func(slot_funcs: &[PciFuncInfo]) -> Result<PciFuncInfo, String> {
    let Some(primary) = slot_funcs.iter().copied().find(|f| f.func == 0) else {
        return Err(String::from(
            "host GPU slot has no primary function 0 for bare-metal passthrough",
        ));
    };
    if !primary.flr_supported {
        return Err(err_pci_bdf_msg(
            "primary GPU ",
            primary.bus,
            primary.dev,
            primary.func,
            " does not advertise PCIe FLReset+",
        ));
    }
    Ok(primary)
}

/// Selects the FLR-capable primary GPU function(s) (`func == 0 && flr_supported`) from a physical
/// multi-function GPU slot for guest PCIe passthrough.
///
/// AMD-Vi isolation must still cover every function in `slot_funcs` (including non-FLR sibling
/// HDMI audio, USB-C xHCI, and UCSI functions), while guest PCI config exposure is restricted to
/// the FLR-capable primary GPU function so guest kernel drivers cannot bind or enable DMA on
/// sibling functions that PCIe FLR cannot reset.
pub fn primary_flr_passthrough_funcs(
    slot_funcs: &[PciFuncInfo],
) -> Result<Vec<PciFuncInfo>, String> {
    primary_flr_passthrough_func(slot_funcs).map(|primary| alloc::vec![primary])
}

/// Encodes a 256-bit AMD-Vi passthrough Device Table Entry.
pub const fn passthrough_dte() -> [u64; 4] {
    [
        DTE_FLAG_V | DTE_FLAG_TV | DTE_FLAG_IR | DTE_FLAG_IW,
        PASSTHROUGH_DOMID | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

/// Encodes a 256-bit AMD-Vi v1 4-level isolated Device Table Entry.
pub const fn isolated_v1_dte(root_pml4_pa: u64, domid: u16) -> [u64; 4] {
    [
        DTE_FLAG_V
            | DTE_FLAG_TV
            | (4u64 << 9)
            | (root_pml4_pa & ADDR_MASK_4K)
            | DTE_FLAG_IR
            | DTE_FLAG_IW,
        (domid as u64) | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

/// Encodes an AMD-Vi v1 non-leaf IO page table entry pointing to `next_pa` at `next_level` (`1..=3`).
pub const fn branch_iopt_entry(next_pa: u64, next_level: u8) -> u64 {
    let flags = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    flags | (((next_level as u64) & 0x7) << 9) | (next_pa & ADDR_MASK_4K)
}

/// Encodes a 4 KiB AMD-Vi v1 Level-1 leaf PTE (`NextLevel = 0`, `FC | IR | IW | PR`).
pub const fn leaf_4k_pte(hpa: u64) -> u64 {
    let flags = (1u64 << 0) | DTE_FLAG_FC | DTE_FLAG_IR | DTE_FLAG_IW;
    flags | (hpa & ADDR_MASK_4K)
}

/// Encodes a 2 MiB AMD-Vi v1 Level-2 leaf PDE mapping one 2 MiB guest frame to `hpa`.
///
/// In AMD-Vi v1 4-level I/O page tables (`Mode = 4`), Level-2 (PD) entries naturally span 2 MiB
/// each (`PAGE_SIZE_PTE_COUNT(2 MiB) == 1`), so a 2 MiB leaf terminates with `NextLevel = 0`
/// (`PAGE_MODE_NONE`) and `FC | IR | IW | PR` — never `NextLevel = 7` (reserved for multi-entry
/// variable page sizes).
pub const fn leaf_2m_pde(hpa: u64) -> u64 {
    let flags = (1u64 << 0) | DTE_FLAG_FC | DTE_FLAG_IR | DTE_FLAG_IW;
    let aligned_hpa = hpa & !0x1F_FFFFu64;
    flags | aligned_hpa
}

/// First address of a [`ReadWindow`]. The table for the RAM of the guest ends far below it.
pub const READ_WINDOW_GPA: u64 = 64 << 30;
/// One page of the table holds 1 GiB of the window.
pub const MAX_READ_WINDOW_PD_PAGES: usize = 64;

/// Memory of CranOS that the isolated card can read and never write. The guest has no entry for it in its own
/// table, so only the card gets there. The weights of the local model can lie in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadWindow {
    hpa: u64,
    bytes: u64,
}

impl ReadWindow {
    /// `None` when the range has no whole pages of 2 MiB at both ends or is too big. A part of a page would
    /// show the memory beside the range.
    pub fn new(hpa: u64, bytes: u64) -> Option<Self> {
        const PAGE: u64 = PAGE_SIZE_2M as u64;
        let fits = (PAGE..=(MAX_READ_WINDOW_PD_PAGES as u64) << 30).contains(&bytes)
            && (hpa | bytes).is_multiple_of(PAGE)
            && hpa
                .checked_add(bytes)
                .is_some_and(|end| end <= ADDR_MASK_4K);
        fits.then_some(Self { hpa, bytes })
    }

    pub const fn hpa(self) -> u64 {
        self.hpa
    }

    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// The entries of the table: page of the table, place in it and the entry.
    pub fn entries(self) -> impl Iterator<Item = (usize, usize, u64)> {
        (0..self.bytes >> 21).map(move |i| {
            let entry = leaf_2m_pde(self.hpa + (i << 21)) & !DTE_FLAG_IW;
            ((i >> 9) as usize, (i & 511) as usize, entry)
        })
    }
}

/// AMD-Vi event log code for `IO_PAGE_FAULT` (`Event[63:60]` = `w1[31:28]`).
pub const AMDVI_EVT_IO_PAGE_FAULT: u8 = 0x02;

/// Returns whether a 16-byte AMD-Vi event log entry is an `IO_PAGE_FAULT` raised by `expected_devid`.
pub const fn is_io_page_fault_for(evt: [u32; 4], expected_devid: u16) -> bool {
    is_io_page_fault_for_device(evt, expected_devid, false)
}

/// Returns whether a 16-byte AMD-Vi event log entry is an `IO_PAGE_FAULT` raised by `expected_devid`.
///
/// When `allow_devfn_only_quirk` is true (strictly narrowed to QEMU's emulated AMD-Vi where
/// `hw/i386/amd_iommu.c` passes `as->devfn` instead of `PCI_BUILD_BDF(bus, devfn)` on `bus >= 1`
/// endpoints), also matches `code == 0x02` with an exact `devfn` byte match. Note that when enabled,
/// a hypothetical `bus == 0` fault sharing the same `devfn` would also trigger quarantine; under
/// CranOS's single-driver domain every other DTE is passthrough (`TV = 0`), and bare metal /
/// non-QEMU platforms always set this flag to `false`.
pub const fn is_io_page_fault_for_device(
    evt: [u32; 4],
    expected_devid: u16,
    allow_devfn_only_quirk: bool,
) -> bool {
    let code = ((evt[1] >> 28) & 0x0F) as u8;
    if code != AMDVI_EVT_IO_PAGE_FAULT {
        return false;
    }
    let devid = (evt[0] & 0xFFFF) as u16;
    if devid == expected_devid {
        return true;
    }
    allow_devfn_only_quirk && expected_devid >= 0x0100 && devid == (expected_devid & 0x00FF)
}

/// Validates alignment and capacity for a 4 KiB-granular isolated driver DMA buffer.
/// Returns the number of 4 KiB pages to map starting at [`DRIVER_DMA_IOVA_BASE`].
pub fn validate_driver_dma_span(dma_hpa: u64, dma_bytes: usize) -> Result<usize, String> {
    if (dma_hpa & 0xFFF) != 0 || dma_bytes < PAGE_SIZE_4K || (dma_bytes & 0xFFF) != 0 {
        return Err(err_hex_range_msg(
            "driver DMA span ",
            dma_hpa,
            " (",
            dma_bytes as u64,
            " B) must be 4 KiB aligned",
        ));
    }
    if dma_bytes > MAX_DRIVER_IOPT_BYTES {
        return Err(err_hex_range_msg(
            "driver DMA span ",
            dma_bytes as u64,
            " B exceeds per-driver IO page-table limit ",
            MAX_DRIVER_IOPT_BYTES as u64,
            " B",
        ));
    }
    let Some(end_hpa) = dma_hpa.checked_add(dma_bytes as u64) else {
        return Err(err_hex_range_msg(
            "driver DMA span ",
            dma_hpa,
            " + ",
            dma_bytes as u64,
            " overflows 64-bit address",
        ));
    };
    let max_hpa_end = ADDR_MASK_4K + (PAGE_SIZE_4K as u64);
    if end_hpa > max_hpa_end {
        return Err(err_hex_range_msg(
            "driver DMA physical end ",
            end_hpa,
            " exceeds IOMMU 52-bit descriptor mask (",
            max_hpa_end,
            ")",
        ));
    }
    let Some(end_iova) = DRIVER_DMA_IOVA_BASE.checked_add(dma_bytes as u64) else {
        return Err(err_hex_range_msg(
            "driver DMA IOVA ",
            DRIVER_DMA_IOVA_BASE,
            " + ",
            dma_bytes as u64,
            " overflows 64-bit address",
        ));
    };
    let max_iova = (MAX_DRIVER_IOPT_PT_PAGES as u64) * 512 * (PAGE_SIZE_4K as u64);
    if end_iova > max_iova {
        return Err(err_hex_range_msg(
            "driver DMA IOVA end ",
            end_iova,
            " exceeds 4 KiB page-table window ",
            max_iova,
            "",
        ));
    }
    Ok(dma_bytes >> 12)
}

/// Validates a zero-DMA per-driver IOMMU domain span used for MSI-only (`PciIrq` without `PciDma`)
/// PCI drivers so Bus Master can emit MSI writes to `0xFEE0_0000` while zero host RAM is mapped.
pub fn validate_driver_zero_dma_span(dma_hpa: u64, dma_bytes: usize) -> Result<usize, String> {
    if dma_hpa != 0 || dma_bytes != 0 {
        return Err(err_hex_range_msg(
            "zero-DMA driver domain requires dma_hpa=0 and dma_bytes=0 (got ",
            dma_hpa,
            ", ",
            dma_bytes as u64,
            ")",
        ));
    }
    Ok(0)
}

/// Target PCI function metadata checked by [`validate_driver_pci_target`] before allowing a
/// Ring-3 driver or IOMMU probe to attach an isolated DMA domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciDeviceTarget {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub class_code: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub flr_supported: bool,
}

impl PciDeviceTarget {
    pub const fn to_func_info(self) -> PciFuncInfo {
        PciFuncInfo {
            bus: self.bus,
            dev: self.dev,
            func: self.func,
            vendor: self.vendor,
            device: self.device,
            flr_supported: self.flr_supported,
        }
    }
}

fn validate_pci_target_prefix(
    target: PciDeviceTarget,
    claimed_host_bdfs: &[(u8, u8, u8)],
) -> Result<(), String> {
    if target.dev >= 32 || target.func >= 8 {
        return Err(err_pci_bdf_msg(
            "invalid PCI BDF ",
            target.bus,
            target.dev,
            target.func,
            "",
        ));
    }
    if target.vendor == 0
        || target.vendor == 0xFFFF
        || target.device == 0
        || target.device == 0xFFFF
    {
        return Err(err_pci_bdf_msg(
            "no present PCI function at ",
            target.bus,
            target.dev,
            target.func,
            "",
        ));
    }
    if claimed_host_bdfs.contains(&(target.bus, target.dev, target.func)) {
        return Err(err_pci_bdf_msg(
            "PCI ",
            target.bus,
            target.dev,
            target.func,
            " is already owned by a kernel driver",
        ));
    }
    Ok(())
}

/// Rejects boot-critical, infrastructure, or kernel-claimed PCI devices so isolated drivers cannot
/// hijack bridges, IOMMUs, boot storage, host display/GPU, xHCI controllers, or active host NICs.
pub fn validate_driver_pci_target(
    target: PciDeviceTarget,
    claimed_host_bdfs: &[(u8, u8, u8)],
) -> Result<(), String> {
    validate_pci_target_prefix(target, claimed_host_bdfs)?;
    if target.vendor == 0x8086 && target.device == 0x25AB {
        return Err(err_pci_isolation_refusal(
            target,
            "hardware watchdog controller",
        ));
    }
    let forbidden = match (target.class_code, target.subclass) {
        (0x01, 0x01) => Some("legacy IDE storage controller (boot-critical)"),
        (0x03, _) => Some("display/GPU controller (managed by GPU arbiter)"),
        (0x06, _) => Some("PCI/system bridge"),
        (0x08, 0x00..=0x03) => Some("base system peripheral (PIC/DMA/timer/RTC)"),
        (0x08, 0x06) => Some("IOMMU controller"),
        (0x0C, 0x03) => Some("USB host controller (mediated by kernel xHCI)"),
        (0x0C, 0x05) => Some("SMBus controller"),
        _ => None,
    };
    if let Some(reason) = forbidden {
        return Err(err_pci_isolation_refusal(target, reason));
    }
    Ok(())
}

/// Active UEFI GOP boot framebuffer metadata used to affirmatively prove a secondary PCIe GPU is
/// distinct from the boot display before any BAR sizing or delegation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootDisplayEvidence {
    pub gop_fb_phys: u64,
    pub gop_fb_bytes: u64,
    pub gop_in_ram: bool,
}

/// Read-only PCI MMIO BAR descriptor gathered without mutating live PCI BAR registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMmioBarInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub is_display: bool,
    pub mem_enabled: bool,
    pub is_64: bool,
    pub bar_base: u64,
    /// Trustworthy verified BAR aperture size when known (e.g. from firmware ownership metadata).
    /// When `None`, only an exact base match (`bar_base == gop_fb_phys`) is accepted so an
    /// unsized lower BAR can never be assumed to cover an arbitrary offset.
    pub bar_size: Option<u64>,
}

/// Validates a PCI target for Ring-3 driver isolation with fail-closed secondary display gating.
///
/// Retains the default refusal for all unknown display/GPU adapters (`class 0x03`). Permits
/// delegation ONLY for an unclaimed secondary Modern VirtIO-GPU (`1af4:1050`, class `0x03:0x80`)
/// when `boot_display` and `pci_bars` affirmatively prove a distinct, Memory-Space-enabled PCI
/// display controller owns the non-RAM UEFI GOP framebuffer.
pub fn validate_driver_pci_target_with_boot_display(
    target: PciDeviceTarget,
    claimed_host_bdfs: &[(u8, u8, u8)],
    boot_display: BootDisplayEvidence,
    pci_bars: &[PciMmioBarInfo],
) -> Result<(), String> {
    if target.class_code != 0x03 {
        return validate_driver_pci_target(target, claimed_host_bdfs);
    }
    validate_pci_target_prefix(target, claimed_host_bdfs)?;
    let target_bdf = (target.bus, target.dev, target.func);
    const VIRTIO_VENDOR_ID: u16 = 0x1AF4;
    const VIRTIO_GPU_DEVICE_ID: u16 = 0x1050;
    if !(target.subclass == 0x80
        && target.vendor == VIRTIO_VENDOR_ID
        && target.device == VIRTIO_GPU_DEVICE_ID)
    {
        return Err(err_pci_isolation_refusal(
            target,
            "display/GPU controller (managed by GPU arbiter)",
        ));
    }
    if boot_display.gop_fb_phys == 0 || boot_display.gop_fb_bytes == 0 {
        return Err(err_pci_bdf_msg(
            "refusing secondary virtio-gpu ",
            target.bus,
            target.dev,
            target.func,
            ": missing UEFI GOP framebuffer info to prove boot display separation",
        ));
    }
    if boot_display.gop_in_ram {
        return Err(err_pci_bdf_msg(
            "refusing secondary virtio-gpu ",
            target.bus,
            target.dev,
            target.func,
            ": UEFI GOP framebuffer resides in system RAM (cannot prove separation from virtio-gpu boot scanout)",
        ));
    }
    let Some(fb_end) = boot_display
        .gop_fb_phys
        .checked_add(boot_display.gop_fb_bytes)
    else {
        return Err(String::from(
            "UEFI GOP framebuffer physical span overflows u64",
        ));
    };

    // Pass 1: locate best_base <= gop_fb_phys and detect any intervening BAR in (gop_fb_phys, fb_end).
    let mut best_base: u64 = 0;
    let mut min_above_gop: u64 = u64::MAX;
    for b in pci_bars {
        if b.bar_base == 0 {
            continue;
        }
        if b.bar_base <= boot_display.gop_fb_phys {
            if b.bar_base > best_base {
                best_base = b.bar_base;
            }
        } else if b.bar_base < min_above_gop {
            min_above_gop = b.bar_base;
        }
    }
    if best_base == 0 {
        return Err(err_virtio_gpu_refusal_hex(
            target,
            "no active PCI display BAR found covering UEFI GOP framebuffer ",
            boot_display.gop_fb_phys,
            "",
            None,
        ));
    }
    if min_above_gop < fb_end {
        return Err(err_virtio_gpu_refusal_hex(
            target,
            "intervening PCI BAR splits GOP framebuffer ",
            boot_display.gop_fb_phys,
            "..",
            Some((fb_end, " from nearest lower BAR ", best_base)),
        ));
    }

    // Pass 2: validate only entries matching best_base.
    let mut distinct_display_owner = None;
    for b in pci_bars {
        if b.bar_base != best_base {
            continue;
        }
        let owner_bdf = (b.bus, b.dev, b.func);
        if !b.is_display || !b.mem_enabled || owner_bdf == target_bdf {
            return Err(err_virtio_gpu_refusal_hex(
                target,
                "nearest GOP BAR ",
                best_base,
                " does not belong exclusively to a distinct active boot display",
                None,
            ));
        }
        let covers_gop = match b.bar_size {
            Some(sz) if sz != 0 => b
                .bar_base
                .checked_add(sz)
                .is_some_and(|bar_end| fb_end <= bar_end && (b.is_64 || bar_end <= 0x1_0000_0000)),
            Some(_) => false,
            None => b.bar_base == boot_display.gop_fb_phys && (b.is_64 || fb_end <= 0x1_0000_0000),
        };
        if !covers_gop {
            return Err(err_virtio_gpu_refusal_hex(
                target,
                "boot display BAR ",
                best_base,
                " lacks verified extent covering GOP framebuffer ",
                Some((boot_display.gop_fb_phys, "..", fb_end)),
            ));
        }
        if let Some(prev) = distinct_display_owner {
            if prev != owner_bdf {
                return Err(err_virtio_gpu_refusal_hex(
                    target,
                    "ambiguous PCI BAR ",
                    best_base,
                    " shared by multiple displays",
                    None,
                ));
            }
        } else {
            distinct_display_owner = Some(owner_bdf);
        }
    }
    if distinct_display_owner.is_none() {
        return Err(err_pci_bdf_msg(
            "refusing secondary virtio-gpu ",
            target.bus,
            target.dev,
            target.func,
            ": could not prove distinct boot display ownership",
        ));
    }
    Ok(())
}

#[inline]
const fn pack_bdf(bdf: (u8, u8, u8)) -> u32 {
    ((bdf.0 as u32) << 16) | ((bdf.1 as u32) << 8) | (bdf.2 as u32)
}

const INLINE_BDF_CAP: usize = 32;

#[derive(Clone, Debug)]
struct InlineBdfSet {
    inline: [u32; INLINE_BDF_CAP],
    len: u8,
    overflow: Option<Vec<u32>>,
}

impl Default for InlineBdfSet {
    fn default() -> Self {
        Self::new()
    }
}

impl InlineBdfSet {
    const fn new() -> Self {
        Self {
            inline: [0; INLINE_BDF_CAP],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match &self.overflow {
            Some(v) => v.as_slice(),
            None => &self.inline[..usize::from(self.len)],
        }
    }

    #[inline]
    fn contains(&self, key: u32) -> bool {
        self.as_slice().binary_search(&key).is_ok()
    }

    #[inline]
    fn insert(&mut self, key: u32) -> bool {
        if let Some(v) = &mut self.overflow {
            match v.binary_search(&key) {
                Ok(_) => false,
                Err(pos) => {
                    v.insert(pos, key);
                    true
                }
            }
        } else {
            let n = usize::from(self.len);
            match self.inline[..n].binary_search(&key) {
                Ok(_) => false,
                Err(pos) => {
                    if n < INLINE_BDF_CAP {
                        self.inline.copy_within(pos..n, pos + 1);
                        self.inline[pos] = key;
                        self.len += 1;
                    } else {
                        let mut v = Vec::with_capacity(INLINE_BDF_CAP + 8);
                        v.extend_from_slice(&self.inline);
                        v.insert(pos, key);
                        self.overflow = Some(v);
                    }
                    true
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: u32) -> bool {
        if let Some(v) = &mut self.overflow {
            if let Ok(pos) = v.binary_search(&key) {
                v.remove(pos);
                true
            } else {
                false
            }
        } else {
            let n = usize::from(self.len);
            if let Ok(pos) = self.inline[..n].binary_search(&key) {
                self.inline.copy_within(pos + 1..n, pos);
                self.len -= 1;
                true
            } else {
                false
            }
        }
    }
}

/// Exclusive per-BDF ownership and permanent-quarantine registry shared by DMA drivers, MMIO-only
/// drivers, and diagnostic probes so no caller can size BARs or write `PCI_COMMAND` on a function
/// that is already in use or left quarantined.
#[derive(Clone, Debug, Default)]
pub struct PciFunctionReservationTable {
    active: InlineBdfSet,
    quarantined: InlineBdfSet,
}

impl PciFunctionReservationTable {
    pub const fn new() -> Self {
        Self {
            active: InlineBdfSet::new(),
            quarantined: InlineBdfSet::new(),
        }
    }

    #[inline]
    pub fn try_reserve(
        &mut self,
        bdf: (u8, u8, u8),
        global_iommu_quarantined: bool,
    ) -> Result<(), String> {
        let key = pack_bdf(bdf);
        if global_iommu_quarantined || self.quarantined.contains(key) {
            return Err(err_pci_bdf_msg(
                "PCI ",
                bdf.0,
                bdf.1,
                bdf.2,
                " is quarantined after a prior IOMMU/DMA failure; reboot required",
            ));
        }
        if !self.active.insert(key) {
            return Err(err_pci_bdf_msg(
                "PCI ",
                bdf.0,
                bdf.1,
                bdf.2,
                " is already reserved by an active driver or IOMMU probe",
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn release(&mut self, bdf: (u8, u8, u8)) {
        self.active.remove(pack_bdf(bdf));
    }

    #[inline]
    pub fn quarantine(&mut self, bdf: (u8, u8, u8)) {
        let key = pack_bdf(bdf);
        self.active.remove(key);
        self.quarantined.insert(key);
    }

    #[inline]
    pub fn is_reserved(&self, bdf: (u8, u8, u8)) -> bool {
        self.active.contains(pack_bdf(bdf))
    }

    #[inline]
    pub fn is_quarantined(&self, bdf: (u8, u8, u8)) -> bool {
        self.quarantined.contains(pack_bdf(bdf))
    }
}

/// Number of dedicated host IDT vector slots (`0x60..=0x6F`) available for isolated PCI driver MSI.
pub const DRIVER_MSI_SLOT_COUNT: usize = 16;
/// Standard PCI Capability ID for Message Signaled Interrupts (MSI).
pub const PCI_CAP_ID_MSI: u8 = 0x05;
/// Standard PCI Capability ID for MSI-X (checked to refuse clobbering active MSI-X routes).
pub const PCI_CAP_ID_MSIX: u8 = 0x11;
/// PCI MSI Message Control bit 0: MSI Enable.
pub const MSI_CTRL_ENABLE: u16 = 1 << 0;
/// PCI MSI Message Control bits [6:4]: Multiple Message Enable (`000b` = 1 vector).
pub const MSI_CTRL_MME_MASK: u16 = 0x07 << 4;
/// PCI MSI Message Control bit 7: 64-bit Address Capable.
pub const MSI_CTRL_64BIT: u16 = 1 << 7;
/// PCI MSI Message Control bit 8: Per-Vector Masking Capable.
pub const MSI_CTRL_PVM: u16 = 1 << 8;
/// PCI MSI-X Message Control bit 15: MSI-X Enable.
pub const MSIX_CTRL_ENABLE: u16 = 1 << 15;
/// PCI MSI-X Message Control bit 14: Function Mask (masks all vectors while modifying the table).
pub const MSIX_CTRL_FUNCTION_MASK: u16 = 1 << 14;
/// PCI MSI-X Message Control bits [10:0]: Table Size N-1 (1..=2048 entries).
pub const MSIX_CTRL_TABLE_SIZE_MASK: u16 = 0x07FF;
/// PCI MSI-X Vector Control bit 0: Per-Vector Mask.
pub const MSIX_ENTRY_MASK_BIT: u32 = 1 << 0;

/// Decoded PCIe MSI-X capability (`cap_id == 0x11`) layout for an unclaimed driver function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsixCapability {
    pub cap_offset: u8,
    pub table_size: u16,
    pub table_bir: u8,
    pub table_offset: u32,
    pub pba_bir: u8,
    pub pba_offset: u32,
}

impl PciMsixCapability {
    /// Total byte length of the MSI-X vector table (`table_size * 16`).
    pub const fn table_bytes(self) -> usize {
        (self.table_size as usize) * 16
    }

    /// Total byte length of the MSI-X Pending Bit Array (`ceil(table_size / 64) * 8`).
    pub const fn pba_bytes(self) -> usize {
        (self.table_size as usize).div_ceil(64) * 8
    }

    /// Returns whether a Ring-3 MMIO mapping `[offset, offset + len)` inside `bar_index` overlaps
    /// the kernel-owned MSI-X Table or Pending Bit Array (must be denied fail-closed so Ring-3
    /// cannot forge interrupt vectors or target APIC IDs).
    pub fn overlaps_bar_range(self, bar_index: u8, offset: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = offset.checked_add(len) else {
            return true;
        };
        let ranges_overlap =
            |a_start: u64, a_end: u64, b_start: u64, b_end: u64| a_start < b_end && b_start < a_end;
        if bar_index == self.table_bir {
            let t_start = u64::from(self.table_offset);
            let t_end = t_start.saturating_add(self.table_bytes() as u64);
            if ranges_overlap(offset, end, t_start, t_end) {
                return true;
            }
        }
        if bar_index == self.pba_bir {
            let p_start = u64::from(self.pba_offset);
            let p_end = p_start.saturating_add(self.pba_bytes() as u64);
            if ranges_overlap(offset, end, p_start, p_end) {
                return true;
            }
        }
        false
    }
}

/// Discovered PCI interrupt capability for an isolated Ring-3 driver function (prefers standard
/// MSI when present and falls back to PCIe MSI-X vector 0 for MSI-X-only devices such as modern
/// VirtIO-blk and NVMe controllers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PciInterruptCap {
    Msi(PciMsiCapability),
    Msix(PciMsixCapability),
}

/// Decoded PCI MSI capability layout for an unclaimed driver function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsiCapability {
    pub cap_offset: u8,
    pub is_64bit: bool,
    pub per_vector_masking: bool,
    pub max_vectors_log2: u8,
}

impl PciMsiCapability {
    /// Byte offset of Message Data register inside PCI config space.
    pub const fn data_offset(self) -> u8 {
        if self.is_64bit {
            self.cap_offset + 12
        } else {
            self.cap_offset + 8
        }
    }

    /// Byte offset of Per-Vector Mask Bits register inside PCI config space, if supported.
    pub const fn mask_offset(self) -> Option<u8> {
        if !self.per_vector_masking {
            return None;
        }
        Some(if self.is_64bit {
            self.cap_offset + 16
        } else {
            self.cap_offset + 12
        })
    }

    /// Required byte length of this MSI capability structure in PCI config space.
    pub const fn struct_len(self) -> usize {
        match (self.is_64bit, self.per_vector_masking) {
            (false, false) => 12,
            (true, false) => 16,
            (false, true) => 20,
            (true, true) => 24,
        }
    }
}

/// Validated x86 physical MSI address and vector programming values for one PCI function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsiProgram {
    pub cap: PciMsiCapability,
    pub addr_lo: u32,
    pub addr_hi: u32,
    pub data: u16,
    pub vector: u8,
}

fn parse_pci_interrupt_capabilities(
    cfg: &[u8; 256],
) -> Result<(Option<PciMsiCapability>, Option<PciMsixCapability>), String> {
    if rd_le16(cfg, 0x00) == 0xFFFF {
        return Err(String::from("PCI function is not present (vendor 0xffff)"));
    }
    let status = rd_le16(cfg, 0x06);
    if (status & (1 << 4)) == 0 {
        return Ok((None, None));
    }
    let mut ptr = cfg[0x34] & 0xFC;
    let mut visited = 0u64;
    let mut found_msi: Option<PciMsiCapability> = None;
    let mut found_msix: Option<PciMsixCapability> = None;
    let mut terminated = false;
    for _ in 0..48 {
        if ptr == 0 {
            terminated = true;
            break;
        }
        if ptr < 0x40 {
            let mut s = String::with_capacity(64);
            s.push_str("invalid PCI capability pointer ");
            push_hex_u8_0x2(&mut s, ptr);
            s.push_str(" inside standard config header");
            return Err(s);
        }
        let bit = 1u64 << usize::from(ptr >> 2);
        if (visited & bit) != 0 {
            return Err(String::from("cycle detected in PCI capability list"));
        }
        visited |= bit;
        let off = usize::from(ptr);
        if off + 4 > 256 {
            let mut s = String::with_capacity(40);
            s.push_str("truncated PCI capability header at +");
            push_hex_u8_0x2(&mut s, ptr);
            return Err(s);
        }
        let id = cfg[off];
        let next = cfg[off + 1] & 0xFC;
        if id == PCI_CAP_ID_MSI {
            if found_msi.is_some() {
                return Err(String::from(
                    "duplicate PCI MSI capability in capability list",
                ));
            }
            let ctrl = rd_le16(cfg, off + 2);
            if (ctrl & MSI_CTRL_ENABLE) != 0 {
                return Err(String::from("PCI function already has MSI enabled"));
            }
            let cap = PciMsiCapability {
                cap_offset: ptr,
                is_64bit: (ctrl & MSI_CTRL_64BIT) != 0,
                per_vector_masking: (ctrl & MSI_CTRL_PVM) != 0,
                max_vectors_log2: ((ctrl >> 1) & 0x07) as u8,
            };
            if off + cap.struct_len() > 256 {
                let mut s = String::with_capacity(72);
                s.push_str("PCI MSI capability at +");
                push_hex_u8_0x2(&mut s, ptr);
                s.push_str(" (");
                push_u64_dec(&mut s, cap.struct_len() as u64);
                s.push_str(" B) exceeds 256-byte config header");
                return Err(s);
            }
            found_msi = Some(cap);
        } else if id == PCI_CAP_ID_MSIX {
            if found_msix.is_some() {
                return Err(String::from(
                    "duplicate PCI MSI-X capability in capability list",
                ));
            }
            if off + 12 > 256 {
                let mut s = String::with_capacity(44);
                s.push_str("truncated PCI MSI-X capability at +");
                push_hex_u8_0x2(&mut s, ptr);
                return Err(s);
            }
            let ctrl = rd_le16(cfg, off + 2);
            if (ctrl & MSIX_CTRL_ENABLE) != 0 {
                return Err(String::from("PCI function already has MSI-X enabled"));
            }
            let table_size = (ctrl & MSIX_CTRL_TABLE_SIZE_MASK) + 1;
            let table_raw = rd_le32(cfg, off + 4);
            let pba_raw = rd_le32(cfg, off + 8);
            let table_bir = (table_raw & 0x7) as u8;
            let pba_bir = (pba_raw & 0x7) as u8;
            if table_bir > 5 || pba_bir > 5 {
                let mut s = String::with_capacity(48);
                s.push_str("invalid PCI MSI-X BIR (table_bir=");
                push_u64_dec(&mut s, u64::from(table_bir));
                s.push_str(", pba_bir=");
                push_u64_dec(&mut s, u64::from(pba_bir));
                s.push(')');
                return Err(s);
            }
            let table_offset = table_raw & !0x7;
            let pba_offset = pba_raw & !0x7;
            let cap = PciMsixCapability {
                cap_offset: ptr,
                table_size,
                table_bir,
                table_offset,
                pba_bir,
                pba_offset,
            };
            if table_bir == pba_bir {
                let t_start = u64::from(table_offset);
                let t_end = t_start.saturating_add(cap.table_bytes() as u64);
                let p_start = u64::from(pba_offset);
                let p_end = p_start.saturating_add(cap.pba_bytes() as u64);
                if t_start < p_end && p_start < t_end {
                    return Err(String::from(
                        "PCI MSI-X table and PBA overlap inside the same BAR",
                    ));
                }
            }
            found_msix = Some(cap);
        }
        ptr = next;
    }
    if !terminated && ptr != 0 {
        return Err(String::from(
            "unterminated PCI capability list (exceeded 48 entries)",
        ));
    }
    Ok((found_msi, found_msix))
}

/// Parses an optional PCIe MSI-X capability (`cap_id == 0x11`) independently of whether MSI
/// (`cap_id == 0x05`) is also advertised or whether the driver requests `PciIrq`, while preserving
/// devices that expose no PCI capability list (`Ok(None)`).
pub fn parse_pci_msix_capability_optional(
    cfg: &[u8; 256],
) -> Result<Option<PciMsixCapability>, String> {
    let (_msi, msix) = parse_pci_interrupt_capabilities(cfg)?;
    Ok(msix)
}

/// Parses and validates either a standard PCI MSI capability (`cap_id == 0x05`) or a PCIe MSI-X
/// capability (`cap_id == 0x11`) from a 256-byte config header, rejecting missing devices
/// (`0xFFFF`), cyclic capability lists, duplicate MSI/MSI-X entries, already-enabled MSI/MSI-X
/// routes, and malformed MSI-X table/PBA descriptors.
pub fn parse_pci_interrupt_capability(cfg: &[u8; 256]) -> Result<PciInterruptCap, String> {
    let (found_msi, found_msix) = parse_pci_interrupt_capabilities(cfg)?;
    if let Some(msi) = found_msi {
        Ok(PciInterruptCap::Msi(msi))
    } else if let Some(msix) = found_msix {
        Ok(PciInterruptCap::Msix(msix))
    } else {
        Err(String::from(
            "PCI function does not expose an MSI or MSI-X capability",
        ))
    }
}

/// Parses and validates a standard PCI MSI capability (`cap_id == 0x05`) from a 256-byte config
/// header, rejecting missing devices (`0xFFFF`), cyclic capability lists, and functions that
/// already have MSI or MSI-X enabled.
pub fn parse_pci_msi_capability(cfg: &[u8; 256]) -> Result<PciMsiCapability, String> {
    match parse_pci_interrupt_capability(cfg)? {
        PciInterruptCap::Msi(cap) => Ok(cap),
        PciInterruptCap::Msix(_) => Err(String::from(
            "PCI function does not expose an MSI capability",
        )),
    }
}

/// Builds validated xAPIC physical MSI address/data values targeting `target_apic_id` and `vector`.
/// Excludes `0xFF` (xAPIC physical broadcast ID) and values above `0xFE`.
pub fn build_pci_msi_program(
    cap: PciMsiCapability,
    target_apic_id: u32,
    vector: u8,
) -> Result<PciMsiProgram, String> {
    if target_apic_id >= 0xFF {
        return Err(err_invalid_apic_id(target_apic_id));
    }
    if vector < 0x20 || vector == 0xFF {
        return Err(err_invalid_msi_vector("MSI", vector));
    }
    Ok(PciMsiProgram {
        cap,
        addr_lo: 0xFEE0_0000u32 | (target_apic_id << 12),
        addr_hi: 0,
        data: u16::from(vector),
        vector,
    })
}

/// Hardware PCI configuration and IDT slot counter access required for verified MSI attach/teardown.
pub trait PciMsiConfigIo {
    fn read_cfg16(&mut self, offset: u8) -> u16;
    fn read_cfg32(&mut self, offset: u8) -> u32;
    fn write_cfg16(&mut self, offset: u8, val: u16);
    fn write_cfg32(&mut self, offset: u8, val: u32);
    fn clear_slot_counter(&mut self, slot: usize);
}

/// Failure disposition returned by [`attach_and_verify_pci_msi`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MsiAttachError {
    /// Attach failed cleanly and hardware MSI is verified disabled (or untouched); caller may
    /// release the PCI reservation and IOMMU domain normally.
    FailedClean(String),
    /// Attach failed AND disabling/verifying hardware MSI also failed; the MSI vector slot is
    /// already permanently quarantined and caller MUST quarantine the PCI function and IOMMU domain.
    FailedQuarantined(String),
}

impl MsiAttachError {
    pub fn into_message(self) -> String {
        match self {
            Self::FailedClean(msg) | Self::FailedQuarantined(msg) => msg,
        }
    }

    pub const fn is_quarantined(&self) -> bool {
        matches!(self, Self::FailedQuarantined(_))
    }
}

/// Disables PCI MSI (and masks vector 0 when Per-Vector Masking is supported), then verifies via
/// PCI configuration readbacks that the device is still live (`vendor != 0xFFFF`), `MSI_CTRL_ENABLE`
/// cleared to 0, and vector 0 is masked. Returns `false` if any readback fails or the device is gone.
pub fn disable_and_verify_pci_msi<IO: PciMsiConfigIo>(io: &mut IO, cap: PciMsiCapability) -> bool {
    if io.read_cfg16(0x00) == 0xFFFF {
        return false;
    }
    let ctrl_off = cap.cap_offset + 2;
    let ctrl = io.read_cfg16(ctrl_off);
    if ctrl == 0xFFFF {
        return false;
    }
    io.write_cfg16(ctrl_off, ctrl & !MSI_CTRL_ENABLE);
    if let Some(mask_off) = cap.mask_offset() {
        io.write_cfg32(mask_off, u32::MAX);
    }
    let rb_ctrl = io.read_cfg16(ctrl_off);
    if rb_ctrl == 0xFFFF || (rb_ctrl & MSI_CTRL_ENABLE) != 0 {
        return false;
    }
    if let Some(mask_off) = cap.mask_offset() {
        let rb_mask = io.read_cfg32(mask_off);
        if (rb_mask & 1) == 0 {
            return false;
        }
    }
    io.read_cfg16(0x00) != 0xFFFF
}

/// Parses MSI/MSI-X state, allocates an exclusive vector slot, programs physical MSI address/data,
/// and verifies every programmed register readback before reporting success. Rolls back (and
/// quarantines the slot if disable readback cannot be verified) on any mismatch or missing device.
pub fn attach_and_verify_pci_msi<IO: PciMsiConfigIo>(
    io: &mut IO,
    slots: &mut DriverMsiSlotTable,
    bdf: (u8, u8, u8),
    cfg: &[u8; 256],
    target_apic_id: u32,
    vector_base: u8,
) -> Result<(PciMsiCapability, usize, u8), MsiAttachError> {
    let cap = parse_pci_msi_capability(cfg).map_err(MsiAttachError::FailedClean)?;
    let slot = slots
        .try_allocate(bdf)
        .map_err(MsiAttachError::FailedClean)?;
    let Some(vector) = vector_base.checked_add(slot as u8) else {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI MSI IDT vector overflow",
        )));
    };
    let prog = match build_pci_msi_program(cap, target_apic_id, vector) {
        Ok(p) => p,
        Err(err) => {
            slots.release(slot, bdf);
            return Err(MsiAttachError::FailedClean(err));
        }
    };

    let ctrl_off = cap.cap_offset + 2;
    let orig_ctrl = io.read_cfg16(ctrl_off);
    if io.read_cfg16(0x00) == 0xFFFF || orig_ctrl == 0xFFFF {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI function vanished before MSI programming",
        )));
    }
    if (orig_ctrl & MSI_CTRL_ENABLE) != 0 {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI function already has MSI enabled",
        )));
    }

    let base_ctrl = orig_ctrl & !(MSI_CTRL_ENABLE | MSI_CTRL_MME_MASK);
    io.write_cfg16(ctrl_off, base_ctrl);
    io.write_cfg32(cap.cap_offset + 4, prog.addr_lo);
    if cap.is_64bit {
        io.write_cfg32(cap.cap_offset + 8, prog.addr_hi);
    }
    io.write_cfg16(cap.data_offset(), prog.data);
    if let Some(mask_off) = cap.mask_offset() {
        io.write_cfg32(mask_off, 0);
    }
    io.clear_slot_counter(slot);
    io.write_cfg16(ctrl_off, base_ctrl | MSI_CTRL_ENABLE);

    // Read back and verify every programmed MSI field before reporting success.
    let rb_addr_lo = io.read_cfg32(cap.cap_offset + 4);
    let rb_addr_hi = if cap.is_64bit {
        io.read_cfg32(cap.cap_offset + 8)
    } else {
        0
    };
    let rb_data = io.read_cfg16(cap.data_offset());
    let rb_mask_ok = cap
        .mask_offset()
        .is_none_or(|mask_off| (io.read_cfg32(mask_off) & 1) == 0);
    let rb_ctrl = io.read_cfg16(ctrl_off);
    let live = io.read_cfg16(0x00) != 0xFFFF;
    let verified = live
        && rb_addr_lo == prog.addr_lo
        && rb_addr_hi == prog.addr_hi
        && rb_data == prog.data
        && rb_mask_ok
        && rb_ctrl != 0xFFFF
        && (rb_ctrl & MSI_CTRL_ENABLE) != 0
        && (rb_ctrl & MSI_CTRL_MME_MASK) == 0;

    if verified {
        return Ok((cap, slot, vector));
    }

    let mut detail = String::with_capacity(144);
    detail.push_str("PCI ");
    push_bdf_hex(&mut detail, bdf.0, bdf.1, bdf.2);
    detail.push_str(" MSI readback verification failed (live=");
    detail.push_str(if live { "true" } else { "false" });
    detail.push_str(" addr=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_addr_hi));
    detail.push(':');
    push_hex_u64_prefixed(&mut detail, u64::from(rb_addr_lo));
    detail.push_str(" data=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_data));
    detail.push_str(" ctrl=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_ctrl));
    detail.push_str(" mask_ok=");
    detail.push_str(if rb_mask_ok { "true" } else { "false" });
    detail.push(')');
    let silenced = disable_and_verify_pci_msi(io, cap);
    io.clear_slot_counter(slot);
    if silenced {
        slots.release(slot, bdf);
        Err(MsiAttachError::FailedClean(detail))
    } else {
        slots.quarantine(slot, bdf);
        detail.push_str("; MSI disable readback failed, vector slot quarantined");
        Err(MsiAttachError::FailedQuarantined(detail))
    }
}

/// Hardware PCI configuration and MMIO table access required for verified MSI-X attach/teardown.
pub trait PciMsixTableIo: PciMsiConfigIo {
    fn read_table32(&mut self, entry: u16, dword_index: u8) -> u32;
    fn write_table32(&mut self, entry: u16, dword_index: u8, val: u32);
}

/// Disables PCIe MSI-X (sets `Function Mask`, masks vector 0 in the MSI-X table, and clears
/// `MSI-X Enable`), verifying every readback before returning `true`.
pub fn disable_and_verify_pci_msix<IO: PciMsixTableIo>(
    io: &mut IO,
    cap: PciMsixCapability,
) -> bool {
    if io.read_cfg16(0x00) == 0xFFFF {
        return false;
    }
    let ctrl_off = cap.cap_offset + 2;
    let ctrl = io.read_cfg16(ctrl_off);
    if ctrl == 0xFFFF {
        return false;
    }
    io.write_cfg16(ctrl_off, ctrl | MSIX_CTRL_FUNCTION_MASK);
    io.write_table32(0, 3, MSIX_ENTRY_MASK_BIT);
    io.write_cfg16(
        ctrl_off,
        (ctrl & !MSIX_CTRL_ENABLE) | MSIX_CTRL_FUNCTION_MASK,
    );
    let rb_ctrl = io.read_cfg16(ctrl_off);
    let rb_vec0 = io.read_table32(0, 3);
    if rb_ctrl == 0xFFFF
        || (rb_ctrl & MSIX_CTRL_ENABLE) != 0
        || (rb_ctrl & MSIX_CTRL_FUNCTION_MASK) == 0
        || rb_vec0 == u32::MAX
        || (rb_vec0 & MSIX_ENTRY_MASK_BIT) == 0
    {
        return false;
    }
    io.read_cfg16(0x00) != 0xFFFF
}

/// Programs PCIe MSI-X vector 0 targeting `target_apic_id` and a freshly allocated host IDT vector
/// slot, masks all other table entries (`1..table_size`), enables MSI-X, and verifies every
/// config and MMIO table readback before returning success. Rolls back (and quarantines the slot
/// if disable readbacks cannot be verified) on any mismatch or vanished device.
pub fn attach_and_verify_pci_msix<IO: PciMsixTableIo>(
    io: &mut IO,
    slots: &mut DriverMsiSlotTable,
    bdf: (u8, u8, u8),
    cap: PciMsixCapability,
    target_apic_id: u32,
    vector_base: u8,
) -> Result<(usize, u8), MsiAttachError> {
    if target_apic_id >= 0xFF {
        return Err(MsiAttachError::FailedClean(err_invalid_apic_id(
            target_apic_id,
        )));
    }
    let slot = slots
        .try_allocate(bdf)
        .map_err(MsiAttachError::FailedClean)?;
    let Some(vector) = vector_base.checked_add(slot as u8) else {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI MSI-X IDT vector overflow",
        )));
    };
    if vector < 0x20 || vector == 0xFF {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(err_invalid_msi_vector(
            "MSI-X", vector,
        )));
    }
    let addr_lo = 0xFEE0_0000u32 | (target_apic_id << 12);
    let addr_hi = 0u32;
    let data = u32::from(vector);

    let ctrl_off = cap.cap_offset + 2;
    let orig_ctrl = io.read_cfg16(ctrl_off);
    if io.read_cfg16(0x00) == 0xFFFF || orig_ctrl == 0xFFFF {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI function vanished before MSI-X programming",
        )));
    }
    if (orig_ctrl & MSIX_CTRL_ENABLE) != 0 {
        slots.release(slot, bdf);
        return Err(MsiAttachError::FailedClean(String::from(
            "PCI function already has MSI-X enabled",
        )));
    }

    // Enable MSI-X with Function Mask asserted so every table entry is initialized AND verified
    // before delivery is ever unmasked.
    let masked_ctrl = (orig_ctrl & !(MSIX_CTRL_ENABLE | MSIX_CTRL_FUNCTION_MASK))
        | MSIX_CTRL_ENABLE
        | MSIX_CTRL_FUNCTION_MASK;
    io.write_cfg16(ctrl_off, masked_ctrl);
    for entry in 0..cap.table_size {
        io.write_table32(entry, 3, MSIX_ENTRY_MASK_BIT);
    }
    io.write_table32(0, 0, addr_lo);
    io.write_table32(0, 1, addr_hi);
    io.write_table32(0, 2, data);

    // Verify routing + every entry mask strictly while Function Mask is still asserted.
    let rb_addr_lo = io.read_table32(0, 0);
    let rb_addr_hi = io.read_table32(0, 1);
    let rb_data = io.read_table32(0, 2);
    let rb_vec0_masked = io.read_table32(0, 3);
    let mut others_masked = true;
    for entry in 1..cap.table_size {
        let v = io.read_table32(entry, 3);
        if v == u32::MAX || (v & MSIX_ENTRY_MASK_BIT) == 0 {
            others_masked = false;
            break;
        }
    }
    let rb_ctrl_masked = io.read_cfg16(ctrl_off);
    let pre_live = io.read_cfg16(0x00) != 0xFFFF;
    let pre_verified = pre_live
        && rb_addr_lo == addr_lo
        && rb_addr_hi == addr_hi
        && rb_data == data
        && rb_vec0_masked != u32::MAX
        && (rb_vec0_masked & MSIX_ENTRY_MASK_BIT) != 0
        && others_masked
        && rb_ctrl_masked != 0xFFFF
        && (rb_ctrl_masked & (MSIX_CTRL_ENABLE | MSIX_CTRL_FUNCTION_MASK))
            == (MSIX_CTRL_ENABLE | MSIX_CTRL_FUNCTION_MASK);

    let (live, rb_vec_ctrl, rb_ctrl, verified) = if pre_verified {
        io.clear_slot_counter(slot);
        io.write_table32(0, 3, 0);
        io.write_cfg16(ctrl_off, masked_ctrl & !MSIX_CTRL_FUNCTION_MASK);
        let rb_vec_ctrl = io.read_table32(0, 3);
        let rb_ctrl = io.read_cfg16(ctrl_off);
        let live = io.read_cfg16(0x00) != 0xFFFF;
        let ok = live
            && rb_vec_ctrl != u32::MAX
            && (rb_vec_ctrl & MSIX_ENTRY_MASK_BIT) == 0
            && rb_ctrl != 0xFFFF
            && (rb_ctrl & MSIX_CTRL_ENABLE) != 0
            && (rb_ctrl & MSIX_CTRL_FUNCTION_MASK) == 0;
        (live, rb_vec_ctrl, rb_ctrl, ok)
    } else {
        (pre_live, rb_vec0_masked, rb_ctrl_masked, false)
    };

    if verified {
        return Ok((slot, vector));
    }

    let mut detail = String::with_capacity(192);
    detail.push_str("PCI ");
    push_bdf_hex(&mut detail, bdf.0, bdf.1, bdf.2);
    detail.push_str(" MSI-X readback verification failed (live=");
    detail.push_str(if live { "true" } else { "false" });
    detail.push_str(" pre_ok=");
    detail.push_str(if pre_verified { "true" } else { "false" });
    detail.push_str(" others_masked=");
    detail.push_str(if others_masked { "true" } else { "false" });
    detail.push_str(" addr=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_addr_hi));
    detail.push(':');
    push_hex_u64_prefixed(&mut detail, u64::from(rb_addr_lo));
    detail.push_str(" data=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_data));
    detail.push_str(" vec_ctrl=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_vec_ctrl));
    detail.push_str(" ctrl=");
    push_hex_u64_prefixed(&mut detail, u64::from(rb_ctrl));
    detail.push(')');
    let silenced = disable_and_verify_pci_msix(io, cap);
    io.clear_slot_counter(slot);
    if silenced {
        slots.release(slot, bdf);
        Err(MsiAttachError::FailedClean(detail))
    } else {
        slots.quarantine(slot, bdf);
        detail.push_str("; MSI-X disable readback failed, vector slot quarantined");
        Err(MsiAttachError::FailedQuarantined(detail))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MsiSlotState {
    Free,
    Allocated((u8, u8, u8)),
    Quarantined((u8, u8, u8)),
}

/// Tracks allocation and permanent quarantine of the 16 host IDT vector slots reserved for isolated
/// Ring-3 PCI drivers. Quarantined slots are never reused until reboot so an undrained PCI function
/// can never inject a late MSI into another driver's vector slot.
#[derive(Clone, Debug)]
pub struct DriverMsiSlotTable {
    slots: [MsiSlotState; DRIVER_MSI_SLOT_COUNT],
}

impl Default for DriverMsiSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DriverMsiSlotTable {
    pub const fn new() -> Self {
        Self {
            slots: [MsiSlotState::Free; DRIVER_MSI_SLOT_COUNT],
        }
    }

    pub fn try_allocate(&mut self, bdf: (u8, u8, u8)) -> Result<usize, String> {
        if self.slots.iter().any(|s| {
            matches!(
                *s,
                MsiSlotState::Allocated(existing) | MsiSlotState::Quarantined(existing) if existing == bdf
            )
        }) {
            return Err(err_pci_bdf_msg(
                "PCI ",
                bdf.0,
                bdf.1,
                bdf.2,
                " already owns or quarantined an MSI slot",
            ));
        }
        let Some(slot) = self.slots.iter().position(|s| *s == MsiSlotState::Free) else {
            return Err(String::from(
                "all isolated PCI driver MSI vector slots are in use or quarantined",
            ));
        };
        self.slots[slot] = MsiSlotState::Allocated(bdf);
        Ok(slot)
    }

    pub fn release(&mut self, slot: usize, bdf: (u8, u8, u8)) -> bool {
        if let Some(entry) = self.slots.get_mut(slot)
            && *entry == MsiSlotState::Allocated(bdf)
        {
            *entry = MsiSlotState::Free;
            return true;
        }
        false
    }

    pub fn quarantine(&mut self, slot: usize, bdf: (u8, u8, u8)) {
        if let Some(entry) = self.slots.get_mut(slot)
            && *entry == MsiSlotState::Allocated(bdf)
        {
            *entry = MsiSlotState::Quarantined(bdf);
        }
    }

    pub fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, MsiSlotState::Allocated(_)))
            .count()
    }

    pub fn quarantined_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, MsiSlotState::Quarantined(_)))
            .count()
    }
}

/// Kernel-observed drain evidence for an isolated Ring-3 PCI DMA driver at teardown.
///
/// Untrusted Ring-3 `exit_code == 0` is NEVER treated as proof that a legacy non-PCIe DMA engine
/// is idle; teardown requires either hardware PCIe `Transactions Pending`, zero MMIO writes while
/// Bus Master was enabled, or a kernel-verified bounded device-idle probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyDrainEvidence {
    /// Hardware exposes PCIe `Transactions Pending` (checked directly by `quiesce_dma`).
    PcieHardware,
    /// Legacy non-PCIe device never received an MMIO write while Bus Master was enabled.
    NoMmioWrites,
    /// Bounded kernel-side idle probe verified the legacy device's DMA engine is idle after
    /// disabling Bus Master (only permitted on clean exit).
    VerifiedIdle,
    /// Legacy non-PCIe device had MMIO writes and drain could not be verified (abnormal exit,
    /// unknown device without a kernel idle probe, or timed-out idle probe).
    Unverified,
}

/// Fail-closed teardown policy selected for an isolated Ring-3 PCI DMA driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverTeardownAction {
    /// Proceed with standard hardware quiesce (+ FLR when supported) and reclaim if clean.
    QuiesceAndRelease,
    /// Drain cannot be verified: keep AMD-Vi active and permanently quarantine domain, PCI
    /// function, and mapped DMA pages until reboot.
    QuarantineUnverifiedDrain,
}

/// Selects whether isolated PCI driver teardown may proceed to hardware quiesce/release or must
/// immediately quarantine an unverified DMA drain.
pub const fn driver_teardown_action(evidence: LegacyDrainEvidence) -> DriverTeardownAction {
    match evidence {
        LegacyDrainEvidence::PcieHardware
        | LegacyDrainEvidence::NoMmioWrites
        | LegacyDrainEvidence::VerifiedIdle => DriverTeardownAction::QuiesceAndRelease,
        LegacyDrainEvidence::Unverified => DriverTeardownAction::QuarantineUnverifiedDrain,
    }
}

/// Evaluates [`LegacyDrainEvidence`] from PCIe capability presence, MMIO write count, termination
/// kind, and the result of any bounded kernel-side legacy idle probe.
pub const fn classify_driver_drain_evidence(
    pcie_cap_present: bool,
    mmio_writes: u64,
    abnormal_termination: bool,
    kernel_verified_legacy_idle: bool,
) -> LegacyDrainEvidence {
    if pcie_cap_present {
        LegacyDrainEvidence::PcieHardware
    } else if mmio_writes == 0 {
        LegacyDrainEvidence::NoMmioWrites
    } else if !abnormal_termination && kernel_verified_legacy_idle {
        LegacyDrainEvidence::VerifiedIdle
    } else {
        LegacyDrainEvidence::Unverified
    }
}

/// ACPI `DMAR` (Intel VT-d) remapping structure types.
pub const DMAR_TYPE_DRHD: u16 = 0;
pub const DMAR_TYPE_RMRR: u16 = 1;
pub const DMAR_TYPE_ATSR: u16 = 2;
pub const DMAR_TYPE_RHSA: u16 = 3;
pub const DMAR_TYPE_ANDD: u16 = 4;
pub const DMAR_TYPE_SATC: u16 = 5;

/// Parsed Intel VT-d ACPI `DMAR` Device Scope entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmarDeviceScope {
    pub scope_type: u8,
    pub enum_id: u8,
    pub start_bus: u8,
    pub path: Vec<(u8, u8)>,
}

/// Parsed Intel VT-d ACPI `DMAR` DMA Remapping Hardware Unit Definition (`DRHD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmarDrhd {
    pub flags: u8,
    pub include_pci_all: bool,
    pub size_bytes: u64,
    pub segment: u16,
    pub register_base: u64,
    pub scopes: Vec<DmarDeviceScope>,
}

/// Parsed Intel VT-d ACPI `DMAR` Reserved Memory Region Reporting (`RMRR`) entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmarRmrr {
    pub segment: u16,
    pub base_addr: u64,
    pub limit_addr: u64,
    pub scopes: Vec<DmarDeviceScope>,
}

/// Parsed Intel VT-d ACPI `DMAR` table summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmarTable {
    pub len: usize,
    pub host_addr_width: u8,
    pub flags: u8,
    pub intr_remap: bool,
    pub x2apic_opt_out: bool,
    pub drhds: Vec<DmarDrhd>,
    pub rmrrs: Vec<DmarRmrr>,
    pub other_structures: usize,
}

/// Decoded snapshot of Intel VT-d DRHD MMIO capability and global status registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtdRegSnapshot {
    pub ver: u32,
    pub cap: u64,
    pub ecap: u64,
    pub gsts: u32,
}

impl VtdRegSnapshot {
    pub const fn ver_major(self) -> u8 {
        ((self.ver >> 4) & 0x0F) as u8
    }

    pub const fn ver_minor(self) -> u8 {
        (self.ver & 0x0F) as u8
    }

    /// Number of hardware-supported VT-d domains (`2^(4 + 2*ND)`).
    pub const fn ndoms(self) -> u32 {
        let nd = (self.cap & 0x7) as u32;
        if nd > 6 { 0 } else { 1u32 << (4 + 2 * nd) }
    }

    /// Supported Adjusted Guest Address Widths bitmask (`bit 1 = 39-bit`, `bit 2 = 48-bit`, `bit 3 = 57-bit`).
    pub const fn sagaw(self) -> u8 {
        ((self.cap >> 8) & 0x1F) as u8
    }

    /// Maximum Guest Address Width (`MGAW + 1`).
    pub const fn mgaw(self) -> u8 {
        (((self.cap >> 16) & 0x3F) + 1) as u8
    }

    /// Whether Queued Invalidation (`ECAP.QI`) is supported.
    pub const fn qi_supported(self) -> bool {
        (self.ecap & (1 << 1)) != 0
    }

    /// Whether Interrupt Remapping (`ECAP.IR`) is supported.
    pub const fn ir_supported(self) -> bool {
        (self.ecap & (1 << 3)) != 0
    }

    /// Whether DMA remapping translation (`GSTS.TES`) is currently enabled.
    pub const fn translation_enabled(self) -> bool {
        (self.gsts & (1 << 31)) != 0
    }

    /// Whether Queued Invalidation (`GSTS.QIES`) is currently enabled.
    pub const fn qi_enabled(self) -> bool {
        (self.gsts & (1 << 26)) != 0
    }

    /// Whether Interrupt Remapping (`GSTS.IRES`) is currently enabled.
    pub const fn ir_enabled(self) -> bool {
        (self.gsts & (1 << 25)) != 0
    }

    /// Whether Required Write-Buffer Flushing (`CAP.RWBF`) is set.
    pub const fn rwbf_required(self) -> bool {
        (self.cap & (1 << 4)) != 0
    }

    /// Byte offset of the first Primary Fault-Recording Register (`CAP.FRO * 16`).
    pub const fn fro_bytes(self) -> u64 {
        ((self.cap >> 24) & 0x3FF) * 16
    }

    /// Number of Primary Fault-Recording Registers (`CAP.NFR + 1`, range `1..=256`).
    pub const fn nfr_count(self) -> usize {
        (((self.cap >> 40) & 0xFF) as usize) + 1
    }

    /// Whether Drain Writes (`CAP.DWD`) is supported in IOTLB invalidation.
    pub const fn dwd_supported(self) -> bool {
        (self.cap & (1 << 54)) != 0
    }

    /// Whether Drain Reads (`CAP.DRD`) is supported in IOTLB invalidation.
    pub const fn drd_supported(self) -> bool {
        (self.cap & (1 << 55)) != 0
    }

    /// Whether hardware page-table walks are CPU-cache coherent (`ECAP.C`).
    pub const fn coherent_page_walk(self) -> bool {
        (self.ecap & (1 << 0)) != 0
    }

    /// Whether Pass-Through context translation (`ECAP.PT`) is supported.
    pub const fn pt_supported(self) -> bool {
        (self.ecap & (1 << 6)) != 0
    }

    /// Byte offset of the IOTLB invalidation register pair (`ECAP.IRO * 16`).
    pub const fn iro_bytes(self) -> u64 {
        ((self.ecap >> 8) & 0x3FF) * 16
    }
}

/// Intel VT-d Domain ID assigned to pass-through Context Entries (distinct from `DRIVER_PCI_DOMID`).
pub const VTD_PASSTHROUGH_DOMID: u16 = 1;
/// Intel VT-d Context Entry Address Width encoding for 3-level 39-bit SLPT (`SAGAW` bit 1).
pub const VTD_AW_39BIT: u8 = 0b001;
/// Intel VT-d Context Entry Address Width encoding for 4-level 48-bit SLPT (`SAGAW` bit 2).
pub const VTD_AW_48BIT: u8 = 0b010;

/// Encodes a 128-bit Intel VT-d Root Entry pointing to a 4 KiB-aligned Context Table.
pub const fn vtd_root_entry(ctx_table_pa: u64) -> [u64; 2] {
    [(ctx_table_pa & ADDR_MASK_4K) | 1, 0]
}

/// Encodes a 128-bit Intel VT-d Pass-Through Context Entry (`T = 0b10`, `Present = 1`, `DID = 1`).
pub const fn vtd_context_passthrough(aw: u8) -> [u64; 2] {
    [
        (0b10u64 << 2) | 1,
        ((VTD_PASSTHROUGH_DOMID as u64) << 8) | ((aw as u64) & 0x07),
    ]
}

/// Encodes a 128-bit Intel VT-d isolated Second-Level Page Table Context Entry (`T = 0b00`, `Present = 1`).
pub const fn vtd_context_slpt(slpt_root_pa: u64, domid: u16, aw: u8) -> [u64; 2] {
    [
        (slpt_root_pa & ADDR_MASK_4K) | 1,
        ((domid as u64) << 8) | ((aw as u64) & 0x07),
    ]
}

/// Encodes an Intel VT-d non-leaf Second-Level Page Table branch entry (`R | W`).
pub const fn vtd_slpt_branch(next_pa: u64) -> u64 {
    (next_pa & ADDR_MASK_4K) | 0x3
}

/// Encodes an Intel VT-d 4 KiB Second-Level Page Table leaf PTE (`R | W`).
pub const fn vtd_slpt_leaf_4k(hpa: u64) -> u64 {
    (hpa & ADDR_MASK_4K) | 0x3
}

/// Returns whether a 128-bit Intel VT-d Primary Fault Recording Register (`FRCD`) snapshot records
/// a fault (`F = 1`, `FR != 0`) raised by requester `expected_devid` (`SID == expected_devid`).
pub const fn vtd_frcd_matches_devid(frcd: [u32; 4], expected_devid: u16) -> bool {
    let fault_set = ((frcd[3] >> 31) & 1) != 0;
    let fault_reason = (frcd[3] & 0xFF) as u8;
    let source_id = (frcd[2] & 0xFFFF) as u16;
    fault_set && fault_reason != 0 && source_id == expected_devid
}

/// Extracts persistent enable bits from Intel VT-d `GSTS` (`TES | QIES | IRES | CFIS`) so writing
/// `GCMD` never accidentally re-triggers one-shot actions (`SRTP`, `WBF`, `SIRTP`, `SFL`).
pub const fn vtd_gcmd_base_from_gsts(gsts: u32) -> u32 {
    gsts & ((1u32 << 31) | (1u32 << 26) | (1u32 << 25) | (1u32 << 23))
}

/// Validated Intel VT-d DRHD configuration required to isolate a Ring-3 PCI driver function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtdDriverUnitConfig {
    pub register_base: u64,
    pub size_bytes: u64,
    pub host_addr_width: u8,
    pub aw: u8,
    pub slpt_levels: u8,
    pub fro_bytes: u64,
    pub nfr_count: usize,
    pub iro_bytes: u64,
    pub rwbf: bool,
    pub coherent: bool,
    pub dwd: bool,
    pub drd: bool,
}

#[cold]
fn err_vtd_range_msg(
    kind: &str,
    start: u64,
    end: u64,
    mid: &str,
    a: u64,
    b: Option<u64>,
    end_paren: bool,
) -> String {
    let mut s = String::with_capacity(96);
    s.push_str(kind);
    push_hex_u64_prefixed(&mut s, start);
    s.push_str("..");
    push_hex_u64_prefixed(&mut s, end);
    s.push_str(mid);
    push_hex_u64_prefixed(&mut s, a);
    if let Some(v) = b {
        s.push_str("..");
        push_hex_u64_prefixed(&mut s, v);
    }
    if end_paren {
        s.push(')');
    }
    s
}

/// Validates that one Intel VT-d DRHD unit and its live MMIO snapshot satisfy every safety
/// requirement for fail-closed 4 KiB per-driver isolation with pass-through for host devices.
pub fn validate_vtd_unit_for_driver_isolation(
    drhd: &DmarDrhd,
    regs: VtdRegSnapshot,
    host_addr_width: u8,
) -> Result<VtdDriverUnitConfig, String> {
    if drhd.segment != 0 {
        let mut s = String::with_capacity(64);
        s.push_str("Intel VT-d DRHD segment ");
        push_u64_dec(&mut s, u64::from(drhd.segment));
        s.push_str(" unsupported for per-driver isolation");
        return Err(s);
    }
    if regs.ver == 0 || regs.ver == u32::MAX || regs.cap == u64::MAX || regs.ecap == u64::MAX {
        return Err(String::from("Intel VT-d DRHD MMIO registers unreadable"));
    }
    if regs.translation_enabled() {
        return Err(String::from(
            "Intel VT-d translation already active before attach",
        ));
    }
    if regs.qi_enabled() {
        return Err(String::from(
            "Intel VT-d Queued Invalidation already active; register invalidation unavailable",
        ));
    }
    if regs.ir_enabled() {
        return Err(String::from(
            "Intel VT-d Interrupt Remapping already active; physical MSI path unavailable",
        ));
    }
    if !regs.pt_supported() {
        return Err(String::from(
            "Intel VT-d DRHD lacks ECAP.PT pass-through support for host devices",
        ));
    }
    if regs.ndoms() <= u32::from(DRIVER_PCI_DOMID) {
        let mut s = String::with_capacity(64);
        s.push_str("Intel VT-d DRHD domain count ");
        push_u64_dec(&mut s, u64::from(regs.ndoms()));
        s.push_str(" too small for driver domain ");
        push_u64_dec(&mut s, u64::from(DRIVER_PCI_DOMID));
        return Err(s);
    }
    if !(39..=64).contains(&host_addr_width) {
        return Err(err_invalid_host_addr_width(host_addr_width));
    }
    let sagaw = regs.sagaw();
    let (aw, slpt_levels) = if (sagaw & (1 << 2)) != 0 {
        (VTD_AW_48BIT, 4)
    } else if (sagaw & (1 << 1)) != 0 {
        (VTD_AW_39BIT, 3)
    } else {
        let mut s = String::with_capacity(72);
        s.push_str("Intel VT-d DRHD SAGAW ");
        push_hex_u64_prefixed(&mut s, u64::from(sagaw));
        s.push_str(" lacks 39-bit or 48-bit page-table support");
        return Err(s);
    };
    let mapped_window = drhd.size_bytes.min(64 * 1024);
    let fro_bytes = regs.fro_bytes();
    let nfr_count = regs.nfr_count();
    let frcd_end = fro_bytes
        .checked_add((nfr_count as u64) * 16)
        .ok_or_else(|| String::from("Intel VT-d FRO/NFR register range overflow"))?;
    if fro_bytes < 0x40 || frcd_end > mapped_window {
        return Err(err_vtd_range_msg(
            "Intel VT-d fault register range ",
            fro_bytes,
            frcd_end,
            " outside DRHD window (",
            mapped_window,
            None,
            true,
        ));
    }
    let iro_bytes = regs.iro_bytes();
    let iro_end = iro_bytes
        .checked_add(16)
        .ok_or_else(|| String::from("Intel VT-d IRO register range overflow"))?;
    if iro_bytes < 0x40 || iro_end > mapped_window {
        return Err(err_vtd_range_msg(
            "Intel VT-d IOTLB register range ",
            iro_bytes,
            iro_end,
            " outside DRHD window (",
            mapped_window,
            None,
            true,
        ));
    }
    if fro_bytes < iro_end && iro_bytes < frcd_end {
        return Err(err_vtd_range_msg(
            "Intel VT-d fault register range ",
            fro_bytes,
            frcd_end,
            " overlaps IOTLB range ",
            iro_bytes,
            Some(iro_end),
            false,
        ));
    }
    Ok(VtdDriverUnitConfig {
        register_base: drhd.register_base,
        size_bytes: drhd.size_bytes,
        host_addr_width,
        aw,
        slpt_levels,
        fro_bytes,
        nfr_count,
        iro_bytes,
        rwbf: regs.rwbf_required(),
        coherent: regs.coherent_page_walk(),
        dwd: regs.dwd_supported(),
        drd: regs.drd_supported(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DmarScopeMatch {
    Matched,
    NotMatched,
    Unresolvable,
}

/// Zero-allocation summary returned by [`select_vtd_drhd_from_raw_dmar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmarDrhdInfo {
    pub index: usize,
    pub flags: u8,
    pub include_pci_all: bool,
    pub size_bytes: u64,
    pub segment: u16,
    pub register_base: u64,
    pub host_addr_width: u8,
    pub intr_remap: bool,
    pub x2apic_opt_out: bool,
}

fn match_dmar_scope_hops(
    scope_type: u8,
    start_bus: u8,
    mut hops: impl ExactSizeIterator<Item = (u8, u8)>,
    (bus, dev, func): (u8, u8, u8),
    read_bridge: &impl Fn(u8, u8, u8) -> Option<(u8, u8)>,
) -> DmarScopeMatch {
    let path_len = hops.len();
    match scope_type {
        1 => {
            if path_len == 0 {
                return DmarScopeMatch::Unresolvable;
            }
            if path_len == 1 {
                let Some(first) = hops.next() else {
                    return DmarScopeMatch::Unresolvable;
                };
                return if start_bus == bus && first == (dev, func) {
                    DmarScopeMatch::Matched
                } else {
                    DmarScopeMatch::NotMatched
                };
            }
            let mut cur_bus = start_bus;
            let mut window: Option<(u8, u8)> = None;
            for _ in 0..(path_len - 1) {
                let Some((bdev, bfunc)) = hops.next() else {
                    return DmarScopeMatch::Unresolvable;
                };
                let Some((sec, sub)) = read_bridge(cur_bus, bdev, bfunc) else {
                    return if bus == 0 && start_bus == 0 {
                        DmarScopeMatch::NotMatched
                    } else {
                        DmarScopeMatch::Unresolvable
                    };
                };
                if sec <= cur_bus || sub < sec {
                    return DmarScopeMatch::Unresolvable;
                }
                if let Some((psec, psub)) = window
                    && (sec < psec || sub > psub)
                {
                    return DmarScopeMatch::Unresolvable;
                }
                window = Some((sec, sub));
                cur_bus = sec;
            }
            let Some((edev, efunc)) = hops.next() else {
                return DmarScopeMatch::Unresolvable;
            };
            if (cur_bus, edev, efunc) == (bus, dev, func) {
                DmarScopeMatch::Matched
            } else {
                DmarScopeMatch::NotMatched
            }
        }
        2 => {
            if path_len == 0 {
                return DmarScopeMatch::Unresolvable;
            }
            let mut cur_bus = start_bus;
            let mut window: Option<(u8, u8)> = None;
            for (bdev, bfunc) in hops {
                let Some((sec, sub)) = read_bridge(cur_bus, bdev, bfunc) else {
                    return if bus == 0 && start_bus != 0 {
                        DmarScopeMatch::NotMatched
                    } else if start_bus == bus || bus != 0 {
                        DmarScopeMatch::Unresolvable
                    } else {
                        DmarScopeMatch::NotMatched
                    };
                };
                if sec <= cur_bus || sub < sec {
                    return DmarScopeMatch::Unresolvable;
                }
                if let Some((psec, psub)) = window
                    && (sec < psec || sub > psub)
                {
                    return DmarScopeMatch::Unresolvable;
                }
                window = Some((sec, sub));
                cur_bus = sec;
            }
            match window {
                Some((sec, sub)) if (sec..=sub).contains(&bus) => DmarScopeMatch::Matched,
                Some(_) => DmarScopeMatch::NotMatched,
                None => DmarScopeMatch::Unresolvable,
            }
        }
        _ => DmarScopeMatch::NotMatched,
    }
}

fn match_dmar_scope(
    scope: &DmarDeviceScope,
    bus: u8,
    dev: u8,
    func: u8,
    read_bridge: &impl Fn(u8, u8, u8) -> Option<(u8, u8)>,
) -> DmarScopeMatch {
    match_dmar_scope_hops(
        scope.scope_type,
        scope.start_bus,
        scope.path.iter().copied(),
        (bus, dev, func),
        read_bridge,
    )
}

/// Returns whether any segment-0 firmware `RMRR` entry covers or conservatively overlaps `(bus, dev, func)`,
/// resolving PCI-to-PCI bridge bus windows via `read_bridge(bus, dev, func) -> Option<(secondary, subordinate)>`.
pub fn dmar_rmrr_conflicts_bdf_with_bridges(
    table: &DmarTable,
    bus: u8,
    dev: u8,
    func: u8,
    read_bridge: impl Fn(u8, u8, u8) -> Option<(u8, u8)>,
) -> bool {
    for rmrr in &table.rmrrs {
        if rmrr.segment != 0 {
            continue;
        }
        for scope in &rmrr.scopes {
            match match_dmar_scope(scope, bus, dev, func, &read_bridge) {
                DmarScopeMatch::Matched | DmarScopeMatch::Unresolvable => return true,
                DmarScopeMatch::NotMatched => {}
            }
        }
    }
    false
}

/// Returns whether any segment-0 firmware `RMRR` entry covers or conservatively overlaps `(bus, dev, func)`.
pub fn dmar_rmrr_conflicts_bdf(table: &DmarTable, bus: u8, dev: u8, func: u8) -> bool {
    dmar_rmrr_conflicts_bdf_with_bridges(table, bus, dev, func, |_, _, _| None)
}

/// Selects the unique segment-0 Intel VT-d `DRHD` index owning PCI `(bus, dev, func)`, resolving
/// PCI-to-PCI bridge sub-hierarchy and multi-hop endpoint scopes via `read_bridge`.
/// Refuses BDFs covered by firmware `RMRR` regions or ambiguous/unresolvable DRHD scopes.
pub fn select_vtd_drhd_index_for_bdf_with_bridges(
    table: &DmarTable,
    bus: u8,
    dev: u8,
    func: u8,
    read_bridge: impl Fn(u8, u8, u8) -> Option<(u8, u8)>,
) -> Result<usize, String> {
    if dmar_rmrr_conflicts_bdf_with_bridges(table, bus, dev, func, &read_bridge) {
        return Err(err_pci_bdf_msg(
            "PCI ",
            bus,
            dev,
            func,
            " is covered by a firmware Intel VT-d RMRR region",
        ));
    }
    let mut explicit: Option<usize> = None;
    let mut catch_all: Option<usize> = None;
    for (idx, drhd) in table.drhds.iter().enumerate() {
        if drhd.segment != 0 {
            continue;
        }
        if drhd.include_pci_all {
            if catch_all.is_some() {
                return Err(String::from(
                    "ambiguous Intel VT-d DMAR: multiple segment-0 INCLUDE_PCI_ALL DRHDs",
                ));
            }
            catch_all = Some(idx);
            continue;
        }
        let mut matched = false;
        for scope in &drhd.scopes {
            match match_dmar_scope(scope, bus, dev, func, &read_bridge) {
                DmarScopeMatch::Matched => matched = true,
                DmarScopeMatch::NotMatched => {}
                DmarScopeMatch::Unresolvable => {
                    return Err(err_pci_bdf_msg(
                        "PCI ",
                        bus,
                        dev,
                        func,
                        " falls under a PCI bridge/sub-hierarchy DRHD scope unsupported for automatic selection",
                    ));
                }
            }
        }
        if matched {
            if explicit.is_some() {
                return Err(err_pci_bdf_msg(
                    "ambiguous Intel VT-d DRHD scope for PCI ",
                    bus,
                    dev,
                    func,
                    "",
                ));
            }
            explicit = Some(idx);
        }
    }
    if let Some(idx) = explicit {
        Ok(idx)
    } else if let Some(idx) = catch_all {
        Ok(idx)
    } else {
        Err(err_pci_bdf_msg(
            "no segment-0 Intel VT-d DRHD covers PCI ",
            bus,
            dev,
            func,
            "",
        ))
    }
}

/// Selects the unique segment-0 Intel VT-d `DRHD` index owning PCI `(bus, dev, func)`.
/// Refuses BDFs covered by firmware `RMRR` regions or ambiguous/unresolvable DRHD scopes.
pub fn select_vtd_drhd_index_for_bdf(
    table: &DmarTable,
    bus: u8,
    dev: u8,
    func: u8,
) -> Result<usize, String> {
    select_vtd_drhd_index_for_bdf_with_bridges(table, bus, dev, func, |_, _, _| None)
}

/// Verifies a driver DMA buffer or VT-d table physical span fits within both `host_addr_width`
/// and the 52-bit descriptor address mask (`ADDR_MASK_4K`).
pub fn validate_vtd_driver_dma_hpa_width(
    dma_hpa: u64,
    dma_bytes: usize,
    host_addr_width: u8,
) -> Result<(), String> {
    if !(39..=64).contains(&host_addr_width) {
        return Err(err_invalid_host_addr_width(host_addr_width));
    }
    if dma_bytes == 0 {
        return Ok(());
    }
    let end_hpa = dma_hpa
        .checked_add(dma_bytes as u64)
        .ok_or_else(|| String::from("Intel VT-d driver DMA physical end overflow"))?;
    let effective_bits = host_addr_width.min(52);
    let limit = 1u64 << u32::from(effective_bits);
    if end_hpa > limit {
        let mut s = String::with_capacity(96);
        s.push_str("driver DMA physical end ");
        push_hex_u64_prefixed(&mut s, end_hpa);
        s.push_str(" exceeds Intel VT-d ");
        push_u64_dec(&mut s, u64::from(effective_bits));
        s.push_str("-bit descriptor/HAW limit (");
        push_hex_u64_prefixed(&mut s, limit);
        s.push(')');
        return Err(s);
    }
    Ok(())
}

fn rd_le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd_le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn visit_dmar_scopes(
    raw: &[u8],
    mut visitor: impl FnMut(u8, u8, u8, &[[u8; 2]]) -> Result<(), String>,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < raw.len() {
        if pos + 6 > raw.len() {
            return Err(String::from(
                "truncated Intel VT-d DMAR device scope header",
            ));
        }
        let scope_type = raw[pos];
        let scope_len = usize::from(raw[pos + 1]);
        if scope_len < 6 || (scope_len - 6) % 2 != 0 || pos + scope_len > raw.len() {
            let mut s = String::with_capacity(64);
            s.push_str("invalid Intel VT-d DMAR device scope length ");
            push_u64_dec(&mut s, scope_len as u64);
            s.push_str(" at +");
            push_u64_dec(&mut s, pos as u64);
            return Err(s);
        }
        let enum_id = raw[pos + 4];
        let start_bus = raw[pos + 5];
        let pairs = raw[pos + 6..pos + scope_len].as_chunks::<2>().0;
        for &[dev, func] in pairs {
            if dev >= 32 || func >= 8 {
                return Err(err_hex_range_msg(
                    "invalid Intel VT-d DMAR device scope path (",
                    u64::from(dev),
                    ", ",
                    u64::from(func),
                    ")",
                ));
            }
        }
        visitor(scope_type, enum_id, start_bus, pairs)?;
        pos += scope_len;
    }
    Ok(())
}

fn parse_dmar_scopes(raw: &[u8]) -> Result<Vec<DmarDeviceScope>, String> {
    let mut scopes = Vec::with_capacity((raw.len() / 8).clamp(1, 8));
    visit_dmar_scopes(raw, |scope_type, enum_id, start_bus, pairs| {
        let mut path = Vec::with_capacity(pairs.len());
        for &[dev, func] in pairs {
            path.push((dev, func));
        }
        scopes.push(DmarDeviceScope {
            scope_type,
            enum_id,
            start_bus,
            path,
        });
        Ok(())
    })?;
    Ok(scopes)
}

fn validate_dmar_header(bytes: &[u8]) -> Result<(usize, u8, bool, bool), String> {
    if bytes.len() < 48 {
        let mut s = String::with_capacity(40);
        s.push_str("ACPI DMAR table truncated (");
        push_u64_dec(&mut s, bytes.len() as u64);
        s.push_str(" B)");
        return Err(s);
    }
    if &bytes[0..4] != b"DMAR" {
        return Err(String::from("ACPI table signature is not DMAR"));
    }
    let declared_len = rd_le32(bytes, 4) as usize;
    if declared_len < 48 || declared_len > bytes.len() {
        let mut s = String::with_capacity(64);
        s.push_str("ACPI DMAR declared length ");
        push_u64_dec(&mut s, declared_len as u64);
        s.push_str(" out of bounds (");
        push_u64_dec(&mut s, bytes.len() as u64);
        s.push_str(" B)");
        return Err(s);
    }
    let mut sum = 0u8;
    for &b in &bytes[..declared_len] {
        sum = sum.wrapping_add(b);
    }
    if sum != 0 {
        let mut s = String::with_capacity(36);
        s.push_str("ACPI DMAR checksum mismatch (");
        push_hex_u8_0x2(&mut s, sum);
        s.push(')');
        return Err(s);
    }
    let host_addr_width = bytes[36]
        .checked_add(1)
        .filter(|&w| (32..=64).contains(&w))
        .ok_or_else(|| {
            let mut s = String::with_capacity(44);
            s.push_str("invalid ACPI DMAR host address width ");
            push_u64_dec(&mut s, u64::from(bytes[36]));
            s
        })?;
    let flags = bytes[37];
    Ok((
        declared_len,
        host_addr_width,
        (flags & (1 << 0)) != 0,
        (flags & (1 << 1)) != 0,
    ))
}

fn parse_dmar_remapping_hdr(
    bytes: &[u8],
    off: usize,
    declared_len: usize,
) -> Result<(u16, usize), String> {
    if off + 4 > declared_len {
        let mut s = String::with_capacity(56);
        s.push_str("truncated ACPI DMAR remapping header at +");
        push_u64_dec(&mut s, off as u64);
        return Err(s);
    }
    let stype = rd_le16(bytes, off);
    let slen = usize::from(rd_le16(bytes, off + 2));
    if slen < 4 || off + slen > declared_len {
        let mut s = String::with_capacity(64);
        s.push_str("invalid ACPI DMAR structure type=");
        push_u64_dec(&mut s, u64::from(stype));
        s.push_str(" len=");
        push_u64_dec(&mut s, slen as u64);
        s.push_str(" at +");
        push_u64_dec(&mut s, off as u64);
        return Err(s);
    }
    Ok((stype, slen))
}

fn parse_dmar_drhd_fields(
    bytes: &[u8],
    off: usize,
    slen: usize,
) -> Result<(u8, u64, u16, u64), String> {
    if slen < 16 {
        let mut s = String::with_capacity(44);
        s.push_str("truncated ACPI DMAR DRHD entry (");
        push_u64_dec(&mut s, slen as u64);
        s.push_str(" B)");
        return Err(s);
    }
    let dflags = bytes[off + 4];
    let size_log2 = bytes[off + 5] & 0x0F;
    let size_bytes = 4096u64 << u32::from(size_log2);
    let segment = rd_le16(bytes, off + 6);
    let register_base = rd_le64(bytes, off + 8);
    if register_base == 0 || (register_base & 0xFFF) != 0 {
        let mut s = String::with_capacity(56);
        s.push_str("invalid Intel VT-d DRHD register base ");
        push_hex_u64_prefixed(&mut s, register_base);
        return Err(s);
    }
    Ok((dflags, size_bytes, segment, register_base))
}

fn parse_dmar_rmrr_fields(
    bytes: &[u8],
    off: usize,
    slen: usize,
) -> Result<(u16, u64, u64), String> {
    if slen < 24 {
        let mut s = String::with_capacity(44);
        s.push_str("truncated ACPI DMAR RMRR entry (");
        push_u64_dec(&mut s, slen as u64);
        s.push_str(" B)");
        return Err(s);
    }
    let segment = rd_le16(bytes, off + 6);
    let base_addr = rd_le64(bytes, off + 8);
    let limit_addr = rd_le64(bytes, off + 16);
    if limit_addr < base_addr {
        return Err(err_hex_range_msg(
            "invalid Intel VT-d RMRR range ",
            base_addr,
            "..",
            limit_addr,
            "",
        ));
    }
    Ok((segment, base_addr, limit_addr))
}

/// Validates raw ACPI `DMAR` bytes and selects the unique segment-0 DRHD unit for `(bus, dev, func)`
/// without any heap allocations for parsed units or scopes.
pub fn select_vtd_drhd_from_raw_dmar(
    bytes: &[u8],
    bus: u8,
    dev: u8,
    func: u8,
    read_bridge: impl Fn(u8, u8, u8) -> Option<(u8, u8)>,
) -> Result<DmarDrhdInfo, String> {
    let (declared_len, host_addr_width, intr_remap, x2apic_opt_out) = validate_dmar_header(bytes)?;
    let mut drhd_count = 0usize;
    let mut explicit: Option<DmarDrhdInfo> = None;
    let mut catch_all: Option<DmarDrhdInfo> = None;
    let mut dup_catch_all = false;
    let mut dup_explicit = false;
    let mut unresolvable = false;
    let mut rmrr_conflict = false;

    let mut off = 48usize;
    while off < declared_len {
        let (stype, slen) = parse_dmar_remapping_hdr(bytes, off, declared_len)?;
        match stype {
            DMAR_TYPE_DRHD => {
                let (dflags, size_bytes, segment, register_base) =
                    parse_dmar_drhd_fields(bytes, off, slen)?;
                let idx = drhd_count;
                drhd_count += 1;
                let include_pci_all = (dflags & 1) != 0;
                let info = DmarDrhdInfo {
                    index: idx,
                    flags: dflags,
                    include_pci_all,
                    size_bytes,
                    segment,
                    register_base,
                    host_addr_width,
                    intr_remap,
                    x2apic_opt_out,
                };
                if segment == 0 && include_pci_all {
                    if catch_all.is_some() {
                        dup_catch_all = true;
                    } else {
                        catch_all = Some(info);
                    }
                }
                let mut matched = false;
                visit_dmar_scopes(&bytes[off + 16..off + slen], |st, _eid, sb, pairs| {
                    if segment == 0 && !include_pci_all {
                        match match_dmar_scope_hops(
                            st,
                            sb,
                            pairs.iter().map(|&[d, f]| (d, f)),
                            (bus, dev, func),
                            &read_bridge,
                        ) {
                            DmarScopeMatch::Matched => matched = true,
                            DmarScopeMatch::NotMatched => {}
                            DmarScopeMatch::Unresolvable => unresolvable = true,
                        }
                    }
                    Ok(())
                })?;
                if segment == 0 && !include_pci_all && matched {
                    if explicit.is_some() {
                        dup_explicit = true;
                    } else {
                        explicit = Some(info);
                    }
                }
            }
            DMAR_TYPE_RMRR => {
                let (segment, _base_addr, _limit_addr) = parse_dmar_rmrr_fields(bytes, off, slen)?;
                visit_dmar_scopes(&bytes[off + 24..off + slen], |st, _eid, sb, pairs| {
                    if segment == 0 && !rmrr_conflict {
                        match match_dmar_scope_hops(
                            st,
                            sb,
                            pairs.iter().map(|&[d, f]| (d, f)),
                            (bus, dev, func),
                            &read_bridge,
                        ) {
                            DmarScopeMatch::Matched | DmarScopeMatch::Unresolvable => {
                                rmrr_conflict = true;
                            }
                            DmarScopeMatch::NotMatched => {}
                        }
                    }
                    Ok(())
                })?;
            }
            _ => {}
        }
        off += slen;
    }

    if drhd_count == 0 {
        return Err(String::from("ACPI DMAR contains no DRHD remapping units"));
    }
    if rmrr_conflict {
        return Err(err_pci_bdf_msg(
            "PCI ",
            bus,
            dev,
            func,
            " is covered by a firmware Intel VT-d RMRR region",
        ));
    }
    if dup_catch_all {
        return Err(String::from(
            "ambiguous Intel VT-d DMAR: multiple segment-0 INCLUDE_PCI_ALL DRHDs",
        ));
    }
    if unresolvable {
        return Err(err_pci_bdf_msg(
            "PCI ",
            bus,
            dev,
            func,
            " falls under a PCI bridge/sub-hierarchy DRHD scope unsupported for automatic selection",
        ));
    }
    if dup_explicit {
        return Err(err_pci_bdf_msg(
            "ambiguous Intel VT-d DRHD scope for PCI ",
            bus,
            dev,
            func,
            "",
        ));
    }
    explicit.or(catch_all).ok_or_else(|| {
        err_pci_bdf_msg(
            "no segment-0 Intel VT-d DRHD covers PCI ",
            bus,
            dev,
            func,
            "",
        )
    })
}

/// Parses and validates an ACPI `DMAR` table (Intel VT-d Specification Chapter 8).
pub fn parse_dmar(bytes: &[u8]) -> Result<DmarTable, String> {
    let (declared_len, host_addr_width, intr_remap, x2apic_opt_out) = validate_dmar_header(bytes)?;
    let flags = bytes[37];

    let mut drhds = Vec::with_capacity(2);
    let mut rmrrs = Vec::with_capacity(2);
    let mut other_structures = 0usize;
    let mut off = 48usize;
    while off < declared_len {
        let (stype, slen) = parse_dmar_remapping_hdr(bytes, off, declared_len)?;
        match stype {
            DMAR_TYPE_DRHD => {
                let (dflags, size_bytes, segment, register_base) =
                    parse_dmar_drhd_fields(bytes, off, slen)?;
                let scopes = parse_dmar_scopes(&bytes[off + 16..off + slen])?;
                drhds.push(DmarDrhd {
                    flags: dflags,
                    include_pci_all: (dflags & 1) != 0,
                    size_bytes,
                    segment,
                    register_base,
                    scopes,
                });
            }
            DMAR_TYPE_RMRR => {
                let (segment, base_addr, limit_addr) = parse_dmar_rmrr_fields(bytes, off, slen)?;
                let scopes = parse_dmar_scopes(&bytes[off + 24..off + slen])?;
                rmrrs.push(DmarRmrr {
                    segment,
                    base_addr,
                    limit_addr,
                    scopes,
                });
            }
            _ => {
                other_structures += 1;
            }
        }
        off += slen;
    }
    if drhds.is_empty() {
        return Err(String::from("ACPI DMAR contains no DRHD remapping units"));
    }
    Ok(DmarTable {
        len: declared_len,
        host_addr_width,
        flags,
        intr_remap,
        x2apic_opt_out,
        drhds,
        rmrrs,
        other_structures,
    })
}

/// Validates guest RAM alignment and capacity for 2 MiB AMD-Vi leaf mappings.
/// Returns the number of 2 MiB chunks to map.
pub fn validate_guest_span(guest_hpa: u64, guest_bytes: usize) -> Result<usize, String> {
    if (guest_hpa & 0x1F_FFFF) != 0 || guest_bytes < PAGE_SIZE_2M || (guest_bytes & 0x1F_FFFF) != 0
    {
        return Err(err_hex_range_msg(
            "guest RAM ",
            guest_hpa,
            " (",
            guest_bytes as u64,
            " B) must be 2 MiB aligned",
        ));
    }
    if guest_bytes > MAX_IOPT_BYTES {
        return Err(err_hex_range_msg(
            "guest RAM ",
            guest_bytes as u64,
            " B exceeds AMD-Vi IO page-table limit ",
            MAX_IOPT_BYTES as u64,
            " B",
        ));
    }
    if guest_hpa.checked_add(guest_bytes as u64).is_none() {
        return Err(err_hex_range_msg(
            "guest RAM ",
            guest_hpa,
            " + ",
            guest_bytes as u64,
            " overflows 64-bit physical address",
        ));
    }
    Ok(guest_bytes >> 21)
}

/// Hardware operations required by [`IsolationSession`].
pub trait IommuHardware {
    /// Returns whether AMD-Vi translation is already active before attach.
    fn is_enabled(&self) -> bool;
    /// Reads the 16-bit PCI Command register for `func`.
    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16;
    /// Writes the 16-bit PCI Command register for `func`.
    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16);
    /// Clears Bus Master, disables INTx, and drains PCIe `Transactions Pending` on `func`.
    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool;
    /// Executes PCIe FLR on `func`, restoring BARs/config while leaving `PCI_COMMAND = 0x0400`.
    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String>;
    /// Builds 2 MiB IO page tables, writes DTEs, saves AMD-Vi MMIO registers, and enables AMD-Vi.
    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String>;
    /// Issues DTE + IO page invalidations and waits for `COMPLETION_WAIT`.
    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool;
    /// Restores passthrough DTEs for every device ID in `devids`.
    fn write_passthrough_dtes(&mut self, devids: &[u16]);
    /// Reads AMD-Vi event log counts and first event entry, if any.
    fn read_event_log(&self) -> IommuEventLog;
    /// Returns whether the live AMD-Vi event ring contains an `IO_PAGE_FAULT` for `expected_devid`.
    fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        self.read_event_log()
            .first
            .is_some_and(|evt| is_io_page_fault_for(evt, expected_devid))
    }
    /// Writes the entries of the window into the live table, or removes them all.
    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String>;
    /// Zeroes all IO page-table pages so stale guest HPA entries cannot linger.
    fn clear_io_page_tables(&mut self);
    /// Restores the pre-attach AMD-Vi MMIO control, table, and ring registers.
    fn restore_iommu_registers(&mut self);
    /// Permanently quarantines `[guest_hpa, guest_hpa + guest_bytes)` so the arena never reuses it.
    ///
    /// Called on both explicit release and `Drop` whenever DMA drain, reset, or detach invalidation
    /// fails. AMD-Vi stays active and the domain busy lock stays held.
    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason);
    /// Releases the global AMD-Vi ownership lock (only called when teardown completed cleanly).
    fn release_busy_lock(&mut self);
}

const INLINE_SESSION_FUNCS: usize = 8;

struct InlineFuncs {
    inline: [(PciFuncInfo, u16); INLINE_SESSION_FUNCS],
    inline_devids: [u16; INLINE_SESSION_FUNCS],
    len: u8,
    overflow_funcs: Option<Vec<(PciFuncInfo, u16)>>,
    overflow_devids: Option<Vec<u16>>,
}

impl InlineFuncs {
    const DUMMY_FUNC: PciFuncInfo = PciFuncInfo {
        bus: 0,
        dev: 0,
        func: 0,
        vendor: 0,
        device: 0,
        flr_supported: false,
    };

    fn new() -> Self {
        Self {
            inline: [(Self::DUMMY_FUNC, 0); INLINE_SESSION_FUNCS],
            inline_devids: [0; INLINE_SESSION_FUNCS],
            len: 0,
            overflow_funcs: None,
            overflow_devids: None,
        }
    }

    fn push(&mut self, func: PciFuncInfo, saved_cmd: u16) {
        let devid = func.devid();
        if let (Some(vf), Some(vd)) = (&mut self.overflow_funcs, &mut self.overflow_devids) {
            vf.push((func, saved_cmd));
            vd.push(devid);
            return;
        }
        let n = usize::from(self.len);
        if n < INLINE_SESSION_FUNCS {
            self.inline[n] = (func, saved_cmd);
            self.inline_devids[n] = devid;
            self.len += 1;
        } else {
            let mut vf = Vec::with_capacity(INLINE_SESSION_FUNCS + 4);
            vf.extend_from_slice(&self.inline);
            vf.push((func, saved_cmd));
            let mut vd = Vec::with_capacity(INLINE_SESSION_FUNCS + 4);
            vd.extend_from_slice(&self.inline_devids);
            vd.push(devid);
            self.overflow_funcs = Some(vf);
            self.overflow_devids = Some(vd);
        }
    }

    #[inline]
    fn funcs(&self) -> &[(PciFuncInfo, u16)] {
        match &self.overflow_funcs {
            Some(v) => v.as_slice(),
            None => &self.inline[..usize::from(self.len)],
        }
    }

    #[inline]
    fn devids(&self) -> &[u16] {
        match &self.overflow_devids {
            Some(v) => v.as_slice(),
            None => &self.inline_devids[..usize::from(self.len)],
        }
    }

    fn take_devids_vec(&mut self) -> Vec<u16> {
        if let Some(v) = self.overflow_devids.take() {
            v
        } else {
            let n = usize::from(self.len);
            let mut v = Vec::with_capacity(n);
            v.extend_from_slice(&self.inline_devids[..n]);
            self.len = 0;
            v
        }
    }
}

/// Active AMD-Vi isolation session that enforces fail-closed attach, DMA-quiesced teardown, and
/// fail-safe RAM/domain quarantine on any drain, reset, or invalidation failure.
pub struct IsolationSession<H: IommuHardware> {
    hw: H,
    domid: u16,
    funcs: InlineFuncs,
    guest_hpa: u64,
    guest_bytes: usize,
    mapped_mib: usize,
    attach_wait_ok: bool,
    window: Option<ReadWindow>,
    released: bool,
}

impl<H: IommuHardware> IsolationSession<H> {
    /// Shows `window` to the card at [`READ_WINDOW_GPA`]. The RAM of the guest keeps its entries, so the guest
    /// can run. After an error [`Self::close_read_window`] says if the memory is free for others.
    pub fn open_read_window(&mut self, window: ReadWindow) -> Result<(), String> {
        if self.window.is_some() {
            return Err(String::from("the card has a window already"));
        }
        self.hw.write_read_window(Some(window))?;
        self.window = Some(window);
        if self.hw.flush_devids_sync(self.funcs.devids()) {
            return Ok(());
        }
        let _ = self.close_read_window();
        Err(String::from("the IOMMU does not answer"))
    }

    /// Takes the window away. After `false` the card may still read there. Then the caller must never give this
    /// memory to anybody else.
    #[must_use]
    pub fn close_read_window(&mut self) -> bool {
        if self.window.is_none() {
            return true;
        }
        let closed = self.hw.write_read_window(None).is_ok()
            && self.hw.flush_devids_sync(self.funcs.devids());
        if closed {
            self.window = None;
        }
        closed
    }

    /// Returns the currently open [`ReadWindow`], if any.
    pub const fn read_window(&self) -> Option<ReadWindow> {
        self.window
    }

    /// Attaches all `funcs` into AMD-Vi domain `1` over 2 MiB-aligned `[guest_hpa, guest_hpa + guest_bytes)`.
    ///
    /// Fails closed if quiesce or `COMPLETION_WAIT` fails. If rollback invalidation also fails,
    /// quarantines the guest RAM span and keeps AMD-Vi active + locked.
    pub fn attach(
        hw: H,
        funcs: Vec<PciFuncInfo>,
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<Self, String> {
        Self::attach_domain(
            hw,
            GUEST_GPU_DOMID,
            &funcs,
            guest_hpa,
            guest_bytes,
            validate_guest_span,
            "no NVIDIA PCI GPU functions found for IOMMU isolation",
        )
    }

    /// Attaches an isolated native PCI driver function into AMD-Vi domain [`DRIVER_PCI_DOMID`]
    /// over 4 KiB-aligned `[dma_hpa, dma_hpa + dma_bytes)` mapped at [`DRIVER_DMA_IOVA_BASE`].
    pub fn attach_driver(
        hw: H,
        func: PciFuncInfo,
        dma_hpa: u64,
        dma_bytes: usize,
    ) -> Result<Self, String> {
        let single = [func];
        Self::attach_domain(
            hw,
            DRIVER_PCI_DOMID,
            &single,
            dma_hpa,
            dma_bytes,
            validate_driver_dma_span,
            "no PCI function found for driver IOMMU isolation",
        )
    }

    /// Attaches an isolated native PCI driver function into AMD-Vi domain [`DRIVER_PCI_DOMID`]
    /// with ZERO mapped DMA pages so MSI writes (`0xFEE0_0000`) work under `PCI_CMD_BUS_MASTER`
    /// while any host RAM DMA attempt faults hardware-enforced in AMD-Vi.
    pub fn attach_driver_zero_dma(hw: H, func: PciFuncInfo) -> Result<Self, String> {
        let single = [func];
        Self::attach_domain(
            hw,
            DRIVER_PCI_DOMID,
            &single,
            0,
            0,
            validate_driver_zero_dma_span,
            "no PCI function found for driver IOMMU isolation",
        )
    }

    fn attach_domain(
        mut hw: H,
        domid: u16,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
        validate_span: fn(u64, usize) -> Result<usize, String>,
        empty_err: &str,
    ) -> Result<Self, String> {
        if funcs.is_empty() {
            hw.release_busy_lock();
            return Err(String::from(empty_err));
        }
        if let Err(err) = validate_span(guest_hpa, guest_bytes) {
            hw.release_busy_lock();
            return Err(err);
        }
        if hw.is_enabled() {
            hw.release_busy_lock();
            return Err(String::from(
                "IOMMU translation already active before attach",
            ));
        }

        let mut saved_funcs = InlineFuncs::new();
        for &func in funcs {
            let saved_cmd = hw.read_pci_command(func);
            if !hw.quiesce_dma(func) {
                for &(prev_func, prev_cmd) in saved_funcs.funcs() {
                    hw.write_pci_command(prev_func, prev_cmd);
                }
                hw.release_busy_lock();
                return Err(err_pci_bdf_msg(
                    "PCI ",
                    func.bus,
                    func.dev,
                    func.func,
                    " did not drain DMA transactions before IOMMU attach",
                ));
            }
            saved_funcs.push(func, saved_cmd);
        }

        if let Err(err) = hw.program_and_enable(funcs, guest_hpa, guest_bytes) {
            if hw.is_enabled() {
                for &(func, _) in saved_funcs.funcs() {
                    hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
                }
                hw.quarantine_ram(
                    guest_hpa,
                    guest_bytes,
                    QuarantineReason::AttachRollbackFailed,
                );
            } else {
                for &(func, saved_cmd) in saved_funcs.funcs() {
                    let restore_cmd = if domid == DRIVER_PCI_DOMID {
                        PCI_CMD_INTX_DISABLE
                    } else {
                        saved_cmd
                    };
                    hw.write_pci_command(func, restore_cmd);
                }
                hw.release_busy_lock();
            }
            return Err(err);
        }

        let attach_wait_ok = hw.flush_devids_sync(saved_funcs.devids());
        if !attach_wait_ok {
            hw.write_passthrough_dtes(saved_funcs.devids());
            let rollback_ok = hw.flush_devids_sync(saved_funcs.devids());
            if rollback_ok {
                hw.clear_io_page_tables();
                hw.restore_iommu_registers();
                for &(func, saved_cmd) in saved_funcs.funcs() {
                    hw.write_pci_command(func, saved_cmd);
                }
                hw.release_busy_lock();
                return Err(String::from(
                    "IOMMU attach invalidation (COMPLETION_WAIT) timed out; domain rolled back",
                ));
            }
            for &(func, _) in saved_funcs.funcs() {
                hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
            }
            hw.quarantine_ram(
                guest_hpa,
                guest_bytes,
                QuarantineReason::AttachRollbackFailed,
            );
            return Err(String::from(
                "IOMMU attach and rollback invalidation (COMPLETION_WAIT) timed out; domain and RAM quarantined",
            ));
        }

        Ok(Self {
            hw,
            domid,
            funcs: saved_funcs,
            guest_hpa,
            guest_bytes,
            mapped_mib: guest_bytes >> 20,
            attach_wait_ok,
            window: None,
            released: false,
        })
    }

    /// Enables Memory Space and Bus Master on the isolated function(s) ONLY while AMD-Vi confines DMA.
    pub fn enable_isolated_bus_master(&mut self) {
        if self.released {
            return;
        }
        for &(func, _) in self.funcs.funcs() {
            let cur = self.hw.read_pci_command(func);
            self.hw.write_pci_command(
                func,
                (cur | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER) & !PCI_CMD_INTX_DISABLE,
            );
        }
    }

    /// Enables Memory Space and Bus Master while keeping legacy PCI INTx disabled (`INTX_DISABLE`),
    /// preventing unrouted Ring-3 drivers from raising level-triggered legacy IRQ storms.
    pub fn enable_isolated_bus_master_no_intx(&mut self) {
        if self.released {
            return;
        }
        for &(func, _) in self.funcs.funcs() {
            let cur = self.hw.read_pci_command(func);
            self.hw.write_pci_command(
                func,
                cur | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE,
            );
        }
    }

    /// Reads the live AMD-Vi event log while this isolation domain is active.
    pub fn read_event_log(&self) -> IommuEventLog {
        self.hw.read_event_log()
    }

    /// Returns whether the live AMD-Vi event ring contains an `IO_PAGE_FAULT` for `expected_devid`.
    pub fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        self.hw.has_io_page_fault_for(expected_devid)
    }

    fn finish_quarantined(
        &mut self,
        quiesce_ok: bool,
        flr_attempted: usize,
        flr_ok: bool,
        flr_outcomes: Vec<FuncFlrOutcome>,
        reason: QuarantineReason,
    ) -> TeardownOutcome {
        for &(func, _) in self.funcs.funcs() {
            self.hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
        }
        let evts = self.hw.read_event_log();
        // The card cannot start a read any more. This removes the way to the weights for a late one.
        let _ = self.hw.write_read_window(None);
        self.hw
            .quarantine_ram(self.guest_hpa, self.guest_bytes, reason);
        self.released = true;
        // Intentionally do NOT write passthrough DTEs (unless already attempted before detach
        // wait timeout), do NOT clear IO page tables, do NOT disable AMD-Vi, and do NOT release
        // the global busy lock: the domain and RAM stay confined until reboot.
        let summary = IsolationSummary {
            domid: self.domid,
            mapped_mib: self.mapped_mib,
            devids: self.funcs.take_devids_vec(),
            attach_wait_ok: self.attach_wait_ok,
            detach_wait_ok: false,
            quiesce_ok,
            flr_attempted,
            flr_ok,
            cmd_restored: false,
            ram_disposition: RamDisposition::Quarantine,
            quarantine_reason: Some(reason),
            evt_count: evts.count,
            first_evt: evts.first,
        };
        TeardownOutcome {
            summary,
            flr_outcomes,
        }
    }

    fn teardown(&mut self, reset: TeardownReset) -> TeardownOutcome {
        // 1. Quiesce DMA across every slot function while AMD-Vi still confines them to guest RAM.
        let mut quiesce_ok = true;
        for &(func, _) in self.funcs.funcs() {
            if !self.hw.quiesce_dma(func) {
                quiesce_ok = false;
            }
        }
        if !quiesce_ok {
            return self.finish_quarantined(
                false,
                0,
                false,
                Vec::new(),
                QuarantineReason::TeardownQuiesceFailed,
            );
        }

        // 2. Optionally run FLR on every FLR-capable slot function before switching DTEs back.
        let flr_cap = if reset == TeardownReset::FlrSupportedFuncs {
            self.funcs
                .funcs()
                .iter()
                .filter(|(f, _)| f.flr_supported)
                .count()
        } else {
            0
        };
        let mut flr_outcomes = Vec::with_capacity(flr_cap);
        let mut flr_attempted = 0usize;
        let mut flr_ok = true;
        if reset == TeardownReset::FlrSupportedFuncs {
            for &(func, _) in self.funcs.funcs() {
                if func.flr_supported {
                    flr_attempted += 1;
                    let result = self.hw.flr_func_silenced(func);
                    if !matches!(result, Ok(r) if r.trans_pending_cleared) {
                        flr_ok = false;
                    }
                    flr_outcomes.push(FuncFlrOutcome { func, result });
                }
            }
        }
        if !flr_ok {
            return self.finish_quarantined(
                true,
                flr_attempted,
                false,
                flr_outcomes,
                QuarantineReason::TeardownFlrFailed,
            );
        }

        // 3. Restore passthrough DTEs and wait for hardware invalidation before touching IO page
        //    tables or AMD-Vi control registers.
        self.hw.write_passthrough_dtes(self.funcs.devids());
        let detach_wait_ok = self.hw.flush_devids_sync(self.funcs.devids());
        if !detach_wait_ok {
            return self.finish_quarantined(
                true,
                flr_attempted,
                true,
                flr_outcomes,
                QuarantineReason::DetachWaitTimedOut,
            );
        }

        // 4. Invalidation completed cleanly: safe to snapshot events, zero IO page tables,
        //    restore AMD-Vi MMIO registers, release the domain lock, and allow RAM reuse.
        let evts = self.hw.read_event_log();
        self.hw.clear_io_page_tables();
        self.hw.restore_iommu_registers();

        // Per-driver PCI devices (`DRIVER_PCI_DOMID`) must never be left with Bus Master or MMIO
        // decoding enabled after leaving their isolated AMD-Vi domain back to passthrough.
        let cmd_restored = evts.count == 0 && self.domid != DRIVER_PCI_DOMID;
        if cmd_restored {
            for &(func, saved_cmd) in self.funcs.funcs() {
                self.hw.write_pci_command(func, saved_cmd);
            }
        } else {
            for &(func, _) in self.funcs.funcs() {
                self.hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
            }
        }

        self.released = true;
        self.hw.release_busy_lock();

        let summary = IsolationSummary {
            domid: self.domid,
            mapped_mib: self.mapped_mib,
            devids: self.funcs.take_devids_vec(),
            attach_wait_ok: self.attach_wait_ok,
            detach_wait_ok: true,
            quiesce_ok: true,
            flr_attempted,
            flr_ok: true,
            cmd_restored,
            ram_disposition: RamDisposition::Reusable,
            quarantine_reason: None,
            evt_count: evts.count,
            first_evt: evts.first,
        };
        TeardownOutcome {
            summary,
            flr_outcomes,
        }
    }

    /// Quiesces DMA, runs the requested reset policy, restores AMD-Vi, and returns telemetry.
    pub fn release_with_reset(mut self, reset: TeardownReset) -> TeardownOutcome {
        self.teardown(reset)
    }

    /// Permanently quarantines the isolation domain and mapped DMA pages when a caller observes
    /// an unverified DMA timeout (keeping AMD-Vi active, `PCI_COMMAND` silenced, and RAM pinned).
    pub fn quarantine_unverified_drain(mut self) -> TeardownOutcome {
        self.finish_quarantined(
            false,
            0,
            false,
            Vec::new(),
            QuarantineReason::TeardownQuiesceFailed,
        )
    }

    /// Releases the isolation domain using full multi-function FLR teardown.
    pub fn release(mut self) -> IsolationSummary {
        self.teardown(TeardownReset::FlrSupportedFuncs).summary
    }
}

impl<H: IommuHardware> Drop for IsolationSession<H> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.teardown(TeardownReset::FlrSupportedFuncs);
        }
    }
}
