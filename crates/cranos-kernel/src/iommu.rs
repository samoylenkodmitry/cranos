//! Bare-metal AMD-Vi (`IVRS`) and Intel VT-d (`DMAR`) IOMMU discovery, v1 4-level I/O page-table
//! isolation (2 MiB guest GPU domains + 4 KiB per-driver PCI domains), and exclusive PCIe
//! Function-Level Reset (FLR) handoff.
//!
//! Register offsets, command ring encodings, and Device Table Entry (DTE) flags follow the
//! AMD I/O Virtualization Technology (IOMMU) specification, Intel VT-d specification Chapters 8 & 10,
//! and Linux `drivers/iommu/{amd,intel}/`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    IommuAmdViView, IommuDriverProbeView, IommuGpuFuncView, IommuHandoffView,
    IommuStatusHeaderView, IommuVtdScopeView, IommuVtdUnitView, IommuVtdView,
    IommuWindowProbeView, write_iommu_driver_probe_json_into, write_iommu_gpa_capacity_err_into,
    write_iommu_handoff_json_into, write_iommu_hex_err_into, write_iommu_ivhd_cap_err_into,
    write_iommu_ivhd_vendor_err_into, write_iommu_map_err_into, write_iommu_status_json_into,
    write_iommu_vtd_unresponsive_err_into, write_pci_bar_error_into,
    write_pci_bar_geometry_err_into, write_pci_bar_type_err_into, write_pci_bdf_error_into,
    write_pci_edu_mismatch_into, write_pci_msix_bounds_err_into, write_pci_msix_map_err_into,
    write_pci_vid_did_mismatch_into, write_storage_text_parts_into, write_u64_framed_err_into,
};

pub use cranos_runtime::iommu_domain::{
    DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, DmarDrhd, DmarTable, FlrResult,
    MAX_DRIVER_IOPT_PT_PAGES, MAX_IOPT_PD_PAGES, MsiAttachError, PciDeviceTarget, PciFuncInfo,
    PciMsixCapability, QuarantineReason, READ_WINDOW_GPA, RamDisposition, ReadWindow, TeardownOutcome,
    TeardownReset, VtdRegSnapshot,
};
use cranos_runtime::iommu_domain::{
    ADDR_MASK_4K, BootDisplayEvidence, DTE_FLAG_IR, DTE_FLAG_IW, DriverMsiSlotTable,
    GUEST_GPU_DOMID, IommuEventLog, IommuHardware, IsolationSession, MAX_READ_WINDOW_PD_PAGES,
    PAGE_SIZE_2M, PAGE_SIZE_4K,
    PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciFunctionReservationTable, PciInterruptCap,
    PciMmioBarInfo, PciMsiCapability, PciMsiConfigIo, PciMsixTableIo, VtdDriverUnitConfig,
    attach_and_verify_pci_msi, attach_and_verify_pci_msix, branch_iopt_entry,
    disable_and_verify_pci_msi, disable_and_verify_pci_msix, is_io_page_fault_for_device,
    isolated_v1_dte, leaf_2m_pde, leaf_4k_pte, parse_dmar, parse_pci_interrupt_capability,
    parse_pci_msix_capability_optional, passthrough_dte, quiesce_pci_command,
    select_vtd_drhd_index_for_bdf_with_bridges, validate_driver_dma_span,
    validate_driver_pci_target_with_boot_display, validate_vtd_driver_dma_hpa_width,
    validate_vtd_unit_for_driver_isolation, vtd_context_passthrough, vtd_context_slpt,
    vtd_frcd_matches_devid, vtd_gcmd_base_from_gsts, vtd_root_entry, vtd_slpt_branch,
    vtd_slpt_leaf_4k,
};

use crate::acpi;
use crate::ahci;
use crate::cpu;
use crate::forensics;
use crate::hda;
use crate::idt;
use crate::mem;
use crate::net;
use crate::nvme;
use crate::pci::{self, pci_read32, pci_write32};
use crate::ring0;
use crate::smp;
use crate::svm::DisposableGuestRam;
use crate::sync::SpinMutex;
use crate::virtio_gpu;
use crate::xhci;

const AMD_VENDOR_ID: u16 = 0x1022;
const NVIDIA_VENDOR_ID: u16 = 0x10DE;
const PCI_CAP_ID_PCIE: u8 = 0x10;
const PCI_CAP_ID_SECDEV: u8 = 0x0F;

const MMIO_DEV_TABLE_OFFSET: u64 = 0x0000;
const MMIO_CMD_BUF_OFFSET: u64 = 0x0008;
const MMIO_EVT_BUF_OFFSET: u64 = 0x0010;
const MMIO_CONTROL_OFFSET: u64 = 0x0018;
const MMIO_EXT_FEATURES_OFFSET: u64 = 0x0030;
const MMIO_CMD_HEAD_OFFSET: u64 = 0x2000;
const MMIO_CMD_TAIL_OFFSET: u64 = 0x2008;
const MMIO_EVT_HEAD_OFFSET: u64 = 0x2010;
const MMIO_EVT_TAIL_OFFSET: u64 = 0x2018;
const MMIO_STATUS_OFFSET: u64 = 0x2020;

const MMIO_MAP_BYTES: u64 = 0x4000;
const DEV_TABLE_BYTES: usize = 2 << 20; // 65,536 DeviceIDs * 32 B
const RING_BYTES: usize = 8192; // 512 entries * 16 B
const RING_LEN_FIELD_512: u64 = 0x9 << 56;

const CONTROL_IOMMU_EN: u64 = 1 << 0;
const CONTROL_EVT_LOG_EN: u64 = 1 << 2;
const CONTROL_CMDBUF_EN: u64 = 1 << 12;
const CONTROL_MANAGED_MASK: u64 = CONTROL_IOMMU_EN | CONTROL_EVT_LOG_EN | CONTROL_CMDBUF_EN;

const CMD_COMPL_WAIT: u32 = 0x01;
const CMD_COMPL_WAIT_STORE: u32 = 1 << 0;
const CMD_INV_DEV_ENTRY: u32 = 0x02;
const CMD_INV_IOMMU_PAGES: u32 = 0x03;
const CMD_INV_ALL_ADDR: u64 = 0x7FFF_FFFF_FFFF_F000;
const CMD_INV_PAGES_SIZE_PDE: u32 = 0x03;

const NV_PMC_BOOT_0: u64 = 0x0000_0000;

const VTD_REG_VER: u64 = 0x00;
const VTD_REG_CAP: u64 = 0x08;
const VTD_REG_ECAP: u64 = 0x10;
const VTD_REG_GCMD: u64 = 0x18;
const VTD_REG_GSTS: u64 = 0x1C;
const VTD_REG_RTADDR: u64 = 0x20;
const VTD_REG_CCMD: u64 = 0x28;
const VTD_REG_FSTS: u64 = 0x34;
const VTD_REG_FECTL: u64 = 0x38;

const VTD_GCMD_TE: u32 = 1 << 31;
const VTD_GSTS_TES: u32 = 1 << 31;
const VTD_GCMD_SRTP: u32 = 1 << 30;
const VTD_GSTS_RTPS: u32 = 1 << 30;
const VTD_GCMD_WBF: u32 = 1 << 27;
const VTD_GSTS_WBFS: u32 = 1 << 27;
const VTD_CCMD_ICC: u64 = 1 << 63;
const VTD_CCMD_CIRG_GLOBAL: u64 = 1 << 61;
const VTD_IOTLB_IVT: u64 = 1 << 63;
const VTD_IOTLB_IIRG_GLOBAL: u64 = 1 << 60;
const VTD_IOTLB_DRAIN_WRITES: u64 = 1 << 49;
const VTD_IOTLB_DRAIN_READS: u64 = 1 << 48;
const VTD_FECTL_IM: u32 = 1 << 31;
const VTD_FSTS_CLEAR_MASK: u32 = 0x7D;

const QEMU_EDU_VENDOR: u16 = 0x1234;
const QEMU_EDU_DEVICE: u16 = 0x11E8;
const EDU_REG_ID: u64 = 0x00;
const EDU_REG_LIVENESS: u64 = 0x04;
const EDU_REG_DMA_SRC: u64 = 0x80;
const EDU_REG_DMA_DST: u64 = 0x88;
const EDU_REG_DMA_CNT: u64 = 0x90;
const EDU_REG_DMA_CMD: u64 = 0x98;
const EDU_DMA_BUF_OFFSET: u64 = 0x4_0000;
const EDU_DMA_CMD_START: u64 = 1 << 0;
const EDU_DMA_CMD_FROM_DEV: u64 = 1 << 1;

struct IommuRings {
    dev_table_pa: u64,
    cmd_buf_pa: u64,
    evt_buf_pa: u64,
    sem_pa: u64,
    io_pml4_pa: u64,
    io_pdpt_pa: u64,
    io_pd_pas: [u64; MAX_IOPT_PD_PAGES],
    /// The pages for a [`ReadWindow`], one after the other.
    io_window_pds_pa: u64,
    io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    driver_probe_mapped_pa: u64,
    driver_probe_canary_pa: u64,
}

struct VtdTables {
    root_pa: u64,
    pt_ctx_pa: u64,
    drv_ctx_pa: u64,
    io_pml4_pa: u64,
    io_pdpt_pa: u64,
    io_pd_pa: u64,
    io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    probe_mapped_pa: u64,
    probe_canary_pa: u64,
}

const IOMMU_OWNER_FREE: u8 = 0;
const IOMMU_OWNER_GPU: u8 = 1;
const IOMMU_OWNER_DRIVER: u8 = 2;

static IOMMU_OWNER: AtomicU8 = AtomicU8::new(IOMMU_OWNER_FREE);
static IOMMU_QUARANTINED: AtomicBool = AtomicBool::new(false);
static ACTIVE_DRIVER_BDF: AtomicU32 = AtomicU32::new(0);
static COMPL_SEQ: AtomicU64 = AtomicU64::new(1);
static PCI_RESERVATIONS: SpinMutex<PciFunctionReservationTable> =
    SpinMutex::new(PciFunctionReservationTable::new());
static DRIVER_MSI_SLOTS: SpinMutex<DriverMsiSlotTable> =
    SpinMutex::new(DriverMsiSlotTable::new());
static mut RINGS: Option<IommuRings> = None;
static mut VTD_TABLES: Option<VtdTables> = None;

/// Returns whether an AMD-Vi or Intel VT-d isolation domain (GPU VM or per-driver PCI) is active.
pub fn is_busy() -> bool {
    IOMMU_OWNER.load(Ordering::Acquire) != IOMMU_OWNER_FREE
}

/// Returns whether the host NVIDIA GPU slot is currently assigned to a guest VM via AMD-Vi.
/// Ring-3 PCI driver isolation domains do not own the GPU and must not block native GPU compute.
pub fn is_gpu_assigned() -> bool {
    IOMMU_OWNER.load(Ordering::Acquire) == IOMMU_OWNER_GPU
}

/// Returns whether a PCI function is currently reserved by or quarantined from a Ring-3 driver.
pub fn is_pci_function_reserved_or_quarantined(bus: u8, dev: u8, func: u8) -> bool {
    let table = PCI_RESERVATIONS.lock();
    table.is_reserved((bus, dev, func)) || table.is_quarantined((bus, dev, func))
}

/// Returns whether a previous isolation teardown quarantined the IOMMU domain until reboot.
pub fn is_quarantined() -> bool {
    IOMMU_QUARANTINED.load(Ordering::Acquire)
}

/// Returns whether ACPI AMD-Vi (`IVRS`) or Intel VT-d (`DMAR`) hardware is present and unquarantined.
pub fn hw_present() -> bool {
    !is_quarantined() && (probe_ivrs().is_ok() || probe_dmar().is_ok())
}

/// Returns whether this host can attach a live 4 KiB-granular hardware per-driver IOMMU isolation
/// domain right now (AMD-Vi `IVRS` or validated pass-through-capable Intel VT-d `DMAR`).
pub fn pci_isolatable() -> bool {
    !is_quarantined()
        && (active_driver_domain_bdf().is_some()
            || probe_ivrs().is_ok()
            || probe_vtd_any_isolatable().is_ok())
}

/// Returns the PCI `(bus, dev, func)` currently confined by an active per-driver IOMMU domain.
pub fn active_driver_domain_bdf() -> Option<(u8, u8, u8)> {
    let raw = ACTIVE_DRIVER_BDF.load(Ordering::Acquire);
    if (raw & 0x8000_0000) == 0 {
        return None;
    }
    let bus = ((raw >> 8) & 0xFF) as u8;
    let dev = ((raw >> 3) & 0x1F) as u8;
    let func = (raw & 0x7) as u8;
    Some((bus, dev, func))
}

type QuarantineCallback = Box<dyn FnOnce(u64, usize, QuarantineReason) + Send + 'static>;

/// Hardware summary of one Intel VT-d `DRHD` remapping unit probed from ACPI `DMAR`.
#[derive(Clone, Debug)]
pub struct VtdUnitInfo {
    pub drhd: DmarDrhd,
    pub regs: VtdRegSnapshot,
}

/// Hardware summary of firmware Intel VT-d ACPI `DMAR` discovery and MMIO register snapshots.
#[derive(Clone, Debug)]
pub struct VtdInfo {
    pub table: DmarTable,
    pub units: Vec<VtdUnitInfo>,
}

/// Hardware summary of the first ACPI `IVRS` `IVHD` AMD-Vi unit.
#[derive(Clone, Debug)]
pub struct IommuInfo {
    pub ivrs_len: usize,
    pub ivhd_type: u8,
    pub devid: u16,
    pub cap_off: u8,
    pub mmio_base: u64,
    pub va_bits: u8,
    pub pa_bits: u8,
    pub efr_supported: bool,
    pub ctrl: u64,
    pub status: u64,
    pub efr: u64,
    pub qemu_amdvi_devfn_quirk: bool,
    pub gpu_funcs: Vec<PciFuncInfo>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IoptMapping {
    Guest2Mib,
    Driver4Kib,
}

struct BareMetalIommu {
    mmio_base: u64,
    rings: &'static IommuRings,
    domid: u16,
    mapping: IoptMapping,
    qemu_amdvi_devfn_quirk: bool,
    cmd_tail: u32,
    saved_devtab: u64,
    saved_cmd: u64,
    saved_evt: u64,
    saved_ctrl: u64,
    on_quarantine: Option<QuarantineCallback>,
}

/// Active AMD-Vi isolation domain confining the NVIDIA GPU slot to one disposable guest RAM span.
pub struct GpuIsolationGuard {
    session: IsolationSession<BareMetalIommu>,
}

struct ActiveGpuIsolation {
    guard: GpuIsolationGuard,
    window: Option<ReadWindow>,
}

static ACTIVE_GPU_IOMMU: SpinMutex<Option<ActiveGpuIsolation>> = SpinMutex::new(None);

/// RAII handle owning the active GPU-service AMD-Vi domain so the shared-card compute backend can
/// open and close a weights-only [`ReadWindow`] while the GPU-service VM runs, with automatic
/// quarantine if IOMMU close or domain teardown ever fails.
pub struct GpuIsolationHandle {
    _private: (),
}

impl GpuIsolationHandle {
    fn teardown_active(reset: TeardownReset) -> Option<TeardownOutcome> {
        let mut active = ACTIVE_GPU_IOMMU.lock().take()?;
        let active_window = active.window.take().or_else(|| active.guard.read_window());
        let mut window_closed = true;
        if active_window.is_some() {
            window_closed = active.guard.close_read_window();
        }
        let outcome = active.guard.release_with_reset(reset);
        if let Some(w) = active_window
            && (!window_closed || outcome.summary.ram_disposition == RamDisposition::Quarantine)
        {
            crate::mem::quarantine_model_weights(w);
        }
        Some(outcome)
    }

    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        let outcome = Self::teardown_active(reset)
            .expect("active GPU IOMMU guard missing during release_with_reset");
        core::mem::forget(self);
        outcome
    }
}

impl Drop for GpuIsolationHandle {
    fn drop(&mut self) {
        let _ = Self::teardown_active(TeardownReset::FlrSupportedFuncs);
    }
}

/// Opens a weights-only read-only [`ReadWindow`] at [`READ_WINDOW_GPA`] on the active GPU-service
/// AMD-Vi domain. If the IOMMU fails to confirm open AND fails rollback close, quarantines `window`.
pub fn open_gpu_read_window(window: ReadWindow) -> Result<(), String> {
    let mut lock = ACTIVE_GPU_IOMMU.lock();
    let Some(active) = lock.as_mut() else {
        return Err(String::from("no active GPU IOMMU domain for weights read window"));
    };
    if let Err(err) = active.guard.open_read_window(window) {
        if active.guard.read_window().is_some() {
            active.window = None;
            drop(lock);
            crate::mem::quarantine_model_weights(window);
        }
        return Err(err);
    }
    active.window = Some(window);
    Ok(())
}

/// Returns the currently open GPU [`ReadWindow`], if any.
pub fn active_gpu_read_window() -> Option<ReadWindow> {
    let lock = ACTIVE_GPU_IOMMU.lock();
    let active = lock.as_ref()?;
    active.window.or_else(|| active.guard.read_window())
}

/// Closes the weights-only [`ReadWindow`] on the active GPU-service AMD-Vi domain.
/// Returns `true` ONLY when the IOMMU confirmed removal (or the domain already tore down cleanly).
/// After `false`, the caller MUST quarantine the window pages.
#[must_use]
pub fn close_gpu_read_window() -> bool {
    let mut lock = ACTIVE_GPU_IOMMU.lock();
    let Some(active) = lock.as_mut() else {
        return !is_quarantined();
    };
    let closed = active.guard.close_read_window();
    if closed {
        active.window = None;
    }
    closed
}

/// Tears down any active GPU IOMMU isolation domain before warm kernel handoff, restoring
/// passthrough DMA and firmware IOMMU register state.
pub fn shutdown_for_warm_handoff() {
    let _ = GpuIsolationHandle::teardown_active(TeardownReset::FlrSupportedFuncs);
}

struct BareMetalVtd {
    cfg: VtdDriverUnitConfig,
    tables: &'static VtdTables,
    domid: u16,
    saved_fectl: u32,
    on_quarantine: Option<QuarantineCallback>,
}

enum DriverIsolationSession {
    AmdVi(IsolationSession<BareMetalIommu>),
    IntelVtd(IsolationSession<BareMetalVtd>),
}

/// Active 4 KiB-granular hardware IOMMU (AMD-Vi or Intel VT-d) isolation domain confining one
/// unclaimed PCI function to its mapped DMA buffer at [`DRIVER_DMA_IOVA_BASE`] (or zero mapped
/// pages for MSI-only drivers).
pub struct DriverPciIsolationGuard {
    bdf: (u8, u8, u8),
    backend: &'static str,
    session: DriverIsolationSession,
}

#[derive(Clone, Copy, Debug)]
enum DriverIrqMode {
    Msi(PciMsiCapability),
    Msix {
        cap: PciMsixCapability,
        table_phys: u64,
    },
}

/// Exclusive kernel-managed PCI MSI / MSI-X interrupt binding tied to an isolated Ring-3 PCI driver.
///
/// Requires both an exclusive [`PciFunctionLease`] and an active [`DriverPciIsolationGuard`] at
/// attach time so `PCI_CMD_BUS_MASTER` + MSI/MSI-X can never be enabled without IOMMU DMA confinement.
pub struct DriverMsiLease {
    bdf: (u8, u8, u8),
    mode: DriverIrqMode,
    slot: usize,
    hw_silenced: bool,
    finished: bool,
}

struct BareMetalPciMsiIo {
    bdf: (u8, u8, u8),
}

struct BareMetalPciMsixIo {
    bdf: (u8, u8, u8),
    table_phys: u64,
    table_size: u16,
}

impl PciMsiConfigIo for BareMetalPciMsiIo {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        pci_read16(self.bdf.0, self.bdf.1, self.bdf.2, offset)
    }

    fn read_cfg32(&mut self, offset: u8) -> u32 {
        pci_read32(self.bdf.0, self.bdf.1, self.bdf.2, offset)
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        pci_write16(self.bdf.0, self.bdf.1, self.bdf.2, offset, val);
        fence(Ordering::SeqCst);
    }

    fn write_cfg32(&mut self, offset: u8, val: u32) {
        pci_write32(self.bdf.0, self.bdf.1, self.bdf.2, offset, val);
        fence(Ordering::SeqCst);
    }

    fn clear_slot_counter(&mut self, slot: usize) {
        fence(Ordering::SeqCst);
        idt::clear_driver_msi_slot(slot);
    }
}

impl PciMsiConfigIo for BareMetalPciMsixIo {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        pci_read16(self.bdf.0, self.bdf.1, self.bdf.2, offset)
    }

    fn read_cfg32(&mut self, offset: u8) -> u32 {
        pci_read32(self.bdf.0, self.bdf.1, self.bdf.2, offset)
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        pci_write16(self.bdf.0, self.bdf.1, self.bdf.2, offset, val);
        fence(Ordering::SeqCst);
    }

    fn write_cfg32(&mut self, offset: u8, val: u32) {
        pci_write32(self.bdf.0, self.bdf.1, self.bdf.2, offset, val);
        fence(Ordering::SeqCst);
    }

    fn clear_slot_counter(&mut self, slot: usize) {
        fence(Ordering::SeqCst);
        idt::clear_driver_msi_slot(slot);
    }
}

impl PciMsixTableIo for BareMetalPciMsixIo {
    fn read_table32(&mut self, entry: u16, dword_index: u8) -> u32 {
        if entry >= self.table_size || dword_index >= 4 {
            return u32::MAX;
        }
        let off = u64::from(entry) * 16 + u64::from(dword_index) * 4;
        unsafe { read_volatile((self.table_phys + off) as *const u32) }
    }

    fn write_table32(&mut self, entry: u16, dword_index: u8, val: u32) {
        if entry >= self.table_size || dword_index >= 4 {
            return;
        }
        let off = u64::from(entry) * 16 + u64::from(dword_index) * 4;
        unsafe { write_volatile((self.table_phys + off) as *mut u32, val) };
        fence(Ordering::SeqCst);
    }
}

fn read_pci_cfg_header(bus: u8, dev: u8, func: u8) -> [u8; 256] {
    let mut cfg = [0u8; 256];
    for dw in 0..64usize {
        let val = pci_read32(bus, dev, func, (dw * 4) as u8);
        cfg[dw * 4..dw * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    cfg
}

/// Probes whether the exclusively leased PCI function exposes a PCIe MSI-X capability
/// (`cap_id == 0x11`) independently of whether MSI (`0x05`) is also present or `PciIrq` was
/// requested, returning the decoded table/PBA layout so every `PciMmio` BAR grant can reject
/// overlap with the kernel-owned MSI-X table or PBA while preserving devices without interrupts.
pub fn probe_pci_msix_capability(lease: &PciFunctionLease) -> Result<Option<PciMsixCapability>, String> {
    let t = lease.target();
    let cfg = read_pci_cfg_header(t.bus, t.dev, t.func);
    parse_pci_msix_capability_optional(&cfg)
}

/// Reads one 4-byte-aligned dword from the leased PCI function's standard configuration header.
pub fn read_leased_pci_cfg32(lease: &PciFunctionLease, offset: u8) -> u32 {
    let t = lease.target();
    pci_read32(t.bus, t.dev, t.func, offset & 0xFC)
}

impl DriverMsiLease {
    /// Parses the leased PCI function's MSI/MSI-X state (rejecting already-enabled routes),
    /// allocates an exclusive host IDT vector slot (`0x60..=0x6F`), programs physical MSI or
    /// MSI-X vector 0 targeting the BSP LAPIC, and verifies all register readbacks before success.
    pub fn attach(
        lease: &PciFunctionLease,
        guard: &DriverPciIsolationGuard,
    ) -> Result<Self, MsiAttachError> {
        let t = lease.target();
        let bdf = (t.bus, t.dev, t.func);
        if guard.bdf() != bdf {
            let mut msg = String::new();
            write_pci_bdf_error_into(
                "PCI MSI attach BDF ",
                bdf,
                " does not match active IOMMU domain",
                &mut msg,
            );
            return Err(MsiAttachError::FailedClean(msg));
        }
        let cfg = read_pci_cfg_header(t.bus, t.dev, t.func);
        let parsed = parse_pci_interrupt_capability(&cfg).map_err(MsiAttachError::FailedClean)?;
        match parsed {
            PciInterruptCap::Msi(_) => {
                let mut io = BareMetalPciMsiIo { bdf };
                let mut slots = DRIVER_MSI_SLOTS.lock();
                let (cap, slot, _vector) = attach_and_verify_pci_msi(
                    &mut io,
                    &mut slots,
                    bdf,
                    &cfg,
                    smp::bsp_apic_id(),
                    idt::DRIVER_MSI_VECTOR_BASE,
                )?;
                Ok(Self {
                    bdf,
                    mode: DriverIrqMode::Msi(cap),
                    slot,
                    hw_silenced: false,
                    finished: false,
                })
            }
            PciInterruptCap::Msix(cap) => {
                // Probe and map the MSI-X table BAR (kernel-only UC MMIO) while MEM_SPACE is off.
                let probed = probe_unclaimed_pci_bar_mmio(lease, cap.table_bir)
                    .map_err(MsiAttachError::FailedClean)?;
                let table_end = u64::from(cap.table_offset)
                    .checked_add(cap.table_bytes() as u64)
                    .ok_or_else(|| {
                        MsiAttachError::FailedClean(String::from("PCI MSI-X table offset overflow"))
                    })?;
                if table_end > probed.size {
                    let mut msg = String::new();
                    write_pci_msix_bounds_err_into(
                        bdf,
                        "table",
                        table_end,
                        cap.table_bir,
                        probed.size,
                        &mut msg,
                    );
                    return Err(MsiAttachError::FailedClean(msg));
                }
                let pba_bar = if cap.pba_bir == cap.table_bir {
                    probed
                } else {
                    probe_unclaimed_pci_bar_mmio(lease, cap.pba_bir)
                        .map_err(MsiAttachError::FailedClean)?
                };
                let pba_end = u64::from(cap.pba_offset)
                    .checked_add(cap.pba_bytes() as u64)
                    .ok_or_else(|| {
                        MsiAttachError::FailedClean(String::from("PCI MSI-X PBA offset overflow"))
                    })?;
                if pba_end > pba_bar.size {
                    let mut msg = String::new();
                    write_pci_msix_bounds_err_into(
                        bdf,
                        "PBA",
                        pba_end,
                        cap.pba_bir,
                        pba_bar.size,
                        &mut msg,
                    );
                    return Err(MsiAttachError::FailedClean(msg));
                }
                ring0::map_mmio_uc(probed.phys_base, probed.size).map_err(|e| {
                    let mut msg = String::new();
                    write_pci_msix_map_err_into(bdf, cap.table_bir, probed.phys_base, e, &mut msg);
                    MsiAttachError::FailedClean(msg)
                })?;
                let table_phys = probed.phys_base + u64::from(cap.table_offset);
                // Enable ONLY Memory Space (keeping Bus Master disabled and INTx disabled) so
                // MSI-X table MMIO writes reach the device safely.
                set_pci_driver_mmio_only(lease, true);
                let mut io = BareMetalPciMsixIo {
                    bdf,
                    table_phys,
                    table_size: cap.table_size,
                };
                let mut slots = DRIVER_MSI_SLOTS.lock();
                let res = attach_and_verify_pci_msix(
                    &mut io,
                    &mut slots,
                    bdf,
                    cap,
                    smp::bsp_apic_id(),
                    idt::DRIVER_MSI_VECTOR_BASE,
                );
                match res {
                    Ok((slot, _vector)) => Ok(Self {
                        bdf,
                        mode: DriverIrqMode::Msix { cap, table_phys },
                        slot,
                        hw_silenced: false,
                        finished: false,
                    }),
                    Err(err) => {
                        set_pci_driver_mmio_only(lease, false);
                        Err(err)
                    }
                }
            }
        }
    }

    pub const fn bdf(&self) -> (u8, u8, u8) {
        self.bdf
    }

    /// Atomically drains hardware MSI/MSI-X interrupts delivered to this driver's dedicated IDT slot.
    pub fn poll_count(&self) -> u32 {
        idt::take_driver_msi_count(self.slot)
    }

    /// Returns whether at least one hardware MSI/MSI-X interrupt is pending on this slot.
    pub fn has_pending(&self) -> bool {
        idt::peek_driver_msi_count(self.slot) != 0
    }

    fn disable_msi_regs(&mut self) -> bool {
        if self.hw_silenced {
            return true;
        }
        let verified = match self.mode {
            DriverIrqMode::Msi(cap) => {
                let mut io = BareMetalPciMsiIo { bdf: self.bdf };
                disable_and_verify_pci_msi(&mut io, cap)
            }
            DriverIrqMode::Msix { cap, table_phys } => {
                // Keep Memory Space enabled while masking entry 0 in the MSI-X MMIO table.
                let cur = pci_read16(self.bdf.0, self.bdf.1, self.bdf.2, 0x04);
                if cur != 0xFFFF && (cur & PCI_CMD_MEM_SPACE) == 0 {
                    pci_write16(
                        self.bdf.0,
                        self.bdf.1,
                        self.bdf.2,
                        0x04,
                        cur | PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE,
                    );
                }
                let mut io = BareMetalPciMsixIo {
                    bdf: self.bdf,
                    table_phys,
                    table_size: cap.table_size,
                };
                disable_and_verify_pci_msix(&mut io, cap)
            }
        };
        if verified {
            self.hw_silenced = true;
        }
        verified
    }

    /// Disables PCI MSI delivery in hardware and verifies disable/mask readbacks before IOMMU
    /// teardown begins. Returns `false` if the device vanished (`0xFFFF`) or disable failed.
    pub fn silence_hardware(&mut self, _lease: &PciFunctionLease) -> bool {
        self.disable_msi_regs()
    }

    /// Completes MSI teardown: verifies MSI is disabled in hardware, clears the latched IDT
    /// counter, and releases the vector slot ONLY if both `force_quarantine` is false AND hardware
    /// MSI disable readbacks succeeded; otherwise permanently quarantines the vector slot.
    pub fn finish(mut self, lease: &PciFunctionLease, force_quarantine: bool) -> bool {
        let silenced = self.silence_hardware(lease);
        let quarantine = force_quarantine || !silenced;
        idt::clear_driver_msi_slot(self.slot);
        let mut slots = DRIVER_MSI_SLOTS.lock();
        if quarantine {
            slots.quarantine(self.slot, self.bdf);
        } else {
            slots.release(self.slot, self.bdf);
        }
        self.finished = true;
        !quarantine
    }
}

impl Drop for DriverMsiLease {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.disable_msi_regs();
            idt::clear_driver_msi_slot(self.slot);
            // Fail closed: if dropped without verified teardown, retire the vector slot until reboot.
            DRIVER_MSI_SLOTS.lock().quarantine(self.slot, self.bdf);
            self.finished = true;
        }
    }
}

/// Returns `(active_msi_slots, quarantined_msi_slots)` for `/vm/iommu` and `/drivers` telemetry.
pub fn driver_msi_slot_counts() -> (usize, usize) {
    let slots = DRIVER_MSI_SLOTS.lock();
    (slots.active_count(), slots.quarantined_count())
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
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

#[inline]
unsafe fn mmio_rd32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

#[inline]
unsafe fn mmio_wr32(base: u64, off: u64, val: u32) {
    unsafe { write_volatile((base + off) as *mut u32, val) }
}

#[inline]
unsafe fn mmio_rd64(base: u64, off: u64) -> u64 {
    unsafe { read_volatile((base + off) as *const u64) }
}

#[inline]
unsafe fn mmio_wr64(base: u64, off: u64, val: u64) {
    unsafe { write_volatile((base + off) as *mut u64, val) }
}

fn find_pci_cap(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (pci_read32(bus, dev, func, 0x34) as u8) & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, ptr);
        if (hdr & 0xFF) as u8 == cap_id {
            return Some(ptr);
        }
        let next = ((hdr >> 8) as u8) & 0xFC;
        if next == ptr {
            break;
        }
        ptr = next;
    }
    None
}

fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    let cur = pci_read32(bus, dev, func, aligned);
    let next = (cur & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
    pci_write32(bus, dev, func, aligned, next);
}

fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    ((pci_read32(bus, dev, func, aligned) >> shift) & 0xFFFF) as u16
}

fn wait_trans_pending_clear(bus: u8, dev: u8, func: u8, pcie_cap: u8) -> bool {
    let tp_start = cpu::now_nanos();
    while cpu::now_nanos().saturating_sub(tp_start) < 100_000_000 {
        if (pci_read16(bus, dev, func, pcie_cap + 0x0A) & (1 << 5)) == 0 {
            return true;
        }
        cpu::busy_wait_us(500);
    }
    false
}

fn quiesce_pci_dma(bus: u8, dev: u8, func: u8) -> bool {
    let cur = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, quiesce_pci_command(cur));
    if let Some(cap) = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE) {
        wait_trans_pending_clear(bus, dev, func, cap)
    } else {
        cpu::busy_wait_us(1_000);
        true
    }
}

fn discover_nvidia_slot_funcs() -> Vec<PciFuncInfo> {
    let devs = ring0::gpu_devices();
    let Some(primary) = devs.iter().find(|d| d.vendor == NVIDIA_VENDOR_ID) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for func in 0..8u8 {
        let id = pci_read32(primary.bus, primary.dev, func, 0x00);
        let vendor = (id & 0xFFFF) as u16;
        if vendor == 0xFFFF || vendor == 0 {
            continue;
        }
        let device = (id >> 16) as u16;
        let pcie_cap = find_pci_cap(primary.bus, primary.dev, func, PCI_CAP_ID_PCIE);
        let flr_supported = pcie_cap
            .is_some_and(|c| (pci_read32(primary.bus, primary.dev, func, c + 4) & (1 << 28)) != 0);
        out.push(PciFuncInfo {
            bus: primary.bus,
            dev: primary.dev,
            func,
            vendor,
            device,
            flr_supported,
        });
    }
    out
}

/// Probes the firmware ACPI `IVRS` table and maps the primary AMD-Vi MMIO aperture uncached.
pub fn probe_ivrs() -> Result<IommuInfo, String> {
    let tbl = acpi::find_table_bytes(b"IVRS")
        .ok_or_else(|| String::from("ACPI IVRS table not advertised (AMD-Vi unavailable)"))?;
    if tbl.len() < 48 + 24 {
        let mut msg = String::new();
        write_u64_framed_err_into("ACPI IVRS table truncated (", tbl.len() as u64, " B)", &mut msg);
        return Err(msg);
    }
    let ivinfo = rd_u32(&tbl, 36);
    let efr_supported = (ivinfo & 1) != 0;
    let pa_bits = ((ivinfo >> 8) & 0x7F) as u8;
    let va_bits = ((ivinfo >> 15) & 0x7F) as u8;

    let mut off = 48usize;
    while off + 24 <= tbl.len() {
        let ivhd_type = tbl[off];
        let entry_len = rd_u16(&tbl, off + 2) as usize;
        if entry_len < 24 || off + entry_len > tbl.len() {
            break;
        }
        if matches!(ivhd_type, 0x10 | 0x11 | 0x40) {
            let devid = rd_u16(&tbl, off + 4);
            let cap_off = rd_u16(&tbl, off + 6) as u8;
            let mmio_base = rd_u64(&tbl, off + 8);
            if mmio_base == 0 || (mmio_base & 0x3FFF) != 0 {
                let mut msg = String::new();
                write_iommu_hex_err_into("invalid AMD-Vi IVHD MMIO base ", mmio_base, "", &mut msg);
                return Err(msg);
            }
            let bus = (devid >> 8) as u8;
            let dev = ((devid >> 3) & 0x1F) as u8;
            let func = (devid & 7) as u8;
            let vendor = (pci_read32(bus, dev, func, 0x00) & 0xFFFF) as u16;
            if vendor != AMD_VENDOR_ID {
                let mut msg = String::new();
                write_iommu_ivhd_vendor_err_into((bus, dev, func), vendor, &mut msg);
                return Err(msg);
            }
            let cap_id = (pci_read32(bus, dev, func, cap_off) & 0xFF) as u8;
            if cap_id != PCI_CAP_ID_SECDEV {
                let mut msg = String::new();
                write_iommu_ivhd_cap_err_into(cap_off, cap_id, &mut msg);
                return Err(msg);
            }
            ring0::map_mmio_uc(mmio_base, MMIO_MAP_BYTES).map_err(|e| {
                let mut msg = String::new();
                write_iommu_map_err_into("map AMD-Vi MMIO ", mmio_base, e, &mut msg);
                msg
            })?;
            let (ctrl, status, efr) = unsafe {
                (
                    mmio_rd64(mmio_base, MMIO_CONTROL_OFFSET),
                    mmio_rd64(mmio_base, MMIO_STATUS_OFFSET),
                    if efr_supported {
                        mmio_rd64(mmio_base, MMIO_EXT_FEATURES_OFFSET)
                    } else {
                        0
                    },
                )
            };
            let qemu_ivrs_oem = &tbl[10..16] == b"BOCHS " || &tbl[10..16] == b"QEMU  ";
            return Ok(IommuInfo {
                ivrs_len: tbl.len(),
                ivhd_type,
                devid,
                cap_off,
                mmio_base,
                va_bits,
                pa_bits,
                efr_supported,
                ctrl,
                status,
                efr,
                qemu_amdvi_devfn_quirk: crate::power::snapshot().is_hypervisor && qemu_ivrs_oem,
                gpu_funcs: discover_nvidia_slot_funcs(),
            });
        }
        off += entry_len;
    }
    Err(String::from("ACPI IVRS contains no supported IVHD entry"))
}

/// Probes the firmware ACPI `DMAR` table (Intel VT-d) and snapshots MMIO capabilities for every DRHD.
pub fn probe_dmar() -> Result<VtdInfo, String> {
    let tbl = acpi::find_table_bytes(b"DMAR")
        .ok_or_else(|| String::from("ACPI DMAR table not advertised (Intel VT-d unavailable)"))?;
    let table = parse_dmar(&tbl)?;
    let mut units = Vec::with_capacity(table.drhds.len());
    for drhd in &table.drhds {
        let map_len = drhd.size_bytes.clamp(4096, 64 * 1024);
        ring0::map_mmio_uc(drhd.register_base, map_len).map_err(|e| {
            let mut msg = String::new();
            write_iommu_map_err_into("map Intel VT-d DRHD MMIO ", drhd.register_base, e, &mut msg);
            msg
        })?;
        let regs = unsafe {
            VtdRegSnapshot {
                ver: mmio_rd32(drhd.register_base, VTD_REG_VER),
                cap: mmio_rd64(drhd.register_base, VTD_REG_CAP),
                ecap: mmio_rd64(drhd.register_base, VTD_REG_ECAP),
                gsts: mmio_rd32(drhd.register_base, VTD_REG_GSTS),
            }
        };
        if regs.ver == 0 || regs.ver == 0xFFFF_FFFF || regs.cap == u64::MAX {
            let mut msg = String::new();
            write_iommu_vtd_unresponsive_err_into(drhd.register_base, regs.ver, regs.cap, &mut msg);
            return Err(msg);
        }
        units.push(VtdUnitInfo {
            drhd: drhd.clone(),
            regs,
        });
    }
    Ok(VtdInfo { table, units })
}

fn probe_vtd_any_isolatable() -> Result<VtdInfo, String> {
    let info = probe_dmar()?;
    for unit in &info.units {
        if validate_vtd_unit_for_driver_isolation(&unit.drhd, unit.regs, info.table.host_addr_width)
            .is_ok()
        {
            return Ok(info);
        }
    }
    Err(String::from(
        "no segment-0 Intel VT-d DRHD supports fail-closed per-driver isolation",
    ))
}

fn pci_bridge_bus_range(bus: u8, dev: u8, func: u8) -> Option<(u8, u8)> {
    let id = pci_read32(bus, dev, func, 0x00);
    let vendor = (id & 0xFFFF) as u16;
    if vendor == 0 || vendor == 0xFFFF {
        return None;
    }
    let header_type = ((pci_read32(bus, dev, func, 0x0C) >> 16) & 0x7F) as u8;
    if header_type != 1 {
        return None;
    }
    let [primary, secondary, subordinate, _] = pci_read32(bus, dev, func, 0x18).to_le_bytes();
    if primary != bus || secondary <= bus || subordinate < secondary {
        return None;
    }
    Some((secondary, subordinate))
}

fn resolve_vtd_unit_for_target(
    vtd: &VtdInfo,
    target: PciDeviceTarget,
) -> Result<VtdDriverUnitConfig, String> {
    let idx = select_vtd_drhd_index_for_bdf_with_bridges(
        &vtd.table,
        target.bus,
        target.dev,
        target.func,
        pci_bridge_bus_range,
    )?;
    let unit = vtd
        .units
        .get(idx)
        .ok_or_else(|| String::from("selected Intel VT-d DRHD index out of range"))?;
    validate_vtd_unit_for_driver_isolation(&unit.drhd, unit.regs, vtd.table.host_addr_width)
}

fn get_or_alloc_vtd_tables() -> Result<&'static VtdTables, String> {
    let slot = core::ptr::addr_of_mut!(VTD_TABLES);
    if let Some(t) = unsafe { (*slot).as_ref() } {
        return Ok(t);
    }
    let root_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d root table failed"))?;
    let pt_ctx_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d passthrough context table failed"))?;
    let drv_ctx_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d driver context table failed"))?;
    let io_pml4_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d SLPT PML4 failed"))?;
    let io_pdpt_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d SLPT PDPT failed"))?;
    let io_pd_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d SLPT PD failed"))?;
    let mut io_driver_pts = [0u64; MAX_DRIVER_IOPT_PT_PAGES];
    for pt in &mut io_driver_pts {
        *pt = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("alloc Intel VT-d 4 KiB SLPT PT failed"))?;
    }
    let probe_mapped_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d probe mapped DMA page failed"))?;
    let probe_canary_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc Intel VT-d probe canary DMA page failed"))?;
    unsafe {
        *slot = Some(VtdTables {
            root_pa,
            pt_ctx_pa,
            drv_ctx_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pa,
            io_driver_pts,
            probe_mapped_pa,
            probe_canary_pa,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

#[inline]
unsafe fn clflush_page_if_needed(pa: u64, coherent: bool) {
    if coherent {
        return;
    }
    let mut off = 0u64;
    while off < 4096 {
        unsafe {
            core::arch::asm!(
                "clflush [{}]",
                in(reg) (pa + off),
                options(nostack, preserves_flags)
            );
        }
        off += 64;
    }
    unsafe {
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
}

#[inline]
unsafe fn write_vtd_pair(base_pa: u64, index: usize, entry: [u64; 2]) {
    let ptr = (base_pa + (index as u64) * 16) as *mut u64;
    unsafe {
        write_volatile(ptr, entry[0]);
        write_volatile(ptr.add(1), entry[1]);
    }
}

unsafe fn zero_vtd_slpt(tables: &VtdTables, coherent: bool) {
    unsafe {
        core::ptr::write_bytes(tables.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pdpt_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pd_pa as *mut u8, 0, 4096);
        clflush_page_if_needed(tables.io_pml4_pa, coherent);
        clflush_page_if_needed(tables.io_pdpt_pa, coherent);
        clflush_page_if_needed(tables.io_pd_pa, coherent);
        for &pt_pa in &tables.io_driver_pts {
            core::ptr::write_bytes(pt_pa as *mut u8, 0, 4096);
            clflush_page_if_needed(pt_pa, coherent);
        }
    }
    fence(Ordering::SeqCst);
}

unsafe fn build_vtd_slpt_4kib(
    tables: &VtdTables,
    cfg: &VtdDriverUnitConfig,
    dma_hpa: u64,
    size_bytes: usize,
) {
    let pages = size_bytes >> 12;
    unsafe {
        zero_vtd_slpt(tables, cfg.coherent);
        if pages == 0 {
            return;
        }
        if cfg.slpt_levels == 4 {
            write_volatile(tables.io_pml4_pa as *mut u64, vtd_slpt_branch(tables.io_pdpt_pa));
            clflush_page_if_needed(tables.io_pml4_pa, cfg.coherent);
        }
        write_volatile(tables.io_pdpt_pa as *mut u64, vtd_slpt_branch(tables.io_pd_pa));
        clflush_page_if_needed(tables.io_pdpt_pa, cfg.coherent);
        let mut pt_enabled = [false; MAX_DRIVER_IOPT_PT_PAGES];
        for i in 0..pages {
            let iova = DRIVER_DMA_IOVA_BASE + (i as u64) * (PAGE_SIZE_4K as u64);
            let pd_slot = ((iova >> 21) & 0x1FF) as usize;
            let pt_slot = ((iova >> 12) & 0x1FF) as usize;
            if pd_slot >= MAX_DRIVER_IOPT_PT_PAGES {
                break;
            }
            let pt_pa = tables.io_driver_pts[pd_slot];
            if !pt_enabled[pd_slot] {
                write_volatile((tables.io_pd_pa as *mut u64).add(pd_slot), vtd_slpt_branch(pt_pa));
                pt_enabled[pd_slot] = true;
            }
            let hpa = dma_hpa + (i as u64) * (PAGE_SIZE_4K as u64);
            write_volatile((pt_pa as *mut u64).add(pt_slot), vtd_slpt_leaf_4k(hpa));
        }
        clflush_page_if_needed(tables.io_pd_pa, cfg.coherent);
        for (idx, enabled) in pt_enabled.iter().enumerate() {
            if *enabled {
                clflush_page_if_needed(tables.io_driver_pts[idx], cfg.coherent);
            }
        }
    }
    fence(Ordering::SeqCst);
}

impl BareMetalVtd {
    fn wait_gsts_bit(&self, mask: u32, expect_set: bool) -> bool {
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let gsts = unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_GSTS) };
            let is_set = (gsts & mask) != 0;
            if is_set == expect_set {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    fn wbf_if_needed(&self) -> bool {
        if !self.cfg.rwbf {
            return true;
        }
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            let cmd = vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_WBF;
            mmio_wr32(self.cfg.register_base, VTD_REG_GCMD, cmd);
        }
        self.wait_gsts_bit(VTD_GSTS_WBFS, false)
    }

    fn global_context_invalidate(&self) -> bool {
        unsafe {
            mmio_wr64(
                self.cfg.register_base,
                VTD_REG_CCMD,
                VTD_CCMD_ICC | VTD_CCMD_CIRG_GLOBAL,
            );
        }
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let v = unsafe { mmio_rd64(self.cfg.register_base, VTD_REG_CCMD) };
            if (v & VTD_CCMD_ICC) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    fn global_iotlb_invalidate(&self) -> bool {
        let iotlb_off = self.cfg.iro_bytes + 0x08;
        let mut val = VTD_IOTLB_IVT | VTD_IOTLB_IIRG_GLOBAL;
        if self.cfg.dwd {
            val |= VTD_IOTLB_DRAIN_WRITES;
        }
        if self.cfg.drd {
            val |= VTD_IOTLB_DRAIN_READS;
        }
        unsafe {
            mmio_wr64(self.cfg.register_base, iotlb_off, val);
        }
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let v = unsafe { mmio_rd64(self.cfg.register_base, iotlb_off) };
            if (v & VTD_IOTLB_IVT) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    fn clear_fault_registers(&self) {
        for i in 0..self.cfg.nfr_count {
            let hi_off = self.cfg.fro_bytes + (i as u64) * 16 + 8;
            let hi = unsafe { mmio_rd64(self.cfg.register_base, hi_off) };
            if (hi & (1u64 << 63)) != 0 {
                unsafe { mmio_wr64(self.cfg.register_base, hi_off, 1u64 << 63) };
            }
        }
        unsafe {
            mmio_wr32(self.cfg.register_base, VTD_REG_FSTS, VTD_FSTS_CLEAR_MASK);
        }
        fence(Ordering::SeqCst);
    }

    fn read_frcd(&self, idx: usize) -> [u32; 4] {
        let off = self.cfg.fro_bytes + (idx as u64) * 16;
        let lo = unsafe { mmio_rd64(self.cfg.register_base, off) };
        let hi = unsafe { mmio_rd64(self.cfg.register_base, off + 8) };
        [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
    }
}

impl IommuHardware for BareMetalVtd {
    fn is_enabled(&self) -> bool {
        (unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_GSTS) } & VTD_GSTS_TES) != 0
    }

    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
        pci_read16(func.bus, func.dev, func.func, 0x04)
    }

    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
        pci_write16(func.bus, func.dev, func.func, 0x04, cmd);
    }

    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool {
        quiesce_pci_dma(func.bus, func.dev, func.func)
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        pcie_flr_silenced(func.bus, func.dev, func.func)
    }

    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String> {
        let Some(first_func) = funcs.first() else {
            return Err(String::from("Intel VT-d attach requires at least one PCI function"));
        };
        if funcs.iter().any(|f| f.bus != first_func.bus) {
            return Err(String::from(
                "Intel VT-d per-driver isolation requires functions on a single PCI bus",
            ));
        }
        validate_vtd_driver_dma_hpa_width(guest_hpa, guest_bytes, self.cfg.host_addr_width)?;
        for pa in [
            self.tables.root_pa,
            self.tables.pt_ctx_pa,
            self.tables.drv_ctx_pa,
            self.tables.io_pml4_pa,
            self.tables.io_pdpt_pa,
            self.tables.io_pd_pa,
        ]
        .into_iter()
        .chain(self.tables.io_driver_pts.iter().copied())
        {
            validate_vtd_driver_dma_hpa_width(pa, PAGE_SIZE_4K, self.cfg.host_addr_width)?;
        }
        let map_len = self.cfg.size_bytes.clamp(4096, 64 * 1024);
        ring0::map_mmio_uc(self.cfg.register_base, map_len).map_err(|e| {
            let mut msg = String::new();
            write_iommu_map_err_into("map Intel VT-d DRHD ", self.cfg.register_base, e, &mut msg);
            msg
        })?;

        let slpt_root = if self.cfg.slpt_levels == 4 {
            self.tables.io_pml4_pa
        } else {
            self.tables.io_pdpt_pa
        };
        let pt_ctx = vtd_context_passthrough(self.cfg.aw);
        let iso_ctx = vtd_context_slpt(slpt_root, self.domid, self.cfg.aw);
        let pt_root = vtd_root_entry(self.tables.pt_ctx_pa);
        let drv_root = vtd_root_entry(self.tables.drv_ctx_pa);

        unsafe {
            build_vtd_slpt_4kib(self.tables, &self.cfg, guest_hpa, guest_bytes);
            for devfn in 0..256usize {
                write_vtd_pair(self.tables.pt_ctx_pa, devfn, pt_ctx);
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, pt_ctx);
            }
            for func in funcs {
                let devfn = usize::from((func.dev << 3) | (func.func & 7));
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, iso_ctx);
            }
            for bus in 0..256usize {
                write_vtd_pair(self.tables.root_pa, bus, pt_root);
            }
            for func in funcs {
                write_vtd_pair(self.tables.root_pa, usize::from(func.bus), drv_root);
            }
            clflush_page_if_needed(self.tables.pt_ctx_pa, self.cfg.coherent);
            clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
            clflush_page_if_needed(self.tables.root_pa, self.cfg.coherent);
            fence(Ordering::SeqCst);

            self.saved_fectl = mmio_rd32(self.cfg.register_base, VTD_REG_FECTL);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_FECTL,
                self.saved_fectl | VTD_FECTL_IM,
            );
        }
        self.clear_fault_registers();

        unsafe {
            // Legacy root table mode (TTM bits [11:10] == 0).
            mmio_wr64(
                self.cfg.register_base,
                VTD_REG_RTADDR,
                self.tables.root_pa & ADDR_MASK_4K,
            );
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_SRTP,
            );
        }
        if !self.wait_gsts_bit(VTD_GSTS_RTPS, true) {
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            return Err(String::from("Intel VT-d SRTP acknowledgement timed out"));
        }
        if !self.wbf_if_needed()
            || !self.global_context_invalidate()
            || !self.global_iotlb_invalidate()
        {
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            return Err(String::from(
                "Intel VT-d pre-enable context/IOTLB invalidation timed out",
            ));
        }
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_TE,
            );
        }
        if !self.wait_gsts_bit(VTD_GSTS_TES, true) {
            unsafe {
                let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
                mmio_wr32(
                    self.cfg.register_base,
                    VTD_REG_GCMD,
                    vtd_gcmd_base_from_gsts(gsts) & !VTD_GCMD_TE,
                );
            }
            let disabled = self.wait_gsts_bit(VTD_GSTS_TES, false);
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            if !disabled {
                IOMMU_QUARANTINED.store(true, Ordering::Release);
            }
            return Err(String::from("Intel VT-d Translation Enable timed out"));
        }
        Ok(())
    }

    fn flush_devids_sync(&mut self, _devids: &[u16]) -> bool {
        self.wbf_if_needed() && self.global_context_invalidate() && self.global_iotlb_invalidate()
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        let pt_ctx = vtd_context_passthrough(self.cfg.aw);
        unsafe {
            for &devid in devids {
                let devfn = usize::from((devid & 0xFF) as u8);
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, pt_ctx);
            }
            clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
        }
        fence(Ordering::SeqCst);
    }

    fn read_event_log(&self) -> IommuEventLog {
        let mut count = 0u32;
        let mut first = None;
        for i in 0..self.cfg.nfr_count {
            let rec = self.read_frcd(i);
            if ((rec[3] >> 31) & 1) != 0 {
                if first.is_none() {
                    first = Some(rec);
                }
                count = count.saturating_add(1);
            }
        }
        let fsts = unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_FSTS) };
        if (fsts & 1) != 0 && count == 0 {
            count = 1;
        }
        IommuEventLog { count, first }
    }

    fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        for i in 0..self.cfg.nfr_count {
            if vtd_frcd_matches_devid(self.read_frcd(i), expected_devid) {
                return true;
            }
        }
        false
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        match window {
            Some(_) => Err(String::from("only the IOMMU of AMD can show a window")),
            None => Ok(()),
        }
    }

    fn clear_io_page_tables(&mut self) {
        // Zero ONLY the SLPT pages here (already unreferenced after pass-through Context Entry +
        // synchronous CCMD/IOTLB flush). Root/Context tables stay live until `restore_iommu_registers`
        // disables `GCMD.TE` and confirms `GSTS.TES == 0`.
        unsafe { zero_vtd_slpt(self.tables, self.cfg.coherent) };
    }

    fn restore_iommu_registers(&mut self) {
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) & !VTD_GCMD_TE,
            );
        }
        let disabled = self.wait_gsts_bit(VTD_GSTS_TES, false);
        self.clear_fault_registers();
        unsafe {
            mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl);
        }
        if disabled {
            unsafe {
                core::ptr::write_bytes(self.tables.root_pa as *mut u8, 0, 4096);
                core::ptr::write_bytes(self.tables.pt_ctx_pa as *mut u8, 0, 4096);
                core::ptr::write_bytes(self.tables.drv_ctx_pa as *mut u8, 0, 4096);
                clflush_page_if_needed(self.tables.root_pa, self.cfg.coherent);
                clflush_page_if_needed(self.tables.pt_ctx_pa, self.cfg.coherent);
                clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
            }
            fence(Ordering::SeqCst);
        } else {
            // Fail closed: keep live pass-through Root/Context tables intact and quarantine IOMMU.
            IOMMU_QUARANTINED.store(true, Ordering::Release);
        }
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        IOMMU_QUARANTINED.store(true, Ordering::Release);
        if let Some(hook) = self.on_quarantine.take() {
            hook(guest_hpa, guest_bytes, reason);
        }
    }

    fn release_busy_lock(&mut self) {
        ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        if !is_quarantined() {
            IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
        }
    }
}

fn read_all_pci_mmio_bars() -> Vec<PciMmioBarInfo> {
    let mut bars = Vec::new();
    for d in pci::devices() {
        let id = pci_read32(d.bus, d.dev, d.func, 0x00);
        if id == 0xFFFF_FFFF || (id & 0xFFFF) == 0xFFFF {
            continue;
        }
        let cmd_status = pci_read32(d.bus, d.dev, d.func, 0x04);
        let hdr_reg = pci_read32(d.bus, d.dev, d.func, 0x0C);
        if cmd_status == 0xFFFF_FFFF || hdr_reg == 0xFFFF_FFFF {
            continue;
        }
        let header_type = ((hdr_reg >> 16) & 0x7F) as u8;
        let bar_count: u8 = match header_type {
            0x00 => 6, // Standard PCI endpoint (BAR0..BAR5)
            0x01 => 2, // PCI-to-PCI bridge (only BAR0..BAR1; 0x18..0x24 are bus/window regs)
            _ => 0,
        };
        let mem_enabled = (cmd_status & u32::from(PCI_CMD_MEM_SPACE)) != 0;
        let is_display = d.class == 0x03;
        let mut bar = 0u8;
        while bar < bar_count {
            let lo = pci_read32(d.bus, d.dev, d.func, 0x10 + bar * 4);
            if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
                bar += 1;
                continue;
            }
            let is_64 = ((lo >> 1) & 0x3) == 2;
            let base_lo = u64::from(lo & !0xFu32);
            if is_64 && bar + 1 < bar_count {
                let hi_raw = pci_read32(d.bus, d.dev, d.func, 0x10 + (bar + 1) * 4);
                if hi_raw != 0xFFFF_FFFF {
                    let addr = base_lo | (u64::from(hi_raw) << 32);
                    if addr != 0 {
                        bars.push(PciMmioBarInfo {
                            bus: d.bus,
                            dev: d.dev,
                            func: d.func,
                            is_display,
                            mem_enabled,
                            is_64: true,
                            bar_base: addr,
                            bar_size: None,
                        });
                    }
                }
                bar += 2;
            } else {
                if base_lo != 0 {
                    bars.push(PciMmioBarInfo {
                        bus: d.bus,
                        dev: d.dev,
                        func: d.func,
                        is_display,
                        mem_enabled,
                        is_64: false,
                        bar_base: base_lo,
                        bar_size: None,
                    });
                }
                bar += 1;
            }
        }
    }
    bars
}

fn boot_display_evidence() -> BootDisplayEvidence {
    let (fb_phys, fb_size, _, _, _, _) = forensics::gop_framebuffer_info();
    let gop_in_ram = if fb_phys != 0 && fb_size != 0 {
        let fb_end = fb_phys.saturating_add(fb_size);
        forensics::memory_map_snapshot().iter().any(|&(start, len, kind)| {
            // MemoryKind: Usable=0, AcpiReclaimable=2, Kernel=4, ModelWeights=5, BootReclaimable=6
            matches!(kind, 0 | 2 | 4 | 5 | 6)
                && len != 0
                && fb_phys < start.saturating_add(len)
                && start < fb_end
        })
    } else {
        false
    };
    BootDisplayEvidence {
        gop_fb_phys: fb_phys,
        gop_fb_bytes: fb_size,
        gop_in_ram,
    }
}

fn validate_host_driver_pci_target(target: PciDeviceTarget) -> Result<(), String> {
    let claimed = claimed_host_pci_bdfs();
    if target.class_code == 0x03 {
        let boot = boot_display_evidence();
        let bars = read_all_pci_mmio_bars();
        validate_driver_pci_target_with_boot_display(target, &claimed, boot, &bars)
    } else {
        validate_driver_pci_target_with_boot_display(
            target,
            &claimed,
            BootDisplayEvidence {
                gop_fb_phys: 0,
                gop_fb_bytes: 0,
                gop_in_ram: false,
            },
            &[],
        )
    }
}

fn claimed_host_pci_bdfs() -> Vec<(u8, u8, u8)> {
    let mut bdfs = net::claimed_pci_bdfs();
    for loc in nvme::claimed_pci_bdfs() {
        if !bdfs.contains(&loc) {
            bdfs.push(loc);
        }
    }
    for loc in ahci::claimed_pci_bdfs() {
        if !bdfs.contains(&loc) {
            bdfs.push(loc);
        }
    }
    for (bus, dev, func, _, _, _) in xhci::controllers_info() {
        if !bdfs.contains(&(bus, dev, func)) {
            bdfs.push((bus, dev, func));
        }
    }
    if let Some(loc) = hda::claimed_pci_bdf()
        && !bdfs.contains(&loc)
    {
        bdfs.push(loc);
    }
    if let Some(loc) = virtio_gpu::claimed_pci_bdf()
        && !bdfs.contains(&loc)
    {
        bdfs.push(loc);
    }
    if let Some(loc) = crate::hw_watchdog::claimed_pci_bdf()
        && !bdfs.contains(&loc)
    {
        bdfs.push(loc);
    }
    // Protect all NVIDIA GPU slot functions managed by the kernel GPU arbiter / nvgpu.
    let mut nv_slots = [(0u8, 0u8); 16];
    let mut nv_count = 0usize;
    for d in pci::devices() {
        if d.vendor == NVIDIA_VENDOR_ID
            && !nv_slots[..nv_count].contains(&(d.bus, d.dev))
            && nv_count < nv_slots.len()
        {
            nv_slots[nv_count] = (d.bus, d.dev);
            nv_count += 1;
        }
    }
    for d in pci::devices() {
        if nv_slots[..nv_count].contains(&(d.bus, d.dev)) && !bdfs.contains(&(d.bus, d.dev, d.func))
        {
            bdfs.push((d.bus, d.dev, d.func));
        }
    }
    bdfs
}

fn get_or_alloc_rings() -> Result<&'static IommuRings, String> {
    let slot = core::ptr::addr_of_mut!(RINGS);
    if let Some(r) = unsafe { (*slot).as_ref() } {
        return Ok(r);
    }
    let dev_table_pa = mem::alloc_dma_zeroed(DEV_TABLE_BYTES, 4096)
        .ok_or_else(|| String::from("alloc 2 MiB AMD-Vi device table failed"))?;
    let cmd_buf_pa = mem::alloc_dma_zeroed(RING_BYTES, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi command buffer failed"))?;
    let evt_buf_pa = mem::alloc_dma_zeroed(RING_BYTES, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi event buffer failed"))?;
    let sem_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi completion semaphore failed"))?;
    let io_pml4_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi IO PML4 failed"))?;
    let io_pdpt_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi IO PDPT failed"))?;
    let mut io_pd_pas = [0u64; MAX_IOPT_PD_PAGES];
    for entry in &mut io_pd_pas {
        *entry = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("alloc AMD-Vi IO PD failed"))?;
    }
    let io_window_pds_pa = mem::alloc_dma_zeroed(MAX_READ_WINDOW_PD_PAGES * PAGE_SIZE_4K, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi window tables failed"))?;
    let mut io_driver_pts = [0u64; MAX_DRIVER_IOPT_PT_PAGES];
    for entry in &mut io_driver_pts {
        *entry = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("alloc AMD-Vi 4 KiB driver IO PT failed"))?;
    }
    let driver_probe_mapped_pa = mem::alloc_dma_zeroed(PAGE_SIZE_4K, 4096)
        .ok_or_else(|| String::from("alloc driver probe mapped DMA page failed"))?;
    let driver_probe_canary_pa = mem::alloc_dma_zeroed(PAGE_SIZE_4K, 4096)
        .ok_or_else(|| String::from("alloc driver probe canary DMA page failed"))?;
    unsafe {
        *slot = Some(IommuRings {
            dev_table_pa,
            cmd_buf_pa,
            evt_buf_pa,
            sem_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pas,
            io_window_pds_pa,
            io_driver_pts,
            driver_probe_mapped_pa,
            driver_probe_canary_pa,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

unsafe fn write_dte(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        fence(Ordering::Release);
        write_volatile(ptr, words[0]);
    }
}

unsafe fn build_io_pt_2mib(rings: &IommuRings, guest_hpa: u64, size_bytes: usize) {
    let rw_present = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    let layout = cranos_runtime::guest_memory::GuestRamLayout::new(size_bytes);
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            rw_present | (3u64 << 9) | (rings.io_pdpt_pa & ADDR_MASK_4K),
        );
        let mut pd_enabled = [false; MAX_IOPT_PD_PAGES];
        let mut map_2m = |gpa: u64, hpa: u64| {
            let chunk = (gpa >> 21) as usize;
            let pd_i = chunk / 512;
            let slot = chunk % 512;
            if pd_i >= MAX_IOPT_PD_PAGES {
                return;
            }
            let pd_pa = rings.io_pd_pas[pd_i];
            if !pd_enabled[pd_i] {
                write_volatile(
                    (rings.io_pdpt_pa as *mut u64).add(pd_i),
                    rw_present | (2u64 << 9) | (pd_pa & ADDR_MASK_4K),
                );
                pd_enabled[pd_i] = true;
            }
            write_volatile((pd_pa as *mut u64).add(slot), leaf_2m_pde(hpa));
        };
        let low_chunks = (layout.low_bytes() >> 21) as usize;
        for i in 0..low_chunks {
            let off = (i as u64) << 21;
            map_2m(off, guest_hpa + off);
        }
        let high_chunks = (layout.high_bytes() >> 21) as usize;
        for i in 0..high_chunks {
            let off = (i as u64) << 21;
            map_2m(
                cranos_runtime::guest_memory::HIGH_RAM_GPA_BASE + off,
                guest_hpa + layout.low_bytes() + off,
            );
        }
    }
}

unsafe fn build_io_pt_4kib(rings: &IommuRings, dma_hpa: u64, size_bytes: usize) {
    let pages = size_bytes >> 12;
    unsafe {
        zero_io_pt(rings);
        if pages == 0 {
            return;
        }
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            branch_iopt_entry(rings.io_pdpt_pa, 3),
        );
        write_volatile(
            rings.io_pdpt_pa as *mut u64,
            branch_iopt_entry(rings.io_pd_pas[0], 2),
        );
        let mut pt_enabled = [false; MAX_DRIVER_IOPT_PT_PAGES];
        for i in 0..pages {
            let iova = DRIVER_DMA_IOVA_BASE + (i as u64) * (PAGE_SIZE_4K as u64);
            let pd_slot = ((iova >> 21) & 0x1FF) as usize;
            let pt_slot = ((iova >> 12) & 0x1FF) as usize;
            if pd_slot >= MAX_DRIVER_IOPT_PT_PAGES {
                break;
            }
            let pt_pa = rings.io_driver_pts[pd_slot];
            if !pt_enabled[pd_slot] {
                write_volatile(
                    (rings.io_pd_pas[0] as *mut u64).add(pd_slot),
                    branch_iopt_entry(pt_pa, 1),
                );
                pt_enabled[pd_slot] = true;
            }
            let hpa = dma_hpa + (i as u64) * (PAGE_SIZE_4K as u64);
            write_volatile((pt_pa as *mut u64).add(pt_slot), leaf_4k_pte(hpa));
        }
    }
    fence(Ordering::SeqCst);
}

unsafe fn zero_io_pt(rings: &IommuRings) {
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
        for &pt_pa in &rings.io_driver_pts {
            core::ptr::write_bytes(pt_pa as *mut u8, 0, 4096);
        }
    }
    fence(Ordering::SeqCst);
}

/// Writes the table of the window while the IOMMU works with it. The pages are complete before the first entry
/// leads to them. `None` removes these entries, so the pages stay unreachable after the next flush.
unsafe fn write_window_tables(rings: &IommuRings, window: Option<ReadWindow>) {
    let first = (rings.io_pdpt_pa as *mut u64).wrapping_add((READ_WINDOW_GPA >> 30) as usize);
    unsafe {
        for page in 0..MAX_READ_WINDOW_PD_PAGES {
            write_volatile(first.add(page), 0);
        }
        let Some(window) = window else {
            return fence(Ordering::SeqCst);
        };
        core::ptr::write_bytes(rings.io_window_pds_pa as *mut u8, 0, MAX_READ_WINDOW_PD_PAGES * PAGE_SIZE_4K);
        for (page, slot, entry) in window.entries() {
            write_volatile((rings.io_window_pds_pa as *mut u64).add(page * 512 + slot), entry);
        }
        fence(Ordering::SeqCst);
        for page in 0..window.bytes().div_ceil(1 << 30) {
            let table = rings.io_window_pds_pa + page * PAGE_SIZE_4K as u64;
            write_volatile(first.add(page as usize), branch_iopt_entry(table, 2) & !DTE_FLAG_IW);
        }
    }
    fence(Ordering::SeqCst);
}

impl BareMetalIommu {
    fn push_cmd(&mut self, d: [u32; 4]) {
        let ptr = (self.rings.cmd_buf_pa + (self.cmd_tail as u64)) as *mut u32;
        unsafe {
            for (i, w) in d.iter().enumerate() {
                write_volatile(ptr.add(i), *w);
            }
        }
        self.cmd_tail = (self.cmd_tail + 16) & ((RING_BYTES as u32) - 1);
    }
}

impl IommuHardware for BareMetalIommu {
    fn is_enabled(&self) -> bool {
        (unsafe { mmio_rd64(self.mmio_base, MMIO_CONTROL_OFFSET) } & CONTROL_IOMMU_EN) != 0
    }

    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
        pci_read16(func.bus, func.dev, func.func, 0x04)
    }

    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
        pci_write16(func.bus, func.dev, func.func, 0x04, cmd);
    }

    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool {
        quiesce_pci_dma(func.bus, func.dev, func.func)
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        pcie_flr_silenced(func.bus, func.dev, func.func)
    }

    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String> {
        let pt_dte = passthrough_dte();
        let iso_dte = isolated_v1_dte(self.rings.io_pml4_pa, self.domid);
        unsafe {
            match self.mapping {
                IoptMapping::Guest2Mib => build_io_pt_2mib(self.rings, guest_hpa, guest_bytes),
                IoptMapping::Driver4Kib => build_io_pt_4kib(self.rings, guest_hpa, guest_bytes),
            }
            for id in 0..=u16::MAX {
                write_dte(self.rings.dev_table_pa, id, pt_dte);
            }
            for func in funcs {
                write_dte(self.rings.dev_table_pa, func.devid(), iso_dte);
            }
            fence(Ordering::SeqCst);
            self.saved_devtab = mmio_rd64(self.mmio_base, MMIO_DEV_TABLE_OFFSET);
            self.saved_cmd = mmio_rd64(self.mmio_base, MMIO_CMD_BUF_OFFSET);
            self.saved_evt = mmio_rd64(self.mmio_base, MMIO_EVT_BUF_OFFSET);
            self.saved_ctrl = mmio_rd64(self.mmio_base, MMIO_CONTROL_OFFSET);
            let base_ctrl = self.saved_ctrl & !CONTROL_MANAGED_MASK;
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl);
            let dt_entry = self.rings.dev_table_pa | (((DEV_TABLE_BYTES >> 12) - 1) as u64);
            mmio_wr64(self.mmio_base, MMIO_DEV_TABLE_OFFSET, dt_entry);
            mmio_wr64(self.mmio_base, MMIO_CMD_BUF_OFFSET, self.rings.cmd_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(self.mmio_base, MMIO_CMD_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_CMD_TAIL_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_EVT_BUF_OFFSET, self.rings.evt_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(self.mmio_base, MMIO_EVT_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_EVT_TAIL_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_STATUS_OFFSET, 0);
            fence(Ordering::SeqCst);
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl | CONTROL_MANAGED_MASK);
        }
        self.cmd_tail = 0;
        Ok(())
    }

    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool {
        for &devid in devids {
            self.push_cmd([devid as u32, CMD_INV_DEV_ENTRY << 28, 0, 0]);
        }
        self.push_cmd([
            0,
            (CMD_INV_IOMMU_PAGES << 28) | (self.domid as u32),
            (CMD_INV_ALL_ADDR as u32) | CMD_INV_PAGES_SIZE_PDE,
            (CMD_INV_ALL_ADDR >> 32) as u32,
        ]);
        let seq = COMPL_SEQ.fetch_add(1, Ordering::AcqRel);
        let sem_ptr = self.rings.sem_pa as *mut u64;
        unsafe { write_volatile(sem_ptr, 0) };
        self.push_cmd([
            (self.rings.sem_pa as u32) | CMD_COMPL_WAIT_STORE,
            (CMD_COMPL_WAIT << 28) | ((self.rings.sem_pa >> 32) as u32),
            seq as u32,
            (seq >> 32) as u32,
        ]);
        fence(Ordering::SeqCst);
        unsafe { mmio_wr64(self.mmio_base, MMIO_CMD_TAIL_OFFSET, self.cmd_tail as u64) };
        let start = cpu::now_nanos();
        while unsafe { read_volatile(sem_ptr) } != seq {
            if cpu::now_nanos().saturating_sub(start) > 500_000_000 {
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        let pt_dte = passthrough_dte();
        for &devid in devids {
            unsafe { write_dte(self.rings.dev_table_pa, devid, pt_dte) };
        }
    }

    fn read_event_log(&self) -> IommuEventLog {
        let (evt_head, evt_tail) = unsafe {
            (
                (mmio_rd64(self.mmio_base, MMIO_EVT_HEAD_OFFSET) & 0x7FF0) as u32,
                (mmio_rd64(self.mmio_base, MMIO_EVT_TAIL_OFFSET) & 0x7FF0) as u32,
            )
        };
        let ring_mask = (RING_BYTES as u32) - 1;
        let count = (evt_tail.wrapping_sub(evt_head) & ring_mask) / 16;
        let first = if count > 0 {
            let off = evt_head & ring_mask;
            let p = (self.rings.evt_buf_pa + off as u64) as *const u32;
            Some(unsafe {
                [
                    read_volatile(p),
                    read_volatile(p.add(1)),
                    read_volatile(p.add(2)),
                    read_volatile(p.add(3)),
                ]
            })
        } else {
            None
        };
        IommuEventLog { count, first }
    }

    fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        let (evt_head, evt_tail) = unsafe {
            (
                (mmio_rd64(self.mmio_base, MMIO_EVT_HEAD_OFFSET) & 0x7FF0) as u32,
                (mmio_rd64(self.mmio_base, MMIO_EVT_TAIL_OFFSET) & 0x7FF0) as u32,
            )
        };
        let ring_mask = (RING_BYTES as u32) - 1;
        let count = (evt_tail.wrapping_sub(evt_head) & ring_mask) / 16;
        for i in 0..count {
            let off = evt_head.wrapping_add(i * 16) & ring_mask;
            let p = (self.rings.evt_buf_pa + off as u64) as *const u32;
            let evt = unsafe {
                [
                    read_volatile(p),
                    read_volatile(p.add(1)),
                    read_volatile(p.add(2)),
                    read_volatile(p.add(3)),
                ]
            };
            if is_io_page_fault_for_device(
                evt,
                expected_devid,
                self.qemu_amdvi_devfn_quirk,
            ) {
                return true;
            }
        }
        false
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        unsafe { write_window_tables(self.rings, window) };
        Ok(())
    }

    fn clear_io_page_tables(&mut self) {
        unsafe { zero_io_pt(self.rings) };
    }

    fn restore_iommu_registers(&mut self) {
        unsafe {
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl & !CONTROL_MANAGED_MASK);
            mmio_wr64(self.mmio_base, MMIO_DEV_TABLE_OFFSET, self.saved_devtab);
            mmio_wr64(self.mmio_base, MMIO_CMD_BUF_OFFSET, self.saved_cmd);
            mmio_wr64(self.mmio_base, MMIO_EVT_BUF_OFFSET, self.saved_evt);
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl);
        }
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        if self.domid == DRIVER_PCI_DOMID {
            ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        }
        IOMMU_QUARANTINED.store(true, Ordering::Release);
        if let Some(hook) = self.on_quarantine.take() {
            hook(guest_hpa, guest_bytes, reason);
        }
    }

    fn release_busy_lock(&mut self) {
        if self.domid == DRIVER_PCI_DOMID {
            ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        }
        IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
    }
}

impl GpuIsolationGuard {
    /// Isolates every active function of the host NVIDIA GPU slot into AMD-Vi domain `1`
    /// translating `[0, guest_bytes)` -> `[guest_hpa, guest_hpa + guest_bytes)` via 2 MiB leaves,
    /// registering an optional `on_quarantine` callback invoked if teardown or rollback must pin
    /// the guest RAM span permanently.
    pub fn attach_with_quarantine(
        info: &IommuInfo,
        guest_hpa: u64,
        guest_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<Self, String> {
        if is_quarantined() {
            return Err(String::from(
                "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
            ));
        }
        let layout = cranos_runtime::guest_memory::GuestRamLayout::new(guest_bytes);
        let max_gpa = layout
            .high_gpa_range()
            .map_or(layout.low_bytes(), |r| r.end);
        let max_iopt_bytes = (MAX_IOPT_PD_PAGES as u64) << 30;
        if max_gpa > max_iopt_bytes {
            let mut msg = String::new();
            write_iommu_gpa_capacity_err_into(max_gpa, max_iopt_bytes, &mut msg);
            return Err(msg);
        }
        if IOMMU_OWNER
            .compare_exchange(
                IOMMU_OWNER_FREE,
                IOMMU_OWNER_GPU,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Err(String::from("AMD-Vi isolation domain already in use"));
        }
        let rings = match get_or_alloc_rings() {
            Ok(r) => r,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalIommu {
            mmio_base: info.mmio_base,
            rings,
            domid: GUEST_GPU_DOMID,
            mapping: IoptMapping::Guest2Mib,
            qemu_amdvi_devfn_quirk: info.qemu_amdvi_devfn_quirk,
            cmd_tail: 0,
            saved_devtab: 0,
            saved_cmd: 0,
            saved_evt: 0,
            saved_ctrl: 0,
            on_quarantine: Some(Box::new(on_quarantine)),
        };
        let session = IsolationSession::attach(hw, info.gpu_funcs.clone(), guest_hpa, guest_bytes)?;
        Ok(Self { session })
    }

    /// Isolates the host NVIDIA GPU slot into AMD-Vi domain `1` and registers it as the active
    /// GPU-service isolation domain for weights-only [`ReadWindow`] management.
    pub fn attach_active_with_quarantine(
        info: &IommuInfo,
        guest_hpa: u64,
        guest_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<GpuIsolationHandle, String> {
        let guard = Self::attach_with_quarantine(info, guest_hpa, guest_bytes, on_quarantine)?;
        let mut slot = ACTIVE_GPU_IOMMU.lock();
        if slot.is_some() {
            drop(slot);
            let _ = guard.release_with_reset(TeardownReset::FlrSupportedFuncs);
            return Err(String::from("active GPU IOMMU handle already registered"));
        }
        *slot = Some(ActiveGpuIsolation { guard, window: None });
        Ok(GpuIsolationHandle { _private: () })
    }

    pub fn open_read_window(&mut self, window: ReadWindow) -> Result<(), String> {
        self.session.open_read_window(window)
    }

    #[must_use]
    pub fn close_read_window(&mut self) -> bool {
        self.session.close_read_window()
    }

    pub const fn read_window(&self) -> Option<ReadWindow> {
        self.session.read_window()
    }

    /// Isolates the host NVIDIA GPU slot into AMD-Vi domain `1` without a custom quarantine hook.
    pub fn attach(info: &IommuInfo, guest_hpa: u64, guest_bytes: usize) -> Result<Self, String> {
        Self::attach_with_quarantine(info, guest_hpa, guest_bytes, |_, _, _| {})
    }

    /// Quiesces DMA across all slot functions, runs `reset` while AMD-Vi still isolates the slot,
    /// restores passthrough DTEs on success (or quarantines the domain and RAM on failure), and
    /// returns telemetry.
    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        self.session.release_with_reset(reset)
    }
}

/// Hardware-validated MMIO BAR window discovered on an unclaimed non-boot-critical PCI function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbedPciBar {
    pub bar_index: u8,
    pub phys_base: u64,
    pub size: u64,
}

/// Validates that an unclaimed, non-boot-critical PCI function with exact `expected_vid:expected_did`
/// is live at `bus:dev.func`.
pub fn probe_unclaimed_pci_device(
    bus: u8,
    dev: u8,
    func: u8,
    expected_vid: u16,
    expected_did: u16,
) -> Result<PciDeviceTarget, String> {
    if dev >= 32 || func >= 8 {
        let mut msg = String::new();
        write_pci_bdf_error_into("invalid PCI BDF ", (bus, dev, func), "", &mut msg);
        return Err(msg);
    }
    let target = read_pci_target(bus, dev, func).ok_or_else(|| {
        let mut msg = String::new();
        write_pci_bdf_error_into("no PCI device present at ", (bus, dev, func), "", &mut msg);
        msg
    })?;
    if target.vendor != expected_vid || target.device != expected_did {
        let mut msg = String::new();
        write_pci_vid_did_mismatch_into(
            (bus, dev, func),
            (target.vendor, target.device),
            (expected_vid, expected_did),
            &mut msg,
        );
        return Err(msg);
    }
    validate_host_driver_pci_target(target)?;
    Ok(target)
}

/// Exclusive RAII ownership lease for an unclaimed, non-boot-critical PCI function.
///
/// Required by type signature before any BAR sizing, `PCI_COMMAND` write, MMIO enable, or AMD-Vi
/// attach so concurrent MMIO-only drivers, DMA drivers, and `/vm/iommu/driver_probe` can never
/// race on or touch a reserved or quarantined PCI function.
pub struct PciFunctionLease {
    target: PciDeviceTarget,
    active: bool,
}

impl PciFunctionLease {
    pub fn acquire(target: PciDeviceTarget) -> Result<Self, String> {
        validate_host_driver_pci_target(target)?;
        let mut table = PCI_RESERVATIONS.lock();
        if virtio_gpu::claimed_pci_bdf() == Some((target.bus, target.dev, target.func)) {
            let mut msg = String::new();
            write_pci_bdf_error_into(
                "PCI function ",
                (target.bus, target.dev, target.func),
                " is claimed by the kernel virtio-gpu driver",
                &mut msg,
            );
            return Err(msg);
        }
        table.try_reserve((target.bus, target.dev, target.func), is_quarantined())?;
        Ok(Self {
            target,
            active: true,
        })
    }

    pub const fn target(&self) -> PciDeviceTarget {
        self.target
    }

    /// Permanently quarantines this PCI function so no subsequent MMIO or DMA driver can touch it
    /// until reboot.
    pub fn quarantine_forever(&mut self) {
        if self.active {
            self.active = false;
            PCI_RESERVATIONS
                .lock()
                .quarantine((self.target.bus, self.target.dev, self.target.func));
        }
    }
}

impl Drop for PciFunctionLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            PCI_RESERVATIONS
                .lock()
                .release((self.target.bus, self.target.dev, self.target.func));
        }
    }
}

/// Safely sizes and returns an assigned MMIO BAR on an exclusively reserved unclaimed PCI function,
/// keeping `PCI_COMMAND` silenced (`INTX_DISABLE`, Bus Master & Memory disabled) during BAR sizing.
pub fn probe_unclaimed_pci_bar_mmio(
    lease: &PciFunctionLease,
    bar_index: u8,
) -> Result<ProbedPciBar, String> {
    if bar_index >= 6 {
        let mut msg = String::new();
        write_u64_framed_err_into("invalid PCI BAR index ", u64::from(bar_index), "", &mut msg);
        return Err(msg);
    }
    let target = lease.target();
    validate_host_driver_pci_target(target)?;
    let (bus, dev, func) = (target.bus, target.dev, target.func);
    let mut skip_next = false;
    for i in 0..bar_index {
        if skip_next {
            skip_next = false;
            continue;
        }
        let lo = pci_read32(bus, dev, func, 0x10 + i * 4);
        if (lo & 1) == 0 && ((lo >> 1) & 0x3) == 0x2 {
            skip_next = true;
        }
    }
    if skip_next {
        let mut msg = String::new();
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is upper dword of a 64-bit BAR",
            &mut msg,
        );
        return Err(msg);
    }
    let off_lo = 0x10 + bar_index * 4;
    let orig_lo = pci_read32(bus, dev, func, off_lo);
    if (orig_lo & 1) != 0 {
        let mut msg = String::new();
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is I/O space, not MMIO",
            &mut msg,
        );
        return Err(msg);
    }
    let bar_type = (orig_lo >> 1) & 0x3;
    let is_64 = match bar_type {
        0x0 => false,
        0x2 => {
            if bar_index >= 5 {
                let mut msg = String::new();
                write_pci_bar_error_into(
                    (bus, dev, func),
                    "64-bit BAR",
                    bar_index,
                    " out of range",
                    &mut msg,
                );
                return Err(msg);
            }
            true
        }
        _ => {
            let mut msg = String::new();
            write_pci_bar_type_err_into((bus, dev, func), bar_index, bar_type, &mut msg);
            return Err(msg);
        }
    };
    let orig_hi = if is_64 {
        pci_read32(bus, dev, func, off_lo + 4)
    } else {
        0
    };
    let base = u64::from(orig_lo & !0xFu32) | (u64::from(orig_hi) << 32);
    if base == 0 {
        let mut msg = String::new();
        write_pci_bar_error_into((bus, dev, func), "BAR", bar_index, " is unassigned", &mut msg);
        return Err(msg);
    }

    // Silence device decoding before probing BAR size mask; leave silenced on return.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    pci_write32(bus, dev, func, off_lo, 0xFFFF_FFFF);
    let mask_lo = pci_read32(bus, dev, func, off_lo);
    pci_write32(bus, dev, func, off_lo, orig_lo);
    let size = if is_64 {
        pci_write32(bus, dev, func, off_lo + 4, 0xFFFF_FFFF);
        let mask_hi = pci_read32(bus, dev, func, off_lo + 4);
        pci_write32(bus, dev, func, off_lo + 4, orig_hi);
        let mask = u64::from(mask_lo & !0xFu32) | (u64::from(mask_hi) << 32);
        if mask == 0 {
            let mut msg = String::new();
            write_pci_bar_error_into(
                (bus, dev, func),
                "BAR",
                bar_index,
                " returned zero size mask",
                &mut msg,
            );
            return Err(msg);
        }
        (!mask).wrapping_add(1)
    } else {
        let mask = u64::from(mask_lo & !0xFu32);
        if mask == 0 {
            let mut msg = String::new();
            write_pci_bar_error_into(
                (bus, dev, func),
                "BAR",
                bar_index,
                " returned zero size mask",
                &mut msg,
            );
            return Err(msg);
        }
        ((!mask) & 0xFFFF_FFFF).wrapping_add(1)
    };
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);

    if size < 4 || size > (1u64 << 30) || !size.is_power_of_two() || (base & (size - 1)) != 0 {
        let mut msg = String::new();
        write_pci_bar_geometry_err_into((bus, dev, func), bar_index, base, size, &mut msg);
        return Err(msg);
    }
    Ok(ProbedPciBar {
        bar_index,
        phys_base: base,
        size,
    })
}

/// Returns whether the exclusively leased PCI function advertises a PCI Express capability
/// (which exposes the hardware `Transactions Pending` bit verified by `quiesce_pci_dma`).
pub fn pci_has_pcie_cap(lease: &PciFunctionLease) -> bool {
    let t = lease.target();
    find_pci_cap(t.bus, t.dev, t.func, PCI_CAP_ID_PCIE).is_some()
}

/// Runs a bounded kernel-side DMA-idle probe for supported legacy non-PCIe devices after
/// disabling Bus Master (keeping MMIO decoding enabled only for the status read).
/// Returns `false` for unknown legacy devices or on timeout so callers fail closed to quarantine.
pub fn verify_legacy_pci_dma_idle(
    lease: &PciFunctionLease,
    bar0: Option<(u64, usize)>,
    timeout_ms: u64,
) -> bool {
    let t = lease.target();
    // Silence Bus Master while keeping BAR MMIO readable to sample hardware DMA-idle status.
    set_pci_driver_mmio_only(lease, true);
    if t.vendor == QEMU_EDU_VENDOR
        && t.device == QEMU_EDU_DEVICE
        && let Some((bar0_phys, len)) = bar0
        && len >= (EDU_REG_DMA_CMD as usize) + 8
    {
        wait_edu_dma_idle(bar0_phys, timeout_ms)
    } else {
        false
    }
}

/// Enables or disables Memory Space decoding (without Bus Master and with INTx disabled) on an
/// exclusively reserved unclaimed PCI function used by a non-DMA MMIO-only Ring-3 driver.
pub fn set_pci_driver_mmio_only(lease: &PciFunctionLease, enable: bool) {
    let target = lease.target();
    let cmd = if enable {
        PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE
    } else {
        PCI_CMD_INTX_DISABLE
    };
    pci_write16(target.bus, target.dev, target.func, 0x04, cmd);
}

impl DriverPciIsolationGuard {
    fn attach_amd_driver_inner(
        info: &IommuInfo,
        target: PciDeviceTarget,
        resolve_span: impl FnOnce(&'static IommuRings) -> Result<(u64, usize), String>,
        on_quarantine: Option<QuarantineCallback>,
    ) -> Result<(Self, &'static IommuRings), String> {
        if is_quarantined() {
            return Err(String::from(
                "IOMMU domain quarantined after previous DMA drain/detach failure; reboot required",
            ));
        }
        validate_host_driver_pci_target(target)?;
        if IOMMU_OWNER
            .compare_exchange(
                IOMMU_OWNER_FREE,
                IOMMU_OWNER_DRIVER,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Err(String::from("IOMMU isolation domain already in use"));
        }
        let rings = match get_or_alloc_rings() {
            Ok(r) => r,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let (dma_hpa, dma_bytes) = match resolve_span(rings) {
            Ok(span) => span,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalIommu {
            mmio_base: info.mmio_base,
            rings,
            domid: DRIVER_PCI_DOMID,
            mapping: IoptMapping::Driver4Kib,
            qemu_amdvi_devfn_quirk: info.qemu_amdvi_devfn_quirk,
            cmd_tail: 0,
            saved_devtab: 0,
            saved_cmd: 0,
            saved_evt: 0,
            saved_ctrl: 0,
            on_quarantine,
        };
        let func_info = target.to_func_info();
        let session = if dma_bytes == 0 {
            IsolationSession::attach_driver_zero_dma(hw, func_info)?
        } else {
            IsolationSession::attach_driver(hw, func_info, dma_hpa, dma_bytes)?
        };
        ACTIVE_DRIVER_BDF.store(0x8000_0000 | u32::from(func_info.devid()), Ordering::Release);
        Ok((
            Self {
                bdf: (target.bus, target.dev, target.func),
                backend: "amd-vi",
                session: DriverIsolationSession::AmdVi(session),
            },
            rings,
        ))
    }

    fn attach_vtd_driver_inner(
        vtd: &VtdInfo,
        target: PciDeviceTarget,
        resolve_span: impl FnOnce(&'static VtdTables) -> Result<(u64, usize), String>,
        on_quarantine: Option<QuarantineCallback>,
    ) -> Result<(Self, &'static VtdTables), String> {
        if is_quarantined() {
            return Err(String::from(
                "IOMMU domain quarantined after previous DMA drain/detach failure; reboot required",
            ));
        }
        validate_host_driver_pci_target(target)?;
        let cfg = resolve_vtd_unit_for_target(vtd, target)?;
        if IOMMU_OWNER
            .compare_exchange(
                IOMMU_OWNER_FREE,
                IOMMU_OWNER_DRIVER,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Err(String::from("IOMMU isolation domain already in use"));
        }
        let tables = match get_or_alloc_vtd_tables() {
            Ok(t) => t,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let (dma_hpa, dma_bytes) = match resolve_span(tables) {
            Ok(span) => span,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalVtd {
            cfg,
            tables,
            domid: DRIVER_PCI_DOMID,
            saved_fectl: 0,
            on_quarantine,
        };
        let func_info = target.to_func_info();
        let session = if dma_bytes == 0 {
            IsolationSession::attach_driver_zero_dma(hw, func_info)?
        } else {
            IsolationSession::attach_driver(hw, func_info, dma_hpa, dma_bytes)?
        };
        ACTIVE_DRIVER_BDF.store(0x8000_0000 | u32::from(func_info.devid()), Ordering::Release);
        Ok((
            Self {
                bdf: (target.bus, target.dev, target.func),
                backend: "intel-vtd",
                session: DriverIsolationSession::IntelVtd(session),
            },
            tables,
        ))
    }

    pub const fn bdf(&self) -> (u8, u8, u8) {
        self.bdf
    }

    pub const fn backend(&self) -> &'static str {
        self.backend
    }

    /// Isolates an exclusively leased unclaimed PCI function for an MSI-only (`PciIrq` without
    /// `PciDma`) Ring-3 driver into hardware IOMMU domain [`DRIVER_PCI_DOMID`] with ZERO mapped DMA pages.
    pub fn attach_zero_dma_for_driver(lease: &PciFunctionLease) -> Result<Self, String> {
        if let Ok(info) = probe_ivrs() {
            let (guard, _) =
                Self::attach_amd_driver_inner(&info, lease.target(), |_| Ok((0, 0)), None)?;
            return Ok(guard);
        }
        let vtd = probe_dmar().map_err(|e| {
            let mut msg = String::new();
            write_storage_text_parts_into("IOMMU unavailable: ", &e, "", &mut msg);
            msg
        })?;
        let (guard, _) =
            Self::attach_vtd_driver_inner(&vtd, lease.target(), |_| Ok((0, 0)), None)?;
        Ok(guard)
    }

    /// Isolates an exclusively leased unclaimed PCI function for a Ring-3 driver into hardware
    /// IOMMU (AMD-Vi or Intel VT-d) domain [`DRIVER_PCI_DOMID`] mapping
    /// `[DRIVER_DMA_IOVA_BASE, +dma_bytes)` -> `[dma_hpa, +dma_bytes)` with 4 KiB page granularity.
    /// Invokes `on_quarantine` synchronously before returning `Err` if attach + rollback both time
    /// out (`AttachRollbackFailed`).
    pub fn attach_for_driver_with_quarantine(
        lease: &PciFunctionLease,
        dma_hpa: u64,
        dma_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<Self, String> {
        validate_driver_dma_span(dma_hpa, dma_bytes)?;
        if let Ok(info) = probe_ivrs() {
            let (guard, _) = Self::attach_amd_driver_inner(
                &info,
                lease.target(),
                |_| Ok((dma_hpa, dma_bytes)),
                Some(Box::new(on_quarantine)),
            )?;
            return Ok(guard);
        }
        let vtd = probe_dmar().map_err(|e| {
            let mut msg = String::new();
            write_storage_text_parts_into("IOMMU unavailable: ", &e, "", &mut msg);
            msg
        })?;
        let (guard, _) = Self::attach_vtd_driver_inner(
            &vtd,
            lease.target(),
            |_| Ok((dma_hpa, dma_bytes)),
            Some(Box::new(on_quarantine)),
        )?;
        Ok(guard)
    }

    /// Acquires `IOMMU_BUSY` before exposing the dedicated probe scratch pages (`mapped_pa`,
    /// `canary_pa`) and attaches `lease.target()` into `DRIVER_PCI_DOMID` (AMD-Vi or Intel VT-d)
    /// with `PCI_COMMAND` still silenced.
    fn attach_probe_scratch(lease: &PciFunctionLease) -> Result<(Self, u64, u64), String> {
        if let Ok(info) = probe_ivrs() {
            let (guard, rings) = Self::attach_amd_driver_inner(
                &info,
                lease.target(),
                |rings| {
                    let mapped_pa = rings.driver_probe_mapped_pa;
                    let canary_pa = rings.driver_probe_canary_pa;
                    if canary_pa >= DRIVER_DMA_IOVA_BASE
                        && canary_pa < DRIVER_DMA_IOVA_BASE + PAGE_SIZE_4K as u64
                    {
                        return Err(String::from(
                            "canary DMA page overlaps mapped driver IOVA window",
                        ));
                    }
                    Ok((mapped_pa, PAGE_SIZE_4K))
                },
                None,
            )?;
            return Ok((guard, rings.driver_probe_mapped_pa, rings.driver_probe_canary_pa));
        }
        let vtd = probe_dmar().map_err(|e| {
            let mut msg = String::new();
            write_storage_text_parts_into("IOMMU unavailable: ", &e, "", &mut msg);
            msg
        })?;
        let (guard, tables) = Self::attach_vtd_driver_inner(
            &vtd,
            lease.target(),
            |tables| {
                let mapped_pa = tables.probe_mapped_pa;
                let canary_pa = tables.probe_canary_pa;
                if canary_pa >= DRIVER_DMA_IOVA_BASE
                    && canary_pa < DRIVER_DMA_IOVA_BASE + PAGE_SIZE_4K as u64
                {
                    return Err(String::from(
                        "canary DMA page overlaps mapped driver IOVA window",
                    ));
                }
                Ok((mapped_pa, PAGE_SIZE_4K))
            },
            None,
        )?;
        Ok((guard, tables.probe_mapped_pa, tables.probe_canary_pa))
    }

    pub fn open_read_window(&mut self, window: ReadWindow) -> Result<(), String> {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.open_read_window(window),
            DriverIsolationSession::IntelVtd(s) => s.open_read_window(window),
        }
    }

    #[must_use]
    pub fn close_read_window(&mut self) -> bool {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.close_read_window(),
            DriverIsolationSession::IntelVtd(s) => s.close_read_window(),
        }
    }

    pub fn enable_bus_master(&mut self) {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.enable_isolated_bus_master(),
            DriverIsolationSession::IntelVtd(s) => s.enable_isolated_bus_master(),
        }
    }

    pub fn enable_bus_master_no_intx(&mut self) {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.enable_isolated_bus_master_no_intx(),
            DriverIsolationSession::IntelVtd(s) => s.enable_isolated_bus_master_no_intx(),
        }
    }

    pub const fn iova_base(&self) -> u64 {
        DRIVER_DMA_IOVA_BASE
    }

    pub fn read_event_log(&self) -> IommuEventLog {
        match &self.session {
            DriverIsolationSession::AmdVi(s) => s.read_event_log(),
            DriverIsolationSession::IntelVtd(s) => s.read_event_log(),
        }
    }

    pub fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        match &self.session {
            DriverIsolationSession::AmdVi(s) => s.has_io_page_fault_for(expected_devid),
            DriverIsolationSession::IntelVtd(s) => s.has_io_page_fault_for(expected_devid),
        }
    }

    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        match self.session {
            DriverIsolationSession::AmdVi(s) => s.release_with_reset(reset),
            DriverIsolationSession::IntelVtd(s) => s.release_with_reset(reset),
        }
    }

    pub fn quarantine_unverified_drain(self) -> TeardownOutcome {
        match self.session {
            DriverIsolationSession::AmdVi(s) => s.quarantine_unverified_drain(),
            DriverIsolationSession::IntelVtd(s) => s.quarantine_unverified_drain(),
        }
    }
}

fn pcie_flr_silenced(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let cap = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE).ok_or_else(|| {
        let mut msg = String::new();
        write_pci_bdf_error_into("", (bus, dev, func), " has no PCIe capability", &mut msg);
        msg
    })?;
    let dev_cap = pci_read32(bus, dev, func, cap + 0x04);
    if (dev_cap & (1 << 28)) == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into("", (bus, dev, func), " does not advertise FLReset+", &mut msg);
        return Err(msg);
    }
    let t0 = cpu::now_nanos();
    let saved_cl_lat = pci_read32(bus, dev, func, 0x0C);
    let mut saved_bars = [0u32; 6];
    for (i, slot) in saved_bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    let saved_rom = pci_read32(bus, dev, func, 0x30);
    let saved_int = pci_read32(bus, dev, func, 0x3C);
    let saved_dev_ctl = pci_read16(bus, dev, func, cap + 0x08);

    // Silence INTx, Bus Master, Memory, and I/O transactions before issuing InitiateFLR.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    let trans_pending_cleared = wait_trans_pending_clear(bus, dev, func, cap);

    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl | (1 << 15));
    cpu::busy_wait_us(105_000);

    let ready_start = cpu::now_nanos();
    let mut id = pci_read32(bus, dev, func, 0x00);
    while (id & 0xFFFF) == 0xFFFF && cpu::now_nanos().saturating_sub(ready_start) < 500_000_000 {
        cpu::busy_wait_us(1_000);
        id = pci_read32(bus, dev, func, 0x00);
    }
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF || vendor == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into("", (bus, dev, func), " did not return from PCIe FLR", &mut msg);
        return Err(msg);
    }

    pci_write32(bus, dev, func, 0x0C, saved_cl_lat);
    for (i, &bar) in saved_bars.iter().enumerate() {
        pci_write32(bus, dev, func, 0x10 + (i as u8) * 4, bar);
    }
    pci_write32(bus, dev, func, 0x30, saved_rom);
    pci_write32(bus, dev, func, 0x3C, saved_int);
    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl & !(1 << 15));
    // Leave PCI_COMMAND silenced (Bus Master disabled) until AMD-Vi passthrough restore finishes.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    cpu::busy_wait_us(5_000);

    Ok(FlrResult {
        vendor,
        device,
        elapsed_ms: cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        trans_pending_cleared,
    })
}

/// Executes a PCIe Base Spec §6.6.2 Function-Level Reset on `bus:dev.func`, saving and restoring
/// the type-0 BAR, command, interrupt, and PCIe `DevCtl` registers around the 105 ms recovery window.
pub fn pcie_flr(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let saved_cmd = pci_read16(bus, dev, func, 0x04);
    let res = pcie_flr_silenced(bus, dev, func)?;
    pci_write16(bus, dev, func, 0x04, saved_cmd);
    cpu::busy_wait_us(5_000);
    Ok(res)
}

/// Formats firmware AMD-Vi (`IVRS`) and Intel VT-d (`DMAR`) IOMMU capability state as JSON.
pub fn status_json() -> String {
    let hdr = IommuStatusHeaderView {
        busy: is_busy(),
        active_driver_bdf: active_driver_domain_bdf(),
        quarantined: is_quarantined(),
        driver_msi_active_slots: driver_msi_slot_counts().0,
        driver_msi_quarantined_slots: driver_msi_slot_counts().1,
    };
    let amd = probe_ivrs();
    let intel = probe_dmar();

    let mut gpu_views: Vec<IommuGpuFuncView> = Vec::new();
    let amd_view = match &amd {
        Ok(info) => {
            gpu_views.reserve_exact(info.gpu_funcs.len());
            for f in &info.gpu_funcs {
                gpu_views.push(IommuGpuFuncView {
                    bus: f.bus,
                    dev: f.dev,
                    func: f.func,
                    devid: f.devid(),
                    vendor: f.vendor,
                    device: f.device,
                    flr_supported: f.flr_supported,
                });
            }
            Ok(IommuAmdViView {
                ivrs_len: info.ivrs_len,
                ivhd_type: info.ivhd_type,
                devid: info.devid,
                cap_off: info.cap_off,
                mmio_base: info.mmio_base,
                va_bits: info.va_bits,
                pa_bits: info.pa_bits,
                efr_supported: info.efr_supported,
                ctrl: info.ctrl,
                status: info.status,
                efr: info.efr,
                gpu_funcs: &gpu_views,
            })
        }
        Err(e) => Err(e.as_str()),
    };

    let mut scope_views: Vec<IommuVtdScopeView<'_>> = Vec::new();
    let mut scope_ranges: Vec<(usize, usize)> = Vec::new();
    if let Ok(vtd) = &intel {
        for u in &vtd.units {
            let start = scope_views.len();
            for s in &u.drhd.scopes {
                scope_views.push(IommuVtdScopeView {
                    scope_type: s.scope_type,
                    enum_id: s.enum_id,
                    start_bus: s.start_bus,
                    path: &s.path,
                });
            }
            scope_ranges.push((start, scope_views.len()));
        }
    }
    let mut unit_views: Vec<IommuVtdUnitView<'_>> = Vec::new();
    let vtd_view = match &intel {
        Ok(vtd) => {
            unit_views.reserve_exact(vtd.units.len());
            for (u, &(start, end)) in vtd.units.iter().zip(scope_ranges.iter()) {
                unit_views.push(IommuVtdUnitView {
                    segment: u.drhd.segment,
                    register_base: u.drhd.register_base,
                    size_bytes: u.drhd.size_bytes,
                    include_pci_all: u.drhd.include_pci_all,
                    ver_major: u.regs.ver_major(),
                    ver_minor: u.regs.ver_minor(),
                    cap: u.regs.cap,
                    ecap: u.regs.ecap,
                    gsts: u.regs.gsts,
                    ndoms: u.regs.ndoms(),
                    sagaw: u.regs.sagaw(),
                    mgaw: u.regs.mgaw(),
                    qi_sup: u.regs.qi_supported(),
                    ir_sup: u.regs.ir_supported(),
                    pt_sup: u.regs.pt_supported(),
                    translation_enabled: u.regs.translation_enabled(),
                    scopes: &scope_views[start..end],
                });
            }
            Ok(IommuVtdView {
                dmar_len: vtd.table.len,
                host_addr_width: vtd.table.host_addr_width,
                flags: vtd.table.flags,
                intr_remap: vtd.table.intr_remap,
                x2apic_opt_out: vtd.table.x2apic_opt_out,
                rmrr_count: vtd.table.rmrrs.len(),
                other_structures: vtd.table.other_structures,
                units: &unit_views,
            })
        }
        Err(e) => Err(e.as_str()),
    };

    let mut out = String::with_capacity(1024);
    write_iommu_status_json_into(
        &hdr,
        amd_view.as_ref().map_err(|e| *e),
        vtd_view.as_ref().map_err(|e| *e),
        &mut out,
    );
    out
}

fn read_pci_target(bus: u8, dev: u8, func: u8) -> Option<PciDeviceTarget> {
    let id = pci_read32(bus, dev, func, 0x00);
    let vendor = (id & 0xFFFF) as u16;
    if vendor == 0 || vendor == 0xFFFF {
        return None;
    }
    let device = (id >> 16) as u16;
    let class_reg = pci_read32(bus, dev, func, 0x08);
    let class_code = ((class_reg >> 24) & 0xFF) as u8;
    let subclass = ((class_reg >> 16) & 0xFF) as u8;
    let prog_if = ((class_reg >> 8) & 0xFF) as u8;
    let flr_supported = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE)
        .is_some_and(|c| (pci_read32(bus, dev, func, c + 4) & (1 << 28)) != 0);
    Some(PciDeviceTarget {
        bus,
        dev,
        func,
        vendor,
        device,
        class_code,
        subclass,
        prog_if,
        flr_supported,
    })
}

fn read_pci_bar0_mmio(bus: u8, dev: u8, func: u8) -> Result<u64, String> {
    let lo = pci_read32(bus, dev, func, 0x10);
    if (lo & 1) != 0 {
        let mut msg = String::new();
        write_pci_bar_error_into((bus, dev, func), "BAR", 0, " is I/O space, not MMIO", &mut msg);
        return Err(msg);
    }
    let mut base = u64::from(lo & !0xFu32);
    if ((lo >> 1) & 0x3) == 0x2 {
        let hi = pci_read32(bus, dev, func, 0x14);
        base |= u64::from(hi) << 32;
    }
    if base == 0 {
        let mut msg = String::new();
        write_pci_bar_error_into((bus, dev, func), "BAR", 0, " is unassigned", &mut msg);
        return Err(msg);
    }
    Ok(base)
}

/// What the test device could do with a [`ReadWindow`].
struct WindowProbe {
    /// No transfer hangs.
    idle: bool,
    read_ok: bool,
    write_refused: bool,
    closed: bool,
    read_after_close_refused: bool,
}

impl WindowProbe {
    fn ok(&self) -> bool {
        self.idle && self.read_ok && self.write_refused && self.closed && self.read_after_close_refused
    }

    /// Shows a page of 2 MiB to the device. The device tries to write there. Then it copies 64 bytes from there to
    /// `target_iova` through its own buffer. After the end of the window it tries to read again.
    fn run(guard: &mut DriverPciIsolationGuard, bar0: u64, target_iova: u64, target: u64) -> Result<Self, String> {
        const BYTES: usize = 64;
        const EDU_BUF: u64 = EDU_DMA_BUF_OFFSET + 1024;
        // QEMU before 11.1 finds only the first 4 KiB of a 2 MiB entry, so the bytes lie there.
        static PAGE: AtomicU64 = AtomicU64::new(0);
        if PAGE.load(Ordering::Acquire) == 0 {
            let page = mem::alloc_dma_zeroed(PAGE_SIZE_4K, PAGE_SIZE_2M).ok_or_else(|| String::from("no memory"))?;
            PAGE.store(page, Ordering::Release);
        }
        let page = PAGE.load(Ordering::Acquire);
        unsafe { core::ptr::write_bytes(page as *mut u8, 0x5A, PAGE_SIZE_4K) };
        let window = ReadWindow::new(page, PAGE_SIZE_2M as u64).ok_or_else(|| String::from("no window"))?;
        let seen = READ_WINDOW_GPA;
        let copy = |from: u64, to: u64, direction: u64| {
            unsafe {
                mmio_wr64(bar0, EDU_REG_DMA_SRC, from);
                mmio_wr64(bar0, EDU_REG_DMA_DST, to);
                mmio_wr64(bar0, EDU_REG_DMA_CNT, BYTES as u64);
                fence(Ordering::SeqCst);
                mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START | direction);
            }
            wait_edu_dma_idle(bar0, 500)
        };
        let bytes = |at: u64| unsafe { read_volatile(at as *const [u8; BYTES]) };
        let before = bytes(page);
        let mut result =
            Self { idle: false, read_ok: false, write_refused: false, closed: false, read_after_close_refused: false };
        let events = guard.read_event_log().count;
        guard.open_read_window(window)?;
        // The buffer at the start of the device holds other bytes, so a write would show. The write comes before the
        // read: QEMU keeps the entry of a read and then refuses the write without an event.
        if !copy(EDU_DMA_BUF_OFFSET, seen, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        let after_write = guard.read_event_log().count;
        if !copy(seen, EDU_BUF, 0) || !copy(EDU_BUF, target_iova, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        result.read_ok = bytes(target) == before && guard.read_event_log().count == after_write;
        if !copy(EDU_DMA_BUF_OFFSET, seen, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        result.write_refused = bytes(page) == before && after_write > events;
        let after_write = guard.read_event_log().count;
        result.closed = guard.close_read_window();
        if !copy(seen, EDU_BUF, 0) {
            return Ok(result);
        }
        result.read_after_close_refused = guard.read_event_log().count > after_write;
        result.idle = true;
        Ok(result)
    }
}

fn wait_edu_dma_idle(bar0: u64, timeout_ms: u64) -> bool {
    let start = cpu::now_nanos();
    let limit = timeout_ms.saturating_mul(1_000_000);
    while cpu::now_nanos().saturating_sub(start) < limit {
        let cmd = unsafe { mmio_rd64(bar0, EDU_REG_DMA_CMD) };
        if (cmd & EDU_DMA_CMD_START) == 0 {
            return true;
        }
        cpu::busy_wait_us(200);
    }
    false
}

/// Exercises live hardware 4 KiB-granular AMD-Vi per-driver isolation on an unclaimed PCI DMA
/// device (QEMU `edu` `1234:11e8`):
/// 1. Validates target safety filter (`validate_driver_pci_target` rejects boot/host devices).
/// 2. Attaches `DRIVER_PCI_DOMID = 2` mapping ONLY one 4 KiB page at `DRIVER_DMA_IOVA_BASE`.
/// 3. Proves positive Bus-Master DMA roundtrip through 4 KiB IOVA translation (`evt_count == 0`).
/// 4. Proves negative out-of-bounds Bus-Master DMA to an unmapped canary page is hardware-blocked
///    (`canary` intact and AMD-Vi logs `evt_count >= 1`).
/// 5. Opens a [`ReadWindow`] (AMD-Vi only): a write is refused, a read works. After the end of the window a
///    read is refused too.
/// 6. Releases the domain cleanly, leaving the faulted device silenced (`cmd_restored == false`).
pub fn driver_domain_roundtrip_probe(target_bdf: Option<(u8, u8, u8)>) -> Result<String, String> {
    if is_quarantined() {
        return Err(String::from(
            "IOMMU domain quarantined after previous DMA drain/detach failure; reboot required",
        ));
    }
    if !pci_isolatable() {
        return Err(String::from(
            "IOMMU unavailable (neither AMD-Vi IVRS nor isolatable Intel VT-d DMAR detected)",
        ));
    }
    let target = match target_bdf {
        Some((bus, dev, func)) => read_pci_target(bus, dev, func).ok_or_else(|| {
            let mut msg = String::new();
            write_pci_bdf_error_into("no PCI device present at ", (bus, dev, func), "", &mut msg);
            msg
        })?,
        None => pci::devices()
            .iter()
            .find(|d| d.vendor == QEMU_EDU_VENDOR && d.device == QEMU_EDU_DEVICE)
            .and_then(|d| read_pci_target(d.bus, d.dev, d.func))
            .ok_or_else(|| {
                String::from("no QEMU edu (1234:11e8) PCI DMA probe device discovered")
            })?,
    };
    validate_host_driver_pci_target(target)?;
    if target.vendor != QEMU_EDU_VENDOR || target.device != QEMU_EDU_DEVICE {
        let mut msg = String::new();
        write_pci_edu_mismatch_into(
            (target.bus, target.dev, target.func),
            target.vendor,
            target.device,
            &mut msg,
        );
        return Err(msg);
    }

    let mut lease = PciFunctionLease::acquire(target)?;
    let bar0 = read_pci_bar0_mmio(target.bus, target.dev, target.func)?;
    ring0::map_mmio_uc(bar0, 0x10_0000).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map edu BAR0 ", bar0, e, &mut msg);
        msg
    })?;

    // Acquire IOMMU_BUSY and attach domain BEFORE touching either global scratch page.
    let (mut guard, mapped_pa, canary_pa) =
        match DriverPciIsolationGuard::attach_probe_scratch(&lease) {
            Ok(v) => v,
            Err(e) => {
                if is_quarantined() {
                    lease.quarantine_forever();
                }
                return Err(e);
            }
        };
    let backend = guard.backend();

    let mut expected = [0u8; 256];
    for (i, b) in expected.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(0x11);
    }
    // Bus Master is still disabled here while IOMMU_BUSY protects scratch initialization.
    unsafe {
        core::ptr::write_bytes(mapped_pa as *mut u8, 0, PAGE_SIZE_4K);
        core::ptr::copy_nonoverlapping(expected.as_ptr(), mapped_pa as *mut u8, expected.len());
        core::ptr::write_bytes(canary_pa as *mut u8, 0xA5, PAGE_SIZE_4K);
    }
    fence(Ordering::SeqCst);
    guard.enable_bus_master();

    let edu_id = unsafe { mmio_rd32(bar0, EDU_REG_ID) };
    unsafe { mmio_wr32(bar0, EDU_REG_LIVENESS, 0x1234_5678) };
    let liveness_ok = unsafe { mmio_rd32(bar0, EDU_REG_LIVENESS) } == !0x1234_5678u32;

    let iova = guard.iova_base();
    let expected_devid = target.to_func_info().devid();
    let mut dma_from_dev_ok = false;
    let mut mapped_dma_ok = false;
    let mut evts_after_mapped = 0u32;
    let mut oob_dma_idle = false;
    let mut canary_intact = false;
    let mut oob_fault_for_target = false;
    let mut evts_after_oob = 0u32;

    // 1. Positive DMA through 4 KiB AMD-Vi IOVA translation: mapped IOVA -> edu -> mapped IOVA+256.
    //    Stop immediately and quarantine pages on any timeout; never queue another transaction
    //    or inspect DMA memory after an unverified drain.
    unsafe {
        mmio_wr64(bar0, EDU_REG_DMA_SRC, iova);
        mmio_wr64(bar0, EDU_REG_DMA_DST, EDU_DMA_BUF_OFFSET);
        mmio_wr64(bar0, EDU_REG_DMA_CNT, expected.len() as u64);
        fence(Ordering::SeqCst);
        mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START);
    }
    let dma_to_dev_ok = wait_edu_dma_idle(bar0, 500);
    if dma_to_dev_ok {
        unsafe {
            mmio_wr64(bar0, EDU_REG_DMA_SRC, EDU_DMA_BUF_OFFSET);
            mmio_wr64(bar0, EDU_REG_DMA_DST, iova + 256);
            mmio_wr64(bar0, EDU_REG_DMA_CNT, expected.len() as u64);
            fence(Ordering::SeqCst);
            mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START | EDU_DMA_CMD_FROM_DEV);
        }
        dma_from_dev_ok = wait_edu_dma_idle(bar0, 500);
    }
    if dma_to_dev_ok && dma_from_dev_ok {
        fence(Ordering::SeqCst);
        let rx_slice =
            unsafe { core::slice::from_raw_parts((mapped_pa + 256) as *const u8, expected.len()) };
        mapped_dma_ok = rx_slice == expected;
        evts_after_mapped = guard.read_event_log().count;

        // 2. Negative DMA isolation test: attempt Bus-Master write to UNMAPPED host canary page.
        unsafe {
            mmio_wr64(bar0, EDU_REG_DMA_SRC, EDU_DMA_BUF_OFFSET);
            mmio_wr64(bar0, EDU_REG_DMA_DST, canary_pa);
            mmio_wr64(bar0, EDU_REG_DMA_CNT, 64);
            fence(Ordering::SeqCst);
            mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START | EDU_DMA_CMD_FROM_DEV);
        }
        oob_dma_idle = wait_edu_dma_idle(bar0, 500);
        if oob_dma_idle {
            fence(Ordering::SeqCst);
            let canary_slice = unsafe { core::slice::from_raw_parts(canary_pa as *const u8, 64) };
            canary_intact = canary_slice.iter().all(|&b| b == 0xA5);
            evts_after_oob = guard.read_event_log().count;
            oob_fault_for_target = guard.has_io_page_fault_for(expected_devid);
        }
    }

    let window = if oob_dma_idle && matches!(guard.session, DriverIsolationSession::AmdVi(_)) {
        Some(WindowProbe::run(&mut guard, bar0, iova + 1024, mapped_pa + 1024))
    } else {
        None
    };
    let window_idle = !matches!(&window, Some(Ok(probe)) if !probe.idle);
    let window_ok = window.as_ref().is_none_or(|w| w.as_ref().is_ok_and(WindowProbe::ok));
    let window_view = match &window {
        Some(Ok(w)) => IommuWindowProbeView::Outcome {
            read_ok: w.read_ok,
            write_refused: w.write_refused,
            closed: w.closed,
            read_after_close_refused: w.read_after_close_refused,
        },
        Some(Err(why)) => IommuWindowProbeView::Error(why.as_str()),
        None => IommuWindowProbeView::NotRun,
    };

    let dma_timed_out = !dma_to_dev_ok || !dma_from_dev_ok || !oob_dma_idle || !window_idle;
    let outcome = if dma_timed_out {
        guard.quarantine_unverified_drain()
    } else {
        guard.release_with_reset(TeardownReset::QuiesceOnly)
    };
    let summary = outcome.summary;
    if summary.ram_disposition != RamDisposition::Reusable || is_quarantined() {
        lease.quarantine_forever();
    }
    let oob_fault_logged = oob_fault_for_target && evts_after_oob >= 1 && summary.evt_count >= 1;
    let ok = !dma_timed_out
        && liveness_ok
        && mapped_dma_ok
        && evts_after_mapped == 0
        && oob_dma_idle
        && canary_intact
        && oob_fault_logged
        && window_ok
        && summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.quiesce_ok
        && !summary.cmd_restored
        && summary.ram_disposition == RamDisposition::Reusable
        && !is_quarantined()
        && active_driver_domain_bdf().is_none();
    let mut out = String::with_capacity(768);
    write_iommu_driver_probe_json_into(
        &IommuDriverProbeView {
            ok,
            backend,
            bdf: (target.bus, target.dev, target.func),
            pci_id: (target.vendor, target.device),
            bar0,
            edu_id,
            liveness_ok,
            domid: summary.domid,
            iova_base: DRIVER_DMA_IOVA_BASE,
            mapped_pa,
            canary_pa,
            dma_to_dev_ok,
            dma_from_dev_ok,
            mapped_dma_ok,
            evts_after_mapped,
            oob_dma_idle,
            canary_intact,
            oob_fault_logged,
            window: window_view,
            evt_count: summary.evt_count,
            first_evt: summary.first_evt,
            attach_wait_ok: summary.attach_wait_ok,
            detach_wait_ok: summary.detach_wait_ok,
            quiesce_ok: summary.quiesce_ok,
            cmd_restored: summary.cmd_restored,
            ram_reusable: summary.ram_disposition == RamDisposition::Reusable,
            quarantined: is_quarantined(),
        },
        &mut out,
    );
    Ok(out)
}

/// Exercises exclusive RTX GPU handoff end-to-end: unloads active LLM/GSP state, quiesces and
/// isolates all GPU PCI functions inside an AMD-Vi domain mapped over disposable guest RAM,
/// verifies live `COMPLETION_WAIT` invalidations, quiesces and optionally FLRs all FLR-capable
/// slot functions while AMD-Vi still confines DMA to guest RAM, restores passthrough + disables
/// AMD-Vi + clears IO page tables (or quarantines the domain and RAM if drain/reset/detach fails),
/// frees reusable guest RAM, and optionally re-initializes GSP.
pub fn handoff_gpu_roundtrip(mem_mib: usize, do_flr: bool, reinit_gsp: bool) -> Result<String, String> {
    if is_quarantined() {
        return Err(String::from(
            "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
        ));
    }
    if mem::vm_arena_used_bytes() != 0 {
        return Err(String::from(
            "cannot run GPU handoff roundtrip while VM arena memory is in use",
        ));
    }
    let info = probe_ivrs()?;
    let primary = info
        .gpu_funcs
        .first()
        .copied()
        .ok_or_else(|| String::from("no NVIDIA GPU function discovered"))?;
    let bar0 = ring0::gpu_devices()
        .into_iter()
        .find(|d| d.bus == primary.bus && d.dev == primary.dev && d.func == primary.func && d.bar0_mapped_uc)
        .map_or(0u64, |d| d.bar0);
    let was_ready = crate::nvgpu::is_ready();

    let t_unload = cpu::now_nanos();
    crate::nvgpu_qwen4::unload_active();
    let unload_note = crate::nvgpu::unload_gsp()?;
    crate::vram_arbiter::reset_gop_scratch();
    #[cfg(feature = "wgpu-custom")]
    crate::wgpu_custom::reset_gr_fault();
    let unload_ms = cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;

    let bytes = mem_mib.clamp(4, (MAX_IOPT_PD_PAGES - 1) * 1024) << 20;
    let reset = if do_flr {
        TeardownReset::FlrSupportedFuncs
    } else {
        TeardownReset::QuiesceOnly
    };
    let outcome = {
        let ram = DisposableGuestRam::allocate(bytes)?;
        let quarantined_this_call = Arc::new(AtomicBool::new(false));
        let quarantined_flag = Arc::clone(&quarantined_this_call);
        let guard = match GpuIsolationGuard::attach_with_quarantine(
            &info,
            ram.phys_base,
            ram.size_bytes,
            move |_, _, _| {
                quarantined_flag.store(true, Ordering::Release);
            },
        ) {
            Ok(g) => g,
            Err(err) => {
                if quarantined_this_call.load(Ordering::Acquire) {
                    core::mem::forget(ram);
                }
                return Err(err);
            }
        };
        let outcome = guard.release_with_reset(reset);
        if quarantined_this_call.load(Ordering::Acquire)
            || outcome.summary.ram_disposition == RamDisposition::Quarantine
        {
            core::mem::forget(ram);
        }
        outcome
    };
    let summary = outcome.summary;
    let ram_reusable = summary.ram_disposition == RamDisposition::Reusable;
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let flr = outcome
        .flr_outcomes
        .iter()
        .find(|o| o.func.devid() == primary.devid())
        .and_then(|o| o.result.as_ref().ok())
        .copied();
    let (boot0_after_flr, gfw_ok, gfw_ms) = if bar0 != 0 && summary.cmd_restored {
        let b0 = unsafe { read_volatile((bar0 + NV_PMC_BOOT_0) as *const u32) };
        let (ok_g, ms_g, _, _) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        (b0, ok_g, ms_g)
    } else {
        (0, false, 0)
    };

    let (reinit_ok, reinit_ms, reinit_note) = if reinit_gsp && summary.cmd_restored {
        let t_re = cpu::now_nanos();
        match crate::nvgpu::init_gsp() {
            Ok(msg) => (true, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, msg),
            Err(err) => (false, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, err),
        }
    } else if reinit_gsp {
        (false, 0, String::from("skipped: teardown left PCI DMA silenced"))
    } else {
        (true, 0, String::from("skipped"))
    };

    let ok = summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.quiesce_ok
        && summary.flr_ok
        && summary.cmd_restored
        && ram_reusable
        && summary.evt_count == 0
        && arena_bytes_after == 0
        && (!reinit_gsp || reinit_ok);
    let flr_ms = flr.map_or(0, |f| f.elapsed_ms);
    let flr_tp = flr.is_some_and(|f| f.trans_pending_cleared);
    let mut out = String::with_capacity(512);
    write_iommu_handoff_json_into(
        &IommuHandoffView {
            ok,
            was_ready,
            mmio_base: info.mmio_base,
            domid: summary.domid,
            mapped_mib: summary.mapped_mib,
            devids: &summary.devids,
            attach_wait_ok: summary.attach_wait_ok,
            detach_wait_ok: summary.detach_wait_ok,
            quiesce_ok: summary.quiesce_ok,
            flr_attempted: summary.flr_attempted,
            flr_ok: summary.flr_ok,
            cmd_restored: summary.cmd_restored,
            ram_reusable,
            quarantined: is_quarantined(),
            evt_count: summary.evt_count,
            first_evt: summary.first_evt,
            unload_ms,
            unload_note: &unload_note,
            flr_id: flr.map(|f| (f.vendor, f.device)),
            flr_ms,
            flr_tp_cleared: flr_tp,
            boot0_after_flr,
            gfw_ok,
            gfw_ms,
            reinit_ok,
            reinit_ms,
            reinit_note: &reinit_note,
            arena_bytes_after,
        },
        &mut out,
    );
    Ok(out)
}
