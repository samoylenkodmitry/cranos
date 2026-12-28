//! GPU and per-driver IOMMU isolation guards (`GpuIsolationGuard`, `GpuIsolationHandle`,
//! `DriverPciIsolationGuard`) plus active weights-only `ReadWindow` lifecycle management.

use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_iommu_gpa_capacity_err_into, write_storage_text_parts_into,
};
use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, GUEST_GPU_DOMID, IommuEventLog, IommuInfo,
    IsolationSession, MAX_IOPT_PD_PAGES, PAGE_SIZE_4K, PciDeviceTarget, QuarantineReason,
    RamDisposition, ReadWindow, TeardownOutcome, TeardownReset, VtdInfo, encode_active_bdf,
    validate_driver_dma_span,
};

use crate::sync::SpinMutex;

use super::amd_vi::{
    BareMetalIommu, IommuRings, IoptMapping, get_or_alloc_rings, probe_ivrs_validated,
};
use super::pci_access::{PciFunctionLease, validate_host_driver_pci_target};
use super::state::{
    ACTIVE_DRIVER_BDF, IOMMU_OWNER, IOMMU_OWNER_DRIVER, IOMMU_OWNER_FREE, IOMMU_OWNER_GPU,
    QuarantineCallback, is_quarantined,
};
use super::vtd::{
    BareMetalVtd, VtdTables, get_or_alloc_vtd_tables, probe_dmar, resolve_vtd_unit_for_target,
};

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

/// Opens a weights-only read-only [`ReadWindow`] at [`super::READ_WINDOW_GPA`] on the active GPU-service
/// AMD-Vi domain. If the IOMMU fails to confirm open AND fails rollback close, quarantines `window`.
pub fn open_gpu_read_window(window: ReadWindow) -> Result<(), String> {
    let mut lock = ACTIVE_GPU_IOMMU.lock();
    let Some(active) = lock.as_mut() else {
        return Err(String::from(
            "no active GPU IOMMU domain for weights read window",
        ));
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
                return Err(String::from(e));
            }
        };
        let hw = BareMetalIommu::new(
            info.mmio_base,
            rings,
            GUEST_GPU_DOMID,
            IoptMapping::Guest2Mib,
            info.qemu_amdvi_devfn_quirk,
            Some(Box::new(on_quarantine)),
        );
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
        *slot = Some(ActiveGpuIsolation {
            guard,
            window: None,
        });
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

    /// Quiesces DMA across all slot functions, runs `reset` while AMD-Vi still isolates the slot,
    /// restores passthrough DTEs on success (or quarantines the domain and RAM on failure), and
    /// returns telemetry.
    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        self.session.release_with_reset(reset)
    }
}

pub(super) enum DriverIsolationSession {
    AmdVi(IsolationSession<BareMetalIommu>),
    IntelVtd(IsolationSession<BareMetalVtd>),
}

/// Active 4 KiB-granular hardware IOMMU (AMD-Vi or Intel VT-d) isolation domain confining one
/// unclaimed PCI function to its mapped DMA buffer at [`DRIVER_DMA_IOVA_BASE`] (or zero mapped
/// pages for MSI-only drivers).
pub struct DriverPciIsolationGuard {
    bdf: (u8, u8, u8),
    backend: &'static str,
    pub(super) session: DriverIsolationSession,
}

impl DriverPciIsolationGuard {
    fn attach_amd_driver_inner(
        mmio_base: u64,
        qemu_amdvi_devfn_quirk: bool,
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
                return Err(String::from(e));
            }
        };
        let (dma_hpa, dma_bytes) = match resolve_span(rings) {
            Ok(span) => span,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalIommu::new(
            mmio_base,
            rings,
            DRIVER_PCI_DOMID,
            IoptMapping::Driver4Kib,
            qemu_amdvi_devfn_quirk,
            on_quarantine,
        );
        let func_info = target.to_func_info();
        let session = if dma_bytes == 0 {
            IsolationSession::attach_driver_zero_dma(hw, func_info)?
        } else {
            IsolationSession::attach_driver(hw, func_info, dma_hpa, dma_bytes)?
        };
        ACTIVE_DRIVER_BDF.store(encode_active_bdf(func_info.devid()), Ordering::Release);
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
                return Err(String::from(e));
            }
        };
        let (dma_hpa, dma_bytes) = match resolve_span(tables) {
            Ok(span) => span,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalVtd::new(cfg, tables, DRIVER_PCI_DOMID, on_quarantine);
        let func_info = target.to_func_info();
        let session = if dma_bytes == 0 {
            IsolationSession::attach_driver_zero_dma(hw, func_info)?
        } else {
            IsolationSession::attach_driver(hw, func_info, dma_hpa, dma_bytes)?
        };
        ACTIVE_DRIVER_BDF.store(encode_active_bdf(func_info.devid()), Ordering::Release);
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
        if let Ok((ivhd, _, _, _)) = probe_ivrs_validated() {
            let (guard, _) = Self::attach_amd_driver_inner(
                ivhd.mmio_base,
                ivhd.qemu_ivrs_oem,
                lease.target(),
                |_| Ok((0, 0)),
                None,
            )?;
            return Ok(guard);
        }
        let vtd = probe_dmar().map_err(|e| {
            let mut msg = String::new();
            write_storage_text_parts_into("IOMMU unavailable: ", &e, "", &mut msg);
            msg
        })?;
        let (guard, _) = Self::attach_vtd_driver_inner(&vtd, lease.target(), |_| Ok((0, 0)), None)?;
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
        if let Ok((ivhd, _, _, _)) = probe_ivrs_validated() {
            let (guard, _) = Self::attach_amd_driver_inner(
                ivhd.mmio_base,
                ivhd.qemu_ivrs_oem,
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

    pub(super) fn attach_probe_scratch(
        lease: &PciFunctionLease,
    ) -> Result<(Self, u64, u64), String> {
        if let Ok((ivhd, _, _, _)) = probe_ivrs_validated() {
            let (guard, rings) = Self::attach_amd_driver_inner(
                ivhd.mmio_base,
                ivhd.qemu_ivrs_oem,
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
            return Ok((
                guard,
                rings.driver_probe_mapped_pa,
                rings.driver_probe_canary_pa,
            ));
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
