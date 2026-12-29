use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_storage_text_parts_into;
use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, IsolationSession, PAGE_SIZE_4K, PciDeviceTarget,
    QuarantineReason, VtdInfo, encode_active_bdf, validate_driver_dma_span,
};

use super::super::amd_vi::{
    BareMetalIommu, IommuRings, IoptMapping, get_or_alloc_rings, probe_ivrs_validated,
};
use super::super::pci_access::{PciFunctionLease, validate_host_driver_pci_target};
use super::super::state::{
    ACTIVE_DRIVER_BDF, IOMMU_OWNER, IOMMU_OWNER_DRIVER, IOMMU_OWNER_FREE, QuarantineCallback,
    is_quarantined,
};
use super::super::vtd::{
    BareMetalVtd, VtdTables, get_or_alloc_vtd_tables, probe_dmar, resolve_vtd_unit_for_target,
};
use super::driver::{DriverIsolationSession, DriverPciIsolationGuard};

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
            Self::new(
                (target.bus, target.dev, target.func),
                "amd-vi",
                DriverIsolationSession::AmdVi(session),
            ),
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
            Self::new(
                (target.bus, target.dev, target.func),
                "intel-vtd",
                DriverIsolationSession::IntelVtd(session),
            ),
            tables,
        ))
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

    pub(in super::super) fn attach_probe_scratch(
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
}
