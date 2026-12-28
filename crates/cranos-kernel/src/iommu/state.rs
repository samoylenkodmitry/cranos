//! Shared IOMMU ownership/quarantine atomics, PCI/MSI reservation tables, volatile MMIO
//! helpers, and `/vm/iommu` JSON status reporting.

use alloc::boxed::Box;
use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{
    IommuAmdDirect, write_iommu_direct_status_json_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::IommuStatusHeaderView;
use cranos_x86::iommu::{
    DriverMsiSlotTable, PciFunctionReservationTable, QuarantineReason, decode_active_bdf,
};

use crate::sync::SpinMutex;

use super::amd_vi::{probe_ivrs, probe_ivrs_validated};
use super::vtd::{check_dmar_present, check_vtd_any_isolatable};

pub(super) const IOMMU_OWNER_FREE: u8 = 0;
pub(super) const IOMMU_OWNER_GPU: u8 = 1;
pub(super) const IOMMU_OWNER_DRIVER: u8 = 2;

pub(super) static IOMMU_OWNER: AtomicU8 = AtomicU8::new(IOMMU_OWNER_FREE);
pub(super) static IOMMU_QUARANTINED: AtomicBool = AtomicBool::new(false);
pub(super) static ACTIVE_DRIVER_BDF: AtomicU32 = AtomicU32::new(0);
pub(super) static COMPL_SEQ: AtomicU64 = AtomicU64::new(1);
pub(super) static PCI_RESERVATIONS: SpinMutex<PciFunctionReservationTable> =
    SpinMutex::new(PciFunctionReservationTable::new());
pub(super) static DRIVER_MSI_SLOTS: SpinMutex<DriverMsiSlotTable> =
    SpinMutex::new(DriverMsiSlotTable::new());

pub(super) type QuarantineCallback = Box<dyn FnOnce(u64, usize, QuarantineReason) + Send + 'static>;

#[inline]
pub(super) unsafe fn mmio_rd32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

#[inline]
pub(super) unsafe fn mmio_wr32(base: u64, off: u64, val: u32) {
    unsafe { write_volatile((base + off) as *mut u32, val) }
}

#[inline]
pub(super) unsafe fn mmio_rd64(base: u64, off: u64) -> u64 {
    unsafe { read_volatile((base + off) as *const u64) }
}

#[inline]
pub(super) unsafe fn mmio_wr64(base: u64, off: u64, val: u64) {
    unsafe { write_volatile((base + off) as *mut u64, val) }
}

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
    !is_quarantined() && (probe_ivrs_validated().is_ok() || check_dmar_present().is_ok())
}

/// Returns whether this host can attach a live 4 KiB-granular hardware per-driver IOMMU isolation
/// domain right now (AMD-Vi `IVRS` or validated pass-through-capable Intel VT-d `DMAR`).
pub fn pci_isolatable() -> bool {
    !is_quarantined()
        && (active_driver_domain_bdf().is_some()
            || probe_ivrs_validated().is_ok()
            || check_vtd_any_isolatable())
}

/// Returns the PCI `(bus, dev, func)` currently confined by an active per-driver IOMMU domain.
pub fn active_driver_domain_bdf() -> Option<(u8, u8, u8)> {
    decode_active_bdf(ACTIVE_DRIVER_BDF.load(Ordering::Acquire))
}

/// Returns `(active_msi_slots, quarantined_msi_slots)` for `/vm/iommu` and `/drivers` telemetry.
pub fn driver_msi_slot_counts() -> (usize, usize) {
    let slots = DRIVER_MSI_SLOTS.lock();
    (slots.active_count(), slots.quarantined_count())
}

/// Formats firmware AMD-Vi (`IVRS`) and Intel VT-d (`DMAR`) IOMMU capability state as JSON.
pub fn status_json() -> String {
    let (msi_active, msi_quarantined) = driver_msi_slot_counts();
    let hdr = IommuStatusHeaderView {
        busy: is_busy(),
        active_driver_bdf: active_driver_domain_bdf(),
        quarantined: is_quarantined(),
        driver_msi_active_slots: msi_active,
        driver_msi_quarantined_slots: msi_quarantined,
    };
    let amd = probe_ivrs();
    let intel = check_dmar_present();

    let amd_view = match &amd {
        Ok(info) => Ok(IommuAmdDirect {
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
            gpu_funcs: &info.gpu_funcs,
        }),
        Err(e) => Err(e.as_str()),
    };
    let vtd_view = match &intel {
        Ok((table, regs)) => Ok((table, regs.as_slice())),
        Err(e) => Err(e.as_str()),
    };

    let mut out = String::with_capacity(1024);
    write_iommu_direct_status_json_into(
        &hdr,
        amd_view.as_ref().map_err(|e| *e),
        vtd_view,
        &mut out,
    );
    out
}
