use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::driver_sdk::{
    DeviceMatch, DriverManifest, MappedPciBarEntry, PciBarTable, PciGrantSpec,
};
use cranos_runtime::iommu_domain::{PciDeviceTarget, RamDisposition, TeardownReset};
use cranos_runtime::kernel_driver_build_intents_hotpath::{PciBarErrKind, format_pci_bar_err};

use crate::{iommu, ring0};

use super::dma_buf::PinnedPages;

/// Kernel-owned live PCI MMIO and AMD-Vi 4 KiB isolation binding tied to one Ring-3 driver process.
///
/// Holds an exclusive [`iommu::PciFunctionLease`] acquired BEFORE any BAR sizing, `PCI_COMMAND`
/// write, or AMD-Vi attach, and unconditionally silences `PCI_COMMAND`, revokes the AMD-Vi domain
/// (with FLR when supported), and reclaims (or permanently quarantines) the DMA buffer on normal
/// exit, Ring-3 fault, timeout, or async cancellation drop.
pub struct PciDriverBinding {
    pub(super) pci_lease: iommu::PciFunctionLease,
    pub(super) target: PciDeviceTarget,
    pub(super) pcie_cap_present: bool,
    pub(super) bars: PciBarTable,
    pub(super) msix_guard: Option<iommu::PciMsixCapability>,
    pub(super) dma_buf: Option<PinnedPages>,
    pub(super) iommu_guard: Option<iommu::DriverPciIsolationGuard>,
    pub(super) msi_lease: Option<iommu::DriverMsiLease>,
    pub(super) mmio_writes: u64,
    pub(super) torn_down: bool,
}

impl PciDriverBinding {
    pub(crate) fn attach(
        manifest: &DriverManifest,
        spec: Option<PciGrantSpec>,
    ) -> Result<Option<Self>, String> {
        let Some(spec) = spec else {
            return Ok(None);
        };
        let DeviceMatch::Pci {
            vendor_id,
            device_id,
        } = manifest.device
        else {
            return Err(String::from("PCI capability requires DeviceMatch::Pci"));
        };
        let target =
            iommu::probe_unclaimed_pci_device(spec.bus, spec.dev, spec.func, vendor_id, device_id)?;
        // Reserve exclusive BDF ownership BEFORE touching PCI_COMMAND, BARs, or IOMMU.
        let mut pci_lease = iommu::PciFunctionLease::acquire(target)?;
        // Always discover any PCIe MSI-X Table/PBA BAR layout independently of `spec.irq` or MSI
        // selection so no Ring-3 PciMmio binding can ever map or touch kernel-owned MSI-X regions.
        let msix_guard = iommu::probe_pci_msix_capability(&pci_lease)?;
        let mut bars = PciBarTable::new();
        for (bar_index, max_bytes, allow_write) in spec.mmio_bars {
            let probed = iommu::probe_unclaimed_pci_bar_mmio(&pci_lease, bar_index)?;
            let bar_size = usize::try_from(probed.size).unwrap_or(usize::MAX);
            let effective_len = bar_size.min(max_bytes);
            if effective_len < 4 {
                return Err(format_pci_bar_err(
                    PciBarErrKind::TooSmall(effective_len),
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
            if let Some(msix) = msix_guard
                && msix.overlaps_bar_range(bar_index, 0, effective_len as u64)
            {
                return Err(format_pci_bar_err(
                    PciBarErrKind::MsixOverlap(effective_len),
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
            ring0::map_mmio_uc(probed.phys_base, effective_len as u64).map_err(|e| {
                format_pci_bar_err(
                    PciBarErrKind::MapFailed {
                        phys_base: probed.phys_base,
                        err: e,
                    },
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                )
            })?;
            if !bars.insert(MappedPciBarEntry {
                bar_index,
                phys_base: probed.phys_base,
                effective_len,
                allow_write,
            }) {
                return Err(format_pci_bar_err(
                    PciBarErrKind::Duplicate,
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
        }
        let (dma_buf, iommu_guard, msi_lease) = if let Some(dma_bytes) = spec.dma_bytes {
            let buf = PinnedPages::alloc_zeroed_pages(dma_bytes)?;
            let q_flag = buf.quarantine_flag();
            let mut guard = match iommu::DriverPciIsolationGuard::attach_for_driver_with_quarantine(
                &pci_lease,
                buf.phys_addr(),
                dma_bytes,
                move |_, _, _| {
                    // Marks `buf` quarantined BEFORE `Err` unwinds on `AttachRollbackFailed` so
                    // `Drop for PinnedPages` never deallocates quarantined physical pages.
                    q_flag.store(true, Ordering::Release);
                },
            ) {
                Ok(g) => g,
                Err(err) => {
                    if buf.is_quarantined() || iommu::is_quarantined() {
                        pci_lease.quarantine_forever();
                    }
                    return Err(err);
                }
            };
            let msi = if spec.irq {
                match iommu::DriverMsiLease::attach(&pci_lease, &guard) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        if err.is_quarantined() {
                            let _ = guard.quarantine_unverified_drain();
                            buf.quarantine_forever();
                            pci_lease.quarantine_forever();
                        } else {
                            let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
                            if outcome.summary.ram_disposition == RamDisposition::Reusable
                                && !iommu::is_quarantined()
                            {
                                buf.release_reusable();
                            } else {
                                buf.quarantine_forever();
                                pci_lease.quarantine_forever();
                            }
                        }
                        return Err(err.into_message());
                    }
                }
            } else {
                None
            };
            guard.enable_bus_master_no_intx();
            (Some(buf), Some(guard), msi)
        } else if spec.irq {
            let mut guard =
                match iommu::DriverPciIsolationGuard::attach_zero_dma_for_driver(&pci_lease) {
                    Ok(g) => g,
                    Err(err) => {
                        if iommu::is_quarantined() {
                            pci_lease.quarantine_forever();
                        }
                        return Err(err);
                    }
                };
            let msi = match iommu::DriverMsiLease::attach(&pci_lease, &guard) {
                Ok(m) => m,
                Err(err) => {
                    if err.is_quarantined() {
                        let _ = guard.quarantine_unverified_drain();
                        pci_lease.quarantine_forever();
                    } else {
                        let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
                        if outcome.summary.ram_disposition != RamDisposition::Reusable
                            || iommu::is_quarantined()
                        {
                            pci_lease.quarantine_forever();
                        }
                    }
                    return Err(err.into_message());
                }
            };
            guard.enable_bus_master_no_intx();
            (None, Some(guard), Some(msi))
        } else {
            iommu::set_pci_driver_mmio_only(&pci_lease, true);
            (None, None, None)
        };
        let pcie_cap_present = iommu::pci_has_pcie_cap(&pci_lease);
        Ok(Some(Self {
            pci_lease,
            target,
            pcie_cap_present,
            bars,
            msix_guard,
            dma_buf,
            iommu_guard,
            msi_lease,
            mmio_writes: 0,
            torn_down: false,
        }))
    }
}
