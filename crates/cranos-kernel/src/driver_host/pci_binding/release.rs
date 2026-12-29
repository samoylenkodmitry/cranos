use cranos_runtime::iommu_domain::{
    DriverTeardownAction, LegacyDrainEvidence, RamDisposition, TeardownReset,
    classify_driver_drain_evidence, driver_teardown_action,
};

use crate::{iommu, kprintln};

use super::attach::PciDriverBinding;

/// Hardware PCI/IOMMU teardown telemetry captured when a Ring-3 driver exits or faults.
#[derive(Clone, Copy, Debug, Default)]
pub struct PciTeardownTelemetry {
    pub had_iommu: bool,
    pub evt_count: u32,
    pub io_page_fault: bool,
    pub quarantined: bool,
    pub ram_reusable: bool,
    pub cmd_restored: bool,
    pub flr_attempted: usize,
    pub flr_ok: bool,
}

impl PciDriverBinding {
    pub fn teardown(&mut self, abnormal_termination: bool) -> PciTeardownTelemetry {
        if self.torn_down {
            return PciTeardownTelemetry::default();
        }
        self.torn_down = true;
        // Disable PCI MSI hardware generation and verify disable/mask readbacks BEFORE quiescing
        // or detaching IOMMU; an unverified MSI disable forces full domain + slot quarantine.
        let mut msi_lease = self.msi_lease.take();
        let msi_silenced = match msi_lease.as_mut() {
            Some(msi) => msi.silence_hardware(&self.pci_lease),
            None => true,
        };
        if let Some(guard) = self.iommu_guard.take() {
            let io_page_fault = guard.has_io_page_fault_for(self.target.to_func_info().devid());
            let kernel_verified_legacy_idle = if msi_silenced
                && !self.pcie_cap_present
                && self.mmio_writes > 0
                && !abnormal_termination
            {
                let bar0 = self.bars.get(0).map(|b| (b.phys_base, b.effective_len));
                iommu::verify_legacy_pci_dma_idle(&self.pci_lease, bar0, 50)
            } else {
                false
            };
            let evidence = if !msi_silenced {
                LegacyDrainEvidence::Unverified
            } else {
                classify_driver_drain_evidence(
                    self.pcie_cap_present,
                    self.mmio_writes,
                    abnormal_termination,
                    kernel_verified_legacy_idle,
                )
            };
            let outcome = match driver_teardown_action(evidence) {
                DriverTeardownAction::QuarantineUnverifiedDrain => {
                    guard.quarantine_unverified_drain()
                }
                DriverTeardownAction::QuiesceAndRelease => {
                    let reset = if self.target.flr_supported {
                        TeardownReset::FlrSupportedFuncs
                    } else {
                        TeardownReset::QuiesceOnly
                    };
                    guard.release_with_reset(reset)
                }
            };
            let reusable = outcome.summary.ram_disposition == RamDisposition::Reusable;
            if let Some(buf) = self.dma_buf.take() {
                if reusable {
                    buf.release_reusable();
                } else {
                    buf.quarantine_forever();
                }
            }
            let quarantined = !reusable || !msi_silenced || iommu::is_quarantined();
            if quarantined {
                self.pci_lease.quarantine_forever();
            }
            if let Some(msi) = msi_lease {
                let _ = msi.finish(&self.pci_lease, quarantined);
            }
            if outcome.summary.evt_count > 0 {
                kprintln!(
                    "[iommu] PCI {:02x}:{:02x}.{} teardown evt_count={} io_page_fault={} first_evt={:x?}",
                    self.target.bus,
                    self.target.dev,
                    self.target.func,
                    outcome.summary.evt_count,
                    io_page_fault,
                    outcome.summary.first_evt
                );
            }
            PciTeardownTelemetry {
                had_iommu: true,
                evt_count: outcome.summary.evt_count,
                io_page_fault,
                quarantined,
                ram_reusable: reusable,
                cmd_restored: outcome.summary.cmd_restored,
                flr_attempted: outcome.summary.flr_attempted,
                flr_ok: outcome.summary.flr_ok,
            }
        } else {
            if let Some(msi) = msi_lease {
                let _ = msi.finish(&self.pci_lease, true);
                self.pci_lease.quarantine_forever();
            }
            iommu::set_pci_driver_mmio_only(&self.pci_lease, false);
            if let Some(buf) = self.dma_buf.take() {
                buf.release_reusable();
            }
            PciTeardownTelemetry::default()
        }
    }
}

impl Drop for PciDriverBinding {
    fn drop(&mut self) {
        let _ = self.teardown(true);
    }
}
