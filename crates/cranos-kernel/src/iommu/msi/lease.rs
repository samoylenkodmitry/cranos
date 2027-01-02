use cranos_x86::iommu::{
    PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciMsiCapability, PciMsixCapability,
    disable_and_verify_pci_msi, disable_and_verify_pci_msix,
};

use crate::idt;

use super::super::pci_access::{PciFunctionLease, pci_read16, pci_write16};
use super::super::state::DRIVER_MSI_SLOTS;
use super::io::{BareMetalPciMsiIo, BareMetalPciMsixIo};

#[derive(Clone, Copy, Debug)]
pub(super) enum DriverIrqMode {
    Msi(PciMsiCapability),
    Msix {
        cap: PciMsixCapability,
        table_phys: u64,
    },
}

/// Exclusive kernel-managed PCI MSI / MSI-X interrupt binding tied to an isolated Ring-3 PCI driver.
///
/// Requires both an exclusive [`PciFunctionLease`] and an active
/// [`crate::iommu::DriverPciIsolationGuard`] at attach time so `PCI_CMD_BUS_MASTER` + MSI/MSI-X
/// can never be enabled without IOMMU DMA confinement.
pub struct DriverMsiLease {
    pub(super) bdf: (u8, u8, u8),
    pub(super) mode: DriverIrqMode,
    pub(super) slot: usize,
    pub(super) hw_silenced: bool,
    pub(super) finished: bool,
}

impl DriverMsiLease {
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
