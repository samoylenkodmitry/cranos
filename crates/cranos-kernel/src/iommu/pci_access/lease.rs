use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_pci_bdf_error_into, write_pci_vid_did_mismatch_into,
};
use cranos_x86::iommu::{PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciDeviceTarget};

use crate::virtio_gpu;

use super::super::state::{PCI_RESERVATIONS, is_quarantined};
use super::cfg::{pci_write16, read_pci_target};
use super::validate::validate_host_driver_pci_target;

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
/// Required by type signature before any BAR sizing, `PCI_COMMAND` write, MMIO enable, or IOMMU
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
            PCI_RESERVATIONS.lock().quarantine((
                self.target.bus,
                self.target.dev,
                self.target.func,
            ));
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
