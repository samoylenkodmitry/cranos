//! Kernel-managed PCI MSI and MSI-X interrupt bindings for IOMMU-isolated Ring-3 PCI drivers.

use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_pci_bdf_error_into, write_pci_msix_bounds_err_into, write_pci_msix_map_err_into,
};
use cranos_x86::iommu::{
    MsiAttachError, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciInterruptCap, PciMsiCapability,
    PciMsiConfigIo, PciMsixCapability, PciMsixTableIo, attach_and_verify_pci_msi,
    attach_and_verify_pci_msix, disable_and_verify_pci_msi, disable_and_verify_pci_msix,
    parse_pci_interrupt_capability,
};

use crate::idt;
use crate::pci::{pci_read32, pci_write32};
use crate::ring0;
use crate::smp;

use super::domains::DriverPciIsolationGuard;
use super::pci_access::{
    PciFunctionLease, pci_read16, pci_write16, probe_unclaimed_pci_bar_mmio, read_pci_cfg_header,
    set_pci_driver_mmio_only,
};
use super::state::DRIVER_MSI_SLOTS;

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
            let mut msg = String::with_capacity(72);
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
                    let mut msg = String::with_capacity(88);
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
                    let mut msg = String::with_capacity(88);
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
                    let mut msg = String::with_capacity(88 + e.len());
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
