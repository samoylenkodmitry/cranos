use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_x86::iommu::{PciMsiConfigIo, PciMsixTableIo};

use crate::idt;
use crate::pci::{pci_read32, pci_write32};

use super::super::pci_access::{pci_read16, pci_write16};

pub(super) struct BareMetalPciMsiIo {
    pub(super) bdf: (u8, u8, u8),
}

pub(super) struct BareMetalPciMsixIo {
    pub(super) bdf: (u8, u8, u8),
    pub(super) table_phys: u64,
    pub(super) table_size: u16,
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
        BareMetalPciMsiIo { bdf: self.bdf }.read_cfg16(offset)
    }

    fn read_cfg32(&mut self, offset: u8) -> u32 {
        BareMetalPciMsiIo { bdf: self.bdf }.read_cfg32(offset)
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        BareMetalPciMsiIo { bdf: self.bdf }.write_cfg16(offset, val);
    }

    fn write_cfg32(&mut self, offset: u8, val: u32) {
        BareMetalPciMsiIo { bdf: self.bdf }.write_cfg32(offset, val);
    }

    fn clear_slot_counter(&mut self, slot: usize) {
        BareMetalPciMsiIo { bdf: self.bdf }.clear_slot_counter(slot);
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
