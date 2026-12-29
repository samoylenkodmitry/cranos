use core::ptr::{read_volatile, write_volatile};

use cranos_boot_info::watchdog::I6300EsbIo;
use cranos_boot_info::wdat::WdatIo;

use crate::{pci, serial};

#[derive(Clone, Copy)]
pub(super) struct KernelI6300Esb {
    pub(super) bus: u8,
    pub(super) dev: u8,
    pub(super) func: u8,
    pub(super) mmio_base: u64,
}

impl I6300EsbIo for KernelI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        pci::pci_read16(self.bus, self.dev, self.func, offset)
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        pci::pci_write16(self.bus, self.dev, self.func, offset, val);
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        pci::pci_read8(self.bus, self.dev, self.func, offset)
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        pci::pci_write8(self.bus, self.dev, self.func, offset, val);
    }

    fn read_mmio16(&mut self, offset: usize) -> u16 {
        unsafe { read_volatile((self.mmio_base as usize + offset) as *const u16) }
    }

    fn write_mmio16(&mut self, offset: usize, val: u16) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u16, val) }
    }

    fn write_mmio32(&mut self, offset: usize, val: u32) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u32, val) }
    }
}

pub(super) struct KernelWdatIo;

impl WdatIo for KernelWdatIo {
    fn read_mem8(&mut self, addr: u64) -> u8 {
        unsafe { read_volatile(addr as *const u8) }
    }

    fn write_mem8(&mut self, addr: u64, val: u8) {
        unsafe { write_volatile(addr as *mut u8, val) }
    }

    fn read_mem16(&mut self, addr: u64) -> u16 {
        unsafe { read_volatile(addr as *const u16) }
    }

    fn write_mem16(&mut self, addr: u64, val: u16) {
        unsafe { write_volatile(addr as *mut u16, val) }
    }

    fn read_mem32(&mut self, addr: u64) -> u32 {
        unsafe { read_volatile(addr as *const u32) }
    }

    fn write_mem32(&mut self, addr: u64, val: u32) {
        unsafe { write_volatile(addr as *mut u32, val) }
    }

    fn read_io8(&mut self, port: u16) -> u8 {
        unsafe { serial::inb(port) }
    }

    fn write_io8(&mut self, port: u16, val: u8) {
        unsafe { serial::outb(port, val) }
    }

    fn read_io16(&mut self, port: u16) -> u16 {
        unsafe { pci::inw(port) }
    }

    fn write_io16(&mut self, port: u16, val: u16) {
        unsafe { pci::outw(port, val) }
    }

    fn read_io32(&mut self, port: u16) -> u32 {
        unsafe { pci::inl(port) }
    }

    fn write_io32(&mut self, port: u16, val: u32) {
        unsafe { pci::outl(port, val) }
    }
}
