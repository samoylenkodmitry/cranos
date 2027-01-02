use core::arch::asm;

use cranos_x86::pci::{
    PCI_CONFIG_ADDR, PCI_CONFIG_DATA, pci_cmd_disable_bus_master, pci_config_address,
};

#[inline]
pub(crate) unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
pub(crate) unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

#[inline]
pub(crate) unsafe fn outw(port: u16, val: u16) {
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
pub(crate) unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags))
    };
    val
}

fn config_address(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    pci_config_address(bus, dev, func, offset)
}

pub(crate) fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inl(PCI_CONFIG_DATA)
    }
}

pub(crate) fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outl(PCI_CONFIG_DATA, val);
    }
}

pub(crate) fn pci_read16(bus: u8, dev: u8, func: u8, offset: u8) -> u16 {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inw(PCI_CONFIG_DATA + u16::from(offset & 2))
    }
}

pub(crate) fn pci_write16(bus: u8, dev: u8, func: u8, offset: u8, val: u16) {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outw(PCI_CONFIG_DATA + u16::from(offset & 2), val);
    }
}

pub(crate) fn pci_read8(bus: u8, dev: u8, func: u8, offset: u8) -> u8 {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inb(PCI_CONFIG_DATA + u16::from(offset & 3))
    }
}

pub(crate) fn pci_write8(bus: u8, dev: u8, func: u8, offset: u8, val: u8) {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = config_address(bus, dev, func, offset);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outb(PCI_CONFIG_DATA + u16::from(offset & 3), val);
    }
}

pub(crate) fn pci_disable_bus_master(bus: u8, dev: u8, func: u8) {
    let cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, pci_cmd_disable_bus_master(cmd));
}
