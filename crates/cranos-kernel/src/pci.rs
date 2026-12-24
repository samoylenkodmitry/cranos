//! The boot inventory covers segment zero in bus, device and function order.
//! Drivers can still read live configuration registers after discovery.
mod scan;
use core::arch::asm;
pub use scan::Device;

use crate::sync::SpinMutex;

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

impl Device {
    pub fn class_name(&self) -> &'static str {
        match (self.class, self.subclass, self.prog_if) {
            (0x01, 0x08, 0x02) => "NVMe SSD",
            (0x01, 0x06, _) => "SATA AHCI",
            (0x02, 0x00, _) => "Ethernet NIC",
            (0x02, 0x80, _) => "Wi-Fi Controller",
            (0x03, 0x00, _) => "VGA / GPU",
            (0x03, 0x02, _) => "3D GPU",
            (0x04, 0x03, _) => "HD Audio",
            (0x06, 0x00, _) => "Host Bridge",
            (0x06, 0x01, _) => "ISA/LPC Bridge",
            (0x06, 0x04, _) => "PCIe Bridge",
            (0x0C, 0x03, 0x30) => "USB xHCI",
            (0x0C, 0x05, _) => "SMBus",
            _ => "PCI Device",
        }
    }
}

#[inline]
unsafe fn outl(port: u16, val: u32) {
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
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC)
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

/// Clears PCI Bus Master Enable (`bit 2`) and sets Interrupt Disable (`bit 10`)
/// without writing `1` to upper-16 W1C PCI Status bits.
pub(crate) fn pci_disable_bus_master(bus: u8, dev: u8, func: u8) {
    let cmd = pci_read32(bus, dev, func, 0x04) & 0x0000_FFFF;
    pci_write32(bus, dev, func, 0x04, (cmd & !0x0004) | 0x0400);
}

/// The inventory lives for the entire boot. Keep the lock only for publication
/// and lookup. No driver holds it while accessing a device. An empty scan is
/// also a completed scan.
pub(crate) fn devices() -> &'static [Device] {
    discover(None).0
}

pub(crate) fn discover(roots: Option<[u8; 8]>) -> (&'static [Device], usize) {
    type Inventory = (&'static [Device], usize);
    static INVENTORY: SpinMutex<Option<Inventory>> = SpinMutex::new(None);
    *INVENTORY.lock().get_or_insert_with(|| {
        let (devices, buses) = scan::enumerate(roots, pci_read32);
        (devices.leak(), buses)
    })
}
