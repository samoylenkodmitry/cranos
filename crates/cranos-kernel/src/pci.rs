//! The boot inventory covers segment zero in bus, device and function order.
//! Drivers can still read live configuration registers after discovery.
use alloc::vec::Vec;
use core::arch::asm;

use crate::sync::SpinMutex;

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub bar0: u64,
    pub bar0_is_io: bool,
}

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
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags))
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
    static INVENTORY: SpinMutex<Option<&'static [Device]>> = SpinMutex::new(None);
    *INVENTORY
        .lock()
        .get_or_insert_with(|| scan_pci_bus().leak())
}

fn scan_pci_bus() -> Vec<Device> {
    let mut list = Vec::new();
    for bus in 0..=255u8 {
        for dev in 0..32u8 {
            for func in 0..8u8 {
                let id = pci_read32(bus, dev, func, 0x00);
                if id == 0xFFFF_FFFF || id == 0 {
                    if func == 0 {
                        break;
                    }
                    continue;
                }
                let class_reg = pci_read32(bus, dev, func, 0x08);
                let class = (class_reg >> 24) as u8;
                let subclass = ((class_reg >> 16) & 0xFF) as u8;
                let prog_if = ((class_reg >> 8) & 0xFF) as u8;

                let bar0_lo = pci_read32(bus, dev, func, 0x10);
                let is_io = (bar0_lo & 1) != 0;
                let bar0 = if is_io {
                    (bar0_lo & !0x3) as u64
                } else {
                    let is_64 = ((bar0_lo >> 1) & 0x3) == 2;
                    let bar0_hi = if is_64 {
                        pci_read32(bus, dev, func, 0x14)
                    } else {
                        0
                    };
                    ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64)
                };

                list.push(Device {
                    bus,
                    dev,
                    func,
                    vendor: (id & 0xFFFF) as u16,
                    device: (id >> 16) as u16,
                    class,
                    subclass,
                    prog_if,
                    bar0,
                    bar0_is_io: is_io,
                });

                if func == 0 {
                    let hdr = (pci_read32(bus, dev, 0, 0x0C) >> 16) as u8;
                    if (hdr & 0x80) == 0 {
                        break;
                    }
                }
            }
        }
    }
    list
}
