//! Early-boot Intel 6300ESB (`8086:25ab`) hardware watchdog discovery and arming.
//!
//! Runs before jumping to the selected kernel so a hung, deadlocked, or panicked trial kernel
//! cannot prevent its own hardware reset and automatic fallback to `Stable` / `Recovery`.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

use cranos_boot_info::watchdog::{
    I6300ESB_DEVICE_ID, I6300ESB_VENDOR_ID, I6300EsbArmInfo, I6300EsbIo, I6300EsbProbe,
    WatchdogError, arm_i6300esb, i6300esb_bar0_mmio_base, probe_i6300esb,
};

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

#[derive(Clone, Copy)]
pub struct BootI6300Esb {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub mmio_base: u64,
}

#[inline]
fn cfg_addr(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC)
}

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    }
    val
}

fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    unsafe {
        outl(PCI_CONFIG_ADDR, cfg_addr(bus, dev, func, offset));
        inl(PCI_CONFIG_DATA)
    }
}

impl I6300EsbIo for BootI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        unsafe {
            outl(PCI_CONFIG_ADDR, cfg_addr(self.bus, self.dev, self.func, offset));
            inw(PCI_CONFIG_DATA + u16::from(offset & 2))
        }
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        unsafe {
            outl(PCI_CONFIG_ADDR, cfg_addr(self.bus, self.dev, self.func, offset));
            outw(PCI_CONFIG_DATA + u16::from(offset & 2), val);
        }
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        unsafe {
            outl(PCI_CONFIG_ADDR, cfg_addr(self.bus, self.dev, self.func, offset));
            inb(PCI_CONFIG_DATA + u16::from(offset & 3))
        }
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        unsafe {
            outl(PCI_CONFIG_ADDR, cfg_addr(self.bus, self.dev, self.func, offset));
            outb(PCI_CONFIG_DATA + u16::from(offset & 3), val);
        }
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

const I6300ESB_PCI_ID: u32 = ((I6300ESB_DEVICE_ID as u32) << 16) | (I6300ESB_VENDOR_ID as u32);

/// Scans PCI bus 0 for an Intel 6300ESB (`8086:25ab`) watchdog with a valid 32-bit MMIO BAR0.
pub fn discover() -> Option<BootI6300Esb> {
    let bus = 0u8;
    for dev in 0u8..32 {
        let id0 = pci_read32(bus, dev, 0, 0x00);
        if (id0 & 0xFFFF) == 0xFFFF {
            continue;
        }
        if id0 == I6300ESB_PCI_ID {
            let bar0 = pci_read32(bus, dev, 0, 0x10);
            if let Some(mmio_base) = i6300esb_bar0_mmio_base(bar0) {
                return Some(BootI6300Esb {
                    bus,
                    dev,
                    func: 0,
                    mmio_base,
                });
            }
        }
        let hdr = ((pci_read32(bus, dev, 0, 0x0C) >> 16) & 0xFF) as u8;
        if hdr == 0xFF || (hdr & 0x80) == 0 {
            continue;
        }
        for func in 1u8..8 {
            let id = pci_read32(bus, dev, func, 0x00);
            if id == I6300ESB_PCI_ID {
                let bar0 = pci_read32(bus, dev, func, 0x10);
                if let Some(mmio_base) = i6300esb_bar0_mmio_base(bar0) {
                    return Some(BootI6300Esb {
                        bus,
                        dev,
                        func,
                        mmio_base,
                    });
                }
            }
        }
    }
    None
}

pub fn probe(wdt: &mut BootI6300Esb) -> Result<I6300EsbProbe, WatchdogError> {
    probe_i6300esb(wdt)
}

pub fn arm(wdt: &mut BootI6300Esb, timeout_secs: u32) -> Result<I6300EsbArmInfo, WatchdogError> {
    arm_i6300esb(wdt, timeout_secs)
}
