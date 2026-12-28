use crate::cpu;
use crate::pci::{pci_read32, pci_write32};

#[derive(Clone, Copy)]
pub(super) enum NicKind {
    Rtl8168,
    E1000,
}

pub(super) fn read_mmio_bar(bus: u8, dev: u8, func: u8, reg: u8) -> u64 {
    let lo = pci_read32(bus, dev, func, reg);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return 0;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 && reg <= 0x20 {
        pci_read32(bus, dev, func, reg + 4) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

pub(super) fn read_pci_bars(bus: u8, dev: u8, func: u8) -> [u32; 6] {
    let mut bars = [0u32; 6];
    for (i, slot) in bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    bars
}

pub(super) fn restore_pci_bars_and_enable(bus: u8, dev: u8, func: u8, bars: &[u32; 6]) {
    for (i, &saved) in bars.iter().enumerate() {
        if saved == 0 || saved == 0xFFFF_FFFF {
            continue;
        }
        let reg = 0x10 + (i as u8) * 4;
        let cur = pci_read32(bus, dev, func, reg);
        if (cur & !0xF) == 0 {
            pci_write32(bus, dev, func, reg, saved);
        }
    }
    let cmd = pci_read32(bus, dev, func, 0x04) & 0xFFFF;
    pci_write32(bus, dev, func, 0x04, (cmd | 0x06) | (1 << 10));
}

pub(super) fn ensure_pci_d0(bus: u8, dev: u8, func: u8) {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return;
    }
    let mut cap = (pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..16 {
        if cap < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, cap);
        if (hdr & 0xFF) == 0x01 {
            let pmcsr = pci_read32(bus, dev, func, cap + 4);
            if (pmcsr & 0x03) != 0 {
                pci_write32(bus, dev, func, cap + 4, (pmcsr & !0x03) | (1 << 15));
                cpu::busy_wait_us(12_000);
            }
            break;
        }
        cap = ((hdr >> 8) & 0xFC) as u8;
    }
}

#[inline]
pub(super) fn r8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
pub(super) fn w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}

#[inline]
pub(super) fn r16(base: u64, off: usize) -> u16 {
    unsafe { ((base as usize + off) as *const u16).read_volatile() }
}

#[inline]
pub(super) fn w16(base: u64, off: usize, v: u16) {
    unsafe { ((base as usize + off) as *mut u16).write_volatile(v) }
}

#[inline]
pub(super) fn r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}

#[inline]
pub(super) fn w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}
