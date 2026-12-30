use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};

use crate::ring0;

const PCI_CAP_ID_VNDR: u8 = 0x09;
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;

pub(super) const STATUS_ACKNOWLEDGE: u8 = 1;
pub(super) const STATUS_DRIVER: u8 = 2;
pub(super) const STATUS_DRIVER_OK: u8 = 4;
pub(super) const STATUS_FEATURES_OK: u8 = 8;

pub(super) const CMD_TIMEOUT_NS: u64 = 1_000_000_000;

#[inline]
pub(super) unsafe fn rd8(addr: u64) -> u8 {
    unsafe { read_volatile(addr as *const u8) }
}
#[inline]
pub(super) unsafe fn wr8(addr: u64, v: u8) {
    unsafe { write_volatile(addr as *mut u8, v) }
}
#[inline]
pub(super) unsafe fn rd16(addr: u64) -> u16 {
    unsafe { read_volatile(addr as *const u16) }
}
#[inline]
pub(super) unsafe fn wr16(addr: u64, v: u16) {
    unsafe { write_volatile(addr as *mut u16, v) }
}
#[inline]
pub(super) unsafe fn rd32(addr: u64) -> u32 {
    unsafe { read_volatile(addr as *const u32) }
}
#[inline]
pub(super) unsafe fn wr32(addr: u64, v: u32) {
    unsafe { write_volatile(addr as *mut u32, v) }
}
#[inline]
pub(super) unsafe fn wr64(addr: u64, v: u64) {
    unsafe {
        write_volatile(addr as *mut u32, v as u32);
        write_volatile((addr + 4) as *mut u32, (v >> 32) as u32);
    }
}

fn pci_read8(bus: u8, dev: u8, func: u8, off: u8) -> u8 {
    ((ring0::pci_read32(bus, dev, func, off & !3) >> ((off & 3) * 8)) & 0xFF) as u8
}

fn pci_read_bar(bus: u8, dev: u8, func: u8, bar: u8) -> Option<u64> {
    if bar >= 6 {
        return None;
    }
    let reg = 0x10 + bar * 4;
    let lo = ring0::pci_read32(bus, dev, func, reg);
    if lo == 0 || (lo & 1) != 0 {
        return None;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let base_lo = (lo & !0xFu32) as u64;
    if is_64 && bar < 5 {
        let hi = ring0::pci_read32(bus, dev, func, reg + 4) as u64;
        Some(base_lo | (hi << 32))
    } else {
        Some(base_lo)
    }
}

pub(super) fn find_modern_caps(
    bus: u8,
    dev: u8,
    func: u8,
) -> Result<(u64, u64, u64, u64, u32), String> {
    let status = (ring0::pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return Err(String::from("virtio-gpu missing PCI capability list"));
    }
    let mut ptr = pci_read8(bus, dev, func, 0x34) & 0xFC;
    let mut common: Option<(u64, u64)> = None;
    let mut notify: Option<(u64, u64, u32)> = None;
    let mut hops = 0u32;
    while ptr >= 0x40 && hops < 64 {
        hops += 1;
        let cap_id = pci_read8(bus, dev, func, ptr);
        let next = pci_read8(bus, dev, func, ptr + 1) & 0xFC;
        if cap_id == PCI_CAP_ID_VNDR {
            let cfg_type = pci_read8(bus, dev, func, ptr + 3);
            let bar = pci_read8(bus, dev, func, ptr + 4);
            let off = ring0::pci_read32(bus, dev, func, ptr + 8) as u64;
            let len = ring0::pci_read32(bus, dev, func, ptr + 12) as u64;
            if let Some(bar_base) = pci_read_bar(bus, dev, func, bar) {
                match cfg_type {
                    VIRTIO_PCI_CAP_COMMON_CFG if common.is_none() => {
                        common = Some((bar_base + off, len.max(0x40)))
                    }
                    VIRTIO_PCI_CAP_NOTIFY_CFG if notify.is_none() => {
                        let mult = ring0::pci_read32(bus, dev, func, ptr + 16);
                        notify = Some((bar_base + off, len.max(4), mult));
                    }
                    _ => {}
                }
            }
        }
        ptr = next;
    }
    let (c_pa, c_len) = common.ok_or_else(|| String::from("virtio-gpu missing COMMON_CFG cap"))?;
    let (n_pa, n_len, n_mult) =
        notify.ok_or_else(|| String::from("virtio-gpu missing NOTIFY_CFG cap"))?;
    Ok((c_pa, c_len, n_pa, n_len, n_mult))
}
