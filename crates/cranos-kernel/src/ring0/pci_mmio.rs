use super::state::{is_write_unlocked, map_mmio_uc};
use super::trap_io::{safe_mmio_read32, safe_mmio_write32};
use crate::pci::pci_read32;

pub(crate) fn pci_enable_bus_master(bus: u8, dev: u8, func: u8) {
    let cur = pci_read32(bus, dev, func, 0x04);
    let want = cur | 0x0000_0006; // Memory Space + Bus Master Enable
    if want != cur {
        crate::pci::pci_write32(bus, dev, func, 0x04, want);
    }
}

fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) -> Result<(), &'static str> {
    if !is_write_unlocked() {
        return Err("Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)");
    }
    crate::pci::pci_write32(bus, dev, func, offset, val);
    Ok(())
}

/// Pre-maps the 4 KiB PCIe ECAM page for `(bus, dev, func)` as uncacheable on BSP
/// and returns its host physical base so AP cores can read extended config space
/// directly without mutating host page tables or touching single-core fault traps.
pub fn map_ecam_func_uc(bus: u8, dev: u8, func: u8) -> Option<u64> {
    ecam_config_addr(bus, dev, func, 0)
}

fn ecam_config_addr(bus: u8, dev: u8, func: u8, offset: u16) -> Option<u64> {
    if dev >= 32 || func >= 8 || offset >= 4096 {
        return None;
    }
    let (base, start_bus, end_bus) = crate::acpi::find_mcfg_ecam_base()?;
    if bus < start_bus || bus > end_bus {
        return None;
    }
    let phys = base
        + (((bus - start_bus) as u64) << 20)
        + ((dev as u64) << 15)
        + ((func as u64) << 12)
        + ((offset as u64) & 0xFFC);
    if !(start_bus == 0 && bus < 16) {
        map_mmio_uc(phys & !0xFFF, 4096).ok()?;
    }
    Some(phys)
}

/// Reads a 32-bit PCI/PCIe config dword across legacy (`0x00..=0xFC`) and ECAM (`0x100..=0xFFC`) space.
pub fn pci_read32_ext(bus: u8, dev: u8, func: u8, offset: u16) -> u32 {
    if offset < 256 {
        return pci_read32(bus, dev, func, offset as u8);
    }
    ecam_config_addr(bus, dev, func, offset)
        .and_then(|phys| safe_mmio_read32(phys).ok())
        .unwrap_or(0xFFFF_FFFF)
}

/// Writes a 32-bit PCI/PCIe config dword across legacy or ECAM space (requires F8 Ring-0 unlock).
pub fn pci_write32_ext(
    bus: u8,
    dev: u8,
    func: u8,
    offset: u16,
    val: u32,
) -> Result<(), &'static str> {
    if offset < 256 {
        return pci_write32(bus, dev, func, offset as u8, val);
    }
    if !is_write_unlocked() {
        return Err("Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)");
    }
    let phys = ecam_config_addr(bus, dev, func, offset).ok_or("PCIe ECAM address unavailable")?;
    safe_mmio_write32(phys, val).map_err(|_| "PCIe ECAM write faulted")
}

pub(super) fn read_pci_bar(bus: u8, dev: u8, func: u8, reg: u8) -> u64 {
    let lo = pci_read32(bus, dev, func, reg);
    if lo == 0 || lo == 0xFFFF_FFFF {
        return 0;
    }
    if (lo & 1) != 0 {
        return (lo & !0x3) as u64;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 && reg <= 0x20 {
        pci_read32(bus, dev, func, reg + 4) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}
