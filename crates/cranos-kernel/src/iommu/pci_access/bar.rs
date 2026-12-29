use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_pci_bar_error_into, write_pci_bar_geometry_err_into, write_pci_bar_type_err_into,
    write_u64_framed_err_into,
};
use cranos_x86::iommu::{PCI_CMD_INTX_DISABLE, ProbedPciBar};
use cranos_x86::pci::{
    PciBarKindErr, classify_mmio_bar_lo, compute_mmio_bar_size, decode_mmio_bar_base,
    is_upper_half_of_64bit_bar, validate_mmio_bar_geometry,
};

use crate::pci::{pci_read32, pci_write32};

use super::cfg::pci_write16;
use super::lease::PciFunctionLease;
use super::validate::validate_host_driver_pci_target;

/// Safely sizes and returns an assigned MMIO BAR on an exclusively reserved unclaimed PCI function,
/// keeping `PCI_COMMAND` silenced (`INTX_DISABLE`, Bus Master & Memory disabled) during BAR sizing.
pub fn probe_unclaimed_pci_bar_mmio(
    lease: &PciFunctionLease,
    bar_index: u8,
) -> Result<ProbedPciBar, String> {
    if bar_index >= 6 {
        let mut msg = String::with_capacity(32);
        write_u64_framed_err_into("invalid PCI BAR index ", u64::from(bar_index), "", &mut msg);
        return Err(msg);
    }
    let target = lease.target();
    validate_host_driver_pci_target(target)?;
    let (bus, dev, func) = (target.bus, target.dev, target.func);
    let mut prior = [0u32; 6];
    for (i, slot) in prior.iter_mut().enumerate().take(usize::from(bar_index)) {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    if is_upper_half_of_64bit_bar(&prior[..usize::from(bar_index)]) {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is upper dword of a 64-bit BAR",
            &mut msg,
        );
        return Err(msg);
    }
    let off_lo = 0x10 + bar_index * 4;
    let orig_lo = pci_read32(bus, dev, func, off_lo);
    let is_64 = match classify_mmio_bar_lo(bar_index, orig_lo) {
        Ok(wide) => wide,
        Err(PciBarKindErr::IoSpace) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_error_into(
                (bus, dev, func),
                "BAR",
                bar_index,
                " is I/O space, not MMIO",
                &mut msg,
            );
            return Err(msg);
        }
        Err(PciBarKindErr::WideOutOfRange) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_error_into(
                (bus, dev, func),
                "64-bit BAR",
                bar_index,
                " out of range",
                &mut msg,
            );
            return Err(msg);
        }
        Err(PciBarKindErr::UnsupportedType(bar_type)) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_type_err_into((bus, dev, func), bar_index, bar_type, &mut msg);
            return Err(msg);
        }
    };
    let orig_hi = if is_64 {
        pci_read32(bus, dev, func, off_lo + 4)
    } else {
        0
    };
    let base = decode_mmio_bar_base(orig_lo, orig_hi, is_64);
    if base == 0 {
        let mut msg = String::with_capacity(56);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is unassigned",
            &mut msg,
        );
        return Err(msg);
    }

    // Silence device decoding before probing BAR size mask; leave silenced on return.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    pci_write32(bus, dev, func, off_lo, 0xFFFF_FFFF);
    let mask_lo = pci_read32(bus, dev, func, off_lo);
    pci_write32(bus, dev, func, off_lo, orig_lo);
    let mask_hi = if is_64 {
        pci_write32(bus, dev, func, off_lo + 4, 0xFFFF_FFFF);
        let hi = pci_read32(bus, dev, func, off_lo + 4);
        pci_write32(bus, dev, func, off_lo + 4, orig_hi);
        hi
    } else {
        0
    };
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);

    let Some(size) = compute_mmio_bar_size(is_64, mask_lo, mask_hi) else {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " returned zero size mask",
            &mut msg,
        );
        return Err(msg);
    };

    if !validate_mmio_bar_geometry(base, size) {
        let mut msg = String::with_capacity(96);
        write_pci_bar_geometry_err_into((bus, dev, func), bar_index, base, size, &mut msg);
        return Err(msg);
    }
    Ok(ProbedPciBar {
        bar_index,
        phys_base: base,
        size,
    })
}

pub(in super::super) fn read_pci_bar0_mmio(bus: u8, dev: u8, func: u8) -> Result<u64, String> {
    let lo = pci_read32(bus, dev, func, 0x10);
    if (lo & 1) != 0 {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            0,
            " is I/O space, not MMIO",
            &mut msg,
        );
        return Err(msg);
    }
    let is_64 = ((lo >> 1) & 0x3) == 0x2;
    let hi = if is_64 {
        pci_read32(bus, dev, func, 0x14)
    } else {
        0
    };
    let base = decode_mmio_bar_base(lo, hi, is_64);
    if base == 0 {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into((bus, dev, func), "BAR", 0, " is unassigned", &mut msg);
        return Err(msg);
    }
    Ok(base)
}
