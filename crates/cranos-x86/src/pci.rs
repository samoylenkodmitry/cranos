//! Pure PCI configuration-space constants, BAR classification/sizing math, capability list
//! parsers, and BDF register decoders.

pub use cranos_runtime::acpi_sleep::{PCI_CAP_ID_PM, PCI_HEADER_BRIDGE, PciS3DeviceState};
pub use cranos_runtime::iommu_domain::PciDeviceTarget;
pub use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    pci_class_name, pci_cmd_disable_bus_master, pci_config_address, pci_next_cap_offset,
    pci_status_has_capabilities,
};
pub use cranos_runtime::net_irq::{
    MsiAddrData, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PciMsiInfo, PciMsiLayout,
};

/// Legacy PCI Configuration Address I/O port (`0xCF8`).
pub const PCI_CONFIG_ADDR: u16 = 0xCF8;
/// Legacy PCI Configuration Data I/O port (`0xCFC`).
pub const PCI_CONFIG_DATA: u16 = 0xCFC;

/// AMD PCI vendor identifier.
pub const AMD_VENDOR_ID: u16 = 0x1022;
/// NVIDIA PCI vendor identifier.
pub const NVIDIA_VENDOR_ID: u16 = 0x10DE;
/// QEMU `edu` diagnostic PCI vendor identifier.
pub const QEMU_EDU_VENDOR: u16 = 0x1234;
/// QEMU `edu` diagnostic PCI device identifier.
pub const QEMU_EDU_DEVICE: u16 = 0x11E8;

/// PCI Capability ID for AMD Secure Device (IOMMU).
pub const PCI_CAP_ID_SECDEV: u8 = 0x0F;
/// PCI Capability ID for PCI Express.
pub const PCI_CAP_ID_PCIE: u8 = 0x10;

/// Classification error returned when inspecting an MMIO BAR low dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PciBarKindErr {
    /// BAR is I/O port space (`bit 0 == 1`), not MMIO.
    IoSpace,
    /// 64-bit BAR starts at BAR5 where no upper dword exists.
    WideOutOfRange,
    /// Reserved or unsupported MMIO BAR type field (`bits [2:1]`).
    UnsupportedType(u32),
}

/// Decoded width of an MMIO BAR low dword (`false` = 32-bit, `true` = 64-bit).
pub const fn classify_mmio_bar_lo(bar_index: u8, orig_lo: u32) -> Result<bool, PciBarKindErr> {
    if (orig_lo & 1) != 0 {
        return Err(PciBarKindErr::IoSpace);
    }
    let bar_type = (orig_lo >> 1) & 0x3;
    match bar_type {
        0x0 => Ok(false),
        0x2 => {
            if bar_index >= 5 {
                Err(PciBarKindErr::WideOutOfRange)
            } else {
                Ok(true)
            }
        }
        other => Err(PciBarKindErr::UnsupportedType(other)),
    }
}

/// Returns `true` when `bar_index` points to the upper dword of an earlier 64-bit MMIO BAR.
pub fn is_upper_half_of_64bit_bar(prior_bar_dwords: &[u32]) -> bool {
    let mut skip_next = false;
    for &lo in prior_bar_dwords {
        if skip_next {
            skip_next = false;
            continue;
        }
        if (lo & 1) == 0 && ((lo >> 1) & 0x3) == 0x2 {
            skip_next = true;
        }
    }
    skip_next
}

/// Computes the MMIO BAR base address from its original low (and optional 64-bit high) dwords.
pub const fn decode_mmio_bar_base(orig_lo: u32, orig_hi: u32, is_64: bool) -> u64 {
    let lo = (orig_lo & !0xFu32) as u64;
    if is_64 {
        lo | ((orig_hi as u64) << 32)
    } else {
        lo
    }
}

/// Computes an MMIO BAR size in bytes from the readback mask written with `0xFFFF_FFFF`.
/// Returns `None` when the hardware returned a zero size mask.
pub const fn compute_mmio_bar_size(is_64: bool, mask_lo: u32, mask_hi: u32) -> Option<u64> {
    if is_64 {
        let mask = ((mask_lo & !0xFu32) as u64) | ((mask_hi as u64) << 32);
        if mask == 0 {
            return None;
        }
        Some((!mask).wrapping_add(1))
    } else {
        let mask = (mask_lo & !0xFu32) as u64;
        if mask == 0 {
            return None;
        }
        Some(((!mask) & 0xFFFF_FFFF).wrapping_add(1))
    }
}

/// Validates that a probed MMIO BAR has a sane power-of-two size (`4 B..=1 GiB`) and natural alignment.
pub const fn validate_mmio_bar_geometry(base: u64, size: u64) -> bool {
    size >= 4 && size <= (1u64 << 30) && size.is_power_of_two() && (base & (size - 1)) == 0
}

/// Extracts a 16-bit register from a 32-bit aligned PCI configuration dword at byte offset `off`.
pub const fn pci_cfg_word_extract(dword: u32, off: u8) -> u16 {
    let shift = ((off & 2) as u32) * 8;
    ((dword >> shift) & 0xFFFF) as u16
}

/// Merges a 16-bit write `val` into a 32-bit aligned PCI configuration dword at byte offset `off`.
pub const fn pci_cfg_word_merge(cur_dword: u32, off: u8, val: u16) -> u32 {
    let shift = ((off & 2) as u32) * 8;
    (cur_dword & !(0xFFFFu32 << shift)) | ((val as u32) << shift)
}

/// Walks the standard PCI capability linked list inside a 256-byte configuration header snapshot.
pub fn find_cap_in_cfg_header(cfg: &[u8; 256], cap_id: u8) -> Option<u8> {
    let status = u16::from_le_bytes([cfg[0x06], cfg[0x07]]);
    if !pci_status_has_capabilities(status) {
        return None;
    }
    let mut ptr = cfg[0x34] & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 || usize::from(ptr) + 2 > cfg.len() {
            break;
        }
        if cfg[usize::from(ptr)] == cap_id {
            return Some(ptr);
        }
        let next = cfg[usize::from(ptr) + 1] & 0xFC;
        if next == ptr {
            break;
        }
        ptr = next;
    }
    None
}

/// Decodes a [`PciDeviceTarget`] from raw PCI config dwords `0x00` (ID) and `0x08` (Class/Rev).
pub const fn decode_pci_target_regs(
    bus: u8,
    dev: u8,
    func: u8,
    id_reg: u32,
    class_reg: u32,
    flr_supported: bool,
) -> Option<PciDeviceTarget> {
    let vendor = (id_reg & 0xFFFF) as u16;
    if vendor == 0 || vendor == 0xFFFF {
        return None;
    }
    let device = (id_reg >> 16) as u16;
    let class_code = ((class_reg >> 24) & 0xFF) as u8;
    let subclass = ((class_reg >> 16) & 0xFF) as u8;
    let prog_if = ((class_reg >> 8) & 0xFF) as u8;
    Some(PciDeviceTarget {
        bus,
        dev,
        func,
        vendor,
        device,
        class_code,
        subclass,
        prog_if,
        flr_supported,
    })
}
