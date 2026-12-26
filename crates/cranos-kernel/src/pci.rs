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
    let cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, (cmd & !0x0004) | 0x0400);
}

/// Walks the PCI Capabilities List for `(bus, dev, func)` and returns the configuration space
/// byte offset of the first capability matching `cap_id`, if present.
pub(crate) fn find_capability(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    let status = pci_read16(bus, dev, func, 0x06);
    if (status & (1 << 4)) == 0 {
        return None;
    }
    let mut cap = pci_read8(bus, dev, func, 0x34) & 0xFC;
    for _ in 0..48 {
        if cap < 0x40 {
            break;
        }
        let id = pci_read8(bus, dev, func, cap);
        if id == cap_id {
            return Some(cap);
        }
        let next = pci_read8(bus, dev, func, cap + 1) & 0xFC;
        if next == cap {
            break;
        }
        cap = next;
    }
    None
}

/// Programs single-vector physical-destination PCI MSI on `(bus, dev, func)` targeting
/// `dest_apic_id` and IDT `vector`, clearing MSI-X Enable if present and setting PCI INTx Disable.
/// Returns `None` when the device has no MSI capability or parameters fail validation.
pub(crate) fn enable_msi(
    bus: u8,
    dev: u8,
    func: u8,
    vector: u8,
    dest_apic_id: u32,
) -> Option<cranos_runtime::net_irq::PciMsiInfo> {
    use cranos_runtime::net_irq::{
        MsiAddrData, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PciMsiInfo, PciMsiLayout,
    };

    let addr_data = MsiAddrData::for_bsp_physical(vector, dest_apic_id)?;
    let cap_offset = find_capability(bus, dev, func, PCI_CAP_ID_MSI)?;
    let raw_ctrl = pci_read16(bus, dev, func, cap_offset + 2);
    let layout = PciMsiLayout::decode(cap_offset, raw_ctrl)?;

    // Ensure MSI-X is disabled before enabling MSI on dual-capability NICs (e.g. Intel 82574L).
    if let Some(msix_cap) = find_capability(bus, dev, func, PCI_CAP_ID_MSIX) {
        let msix_ctrl = pci_read16(bus, dev, func, msix_cap + 2);
        if (msix_ctrl & (1 << 15)) != 0 {
            pci_write16(
                bus,
                dev,
                func,
                msix_cap + 2,
                PciMsiLayout::disable_msix_ctrl(msix_ctrl),
            );
        }
    }

    // Disable MSI while reprogramming message address, data, and per-vector mask.
    pci_write16(
        bus,
        dev,
        func,
        layout.ctrl_offset(),
        PciMsiLayout::disable_ctrl(raw_ctrl),
    );
    pci_write32(bus, dev, func, layout.addr_lo_offset(), addr_data.addr_lo);
    if let Some(hi_off) = layout.addr_hi_offset() {
        pci_write32(bus, dev, func, hi_off, addr_data.addr_hi);
    }
    pci_write16(bus, dev, func, layout.data_offset(), addr_data.data);
    if let Some(mask_off) = layout.mask_offset() {
        pci_write32(bus, dev, func, mask_off, 0);
    }

    // Ensure Memory Space + Bus Master + INTx Disable are set without touching PCI Status.
    let cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, PciMsiLayout::pci_cmd_for_msi(cmd));

    pci_write16(
        bus,
        dev,
        func,
        layout.ctrl_offset(),
        PciMsiLayout::enable_single_vector_ctrl(raw_ctrl),
    );

    Some(PciMsiInfo {
        cap_offset: layout.cap_offset,
        is_64bit: layout.is_64bit,
        per_vector_masking: layout.per_vector_masking,
        vector,
        dest_apic_id,
    })
}

/// Disables PCI MSI delivery on `(bus, dev, func)` if an MSI capability is present.
pub(crate) fn disable_msi(bus: u8, dev: u8, func: u8) {
    use cranos_runtime::net_irq::{PCI_CAP_ID_MSI, PciMsiLayout};

    if let Some(cap_offset) = find_capability(bus, dev, func, PCI_CAP_ID_MSI) {
        let raw_ctrl = pci_read16(bus, dev, func, cap_offset + 2);
        pci_write16(
            bus,
            dev,
            func,
            cap_offset + 2,
            PciMsiLayout::disable_ctrl(raw_ctrl),
        );
    }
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
