use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_iommu_s3_handoff_hotpath::parse_pci_bridge_bus_range;
use cranos_x86::iommu::{
    PciDeviceTarget, PciFuncInfo, PciMsixCapability, parse_pci_msix_capability_optional,
};
use cranos_x86::pci::{
    NVIDIA_VENDOR_ID, PCI_CAP_ID_PCIE, decode_pci_target_regs, pci_cfg_word_extract,
    pci_cfg_word_merge,
};

use crate::pci::{pci_read32, pci_write32};
use crate::ring0;

use super::lease::PciFunctionLease;

pub(in super::super) fn read_pci_cfg_header(bus: u8, dev: u8, func: u8) -> [u8; 256] {
    let mut cfg = [0u8; 256];
    for dw in 0..64usize {
        let val = pci_read32(bus, dev, func, (dw * 4) as u8);
        cfg[dw * 4..dw * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    cfg
}

/// Probes whether the exclusively leased PCI function exposes a PCIe MSI-X capability
/// (`cap_id == 0x11`) independently of whether MSI (`0x05`) is also present or `PciIrq` was
/// requested, returning the decoded table/PBA layout so every `PciMmio` BAR grant can reject
/// overlap with the kernel-owned MSI-X table or PBA while preserving devices without interrupts.
pub fn probe_pci_msix_capability(
    lease: &PciFunctionLease,
) -> Result<Option<PciMsixCapability>, String> {
    let t = lease.target();
    let cfg = read_pci_cfg_header(t.bus, t.dev, t.func);
    parse_pci_msix_capability_optional(&cfg)
}

/// Reads one 4-byte-aligned dword from the leased PCI function's standard configuration header.
pub fn read_leased_pci_cfg32(lease: &PciFunctionLease, offset: u8) -> u32 {
    let t = lease.target();
    pci_read32(t.bus, t.dev, t.func, offset & 0xFC)
}

pub(super) fn find_pci_cap(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (pci_read32(bus, dev, func, 0x34) as u8) & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, ptr);
        if (hdr & 0xFF) as u8 == cap_id {
            return Some(ptr);
        }
        let next = ((hdr >> 8) as u8) & 0xFC;
        if next == ptr {
            break;
        }
        ptr = next;
    }
    None
}

pub(in super::super) fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let cur = pci_read32(bus, dev, func, aligned);
    pci_write32(bus, dev, func, aligned, pci_cfg_word_merge(cur, off, val));
}

pub(in super::super) fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    pci_cfg_word_extract(pci_read32(bus, dev, func, aligned), off)
}

pub(in super::super) fn discover_nvidia_slot_funcs() -> Vec<PciFuncInfo> {
    let devs = ring0::gpu_devices();
    let Some(primary) = devs.iter().find(|d| d.vendor == NVIDIA_VENDOR_ID) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(4);
    for func in 0..8u8 {
        let id = pci_read32(primary.bus, primary.dev, func, 0x00);
        let vendor = (id & 0xFFFF) as u16;
        if vendor == 0xFFFF || vendor == 0 {
            continue;
        }
        let device = (id >> 16) as u16;
        let pcie_cap = find_pci_cap(primary.bus, primary.dev, func, PCI_CAP_ID_PCIE);
        let flr_supported = pcie_cap
            .is_some_and(|c| (pci_read32(primary.bus, primary.dev, func, c + 4) & (1 << 28)) != 0);
        out.push(PciFuncInfo {
            bus: primary.bus,
            dev: primary.dev,
            func,
            vendor,
            device,
            flr_supported,
        });
    }
    out
}

pub(in super::super) fn pci_bridge_bus_range(bus: u8, dev: u8, func: u8) -> Option<(u8, u8)> {
    let id = pci_read32(bus, dev, func, 0x00);
    let hdr_reg = pci_read32(bus, dev, func, 0x0C);
    let bus_reg = pci_read32(bus, dev, func, 0x18);
    parse_pci_bridge_bus_range(id, hdr_reg, bus_reg, bus)
}

/// Returns whether the exclusively leased PCI function advertises a PCI Express capability
/// (which exposes the hardware `Transactions Pending` bit verified by `quiesce_pci_dma`).
pub fn pci_has_pcie_cap(lease: &PciFunctionLease) -> bool {
    let t = lease.target();
    find_pci_cap(t.bus, t.dev, t.func, PCI_CAP_ID_PCIE).is_some()
}

pub(in super::super) fn read_pci_target(bus: u8, dev: u8, func: u8) -> Option<PciDeviceTarget> {
    let id = pci_read32(bus, dev, func, 0x00);
    let class_reg = pci_read32(bus, dev, func, 0x08);
    let flr_supported = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE)
        .is_some_and(|c| (pci_read32(bus, dev, func, c + 4) & (1 << 28)) != 0);
    decode_pci_target_regs(bus, dev, func, id, class_reg, flr_supported)
}
