use cranos_x86::pci::{
    MsiAddrData, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PciMsiInfo, PciMsiLayout, pci_next_cap_offset,
    pci_status_has_capabilities,
};

use super::config::{pci_read8, pci_read16, pci_write16, pci_write32};

pub(crate) fn find_capability(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    if !pci_status_has_capabilities(pci_read16(bus, dev, func, 0x06)) {
        return None;
    }
    let mut cap = pci_next_cap_offset(pci_read8(bus, dev, func, 0x34), 0)?;
    for _ in 0..48 {
        if pci_read8(bus, dev, func, cap) == cap_id {
            return Some(cap);
        }
        let Some(next) = pci_next_cap_offset(pci_read8(bus, dev, func, cap + 1), cap) else {
            break;
        };
        cap = next;
    }
    None
}

pub(crate) fn enable_msi(
    bus: u8,
    dev: u8,
    func: u8,
    vector: u8,
    dest_apic_id: u32,
) -> Option<PciMsiInfo> {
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

pub(crate) fn disable_msi(bus: u8, dev: u8, func: u8) {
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
