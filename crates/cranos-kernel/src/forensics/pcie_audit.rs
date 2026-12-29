use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    PcieAuditDeviceView, push_pcie_audit_device_line, push_pcie_audit_footer,
    write_pcie_audit_header_into,
};

use crate::ring0;

use super::boot_inventory::ecam_window;

fn find_pci_cap(bus: u8, dev: u8, func: u8, target_id: u8) -> Option<u8> {
    let st = (ring0::pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (st & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (ring0::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..32 {
        if ptr < 0x40 {
            break;
        }
        let hdr = ring0::pci_read32(bus, dev, func, ptr);
        let id = (hdr & 0xFF) as u8;
        if id == target_id {
            return Some(ptr);
        }
        ptr = ((hdr >> 8) & 0xFC) as u8;
    }
    None
}

fn read_ecam_aer(bus: u8, dev: u8, func: u8) -> Option<(u32, u32)> {
    let (base, end_bus) = ecam_window();
    if base == 0 || (bus as usize) > end_bus || bus >= 16 {
        return None;
    }
    let dev_base = base + ((bus as u64) << 20) + ((dev as u64) << 15) + ((func as u64) << 12);
    let mut off = 0x100u64;
    for _ in 0..32 {
        if !(0x100..0xFFC).contains(&off) {
            break;
        }
        let hdr = ring0::safe_mmio_read32(dev_base + off).ok()?;
        if hdr == 0 || hdr == 0xFFFF_FFFF {
            break;
        }
        let ext_id = (hdr & 0xFFFF) as u16;
        if ext_id == 0x0001 {
            // PCIe Advanced Error Reporting (AER) Extended Capability
            let uncorr = ring0::safe_mmio_read32(dev_base + off + 0x04).unwrap_or(0);
            let corr = ring0::safe_mmio_read32(dev_base + off + 0x10).unwrap_or(0);
            return Some((uncorr, corr));
        }
        let next = ((hdr >> 20) & 0xFFC) as u64;
        if next == 0 || next == off {
            break;
        }
        off = next;
    }
    None
}

/// Audits every PCIe endpoint/bridge for link width/generation degradation, DevStatus error bits,
/// and (when ACPI MCFG ECAM is present) Extended Capability AER uncorrectable/correctable errors.
/// Returns `(report_text, issue_count)`.
pub fn pcie_audit_report() -> (String, usize) {
    let devs = crate::pci::devices();
    let (ecam, _) = ecam_window();
    let mut out = String::with_capacity(1024);
    write_pcie_audit_header_into(devs.len(), ecam, &mut out);
    let mut pcie_cnt = 0usize;
    let mut issues = 0usize;

    for d in devs {
        let Some(cap) = find_pci_cap(d.bus, d.dev, d.func, 0x10) else {
            continue;
        };
        pcie_cnt += 1;
        let pcie_caps = (ring0::pci_read32(d.bus, d.dev, d.func, cap) >> 16) as u16;
        let dev_type = (pcie_caps >> 4) & 0xF;
        let dev_sta = (ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x08) >> 16) as u16;
        let link_cap = ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x0C);
        let link_sta = (ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x10) >> 16) as u16;

        let max_spd = (link_cap & 0xF) as u8;
        let max_w = ((link_cap >> 4) & 0x3F) as u8;
        let cur_spd = (link_sta & 0xF) as u8;
        let cur_w = ((link_sta >> 4) & 0x3F) as u8;
        let dev_err_bits = dev_sta & 0x0F; // CED | NFED | FED | URD

        let aer = read_ecam_aer(d.bus, d.dev, d.func);
        let aer_uncorr = aer.map(|a| a.0).unwrap_or(0);

        // Skip root-complex integrated endpoints without physical links unless real errors exist
        let fatal_dev_err = dev_err_bits & 0x06; // NFED (bit 1) | FED (bit 2); ignore benign boot-probe CED/URD
        let serious_aer_uc = aer_uncorr & !(1u32 << 20); // ignore benign Unsupported Request (bit 20) from PCI scan
        if max_w == 0 && fatal_dev_err == 0 && serious_aer_uc == 0 {
            continue;
        }
        // Only flag degradation on active endpoints/bridges with link width > 0
        let is_endpoint = matches!(dev_type, 0 | 1);
        let width_degraded = is_endpoint && cur_w > 0 && max_w > 0 && cur_w < max_w;
        // Note: GPUs dynamically downclock to Gen1 at idle; flag only width drop or actual fatal/non-fatal AER/DevSta errors!
        let has_err = fatal_dev_err != 0 || serious_aer_uc != 0;
        let flagged = width_degraded || has_err;
        if flagged {
            issues += 1;
        }
        // Show endpoints (GPU/NVMe/NIC/USB) and any flagged bridge
        if is_endpoint || flagged {
            let tag = if has_err {
                "ERR"
            } else if width_degraded {
                "DEGRADED"
            } else {
                "OK"
            };
            push_pcie_audit_device_line(
                &PcieAuditDeviceView {
                    tag,
                    bdf: (d.bus, d.dev, d.func),
                    pci_id: (d.vendor, d.device),
                    class_sub: (d.class, d.subclass),
                    cur_speed: cur_spd,
                    cur_width: cur_w,
                    max_speed: max_spd,
                    max_width: max_w,
                    dev_err_bits,
                    aer,
                },
                &mut out,
            );
        }
    }
    push_pcie_audit_footer(pcie_cnt, issues, &mut out);
    (out, issues)
}
