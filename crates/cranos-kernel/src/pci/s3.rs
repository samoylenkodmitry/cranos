use alloc::vec::Vec;

use crate::sync::SpinMutex;
use cranos_x86::pci::{PCI_CAP_ID_PM, PCI_HEADER_BRIDGE, PciS3DeviceState};

use super::config::{pci_read8, pci_read16, pci_read32, pci_write8, pci_write16, pci_write32};
use super::inventory::devices;
use super::msi::find_capability;

static S3_SAVED_PCI: SpinMutex<Vec<PciS3DeviceState>> = SpinMutex::new(Vec::new());

pub(crate) fn save_state_for_s3() -> usize {
    let devs = devices();
    let mut saved = S3_SAVED_PCI.lock();
    saved.clear();
    saved.reserve(devs.len());
    for d in devs {
        let vendor_device = pci_read32(d.bus, d.dev, d.func, 0x00);
        let header_type = pci_read8(d.bus, d.dev, d.func, 0x0E);
        if !PciS3DeviceState::should_save(vendor_device, header_type, d.class, d.subclass) {
            continue;
        }
        let command = pci_read16(d.bus, d.dev, d.func, 0x04);
        let cache_latency = pci_read16(d.bus, d.dev, d.func, 0x0C);
        let is_bridge = (header_type & 0x7F) == PCI_HEADER_BRIDGE;
        let mut regs_10_to_30 = [0u32; 9];
        let reg_count = if is_bridge { 9 } else { 6 };
        for (idx, slot) in regs_10_to_30.iter_mut().enumerate().take(reg_count) {
            *slot = pci_read32(d.bus, d.dev, d.func, 0x10 + (idx as u8) * 4);
        }
        let intr_line_bridge_ctrl = if is_bridge {
            pci_read32(d.bus, d.dev, d.func, 0x3C)
        } else {
            u32::from(pci_read8(d.bus, d.dev, d.func, 0x3C))
        };
        let pm_cap_offset = find_capability(d.bus, d.dev, d.func, PCI_CAP_ID_PM);
        saved.push(PciS3DeviceState {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            header_type,
            class: d.class,
            subclass: d.subclass,
            vendor_device,
            command,
            cache_latency,
            regs_10_to_30,
            intr_line_bridge_ctrl,
            pm_cap_offset,
        });
    }
    saved.len()
}

fn restore_one_s3_device(st: &PciS3DeviceState) -> bool {
    let (bus, dev, func) = (st.bus, st.dev, st.func);
    if pci_read32(bus, dev, func, 0x00) != st.vendor_device {
        return false;
    }
    if let Some(pm_cap) = st.pm_cap_offset {
        let pmcsr = pci_read16(bus, dev, func, pm_cap + 4);
        if let Some(d0) = PciS3DeviceState::pmcsr_wake_d0(pmcsr) {
            pci_write16(bus, dev, func, pm_cap + 4, d0);
            crate::cpu::busy_wait_us(10_000);
        }
    }
    let cur_cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(
        bus,
        dev,
        func,
        0x04,
        PciS3DeviceState::disable_decode_command(cur_cmd),
    );
    pci_write16(bus, dev, func, 0x0C, st.cache_latency);

    if st.is_bridge() {
        pci_write32(bus, dev, func, 0x10, st.regs_10_to_30[0]);
        pci_write32(bus, dev, func, 0x14, st.regs_10_to_30[1]);
        pci_write32(bus, dev, func, 0x18, st.regs_10_to_30[2]);
        // Write only I/O Base/Limit (`0x1C..=0x1D`) so Secondary Status (`0x1E..=0x1F` W1C) stays untouched.
        pci_write16(bus, dev, func, 0x1C, st.regs_10_to_30[3] as u16);
        pci_write32(bus, dev, func, 0x20, st.regs_10_to_30[4]);
        pci_write32(bus, dev, func, 0x24, st.regs_10_to_30[5]);
        pci_write32(bus, dev, func, 0x28, st.regs_10_to_30[6]);
        pci_write32(bus, dev, func, 0x2C, st.regs_10_to_30[7]);
        pci_write32(bus, dev, func, 0x30, st.regs_10_to_30[8]);
        pci_write8(bus, dev, func, 0x3C, st.intr_line_bridge_ctrl as u8);
        pci_write16(
            bus,
            dev,
            func,
            0x3E,
            (st.intr_line_bridge_ctrl >> 16) as u16,
        );
    } else {
        for (idx, &bar) in st.regs_10_to_30[..6].iter().enumerate() {
            pci_write32(bus, dev, func, 0x10 + (idx as u8) * 4, bar);
        }
        pci_write8(bus, dev, func, 0x3C, st.intr_line_bridge_ctrl as u8);
    }

    pci_write16(bus, dev, func, 0x04, st.restore_command());
    true
}

pub(crate) fn restore_state_after_s3() -> usize {
    let saved = S3_SAVED_PCI.lock();
    let mut restored = 0usize;
    // Pass 1: restore PCI-to-PCI / PCIe bridges in ascending bus order before any downstream device.
    for st in saved.iter() {
        if st.is_bridge() && restore_one_s3_device(st) {
            restored += 1;
        }
    }
    // Pass 2: restore endpoints with BARs mapped and BUS_MASTER masked off until each driver resumes.
    for st in saved.iter() {
        if !st.is_bridge() && restore_one_s3_device(st) {
            restored += 1;
        }
    }
    restored
}
