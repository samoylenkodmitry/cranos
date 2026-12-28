//! The boot inventory covers segment zero in bus, device and function order.
//! Drivers can still read live configuration registers after discovery.
mod scan;
use alloc::vec::Vec;
use core::arch::asm;
pub use scan::Device;

use crate::sync::SpinMutex;
use cranos_runtime::acpi_sleep::{PCI_CAP_ID_PM, PciS3DeviceState};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    pci_class_name, pci_cmd_disable_bus_master, pci_config_address, pci_next_cap_offset,
    pci_status_has_capabilities,
};

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

impl Device {
    pub fn class_name(&self) -> &'static str {
        pci_class_name(self.class, self.subclass, self.prog_if)
    }
}

#[inline]
pub(crate) unsafe fn outl(port: u16, val: u32) {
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
    pci_config_address(bus, dev, func, offset)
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

pub(crate) fn pci_disable_bus_master(bus: u8, dev: u8, func: u8) {
    let cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, pci_cmd_disable_bus_master(cmd));
}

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
        let is_bridge = (header_type & 0x7F) == cranos_runtime::acpi_sleep::PCI_HEADER_BRIDGE;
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
