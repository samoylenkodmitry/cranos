use alloc::string::String;

use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_ax200_pci_err_into;
use cranos_runtime::process::is_device_range;
use cranos_x86::pci::{PCI_CAP_ID_PM, PciS3DeviceState};

use crate::wifi::regs::{AX200_DEVICE_ID, CSR_HW_REV, INTEL_VENDOR_ID};
use crate::{cpu, pci};

const BAR0_MAP_SIZE: u64 = 64 * 1024;

#[inline]
pub(super) fn w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}

#[inline]
pub(super) fn r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}

#[inline]
pub(super) fn w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

#[inline]
pub(super) fn set_bits(base: u64, off: usize, bits: u32) {
    let cur = r32(base, off);
    w32(base, off, cur | bits);
}

#[inline]
pub(super) fn clr_bits(base: u64, off: usize, bits: u32) {
    let cur = r32(base, off);
    w32(base, off, cur & !bits);
}

fn read_mmio_bar0(bus: u8, dev: u8, func: u8) -> u64 {
    let lo = pci::pci_read32(bus, dev, func, 0x10);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return 0;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 {
        pci::pci_read32(bus, dev, func, 0x14) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

// Disables PCI INTx, MSI, and MSI-X delivery in PCI config space so the kernel
// can safely drive the AX200 in pure polling mode without spurious CPU IRQs.
pub(super) fn disable_pci_interrupts(bus: u8, dev: u8, func: u8) {
    let cmd = pci::pci_read32(bus, dev, func, 0x04) & 0x0000_FFFF;
    pci::pci_write32(bus, dev, func, 0x04, cmd | 0x0006 | 0x0400);

    let status = pci::pci_read32(bus, dev, func, 0x04) >> 16;
    if (status & 0x0010) == 0 {
        return;
    }
    let mut cap = (pci::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..48 {
        if cap < 0x40 {
            break;
        }
        let hdr = pci::pci_read32(bus, dev, func, cap);
        let id = (hdr & 0xFF) as u8;
        let next = ((hdr >> 8) & 0xFC) as u8;
        if id == 0x05 {
            // MSI capability: clear Message Control Enable (bit 16)
            pci::pci_write32(bus, dev, func, cap, hdr & !(1u32 << 16));
        } else if id == 0x11 {
            // MSI-X capability: clear MSI-X Enable (bit 31) and set Function Mask (bit 30)
            pci::pci_write32(bus, dev, func, cap, (hdr & !(1u32 << 31)) | (1u32 << 30));
        }
        if next == 0 || next == cap {
            break;
        }
        cap = next;
    }
}

pub struct Ax200PciProbe {
    pub(super) pci_bus: u8,
    pub(super) pci_dev: u8,
    pub(super) pci_func: u8,
    pub(super) vendor_id: u16,
    pub(super) device_id: u16,
    pub(super) mmio: u64,
    pub(super) hw_rev: u32,
}

impl Ax200PciProbe {
    pub fn probe(pml4_phys: u64) -> Result<Option<Self>, String> {
        let Some(dev) = pci::devices()
            .iter()
            .find(|d| d.vendor == INTEL_VENDOR_ID && d.device == AX200_DEVICE_ID)
            .copied()
        else {
            return Ok(None);
        };

        if let Some(pm_cap) = pci::find_capability(dev.bus, dev.dev, dev.func, PCI_CAP_ID_PM) {
            let pmcsr = pci::pci_read16(dev.bus, dev.dev, dev.func, pm_cap + 4);
            if let Some(d0) = PciS3DeviceState::pmcsr_wake_d0(pmcsr) {
                pci::pci_write16(dev.bus, dev.dev, dev.func, pm_cap + 4, d0);
                cpu::busy_wait_us(10_000);
            }
        }

        let mmio = read_mmio_bar0(dev.bus, dev.dev, dev.func);
        if !is_device_range(mmio, BAR0_MAP_SIZE) {
            let mut msg = String::with_capacity(80);
            write_ax200_pci_err_into(
                dev.bus,
                dev.dev,
                dev.func,
                "has unusable BAR0",
                mmio,
                &mut msg,
            );
            return Err(msg);
        }

        cpu::set_identity_range_cache_attr(pml4_phys, mmio, BAR0_MAP_SIZE, cpu::PAT_UC_BITS);
        disable_pci_interrupts(dev.bus, dev.dev, dev.func);

        let hw_rev = r32(mmio, CSR_HW_REV);
        if hw_rev == 0 || hw_rev == 0xFFFF_FFFF {
            let mut msg = String::with_capacity(80);
            write_ax200_pci_err_into(
                dev.bus,
                dev.dev,
                dev.func,
                "returned invalid CSR_HW_REV",
                u64::from(hw_rev),
                &mut msg,
            );
            return Err(msg);
        }

        Ok(Some(Self {
            pci_bus: dev.bus,
            pci_dev: dev.dev,
            pci_func: dev.func,
            vendor_id: dev.vendor,
            device_id: dev.device,
            mmio,
            hw_rev,
        }))
    }
}
