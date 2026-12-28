//! Early-boot hardware watchdog discovery and arming (`i6300esb` PCI or ACPI `WDAT` v1.0).
//!
//! Runs before jumping to the selected kernel so a hung, deadlocked, or panicked trial kernel
//! cannot prevent its own hardware reset and automatic fallback to `Stable` / `Recovery`.

use core::arch::asm;
use core::ptr::{read_unaligned, read_volatile, write_volatile};

use cranos_boot_info::watchdog::{
    I6300ESB_DEVICE_ID, I6300ESB_VENDOR_ID, I6300EsbIo, WatchdogError, arm_i6300esb,
    i6300esb_bar0_mmio_base, probe_i6300esb,
};
use cranos_boot_info::wdat::{
    WDAT_HEADER_SIZE, WDAT_SIGNATURE, WdatIo, WdatTable, arm_wdat, probe_wdat,
};

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

#[derive(Clone, Copy)]
pub struct BootI6300Esb {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub mmio_base: u64,
}

/// Discovered early-boot hardware watchdog backend.
#[derive(Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub enum BootWatchdog {
    I6300Esb(BootI6300Esb),
    AcpiWdat(WdatTable),
}

/// Minimal early-boot probe summary reported before handing off to the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootWatchdogProbe {
    pub fired_prev: bool,
}

impl BootWatchdog {
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::I6300Esb(_) => "i6300esb",
            Self::AcpiWdat(_) => "acpi-wdat",
        }
    }

    /// Highest physical address (exclusive, page-aligned) that must be identity-mapped for MMIO.
    pub fn max_mmio_end(&self) -> u64 {
        match self {
            Self::I6300Esb(wdt) => wdt.mmio_base.saturating_add(4096),
            Self::AcpiWdat(table) => {
                let (pages, count) = table.collect_mmio_pages();
                let mut max_end = 0u64;
                for &page in &pages[..count] {
                    let end = page.saturating_add(4096);
                    if end > max_end {
                        max_end = end;
                    }
                }
                max_end
            }
        }
    }
}

#[inline]
fn cfg_addr(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC)
}

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    }
    val
}

fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    unsafe {
        outl(PCI_CONFIG_ADDR, cfg_addr(bus, dev, func, offset));
        inl(PCI_CONFIG_DATA)
    }
}

impl I6300EsbIo for BootI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        unsafe {
            outl(
                PCI_CONFIG_ADDR,
                cfg_addr(self.bus, self.dev, self.func, offset),
            );
            inw(PCI_CONFIG_DATA + u16::from(offset & 2))
        }
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        unsafe {
            outl(
                PCI_CONFIG_ADDR,
                cfg_addr(self.bus, self.dev, self.func, offset),
            );
            outw(PCI_CONFIG_DATA + u16::from(offset & 2), val);
        }
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        unsafe {
            outl(
                PCI_CONFIG_ADDR,
                cfg_addr(self.bus, self.dev, self.func, offset),
            );
            inb(PCI_CONFIG_DATA + u16::from(offset & 3))
        }
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        unsafe {
            outl(
                PCI_CONFIG_ADDR,
                cfg_addr(self.bus, self.dev, self.func, offset),
            );
            outb(PCI_CONFIG_DATA + u16::from(offset & 3), val);
        }
    }

    fn read_mmio16(&mut self, offset: usize) -> u16 {
        unsafe { read_volatile((self.mmio_base as usize + offset) as *const u16) }
    }

    fn write_mmio16(&mut self, offset: usize, val: u16) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u16, val) }
    }

    fn write_mmio32(&mut self, offset: usize, val: u32) {
        unsafe { write_volatile((self.mmio_base as usize + offset) as *mut u32, val) }
    }
}

struct BootWdatIo;

impl WdatIo for BootWdatIo {
    fn read_mem8(&mut self, addr: u64) -> u8 {
        unsafe { read_volatile(addr as *const u8) }
    }

    fn write_mem8(&mut self, addr: u64, val: u8) {
        unsafe { write_volatile(addr as *mut u8, val) }
    }

    fn read_mem16(&mut self, addr: u64) -> u16 {
        unsafe { read_volatile(addr as *const u16) }
    }

    fn write_mem16(&mut self, addr: u64, val: u16) {
        unsafe { write_volatile(addr as *mut u16, val) }
    }

    fn read_mem32(&mut self, addr: u64) -> u32 {
        unsafe { read_volatile(addr as *const u32) }
    }

    fn write_mem32(&mut self, addr: u64, val: u32) {
        unsafe { write_volatile(addr as *mut u32, val) }
    }

    fn read_io8(&mut self, port: u16) -> u8 {
        unsafe { inb(port) }
    }

    fn write_io8(&mut self, port: u16, val: u8) {
        unsafe { outb(port, val) }
    }

    fn read_io16(&mut self, port: u16) -> u16 {
        unsafe { inw(port) }
    }

    fn write_io16(&mut self, port: u16, val: u16) {
        unsafe { outw(port, val) }
    }

    fn read_io32(&mut self, port: u16) -> u32 {
        unsafe { inl(port) }
    }

    fn write_io32(&mut self, port: u16, val: u32) {
        unsafe { outl(port, val) }
    }
}

const I6300ESB_PCI_ID: u32 = ((I6300ESB_DEVICE_ID as u32) << 16) | (I6300ESB_VENDOR_ID as u32);

fn probe_func(bus: u8, dev: u8, func: u8, id: u32) -> Option<BootI6300Esb> {
    if id != I6300ESB_PCI_ID {
        return None;
    }
    let bar0 = pci_read32(bus, dev, func, 0x10);
    let mmio_base = i6300esb_bar0_mmio_base(bar0)?;
    Some(BootI6300Esb {
        bus,
        dev,
        func,
        mmio_base,
    })
}

fn discover_i6300esb() -> Option<BootI6300Esb> {
    let bus = 0u8;
    for dev in 0u8..32 {
        let id0 = pci_read32(bus, dev, 0, 0x00);
        if (id0 & 0xFFFF) == 0xFFFF {
            continue;
        }
        if let Some(found) = probe_func(bus, dev, 0, id0) {
            return Some(found);
        }
        let hdr = ((pci_read32(bus, dev, 0, 0x0C) >> 16) & 0xFF) as u8;
        if hdr == 0xFF || (hdr & 0x80) == 0 {
            continue;
        }
        for func in 1u8..8 {
            let id = pci_read32(bus, dev, func, 0x00);
            if let Some(found) = probe_func(bus, dev, func, id) {
                return Some(found);
            }
        }
    }
    None
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct RsdpV1 {
    signature: [u8; 8],
    checksum: u8,
    oem_id: [u8; 6],
    revision: u8,
    rsdt_addr: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct RsdpV2 {
    v1: RsdpV1,
    length: u32,
    xsdt_addr: u64,
    extended_checksum: u8,
    reserved: [u8; 3],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct SdtHeader {
    signature: [u8; 4],
    length: u32,
    revision: u8,
    checksum: u8,
    oem_id: [u8; 6],
    oem_table_id: [u8; 8],
    oem_revision: u32,
    creator_id: u32,
    creator_revision: u32,
}

fn acpi_checksum_ok(phys: u64, len: usize) -> bool {
    if phys == 0 || len == 0 {
        return false;
    }
    let slice = unsafe { core::slice::from_raw_parts(phys as *const u8, len) };
    slice.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

fn try_parse_wdat_at(phys: u64) -> Option<WdatTable> {
    if phys < 0x1000 {
        return None;
    }
    let hdr = unsafe { read_unaligned(phys as *const SdtHeader) };
    if hdr.signature != WDAT_SIGNATURE {
        return None;
    }
    let len = hdr.length as usize;
    if !(WDAT_HEADER_SIZE..=16384).contains(&len) {
        return None;
    }
    let bytes = unsafe { core::slice::from_raw_parts(phys as *const u8, len) };
    WdatTable::parse(bytes)
}

fn discover_acpi_wdat(acpi_rsdp: u64) -> Option<WdatTable> {
    if acpi_rsdp < 0x1000 {
        return None;
    }
    let rsdp1 = unsafe { read_unaligned(acpi_rsdp as *const RsdpV1) };
    if &rsdp1.signature != b"RSD PTR " || !acpi_checksum_ok(acpi_rsdp, 20) {
        return None;
    }
    let hdr_size = core::mem::size_of::<SdtHeader>();

    if rsdp1.revision >= 2 && acpi_checksum_ok(acpi_rsdp, 36) {
        let rsdp2 = unsafe { read_unaligned(acpi_rsdp as *const RsdpV2) };
        let xsdt = rsdp2.xsdt_addr;
        if xsdt >= 0x1000 {
            let hdr = unsafe { read_unaligned(xsdt as *const SdtHeader) };
            let len = hdr.length as usize;
            if &hdr.signature == b"XSDT"
                && len > hdr_size
                && len <= 65536
                && acpi_checksum_ok(xsdt, len)
            {
                let count = ((len - hdr_size) / 8).min(128);
                let entries_ptr = (xsdt as usize + hdr_size) as *const u64;
                for i in 0..count {
                    let addr = unsafe { read_unaligned(entries_ptr.add(i)) };
                    if let Some(table) = try_parse_wdat_at(addr) {
                        return Some(table);
                    }
                }
            }
        }
    }

    let rsdt = rsdp1.rsdt_addr as u64;
    if rsdt >= 0x1000 {
        let hdr = unsafe { read_unaligned(rsdt as *const SdtHeader) };
        let len = hdr.length as usize;
        if &hdr.signature == b"RSDT"
            && len > hdr_size
            && len <= 65536
            && acpi_checksum_ok(rsdt, len)
        {
            let count = ((len - hdr_size) / 4).min(128);
            let entries_ptr = (rsdt as usize + hdr_size) as *const u32;
            for i in 0..count {
                let addr = unsafe { read_unaligned(entries_ptr.add(i)) } as u64;
                if let Some(table) = try_parse_wdat_at(addr) {
                    return Some(table);
                }
            }
        }
    }

    None
}

/// Discovers a supported hardware watchdog (`i6300esb` on PCI bus 0, else firmware ACPI `WDAT`).
pub fn discover(acpi_rsdp: u64) -> Option<BootWatchdog> {
    if let Some(esb) = discover_i6300esb() {
        return Some(BootWatchdog::I6300Esb(esb));
    }
    discover_acpi_wdat(acpi_rsdp).map(BootWatchdog::AcpiWdat)
}

pub fn probe(wdt: &mut BootWatchdog) -> Result<BootWatchdogProbe, WatchdogError> {
    match wdt {
        BootWatchdog::I6300Esb(esb) => probe_i6300esb(esb).map(|p| BootWatchdogProbe {
            fired_prev: p.fired_prev,
        }),
        BootWatchdog::AcpiWdat(table) => {
            probe_wdat(table, &mut BootWdatIo).map(|p| BootWatchdogProbe {
                fired_prev: p.fired_prev,
            })
        }
    }
}

pub fn arm(wdt: &mut BootWatchdog, timeout_secs: u32) -> Result<(), WatchdogError> {
    match wdt {
        BootWatchdog::I6300Esb(esb) => arm_i6300esb(esb, timeout_secs).map(|_| ()),
        BootWatchdog::AcpiWdat(table) => arm_wdat(table, &mut BootWdatIo, timeout_secs).map(|_| ()),
    }
}
