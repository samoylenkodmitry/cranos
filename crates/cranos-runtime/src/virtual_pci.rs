//! Minimal Q35 PCIe Bus-0 configuration space (`0xCF8`/`0xCFC` + ECAM `0xE000_0000`) for
//! OVMF UEFI and Windows 11 AMD SVM guests:
//! - `00:00.0`: Intel Q35 Host Bridge (`8086:29C0`, `PCIEXBAR = 0xE000_0001`)
//! - `00:02.0`: Bochs VBE / GOP Display (`1234:1111`, BAR0 = 16 MiB FB, BAR2 = 4 KiB VBE MMIO)
//! - `00:03.0`: CranOS Virtual NVMe Controller (`1B36:0010`, class `01:08:02`, 64-bit BAR0 = 16 KiB
//!   MMIO, 64-bit single-vector MSI capability with Per-Vector Masking, legacy INTA -> GSI 11)
//! - `00:04.0`: CranOS Virtual xHCI USB Controller (`1B36:000D`, class `0C:03:30`, 64-bit BAR0 =
//!   16 KiB MMIO, 64-bit single-vector MSI capability with Per-Vector Masking, legacy INTA -> GSI 10)
//! - `00:05.0`: Intel 82540EM Gigabit Ethernet (`8086:100E`, Rev `03`, Subsys `8086:001E`,
//!   32-bit BAR0 = 128 KiB MMIO, BAR1 = Flash/empty, BAR2 = 8-byte I/O, legacy INTA -> GSI 16)
//! - `00:1F.0`: ICH9 LPC Bridge (`8086:2918`, `PMBASE = 0x0601`, `ACPI_CNTL = 0x80`).

use alloc::vec::Vec;

use crate::guest_acpi::{ACPI_ECAM_BASE, ACPI_PM1A_EVT_PORT};
use crate::win_snapshot::bin::{BinReader, BinWriter};
use crate::virtual_e1000::{
    E1000_DEVICE_ID, E1000_REVISION_ID, E1000_SUBSYS_DEVICE_ID, E1000_SUBSYS_VENDOR_ID,
    E1000_VENDOR_ID, VIRTUAL_E1000_BAR0_GPA, VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_GSI,
    VIRTUAL_E1000_IO_BAR, VIRTUAL_E1000_IO_SIZE,
};
use crate::virtual_nvme::{
    NvmeBackend, NvmeGuestMem, VIRTUAL_NVME_BAR0_GPA, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme,
};
use crate::virtual_xhci::{VIRTUAL_XHCI_BAR0_GPA, VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use crate::win_platform::{BOCHS_FB_GPA, BOCHS_FB_SIZE};

pub const BOCHS_MMIO_GPA: u64 = 0xC100_0000;
pub const BOCHS_MMIO_SIZE: u64 = 0x1000;

/// PCI Command register bit 0 (I/O Space Enable).
pub const PCI_CMD_IO_ENABLE: u16 = 0x0001;
/// PCI Command register bit 1 (Memory Space Enable).
pub const PCI_CMD_MEM_ENABLE: u16 = 0x0002;
/// PCI Command register bit 2 (Bus Master Enable).
pub const PCI_CMD_BUS_MASTER: u16 = 0x0004;
/// PCI Command register bit 10 (Legacy INTx Disable).
pub const PCI_CMD_INTX_DISABLE: u16 = 0x0400;
/// PCI Status register bit 4 (Capabilities List present).
pub const PCI_STATUS_CAP_LIST: u16 = 0x0010;

/// Offset of the 64-bit Per-Vector-Masking MSI capability inside `00:03.0` config space.
pub const NVME_MSI_CAP_OFF: usize = 0x40;
/// PCI Capability ID for Message Signaled Interrupts (MSI).
pub const PCI_CAP_ID_MSI: u8 = 0x05;
/// MSI Message Control read-only capability bits: 64-bit address (bit 7) + Per-Vector Masking (bit 8).
const MSI_CTRL_RO_BITS: u16 = (1 << 7) | (1 << 8);
/// MSI Message Control writable mask: MSI Enable (bit 0). MMC=0 (1 vector), so MME stays 0.
const MSI_CTRL_RW_MASK: u16 = 0x0001;

/// Edge-triggered x86 LAPIC MSI message decoded from `00:03.0`'s MSI capability registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiDelivery {
    pub vector: u8,
    pub dest_apic_id: u8,
    pub dest_logical: bool,
    pub delivery_mode: u8,
}

/// Result of recomputing `00:03.0` NVMe interrupt routing across MSI and legacy INTx.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeIrqUpdate {
    /// Target logical line level for IOAPIC GSI 11 (`VirtualIoapic::set_irq(11, ioapic_level)`).
    pub ioapic_level: bool,
    /// Optional single MSI message to inject into LAPIC on this transition.
    pub msi: Option<MsiDelivery>,
}

/// Snapshot of `00:03.0` NVMe PCI interrupt & BAR decode configuration for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmePciState {
    pub command: u16,
    pub bar0: u64,
    pub bar0_enabled: bool,
    pub msi_enabled: bool,
    pub msi_masked: bool,
    pub msi_pending: bool,
    pub msi_addr: u64,
    pub msi_data: u16,
    pub intx_disabled: bool,
}

#[derive(Clone, Copy, Debug)]
enum BarKind {
    Empty,
    Io {
        addr: u32,
        size: u32,
        sizing: bool,
    },
    Mem32 {
        addr: u32,
        size: u32,
        flags: u32,
        sizing: bool,
    },
    Mem64Lo {
        addr_lo: u32,
        size: u64,
        flags: u32,
        sizing: bool,
    },
    Mem64Hi {
        addr_hi: u32,
        size: u64,
        sizing: bool,
    },
}

impl BarKind {
    const fn empty() -> Self {
        Self::Empty
    }

    const fn io(addr: u32, size: u32) -> Self {
        Self::Io {
            addr: addr & !(size - 1),
            size,
            sizing: false,
        }
    }

    const fn mem32(addr: u32, size: u32, prefetch: bool) -> Self {
        Self::Mem32 {
            addr: addr & !(size - 1),
            size,
            flags: if prefetch { 0x08 } else { 0x00 },
            sizing: false,
        }
    }

    const fn mem64_pair(addr: u64, size: u64, prefetch: bool) -> (Self, Self) {
        let mask = !(size - 1);
        let aligned = addr & mask;
        let flags = 0x04 | if prefetch { 0x08 } else { 0x00 };
        (
            Self::Mem64Lo {
                addr_lo: aligned as u32,
                size,
                flags,
                sizing: false,
            },
            Self::Mem64Hi {
                addr_hi: (aligned >> 32) as u32,
                size,
                sizing: false,
            },
        )
    }

    fn read(&self) -> u32 {
        match *self {
            Self::Empty => 0,
            Self::Io { addr, size, .. } => (addr & !(size - 1)) | 0x01,
            Self::Mem32 {
                addr, size, flags, ..
            } => (addr & !(size - 1)) | flags,
            Self::Mem64Lo {
                addr_lo,
                size,
                flags,
                ..
            } => (addr_lo & (!(size - 1)) as u32) | flags,
            Self::Mem64Hi { addr_hi, size, .. } => addr_hi & ((!(size - 1)) >> 32) as u32,
        }
    }

    fn write(&mut self, val: u32) {
        match self {
            Self::Empty => {}
            Self::Io { addr, size, sizing } => {
                let mask = !(*size - 1);
                *addr = val & mask;
                *sizing = val == 0xFFFF_FFFF;
            }
            Self::Mem32 {
                addr, size, sizing, ..
            } => {
                let mask = !(*size - 1);
                *addr = val & mask;
                *sizing = val == 0xFFFF_FFFF;
            }
            Self::Mem64Lo {
                addr_lo,
                size,
                sizing,
                ..
            } => {
                let mask = (!(*size - 1)) as u32;
                *addr_lo = val & mask;
                *sizing = val == 0xFFFF_FFFF;
            }
            Self::Mem64Hi {
                addr_hi,
                size,
                sizing,
            } => {
                let hi_mask = ((!(*size - 1)) >> 32) as u32;
                *addr_hi = val & hi_mask;
                *sizing = val == 0xFFFF_FFFF;
            }
        }
    }

    const fn is_sizing(&self) -> bool {
        matches!(
            *self,
            Self::Io { sizing: true, .. }
                | Self::Mem32 { sizing: true, .. }
                | Self::Mem64Lo { sizing: true, .. }
                | Self::Mem64Hi { sizing: true, .. }
        )
    }

    const fn raw_addr32(&self) -> u32 {
        match *self {
            Self::Io { addr, .. } => addr,
            Self::Mem32 { addr, .. } => addr,
            Self::Mem64Lo { addr_lo, .. } => addr_lo,
            Self::Mem64Hi { addr_hi, .. } => addr_hi,
            Self::Empty => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PciIrqLatch {
    msi_pending: bool,
    last_msi_enabled: bool,
    last_logical_asserted: bool,
}

#[derive(Clone, Debug)]
struct PciDevice {
    dev: u8,
    func: u8,
    has_msi: bool,
    has_sbrn: bool,
    cfg: [u8; 256],
    bars: [BarKind; 6],
}

impl PciDevice {
    fn new(dev: u8, func: u8, vendor: u16, device: u16, class: u8, subclass: u8, progif: u8) -> Self {
        let mut cfg = [0u8; 256];
        cfg[0..2].copy_from_slice(&vendor.to_le_bytes());
        cfg[2..4].copy_from_slice(&device.to_le_bytes());
        cfg[4..6].copy_from_slice(&0x0007u16.to_le_bytes()); // IO + MEM + BusMaster
        cfg[9] = progif;
        cfg[10] = subclass;
        cfg[11] = class;
        Self {
            dev,
            func,
            has_msi: false,
            has_sbrn: false,
            cfg,
            bars: [BarKind::empty(); 6],
        }
    }

    fn command(&self) -> u16 {
        u16::from_le_bytes([self.cfg[4], self.cfg[5]])
    }

    fn io_enabled(&self) -> bool {
        (self.command() & PCI_CMD_IO_ENABLE) != 0
    }

    fn mem_enabled(&self) -> bool {
        (self.command() & PCI_CMD_MEM_ENABLE) != 0
    }

    fn read32(&self, off: u16) -> u32 {
        let off = (off & !3) as usize;
        if off >= 256 {
            return 0;
        }
        if (0x10..0x28).contains(&off) {
            return self.bars[(off - 0x10) / 4].read();
        }
        u32::from_le_bytes([
            self.cfg[off],
            self.cfg[off + 1],
            self.cfg[off + 2],
            self.cfg[off + 3],
        ])
    }

    fn write_byte(&mut self, off: usize, val: u8) {
        if off >= 256 {
            return;
        }
        match off {
            // Read-only standard header fields: VID/DID, Status, Class/Rev, HeaderType,
            // Subsystem VID/DID, CapPtr, Interrupt Pin.
            0x00..=0x03 | 0x06..=0x0B | 0x0E | 0x2C..=0x37 | 0x3D..=0x3F => {}
            // PCI Command register: IO (bit 0), MEM (bit 1), BusMaster (bit 2), INTx Disable (bit 10).
            0x04 => self.cfg[0x04] = val & 0x07,
            0x05 => self.cfg[0x05] = val & 0x04,
            // 64-bit Per-Vector-Masking MSI capability on `00:03.0` (`0x40..0x58`).
            0x40..=0x57 if self.has_msi => {
                let rel = off - NVME_MSI_CAP_OFF;
                match rel {
                    // Cap ID (`0x05`) & Next Ptr (`0x00`): strictly read-only!
                    0x00 | 0x01 => {}
                    // Message Control low byte: bit 0 (MSI Enable) R/W; bit 7 (64-bit) RO; MME=0 RO.
                    0x02 => {
                        let ro = (MSI_CTRL_RO_BITS & 0xFF) as u8;
                        let rw = (MSI_CTRL_RW_MASK & 0xFF) as u8;
                        self.cfg[off] = ro | (val & rw);
                    }
                    // Message Control high byte: bit 0 (PVM capable) strictly read-only!
                    0x03 => {
                        self.cfg[off] = (MSI_CTRL_RO_BITS >> 8) as u8;
                    }
                    // Message Address Low byte 0: bits [1:0] hardwired 0 per PCI spec.
                    0x04 => self.cfg[off] = val & !0x03,
                    // Message Address Low bytes 1..3 + High bytes 0..3 + Message Data (2 bytes).
                    0x05..=0x0D => self.cfg[off] = val,
                    // Reserved upper 16 bits of Message Data dword: read-only 0.
                    0x0E | 0x0F => {}
                    // Mask Bits (32-bit): bit 0 (vector 0 mask) R/W; bits 31:1 RO 0.
                    0x10 => self.cfg[off] = val & 0x01,
                    0x11..=0x13 => {}
                    // Pending Bits (32-bit): strictly read-only hardware state.
                    0x14..=0x17 => {}
                    _ => {}
                }
            }
            // xHCI Serial Bus Release Number (SBRN at 0x60): read-only per xHCI §5.2.3.
            0x60 if self.has_sbrn => {}
            _ => {
                self.cfg[off] = val;
            }
        }
    }

    fn write_masked(&mut self, reg: u16, width: u8, val: u32) {
        let aligned = (reg & !3) as usize;
        if aligned >= 256 {
            return;
        }
        if (0x10..0x28).contains(&aligned) {
            let bar_idx = (aligned - 0x10) / 4;
            if width == 4 && (reg & 3) == 0 {
                self.bars[bar_idx].write(val);
            } else {
                let cur = self.bars[bar_idx].read();
                let shift = ((reg & 3) as u32) * 8;
                let mask = match width {
                    1 => 0xFFu32 << shift,
                    2 => 0xFFFFu32 << shift,
                    _ => 0xFFFF_FFFF,
                };
                self.bars[bar_idx].write((cur & !mask) | ((val << shift) & mask));
            }
            return;
        }
        let n = usize::from(width.clamp(1, 4));
        let start = reg as usize;
        for i in 0..n {
            if start + i < 256 {
                let b = ((val >> (i * 8)) & 0xFF) as u8;
                self.write_byte(start + i, b);
            }
        }
    }
}

const IDX_MCH: usize = 0;
const IDX_VGA: usize = 1;
const IDX_NVME: usize = 2;
const IDX_XHCI: usize = 3;
const IDX_E1000: usize = 4;
const IDX_LPC: usize = 5;

#[derive(Clone, Debug)]
pub struct VirtualPciBus {
    cf8: u32,
    devices: [PciDevice; 6],
    nvme_irq: PciIrqLatch,
    xhci_irq: PciIrqLatch,
}

impl VirtualPciBus {
    fn configure_msi_cap(dev: &mut PciDevice, irq_line: u8) {
        dev.has_msi = true;
        dev.cfg[0x06..0x08].copy_from_slice(&PCI_STATUS_CAP_LIST.to_le_bytes());
        dev.cfg[0x2C..0x2E].copy_from_slice(&0x1AF4u16.to_le_bytes());
        dev.cfg[0x2E..0x30].copy_from_slice(&0x1100u16.to_le_bytes());
        dev.cfg[0x34] = NVME_MSI_CAP_OFF as u8;
        dev.cfg[0x3C] = irq_line; // Interrupt Line
        dev.cfg[0x3D] = 1; // Interrupt Pin A
        dev.cfg[NVME_MSI_CAP_OFF] = PCI_CAP_ID_MSI;
        dev.cfg[NVME_MSI_CAP_OFF + 1] = 0x00; // End of capability list
        dev.cfg[NVME_MSI_CAP_OFF + 2..NVME_MSI_CAP_OFF + 4]
            .copy_from_slice(&MSI_CTRL_RO_BITS.to_le_bytes());
    }

    pub fn new() -> Self {
        // 00:00.0 Q35 Host Bridge
        let mut mch = PciDevice::new(0, 0, 0x8086, 0x29C0, 0x06, 0x00, 0x00);
        // PCIEXBAR @ 0x60 = 0xE000_0001 (Enable=1, 256 MiB ECAM)
        mch.cfg[0x60..0x64].copy_from_slice(&((ACPI_ECAM_BASE as u32) | 1).to_le_bytes());

        // 00:02.0 Bochs VBE Display (QemuVideoDxe + Windows BasicDisplay); Interrupt Pin = 0.
        let mut vga = PciDevice::new(2, 0, 0x1234, 0x1111, 0x03, 0x00, 0x00);
        vga.cfg[0x2C..0x2E].copy_from_slice(&0x1AF4u16.to_le_bytes());
        vga.cfg[0x2E..0x30].copy_from_slice(&0x1100u16.to_le_bytes());
        vga.bars[0] = BarKind::mem32(BOCHS_FB_GPA as u32, BOCHS_FB_SIZE as u32, true);
        vga.bars[2] = BarKind::mem32(BOCHS_MMIO_GPA as u32, BOCHS_MMIO_SIZE as u32, false);

        // 00:03.0 CranOS Virtual NVMe Controller (NvmExpressDxe + Windows stornvme.sys):
        // - 64-bit BAR0/BAR1 (16 KiB non-prefetchable MMIO)
        // - Single-vector 64-bit MSI capability with Per-Vector Masking at 0x40..0x58
        // - Legacy INTA (Interrupt Pin = 1, Interrupt Line = 11) routed via ACPI `_PRT` -> GSI 11.
        let mut nvme = PciDevice::new(3, 0, 0x1B36, 0x0010, 0x01, 0x08, 0x02);
        Self::configure_msi_cap(&mut nvme, 11);
        let (b0, b1) = BarKind::mem64_pair(VIRTUAL_NVME_BAR0_GPA, VIRTUAL_NVME_BAR0_SIZE, false);
        nvme.bars[0] = b0;
        nvme.bars[1] = b1;

        // 00:04.0 CranOS Virtual xHCI USB 3.0 Controller (Windows inbox `usbxhci.sys`):
        // - 64-bit BAR0/BAR1 (16 KiB non-prefetchable MMIO)
        // - SBRN = 0x30 (USB 3.0) at 0x60, FLADJ = 0x20 at 0x61
        // - Single-vector 64-bit MSI capability with Per-Vector Masking at 0x40..0x58
        // - Legacy INTA (Interrupt Pin = 1, Interrupt Line = 10) routed via ACPI `_PRT` -> GSI 10.
        let mut xhci = PciDevice::new(4, 0, 0x1B36, 0x000D, 0x0C, 0x03, 0x30);
        xhci.has_sbrn = true;
        xhci.cfg[0x08] = 0x01; // Revision ID 1
        xhci.cfg[0x60] = 0x30; // SBRN = USB 3.0
        xhci.cfg[0x61] = 0x20; // FLADJ default
        Self::configure_msi_cap(&mut xhci, 10);
        let (xb0, xb1) = BarKind::mem64_pair(VIRTUAL_XHCI_BAR0_GPA, VIRTUAL_XHCI_BAR0_SIZE, false);
        xhci.bars[0] = xb0;
        xhci.bars[1] = xb1;

        // 00:05.0 Intel 82540EM Gigabit Ethernet (Windows inbox `E1G6032E.sys`):
        // - Intel 8254x SDM Table 4-2 32-bit BAR layout (`BAR32=1` in EEPROM):
        //   BAR0 = 128 KiB 32-bit MMIO, BAR1 = Flash (empty), BAR2 = 8-byte I/O (`0xFFFF_FFF9`)
        // - Legacy INTA (Interrupt Pin = 1, Interrupt Line = 16) routed via ACPI `_PRT` -> GSI 16.
        let mut e1000 = PciDevice::new(5, 0, E1000_VENDOR_ID, E1000_DEVICE_ID, 0x02, 0x00, 0x00);
        e1000.cfg[0x08] = E1000_REVISION_ID;
        e1000.cfg[0x2C..0x2E].copy_from_slice(&E1000_SUBSYS_VENDOR_ID.to_le_bytes());
        e1000.cfg[0x2E..0x30].copy_from_slice(&E1000_SUBSYS_DEVICE_ID.to_le_bytes());
        e1000.cfg[0x3C] = VIRTUAL_E1000_GSI;
        e1000.cfg[0x3D] = 1; // Interrupt Pin A
        e1000.bars[0] = BarKind::mem32(
            VIRTUAL_E1000_BAR0_GPA as u32,
            VIRTUAL_E1000_BAR0_SIZE as u32,
            false,
        );
        e1000.bars[1] = BarKind::empty();
        e1000.bars[2] = BarKind::io(
            u32::from(VIRTUAL_E1000_IO_BAR),
            u32::from(VIRTUAL_E1000_IO_SIZE),
        );

        // 00:1F.0 ICH9 LPC Bridge
        let mut lpc = PciDevice::new(0x1F, 0, 0x8086, 0x2918, 0x06, 0x01, 0x00);
        lpc.cfg[0x0E] = 0x80; // Multi-function
        lpc.cfg[0x40..0x44].copy_from_slice(&((ACPI_PM1A_EVT_PORT as u32) | 1).to_le_bytes());
        lpc.cfg[0x44] = 0x80; // ACPI_CNTL EN=1

        Self {
            cf8: 0,
            devices: [mch, vga, nvme, xhci, e1000, lpc],
            nvme_irq: PciIrqLatch::default(),
            xhci_irq: PciIrqLatch::default(),
        }
    }

    /// Leaves the slot of the network card empty, before the guest starts. No guest can name the
    /// device 255, because a device number has 5 bits.
    pub fn remove_network_card(&mut self) {
        let slot = &mut self.devices[IDX_E1000];
        slot.dev = 0xFF;
        slot.cfg = [0; 256];
        slot.bars = [BarKind::empty(); 6];
    }

    pub fn has_network_card(&self) -> bool {
        self.devices[IDX_E1000].dev != 0xFF
    }

    pub fn write_cf8(&mut self, val: u32) {
        self.cf8 = val;
    }

    pub fn read_cf8(&self) -> u32 {
        self.cf8
    }

    fn decode_cf8(&self) -> Option<(u8, u8, u8, u16)> {
        if (self.cf8 & 0x8000_0000) == 0 {
            return None;
        }
        let bus = ((self.cf8 >> 16) & 0xFF) as u8;
        let dev = ((self.cf8 >> 11) & 0x1F) as u8;
        let func = ((self.cf8 >> 8) & 0x07) as u8;
        let reg = (self.cf8 & 0xFC) as u16;
        Some((bus, dev, func, reg))
    }

    pub fn read_cfg(&self, bus: u8, dev: u8, func: u8, reg: u16, width: u8) -> u32 {
        if bus != 0 || reg >= 256 {
            return match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            };
        }
        let Some(d) = self.devices.iter().find(|d| d.dev == dev && d.func == func) else {
            return match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            };
        };
        let aligned = d.read32(reg & !3);
        let shift = ((reg & 3) as u32) * 8;
        match width {
            1 => (aligned >> shift) & 0xFF,
            2 => (aligned >> shift) & 0xFFFF,
            _ => aligned,
        }
    }

    pub fn write_cfg(&mut self, bus: u8, dev: u8, func: u8, reg: u16, width: u8, val: u32) {
        if bus != 0 || reg >= 256 {
            return;
        }
        let Some(d) = self.devices.iter_mut().find(|d| d.dev == dev && d.func == func) else {
            return;
        };
        d.write_masked(reg, width, val);
    }

    pub fn read_cfc(&self, port_off: u16, width: u8) -> u32 {
        let Some((bus, dev, func, reg)) = self.decode_cf8() else {
            return 0xFFFF_FFFF;
        };
        self.read_cfg(bus, dev, func, reg + port_off, width)
    }

    pub fn write_cfc(&mut self, port_off: u16, width: u8, val: u32) {
        let Some((bus, dev, func, reg)) = self.decode_cf8() else {
            return;
        };
        self.write_cfg(bus, dev, func, reg + port_off, width, val);
    }

    pub fn read_ecam(&self, offset: u64, width: u8) -> u32 {
        let bus = ((offset >> 20) & 0xFF) as u8;
        let dev = ((offset >> 15) & 0x1F) as u8;
        let func = ((offset >> 12) & 0x07) as u8;
        let reg = (offset & 0xFFF) as u16;
        self.read_cfg(bus, dev, func, reg, width)
    }

    pub fn write_ecam(&mut self, offset: u64, width: u8, val: u32) {
        let bus = ((offset >> 20) & 0xFF) as u8;
        let dev = ((offset >> 15) & 0x1F) as u8;
        let func = ((offset >> 12) & 0x07) as u8;
        let reg = (offset & 0xFFF) as u16;
        self.write_cfg(bus, dev, func, reg, width, val);
    }

    /// Current guest-programmed Q35 `PCIEXBAR` ECAM window `(base_gpa, size_bytes)` from `00:00.0`
    /// offset `0x60..0x68` (returns `None` if ECAM decode bit 0 is clear).
    pub fn pciexbar(&self) -> Option<(u64, u64)> {
        let lo = self.devices[IDX_MCH].read32(0x60);
        let hi = self.devices[IDX_MCH].read32(0x64);
        if (lo & 1) == 0 {
            return None;
        }
        let size = match (lo >> 1) & 3 {
            0 => 256u64 << 20, // 256 MiB
            1 => 128u64 << 20, // 128 MiB
            2 => 64u64 << 20,  // 64 MiB
            _ => 256u64 << 20,
        };
        let mask = !(size - 1);
        let base = ((u64::from(hi) << 32) | u64::from(lo)) & mask;
        (base != 0).then_some((base, size))
    }

    /// Current guest-programmed ICH9 `PMBASE` I/O base port from `00:1F.0` offset `0x40`.
    pub fn pmbase(&self) -> u16 {
        let raw = (self.devices[IDX_LPC].read32(0x40) & 0xFF80) as u16;
        if raw != 0 { raw } else { ACPI_PM1A_EVT_PORT }
    }

    /// Active Bochs linear framebuffer BAR0 address (`0` while MEM decode is disabled or sizing).
    pub fn bochs_fb_bar(&self) -> u64 {
        let dev = &self.devices[IDX_VGA];
        if !dev.mem_enabled() || dev.bars[0].is_sizing() {
            return 0;
        }
        u64::from(dev.bars[0].raw_addr32())
    }

    /// Active Bochs MMIO DISPI BAR2 address (`0` while MEM decode is disabled or sizing).
    pub fn bochs_mmio_bar(&self) -> u64 {
        let dev = &self.devices[IDX_VGA];
        if !dev.mem_enabled() || dev.bars[2].is_sizing() {
            return 0;
        }
        u64::from(dev.bars[2].raw_addr32())
    }

    fn dev_bar64_raw(&self, idx: usize) -> u64 {
        let dev = &self.devices[idx];
        let lo = u64::from(dev.bars[0].raw_addr32());
        let hi = u64::from(dev.bars[1].raw_addr32());
        (hi << 32) | lo
    }

    fn dev_bar64_active(&self, idx: usize) -> u64 {
        let dev = &self.devices[idx];
        if !dev.mem_enabled() || dev.bars[0].is_sizing() || dev.bars[1].is_sizing() {
            return 0;
        }
        self.dev_bar64_raw(idx)
    }

    fn dev_pci_state(&self, idx: usize, latch: PciIrqLatch) -> NvmePciState {
        let dev = &self.devices[idx];
        let cmd = dev.command();
        let ctrl = u16::from_le_bytes([
            dev.cfg[NVME_MSI_CAP_OFF + 2],
            dev.cfg[NVME_MSI_CAP_OFF + 3],
        ]);
        let addr_lo = u32::from_le_bytes(
            dev.cfg[NVME_MSI_CAP_OFF + 4..NVME_MSI_CAP_OFF + 8]
                .try_into()
                .unwrap(),
        );
        let addr_hi = u32::from_le_bytes(
            dev.cfg[NVME_MSI_CAP_OFF + 8..NVME_MSI_CAP_OFF + 12]
                .try_into()
                .unwrap(),
        );
        let data = u16::from_le_bytes([
            dev.cfg[NVME_MSI_CAP_OFF + 12],
            dev.cfg[NVME_MSI_CAP_OFF + 13],
        ]);
        let mask = dev.cfg[NVME_MSI_CAP_OFF + 16] & 1;
        NvmePciState {
            command: cmd,
            bar0: self.dev_bar64_raw(idx),
            bar0_enabled: self.dev_bar64_active(idx) != 0,
            msi_enabled: (ctrl & 1) != 0,
            msi_masked: mask != 0,
            msi_pending: latch.msi_pending,
            msi_addr: (u64::from(addr_hi) << 32) | u64::from(addr_lo),
            msi_data: data,
            intx_disabled: (cmd & PCI_CMD_INTX_DISABLE) != 0,
        }
    }

    fn decode_msi(st: &NvmePciState) -> Option<MsiDelivery> {
        if !st.msi_enabled {
            return None;
        }
        let addr_hi = (st.msi_addr >> 32) as u32;
        let addr_lo = st.msi_addr as u32;
        // Standard x86 LAPIC MSI destination aperture: `0xFEE0_0000..0xFEF0_0000`.
        if addr_hi != 0 || (addr_lo & 0xFFF0_0000) != 0xFEE0_0000 {
            return None;
        }
        let vector = (st.msi_data & 0xFF) as u8;
        let delivery_mode = ((st.msi_data >> 8) & 0x07) as u8;
        // Only Fixed (0b000) and Lowest Priority (0b001) deliver a normal LAPIC IRR vector.
        if vector < 0x10 || delivery_mode > 1 {
            return None;
        }
        Some(MsiDelivery {
            vector,
            dest_apic_id: ((addr_lo >> 12) & 0xFF) as u8,
            dest_logical: (addr_lo & (1 << 2)) != 0,
            delivery_mode,
        })
    }

    fn recompute_dev_irq(
        dev: &mut PciDevice,
        latch: &mut PciIrqLatch,
        st: NvmePciState,
        logical_asserted: bool,
        new_event: bool,
    ) -> NvmeIrqUpdate {
        let msi_en = st.msi_enabled;
        let msi_masked = st.msi_masked;
        let switched_to_msi = msi_en && !latch.last_msi_enabled;
        let rising_edge = logical_asserted && !latch.last_logical_asserted;

        let update = if msi_en {
            let mut msi = None;
            if !logical_asserted {
                latch.msi_pending = false;
            } else {
                let trigger = rising_edge || switched_to_msi || new_event;
                if msi_masked {
                    if trigger {
                        latch.msi_pending = true;
                    }
                } else if trigger || latch.msi_pending {
                    latch.msi_pending = false;
                    msi = Self::decode_msi(&st);
                }
            }
            dev.cfg[NVME_MSI_CAP_OFF + 20] = u8::from(latch.msi_pending);
            // PCI 3.0 §6.2.3: Status bit 3 (Interrupt Status) is clear while MSI is active.
            dev.cfg[0x06] &= !0x08;
            NvmeIrqUpdate {
                ioapic_level: false,
                msi,
            }
        } else {
            latch.msi_pending = false;
            dev.cfg[NVME_MSI_CAP_OFF + 20] = 0;
            // PCI 3.0 §6.2.3: Status bit 3 reflects internal INTx# state prior to INTX_DISABLE.
            dev.cfg[0x06] = (dev.cfg[0x06] & !0x08) | if logical_asserted { 0x08 } else { 0 };
            NvmeIrqUpdate {
                ioapic_level: logical_asserted && !st.intx_disabled,
                msi: None,
            }
        };

        latch.last_msi_enabled = msi_en;
        latch.last_logical_asserted = logical_asserted;
        update
    }

    /// Raw programmed 64-bit Virtual NVMe BAR0 address (even while MEM decode is disabled).
    pub fn nvme_bar_raw(&self) -> u64 {
        self.dev_bar64_raw(IDX_NVME)
    }

    /// Active 64-bit Virtual NVMe BAR0 MMIO address (`0` while `PCI_COMMAND.MEM_ENABLE == 0`
    /// or while either 32-bit half is in BAR sizing mode).
    pub fn nvme_bar(&self) -> u64 {
        self.dev_bar64_active(IDX_NVME)
    }

    /// Diagnostic snapshot of `00:03.0` NVMe BAR0, PCI Command, and MSI registers.
    pub fn nvme_pci_state(&self) -> NvmePciState {
        self.dev_pci_state(IDX_NVME, self.nvme_irq)
    }

    /// Raw programmed 64-bit Virtual xHCI BAR0 address (even while MEM decode is disabled).
    pub fn xhci_bar_raw(&self) -> u64 {
        self.dev_bar64_raw(IDX_XHCI)
    }

    /// Active 64-bit Virtual xHCI BAR0 MMIO address (`0` while `PCI_COMMAND.MEM_ENABLE == 0`
    /// or while either 32-bit half is in BAR sizing mode).
    pub fn xhci_bar(&self) -> u64 {
        self.dev_bar64_active(IDX_XHCI)
    }

    /// Diagnostic snapshot of `00:04.0` xHCI BAR0, PCI Command, and MSI registers.
    pub fn xhci_pci_state(&self) -> NvmePciState {
        self.dev_pci_state(IDX_XHCI, self.xhci_irq)
    }

    /// Raw programmed 32-bit `00:05.0` Intel 82540EM MMIO BAR0 address.
    pub fn e1000_bar_raw(&self) -> u64 {
        u64::from(self.devices[IDX_E1000].bars[0].raw_addr32())
    }

    /// Active 32-bit `00:05.0` Intel 82540EM MMIO BAR0 address (`0` while `MEM_ENABLE == 0`
    /// or while BAR0 is in sizing mode).
    pub fn e1000_bar(&self) -> u64 {
        let dev = &self.devices[IDX_E1000];
        if !dev.mem_enabled() || dev.bars[0].is_sizing() {
            return 0;
        }
        u64::from(dev.bars[0].raw_addr32())
    }

    /// Raw programmed `00:05.0` Intel 82540EM BAR2 I/O base address.
    pub fn e1000_io_bar_raw(&self) -> u32 {
        self.devices[IDX_E1000].bars[2].raw_addr32()
    }

    /// Active `00:05.0` Intel 82540EM BAR2 I/O port base (`0` while `IO_ENABLE == 0`, sizing,
    /// or above the 16-bit x86 I/O port range).
    pub fn e1000_io_bar(&self) -> u16 {
        let dev = &self.devices[IDX_E1000];
        if !dev.io_enabled() || dev.bars[2].is_sizing() {
            return 0;
        }
        let raw = dev.bars[2].raw_addr32();
        if raw == 0 || raw > u32::from(u16::MAX) {
            0
        } else {
            raw as u16
        }
    }

    /// Returns `true` when `00:05.0` Intel 82540EM has PCI Command bit 2 (Bus Master Enable) set.
    pub fn e1000_bus_master(&self) -> bool {
        (self.devices[IDX_E1000].command() & PCI_CMD_BUS_MASTER) != 0
    }

    /// Recomputes `00:05.0` Intel 82540EM legacy PCI INTA# level (GSI 16), updating PCI Status
    /// bit 3 (Interrupt Status) and honoring `PCI_CMD_INTX_DISABLE`.
    pub fn recompute_e1000_irq(&mut self, logical_asserted: bool) -> bool {
        let dev = &mut self.devices[IDX_E1000];
        dev.cfg[0x06] = (dev.cfg[0x06] & !0x08) | if logical_asserted { 0x08 } else { 0 };
        logical_asserted && (dev.command() & PCI_CMD_INTX_DISABLE) == 0
    }

    /// Recomputes `00:03.0` NVMe interrupt delivery across single-vector MSI (with Per-Vector
    /// Masking & pending latch) and level-triggered legacy INTx (GSI 11).
    pub fn recompute_nvme_irq(
        &mut self,
        logical_asserted: bool,
        new_completion_event: bool,
    ) -> NvmeIrqUpdate {
        let st = self.nvme_pci_state();
        Self::recompute_dev_irq(
            &mut self.devices[IDX_NVME],
            &mut self.nvme_irq,
            st,
            logical_asserted,
            new_completion_event,
        )
    }

    /// Recomputes `00:04.0` xHCI interrupt delivery across single-vector MSI (with Per-Vector
    /// Masking & pending latch) and level-triggered legacy INTx (GSI 10).
    pub fn recompute_xhci_irq(
        &mut self,
        logical_asserted: bool,
        new_event: bool,
    ) -> NvmeIrqUpdate {
        let st = self.xhci_pci_state();
        Self::recompute_dev_irq(
            &mut self.devices[IDX_XHCI],
            &mut self.xhci_irq,
            st,
            logical_asserted,
            new_event,
        )
    }

    /// Executes one 32-bit xHCI BAR0 MMIO write and recomputes PCI interrupt routing (GSI 10 / MSI).
    pub fn xhci_mmio_write32<M: NvmeGuestMem>(
        &mut self,
        xhci: &mut VirtualXhci,
        off: u64,
        val: u32,
        mem: &mut M,
    ) -> NvmeIrqUpdate {
        let before = xhci.interrupting_event_posts();
        xhci.write32(off, val, mem);
        let new_event = xhci.interrupting_event_posts() != before;
        self.recompute_xhci_irq(xhci.irq_asserted(), new_event)
    }

    /// Executes one atomic 64-bit xHCI BAR0 MMIO write and recomputes PCI interrupt routing.
    pub fn xhci_mmio_write64<M: NvmeGuestMem>(
        &mut self,
        xhci: &mut VirtualXhci,
        off: u64,
        val: u64,
        mem: &mut M,
    ) -> NvmeIrqUpdate {
        let before = xhci.interrupting_event_posts();
        xhci.write64(off, val, mem);
        let new_event = xhci.interrupting_event_posts() != before;
        self.recompute_xhci_irq(xhci.irq_asserted(), new_event)
    }

    /// Flushes any pending USB HID tablet reports to waiting EP1 IN TRBs and recomputes xHCI IRQ.
    pub fn xhci_flush_reports<M: NvmeGuestMem>(
        &mut self,
        xhci: &mut VirtualXhci,
        mem: &mut M,
    ) -> NvmeIrqUpdate {
        let before = xhci.interrupting_event_posts();
        xhci.flush_pending_reports(mem);
        let new_event = xhci.interrupting_event_posts() != before;
        self.recompute_xhci_irq(xhci.irq_asserted(), new_event)
    }

    /// Executes one 32-bit NVMe BAR0 MMIO write and recomputes PCI interrupt routing (level INTx
    /// or single-vector PVM MSI) from the controller's true interrupting-CQE post delta.
    pub fn nvme_mmio_write32<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        nvme: &mut VirtualNvme,
        off: u64,
        val: u32,
        mem: &mut M,
        backend: &mut B,
    ) -> NvmeIrqUpdate {
        let before_posts = nvme.interrupting_cqe_posts();
        nvme.write32(off, val, mem, backend);
        let new_completion = nvme.interrupting_cqe_posts() != before_posts;
        self.recompute_nvme_irq(nvme.irq_asserted(), new_completion)
    }

    /// Executes a 64-bit NVMe BAR0 MMIO write as two consecutive 32-bit writes (`off`, then
    /// `off + 4`), returning both interrupt updates in order so paired SQ/CQ doorbells never lose
    /// or duplicate an interrupt.
    pub fn nvme_mmio_write64<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        nvme: &mut VirtualNvme,
        off: u64,
        val: u64,
        mem: &mut M,
        backend: &mut B,
    ) -> [NvmeIrqUpdate; 2] {
        let u0 = self.nvme_mmio_write32(nvme, off, val as u32, mem, backend);
        let u1 = self.nvme_mmio_write32(nvme, off + 4, (val >> 32) as u32, mem, backend);
        [u0, u1]
    }

    /// Serializes PCI Bus-0 config space, BAR state, and MSI/INTx latches for Windows snapshots.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(2048);
        w.put_u32(self.cf8);
        for dev in &self.devices {
            w.put_u8(dev.dev);
            w.put_u8(dev.func);
            w.put_bool(dev.has_msi);
            w.put_bool(dev.has_sbrn);
            w.put_raw(&dev.cfg);
            for bar in &dev.bars {
                match *bar {
                    BarKind::Empty => w.put_u8(0),
                    BarKind::Io { addr, size, sizing } => {
                        w.put_u8(1);
                        w.put_u32(addr);
                        w.put_u32(size);
                        w.put_bool(sizing);
                    }
                    BarKind::Mem32 { addr, size, flags, sizing } => {
                        w.put_u8(2);
                        w.put_u32(addr);
                        w.put_u32(size);
                        w.put_u32(flags);
                        w.put_bool(sizing);
                    }
                    BarKind::Mem64Lo { addr_lo, size, flags, sizing } => {
                        w.put_u8(3);
                        w.put_u32(addr_lo);
                        w.put_u64(size);
                        w.put_u32(flags);
                        w.put_bool(sizing);
                    }
                    BarKind::Mem64Hi { addr_hi, size, sizing } => {
                        w.put_u8(4);
                        w.put_u32(addr_hi);
                        w.put_u64(size);
                        w.put_bool(sizing);
                    }
                }
            }
        }
        for latch in [self.nvme_irq, self.xhci_irq] {
            w.put_bool(latch.msi_pending);
            w.put_bool(latch.last_msi_enabled);
            w.put_bool(latch.last_logical_asserted);
        }
        w.into_vec()
    }

    /// Restores a [`VirtualPciBus`] from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let cf8 = r.take_u32()?;
        let mut bus = Self::new();
        bus.cf8 = cf8;
        for dev in &mut bus.devices {
            dev.dev = r.take_u8()?;
            dev.func = r.take_u8()?;
            dev.has_msi = r.take_bool()?;
            dev.has_sbrn = r.take_bool()?;
            dev.cfg = r.take_array::<256>()?;
            for bar in &mut dev.bars {
                *bar = match r.take_u8()? {
                    0 => BarKind::Empty,
                    1 => BarKind::Io {
                        addr: r.take_u32()?,
                        size: r.take_u32()?,
                        sizing: r.take_bool()?,
                    },
                    2 => BarKind::Mem32 {
                        addr: r.take_u32()?,
                        size: r.take_u32()?,
                        flags: r.take_u32()?,
                        sizing: r.take_bool()?,
                    },
                    3 => BarKind::Mem64Lo {
                        addr_lo: r.take_u32()?,
                        size: r.take_u64()?,
                        flags: r.take_u32()?,
                        sizing: r.take_bool()?,
                    },
                    4 => BarKind::Mem64Hi {
                        addr_hi: r.take_u32()?,
                        size: r.take_u64()?,
                        sizing: r.take_bool()?,
                    },
                    _ => return Err("invalid PCI BAR kind in snapshot"),
                };
            }
        }
        let take_latch = |r: &mut BinReader<'_>| -> Result<PciIrqLatch, &'static str> {
            Ok(PciIrqLatch {
                msi_pending: r.take_bool()?,
                last_msi_enabled: r.take_bool()?,
                last_logical_asserted: r.take_bool()?,
            })
        };
        bus.nvme_irq = take_latch(&mut r)?;
        bus.xhci_irq = take_latch(&mut r)?;
        r.finish()?;
        Ok(bus)
    }
}

impl Default for VirtualPciBus {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guest_finds_no_removed_network_card() {
        let slots = |pci: &VirtualPciBus| -> Vec<u8> {
            (0..32).filter(|&dev| pci.read_cfg(0, dev, 0, 0, 4) != 0xFFFF_FFFF).collect()
        };
        let mut pci = VirtualPciBus::new();
        assert_eq!(slots(&pci), [0, 2, 3, 4, 5, 0x1F]);
        pci.remove_network_card();
        assert_eq!(slots(&pci), [0, 2, 3, 4, 0x1F]);
        // A guest that writes there all the same gets no device back.
        pci.write_cfg(0, 5, 0, 0x04, 2, 0x0007);
        pci.write_cfg(0, 5, 0, 0x10, 4, 0xC300_0000);
        let kept = VirtualPciBus::decode_snapshot(&pci.encode_snapshot()).unwrap();
        for pci in [pci, kept] {
            assert_eq!((pci.e1000_bar(), pci.e1000_io_bar(), pci.has_network_card()), (0, 0, false));
        }
    }

    #[test]
    fn pci_bus_enumerates_q35_bochs_and_nvme_bars() {
        let mut pci = VirtualPciBus::new();
        // Q35 Host Bridge VID/DID = 8086:29C0
        assert_eq!(pci.read_ecam(0, 4), 0x29C0_8086);
        // Bochs VGA @ 00:02.0 VID/DID = 1234:1111, BAR0 = 0xC000_0008 (prefetchable)
        assert_eq!(pci.read_cfg(0, 2, 0, 0x00, 4), 0x1111_1234);
        assert_eq!(pci.read_cfg(0, 2, 0, 0x10, 4), (BOCHS_FB_GPA as u32) | 0x08);
        // NVMe @ 00:03.0 class = 01:08:02, 64-bit BAR0 = 0xC200_0004 (flags=0x04)
        assert_eq!(pci.read_cfg(0, 3, 0, 0x08, 4) >> 8, 0x010802);
        assert_eq!(
            pci.read_cfg(0, 3, 0, 0x10, 4),
            (VIRTUAL_NVME_BAR0_GPA as u32) | 0x04
        );
        assert_eq!(pci.read_cfg(0, 3, 0, 0x14, 4), 0);
        // BAR0 sizing via 0xCF8/0xCFC returns 16 KiB 64-bit mask then restores
        pci.write_cf8(0x8000_0000 | (3 << 11) | 0x10);
        pci.write_cfc(0, 4, 0xFFFF_FFFF);
        assert_eq!(pci.read_cfc(0, 4), (!(VIRTUAL_NVME_BAR0_SIZE as u32 - 1)) | 0x04);
        // While sizing, active BAR decoding is gated off!
        assert_eq!(pci.nvme_bar(), 0);
        // Relocate inside `PCI0._CRS` 32-bit window (`0xC400_0000`, disjoint from ECAM `0xE000_0000`).
        pci.write_cfc(0, 4, 0xC400_0000);
        assert_eq!(pci.nvme_bar(), 0xC400_0000);
    }
}
