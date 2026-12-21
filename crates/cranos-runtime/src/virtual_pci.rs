//! Minimal Q35 PCIe Bus-0 configuration space (`0xCF8`/`0xCFC` + ECAM `0xF800_0000`) for
//! OVMF UEFI and Windows 11 AMD SVM guests:
//! - `00:00.0`: Intel Q35 Host Bridge (`8086:29C0`, `PCIEXBAR = 0xF800_0001`)
//! - `00:02.0`: Bochs VBE / GOP Display (`1234:1111`, BAR0 = 16 MiB FB, BAR2 = 4 KiB VBE MMIO)
//! - `00:03.0`: CranOS Virtual NVMe Controller (`1B36:0010`, class `01:08:02`, BAR0 = 16 KiB MMIO)
//! - `00:1F.0`: ICH9 LPC Bridge (`8086:2918`, `PMBASE = 0x0601`, `ACPI_CNTL = 0x80`).

use crate::guest_acpi::{ACPI_ECAM_BASE, ACPI_PM1A_EVT_PORT};
use crate::virtual_nvme::{VIRTUAL_NVME_BAR0_GPA, VIRTUAL_NVME_BAR0_SIZE};
use crate::win_platform::{BOCHS_FB_GPA, BOCHS_FB_SIZE};

pub const BOCHS_MMIO_GPA: u64 = 0xC100_0000;
pub const BOCHS_MMIO_SIZE: u64 = 0x1000;

#[derive(Clone, Copy, Debug)]
struct BarEntry {
    addr: u32,
    size: u32,
    flags: u32,
    sizing: bool,
}

impl BarEntry {
    const fn empty() -> Self {
        Self {
            addr: 0,
            size: 0,
            flags: 0,
            sizing: false,
        }
    }

    const fn mem32(addr: u32, size: u32, prefetch: bool) -> Self {
        Self {
            addr,
            size,
            flags: if prefetch { 0x08 } else { 0x00 },
            sizing: false,
        }
    }

    fn read(&self) -> u32 {
        if self.size == 0 {
            return 0;
        }
        if self.sizing {
            (!(self.size - 1)) | self.flags
        } else {
            (self.addr & !(self.size - 1)) | self.flags
        }
    }

    fn write(&mut self, val: u32) {
        if self.size == 0 {
            return;
        }
        if val == 0xFFFF_FFFF || (val & !(self.size - 1)) == !(self.size - 1) {
            self.sizing = true;
        } else {
            self.sizing = false;
            self.addr = val & !(self.size - 1);
        }
    }
}

#[derive(Clone, Debug)]
struct PciDevice {
    dev: u8,
    func: u8,
    cfg: [u8; 256],
    bars: [BarEntry; 6],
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
            cfg,
            bars: [BarEntry::empty(); 6],
        }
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

    fn write32(&mut self, off: u16, val: u32) {
        let off = (off & !3) as usize;
        if off >= 256 || off == 0 {
            return;
        }
        if (0x10..0x28).contains(&off) {
            self.bars[(off - 0x10) / 4].write(val);
            return;
        }
        // Keep class/rev (0x08) and header type (0x0C..0x0F) read-only.
        if off == 0x08 {
            return;
        }
        let bytes = val.to_le_bytes();
        self.cfg[off..off + 4].copy_from_slice(&bytes);
    }
}

#[derive(Clone, Debug)]
pub struct VirtualPciBus {
    cf8: u32,
    devices: [PciDevice; 4],
}

impl VirtualPciBus {
    pub fn new() -> Self {
        // 00:00.0 Q35 Host Bridge
        let mut mch = PciDevice::new(0, 0, 0x8086, 0x29C0, 0x06, 0x00, 0x00);
        // PCIEXBAR @ 0x60 = 0xF800_0001 (Enable=1, 64 MiB/256 MiB ECAM)
        mch.cfg[0x60..0x64].copy_from_slice(&((ACPI_ECAM_BASE as u32) | 1).to_le_bytes());

        // 00:02.0 Bochs VBE Display (QemuVideoDxe + Windows BasicDisplay)
        let mut vga = PciDevice::new(2, 0, 0x1234, 0x1111, 0x03, 0x00, 0x00);
        vga.cfg[0x2C..0x2E].copy_from_slice(&0x1AF4u16.to_le_bytes());
        vga.cfg[0x2E..0x30].copy_from_slice(&0x1100u16.to_le_bytes());
        vga.bars[0] = BarEntry::mem32(BOCHS_FB_GPA as u32, BOCHS_FB_SIZE as u32, true);
        vga.bars[2] = BarEntry::mem32(BOCHS_MMIO_GPA as u32, BOCHS_MMIO_SIZE as u32, false);

        // 00:03.0 CranOS Virtual NVMe Controller (NvmExpressDxe + Windows stornvme.sys)
        let mut nvme = PciDevice::new(3, 0, 0x1B36, 0x0010, 0x01, 0x08, 0x02);
        nvme.cfg[0x2C..0x2E].copy_from_slice(&0x1AF4u16.to_le_bytes());
        nvme.cfg[0x2E..0x30].copy_from_slice(&0x1100u16.to_le_bytes());
        nvme.cfg[0x3C] = 11; // Interrupt Line
        nvme.cfg[0x3D] = 1; // Interrupt Pin A
        nvme.bars[0] = BarEntry::mem32(VIRTUAL_NVME_BAR0_GPA as u32, VIRTUAL_NVME_BAR0_SIZE as u32, false);

        // 00:1F.0 ICH9 LPC Bridge
        let mut lpc = PciDevice::new(0x1F, 0, 0x8086, 0x2918, 0x06, 0x01, 0x00);
        lpc.cfg[0x0E] = 0x80; // Multi-function
        lpc.cfg[0x40..0x44].copy_from_slice(&((ACPI_PM1A_EVT_PORT as u32) | 1).to_le_bytes());
        lpc.cfg[0x44] = 0x80; // ACPI_CNTL EN=1

        Self {
            cf8: 0,
            devices: [mch, vga, nvme, lpc],
        }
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
        if bus != 0 {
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
        if bus != 0 {
            return;
        }
        let Some(d) = self.devices.iter_mut().find(|d| d.dev == dev && d.func == func) else {
            return;
        };
        if width == 4 && (reg & 3) == 0 {
            d.write32(reg, val);
            return;
        }
        let cur = d.read32(reg & !3);
        let shift = ((reg & 3) as u32) * 8;
        let mask = match width {
            1 => 0xFFu32 << shift,
            2 => 0xFFFFu32 << shift,
            _ => 0xFFFF_FFFF,
        };
        let merged = (cur & !mask) | ((val << shift) & mask);
        d.write32(reg & !3, merged);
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
        let lo = self.devices[0].read32(0x60);
        let hi = self.devices[0].read32(0x64);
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
        let raw = (self.devices[3].read32(0x40) & 0xFF80) as u16;
        if raw != 0 { raw } else { ACPI_PM1A_EVT_PORT }
    }

    /// Current guest-programmed Bochs linear framebuffer BAR0 address.
    pub fn bochs_fb_bar(&self) -> u64 {
        u64::from(self.devices[1].bars[0].addr)
    }

    /// Current guest-programmed Bochs MMIO DISPI BAR2 address.
    pub fn bochs_mmio_bar(&self) -> u64 {
        u64::from(self.devices[1].bars[2].addr)
    }

    /// Current guest-programmed Virtual NVMe BAR0 address.
    pub fn nvme_bar(&self) -> u64 {
        u64::from(self.devices[2].bars[0].addr)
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
    fn pci_bus_enumerates_q35_bochs_and_nvme_and_sizes_bars() {
        let mut bus = VirtualPciBus::new();
        assert_eq!(bus.read_cfg(0, 0, 0, 0, 4), 0x29C0_8086);
        assert_eq!(bus.read_cfg(0, 2, 0, 0, 4), 0x1111_1234);
        assert_eq!(bus.read_cfg(0, 3, 0, 0, 4), 0x0010_1B36);
        assert_eq!(bus.read_cfg(0, 3, 0, 8, 4) >> 8, 0x010802);

        // Probe NVMe BAR0 size (16 KiB = 0x4000 -> mask 0xFFFF_C000).
        bus.write_cfg(0, 3, 0, 0x10, 4, 0xFFFF_FFFF);
        assert_eq!(bus.read_cfg(0, 3, 0, 0x10, 4), 0xFFFF_C000);
        bus.write_cfg(0, 3, 0, 0x10, 4, 0xE200_0000);
        assert_eq!(bus.nvme_bar(), 0xE200_0000);
    }
}
