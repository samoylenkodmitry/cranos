//! Pure bare-metal read-only PCIe SATA AHCI 1.3 driver for CranOS.
//!
//! Discovers every PCI class `01:06:01` AHCI controller (including AMD 400-series / FCH
//! and QEMU ICH9), attaches active SATA drives without resetting UEFI-trained links,
//! reads arbitrary 48-bit LBAs (`READ DMA EXT`, supporting >2 TiB drives), and audits
//! ATA SMART health/temperature attributes.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::disk_look::{SataPort, sata_port};
use cranos_runtime::sleeping_linux::Place;

use crate::block;
use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci;

const BOUNCE_BYTES: usize = 128 * 1024;
const MAX_PRDT_ENTRIES: usize = 128;

// HBA Generic Host Control offsets (BAR5 / ABAR)
const HBA_CAP: u64 = 0x00;
const HBA_GHC: u64 = 0x04;
const HBA_PI: u64 = 0x0C;
const HBA_VS: u64 = 0x10;
const HBA_CAP2: u64 = 0x24;
const HBA_BOHC: u64 = 0x28;

// Port register offsets (base = ABAR + 0x100 + port * 0x80)
const PORT_CLB: u64 = 0x00;
const PORT_CLBU: u64 = 0x04;
const PORT_FB: u64 = 0x08;
const PORT_FBU: u64 = 0x0C;
const PORT_IS: u64 = 0x10;
const PORT_IE: u64 = 0x14;
const PORT_CMD: u64 = 0x18;
const PORT_TFD: u64 = 0x20;
const PORT_SIG: u64 = 0x24;
const PORT_SSTS: u64 = 0x28;
const PORT_SERR: u64 = 0x30;
const PORT_CI: u64 = 0x38;

const PORT_CMD_ST: u32 = 1 << 0;
const PORT_CMD_SUD: u32 = 1 << 1;
const PORT_CMD_POD: u32 = 1 << 2;
const PORT_CMD_FRE: u32 = 1 << 4;
const PORT_CMD_FR: u32 = 1 << 14;
const PORT_CMD_CR: u32 = 1 << 15;
/// The port lets an idle connection sleep: `ASP` selects slumber.
const PORT_CMD_ALPE: u32 = 1 << 26;
const PORT_CMD_ASP: u32 = 1 << 27;
const PORT_CMD_ICC: u32 = 0xF << 28;
const PORT_CMD_ICC_ACTIVE: u32 = 1 << 28;
const PORT_IS_TFES: u32 = 1 << 30;

const ATA_CMD_IDENTIFY: u8 = 0xEC;
const ATA_CMD_READ_DMA: u8 = 0xC8;
const ATA_CMD_READ_DMA_EXT: u8 = 0x25;
const ATA_CMD_SMART: u8 = 0xB0;
const ATA_SMART_READ_DATA: u8 = 0xD0;

#[derive(Clone, Debug)]
pub struct AhciDiskInfo {
    pub sector_size: usize,
    pub total_sectors: u64,
}

struct AhciPort {
    pci_loc: (u8, u8, u8),
    port_num: u8,
    port_base: u64,
    s64a: bool,
    lba48: bool,
    smart_enabled: bool,
    is_ssd: bool,
    model: String,
    firmware: String,
    sector_size: usize,
    total_sectors: u64,
    clb_phys: u64,
    ctba_phys: u64,
    bounce_phys: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HbaCmdHeader {
    flags_prdtl: u32, // bits 0..4 CFL, 6 W, 16..31 PRDTL
    prdbc: u32,
    ctba: u32,
    ctbau: u32,
    rsvd: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HbaPrdtEntry {
    dba: u32,
    dbau: u32,
    rsvd: u32,
    dbc: u32, // byte count - 1 (bit 0 must be 1 -> even byte count)
}

#[inline]
fn rd32(addr: u64) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

#[inline]
fn wr32(addr: u64, val: u32) {
    unsafe { (addr as *mut u32).write_volatile(val) };
}

fn wait_mask(addr: u64, mask: u32, want: u32, timeout_ms: u64) -> bool {
    let dl = cpu::now_nanos() + timeout_ms * 1_000_000;
    while cpu::now_nanos() < dl {
        if (rd32(addr) & mask) == want {
            return true;
        }
        core::hint::spin_loop();
    }
    (rd32(addr) & mask) == want
}

fn ata_swap_string(words: &[u16]) -> String {
    let mut out = String::with_capacity(words.len() * 2);
    for &w in words {
        let hi = (w >> 8) as u8;
        let lo = (w & 0xFF) as u8;
        out.push(if (0x20..0x7F).contains(&hi) { hi as char } else { ' ' });
        out.push(if (0x20..0x7F).contains(&lo) { lo as char } else { ' ' });
    }
    let trimmed_end = out.trim_end().len();
    out.truncate(trimmed_end);
    let trimmed_start = out.len() - out.trim_start().len();
    if trimmed_start > 0 {
        out.drain(..trimmed_start);
    }
    out
}

fn issue_fis_read(
    port_base: u64,
    clb_phys: u64,
    ctba_phys: u64,
    fis: &[u8; 20],
    dst_phys: u64,
    byte_len: usize,
    timeout_ms: u64,
) -> Result<(), &'static str> {
    if byte_len == 0 || (byte_len & 1) != 0 || (dst_phys & 1) != 0 {
        return Err("unaligned AHCI DMA transfer");
    }
    // Wait for prior BSY/DRQ before queuing slot 0.
    if !wait_mask(port_base + PORT_TFD, 0x88, 0, 1000) {
        return Err("AHCI port busy before command");
    }
    wr32(port_base + PORT_IS, 0xFFFF_FFFF);

    // Split destination into <= 64 KiB PRDT chunks (well below the 4 MiB AHCI limit).
    let mut prdt_count = 0usize;
    let mut rem = byte_len;
    let mut cur_phys = dst_phys;
    while rem > 0 {
        if prdt_count >= MAX_PRDT_ENTRIES {
            return Err("AHCI PRDT overflow");
        }
        let chunk = rem.min(64 * 1024);
        let entry = HbaPrdtEntry {
            dba: cur_phys as u32,
            dbau: (cur_phys >> 32) as u32,
            rsvd: 0,
            dbc: (chunk - 1) as u32,
        };
        unsafe {
            let ptr = (ctba_phys as usize + 0x80 + prdt_count * 16) as *mut HbaPrdtEntry;
            ptr.write_volatile(entry);
        }
        cur_phys += chunk as u64;
        rem -= chunk;
        prdt_count += 1;
    }

    unsafe {
        let cfis_dst = ctba_phys as *mut u8;
        core::ptr::write_bytes(cfis_dst, 0, 64);
        core::ptr::copy_nonoverlapping(fis.as_ptr(), cfis_dst, fis.len());

        let hdr = clb_phys as *mut HbaCmdHeader;
        hdr.write_volatile(HbaCmdHeader {
            flags_prdtl: 5u32 | ((prdt_count as u32) << 16), // CFL = 5 dwords (20 B H2D FIS), read
            prdbc: 0,
            ctba: ctba_phys as u32,
            ctbau: (ctba_phys >> 32) as u32,
            rsvd: [0; 4],
        });
    }

    fence(Ordering::SeqCst);
    wr32(port_base + PORT_CI, 1);

    let dl = cpu::now_nanos() + timeout_ms * 1_000_000;
    loop {
        let ci = rd32(port_base + PORT_CI);
        let is = rd32(port_base + PORT_IS);
        if (is & PORT_IS_TFES) != 0 {
            wr32(port_base + PORT_IS, is);
            wr32(port_base + PORT_SERR, rd32(port_base + PORT_SERR));
            return Err("AHCI task file error");
        }
        if (ci & 1) == 0 {
            let tfd = rd32(port_base + PORT_TFD);
            wr32(port_base + PORT_IS, is);
            fence(Ordering::SeqCst);
            if (tfd & 0x01) != 0 {
                return Err("AHCI ATA status error");
            }
            return Ok(());
        }
        if cpu::now_nanos() >= dl {
            return Err("AHCI command timeout");
        }
        core::hint::spin_loop();
    }
}

impl AhciPort {
    fn read_sectors_phys(
        &self,
        mut lba: u64,
        mut remaining: usize,
        mut dst_phys: u64,
    ) -> Result<(), &'static str> {
        let ss = self.sector_size;
        let max_per_cmd = if self.lba48 {
            (MAX_PRDT_ENTRIES * 64 * 1024 / ss).min(2048)
        } else {
            256
        };
        while remaining > 0 {
            let n = remaining.min(max_per_cmd);
            let bytes = n * ss;
            let mut fis = [0u8; 20];
            fis[0] = 0x27; // Register H2D FIS
            fis[1] = 0x80; // Command
            if self.lba48 {
                fis[2] = ATA_CMD_READ_DMA_EXT;
                fis[4] = (lba & 0xFF) as u8;
                fis[5] = ((lba >> 8) & 0xFF) as u8;
                fis[6] = ((lba >> 16) & 0xFF) as u8;
                fis[7] = 0x40; // LBA mode
                fis[8] = ((lba >> 24) & 0xFF) as u8;
                fis[9] = ((lba >> 32) & 0xFF) as u8;
                fis[10] = ((lba >> 40) & 0xFF) as u8;
                fis[12] = (n & 0xFF) as u8;
                fis[13] = ((n >> 8) & 0xFF) as u8;
            } else {
                if lba + n as u64 > (1u64 << 28) {
                    return Err("SATA drive lacks LBA48");
                }
                fis[2] = ATA_CMD_READ_DMA;
                fis[4] = (lba & 0xFF) as u8;
                fis[5] = ((lba >> 8) & 0xFF) as u8;
                fis[6] = ((lba >> 16) & 0xFF) as u8;
                fis[7] = 0xE0 | (((lba >> 24) & 0x0F) as u8);
                fis[12] = if n == 256 { 0 } else { n as u8 };
            }
            issue_fis_read(
                self.port_base,
                self.clb_phys,
                self.ctba_phys,
                &fis,
                dst_phys,
                bytes,
                8000,
            )?;
            lba += n as u64;
            remaining -= n;
            dst_phys += bytes as u64;
        }
        Ok(())
    }

    fn read_bytes_bounce(&self, byte_off: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        let ss = self.sector_size as u64;
        let bounce_secs = (BOUNCE_BYTES / self.sector_size).max(1);
        let mut done = 0usize;
        while done < len {
            let cur_off = byte_off + done as u64;
            let start_lba = cur_off / ss;
            let lead = (cur_off % ss) as usize;
            let want = len - done;
            let need_secs = (lead + want).div_ceil(self.sector_size).min(bounce_secs);
            self.read_sectors_phys(start_lba, need_secs, self.bounce_phys)?;
            let avail = need_secs * self.sector_size - lead;
            let take = want.min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.bounce_phys + lead as u64) as *const u8,
                    (dst_phys + done as u64) as *mut u8,
                    take,
                );
            }
            done += take;
        }
        Ok(())
    }

    fn read_bytes_phys(&self, byte_off: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        let ss = self.sector_size as u64;
        let total_bytes = self.total_sectors.saturating_mul(ss);
        if byte_off.saturating_add(len as u64) > total_bytes {
            return Err("AHCI read past end of disk");
        }
        // Direct DMA for aligned interiors whenever identity-mapped target is reachable & 4B-aligned;
        // only unaligned head/tail edge sectors bounce through the low 128 KiB DMA buffer.
        let dst_end = dst_phys.saturating_add(len as u64);
        let dma_reachable = dst_end < 0x80_0000_0000 && (self.s64a || dst_end <= 0x1_0000_0000);
        let plan = cranos_runtime::fs_hotpath::plan_sector_dma_transfer(
            byte_off,
            len,
            self.sector_size,
            dst_phys,
            dma_reachable,
        );
        if plan.head_bytes > 0 {
            self.read_bytes_bounce(byte_off, dst_phys, plan.head_bytes)?;
        }
        if plan.aligned_sectors > 0 {
            self.read_sectors_phys(
                plan.aligned_lba,
                plan.aligned_sectors,
                dst_phys + plan.aligned_dst_off as u64,
            )?;
        }
        if plan.tail_bytes > 0 {
            let tail_off = plan.head_bytes + plan.aligned_sectors * self.sector_size;
            self.read_bytes_bounce(
                byte_off + tail_off as u64,
                dst_phys + tail_off as u64,
                plan.tail_bytes,
            )?;
        }
        Ok(())
    }

    fn read_smart_attrs(&self) -> Option<SmartSummary> {
        if !self.smart_enabled {
            return None;
        }
        let mut fis = [0u8; 20];
        fis[0] = 0x27;
        fis[1] = 0x80;
        fis[2] = ATA_CMD_SMART;
        fis[3] = ATA_SMART_READ_DATA;
        fis[5] = 0x4F;
        fis[6] = 0xC2;
        issue_fis_read(
            self.port_base,
            self.clb_phys,
            self.ctba_phys,
            &fis,
            self.bounce_phys,
            512,
            2000,
        )
        .ok()?;
        let mut buf = [0u8; 512];
        unsafe {
            core::ptr::copy_nonoverlapping(self.bounce_phys as *const u8, buf.as_mut_ptr(), 512);
        }
        let mut out = SmartSummary::default();
        for i in 0..30 {
            let off = 2 + i * 12;
            let id = buf[off];
            if id == 0 {
                continue;
            }
            let raw48 = u64::from_le_bytes([
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
                buf[off + 8],
                buf[off + 9],
                buf[off + 10],
                0,
                0,
            ]);
            match id {
                0xC2 => out.temp_c = Some(buf[off + 5]),
                0xBE if out.temp_c.is_none() => out.temp_c = Some(buf[off + 5]),
                0x05 => out.reallocated = raw48,
                0xC5 => out.pending = raw48,
                0xC6 => out.uncorrectable = raw48,
                0x09 => out.power_on_hours = Some(raw48 & 0xFFFF_FFFF),
                0xB1 => out.wear_val = Some(buf[off + 3]),
                _ => {}
            }
        }
        Some(out)
    }
}

#[derive(Default, Clone, Copy)]
struct SmartSummary {
    temp_c: Option<u8>,
    reallocated: u64,
    pending: u64,
    uncorrectable: u64,
    power_on_hours: Option<u64>,
    wear_val: Option<u8>,
}

fn probe_port(
    pci_loc: (u8, u8, u8),
    abar: u64,
    port_num: u8,
    s64a: bool,
) -> Result<Option<AhciPort>, &'static str> {
    let pb = abar + 0x100 + (port_num as u64) * 0x80;
    let device = || sata_port(rd32(pb + PORT_SSTS), rd32(pb + PORT_SIG));
    if device() == SataPort::Asleep {
        // The port keeps the connection awake from now on.
        let cmd = rd32(pb + PORT_CMD) & !(PORT_CMD_ICC | PORT_CMD_ALPE | PORT_CMD_ASP);
        wr32(pb + PORT_CMD, cmd | PORT_CMD_ICC_ACTIVE | PORT_CMD_SUD | PORT_CMD_POD);
        let _ = wait_mask(pb + PORT_SSTS, 0xF00, 0x100, 100);
    }
    if device() == SataPort::NoDisk {
        return Ok(None);
    }

    // Stop any running UEFI command engine cleanly before replacing DMA tables.
    let mut cmd = rd32(pb + PORT_CMD);
    if (cmd & (PORT_CMD_ST | PORT_CMD_CR)) != 0 {
        cmd &= !PORT_CMD_ST;
        wr32(pb + PORT_CMD, cmd);
        if !wait_mask(pb + PORT_CMD, PORT_CMD_CR, 0, 500) {
            return Err("the port does not stop its commands");
        }
    }
    if (cmd & (PORT_CMD_FRE | PORT_CMD_FR)) != 0 {
        cmd &= !PORT_CMD_FRE;
        wr32(pb + PORT_CMD, cmd);
        if !wait_mask(pb + PORT_CMD, PORT_CMD_FR, 0, 500) {
            return Err("the port does not stop its answers");
        }
    }

    let memory = |bytes| mem::alloc_dma_zeroed(bytes, 4096).ok_or("CranOS has no memory for it");
    let clb_phys = memory(4096)?;
    let fb_phys = memory(4096)?;
    let ctba_phys = memory(4096)?;
    let bounce_phys = memory(BOUNCE_BYTES)?;
    if !s64a && (clb_phys >= 0x1_0000_0000 || fb_phys >= 0x1_0000_0000 || ctba_phys >= 0x1_0000_0000 || bounce_phys >= 0x1_0000_0000) {
        return Err("the controller cannot use this memory");
    }

    wr32(pb + PORT_CLB, clb_phys as u32);
    wr32(pb + PORT_CLBU, (clb_phys >> 32) as u32);
    wr32(pb + PORT_FB, fb_phys as u32);
    wr32(pb + PORT_FBU, (fb_phys >> 32) as u32);
    wr32(pb + PORT_IE, 0);
    wr32(pb + PORT_SERR, 0xFFFF_FFFF);
    wr32(pb + PORT_IS, 0xFFFF_FFFF);

    let mut start_cmd = rd32(pb + PORT_CMD) | PORT_CMD_FRE | PORT_CMD_SUD | PORT_CMD_POD;
    wr32(pb + PORT_CMD, start_cmd);
    let _ = wait_mask(pb + PORT_CMD, PORT_CMD_FR, PORT_CMD_FR, 200);
    let is_free = wait_mask(pb + PORT_TFD, 0x88, 0, 500);
    // The signature of a device that the firmware did not use arrives here.
    match device() {
        // The device can let its connection sleep again. The next command wakes it.
        SataPort::Disk | SataPort::Asleep if is_free => {}
        SataPort::NoDisk => return Ok(None),
        _ => return Err("the port has no working device"),
    }
    start_cmd |= PORT_CMD_ST;
    wr32(pb + PORT_CMD, start_cmd);

    let mut id_fis = [0u8; 20];
    id_fis[0] = 0x27;
    id_fis[1] = 0x80;
    id_fis[2] = ATA_CMD_IDENTIFY;
    issue_fis_read(pb, clb_phys, ctba_phys, &id_fis, bounce_phys, 512, 2000)?;

    let mut words = [0u16; 256];
    unsafe {
        let raw = core::slice::from_raw_parts(bounce_phys as *const u8, 512);
        for i in 0..256 {
            words[i] = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        }
    }
    let model = ata_swap_string(&words[27..=46]);
    let firmware = ata_swap_string(&words[23..=26]);
    let lba48 = (words[83] & (1 << 10)) != 0;
    let total_sectors = if lba48 {
        (words[100] as u64)
            | ((words[101] as u64) << 16)
            | ((words[102] as u64) << 32)
            | ((words[103] as u64) << 48)
    } else {
        (words[60] as u64) | ((words[61] as u64) << 16)
    };
    if total_sectors == 0 {
        return Err("the disk has no sectors");
    }
    let sector_size = if (words[106] & 0xC000) == 0x4000 && (words[106] & (1 << 12)) != 0 {
        let wps = ((words[117] as u32) | ((words[118] as u32) << 16)) as usize;
        let bytes = wps.saturating_mul(2);
        if bytes.is_power_of_two() && (512..=4096).contains(&bytes) {
            bytes
        } else {
            512
        }
    } else {
        512
    };
    let is_ssd = words[217] == 1;
    let smart_enabled = (words[82] & 1) != 0 && (words[85] & 1) != 0;

    let gib = total_sectors.saturating_mul(sector_size as u64) / (1024 * 1024 * 1024);
    kprintln!(
        "[ahci] {:02x}:{:02x}.{} port{} '{}' ({} GiB, {}B sec, lba48={}, {})",
        pci_loc.0,
        pci_loc.1,
        pci_loc.2,
        port_num,
        model,
        gib,
        sector_size,
        lba48,
        if is_ssd { "SSD" } else { "HDD" }
    );

    Ok(Some(AhciPort {
        pci_loc,
        port_num,
        port_base: pb,
        s64a,
        lba48,
        smart_enabled,
        is_ssd,
        model,
        firmware,
        sector_size,
        total_sectors,
        clb_phys,
        ctba_phys,
        bounce_phys,
    }))
}

static mut AHCI_PORTS: Vec<AhciPort> = Vec::new();
static mut AHCI_CTRLS: Vec<((u8, u8, u8), u64)> = Vec::new();

/// Scans all PCI SATA AHCI controllers (`01:06:01`) and attaches active SATA drives read-only.
pub fn init(pml4_phys: u64) -> usize {
    let devs = pci::devices();
    let mut ports = Vec::new();
    let mut ctrls = Vec::new();
    let mut ctrl_count = 0usize;

    for d in devs {
        if d.class != 0x01 || d.subclass != 0x06 || d.prog_if != 0x01 {
            continue;
        }
        let bar5_raw = pci::pci_read32(d.bus, d.dev, d.func, 0x24);
        let abar = (bar5_raw & !0x0Fu32) as u64;
        if abar == 0 || abar == 0xFFFF_FFF0 {
            continue;
        }
        let cmd = pci::pci_read32(d.bus, d.dev, d.func, 0x04);
        pci::pci_write32(d.bus, d.dev, d.func, 0x04, cmd | 0x0406);
        cpu::set_identity_range_cache_attr(pml4_phys, abar, 8192, cpu::PAT_UC_BITS);

        let cap = rd32(abar + HBA_CAP);
        let pci = (d.bus, d.dev, d.func);
        if cap == 0 || cap == u32::MAX {
            block::did_not_start(Place { pci, sata_port: None }, "its registers do not answer");
            continue;
        }
        // Enable AHCI mode without triggering HBA reset.
        let ghc = rd32(abar + HBA_GHC);
        if (ghc & (1 << 31)) == 0 {
            wr32(abar + HBA_GHC, ghc | (1 << 31));
        }
        // Perform BIOS/OS ownership handoff if controller advertises CAP2.BOH.
        let vs = rd32(abar + HBA_VS);
        if vs >= 0x0001_0200 {
            let cap2 = rd32(abar + HBA_CAP2);
            if (cap2 & 1) != 0 {
                let bohc = rd32(abar + HBA_BOHC);
                if (bohc & 1) != 0 {
                    wr32(abar + HBA_BOHC, bohc | (1 << 1));
                    let _ = wait_mask(abar + HBA_BOHC, 1, 0, 25);
                    if (rd32(abar + HBA_BOHC) & (1 << 4)) != 0 {
                        let _ = wait_mask(abar + HBA_BOHC, 1, 0, 150);
                    }
                }
            }
        }
        ctrl_count += 1;
        ctrls.push((pci, abar));
        let s64a = (cap & (1 << 31)) != 0;
        let pi = rd32(abar + HBA_PI);
        for p in 0..32u8 {
            if (pi & (1u32 << p)) != 0 {
                match probe_port(pci, abar, p, s64a) {
                    Ok(port) => ports.extend(port),
                    Err(why) => block::did_not_start(Place { pci, sata_port: Some(p) }, why),
                }
            }
        }
    }

    let n = ports.len();
    if ctrl_count > 0 {
        kprintln!(
            "[ahci] Ready: {} controller(s), {} SATA drive(s)",
            ctrl_count,
            n
        );
    }
    unsafe {
        AHCI_PORTS = ports;
        AHCI_CTRLS = ctrls;
    }
    n
}

/// Stops all active AHCI command/FIS DMA engines and clears PCI bus-mastering across
/// every initialized SATA controller before platform reset.
pub fn shutdown() {
    unsafe {
        for p in &*(&raw const AHCI_PORTS) {
            let pb = p.port_base;
            wr32(pb + PORT_IE, 0);
            let cmd = rd32(pb + PORT_CMD);
            if (cmd & PORT_CMD_ST) != 0 {
                wr32(pb + PORT_CMD, cmd & !PORT_CMD_ST);
                let _ = wait_mask(pb + PORT_CMD, PORT_CMD_CR, 0, 100);
            }
            let cmd2 = rd32(pb + PORT_CMD);
            if (cmd2 & PORT_CMD_FRE) != 0 {
                wr32(pb + PORT_CMD, cmd2 & !PORT_CMD_FRE);
                let _ = wait_mask(pb + PORT_CMD, PORT_CMD_FR, 0, 100);
            }
            wr32(pb + PORT_IS, u32::MAX);
        }
        for &((bus, dev, func), abar) in &*(&raw const AHCI_CTRLS) {
            let ghc = rd32(abar + HBA_GHC);
            wr32(abar + HBA_GHC, ghc & !(1 << 1)); // clear GHC.IE
            pci::pci_disable_bus_master(bus, dev, func);
        }
    }
}

/// Re-initializes SATA AHCI controllers after ACPI S3 resume if any were active before sleep.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    let had_ctrls = unsafe { !(*(&raw const AHCI_CTRLS)).is_empty() };
    if !had_ctrls {
        return 0;
    }
    init(pml4_phys)
}

pub fn disk_count() -> usize {
    unsafe { (&*(&raw const AHCI_PORTS)).len() }
}

/// Returns PCI `(bus, dev, func)` coordinates for every kernel-claimed SATA AHCI controller.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    unsafe { (&*(&raw const AHCI_CTRLS)).iter().map(|(loc, _)| *loc).collect() }
}

pub fn disk_info(sata_idx: usize) -> Option<AhciDiskInfo> {
    unsafe {
        let ports = &*(&raw const AHCI_PORTS);
        let p = ports.get(sata_idx)?;
        Some(AhciDiskInfo {
            sector_size: p.sector_size,
            total_sectors: p.total_sectors,
        })
    }
}

pub fn read_bytes_phys(
    sata_idx: usize,
    byte_off: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    unsafe {
        let ports = &*(&raw const AHCI_PORTS);
        let p = ports
            .get(sata_idx)
            .ok_or("invalid SATA disk index")?;
        p.read_bytes_phys(byte_off, dst_phys, len)
    }
}

pub fn read_bytes(sata_idx: usize, byte_off: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    if dst.is_empty() {
        return Ok(());
    }
    read_bytes_phys(sata_idx, byte_off, dst.as_mut_ptr() as u64, dst.len())
}

pub fn smart_report() -> String {
    unsafe {
        let ports = &*(&raw const AHCI_PORTS);
        if ports.is_empty() {
            return String::from("SATA AHCI: none\n");
        }
        let mut out = String::new();
        for (i, p) in ports.iter().enumerate() {
            let gib = p.total_sectors.saturating_mul(p.sector_size as u64) / (1024 * 1024 * 1024);
            out.push_str(&format!(
                "sata{}: '{}' fw={} ({} GiB, {}, {:02x}:{:02x}.{} p{})",
                i,
                p.model,
                p.firmware,
                gib,
                if p.is_ssd { "SSD" } else { "HDD" },
                p.pci_loc.0,
                p.pci_loc.1,
                p.pci_loc.2,
                p.port_num
            ));
            if let Some(s) = p.read_smart_attrs() {
                if let Some(tc) = s.temp_c {
                    out.push_str(&format!(" temp={}C", tc));
                }
                if let Some(poh) = s.power_on_hours {
                    out.push_str(&format!(" poh={}h", poh));
                }
                if let Some(w) = s.wear_val {
                    out.push_str(&format!(" wear={}", w));
                }
                if s.reallocated > 0 || s.pending > 0 || s.uncorrectable > 0 {
                    out.push_str(&format!(
                        " [WARN realloc={} pend={} uncorr={}]",
                        s.reallocated, s.pending, s.uncorrectable
                    ));
                } else {
                    out.push_str(" SMART=OK");
                }
            }
            out.push('\n');
        }
        out
    }
}

pub fn summary_line() -> String {
    unsafe {
        let ports = &*(&raw const AHCI_PORTS);
        if ports.is_empty() {
            return String::from("none");
        }
        let mut parts = Vec::new();
        for (i, p) in ports.iter().enumerate() {
            let gib = p.total_sectors.saturating_mul(p.sector_size as u64) / (1024 * 1024 * 1024);
            let t = p
                .read_smart_attrs()
                .and_then(|s| s.temp_c)
                .map(|c| format!(" {}C", c))
                .unwrap_or_default();
            parts.push(format!("sata{}('{}',{}GiB{})", i, p.model, gib, t));
        }
        format!("{} SATA drive(s): {}", ports.len(), parts.join(", "))
    }
}
