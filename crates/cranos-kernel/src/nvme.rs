//! Pure bare-metal PCIe NVMe Express 1.4 driver for CranOS.
//!
//! Enumerates all PCIe devices (also exposed to the `pci_list` LLM tool), initializes
//! every NVMe controller in polling mode with Admin + I/O queues, and streams blocks
//! via zero-copy PRP-list DMA directly into physical memory at full SSD speed.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{Ordering, fence};

use crate::cpu;
use crate::kprintln;
use crate::mem;
pub(crate) mod background;

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

const Q_DEPTH: usize = 32;
const BOUNCE_BYTES: usize = 128 * 1024; // 128 KiB aligned DMA bounce buffer

#[derive(Clone, Debug)]
pub struct PciDeviceInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub bar0: u64,
}

impl PciDeviceInfo {
    pub fn class_name(&self) -> &'static str {
        match (self.class, self.subclass, self.prog_if) {
            (0x01, 0x08, 0x02) => "NVMe SSD",
            (0x01, 0x06, _) => "SATA AHCI",
            (0x02, 0x00, _) => "Ethernet NIC",
            (0x02, 0x80, _) => "Wi-Fi Controller",
            (0x03, 0x00, _) => "VGA / GPU",
            (0x03, 0x02, _) => "3D GPU",
            (0x04, 0x03, _) => "HD Audio",
            (0x06, 0x00, _) => "Host Bridge",
            (0x06, 0x01, _) => "ISA/LPC Bridge",
            (0x06, 0x04, _) => "PCIe Bridge",
            (0x0C, 0x03, 0x30) => "USB xHCI",
            (0x0C, 0x05, _) => "SMBus",
            _ => "PCI Device",
        }
    }
}

#[derive(Clone, Debug)]
pub struct NvmeDiskInfo {
    pub disk_idx: usize,
    pub model: String,
    pub nsid: u32,
    pub sector_size: usize,
    pub total_sectors: u64,
    pub pci_loc: (u8, u8, u8),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmeCmd {
    cdw0: u32,
    nsid: u32,
    rsvd: [u32; 2],
    mptr: u64,
    prp1: u64,
    prp2: u64,
    cdw10: u32,
    cdw11: u32,
    cdw12: u32,
    cdw13: u32,
    cdw14: u32,
    cdw15: u32,
}

impl NvmeCmd {
    const ZERO: Self = Self {
        cdw0: 0,
        nsid: 0,
        rsvd: [0; 2],
        mptr: 0,
        prp1: 0,
        prp2: 0,
        cdw10: 0,
        cdw11: 0,
        cdw12: 0,
        cdw13: 0,
        cdw14: 0,
        cdw15: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmeCqe {
    dw0: u32,
    dw1: u32,
    dw2: u32,
    dw3: u32,
}

struct NvmeQueue {
    sq_phys: u64,
    cq_phys: u64,
    sq_tail: usize,
    cq_head: usize,
    cq_phase: bool,
    next_cid: u16,
    sq_db: u64,
    cq_db: u64,
}

impl NvmeQueue {
    fn submit(&mut self, mut cmd: NvmeCmd) -> u16 {
        let cid = self.next_cid;
        self.next_cid = self.next_cid.wrapping_add(1);
        cmd.cdw0 = (cmd.cdw0 & 0xFFFF) | ((cid as u32) << 16);

        unsafe {
            let sq_slot = (self.sq_phys as *mut NvmeCmd).add(self.sq_tail);
            sq_slot.write_volatile(cmd);
        }
        self.sq_tail = (self.sq_tail + 1) % Q_DEPTH;
        fence(Ordering::SeqCst);
        unsafe {
            (self.sq_db as *mut u32).write_volatile(self.sq_tail as u32);
        }

        cid
    }

    fn completion(&mut self, cid: u16) -> Option<Result<u32, &'static str>> {
        let cqe = unsafe { ((self.cq_phys as *const NvmeCqe).add(self.cq_head)).read_volatile() };
        if ((cqe.dw3 >> 16) & 1 != 0) != self.cq_phase {
            return None;
        }
        self.cq_head += 1;
        if self.cq_head == Q_DEPTH {
            self.cq_head = 0;
            self.cq_phase = !self.cq_phase;
        }
        fence(Ordering::SeqCst);
        unsafe {
            (self.cq_db as *mut u32).write_volatile(self.cq_head as u32);
        }
        Some(if cqe.dw3 as u16 != cid {
            Err("unexpected NVMe completion")
        } else if (cqe.dw3 >> 17) != 0 {
            Err("NVMe command failed")
        } else {
            Ok(cqe.dw0)
        })
    }

    fn submit_and_wait(&mut self, cmd: NvmeCmd, timeout_ms: u64) -> Result<u32, &'static str> {
        let cid = self.submit(cmd);
        let deadline = cpu::now_nanos() + timeout_ms * 1_000_000;
        loop {
            if let Some(result) = self.completion(cid) {
                return result;
            }
            if cpu::now_nanos() >= deadline {
                return Err("NVMe command timeout");
            }
            core::hint::spin_loop();
        }
    }
}

struct NvmeController {
    pci_loc: (u8, u8, u8),
    bar0: u64,
    model: String,
    serial: String,
    firmware: String,
    max_xfer_bytes: usize,
    admin_q: NvmeQueue,
    admin_buf_phys: u64,
    io_q: NvmeQueue,
    background: background::Slot,
    prp_list_phys: u64,
    bounce_phys: u64,
}

impl NvmeController {
    /// Reads `sector_count` sectors starting at `lba` directly into 4 KiB-aligned `dst_phys`.
    fn read_sectors_aligned_phys(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut lba: u64,
        mut remaining_sectors: usize,
        mut dst_phys: u64,
    ) -> Result<(), &'static str> {
        let max_sectors = (self.max_xfer_bytes / sector_size).max(1).min(512 * 1024 / sector_size);
        while remaining_sectors > 0 {
            let chunk_sectors = remaining_sectors.min(max_sectors);
            let chunk_bytes = chunk_sectors * sector_size;
            let n_pages = (chunk_bytes + 4095) / 4096;

            let prp1 = dst_phys;
            let prp2 = if n_pages <= 1 {
                0
            } else if n_pages == 2 {
                dst_phys + 4096
            } else {
                // Fill PRP List with pages 1..n_pages
                let list_ptr = self.prp_list_phys as *mut u64;
                for i in 0..(n_pages - 1) {
                    unsafe {
                        list_ptr.add(i).write_volatile(dst_phys + ((i + 1) as u64) * 4096);
                    }
                }
                fence(Ordering::SeqCst);
                self.prp_list_phys
            };

            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x02; // NVM Read
            cmd.nsid = nsid;
            cmd.prp1 = prp1;
            cmd.prp2 = prp2;
            cmd.cdw10 = lba as u32;
            cmd.cdw11 = (lba >> 32) as u32;
            cmd.cdw12 = (chunk_sectors - 1) as u32;

            self.io_q.submit_and_wait(cmd, 5_000)?;

            lba += chunk_sectors as u64;
            remaining_sectors -= chunk_sectors;
            dst_phys += chunk_bytes as u64;
        }
        Ok(())
    }

    /// Writes `sector_count` sectors starting at `lba` from 4 KiB-aligned identity-mapped `src_phys`.
    fn write_sectors_aligned_phys(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut lba: u64,
        mut remaining_sectors: usize,
        mut src_phys: u64,
    ) -> Result<(), &'static str> {
        let max_sectors = (self.max_xfer_bytes / sector_size).max(1).min(512 * 1024 / sector_size);
        while remaining_sectors > 0 {
            let chunk_sectors = remaining_sectors.min(max_sectors);
            let chunk_bytes = chunk_sectors * sector_size;
            let n_pages = (chunk_bytes + 4095) / 4096;

            let prp1 = src_phys;
            let prp2 = if n_pages <= 1 {
                0
            } else if n_pages == 2 {
                src_phys + 4096
            } else {
                let list_ptr = self.prp_list_phys as *mut u64;
                for i in 0..(n_pages - 1) {
                    unsafe {
                        list_ptr.add(i).write_volatile(src_phys + ((i + 1) as u64) * 4096);
                    }
                }
                fence(Ordering::SeqCst);
                self.prp_list_phys
            };

            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x01; // NVM Write
            cmd.nsid = nsid;
            cmd.prp1 = prp1;
            cmd.prp2 = prp2;
            cmd.cdw10 = lba as u32;
            cmd.cdw11 = (lba >> 32) as u32;
            cmd.cdw12 = (chunk_sectors - 1) as u32;

            fence(Ordering::SeqCst);
            self.io_q.submit_and_wait(cmd, 5_000)?;

            lba += chunk_sectors as u64;
            remaining_sectors -= chunk_sectors;
            src_phys += chunk_bytes as u64;
        }
        Ok(())
    }

    fn flush_ns(&mut self, nsid: u32) -> Result<(), &'static str> {
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x00; // NVM Flush
        cmd.nsid = nsid;
        self.io_q.submit_and_wait(cmd, 3_000).map(|_| ())
    }

    fn write_bytes_bounce(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut byte_off: u64,
        mut src: &[u8],
    ) -> Result<(), &'static str> {
        let ss = sector_size as u64;
        let max_bounce_sectors = (BOUNCE_BYTES / sector_size).min(self.max_xfer_bytes / sector_size).max(1);
        while !src.is_empty() {
            let lba = byte_off / ss;
            let in_sec = (byte_off % ss) as usize;
            let need_sectors = ((in_sec + src.len() + sector_size - 1) / sector_size)
                .min(max_bounce_sectors)
                .max(1);
            let total_span = need_sectors * sector_size;
            let take = src.len().min(total_span - in_sec);
            // Read-modify-write whenever the write doesn't cover whole sectors cleanly
            if in_sec != 0 || take != total_span {
                self.read_sectors_aligned_phys(nsid, sector_size, lba, need_sectors, self.bounce_phys)?;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (self.bounce_phys as *mut u8).add(in_sec),
                    take,
                );
            }
            self.write_sectors_aligned_phys(nsid, sector_size, lba, need_sectors, self.bounce_phys)?;
            byte_off += take as u64;
            src = &src[take..];
        }
        self.flush_ns(nsid)
    }

    fn read_bytes_phys(
        &mut self,
        nsid: u32,
        sector_size: usize,
        mut byte_off: u64,
        mut dst_phys: u64,
        mut remaining: usize,
    ) -> Result<(), &'static str> {
        let ss = sector_size as u64;
        // Only lower-half identity-mapped physical addresses (< 512 GiB) may be handed
        // directly to PCIe NVMe PRP registers; higher-half kernel stack pointers MUST
        // transfer through the identity-mapped DMA bounce buffer.
        let is_identity_phys = dst_phys < (512u64 << 30);
        while remaining > 0 {
            let lba = byte_off / ss;
            let in_sec = (byte_off % ss) as usize;

            // Fast zero-copy DMA path when disk offset, destination, and chunk size align!
            if is_identity_phys && in_sec == 0 && (dst_phys & 0xFFF) == 0 && remaining >= 4096 {
                let max_bytes = self.max_xfer_bytes.min(remaining) & !0xFFF;
                let take_sectors = max_bytes / sector_size;
                if take_sectors > 0 {
                    let take_bytes = take_sectors * sector_size;
                    self.read_sectors_aligned_phys(nsid, sector_size, lba, take_sectors, dst_phys)?;
                    byte_off += take_bytes as u64;
                    dst_phys += take_bytes as u64;
                    remaining -= take_bytes;
                    continue;
                }
            }

            // Buffered bounce path for unaligned metadata/tail reads.
            let max_bounce_sectors = (BOUNCE_BYTES / sector_size).min(self.max_xfer_bytes / sector_size).max(1);
            let need_sectors = ((in_sec + remaining + sector_size - 1) / sector_size)
                .min(max_bounce_sectors)
                .max(1);
            self.read_sectors_aligned_phys(nsid, sector_size, lba, need_sectors, self.bounce_phys)?;
            let avail = need_sectors * sector_size - in_sec;
            let take = remaining.min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.bounce_phys as *const u8).add(in_sec),
                    dst_phys as *mut u8,
                    take,
                );
            }
            byte_off += take as u64;
            dst_phys += take as u64;
            remaining -= take;
        }
        Ok(())
    }
}

struct NvmeNamespace {
    ctrl_idx: usize,
    nsid: u32,
    sector_size: usize,
    total_sectors: u64,
}

static mut PCI_DEVICES: Vec<PciDeviceInfo> = Vec::new();
static mut NVME_CTRLS: Vec<NvmeController> = Vec::new();
static mut NVME_DISKS: Vec<NvmeNamespace> = Vec::new();

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags)) };
    val
}

pub(crate) fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inl(PCI_CONFIG_DATA)
    }
}

pub(crate) fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outl(PCI_CONFIG_DATA, val);
    }
}

/// Clears PCI Bus Master Enable (`bit 2`) and sets Interrupt Disable (`bit 10`)
/// without writing `1` to upper-16 W1C PCI Status bits.
pub(crate) fn pci_disable_bus_master(bus: u8, dev: u8, func: u8) {
    let cmd = pci_read32(bus, dev, func, 0x04) & 0x0000_FFFF;
    pci_write32(bus, dev, func, 0x04, (cmd & !0x0004) | 0x0400);
}

/// Sends NVMe normal shutdown notification (`CC.SHN = 0b01`) to every active controller,
/// waits bounded for `CSTS.SHST == 0b10`, and disables PCI bus-master DMA before reboot.
pub fn shutdown() {
    unsafe {
        let ctrls = &*(&raw const NVME_CTRLS);
        for c in ctrls {
            let cc_addr = c.bar0 + 0x14;
            let csts_addr = c.bar0 + 0x1C;
            let cc = rd32(cc_addr);
            if (cc & 1) != 0 {
                wr32(cc_addr, (cc & !(3 << 14)) | (1 << 14));
                let dl = cpu::now_nanos().saturating_add(250_000_000);
                while cpu::now_nanos() < dl {
                    if ((rd32(csts_addr) >> 2) & 3) == 2 {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
            pci_disable_bus_master(c.pci_loc.0, c.pci_loc.1, c.pci_loc.2);
        }
    }
}

#[inline]
fn rd32(addr: u64) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

#[inline]
fn wr32(addr: u64, val: u32) {
    unsafe { (addr as *mut u32).write_volatile(val) };
}

#[inline]
fn rd64(addr: u64) -> u64 {
    let lo = rd32(addr) as u64;
    let hi = rd32(addr + 4) as u64;
    lo | (hi << 32)
}

#[inline]
fn wr64(addr: u64, val: u64) {
    wr32(addr, val as u32);
    wr32(addr + 4, (val >> 32) as u32);
}

fn scan_pci_bus() -> Vec<PciDeviceInfo> {
    let mut list = Vec::new();
    for bus in 0..=255u8 {
        for dev in 0..32u8 {
            for func in 0..8u8 {
                let id = pci_read32(bus, dev, func, 0x00);
                if id == 0xFFFF_FFFF || id == 0 {
                    if func == 0 {
                        break;
                    }
                    continue;
                }
                let class_reg = pci_read32(bus, dev, func, 0x08);
                let class = (class_reg >> 24) as u8;
                let subclass = ((class_reg >> 16) & 0xFF) as u8;
                let prog_if = ((class_reg >> 8) & 0xFF) as u8;

                let bar0_lo = pci_read32(bus, dev, func, 0x10);
                let is_io = (bar0_lo & 1) != 0;
                let bar0 = if is_io {
                    (bar0_lo & !0x3) as u64
                } else {
                    let is_64 = ((bar0_lo >> 1) & 0x3) == 2;
                    let bar0_hi = if is_64 {
                        pci_read32(bus, dev, func, 0x14)
                    } else {
                        0
                    };
                    ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64)
                };

                list.push(PciDeviceInfo {
                    bus,
                    dev,
                    func,
                    vendor: (id & 0xFFFF) as u16,
                    device: (id >> 16) as u16,
                    class,
                    subclass,
                    prog_if,
                    bar0,
                });

                if func == 0 {
                    let hdr = (pci_read32(bus, dev, 0, 0x0C) >> 16) as u8;
                    if (hdr & 0x80) == 0 {
                        break;
                    }
                }
            }
        }
    }
    list
}

fn init_one_nvme(
    pci: &PciDeviceInfo,
    pml4_phys: u64,
) -> Option<(NvmeController, Vec<(u32, usize, u64)>)> {
    if pci.bar0 == 0 {
        return None;
    }
    // Enable Memory Space (bit 1), Bus Master (bit 2), Interrupt Disable (bit 10)
    let cmd = pci_read32(pci.bus, pci.dev, pci.func, 0x04);
    pci_write32(pci.bus, pci.dev, pci.func, 0x04, (cmd | 0x0406) & !0x0001);

    // Map 16 KiB of NVMe MMIO BAR0 as Uncacheable (PAT UC)
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 16 * 1024, cpu::PAT_UC_BITS);
    let bar = pci.bar0;

    let cap = rd64(bar + 0x00);
    if cap == 0 || cap == u64::MAX {
        return None;
    }
    let dstrd = ((cap >> 32) & 0xF) as usize;
    let db_stride = (4usize << dstrd) as u64;
    let to_ms = (((cap >> 24) & 0xFF) as u64).max(2) * 500;

    // 1. Disable controller (CC.EN = 0) and wait for CSTS.RDY = 0
    let cc = rd32(bar + 0x14);
    if (cc & 1) != 0 {
        wr32(bar + 0x14, cc & !1);
    }
    let deadline = cpu::now_nanos() + to_ms * 1_000_000;
    while (rd32(bar + 0x1C) & 1) != 0 {
        if cpu::now_nanos() >= deadline {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} disable timeout",
                pci.bus,
                pci.dev,
                pci.func
            );
            return None;
        }
        cpu::busy_wait_us(500);
    }

    // 2. Allocate Admin + I/O queues and DMA buffers
    let asq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let acq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iosq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iocq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let id_buf = mem::alloc_dma_zeroed(4096, 4096)?;
    let prp_list_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bounce_phys = mem::alloc_dma_zeroed(BOUNCE_BYTES, 4096)?;

    // 3. Configure AQA, ASQ, ACQ and enable controller (CC.EN = 1, MPS=0, IOSQES=6, IOCQES=4)
    let aqa = (((Q_DEPTH - 1) as u32) << 16) | ((Q_DEPTH - 1) as u32);
    wr32(bar + 0x24, aqa);
    wr64(bar + 0x28, asq_phys);
    wr64(bar + 0x30, acq_phys);
    wr32(bar + 0x14, (4 << 20) | (6 << 16) | 1);

    let deadline = cpu::now_nanos() + to_ms * 1_000_000;
    loop {
        let csts = rd32(bar + 0x1C);
        if (csts & 2) != 0 {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} fatal status CSTS={:#x}",
                pci.bus,
                pci.dev,
                pci.func,
                csts
            );
            return None;
        }
        if (csts & 1) != 0 {
            break;
        }
        if cpu::now_nanos() >= deadline {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} ready timeout",
                pci.bus,
                pci.dev,
                pci.func
            );
            return None;
        }
        cpu::busy_wait_us(500);
    }

    let mut admin_q = NvmeQueue {
        sq_phys: asq_phys,
        cq_phys: acq_phys,
        sq_tail: 0,
        cq_head: 0,
        cq_phase: true,
        next_cid: 1,
        sq_db: bar + 0x1000,
        cq_db: bar + 0x1000 + db_stride,
    };

    // 4. Identify Controller (opc=0x06, CNS=1)
    let mut id_ctrl = NvmeCmd::ZERO;
    id_ctrl.cdw0 = 0x06;
    id_ctrl.prp1 = id_buf;
    id_ctrl.cdw10 = 1;
    if admin_q.submit_and_wait(id_ctrl, 3_000).is_err() {
        return None;
    }

    let id_bytes = unsafe { core::slice::from_raw_parts(id_buf as *const u8, 4096) };
    let serial = String::from(core::str::from_utf8(&id_bytes[4..24]).unwrap_or("").trim());
    let model = core::str::from_utf8(&id_bytes[24..64])
        .unwrap_or("NVMe SSD")
        .trim();
    let model_str = String::from(if model.is_empty() { "NVMe SSD" } else { model });
    let firmware = String::from(core::str::from_utf8(&id_bytes[64..72]).unwrap_or("").trim());
    let mdts = id_bytes[77];
    let max_xfer_bytes = if mdts > 0 {
        (4096usize << (mdts.min(8) as usize)).min(512 * 1024)
    } else {
        256 * 1024
    };
    let nn = u32::from_le_bytes([id_bytes[516], id_bytes[517], id_bytes[518], id_bytes[519]])
        .clamp(1, 8);

    // 5. Set Features: Number of Queues (opc=0x09, FID=0x07, request 1 SQ + 1 CQ)
    // Required by strict NVMe 1.4/2.0 controllers (e.g. Samsung 9100 PRO / Realtek)
    // before Create I/O CQ/SQ.
    let mut set_nq = NvmeCmd::ZERO;
    set_nq.cdw0 = 0x09;
    set_nq.cdw10 = 0x07; // FID = Number of Queues
    set_nq.cdw11 = 0; // NSQR=0 (1 SQ), NCQR=0 (1 CQ)
    let _ = admin_q.submit_and_wait(set_nq, 2_000);

    // 6. Create I/O Completion Queue 1 (opc=0x05) and I/O Submission Queue 1 (opc=0x01)
    let mut mk_cq = NvmeCmd::ZERO;
    mk_cq.cdw0 = 0x05;
    mk_cq.prp1 = iocq_phys;
    mk_cq.cdw10 = (((Q_DEPTH - 1) as u32) << 16) | 1;
    mk_cq.cdw11 = 1; // PC=1, IEN=0
    if admin_q.submit_and_wait(mk_cq, 3_000).is_err() {
        return None;
    }

    let mut mk_sq = NvmeCmd::ZERO;
    mk_sq.cdw0 = 0x01;
    mk_sq.prp1 = iosq_phys;
    mk_sq.cdw10 = (((Q_DEPTH - 1) as u32) << 16) | 1;
    mk_sq.cdw11 = (1 << 16) | 1; // CQID=1, PC=1
    if admin_q.submit_and_wait(mk_sq, 3_000).is_err() {
        return None;
    }

    // 6. Identify active Namespaces (1..=nn)
    let mut namespaces = Vec::new();
    for nsid in 1..=nn {
        unsafe { core::ptr::write_bytes(id_buf as *mut u8, 0, 4096) };
        let mut id_ns = NvmeCmd::ZERO;
        id_ns.cdw0 = 0x06;
        id_ns.nsid = nsid;
        id_ns.prp1 = id_buf;
        id_ns.cdw10 = 0; // CNS=0 Identify Namespace
        if admin_q.submit_and_wait(id_ns, 2_000).is_err() {
            continue;
        }
        let ns_bytes = unsafe { core::slice::from_raw_parts(id_buf as *const u8, 4096) };
        let nsze = u64::from_le_bytes([
            ns_bytes[0],
            ns_bytes[1],
            ns_bytes[2],
            ns_bytes[3],
            ns_bytes[4],
            ns_bytes[5],
            ns_bytes[6],
            ns_bytes[7],
        ]);
        if nsze == 0 {
            continue;
        }
        let flbas = (ns_bytes[26] & 0x0F) as usize;
        let lbads = ns_bytes[128 + flbas * 4 + 2];
        if !(9..=12).contains(&lbads) {
            continue;
        }
        let sector_size = 1usize << lbads;
        let size_gib = (nsze as u128 * sector_size as u128) / (1024 * 1024 * 1024);
        kprintln!(
            "[nvme] {:02x}:{:02x}.{} '{}' NS{} ({} GiB, {}B sectors, max_xfer={}KiB)",
            pci.bus,
            pci.dev,
            pci.func,
            model_str,
            nsid,
            size_gib,
            sector_size,
            max_xfer_bytes / 1024
        );
        namespaces.push((nsid, sector_size, nsze));
    }

    if namespaces.is_empty() {
        return None;
    }

    let io_q = NvmeQueue {
        sq_phys: iosq_phys,
        cq_phys: iocq_phys,
        sq_tail: 0,
        cq_head: 0,
        cq_phase: true,
        next_cid: 1,
        sq_db: bar + 0x1000 + 2 * db_stride,
        cq_db: bar + 0x1000 + 3 * db_stride,
    };

    Some((
        NvmeController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            bar0: bar,
            model: model_str,
            serial,
            firmware,
            max_xfer_bytes,
            admin_q,
            admin_buf_phys: id_buf,
            io_q,
            background: background::Slot::default(),
            prp_list_phys,
            bounce_phys,
        },
        namespaces,
    ))
}

/// Enumerates all PCI devices and initializes every PCIe NVMe SSD controller.
/// Returns the number of active NVMe disk namespaces discovered.
pub fn init(pml4_phys: u64) -> usize {
    let all_pci = scan_pci_bus();
    let mut ctrls = Vec::new();
    let mut disks = Vec::new();

    for dev in &all_pci {
        if dev.class == 0x01 && dev.subclass == 0x08 && dev.prog_if == 0x02 {
            if let Some((ctrl, nss)) = init_one_nvme(dev, pml4_phys) {
                let ctrl_idx = ctrls.len();
                ctrls.push(ctrl);
                for (nsid, sector_size, total_sectors) in nss {
                    disks.push(NvmeNamespace {
                        ctrl_idx,
                        nsid,
                        sector_size,
                        total_sectors,
                    });
                }
            }
        }
    }

    let disk_count = disks.len();
    kprintln!(
        "[nvme] PCI scan: {} devices | {} NVMe controller(s), {} namespace(s)",
        all_pci.len(),
        ctrls.len(),
        disk_count
    );

    unsafe {
        PCI_DEVICES = all_pci;
        NVME_CTRLS = ctrls;
        NVME_DISKS = disks;
    }
    disk_count
}

pub fn pci_devices() -> Vec<PciDeviceInfo> {
    unsafe { (*(&raw const PCI_DEVICES)).clone() }
}

pub fn disk_count() -> usize {
    unsafe { (*(&raw const NVME_DISKS)).len() }
}

pub fn disk_info(disk_idx: usize) -> Option<NvmeDiskInfo> {
    unsafe {
        let disks = &*(&raw const NVME_DISKS);
        let ctrls = &*(&raw const NVME_CTRLS);
        let d = disks.get(disk_idx)?;
        let c = ctrls.get(d.ctrl_idx)?;
        Some(NvmeDiskInfo {
            disk_idx,
            model: c.model.clone(),
            nsid: d.nsid,
            sector_size: d.sector_size,
            total_sectors: d.total_sectors,
            pci_loc: c.pci_loc,
        })
    }
}

pub fn read_bytes(disk_idx: usize, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    if dst.is_empty() {
        return Ok(());
    }
    read_bytes_phys(disk_idx, byte_offset, dst.as_mut_ptr() as u64, dst.len())
}

/// Writes bytes to an NVMe namespace (read-modify-write via bounce buffer + NVM Flush).
pub fn write_bytes(disk_idx: usize, byte_offset: u64, src: &[u8]) -> Result<(), &'static str> {
    if src.is_empty() {
        return Ok(());
    }
    unsafe {
        let disks = &*(&raw const NVME_DISKS);
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        let d = disks.get(disk_idx).ok_or("invalid NVMe disk index")?;
        let total_bytes = d.total_sectors.saturating_mul(d.sector_size as u64);
        if byte_offset.saturating_add(src.len() as u64) > total_bytes {
            return Err("NVMe write past end of disk");
        }
        let c = ctrls.get_mut(d.ctrl_idx).ok_or("invalid NVMe controller")?;
        c.prepare_sync()?;
        c.write_bytes_bounce(d.nsid, d.sector_size, byte_offset, src)
    }
}

#[derive(Clone, Debug)]
pub struct GptPartition {
    pub disk_idx: usize,
    pub part_num: usize,
    pub kind: &'static str,
    pub start_lba: u64,
    pub sector_size: usize,
}

/// Enumerates all GPT partitions across every NVMe namespace.
pub fn gpt_partitions() -> Vec<GptPartition> {
    let mut parts = Vec::new();
    let count = disk_count();
    for di in 0..count {
        let Some(info) = disk_info(di) else {
            continue;
        };
        let mut hdr = vec![0u8; info.sector_size];
        if read_bytes(di, info.sector_size as u64, &mut hdr).is_err() || &hdr[0..8] != b"EFI PART" {
            continue;
        }
        let part_lba = le_u128_lo(&hdr[72..80]);
        let num_parts = u32::from_le_bytes([hdr[80], hdr[81], hdr[82], hdr[83]]).min(32) as usize;
        let entry_sz = u32::from_le_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]).clamp(128, 512) as usize;
        let mut entries = vec![0u8; num_parts * entry_sz];
        if read_bytes(di, part_lba * info.sector_size as u64, &mut entries).is_err() {
            continue;
        }
        for p in 0..num_parts {
            let e = &entries[p * entry_sz..(p + 1) * entry_sz];
            if e[0..16].iter().all(|&x| x == 0) {
                continue;
            }
            let kind = decode_gpt_type_guid(&e[0..16]);
            let start_lba = le_u128_lo(&e[32..40]);
            parts.push(GptPartition {
                disk_idx: di,
                part_num: p + 1,
                kind,
                start_lba,
                sector_size: info.sector_size,
            });
        }
    }
    parts
}

pub fn read_bytes_phys(
    disk_idx: usize,
    byte_offset: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    if len == 0 {
        return Ok(());
    }
    unsafe {
        let disks = &*(&raw const NVME_DISKS);
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        let d = disks.get(disk_idx).ok_or("invalid NVMe disk index")?;
        let total_bytes = d.total_sectors.saturating_mul(d.sector_size as u64);
        if byte_offset.saturating_add(len as u64) > total_bytes {
            return Err("NVMe read past end of disk");
        }
        let c = ctrls.get_mut(d.ctrl_idx).ok_or("invalid NVMe controller")?;
        c.prepare_sync()?;
        c.read_bytes_phys(d.nsid, d.sector_size, byte_offset, dst_phys, len)
    }
}

fn le_u128_lo(bytes: &[u8]) -> u64 {
    if bytes.len() < 8 {
        return 0;
    }
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn decode_gpt_type_guid(g: &[u8]) -> &'static str {
    if g.len() < 16 {
        return "Unknown";
    }
    // Standard GPT Partition Type GUIDs (mixed-endian binary representation)
    const EFI_SYS: [u8; 16] = [
        0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
    ];
    const LINUX_FS: [u8; 16] = [
        0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
    ];
    const LINUX_SWAP: [u8; 16] = [
        0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F, 0x4F,
    ];
    const MS_BASIC: [u8; 16] = [
        0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
    ];
    const MS_RES: [u8; 16] = [
        0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02, 0x15, 0xAE,
    ];
    const MS_RECOV: [u8; 16] = [
        0xA4, 0xBB, 0x94, 0xDE, 0xD1, 0x06, 0x40, 0x4D, 0xA1, 0x6A, 0xBF, 0xD5, 0x01, 0x79, 0xD6, 0xAC,
    ];
    if g == EFI_SYS {
        "EFI System"
    } else if g == LINUX_FS {
        "Linux Data"
    } else if g == LINUX_SWAP {
        "Linux Swap"
    } else if g == MS_BASIC {
        "Windows/NTFS"
    } else if g == MS_RES {
        "MS Reserved"
    } else if g == MS_RECOV {
        "Win Recovery"
    } else {
        "GPT Part"
    }
}

/// Sends NVMe Admin Command `0x02` (`Get Log Page`, LID `0x02` SMART / Health Information)
/// directly to every NVMe controller and reads GPT partition tables across all namespaces.
pub fn smart_and_gpt_report() -> String {
    let mut out = String::new();
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        let disks = &*(&raw const NVME_DISKS);
        if ctrls.is_empty() {
            return String::from("no NVMe controllers present");
        }
        out.push_str(&format!("NVMe SMART & Storage Audit ({} ctrl / {} ns):\n", ctrls.len(), disks.len()));
        for (ci, c) in ctrls.iter_mut().enumerate() {
            core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, 512);
            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x02; // Admin Get Log Page
            cmd.nsid = 0xFFFF_FFFF; // Controller-level SMART log
            cmd.prp1 = c.admin_buf_phys;
            cmd.cdw10 = (127u32 << 16) | 0x02; // NUMDL=127 (128 dwords = 512 B), LID=0x02 (SMART)
            let smart_res = c.admin_q.submit_and_wait(cmd, 2_000);
            out.push_str(&format!(
                "  [nvme{}] {:02x}:{:02x}.{} '{}' fw='{}' sn='{}'\n",
                ci, c.pci_loc.0, c.pci_loc.1, c.pci_loc.2, c.model, c.firmware, c.serial
            ));
            if smart_res.is_ok() {
                let b = core::slice::from_raw_parts(c.admin_buf_phys as *const u8, 512);
                let crit = b[0];
                let temp_k = u16::from_le_bytes([b[1], b[2]]);
                let temp_c = (temp_k as i32) - 273;
                let spare = b[3];
                let spare_th = b[4];
                let used_pct = b[5];
                // NVMe Data Units = 512,000 bytes per unit -> GiB = units * 512000 / 1073741824
                let read_gib = (le_u128_lo(&b[32..48]) as u128 * 512_000) / (1024 * 1024 * 1024);
                let write_gib = (le_u128_lo(&b[48..64]) as u128 * 512_000) / (1024 * 1024 * 1024);
                let power_cycles = le_u128_lo(&b[112..128]);
                let power_hrs = le_u128_lo(&b[128..144]);
                let unsafe_sd = le_u128_lo(&b[144..160]);
                let media_err = le_u128_lo(&b[160..176]);
                let err_logs = le_u128_lo(&b[176..192]);
                out.push_str(&format!(
                    "    SMART: crit={:#x} temp={}C spare={}% (thr {}%) wear={}% | read={}GiB written={}GiB | hrs={} cyc={} unsafe={} media_err={} err_log={}\n",
                    crit, temp_c, spare, spare_th, used_pct, read_gib, write_gib, power_hrs, power_cycles, unsafe_sd, media_err, err_logs
                ));
            } else {
                out.push_str("    SMART: unavailable\n");
            }
        }
        // Read GPT partition tables on each namespace
        for (di, d) in disks.iter().enumerate() {
            let total_gib = (d.total_sectors as u128 * d.sector_size as u128) / (1024 * 1024 * 1024);
            out.push_str(&format!(
                "  Disk {} (nvme{}n{}, {} GiB, {}B/sec):\n",
                di, d.ctrl_idx, d.nsid, total_gib, d.sector_size
            ));
            let mut hdr = vec![0u8; d.sector_size];
            if read_bytes(di, d.sector_size as u64, &mut hdr).is_ok() && &hdr[0..8] == b"EFI PART" {
                let part_lba = le_u128_lo(&hdr[72..80]);
                let num_parts = u32::from_le_bytes([hdr[80], hdr[81], hdr[82], hdr[83]]).min(32) as usize;
                let entry_sz = u32::from_le_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]).clamp(128, 512) as usize;
                let mut entries = vec![0u8; num_parts * entry_sz];
                if read_bytes(di, part_lba * d.sector_size as u64, &mut entries).is_ok() {
                    for p in 0..num_parts {
                        let e = &entries[p * entry_sz..(p + 1) * entry_sz];
                        if e[0..16].iter().all(|&x| x == 0) {
                            continue;
                        }
                        let kind = decode_gpt_type_guid(&e[0..16]);
                        let s_lba = le_u128_lo(&e[32..40]);
                        let e_lba = le_u128_lo(&e[40..48]);
                        let mib = ((e_lba.saturating_sub(s_lba) + 1) as u128 * d.sector_size as u128) / (1024 * 1024);
                        let mut name = String::new();
                        for ch_i in 0..36 {
                            let off = 56 + ch_i * 2;
                            if off + 1 >= e.len() {
                                break;
                            }
                            let code = u16::from_le_bytes([e[off], e[off + 1]]);
                            if code == 0 {
                                break;
                            }
                            if (0x20..=0x7E).contains(&code) {
                                name.push(code as u8 as char);
                            }
                        }
                        out.push_str(&format!(
                            "    p{}: {:12} {:>7} MiB (LBA {}..{}) '{}'\n",
                            p + 1,
                            kind,
                            mib,
                            s_lba,
                            e_lba,
                            name
                        ));
                    }
                }
            } else {
                out.push_str("    (no GPT header at LBA 1)\n");
            }
        }
    }
    out
}

/// Returns concise prioritized SMART triage alerts for every NVMe controller.
pub fn smart_alerts() -> Vec<String> {
    let mut alerts = Vec::new();
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        for (ci, c) in ctrls.iter_mut().enumerate() {
            core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, 512);
            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x02;
            cmd.nsid = 0xFFFF_FFFF;
            cmd.prp1 = c.admin_buf_phys;
            cmd.cdw10 = (127u32 << 16) | 0x02;
            if c.admin_q.submit_and_wait(cmd, 2_000).is_err() {
                alerts.push(format!("[WARN] nvme{} '{}': SMART log unavailable", ci, c.model));
                continue;
            }
            let b = core::slice::from_raw_parts(c.admin_buf_phys as *const u8, 512);
            let crit = b[0];
            let temp_c = (u16::from_le_bytes([b[1], b[2]]) as i32) - 273;
            let spare = b[3];
            let spare_th = b[4];
            let wear = b[5];
            let media_err = le_u128_lo(&b[160..176]);
            let err_logs = le_u128_lo(&b[176..192]);
            if crit != 0 || media_err > 0 || spare <= spare_th {
                alerts.push(format!(
                    "[CRITICAL] nvme{} '{}': crit={:#x} media_err={} err_log={} spare={}% (thr {}%) wear={}% temp={}C",
                    ci, c.model, crit, media_err, err_logs, spare, spare_th, wear, temp_c
                ));
            } else if err_logs > 0 || temp_c >= 70 || wear >= 80 {
                alerts.push(format!(
                    "[WARN] nvme{} '{}': err_log={} wear={}% temp={}C spare={}%",
                    ci, c.model, err_logs, wear, temp_c, spare
                ));
            } else {
                alerts.push(format!(
                    "[OK] nvme{} '{}': healthy (temp={}C spare={}% wear={}% media_err=0)",
                    ci, c.model, temp_c, spare, wear
                ));
            }
        }
    }
    alerts
}

/// Reads NVMe Admin Log Page `0x01` (Error Information Log) across one or all controllers,
/// decoding exact failing LBAs, command IDs, namespaces, and NVMe status codes.
pub fn error_log_report(ctrl_filter: Option<usize>) -> String {
    let mut out = String::from("NVMe Error Information Log (Admin Log Page 0x01):\n");
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        if ctrls.is_empty() {
            return String::from("no NVMe controllers present");
        }
        for (ci, c) in ctrls.iter_mut().enumerate() {
            if let Some(f) = ctrl_filter
                && f != ci
            {
                continue;
            }
            // Read up to 16 entries * 64 bytes = 1024 bytes (256 dwords -> NUMDL = 255)
            core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, 1024);
            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x02; // Get Log Page
            cmd.nsid = 0xFFFF_FFFF;
            cmd.prp1 = c.admin_buf_phys;
            cmd.cdw10 = (255u32 << 16) | 0x01; // 256 dwords, LID=0x01
            out.push_str(&format!("  [nvme{}] '{}':\n", ci, c.model));
            if c.admin_q.submit_and_wait(cmd, 2_000).is_err() {
                out.push_str("    error log page 0x01 unavailable\n");
                continue;
            }
            let raw = core::slice::from_raw_parts(c.admin_buf_phys as *const u8, 1024);
            let mut shown = 0usize;
            for idx in 0..16usize {
                let e = &raw[idx * 64..(idx + 1) * 64];
                let err_cnt = le_u128_lo(&e[0..8]);
                if err_cnt == 0 {
                    continue;
                }
                let sqid = u16::from_le_bytes([e[8], e[9]]);
                let cmdid = u16::from_le_bytes([e[10], e[11]]);
                let status = u16::from_le_bytes([e[12], e[13]]) >> 1; // strip phase bit
                let sc = status & 0xFF;
                let sct = (status >> 8) & 0x7;
                let param_loc = u16::from_le_bytes([e[14], e[15]]);
                let lba = le_u128_lo(&e[16..24]);
                let nsid = u32::from_le_bytes([e[24], e[25], e[26], e[27]]);
                out.push_str(&format!(
                    "    #{} cnt={} ns={} lba={:#x} ({}) sct={} sc={:#04x} sq={} cid={} loc={:#x}\n",
                    idx, err_cnt, nsid, lba, lba, sct, sc, sqid, cmdid, param_loc
                ));
                shown += 1;
            }
            if shown == 0 {
                out.push_str("    0 logged error entries\n");
            }
        }
    }
    out
}

/// Triggers an NVMe Admin `Device Self-Test` command (`0x14`, Short=1 or Extended=2).
pub fn run_device_self_test(ctrl_idx: usize, extended: bool) -> Result<String, &'static str> {
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        let c = ctrls.get_mut(ctrl_idx).ok_or("invalid NVMe controller index")?;
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x14; // Device Self-Test
        cmd.nsid = 0xFFFF_FFFF;
        cmd.cdw10 = if extended { 2 } else { 1 };
        c.admin_q.submit_and_wait(cmd, 3_000)?;
        Ok(format!(
            "started {} NVMe Device Self-Test on nvme{} '{}' (poll with self_test_log)",
            if extended { "Extended" } else { "Short" },
            ctrl_idx,
            c.model
        ))
    }
}

/// Reads NVMe Admin Log Page `0x06` (Device Self-Test Log) for one or all controllers.
pub fn self_test_log_report(ctrl_filter: Option<usize>) -> String {
    let mut out = String::from("NVMe Device Self-Test Log (Admin Log Page 0x06):\n");
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        if ctrls.is_empty() {
            return String::from("no NVMe controllers present");
        }
        for (ci, c) in ctrls.iter_mut().enumerate() {
            if let Some(f) = ctrl_filter
                && f != ci
            {
                continue;
            }
            // Device Self-Test Log is 564 bytes (141 dwords -> NUMDL = 140)
            core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, 564);
            let mut cmd = NvmeCmd::ZERO;
            cmd.cdw0 = 0x02;
            cmd.nsid = 0xFFFF_FFFF;
            cmd.prp1 = c.admin_buf_phys;
            cmd.cdw10 = (140u32 << 16) | 0x06;
            out.push_str(&format!("  [nvme{}] '{}':\n", ci, c.model));
            if c.admin_q.submit_and_wait(cmd, 2_000).is_err() {
                out.push_str("    self-test log page 0x06 unsupported or unavailable\n");
                continue;
            }
            let b = core::slice::from_raw_parts(c.admin_buf_phys as *const u8, 564);
            let cur_op = b[0] & 0x0F;
            let cur_pct = b[1] & 0x7F;
            let op_s = match cur_op {
                0 => "idle",
                1 => "short-running",
                2 => "extended-running",
                _ => "other",
            };
            out.push_str(&format!("    current: {} ({}%)\n", op_s, cur_pct));
            let mut recs = 0usize;
            for r in 0..8usize {
                let off = 4 + r * 28;
                let st = b[off];
                let res = st & 0x0F;
                if res == 0x0F {
                    continue; // unused slot
                }
                let code = (st >> 4) & 0x0F;
                let seg = b[off + 1];
                let valid = b[off + 2];
                let poh = le_u128_lo(&b[off + 4..off + 12]);
                let flba = le_u128_lo(&b[off + 16..off + 24]);
                let res_s = match res {
                    0 => "PASS",
                    1 => "ABORTED",
                    2 => "ABORTED-RESET",
                    3 => "ABORTED-NS-REMOVED",
                    4 => "FAIL-UNKNOWN-SEG",
                    5 => "FAIL-KNOWN-SEG",
                    6 => "FAIL-ABORT-OTHER",
                    7 => "FAIL-SEGMENT",
                    _ => "OTHER",
                };
                out.push_str(&format!(
                    "    rec#{}: type={} result={} seg={} poh={}h",
                    r,
                    if code == 1 { "short" } else if code == 2 { "extended" } else { "vendor" },
                    res_s,
                    seg,
                    poh
                ));
                if (valid & 0x02) != 0 {
                    out.push_str(&format!(" fail_lba={:#x}", flba));
                }
                out.push('\n');
                recs += 1;
            }
            if recs == 0 {
                out.push_str("    no completed self-test records yet\n");
            }
        }
    }
    out
}
