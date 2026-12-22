//! Minimal NVMe 1.4 PCIe Controller (`01:08:02`) for OVMF `NvmExpressDxe` & Windows 11 `stornvme.sys`.
//!
//! Implementing standard NVMe Admin + I/O Submission/Completion Queues over guest PRP1/PRP2/PRP-List
//! DMA lets both EDK2 OVMF and Windows 11 boot straight from a CranOS disk image using inbox drivers
//! with zero slipstreamed storage drivers.

use alloc::vec;
use alloc::vec::Vec;

pub const VIRTUAL_NVME_BAR0_GPA: u64 = 0xC200_0000;
pub const VIRTUAL_NVME_BAR0_SIZE: u64 = 0x4000;
pub const NVME_SECTOR_BYTES: u64 = 512;

/// Backing storage interface for virtual NVMe namespaces (`NSID 1..=N`).
pub trait NvmeBackend {
    fn total_sectors(&self) -> u64;
    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool;
    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool;
    fn flush(&mut self) -> bool {
        true
    }
    fn namespace_count(&self) -> u32 {
        1
    }
    fn namespace_sectors(&self, nsid: u32) -> u64 {
        if nsid == 1 { self.total_sectors() } else { 0 }
    }
    fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
        nsid == 1 && self.read_sectors(lba, dst)
    }
    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        nsid == 1 && self.write_sectors(lba, src)
    }
}

/// Guest physical memory DMA interface for SQ/CQ/PRP reads and writes.
pub trait NvmeGuestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool;
    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool;
}

#[derive(Clone, Copy, Debug, Default)]
struct QueueState {
    base_gpa: u64,
    size: u16, // number of entries (1-based)
    head: u16,
    tail: u16,
    cq_idx: u16, // target CQ index (0-based into io_cq)
    phase: bool,
    ien: bool,
    enabled: bool,
}

impl QueueState {
    /// Returns true when a CQ can take one more entry. One slot always stays empty, because a
    /// ring with `head == tail` is an empty ring.
    fn has_room(&self) -> bool {
        self.enabled && self.size >= 2 && (self.tail + 1) % self.size != self.head
    }

    fn has_unread(&self) -> bool {
        self.enabled && self.head != self.tail
    }
}

const MAX_IO_QUEUES: usize = 4;
/// Largest 0-based queue size (`CAP.MQES`). A ring needs two entries, so zero is invalid.
const MQES: u32 = 63;
/// `CSTS.CFS`: the controller hit a fatal error and waits for a reset.
const CSTS_CFS: u32 = 1 << 1;
/// Command Specific status "Invalid Queue Size".
const INVALID_QUEUE_SIZE: u16 = 0x0102;

#[derive(Clone, Debug)]
pub struct VirtualNvme {
    ns_sectors: Vec<u64>,
    cc: u32,
    csts: u32,
    intms: u32,
    aqa: u32,
    asq: u64,
    acq: u64,
    admin_sq: QueueState,
    admin_cq: QueueState,
    io_sq: [QueueState; MAX_IO_QUEUES],
    io_cq: [QueueState; MAX_IO_QUEUES],
    next_sq: [usize; MAX_IO_QUEUES], // per CQ: the SQ index that takes the next free slot
    interrupting_cqe_posts: u64,
    pub irq_pending: bool,
}

impl VirtualNvme {
    pub fn new(total_sectors: u64) -> Self {
        Self::new_namespaces(vec![total_sectors])
    }

    pub fn new_namespaces(ns_sectors: Vec<u64>) -> Self {
        let cq_init = QueueState {
            phase: true,
            ..QueueState::default()
        };
        let ns_sectors = if ns_sectors.is_empty() {
            vec![0]
        } else {
            ns_sectors
        };
        Self {
            ns_sectors,
            cc: 0,
            csts: 0,
            intms: 0,
            aqa: 0,
            asq: 0,
            acq: 0,
            admin_sq: QueueState::default(),
            admin_cq: cq_init,
            io_sq: [QueueState::default(); MAX_IO_QUEUES],
            io_cq: [cq_init; MAX_IO_QUEUES],
            next_sq: [0; MAX_IO_QUEUES],
            interrupting_cqe_posts: 0,
            irq_pending: false,
        }
    }

    pub fn read32(&self, off: u64) -> u32 {
        // NVMe 1.4 CAP register:
        //   MQES=63 (64 entries), CQR=1, TO=10 (5s), DSTRD=0 (4B stride),
        //   CSS=1<<37 (NVM Command Set), MPSMIN=MPSMAX=0 (`prp_transfer` walks 4 KiB pages).
        let cap: u64 = u64::from(MQES) | (1u64 << 16) | (10u64 << 24) | (1u64 << 37);
        match off {
            0x00 => cap as u32,
            0x04 => (cap >> 32) as u32,
            0x08 => 0x0001_0400, // NVMe 1.4.0
            0x0C | 0x10 => self.intms,
            0x14 => self.cc,
            0x1C => self.csts,
            0x24 => self.aqa,
            0x28 => self.asq as u32,
            0x2C => (self.asq >> 32) as u32,
            0x30 => self.acq as u32,
            0x34 => (self.acq >> 32) as u32,
            _ => 0,
        }
    }

    fn has_unread_interrupting_cq(&self) -> bool {
        (self.csts & 1) != 0
            && (self.admin_cq.has_unread()
                || self.io_cq.iter().any(|q| q.ien && q.has_unread()))
    }

    /// Monotonic count of completions successfully written to an interrupting CQ (`Admin CQ` or
    /// an I/O CQ created with `CDW11.IEN = 1`). Used by PCI/MSI routing to detect genuine new
    /// completion events across both SQ and CQ head doorbells.
    pub const fn interrupting_cqe_posts(&self) -> u64 {
        self.interrupting_cqe_posts
    }

    /// Returns `true` when the controller is ready (`CSTS.RDY = 1`), vector 0 is unmasked
    /// (`INTMS` bit 0 clear), and at least one interrupting CQ has unread completions.
    pub fn irq_asserted(&self) -> bool {
        (self.intms & 1) == 0 && self.has_unread_interrupting_cq()
    }

    pub fn write32<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        off: u64,
        val: u32,
        mem: &mut M,
        backend: &mut B,
    ) {
        match off {
            0x0C => self.intms |= val,
            0x10 => self.intms &= !val,
            0x14 => {
                let was_en = (self.cc & 1) != 0;
                self.cc = val;
                let now_en = (val & 1) != 0;
                let asqs = ((self.aqa & 0x0FFF) + 1) as u16;
                let acqs = (((self.aqa >> 16) & 0x0FFF) + 1) as u16;
                if now_en && !was_en && (asqs < 2 || acqs < 2) {
                    // A one-entry ring can never carry a command or a completion.
                    self.csts = CSTS_CFS;
                    self.irq_pending = false;
                } else if now_en && !was_en {
                    self.admin_sq = QueueState {
                        base_gpa: self.asq & !0xFFF,
                        size: asqs,
                        head: 0,
                        tail: 0,
                        cq_idx: 0,
                        phase: true,
                        ien: false,
                        enabled: true,
                    };
                    self.admin_cq = QueueState {
                        base_gpa: self.acq & !0xFFF,
                        size: acqs,
                        head: 0,
                        tail: 0,
                        cq_idx: 0,
                        phase: true,
                        ien: true,
                        enabled: true,
                    };
                    self.next_sq = [0; MAX_IO_QUEUES];
                    self.irq_pending = false;
                    self.csts = 1; // RDY=1
                } else if !now_en {
                    self.csts = 0;
                    if was_en {
                        self.intms = 0;
                    }
                    self.irq_pending = false;
                    self.admin_sq = QueueState::default();
                    self.admin_cq = QueueState {
                        phase: true,
                        ..QueueState::default()
                    };
                    self.io_sq = [QueueState::default(); MAX_IO_QUEUES];
                    self.io_cq = [QueueState {
                        phase: true,
                        ..QueueState::default()
                    }; MAX_IO_QUEUES];
                    self.next_sq = [0; MAX_IO_QUEUES];
                }
                if ((val >> 14) & 3) != 0 {
                    // SHN requested -> immediately report shutdown complete (SHST=2).
                    self.csts = (self.csts & !0x0C) | 0x08;
                }
            }
            0x24 => self.aqa = val,
            0x28 => self.asq = (self.asq & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0xFFF),
            0x2C => self.asq = (self.asq & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32),
            0x30 => self.acq = (self.acq & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0xFFF),
            0x34 => self.acq = (self.acq & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32),
            // Doorbells (DSTRD = 0 => stride = 4 bytes: QID y -> SQ tail 0x1000+8y, CQ head 0x1004+8y)
            0x1000 => {
                if self.admin_sq.enabled && self.admin_sq.size > 0 {
                    self.admin_sq.tail = (val as u16) % self.admin_sq.size;
                    self.process_admin(mem);
                }
            }
            0x1004 => {
                if self.admin_cq.enabled && self.admin_cq.size > 0 {
                    self.admin_cq.head = (val as u16) % self.admin_cq.size;
                    self.process_admin(mem);
                    if !self.has_unread_interrupting_cq() {
                        self.irq_pending = false;
                    }
                }
            }
            0x1008..=0x1027 => {
                let rel = (off - 0x1008) as usize;
                let idx = rel / 8;
                let is_cq = (rel & 4) != 0;
                if idx < MAX_IO_QUEUES {
                    if is_cq {
                        if self.io_cq[idx].enabled && self.io_cq[idx].size > 0 {
                            self.io_cq[idx].head = (val as u16) % self.io_cq[idx].size;
                            self.process_io(idx, mem, backend);
                            if !self.has_unread_interrupting_cq() {
                                self.irq_pending = false;
                            }
                        }
                    } else if self.io_sq[idx].enabled && self.io_sq[idx].size > 0 {
                        self.io_sq[idx].tail = (val as u16) % self.io_sq[idx].size;
                        self.process_io(usize::from(self.io_sq[idx].cq_idx), mem, backend);
                    }
                }
            }
            _ => {}
        }
    }

    /// Writes one completion. The caller checks `has_room` before it runs the command. A failed
    /// guest write leaves the CQ and the interrupt untouched and returns false.
    fn post_cqe<M: NvmeGuestMem>(
        cq: &mut QueueState,
        sq_id: u16,
        sq_head: u16,
        cid: u16,
        dw0: u32,
        status: u16,
        mem: &mut M,
        irq_pending: &mut bool,
        interrupting_cqe_posts: &mut u64,
    ) -> bool {
        let mut cqe = [0u8; 16];
        cqe[0..4].copy_from_slice(&dw0.to_le_bytes());
        cqe[8..10].copy_from_slice(&sq_head.to_le_bytes());
        cqe[10..12].copy_from_slice(&sq_id.to_le_bytes());
        cqe[12..14].copy_from_slice(&cid.to_le_bytes());
        let sf = (status << 1) | u16::from(cq.phase);
        cqe[14..16].copy_from_slice(&sf.to_le_bytes());
        let gpa = cq.base_gpa + u64::from(cq.tail) * 16;
        if !mem.write_gpa(gpa, &cqe) {
            return false;
        }
        cq.tail = (cq.tail + 1) % cq.size;
        if cq.tail == 0 {
            cq.phase = !cq.phase;
        }
        if cq.ien {
            *irq_pending = true;
            *interrupting_cqe_posts = interrupting_cqe_posts.wrapping_add(1);
        }
        true
    }

    fn process_admin<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        while self.csts & CSTS_CFS == 0
            && self.admin_cq.has_room()
            && self.admin_sq.head != self.admin_sq.tail
        {
            let gpa = self.admin_sq.base_gpa + u64::from(self.admin_sq.head) * 64;
            let mut sqe = [0u8; 64];
            if !mem.read_gpa(gpa, &mut sqe) {
                self.csts |= CSTS_CFS;
                break;
            }
            self.admin_sq.head = (self.admin_sq.head + 1) % self.admin_sq.size;

            let opcode = sqe[0];
            let cid = u16::from_le_bytes([sqe[2], sqe[3]]);
            let nsid = u32::from_le_bytes([sqe[4], sqe[5], sqe[6], sqe[7]]);
            let prp1 = u64::from_le_bytes(sqe[24..32].try_into().unwrap());
            let cdw10 = u32::from_le_bytes(sqe[40..44].try_into().unwrap());
            let cdw11 = u32::from_le_bytes(sqe[44..48].try_into().unwrap());

            let (dw0, status) = match opcode {
                0x06 => {
                    // IDENTIFY
                    let cns = cdw10 & 0xFF;
                    let mut buf = vec![0u8; 4096];
                    match cns {
                        0x00 if nsid >= 1 && (nsid as usize) <= self.ns_sectors.len() => {
                            // Identify Namespace `nsid` (1-based)
                            let sectors = self.ns_sectors[(nsid - 1) as usize];
                            buf[0..8].copy_from_slice(&sectors.to_le_bytes()); // NSZE
                            buf[8..16].copy_from_slice(&sectors.to_le_bytes()); // NCAP
                            buf[16..24].copy_from_slice(&sectors.to_le_bytes()); // NUSE
                            buf[26] = 0; // FLBAS = LBA Format 0 (512 bytes)
                            // LBAF0: LBADS = 9 (2^9 = 512 B)
                            buf[128..132].copy_from_slice(&(9u32 << 16).to_le_bytes());
                            let _ = mem.write_gpa(prp1, &buf);
                            (0, 0)
                        }
                        0x01 => {
                            // Identify Controller
                            buf[0..2].copy_from_slice(&0x1B36u16.to_le_bytes()); // VID
                            buf[2..4].copy_from_slice(&0x1B36u16.to_le_bytes()); // SSVID
                            buf[4..24].copy_from_slice(b"CRANOS-NVME-00000001"); // SN
                            buf[24..64].copy_from_slice(b"CranOS Virtual NVMe Disk                ");
                            buf[64..72].copy_from_slice(b"1.0.0   "); // FR
                            buf[77] = 5; // MDTS = 2^5 * 4 KiB = 128 KiB
                            buf[80..84].copy_from_slice(&0x0001_0400u32.to_le_bytes()); // VER 1.4
                            buf[512] = 0x66; // SQES (min 64B, max 64B)
                            buf[513] = 0x44; // CQES (min 16B, max 16B)
                            let nn = self.ns_sectors.len().max(1) as u32;
                            buf[516..520].copy_from_slice(&nn.to_le_bytes()); // NN = namespace count
                            let _ = mem.write_gpa(prp1, &buf);
                            (0, 0)
                        }
                        0x02 => {
                            // Active Namespace ID List (NSIDs > nsid in ascending order)
                            let mut off = 0usize;
                            for idx in 0..self.ns_sectors.len() {
                                let id = (idx + 1) as u32;
                                if id > nsid && off + 4 <= buf.len() {
                                    buf[off..off + 4].copy_from_slice(&id.to_le_bytes());
                                    off += 4;
                                }
                            }
                            let _ = mem.write_gpa(prp1, &buf);
                            (0, 0)
                        }
                        _ => (0, 0x0002), // Invalid Field
                    }
                }
                // CREATE I/O CQ or SQ with a 0-based size outside the advertised range
                0x05 | 0x01 if !(1..=MQES).contains(&(cdw10 >> 16)) => (0, INVALID_QUEUE_SIZE),
                0x05 => {
                    // CREATE I/O CQ (QID 1..=MAX_IO_QUEUES): CAP.CQR=1 requires PC (bit 0) = 1.
                    let qid = (cdw10 & 0xFFFF) as u16;
                    let qsize = (cdw10 >> 16) as u16 + 1;
                    let pc = (cdw11 & 1) != 0;
                    let ien = (cdw11 & 2) != 0;
                    if !pc {
                        (0, 0x0002) // Invalid Field in Command
                    } else if qid >= 1 && usize::from(qid) <= MAX_IO_QUEUES {
                        self.io_cq[usize::from(qid - 1)] = QueueState {
                            base_gpa: prp1 & !0xFFF,
                            size: qsize,
                            head: 0,
                            tail: 0,
                            cq_idx: 0,
                            phase: true,
                            ien,
                            enabled: true,
                        };
                        (0, 0)
                    } else {
                        (0, 0x0101) // Invalid Queue Identifier
                    }
                }
                0x01 => {
                    // CREATE I/O SQ (QID 1..=MAX_IO_QUEUES, bound to matching CQID): PC = 1 required.
                    let qid = (cdw10 & 0xFFFF) as u16;
                    let qsize = (cdw10 >> 16) as u16 + 1;
                    let pc = (cdw11 & 1) != 0;
                    let cqid = (cdw11 >> 16) as u16;
                    if !pc {
                        (0, 0x0002)
                    } else if qid >= 1
                        && usize::from(qid) <= MAX_IO_QUEUES
                        && cqid >= 1
                        && usize::from(cqid) <= MAX_IO_QUEUES
                        && self.io_cq[usize::from(cqid - 1)].enabled
                    {
                        self.io_sq[usize::from(qid - 1)] = QueueState {
                            base_gpa: prp1 & !0xFFF,
                            size: qsize,
                            head: 0,
                            tail: 0,
                            cq_idx: cqid - 1,
                            phase: true,
                            ien: false,
                            enabled: true,
                        };
                        (0, 0)
                    } else {
                        (0, 0x0101)
                    }
                }
                0x00 => {
                    // DELETE I/O SQ
                    let qid = (cdw10 & 0xFFFF) as u16;
                    if qid >= 1 && usize::from(qid) <= MAX_IO_QUEUES {
                        self.io_sq[usize::from(qid - 1)].enabled = false;
                        (0, 0)
                    } else {
                        (0, 0x0101)
                    }
                }
                0x04 => {
                    // DELETE I/O CQ
                    let qid = (cdw10 & 0xFFFF) as u16;
                    if qid >= 1 && usize::from(qid) <= MAX_IO_QUEUES {
                        self.io_cq[usize::from(qid - 1)].enabled = false;
                        (0, 0)
                    } else {
                        (0, 0x0101)
                    }
                }
                0x09 => {
                    // SET FEATURES (FID 7 = Number of Queues -> 0-based count of SQs & CQs)
                    let fid = cdw10 & 0xFF;
                    if fid == 0x07 {
                        let max_q = (MAX_IO_QUEUES as u32) - 1;
                        ((max_q << 16) | max_q, 0)
                    } else {
                        (0, 0)
                    }
                }
                0x0A => {
                    // GET FEATURES
                    (0, 0)
                }
                0x02 => {
                    // GET LOG PAGE (zeroed page)
                    let zeros = vec![0u8; 512];
                    let _ = mem.write_gpa(prp1, &zeros);
                    (0, 0)
                }
                _ => (0, 0x0001), // Invalid Opcode
            };

            let sq_head = self.admin_sq.head;
            if !Self::post_cqe(
                &mut self.admin_cq,
                0,
                sq_head,
                cid,
                dw0,
                status,
                mem,
                &mut self.irq_pending,
                &mut self.interrupting_cqe_posts,
            ) {
                self.csts |= CSTS_CFS;
            }
        }
    }

    /// Walks NVMe PRP1 + PRP2 (single page or PRP list) transferring `data` to/from guest RAM.
    fn prp_transfer<M: NvmeGuestMem>(
        prp1: u64,
        prp2: u64,
        data: &mut [u8],
        to_guest: bool,
        mem: &mut M,
    ) -> bool {
        let mut remaining = data.len();
        let mut off = 0usize;
        // First page: starts at prp1 (may be unaligned within 4 KiB page).
        let first_len = (4096 - (prp1 as usize & 0xFFF)).min(remaining);
        let ok = if to_guest {
            mem.write_gpa(prp1, &data[off..off + first_len])
        } else {
            mem.read_gpa(prp1, &mut data[off..off + first_len])
        };
        if !ok {
            return false;
        }
        off += first_len;
        remaining -= first_len;
        if remaining == 0 {
            return true;
        }
        if remaining <= 4096 {
            return if to_guest {
                mem.write_gpa(prp2, &data[off..off + remaining])
            } else {
                mem.read_gpa(prp2, &mut data[off..off + remaining])
            };
        }
        // PRP2 points to a PRP List of 64-bit page addresses (chained at the last entry of a page).
        let mut list_gpa = prp2;
        while remaining > 0 {
            let entry_in_page = ((list_gpa & 0xFFF) / 8) as usize;
            let mut raw = [0u8; 8];
            if !mem.read_gpa(list_gpa, &mut raw) {
                return false;
            }
            let next_addr = u64::from_le_bytes(raw);
            if entry_in_page == 511 && remaining > 4096 {
                list_gpa = next_addr;
                continue;
            }
            let chunk = remaining.min(4096);
            let ok = if to_guest {
                mem.write_gpa(next_addr, &data[off..off + chunk])
            } else {
                mem.read_gpa(next_addr, &mut data[off..off + chunk])
            };
            if !ok {
                return false;
            }
            off += chunk;
            remaining -= chunk;
            list_gpa += 8;
        }
        true
    }

    /// Runs the SQs bound to CQ `cq_idx` in turn, one command each, while the CQ has room.
    /// A command that finds no free slot stays in its SQ until the host moves the CQ head.
    fn process_io<M: NvmeGuestMem, B: NvmeBackend>(
        &mut self,
        cq_idx: usize,
        mem: &mut M,
        backend: &mut B,
    ) {
        let mut idle = 0;
        while idle < MAX_IO_QUEUES && self.csts & CSTS_CFS == 0 && self.io_cq[cq_idx].has_room() {
            let qidx = self.next_sq[cq_idx];
            self.next_sq[cq_idx] = (qidx + 1) % MAX_IO_QUEUES;
            idle += 1;
            let sq = self.io_sq[qidx];
            if !sq.enabled || usize::from(sq.cq_idx) != cq_idx || sq.head == sq.tail {
                continue;
            }
            let gpa = sq.base_gpa + u64::from(sq.head) * 64;
            let mut sqe = [0u8; 64];
            if !mem.read_gpa(gpa, &mut sqe) {
                self.csts |= CSTS_CFS;
                break;
            }
            idle = 0;
            let sq_head = (sq.head + 1) % sq.size;
            self.io_sq[qidx].head = sq_head;

            let opcode = sqe[0];
            let cid = u16::from_le_bytes([sqe[2], sqe[3]]);
            let nsid = u32::from_le_bytes([sqe[4], sqe[5], sqe[6], sqe[7]]);
            let prp1 = u64::from_le_bytes(sqe[24..32].try_into().unwrap());
            let prp2 = u64::from_le_bytes(sqe[32..40].try_into().unwrap());
            let slba = u64::from_le_bytes(sqe[40..48].try_into().unwrap());
            let nlb = u32::from_le_bytes([sqe[48], sqe[49], 0, 0]) + 1;
            let byte_len = (nlb as usize).saturating_mul(NVME_SECTOR_BYTES as usize);
            let ns_total = backend.namespace_sectors(nsid);

            let status = match opcode {
                0x00 => {
                    // FLUSH
                    if backend.flush() { 0 } else { 0x0006 }
                }
                0x02 => {
                    // READ
                    if nsid == 0
                        || nsid > backend.namespace_count()
                        || slba.saturating_add(u64::from(nlb)) > ns_total
                        || byte_len > (256 << 10)
                    {
                        0x0080 // LBA Out of Range
                    } else {
                        let mut buf = vec![0u8; byte_len];
                        if backend.read_ns_sectors(nsid, slba, &mut buf)
                            && Self::prp_transfer(prp1, prp2, &mut buf, true, mem)
                        {
                            0
                        } else {
                            0x0004
                        }
                    }
                }
                0x01 => {
                    // WRITE
                    if nsid == 0
                        || nsid > backend.namespace_count()
                        || slba.saturating_add(u64::from(nlb)) > ns_total
                        || byte_len > (256 << 10)
                    {
                        0x0080
                    } else {
                        let mut buf = vec![0u8; byte_len];
                        if Self::prp_transfer(prp1, prp2, &mut buf, false, mem)
                            && backend.write_ns_sectors(nsid, slba, &buf)
                        {
                            0
                        } else {
                            0x0004
                        }
                    }
                }
                _ => 0x0001,
            };

            if !Self::post_cqe(
                &mut self.io_cq[cq_idx],
                (qidx + 1) as u16,
                sq_head,
                cid,
                0,
                status,
                mem,
                &mut self.irq_pending,
                &mut self.interrupting_cqe_posts,
            ) {
                self.csts |= CSTS_CFS;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    struct Mem(Vec<u8>);
    impl NvmeGuestMem for Mem {
        fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
            let s = gpa as usize;
            if s + dst.len() > self.0.len() {
                return false;
            }
            dst.copy_from_slice(&self.0[s..s + dst.len()]);
            true
        }
        fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
            let s = gpa as usize;
            if s + src.len() > self.0.len() {
                return false;
            }
            self.0[s..s + src.len()].copy_from_slice(src);
            true
        }
    }

    struct Disk(Vec<u8>);
    impl NvmeBackend for Disk {
        fn total_sectors(&self) -> u64 {
            (self.0.len() / 512) as u64
        }
        fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
            let off = (lba as usize) * 512;
            dst.copy_from_slice(&self.0[off..off + dst.len()]);
            true
        }
        fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
            let off = (lba as usize) * 512;
            self.0[off..off + src.len()].copy_from_slice(src);
            true
        }
    }

    #[test]
    fn virtual_nvme_executes_identify_queue_create_and_prp_list_rw() {
        let mut mem = Mem(vec![0u8; 256 << 10]);
        let mut disk = Disk(vec![0u8; 64 << 10]);
        disk.0[0..8].copy_from_slice(b"WIN11EFI");
        let mut nvme = VirtualNvme::new(disk.total_sectors());

        // Configure Admin SQ @ 0x1000, CQ @ 0x2000 (16 entries), enable controller.
        nvme.write32(0x24, (15 << 16) | 15, &mut mem, &mut disk);
        nvme.write32(0x28, 0x1000, &mut mem, &mut disk);
        nvme.write32(0x30, 0x2000, &mut mem, &mut disk);
        nvme.write32(0x14, 1, &mut mem, &mut disk);
        assert_eq!(nvme.read32(0x1C), 1);

        // Admin SQE 0: IDENTIFY Controller -> 0x4000
        let mut sqe = [0u8; 64];
        sqe[0] = 0x06;
        sqe[2..4].copy_from_slice(&1u16.to_le_bytes());
        sqe[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        sqe[40..44].copy_from_slice(&1u32.to_le_bytes());
        mem.write_gpa(0x1000, &sqe);
        // Admin SQE 1: CREATE I/O CQ 1 @ 0x6000 (16 entries, PC=1, IEN=1)
        let mut cq_cmd = [0u8; 64];
        cq_cmd[0] = 0x05;
        cq_cmd[2..4].copy_from_slice(&2u16.to_le_bytes());
        cq_cmd[24..32].copy_from_slice(&0x6000u64.to_le_bytes());
        cq_cmd[40..44].copy_from_slice(&((15u32 << 16) | 1).to_le_bytes());
        cq_cmd[44..48].copy_from_slice(&3u32.to_le_bytes());
        mem.write_gpa(0x1040, &cq_cmd);
        // Admin SQE 2: CREATE I/O SQ 1 @ 0x7000 (16 entries, CQ 1, PC=1)
        let mut sq_cmd = [0u8; 64];
        sq_cmd[0] = 0x01;
        sq_cmd[2..4].copy_from_slice(&3u16.to_le_bytes());
        sq_cmd[24..32].copy_from_slice(&0x7000u64.to_le_bytes());
        sq_cmd[40..44].copy_from_slice(&((15u32 << 16) | 1).to_le_bytes());
        sq_cmd[44..48].copy_from_slice(&((1u32 << 16) | 1).to_le_bytes());
        mem.write_gpa(0x1080, &sq_cmd);

        nvme.write32(0x1000, 3, &mut mem, &mut disk);
        assert_eq!(&mem.0[0x4004..0x4018], b"CRANOS-NVME-00000001");

        // I/O SQE 0: READ 24 sectors (12 KiB = 3 pages -> exercises PRP1 + PRP list!)
        let mut prp_list = [0u8; 16];
        prp_list[0..8].copy_from_slice(&0x11000u64.to_le_bytes());
        prp_list[8..16].copy_from_slice(&0x12000u64.to_le_bytes());
        mem.write_gpa(0x9000, &prp_list);
        disk.0[8192..8200].copy_from_slice(b"PAGE3OK!");

        let mut rd = [0u8; 64];
        rd[0] = 0x02; // READ
        rd[2..4].copy_from_slice(&99u16.to_le_bytes());
        rd[4..8].copy_from_slice(&1u32.to_le_bytes()); // NSID 1
        rd[24..32].copy_from_slice(&0x10000u64.to_le_bytes()); // PRP1
        rd[32..40].copy_from_slice(&0x9000u64.to_le_bytes()); // PRP2 = list
        rd[48..50].copy_from_slice(&23u16.to_le_bytes()); // NLB = 24 sectors
        mem.write_gpa(0x7000, &rd);
        nvme.write32(0x1008, 1, &mut mem, &mut disk);

        assert_eq!(&mem.0[0x10000..0x10008], b"WIN11EFI");
        assert_eq!(&mem.0[0x12000..0x12008], b"PAGE3OK!");
    }

    struct MultiDisk(Vec<Vec<u8>>);
    impl NvmeBackend for MultiDisk {
        fn namespace_count(&self) -> u32 {
            self.0.len() as u32
        }
        fn namespace_sectors(&self, nsid: u32) -> u64 {
            self.0
                .get(nsid.saturating_sub(1) as usize)
                .map_or(0, |d| (d.len() / 512) as u64)
        }
        fn total_sectors(&self) -> u64 {
            self.namespace_sectors(1)
        }
        fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
            self.read_ns_sectors(1, lba, dst)
        }
        fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
            self.write_ns_sectors(1, lba, src)
        }
        fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
            let Some(d) = self.0.get(nsid.saturating_sub(1) as usize) else {
                return false;
            };
            let off = (lba as usize) * 512;
            dst.copy_from_slice(&d[off..off + dst.len()]);
            true
        }
        fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
            let Some(d) = self.0.get_mut(nsid.saturating_sub(1) as usize) else {
                return false;
            };
            let off = (lba as usize) * 512;
            d[off..off + src.len()].copy_from_slice(src);
            true
        }
    }

    #[test]
    fn virtual_nvme_routes_multi_namespace_identify_and_io() {
        let mut mem = Mem(vec![0u8; 256 << 10]);
        let mut d1 = vec![0u8; 16 << 10];
        let mut d2 = vec![0u8; 32 << 10];
        d1[0..8].copy_from_slice(b"ESP_NS01");
        d2[0..8].copy_from_slice(b"WIN_NS02");
        let mut disks = MultiDisk(vec![d1, d2]);
        let mut nvme = VirtualNvme::new_namespaces(alloc::vec![32, 64]);

        nvme.write32(0x24, (15 << 16) | 15, &mut mem, &mut disks);
        nvme.write32(0x28, 0x1000, &mut mem, &mut disks);
        nvme.write32(0x30, 0x2000, &mut mem, &mut disks);
        nvme.write32(0x14, 1, &mut mem, &mut disks);

        // SQE 0: IDENTIFY Controller (CNS=1) -> 0x4000
        let mut sqe0 = [0u8; 64];
        sqe0[0] = 0x06;
        sqe0[2..4].copy_from_slice(&1u16.to_le_bytes());
        sqe0[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        sqe0[40..44].copy_from_slice(&1u32.to_le_bytes());
        mem.write_gpa(0x1000, &sqe0);

        // SQE 1: IDENTIFY Active NSID list (CNS=2, NSID=0) -> 0x5000
        let mut sqe1 = [0u8; 64];
        sqe1[0] = 0x06;
        sqe1[2..4].copy_from_slice(&2u16.to_le_bytes());
        sqe1[24..32].copy_from_slice(&0x5000u64.to_le_bytes());
        sqe1[40..44].copy_from_slice(&2u32.to_le_bytes());
        mem.write_gpa(0x1040, &sqe1);

        // SQE 2: IDENTIFY Namespace 2 (CNS=0, NSID=2) -> 0x6000
        let mut sqe2 = [0u8; 64];
        sqe2[0] = 0x06;
        sqe2[2..4].copy_from_slice(&3u16.to_le_bytes());
        sqe2[4..8].copy_from_slice(&2u32.to_le_bytes());
        sqe2[24..32].copy_from_slice(&0x6000u64.to_le_bytes());
        mem.write_gpa(0x1080, &sqe2);

        // SQE 3 & 4: Create I/O CQ 1 @ 0x7000 (PC=1, IEN=1) and SQ 1 @ 0x8000 (PC=1)
        let mut cq_cmd = [0u8; 64];
        cq_cmd[0] = 0x05;
        cq_cmd[2..4].copy_from_slice(&4u16.to_le_bytes());
        cq_cmd[24..32].copy_from_slice(&0x7000u64.to_le_bytes());
        cq_cmd[40..44].copy_from_slice(&((15u32 << 16) | 1).to_le_bytes());
        cq_cmd[44..48].copy_from_slice(&3u32.to_le_bytes());
        mem.write_gpa(0x10C0, &cq_cmd);
        let mut sq_cmd = [0u8; 64];
        sq_cmd[0] = 0x01;
        sq_cmd[2..4].copy_from_slice(&5u16.to_le_bytes());
        sq_cmd[24..32].copy_from_slice(&0x8000u64.to_le_bytes());
        sq_cmd[40..44].copy_from_slice(&((15u32 << 16) | 1).to_le_bytes());
        sq_cmd[44..48].copy_from_slice(&((1u32 << 16) | 1).to_le_bytes());
        mem.write_gpa(0x1100, &sq_cmd);

        nvme.write32(0x1000, 5, &mut mem, &mut disks);

        assert_eq!(u32::from_le_bytes(mem.0[0x4204..0x4208].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(mem.0[0x5000..0x5004].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(mem.0[0x5004..0x5008].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(mem.0[0x5008..0x500C].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(mem.0[0x6000..0x6008].try_into().unwrap()), 64);

        // Read LBA 0 from NSID 1 -> 0x10000 and NSID 2 -> 0x11000
        let mut rd1 = [0u8; 64];
        rd1[0] = 0x02;
        rd1[2..4].copy_from_slice(&10u16.to_le_bytes());
        rd1[4..8].copy_from_slice(&1u32.to_le_bytes());
        rd1[24..32].copy_from_slice(&0x10000u64.to_le_bytes());
        mem.write_gpa(0x8000, &rd1);

        let mut rd2 = [0u8; 64];
        rd2[0] = 0x02;
        rd2[2..4].copy_from_slice(&11u16.to_le_bytes());
        rd2[4..8].copy_from_slice(&2u32.to_le_bytes());
        rd2[24..32].copy_from_slice(&0x11000u64.to_le_bytes());
        mem.write_gpa(0x8040, &rd2);

        nvme.write32(0x1008, 2, &mut mem, &mut disks);
        assert_eq!(&mem.0[0x10000..0x10008], b"ESP_NS01");
        assert_eq!(&mem.0[0x11000..0x11008], b"WIN_NS02");
    }

    /// Guest RAM that refuses writes inside `deny`, and a disk that counts backend writes.
    struct Rig {
        ram: Mem,
        deny: core::ops::Range<u64>,
    }
    impl NvmeGuestMem for Rig {
        fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
            self.ram.read_gpa(gpa, dst)
        }
        fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
            !self.deny.contains(&gpa) && self.ram.write_gpa(gpa, src)
        }
    }
    struct CountingDisk {
        disk: Disk,
        writes: Vec<u64>,
    }
    impl NvmeBackend for CountingDisk {
        fn total_sectors(&self) -> u64 {
            self.disk.total_sectors()
        }
        fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
            self.disk.read_sectors(lba, dst)
        }
        fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
            self.writes.push(lba);
            self.disk.write_sectors(lba, src)
        }
    }

    const ASQ: u64 = 0x1000;
    const ACQ: u64 = 0x2000;
    const IO_CQ: u64 = 0x6000;
    const IO_SQ: [u64; 2] = [0x7000, 0x8000];

    fn rig() -> (Rig, CountingDisk, VirtualNvme) {
        let disk = CountingDisk {
            disk: Disk(vec![0u8; 64 << 10]),
            writes: Vec::new(),
        };
        let nvme = VirtualNvme::new(disk.total_sectors());
        (
            Rig {
                ram: Mem(vec![0u8; 256 << 10]),
                deny: 0..0,
            },
            disk,
            nvme,
        )
    }

    /// Enables the controller with 0-based admin queue sizes.
    fn enable(nvme: &mut VirtualNvme, m: &mut Rig, d: &mut CountingDisk, asqs: u32, acqs: u32) {
        nvme.write32(0x24, (acqs << 16) | asqs, m, d);
        nvme.write32(0x28, ASQ as u32, m, d);
        nvme.write32(0x30, ACQ as u32, m, d);
        nvme.write32(0x14, 1, m, d);
    }

    fn sqe(opcode: u8, cid: u16, nsid: u32, prp1: u64, cdw10: u32, cdw11: u32) -> [u8; 64] {
        let mut e = [0u8; 64];
        e[0] = opcode;
        e[2..4].copy_from_slice(&cid.to_le_bytes());
        e[4..8].copy_from_slice(&nsid.to_le_bytes());
        e[24..32].copy_from_slice(&prp1.to_le_bytes());
        e[40..44].copy_from_slice(&cdw10.to_le_bytes());
        e[44..48].copy_from_slice(&cdw11.to_le_bytes());
        e
    }

    /// Reads one CQE as `(cid, sq_id, sq_head, status, phase)`.
    fn cqe(m: &Rig, cq: u64, slot: u64) -> (u16, u16, u16, u16, u16) {
        let mut e = [0u8; 16];
        assert!(m.read_gpa(cq + slot * 16, &mut e));
        let h = |i: usize| u16::from_le_bytes([e[i], e[i + 1]]);
        (h(12), h(10), h(8), h(14) >> 1, h(14) & 1)
    }

    /// Creates I/O CQ 1 with two entries (`PC=1, IEN=1`) and binds I/O SQ 1 and SQ 2 (16 entries) to it.
    fn shared_two_entry_cq(nvme: &mut VirtualNvme, m: &mut Rig, d: &mut CountingDisk) {
        enable(nvme, m, d, 15, 15);
        m.write_gpa(ASQ, &sqe(0x05, 1, 0, IO_CQ, (1 << 16) | 1, 3));
        m.write_gpa(
            ASQ + 64,
            &sqe(0x01, 2, 0, IO_SQ[0], (15 << 16) | 1, (1 << 16) | 1),
        );
        m.write_gpa(
            ASQ + 128,
            &sqe(0x01, 3, 0, IO_SQ[1], (15 << 16) | 2, (1 << 16) | 1),
        );
        nvme.write32(0x1000, 3, m, d);
        for slot in 0..3 {
            assert_eq!(cqe(m, ACQ, slot).3, 0);
        }
        nvme.write32(0x1004, 3, m, d);
        nvme.irq_pending = false;
    }

    #[test]
    fn full_admin_cq_holds_commands_until_the_host_frees_a_slot() {
        let (mut m, mut d, mut nvme) = rig();
        enable(&mut nvme, &mut m, &mut d, 15, 1);
        for i in 0..3u16 {
            m.write_gpa(
                ASQ + u64::from(i) * 64,
                &sqe(0x06, 101 + i, 0, 0x4000, 1, 0),
            );
        }
        nvme.write32(0x1000, 3, &mut m, &mut d);
        // One slot always stays empty. CID 101 is unread, so CID 102 and 103 must wait.
        assert_eq!(cqe(&m, ACQ, 0), (101, 0, 1, 0, 1));
        assert_eq!(cqe(&m, ACQ, 1), (0, 0, 0, 0, 0));
        assert!(core::mem::take(&mut nvme.irq_pending));

        nvme.write32(0x1004, 1, &mut m, &mut d);
        assert_eq!(cqe(&m, ACQ, 0), (101, 0, 1, 0, 1));
        assert_eq!(cqe(&m, ACQ, 1), (102, 0, 2, 0, 1));
        assert!(core::mem::take(&mut nvme.irq_pending));

        // The ring wraps. The phase flips only for the new entry.
        nvme.write32(0x1004, 0, &mut m, &mut d);
        assert_eq!(cqe(&m, ACQ, 0), (103, 0, 3, 0, 0));
        assert!(core::mem::take(&mut nvme.irq_pending));

        nvme.write32(0x1004, 1, &mut m, &mut d);
        assert!(!nvme.irq_pending);
    }

    #[test]
    fn submission_queues_share_a_full_cq_in_turn() {
        let (mut m, mut d, mut nvme) = rig();
        shared_two_entry_cq(&mut nvme, &mut m, &mut d);
        // SQ 1 writes LBA 10..13 with CID 10..13. SQ 2 writes LBA 20..23 with CID 20..23.
        for (q, base) in IO_SQ.iter().zip([10u16, 20]) {
            for i in 0..3u16 {
                m.write_gpa(
                    q + u64::from(i) * 64,
                    &sqe(0x01, base + i, 1, 0x10000, u32::from(base + i), 0),
                );
            }
        }
        nvme.write32(0x1008, 3, &mut m, &mut d);
        nvme.write32(0x1010, 3, &mut m, &mut d);
        // A command without a free CQ slot must not reach the disk.
        assert_eq!(d.writes, [10]);

        let mut seen = Vec::new();
        for n in 0..6u32 {
            assert!(core::mem::take(&mut nvme.irq_pending));
            let (cid, sq_id, sq_head, status, phase) = cqe(&m, IO_CQ, u64::from(n % 2));
            assert_eq!((status, u32::from(phase)), (0, 1 - (n / 2) % 2));
            seen.push((cid, sq_id, sq_head));
            nvme.write32(0x100C, (n + 1) % 2, &mut m, &mut d);
        }
        assert_eq!(
            seen,
            [
                (10, 1, 1),
                (20, 2, 1),
                (11, 1, 2),
                (21, 2, 2),
                (12, 1, 3),
                (22, 2, 3)
            ]
        );
        assert_eq!(d.writes, [10, 20, 11, 21, 12, 22]);
        assert!(!nvme.irq_pending);
    }

    #[test]
    fn failed_cqe_write_is_fatal_until_reset_and_never_repeats_the_disk_write() {
        let (mut m, mut d, mut nvme) = rig();
        shared_two_entry_cq(&mut nvme, &mut m, &mut d);
        m.write_gpa(IO_SQ[0], &sqe(0x01, 10, 1, 0x10000, 10, 0));
        m.write_gpa(IO_SQ[0] + 64, &sqe(0x01, 11, 1, 0x10000, 11, 0));
        m.deny = IO_CQ..IO_CQ + 0x1000;
        nvme.write32(0x1008, 2, &mut m, &mut d);
        assert_eq!(
            nvme.read32(0x1C),
            0b11,
            "RDY stays set and CFS reports the fault"
        );
        assert!(!nvme.irq_pending);
        assert_eq!((nvme.io_cq[0].tail, nvme.io_cq[0].phase), (0, true));
        assert_eq!(d.writes, [10]);

        // Working RAM alone does not revive the controller. Only a reset does.
        m.deny = 0..0;
        nvme.write32(0x1008, 2, &mut m, &mut d);
        nvme.write32(0x100C, 0, &mut m, &mut d);
        nvme.write32(0x1010, 1, &mut m, &mut d);
        nvme.write32(0x1000, 4, &mut m, &mut d);
        assert_eq!(d.writes, [10]);
        assert_eq!(cqe(&m, ACQ, 3), (0, 0, 0, 0, 0));
        assert!(!nvme.irq_pending);

        nvme.write32(0x14, 0, &mut m, &mut d);
        assert_eq!(nvme.read32(0x1C), 0);
        shared_two_entry_cq(&mut nvme, &mut m, &mut d);
        nvme.write32(0x1008, 1, &mut m, &mut d);
        assert_eq!(cqe(&m, IO_CQ, 0), (10, 1, 1, 0, 1));
        assert_eq!(
            d.writes,
            [10, 10],
            "the host repeats the write after the reset"
        );
    }

    #[test]
    fn queue_sizes_outside_the_advertised_range_are_rejected() {
        let (mut m, mut d, mut nvme) = rig();
        assert_eq!(nvme.read32(0x00) & 0xFFFF, 63, "MQES");
        assert_eq!(
            (nvme.read32(0x04) >> 20) & 0xF,
            0,
            "MPSMAX: the PRP walker needs 4 KiB pages"
        );
        enable(&mut nvme, &mut m, &mut d, 15, 15);
        // `(opcode, QSIZE, status)`. QSIZE is 0-based, so zero means one entry.
        let cases = [
            (0x05, 0, 0x0102),
            (0x05, 64, 0x0102),
            (0x05, 0xFFFF, 0x0102),
            (0x05, 63, 0),
            (0x01, 0, 0x0102),
            (0x01, 64, 0x0102),
            (0x01, 0xFFFF, 0x0102),
            (0x01, 1, 0),
        ];
        for (i, (opcode, qsize, status)) in cases.into_iter().enumerate() {
            let slot = i as u64;
            m.write_gpa(
                ASQ + slot * 64,
                &sqe(opcode, 1, 0, 0x6000, (qsize << 16) | 1, (1 << 16) | 1),
            );
            nvme.write32(0x1000, i as u32 + 1, &mut m, &mut d);
            assert_eq!(
                cqe(&m, ACQ, slot).3,
                status,
                "opcode {opcode:#x} QSIZE {qsize:#x}"
            );
        }

        // A one-entry admin queue can never carry a completion. The controller refuses to start.
        for (asqs, acqs) in [(0, 15), (15, 0)] {
            nvme.write32(0x14, 0, &mut m, &mut d);
            enable(&mut nvme, &mut m, &mut d, asqs, acqs);
            assert_eq!(nvme.read32(0x1C), 0b10);
        }
        nvme.write32(0x14, 0, &mut m, &mut d);
        enable(&mut nvme, &mut m, &mut d, 1, 1);
        assert_eq!(nvme.read32(0x1C), 1);
    }
}
