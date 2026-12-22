use cranos_runtime::virtual_nvme::{
    NVME_MAX_TRANSFER_BYTES, NvmeBackend, NvmeGuestMem, NvmeNamespaceSpec, VirtualNvme,
};
use cranos_runtime::virtual_pci::VirtualPciBus;

struct TestMem {
    ram: Vec<u8>,
    deny_write: core::ops::Range<u64>,
}

impl TestMem {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            deny_write: 0..0,
        }
    }
}

impl NvmeGuestMem for TestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let s = gpa as usize;
        if s.checked_add(dst.len()).is_none_or(|e| e > self.ram.len()) {
            return false;
        }
        dst.copy_from_slice(&self.ram[s..s + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let end = gpa.saturating_add(src.len() as u64);
        if self.deny_write.start < end && gpa < self.deny_write.end {
            return false;
        }
        let s = gpa as usize;
        if s.checked_add(src.len()).is_none_or(|e| e > self.ram.len()) {
            return false;
        }
        self.ram[s..s + src.len()].copy_from_slice(src);
        true
    }
}

struct TestDisk {
    ns: Vec<Vec<u8>>,
    deallocs: Vec<(u32, u64, u32)>,
}

impl TestDisk {
    fn new(sizes_bytes: &[usize]) -> Self {
        Self {
            ns: sizes_bytes.iter().map(|&n| vec![0u8; n]).collect(),
            deallocs: Vec::new(),
        }
    }
}

impl NvmeBackend for TestDisk {
    fn namespace_count(&self) -> u32 {
        self.ns.len() as u32
    }
    fn namespace_sectors(&self, nsid: u32) -> u64 {
        self.ns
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
        let Some(d) = self.ns.get(nsid.saturating_sub(1) as usize) else {
            return false;
        };
        let off = (lba as usize) * 512;
        dst.copy_from_slice(&d[off..off + dst.len()]);
        true
    }
    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        let Some(d) = self.ns.get_mut(nsid.saturating_sub(1) as usize) else {
            return false;
        };
        let off = (lba as usize) * 512;
        d[off..off + src.len()].copy_from_slice(src);
        true
    }
    fn deallocate_ns_sectors(&mut self, nsid: u32, lba: u64, sector_count: u32) -> bool {
        self.deallocs.push((nsid, lba, sector_count));
        true
    }
}

const ASQ: u64 = 0x1000;
const ACQ: u64 = 0x2000;

fn enable_admin(nvme: &mut VirtualNvme, mem: &mut TestMem, disk: &mut TestDisk) {
    nvme.write32(0x24, (31 << 16) | 31, mem, disk);
    nvme.write32(0x28, ASQ as u32, mem, disk);
    nvme.write32(0x30, ACQ as u32, mem, disk);
    nvme.write32(0x14, 1, mem, disk);
    assert_eq!(nvme.read32(0x1C), 1);
}

#[allow(clippy::too_many_arguments)]
fn build_sqe(
    opcode: u8,
    cid: u16,
    nsid: u32,
    prp1: u64,
    prp2: u64,
    cdw10: u32,
    cdw11: u32,
    cdw12: u32,
    cdw13: u32,
) -> [u8; 64] {
    let mut e = [0u8; 64];
    e[0] = opcode;
    e[2..4].copy_from_slice(&cid.to_le_bytes());
    e[4..8].copy_from_slice(&nsid.to_le_bytes());
    e[24..32].copy_from_slice(&prp1.to_le_bytes());
    e[32..40].copy_from_slice(&prp2.to_le_bytes());
    e[40..44].copy_from_slice(&cdw10.to_le_bytes());
    e[44..48].copy_from_slice(&cdw11.to_le_bytes());
    e[48..52].copy_from_slice(&cdw12.to_le_bytes());
    e[52..56].copy_from_slice(&cdw13.to_le_bytes());
    e
}

fn read_cqe(mem: &TestMem, cq_gpa: u64, slot: u64) -> (u16, u32, u16) {
    let mut cqe = [0u8; 16];
    assert!(mem.read_gpa(cq_gpa + slot * 16, &mut cqe));
    let dw0 = u32::from_le_bytes(cqe[0..4].try_into().unwrap());
    let cid = u16::from_le_bytes([cqe[12], cqe[13]]);
    let status = u16::from_le_bytes([cqe[14], cqe[15]]) >> 1;
    (cid, dw0, status)
}

#[test]
fn identify_uses_prp1_prp2_propagates_dma_errors_and_keeps_stable_cns03_across_reorder() {
    // Two distinct backing instances sharing an IDENTICAL LBA 1 GPT header (e.g. cloned GPT disks)
    // MUST receive distinct NGUIDs & RFC 9562 v8 UUIDs and preserve them across namespace reorder!
    let mut shared_gpt_lba1 = [0u8; 512];
    shared_gpt_lba1[0..8].copy_from_slice(b"EFI PART");
    shared_gpt_lba1[56..72].copy_from_slice(&[
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x01,
    ]);
    let spec_a = NvmeNamespaceSpec::from_backing_and_gpt(
        64,
        b"cranos:uefi:file:vol0:/clone_a.img",
        Some(&shared_gpt_lba1),
    );
    let spec_b = NvmeNamespaceSpec::from_backing_and_gpt(
        128,
        b"cranos:uefi:file:vol0:/clone_b.img",
        Some(&shared_gpt_lba1),
    );
    assert_ne!(spec_a.nguid, spec_b.nguid, "two clones with the same GPT GUID must stay distinct");
    assert_ne!(spec_a.uuid, spec_b.uuid);
    assert_eq!(spec_a.uuid[6] >> 4, 8, "RFC 9562 §5.5 SHA-256 derived UUID must be version 8");
    assert_eq!(spec_a.uuid[8] >> 6, 2, "RFC 9562 variant bits must be 10b");
    assert_eq!(spec_b.uuid[6] >> 4, 8);
    assert_eq!(spec_b.uuid[8] >> 6, 2);

    let mut mem = TestMem::new(256 << 10);
    let mut disk = TestDisk::new(&[64 * 512, 128 * 512]);
    let mut nvme = VirtualNvme::new_namespace_specs(vec![spec_a, spec_b]);
    enable_admin(&mut nvme, &mut mem, &mut disk);

    // 1. IDENTIFY Controller (CNS=1) split across unaligned PRP1 (0x4800) and disjoint PRP2 (0x8000)
    //    with sentinel guard bytes at 0x5000..0x6000!
    mem.ram[0x5000..0x6000].fill(0xCC);
    mem.write_gpa(
        ASQ,
        &build_sqe(0x06, 1, 0, 0x4800, 0x8000, 0x01, 0, 0, 0),
    );
    // 2. IDENTIFY Namespace 1 (CNS=0) -> 0xA000 and CNS=3 -> 0xB000
    mem.write_gpa(
        ASQ + 64,
        &build_sqe(0x06, 2, 1, 0xA000, 0, 0x00, 0, 0, 0),
    );
    mem.write_gpa(
        ASQ + 128,
        &build_sqe(0x06, 3, 1, 0xB000, 0, 0x03, 0, 0, 0),
    );
    // 3. IDENTIFY Namespace 2 (CNS=3) -> 0xC000
    mem.write_gpa(
        ASQ + 192,
        &build_sqe(0x06, 4, 2, 0xC000, 0, 0x03, 0, 0, 0),
    );
    // 4. IDENTIFY invalid NSID 9 (CNS=3) -> 0x000B Invalid Namespace
    mem.write_gpa(
        ASQ + 256,
        &build_sqe(0x06, 5, 9, 0xD000, 0, 0x03, 0, 0, 0),
    );
    // 5. IDENTIFY with unmapped PRP2 (DMA error) -> MUST report 0x0004!
    mem.deny_write = 0xE000..0xF000;
    mem.write_gpa(
        ASQ + 320,
        &build_sqe(0x06, 6, 0, 0x4800, 0xE000, 0x01, 0, 0, 0),
    );

    nvme.write32(0x1000, 6, &mut mem, &mut disk);

    assert_eq!(read_cqe(&mem, ACQ, 0), (1, 0, 0));
    // Verify bytes 0..2048 landed at 0x4800..0x5000, guard page 0x5000..0x6000 stayed 0xCC,
    // and bytes 2048..4096 landed at 0x8000..0x8800.
    let vid = u16::from_le_bytes([mem.ram[0x4800], mem.ram[0x4801]]);
    let ssvid = u16::from_le_bytes([mem.ram[0x4802], mem.ram[0x4803]]);
    assert_eq!(vid, 0x1B36);
    assert_eq!(ssvid, 0x1AF4, "Identify SSVID must match PCI 00:03.0 SSVID (0x1AF4)");
    assert_eq!(&mem.ram[0x4804..0x4818], b"CRANOS-NVME-00000001");
    assert_eq!(mem.ram[0x4800 + 77], 5, "MDTS = 128 KiB");
    assert_eq!(mem.ram[0x4800 + 259], 3, "AERL = 3 (4 concurrent AERs)");
    assert_eq!(mem.ram[0x4800 + 260], 0x03, "FRMW = 0x03 (1 read-only firmware slot)");
    assert_eq!(mem.ram[0x4800 + 261], 0x06, "LPA = 0x06 (LID 05 CSE + Extended Log Page)");
    let oncs = u16::from_le_bytes([mem.ram[0x4800 + 520], mem.ram[0x4800 + 521]]);
    assert_eq!(oncs, 0x0004, "ONCS must advertise Dataset Management only (Write Zeroes clear)");
    assert!(mem.ram[0x4800 + 768..0x4800 + 832].starts_with(b"nqn.2026-12.org.cranos:nvme-00000001\0"));
    assert_eq!(
        u16::from_le_bytes([mem.ram[0x8000], mem.ram[0x8001]]),
        2500,
        "Identify bytes 2048..4096 (PSD0 MP=2500) must land on disjoint PRP2 page 0x8000"
    );
    assert!(
        mem.ram[0x5000..0x6000].iter().all(|&b| b == 0xCC),
        "Identify split across PRP1/PRP2 must never overrun into adjacent physical page"
    );

    // CNS 0x00 NGUID must match CNS 0x03 NIDT=0x02 NGUID, and CNS 0x03 must include NIDT=0x03 UUID!
    assert_eq!(read_cqe(&mem, ACQ, 1), (2, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 2), (3, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 3), (4, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 4), (5, 0, 0x000B));
    assert_eq!(read_cqe(&mem, ACQ, 5), (6, 0, 0x0004));

    let cns0_nguid_a = &mem.ram[0xA000 + 104..0xA000 + 120];
    assert_eq!(cns0_nguid_a, &spec_a.nguid);
    assert_eq!(mem.ram[0xB000], 0x02); // NIDT = NGUID
    assert_eq!(mem.ram[0xB001], 16);
    assert_eq!(&mem.ram[0xB004..0xB014], &spec_a.nguid);
    assert_eq!(mem.ram[0xB014], 0x03); // NIDT = UUID
    assert_eq!(mem.ram[0xB015], 16);
    assert_eq!(&mem.ram[0xB018..0xB028], &spec_a.uuid);
    assert_eq!(&mem.ram[0xC004..0xC014], &spec_b.nguid);

    // Reorder namespaces [spec_b, spec_a] on a fresh controller -> NSID 1 now carries spec_b's
    // exact NGUID/UUID and NSID 2 carries spec_a's exact NGUID/UUID!
    let mut mem2 = TestMem::new(256 << 10);
    let mut disk2 = TestDisk::new(&[128 * 512, 64 * 512]);
    let mut nvme2 = VirtualNvme::new_namespace_specs(vec![spec_b, spec_a]);
    enable_admin(&mut nvme2, &mut mem2, &mut disk2);
    mem2.write_gpa(ASQ, &build_sqe(0x06, 10, 1, 0xA000, 0, 0x03, 0, 0, 0));
    mem2.write_gpa(ASQ + 64, &build_sqe(0x06, 11, 2, 0xB000, 0, 0x03, 0, 0, 0));
    nvme2.write32(0x1000, 2, &mut mem2, &mut disk2);
    assert_eq!(&mem2.ram[0xA004..0xA014], &spec_b.nguid);
    assert_eq!(&mem2.ram[0xA018..0xA028], &spec_b.uuid);
    assert_eq!(&mem2.ram[0xB004..0xB014], &spec_a.nguid);
    assert_eq!(&mem2.ram[0xB018..0xB028], &spec_a.uuid);
}

#[test]
fn get_log_page_respects_bounds_guard_bytes_offsets_and_multi_page_prp() {
    let mut mem = TestMem::new(256 << 10);
    let mut disk = TestDisk::new(&[64 * 512]);
    let mut nvme = VirtualNvme::new(64);
    enable_admin(&mut nvme, &mut mem, &mut disk);

    // 1. 64-byte Error Information log (LID=1, NUMDL=15 -> 16 dwords = 64B) at end of page 0x4FC0
    //    with 0xA5 guard bytes at 0x5000..0x5400 (must remain untouched!).
    mem.ram[0x4FC0..0x5400].fill(0xA5);
    mem.write_gpa(
        ASQ,
        &build_sqe(0x02, 1, 0xFFFF_FFFF, 0x4FC0, 0, (15 << 16) | 0x01, 0, 0, 0),
    );
    // 2. 8192-byte Commands Supported and Effects log (LID=5, NUMDL=2047) across disjoint pages
    //    PRP1=0x6000 and PRP2=0x9000 (with guard bytes at 0x7000..0x8000!).
    mem.ram[0x6000..0xA000].fill(0x5A);
    mem.write_gpa(
        ASQ + 64,
        &build_sqe(0x02, 2, 0xFFFF_FFFF, 0x6000, 0x9000, (2047 << 16) | 0x05, 0, 0, 0),
    );
    // 3. Firmware Slot Info (LID=3) at LPOL=8 (8 bytes = NUMDL=1) -> reads "1.0.0   " at 0xA000.
    mem.write_gpa(
        ASQ + 128,
        &build_sqe(0x02, 3, 0xFFFF_FFFF, 0xA000, 0, (1 << 16) | 0x03, 0, 8, 0),
    );
    // 4. SMART / Health (LID=2, 512B -> NUMDL=127) -> 0xB000.
    mem.write_gpa(
        ASQ + 192,
        &build_sqe(0x02, 4, 0xFFFF_FFFF, 0xB000, 0, (127 << 16) | 0x02, 0, 0, 0),
    );
    // 5. Unaligned LPOL (offset = 2) -> 0x0002 Invalid Field.
    mem.write_gpa(
        ASQ + 256,
        &build_sqe(0x02, 5, 0xFFFF_FFFF, 0xC000, 0, (15 << 16) | 0x01, 0, 2, 0),
    );
    // 6. Oversized NUMDU (requesting > 128 KiB) -> 0x0002 Invalid Field.
    mem.write_gpa(
        ASQ + 320,
        &build_sqe(0x02, 6, 0xFFFF_FFFF, 0xC000, 0, 0x01, 0x0001, 0, 0),
    );
    // 7. Unknown LID 0xFE -> 0x0109 Invalid Log Page.
    mem.write_gpa(
        ASQ + 384,
        &build_sqe(0x02, 7, 0xFFFF_FFFF, 0xC000, 0, (15 << 16) | 0xFE, 0, 0, 0),
    );
    // 8. 12 KiB log page (NUMDL=3071 -> 3 pages) across PRP1 + PRP list (disjoint pages)
    //    AND DMA write failure -> 0x0004!
    let mut prp_list = [0u8; 16];
    prp_list[0..8].copy_from_slice(&0x14000u64.to_le_bytes());
    prp_list[8..16].copy_from_slice(&0x16000u64.to_le_bytes());
    mem.write_gpa(0x11000, &prp_list);
    mem.ram[0x12000..0x17000].fill(0x77);
    mem.write_gpa(
        ASQ + 448,
        &build_sqe(0x02, 8, 0xFFFF_FFFF, 0x12000, 0x11000, (3071 << 16) | 0x05, 0, 0, 0),
    );
    mem.deny_write = 0x18000..0x19000;
    mem.write_gpa(
        ASQ + 512,
        &build_sqe(0x02, 9, 0xFFFF_FFFF, 0x18000, 0, (15 << 16) | 0x01, 0, 0, 0),
    );

    nvme.write32(0x1000, 9, &mut mem, &mut disk);

    assert_eq!(read_cqe(&mem, ACQ, 0), (1, 0, 0));
    assert!(mem.ram[0x4FC0..0x5000].iter().all(|&b| b == 0));
    assert!(
        mem.ram[0x5000..0x5400].iter().all(|&b| b == 0xA5),
        "64-byte log page write must not touch guard bytes past requested length"
    );

    assert_eq!(read_cqe(&mem, ACQ, 1), (2, 0, 0));
    assert_eq!(mem.ram[0x6000 + 0x06 * 4], 1, "Identify Admin opcode CSUPP");
    assert_eq!(mem.ram[0x6000 + 0x08 * 4], 1, "Abort Admin opcode CSUPP");
    assert_eq!(mem.ram[0x6000 + 1024 + 0x09 * 4], 1, "DSM I/O opcode CSUPP");
    assert_eq!(mem.ram[0x6000 + 1024 + 0x08 * 4], 0, "Write Zeroes must not claim CSUPP");
    assert!(mem.ram[0x7000..0x8000].iter().all(|&b| b == 0x5A), "skipped page untouched");
    assert!(mem.ram[0x9000..0xA000].iter().all(|&b| b == 0), "2nd disjoint page zero-padded");

    assert_eq!(read_cqe(&mem, ACQ, 2), (3, 0, 0));
    assert_eq!(&mem.ram[0xA000..0xA008], b"1.0.0   ");

    assert_eq!(read_cqe(&mem, ACQ, 3), (4, 0, 0));
    assert_eq!(u16::from_le_bytes([mem.ram[0xB001], mem.ram[0xB002]]), 308);
    assert_eq!(mem.ram[0xB003], 100);

    assert_eq!(read_cqe(&mem, ACQ, 4), (5, 0, 0x0002));
    assert_eq!(read_cqe(&mem, ACQ, 5), (6, 0, 0x0002));
    assert_eq!(read_cqe(&mem, ACQ, 6), (7, 0, 0x0109));
    assert_eq!(read_cqe(&mem, ACQ, 7), (8, 0, 0));
    assert_eq!(mem.ram[0x12000 + 0x06 * 4], 1);
    assert!(mem.ram[0x13000..0x14000].iter().all(|&b| b == 0x77), "untouched gap between PRP pages");
    assert!(mem.ram[0x14000..0x15000].iter().all(|&b| b == 0));
    assert!(mem.ram[0x15000..0x16000].iter().all(|&b| b == 0x77));
    assert!(mem.ram[0x16000..0x17000].iter().all(|&b| b == 0));
    assert_eq!(read_cqe(&mem, ACQ, 8), (9, 0, 0x0004));
}

#[test]
fn aer_stays_pending_without_blocking_admin_and_clears_on_reset() {
    let mut mem = TestMem::new(256 << 10);
    let mut disk = TestDisk::new(&[64 * 512]);
    let mut nvme = VirtualNvme::new(64);
    enable_admin(&mut nvme, &mut mem, &mut disk);

    // Submit 4 AERs (AERL=3 -> 4 pending), interleaved with Identify Controller, plus a 5th AER!
    mem.write_gpa(ASQ, &build_sqe(0x0C, 50, 0, 0, 0, 0, 0, 0, 0));
    mem.write_gpa(ASQ + 64, &build_sqe(0x06, 51, 0, 0x4000, 0, 1, 0, 0, 0));
    mem.write_gpa(ASQ + 128, &build_sqe(0x0C, 52, 0, 0, 0, 0, 0, 0, 0));
    mem.write_gpa(ASQ + 192, &build_sqe(0x0C, 53, 0, 0, 0, 0, 0, 0, 0));
    mem.write_gpa(ASQ + 256, &build_sqe(0x0C, 54, 0, 0, 0, 0, 0, 0, 0));
    mem.write_gpa(ASQ + 320, &build_sqe(0x0C, 55, 0, 0, 0, 0, 0, 0, 0)); // 5th exceeds limit!
    nvme.write32(0x1000, 6, &mut mem, &mut disk);

    assert_eq!(nvme.pending_aer_count(), 4);
    // Only CID 51 (Identify) and CID 55 (5th AER limit exceeded = 0x0105) produced CQEs!
    assert_eq!(read_cqe(&mem, ACQ, 0), (51, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 1), (55, 0, 0x0105));
    assert_eq!(read_cqe(&mem, ACQ, 2), (0, 0, 0));

    // CC.EN = 0 reset drops all pending AERs cleanly.
    nvme.write32(0x14, 0, &mut mem, &mut disk);
    assert_eq!(nvme.pending_aer_count(), 0);
}

#[test]
fn admin_abort_cancels_pending_aer_target_first_even_on_two_entry_admin_cq() {
    let mut mem = TestMem::new(256 << 10);
    let mut disk = TestDisk::new(&[64 * 512]);
    let mut nvme = VirtualNvme::new(64);
    let mut pci = VirtualPciBus::new();

    // Enable single-vector MSI 0x53 on 00:03.0.
    let ecam = |reg: u16| (3u64 << 15) | u64::from(reg);
    pci.write_ecam(ecam(0x44), 4, 0xFEE0_0000);
    pci.write_ecam(ecam(0x48), 4, 0);
    pci.write_ecam(ecam(0x4C), 2, 0x0053);
    pci.write_ecam(ecam(0x50), 4, 0);
    pci.write_ecam(ecam(0x42), 2, 0x0001);

    // Enable controller with a TWO-ENTRY Admin CQ (`acqs = 1` => 1 usable slot at a time!).
    nvme.write32(0x24, (1 << 16) | 15, &mut mem, &mut disk);
    nvme.write32(0x28, ASQ as u32, &mut mem, &mut disk);
    nvme.write32(0x30, ACQ as u32, &mut mem, &mut disk);
    nvme.write32(0x14, 1, &mut mem, &mut disk);
    assert_eq!(nvme.read32(0x1C), 1);

    // Submit AER (CID 50) + Abort(SQID=0, CID=50) as CID 60 + Abort(missing CID=99) as CID 61.
    mem.write_gpa(ASQ, &build_sqe(0x0C, 50, 0, 0, 0, 0, 0, 0, 0));
    mem.write_gpa(ASQ + 64, &build_sqe(0x08, 60, 0, 0, 0, 50 << 16, 0, 0, 0));
    mem.write_gpa(ASQ + 128, &build_sqe(0x08, 61, 0, 0, 0, 99 << 16, 0, 0, 0));

    // Ring SQ0 tail = 3: 2-entry CQ holds ONLY CQE #1 (aborted AER CID 50, status 0x0007) first!
    let u1 = pci.nvme_mmio_write32(&mut nvme, 0x1000, 3, &mut mem, &mut disk);
    assert_eq!(nvme.pending_aer_count(), 0);
    assert_eq!(read_cqe(&mem, ACQ, 0), (50, 0, 0x0007));
    assert_eq!(read_cqe(&mem, ACQ, 1), (0, 0, 0), "slot 1 must remain empty on 2-entry CQ");
    assert_eq!(u1.msi.map(|m| m.vector), Some(0x53));

    // Advance Admin CQ head = 1 -> frees 1 slot -> delivers CQE #2 (Abort CID 60, DW0 bit 0 = 0)!
    let u2 = pci.nvme_mmio_write32(&mut nvme, 0x1004, 1, &mut mem, &mut disk);
    assert_eq!(read_cqe(&mem, ACQ, 1), (60, 0, 0));
    assert_eq!(u2.msi.map(|m| m.vector), Some(0x53));

    // Advance Admin CQ head = 0 -> frees 1 slot -> runs CID 61 (missing target -> DW0 bit 0 = 1)!
    let u3 = pci.nvme_mmio_write32(&mut nvme, 0x1004, 0, &mut mem, &mut disk);
    assert_eq!(read_cqe(&mem, ACQ, 0), (61, 1, 0));
    assert_eq!(u3.msi.map(|m| m.vector), Some(0x53));

    // Ack final entry -> empty.
    assert!(pci.nvme_mmio_write32(&mut nvme, 0x1004, 1, &mut mem, &mut disk).msi.is_none());
    assert!(!nvme.irq_asserted());
}

#[test]
fn set_get_features_enforces_stable_queue_grant_late_set_rejection_and_queue_deletion_rules() {
    let mut mem = TestMem::new(256 << 10);
    let mut disk = TestDisk::new(&[64 * 512]);
    let mut nvme = VirtualNvme::new(64);
    enable_admin(&mut nvme, &mut mem, &mut disk);

    // 1. Set Features FID=7 requesting 2 SQs and 2 CQs (0-based: 1, 1).
    mem.write_gpa(ASQ, &build_sqe(0x09, 1, 0, 0, 0, 0x07, (1 << 16) | 1, 0, 0));
    // 2. Second Set Features FID=7 requesting 4 SQs/CQs BEFORE queue creation keeps stable (1, 1).
    mem.write_gpa(ASQ + 64, &build_sqe(0x09, 2, 0, 0, 0, 0x07, (3 << 16) | 3, 0, 0));
    // 3. Get Features FID=7 returns exact grant (1, 1).
    mem.write_gpa(ASQ + 128, &build_sqe(0x0A, 3, 0, 0, 0, 0x07, 0, 0, 0));
    // 4. Create CQ 3 exceeds granted count (2) -> 0x0101 Invalid Queue ID.
    mem.write_gpa(ASQ + 192, &build_sqe(0x05, 4, 0, 0x6000, 0, (15 << 16) | 3, 3, 0, 0));
    // 5. Create CQ 1 & SQ 1 -> succeeds.
    mem.write_gpa(ASQ + 256, &build_sqe(0x05, 5, 0, 0x6000, 0, (15 << 16) | 1, 3, 0, 0));
    mem.write_gpa(ASQ + 320, &build_sqe(0x01, 6, 0, 0x7000, 0, (15 << 16) | 1, (1 << 16) | 1, 0, 0));
    // 6. Late Set Features FID=7 AFTER I/O queue creation -> 0x000C Command Sequence Error!
    mem.write_gpa(ASQ + 384, &build_sqe(0x09, 7, 0, 0, 0, 0x07, (3 << 16) | 3, 0, 0));
    // 7. Delete CQ 1 while SQ 1 is still bound -> 0x010C Invalid Queue Deletion!
    mem.write_gpa(ASQ + 448, &build_sqe(0x04, 8, 0, 0, 0, 1, 0, 0, 0));
    // 8. Delete SQ 1 then Delete CQ 1 -> both succeed!
    mem.write_gpa(ASQ + 512, &build_sqe(0x00, 9, 0, 0, 0, 1, 0, 0, 0));
    mem.write_gpa(ASQ + 576, &build_sqe(0x04, 10, 0, 0, 0, 1, 0, 0, 0));
    // 9. Standard feature Set/Get roundtrip (Interrupt Coalescing FID=8).
    mem.write_gpa(ASQ + 640, &build_sqe(0x09, 11, 0, 0, 0, 0x08, 0x0004_0010, 0, 0));
    mem.write_gpa(ASQ + 704, &build_sqe(0x0A, 12, 0, 0, 0, 0x08, 0, 0, 0));

    nvme.write32(0x1000, 12, &mut mem, &mut disk);

    assert_eq!(read_cqe(&mem, ACQ, 0), (1, (1 << 16) | 1, 0));
    assert_eq!(read_cqe(&mem, ACQ, 1), (2, (1 << 16) | 1, 0));
    assert_eq!(read_cqe(&mem, ACQ, 2), (3, (1 << 16) | 1, 0));
    assert_eq!(read_cqe(&mem, ACQ, 3), (4, 0, 0x0101));
    assert_eq!(read_cqe(&mem, ACQ, 4), (5, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 5), (6, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 6), (7, 0, 0x000C));
    assert_eq!(read_cqe(&mem, ACQ, 7), (8, 0, 0x010C));
    assert_eq!(read_cqe(&mem, ACQ, 8), (9, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 9), (10, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 10), (11, 0, 0));
    assert_eq!(read_cqe(&mem, ACQ, 11), (12, 0x0004_0010, 0));

    // After CC.EN = 0 -> 1 reset, Set Features FID=7 accepts a fresh grant (clamped to max 4).
    nvme.write32(0x14, 0, &mut mem, &mut disk);
    enable_admin(&mut nvme, &mut mem, &mut disk);
    mem.write_gpa(ASQ, &build_sqe(0x09, 20, 0, 0, 0, 0x07, (15 << 16) | 15, 0, 0));
    nvme.write32(0x1000, 1, &mut mem, &mut disk);
    assert_eq!(read_cqe(&mem, ACQ, 0), (20, (3 << 16) | 3, 0));
}

#[test]
fn io_enforces_mdts_128kib_cap_dsm_deallocate_and_rejects_write_zeroes() {
    let mut mem = TestMem::new(512 << 10);
    let mut disk = TestDisk::new(&[1024 * 512]); // 512 KiB disk
    let mut nvme = VirtualNvme::new(1024);
    enable_admin(&mut nvme, &mut mem, &mut disk);

    const IO_CQ: u64 = 0x6000;
    const IO_SQ: u64 = 0x7000;
    mem.write_gpa(ASQ, &build_sqe(0x05, 1, 0, IO_CQ, 0, (15 << 16) | 1, 3, 0, 0));
    mem.write_gpa(ASQ + 64, &build_sqe(0x01, 2, 0, IO_SQ, 0, (15 << 16) | 1, (1 << 16) | 1, 0, 0));
    nvme.write32(0x1000, 2, &mut mem, &mut disk);
    nvme.write32(0x1004, 2, &mut mem, &mut disk);

    // 1. READ > MDTS (257 sectors = 128.5 KiB > 128 KiB) -> 0x0002 Invalid Field!
    let over_mdts_nlb = (NVME_MAX_TRANSFER_BYTES / 512) as u32; // 0-based 256 => 257 sectors
    mem.write_gpa(
        IO_SQ,
        &build_sqe(0x02, 10, 1, 0x10000, 0x20000, 0, 0, over_mdts_nlb, 0),
    );
    // 2. Write Zeroes (opcode 0x08) -> 0x0001 Invalid Opcode (ONCS bit 3 is clear).
    mem.write_gpa(
        IO_SQ + 64,
        &build_sqe(0x08, 11, 1, 0, 0, 0, 0, 0, 0),
    );
    // 3. Dataset Management (0x09) Deallocate (AD=1) with 2 valid ranges split across
    //    unaligned PRP1 (0x30FF0) and disjoint PRP2 (0x32000):
    //    range 0: LBA 10, len 4; range 1: LBA 20, len 8.
    let mut ranges = [0u8; 32];
    ranges[4..8].copy_from_slice(&4u32.to_le_bytes());
    ranges[8..16].copy_from_slice(&10u64.to_le_bytes());
    ranges[20..24].copy_from_slice(&8u32.to_le_bytes());
    ranges[24..32].copy_from_slice(&20u64.to_le_bytes());
    mem.write_gpa(0x30FF0, &ranges[..16]);
    mem.write_gpa(0x32000, &ranges[16..]);
    mem.write_gpa(
        IO_SQ + 128,
        &build_sqe(0x09, 12, 1, 0x30FF0, 0x32000, 1, 1 << 2, 0, 0),
    );
    // 4. DSM Deallocate with second range out of bounds -> 0x0080 and NO partial deallocate!
    let mut bad_ranges = [0u8; 32];
    bad_ranges[4..8].copy_from_slice(&2u32.to_le_bytes());
    bad_ranges[8..16].copy_from_slice(&50u64.to_le_bytes());
    bad_ranges[20..24].copy_from_slice(&10u32.to_le_bytes());
    bad_ranges[24..32].copy_from_slice(&1020u64.to_le_bytes()); // 1020+10 > 1024!
    mem.write_gpa(0x31000, &bad_ranges);
    mem.write_gpa(
        IO_SQ + 192,
        &build_sqe(0x09, 13, 1, 0x31000, 0, 1, 1 << 2, 0, 0),
    );

    nvme.write32(0x1008, 4, &mut mem, &mut disk);

    assert_eq!(read_cqe(&mem, IO_CQ, 0), (10, 0, 0x0002));
    assert_eq!(read_cqe(&mem, IO_CQ, 1), (11, 0, 0x0001));
    assert_eq!(read_cqe(&mem, IO_CQ, 2), (12, 0, 0));
    assert_eq!(read_cqe(&mem, IO_CQ, 3), (13, 0, 0x0080));
    assert_eq!(disk.deallocs, [(1, 10, 4), (1, 20, 8)]);
}
