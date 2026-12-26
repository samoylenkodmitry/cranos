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

    assert_eq!(
        u32::from_le_bytes(mem.0[0x4204..0x4208].try_into().unwrap()),
        2
    );
    assert_eq!(
        u32::from_le_bytes(mem.0[0x5000..0x5004].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_le_bytes(mem.0[0x5004..0x5008].try_into().unwrap()),
        2
    );
    assert_eq!(
        u32::from_le_bytes(mem.0[0x5008..0x500C].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(mem.0[0x6000..0x6008].try_into().unwrap()),
        64
    );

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
    /// Somebody still has to fetch these blocks.
    away: core::ops::Range<u64>,
    missing: bool,
}
impl NvmeBackend for CountingDisk {
    fn total_sectors(&self) -> u64 {
        self.disk.total_sectors()
    }
    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        self.missing = self.away.contains(&lba);
        !self.missing && self.disk.read_sectors(lba, dst)
    }
    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        self.writes.push(lba);
        self.disk.write_sectors(lba, src)
    }
    fn take_missing(&mut self) -> bool {
        core::mem::take(&mut self.missing)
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
        away: 0..0,
        missing: false,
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
fn a_command_waits_in_its_queue_for_a_block_that_somebody_fetches() {
    let (mut m, mut d, mut nvme) = rig();
    enable(&mut nvme, &mut m, &mut d, 15, 15);
    // Each of the two queues has its own completion queue with 16 entries.
    let cqs = [IO_CQ, 0x9000];
    for q in 0..2u32 {
        let at = ASQ + u64::from(q) * 128;
        m.write_gpa(at, &sqe(0x05, 1, 0, cqs[q as usize], (15 << 16) | (q + 1), 3));
        m.write_gpa(at + 64, &sqe(0x01, 2, 0, IO_SQ[q as usize], (15 << 16) | (q + 1), ((q + 1) << 16) | 1));
    }
    nvme.write32(0x1000, 4, &mut m, &mut d);
    nvme.write32(0x1004, 4, &mut m, &mut d);
    d.disk.0[40 * 512..][..4].copy_from_slice(b"LATE");
    d.away = 40..41;
    // Queue 1 reads the block that is away. The write behind it waits too, and queue 2 goes on.
    m.write_gpa(IO_SQ[0], &sqe(0x02, 7, 1, 0x10000, 40, 0));
    m.write_gpa(IO_SQ[0] + 64, &sqe(0x01, 8, 1, 0x11000, 50, 0));
    m.write_gpa(IO_SQ[1], &sqe(0x01, 9, 1, 0x11000, 60, 0));
    nvme.irq_pending = false;
    nvme.write32(0x1008, 2, &mut m, &mut d);
    assert!(!nvme.irq_pending);
    nvme.write32(0x1010, 1, &mut m, &mut d);
    assert_eq!((cqe(&m, cqs[0], 0), cqe(&m, cqs[1], 0)), ((0, 0, 0, 0, 0), (9, 2, 1, 0, 1)));
    assert_eq!(d.writes, [60]);
    // The block is still away, so one more look changes nothing.
    nvme.go_on(&mut m, &mut d);
    assert_eq!((cqe(&m, cqs[0], 0), d.writes.len()), ((0, 0, 0, 0, 0), 1));
    assert_eq!(&m.ram.0[0x10000..0x10004], &[0; 4]);

    d.away = 0..0;
    nvme.irq_pending = false;
    for _ in 0..2 {
        nvme.go_on(&mut m, &mut d);
        assert_eq!((cqe(&m, cqs[0], 0), cqe(&m, cqs[0], 1)), ((7, 1, 1, 0, 1), (8, 1, 2, 0, 1)));
        assert_eq!((cqe(&m, cqs[0], 2), cqe(&m, cqs[1], 1)), ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0)));
        assert_eq!(d.writes, [60, 50], "a command ran two times");
    }
    assert!(nvme.irq_pending);
    assert_eq!(&m.ram.0[0x10000..0x10004], b"LATE");
}

#[test]
fn a_doorbell_counts_the_open_requests_of_its_queue() {
    let (mut m, mut d, mut nvme) = rig();
    shared_two_entry_cq(&mut nvme, &mut m, &mut d);
    for i in 0..4u16 {
        m.write_gpa(
            IO_SQ[0] + u64::from(i) * 64,
            &sqe(0x01, i, 1, 0x10000, u32::from(i), 0),
        );
    }
    assert_eq!(
        nvme.doorbells(),
        Doorbells::default(),
        "the admin queue does not count"
    );
    nvme.write32(0x1008, 3, &mut m, &mut d);
    // The completion queue is full, so the drive took one request of three.
    nvme.write32(0x1008, 4, &mut m, &mut d);
    assert_eq!(
        nvme.doorbells(),
        Doorbells {
            count: 2,
            requests: 6,
            most: 3
        }
    );
    nvme.write32(0x100C, 1, &mut m, &mut d);
    assert_eq!(nvme.doorbells().count, 2, "the guest gave no new request");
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
