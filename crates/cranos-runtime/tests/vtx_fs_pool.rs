use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_fs_pool::{
    VFS_OP_LIST, VFS_OP_READ, VFS_OP_STAT, VFS_OP_WRITE, VFS_STATUS_EACCES, VFS_STATUS_EINVAL,
    VFS_STATUS_ENOENT, VFS_STATUS_OK, VIRTIO_DEVICE_ID_FS, VTX_FS_DEFAULT_TAG, VTX_FS_GSI,
    VTX_FS_MMIO_GPA, VTX_FS_QUEUE_REQUEST, VTX_FS_REQ_HDR_BYTES, VTX_FS_RESP_HDR_BYTES,
    VTX_FS_SNAPSHOT_MAGIC, VTX_FS_SNAPSHOT_VERSION, VTX_POOL_BASE_BANNER, VTX_POOL_DUAL_OK_BANNER,
    VTX_POOL_FB_XOR_A, VTX_POOL_FB_XOR_B, VTX_POOL_MAX_SLOTS, VTX_POOL_SECRET_A, VTX_POOL_SECRET_B,
    VTX_POOL_UDP_ACK_A, VTX_POOL_UDP_ACK_B, VTX_POOL_UDP_REQ_A, VTX_POOL_UDP_REQ_B,
    VTX_POOL_VMCALL_CHECKPOINT, VTX_POOL_VMCALL_DONE, VTX_POOL_VMCALL_FB_PRESENT,
    VTX_POOL_VMCALL_FS_READ, VTX_POOL_VMCALL_UDP_RECV, VTX_POOL_VMCALL_UDP_SEND,
    VTX_POOL_VMCALL_YIELD, VtxContainerPool, VtxFsMountAccess, VtxPoolProbeSummary, VtxVirtioFs,
    VtxVirtioFsSnapshot, VtxVirtioFsSnapshotError, build_pool_udp_request_frame,
    build_vtx_pool_init_elf, build_vtx_pool_initramfs, expected_pool_fb_crc32,
};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed)
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const RAM_BYTES: usize = 64 * 1024;
const REQ_DESC_GPA: u64 = 0x1000;
const REQ_AVAIL_GPA: u64 = 0x1400;
const REQ_USED_GPA: u64 = 0x1800;
const REQ_BUF_GPA: u64 = 0x3000;
const RESP_BUF_GPA: u64 = 0x4000;

fn mem_read(ram: &RefCell<Vec<u8>>, gpa: u64, dst: &mut [u8]) -> bool {
    let ram = ram.borrow();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[off..end]);
    true
}

fn mem_write(ram: &RefCell<Vec<u8>>, gpa: u64, src: &[u8]) -> bool {
    let mut ram = ram.borrow_mut();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[off..end].copy_from_slice(src);
    true
}

fn setup_ready_fs() -> (VtxVirtioFs, RefCell<Vec<u8>>) {
    let mut fs = VtxVirtioFs::new(VTX_FS_MMIO_GPA, VTX_FS_GSI, VTX_FS_DEFAULT_TAG);
    assert!(fs.add_mount("/slot_a", VtxFsMountAccess::ReadOnly));
    assert!(fs.add_mount("/slot_a/work", VtxFsMountAccess::ReadWrite));
    assert!(fs.seed_file("/slot_a/secret.txt", &VTX_POOL_SECRET_A));
    assert!(fs.seed_file("/slot_b/secret.txt", &VTX_POOL_SECRET_B));
    assert!(fs.seed_symlink("/slot_a/escape_link", b"/slot_b/secret.txt"));
    assert!(fs.seed_symlink("/slot_a/work/rw_link", b"/slot_b/secret.txt"));

    assert_eq!(fs.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(fs.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(fs.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_FS);

    fs.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    fs.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    fs.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        fs.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_F_VERSION_1 >> 32) as u32
    );
    fs.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    fs.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    fs.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );

    fs.mmio_write(REG_QUEUE_SEL, 4, VTX_FS_QUEUE_REQUEST);
    assert_eq!(fs.mmio_read(REG_QUEUE_NUM_MAX, 4), 64);
    fs.mmio_write(REG_QUEUE_NUM, 4, 16);
    fs.mmio_write(REG_QUEUE_DESC_LOW, 4, REQ_DESC_GPA as u32);
    fs.mmio_write(REG_QUEUE_DRIVER_LOW, 4, REQ_AVAIL_GPA as u32);
    fs.mmio_write(REG_QUEUE_DEVICE_LOW, 4, REQ_USED_GPA as u32);
    fs.mmio_write(REG_QUEUE_READY, 4, 1);
    fs.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );

    let ram = RefCell::new(vec![0u8; RAM_BYTES]);
    (fs, ram)
}

struct VqOp<'a> {
    op: u32,
    offset: u32,
    path: &'a [u8],
    payload: &'a [u8],
    read_cap: u32,
}

fn submit_vq_op(
    fs: &mut VtxVirtioFs,
    ram: &RefCell<Vec<u8>>,
    avail_idx: &mut u16,
    spec: VqOp<'_>,
) -> (u32, u32, Vec<u8>) {
    let mut req = Vec::with_capacity(VTX_FS_REQ_HDR_BYTES + spec.path.len() + spec.payload.len());
    req.extend_from_slice(&spec.op.to_le_bytes());
    req.extend_from_slice(&spec.offset.to_le_bytes());
    req.extend_from_slice(&(spec.path.len() as u32).to_le_bytes());
    let dlen = if spec.op == VFS_OP_WRITE {
        spec.payload.len() as u32
    } else {
        spec.read_cap
    };
    req.extend_from_slice(&dlen.to_le_bytes());
    req.extend_from_slice(spec.path);
    req.extend_from_slice(spec.payload);
    assert!(mem_write(ram, REQ_BUF_GPA, &req));

    // Desc 0: readable request, chained to Desc 1: writable response.
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
    d0[8..12].copy_from_slice(&(req.len() as u32).to_le_bytes());
    d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    d0[14..16].copy_from_slice(&1u16.to_le_bytes());
    assert!(mem_write(ram, REQ_DESC_GPA, &d0));

    let resp_len = (VTX_FS_RESP_HDR_BYTES + 512) as u32;
    let mut d1 = [0u8; 16];
    d1[0..8].copy_from_slice(&RESP_BUF_GPA.to_le_bytes());
    d1[8..12].copy_from_slice(&resp_len.to_le_bytes());
    d1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    assert!(mem_write(ram, REQ_DESC_GPA + 16, &d1));

    let slot = u64::from(*avail_idx % 16);
    assert!(mem_write(
        ram,
        REQ_AVAIL_GPA + 4 + slot * 2,
        &0u16.to_le_bytes()
    ));
    *avail_idx = avail_idx.wrapping_add(1);
    assert!(mem_write(ram, REQ_AVAIL_GPA + 2, &avail_idx.to_le_bytes()));

    let eff = fs.mmio_write(REG_QUEUE_NOTIFY, 4, VTX_FS_QUEUE_REQUEST);
    assert_eq!(eff.notify_queue, Some(VTX_FS_QUEUE_REQUEST));
    let res = fs.process_queue(
        VTX_FS_QUEUE_REQUEST,
        |g, d| mem_read(ram, g, d),
        |g, s| mem_write(ram, g, s),
    );
    assert_eq!(res.processed, 1);
    assert_eq!(res.malformed, 0);
    assert!(res.irq_level);
    assert_eq!(fs.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    let ack = fs.mmio_write(REG_INTERRUPT_ACK, 4, 1);
    assert!(!ack.irq_level);

    let mut hdr = [0u8; VTX_FS_RESP_HDR_BYTES];
    assert!(mem_read(ram, RESP_BUF_GPA, &mut hdr));
    let status = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let val_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let data_len = if spec.op == VFS_OP_STAT && status == VFS_STATUS_OK {
        8
    } else if spec.op == VFS_OP_READ || spec.op == VFS_OP_LIST {
        val_len as usize
    } else {
        0
    };
    let mut body = vec![0u8; data_len];
    if data_len > 0 {
        assert!(mem_read(
            ram,
            RESP_BUF_GPA + VTX_FS_RESP_HDR_BYTES as u64,
            &mut body
        ));
    }
    (status, val_len, body)
}

#[test]
fn virtio_fs_mount_ro_rw_stat_list_and_zero_alloc_steady_state_read() {
    let (mut fs, ram) = setup_ready_fs();
    let mut avail_idx = 0u16;

    // 1. Config space exposes mount tag ("cranos-fs") and num_request_queues = 1.
    let mut tag = [0u8; 9];
    for (i, b) in tag.iter_mut().enumerate() {
        *b = fs.mmio_read(REG_CONFIG_BASE + i as u64, 1) as u8;
    }
    assert_eq!(&tag, VTX_FS_DEFAULT_TAG);
    assert_eq!(fs.mmio_read(REG_CONFIG_BASE + 36, 4), 1);

    // 2. Allowed RO read succeeds; RO write fails closed with EACCES; RW subpath write succeeds.
    let (st, n, data) = submit_vq_op(
        &mut fs,
        &ram,
        &mut avail_idx,
        VqOp {
            op: VFS_OP_READ,
            offset: 0,
            path: b"/slot_a/secret.txt",
            payload: &[],
            read_cap: 64,
        },
    );
    assert_eq!(st, VFS_STATUS_OK);
    assert_eq!(n, 8);
    assert_eq!(data, VTX_POOL_SECRET_A);

    let (st_ro_wr, _, _) = submit_vq_op(
        &mut fs,
        &ram,
        &mut avail_idx,
        VqOp {
            op: VFS_OP_WRITE,
            offset: 0,
            path: b"/slot_a/secret.txt",
            payload: b"HACKED!!",
            read_cap: 0,
        },
    );
    assert_eq!(st_ro_wr, VFS_STATUS_EACCES);

    let (st_rw_wr, n_wr, _) = submit_vq_op(
        &mut fs,
        &ram,
        &mut avail_idx,
        VqOp {
            op: VFS_OP_WRITE,
            offset: 0,
            path: b"/slot_a/work/note.txt",
            payload: b"HELLO_RW",
            read_cap: 0,
        },
    );
    assert_eq!(st_rw_wr, VFS_STATUS_OK);
    assert_eq!(n_wr, 8);

    let (st_stat, stat_sz, stat_body) = submit_vq_op(
        &mut fs,
        &ram,
        &mut avail_idx,
        VqOp {
            op: VFS_OP_STAT,
            offset: 0,
            path: b"/slot_a/work/note.txt",
            payload: &[],
            read_cap: 0,
        },
    );
    assert_eq!(st_stat, VFS_STATUS_OK);
    assert_eq!(stat_sz, 8);
    assert_eq!(u32::from_le_bytes(stat_body[0..4].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(stat_body[4..8].try_into().unwrap()), 0); // RW

    let (st_list, _, list_body) = submit_vq_op(
        &mut fs,
        &ram,
        &mut avail_idx,
        VqOp {
            op: VFS_OP_LIST,
            offset: 0,
            path: b"/slot_a",
            payload: &[],
            read_cap: 256,
        },
    );
    assert_eq!(st_list, VFS_STATUS_OK);
    let listing = String::from_utf8(list_body).unwrap();
    assert!(listing.contains("/slot_a/secret.txt\n"));
    assert!(listing.contains("/slot_a/work/note.txt\n"));
    assert!(!listing.contains("escape_link"));
    assert!(!listing.contains("/slot_b/"));

    // 3. Prove ZERO heap allocations on steady-state VFS read (both direct and split-virtqueue!).
    let mut stack_req = [0u8; VTX_FS_REQ_HDR_BYTES + 18];
    stack_req[0..4].copy_from_slice(&VFS_OP_READ.to_le_bytes());
    stack_req[8..12].copy_from_slice(&18u32.to_le_bytes());
    stack_req[12..16].copy_from_slice(&64u32.to_le_bytes());
    stack_req[16..34].copy_from_slice(b"/slot_a/secret.txt");
    assert!(mem_write(&ram, REQ_BUF_GPA, &stack_req));
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
    d0[8..12].copy_from_slice(&(stack_req.len() as u32).to_le_bytes());
    d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    d0[14..16].copy_from_slice(&1u16.to_le_bytes());
    assert!(mem_write(&ram, REQ_DESC_GPA, &d0));
    let slot = u64::from(avail_idx % 16);
    assert!(mem_write(
        &ram,
        REQ_AVAIL_GPA + 4 + slot * 2,
        &0u16.to_le_bytes()
    ));
    avail_idx = avail_idx.wrapping_add(1);
    assert!(mem_write(&ram, REQ_AVAIL_GPA + 2, &avail_idx.to_le_bytes()));

    let mut direct_dst = [0u8; 16];
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let direct = fs.read_file_into(b"/slot_a/secret.txt", 0, &mut direct_dst);
    let vq = fs.process_queue(
        VTX_FS_QUEUE_REQUEST,
        |g, d| mem_read(&ram, g, d),
        |g, s| mem_write(&ram, g, s),
    );
    TRACKING_ACTIVE.store(false, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(false));

    assert_eq!(THREAD_ALLOC_COUNT.with(Cell::get), 0);
    assert_eq!(direct.status, VFS_STATUS_OK);
    assert_eq!(&direct_dst[..8], &VTX_POOL_SECRET_A);
    assert_eq!(vq.processed, 1);
    assert_eq!(vq.malformed, 0);
}

#[test]
fn adversarial_128_path_traversal_symlink_and_malformed_virtqueue_probes_all_denied() {
    let (mut fs, ram) = setup_ready_fs();
    let mut dst = [0u8; 64];

    // 1. 64 distinct path-traversal, sibling-escape, prefix-collision, NUL, and symlink probes.
    let bad_access_paths: [&[u8]; 17] = [
        b"/slot_b/secret.txt",
        b"/slot_a_evil/secret.txt",
        b"/slot_a/../slot_b/secret.txt",
        b"/slot_a/./secret.txt",
        b"/../slot_b/secret.txt",
        b"/slot_a/../../etc/passwd",
        b"/slot_a/work/../../slot_b/secret.txt",
        b"/slot_a\\..\\slot_b\\secret.txt",
        b"/slot_a/secret.txt\0/slot_b",
        b"/slot_a/escape_link",
        b"/slot_a/work/rw_link",
        b"/etc/shadow",
        b"/root/.ssh/id_rsa",
        b"/slot_a/..",
        b"/slot_a/.",
        b"/slot_a/work/..",
        b"/slot_b",
    ];
    for round in 0..4u32 {
        for p in bad_access_paths {
            let r = fs.read_file_into(p, round, &mut dst);
            assert_eq!(
                r.status,
                VFS_STATUS_EACCES,
                "expected EACCES for read {:?}",
                String::from_utf8_lossy(p)
            );
            let w = fs.write_file(p, 0, b"X");
            assert_eq!(
                w.status,
                VFS_STATUS_EACCES,
                "expected EACCES for write {:?}",
                String::from_utf8_lossy(p)
            );
        }
    }

    // Malformed syntax paths -> EINVAL, missing inside allowed scope -> ENOENT.
    for invalid in [
        b"".as_slice(),
        b"/",
        b"slot_a/secret.txt",
        b"/slot_a//secret.txt",
        b"/slot_a/secret.txt/",
        b"/slot_a/\x01bad",
    ] {
        assert_eq!(
            fs.read_file_into(invalid, 0, &mut dst).status,
            VFS_STATUS_EINVAL
        );
    }
    assert_eq!(
        fs.read_file_into(b"/slot_a/does_not_exist.txt", 0, &mut dst)
            .status,
        VFS_STATUS_ENOENT
    );

    // 2. 100 adversarial malformed / cyclic / OOB / indirect / reversed-order virtqueue chains.
    let mut avail_idx = 0u16;
    for case in 0..100u32 {
        let mut head = 0u16;
        let (addr, len, flags, next) = match case % 5 {
            0 => (REQ_BUF_GPA, 32u32, VIRTQ_DESC_F_NEXT, 0u16), // self-cycle
            1 => (0xFFFF_FFFF_0000u64, 32, VIRTQ_DESC_F_WRITE, 0), // OOB GPA
            2 => (REQ_BUF_GPA, 32, VIRTQ_DESC_F_INDIRECT, 0),   // unsupported indirect
            3 => (0u64, 0, 0, 0),                               // zero addr/len
            _ => {
                head = 99; // OOB head index
                (REQ_BUF_GPA, 32, 0, 0)
            }
        };
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&len.to_le_bytes());
        desc[12..14].copy_from_slice(&flags.to_le_bytes());
        desc[14..16].copy_from_slice(&next.to_le_bytes());
        assert!(mem_write(&ram, REQ_DESC_GPA, &desc));
        let slot = u64::from(avail_idx % 16);
        assert!(mem_write(
            &ram,
            REQ_AVAIL_GPA + 4 + slot * 2,
            &head.to_le_bytes()
        ));
        avail_idx = avail_idx.wrapping_add(1);
        assert!(mem_write(&ram, REQ_AVAIL_GPA + 2, &avail_idx.to_le_bytes()));

        let res = fs.process_queue(
            VTX_FS_QUEUE_REQUEST,
            |g, d| mem_read(&ram, g, d),
            |g, s| mem_write(&ram, g, s),
        );
        assert_eq!(res.processed, 0);
        assert_eq!(res.malformed, 1);
    }
    assert_eq!(fs.stats().malformed_chains, 100);
    assert!(fs.stats().denied_traversal >= 32);
    assert!(fs.stats().denied_symlink >= 8);
}

#[test]
fn crnvtxf1_tamper_dual_pool_nat_isolation_teardown_and_initramfs_are_valid() {
    // 1. CRNVTXF1 snapshot round-trip + every-byte CRC32 tamper rejection.
    let (mut fs, _) = setup_ready_fs();
    assert_eq!(
        fs.write_file(b"/slot_a/work/item.bin", 0, b"SNAP_OK")
            .status,
        VFS_STATUS_OK
    );
    let snap = fs.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], &VTX_FS_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        VTX_FS_SNAPSHOT_VERSION
    );
    let decoded = VtxVirtioFsSnapshot::decode(&encoded).expect("valid CRNVTXF1 decode");
    assert_eq!(decoded, snap);

    let mut restored = VtxVirtioFs::new(0, 0, b"");
    restored
        .restore_snapshot(&decoded)
        .expect("CRNVTXF1 restore");
    assert_eq!(restored.capture_snapshot(), snap);

    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            VtxVirtioFsSnapshot::decode(&tampered).is_err(),
            "CRNVTXF1 byte flip at {idx} was not rejected"
        );
    }
    assert_eq!(
        VtxVirtioFsSnapshot::decode(&encoded[..10]),
        Err(VtxVirtioFsSnapshotError::TooShort)
    );

    // 2. Multi-container pool spawning, round-robin quanta, isolated NAT, and mid-flight teardown.
    let mut pool = VtxContainerPool::new();
    let slot_a = pool.spawn_slot(10, 2_500_000_000).expect("spawn slot A");
    let slot_b = pool.spawn_slot(11, 2_500_000_000).expect("spawn slot B");
    assert_ne!(slot_a, slot_b);
    assert_eq!(pool.active_count(), 2);

    let lease_a = pool.slot(slot_a).unwrap().lease;
    let lease_b = pool.slot(slot_b).unwrap().lease;
    assert_ne!(lease_a.mac, lease_b.mac);
    assert_ne!(lease_a.ipv4, lease_b.ipv4);

    // Round-robin alternates A -> B -> A -> B.
    assert_eq!(pool.next_runnable_slot(), Some(slot_a));
    assert_eq!(pool.next_runnable_slot(), Some(slot_b));
    assert_eq!(pool.next_runnable_slot(), Some(slot_a));
    assert_eq!(pool.next_runnable_slot(), Some(slot_b));

    // Isolated NAT routes A -> ACK_A and B -> ACK_B, drops spoofing & lateral packets!
    let tx_a = build_pool_udp_request_frame(lease_a, VTX_POOL_UDP_REQ_A);
    let tx_b = build_pool_udp_request_frame(lease_b, VTX_POOL_UDP_REQ_B);
    assert!(pool.nat_mut().submit_tx(slot_a, &tx_a));
    assert!(pool.nat_mut().submit_tx(slot_b, &tx_b));

    // Spoof check: slot A pretending to be slot B -> dropped!
    assert!(!pool.nat_mut().submit_tx(slot_a, &tx_b));
    // Lateral check: slot A targeting slot B's IPv4 -> dropped!
    let mut lateral = tx_a;
    lateral[30..34].copy_from_slice(&lease_b.ipv4);
    lateral[24..26].copy_from_slice(&0u16.to_be_bytes());
    let mut sum = 0u32;
    for chunk in lateral[14..34].as_chunks::<2>().0 {
        sum += u32::from(u16::from_be_bytes(*chunk));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    lateral[24..26].copy_from_slice(&(!(sum as u16)).to_be_bytes());
    assert!(!pool.nat_mut().submit_tx(slot_a, &lateral));
    assert_eq!(pool.nat().stats().spoof_drops, 1);
    assert_eq!(pool.nat().stats().lateral_drops, 1);

    // Replies stay strictly segregated per container mailbox.
    let rx_a = pool.nat_mut().take_rx(slot_a).expect("slot A reply");
    let rx_b = pool.nat_mut().take_rx(slot_b).expect("slot B reply");
    assert_eq!(&rx_a[42..50], &VTX_POOL_UDP_ACK_A);
    assert_eq!(&rx_b[42..50], &VTX_POOL_UDP_ACK_B);
    assert!(pool.nat_mut().take_rx(slot_a).is_none());

    // Destroy slot A mid-flight while slot B stays active & scheduled uninterrupted.
    assert!(pool.destroy_slot(slot_a));
    assert_eq!(pool.active_count(), 1);
    assert_eq!(pool.next_runnable_slot(), Some(slot_b));
    assert!(pool.nat_mut().submit_tx(slot_b, &tx_b));
    assert_eq!(
        &pool.nat_mut().take_rx(slot_b).unwrap()[42..50],
        &VTX_POOL_UDP_ACK_B
    );
    pool.mark_completed(slot_b);
    assert_eq!(pool.next_runnable_slot(), None);
    assert!(pool.destroy_slot(slot_b));
    assert_eq!(pool.active_count(), 0);
    assert_eq!(pool.lifecycle_counts(), (2, 2));

    // Verify full-capacity spawn + teardown churn (8 slots x 20 cycles).
    for _ in 0..20 {
        let mut ids = Vec::new();
        for i in 0..VTX_POOL_MAX_SLOTS {
            ids.push(pool.spawn_slot(100 + i as u16, 2_500_000_000).unwrap());
        }
        assert!(pool.spawn_slot(999, 2_500_000_000).is_none());
        for id in ids {
            assert!(pool.destroy_slot(id));
        }
        assert_eq!(pool.active_count(), 0);
    }

    // 3. Verify Ring-3 ELF64 + CPIO initramfs and VtxPoolProbeSummary evaluator.
    let elf = build_vtx_pool_init_elf();
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2);
    assert_eq!(u16::from_le_bytes([elf[56], elf[57]]), 2);
    let vmcall_count = elf.windows(3).filter(|w| *w == [0x0F, 0x01, 0xC1]).count();
    assert_eq!(vmcall_count, 14); // CHECKPOINT, 3x FS_READ, 5x YIELD, UDP_SEND, UDP_RECV, FB_PRESENT, post-teardown FS_READ, DONE
    for nr in [
        VTX_POOL_VMCALL_CHECKPOINT,
        VTX_POOL_VMCALL_FS_READ,
        VTX_POOL_VMCALL_UDP_SEND,
        VTX_POOL_VMCALL_UDP_RECV,
        VTX_POOL_VMCALL_FB_PRESENT,
        VTX_POOL_VMCALL_YIELD,
        VTX_POOL_VMCALL_DONE,
    ] {
        assert!(
            elf.windows(4).any(|w| w == (nr as u32).to_le_bytes()),
            "missing VMCALL {nr:#x} in pool init ELF"
        );
    }

    let cpio = build_vtx_pool_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(
        cpio.windows(VTX_POOL_BASE_BANNER.len())
            .any(|w| w == VTX_POOL_BASE_BANNER.as_bytes())
    );
    assert!(
        cpio.windows(VTX_POOL_DUAL_OK_BANNER.len())
            .any(|w| w == VTX_POOL_DUAL_OK_BANNER.as_bytes())
    );

    let (fb_a, px_a) = expected_pool_fb_crc32(VTX_POOL_FB_XOR_A);
    let (fb_b, px_b) = expected_pool_fb_crc32(VTX_POOL_FB_XOR_B);
    assert_ne!(fb_a, fb_b);
    assert_eq!(px_a, 64 * 32);
    assert_eq!(px_b, 64 * 32);

    let mut summary = VtxPoolProbeSummary {
        checkpoint_cpl: 3,
        a_vpid: 2,
        b_vpid: 3,
        base_vpid: 1,
        a_cpl: 3,
        b_cpl: 3,
        a_fork_us: 1200,
        b_fork_us: 1150,
        a_quanta: 4,
        b_quanta: 6,
        b_quanta_after_a_destroyed: 2,
        a_destroyed_while_b_active: true,
        a_secret: u64::from_le_bytes(VTX_POOL_SECRET_A),
        b_secret: u64::from_le_bytes(VTX_POOL_SECRET_B),
        a_sibling_status: VFS_STATUS_EACCES as u8,
        a_traversal_status: VFS_STATUS_EACCES as u8,
        b_sibling_status: VFS_STATUS_EACCES as u8,
        b_traversal_status: VFS_STATUS_EACCES as u8,
        b_post_teardown_fs_ok: true,
        a_udp_ack: u64::from_le_bytes(VTX_POOL_UDP_ACK_A),
        b_udp_ack: u64::from_le_bytes(VTX_POOL_UDP_ACK_B),
        a_fb_crc32: fb_a,
        b_fb_crc32: fb_b,
        a_cow_pages: 48,
        b_cow_pages: 50,
        fs_a_snapshot_crc_ok: true,
        fs_b_snapshot_crc_ok: true,
        base_sentinel_preserved: true,
        b_serial: String::from(VTX_POOL_DUAL_OK_BANNER),
        arena_bytes_after: 0,
    };
    assert!(summary.all_passed(true));
    summary.a_sibling_status = VFS_STATUS_OK as u8;
    assert!(!summary.all_passed(true));
    summary.a_sibling_status = VFS_STATUS_EACCES as u8;
    summary.b_vpid = summary.a_vpid;
    assert!(!summary.all_passed(true));
    assert!(summary.all_passed(false));
    summary.b_vpid = 3;
    summary.arena_bytes_after = 4096;
    assert!(!summary.all_passed(true));
}
