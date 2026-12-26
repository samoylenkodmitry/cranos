use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::guest_eth::{ipv4_checksum, ipv4_transport_checksum};
use cranos_runtime::virtual_e1000::{VirtualE1000, ethernet_crc32};
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_xhci::VirtualXhci;

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

// Counts heap allocations initiated on the thread running the hot-path verification loop.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_no_alloc<R>(f: impl FnOnce() -> R) -> R {
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    let allocs = HOT_ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = HOT_REALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = HOT_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero heap allocations in hot loop, observed allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
    out
}

struct BenchMem {
    bytes: Vec<u8>,
    deny_read: core::ops::Range<u64>,
    write_calls: u64,
}

impl BenchMem {
    fn new(size: usize) -> Self {
        Self {
            bytes: vec![0u8; size],
            deny_read: 0..0,
            write_calls: 0,
        }
    }

    fn write_u32(&mut self, gpa: u64, val: u32) {
        assert!(self.write_gpa(gpa, &val.to_le_bytes()));
    }

    fn write_u64(&mut self, gpa: u64, val: u64) {
        assert!(self.write_gpa(gpa, &val.to_le_bytes()));
    }

    fn write_trb(&mut self, gpa: u64, param: u64, status: u32, control: u32) {
        self.write_u64(gpa, param);
        self.write_u32(gpa + 8, status);
        self.write_u32(gpa + 12, control);
    }

    fn read_trb(&self, gpa: u64) -> (u64, u32, u32) {
        let mut raw = [0u8; 16];
        assert!(self.read_gpa(gpa, &mut raw));
        (
            u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            u32::from_le_bytes(raw[12..16].try_into().unwrap()),
        )
    }
}

impl NvmeGuestMem for BenchMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let end = gpa.saturating_add(dst.len() as u64);
        if self.deny_read.start < end && gpa < self.deny_read.end {
            return false;
        }
        let s = gpa as usize;
        if s.checked_add(dst.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        dst.copy_from_slice(&self.bytes[s..s + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        self.write_calls = self.write_calls.saturating_add(1);
        let s = gpa as usize;
        if s.checked_add(src.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        self.bytes[s..s + src.len()].copy_from_slice(src);
        true
    }
}

const E1000_RX_RING: u64 = 0x1000;
const E1000_TX_RING: u64 = 0x2000;
const E1000_RX_BUFS: u64 = 0x1_0000;
const E1000_TX_BUFS: u64 = 0x6_0000;
const E1000_RING_DESCS: u32 = 64;

fn setup_e1000(nic: &mut VirtualE1000, mem: &mut BenchMem) {
    nic.write32(0x2800, E1000_RX_RING as u32, mem, |_| {});
    nic.write32(0x2804, 0, mem, |_| {});
    nic.write32(0x2808, E1000_RING_DESCS * 16, mem, |_| {});
    for i in 0..u64::from(E1000_RING_DESCS) {
        let mut d = [0u8; 16];
        let buf = E1000_RX_BUFS + i * 2048;
        d[0..8].copy_from_slice(&buf.to_le_bytes());
        mem.write_gpa(E1000_RX_RING + i * 16, &d);
    }
    nic.write32(0x2810, 0, mem, |_| {});
    nic.write32(0x2818, E1000_RING_DESCS - 1, mem, |_| {});
    nic.write32(0x5000, (1 << 8) | (1 << 9), mem, |_| {}); // RXCSUM: IPOFLD | TUOFLD
    nic.write32(0x0100, (1 << 1) | (1 << 15) | (1 << 26), mem, |_| {}); // RCTL: EN | BAM | SECRC

    nic.write32(0x3800, E1000_TX_RING as u32, mem, |_| {});
    nic.write32(0x3804, 0, mem, |_| {});
    nic.write32(0x3808, E1000_RING_DESCS * 16, mem, |_| {});
    nic.write32(0x3810, 0, mem, |_| {});
    nic.write32(0x3818, 0, mem, |_| {});
    nic.write32(0x0400, (1 << 1) | (1 << 3), mem, |_| {}); // TCTL: EN | PSP
}

fn sample_short_frame(len: usize) -> Vec<u8> {
    let mut pkt = vec![0x42u8; len];
    pkt[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
    pkt[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);
    pkt[12..14].copy_from_slice(&0x0806u16.to_be_bytes());
    pkt
}

fn sample_ipv4_tcp(len: usize) -> Vec<u8> {
    assert!(len >= 54);
    let mut pkt = vec![0u8; len];
    pkt[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
    pkt[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);
    pkt[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let ip_len = (len - 14) as u16;
    pkt[14] = 0x45;
    pkt[16..18].copy_from_slice(&ip_len.to_be_bytes());
    pkt[23] = 6; // TCP
    pkt[26..30].copy_from_slice(&[10, 0, 2, 15]);
    pkt[30..34].copy_from_slice(&[1, 1, 1, 1]);
    pkt[34..36].copy_from_slice(&50000u16.to_be_bytes());
    pkt[36..38].copy_from_slice(&443u16.to_be_bytes());
    pkt[46] = 0x50;
    for (i, b) in pkt[54..].iter_mut().enumerate() {
        *b = ((i * 17 + 5) & 0xFF) as u8;
    }
    // Seed valid checksums for RX checksum validation tests too.
    let ip_ck = ipv4_checksum(&pkt[14..34]);
    pkt[24..26].copy_from_slice(&ip_ck.to_be_bytes());
    let tcp_ck = ipv4_transport_checksum([10, 0, 2, 15], [1, 1, 1, 1], 6, &pkt[34..]);
    pkt[50..52].copy_from_slice(&tcp_ck.to_be_bytes());
    pkt
}

const XHCI_DCBAA: u64 = 0x20_0400;
const XHCI_ERST: u64 = 0x20_0800;
const XHCI_CMD_RING: u64 = 0x20_1000;
const XHCI_ER_SEG0: u64 = 0x20_2000;
const XHCI_ER_SEG1: u64 = 0x20_3000;
const XHCI_OUT_DC: u64 = 0x20_4000;
const XHCI_IN_CTX: u64 = 0x20_5000;
const XHCI_EP0_RING: u64 = 0x20_6000;
const XHCI_EP1_RING: u64 = 0x20_7000;
const XHCI_EP0_DATA: u64 = 0x20_8000;
const XHCI_EP1_DATA: u64 = 0x20_9000;

fn setup_xhci(xhci: &mut VirtualXhci, mem: &mut BenchMem) {
    xhci.write32(0x0040, 1 << 1, mem); // HCRST
    mem.write_u64(XHCI_DCBAA + 8, XHCI_OUT_DC);
    xhci.write32(0x0078, 1, mem); // CONFIG
    xhci.write64(0x0070, XHCI_DCBAA, mem); // DCBAAP
    xhci.write64(0x0058, XHCI_CMD_RING | 1, mem); // CRCR

    mem.write_u64(XHCI_ERST, XHCI_ER_SEG0);
    mem.write_u32(XHCI_ERST + 8, 64);
    mem.write_u64(XHCI_ERST + 16, XHCI_ER_SEG1);
    mem.write_u32(XHCI_ERST + 24, 64);
    xhci.write32(0x1028, 2, mem); // ERSTSZ
    xhci.write64(0x1038, XHCI_ER_SEG0, mem); // ERDP
    xhci.write64(0x1030, XHCI_ERST, mem); // ERSTBA
    xhci.write32(0x1020, 0x02, mem); // IMAN.IE
    xhci.write32(0x0040, 0x05, mem); // RS | INTE

    let sc = xhci.read32(0x0440, 0);
    xhci.write32(0x0440, (sc & !(0xFE << 17)) | (1 << 4), mem);

    mem.write_trb(XHCI_CMD_RING, 0, 0, (9 << 10) | 1);
    mem.write_u32(XHCI_IN_CTX + 4, 0x3);
    mem.write_u32(XHCI_IN_CTX + 32, (1 << 27) | (1 << 20));
    mem.write_u64(XHCI_IN_CTX + 64 + 8, XHCI_EP0_RING | 1);
    mem.write_trb(
        XHCI_CMD_RING + 16,
        XHCI_IN_CTX,
        0,
        (11 << 10) | (1 << 24) | 1,
    );
    mem.write_u32(XHCI_IN_CTX + 0x100 + 4, 1 << 3);
    mem.write_u32(XHCI_IN_CTX + 0x100 + 32, (2 << 27) | (1 << 20));
    mem.write_u64(XHCI_IN_CTX + 0x100 + 128 + 8, XHCI_EP1_RING | 1);
    mem.write_trb(
        XHCI_CMD_RING + 32,
        XHCI_IN_CTX + 0x100,
        0,
        (12 << 10) | (1 << 24) | 1,
    );
    xhci.write32(0x2000, 0, mem);
    assert!(xhci.tablet_active());

    xhci.write64(0x1038, (XHCI_ER_SEG0 + 5 * 16) | (1 << 3), mem);
}

#[test]
fn zero_heap_allocations_across_10000_steady_state_e1000_tx_rx_and_tso_frames() {
    let mut mem = BenchMem::new(4 << 20);
    let mut nic = VirtualE1000::new(true);
    setup_e1000(&mut nic, &mut mem);

    let frame_1500 = sample_ipv4_tcp(1500);
    let frame_50 = sample_short_frame(50);
    let frame_tso = sample_ipv4_tcp(6054);
    mem.write_gpa(E1000_TX_BUFS, &frame_1500);
    mem.write_gpa(E1000_TX_BUFS + 4096, &frame_50);
    mem.write_gpa(E1000_TX_BUFS + 8192, &frame_tso);

    let mut tdt = 0u32;
    let mut rdt = E1000_RING_DESCS - 1;

    // Install TSO context once and warm up tx.buf, tx.seg_buf, and tx.emit_buf capacities.
    let mut ctx_d = [0u8; 16];
    ctx_d[0] = 14;
    ctx_d[1] = 24;
    ctx_d[2..4].copy_from_slice(&33u16.to_le_bytes());
    ctx_d[4] = 34;
    ctx_d[5] = 50;
    ctx_d[8..10].copy_from_slice(&5784u16.to_le_bytes());
    ctx_d[11] = (1 << 5) | (1 << 0) | (1 << 1) | (1 << 2);
    ctx_d[13] = 54;
    ctx_d[14..16].copy_from_slice(&1446u16.to_le_bytes());
    mem.write_gpa(E1000_TX_RING + u64::from(tdt) * 16, &ctx_d);
    tdt = (tdt + 1) % E1000_RING_DESCS;

    // Warmup 1: 1500 B VLAN TX
    let mut w1 = [0u8; 16];
    w1[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
    w1[8..10].copy_from_slice(&1500u16.to_le_bytes());
    w1[11] = (1 << 0) | (1 << 3) | (1 << 6); // EOP | RS | VLE
    w1[14..16].copy_from_slice(&0x002Au16.to_le_bytes());
    mem.write_gpa(E1000_TX_RING + u64::from(tdt) * 16, &w1);
    tdt = (tdt + 1) % E1000_RING_DESCS;

    // Warmup 2: TSO burst (sizes seg_buf + buf cleanly)
    let mut w2 = [0u8; 16];
    w2[0..8].copy_from_slice(&(E1000_TX_BUFS + 8192).to_le_bytes());
    w2[8..10].copy_from_slice(&5838u16.to_le_bytes());
    w2[10] = 1 << 4;
    w2[11] = (1 << 5) | (1 << 2) | (1 << 0) | (1 << 3);
    w2[13] = 0x03;
    mem.write_gpa(E1000_TX_RING + u64::from(tdt) * 16, &w2);
    tdt = (tdt + 1) % E1000_RING_DESCS;
    nic.write32(0x3818, tdt, &mut mem, |_| {});

    measure_no_alloc(|| {
        let mut emitted = 0u64;
        for i in 0..10_000usize {
            let gpa = E1000_TX_RING + u64::from(tdt) * 16;
            match i % 5 {
                0 => {
                    // 1500 B Legacy TX (non-zero payload at offsets 50..60)
                    let mut d = [0u8; 16];
                    d[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
                    d[8..10].copy_from_slice(&1500u16.to_le_bytes());
                    d[11] = (1 << 0) | (1 << 3);
                    mem.write_gpa(gpa, &d);
                    tdt = (tdt + 1) % E1000_RING_DESCS;
                    nic.write32(0x3818, tdt, &mut mem, |f| {
                        assert_eq!(f.len(), 1500);
                        emitted += 1;
                    });
                }
                1 => {
                    // 50 B short TX immediately after 1500 B frame -> trailer 50..60 MUST be zero!
                    let mut d = [0u8; 16];
                    d[0..8].copy_from_slice(&(E1000_TX_BUFS + 4096).to_le_bytes());
                    d[8..10].copy_from_slice(&50u16.to_le_bytes());
                    d[11] = (1 << 0) | (1 << 3);
                    mem.write_gpa(gpa, &d);
                    tdt = (tdt + 1) % E1000_RING_DESCS;
                    nic.write32(0x3818, tdt, &mut mem, |f| {
                        assert_eq!(f.len(), 60);
                        assert!(f[50..60].iter().all(|&b| b == 0));
                        emitted += 1;
                    });
                }
                2 => {
                    // Multi-descriptor 2-chunk TX (700 + 800 B)
                    let gpa2 = E1000_TX_RING + u64::from((tdt + 1) % E1000_RING_DESCS) * 16;
                    let mut d0 = [0u8; 16];
                    d0[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
                    d0[8..10].copy_from_slice(&700u16.to_le_bytes());
                    let mut d1 = [0u8; 16];
                    d1[0..8].copy_from_slice(&(E1000_TX_BUFS + 700).to_le_bytes());
                    d1[8..10].copy_from_slice(&800u16.to_le_bytes());
                    d1[11] = (1 << 0) | (1 << 3);
                    mem.write_gpa(gpa, &d0);
                    mem.write_gpa(gpa2, &d1);
                    tdt = (tdt + 2) % E1000_RING_DESCS;
                    nic.write32(0x3818, tdt, &mut mem, |f| {
                        assert_eq!(f.len(), 1500);
                        emitted += 1;
                    });
                }
                3 => {
                    // Extended Data VLAN TX
                    let mut d = [0u8; 16];
                    d[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
                    d[8..10].copy_from_slice(&1500u16.to_le_bytes());
                    d[10] = 1 << 4;
                    d[11] = (1 << 5) | (1 << 0) | (1 << 3) | (1 << 6);
                    d[14..16].copy_from_slice(&0x0042u16.to_le_bytes());
                    mem.write_gpa(gpa, &d);
                    tdt = (tdt + 1) % E1000_RING_DESCS;
                    nic.write32(0x3818, tdt, &mut mem, |f| {
                        assert_eq!(f.len(), 1504);
                        assert_eq!(&f[12..16], &[0x81, 0x00, 0x00, 0x42]);
                        emitted += 1;
                    });
                }
                _ => {
                    // Extended TSO (4 MSS segments)
                    let mut d = [0u8; 16];
                    d[0..8].copy_from_slice(&(E1000_TX_BUFS + 8192).to_le_bytes());
                    d[8..10].copy_from_slice(&5838u16.to_le_bytes());
                    d[10] = 1 << 4;
                    d[11] = (1 << 5) | (1 << 2) | (1 << 0) | (1 << 3);
                    d[13] = 0x03;
                    mem.write_gpa(gpa, &d);
                    tdt = (tdt + 1) % E1000_RING_DESCS;
                    nic.write32(0x3818, tdt, &mut mem, |f| {
                        assert_eq!(f.len(), 1500);
                        emitted += 1;
                    });
                }
            }

            // Paired RX 1500 B + 50 B every iteration
            let rx_pkt = if i % 2 == 0 { &frame_1500 } else { &frame_50 };
            assert!(nic.receive_frame(rx_pkt, &mut mem));
            rdt = (rdt + 1) % E1000_RING_DESCS;
            nic.write32(0x2818, rdt, &mut mem, |_| {});
            let _ = nic.read32(0x00C0);
        }
        assert_eq!(emitted, 16_000);
    });
}

#[test]
fn zero_heap_allocations_across_xhci_lifecycle_10000_hid_and_ep0_ops() {
    let mut mem = BenchMem::new(4 << 20);

    // Cold lifecycle through enum, EP0, ERST multi-segment, and 10,000 EP1 reports with ZERO allocs!
    measure_no_alloc(|| {
        let mut xhci = VirtualXhci::new();
        setup_xhci(&mut xhci, &mut mem);

        // 2,000 EP0 Control IN transfers (all descriptors + strings + GET_REPORT)
        let mut ep0_idx = 0u64;
        let mut ep0_pcs = true;
        for k in 0..2_000u32 {
            let setup_val: u64 = match k % 8 {
                0 => 0x0012_0100_0000_0680,
                1 => 0x0022_0200_0000_0680,
                2 => 0x0004_0300_0409_0680,
                3 => 0x0040_0301_0409_0680,
                4 => 0x0040_0302_0409_0680,
                5 => 0x0009_2100_0000_0681,
                6 => 0x004A_2200_0000_0681,
                _ => 0x0006_0100_0000_01A1,
            };
            let len = (setup_val >> 48) as u32;
            let put_ep0 = |mem: &mut BenchMem,
                           ep0_idx: &mut u64,
                           ep0_pcs: &mut bool,
                           p: u64,
                           s: u32,
                           c: u32| {
                mem.write_trb(XHCI_EP0_RING + *ep0_idx * 16, p, s, c | u32::from(*ep0_pcs));
                *ep0_idx += 1;
                if *ep0_idx == 63 {
                    mem.write_trb(
                        XHCI_EP0_RING + 63 * 16,
                        XHCI_EP0_RING,
                        0,
                        (6 << 10) | (1 << 1) | u32::from(*ep0_pcs),
                    );
                    *ep0_idx = 0;
                    *ep0_pcs = !*ep0_pcs;
                }
            };
            put_ep0(
                &mut mem,
                &mut ep0_idx,
                &mut ep0_pcs,
                setup_val,
                8,
                (2 << 10) | (1 << 6) | (3 << 16),
            );
            put_ep0(
                &mut mem,
                &mut ep0_idx,
                &mut ep0_pcs,
                XHCI_EP0_DATA,
                len,
                (3 << 10) | (1 << 16),
            );
            put_ep0(
                &mut mem,
                &mut ep0_idx,
                &mut ep0_pcs,
                0,
                0,
                (4 << 10) | (1 << 5),
            );
            xhci.write32(0x2004, 1, &mut mem);
        }

        // Keep EP1 IN TRBs armed ahead of consumer
        const EP1_SLOTS: u64 = 64;
        mem.write_trb(
            XHCI_EP1_RING + 63 * 16,
            XHCI_EP1_RING,
            0,
            (6 << 10) | (1 << 1) | 1,
        );
        mem.write_trb(XHCI_EP1_RING, XHCI_EP1_DATA, 6, (1 << 10) | (1 << 5) | 1);
        xhci.write32(0x2004, 3, &mut mem);

        let mut ep1_tail = 1u64;
        let mut ep1_pcs = true;
        let mut er_seg = 0usize;
        let mut er_idx = 5u32;

        for i in 0..10_000u32 {
            // Arm next EP1 IN TRB before report delivery
            mem.write_trb(
                XHCI_EP1_RING + ep1_tail * 16,
                XHCI_EP1_DATA + ep1_tail * 16,
                6,
                (1 << 10) | (1 << 5) | u32::from(ep1_pcs),
            );
            ep1_tail += 1;
            if ep1_tail == EP1_SLOTS - 1 {
                mem.write_trb(
                    XHCI_EP1_RING + 63 * 16,
                    XHCI_EP1_RING,
                    0,
                    (6 << 10) | (1 << 1) | u32::from(ep1_pcs),
                );
                ep1_tail = 0;
                ep1_pcs = !ep1_pcs;
            }
            match i % 3 {
                0 => xhci.push_abs_motion((i * 13) % 1280, (i * 7) % 800, 1280, 800),
                1 => xhci.push_button(272, (i & 1) == 0),
                _ => xhci.push_wheel(4, 1),
            }
            xhci.flush_pending_reports(&mut mem);
            if i % 16 == 15 {
                er_idx += 16;
                if er_idx >= 64 {
                    er_idx -= 64;
                    er_seg = 1 - er_seg;
                }
                let base = if er_seg == 0 {
                    XHCI_ER_SEG0
                } else {
                    XHCI_ER_SEG1
                };
                xhci.write64(0x1038, (base + u64::from(er_idx) * 16) | (1 << 3), &mut mem);
                xhci.write32(0x1020, 0x03, &mut mem);
                xhci.write32(0x2004, 3, &mut mem);
            }
        }

        // Exercise button ring overflow, release_all_buttons, focus loss, and idle no-op flushes
        for b in 0..80u32 {
            xhci.push_button(272, b % 2 == 0);
        }
        xhci.release_all_buttons();
        xhci.on_focus_change(false);
        xhci.flush_pending_reports(&mut mem);

        // Idle flushes with no pending report do zero allocations AND zero guest RAM writes
        let writes_before = mem.write_calls;
        for _ in 0..1_000 {
            xhci.flush_pending_reports(&mut mem);
        }
        assert_eq!(mem.write_calls, writes_before);
        assert_eq!(xhci.total_ep0_transfers(), 2_000);
        assert!(xhci.total_reports() >= 9_000);
    });
}

#[test]
fn e1000_and_xhci_bit_exact_differential_edge_cases_and_snapshots() {
    let mut mem = BenchMem::new(4 << 20);
    let mut nic = VirtualE1000::new(true);
    setup_e1000(&mut nic, &mut mem);

    // 1. Differential IPv4/TCP/UDP TX & RX checksum offload parity across odd/even/all-0xFF sizes.
    for payload_len in [0usize, 1, 2, 7, 8, 9, 15, 64, 511, 1460] {
        let frame_len = 14 + 20 + 20 + payload_len;
        let mut raw = vec![0u8; frame_len];
        raw[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        raw[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);
        raw[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
        raw[14] = 0x45;
        raw[16..18].copy_from_slice(&((frame_len - 14) as u16).to_be_bytes());
        raw[23] = 6;
        raw[26..30].copy_from_slice(&[10, 0, 2, 15]);
        raw[30..34].copy_from_slice(&[1, 1, 1, 1]);
        raw[34..36].copy_from_slice(&12345u16.to_be_bytes());
        raw[36..38].copy_from_slice(&443u16.to_be_bytes());
        raw[46] = 0x50;
        for (i, b) in raw[54..].iter_mut().enumerate() {
            *b = if payload_len == 64 {
                0xFF
            } else {
                ((i * 37 + payload_len) & 0xFF) as u8
            };
        }
        // Seed IPv4 pseudo-header checksum before TX offload (Intel 8254x hardware expectation)
        let pseudo_sum = {
            let mut s = 0u32;
            s += u32::from(u16::from_be_bytes([10, 0]));
            s += u32::from(u16::from_be_bytes([2, 15]));
            s += u32::from(u16::from_be_bytes([1, 1]));
            s += u32::from(u16::from_be_bytes([1, 1]));
            s += 6u32 + (20 + payload_len) as u32;
            while s > 0xFFFF {
                s = (s & 0xFFFF) + (s >> 16);
            }
            s as u16
        };
        raw[50..52].copy_from_slice(&pseudo_sum.to_be_bytes());

        // Set context once per packet length
        let tdt = nic.read32(0x3818);
        let mut ctx_d = [0u8; 16];
        ctx_d[0] = 14;
        ctx_d[1] = 24;
        ctx_d[2..4].copy_from_slice(&33u16.to_le_bytes());
        ctx_d[4] = 34;
        ctx_d[5] = 50;
        ctx_d[11] = (1 << 5) | (1 << 1) | (1 << 0); // DEXT | IP | TCP
        mem.write_gpa(E1000_TX_RING + u64::from(tdt) * 16, &ctx_d);
        let tdt2 = (tdt + 1) % E1000_RING_DESCS;
        mem.write_gpa(E1000_TX_BUFS, &raw);
        let mut data_d = [0u8; 16];
        data_d[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
        data_d[8..10].copy_from_slice(&(frame_len as u16).to_le_bytes());
        data_d[10] = 1 << 4;
        data_d[11] = (1 << 5) | (1 << 0) | (1 << 3);
        data_d[13] = 0x03; // IXSM | TXSM
        mem.write_gpa(E1000_TX_RING + u64::from(tdt2) * 16, &data_d);
        let tdt3 = (tdt2 + 1) % E1000_RING_DESCS;

        let mut tx_out = Vec::new();
        nic.write32(0x3818, tdt3, &mut mem, |f| tx_out = f.to_vec());
        // Oracle verification via `guest_eth`
        assert_eq!(
            ipv4_checksum(&tx_out[14..34]),
            0,
            "ip csum len={payload_len}"
        );
        assert_eq!(
            ipv4_transport_checksum([10, 0, 2, 15], [1, 1, 1, 1], 6, &tx_out[34..frame_len]),
            0,
            "tcp csum len={payload_len}"
        );

        // Feed TX frame back through RX and confirm hardware RXCSUM marks IPCS|TCPCS
        let rdh_before = nic.read32(0x2810);
        assert!(nic.receive_frame(&tx_out[..frame_len], &mut mem));
        let mut rx_d = [0u8; 16];
        assert!(mem.read_gpa(E1000_RX_RING + u64::from(rdh_before) * 16, &mut rx_d));
        assert_eq!(rx_d[12], (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6)); // DD|EOP|TCPCS|IPCS
        // Flip one payload byte -> RXCSUM must withhold TCPCS (keep only IPCS)
        let mut bad = tx_out[..frame_len].to_vec();
        bad[38] ^= 1;
        let rdh_bad = nic.read32(0x2810);
        assert!(nic.receive_frame(&bad, &mut mem));
        assert!(mem.read_gpa(E1000_RX_RING + u64::from(rdh_bad) * 16, &mut rx_d));
        assert_eq!(rx_d[12], (1 << 0) | (1 << 1) | (1 << 6)); // IPCS only
        nic.write32(0x2818, (rdh_bad) % E1000_RING_DESCS, &mut mem, |_| {});
        let _ = nic.read32(0x00C0);
    }

    // 2. Partial failing 2-descriptor TX read: failing descriptor leaves buf_len cleanly at prior valid chunk.
    let mut nic2 = VirtualE1000::new(true);
    setup_e1000(&mut nic2, &mut mem);
    mem.bytes[E1000_TX_BUFS as usize..E1000_TX_BUFS as usize + 64].fill(0x33);
    mem.deny_read = (E1000_TX_BUFS + 4096)..(E1000_TX_BUFS + 8192);
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
    d0[8..10].copy_from_slice(&64u16.to_le_bytes());
    let mut d1 = [0u8; 16];
    d1[0..8].copy_from_slice(&(E1000_TX_BUFS + 4096).to_le_bytes());
    d1[8..10].copy_from_slice(&64u16.to_le_bytes());
    d1[11] = (1 << 0) | (1 << 3);
    mem.write_gpa(E1000_TX_RING, &d0);
    mem.write_gpa(E1000_TX_RING + 16, &d1);
    let mut emitted_fail = Vec::new();
    nic2.write32(0x3818, 2, &mut mem, |f| emitted_fail = f.to_vec());
    assert_eq!(emitted_fail.len(), 64);
    assert!(emitted_fail.iter().all(|&b| b == 0x33));
    mem.deny_read = 0..0;

    // CRC32 consistency + snapshot/clone invariance for both E1000 and xHCI
    let fcs_check = ethernet_crc32(&emitted_fail);
    assert_ne!(fcs_check, 0);
    let nic_snap = nic.encode_snapshot();
    assert_eq!(nic.clone().encode_snapshot(), nic_snap);
    let nic_restored = VirtualE1000::decode_snapshot(&nic_snap).expect("decode e1000");
    assert_eq!(nic_restored.encode_snapshot(), nic_snap);

    let mut xhci = VirtualXhci::new();
    setup_xhci(&mut xhci, &mut mem);
    // Overflow button ring (>64 pushes) -> last push updates final state to released (0)
    for b in 0..75u32 {
        xhci.push_button(272, b % 2 == 0);
    }
    assert_eq!(xhci.current_pointer_state().2, 1);
    xhci.push_button(272, false);
    assert_eq!(xhci.current_pointer_state().2, 0);

    // Check ERST multi-segment wrap + snapshot round-trip
    let xhci_snap = xhci.encode_snapshot();
    assert_eq!(xhci.clone().encode_snapshot(), xhci_snap);
    let mut xhci_restored = VirtualXhci::decode_snapshot(&xhci_snap).expect("decode xhci");
    assert_eq!(xhci_restored.encode_snapshot(), xhci_snap);
    mem.write_trb(XHCI_EP1_RING, XHCI_EP1_DATA, 6, (1 << 10) | (1 << 5) | 1);
    xhci_restored.push_abs_motion(640, 400, 1280, 800);
    xhci_restored.write32(0x2004, 3, &mut mem);
    assert_eq!(xhci_restored.total_reports(), 1);
    let (p, _, _) = mem.read_trb(XHCI_ER_SEG0 + 5 * 16);
    assert_eq!(p, XHCI_EP1_RING);
}

#[test]
#[ignore]
fn bench_e1000_and_xhci_throughput() {
    let mut mem = BenchMem::new(4 << 20);
    let mut nic = VirtualE1000::new(true);
    setup_e1000(&mut nic, &mut mem);

    let frame_1500 = sample_ipv4_tcp(1500);
    let frame_50 = sample_short_frame(50);
    let frame_6000 = sample_ipv4_tcp(6054);
    mem.write_gpa(E1000_TX_BUFS, &frame_1500);
    mem.write_gpa(E1000_TX_BUFS + 4096, &frame_50);
    mem.write_gpa(E1000_TX_BUFS + 8192, &frame_6000);

    // 1. E1000 TX 1500 B (10,000 packets, legacy descriptor, 32-packet bursts)
    let mut tdt = 0u32;
    let mut tx_bytes = 0usize;
    let t0 = Instant::now();
    let mut done = 0usize;
    while done < 10_000 {
        let batch = (10_000 - done).min(32);
        for _ in 0..batch {
            let gpa = E1000_TX_RING + u64::from(tdt) * 16;
            let mut d = [0u8; 16];
            d[0..8].copy_from_slice(&E1000_TX_BUFS.to_le_bytes());
            d[8..10].copy_from_slice(&1500u16.to_le_bytes());
            d[11] = (1 << 0) | (1 << 3);
            mem.write_gpa(gpa, &d);
            tdt = (tdt + 1) % E1000_RING_DESCS;
        }
        nic.write32(0x3818, tdt, &mut mem, |f| {
            tx_bytes += f.len();
            black_box(f[0]);
        });
        done += batch;
    }
    let e_tx_1500 = t0.elapsed();
    assert_eq!(tx_bytes, 10_000 * 1500);
    println!(
        "BENCH_E1000 tx_1500: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_tx_1500.as_secs_f64() * 1000.0,
        e_tx_1500.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 1500.0) / (1024.0 * 1024.0) / e_tx_1500.as_secs_f64()
    );

    // 2. E1000 TX 50 B padded to 60 B via TCTL_PSP (10,000 packets)
    let mut tx_short_bytes = 0usize;
    let t1 = Instant::now();
    let mut done = 0usize;
    while done < 10_000 {
        let batch = (10_000 - done).min(32);
        for _ in 0..batch {
            let gpa = E1000_TX_RING + u64::from(tdt) * 16;
            let mut d = [0u8; 16];
            d[0..8].copy_from_slice(&(E1000_TX_BUFS + 4096).to_le_bytes());
            d[8..10].copy_from_slice(&50u16.to_le_bytes());
            d[11] = (1 << 0) | (1 << 3);
            mem.write_gpa(gpa, &d);
            tdt = (tdt + 1) % E1000_RING_DESCS;
        }
        nic.write32(0x3818, tdt, &mut mem, |f| {
            tx_short_bytes += f.len();
            black_box(f[59]);
        });
        done += batch;
    }
    let e_tx_short = t1.elapsed();
    assert_eq!(tx_short_bytes, 10_000 * 60);
    println!(
        "BENCH_E1000 tx_60_padded: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_tx_short.as_secs_f64() * 1000.0,
        e_tx_short.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 60.0) / (1024.0 * 1024.0) / e_tx_short.as_secs_f64()
    );

    // 3. E1000 TX TSO 6 KiB -> 4x 1500 B MSS segments (2,500 TSO requests = 10,000 segments)
    let mut ctx_d = [0u8; 16];
    ctx_d[0] = 14;
    ctx_d[1] = 24;
    ctx_d[2..4].copy_from_slice(&33u16.to_le_bytes());
    ctx_d[4] = 34;
    ctx_d[5] = 50;
    ctx_d[8..10].copy_from_slice(&5784u16.to_le_bytes());
    ctx_d[11] = (1 << 5) | (1 << 0) | (1 << 1) | (1 << 2);
    ctx_d[13] = 54;
    ctx_d[14..16].copy_from_slice(&1446u16.to_le_bytes());
    mem.write_gpa(E1000_TX_RING + u64::from(tdt) * 16, &ctx_d);
    tdt = (tdt + 1) % E1000_RING_DESCS;
    nic.write32(0x3818, tdt, &mut mem, |_| {});

    let mut tso_segs = 0usize;
    let t2 = Instant::now();
    let mut done = 0usize;
    while done < 2_500 {
        let batch = (2_500 - done).min(16);
        for _ in 0..batch {
            let gpa = E1000_TX_RING + u64::from(tdt) * 16;
            let mut d = [0u8; 16];
            d[0..8].copy_from_slice(&(E1000_TX_BUFS + 8192).to_le_bytes());
            d[8..10].copy_from_slice(&5838u16.to_le_bytes());
            d[10] = 1 << 4;
            d[11] = (1 << 5) | (1 << 2) | (1 << 0) | (1 << 3);
            d[13] = 0x03;
            mem.write_gpa(gpa, &d);
            tdt = (tdt + 1) % E1000_RING_DESCS;
        }
        nic.write32(0x3818, tdt, &mut mem, |f| {
            tso_segs += 1;
            black_box(f[50]);
        });
        done += batch;
    }
    let e_tso = t2.elapsed();
    assert_eq!(tso_segs, 10_000);
    println!(
        "BENCH_E1000 tx_tso_10k_segs: ops=2500 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_tso.as_secs_f64() * 1000.0,
        e_tso.as_secs_f64() * 1_000_000.0 / 2_500.0,
        (2_500.0 * 5838.0) / (1024.0 * 1024.0) / e_tso.as_secs_f64()
    );

    // 4. E1000 RX 1500 B (10,000 packets)
    let mut rdt = E1000_RING_DESCS - 1;
    let t3 = Instant::now();
    let mut done = 0usize;
    while done < 10_000 {
        let batch = (10_000 - done).min(32);
        for _ in 0..batch {
            assert!(nic.receive_frame(&frame_1500, &mut mem));
        }
        rdt = (rdt + batch as u32) % E1000_RING_DESCS;
        nic.write32(0x2818, rdt, &mut mem, |_| {});
        let _ = nic.read32(0x00C0);
        done += batch;
    }
    let e_rx = t3.elapsed();
    println!(
        "BENCH_E1000 rx_1500: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_rx.as_secs_f64() * 1000.0,
        e_rx.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 1500.0) / (1024.0 * 1024.0) / e_rx.as_secs_f64()
    );

    // 5. xHCI EP1 IN HID Tablet report delivery loop (10,000 reports with LINK TRB ring wrap)
    let mut xhci = VirtualXhci::new();
    setup_xhci(&mut xhci, &mut mem);
    const EP1_SLOTS: u64 = 64;
    let mut ep1_tail = 1u64;
    let mut ep1_pcs = true;
    let mut er_seg = 0usize;
    let mut er_idx = 5u32;
    let mut reports = 0u64;

    mem.write_trb(
        XHCI_EP1_RING + 63 * 16,
        XHCI_EP1_RING,
        0,
        (6 << 10) | (1 << 1) | 1,
    );
    mem.write_trb(XHCI_EP1_RING, XHCI_EP1_DATA, 6, (1 << 10) | (1 << 5) | 1);
    xhci.write32(0x2004, 3, &mut mem);

    let t4 = Instant::now();
    for i in 0..10_000u32 {
        mem.write_trb(
            XHCI_EP1_RING + ep1_tail * 16,
            XHCI_EP1_DATA + ep1_tail * 16,
            6,
            (1 << 10) | (1 << 5) | u32::from(ep1_pcs),
        );
        ep1_tail += 1;
        if ep1_tail == EP1_SLOTS - 1 {
            mem.write_trb(
                XHCI_EP1_RING + 63 * 16,
                XHCI_EP1_RING,
                0,
                (6 << 10) | (1 << 1) | u32::from(ep1_pcs),
            );
            ep1_tail = 0;
            ep1_pcs = !ep1_pcs;
        }
        match i % 3 {
            0 => xhci.push_abs_motion((i * 13) % 1280, (i * 7) % 800, 1280, 800),
            1 => xhci.push_button(272, (i & 1) == 0),
            _ => xhci.push_wheel(4, 1),
        }
        xhci.flush_pending_reports(&mut mem);
        reports += 1;

        if i % 16 == 15 {
            er_idx += 16;
            if er_idx >= 64 {
                er_idx -= 64;
                er_seg = 1 - er_seg;
            }
            let base = if er_seg == 0 {
                XHCI_ER_SEG0
            } else {
                XHCI_ER_SEG1
            };
            xhci.write64(0x1038, (base + u64::from(er_idx) * 16) | (1 << 3), &mut mem);
            xhci.write32(0x1020, 0x03, &mut mem);
            xhci.write32(0x2004, 3, &mut mem);
        }
        black_box(mem.bytes[XHCI_EP1_DATA as usize]);
    }
    let e_xhci_ep1 = t4.elapsed();
    assert!(
        xhci.total_reports() >= 9_000,
        "reports={} total={}",
        reports,
        xhci.total_reports()
    );
    println!(
        "BENCH_XHCI ep1_hid_10k: ops={} delivered={} total_ms={:.2} us_per_op={:.3}",
        reports,
        xhci.total_reports(),
        e_xhci_ep1.as_secs_f64() * 1000.0,
        e_xhci_ep1.as_secs_f64() * 1_000_000.0 / reports as f64
    );

    // 6. xHCI EP0 Control IN Enumeration Burst (2,000 GET_DESCRIPTOR cycles)
    let mut ep0_idx = 0u64;
    let mut ep0_pcs = true;
    let t5 = Instant::now();
    for k in 0..2_000u32 {
        let setup_val: u64 = match k % 5 {
            0 => 0x0012_0100_0000_0680,
            1 => 0x0022_0200_0000_0680,
            2 => 0x0040_0302_0409_0680,
            3 => 0x004A_2200_0000_0681,
            _ => 0x0006_0100_0000_01A1,
        };
        let len = (setup_val >> 48) as u32;
        let put_ep0 =
            |mem: &mut BenchMem, ep0_idx: &mut u64, ep0_pcs: &mut bool, p: u64, s: u32, c: u32| {
                mem.write_trb(XHCI_EP0_RING + *ep0_idx * 16, p, s, c | u32::from(*ep0_pcs));
                *ep0_idx += 1;
                if *ep0_idx == 63 {
                    mem.write_trb(
                        XHCI_EP0_RING + 63 * 16,
                        XHCI_EP0_RING,
                        0,
                        (6 << 10) | (1 << 1) | u32::from(*ep0_pcs),
                    );
                    *ep0_idx = 0;
                    *ep0_pcs = !*ep0_pcs;
                }
            };
        put_ep0(
            &mut mem,
            &mut ep0_idx,
            &mut ep0_pcs,
            setup_val,
            8,
            (2 << 10) | (1 << 6) | (3 << 16),
        );
        put_ep0(
            &mut mem,
            &mut ep0_idx,
            &mut ep0_pcs,
            XHCI_EP0_DATA,
            len,
            (3 << 10) | (1 << 16),
        );
        put_ep0(
            &mut mem,
            &mut ep0_idx,
            &mut ep0_pcs,
            0,
            0,
            (4 << 10) | (1 << 5),
        );
        xhci.write32(0x2004, 1, &mut mem);
        black_box(mem.bytes[XHCI_EP0_DATA as usize]);
    }
    let e_xhci_ep0 = t5.elapsed();
    assert!(xhci.total_ep0_transfers() >= 2_000);
    println!(
        "BENCH_XHCI ep0_ctrl_in_2k: ops=2000 total_ms={:.2} us_per_op={:.3}",
        e_xhci_ep0.as_secs_f64() * 1000.0,
        e_xhci_ep0.as_secs_f64() * 1_000_000.0 / 2_000.0
    );
}
