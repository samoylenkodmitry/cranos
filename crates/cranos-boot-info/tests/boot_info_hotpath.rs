use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_boot_info::bad_memory::{
    self, Added, BadPages, MAX_BYTES, MAX_RANGES, NOTE, PAGE, Range,
};
use cranos_boot_info::board_key::{
    ATTRIBUTES, BUFFER, BoardKey, Found, LEN, Variable, mix, obtain, retire,
};
use cranos_boot_info::digest::{Sha256, sha256};
use cranos_boot_info::pci::{ROOTS_V1, Roots, decode as decode_pci_roots};
use cranos_boot_info::timing::{
    Handoff, TIMING_V1, TIMING_V2, decode_amd_zen_p0_hz, decode_hypervisor_lapic_div16_hz,
    decode_hypervisor_tsc_hz, elapsed_us, supports_hypervisor_timing_leaf,
};
use cranos_boot_info::watchdog::{
    I6300ESB_CFG_ARM_1KHZ_REBOOT, I6300ESB_LOCK_ENABLE, I6300ESB_MMIO_RELOAD,
    I6300ESB_PCI_CONFIG_REG, I6300ESB_PCI_LOCK_REG, I6300ESB_RELOAD_TIMEOUT_FLAG, I6300EsbIo,
    PCI_COMMAND_MEM_SPACE, PCI_COMMAND_REG, PromotionWatchdogAction, WatchdogDeadline,
    WatchdogPolicy, arm_i6300esb, clamp_explicit_watchdog_secs, clamp_trial_watchdog_secs,
    clear_i6300esb_fired_flag, decode_trial_watchdog_word, disarm_i6300esb,
    encode_trial_watchdog_word, i6300esb_bar0_mmio_base, i6300esb_previous_reboot,
    i6300esb_stage_preloads, pet_i6300esb, probe_i6300esb,
};
use cranos_boot_info::{MemoryKind, MemoryRegion};

// ---------------------------------------------------------------------------
// Race-free pure thread_local! CountingAllocator (safe under --test-threads=8)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    TRACKING.with(|t| t.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));

    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// Exact original rolling-loop SHA-256 reference for bit-exact parity & ABAB baseline.
fn ref_sha256_rolling(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    #[inline(always)]
    fn compress(st: &mut [u32; 8], blk: &[u8; 64]) {
        let mut w = [0u32; 16];
        for (slot, word) in w.iter_mut().zip(blk.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*word);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *st;
        for (i, &k) in K.iter().enumerate() {
            let wi = if i < 16 {
                w[i]
            } else {
                let w15 = w[(i + 1) & 15];
                let w2 = w[(i + 14) & 15];
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                let next = w[i & 15]
                    .wrapping_add(s0)
                    .wrapping_add(w[(i + 9) & 15])
                    .wrapping_add(s1);
                w[i & 15] = next;
                next
            };
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(hh);
    }

    let (blocks, rem) = data.as_chunks::<64>();
    for blk in blocks {
        compress(&mut h, blk);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = [0u8; 32];
    for (slot, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        *slot = word.to_be_bytes();
    }
    out
}

fn make_pci_bus_desc(first: u64, last: u64) -> [u8; 46] {
    let mut desc = [0u8; 46];
    desc[..4].copy_from_slice(&[0x8a, 43, 0, 2]);
    desc[14..22].copy_from_slice(&first.to_le_bytes());
    desc[22..30].copy_from_slice(&last.to_le_bytes());
    desc[30..38].copy_from_slice(&0u64.to_le_bytes());
    desc[38..46].copy_from_slice(&(last.wrapping_sub(first).wrapping_add(1)).to_le_bytes());
    desc
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity across SHA-256, bad_memory, board_key, pci, timing, watchdog
// ---------------------------------------------------------------------------

#[test]
fn sha256_one_shot_and_streaming_bit_exact_parity() {
    // Exhaustive lengths 0..=260 covering every padding & multi-block boundary.
    let data: Vec<u8> = (0..260usize)
        .map(|i| ((i * 73 + 19) ^ (i >> 3)) as u8)
        .collect();
    for len in 0..=260 {
        let slice = &data[..len];
        let expected = ref_sha256_rolling(slice);
        assert_eq!(sha256(slice), expected, "one-shot mismatch at len={len}");

        let mut h = Sha256::new();
        h.update(slice);
        assert_eq!(
            h.finalize(),
            expected,
            "single-chunk streaming mismatch at len={len}"
        );
    }

    // Multi-MiB buffer + irregular streaming chunk boundaries.
    let big_len = 2 * 1024 * 1024 + 137;
    let big: Vec<u8> = (0..big_len)
        .map(|i: usize| ((i.wrapping_mul(131)) ^ (i >> 7) ^ 0xA5) as u8)
        .collect();
    let expected_big = ref_sha256_rolling(&big);
    assert_eq!(sha256(&big), expected_big);

    let pattern = [
        1usize, 3, 7, 13, 31, 55, 56, 63, 64, 65, 127, 128, 129, 4096, 65537,
    ];
    let mut streamer = Sha256::new();
    let mut pos = 0usize;
    let mut step = 0usize;
    while pos < big.len() {
        let take = pattern[step % pattern.len()].min(big.len() - pos);
        streamer.update(&big[pos..pos + take]);
        pos += take;
        step += 1;
    }
    assert_eq!(streamer.finalize(), expected_big);
}

#[test]
fn bad_memory_board_key_pci_timing_and_watchdog_parity() {
    // bad_memory: binary search contains, add coalescing (left, right, bridge), encode/decode, mark
    let mut bp = BadPages::new(0x1234_5678_9ABC_DEF0);
    assert_eq!(bp.add(10 * PAGE), Added::New);
    assert_eq!(bp.add(10 * PAGE + 4095), Added::Known);
    assert_eq!(bp.add(12 * PAGE), Added::New);
    assert_eq!(bp.add(11 * PAGE), Added::New); // Bridges [10] and [12] -> [10..13]
    assert_eq!(
        bp.ranges(),
        &[Range {
            first: 10,
            pages: 3
        }]
    );
    assert_eq!(bp.add(9 * PAGE), Added::New); // Left-extends -> [9..13]
    assert_eq!(bp.add(13 * PAGE), Added::New); // Right-extends -> [9..14]
    assert_eq!(bp.ranges(), &[Range { first: 9, pages: 5 }]);
    assert!(!bp.contains(8 * PAGE + 4095));
    assert!(bp.contains(9 * PAGE));
    assert!(bp.contains(13 * PAGE + 4095));
    assert!(!bp.contains(14 * PAGE));

    let mut enc = [0u8; MAX_BYTES];
    let n = bp.encode(&mut enc);
    assert_eq!(BadPages::decode(&enc[..n]), Some(bp));

    // mark() splitting front, middle, tail, and exact regions
    let mut map = [MemoryRegion {
        start: 0,
        len: 0,
        kind: MemoryKind::Reserved,
        note: 0,
    }; 8];
    map[0] = MemoryRegion {
        start: 8 * PAGE,
        len: 10 * PAGE,
        kind: MemoryKind::Kernel,
        note: 0,
    };
    let count = bad_memory::mark(&mut map, 1, bp.ranges());
    assert_eq!(count, 3);
    assert_eq!((map[0].start, map[0].len, map[0].note), (8 * PAGE, PAGE, 0));
    assert_eq!(
        (map[1].start, map[1].len, map[1].note),
        (9 * PAGE, 5 * PAGE, NOTE)
    );
    assert_eq!(
        (map[2].start, map[2].len, map[2].note),
        (14 * PAGE, 4 * PAGE, 0)
    );

    // pci::Roots: cross-64-bit word boundary & atomic fail-closed overlap rejection
    let mut roots = Roots::default();
    assert!(roots.add(&make_pci_bus_desc(0, 63)).is_some());
    assert!(roots.add(&make_pci_bus_desc(64, 130)).is_some());
    // Partial overlap (bus 130 already used, 131..140 free) must fail WITHOUT corrupting 131..140!
    assert!(roots.add(&make_pci_bus_desc(130, 140)).is_none());
    // Now adding 131..255 MUST succeed (proving the failed add above was atomic!).
    assert!(roots.add(&make_pci_bus_desc(131, 255)).is_some());
    let (tag, packed) = roots.encode().expect("encoded roots");
    assert_eq!(tag, ROOTS_V1);
    let buses = decode_pci_roots(tag, packed).expect("decoded roots");
    assert_eq!(buses[..3], [0, 0, 0]); // sorted: [0, 0, 0, 0, 0, 0, 64, 131]
    assert_eq!(buses[6..8], [64, 131]);

    // board_key::mix parity & obtain round-trip
    let proc_rng: [u64; 8] =
        core::array::from_fn(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
    let fw_rng: [u8; 64] = core::array::from_fn(|i| (i * 41 + 7) as u8);
    let times: [u64; 32] = core::array::from_fn(|i| 5000 * i as u64 + ((i * i) % 13) as u64);
    let (p1, p2) = mix(Some(proc_rng), Some(&fw_rng), &times).expect("valid mix");
    assert_ne!(p1, p2);
    assert!(mix(Some([42; 8]), Some(&fw_rng), &times).is_none());

    struct MemVar(Option<([u8; LEN], u32)>);
    impl Variable for MemVar {
        fn read(&mut self, out: &mut [u8; BUFFER]) -> Found {
            match self.0 {
                None => Found::Nothing,
                Some((buf, attr)) => {
                    out[..LEN].copy_from_slice(&buf);
                    Found::Variable(LEN, attr)
                }
            }
        }
        fn write(&mut self, data: &[u8; LEN]) -> bool {
            self.0 = Some((*data, ATTRIBUTES));
            true
        }
    }
    let mut mv = MemVar(None);
    let mut bk = obtain(&mut mv, &[], || Some((p1, p2)));
    let (id, secret) = bk.take().expect("created board key");
    assert_eq!(secret, p2);
    assert!(bk.take().is_none());
    let mut place = BoardKey::NONE;
    let mut s_copy = secret;
    place.place(id, &mut s_copy);
    assert_eq!(s_copy, [0; 32]);
    assert_eq!(place.take(), Some((id, secret)));
    let ret = retire(&id);
    assert_eq!(&ret[..8], b"CRANBRDX");

    // timing: KVM & VMware signatures, AMD Zen P0, hypervisor TSC/LAPIC
    assert!(supports_hypervisor_timing_leaf(
        0x4000_0010,
        u32::from_le_bytes(*b"KVMK"),
        u32::from_le_bytes(*b"VMKV"),
        u32::from_le_bytes(*b"M\0\0\0"),
    ));
    assert!(supports_hypervisor_timing_leaf(
        0x4000_0010,
        u32::from_le_bytes(*b"VMwa"),
        u32::from_le_bytes(*b"reVM"),
        u32::from_le_bytes(*b"ware"),
    ));
    assert!(!supports_hypervisor_timing_leaf(
        0x4000_000F,
        u32::from_le_bytes(*b"KVMK"),
        u32::from_le_bytes(*b"VMKV"),
        u32::from_le_bytes(*b"M\0\0\0"),
    ));
    assert_eq!(
        Handoff::decode(TIMING_V2, 100, 200, 300),
        Some(Handoff {
            loader: 100,
            exit: 200
        })
    );
    assert_eq!(
        Handoff::decode(TIMING_V1, 100, 200, 200),
        Some(Handoff {
            loader: 100,
            exit: 200
        })
    );
    assert_eq!(elapsed_us(1000, 4_001_000, 4_000_000_000), Some(1000));
    assert_eq!(
        decode_amd_zen_p0_hz(0x19, (1u64 << 63) | (16 << 8) | 128),
        Some(1_600_000_000)
    );
    assert_eq!(decode_hypervisor_tsc_hz(3_000_000), Some(3_000_000_000));
    assert_eq!(
        decode_hypervisor_lapic_div16_hz(1_000_000),
        Some(62_500_000)
    );

    // watchdog: word encode/decode, policy, and mock 6300ESB lifecycle
    assert_eq!(
        decode_trial_watchdog_word(encode_trial_watchdog_word(120)),
        120
    );
    assert_eq!(clamp_explicit_watchdog_secs(5), 20);
    assert_eq!(clamp_trial_watchdog_secs(1), 4);
    let mut pol = WatchdogPolicy::new(300, 60, true);
    assert_eq!(pol.effective_secs(), 60);
    assert_eq!(pol.check_elapsed(10), WatchdogDeadline::Remaining(50));
    assert_eq!(
        pol.on_trial_promoted(),
        PromotionWatchdogAction::RearmExplicit(300)
    );
    assert_eq!(i6300esb_bar0_mmio_base(0xFEB0_0000), Some(0xFEB0_0000));
    assert_eq!(i6300esb_stage_preloads(10), (5085, 5085));
    assert!(i6300esb_previous_reboot(I6300ESB_RELOAD_TIMEOUT_FLAG));

    struct MockEsb {
        cmd: u16,
        cfg: u16,
        lock: u8,
        reload: u16,
    }
    impl I6300EsbIo for MockEsb {
        fn read_cfg16(&mut self, offset: u8) -> u16 {
            match offset {
                PCI_COMMAND_REG => self.cmd,
                I6300ESB_PCI_CONFIG_REG => self.cfg,
                _ => u16::MAX,
            }
        }
        fn write_cfg16(&mut self, offset: u8, val: u16) {
            match offset {
                PCI_COMMAND_REG => self.cmd = val,
                I6300ESB_PCI_CONFIG_REG => self.cfg = val,
                _ => {}
            }
        }
        fn read_cfg8(&mut self, offset: u8) -> u8 {
            if offset == I6300ESB_PCI_LOCK_REG {
                self.lock
            } else {
                u8::MAX
            }
        }
        fn write_cfg8(&mut self, offset: u8, val: u8) {
            if offset == I6300ESB_PCI_LOCK_REG {
                self.lock = val;
            }
        }
        fn read_mmio16(&mut self, offset: usize) -> u16 {
            if offset == I6300ESB_MMIO_RELOAD {
                self.reload
            } else {
                u16::MAX
            }
        }
        fn write_mmio16(&mut self, offset: usize, val: u16) {
            if offset == I6300ESB_MMIO_RELOAD && (val & I6300ESB_RELOAD_TIMEOUT_FLAG) != 0 {
                self.reload &= !I6300ESB_RELOAD_TIMEOUT_FLAG;
            }
        }
        fn write_mmio32(&mut self, _offset: usize, _val: u32) {}
    }
    let mut esb = MockEsb {
        cmd: 0,
        cfg: 0,
        lock: 0,
        reload: I6300ESB_RELOAD_TIMEOUT_FLAG,
    };
    let arm_info = arm_i6300esb(&mut esb, 30).expect("arm");
    assert!(arm_info.fired_prev);
    assert_eq!(esb.cmd & PCI_COMMAND_MEM_SPACE, PCI_COMMAND_MEM_SPACE);
    assert_eq!(esb.cfg, I6300ESB_CFG_ARM_1KHZ_REBOOT);
    assert_eq!(esb.lock, I6300ESB_LOCK_ENABLE);
    assert!(probe_i6300esb(&mut esb).unwrap().armed);
    pet_i6300esb(&mut esb, false);
    clear_i6300esb_fired_flag(&mut esb);
    assert!(!probe_i6300esb(&mut esb).unwrap().fired_prev);
    disarm_i6300esb(&mut esb).expect("disarm");
    assert!(!probe_i6300esb(&mut esb).unwrap().armed);
}

// ---------------------------------------------------------------------------
// 2. 700+ fail-closed adversarial boundary probes (0 panics)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_boundary_probes_zero_panics() {
    let mut probes = 0usize;

    // BadPages::decode fuzzing: truncated, bad magic, flipped digest bits, invalid counts, overlaps
    let mut bp = BadPages::new(99);
    for i in 0..8u64 {
        assert_eq!(bp.add((i * 4 + 2) * PAGE), Added::New);
    }
    let mut valid = [0u8; MAX_BYTES];
    let vlen = bp.encode(&mut valid);
    assert!(BadPages::decode(&valid[..vlen]).is_some());

    // Every truncated length must fail closed
    for cut in 0..vlen {
        assert!(BadPages::decode(&valid[..cut]).is_none());
        probes += 1;
    }
    // Single-bit flip at every byte position must fail closed
    for pos in 0..vlen {
        let mut bad = valid;
        bad[pos] ^= 1 << (pos % 8);
        assert!(BadPages::decode(&bad[..vlen]).is_none());
        probes += 1;
    }

    // BadPages::add past MAX_RANGES and past PAGE_LIMIT and at u64::MAX
    let mut full = BadPages::new(1);
    for i in 0..(MAX_RANGES + 16) as u64 {
        let r = full.add((i * 3) * PAGE);
        if i < MAX_RANGES as u64 {
            assert_eq!(r, Added::New);
        } else {
            assert_eq!(r, Added::Full);
        }
        probes += 1;
    }
    for edge_addr in [u64::MAX, u64::MAX - 4095, 1u64 << 52, (1u64 << 52) + PAGE] {
        assert_eq!(bp.add(edge_addr), Added::Full);
        assert!(!bp.contains(edge_addr));
        probes += 2;
    }

    // PCI Roots invalid descriptors (bad header, first > last, last > 255, bad count, nonzero trans, >8 bridges)
    for &(first, last, trans, count) in &[
        (10u64, 5u64, 0u64, 1u64),
        (0, 256, 0, 257),
        (0, 10, 1, 11),
        (0, 10, 0, 10),
        (u64::MAX, u64::MAX, 0, 1),
    ] {
        let mut r = Roots::default();
        let mut d = [0u8; 46];
        d[..4].copy_from_slice(&[0x8a, 43, 0, 2]);
        d[14..22].copy_from_slice(&first.to_le_bytes());
        d[22..30].copy_from_slice(&last.to_le_bytes());
        d[30..38].copy_from_slice(&trans.to_le_bytes());
        d[38..46].copy_from_slice(&count.to_le_bytes());
        assert!(r.add(&d).is_none());
        probes += 1;
    }
    // Exhaustive 256-bit single-bus overlap & decode rejection probes
    for bus in 0u64..128 {
        let mut r = Roots::default();
        assert!(r.add(&make_pci_bus_desc(bus, bus + 1)).is_some());
        assert!(r.add(&make_pci_bus_desc(bus + 1, bus + 2)).is_none());
        assert!(decode_pci_roots(0, 0).is_none());
        probes += 3;
    }

    // Watchdog & timing boundary probes
    for bad_bar in [0u32, u32::MAX, 1, 0x1001, 0x1004, 0x0FF0] {
        assert!(i6300esb_bar0_mmio_base(bad_bar).is_none());
        probes += 1;
    }
    for word in [
        0u32,
        0x5754_0000,
        0x5754_0003,
        0x5754_0259,
        0x1234_003C,
        u32::MAX,
    ] {
        assert_eq!(decode_trial_watchdog_word(word), 0);
        probes += 1;
    }
    for fam in [0u32, 0x15, 0x16, 0x18, 0x1A, u32::MAX] {
        assert!(decode_amd_zen_p0_hz(fam, (1u64 << 63) | (16 << 8) | 128).is_none());
        probes += 1;
    }
    assert!(elapsed_us(100, 50, 1_000_000).is_none());
    assert!(elapsed_us(0, 100, 0).is_none());
    assert!(decode_hypervisor_tsc_hz(0).is_none());
    assert!(decode_hypervisor_lapic_div16_hz(0).is_none());
    probes += 4;

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// 3. Steady-state (0, 0, 0) allocation canary across 15,000+ operations
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_alloc_canary_15k_ops() {
    let (_, probe_allocs, _, probe_bytes) = measure_allocs(|| {
        let b = Box::new([0u8; 64]);
        std::hint::black_box(b)
    });
    assert!(probe_allocs >= 1 && probe_bytes >= 64);

    let sample_blk = [0x5Au8; 1024];
    let proc_rng: [u64; 8] =
        core::array::from_fn(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
    let fw_rng: [u8; 64] = core::array::from_fn(|i| (i * 37 + 11) as u8);
    let times: [u64; 32] = core::array::from_fn(|i| 1000 * i as u64 + ((i * i) % 7) as u64);
    let mut bp = BadPages::new(42);
    for i in 0..32u64 {
        let _ = bp.add((i * 5 + 1) * PAGE);
    }
    let desc0 = make_pci_bus_desc(0, 63);
    let desc1 = make_pci_bus_desc(64, 127);
    let mut enc_buf = [0u8; MAX_BYTES];

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2000u64 {
            acc = acc.rotate_left(1);
            // 1. SHA-256 one-shot + streaming (2 ops)
            if i < 200 {
                let d = sha256(&sample_blk);
                acc ^= u64::from(d[0]);
                let mut h = Sha256::new();
                h.update(&sample_blk[..333]);
                h.update(&sample_blk[333..]);
                acc ^= u64::from(h.finalize()[31]);
            }
            // 2. bad_memory contains + encode/decode (3 ops)
            acc ^= u64::from(bp.contains(((i % 200) + 1) * PAGE));
            if i < 200 {
                let n = bp.encode(&mut enc_buf);
                acc ^= BadPages::decode(&enc_buf[..n]).unwrap().modules();
            }
            // 3. pci::Roots add + encode + decode (3 ops)
            let mut r = Roots::default();
            let _ = r.add(&desc0);
            let _ = r.add(&desc1);
            let (tag, packed) = r.encode().unwrap();
            acc ^= u64::from(decode_pci_roots(tag, packed).unwrap()[7]);
            // 4. board_key::mix (1 op)
            if i < 200 {
                let (k0, k1) = mix(Some(proc_rng), Some(&fw_rng), &times).unwrap();
                acc ^= u64::from(k0[0] ^ k1[31]);
            }
            // 5. timing + watchdog pure helpers (4 ops)
            acc ^= u64::from(supports_hypervisor_timing_leaf(
                0x4000_0010,
                u32::from_le_bytes(*b"KVMK"),
                u32::from_le_bytes(*b"VMKV"),
                u32::from_le_bytes(*b"M\0\0\0"),
            ));
            acc ^= elapsed_us(i, i + 4_000_000, 4_000_000_000).unwrap();
            acc ^= u64::from(decode_trial_watchdog_word(encode_trial_watchdog_word(
                ((i % 500) + 4) as u32,
            )));
            acc ^= i6300esb_bar0_mmio_base(0xFEB0_0000).unwrap();
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "cranos-boot-info hot paths must perform zero allocations (got {allocs}, {reallocs}, {bytes})"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired --release ABAB microbenchmarks with rotating checksums
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut baseline: A, mut optimized: B) -> (f64, f64, f64)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    let mut base_times = [0.0f64; 3];
    let mut opt_times = [0.0f64; 3];
    let mut ck_base = 0u64;
    let mut ck_opt = 0u64;

    let _ = std::hint::black_box(baseline(0));
    let _ = std::hint::black_box(optimized(0));
    for round in 0..3 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);

            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);
        } else {
            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);

            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);
        }
    }

    assert_ne!(ck_base, 0, "{name}: zero baseline checksum");
    assert_eq!(ck_base, ck_opt, "{name}: checksum mismatch");

    base_times.sort_by(|a, b| a.total_cmp(b));
    opt_times.sort_by(|a, b| a.total_cmp(b));
    let med_base = base_times[1];
    let med_opt = opt_times[1];
    let speedup = med_base / med_opt.max(1e-9);
    println!(
        "[ABAB] {name:<34} base={med_base:9.1} ns/op | opt={med_opt:9.1} ns/op | speedup={speedup:5.2}x | ck={ck_opt:#018x}"
    );
    (med_base, med_opt, speedup)
}

#[test]
fn abab_release_boot_info_benchmarks() {
    // 1. Cold-boot kernel ELF SHA-256 verification (1 MiB slice -> throughput MB/s)
    {
        let payload_len = 1024 * 1024usize;
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| ((i.wrapping_mul(251) + 17) ^ (i >> 9)) as u8)
            .collect();
        let (base_ns, opt_ns, _) = run_abab(
            "sha256_1mib_kernel_verify",
            16,
            |_i| fnv1a_64(&ref_sha256_rolling(std::hint::black_box(&payload))),
            |_i| fnv1a_64(&sha256(std::hint::black_box(&payload))),
        );
        let base_mb_s = (payload_len as f64) / (base_ns * 1e-9) / (1024.0 * 1024.0);
        let opt_mb_s = (payload_len as f64) / (opt_ns * 1e-9) / (1024.0 * 1024.0);
        println!(
            "[ABAB] sha256_1mib_throughput             base={base_mb_s:7.1} MiB/s | opt={opt_mb_s:7.1} MiB/s"
        );
    }

    // 2. Streaming SHA-256 in 4 KiB pages over 256 KiB
    {
        let payload: Vec<u8> = (0..262_144usize)
            .map(|i| (i.wrapping_mul(43) ^ 0x3C) as u8)
            .collect();
        run_abab(
            "sha256_streaming_4k_256k",
            32,
            |_i| fnv1a_64(&ref_sha256_rolling(std::hint::black_box(&payload))),
            |_i| {
                let mut h = Sha256::new();
                for page in std::hint::black_box(&payload).chunks(4096) {
                    h.update(page);
                }
                fnv1a_64(&h.finalize())
            },
        );
    }

    // 3. BadPages::contains binary search vs linear scan across 64 disjoint ranges
    {
        let mut bp = BadPages::new(7);
        for i in 0..MAX_RANGES as u64 {
            assert_eq!(bp.add((i * 8 + 4) * PAGE), Added::New);
        }
        let queries: [u64; 64] = core::array::from_fn(|i| ((i as u64 * 13) % 520) * PAGE + 128);
        let ranges = bp.ranges();
        run_abab(
            "bad_memory_contains_64_ranges",
            4000,
            |iter| {
                let mut mask = 0u64;
                for (bit, &q) in queries.iter().enumerate() {
                    let addr = std::hint::black_box(q + ((iter & 7) as u64));
                    let hit = ranges.iter().any(|r| (r.start()..r.end()).contains(&addr));
                    if hit {
                        mask |= 1u64 << bit;
                    }
                }
                mask ^ 0xA5A5_5A5A_1234_5678
            },
            |iter| {
                let mut mask = 0u64;
                for (bit, &q) in queries.iter().enumerate() {
                    let addr = std::hint::black_box(q + ((iter & 7) as u64));
                    if bp.contains(addr) {
                        mask |= 1u64 << bit;
                    }
                }
                mask ^ 0xA5A5_5A5A_1234_5678
            },
        );
    }

    // 4. pci::Roots O(1) 256-bit mask vs 256-iteration per-bus loop
    {
        let descs: [[u8; 46]; 8] = core::array::from_fn(|i| {
            let start = (i as u64) * 32;
            make_pci_bus_desc(start, start + 31)
        });
        run_abab(
            "pci_roots_o1_mask_256_buses",
            8000,
            |_i| {
                let mut used = [0u64; 4];
                let mut firsts = [0u8; 8];
                for (idx, desc) in std::hint::black_box(&descs).iter().enumerate() {
                    let f = u64::from_le_bytes(desc[14..22].try_into().unwrap());
                    let l = u64::from_le_bytes(desc[22..30].try_into().unwrap());
                    for bus in f..=l {
                        let w = &mut used[bus as usize / 64];
                        let bit = 1u64 << (bus % 64);
                        if (*w & bit) != 0 {
                            return 0;
                        }
                        *w |= bit;
                    }
                    firsts[idx] = f as u8;
                }
                firsts.sort_unstable();
                ROOTS_V1 ^ u64::from_le_bytes(firsts)
            },
            |_i| {
                let mut r = Roots::default();
                for desc in std::hint::black_box(&descs) {
                    r.add(desc).unwrap();
                }
                let (tag, packed) = r.encode().unwrap();
                tag ^ packed
            },
        );
    }

    // 5. board_key::mix bad-entropy early rejection vs double-scan + wasted 2x SHA-256
    {
        let bad_proc = [0x1111_2222_3333_4444u64; 8];
        let fw: [u8; 64] = core::array::from_fn(|i| (i * 37 + 11) as u8);
        let times: [u64; 32] = core::array::from_fn(|i| 1000 * i as u64 + ((i * i) % 7) as u64);
        run_abab(
            "board_key_mix_early_reject",
            4000,
            |iter| {
                let p = std::hint::black_box(bad_proc);
                let fw = std::hint::black_box(&fw);
                let times = std::hint::black_box(times);
                let fw_w: [u64; 8] = core::array::from_fn(|at| {
                    u64::from_le_bytes(core::array::from_fn(|b| fw[at * 8 + b]))
                });
                let all_diff = |words: &[u64]| {
                    words
                        .iter()
                        .enumerate()
                        .all(|(at, w)| *w != 0 && *w != u64::MAX && !words[..at].contains(w))
                };
                let srcs = [Some(p), Some(fw_w)];
                let waits: [u64; 31] =
                    core::array::from_fn(|at| times[at + 1].wrapping_sub(times[at]));
                let ok = srcs.iter().flatten().any(|w| all_diff(w))
                    && srcs.iter().flatten().all(|w| all_diff(w))
                    && waits.iter().any(|&w| w != waits[0]);
                let mut all = [0u8; 8 * (1 + 8 + 8 + 32)];
                for (slot, word) in all[8..]
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(srcs.into_iter().flatten().flatten().chain(times))
                {
                    *slot = word.to_le_bytes();
                }
                all[0] = 1;
                let h1 = sha256(&all);
                all[0] = 2;
                let h2 = sha256(&all);
                if ok {
                    u64::from(h1[0] ^ h2[0])
                } else {
                    0xDEAD_BEEF_u64 ^ (iter as u64)
                }
            },
            |iter| {
                let res = mix(
                    Some(std::hint::black_box(bad_proc)),
                    Some(std::hint::black_box(&fw)),
                    std::hint::black_box(&times),
                );
                if res.is_some() {
                    1
                } else {
                    0xDEAD_BEEF_u64 ^ (iter as u64)
                }
            },
        );
    }

    // 6. timing::supports_hypervisor_timing_leaf direct u32 compare vs stack [u8; 12] copy
    {
        let cases: [(u32, u32, u32, u32); 4] = [
            (
                0x4000_0010,
                u32::from_le_bytes(*b"KVMK"),
                u32::from_le_bytes(*b"VMKV"),
                u32::from_le_bytes(*b"M\0\0\0"),
            ),
            (
                0x4000_0010,
                u32::from_le_bytes(*b"VMwa"),
                u32::from_le_bytes(*b"reVM"),
                u32::from_le_bytes(*b"ware"),
            ),
            (0x4000_0010, 0x1111_2222, 0x3333_4444, 0x5555_6666),
            (
                0x4000_0000,
                u32::from_le_bytes(*b"KVMK"),
                u32::from_le_bytes(*b"VMKV"),
                u32::from_le_bytes(*b"M\0\0\0"),
            ),
        ];
        run_abab(
            "timing_hv_leaf_direct_u32",
            20_000,
            |iter| {
                let (m, b, c, d) = std::hint::black_box(cases[iter & 3]);
                let ok = if m < 0x4000_0010 {
                    false
                } else {
                    let mut sig = [0u8; 12];
                    sig[0..4].copy_from_slice(&b.to_le_bytes());
                    sig[4..8].copy_from_slice(&c.to_le_bytes());
                    sig[8..12].copy_from_slice(&d.to_le_bytes());
                    matches!(&sig, b"KVMKVMKVM\0\0\0" | b"VMwareVMware")
                };
                0x1357_9BDFu64 ^ u64::from(ok)
            },
            |iter| {
                let (m, b, c, d) = std::hint::black_box(cases[iter & 3]);
                0x1357_9BDFu64 ^ u64::from(supports_hypervisor_timing_leaf(m, b, c, d))
            },
        );
    }
}
