use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::hda_xhci_hotpath::{
    HDA_MIC_RING_SAMPLES, HdaMicRing, XHCI_SLOT_ADB, XHCI_SLOT_GENERIC, XHCI_SLOT_HID,
    XHCI_SLOT_HUB, XHCI_SLOT_NCM, XHCI_TRB_CMD_COMPLETION, XHCI_TRB_PORT_STATUS_CHANGE,
    XHCI_TRB_TRANSFER_EVENT, XhciEventKind, XhciSlotDispatch, adb_rx_prepare_append,
    advance_event_ring, convert_f32_stereo_to_s16le, decode_hid_boot_keyboard,
    decode_hid_button_changes, decode_xhci_event_trb, format_usb_port_into, plan_hda_capture_chunk,
    scale_s16le_exact, upmix_mono_s16le_to_stereo,
};

struct CountingAlloc;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(true));
    let out = f();
    TRACK_THIS_THREAD.with(|t| t.set(false));
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, count, bytes)
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

// Baseline scalar implementations matching pre-optimization hda.rs & xhci.rs.
#[expect(clippy::chunks_exact_to_as_chunks)]
fn baseline_scale_s16le(src: &[u8], dst: &mut [u8], vol_pct: u8) {
    if vol_pct >= 100 {
        dst.copy_from_slice(src);
        return;
    }
    if vol_pct == 0 {
        dst.fill(0);
        return;
    }
    let vol = i32::from(vol_pct);
    for (out, inp) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let s = i32::from(i16::from_le_bytes([inp[0], inp[1]]));
        let scaled = ((s * vol) / 100).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        out.copy_from_slice(&scaled.to_le_bytes());
    }
}

struct BaselineMicRing {
    buf: [i16; HDA_MIC_RING_SAMPLES],
    head: usize,
    tail: usize,
    len: usize,
}

impl BaselineMicRing {
    fn new() -> Box<Self> {
        Box::new(Self {
            buf: [0; HDA_MIC_RING_SAMPLES],
            head: 0,
            tail: 0,
            len: 0,
        })
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn push_stereo_s16le(&mut self, bytes: &[u8]) {
        for frame in bytes.chunks_exact(4) {
            let l = i16::from_le_bytes([frame[0], frame[1]]);
            let r = i16::from_le_bytes([frame[2], frame[3]]);
            if self.len + 2 > HDA_MIC_RING_SAMPLES {
                self.tail = (self.tail + 2) & (HDA_MIC_RING_SAMPLES - 1);
                self.len = self.len.saturating_sub(2);
            }
            self.buf[self.head] = l;
            self.buf[(self.head + 1) & (HDA_MIC_RING_SAMPLES - 1)] = r;
            self.head = (self.head + 2) & (HDA_MIC_RING_SAMPLES - 1);
            self.len += 2;
        }
    }

    fn drain_f32(&mut self, dst: &mut [f32]) -> usize {
        const INV_I16: f32 = 1.0 / 32_768.0;
        let n = dst.len().min(self.len) & !1;
        for out in &mut dst[..n] {
            *out = f32::from(self.buf[self.tail]) * INV_I16;
            self.tail = (self.tail + 1) & (HDA_MIC_RING_SAMPLES - 1);
        }
        self.len -= n;
        n
    }
}

fn baseline_format_port(port: u8, mut route: u32) -> String {
    let mut out = format!("{port}");
    while route != 0 {
        out.push_str(&format!(".{}", route & 0xF));
        route >>= 4;
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Exhaustive Bit-Exact HDA Audio Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn hda_scale_s16le_exact_exhaustive_6_6m_pairs_zero_bit_diff() {
    let mut src = vec![0u8; 65_536 * 2];
    for (idx, chunk) in src.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let s = (idx as u16) as i16;
        *chunk = s.to_le_bytes();
    }
    let mut dst_ref = vec![0u8; src.len()];
    let mut dst_opt = vec![0u8; src.len()];

    // Exhaustively verify EVERY (i16 sample, vol_pct 0..=100) pair = 6,619,136 pairs!
    for vol in 0..=100u8 {
        baseline_scale_s16le(&src, &mut dst_ref, vol);
        scale_s16le_exact(&src, &mut dst_opt, vol);
        assert_eq!(dst_opt, dst_ref, "mismatch at vol_pct={vol}");
    }

    // Also test vol_pct > 100 clamping and odd trailing byte safety.
    scale_s16le_exact(&src[..11], &mut dst_opt[..11], 150);
    assert_eq!(&dst_opt[..10], &src[..10]);
}

#[test]
fn hda_f32_to_s16le_mono_upmix_capture_plan_and_mic_ring_match_reference() {
    // 1. F32 stereo -> S16LE conversion + clamping + odd length truncation.
    let samples = [-2.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 3.25, -0.25, 0.99];
    let mut out = [0xAAu8; 32];
    let written = convert_f32_stereo_to_s16le(&samples, &mut out);
    assert_eq!(written, 16); // 8 samples (even stereo count), trailing 9th ignored
    for (i, &s) in samples[..8].iter().enumerate() {
        let expected = ((s.clamp(-1.0, 1.0) * 32_767.0) as i16).to_le_bytes();
        assert_eq!(&out[i * 2..i * 2 + 2], &expected);
    }

    // 2. Mono S16LE -> Stereo S16LE upmix.
    let mono: [u8; 6] = [0x12, 0x34, 0xFE, 0xCA, 0x00, 0x80];
    let mut stereo = [0u8; 16];
    assert_eq!(upmix_mono_s16le_to_stereo(&mono, &mut stereo), 12);
    assert_eq!(
        &stereo[..12],
        &[
            0x12, 0x34, 0x12, 0x34, 0xFE, 0xCA, 0xFE, 0xCA, 0x00, 0x80, 0x00, 0x80
        ]
    );

    // 3. HDA capture ring chunk planner (wrap, alignment, overflow safety).
    assert_eq!(plan_hda_capture_chunk(1024, 0, 65536, 4, 2048), 1024);
    assert_eq!(plan_hda_capture_chunk(1027, 0, 65536, 4, 2048), 1024); // aligned down to 4B frame
    assert_eq!(plan_hda_capture_chunk(512, 65024, 65536, 4, 2048), 512); // stops at buffer end
    assert_eq!(plan_hda_capture_chunk(65536 + 256, 0, 65536, 4, 2048), 256); // lpib wraps
    assert_eq!(plan_hda_capture_chunk(0, 0, 65536, 4, 2048), 0);
    assert_eq!(plan_hda_capture_chunk(100, 0, 0, 4, 2048), 0);
    assert_eq!(plan_hda_capture_chunk(100, 0, 65536, 0, 2048), 0);
    assert_eq!(plan_hda_capture_chunk(100, 65536, 65536, 4, 2048), 0);

    // 4. HdaMicRing vs VecDeque reference across 500 randomized push/drain & overflow cycles.
    let mut ring = Box::new(HdaMicRing::new());
    let mut ref_q: VecDeque<i16> = VecDeque::with_capacity(HDA_MIC_RING_SAMPLES);
    let mut rng = SplitMix64(0xABCD_1234_5678_EF01);

    for step in 0..500usize {
        if step % 3 != 2 {
            // Mix small, medium, wrap-crossing, and >capacity bursts.
            let frames = match step % 17 {
                0 => HDA_MIC_RING_SAMPLES / 2 + 123, // exceeds full ring capacity!
                1 => 0,
                _ => ((rng.next_u64() as usize) % 4096) + 1,
            };
            let mut bytes = vec![0u8; frames * 4 + (step & 3)];
            for chunk in bytes.as_chunks_mut::<4>().0.iter_mut() {
                let v = rng.next_u64() as u32;
                *chunk = v.to_le_bytes();
            }
            ring.push_stereo_s16le(&bytes);
            for frame in bytes.as_chunks::<4>().0 {
                if ref_q.len() + 2 > HDA_MIC_RING_SAMPLES {
                    let _ = ref_q.pop_front();
                    let _ = ref_q.pop_front();
                }
                ref_q.push_back(i16::from_le_bytes([frame[0], frame[1]]));
                ref_q.push_back(i16::from_le_bytes([frame[2], frame[3]]));
            }
        } else {
            let want = ((rng.next_u64() as usize) % 5000) + 1;
            let mut dst_opt = vec![0.0f32; want];
            let mut dst_ref = vec![0.0f32; want];
            let got_opt = ring.drain_f32(&mut dst_opt);
            let got_ref = want.min(ref_q.len()) & !1usize;
            for out in &mut dst_ref[..got_ref] {
                *out = f32::from(ref_q.pop_front().unwrap()) * (1.0 / 32_768.0);
            }
            assert_eq!(got_opt, got_ref);
            assert_eq!(&dst_opt[..got_opt], &dst_ref[..got_ref]);
        }
        assert_eq!(ring.len(), ref_q.len());
    }
    ring.clear();
    assert!(ring.is_empty());
}

// ---------------------------------------------------------------------------
// 2. Bit-Exact xHCI TRB, Port Formatter, HID Deltas, ADB RX & Slot Dispatch
// ---------------------------------------------------------------------------

#[test]
fn xhci_trb_decode_ring_wrap_port_format_hid_deltas_adb_compact_and_slot_dispatch() {
    // 1. xHCI Event Ring TRB decoder & ring wrap/cycle toggle.
    let xfer_ctrl = (u32::from(XHCI_TRB_TRANSFER_EVENT) << 10) | (5u32 << 16) | (9u32 << 24);
    let xfer_status = (13u32 << 24) | 0x0012_3456;
    assert_eq!(
        decode_xhci_event_trb(0xDEAD_BEEF_0010, xfer_status, xfer_ctrl),
        XhciEventKind::Transfer {
            slot_id: 9,
            dci: 5,
            cc: 13,
            residual: 0x0012_3456,
            trb_addr: 0xDEAD_BEEF_0010,
        }
    );
    let cmd_ctrl = (u32::from(XHCI_TRB_CMD_COMPLETION) << 10) | (7u32 << 24);
    assert_eq!(
        decode_xhci_event_trb(0x1000_2000, 1u32 << 24, cmd_ctrl),
        XhciEventKind::CommandCompletion {
            trb_addr: 0x1000_2000,
            cc: 1,
            slot_id: 7,
        }
    );
    let psc_ctrl = u32::from(XHCI_TRB_PORT_STATUS_CHANGE) << 10;
    assert_eq!(
        decode_xhci_event_trb(6u64 << 24, 0, psc_ctrl),
        XhciEventKind::PortStatusChange { port: 6 }
    );
    assert_eq!(
        decode_xhci_event_trb(0, 0, 39u32 << 10),
        XhciEventKind::Other(39)
    );

    let mut deq = 0usize;
    let mut cycle = true;
    for step in 0..512usize {
        (deq, cycle) = advance_event_ring(deq, cycle, 256);
        assert_eq!(deq, (step + 1) % 256);
        assert_eq!(cycle, ((step + 1) / 256).is_multiple_of(2));
    }

    // 2. Stack USB port/route formatter matches baseline format! bit-for-bit.
    let mut pbuf = [0u8; 24];
    for port in [0u8, 1, 9, 10, 63, 99, 100, 255] {
        for route in [0u32, 0x1, 0x21, 0x321, 0x4321, 0x5_4321, 0xF_FFFF] {
            let fast = format_usb_port_into(port, route, &mut pbuf);
            let base = baseline_format_port(port, route);
            assert_eq!(fast, base, "port={port} route={route:#x}");
        }
    }

    // 3. HID boot keyboard delta decoding parity (modifiers, press, release, ignore <4, short report).
    assert!(decode_hid_boot_keyboard(0, &[0; 6], &[0; 7]).is_none());
    let d1 =
        decode_hid_boot_keyboard(0x00, &[0, 0, 0, 0, 0, 0], &[0x02, 0, 4, 5, 1, 0, 0, 0]).unwrap();
    assert_eq!(d1.mod_changed, Some(0x02));
    assert_eq!(d1.released_len, 0);
    assert_eq!(&d1.pressed[..d1.pressed_len], &[4, 5]);
    let d2 = decode_hid_boot_keyboard(d1.next_mods, &d1.next_keys, &[0x02, 0, 5, 6, 0, 0, 0, 0])
        .unwrap();
    assert_eq!(d2.mod_changed, None);
    assert_eq!(&d2.released[..d2.released_len], &[4]);
    assert_eq!(&d2.pressed[..d2.pressed_len], &[6]);

    // 4. HID 3-button delta decoding.
    let b1 = decode_hid_button_changes(0b001, 0b110 | 0xF8);
    assert_eq!(b1.next_btns, 0b110);
    assert_eq!(b1.button_change(0), Some(false));
    assert_eq!(b1.button_change(1), Some(true));
    assert_eq!(b1.button_change(2), Some(true));
    assert_eq!(b1.button_change(3), None);

    // 5. ADB RX buffer compaction avoids tail shrinkage across partial reads!
    let mut rx = vec![0xAAu8; 5000];
    let mut pos = 4500usize;
    let keep = adb_rx_prepare_append(&mut rx, &mut pos, 4096, 8192);
    assert_eq!(pos, 0);
    assert_eq!(rx.len(), 500);
    assert_eq!(keep, 4096); // would have been clamped to 3192 without compaction!
    // Exact full-drain reset.
    pos = 500;
    let keep2 = adb_rx_prepare_append(&mut rx, &mut pos, 4096, 8192);
    assert_eq!(pos, 0);
    assert!(rx.is_empty());
    assert_eq!(keep2, 4096);

    // 6. O(1) XhciSlotDispatch bitmap including composite NCM+ADB slot.
    let mut dispatch = XhciSlotDispatch::new();
    dispatch.mark(0, XHCI_SLOT_HID); // slot 0 ignored
    assert_eq!(dispatch.flags(0), 0);
    dispatch.mark(4, XHCI_SLOT_NCM);
    dispatch.mark(4, XHCI_SLOT_ADB);
    dispatch.mark(7, XHCI_SLOT_HID);
    dispatch.mark(9, XHCI_SLOT_HUB);
    dispatch.mark(12, XHCI_SLOT_GENERIC);
    assert_eq!(dispatch.flags(4), XHCI_SLOT_NCM | XHCI_SLOT_ADB);
    assert_eq!(dispatch.flags(7), XHCI_SLOT_HID);
    assert_eq!(dispatch.flags(9), XHCI_SLOT_HUB);
    assert_eq!(dispatch.flags(12), XHCI_SLOT_GENERIC);
    assert_eq!(dispatch.flags(5), 0);
    dispatch.clear();
    assert_eq!(dispatch.flags(4), 0);
}

#[test]
fn adversarial_1000_malformed_hda_and_xhci_probes_never_panic() {
    let mut rng = SplitMix64(0x1337_C0DE_BEEF_9999);
    let mut buf = [0u8; 64];
    let mut out = [0u8; 128];
    let mut pbuf = [0u8; 24];
    let mut rx = Vec::new();

    for probe in 0..1_000usize {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        for chunk in buf[..len].chunks_mut(8) {
            let v = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        let s = &buf[..len];
        scale_s16le_exact(s, &mut out[..len], (rng.next_u64() & 0xFF) as u8);
        let _ = upmix_mono_s16le_to_stereo(s, &mut out);
        let _ = plan_hda_capture_chunk(
            rng.next_u64() as usize,
            (rng.next_u64() as usize) % 70_000,
            if probe % 5 == 0 { 0 } else { 65_536 },
            match probe % 4 {
                0 => 0,
                1 => 2,
                2 => 4,
                _ => 6,
            },
            (rng.next_u64() as usize) % 4096,
        );
        let _ = decode_xhci_event_trb(rng.next_u64(), rng.next_u64() as u32, rng.next_u64() as u32);
        let _ = advance_event_ring(
            rng.next_u64() as usize % 512,
            (probe & 1) == 0,
            if probe % 7 == 0 { 0 } else { 256 },
        );
        let _ = format_usb_port_into(
            (rng.next_u64() & 0xFF) as u8,
            rng.next_u64() as u32,
            &mut pbuf,
        );
        let _ = decode_hid_boot_keyboard((rng.next_u64() & 0xFF) as u8, &[0, 1, 4, 5, 255, 0], s);
        let _ =
            decode_hid_button_changes((rng.next_u64() & 0xFF) as u8, (rng.next_u64() & 0xFF) as u8);
        rx.truncate(len);
        let mut rx_pos = (rng.next_u64() as usize) % (len + 8);
        let _ = adb_rx_prepare_append(&mut rx, &mut rx_pos, (rng.next_u64() as usize) % 4096, 256);
    }
}

// ---------------------------------------------------------------------------
// 3. Strict #[global_allocator] Zero Heap Allocation Proof
// ---------------------------------------------------------------------------

#[test]
fn hda_and_xhci_hotpaths_perform_zero_heap_allocations_over_10000_ops() {
    let mut ring = Box::new(HdaMicRing::new());
    let mut dispatch = XhciSlotDispatch::new();
    dispatch.mark(2, XHCI_SLOT_HID);
    dispatch.mark(4, XHCI_SLOT_NCM | XHCI_SLOT_ADB);

    let pcm_src = [0x34u8; 256];
    let mut pcm_dst = [0u8; 256];
    let f32_src = [0.25f32; 64];
    let mut f32_dst = [0.0f32; 64];
    let mut stereo_dst = [0u8; 512];
    let mut port_buf = [0u8; 24];
    let kbd_report = [0x02u8, 0, 4, 8, 12, 0, 0, 0];

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        let mut deq = 0usize;
        let mut cycle = true;
        let mut prev_mods = 0u8;
        let mut prev_keys = [0u8; 6];
        for i in 0..10_000u64 {
            // HDA hot path: scale + f32->s16le + mono upmix + capture plan + mic ring push/drain.
            scale_s16le_exact(&pcm_src, &mut pcm_dst, ((i % 99) + 1) as u8);
            let w1 = convert_f32_stereo_to_s16le(&f32_src, &mut pcm_dst);
            let w2 = upmix_mono_s16le_to_stereo(&pcm_src[..128], &mut stereo_dst);
            let take = plan_hda_capture_chunk((i as usize * 256) & 65_535, 0, 65_536, 4, 2048);
            ring.push_stereo_s16le(&pcm_dst[..w1]);
            let drained = ring.drain_f32(&mut f32_dst);
            acc = acc
                .wrapping_add(w1 as u64 + w2 as u64 + take as u64 + drained as u64)
                .wrapping_add(u64::from(pcm_dst[0]));

            // xHCI hot path: event TRB decode + ring wrap + slot dispatch + port format + HID delta.
            let ctrl = (u32::from(XHCI_TRB_TRANSFER_EVENT) << 10) | (3u32 << 16) | (4u32 << 24);
            if let XhciEventKind::Transfer {
                slot_id, residual, ..
            } = decode_xhci_event_trb(0x8000_0000 + i * 16, 1u32 << 24, ctrl)
            {
                acc = acc
                    .wrapping_add(u64::from(dispatch.flags(slot_id)))
                    .wrapping_add(residual as u64);
            }
            (deq, cycle) = advance_event_ring(deq, cycle, 256);
            let p = format_usb_port_into(3, 0x3_2145, &mut port_buf);
            acc = acc.wrapping_add(p.len() as u64 + u64::from(cycle));
            if let Some(d) = decode_hid_boot_keyboard(prev_mods, &prev_keys, &kbd_report) {
                prev_mods = d.next_mods;
                prev_keys = d.next_keys;
                acc = acc.wrapping_add(d.pressed_len as u64);
            }
            let bd = decode_hid_button_changes((i & 7) as u8, ((i + 1) & 7) as u8);
            acc = acc.wrapping_add(u64::from(bd.changed_mask));
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 HDA+xHCI hot-path ops must do 0 heap allocations, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

// ---------------------------------------------------------------------------
// 4. Paired ABAB --release Benchmarks
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn bench_hda_and_xhci_hotpaths_abab() {
    // (a) HDA S16LE scaling: 1s of 48 kHz stereo PCM (192 KiB) x 50 iterations = 9.6 MiB.
    let pcm_src: Vec<u8> = (0..192_000usize)
        .map(|i| (i.wrapping_mul(73) ^ (i >> 3)) as u8)
        .collect();
    let mut pcm_dst_a = vec![0u8; pcm_src.len()];
    let mut pcm_dst_b = vec![0u8; pcm_src.len()];

    let mut scale_a = [0u128; 2];
    let mut scale_b = [0u128; 2];
    for p in 0..2 {
        let t0 = Instant::now();
        for it in 0..50u8 {
            baseline_scale_s16le(&pcm_src, &mut pcm_dst_a, 1 + (it % 98));
            black_box(&pcm_dst_a);
        }
        scale_a[p] = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        for it in 0..50u8 {
            scale_s16le_exact(&pcm_src, &mut pcm_dst_b, 1 + (it % 98));
            black_box(&pcm_dst_b);
        }
        scale_b[p] = t1.elapsed().as_nanos();
        assert_eq!(pcm_dst_a, pcm_dst_b);
    }
    let sa = (scale_a[0] + scale_a[1]) as f64 / 2.0;
    let sb = (scale_b[0] + scale_b[1]) as f64 / 2.0;
    println!(
        "HDA scale_s16le (9.6MB PCM) ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms | speedup={:.2}x",
        scale_a[0] as f64 / 1e6,
        scale_a[1] as f64 / 1e6,
        sa / 1e6,
        scale_b[0] as f64 / 1e6,
        scale_b[1] as f64 / 1e6,
        sb / 1e6,
        sa / sb,
    );

    // (b) HDA MicRing push+drain (10,000 x 2 KiB stereo chunks = 20 MiB).
    let mic_chunk: Vec<u8> = (0..2048usize)
        .map(|i| (i.wrapping_mul(41) ^ (i >> 2)) as u8)
        .collect();
    let mut drain_buf_a = [0.0f32; 1024];
    let mut drain_buf_b = [0.0f32; 1024];
    let mut ring_a = BaselineMicRing::new();
    let mut ring_b = Box::new(HdaMicRing::new());
    let mut mic_t_a = [0u128; 2];
    let mut mic_t_b = [0u128; 2];
    for p in 0..2 {
        let t0 = Instant::now();
        let mut sum_a = 0.0f32;
        for _ in 0..10_000 {
            ring_a.push_stereo_s16le(&mic_chunk);
            let n = ring_a.drain_f32(&mut drain_buf_a);
            sum_a += drain_buf_a[n - 1];
        }
        black_box(sum_a);
        mic_t_a[p] = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let mut sum_b = 0.0f32;
        for _ in 0..10_000 {
            ring_b.push_stereo_s16le(&mic_chunk);
            let n = ring_b.drain_f32(&mut drain_buf_b);
            sum_b += drain_buf_b[n - 1];
        }
        black_box(sum_b);
        mic_t_b[p] = t1.elapsed().as_nanos();
        assert_eq!(drain_buf_a, drain_buf_b);
    }
    let ma = (mic_t_a[0] + mic_t_a[1]) as f64 / 2.0;
    let mb = (mic_t_b[0] + mic_t_b[1]) as f64 / 2.0;
    println!(
        "HDA MicRing 10k x 2KB push+drain ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms | speedup={:.2}x",
        mic_t_a[0] as f64 / 1e6,
        mic_t_a[1] as f64 / 1e6,
        ma / 1e6,
        mic_t_b[0] as f64 / 1e6,
        mic_t_b[1] as f64 / 1e6,
        mb / 1e6,
        ma / mb,
    );

    // (c) xHCI USB multi-tier port/route formatting (20,000 routes).
    let mut port_t_a = [0u128; 2];
    let mut port_t_b = [0u128; 2];
    let mut port_alloc_a = 0usize;
    let mut port_alloc_b = 0usize;
    let mut pbuf = [0u8; 24];
    for p in 0..2 {
        let ((len_a, ns_a), aa, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..20_000u32 {
                let s = baseline_format_port((i % 15 + 1) as u8, 0x4_3210 | (i & 0xF));
                acc += s.len();
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        let ((len_b, ns_b), ab, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..20_000u32 {
                let s = format_usb_port_into((i % 15 + 1) as u8, 0x4_3210 | (i & 0xF), &mut pbuf);
                acc += s.len();
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        assert_eq!(len_a, len_b);
        port_t_a[p] = ns_a;
        port_t_b[p] = ns_b;
        port_alloc_a = aa;
        port_alloc_b = ab;
    }
    let pa = (port_t_a[0] + port_t_a[1]) as f64 / 2.0;
    let pb = (port_t_b[0] + port_t_b[1]) as f64 / 2.0;
    println!(
        "xHCI 20k multi-tier port format ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | speedup={:.2}x",
        port_t_a[0] as f64 / 1e6,
        port_t_a[1] as f64 / 1e6,
        pa / 1e6,
        port_alloc_a,
        port_t_b[0] as f64 / 1e6,
        port_t_b[1] as f64 / 1e6,
        pb / 1e6,
        port_alloc_b,
        pa / pb,
    );
}
