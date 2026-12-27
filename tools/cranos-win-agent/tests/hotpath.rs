#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::io;
use std::time::{Duration, Instant};

use cranos_win_agent::capture_pool::CapturePool;
use cranos_win_agent::proto::{
    AGENT_STREAM_MAGIC, DEFAULT_EVENT_BATCH_LIMIT, EV_KEY, EV_MOTION, GuestSessionState,
    META_FLAG_CSD, META_OP_MAP, MODAL_SCOPE_NONE, OutboundTxQueue, QueuedWinEvent, WIN_KIND_NORMAL,
    WinEventQueue, WindowContinuityProof, WindowMetaV2, append_bounded_log,
    append_bounded_log_into, ascii_to_utf16_nul, copy_c_utf8, downsample_bgra_box2x2,
    downsample_bgra_box2x2_into, encode_clock, encode_clock_bytes, encode_heartbeat_ack,
    encode_heartbeat_ack_bytes, encode_hello, encode_hello_into, encode_launch_failed,
    encode_launch_failed_into, encode_launch_started, encode_launch_started_bytes, encode_rle_bgra,
    encode_rle_bgra_bounded_into, encode_rle_bgra_into, encode_run_exited, encode_run_exited_bytes,
    encode_session_state, encode_session_state_bytes, encode_win_meta, encode_win_meta_bytes,
    format_log_line_into, is_ignored_shell_class_utf16, utf16_basename_slice, utf16_eq_ascii,
    utf16_eq_ignore_ascii_case,
};
use cranos_win_agent::seen::is_black;

thread_local! {
    static TRACK_ENABLED: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = TRACK_ENABLED.try_with(Cell::get);
    let _ = TRACK_ALLOCS.try_with(Cell::get);
    let _ = TRACK_BYTES.try_with(Cell::get);
}

struct CountingAlloc;

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    #[global_allocator]
    static ALLOC: CountingAlloc = CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = TRACK_ENABLED.try_with(|en| {
                if en.get() {
                    en.set(false);
                    let _ = TRACK_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                    let _ = TRACK_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
                    en.set(true);
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = TRACK_ENABLED.try_with(|en| {
                if en.get() {
                    en.set(false);
                    let _ = TRACK_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                    let _ = TRACK_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
                    en.set(true);
                }
            });
            out
        }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    touch_tls();
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
    TRACK_ENABLED.with(|e| e.set(true));
    let result = f();
    TRACK_ENABLED.with(|e| e.set(false));
    let allocs = TRACK_ALLOCS.with(Cell::get);
    let bytes = TRACK_BYTES.with(Cell::get);
    (result, allocs, bytes)
}

#[inline]
fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_le_bytes(chunk);
        h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail ^ ((rem.len() as u64) << 56))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(5);
    }
    h ^ (bytes.len() as u64)
}

#[inline]
fn mix_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5)
}

fn reference_downsample_box2x2(width: u32, height: u32, src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let w = width as usize;
    let h = height as usize;
    let nw = width.div_ceil(2).max(1) as usize;
    let nh = height.div_ceil(2).max(1) as usize;
    let stride = w * 4;
    for oy in 0..nh {
        let y0 = oy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let has_y1 = y0 + 1 < h;
        for ox in 0..nw {
            let x0 = ox * 2;
            let x1 = (x0 + 1).min(w - 1);
            let has_x1 = x0 + 1 < w;
            let mut acc = [0u32; 4];
            let mut count = 0u32;
            for (sx, sy, valid) in [
                (x0, y0, true),
                (x1, y0, has_x1),
                (x0, y1, has_y1),
                (x1, y1, has_x1 && has_y1),
            ] {
                if valid {
                    let off = sy * stride + sx * 4;
                    acc[0] += u32::from(src[off]);
                    acc[1] += u32::from(src[off + 1]);
                    acc[2] += u32::from(src[off + 2]);
                    acc[3] += u32::from(src[off + 3]);
                    count += 1;
                }
            }
            let half = count / 2;
            out.push(((acc[0] + half) / count) as u8);
            out.push(((acc[1] + half) / count) as u8);
            out.push(((acc[2] + half) / count) as u8);
            out.push(((acc[3] + half) / count) as u8);
        }
    }
}

fn reference_rle_bgra(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bgra.len() / 8 + 16);
    let mut i = 0usize;
    while i < bgra.len() {
        let px = [bgra[i], bgra[i + 1], bgra[i + 2], bgra[i + 3]];
        let mut run = 1usize;
        while run < 256 && i + run * 4 + 4 <= bgra.len() && bgra[i + run * 4..i + run * 4 + 4] == px
        {
            run += 1;
        }
        out.push((run - 1) as u8);
        out.extend_from_slice(&px);
        i += run * 4;
    }
    out
}

struct HashSink {
    hash: u64,
}

impl io::Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.hash = mix_bytes(self.hash, buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn control_encoders_and_inline_tx_are_bit_exact() {
    let proof = WindowContinuityProof {
        hwnd: 0x1020_3040,
        pid: 4242,
        process_create_time_100ns: 133_000_000_000,
        win_token_prop: 0xC4A0_0000_0000_0007,
    };
    let meta = WindowMetaV2 {
        op: META_OP_MAP,
        local_win_id: 7,
        parent_local_id: 0,
        launch_id: 99,
        kind: WIN_KIND_NORMAL,
        modal_scope: MODAL_SCOPE_NONE,
        flags: META_FLAG_CSD,
        host_token: 0xAABB_CCDD_EEFF_0011,
        title: copy_c_utf8("Notepad"),
        app_id: copy_c_utf8("notepad.exe"),
    };

    assert_eq!(
        encode_session_state(GuestSessionState::DesktopReadyUnlocked, 2, 0xCAFE).as_slice(),
        &encode_session_state_bytes(GuestSessionState::DesktopReadyUnlocked, 2, 0xCAFE)
    );
    assert_eq!(
        encode_win_meta(&meta, proof).as_slice(),
        &encode_win_meta_bytes(&meta, proof)
    );
    assert_eq!(
        encode_launch_started(11, 22, 333).as_slice(),
        &encode_launch_started_bytes(11, 22, 333)
    );
    assert_eq!(
        encode_run_exited(22, -1).as_slice(),
        &encode_run_exited_bytes(22, -1)
    );
    assert_eq!(
        encode_clock(1_700_000_000).as_slice(),
        &encode_clock_bytes(1_700_000_000)
    );
    assert_eq!(
        encode_heartbeat_ack(123456).as_slice(),
        &encode_heartbeat_ack_bytes(123456)
    );

    let mut hello_buf = Vec::new();
    encode_hello_into(
        &mut hello_buf,
        1,
        0x5555,
        0x9999,
        &[(42, proof)],
        &[1, 2, 3],
    );
    assert_eq!(
        hello_buf,
        encode_hello(1, 0x5555, 0x9999, &[(42, proof)], &[1, 2, 3])
    );

    let mut fail_buf = Vec::new();
    encode_launch_failed_into(&mut fail_buf, 5, 6, 2, "file not found");
    assert_eq!(fail_buf, encode_launch_failed(5, 6, 2, "file not found"));

    // Inline OutboundTxQueue matches Vec control queue bit-for-bit.
    let mut tx_a = OutboundTxQueue::new();
    let mut tx_b = OutboundTxQueue::new();
    tx_a.push_control(AGENT_STREAM_MAGIC.to_vec());
    tx_a.push_control(encode_clock(555));
    tx_a.push_control(encode_heartbeat_ack(777));
    tx_a.push_control(encode_session_state(GuestSessionState::Locked, 1, 99));
    tx_a.push_control(encode_launch_started(1, 2, 3));
    tx_a.push_control(encode_run_exited(2, 0));

    tx_b.push_control_slice(&AGENT_STREAM_MAGIC);
    tx_b.push_control_slice(&encode_clock_bytes(555));
    tx_b.push_control_slice(&encode_heartbeat_ack_bytes(777));
    tx_b.push_control_slice(&encode_session_state_bytes(
        GuestSessionState::Locked,
        1,
        99,
    ));
    tx_b.push_control_slice(&encode_launch_started_bytes(1, 2, 3));
    tx_b.push_control_slice(&encode_run_exited_bytes(2, 0));

    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    tx_a.flush_nonblocking(&mut out_a, 4096).unwrap();
    tx_b.flush_nonblocking(&mut out_b, 4096).unwrap();
    assert_eq!(out_a, out_b);
}

#[test]
fn box2x2_rle_seen_utf16_and_log_parity() {
    // 1. Box 2x2 bit-exact parity across even, odd-w, odd-h, both-odd, 1x1, and 1x5.
    let mut ref_out = Vec::new();
    let mut fast_out = Vec::new();
    for (w, h) in [
        (1u32, 1u32),
        (1, 5),
        (5, 1),
        (4, 4),
        (5, 3),
        (17, 13),
        (64, 37),
    ] {
        let mut src = Vec::with_capacity((w * h * 4) as usize);
        for idx in 0..(w * h) {
            src.push(((idx * 37 + 11) & 0xFF) as u8);
            src.push(((idx * 73 + 29) & 0xFF) as u8);
            src.push(((idx * 19 + 101) & 0xFF) as u8);
            src.push(((idx * 53 + 7) & 0xFF) as u8);
        }
        reference_downsample_box2x2(w, h, &src, &mut ref_out);
        let (nw, nh) = downsample_bgra_box2x2_into(w, h, &src, &mut fast_out);
        assert_eq!((nw, nh), (w.div_ceil(2), h.div_ceil(2)));
        assert_eq!(fast_out, ref_out, "mismatch for {w}x{h}");
        let (ow, oh, owned) = downsample_bgra_box2x2(w, h, &src);
        assert_eq!((ow, oh), (nw, nh));
        assert_eq!(owned, ref_out);
    }

    // 2. RLE bit-exact parity on mixed runs + >256 spans + single-pixel alternating patterns.
    let mut frame = Vec::new();
    for _ in 0..310 {
        frame.extend_from_slice(&[10, 20, 30, 255]);
    }
    for i in 0..97u8 {
        frame.extend_from_slice(&[i, i.wrapping_mul(3), i ^ 0x5A, 255]);
    }
    for _ in 0..256 {
        frame.extend_from_slice(&[0, 0, 0, 255]);
    }
    let expected_rle = reference_rle_bgra(&frame);
    let mut actual_rle = Vec::new();
    encode_rle_bgra_into(&frame, &mut actual_rle);
    assert_eq!(actual_rle, expected_rle);
    assert_eq!(encode_rle_bgra(&frame), expected_rle);
    assert!(!encode_rle_bgra_bounded_into(
        &frame,
        expected_rle.len() - 1,
        &mut actual_rle
    ));
    assert!(actual_rle.is_empty());

    // 3. seen::is_black parity including odd pixel counts and alpha-only differences.
    for px_count in [0usize, 1, 2, 3, 7, 8, 9, 100] {
        let mut buf = [0u8, 0, 0, 255].repeat(px_count);
        assert!(is_black(&buf));
        if px_count > 0 {
            let last = (px_count - 1) * 4;
            buf[last + 2] = 1;
            assert!(!is_black(&buf));
        }
    }

    // 4. UTF-16 helpers + ascii_to_utf16_nul + log formatter parity.
    let tok_w: [u16; "CRANOS_WIN_TOKEN".len() + 1] = ascii_to_utf16_nul(b"CRANOS_WIN_TOKEN");
    assert_eq!(tok_w[tok_w.len() - 1], 0);
    assert!(utf16_eq_ascii(
        &tok_w[..tok_w.len() - 1],
        b"CRANOS_WIN_TOKEN"
    ));

    let def_w: Vec<u16> = "dEfAuLt".encode_utf16().collect();
    assert!(utf16_eq_ignore_ascii_case(&def_w, b"Default"));
    let winlogon_w: Vec<u16> = "Winlogon".encode_utf16().collect();
    assert!(!utf16_eq_ignore_ascii_case(&winlogon_w, b"Default"));

    for cls in [
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "CranOsWinAgentSessionMon",
    ] {
        let w: Vec<u16> = cls.encode_utf16().collect();
        assert!(is_ignored_shell_class_utf16(&w));
    }
    let notepad_cls: Vec<u16> = "Notepad".encode_utf16().collect();
    assert!(!is_ignored_shell_class_utf16(&notepad_cls));

    let exe_path: Vec<u16> = r"C:\Windows\System32\notepad.exe".encode_utf16().collect();
    let base = utf16_basename_slice(&exe_path);
    assert!(utf16_eq_ascii(base, b"notepad.exe"));

    let mut line = String::new();
    for ms in [0u128, 7, 1234, 99_999_999, 123_456_789] {
        format_log_line_into(&mut line, ms, "connected to gateway");
        assert_eq!(line, format!("[{ms:>8}ms] connected to gateway"));
    }

    let mut log_in_place = String::new();
    let mut log_alloc = String::new();
    for i in 0..20usize {
        format_log_line_into(&mut line, i as u128, "tick");
        append_bounded_log_into(&mut log_in_place, &line, 48);
        log_alloc = append_bounded_log(&log_alloc, &line, 48);
        assert_eq!(log_in_place, log_alloc);
    }

    // 5. CapturePool::drain_completed_into reuses buffer cleanly.
    let pool: CapturePool<u64, u32> = CapturePool::new(2);
    assert!(pool.try_submit(1, 1, || Some(42)));
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut drained = Vec::with_capacity(8);
    while drained.is_empty() && Instant::now() < deadline {
        pool.drain_completed_into(&mut drained);
        if drained.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert_eq!(drained, vec![(1, 1, 42)]);
    pool.shutdown();
}

#[test]
fn adversarial_win_agent_probes_640() {
    let mut out_u8 = Vec::with_capacity(256);
    let mut out_str = String::with_capacity(128);
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for i in 0..640usize {
        let r = next_u64();

        // Degenerate / truncated box2x2 inputs fail closed without panicking.
        let w = (r & 15) as u32;
        let h = ((r >> 4) & 15) as u32;
        let fake_len = ((r >> 8) & 63) as usize;
        let fake = vec![(r & 0xFF) as u8; fake_len];
        let (nw, nh) = downsample_bgra_box2x2_into(w, h, &fake, &mut out_u8);
        if w == 0 || h == 0 || fake.len() < (w * h * 4) as usize {
            assert_eq!((nw, nh), (0, 0));
            assert!(out_u8.is_empty());
        } else {
            assert_eq!(out_u8.len(), (nw * nh * 4) as usize);
        }

        // Unaligned / tiny RLE caps fail closed without panicking.
        let ok = encode_rle_bgra_bounded_into(&fake, (r >> 16) as usize & 31, &mut out_u8);
        if !fake.len().is_multiple_of(4) || fake.is_empty() {
            assert!(!ok);
        }

        // Arbitrary UTF-16 slices including surrogates / non-ASCII never panic.
        let wide = [
            (r & 0xFFFF) as u16,
            ((r >> 16) & 0xFFFF) as u16,
            0xD800,
            b'\\' as u16,
            b'a' as u16,
        ];
        let _ = utf16_eq_ignore_ascii_case(&wide, b"Default");
        let _ = is_ignored_shell_class_utf16(&wide);
        let base = utf16_basename_slice(&wide);
        assert!(base.len() <= wide.len());

        // Bounded log with tight limits never splits UTF-8 code points.
        format_log_line_into(&mut out_str, u128::from(r), "héllo🚀");
        let mut bounded = String::from("prev\n");
        append_bounded_log_into(&mut bounded, &out_str, i % 24);
        assert!(bounded.len() <= i % 24);
        assert!(is_black(&[0u8; 3]));
    }
}

#[test]
fn steady_state_zero_alloc_canary_12000_cycles() {
    let bgra = [0x10u8, 0x20, 0x30, 0xFF].repeat(64);
    let mut rle_buf = Vec::with_capacity(64);
    let mut down_buf = Vec::with_capacity(64);
    let mut log_line = String::with_capacity(64);
    let mut log_buf = String::with_capacity(256);
    let mut ev_batch = Vec::with_capacity(DEFAULT_EVENT_BATCH_LIMIT);
    let mut mod_buf = Vec::with_capacity(8);
    let mut q = WinEventQueue::new();
    let mut tx = OutboundTxQueue::new();
    let default_w: [u16; 7] = [
        b'D' as u16,
        b'e' as u16,
        b'f' as u16,
        b'a' as u16,
        b'u' as u16,
        b'l' as u16,
        b't' as u16,
    ];
    let shell_w: [u16; 7] = [
        b'P' as u16,
        b'r' as u16,
        b'o' as u16,
        b'g' as u16,
        b'm' as u16,
        b'a' as u16,
        b'n' as u16,
    ];
    let now = Instant::now();

    // Warm up queues and reusable scratch buffers once.
    for _ in 0..4 {
        q.push(QueuedWinEvent {
            kind: EV_KEY,
            a: 42,
            b: 1,
            local_win_id: 1,
            host_token: 9,
            state_flags: 0,
        });
        q.pop_tick_batch_into(
            DEFAULT_EVENT_BATCH_LIMIT,
            now,
            Duration::ZERO,
            &mut ev_batch,
        );
        tx.push_control_slice(&encode_heartbeat_ack_bytes(1));
        let mut sink = HashSink { hash: 1 };
        let _ = tx.flush_nonblocking(&mut sink, 1024);
    }
    encode_rle_bgra_into(&bgra, &mut rle_buf);
    let _ = downsample_bgra_box2x2_into(8, 8, &bgra, &mut down_buf);
    format_log_line_into(&mut log_line, 42, "steady");
    append_bounded_log_into(&mut log_buf, &log_line, 128);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut sink = HashSink {
            hash: 0xCBF2_9CE4_8422_2325u64,
        };
        for i in 0..12_000u64 {
            tx.push_control_slice(&encode_heartbeat_ack_bytes(i));
            tx.push_control_slice(&encode_clock_bytes(i + 1));
            tx.push_control_slice(&encode_session_state_bytes(
                GuestSessionState::DesktopReadyUnlocked,
                1,
                i,
            ));
            let _ = tx.flush_nonblocking(&mut sink, 1024);

            encode_rle_bgra_into(&bgra, &mut rle_buf);
            sink.hash = mix_bytes(sink.hash, &rle_buf);
            let _ = downsample_bgra_box2x2_into(8, 8, &bgra, &mut down_buf);
            sink.hash = mix_bytes(sink.hash, &down_buf);

            q.push(QueuedWinEvent {
                kind: EV_MOTION,
                a: (i & 1023) as u32,
                b: 50,
                local_win_id: 1,
                host_token: 9,
                state_flags: 0,
            });
            q.pop_tick_batch_into(
                DEFAULT_EVENT_BATCH_LIMIT,
                now,
                Duration::ZERO,
                &mut ev_batch,
            );
            q.take_window_modifier_releases_into(1, &mut mod_buf);
            sink.hash = mix_u64(
                sink.hash,
                (ev_batch.len() as u64)
                    ^ u64::from(utf16_eq_ignore_ascii_case(&default_w, b"Default"))
                    ^ u64::from(is_ignored_shell_class_utf16(&shell_w))
                    ^ u64::from(is_black(&bgra)),
            );

            format_log_line_into(&mut log_line, u128::from(i), "ok");
            append_bounded_log_into(&mut log_buf, &log_line, 128);
            sink.hash = mix_bytes(sink.hash, log_buf.as_bytes());
        }
        sink.hash
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "win-agent steady-state 12,000-cycle canary must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    fn run_abab(name: &str, mut baseline: impl FnMut() -> u64, mut fast: impl FnMut() -> u64) {
        let _ = black_box(baseline());
        let _ = black_box(fast());

        let t0 = Instant::now();
        let (hb1, base_allocs, base_bytes) = measure_allocs(&mut baseline);
        let tb1 = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let (hf1, fast_allocs, fast_bytes) = measure_allocs(&mut fast);
        let tf1 = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let hb2 = black_box(baseline());
        let tb2 = t2.elapsed().as_nanos();

        let t3 = Instant::now();
        let hf2 = black_box(fast());
        let tf2 = t3.elapsed().as_nanos();

        assert_eq!(hb1, hf1, "{name}: leg-1 checksum mismatch");
        assert_eq!(hb2, hf2, "{name}: leg-2 checksum mismatch");
        assert_eq!(
            (fast_allocs, fast_bytes),
            (0, 0),
            "{name}: optimized fast path must perform 0 steady-state allocations"
        );

        let base_med = tb1.min(tb2).max(1);
        let fast_med = tf1.min(tf2).max(1);
        let speedup = base_med as f64 / fast_med as f64;
        println!(
            "ABAB [{name}]: base={:.2} ms ({base_allocs} allocs / {base_bytes} B) | fast={:.2} ms ({fast_allocs} allocs / {fast_bytes} B) | speedup={speedup:.2}x | hash={hf1:#018x}",
            base_med as f64 / 1e6,
            fast_med as f64 / 1e6,
        );
    }

    // Keep full benchmark iteration counts in `--release` while verifying bit-exact parity and
    // zero steady-state allocations rapidly under the unoptimized CI dev profile.
    const BOX_FRAMES: usize = if cfg!(debug_assertions) { 4 } else { 200 };
    const RLE_FRAMES: usize = if cfg!(debug_assertions) { 4 } else { 400 };
    const TX_ITERS: u64 = if cfg!(debug_assertions) { 200 } else { 20_000 };
    const TICK_ITERS: u64 = if cfg!(debug_assertions) { 200 } else { 20_000 };
    const BLACK_FRAMES: usize = if cfg!(debug_assertions) { 16 } else { 4_000 };

    // Bench 1: 2x2 box downsampling (257x131 odd raster, 200 frames in release).
    let (bw, bh) = (257u32, 131u32);
    let mut raster = Vec::with_capacity((bw * bh * 4) as usize);
    for idx in 0..(bw * bh) {
        raster.push(((idx * 31) & 0xFF) as u8);
        raster.push(((idx * 67 + 13) & 0xFF) as u8);
        raster.push(((idx * 97 + 5) & 0xFF) as u8);
        raster.push(255);
    }
    let mut fast_down = Vec::with_capacity(bw.div_ceil(2) as usize * bh.div_ceil(2) as usize * 4);
    run_abab(
        "win_agent_downsample_box2x2_into_vs_scalar",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..BOX_FRAMES {
                let mut out =
                    Vec::with_capacity(bw.div_ceil(2) as usize * bh.div_ceil(2) as usize * 4);
                reference_downsample_box2x2(
                    black_box(bw),
                    black_box(bh),
                    black_box(&raster),
                    &mut out,
                );
                h = mix_bytes(h, &out);
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..BOX_FRAMES {
                let _ = downsample_bgra_box2x2_into(
                    black_box(bw),
                    black_box(bh),
                    black_box(&raster),
                    &mut fast_down,
                );
                h = mix_bytes(h, &fast_down);
            }
            h
        },
    );

    // Bench 2: BGRA RLE encoding (320x180 mixed UI surface, 400 frames in release).
    let mut ui_frame = Vec::with_capacity(320 * 180 * 4);
    for row in 0..180usize {
        if row % 12 < 9 {
            for _ in 0..320 {
                ui_frame.extend_from_slice(&[0xF2, 0xF4, 0xF8, 0xFF]);
            }
        } else {
            for col in 0..320usize {
                let c = ((col / 4) * 17) as u8;
                ui_frame.extend_from_slice(&[c, c.wrapping_add(10), 0x40, 0xFF]);
            }
        }
    }
    let mut rle_scratch = Vec::with_capacity(ui_frame.len());
    encode_rle_bgra_into(&ui_frame, &mut rle_scratch);
    run_abab(
        "win_agent_rle_bgra_word_into_vs_byte_slice",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..RLE_FRAMES {
                let out = reference_rle_bgra(black_box(&ui_frame));
                h = mix_bytes(h, &out);
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..RLE_FRAMES {
                encode_rle_bgra_into(black_box(&ui_frame), &mut rle_scratch);
                h = mix_bytes(h, &rle_scratch);
            }
            h
        },
    );

    // Bench 3: Inline control frame encode + OutboundTxQueue flush (20,000 iters in release).
    let mut tx_fast = OutboundTxQueue::new();
    tx_fast.push_control_slice(&encode_heartbeat_ack_bytes(0));
    let mut warm_sink = HashSink { hash: 1 };
    let _ = tx_fast.flush_nonblocking(&mut warm_sink, 4096);
    run_abab(
        "win_agent_tx_inline_control_vs_vec_wrap",
        || {
            let mut tx = OutboundTxQueue::new();
            let mut sink = HashSink {
                hash: 0xCBF2_9CE4_8422_2325u64,
            };
            for i in 0..TX_ITERS {
                let ms = black_box(i);
                tx.push_control(encode_heartbeat_ack(ms));
                tx.push_control(encode_clock(ms + 1));
                tx.push_control(encode_session_state(
                    GuestSessionState::DesktopReadyUnlocked,
                    1,
                    ms,
                ));
                tx.push_control(encode_run_exited(ms, 0));
                let _ = tx.flush_nonblocking(&mut sink, 4096);
            }
            sink.hash
        },
        || {
            let mut sink = HashSink {
                hash: 0xCBF2_9CE4_8422_2325u64,
            };
            for i in 0..TX_ITERS {
                let ms = black_box(i);
                tx_fast.push_control_slice(&encode_heartbeat_ack_bytes(ms));
                tx_fast.push_control_slice(&encode_clock_bytes(ms + 1));
                tx_fast.push_control_slice(&encode_session_state_bytes(
                    GuestSessionState::DesktopReadyUnlocked,
                    1,
                    ms,
                ));
                tx_fast.push_control_slice(&encode_run_exited_bytes(ms, 0));
                let _ = tx_fast.flush_nonblocking(&mut sink, 4096);
            }
            sink.hash
        },
    );

    // Bench 4: 250 Hz tick event batching + UTF-16 desktop/shell check + log line format.
    let default_w: Vec<u16> = "Default".encode_utf16().collect();
    let shell_w: Vec<u16> = "Shell_TrayWnd".encode_utf16().collect();
    let now = Instant::now();
    let mut q_fast = WinEventQueue::new();
    let mut batch_scratch = Vec::with_capacity(DEFAULT_EVENT_BATCH_LIMIT);
    let mut log_scratch = String::with_capacity(64);
    for _ in 0..4 {
        q_fast.push(QueuedWinEvent {
            kind: EV_MOTION,
            a: 10,
            b: 20,
            local_win_id: 1,
            host_token: 7,
            state_flags: 0,
        });
    }
    q_fast.pop_tick_batch_into(
        DEFAULT_EVENT_BATCH_LIMIT,
        now,
        Duration::ZERO,
        &mut batch_scratch,
    );
    format_log_line_into(&mut log_scratch, 1234, "tick");

    run_abab(
        "win_agent_250hz_tick_batch_utf16_and_log",
        || {
            let mut q = WinEventQueue::new();
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..TICK_ITERS {
                q.push(QueuedWinEvent {
                    kind: EV_MOTION,
                    a: black_box(i as u32),
                    b: 40,
                    local_win_id: 1,
                    host_token: 7,
                    state_flags: 0,
                });
                let batch = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, now, Duration::ZERO);
                let is_def =
                    String::from_utf16_lossy(black_box(&default_w)).eq_ignore_ascii_case("Default");
                let is_ign = matches!(
                    String::from_utf16_lossy(black_box(&shell_w)).as_str(),
                    "Progman"
                        | "WorkerW"
                        | "Shell_TrayWnd"
                        | "Shell_SecondaryTrayWnd"
                        | "DV2ControlHost"
                        | "Windows.UI.Core.CoreWindow"
                        | "EdgeUiInputTopWndClass"
                        | "CranOsWinAgentSessionMon"
                );
                let line = format!("[{:>8}ms] tick", black_box(i));
                h = mix_bytes(h, line.as_bytes());
                h = mix_u64(
                    h,
                    (batch.len() as u64) ^ (u64::from(is_def) << 1) ^ (u64::from(is_ign) << 2),
                );
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..TICK_ITERS {
                q_fast.push(QueuedWinEvent {
                    kind: EV_MOTION,
                    a: black_box(i as u32),
                    b: 40,
                    local_win_id: 1,
                    host_token: 7,
                    state_flags: 0,
                });
                q_fast.pop_tick_batch_into(
                    DEFAULT_EVENT_BATCH_LIMIT,
                    now,
                    Duration::ZERO,
                    &mut batch_scratch,
                );
                let is_def = utf16_eq_ignore_ascii_case(black_box(&default_w), b"Default");
                let is_ign = is_ignored_shell_class_utf16(black_box(&shell_w));
                format_log_line_into(&mut log_scratch, u128::from(black_box(i)), "tick");
                h = mix_bytes(h, log_scratch.as_bytes());
                h = mix_u64(
                    h,
                    (batch_scratch.len() as u64)
                        ^ (u64::from(is_def) << 1)
                        ^ (u64::from(is_ign) << 2),
                );
            }
            h
        },
    );

    // Bench 5: seen::is_black 64-bit pair scan vs 4-byte chunks_exact on 640x64 black frame.
    let black_frame = [0u8, 0, 0, 255].repeat(640 * 64);
    run_abab(
        "win_agent_seen_is_black_u64_vs_chunks4",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..BLACK_FRAMES {
                #[expect(
                    clippy::chunks_exact_to_as_chunks,
                    reason = "baseline measures original chunks_exact(4) scan"
                )]
                let res = black_box(&black_frame)
                    .chunks_exact(4)
                    .all(|pixel| pixel[..3] == [0; 3]);
                h = mix_u64(h, u64::from(res));
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for _ in 0..BLACK_FRAMES {
                let res = is_black(black_box(&black_frame));
                h = mix_u64(h, u64::from(res));
            }
            h
        },
    );
}
