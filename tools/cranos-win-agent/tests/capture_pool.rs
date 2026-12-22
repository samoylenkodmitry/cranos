use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cranos_win_agent::capture_pool::{CapturePool, DEFAULT_CAPTURE_WORKERS};
use cranos_win_agent::proto::{
    AgentCliOptions, DEFAULT_AGENT_ADDR, FrameEncoding, HostFrame, HostFrameDecoder,
    MAX_PIXEL_PAYLOAD, WIN_FRAME_PREFIX_BYTES, WIN32_MOUSEEVENTF_HWHEEL, WIN32_MOUSEEVENTF_WHEEL,
    append_bounded_log, downsample_bgra_box2x2, encode_rle_bgra, fnv1a_64,
    map_motion_to_window_offset, parse_cli_args, select_wire_frame, should_refocus_before_key,
    translate_wheel_event,
};

#[test]
fn hung_sibling_capture_never_stalls_healthy_sibling_windows_and_skips_reentry() {
    let pool: CapturePool<u64, Vec<u8>> = CapturePool::new(DEFAULT_CAPTURE_WORKERS);
    let release_hung = Arc::new((Mutex::new(false), Condvar::new()));
    let hung_started = Arc::new((Mutex::new(false), Condvar::new()));

    // 1. Submit one hung window (simulating a frozen Win32 UI thread blocking PrintWindow).
    let rel_clone = Arc::clone(&release_hung);
    let start_clone = Arc::clone(&hung_started);
    let hung_hwnd = 0xDEAD_BEEFu64;
    assert!(pool.try_submit(hung_hwnd, 1, move || {
        {
            let (l, cv) = &*start_clone;
            *l.lock().unwrap() = true;
            cv.notify_all();
        }
        let (l, cv) = &*rel_clone;
        let mut released = l.lock().unwrap();
        while !*released {
            released = cv.wait(released).unwrap();
        }
        Some(vec![0xAA; 16])
    }));

    // Wait until the hung worker has actually entered the blocked PrintWindow call.
    {
        let (l, cv) = &*hung_started;
        let mut started = l.lock().unwrap();
        while !*started {
            started = cv.wait(started).unwrap();
        }
    }

    // Repeated submissions for the hung HWND MUST skip immediately (`false`) without consuming
    // any additional capture workers!
    assert!(pool.is_in_flight(hung_hwnd));
    for seq in 2..=10 {
        assert!(!pool.try_submit(hung_hwnd, seq, || Some(vec![0xBB; 16])));
    }

    // 2. Submit 24 captures across 3 healthy sibling windows while the hung sibling stays blocked!
    let t0 = Instant::now();
    let healthy_hwnds = [0x1001u64, 0x1002u64, 0x1003u64];
    let mut completed_healthy = 0usize;
    let mut seq = 1u64;
    for _round in 0..8 {
        for &hwnd in &healthy_hwnds {
            seq += 1;
            let s = seq;
            while !pool.try_submit(hwnd, s, move || Some(vec![(s & 0xFF) as u8; 64])) {
                completed_healthy += pool
                    .drain_completed()
                    .into_iter()
                    .filter(|(k, _, _)| *k != hung_hwnd)
                    .count();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        // Wait for this round's healthy sibling frames to finish.
        while completed_healthy < (_round + 1) * healthy_hwnds.len() {
            completed_healthy += pool
                .drain_completed()
                .into_iter()
                .filter(|(k, _, _)| *k != hung_hwnd)
                .count();
            assert!(
                t0.elapsed() < Duration::from_secs(2),
                "healthy sibling windows stalled by hung HWND!"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert_eq!(completed_healthy, 24);
    assert!(pool.is_in_flight(hung_hwnd));

    // 3. Unblock hung sibling and shut down cleanly.
    {
        let (l, cv) = &*release_hung;
        *l.lock().unwrap() = true;
        cv.notify_all();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut saw_hung = false;
    while Instant::now() < deadline && !saw_hung {
        for (k, _, _) in pool.drain_completed() {
            if k == hung_hwnd {
                saw_hung = true;
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(saw_hung);
    assert!(!pool.is_in_flight(hung_hwnd));
    pool.shutdown();
}

#[test]
fn agent_rle_and_host_frame_decoder_handle_splits() {
    let px = [0x10u8, 0x20, 0x30, 0xFF].repeat(300);
    let rle = encode_rle_bgra(&px);
    assert_eq!(rle.len(), 10); // 256 + 44 pixels => two 5-byte spans
    assert_ne!(fnv1a_64(&px), 0);
    assert_eq!(FrameEncoding::RleBgra as u8, 1);

    // Feed a HelloAck frame 1 byte at a time.
    let mut raw = Vec::new();
    raw.extend_from_slice(&2u16.to_le_bytes()); // MSG_HELLO_ACK
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&12u32.to_le_bytes());
    raw.extend_from_slice(&7u64.to_le_bytes());
    raw.extend_from_slice(&0x3Fu32.to_le_bytes());

    let mut dec = HostFrameDecoder::new();
    for b in &raw[..raw.len() - 1] {
        dec.push(&[*b]);
        assert_eq!(dec.pop().unwrap(), None);
    }
    dec.push(&raw[raw.len() - 1..]);
    assert_eq!(
        dec.pop().unwrap(),
        Some(HostFrame::HelloAck {
            agent_gen: 7,
            caps: 0x3F
        })
    );

    // Feed a WinMapped carrying `min_commit_seq = 42` for surviving-surface resumption.
    let mut wm = Vec::new();
    wm.extend_from_slice(&5u16.to_le_bytes()); // MSG_WIN_MAPPED
    wm.extend_from_slice(&0u16.to_le_bytes());
    wm.extend_from_slice(&32u32.to_le_bytes());
    wm.extend_from_slice(&3u32.to_le_bytes());
    wm.extend_from_slice(&0u32.to_le_bytes());
    wm.extend_from_slice(&100u64.to_le_bytes());
    wm.extend_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
    wm.extend_from_slice(&42u64.to_le_bytes());
    dec.push(&wm);
    assert_eq!(
        dec.pop().unwrap(),
        Some(HostFrame::WinMapped {
            local_win_id: 3,
            host_id: 100,
            host_token: 0xDEAD_BEEF,
            min_commit_seq: 42
        })
    );
}

#[test]
fn wheel_translation_covers_all_four_directions_and_counts() {
    // 4 = vertical up (+120/notch), 5 = vertical down (-120/notch)
    assert_eq!(translate_wheel_event(4, 1), Some((WIN32_MOUSEEVENTF_WHEEL, 120)));
    assert_eq!(translate_wheel_event(4, 3), Some((WIN32_MOUSEEVENTF_WHEEL, 360)));
    assert_eq!(translate_wheel_event(5, 1), Some((WIN32_MOUSEEVENTF_WHEEL, -120)));
    assert_eq!(translate_wheel_event(5, 2), Some((WIN32_MOUSEEVENTF_WHEEL, -240)));
    // 6 = horizontal left (-120/notch), 7 = horizontal right (+120/notch)
    assert_eq!(translate_wheel_event(6, 1), Some((WIN32_MOUSEEVENTF_HWHEEL, -120)));
    assert_eq!(translate_wheel_event(6, 4), Some((WIN32_MOUSEEVENTF_HWHEEL, -480)));
    assert_eq!(translate_wheel_event(7, 1), Some((WIN32_MOUSEEVENTF_HWHEEL, 120)));
    assert_eq!(translate_wheel_event(7, 5), Some((WIN32_MOUSEEVENTF_HWHEEL, 600)));
    // Count clamping (0 -> 1, >32 -> 32) and unknown direction rejection.
    assert_eq!(translate_wheel_event(4, 0), Some((WIN32_MOUSEEVENTF_WHEEL, 120)));
    assert_eq!(translate_wheel_event(5, 99), Some((WIN32_MOUSEEVENTF_WHEEL, -3840)));
    assert_eq!(translate_wheel_event(0, 1), None);
    assert_eq!(translate_wheel_event(8, 1), None);
}

#[test]
fn large_incompressible_3000x1600_frame_keeps_fixed_geometry_box_filter_and_exact_motion_map() {
    // 1. Both solid and alternating-pixel 3000x1600 captures MUST produce the EXACT SAME
    //    transmitted raster dimensions (1500x800) so geometry never flips on pixel content!
    let w = 3000u32;
    let h = 1600u32;
    let solid = [0x40u8, 0x80, 0xC0, 0xFF].repeat((w as usize) * (h as usize));
    let mut alternating = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h as usize {
        for x in 0..w as usize {
            if (x + y) % 2 == 0 {
                alternating.extend_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
            } else {
                alternating.extend_from_slice(&[0xE0, 0xD0, 0xC0, 0xFF]);
            }
        }
    }
    let (sw, sh, _senc, sdata) = select_wire_frame(w, h, &solid).expect("solid bounded");
    let (aw, ah, _aenc, adata) = select_wire_frame(w, h, &alternating).expect("alt bounded");
    assert_eq!((sw, sh), (1500, 800));
    assert_eq!((aw, ah), (1500, 800));
    assert!(WIN_FRAME_PREFIX_BYTES + sdata.len() <= MAX_PIXEL_PAYLOAD);
    assert!(WIN_FRAME_PREFIX_BYTES + adata.len() <= MAX_PIXEL_PAYLOAD);

    // 2. Box filter preserves alternating 1-px lines instead of dropping odd columns/rows!
    let mut stripe = Vec::with_capacity(5 * 3 * 4);
    for y in 0..3 {
        for x in 0..5 {
            if x % 2 == 1 {
                stripe.extend_from_slice(&[200, 100, 40, 255]);
            } else {
                stripe.extend_from_slice(&[0, 0, 0, 255]);
            }
            let _ = y;
        }
    }
    let (bw, bh, box_px) = downsample_bgra_box2x2(5, 3, &stripe);
    assert_eq!((bw, bh), (3, 2)); // ceil(5/2)=3, ceil(3/2)=2
    // First 2x2 block averages two [0,0,0] and two [200,100,40] pixels -> [100, 50, 20, 255].
    assert_eq!(&box_px[0..4], &[100, 50, 20, 255]);
    // Trailing odd column (x=4) averages only in-bounds column x=4 ([0,0,0,255]).
    assert_eq!(&box_px[8..12], &[0, 0, 0, 255]);

    // 3. Inverse MOTION pointer mapping preserves edges and centers on BOTH even and odd sizes!
    // Even 3000x1600 <-> 1500x800:
    assert_eq!(map_motion_to_window_offset(0, 0, 1500, 800, 3000, 1600), (0, 0));
    assert_eq!(map_motion_to_window_offset(750, 400, 1500, 800, 3000, 1600), (1500, 800));
    assert_eq!(map_motion_to_window_offset(1499, 799, 1500, 800, 3000, 1600), (2999, 1599));
    // Odd 3001x1601 <-> 1501x801:
    assert_eq!(map_motion_to_window_offset(0, 0, 1501, 801, 3001, 1601), (0, 0));
    assert_eq!(map_motion_to_window_offset(750, 400, 1501, 801, 3001, 1601), (1500, 800));
    assert_eq!(map_motion_to_window_offset(1500, 800, 1501, 801, 3001, 1601), (3000, 1600));
    // Unscaled 1:1 1281x721:
    assert_eq!(map_motion_to_window_offset(640, 360, 1281, 721, 1281, 721), (640, 360));
    assert_eq!(map_motion_to_window_offset(1280, 720, 1281, 721, 1281, 721), (1280, 720));
}

#[test]
fn should_refocus_before_key_reasserts_on_key_down_while_preserving_owned_popups() {
    let notepad = 0x1001u64;
    let charmap = 0x2002u64;
    let file_menu_popup = 0x3003u64;

    // Post-modal or sibling foreground: key-down MUST re-assert foreground focus on Notepad.
    assert!(should_refocus_before_key(notepad, charmap, 0, true));
    assert!(should_refocus_before_key(notepad, 0, 0, true));

    // Already foreground: no redundant focus churn.
    assert!(!should_refocus_before_key(notepad, notepad, 0, true));

    // Owned popup/menu/flyout foreground: NEVER steal focus back from Notepad's own popup!
    assert!(!should_refocus_before_key(notepad, file_menu_popup, notepad, true));

    // Key-up never triggers foreground refocus.
    assert!(!should_refocus_before_key(notepad, charmap, 0, false));

    // Zero target HWND never triggers refocus.
    assert!(!should_refocus_before_key(0, charmap, 0, true));
}

#[test]
fn cli_args_and_bounded_log_behave_deterministically() {
    assert_eq!(
        parse_cli_args(Vec::<&str>::new()),
        AgentCliOptions {
            addr: String::from(DEFAULT_AGENT_ADDR),
            include_unmanaged: false,
            attach_console: false,
            log_path: None,
        }
    );

    let parsed = parse_cli_args([
        "--addr",
        "10.77.0.1:48000",
        "--include-unmanaged",
        "--console",
        "--log=C:\\Temp\\agent.log",
    ]);
    assert_eq!(parsed.addr, "10.77.0.1:48000");
    assert!(parsed.include_unmanaged);
    assert!(parsed.attach_console);
    assert_eq!(parsed.log_path.as_deref(), Some("C:\\Temp\\agent.log"));

    let parsed_eq = parse_cli_args(["--addr=10.77.0.1:47702", "--log", "D:\\win-agent.log"]);
    assert_eq!(parsed_eq.addr, "10.77.0.1:47702");
    assert!(!parsed_eq.attach_console);
    assert_eq!(parsed_eq.log_path.as_deref(), Some("D:\\win-agent.log"));

    // Bounded log appends cleanly and drops oldest complete lines when exceeding cap.
    let mut log = String::new();
    for i in 0..10 {
        log = append_bounded_log(&log, &format!("line-{i:02}"), 24);
        assert!(log.len() <= 24);
    }
    assert!(log.ends_with("line-09\n"));
    assert!(log.contains("line-08\n"));
    assert!(!log.contains("line-00"));

    // UTF-8 boundary and zero-cap edge cases never panic.
    let utf8_tail = append_bounded_log("", "héllo-world-🚀", 10);
    assert!(utf8_tail.len() <= 10);
    assert!(utf8_tail.ends_with('\n'));
    assert_eq!(append_bounded_log("abc\n", "def", 0), "");
}
