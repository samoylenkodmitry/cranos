use std::io::{self, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cranos_win_agent::capture_pool::{CapturePool, DEFAULT_CAPTURE_WORKERS};
use cranos_win_agent::proto::{
    AgentCliOptions, CAP_FRAME_REQUEST, DEFAULT_AGENT_ADDR, DEFAULT_EVENT_BATCH_LIMIT, EV_BUTTON,
    EV_FOCUS, EV_KEY, EV_MOTION, EV_RESIZE, FIRST_PROOF_AGENT_CAPS, FrameEncoding,
    GuestSessionState, HostFrame, HostFrameDecoder, MAX_PIXEL_PAYLOAD, MSG_HEARTBEAT_ACK,
    MSG_SESSION_STATE, MSG_WIN_FRAME, MSG_WIN_FRAME_V2, MSG_WIN_META, OutboundTxQueue,
    QueuedWinEvent, REQUEST_SHIFT, ResizeAckTracker, WIN_FRAME_HEADER_BYTES,
    WIN_FRAME_PREFIX_BYTES, WIN_FRAME_V2_HEADER_BYTES, WIN32_MOUSEEVENTF_HWHEEL,
    WIN32_MOUSEEVENTF_WHEEL, WinEventQueue, WindowContinuityProof, WindowMetaV2,
    append_bounded_log, downsample_bgra_box2x2, encode_changed_frame, encode_heartbeat_ack,
    encode_rle_bgra, encode_session_state, encode_win_frame, encode_win_frame_header,
    encode_win_frame_header_for_caps, encode_win_frame_v2, encode_win_frame_v2_header,
    encode_win_meta, fnv1a_64, hash_bgra_frame, is_modifier_evdev_key, map_motion_to_window_offset,
    parse_cli_args, select_wire_frame, should_refocus_before_key, translate_wheel_event,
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

    // A message of a newer CranOS does not hold up the next one.
    let mut unknown = Vec::new();
    unknown.extend_from_slice(&0x7FFFu16.to_le_bytes());
    unknown.extend_from_slice(&0u16.to_le_bytes());
    unknown.extend_from_slice(&3u32.to_le_bytes());
    unknown.extend_from_slice(&[1, 2, 3]);
    dec.push(&unknown);
    dec.push(&wm);
    assert_eq!(dec.pop().unwrap(), Some(HostFrame::Unknown));
    assert!(matches!(dec.pop().unwrap(), Some(HostFrame::WinMapped { host_id: 100, .. })));
    assert_eq!(dec.pop().unwrap(), None);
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
            service: false,
            log_path: None,
            mod_release_dwell_ms: 0,
        }
    );

    let parsed = parse_cli_args([
        "--addr",
        "10.77.0.1:48000",
        "--include-unmanaged",
        "--console",
        "--service",
        "--log=C:\\Temp\\agent.log",
        "--mod-release-dwell-ms=50",
    ]);
    assert_eq!(parsed.addr, "10.77.0.1:48000");
    assert!(parsed.include_unmanaged);
    assert!(parsed.attach_console);
    assert!(parsed.service);
    assert_eq!(parsed.log_path.as_deref(), Some("C:\\Temp\\agent.log"));
    assert_eq!(parsed.mod_release_dwell_ms, 50);

    let parsed_eq = parse_cli_args([
        "--addr=10.77.0.1:47702",
        "--log",
        "D:\\win-agent.log",
        "--mod-release-dwell-ms",
        "999",
    ]);
    assert_eq!(parsed_eq.addr, "10.77.0.1:47702");
    assert!(!parsed_eq.attach_console);
    assert_eq!(parsed_eq.log_path.as_deref(), Some("D:\\win-agent.log"));
    assert_eq!(parsed_eq.mod_release_dwell_ms, 250);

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

#[test]
fn win_event_queue_coalesces_shift_flaps_and_paces_modifier_transitions() {
    let key_ev = |win: u32, tok: u64, code: u32, down: bool| QueuedWinEvent {
        kind: EV_KEY,
        a: code,
        b: u32::from(down),
        local_win_id: win,
        host_token: tok,
        state_flags: 0,
    };

    // Simulate the full 108-event wire burst for "HELLO FROM CRANOS WIN11 AGENT!" where each
    // shifted character arrives wrapped in individual Shift(42) down/up events.
    let mut q = WinEventQueue::new();
    let mut push_text = |text: &str| {
        for ch in text.chars() {
            let (code, shifted) = match ch {
                'H' => (35, true),
                'E' => (18, true),
                'L' => (38, true),
                'O' => (24, true),
                'F' => (33, true),
                'R' => (19, true),
                'M' => (50, true),
                'C' => (46, true),
                'A' => (30, true),
                'N' => (49, true),
                'S' => (31, true),
                'W' => (17, true),
                'I' => (23, true),
                'G' => (34, true),
                'T' => (20, true),
                '!' => (2, true),
                '1' => (2, false),
                ' ' => (57, false),
                _ => panic!("unexpected char {ch}"),
            };
            if shifted {
                q.push(key_ev(1, 77, 42, true));
            }
            q.push(key_ev(1, 77, code, true));
            q.push(key_ev(1, 77, code, false));
            if shifted {
                q.push(key_ev(1, 77, 42, false));
            }
        }
    };
    push_text("HELLO FROM CRANOS WIN11 AGENT!");

    // Collect every tick batch and replay a strict synchronous keyboard state machine.
    let mut batches = Vec::new();
    while !q.is_empty() {
        let b = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
        assert!(!b.is_empty());
        batches.push(b);
    }

    // Every single shifted run (HELLO, FROM, CRANOS, WIN, AGENT!) holds Shift cleanly across the
    // whole word (5 Shift downs total instead of 24 rapid flaps!), and NO batch ever injects a
    // modifier transition after non-modifier keys in the same tick.
    let mut shift_down = false;
    let mut shift_presses = 0usize;
    let mut reconstructed = String::new();
    for batch in &batches {
        let mut saw_non_mod = false;
        for ev in batch {
            assert_eq!(ev.kind, EV_KEY);
            if is_modifier_evdev_key(ev.a) {
                assert!(
                    !saw_non_mod,
                    "modifier transition raced after non-modifier key in same tick: {batch:?}"
                );
                if ev.a == 42 {
                    shift_down = ev.b != 0;
                    if shift_down {
                        shift_presses += 1;
                    }
                }
            } else {
                saw_non_mod = true;
                if ev.b != 0 {
                    let ch = match (ev.a, shift_down) {
                        (35, true) => 'H',
                        (18, true) => 'E',
                        (38, true) => 'L',
                        (24, true) => 'O',
                        (33, true) => 'F',
                        (19, true) => 'R',
                        (50, true) => 'M',
                        (46, true) => 'C',
                        (30, true) => 'A',
                        (49, true) => 'N',
                        (31, true) => 'S',
                        (17, true) => 'W',
                        (23, true) => 'I',
                        (34, true) => 'G',
                        (20, true) => 'T',
                        (2, true) => '!',
                        (2, false) => '1',
                        (57, false) => ' ',
                        other => panic!("unexpected key/shift state: {other:?}"),
                    };
                    reconstructed.push(ch);
                }
            }
        }
    }
    assert_eq!(reconstructed, "HELLO FROM CRANOS WIN11 AGENT!");
    assert!(!shift_down, "Shift must end cleanly released");
    assert_eq!(shift_presses, 5);

    // Ctrl+N chord: Ctrl DOWN + N DOWN + N UP in tick 1, Ctrl UP in tick 2.
    q.push(key_ev(1, 77, 29, true));
    q.push(key_ev(1, 77, 49, true));
    q.push(key_ev(1, 77, 49, false));
    q.push(key_ev(1, 77, 29, false));
    let t1 = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    let t2 = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(t1.len(), 3);
    assert_eq!(t2.len(), 1);
    assert_eq!((t2[0].a, t2[0].b), (29, 0));

    // Never coalesce across different windows, never reorder pointer/focus events past keys,
    // and purge cleanly when a window unmaps.
    q.push(QueuedWinEvent {
        kind: EV_MOTION,
        a: 10,
        b: 20,
        local_win_id: 1,
        host_token: 77,
        state_flags: 0,
    });
    q.push(QueuedWinEvent {
        kind: EV_MOTION,
        a: 15,
        b: 25,
        local_win_id: 1,
        host_token: 77,
        state_flags: 0,
    });
    q.push(QueuedWinEvent {
        kind: EV_BUTTON,
        a: 1,
        b: 1,
        local_win_id: 1,
        host_token: 77,
        state_flags: 0,
    });
    q.push(key_ev(1, 77, 42, false));
    q.push(key_ev(2, 88, 42, true));
    q.push(QueuedWinEvent {
        kind: EV_FOCUS,
        a: 1,
        b: 0,
        local_win_id: 2,
        host_token: 88,
        state_flags: 0,
    });
    let b_mouse = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(b_mouse.len(), 2); // coalesced motion + button before first key
    assert_eq!((b_mouse[0].kind, b_mouse[0].a, b_mouse[0].b), (EV_MOTION, 15, 25));
    assert_eq!(b_mouse[1].kind, EV_BUTTON);
    let b_w1 = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(b_w1.len(), 1);
    assert_eq!((b_w1[0].local_win_id, b_w1[0].a, b_w1[0].b), (1, 42, 0));
    // Removing window 2 returns no modifier release since its Shift was a key-down,
    // while removing a window with pending Shift-up + Ctrl-up returns both deduplicated.
    assert!(q.take_window_modifier_releases(2).is_empty());
    assert!(q.is_empty());

    q.push(key_ev(3, 99, 42, false));
    q.push(key_ev(3, 99, 29, false));
    q.push(key_ev(3, 99, 42, false));
    q.push(key_ev(4, 100, 56, false));
    assert_eq!(q.take_window_modifier_releases(3), vec![42, 29]);
    assert_eq!(q.take_all_modifier_releases(), vec![56]);
    assert!(q.is_empty());

    // Mid-burst disconnect/unmap after Shift DOWN was *actually dispatched* (before Shift UP):
    // must still release Shift, whereas a failed Shift UP must KEEP the held bit until cleanup!
    q.push(key_ev(5, 101, 42, true));
    q.push(key_ev(5, 101, 35, true));
    for ev in q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT) {
        q.record_modifier_dispatch(ev.local_win_id, ev.a, ev.b != 0, true);
    }
    assert_eq!(q.take_window_modifier_releases(5), vec![42]);

    // Rejected Shift UP (SendInput failed -> succeeded=false) MUST preserve held Shift bit so a
    // subsequent disconnect or session lock still emits Shift UP!
    q.push(key_ev(6, 102, 42, true));
    q.push(key_ev(6, 102, 35, true));
    q.push(key_ev(6, 102, 35, false));
    q.push(key_ev(6, 102, 42, false));
    for ev in q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT) {
        q.record_modifier_dispatch(ev.local_win_id, ev.a, ev.b != 0, true);
    }
    // Tick 2 pops Shift UP; simulate SendInput failure (`succeeded = false`):
    let rel_batch = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(rel_batch.len(), 1);
    assert_eq!((rel_batch[0].a, rel_batch[0].b), (42, 0));
    q.record_modifier_dispatch(rel_batch[0].local_win_id, rel_batch[0].a, false, false);
    assert_eq!(q.take_all_modifier_releases(), vec![42]);

    // Undispatched queued Shift DOWN + Shift UP discarded on session lock does NOT emit spurious
    // releases, while an already-dispatched Shift DOWN + queued burst releases Shift and discards
    // all remaining queued events cleanly.
    q.push(key_ev(7, 103, 42, true));
    q.push(key_ev(7, 103, 35, true));
    q.push(key_ev(7, 103, 35, false));
    q.push(key_ev(7, 103, 42, false));
    assert!(q.take_all_modifier_releases().is_empty());
    assert!(q.is_empty());

    q.push(key_ev(8, 104, 29, true));
    q.push(key_ev(8, 104, 49, true));
    q.push(key_ev(8, 104, 49, false));
    q.push(key_ev(8, 104, 29, false));
    for ev in q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT) {
        q.record_modifier_dispatch(ev.local_win_id, ev.a, ev.b != 0, true);
    }
    assert!(!q.is_empty()); // Ctrl UP still queued when session locks
    assert_eq!(q.take_all_modifier_releases(), vec![29]);
    assert!(q.is_empty());
}

struct ChunkedWriter {
    chunk_limit: usize,
    would_block_after: usize,
    writes_this_burst: usize,
    out: Vec<u8>,
}

impl ChunkedWriter {
    fn new(chunk_limit: usize, would_block_after: usize) -> Self {
        Self {
            chunk_limit: chunk_limit.max(1),
            would_block_after,
            writes_this_burst: 0,
            out: Vec::new(),
        }
    }

    fn reset_burst(&mut self) {
        self.writes_this_burst = 0;
    }
}

impl Write for ChunkedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.writes_this_burst >= self.would_block_after {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        self.writes_this_burst += 1;
        let n = buf.len().min(self.chunk_limit);
        self.out.extend_from_slice(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn parse_agent_wire_frames(bytes: &[u8]) -> Vec<(u16, Vec<u8>)> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        assert!(off + 8 <= bytes.len(), "truncated wire header at {off}");
        let msg_type = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let len = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        off += 8;
        assert!(off + len <= bytes.len(), "truncated wire payload at {off}");
        out.push((msg_type, bytes[off..off + len].to_vec()));
        off += len;
    }
    out
}

#[test]
fn capture_pool_latest_only_bounds_memory_preserves_siblings_and_cleans_on_remove_and_clear() {
    // 1. Single worker pool makes ordering deterministic: submit window A twice before draining,
    //    interleaved with sibling window B — A's stale frame must be superseded in place while
    //    preserving A -> B FIFO order and keeping total pending entries bounded to 1 per window.
    let pool: CapturePool<u64, u32> = CapturePool::new(1);
    let win_a = 0xA001u64;
    let win_b = 0xB002u64;

    assert!(pool.try_submit(win_a, 1, || Some(10)));
    while pool.is_in_flight(win_a) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(pool.try_submit(win_b, 1, || Some(20)));
    while pool.is_in_flight(win_b) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(pool.try_submit(win_a, 2, || Some(11)));
    while pool.is_in_flight(win_a) {
        std::thread::sleep(Duration::from_millis(1));
    }

    // Draining returns exactly one frame per window (A updated in place to seq=2/val=11, then B).
    assert_eq!(pool.drain_completed(), vec![(win_a, 2, 11), (win_b, 1, 20)]);

    // 2. Unmap (`remove_key`) drops both queued unstarted work and unconsumed completed frames
    //    for the removed window without touching sibling windows or leaking `in_flight`.
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let started = Arc::new((Mutex::new(false), Condvar::new()));
    let g_c = Arc::clone(&gate);
    let s_c = Arc::clone(&started);
    let win_c = 0xC003u64;
    assert!(pool.try_submit(win_a, 3, || Some(12)));
    while pool.is_in_flight(win_a) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(pool.try_submit(win_b, 2, move || {
        {
            let (l, cv) = &*s_c;
            *l.lock().unwrap() = true;
            cv.notify_all();
        }
        let (l, cv) = &*g_c;
        let mut go = l.lock().unwrap();
        while !*go {
            go = cv.wait(go).unwrap();
        }
        Some(21)
    }));
    {
        let (l, cv) = &*started;
        let mut st = l.lock().unwrap();
        while !*st {
            st = cv.wait(st).unwrap();
        }
    }
    // Queue win_c behind blocked win_b, then unmap win_a (completed) and win_c (pending):
    assert!(pool.try_submit(win_c, 1, || Some(30)));
    assert!(pool.is_in_flight(win_c));
    pool.remove_key(win_a);
    pool.remove_key(win_c);
    assert!(!pool.is_in_flight(win_c), "queued removed key must not leak in_flight");
    assert!(pool.is_in_flight(win_b), "executing sibling remains tracked");

    // 3. Session lock / disconnect (`clear_completed`) clears queued pending & completed frames
    //    while letting an executing worker finish cleanly so callers can drop it by epoch.
    assert!(pool.try_submit(win_c, 2, || Some(31)));
    pool.clear_completed();
    assert!(!pool.is_in_flight(win_c));
    assert!(pool.drain_completed().is_empty());

    // Release blocked worker (win_b) and verify it finishes cleanly without deadlock.
    {
        let (l, cv) = &*gate;
        *l.lock().unwrap() = true;
        cv.notify_all();
    }
    while pool.is_in_flight(win_b) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(pool.drain_completed(), vec![(win_b, 2, 21)]);
    pool.shutdown();
}

#[test]
fn outbound_tx_queue_streams_zero_copy_prioritizes_control_and_handles_lock_unmap_and_cap() {
    // 1. Exact byte-for-byte parity between `encode_win_frame_header` + payload via OutboundTxQueue
    //    and `encode_win_frame`, even under 13-byte partial TCP writes and WouldBlock pauses.
    let payload_a1 = vec![0xAAu8; 64];
    let hdr_a1 = encode_win_frame_header(1, 0x1111, 1, 16, 16, FrameEncoding::RleBgra, payload_a1.len());
    let expected_a1 = encode_win_frame(1, 0x1111, 1, 16, 16, FrameEncoding::RleBgra, &payload_a1);
    assert_eq!(&expected_a1[..WIN_FRAME_HEADER_BYTES], &hdr_a1);

    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, hdr_a1, payload_a1.clone()));
    let mut w = ChunkedWriter::new(13, 2);
    while !q.is_empty() {
        w.reset_burst();
        q.flush_nonblocking(&mut w, 1024).unwrap();
    }
    assert_eq!(w.out, expected_a1);
    assert_eq!(q.queued_frame_bytes(), 0);

    // 2. Latest-only per window preserves sibling FIFO fairness and bounds stale frame memory.
    let mut q = OutboundTxQueue::new();
    let hdr_w1_old = encode_win_frame_header(1, 0x10, 1, 16, 16, FrameEncoding::RleBgra, 30);
    let hdr_w2 = encode_win_frame_header(2, 0x20, 1, 16, 16, FrameEncoding::RleBgra, 40);
    let hdr_w1_new = encode_win_frame_header(1, 0x10, 2, 16, 16, FrameEncoding::RleBgra, 20);
    assert!(q.enqueue_win_frame(1, hdr_w1_old, vec![1u8; 30]));
    assert!(q.enqueue_win_frame(2, hdr_w2, vec![2u8; 40]));
    assert!(q.enqueue_win_frame(1, hdr_w1_new, vec![9u8; 20]));
    // Only 2 frames queued (W1 replaced in place ahead of W2; stale W1 frame dropped).
    assert_eq!(q.queued_frame_bytes(), (WIN_FRAME_HEADER_BYTES + 20) + (WIN_FRAME_HEADER_BYTES + 40));

    let mut w = ChunkedWriter::new(1024, 16);
    q.flush_nonblocking(&mut w, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&w.out);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, MSG_WIN_FRAME);
    assert_eq!(u32::from_le_bytes(parsed[0].1[0..4].try_into().unwrap()), 1);
    assert_eq!(u64::from_le_bytes(parsed[0].1[16..24].try_into().unwrap()), 2); // commit_seq 2!
    assert_eq!(parsed[1].0, MSG_WIN_FRAME);
    assert_eq!(u32::from_le_bytes(parsed[1].1[0..4].try_into().unwrap()), 2);

    // 3. Global byte cap rejects oversized additions cleanly without evicting or corrupting
    //    existing queued frames, so caller retains old `last_frame_hash` and retries on idle.
    let cap = 2 * (WIN_FRAME_HEADER_BYTES + 32);
    let mut q = OutboundTxQueue::with_max_frame_bytes(cap);
    let h1 = encode_win_frame_header(1, 1, 1, 8, 8, FrameEncoding::RawBgra, 32);
    let h2 = encode_win_frame_header(2, 2, 1, 8, 8, FrameEncoding::RawBgra, 32);
    let h3 = encode_win_frame_header(3, 3, 1, 8, 8, FrameEncoding::RawBgra, 32);
    assert!(q.enqueue_win_frame(1, h1, vec![1; 32]));
    assert!(q.enqueue_win_frame(2, h2, vec![2; 32]));
    assert!(!q.enqueue_win_frame(3, h3, vec![3; 32]));
    assert_eq!(q.queued_frame_bytes(), cap);
    // Once W1 flushes, W3 is accepted and delivered cleanly (preserving last changed frame).
    let mut w = ChunkedWriter::new(WIN_FRAME_HEADER_BYTES + 32, 1);
    q.flush_nonblocking(&mut w, WIN_FRAME_HEADER_BYTES + 32).unwrap();
    assert!(q.enqueue_win_frame(3, h3, vec![3; 32]));
    w.reset_burst();
    w.would_block_after = 16;
    q.flush_nonblocking(&mut w, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&w.out);
    assert_eq!(parsed.len(), 3);
    assert_eq!(u32::from_le_bytes(parsed[2].1[0..4].try_into().unwrap()), 3);

    // 4. Unmap during a pending + in-flight frame: already-started in-flight frame finishes intact,
    //    unsent queued frame for unmapped window is dropped, sibling frame stays queued, and
    //    `META_OP_UNMAP` control frame takes priority ahead of sibling pixel frames!
    let mut q = OutboundTxQueue::new();
    let h1 = encode_win_frame_header(1, 1, 1, 8, 8, FrameEncoding::RawBgra, 40);
    let h2 = encode_win_frame_header(2, 2, 1, 8, 8, FrameEncoding::RawBgra, 40);
    let h3 = encode_win_frame_header(3, 3, 1, 8, 8, FrameEncoding::RawBgra, 40);
    assert!(q.enqueue_win_frame(1, h1, vec![1; 40]));
    assert!(q.enqueue_win_frame(2, h2, vec![2; 40]));
    assert!(q.enqueue_win_frame(3, h3, vec![3; 40]));
    let mut w = ChunkedWriter::new(20, 1);
    // Start streaming W1 (only first 20 bytes written; W1 is now in_flight, W2 & W3 queued).
    assert_eq!(q.flush_nonblocking(&mut w, 1024).unwrap(), 20);
    // Unmap W2 while W1 is mid-flight and W2/W3 are queued:
    assert_eq!(q.drop_window_frames(2), 1);
    assert!(!q.has_queued_frame_for(2));
    assert!(q.has_queued_frame_for(3));
    let unmap_meta = WindowMetaV2 {
        op: 3, // META_OP_UNMAP
        local_win_id: 2,
        parent_local_id: 0,
        launch_id: 1,
        kind: 0,
        modal_scope: 0,
        flags: 0,
        host_token: 2,
        title: [0u8; 64],
        app_id: [0u8; 48],
    };
    q.push_control(encode_win_meta(&unmap_meta, WindowContinuityProof::default()));
    w.would_block_after = 64;
    w.reset_burst();
    q.flush_nonblocking(&mut w, 16384).unwrap();
    let parsed = parse_agent_wire_frames(&w.out);
    assert_eq!(parsed.len(), 3);
    // Frame 0: intact W1 (finished wire boundary cleanly); Frame 1: UNMAP control; Frame 2: W3!
    assert_eq!(parsed[0].0, MSG_WIN_FRAME);
    assert_eq!(u32::from_le_bytes(parsed[0].1[0..4].try_into().unwrap()), 1);
    assert_eq!(parsed[1].0, MSG_WIN_META);
    assert_eq!(parsed[2].0, MSG_WIN_FRAME);
    assert_eq!(u32::from_le_bytes(parsed[2].1[0..4].try_into().unwrap()), 3);

    // 5. Session lock during pending + in-flight frames: already-started in-flight finishes its
    //    frame boundary, ALL queued unsent pixel frames are dropped immediately, and
    //    `SessionState(Locked)` goes out next with zero trailing pixel frames!
    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, h1, vec![1; 40]));
    assert!(q.enqueue_win_frame(2, h2, vec![2; 40]));
    let mut w = ChunkedWriter::new(15, 1);
    assert_eq!(q.flush_nonblocking(&mut w, 1024).unwrap(), 15);
    assert_eq!(q.clear_frames(), 1);
    assert_eq!(q.queued_frame_bytes(), 0);
    q.push_control(encode_session_state(GuestSessionState::Locked, 1, 99));
    w.would_block_after = 64;
    w.reset_burst();
    q.flush_nonblocking(&mut w, 16384).unwrap();
    let parsed = parse_agent_wire_frames(&w.out);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, MSG_WIN_FRAME); // already-started W1 completed cleanly
    assert_eq!(parsed[1].0, MSG_SESSION_STATE); // Locked arrived next; W2 dropped!

    // 6. Disconnect mid-frame propagates WriteZero/BrokenPipe cleanly, leaving caller to bump
    //    `capture_epoch`, clear CapturePool, and drop the dead connection's OutboundTxQueue.
    struct ClosingWriter {
        remaining: usize,
    }
    impl Write for ClosingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Ok(0); // peer closed
            }
            let n = buf.len().min(self.remaining);
            self.remaining -= n;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, h1, vec![1; 40]));
    assert!(q.enqueue_win_frame(2, h2, vec![2; 40]));
    let mut cw = ClosingWriter { remaining: 24 };
    let err = q.flush_nonblocking(&mut cw, 4096).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WriteZero);
}

#[test]
fn outbound_tx_queue_zero_progress_would_block_keeps_unsent_frame_cancelable_and_capped() {
    let frame_sz = WIN_FRAME_HEADER_BYTES + 40;
    let h1_v1 = encode_win_frame_header(1, 0x10, 1, 8, 8, FrameEncoding::RawBgra, 40);
    let h1_v2 = encode_win_frame_header(1, 0x10, 2, 8, 8, FrameEncoding::RawBgra, 40);
    let h2 = encode_win_frame_header(2, 0x20, 1, 8, 8, FrameEncoding::RawBgra, 40);

    // 1. First write immediately returns WouldBlock (0 bytes written): W1 must stay in `frames`
    //    with its byte accounting intact, still count against the cap, allow in-place replacement,
    //    and let a newly pushed control frame jump ahead of it!
    let mut q = OutboundTxQueue::with_max_frame_bytes(frame_sz);
    assert!(q.enqueue_win_frame(1, h1_v1, vec![1u8; 40]));
    let mut blocked = ChunkedWriter::new(64, 0); // blocks on the very first write call
    assert_eq!(q.flush_nonblocking(&mut blocked, 4096).unwrap(), 0);
    assert!(blocked.out.is_empty());
    assert!(q.has_queued_frame_for(1));
    assert_eq!(q.queued_frame_bytes(), frame_sz);
    // Cap still enforced (W1 did not escape byte accounting on WouldBlock):
    assert!(!q.enqueue_win_frame(2, h2, vec![2u8; 40]));
    // In-place replacement of W1 still works (v1 -> v2, commit_seq 2):
    assert!(q.enqueue_win_frame(1, h1_v2, vec![9u8; 40]));
    // Newly pushed control frame jumps strictly AHEAD of wholly-unsent W1:
    q.push_control(encode_session_state(GuestSessionState::DesktopReadyUnlocked, 1, 7));
    blocked.would_block_after = 64;
    q.flush_nonblocking(&mut blocked, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&blocked.out);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, MSG_SESSION_STATE);
    assert_eq!(parsed[1].0, MSG_WIN_FRAME);
    assert_eq!(u64::from_le_bytes(parsed[1].1[16..24].try_into().unwrap()), 2);

    // 2. Unmap after immediate zero-progress WouldBlock drops the wholly-unsent frame cleanly.
    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, h1_v1, vec![1u8; 40]));
    assert!(q.enqueue_win_frame(2, h2, vec![2u8; 40]));
    let mut blocked = ChunkedWriter::new(64, 0);
    assert_eq!(q.flush_nonblocking(&mut blocked, 4096).unwrap(), 0);
    assert_eq!(q.drop_window_frames(1), 1);
    assert!(!q.has_queued_frame_for(1));
    assert_eq!(q.queued_frame_bytes(), frame_sz);
    blocked.would_block_after = 64;
    q.flush_nonblocking(&mut blocked, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&blocked.out);
    assert_eq!(parsed.len(), 1);
    assert_eq!(u32::from_le_bytes(parsed[0].1[0..4].try_into().unwrap()), 2);

    // 3. Session lock after immediate zero-progress WouldBlock drops ALL unsent frames cleanly.
    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, h1_v1, vec![1u8; 40]));
    let mut blocked = ChunkedWriter::new(64, 0);
    assert_eq!(q.flush_nonblocking(&mut blocked, 4096).unwrap(), 0);
    assert_eq!(q.clear_frames(), 1);
    assert_eq!(q.queued_frame_bytes(), 0);
    q.push_control(encode_session_state(GuestSessionState::Locked, 1, 7));
    blocked.would_block_after = 64;
    q.flush_nonblocking(&mut blocked, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&blocked.out);
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].0, MSG_SESSION_STATE);

    // 4. Contrast: once even 1 byte is accepted on the wire, that frame IS in_flight and MUST
    //    finish intact even if clear_frames() and Locked control arrive immediately afterwards.
    let mut q = OutboundTxQueue::new();
    assert!(q.enqueue_win_frame(1, h1_v1, vec![1u8; 40]));
    assert!(q.enqueue_win_frame(2, h2, vec![2u8; 40]));
    let mut one_byte = ChunkedWriter::new(1, 1);
    assert_eq!(q.flush_nonblocking(&mut one_byte, 4096).unwrap(), 1);
    assert_eq!(q.clear_frames(), 1); // drops W2 only; W1 has 1 byte already on wire
    q.push_control(encode_session_state(GuestSessionState::Locked, 1, 7));
    one_byte.chunk_limit = 1024;
    one_byte.would_block_after = 64;
    one_byte.reset_burst();
    q.flush_nonblocking(&mut one_byte, 4096).unwrap();
    let parsed = parse_agent_wire_frames(&one_byte.out);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, MSG_WIN_FRAME);
    assert_eq!(u32::from_le_bytes(parsed[0].1[0..4].try_into().unwrap()), 1);
    assert_eq!(parsed[1].0, MSG_SESSION_STATE);
}

#[test]
fn modifier_release_dwell_is_anchored_to_last_dispatch_flushes_on_target_change_and_clears_on_coalesce() {
    let key_ev = |win: u32, tok: u64, code: u32, down: bool| QueuedWinEvent {
        kind: EV_KEY,
        a: code,
        b: u32::from(down),
        local_win_id: win,
        host_token: tok,
        state_flags: 0,
    };
    let dispatch_ok = |q: &mut WinEventQueue, batch: &[QueuedWinEvent], completed_at: Instant| {
        for ev in batch {
            if ev.kind == EV_KEY {
                q.record_key_dispatch_at(
                    ev.local_win_id,
                    ev.host_token,
                    ev.a,
                    ev.b != 0,
                    true,
                    completed_at,
                );
            }
        }
    };
    let dwell = Duration::from_millis(50);
    let t0 = Instant::now();

    // 1. Deadline is anchored strictly to the actual post-SendInput completion timestamp (+45ms),
    //    NOT batch dequeue time (t0). Repeated polls at +50ms and +94ms MUST NOT release Shift UP
    //    or extend the deadline; Shift UP + queued Shift-free 'b' release at +95ms (45ms + 50ms).
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));  // Shift DOWN
    q.push(key_ev(1, 10, 30, true));  // A DOWN
    q.push(key_ev(1, 10, 30, false)); // A UP
    q.push(key_ev(1, 10, 42, false)); // Shift UP
    q.push(key_ev(1, 10, 48, true));  // b DOWN (unshifted!)
    q.push(key_ev(1, 10, 48, false)); // b UP

    let b0 = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    assert_eq!(b0.len(), 3); // Shift DOWN, A DOWN, A UP
    // Simulate SendInput finishing A UP at t0 + 45ms:
    q.record_key_dispatch_at(1, 10, 42, true, true, t0 + Duration::from_millis(5));
    q.record_key_dispatch_at(1, 10, 30, true, true, t0 + Duration::from_millis(20));
    q.record_key_dispatch_at(1, 10, 30, false, true, t0 + Duration::from_millis(45));
    for dt in [50u64, 70, 94] {
        assert!(
            q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(dt), dwell)
                .is_empty(),
            "poll at +{dt}ms must hold Shift UP until +95ms and keep 'b' strictly behind it"
        );
    }
    let b1 = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(95), dwell);
    assert_eq!(
        b1.iter().map(|e| (e.a, e.b)).collect::<Vec<_>>(),
        vec![(42, 0), (48, 1), (48, 0)]
    );
    assert!(q.is_empty());

    // 2. A skipped (token-mismatched/unmapped) or failed SendInput key MUST NOT arm or extend
    //    the modifier-release delay.
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    assert_eq!(q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell).len(), 3);
    // Simulate failed SendInput for both A DOWN and A UP at t0 + 45ms:
    q.record_key_dispatch_at(1, 10, 30, true, false, t0 + Duration::from_millis(20));
    q.record_key_dispatch_at(1, 10, 30, false, false, t0 + Duration::from_millis(45));
    let b_failed = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(46), dwell);
    assert_eq!(b_failed.len(), 1);
    assert_eq!((b_failed[0].a, b_failed[0].b), (42, 0));

    // Skipped batch (no record_key_dispatch_at called at all) also creates zero delay:
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    assert_eq!(q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell).len(), 3);
    let b_skipped = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(5), dwell);
    assert_eq!(b_skipped.len(), 1);
    assert_eq!((b_skipped[0].a, b_skipped[0].b), (42, 0));

    // A failed trailing key-up must NOT extend an earlier successful key-down's anchor:
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    assert_eq!(q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell).len(), 3);
    q.record_key_dispatch_at(1, 10, 30, true, true, t0 + Duration::from_millis(10));
    q.record_key_dispatch_at(1, 10, 30, false, false, t0 + Duration::from_millis(45));
    assert!(q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(59), dwell).is_empty());
    let b_partial = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(60), dwell);
    assert_eq!(b_partial.len(), 1);
    assert_eq!((b_partial[0].a, b_partial[0].b), (42, 0));

    // 3. A Shift UP arriving AFTER the deadline (t0 + 80ms after t0 completion) dispatches
    //    immediately with zero wait.
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    let b = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    assert_eq!(b.len(), 3);
    dispatch_ok(&mut q, &b, t0);
    q.push(key_ev(1, 10, 42, false));
    let b_late = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(80), dwell);
    assert_eq!(b_late.len(), 1);
    assert_eq!((b_late[0].a, b_late[0].b), (42, 0));

    // 4. Coalescing [Shift UP, Shift DOWN] during dwell leaves ZERO stale delay: next shifted key
    //    dispatches immediately at t0 + 10ms.
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    let b = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    assert_eq!(b.len(), 3);
    dispatch_ok(&mut q, &b, t0);
    assert!(q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(5), dwell).is_empty());
    // Coalesce Shift UP with new Shift DOWN + B tap:
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 48, true));
    q.push(key_ev(1, 10, 48, false));
    let b_coal = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(10), dwell);
    assert_eq!(
        b_coal.iter().map(|e| (e.a, e.b)).collect::<Vec<_>>(),
        vec![(48, 1), (48, 0)]
    );

    // 5. Sibling click (EV_BUTTON) or focus change arriving behind a deferred Shift UP MUST flush
    //    Shift UP immediately BEFORE the click so held Shift never leaks to the sibling window!
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    let b = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    assert_eq!(b.len(), 3);
    dispatch_ok(&mut q, &b, t0);
    q.push(QueuedWinEvent {
        kind: EV_BUTTON,
        a: 1,
        b: 1,
        local_win_id: 2,
        host_token: 20,
        state_flags: 0,
    });
    let flush = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(8), dwell);
    assert_eq!(flush.len(), 1);
    assert_eq!((flush[0].kind, flush[0].local_win_id, flush[0].a, flush[0].b), (EV_KEY, 1, 42, 0));
    let click = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(12), dwell);
    assert_eq!(click.len(), 1);
    assert_eq!((click[0].kind, click[0].local_win_id, click[0].a, click[0].b), (EV_BUTTON, 2, 1, 1));

    // 6. Sibling key arriving behind a deferred Shift UP also flushes Shift UP immediately!
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    let b = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    assert_eq!(b.len(), 3);
    dispatch_ok(&mut q, &b, t0);
    q.push(key_ev(2, 20, 48, true));
    let flush2 = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(8), dwell);
    assert_eq!(flush2.len(), 1);
    assert_eq!((flush2[0].local_win_id, flush2[0].a, flush2[0].b), (1, 42, 0));
    let sib_key = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0 + Duration::from_millis(12), dwell);
    assert_eq!(sib_key.len(), 1);
    assert_eq!((sib_key[0].local_win_id, sib_key[0].a, sib_key[0].b), (2, 48, 1));

    // 7. Immediate unmap / lock cleanup mid-dwell clears the deadline cleanly.
    let mut q = WinEventQueue::new();
    q.push(key_ev(1, 10, 42, true));
    q.push(key_ev(1, 10, 30, true));
    q.push(key_ev(1, 10, 30, false));
    q.push(key_ev(1, 10, 42, false));
    let b = q.pop_tick_batch_at(DEFAULT_EVENT_BATCH_LIMIT, t0, dwell);
    dispatch_ok(&mut q, &b, t0);
    assert_eq!(q.take_all_modifier_releases(), vec![42]);
    assert!(q.is_empty());
}

#[test]
fn fast_pixel_hash_detects_single_byte_changes_equal_area_resizes_and_rle_early_bailout() {
    let mut buf = vec![0x20u8; 64 * 16 * 4 + 3];
    let h0 = hash_bgra_frame(64, 16, &buf);
    buf[0] ^= 1;
    assert_ne!(hash_bgra_frame(64, 16, &buf), h0);
    buf[0] ^= 1;
    let mid = buf.len() / 2;
    buf[mid] ^= 0x80;
    assert_ne!(hash_bgra_frame(64, 16, &buf), h0);
    buf[mid] ^= 0x80;
    *buf.last_mut().unwrap() ^= 1;
    assert_ne!(hash_bgra_frame(64, 16, &buf), h0);
    *buf.last_mut().unwrap() ^= 1;
    assert_eq!(hash_bgra_frame(64, 16, &buf), h0);
    assert_ne!(hash_bgra_frame(64, 16, &buf[..buf.len() - 1]), h0);

    // Equal-area resize with identical solid BGRA bytes (2x4 -> 4x2) MUST NOT be skipped by
    // either `hash_bgra_frame` or `encode_changed_frame`!
    let solid_8px = [0x33u8, 0x44, 0x55, 0xFF].repeat(8);
    assert_ne!(
        hash_bgra_frame(2, 4, &solid_8px),
        hash_bgra_frame(4, 2, &solid_8px)
    );
    let f_2x4 = encode_changed_frame(2, 4, &solid_8px, None).expect("initial 2x4 frame");
    assert_eq!((f_2x4.raw_width, f_2x4.raw_height, f_2x4.wire_width, f_2x4.wire_height), (2, 4, 2, 4));
    // Unchanged 2x4 skips with None:
    assert_eq!(encode_changed_frame(2, 4, &solid_8px, Some(f_2x4.signature())), None);
    // Equal-area 4x2 with IDENTICAL bytes produces a new frame with updated signature:
    let f_4x2 = encode_changed_frame(4, 2, &solid_8px, Some(f_2x4.signature()))
        .expect("equal-area 4x2 resize must emit new frame");
    assert_eq!((f_4x2.raw_width, f_4x2.raw_height, f_4x2.wire_width, f_4x2.wire_height), (4, 2, 4, 2));
    assert_ne!(f_4x2.signature(), f_2x4.signature());
    // Unchanged 4x2 skips cleanly:
    assert_eq!(encode_changed_frame(4, 2, &solid_8px, Some(f_4x2.signature())), None);

    // Compressible frame selects RleBgra identical to `encode_rle_bgra`.
    let solid = [0x11u8, 0x22, 0x33, 0xFF].repeat(64 * 32);
    let (w, h, enc, data) = select_wire_frame(64, 32, &solid).unwrap();
    assert_eq!((w, h, enc), (64, 32, FrameEncoding::RleBgra));
    assert_eq!(data, encode_rle_bgra(&solid));

    // Incompressible alternating frame triggers bounded early bailout and falls back to RawBgra.
    let mut noisy = Vec::with_capacity(64 * 32 * 4);
    for i in 0u32..(64 * 32) {
        noisy.extend_from_slice(&[(i & 0xFF) as u8, ((i * 7) & 0xFF) as u8, ((i * 13) & 0xFF) as u8, 0xFF]);
    }
    let (nw, nh, nenc, ndata) = select_wire_frame(64, 32, &noisy).unwrap();
    assert_eq!((nw, nh, nenc), (64, 32, FrameEncoding::RawBgra));
    assert_eq!(ndata, noisy);
}

#[test]
fn win_event_queue_preserves_state_flags_and_coalesces_resizes_across_events() {
    let mut q = WinEventQueue::new();
    q.push(QueuedWinEvent {
        kind: EV_RESIZE,
        a: 500,
        b: 400,
        local_win_id: 1,
        host_token: 10,
        state_flags: 1 | (5u64 << REQUEST_SHIFT),
    });
    q.push(QueuedWinEvent {
        kind: EV_FOCUS,
        a: 1,
        b: 0,
        local_win_id: 1,
        host_token: 10,
        state_flags: 1,
    });
    q.push(QueuedWinEvent {
        kind: EV_RESIZE,
        a: 700,
        b: 500,
        local_win_id: 2,
        host_token: 20,
        state_flags: 1 | (6u64 << REQUEST_SHIFT),
    });
    // Newer resize for window 1 replaces window 1's older resize across intervening events,
    // without disturbing window 2's resize.
    q.push(QueuedWinEvent {
        kind: EV_RESIZE,
        a: 640,
        b: 480,
        local_win_id: 1,
        host_token: 10,
        state_flags: 1 | (7u64 << REQUEST_SHIFT),
    });

    let batch = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].kind, EV_FOCUS);
    assert_eq!(
        (batch[1].kind, batch[1].local_win_id, batch[1].a, batch[1].b, batch[1].resize_request()),
        (EV_RESIZE, 2, 700, 500, 6)
    );
    assert_eq!(
        (batch[2].kind, batch[2].local_win_id, batch[2].a, batch[2].b, batch[2].resize_request()),
        (EV_RESIZE, 1, 640, 480, 7)
    );

    // Numberless focus-correction resize arriving behind an unpopped numbered resize keeps the
    // non-zero request number intact.
    q.push(QueuedWinEvent {
        kind: EV_RESIZE,
        a: 640,
        b: 480,
        local_win_id: 1,
        host_token: 10,
        state_flags: 1 | (9u64 << REQUEST_SHIFT),
    });
    q.push(QueuedWinEvent {
        kind: EV_RESIZE,
        a: 320,
        b: 260,
        local_win_id: 1,
        host_token: 10,
        state_flags: 1,
    });
    let batch2 = q.pop_tick_batch(DEFAULT_EVENT_BATCH_LIMIT);
    assert_eq!(batch2.len(), 1);
    assert_eq!((batch2[0].a, batch2[0].b, batch2[0].resize_request()), (320, 260, 9));
}

#[test]
fn resize_ack_tracker_isolates_inflight_captures_idle_siblings_and_tx_backpressure() {
    // 1. Header capability dispatch: new host gets 44-byte MSG_WIN_FRAME_V2 with request at 32..36;
    //    old host lacking CAP_FRAME_REQUEST gets legacy 40-byte MSG_WIN_FRAME.
    let v2_hdr = encode_win_frame_v2_header(1, 0xAA, 5, 16, 16, FrameEncoding::RleBgra, 11, 20);
    let v2_full = encode_win_frame_v2(1, 0xAA, 5, 16, 16, FrameEncoding::RleBgra, 11, &[7u8; 20]);
    assert_eq!(&v2_full[..WIN_FRAME_V2_HEADER_BYTES], &v2_hdr);
    let cap_v2 = encode_win_frame_header_for_caps(
        1,
        0xAA,
        5,
        16,
        16,
        FrameEncoding::RleBgra,
        11,
        FIRST_PROOF_AGENT_CAPS,
        20,
    );
    assert_eq!(cap_v2.as_slice(), &v2_hdr);
    let cap_v1 = encode_win_frame_header_for_caps(
        1,
        0xAA,
        5,
        16,
        16,
        FrameEncoding::RleBgra,
        11,
        FIRST_PROOF_AGENT_CAPS & !CAP_FRAME_REQUEST,
        20,
    );
    assert_eq!(cap_v1.len(), WIN_FRAME_HEADER_BYTES);
    assert_eq!(u16::from_le_bytes([cap_v1.as_slice()[0], cap_v1.as_slice()[1]]), MSG_WIN_FRAME);

    // 2. Older in-flight capture job started BEFORE EV_RESIZE #7 MUST keep request=0 and MUST NOT
    //    satisfy needs_ack(); once it finishes, post-resize capture forces ONE unchanged reply.
    let pool: CapturePool<u64, (u32, cranos_win_agent::proto::EncodedFrame)> = CapturePool::new(2);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let started = Arc::new((Mutex::new(false), Condvar::new()));
    let px_same = [0x44u8, 0x55, 0x66, 0xFF].repeat(16 * 16);
    let initial = encode_changed_frame(16, 16, &px_same, None).unwrap();
    let initial_sig = Some(initial.signature());
    let mut win1_tracker = ResizeAckTracker::new();
    let sib_sig = initial_sig;
    let sib_tracker = ResizeAckTracker::new();

    // Start pre-resize capture job J1 (snapshotting applied_request = 0) with slightly changed pixel.
    let mut px_pre = px_same.clone();
    px_pre[0] ^= 1;
    let j1_req = win1_tracker.applied_request();
    assert_eq!(j1_req, 0);
    let g_c = Arc::clone(&gate);
    let s_c = Arc::clone(&started);
    assert!(pool.try_submit(0x1001, 2, move || {
        {
            let (l, cv) = &*s_c;
            *l.lock().unwrap() = true;
            cv.notify_all();
        }
        let (l, cv) = &*g_c;
        let mut go = l.lock().unwrap();
        while !*go {
            go = cv.wait(go).unwrap();
        }
        encode_changed_frame(16, 16, &px_pre, initial_sig).map(|f| (j1_req, f))
    }));
    {
        let (l, cv) = &*started;
        let mut st = l.lock().unwrap();
        while !*st {
            st = cv.wait(st).unwrap();
        }
    }

    // While J1 is still running PrintWindow, EV_RESIZE #7 is applied!
    win1_tracker.record_applied_state_flags(7u64 << REQUEST_SHIFT);
    assert!(win1_tracker.needs_ack());
    assert!(!win1_tracker.should_force_send(0));
    assert!(win1_tracker.should_force_send(7));

    // Release J1 and drain it: carries old request=0 and leaves needs_ack() == true!
    {
        let (l, cv) = &*gate;
        *l.lock().unwrap() = true;
        cv.notify_all();
    }
    while pool.is_in_flight(0x1001) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let done1 = pool.drain_completed();
    assert_eq!(done1.len(), 1);
    let (_, _, (comp1_req, comp1_frame)) = done1.into_iter().next().unwrap();
    assert_eq!(comp1_req, 0);
    win1_tracker.record_enqueued(comp1_req);
    assert!(win1_tracker.needs_ack(), "older in-flight job must not ack newer resize #7");
    let win1_sig = Some(comp1_frame.signature());

    // Now post-resize capture J2 submits with prev_sig = None and snapshotted request = 7, even
    // though the dialog refused resize and stayed at identical pixels (`px_pre` == `win1_sig`)!
    let mut px_refused = px_same.clone();
    px_refused[0] ^= 1;
    let j2_req = win1_tracker.applied_request();
    assert_eq!(j2_req, 7);
    let j2_prev = if win1_tracker.needs_ack() { None } else { win1_sig };
    assert!(pool.try_submit(0x1001, 3, move || {
        encode_changed_frame(16, 16, &px_refused, j2_prev).map(|f| (j2_req, f))
    }));
    // Idle sibling window submits with its existing last_frame_sig and produces ZERO frames!
    let sib_prev = if sib_tracker.needs_ack() { None } else { sib_sig };
    let px_sib = px_same.clone();
    assert!(pool.try_submit(0x2002, 2, move || {
        encode_changed_frame(16, 16, &px_sib, sib_prev).map(|f| (0, f))
    }));
    while pool.is_in_flight(0x1001) || pool.is_in_flight(0x2002) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let done2 = pool.drain_completed();
    assert_eq!(done2.len(), 1, "idle sibling must produce zero frames");
    let (hwnd2, _, (comp2_req, comp2_frame)) = done2.into_iter().next().unwrap();
    assert_eq!((hwnd2, comp2_req), (0x1001, 7));
    assert_eq!(Some(comp2_frame.signature()), win1_sig, "refused resize had identical pixels");
    assert!(win1_tracker.should_force_send(comp2_req));

    // 3. TX cap backpressure rejection leaves needs_ack() == true until accepted.
    let mut tiny_tx = OutboundTxQueue::with_max_frame_bytes(10);
    let hdr2 = encode_win_frame_header_for_caps(
        1,
        0xAA,
        3,
        comp2_frame.wire_width,
        comp2_frame.wire_height,
        comp2_frame.encoding,
        comp2_req,
        FIRST_PROOF_AGENT_CAPS,
        comp2_frame.data.len(),
    );
    assert!(!tiny_tx.enqueue_win_frame(1, hdr2, comp2_frame.data.clone()));
    assert!(win1_tracker.needs_ack(), "TX cap rejection must keep needs_ack armed");

    // 4. 1 byte of TX backpressure on a preceding frame keeps forced reply queued; replacement
    //    changed frame MUST still carry request = 7 when inspected at receiver!
    let mut tx = OutboundTxQueue::new();
    tx.push_control(encode_heartbeat_ack(1234));
    let mut w = ChunkedWriter::new(1, 1);
    assert_eq!(tx.flush_nonblocking(&mut w, 4096).unwrap(), 1);
    assert!(tx.enqueue_win_frame(1, hdr2, comp2_frame.data));
    win1_tracker.record_enqueued(comp2_req);
    assert!(!win1_tracker.needs_ack());

    // Subsequent changed frame captured while applied_request is still 7 replaces queued forced
    // reply in place before its first byte leaves.
    let mut px_next = px_same;
    px_next[4] ^= 0xFF;
    let next_frame = encode_changed_frame(16, 16, &px_next, win1_sig).unwrap();
    let next_req = win1_tracker.applied_request();
    assert_eq!(next_req, 7);
    let hdr3 = encode_win_frame_header_for_caps(
        1,
        0xAA,
        4,
        next_frame.wire_width,
        next_frame.wire_height,
        next_frame.encoding,
        next_req,
        FIRST_PROOF_AGENT_CAPS,
        next_frame.data.len(),
    );
    assert!(tx.enqueue_win_frame(1, hdr3, next_frame.data));
    w.chunk_limit = 4096;
    w.would_block_after = 64;
    w.reset_burst();
    tx.flush_nonblocking(&mut w, 65536).unwrap();
    let parsed = parse_agent_wire_frames(&w.out);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, MSG_HEARTBEAT_ACK);
    assert_eq!(parsed[1].0, MSG_WIN_FRAME_V2);
    assert_eq!(u64::from_le_bytes(parsed[1].1[16..24].try_into().unwrap()), 4);
    assert_eq!(u32::from_le_bytes(parsed[1].1[32..36].try_into().unwrap()), 7);

    // 5. Session lock / reconnect reset clears both applied and acked so the host retiring open
    //    resizes on SessionState(Locked) and surviving WinMapped stays symmetric with the helper.
    win1_tracker.reset();
    assert!(!win1_tracker.needs_ack());
    assert_eq!(win1_tracker.applied_request(), 0);
    pool.shutdown();
}

#[test]
fn capture_pool_wake_callback_fires_on_frame_and_empty_completions() {
    use std::sync::{Arc, Condvar, Mutex};

    let state = Arc::new((Mutex::new(0usize), Condvar::new()));
    let wake_state = Arc::clone(&state);
    let pool: CapturePool<u64, u32> = CapturePool::with_wake(
        2,
        Some(Arc::new(move || {
            let (lock, cv) = &*wake_state;
            let mut n = lock.lock().unwrap();
            *n += 1;
            cv.notify_all();
        })),
    );

    let wait_for = |target: usize| {
        let (lock, cv) = &*state;
        let guard = lock.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |n| *n < target)
            .unwrap();
        assert!(
            *guard >= target,
            "expected >= {target} wakes, got {}",
            *guard
        );
    };

    assert_eq!(*state.0.lock().unwrap(), 0);
    assert!(pool.try_submit(1, 1, || Some(42)));
    wait_for(1);
    let done = pool.drain_completed();
    assert_eq!(done, vec![(1, 1, 42)]);

    // Returning `None` (window not painted yet) still signals the main loop so first-frame retry
    // does not wait for a coarse fallback tick.
    assert!(pool.try_submit(2, 1, || None));
    wait_for(2);
    assert!(pool.drain_completed().is_empty());
    pool.shutdown();
}
