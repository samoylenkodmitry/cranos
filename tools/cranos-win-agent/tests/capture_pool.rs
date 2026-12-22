use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cranos_win_agent::capture_pool::{CapturePool, DEFAULT_CAPTURE_WORKERS};
use cranos_win_agent::proto::{
    FrameEncoding, HostFrame, HostFrameDecoder, encode_rle_bgra, fnv1a_64,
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
}
