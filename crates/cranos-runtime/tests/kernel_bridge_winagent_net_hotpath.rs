use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_bridge_winagent_net_hotpath::{
    NewRenoRecoveryState, TcpAckEvalInput, TcpAckStep, WIN_AGENT_INLINE_RECONNECT,
    evaluate_established_tcp_ack, parse_tcp_segment_header, ring_len, ring_next, ring_prev,
    scan_nonzero_qwords_first_n, select_best_eviction_candidate, us_ascii_hid_usage,
    with_reconnect_proofs_and_receipts, xhci_msc_capacity_mib,
};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    API_CONN_RETAIN_CAP, NamedKeyTag, clear_with_bounded_retention, hotkey_token_for_char,
    hotkey_token_for_named,
};
use cranos_runtime::keyboard::Layout as KbLayout;
use cranos_runtime::win_lifecycle::{RequestId, RunId, WindowContinuityProof};

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    // Pre-touch every TLS cell before enabling tracking so lazy TLS init is excluded.
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|r| r.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn make_proof(seed: u64) -> WindowContinuityProof {
    WindowContinuityProof {
        hwnd: seed.wrapping_mul(0x1_0001) | 1,
        pid: ((seed as u32) & 0xFFFF) | 4,
        process_create_time_100ns: seed.wrapping_mul(31),
        win_token_prop: seed ^ 0xA5A5_5A5A,
    }
}

fn ref_scan_nonzero_first_n(qwords: &[u64], max: usize) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    if max == 0 {
        return out;
    }
    for (idx, &v) in qwords.iter().enumerate() {
        if v != 0 {
            out.push((idx * 8, v));
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

fn ref_evaluate_tcp_ack(input: TcpAckEvalInput) -> TcpAckStep {
    let delta = input.ack_num.wrapping_sub(input.our_una) as usize;
    let in_flight = input.tx_sent.saturating_sub(input.tx_acked);
    if delta > 0 && delta <= in_flight {
        let new_acked = input.tx_acked + delta;
        let next_recovery = match input.recovery {
            NewRenoRecoveryState::Pending { recover_seq }
            | NewRenoRecoveryState::Sent { recover_seq }
                if (input.ack_num.wrapping_sub(recover_seq) as i32) < 0
                    && new_acked < input.tx_sent =>
            {
                NewRenoRecoveryState::Pending { recover_seq }
            }
            _ => NewRenoRecoveryState::Counting(0),
        };
        if new_acked == input.tx_buf_len {
            TcpAckStep::AdvanceClear {
                new_una: input.ack_num,
                recovery: next_recovery,
                pipeline: input.can_pipeline_http,
            }
        } else if new_acked >= 262_144 && new_acked * 2 >= input.tx_buf_len {
            TcpAckStep::AdvanceDrain {
                new_una: input.ack_num,
                drain_len: new_acked,
                new_tx_sent: input.tx_sent - new_acked,
                recovery: next_recovery,
            }
        } else {
            TcpAckStep::AdvanceKeep {
                new_una: input.ack_num,
                new_tx_acked: new_acked,
                recovery: next_recovery,
            }
        }
    } else if delta == 0
        && in_flight > 0
        && input.payload_empty
        && input.flags & (input.tcp_syn | input.tcp_fin) == 0
        && input.peer_wnd != 0
        && input.peer_wnd == input.previous_window
        && input.seq == input.peer_seq
    {
        if let NewRenoRecoveryState::Counting(c) = input.recovery {
            TcpAckStep::UpdateRecovery(if c == 2 {
                NewRenoRecoveryState::Pending {
                    recover_seq: input.our_nxt,
                }
            } else {
                NewRenoRecoveryState::Counting(c + 1)
            })
        } else {
            TcpAckStep::Ignored
        }
    } else {
        TcpAckStep::Ignored
    }
}

#[test]
fn parity_ring_arithmetic_exact_against_modulo() {
    for cap in [1usize, 2, 3, 7, 16, 64, 255, 768] {
        for idx in 0..cap {
            assert_eq!(ring_next(idx, cap), (idx + 1) % cap);
            assert_eq!(ring_prev(idx, cap), (idx + cap - 1) % cap);
        }
        // Exhaustively verify all head/tail pairs for realistic Queue sizes
        let step = if cap > 100 { 7 } else { 1 };
        for head in (0..cap).step_by(step) {
            for tail in (0..cap).step_by(step) {
                assert_eq!(ring_len(head, tail, cap), (tail + cap - head) % cap);
            }
        }
    }
}

#[test]
fn parity_us_ascii_hid_lut_matches_layout_table() {
    let us = KbLayout::us();
    for b in 0u8..=u8::MAX {
        let c = char::from(b);
        let baseline = us.find_char(c).map(|(usage, ..)| usage);
        let optimized = us_ascii_hid_usage(c).or_else(|| us.find_char(c).map(|(usage, ..)| usage));
        assert_eq!(optimized, baseline, "mismatch for byte {b:#04x} ({c:?})");
    }
    for extra in ['¦', 'é', 'ß', '€', '中', '😀', '\u{0000}', '\x7f'] {
        let baseline = us.find_char(extra).map(|(usage, ..)| usage);
        let optimized =
            us_ascii_hid_usage(extra).or_else(|| us.find_char(extra).map(|(usage, ..)| usage));
        assert_eq!(optimized, baseline, "mismatch for extra char {extra:?}");
    }
    assert!(hotkey_token_for_char('k').is_some());
    assert_eq!(hotkey_token_for_named(NamedKeyTag::Escape), "escape");
}

#[test]
fn parity_win_agent_reconnect_stack_and_spill() {
    for count in [0usize, 1, 2, 16, 31, 32, 33, 40, 64] {
        let raw_windows: Vec<(u64, WindowContinuityProof)> = (0..count)
            .map(|i| (100 + i as u64, make_proof((i as u64).wrapping_add(1))))
            .collect();
        let raw_receipts: Vec<u64> = (0..count)
            .map(|i| 9000u64.wrapping_add((i as u64) * 13))
            .collect();

        let expected_proofs: Vec<(RunId, WindowContinuityProof)> = raw_windows
            .iter()
            .map(|&(rid, p)| (RunId(rid), p))
            .collect();
        let expected_receipts: Vec<RequestId> =
            raw_receipts.iter().copied().map(RequestId).collect();

        let (got_proofs, got_receipts) =
            with_reconnect_proofs_and_receipts(&raw_windows, &raw_receipts, |proofs, receipts| {
                (proofs.to_vec(), receipts.to_vec())
            });
        assert_eq!(got_proofs, expected_proofs, "count={count}");
        assert_eq!(got_receipts, expected_receipts, "count={count}");
    }

    // Asymmetric overflow (windows inline, receipts spill and vice versa)
    let w_inline: Vec<(u64, WindowContinuityProof)> =
        (0..4).map(|i| (i as u64, make_proof(i as u64))).collect();
    let r_spill: Vec<u64> = (0..(WIN_AGENT_INLINE_RECONNECT + 5))
        .map(|i| i as u64 + 1)
        .collect();
    with_reconnect_proofs_and_receipts(&w_inline, &r_spill, |proofs, receipts| {
        assert_eq!(proofs.len(), 4);
        assert_eq!(receipts.len(), WIN_AGENT_INLINE_RECONNECT + 5);
        assert_eq!(receipts[35], RequestId(36));
    });
}

#[test]
fn parity_sandbox_nonzero_qword_scanner_and_lazy_alloc() {
    let mut scratch = Vec::new();
    // All-zero 64 KiB region must not allocate at all!
    let zeros = vec![0u64; 8192];
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        scan_nonzero_qwords_first_n(&zeros, 8, &mut scratch);
    });
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
    assert!(scratch.is_empty());
    assert_eq!(scratch.capacity(), 0);

    // Exhaustive lengths (including non-multiple-of-8 tails) and sparse placements
    for len in 0..=80usize {
        for max in [0usize, 1, 3, 8, 12] {
            let mut buf = vec![0u64; len];
            if len > 0 {
                buf[0] = 0x11;
                if len > 7 {
                    buf[7] = 0x22;
                }
                if len > 8 {
                    buf[8] = 0x33;
                }
                if len > 17 {
                    buf[17] = 0x44;
                }
                buf[len - 1] = 0x55;
            }
            let expected = ref_scan_nonzero_first_n(&buf, max);
            let mut out = vec![(999, 999)];
            scan_nonzero_qwords_first_n(&buf, max, &mut out);
            assert_eq!(out, expected, "len={len} max={max}");
        }
    }
}

#[test]
fn parity_tcp_segment_eviction_and_newreno_state_machine() {
    // TCP header parsing parity & invalid cases
    for len in 0..20usize {
        let short = vec![0u8; len];
        assert!(parse_tcp_segment_header(&short).is_none());
    }
    let mut bad_ihl = [0u8; 32];
    bad_ihl[12] = 0x40; // IHL=4 => 16 < 20
    assert!(parse_tcp_segment_header(&bad_ihl).is_none());
    bad_ihl[12] = 0xF0; // IHL=15 => 60 > 32
    assert!(parse_tcp_segment_header(&bad_ihl).is_none());

    let mut pkt = vec![0u8; 40];
    pkt[0..2].copy_from_slice(&443u16.to_be_bytes());
    pkt[2..4].copy_from_slice(&8080u16.to_be_bytes());
    pkt[4..8].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
    pkt[8..12].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
    pkt[12] = 0x70; // 7 * 4 = 28 bytes (8 bytes options)
    pkt[13] = 0x18; // PSH|ACK
    pkt[14..16].copy_from_slice(&65535u16.to_be_bytes());
    pkt[20..28].copy_from_slice(&[2, 4, 5, 0xB4, 3, 3, 7, 0]);
    pkt[28..40].copy_from_slice(b"GET / HTTP/1");
    let hdr = parse_tcp_segment_header(&pkt).unwrap();
    assert_eq!(hdr.src_port, 443);
    assert_eq!(hdr.dst_port, 8080);
    assert_eq!(hdr.seq, 0xDEAD_BEEF);
    assert_eq!(hdr.ack_num, 0xCAFE_BABE);
    assert_eq!(hdr.data_off, 28);
    assert_eq!(hdr.flags, 0x18);
    assert_eq!(hdr.peer_wnd, 65535);
    assert_eq!(hdr.options, &[2, 4, 5, 0xB4, 3, 3, 7, 0]);
    assert_eq!(hdr.payload, b"GET / HTTP/1");

    // Eviction candidate selection
    let candidates = [
        None,
        Some((2u8, 100u64)),
        Some((0u8, 500u64)),
        Some((0u8, 200u64)),
        Some((0u8, 200u64)),
        None,
    ];
    let expected = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|prio| (i, prio)))
        .min_by_key(|&(_, prio)| prio)
        .map(|(i, _)| i);
    assert_eq!(
        select_best_eviction_candidate(candidates.iter().copied().enumerate()),
        expected
    );
    assert_eq!(
        select_best_eviction_candidate([(0usize, None), (1, None)]),
        None
    );

    // Exhaustive NewReno TCP ACK edge matrix including u32 wraparound and 256 KiB compaction threshold
    const SYN: u8 = 0x02;
    const FIN: u8 = 0x01;
    const ACK: u8 = 0x10;
    let unas = [0u32, 100, u32::MAX - 100, u32::MAX];
    let recoveries = [
        NewRenoRecoveryState::Counting(0),
        NewRenoRecoveryState::Counting(1),
        NewRenoRecoveryState::Counting(2),
        NewRenoRecoveryState::Pending { recover_seq: 1000 },
        NewRenoRecoveryState::Sent {
            recover_seq: u32::MAX - 20,
        },
    ];
    let buf_shapes = [
        (0usize, 1000usize, 1000usize),
        (0, 1000, 1200),
        (262_140, 262_144, 524_288),
        (262_140, 262_144, 524_289),
    ];
    for &una in &unas {
        for &rec in &recoveries {
            for &(acked, sent, buf_len) in &buf_shapes {
                for &delta in &[0u32, 4, 500, 2000] {
                    for &flags in &[ACK, ACK | SYN, ACK | FIN] {
                        for &payload_empty in &[false, true] {
                            for &(pwnd, prev_wnd) in &[(0u32, 0u32), (4096, 4096), (8192, 4096)] {
                                for &(seq, pseq) in &[(55u32, 55u32), (56, 55)] {
                                    for &pipe in &[false, true] {
                                        let ack_num = una.wrapping_add(delta);
                                        let our_nxt = una.wrapping_add(1500);
                                        let input = TcpAckEvalInput {
                                            our_una: una,
                                            ack_num,
                                            tx_acked: acked,
                                            tx_sent: sent,
                                            tx_buf_len: buf_len,
                                            recovery: rec,
                                            payload_empty,
                                            flags,
                                            tcp_syn: SYN,
                                            tcp_fin: FIN,
                                            peer_wnd: pwnd,
                                            previous_window: prev_wnd,
                                            seq,
                                            peer_seq: pseq,
                                            our_nxt,
                                            can_pipeline_http: pipe,
                                        };
                                        let got = evaluate_established_tcp_ack(input);
                                        let exp = ref_evaluate_tcp_ack(input);
                                        assert_eq!(got, exp);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // xHCI MSC MiB capacity parity + bounded retention check
    assert_eq!(xhci_msc_capacity_mib(0, 512), 0);
    assert_eq!(xhci_msc_capacity_mib(2047, 512), 0);
    assert_eq!(xhci_msc_capacity_mib(2048, 512), 1);
    assert_eq!(xhci_msc_capacity_mib(u64::MAX, 4096), u64::MAX >> 20);

    let mut tx = Vec::with_capacity(API_CONN_RETAIN_CAP * 2);
    tx.extend_from_slice(b"hello");
    clear_with_bounded_retention(&mut tx, API_CONN_RETAIN_CAP);
    assert!(tx.is_empty());
    assert!(tx.capacity() <= API_CONN_RETAIN_CAP);
}

#[test]
fn adversarial_fail_closed_720_probes_zero_panics() {
    let mut state = 0x5EED_CAFE_BABE_1234u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut scratch = Vec::with_capacity(8);

    for i in 0..720usize {
        let a = next_u64();
        let b = next_u64();
        let cap = (a as usize % 1024).max(1);
        let head = (b as usize) % cap;
        let tail = ((a >> 16) as usize) % cap;
        let _ = ring_next(tail, cap);
        let _ = ring_prev(head, cap);
        let _ = ring_len(head, tail, cap);

        if let Some(ch) = char::from_u32((a as u32) % 0x11_0000) {
            let _ = us_ascii_hid_usage(ch);
        }

        // Arbitrary byte slices passed to TCP header parser
        let pkt_len = (a as usize) % 96;
        let mut raw = [0u8; 96];
        for (idx, dst) in raw[..pkt_len].iter_mut().enumerate() {
            *dst = (b.rotate_left(idx as u32) & 0xFF) as u8;
        }
        if let Some(parsed) = parse_tcp_segment_header(&raw[..pkt_len]) {
            assert_eq!(parsed.data_off + parsed.payload.len(), pkt_len);
            assert!(parsed.data_off >= 20);
        }

        // Arbitrary qwords & eviction & ACK inputs
        let qwords = [
            a & (i as u64 % 3),
            0,
            b.wrapping_mul(i as u64 & 1),
            0,
            0,
            a ^ b,
            0,
            0,
            0,
            a,
        ];
        scan_nonzero_qwords_first_n(&qwords[..(i % 11)], i % 5, &mut scratch);

        let _ = evaluate_established_tcp_ack(TcpAckEvalInput {
            our_una: a as u32,
            ack_num: b as u32,
            tx_acked: (a as usize) % 1024,
            tx_sent: (b as usize) % 1024,
            tx_buf_len: ((a >> 8) as usize) % 1024,
            recovery: NewRenoRecoveryState::Counting((i % 4) as u8),
            payload_empty: i % 2 == 0,
            flags: (b >> 24) as u8,
            tcp_syn: 0x02,
            tcp_fin: 0x01,
            peer_wnd: (a >> 32) as u32,
            previous_window: (b >> 32) as u32,
            seq: (a >> 12) as u32,
            peer_seq: (b >> 12) as u32,
            our_nxt: ((a ^ b) >> 16) as u32,
            can_pipeline_http: i % 3 == 0,
        });
        let _ = xhci_msc_capacity_mib(a, (b as usize % 8192).max(1));
    }
}

#[test]
fn canary_steady_state_zero_allocs_16000_ops() {
    let windows: Vec<(u64, WindowContinuityProof)> = (0..16)
        .map(|i| (i as u64 + 1, make_proof(i as u64)))
        .collect();
    let receipts: Vec<u64> = (0..24).map(|i| 100 + i as u64).collect();
    let zero_page_64k = vec![0u64; 8192];
    let mut sparse_qwords = vec![0u64; 128];
    sparse_qwords[3] = 0x11;
    sparse_qwords[71] = 0x22;
    let mut reused_nonzero = Vec::with_capacity(8);
    let mut never_alloc_nonzero = Vec::new();
    let mut tcp_pkt = [0u8; 40];
    tcp_pkt[12] = 0x50;
    tcp_pkt[13] = 0x10;
    let candidates = [(0usize, Some((1u8, 42u64))), (1, None), (2, Some((0, 99)))];

    // Warm up
    scan_nonzero_qwords_first_n(&sparse_qwords, 8, &mut reused_nonzero);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..4_000usize {
            acc = acc.wrapping_add(ring_next(i % 768, 768) as u64);
            acc = acc.wrapping_add(ring_prev(i % 768, 768) as u64);
            acc = acc.wrapping_add(ring_len(i % 768, (i + 37) % 768, 768) as u64);
            acc = acc.wrapping_add(u64::from(
                us_ascii_hid_usage(b"abcdefghijklmnopqrstuvwxyz012345"[i & 31] as char)
                    .unwrap_or(0),
            ));
            acc = acc.wrapping_add(with_reconnect_proofs_and_receipts(
                &windows,
                &receipts,
                |p, r| (p.len() + r.len()) as u64,
            ));
            scan_nonzero_qwords_first_n(&zero_page_64k, 8, &mut never_alloc_nonzero);
            scan_nonzero_qwords_first_n(&sparse_qwords, 8, &mut reused_nonzero);
            acc = acc.wrapping_add(reused_nonzero.len() as u64);
            if let Some(hdr) = parse_tcp_segment_header(&tcp_pkt) {
                acc = acc.wrapping_add(hdr.data_off as u64);
            }
            if let Some(idx) = select_best_eviction_candidate(candidates.iter().copied()) {
                acc = acc.wrapping_add(idx as u64);
            }
            if let TcpAckStep::AdvanceKeep { new_tx_acked, .. } =
                evaluate_established_tcp_ack(TcpAckEvalInput {
                    our_una: 1000,
                    ack_num: 1500,
                    tx_acked: 0,
                    tx_sent: 2000,
                    tx_buf_len: 10_000,
                    recovery: NewRenoRecoveryState::Counting(0),
                    payload_empty: true,
                    flags: 0x10,
                    tcp_syn: 0x02,
                    tcp_fin: 0x01,
                    peer_wnd: 4096,
                    previous_window: 4096,
                    seq: 1,
                    peer_seq: 1,
                    our_nxt: 3000,
                    can_pipeline_http: false,
                })
            {
                acc = acc.wrapping_add(new_tx_acked as u64);
            }
            acc = acc.wrapping_add(xhci_msc_capacity_mib(4096, 512));
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(never_alloc_nonzero.capacity(), 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hot paths must execute with (0, 0, 0) heap allocations"
    );
}

#[test]
fn paired_release_abab_benchmarks() {
    let us = KbLayout::us();
    let sample_chars: Vec<char> =
        "The quick brown fox jumps over 123 lazy dogs!@# $%^&*()[]{};:'\",.<>/?\\|`~¦"
            .chars()
            .collect();
    let windows: Vec<(u64, WindowContinuityProof)> = (0..12)
        .map(|i| (i as u64 + 1, make_proof(i as u64 + 1)))
        .collect();
    let receipts: Vec<u64> = (0..16).map(|i| 500 + i as u64).collect();
    let qwords_64k = vec![0u64; 8192];

    fn bench_pair<F1, F2>(name: &str, rounds: usize, mut base_fn: F1, mut opt_fn: F2)
    where
        F1: FnMut() -> u64,
        F2: FnMut() -> u64,
    {
        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
        // Warmup both
        let _ = black_box((base_fn(), opt_fn()));

        for leg in 0..2 {
            let t0 = Instant::now();
            let b = base_fn();
            base_ns[leg] = t0.elapsed().as_nanos();
            base_sum = base_sum.wrapping_add(b);

            let t1 = Instant::now();
            let o = opt_fn();
            opt_ns[leg] = t1.elapsed().as_nanos();
            opt_sum = opt_sum.wrapping_add(o);
        }
        assert_eq!(base_sum, opt_sum, "checksum mismatch in {name}");
        assert_ne!(opt_sum, 0, "zero checksum in {name}");
        let base_med = base_ns[0].min(base_ns[1]).max(1);
        let opt_med = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = (base_med as f64) / (opt_med as f64);
        println!(
            "[ABAB {name}] iters={rounds} base_min_ns={base_med} opt_min_ns={opt_med} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. US HID char lookup
    let iters_hid = if cfg!(debug_assertions) {
        200usize
    } else {
        20_000usize
    };
    bench_pair(
        "input_us_hid_lookup",
        iters_hid * sample_chars.len(),
        || {
            let mut acc = 0u64;
            for _ in 0..iters_hid {
                for &c in black_box(&sample_chars) {
                    if let Some((u, ..)) = us.find_char(c) {
                        acc = acc.wrapping_add(u64::from(u));
                    }
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_hid {
                for &c in black_box(&sample_chars) {
                    let u = us_ascii_hid_usage(c).or_else(|| us.find_char(c).map(|(u, ..)| u));
                    if let Some(u) = u {
                        acc = acc.wrapping_add(u64::from(u));
                    }
                }
            }
            acc
        },
    );

    // 2. Sandbox 64 KiB qword non-zero scan (all-zero hot path)
    let iters_sbx = if cfg!(debug_assertions) {
        64usize
    } else {
        4_000usize
    };
    let mut sbx_scratch = Vec::new();
    bench_pair(
        "sandbox_64k_zero_scan",
        iters_sbx,
        || {
            let mut acc = 0u64;
            for i in 0..iters_sbx {
                let mut found: Vec<(usize, u64)> = Vec::new();
                for (idx, &v) in black_box(&qwords_64k).iter().enumerate() {
                    if v != 0 {
                        found.push((idx * 8, v));
                        if found.len() >= 8 {
                            break;
                        }
                    }
                }
                acc = acc.wrapping_add(found.len() as u64 + 1 + (i as u64 & 1));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_sbx {
                scan_nonzero_qwords_first_n(black_box(&qwords_64k), 8, &mut sbx_scratch);
                acc = acc.wrapping_add(sbx_scratch.len() as u64 + 1 + (i as u64 & 1));
            }
            acc
        },
    );

    // 3. WinAgent reconnect slice projection (stack vs 2x Vec::collect)
    let iters_win = if cfg!(debug_assertions) {
        250usize
    } else {
        25_000usize
    };
    bench_pair(
        "win_agent_reconnect_stack",
        iters_win,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_win {
                let proofs: Vec<(RunId, WindowContinuityProof)> = black_box(&windows)
                    .iter()
                    .map(|&(rid, p)| (RunId(rid), p))
                    .collect();
                let receipts: Vec<RequestId> = black_box(&receipts)
                    .iter()
                    .copied()
                    .map(RequestId)
                    .collect();
                acc = acc.wrapping_add(
                    proofs[0].0.0 + receipts[0].0 + (proofs.len() + receipts.len()) as u64,
                );
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_win {
                acc = acc.wrapping_add(with_reconnect_proofs_and_receipts(
                    black_box(&windows),
                    black_box(&receipts),
                    |proofs, receipts| {
                        proofs[0].0.0 + receipts[0].0 + (proofs.len() + receipts.len()) as u64
                    },
                ));
            }
            acc
        },
    );

    // 4. Ring queue index arithmetic (`QUEUE_CAP = 768`)
    let iters_ring = if cfg!(debug_assertions) {
        2_000usize
    } else {
        500_000usize
    };
    let cap = black_box(768usize);
    bench_pair(
        "input_ring_768_arith",
        iters_ring,
        || {
            let mut acc = 0u64;
            let mut h = 0usize;
            let mut t = 12usize;
            for _ in 0..iters_ring {
                h = (h + 1) % cap;
                t = (t + cap - 1) % cap;
                acc = acc.wrapping_add(((t + cap - h) % cap) as u64 + 1);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut h = 0usize;
            let mut t = 12usize;
            for _ in 0..iters_ring {
                h = ring_next(h, cap);
                t = ring_prev(t, cap);
                acc = acc.wrapping_add(ring_len(h, t, cap) as u64 + 1);
            }
            acc
        },
    );

    // 5. Lock-screen hotkey lookup (`hotkey_name` String alloc vs `hotkey_name_str` zero-alloc)
    let iters_hotkey = if cfg!(debug_assertions) {
        500usize
    } else {
        100_000usize
    };
    let hotkey_chars = ['k', ' ', 'a', '1', 'x', 'z', 'c', 'v'];
    bench_pair(
        "lockscreen_hotkey_lookup",
        iters_hotkey * hotkey_chars.len(),
        || {
            let mut acc = 0u64;
            for _ in 0..iters_hotkey {
                for &c in black_box(&hotkey_chars) {
                    if let Some(s) = hotkey_token_for_char(c).map(String::from) {
                        acc = acc.wrapping_add(s.len() as u64);
                    }
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_hotkey {
                for &c in black_box(&hotkey_chars) {
                    if let Some(s) = hotkey_token_for_char(c) {
                        acc = acc.wrapping_add(s.len() as u64);
                    }
                }
            }
            acc
        },
    );

    // 6. WinAgent / Listener vector drain reuse (`mem::take` vs `drain(..)`)
    let iters_drain = if cfg!(debug_assertions) {
        500usize
    } else {
        50_000usize
    };
    let mut vec_take: Vec<(u32, u64)> = Vec::with_capacity(16);
    let mut vec_drain: Vec<(u32, u64)> = Vec::with_capacity(16);
    bench_pair(
        "win_agent_vec_drain_reuse",
        iters_drain,
        || {
            let mut acc = 0u64;
            for round in 0..iters_drain {
                for j in 0..8usize {
                    vec_take.push(((round + j) as u32, j as u64));
                }
                for (a, b) in core::mem::take(&mut vec_take) {
                    acc = acc.wrapping_add(u64::from(a) + b);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for round in 0..iters_drain {
                for j in 0..8usize {
                    vec_drain.push(((round + j) as u32, j as u64));
                }
                for (a, b) in vec_drain.drain(..) {
                    acc = acc.wrapping_add(u64::from(a) + b);
                }
            }
            acc
        },
    );
}
