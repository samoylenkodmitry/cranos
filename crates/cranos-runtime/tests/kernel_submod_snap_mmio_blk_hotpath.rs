use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::{
    ScreenSharePolicyJsonView, StoredDiskPageCursor, compute_processor_fingerprint,
    copy_log_ring_tail_into, vec_into_string_lossy, vring_slot_index,
    write_screen_share_policy_json_line_into,
};
use cranos_runtime::openai_sse::push_json_escape_strict;
use cranos_runtime::screen_share_portal::ScreenShareSelftestReport;
use sha2::{Digest, Sha256};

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
    // Pre-touch every TLS slot while tracking is off so lazy init cannot skew counts.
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

#[derive(Clone, Debug)]
enum RefJson {
    Null,
    Bool(bool),
    U64(u64),
    Str(String),
    Obj(BTreeMap<&'static str, RefJson>),
}

impl RefJson {
    fn encode(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::U64(n) => out.push_str(&n.to_string()),
            Self::Str(s) => {
                out.push('"');
                push_json_escape_strict(out, s);
                out.push('"');
            }
            Self::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_json_escape_strict(out, k);
                    out.push_str("\":");
                    v.encode(out);
                }
                out.push('}');
            }
        }
    }

    fn to_line(&self) -> String {
        let mut s = String::new();
        self.encode(&mut s);
        s.push('\n');
        s
    }
}

fn ref_screen_share_policy_json(view: &ScreenSharePolicyJsonView<'_>) -> String {
    let mut codec = BTreeMap::new();
    codec.insert("magic", RefJson::Str(String::from("CRNSHR01")));
    codec.insert(
        "version",
        RefJson::U64(u64::from(view.share_policy_version)),
    );
    codec.insert("generation", RefJson::U64(view.generation));

    let mut policy = BTreeMap::new();
    policy.insert("portal_enabled", RefJson::Bool(view.portal_enabled));
    policy.insert(
        "allow_container_monitor_share",
        RefJson::Bool(view.allow_container_monitor_share),
    );
    policy.insert(
        "redact_sensitive_windows",
        RefJson::Bool(view.redact_sensitive_windows),
    );
    policy.insert(
        "blackout_on_lock_screen",
        RefJson::Bool(view.blackout_on_lock_screen),
    );
    policy.insert("max_share_fps", RefJson::U64(u64::from(view.max_share_fps)));
    policy.insert(
        "max_session_ttl_secs",
        RefJson::U64(u64::from(view.max_session_ttl_secs)),
    );
    policy.insert(
        "max_grants_per_requester",
        RefJson::U64(u64::from(view.max_grants_per_requester)),
    );
    policy.insert(
        "grant_table_capacity",
        RefJson::U64(view.grant_table_capacity as u64),
    );

    let mut inv = BTreeMap::new();
    inv.insert("owner_approval_mandatory", RefJson::Bool(true));
    inv.insert(
        "sensitive_window_direct_share_forbidden",
        RefJson::Bool(true),
    );
    inv.insert(
        "lock_screen_full_blackout_unconditional",
        RefJson::Bool(true),
    );
    inv.insert("target_close_auto_revocation", RefJson::Bool(true));
    inv.insert(
        "redaction_overflow_fail_closed_blackout",
        RefJson::Bool(true),
    );

    let mut live = BTreeMap::new();
    live.insert("lock_screen_active", RefJson::Bool(view.lock_screen_active));
    live.insert(
        "vr_streaming_active",
        RefJson::Bool(view.vr_streaming_active),
    );
    live.insert(
        "all_shares_blacked_out",
        RefJson::Bool(view.lock_screen_active),
    );

    let last = match view.last_selftest {
        None => RefJson::Null,
        Some(r) => {
            let mut m = BTreeMap::new();
            m.insert("passed", RefJson::Bool(r.passed));
            m.insert(
                "owner_approval_and_sensitive_deny_verified",
                RefJson::Bool(r.owner_approval_and_sensitive_deny_verified),
            );
            m.insert(
                "dynamic_mask_and_lock_blackout_verified",
                RefJson::Bool(r.dynamic_mask_and_lock_blackout_verified),
            );
            m.insert(
                "close_auto_revoke_verified",
                RefJson::Bool(r.close_auto_revoke_verified),
            );
            m.insert(
                "fps_quota_and_kill_switch_verified",
                RefJson::Bool(r.fps_quota_and_kill_switch_verified),
            );
            m.insert("codec_crc_verified", RefJson::Bool(r.codec_crc_verified));
            m.insert("detail", RefJson::Str(r.detail.clone()));
            RefJson::Obj(m)
        }
    };

    let mut root = BTreeMap::new();
    root.insert("ok", RefJson::Bool(true));
    root.insert("queries", RefJson::U64(view.queries));
    root.insert("codec", RefJson::Obj(codec));
    root.insert("policy", RefJson::Obj(policy));
    root.insert("security_invariants", RefJson::Obj(inv));
    root.insert("live_environment", RefJson::Obj(live));
    root.insert("last_selftest", last);
    RefJson::Obj(root).to_line()
}

fn ref_copy_log_ring_tail(ring: &[u8], pos: usize, wrapped: bool, max_take: usize) -> Vec<u8> {
    let cap = ring.len();
    let mut bytes = Vec::with_capacity(max_take.min(cap));
    let total = if wrapped { cap } else { pos };
    let take = total.min(bytes.capacity());
    if take == 0 {
        return bytes;
    }
    if wrapped {
        let start = (pos + cap - take) % cap;
        if start < pos {
            bytes.extend_from_slice(&ring[start..pos]);
        } else {
            bytes.extend_from_slice(&ring[start..cap]);
            bytes.extend_from_slice(&ring[..pos]);
        }
    } else {
        bytes.extend_from_slice(&ring[pos - take..pos]);
    }
    bytes
}

#[test]
fn parity_screen_share_policy_and_selftest_json_exact() {
    let mut out = String::from("stale prefix");
    let reports = [
        None,
        Some(ScreenShareSelftestReport {
            passed: true,
            owner_approval_and_sensitive_deny_verified: true,
            dynamic_mask_and_lock_blackout_verified: false,
            close_auto_revoke_verified: true,
            fps_quota_and_kill_switch_verified: true,
            codec_crc_verified: true,
            detail: String::from("ok: passed 100%"),
        }),
        Some(ScreenShareSelftestReport {
            passed: false,
            owner_approval_and_sensitive_deny_verified: false,
            dynamic_mask_and_lock_blackout_verified: true,
            close_auto_revoke_verified: false,
            fps_quota_and_kill_switch_verified: true,
            codec_crc_verified: false,
            detail: String::from("err \"quoted\" \\\n\t\x08\x0c\x1f utf8=🦀"),
        }),
    ];

    for (idx, selftest) in reports.iter().enumerate() {
        for lock in [false, true] {
            for vr in [false, true] {
                let view = ScreenSharePolicyJsonView {
                    queries: 1000 + idx as u64,
                    generation: 7,
                    share_policy_version: 2,
                    portal_enabled: idx != 2,
                    allow_container_monitor_share: idx == 1,
                    redact_sensitive_windows: true,
                    blackout_on_lock_screen: idx != 0,
                    max_share_fps: 60 + idx as u16,
                    max_session_ttl_secs: 3600,
                    max_grants_per_requester: 8,
                    grant_table_capacity: 64,
                    lock_screen_active: lock,
                    vr_streaming_active: vr,
                    last_selftest: selftest.as_ref(),
                };
                write_screen_share_policy_json_line_into(&view, &mut out);
                let expected = ref_screen_share_policy_json(&view);
                assert_eq!(out, expected, "idx={idx} lock={lock} vr={vr}");
            }
        }
        if let Some(r) = selftest {
            let mut body = String::with_capacity(280 + r.detail.len());
            r.write_json_into(&mut body);
            body.push('\n');
            assert_eq!(body, format!("{}\n", r.to_json()));
        }
    }
}

#[test]
fn parity_serial_log_ring_tail_and_zero_copy_utf8() {
    let mut out = vec![0xAAu8; 7];
    for cap in [1usize, 4, 15, 64] {
        let ring: Vec<u8> = (0..cap).map(|i| b'A' + (i as u8 % 26)).collect();
        for pos in 0..cap {
            for wrapped in [false, true] {
                for max_take in [0usize, 1, 2, pos, cap / 2, cap, cap * 2] {
                    copy_log_ring_tail_into(&ring, pos, wrapped, max_take, &mut out);
                    let exp = ref_copy_log_ring_tail(&ring, pos, wrapped, max_take);
                    assert_eq!(
                        out, exp,
                        "cap={cap} pos={pos} wrapped={wrapped} max_take={max_take}"
                    );
                }
            }
        }
    }

    // Valid UTF-8 converts in-place with zero extra allocation or memcpy
    let sample = Vec::from(b"kernel: serial log line with utf8=\xF0\x9F\xA6\x80\n".as_slice());
    let expected = String::from_utf8_lossy(&sample).into_owned();
    let ptr_before = sample.as_ptr();
    let (converted, allocs, reallocs, bytes) = measure_allocs(|| vec_into_string_lossy(sample));
    assert_eq!(converted, expected);
    assert_eq!(converted.as_ptr(), ptr_before);
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));

    // Invalid/truncated UTF-8 matches `String::from_utf8_lossy` byte-for-byte
    for raw in [
        vec![],
        vec![0x80, 0xBF, b'a', b'b'],
        vec![b'x', 0xF0, 0x9F, b'y'],
        vec![0xFF, 0xFE, 0xC3, 0x28, b'z'],
    ] {
        let expected_lossy = String::from_utf8_lossy(&raw).into_owned();
        assert_eq!(vec_into_string_lossy(raw), expected_lossy);
    }
}

#[test]
fn parity_vring_slot_index_exact_and_safe() {
    assert_eq!(vring_slot_index(123, 0), 0);
    for q in [1u16, 2, 3, 4, 7, 8, 16, 32, 64, 127, 128] {
        for idx in 0u16..=512 {
            assert_eq!(vring_slot_index(idx, q), idx % q, "idx={idx} q={q}");
        }
        for idx in (u16::MAX - 8)..=u16::MAX {
            assert_eq!(vring_slot_index(idx, q), idx % q, "idx={idx} q={q}");
        }
    }
}

#[test]
fn parity_stored_disk_fingerprint_and_page_cursor() {
    let leaves: [[u32; 4]; 11] = [
        [0x15, 0x756e_6547, 0x6c65_746e, 0x4965_6e69],
        [0x0008_06ec, 0, 0x7ff8_3203, 0xbfeb_fbff],
        [0, 0x029c_67af, 0, 0],
        [1, 0, 0, 0],
        [0x8000_0008, 0, 1, 0x2c10_0800],
        [0x6e69_4c20, 0x6f78_756e, 0x3878_2020, 0x3638_2d36],
        [0x4350_5520, 0x3030_3020, 0, 0],
        [0, 0, 0, 0],
        [0x302c, 0, 0, 0],
        [1, 0, 0, 0],
        [0x0041, 0, 0, 0],
    ];
    let mut ref_bytes = Vec::new();
    for leaf in &leaves {
        for word in leaf {
            ref_bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    let expected: [u8; 32] = Sha256::digest(&ref_bytes).into();
    assert_eq!(compute_processor_fingerprint(&leaves), expected);
    let empty_expected: [u8; 32] = Sha256::digest([]).into();
    assert_eq!(compute_processor_fingerprint(&[]), empty_expected);

    // Exhaustive StoredDiskPageCursor parity against `repeat_n().collect().chunks()`
    let configs: &[(&[usize], usize)] = &[
        (&[], 512),
        (&[0], 512),
        (&[0, 0, 0], 4),
        (&[5], 3),
        (&[0, 5, 0, 3, 0], 4),
        (&[512], 512),
        (&[511, 1, 512, 2], 512),
        (&[17, 64, 0, 129, 3], 16),
    ];
    for &(disk_counts, pages_per_chunk) in configs {
        let total_pages: usize = disk_counts.iter().sum();
        let num_chunks = total_pages.div_ceil(pages_per_chunk);
        let order: Vec<usize> = disk_counts
            .iter()
            .enumerate()
            .flat_map(|(disk, &n)| core::iter::repeat_n(disk, n))
            .collect();

        let mut got = Vec::with_capacity(total_pages);
        let mut cursor = StoredDiskPageCursor::new(disk_counts.first().copied().unwrap_or(0));
        for _chunk_idx in 0..num_chunks {
            cursor
                .step_chunk(
                    &mut got,
                    disk_counts.len(),
                    pages_per_chunk,
                    |_, d| disk_counts[d],
                    |got, disk, start_slot, count| -> Result<(), ()> {
                        for at in start_slot..(start_slot + count) {
                            got.push((disk, at));
                        }
                        Ok(())
                    },
                )
                .unwrap();
        }
        let mut expected_pairs = Vec::with_capacity(total_pages);
        for chunk in order.chunks(pages_per_chunk) {
            for (slot, &disk) in chunk.iter().enumerate() {
                expected_pairs.push((disk, slot));
            }
        }
        assert_eq!(got, expected_pairs, "counts={disk_counts:?}");
    }
}

#[test]
fn adversarial_fail_closed_720_probes_zero_panics() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut ring_out = Vec::with_capacity(64);
    let mut json_out = String::with_capacity(1024);

    for i in 0..720usize {
        let a = next_u64();
        let b = next_u64();

        // Arbitrary ring lengths (including 0, exact cap, out-of-range pos)
        let cap = (a as usize) % 65;
        let ring = vec![(b & 0xFF) as u8; cap];
        copy_log_ring_tail_into(
            &ring,
            (b as usize) % 80,
            i % 2 == 0,
            (a >> 8) as usize,
            &mut ring_out,
        );
        assert!(ring_out.len() <= cap);

        // Arbitrary bytes converted lossily
        let rand_bytes = vec![
            (a & 0xFF) as u8,
            ((a >> 8) & 0xFF) as u8,
            ((b >> 16) & 0xFF) as u8,
            0x80 | ((a >> 24) as u8 & 0x3F),
        ];
        let s = vec_into_string_lossy(rand_bytes);
        assert!(!s.is_empty());

        // Vring wrap across 0 and arbitrary queue sizes
        let qnum = (b >> 32) as u16;
        let slot = vring_slot_index((a >> 16) as u16, qnum);
        if qnum == 0 {
            assert_eq!(slot, 0);
        } else {
            assert!(slot < qnum);
        }

        // JSON with control chars / quotes / backslashes
        let mut detail = String::new();
        for k in 0..((i % 16) + 1) {
            let ch = match (a >> (k * 3)) & 7 {
                0 => '"',
                1 => '\\',
                2 => '\n',
                3 => '\x08',
                4 => '\x0c',
                5 => '\x1f',
                6 => '🦀',
                _ => 'a',
            };
            detail.push(ch);
        }
        let report = ScreenShareSelftestReport {
            passed: i % 2 == 0,
            owner_approval_and_sensitive_deny_verified: (a & 1) != 0,
            dynamic_mask_and_lock_blackout_verified: (a & 2) != 0,
            close_auto_revoke_verified: (a & 4) != 0,
            fps_quota_and_kill_switch_verified: (a & 8) != 0,
            codec_crc_verified: (a & 16) != 0,
            detail,
        };
        let view = ScreenSharePolicyJsonView {
            queries: a,
            generation: b,
            share_policy_version: 1,
            portal_enabled: true,
            allow_container_monitor_share: false,
            redact_sensitive_windows: true,
            blackout_on_lock_screen: true,
            max_share_fps: (a as u16) | 1,
            max_session_ttl_secs: (b as u32) | 60,
            max_grants_per_requester: 8,
            grant_table_capacity: 64,
            lock_screen_active: i % 3 == 0,
            vr_streaming_active: i % 5 == 0,
            last_selftest: if i % 4 == 0 { None } else { Some(&report) },
        };
        write_screen_share_policy_json_line_into(&view, &mut json_out);
        assert!(json_out.ends_with('\n'));

        // Error propagation check in StoredDiskPageCursor
        let mut cur = StoredDiskPageCursor::new(10);
        let counts = [10usize, 0, 5];
        let mut dummy_ctx = ();
        let res = cur.step_chunk(
            &mut dummy_ctx,
            counts.len(),
            4,
            |_, d| counts[d],
            |_, _, _, _| -> Result<(), usize> { Err(i) },
        );
        assert_eq!(res, Err(i));
    }
}

#[test]
fn canary_steady_state_zero_allocs_16000_ops() {
    let report = ScreenShareSelftestReport {
        passed: true,
        owner_approval_and_sensitive_deny_verified: true,
        dynamic_mask_and_lock_blackout_verified: true,
        close_auto_revoke_verified: true,
        fps_quota_and_kill_switch_verified: true,
        codec_crc_verified: true,
        detail: String::from("all portal invariants verified"),
    };
    let view = ScreenSharePolicyJsonView {
        queries: 42,
        generation: 1,
        share_policy_version: 1,
        portal_enabled: true,
        allow_container_monitor_share: true,
        redact_sensitive_windows: true,
        blackout_on_lock_screen: true,
        max_share_fps: 60,
        max_session_ttl_secs: 3600,
        max_grants_per_requester: 8,
        grant_table_capacity: 64,
        lock_screen_active: false,
        vr_streaming_active: false,
        last_selftest: Some(&report),
    };
    let mut json_buf = String::with_capacity(2048);
    let mut selftest_buf = String::with_capacity(512);
    let log_ring = [b'x'; 256];
    let mut ring_buf = Vec::with_capacity(256);
    let mut utf8_buf = Vec::from(b"serial ok line 0123456789abcdef\n".as_slice());
    let leaves = [[1u32, 2, 3, 4]; 11];
    let counts = [300usize, 400, 100];

    // Warm up once
    write_screen_share_policy_json_line_into(&view, &mut json_buf);
    report.write_json_into(&mut selftest_buf);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..4_000usize {
            write_screen_share_policy_json_line_into(&view, &mut json_buf);
            acc = acc.wrapping_add(json_buf.len() as u64);

            selftest_buf.clear();
            report.write_json_into(&mut selftest_buf);
            acc = acc.wrapping_add(selftest_buf.len() as u64);

            copy_log_ring_tail_into(&log_ring, i & 255, true, 128, &mut ring_buf);
            acc = acc.wrapping_add(ring_buf.len() as u64);

            let s = vec_into_string_lossy(utf8_buf);
            acc = acc.wrapping_add(s.len() as u64);
            utf8_buf = s.into_bytes();

            acc = acc.wrapping_add(u64::from(vring_slot_index(i as u16, 64)));
            let fp = compute_processor_fingerprint(&leaves);
            acc = acc.wrapping_add(u64::from(fp[0]));

            let mut cur = StoredDiskPageCursor::new(counts[0]);
            let _ = cur.step_chunk(
                &mut acc,
                counts.len(),
                512,
                |_, d| counts[d],
                |acc, d, slot, n| -> Result<(), ()> {
                    *acc = acc.wrapping_add((d + slot + n) as u64);
                    Ok(())
                },
            );
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state submodule hot paths must execute with (0, 0, 0) heap allocations"
    );
}

#[test]
fn paired_release_abab_benchmarks() {
    fn bench_pair<F1, F2>(name: &str, rounds: usize, mut base_fn: F1, mut opt_fn: F2)
    where
        F1: FnMut() -> u64,
        F2: FnMut() -> u64,
    {
        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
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
        let base_min = base_ns[0].min(base_ns[1]).max(1);
        let opt_min = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = (base_min as f64) / (opt_min as f64);
        println!(
            "[ABAB {name}] iters={rounds} base_min_ns={base_min} opt_min_ns={opt_min} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. Screen-share policy JSON (`RefJson`/BTreeMap build + format vs direct streaming)
    let report = ScreenShareSelftestReport {
        passed: true,
        owner_approval_and_sensitive_deny_verified: true,
        dynamic_mask_and_lock_blackout_verified: true,
        close_auto_revoke_verified: true,
        fps_quota_and_kill_switch_verified: true,
        codec_crc_verified: true,
        detail: String::from("verified all 6 screen-share invariants"),
    };
    let view = ScreenSharePolicyJsonView {
        queries: 99,
        generation: 1,
        share_policy_version: 1,
        portal_enabled: true,
        allow_container_monitor_share: true,
        redact_sensitive_windows: true,
        blackout_on_lock_screen: true,
        max_share_fps: 60,
        max_session_ttl_secs: 3600,
        max_grants_per_requester: 8,
        grant_table_capacity: 64,
        lock_screen_active: false,
        vr_streaming_active: false,
        last_selftest: Some(&report),
    };
    let mut policy_buf = String::with_capacity(1200);
    let iters_policy = 10_000usize;
    bench_pair(
        "screen_share_policy_json",
        iters_policy,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_policy {
                let s = ref_screen_share_policy_json(black_box(&view));
                acc = acc.wrapping_add(s.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_policy {
                write_screen_share_policy_json_line_into(black_box(&view), &mut policy_buf);
                acc = acc.wrapping_add(policy_buf.len() as u64);
            }
            acc
        },
    );

    // 2. Serial log ring tail copy + zero-copy UTF-8 conversion (`recent_logs(16384)`)
    let log_ring = vec![b'A'; 65536];
    let iters_serial = 5_000usize;
    bench_pair(
        "serial_recent_logs_16k",
        iters_serial,
        || {
            let mut acc = 0u64;
            for i in 0..iters_serial {
                let pos = (i * 131) & 65535;
                let mut bytes = Vec::with_capacity(16384);
                let start = (pos + 65536 - 16384) % 65536;
                if start < pos {
                    bytes.extend_from_slice(&log_ring[start..pos]);
                } else {
                    bytes.extend_from_slice(&log_ring[start..]);
                    bytes.extend_from_slice(&log_ring[..pos]);
                }
                let s = String::from_utf8_lossy(&bytes).into_owned();
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_serial {
                let pos = (i * 131) & 65535;
                let mut bytes = Vec::with_capacity(16384);
                copy_log_ring_tail_into(black_box(&log_ring), pos, true, 16384, &mut bytes);
                let s = vec_into_string_lossy(bytes);
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
    );

    // 3. Stored Windows CPUID fingerprint (11 leaves: stack vs Vec::new + reallocs)
    let leaves = [[0x1234_5678u32, 0x9ABC_DEF0, 0x1111_2222, 0x3333_4444]; 11];
    let iters_cpu = 40_000usize;
    bench_pair(
        "stored_guest_cpu_fingerprint",
        iters_cpu,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_cpu {
                let mut all = Vec::new();
                for &[a, b, c, d] in black_box(&leaves) {
                    [a, b, c, d]
                        .iter()
                        .for_each(|w| all.extend_from_slice(&w.to_le_bytes()));
                }
                let digest: [u8; 32] = Sha256::digest(&all).into();
                acc = acc.wrapping_add(u64::from(digest[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_cpu {
                let digest = compute_processor_fingerprint(black_box(&leaves));
                acc = acc.wrapping_add(u64::from(digest[0]));
            }
            acc
        },
    );

    // 4. Stored Windows CoW delta page distribution (`flat_map` order Vec vs O(1) cursor)
    let disk_counts = [1500usize, 800, 260];
    let total_pages: usize = disk_counts.iter().sum();
    let chunks_count = total_pages.div_ceil(512);
    let iters_cursor = 5_000usize;
    bench_pair(
        "stored_disk_page_cursor",
        iters_cursor,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_cursor {
                let order: Vec<usize> = black_box(&disk_counts)
                    .iter()
                    .enumerate()
                    .flat_map(|(d, &n)| core::iter::repeat_n(d, n))
                    .collect();
                for chunk in order.chunks(512) {
                    for (slot, &d) in chunk.iter().enumerate() {
                        acc = acc.wrapping_add((d + slot) as u64);
                    }
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let counts = black_box(&disk_counts);
            for _ in 0..iters_cursor {
                let mut cur = StoredDiskPageCursor::new(counts[0]);
                for _ in 0..chunks_count {
                    let _ = cur.step_chunk(
                        &mut acc,
                        counts.len(),
                        512,
                        |_, d| counts[d],
                        |acc, d, start_slot, n| -> Result<(), ()> {
                            for at in start_slot..(start_slot + n) {
                                *acc = acc.wrapping_add((d + at) as u64);
                            }
                            Ok(())
                        },
                    );
                }
            }
            acc
        },
    );

    // 5. Virtio-MMIO split queue wrap (`vring_slot_index` mask vs `u16` modulo)
    let iters_vring = 500_000usize;
    let qn = black_box(64u16);
    bench_pair(
        "svm_mmio_vring_slot_wrap",
        iters_vring,
        || {
            let mut acc = 0u64;
            for i in 0..iters_vring {
                acc = acc.wrapping_add(u64::from((i as u16) % qn) + 1);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_vring {
                acc = acc.wrapping_add(u64::from(vring_slot_index(i as u16, qn)) + 1);
            }
            acc
        },
    );
}
