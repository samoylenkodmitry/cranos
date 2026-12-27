use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    DISCONNECTED_VR_BUS_SESSION_STATE, DockGeometrySpec, LinkDialogMeta, NoticeAgeBucket,
    NoticePanelBoundsSpec, NoticeProjectionKey, VrRuntimeSummaryView, VrStreamParamsSummary,
    append_host_vfs_readdir_footer_into, append_host_vfs_readdir_page_into,
    append_vr_runtime_summary_json_into, clamp_native_pointer_pos, collect_sorted_guest_indices,
    compute_dock_bounds, compute_dock_icon_center_x, compute_link_dialog_rect,
    compute_notice_panel_rect, compute_vr_bus_session_state, copy_str_stack,
    link_dialog_cache_matches, matches_prefixed_u64, native_window_place_step,
    notice_age_display_bucket, partition_owner_status, write_dock_desktop_hint_into,
    write_guest_folder_child_rel_into, write_host_vfs_readdir_prefix_into,
    write_vr_runtime_summary_json_into,
};
use cranos_runtime::notices::age;
use cranos_runtime::storage_service::PartitionOwner;
use cranos_runtime::storage_vfs_hotpath::{ReaddirWireEntry, write_host_vfs_readdir_json};
use cranos_runtime::vr_bus::{
    Codec as BusCodec, DEFAULT_UNFOVEATED_EYE_WIDTH, MAX_NVENC_EYE_HEIGHT, MAX_NVENC_EYE_WIDTH,
    SessionState as BusSessionState,
};

// Pure thread-local allocation counter (zero global atomics; safe under --test-threads=8).
thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
}

struct ThreadCountingAlloc;

#[global_allocator]
static ALLOC: ThreadCountingAlloc = ThreadCountingAlloc;

#[inline]
fn note_alloc(bytes: usize, is_realloc: bool) {
    let _ = TRACK.try_with(|c| {
        let (on, allocs, reallocs, total_bytes) = c.get();
        if on {
            c.set((
                true,
                allocs + usize::from(!is_realloc),
                reallocs + usize::from(is_realloc),
                total_bytes.saturating_add(bytes),
            ));
        }
    });
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size(), false);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc(new_size, true);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, usize, R) {
    // Touch TLS before enabling tracking so TLS init itself never pollutes counts.
    TRACK.with(|c| c.set((false, 0, 0, 0)));
    TRACK.with(|c| c.set((true, 0, 0, 0)));
    let res = f();
    let (_, allocs, reallocs, bytes) = TRACK.with(|c| {
        let val = c.get();
        c.set((false, 0, 0, 0));
        val
    });
    (allocs, reallocs, bytes, res)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn make_readdir_wire_page(entries: &[(&str, bool, u64)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(name, is_dir, size) in entries {
        let nlen = name.len() as u16;
        out.push(u8::from(is_dir));
        out.push(0);
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    out
}

fn legacy_dock_center_x(
    screen_w: f32,
    groups_tags: &[Vec<String>],
    target_tag: &str,
) -> Option<f32> {
    let geom = DockGeometrySpec::DEFAULT;
    let step = geom.step();
    let icons: usize = groups_tags.iter().map(Vec::len).sum();
    let lines = groups_tags.iter().filter(|g| !g.is_empty()).count() - 1;
    let width = icons as f32 * step + lines as f32 * geom.separator_w + geom.dock_gap + 2.0;
    let dock_left = ((screen_w - width) * 0.5).round();

    let mut next = geom.pad();
    for group in groups_tags {
        if group.is_empty() {
            continue;
        }
        let left = next;
        next += step * group.len() as f32 + geom.separator_w;
        for (at, tag) in group.iter().enumerate() {
            if tag == target_tag {
                let item_left = left + step * at as f32;
                return Some(dock_left + (item_left + step * 0.5));
            }
        }
    }
    None
}

fn legacy_bus_session_state(
    connected: bool,
    focus_focused: bool,
    base: Option<VrStreamParamsSummary>,
    active_bitrate_bps: Option<u64>,
) -> BusSessionState {
    if !connected {
        return BusSessionState {
            connected: false,
            eye_w: 0,
            eye_h: 0,
            fps: 0,
            codec: BusCodec::Hevc,
            focus: false,
            max_bitrate_mbps: 0,
        };
    }
    let eye_w = base.map_or(DEFAULT_UNFOVEATED_EYE_WIDTH, |s| {
        s.eye_w.clamp(64, MAX_NVENC_EYE_WIDTH) & !1
    });
    let eye_h = base.map_or(1796, |s| s.eye_h.clamp(64, MAX_NVENC_EYE_HEIGHT) & !1);
    let fps = base.map_or(90, |s| (s.refresh_hz as u32).clamp(1, 360));
    let codec = match base {
        Some(s) if s.is_h264 => BusCodec::H264,
        _ => BusCodec::Hevc,
    };
    let eff = active_bitrate_bps.or_else(|| base.map(|s| s.bitrate_bps));
    let max_bitrate_mbps = eff.map_or(80, |bps| (bps / 1_000_000) as u32).clamp(1, 500);
    BusSessionState {
        connected: true,
        eye_w,
        eye_h,
        fps,
        codec,
        focus: focus_focused,
        max_bitrate_mbps,
    }
}

fn legacy_summary_json(v: &VrRuntimeSummaryView<'_>) -> String {
    let game_json = match v.game_name {
        Some(name) => {
            let mut s = String::new();
            cranos_runtime::vr_host_hotpath::write_json_str(&mut s, name);
            s
        }
        None => String::from("null"),
    };
    let owner_json = match v.game_owner_ids {
        Some((inst, surf)) => format!("{{\"instance\":{inst},\"surface\":{surf}}}"),
        None => String::from("null"),
    };
    format!(
        "{{\"game_runs\":{},\"eye_queue_overflows\":{},\"idr_requests_issued\":{},\"idr_requests_suppressed\":{},\"host_audio_skipped_frames\":{},\"game_audio_queue_overflows\":{},\"game_name\":{game_json},\"game_owner\":{owner_json},\"focus\":{},\"tracking_samples\":{},\"eye_frames_submitted\":{},\"mic_packets_received\":{}}}",
        v.game_runs,
        v.eye_queue_overflows,
        v.idr_requests_issued,
        v.idr_requests_suppressed,
        v.host_audio_skipped_frames,
        v.game_audio_queue_overflows,
        v.focus,
        v.tracking_samples,
        v.eye_frames_submitted,
        v.mic_packets_received,
    )
}

#[test]
fn parity_dock_geometry_sort_tags_and_hints() {
    let geom = DockGeometrySpec::DEFAULT;
    let group_sets = [
        vec![vec!["dock:launcher".into()]],
        vec![
            vec![
                "dock:launcher".into(),
                "dock:files".into(),
                "dock:web".into(),
            ],
            vec!["dock:run:1".into(), "dock:window:42".into()],
            vec!["dock:minimized:term".into(), "dock:more".into()],
        ],
        vec![
            vec!["dock:launcher".into(), "dock:container:steam".into()],
            Vec::new(),
            vec!["dock:minimized:guest:7:2".into()],
        ],
    ];
    for &screen_w in &[800.0f32, 1280.0, 1920.0, 2560.0, 3840.0] {
        for groups in &group_sets {
            let lens: Vec<usize> = groups.iter().map(Vec::len).collect();
            let (left, width) = compute_dock_bounds(screen_w, &lens, geom);
            assert!(width > 0.0 && left.is_finite());
            for (gi, g) in groups.iter().enumerate() {
                for (ii, tag) in g.iter().enumerate() {
                    let expected = legacy_dock_center_x(screen_w, groups, tag).unwrap();
                    let actual = compute_dock_icon_center_x(screen_w, &lens, gi, ii, geom).unwrap();
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "screen={screen_w} g={gi} i={ii}"
                    );
                }
            }
        }
    }

    // Guest index sorting parity across inline (<=16) and overflow (>16) sizes.
    for count in [0usize, 1, 8, 16, 17, 32] {
        let mut keys = Vec::new();
        for i in 0..count {
            let keep = i % 3 != 0;
            let surface = ((count - i) as u64 % 7) + 1;
            let launch = if i % 2 == 0 {
                Some((i * 5) as u32)
            } else {
                None
            };
            keys.push(keep.then_some((surface, launch)));
        }
        let sorted = collect_sorted_guest_indices(count, |idx| keys[idx]);
        let mut expected: Vec<(u64, Option<u32>, usize)> = keys
            .iter()
            .enumerate()
            .filter_map(|(idx, &k)| k.map(|(s, l)| (s, l, idx)))
            .collect();
        expected.sort_by_key(|&(s, l, _)| (s, l));
        let actual: Vec<usize> = sorted.iter().copied().collect();
        let expected_idx: Vec<usize> = expected.iter().map(|x| x.2).collect();
        assert_eq!(actual, expected_idx, "count={count}");
        assert_eq!(sorted.is_inline_only(), actual.len() <= 16);
    }

    assert!(matches_prefixed_u64("dock:run:0", "dock:run:", 0));
    assert!(matches_prefixed_u64(
        "dock:window:18446744073709551615",
        "dock:window:",
        u64::MAX
    ));
    assert!(!matches_prefixed_u64("dock:run:01", "dock:run:", 1));
    assert!(!matches_prefixed_u64("dock:run:+1", "dock:run:", 1));
    assert!(!matches_prefixed_u64("dock:run:", "dock:run:", 0));

    let mut hint = String::new();
    for ws in [0usize, 1, 2, 15, usize::MAX - 1] {
        write_dock_desktop_hint_into(ws, &mut hint);
        assert_eq!(hint, format!("Desktop {}", (ws as u64).saturating_add(1)));
    }
}

#[test]
fn parity_native_links_notices_vr_and_storage_streaming() {
    // Native pointer clamping + stagger step parity.
    assert_eq!(
        clamp_native_pointer_pos(120.7, 45.2, 800, 600),
        Some((120, 45))
    );
    assert_eq!(
        clamp_native_pointer_pos(-50.0, 9999.0, 800, 600),
        Some((0, 599))
    );
    assert_eq!(clamp_native_pointer_pos(10.0, 10.0, 0, 600), None);
    assert_eq!(clamp_native_pointer_pos(10.0, 10.0, 800, 0), None);
    assert_eq!(native_window_place_step(3), 250.0);

    // Link dialog rect + cache matching parity.
    let (lx, ly, lw, lh) = compute_link_dialog_rect(1920.0, 1080.0, 460.0, 316.0);
    assert_eq!((lx, ly, lw, lh), (730.0, 290.0, 460.0, 316.0));
    let meta = LinkDialogMeta {
        sender_surface: 11,
        launch_id: 2,
        sender_name: "Mail",
        program: "Chrome",
        place: "example.com",
        address: "https://example.com/a",
        ready: true,
    };
    assert!(link_dialog_cache_matches(
        (11, 2, true),
        ("Mail", "Chrome", "example.com", "https://example.com/a"),
        &meta
    ));
    assert!(!link_dialog_cache_matches(
        (11, 2, false),
        ("Mail", "Chrome", "example.com", "https://example.com/a"),
        &meta
    ));
    assert!(!link_dialog_cache_matches(
        (11, 2, true),
        ("Mail", "Chrome", "example.com", "https://example.com/b"),
        &meta
    ));

    // Notice age display bucket equivalence against cranos_runtime::notices::age().
    let sec = 1_000_000_000u64;
    let min = 60 * sec;
    let deltas = [
        0u64,
        59 * sec,
        min,
        min + 30 * sec,
        2 * min - sec,
        59 * min,
        60 * min,
        119 * min,
        120 * min,
        1439 * min,
        1440 * min,
        2879 * min,
        2880 * min,
        4320 * min,
    ];
    let buckets_and_texts: Vec<(NoticeAgeBucket, String)> = deltas
        .iter()
        .map(|&d| {
            (
                notice_age_display_bucket(1_000, 1_000 + d),
                age(1_000, 1_000 + d),
            )
        })
        .collect();
    for (i, (bi, si)) in buckets_and_texts.iter().enumerate() {
        for (j, (bj, sj)) in buckets_and_texts.iter().enumerate() {
            assert_eq!(
                bi == bj,
                si == sj,
                "mismatch at delta idx {i} vs {j}: {si} vs {sj}"
            );
        }
    }
    let pk1 = NoticeProjectionKey {
        id: 7,
        age_bucket: notice_age_display_bucket(0, 0),
        has_open: true,
        has_picture: true,
        picture_w: 64,
        picture_h: 64,
    };
    let pk2 = NoticeProjectionKey {
        age_bucket: notice_age_display_bucket(0, 5 * min),
        has_open: false,
        ..pk1
    };
    assert!(pk1.same_picture(&pk2));
    assert_eq!(
        compute_notice_panel_rect(&NoticePanelBoundsSpec {
            screen_w: 1920.0,
            screen_h: 1080.0,
            width: 380.0,
            top_bar_h: 28.0,
            dock_area_h: 72.0,
            gap: 6.0,
            panel_max_h: 520.0,
        }),
        (1534.0, 34.0, 380.0, 520.0)
    );

    // VR Bus session state parity + JSON explicit append vs clear write contract.
    assert_eq!(
        compute_vr_bus_session_state(false, true, None, None),
        DISCONNECTED_VR_BUS_SESSION_STATE
    );
    let stream_variants = [
        None,
        Some(VrStreamParamsSummary {
            eye_w: 1831,
            eye_h: 1921,
            refresh_hz: 120.0,
            is_h264: false,
            bitrate_bps: 120_000_000,
        }),
        Some(VrStreamParamsSummary {
            eye_w: 12,
            eye_h: 99999,
            refresh_hz: 72.0,
            is_h264: true,
            bitrate_bps: 25_000_000,
        }),
    ];
    for &conn in &[false, true] {
        for &focus in &[false, true] {
            for &base in &stream_variants {
                for &ovr in &[None, Some(500_000), Some(180_000_000), Some(999_000_000)] {
                    let expected = legacy_bus_session_state(conn, focus, base, ovr);
                    let actual = compute_vr_bus_session_state(conn, focus, base, ovr);
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    let summary_view = VrRuntimeSummaryView {
        game_runs: true,
        eye_queue_overflows: 3,
        idr_requests_issued: 7,
        idr_requests_suppressed: 41,
        host_audio_skipped_frames: 2,
        game_audio_queue_overflows: 1,
        game_name: Some("Beat \"Saber\"\nVR\\Live"),
        game_owner_ids: Some((4, 19)),
        focus: true,
        tracking_samples: 12_345,
        eye_frames_submitted: 6_789,
        mic_packets_received: 54,
    };
    let expected_json = legacy_summary_json(&summary_view);
    let mut embedded = String::from("{\"runtime\":");
    append_vr_runtime_summary_json_into(&mut embedded, &summary_view);
    embedded.push('}');
    assert_eq!(embedded, format!("{{\"runtime\":{expected_json}}}"));

    let mut standalone = String::from("STALE_PREFIX_MUST_CLEAR");
    write_vr_runtime_summary_json_into(&mut standalone, &summary_view);
    assert_eq!(standalone, expected_json);

    // Storage streaming readdir JSON parity + partition owners + stack name copy.
    assert_eq!(
        partition_owner_status(PartitionOwner::HostReadOnly),
        ("host_ro", false)
    );
    assert_eq!(
        partition_owner_status(PartitionOwner::StorageService {
            generation: 1,
            rw: true,
            mounted: true,
        }),
        ("storage_service", true)
    );
    assert_eq!(
        partition_owner_status(PartitionOwner::StorageService {
            generation: 1,
            rw: true,
            mounted: false,
        }),
        ("storage_mounting", true)
    );
    let mut stack_buf = [0u8; 16];
    assert_eq!(copy_str_stack("nvme0n1", &mut stack_buf), Some("nvme0n1"));
    assert_eq!(
        copy_str_stack("volume-name-longer-than-16", &mut stack_buf),
        None
    );

    let page1 = make_readdir_wire_page(&[
        ("notes.txt", false, 128),
        (".ssh", true, 0),
        ("beat saber", true, 0),
        ("wifi.psk", false, 64),
    ]);
    let page2 =
        make_readdir_wire_page(&[("readme.md", false, 4096), ("quote\"name\\x.txt", false, 7)]);
    let filter = |name: &str| name == ".ssh" || name == "wifi.psk";
    let mut all_expected = Vec::new();
    for page in [&page1, &page2] {
        for e in cranos_runtime::storage_vfs_hotpath::iter_readdir_page(page) {
            if !filter(e.name) {
                all_expected.push(e);
            }
        }
    }
    let mut legacy_json = String::new();
    write_host_vfs_readdir_json(&mut legacy_json, "vol0", true, all_expected);

    let mut streamed_json = String::from("PREVIOUS_GARBAGE");
    write_host_vfs_readdir_prefix_into(&mut streamed_json);
    let mut first = true;
    append_host_vfs_readdir_page_into(&mut streamed_json, &page1, &mut first, filter);
    append_host_vfs_readdir_page_into(&mut streamed_json, &page2, &mut first, filter);
    append_host_vfs_readdir_footer_into(&mut streamed_json, "vol0", true);
    assert_eq!(streamed_json, legacy_json);

    let mut child = String::from("OLD");
    write_guest_folder_child_rel_into("sub/dir", "leaf", &mut child);
    assert_eq!(child, "sub/dir/leaf");
}

#[test]
fn adversarial_probes_fail_closed() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = String::new();
    let mut stack = [0u8; 32];

    for i in 0..640 {
        let r = next_u64();
        let w = f32::from_bits((r & 0xFFFF_FFFF) as u32);
        let h = f32::from_bits((r >> 32) as u32);

        // Dock probes
        let glens = [
            ((r & 31) as usize).min(20),
            (((r >> 8) & 31) as usize).min(20),
            (((r >> 16) & 31) as usize).min(20),
        ];
        let _ = compute_dock_bounds(w, &glens, DockGeometrySpec::DEFAULT);
        let _ = compute_dock_icon_center_x(
            w,
            &glens,
            (i % 5) as usize,
            ((r >> 24) & 31) as usize,
            DockGeometrySpec::DEFAULT,
        );

        // Native pointer probes (never panic, handle 0 dimensions and non-finite coords safely)
        let _ = clamp_native_pointer_pos(w, h, (r & 0xFFF) as u32, ((r >> 12) & 0xFFF) as u32);
        assert_eq!(clamp_native_pointer_pos(w, h, 0, 100), None);
        assert_eq!(clamp_native_pointer_pos(w, h, 100, 0), None);

        // Notice age bucket probes (overflow safe when at_ns > now_ns or u64::MAX)
        let at_ns = r;
        let now_ns = next_u64();
        let bucket = notice_age_display_bucket(at_ns, now_ns);
        assert!(bucket.kind <= 4);

        // VR Bus session state probes (always valid even with NaN/Inf/0/max dims & refresh)
        let bs = compute_vr_bus_session_state(
            true,
            (r & 1) != 0,
            Some(VrStreamParamsSummary {
                eye_w: (r & 0xFFFF) as u32,
                eye_h: ((r >> 16) & 0xFFFF) as u32,
                refresh_hz: w,
                is_h264: (r & 2) != 0,
                bitrate_bps: now_ns,
            }),
            Some(r),
        );
        assert!(bs.eye_w >= 64 && bs.eye_w <= MAX_NVENC_EYE_WIDTH && bs.eye_w & 1 == 0);
        assert!(bs.eye_h >= 64 && bs.eye_h <= MAX_NVENC_EYE_HEIGHT && bs.eye_h & 1 == 0);
        assert!((1..=360).contains(&bs.fps));
        assert!((1..=500).contains(&bs.max_bitrate_mbps));

        // Corrupt VFS2 wire payloads (truncated records, huge u16 lens, invalid UTF-8)
        let wire_len = (r & 63) as usize;
        let mut wire = vec![0u8; wire_len];
        for (j, b) in wire.iter_mut().enumerate() {
            *b = ((next_u64() >> (j % 5 * 8)) & 0xFF) as u8;
        }
        write_host_vfs_readdir_prefix_into(&mut out);
        let mut first = true;
        append_host_vfs_readdir_page_into(&mut out, &wire, &mut first, |n| n.starts_with('.'));
        append_host_vfs_readdir_footer_into(&mut out, "vol0", false);
        assert!(out.starts_with("{\"entries\":["));

        let s_raw = match i % 5 {
            0 => "dock:run:0",
            1 => "dock:run:007",
            2 => "dock:run:999999999999999999999999",
            3 => "not-a-prefix",
            _ => "日本語:漢字:emoji🚀",
        };
        let _ = matches_prefixed_u64(s_raw, "dock:run:", r);
        let _ = copy_str_stack(s_raw, &mut stack);
    }
}

#[test]
fn steady_state_zero_alloc_canary() {
    let geom = DockGeometrySpec::DEFAULT;
    let glens = [6usize, 5, 3];
    let link_meta = LinkDialogMeta {
        sender_surface: 77,
        launch_id: 3,
        sender_name: "Writer",
        program: "Chrome",
        place: "docs.example.org",
        address: "https://docs.example.org/spec",
        ready: true,
    };
    let summary_view = VrRuntimeSummaryView {
        game_runs: true,
        eye_queue_overflows: 0,
        idr_requests_issued: 1,
        idr_requests_suppressed: 5,
        host_audio_skipped_frames: 0,
        game_audio_queue_overflows: 0,
        game_name: Some("Beat Saber"),
        game_owner_ids: Some((1, 42)),
        focus: true,
        tracking_samples: 12_000,
        eye_frames_submitted: 12_000,
        mic_packets_received: 600,
    };
    let readdir_page = make_readdir_wire_page(&[
        ("config.json", false, 512),
        ("saves", true, 0),
        (".hidden_key", false, 32),
        ("level01.dat", false, 16_384),
    ]);
    let mut json_out = String::with_capacity(1024);
    let mut child_buf = String::with_capacity(256);
    let mut hint_buf = String::with_capacity(64);
    let mut vol_stack = [0u8; 32];
    let guest_keys = [
        Some((5u64, Some(1u32))),
        Some((2u64, None)),
        None,
        Some((2u64, Some(4u32))),
        Some((9u64, None)),
        Some((1u64, Some(2u32))),
    ];

    // Pre-warm buffers once before zero-alloc measurement window.
    write_dock_desktop_hint_into(1, &mut hint_buf);
    write_vr_runtime_summary_json_into(&mut json_out, &summary_view);
    write_host_vfs_readdir_prefix_into(&mut json_out);
    let mut first = true;
    append_host_vfs_readdir_page_into(&mut json_out, &readdir_page, &mut first, |n| {
        n.starts_with('.')
    });
    append_host_vfs_readdir_footer_into(&mut json_out, "vol0", true);
    write_guest_folder_child_rel_into("jobs/42", "manifest.json", &mut child_buf);

    let (allocs, reallocs, bytes, acc) = measure_allocs(|| {
        let mut checksum = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..10_000u64 {
            let cx = compute_dock_icon_center_x(1920.0, &glens, 1, (i as usize) % 5, geom)
                .unwrap_or(0.0);
            checksum = checksum.wrapping_mul(31) ^ u64::from(cx.to_bits());

            let sorted = collect_sorted_guest_indices(guest_keys.len(), |idx| guest_keys[idx]);
            checksum = checksum.wrapping_mul(31) ^ (sorted.len() as u64);

            checksum ^= u64::from(matches_prefixed_u64("dock:run:42", "dock:run:", 42));
            write_dock_desktop_hint_into((i as usize) % 4, &mut hint_buf);
            checksum = checksum.wrapping_mul(31) ^ (hint_buf.len() as u64);

            if let Some((px, py)) = clamp_native_pointer_pos(400.5, 300.25, 1920, 1080) {
                checksum ^= u64::from(px ^ py);
            }

            let ok = link_dialog_cache_matches(
                (77, 3, true),
                (
                    "Writer",
                    "Chrome",
                    "docs.example.org",
                    "https://docs.example.org/spec",
                ),
                &link_meta,
            );
            checksum = checksum.wrapping_mul(31) ^ u64::from(ok);

            let b = notice_age_display_bucket(1_000_000_000, 1_000_000_000 + i * 1_000_000);
            checksum ^= b.value ^ u64::from(b.kind);

            let bs = compute_vr_bus_session_state(
                true,
                true,
                Some(VrStreamParamsSummary {
                    eye_w: 1832,
                    eye_h: 1920,
                    refresh_hz: 120.0,
                    is_h264: false,
                    bitrate_bps: 150_000_000,
                }),
                None,
            );
            checksum = checksum.wrapping_mul(31) ^ u64::from(bs.max_bitrate_mbps);

            write_vr_runtime_summary_json_into(&mut json_out, &summary_view);
            checksum ^= json_out.len() as u64;

            let v = copy_str_stack("vol0", &mut vol_stack).unwrap_or("");
            write_host_vfs_readdir_prefix_into(&mut json_out);
            let mut f = true;
            append_host_vfs_readdir_page_into(&mut json_out, &readdir_page, &mut f, |n| {
                n.starts_with('.')
            });
            append_host_vfs_readdir_footer_into(&mut json_out, v, true);
            checksum = checksum.wrapping_mul(31) ^ (json_out.len() as u64);

            write_guest_folder_child_rel_into("jobs/42", "manifest.json", &mut child_buf);
            checksum ^= child_buf.len() as u64;
        }
        checksum
    });

    assert_ne!(acc, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations, got ({allocs}, {reallocs}, {bytes})"
    );
}

#[derive(Clone, Copy)]
struct BenchRow {
    name: &'static str,
    speedup: f64,
    alloc_before: usize,
    alloc_after: usize,
    bytes_before: usize,
    bytes_after: usize,
}

fn run_paired_abab<FBase, FOpt>(
    name: &'static str,
    iters: usize,
    mut base: FBase,
    mut opt: FOpt,
) -> BenchRow
where
    FBase: FnMut() -> u64,
    FOpt: FnMut() -> u64,
{
    let _ = black_box(base());
    let _ = black_box(opt());

    let (a_base, _, b_base, h_base_0) = measure_allocs(|| {
        let mut h = 0u64;
        for _ in 0..iters.min(200) {
            h ^= base();
        }
        h
    });
    let (a_opt, _, b_opt, h_opt_0) = measure_allocs(|| {
        let mut h = 0u64;
        for _ in 0..iters.min(200) {
            h ^= opt();
        }
        h
    });
    assert_eq!(h_base_0, h_opt_0, "checksum mismatch in {name}");

    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut hb = 0u64;
    let mut ho = 0u64;
    for _pass in 0..2 {
        let t0 = Instant::now();
        for _ in 0..iters {
            hb ^= black_box(base());
        }
        base_ns += t0.elapsed().as_nanos();

        let t1 = Instant::now();
        for _ in 0..iters {
            ho ^= black_box(opt());
        }
        opt_ns += t1.elapsed().as_nanos();
    }
    assert_eq!(hb, ho, "timed checksum mismatch in {name}");
    let speedup = (base_ns as f64) / (opt_ns.max(1) as f64);
    BenchRow {
        name,
        speedup,
        alloc_before: a_base,
        alloc_after: a_opt,
        bytes_before: b_base,
        bytes_after: b_opt,
    }
}

#[test]
fn paired_abab_microbenchmarks() {
    #[cfg(not(debug_assertions))]
    let iters = (
        40_000usize,
        15_000usize,
        40_000usize,
        12_000usize,
        20_000usize,
    );
    #[cfg(debug_assertions)]
    let iters = (300usize, 200usize, 300usize, 150usize, 250usize);

    // 1. Dock icon center calculation: full Vec<Vec<String>> group build vs zero-alloc slot geometry.
    let geom = DockGeometrySpec::DEFAULT;
    let r1 = run_paired_abab(
        "dock::icon_center_x",
        iters.0,
        || {
            let groups = vec![
                vec![
                    String::from("dock:launcher"),
                    String::from("dock:files"),
                    String::from("dock:web"),
                    String::from("dock:settings"),
                    String::from("dock:term"),
                ],
                vec![
                    String::from("dock:run:10"),
                    String::from("dock:window:42"),
                    String::from("dock:container:steam"),
                ],
                vec![
                    String::from("dock:minimized:notes"),
                    String::from("dock:more"),
                ],
            ];
            let c = legacy_dock_center_x(1920.0, &groups, "dock:window:42").unwrap();
            u64::from(c.to_bits())
        },
        || {
            let lens = [5usize, 3, 2];
            let c = compute_dock_icon_center_x(1920.0, &lens, 1, 1, geom).unwrap();
            u64::from(c.to_bits())
        },
    );

    // 2. CommonGuest sort: Vec::collect+sort vs stack inline collect_sorted_guest_indices.
    let guests: [(u64, Option<u32>); 12] = [
        (5, Some(2)),
        (1, None),
        (5, Some(1)),
        (3, Some(8)),
        (2, None),
        (7, Some(3)),
        (4, Some(1)),
        (1, Some(9)),
        (6, None),
        (3, Some(2)),
        (8, Some(4)),
        (2, Some(7)),
    ];
    let r2 = run_paired_abab(
        "dock::sort_12_guests",
        iters.1,
        || {
            let mut v: Vec<(u64, Option<u32>, usize)> = guests
                .iter()
                .enumerate()
                .filter_map(|(i, &(s, l))| (i % 5 != 0).then_some((s, l, i)))
                .collect();
            v.sort_by_key(|&(s, l, _)| (s, l));
            v.iter()
                .fold(0u64, |acc, x| acc.wrapping_mul(31) ^ (x.2 as u64 + 1))
        },
        || {
            let sorted =
                collect_sorted_guest_indices(guests.len(), |i| (i % 5 != 0).then_some(guests[i]));
            sorted
                .iter()
                .fold(0u64, |acc, &idx| acc.wrapping_mul(31) ^ (idx as u64 + 1))
        },
    );

    // 3. VR bus session state calculation: direct vs cached copy check.
    let base_sum = Some(VrStreamParamsSummary {
        eye_w: 1832,
        eye_h: 1920,
        refresh_hz: 120.0,
        is_h264: false,
        bitrate_bps: 150_000_000,
    });
    let r3 = run_paired_abab(
        "vr::summary_json_into",
        iters.2 / 4,
        || {
            let view = VrRuntimeSummaryView {
                game_runs: true,
                eye_queue_overflows: 1,
                idr_requests_issued: 2,
                idr_requests_suppressed: 14,
                host_audio_skipped_frames: 0,
                game_audio_queue_overflows: 0,
                game_name: Some("Beat Saber"),
                game_owner_ids: Some((3, 99)),
                focus: true,
                tracking_samples: 45_000,
                eye_frames_submitted: 44_998,
                mic_packets_received: 900,
            };
            let s = legacy_summary_json(&view);
            fnv1a64(s.as_bytes())
        },
        || {
            thread_local! {
                static BUF: std::cell::RefCell<String> = std::cell::RefCell::new(String::with_capacity(512));
            }
            let view = VrRuntimeSummaryView {
                game_runs: true,
                eye_queue_overflows: 1,
                idr_requests_issued: 2,
                idr_requests_suppressed: 14,
                host_audio_skipped_frames: 0,
                game_audio_queue_overflows: 0,
                game_name: Some("Beat Saber"),
                game_owner_ids: Some((3, 99)),
                focus: true,
                tracking_samples: 45_000,
                eye_frames_submitted: 44_998,
                mic_packets_received: 900,
            };
            BUF.with(|b| {
                let mut out = b.borrow_mut();
                write_vr_runtime_summary_json_into(&mut out, &view);
                fnv1a64(out.as_bytes())
            })
        },
    );

    // 4. Storage VFS2 readdir JSON: Vec<String> FsDirEntry intermediate vs zero-alloc page stream.
    let big_entries: Vec<(String, bool, u64)> = (0..32)
        .map(|i| {
            let name = if i % 10 == 9 {
                format!(".secret_{i}")
            } else {
                format!("asset_chunk_{i:04}.bin")
            };
            (name, i % 4 == 0, (i as u64 + 1) * 4096)
        })
        .collect();
    let wire_refs: Vec<(&str, bool, u64)> = big_entries
        .iter()
        .map(|(n, d, s)| (n.as_str(), *d, *s))
        .collect();
    let big_page = make_readdir_wire_page(&wire_refs);
    struct OwnedDirEntry {
        name: String,
        is_dir: bool,
        size: u64,
    }
    let r4 = run_paired_abab(
        "vfs2::readdir_32_json",
        iters.3,
        || {
            let mut list = Vec::new();
            for e in cranos_runtime::storage_vfs_hotpath::iter_readdir_page(&big_page) {
                if !e.name.starts_with('.') {
                    list.push(OwnedDirEntry {
                        name: String::from(e.name),
                        is_dir: e.is_dir,
                        size: e.size,
                    });
                }
            }
            let mut out = String::with_capacity(96 + list.len() * 64);
            write_host_vfs_readdir_json(
                &mut out,
                "vol0",
                true,
                list.iter().map(|e| ReaddirWireEntry {
                    name: &e.name,
                    is_dir: e.is_dir,
                    size: e.size,
                }),
            );
            fnv1a64(out.as_bytes())
        },
        || {
            thread_local! {
                static OUT: std::cell::RefCell<String> = std::cell::RefCell::new(String::with_capacity(2048));
            }
            OUT.with(|o| {
                let mut out = o.borrow_mut();
                write_host_vfs_readdir_prefix_into(&mut out);
                let mut first = true;
                append_host_vfs_readdir_page_into(&mut out, &big_page, &mut first, |n| {
                    n.starts_with('.')
                });
                append_host_vfs_readdir_footer_into(&mut out, "vol0", true);
                fnv1a64(out.as_bytes())
            })
        },
    );

    // 5. Notice age bucket check vs full String age formatting.
    let r5 = run_paired_abab(
        "notices::age_bucket_check",
        iters.4,
        || {
            let a = age(1_000_000_000, 1_000_000_000 + 3 * 60_000_000_000);
            let b = age(1_000_000_000, 1_000_000_000 + 3 * 60_000_000_000 + 1_000);
            u64::from(a == b)
        },
        || {
            let b0 = notice_age_display_bucket(1_000_000_000, 1_000_000_000 + 3 * 60_000_000_000);
            let b1 = notice_age_display_bucket(
                1_000_000_000,
                1_000_000_000 + 3 * 60_000_000_000 + 1_000,
            );
            u64::from(b0 == b1)
        },
    );

    // Keep base_sum exercised so compiler doesn't fold away constant parameters trivially.
    assert_eq!(
        compute_vr_bus_session_state(true, true, base_sum, None).fps,
        120
    );

    for r in [r1, r2, r3, r4, r5] {
        println!(
            "BENCH {:<26} | speedup={:>6.2}x | allocs={}->{} | bytes={}->{}",
            r.name, r.speedup, r.alloc_before, r.alloc_after, r.bytes_before, r.bytes_after
        );
        assert_eq!(
            r.alloc_after, 0,
            "{} must perform 0 steady-state allocs",
            r.name
        );
        #[cfg(not(debug_assertions))]
        assert!(
            r.speedup >= 1.10,
            "{} expected speedup >= 1.10x, got {:.2}x",
            r.name,
            r.speedup
        );
    }
}
