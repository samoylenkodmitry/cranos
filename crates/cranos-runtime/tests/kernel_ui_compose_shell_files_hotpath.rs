#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::generated_app::{DiagnosticPhase, PreviewDiagnostic};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotBuf, ShellBarSlotEntry, ShellBarSlotKind, compose_needs_hydrate,
    compose_window_initial_x, crandesk_canvas_size, crandesk_clamp_viewport,
    crandesk_normalize_cursor, files_ui_can_preview_selection, files_ui_hidden_count,
    files_ui_normalize_crumbs_in_place, files_ui_progress_fraction, preview_diagnostic_string,
    shell_bar_slot_static_tag, shell_bar_title_cow, shell_calendar_x, shell_menu_popover_top,
    write_compose_tab_tag_into, write_crandesk_approve_status_into,
    write_crandesk_auth_status_into, write_crandesk_connected_status_into,
    write_crandesk_connecting_status_into, write_crandesk_found_hosts_status_into,
    write_crandesk_prefixed_status_into, write_crandesk_streaming_status_into,
    write_crandesk_usb_active_status_into, write_crandesk_usb_label_into,
    write_crandesk_usb_started_status_into, write_files_download_tag_into,
    write_preview_diagnostic_into, write_shell_bar_slot_tag_into,
};
use cranos_runtime::ui_frame_hotpath::write_truncated_bar_title_into;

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
fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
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
fn fnv_mix_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5)
}

#[test]
fn compose_rt_diagnostic_and_window_parity() {
    let phases = [
        DiagnosticPhase::Parse,
        DiagnosticPhase::Controls,
        DiagnosticPhase::Rights,
        DiagnosticPhase::FirstFrame,
        DiagnosticPhase::Interaction,
        DiagnosticPhase::Query,
        DiagnosticPhase::Commit,
    ];
    let mut scratch = String::with_capacity(128);
    for phase in phases {
        let d_plain = PreviewDiagnostic::new(phase, "script exceeded step budget");
        let expected_plain = format!("{d_plain}");
        write_preview_diagnostic_into(&mut scratch, &d_plain);
        assert_eq!(scratch, expected_plain);
        assert_eq!(preview_diagnostic_string(&d_plain), expected_plain);

        let d_ctrl =
            PreviewDiagnostic::new(phase, "permission denied: timer").with_control("btn_refresh");
        let expected_ctrl = format!("{d_ctrl}");
        write_preview_diagnostic_into(&mut scratch, &d_ctrl);
        assert_eq!(scratch, expected_ctrl);
        assert_eq!(preview_diagnostic_string(&d_ctrl), expected_ctrl);
    }

    for name in ["showcase", "clock-v2", "metrics_123", ""] {
        write_compose_tab_tag_into(&mut scratch, name);
        assert_eq!(scratch, format!("compose:{name}"));
    }

    for surface in [0u64, 1, 7, 8, 9, 15, 16, u64::MAX] {
        let expected = 120.0 + ((surface % 8) as f32) * 28.0;
        assert_eq!(compose_window_initial_x(surface), expected);
    }

    assert!(!compose_needs_hydrate("app", "app", 5, 5, 9, 9));
    assert!(compose_needs_hydrate("old", "app", 5, 5, 9, 9));
    assert!(compose_needs_hydrate("app", "app", 4, 5, 9, 9));
    assert!(compose_needs_hydrate("app", "app", 5, 5, 8, 9));
}

#[test]
fn shell_ui_bar_slots_and_layout_parity() {
    // Up to 5 slots stay strictly inline on the stack with zero heap allocations.
    let (sum_x, allocs, bytes) = measure_allocs(|| {
        let mut buf = ShellBarSlotBuf::new();
        assert!(buf.is_empty());
        assert!(buf.is_inline());
        for i in 0..5usize {
            let kind = match i {
                0 => ShellBarSlotKind::System,
                1 => ShellBarSlotKind::App,
                2 => ShellBarSlotKind::File,
                3 => ShellBarSlotKind::Edit,
                _ => ShellBarSlotKind::Window,
            };
            buf.push(ShellBarSlotEntry {
                kind,
                label: Cow::Borrowed("Item"),
                x: 6.0 + (i as f32) * 40.0,
            });
        }
        assert_eq!(buf.len(), 5);
        assert!(buf.is_inline());
        assert_eq!(buf.iter().len(), 5);
        assert_eq!(buf.get(1), Some((ShellBarSlotKind::App, "Item", 46.0)));
        let mut iter = buf.into_iter();
        assert_eq!(iter.len(), 5);
        let mut acc = 0.0f32;
        for (idx, entry) in iter.by_ref().enumerate() {
            assert_eq!(entry.x, 6.0 + (idx as f32) * 40.0);
            acc += entry.x;
        }
        acc
    });
    assert_eq!((allocs, bytes), (0, 0));
    assert!(sum_x > 0.0);

    // 6th slot spills transparently to Vec while preserving exact layout order and reusability.
    let mut spilled = ShellBarSlotBuf::new();
    for i in 0..10u32 {
        spilled.push(ShellBarSlotEntry {
            kind: ShellBarSlotKind::Host { owner: 7, index: i },
            label: Cow::Borrowed("HostMenu"),
            x: (i as f32) * 20.0,
        });
    }
    assert!(!spilled.is_inline());
    assert_eq!(spilled.len(), 10);
    assert_eq!(spilled.iter().len(), 10);
    let mut seen = Vec::new();
    spilled.drain_into(|e| seen.push(e.kind));
    assert!(spilled.is_empty());
    assert_eq!(seen.len(), 10);
    for (i, k) in seen.iter().enumerate() {
        assert_eq!(
            *k,
            ShellBarSlotKind::Host {
                owner: 7,
                index: i as u32
            }
        );
    }

    // Bit-exact title truncation parity + zero-alloc Borrowed fast path.
    let mut expected = String::new();
    for title in [
        "",
        "Files",
        "Settings",
        "1234567890123456789012345678901",
        "12345678901234567890123456789012",
        "123456789012345678901234567890123456",
        "日本語アプリケーション名テスト",
        "🚀CranOS✨Desktop🔥Window⚡123456789012345678901234567890",
    ] {
        for max_chars in [0usize, 1, 5, 16, 32] {
            write_truncated_bar_title_into(&mut expected, title, max_chars);
            let actual = shell_bar_title_cow(Cow::Borrowed(title), max_chars);
            assert_eq!(
                &*actual,
                expected.as_str(),
                "title={title:?} max={max_chars}"
            );
            if max_chars > 0 && title.chars().count() < max_chars {
                assert!(matches!(actual, Cow::Borrowed(_)));
            }
        }
    }

    // Slot tag writers.
    let mut tag = String::new();
    for (kind, expect_static, expect_str) in [
        (ShellBarSlotKind::System, Some("bar:system"), "bar:system"),
        (ShellBarSlotKind::App, Some("bar:app"), "bar:app"),
        (ShellBarSlotKind::File, Some("bar:file"), "bar:file"),
        (ShellBarSlotKind::Edit, Some("bar:edit"), "bar:edit"),
        (
            ShellBarSlotKind::Container,
            Some("bar:container"),
            "bar:container",
        ),
        (ShellBarSlotKind::Window, Some("bar:window"), "bar:window"),
        (
            ShellBarSlotKind::Host { owner: 9, index: 3 },
            None,
            "bar:menu:3",
        ),
    ] {
        assert_eq!(shell_bar_slot_static_tag(kind), expect_static);
        write_shell_bar_slot_tag_into(&mut tag, kind);
        assert_eq!(tag, expect_str);
    }

    assert_eq!(shell_menu_popover_top(1080.0, 64.0, 200.0), 816.0);
    assert_eq!(shell_menu_popover_top(f32::NAN, 64.0, 200.0), 0.0);
    assert_eq!(shell_calendar_x(1920.0, 260.0, 6.0), 1654.0);
    assert_eq!(shell_calendar_x(1920.0, f32::INFINITY, 6.0), 0.0);
}

#[test]
fn files_ui_helpers_and_crumbs_parity() {
    assert!(!files_ui_can_preview_selection("", 0));
    assert!(!files_ui_can_preview_selection("", 1));
    assert!(files_ui_can_preview_selection("/vol0/a.txt", 0));
    assert!(files_ui_can_preview_selection("/vol0/a.txt", 1));
    assert!(!files_ui_can_preview_selection("/vol0/a.txt", 2));

    assert_eq!(files_ui_progress_fraction(0, 0), None);
    assert_eq!(files_ui_progress_fraction(50, 100), Some(0.5));
    assert_eq!(files_ui_progress_fraction(200, 100), Some(1.0));
    assert_eq!(files_ui_hidden_count(10, 4), 6);
    assert_eq!(files_ui_hidden_count(3, 10), 0);

    let mut tag = String::new();
    for idx in [0usize, 1, 7, 42, 1024] {
        write_files_download_tag_into(&mut tag, idx);
        assert_eq!(tag, format!("files:downloads:{idx}"));
    }

    let mut crumbs = vec![
        (String::from("vol0"), String::from("vol0:/")),
        (String::from(".Trash"), String::from("vol0:/.Trash")),
        (String::from("files"), String::from("vol0:/.Trash/files")),
        (
            String::from("docs"),
            String::from("vol0:/.Trash/files/docs"),
        ),
    ];
    files_ui_normalize_crumbs_in_place(&mut crumbs, "Linux Disk", true);
    assert_eq!(
        crumbs,
        vec![
            (String::from("Linux Disk"), String::from("vol0:/")),
            (String::from("Trash"), String::from("vol0:/.Trash/files")),
            (
                String::from("docs"),
                String::from("vol0:/.Trash/files/docs")
            ),
        ]
    );

    let mut empty: Vec<(String, String)> = Vec::new();
    files_ui_normalize_crumbs_in_place(&mut empty, "Files", true);
    assert!(empty.is_empty());
}

#[test]
fn crandesk_status_writers_and_viewer_math_parity() {
    let mut out = String::new();
    let ip = [192, 168, 1, 42];
    let port = 5942u16;

    write_crandesk_connecting_status_into(&mut out, "StudioMac", ip, port);
    assert_eq!(
        out,
        format!(
            "Connecting to {} ({}.{}.{}.{}:{})...",
            "StudioMac", ip[0], ip[1], ip[2], ip[3], port
        )
    );

    write_crandesk_usb_active_status_into(&mut out, "Pixel 9", ip, port);
    assert_eq!(
        out,
        format!(
            "USB Android '{}' host active at {}.{}.{}.{}:{} — connecting...",
            "Pixel 9", ip[0], ip[1], ip[2], ip[3], port
        )
    );

    write_crandesk_usb_started_status_into(&mut out, "Pixel 9", port);
    assert_eq!(
        out,
        format!(
            "USB Android '{}' host started on :{} (connect phone to LAN Wi-Fi, then click Scan)",
            "Pixel 9", port
        )
    );

    write_crandesk_prefixed_status_into(&mut out, "USB Android launch failed: ", "timeout");
    assert_eq!(out, "USB Android launch failed: timeout");

    write_crandesk_prefixed_status_into(&mut out, "USB ADB failed: ", "disconnected");
    assert_eq!(out, "USB ADB failed: disconnected");

    write_crandesk_prefixed_status_into(&mut out, "Connect failed: ", "ECONNREFUSED");
    assert_eq!(out, "Connect failed: ECONNREFUSED");

    write_crandesk_prefixed_status_into(&mut out, "Host rejected connection: ", "denied");
    assert_eq!(out, "Host rejected connection: denied");

    for n in [0usize, 1, 2, 16] {
        write_crandesk_found_hosts_status_into(&mut out, n);
        assert_eq!(out, format!("Found {n} CranDesk host(s)"));
    }

    write_crandesk_auth_status_into(&mut out, "Workstation");
    assert_eq!(out, "Authenticating with Workstation...");

    write_crandesk_approve_status_into(&mut out, "Workstation");
    assert_eq!(out, "Approve CranOS on 'Workstation' to begin streaming...");

    write_crandesk_connected_status_into(&mut out, "Workstation");
    assert_eq!(out, "Connected to 'Workstation' — starting stream...");

    write_crandesk_streaming_status_into(&mut out, "Workstation");
    assert_eq!(out, "Streaming 'Workstation' (Tiles)");

    write_crandesk_usb_label_into(&mut out, Some("2G0YC1ZF800123"));
    assert_eq!(out, "USB Android (2G0YC1ZF800123)");
    write_crandesk_usb_label_into(&mut out, Some(""));
    assert_eq!(out, "USB Android (Ready)");
    write_crandesk_usb_label_into(&mut out, None);
    assert_eq!(out, "USB Android");

    assert_eq!(crandesk_normalize_cursor(960, 1920), 0.5);
    assert_eq!(crandesk_normalize_cursor(-50, 1920), 0.0);
    assert_eq!(crandesk_normalize_cursor(5000, 1920), 1.0);
    assert_eq!(crandesk_normalize_cursor(100, 0), 0.0);

    assert_eq!(
        crandesk_clamp_viewport(960.0, 640.0, 32.0, 34.0),
        (960, 574)
    );
    assert_eq!(
        crandesk_clamp_viewport(100.0, 100.0, 32.0, 34.0),
        (320, 200)
    );
    assert_eq!(
        crandesk_clamp_viewport(3840.0, 2160.0, 32.0, 34.0),
        (1920, 1200)
    );
    assert_eq!(
        crandesk_clamp_viewport(f32::NAN, f32::INFINITY, 32.0, 34.0),
        (320, 200)
    );

    assert_eq!(
        crandesk_canvas_size(960.0, 640.0, 32.0, 34.0),
        (960.0, 574.0)
    );
    assert_eq!(
        crandesk_canvas_size(120.0, 100.0, 32.0, 34.0),
        (320.0, 180.0)
    );
    assert_eq!(
        crandesk_canvas_size(f32::NAN, f32::NEG_INFINITY, 32.0, 34.0),
        (320.0, 180.0)
    );
}

#[test]
fn adversarial_ui_hotpath_probes_768() {
    let mut s = String::with_capacity(256);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let weird_floats = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e20,
        -1e20,
        420.5,
        3840.0,
    ];
    let phases = [
        DiagnosticPhase::Parse,
        DiagnosticPhase::Controls,
        DiagnosticPhase::Rights,
        DiagnosticPhase::FirstFrame,
        DiagnosticPhase::Interaction,
        DiagnosticPhase::Query,
        DiagnosticPhase::Commit,
    ];

    let mut total_probes = 0usize;
    for i in 0..768usize {
        let r = next_u64();
        let w = weird_floats[i % weird_floats.len()];
        let h = weird_floats[(i * 7 + 3) % weird_floats.len()];

        let (vw, vh) = crandesk_clamp_viewport(w, h, 32.0, 34.0);
        assert!((320..=1920).contains(&vw));
        assert!((200..=1200).contains(&vh));

        let (cw, ch) = crandesk_canvas_size(w, h, 32.0, 34.0);
        assert!(cw.is_finite() && cw >= 320.0);
        assert!(ch.is_finite() && ch >= 180.0);

        let cur = crandesk_normalize_cursor((r as i32).wrapping_sub(500), (r >> 32) as u32);
        assert!(cur.is_finite() && (0.0..=1.0).contains(&cur));

        let top = shell_menu_popover_top(h, 64.0, w);
        assert!(top.is_finite());
        let cal_x = shell_calendar_x(w, 260.0, h);
        assert!(cal_x.is_finite());

        let frac = files_ui_progress_fraction(r, (r >> 16) & 0xFFFF);
        if let Some(f) = frac {
            assert!(f.is_finite() && (0.0..=1.0).contains(&f));
        }
        let _ = files_ui_hidden_count((r & 0xFF) as usize, ((r >> 8) & 0xFF) as usize);

        let diag = if i.is_multiple_of(2) {
            PreviewDiagnostic::new(phases[i % phases.len()], "err")
        } else {
            PreviewDiagnostic::new(phases[i % phases.len()], "err").with_control("ctrl")
        };
        write_preview_diagnostic_into(&mut s, &diag);
        assert!(s.starts_with("[preview:"));

        let mut buf = ShellBarSlotBuf::new();
        let n_slots = i % 11;
        for slot_i in 0..n_slots {
            buf.push(ShellBarSlotEntry {
                kind: ShellBarSlotKind::Host {
                    owner: r,
                    index: slot_i as u32,
                },
                label: Cow::Borrowed("M"),
                x: slot_i as f32,
            });
        }
        assert_eq!(buf.len(), n_slots);
        assert_eq!(buf.is_inline(), n_slots <= 5);
        assert_eq!(buf.into_iter().count(), n_slots);

        let ip = [
            (r & 0xFF) as u8,
            ((r >> 8) & 0xFF) as u8,
            ((r >> 16) & 0xFF) as u8,
            ((r >> 24) & 0xFF) as u8,
        ];
        write_crandesk_connecting_status_into(&mut s, "H", ip, (r >> 32) as u16);
        assert!(s.starts_with("Connecting to "));
        write_files_download_tag_into(&mut s, i);
        assert!(s.starts_with("files:downloads:"));

        total_probes += 1;
    }
    assert_eq!(total_probes, 768);
}

#[test]
fn steady_state_zero_alloc_canary_12000_cycles() {
    let mut scratch = String::with_capacity(256);
    let diag_plain = PreviewDiagnostic::rights("timer permission not granted");
    let diag_ctrl = PreviewDiagnostic::interaction(Some(String::from("btn_ok")), "step limit");
    let mut crumbs = vec![
        (String::with_capacity(32), String::from("vol0:/")),
        (String::with_capacity(32), String::from("vol0:/docs")),
    ];

    // Warm up scratch buffers once before measuring.
    write_preview_diagnostic_into(&mut scratch, &diag_ctrl);
    write_crandesk_usb_started_status_into(&mut scratch, "Pixel 9 Pro", 5942);
    files_ui_normalize_crumbs_in_place(&mut crumbs, "Linux Disk", false);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..12_000u64 {
            let mut bar = ShellBarSlotBuf::new();
            bar.push(ShellBarSlotEntry {
                kind: ShellBarSlotKind::System,
                label: Cow::Borrowed(""),
                x: 6.0,
            });
            let app_title = shell_bar_title_cow(Cow::Borrowed("Files"), 32);
            bar.push(ShellBarSlotEntry {
                kind: ShellBarSlotKind::App,
                label: app_title,
                x: 34.0,
            });
            bar.push(ShellBarSlotEntry {
                kind: ShellBarSlotKind::Container,
                label: Cow::Borrowed("Container"),
                x: 92.0,
            });
            bar.push(ShellBarSlotEntry {
                kind: ShellBarSlotKind::Window,
                label: Cow::Borrowed("Window"),
                x: 170.0,
            });
            for entry in bar {
                write_shell_bar_slot_tag_into(&mut scratch, entry.kind);
                h = fnv_mix(h, scratch.as_bytes());
                h = fnv_mix(h, entry.label.as_bytes());
                h = fnv_mix_u64(h, entry.x.to_bits() as u64);
            }

            write_preview_diagnostic_into(
                &mut scratch,
                if i.is_multiple_of(2) {
                    &diag_plain
                } else {
                    &diag_ctrl
                },
            );
            h = fnv_mix(h, scratch.as_bytes());

            write_compose_tab_tag_into(&mut scratch, "showcase");
            h = fnv_mix(h, scratch.as_bytes());

            write_files_download_tag_into(&mut scratch, (i & 7) as usize);
            h = fnv_mix(h, scratch.as_bytes());

            files_ui_normalize_crumbs_in_place(&mut crumbs, "Linux Disk", false);
            h = fnv_mix(h, crumbs[0].0.as_bytes());

            let ip = [192, 168, 1, (i & 0xFF) as u8];
            write_crandesk_connecting_status_into(&mut scratch, "StudioMac", ip, 5942);
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_usb_active_status_into(&mut scratch, "Pixel 9", ip, 5942);
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_usb_started_status_into(&mut scratch, "Pixel 9", 5942);
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_prefixed_status_into(&mut scratch, "Connect failed: ", "timeout");
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_found_hosts_status_into(&mut scratch, (i & 15) as usize);
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_auth_status_into(&mut scratch, "StudioMac");
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_approve_status_into(&mut scratch, "StudioMac");
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_connected_status_into(&mut scratch, "StudioMac");
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_streaming_status_into(&mut scratch, "StudioMac");
            h = fnv_mix(h, scratch.as_bytes());
            write_crandesk_usb_label_into(&mut scratch, Some("2G0YC1ZF800123"));
            h = fnv_mix(h, scratch.as_bytes());

            let wx = compose_window_initial_x(i);
            let top = shell_menu_popover_top(1080.0, 64.0, 180.0);
            let cal_x = shell_calendar_x(1920.0, 260.0, 6.0);
            let (vw, vh) = crandesk_clamp_viewport(960.0 + (i & 31) as f32, 640.0, 32.0, 34.0);
            let (cw, ch) = crandesk_canvas_size(960.0, 640.0, 32.0, 34.0);
            let nx = crandesk_normalize_cursor((i & 1023) as i32, 1920);
            let can_prev = files_ui_can_preview_selection("/vol0/doc.md", (i & 1) as usize);
            let hid = files_ui_hidden_count(32, 20);
            let frac = files_ui_progress_fraction(i & 1023, 1024).unwrap_or(0.0);
            let hyd = compose_needs_hydrate("showcase", "showcase", i, i, 1, 1);

            h = fnv_mix_u64(
                h,
                u64::from(wx.to_bits())
                    ^ u64::from(top.to_bits())
                    ^ u64::from(cal_x.to_bits())
                    ^ (u64::from(vw) << 16)
                    ^ u64::from(vh)
                    ^ u64::from(cw.to_bits())
                    ^ u64::from(ch.to_bits())
                    ^ u64::from(nx.to_bits())
                    ^ u64::from(can_prev)
                    ^ (hid as u64)
                    ^ u64::from(frac.to_bits())
                    ^ u64::from(hyd),
            );
        }
        h
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state 60 Hz UI canary must allocate 0 bytes across 12,000 cycles"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    const ITERS: usize = 20_000;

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
        assert_eq!(hb1, hb2, "{name}: baseline determinism mismatch");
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

    // Bench 1: 60 Hz menu-bar slot layout (ShellBarSlotBuf + Cow::Borrowed vs Vec + String::from).
    let front_titles = ["Files", "Models", "Settings", "CranDesk"];
    run_abab(
        "shell_bar_slots_60hz_stack_vs_vec",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let title = black_box(front_titles[i & 3]);
                let mut v: Vec<(ShellBarSlotKind, String, f32)> = Vec::with_capacity(4);
                v.push((ShellBarSlotKind::System, String::new(), 6.0));
                let mut app_name = String::with_capacity(title.len().min(36) + 3);
                write_truncated_bar_title_into(&mut app_name, title, 32);
                v.push((ShellBarSlotKind::App, app_name, 34.0));
                v.push((ShellBarSlotKind::Container, String::from("Container"), 94.0));
                v.push((ShellBarSlotKind::Window, String::from("Window"), 172.0));
                for (kind, label, x) in v {
                    h = fnv_mix(h, label.as_bytes());
                    h = fnv_mix_u64(
                        h,
                        u64::from(x.to_bits()) ^ (kind == ShellBarSlotKind::App) as u64,
                    );
                }
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            let mut buf = ShellBarSlotBuf::new();
            for i in 0..ITERS {
                let title = black_box(front_titles[i & 3]);
                buf.clear();
                buf.push_static(ShellBarSlotKind::System, "", 6.0);
                buf.push(ShellBarSlotEntry {
                    kind: ShellBarSlotKind::App,
                    label: shell_bar_title_cow(Cow::Borrowed(title), 32),
                    x: 34.0,
                });
                buf.push_static(ShellBarSlotKind::Container, "Container", 94.0);
                buf.push_static(ShellBarSlotKind::Window, "Window", 172.0);
                for (kind, label, x) in buf.iter() {
                    h = fnv_mix(h, label.as_bytes());
                    h = fnv_mix_u64(
                        h,
                        u64::from(x.to_bits()) ^ (kind == ShellBarSlotKind::App) as u64,
                    );
                }
            }
            h
        },
    );

    // Bench 2: compose_rt PreviewDiagnostic + tab tag formatting vs core::fmt to_string/format!.
    let diag_a = PreviewDiagnostic::rights("sensor 'temp_cpu' requires explicit grant");
    let diag_b = PreviewDiagnostic::interaction(Some(String::from("btn_sync")), "step limit");
    let app_names = ["showcase", "monitor", "notes", "studio"];
    let mut diag_scratch = String::with_capacity(128);
    let mut tag_scratch = String::with_capacity(32);
    run_abab(
        "compose_preview_diag_and_tab_tags",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let d = black_box(if i.is_multiple_of(2) {
                    &diag_a
                } else {
                    &diag_b
                });
                let app = black_box(app_names[i & 3]);
                let ds = d.to_string();
                let ts = format!("compose:{app}");
                h = fnv_mix(h, ds.as_bytes());
                h = fnv_mix(h, ts.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let d = black_box(if i.is_multiple_of(2) {
                    &diag_a
                } else {
                    &diag_b
                });
                let app = black_box(app_names[i & 3]);
                write_preview_diagnostic_into(&mut diag_scratch, d);
                write_compose_tab_tag_into(&mut tag_scratch, app);
                h = fnv_mix(h, diag_scratch.as_bytes());
                h = fnv_mix(h, tag_scratch.as_bytes());
            }
            h
        },
    );

    // Bench 3: crandesk_app status transitions + USB Android label vs format!.
    let hosts = ["StudioMac", "Workstation", "Pixel 9", "BuildBox"];
    let serials = [Some("2G0YC1ZF800123"), Some(""), None, Some("R5CR819X")];
    let mut status_scratch = String::with_capacity(160);
    run_abab(
        "crandesk_status_and_usb_label_fmt",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let host = black_box(hosts[i & 3]);
                let ip = black_box([192u8, 168, 1, (i & 255) as u8]);
                let port = black_box(5942u16);
                let s1 = format!(
                    "Connecting to {} ({}.{}.{}.{}:{})...",
                    host, ip[0], ip[1], ip[2], ip[3], port
                );
                let s2 = format!("Found {} CranDesk host(s)", (i & 7) + 1);
                let s3 = format!("Streaming '{}' (Tiles)", host);
                let s4 = match black_box(serials[i & 3]) {
                    Some(ser) if !ser.is_empty() => format!("USB Android ({ser})"),
                    Some(_) => String::from("USB Android (Ready)"),
                    None => String::from("USB Android"),
                };
                h = fnv_mix(h, s1.as_bytes());
                h = fnv_mix(h, s2.as_bytes());
                h = fnv_mix(h, s3.as_bytes());
                h = fnv_mix(h, s4.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let host = black_box(hosts[i & 3]);
                let ip = black_box([192u8, 168, 1, (i & 255) as u8]);
                let port = black_box(5942u16);
                write_crandesk_connecting_status_into(&mut status_scratch, host, ip, port);
                h = fnv_mix(h, status_scratch.as_bytes());
                write_crandesk_found_hosts_status_into(&mut status_scratch, (i & 7) + 1);
                h = fnv_mix(h, status_scratch.as_bytes());
                write_crandesk_streaming_status_into(&mut status_scratch, host);
                h = fnv_mix(h, status_scratch.as_bytes());
                write_crandesk_usb_label_into(&mut status_scratch, black_box(serials[i & 3]));
                h = fnv_mix(h, status_scratch.as_bytes());
            }
            h
        },
    );

    // Bench 4: files_ui download tag + multi-selection preview gate + crumb root rename.
    let mut dl_tag = String::with_capacity(32);
    let mut crumbs_fast = vec![
        (String::with_capacity(32), String::from("vol0:/")),
        (String::with_capacity(32), String::from("vol0:/docs")),
    ];
    let sel_path = String::from("vol0:/docs/quarterly-report-2026.pdf");
    run_abab(
        "files_ui_crumbs_tags_and_preview_gate",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let sel_count = black_box((i & 3) + 1);
                let tag = format!("files:downloads:{}", i & 15);
                let cloned = sel_path.clone();
                let preview = if sel_count <= 1 && !cloned.is_empty() {
                    cloned.len() as u64
                } else {
                    0
                };
                let root_name = String::from("Linux Disk");
                h = fnv_mix(h, tag.as_bytes());
                h = fnv_mix(h, root_name.as_bytes());
                h = fnv_mix_u64(h, preview);
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let sel_count = black_box((i & 3) + 1);
                write_files_download_tag_into(&mut dl_tag, i & 15);
                let preview = if files_ui_can_preview_selection(&sel_path, sel_count) {
                    sel_path.len() as u64
                } else {
                    0
                };
                files_ui_normalize_crumbs_in_place(&mut crumbs_fast, "Linux Disk", false);
                h = fnv_mix(h, dl_tag.as_bytes());
                h = fnv_mix(h, crumbs_fast[0].0.as_bytes());
                h = fnv_mix_u64(h, preview);
            }
            h
        },
    );

    // Bench 5: 60 Hz window drag, popover placement, slot tags & remote viewer math.
    let mut slot_tag = String::with_capacity(32);
    let kinds = [
        ShellBarSlotKind::System,
        ShellBarSlotKind::App,
        ShellBarSlotKind::Window,
        ShellBarSlotKind::Host { owner: 1, index: 2 },
    ];
    run_abab(
        "ui_60hz_window_drag_and_viewer_math",
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let kind = black_box(kinds[i & 3]);
                let tag = match kind {
                    ShellBarSlotKind::System => String::from("bar:system"),
                    ShellBarSlotKind::App => String::from("bar:app"),
                    ShellBarSlotKind::File => String::from("bar:file"),
                    ShellBarSlotKind::Edit => String::from("bar:edit"),
                    ShellBarSlotKind::Container => String::from("bar:container"),
                    ShellBarSlotKind::Window => String::from("bar:window"),
                    ShellBarSlotKind::Host { index, .. } => format!("bar:menu:{index}"),
                };
                let wx = 120.0 + ((i as u64 % 8) as f32) * 28.0;
                let (vw, vh) = (
                    ((960.0 + (i & 31) as f32).round() as u32).clamp(320, 1920),
                    ((640.0f32 - 32.0 - 34.0).round() as u32).clamp(200, 1200),
                );
                let nx = ((i & 1023) as f32 / 1920.0).clamp(0.0, 1.0);
                h = fnv_mix(h, tag.as_bytes());
                h = fnv_mix_u64(
                    h,
                    u64::from(wx.to_bits())
                        ^ (u64::from(vw) << 16)
                        ^ u64::from(vh)
                        ^ u64::from(nx.to_bits()),
                );
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..ITERS {
                let kind = black_box(kinds[i & 3]);
                let tag_str: &str = match shell_bar_slot_static_tag(kind) {
                    Some(s) => s,
                    None => {
                        write_shell_bar_slot_tag_into(&mut slot_tag, kind);
                        slot_tag.as_str()
                    }
                };
                let wx = compose_window_initial_x(i as u64);
                let (vw, vh) = crandesk_clamp_viewport(960.0 + (i & 31) as f32, 640.0, 32.0, 34.0);
                let nx = crandesk_normalize_cursor((i & 1023) as i32, 1920);
                h = fnv_mix(h, tag_str.as_bytes());
                h = fnv_mix_u64(
                    h,
                    u64::from(wx.to_bits())
                        ^ (u64::from(vw) << 16)
                        ^ u64::from(vh)
                        ^ u64::from(nx.to_bits()),
                );
            }
            h
        },
    );
}
