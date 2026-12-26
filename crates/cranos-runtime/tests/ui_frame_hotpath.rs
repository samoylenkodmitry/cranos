use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::ui_frame_hotpath::{
    ModelActivityKind, ReportMarkKind, clip_control_rect, full_path_cow,
    normalized_path_starts_with_root, path_matches_entry, report_line_mark, workspace_number_str,
    write_cores_summary_into, write_display_mode_into, write_drawing_stats_into,
    write_gigabytes_into, write_guest_name_into, write_ipv4_into, write_keyboard_pill_into,
    write_mac_lower_into, write_model_activity_into, write_percent_into, write_prefixed_u64_into,
    write_scoped_auto_key_into, write_scoped_key_into, write_truncated_bar_title_into,
    write_workspace_label_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOCS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let count = THREAD_ALLOCS.with(|n| n.get());
    (count, res)
}

fn ref_truncate_bar_title(name: &str, max_chars: usize) -> String {
    let mut out: String = name.chars().take(max_chars).collect();
    if out.chars().count() == max_chars {
        out.push('…');
    }
    out
}

fn ref_full_path(path: &str, is_stick_fn: impl Fn(&str) -> bool) -> String {
    if let Some((vol, rest)) = path.split_once(":/")
        && is_stick_fn(vol)
    {
        return format!("/{vol}/{rest}");
    }
    for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
        if let Some(rest) = path.strip_prefix(short)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            return format!("{full}{rest}");
        }
    }
    String::from(path)
}

fn ref_volume_matches(path: &str, root: &str, is_stick_fn: impl Fn(&str) -> bool) -> bool {
    let here = format!(
        "{}/",
        ref_full_path(path, is_stick_fn).trim_end_matches('/')
    );
    here.starts_with(&format!("{}/", root.trim_end_matches('/')))
}

fn ref_path_matches_entry(base_dir: &str, entry_name: &str, target_path: &str) -> bool {
    format!("{}/{}", base_dir.trim_end_matches('/'), entry_name) == target_path
}

fn ref_model_activity(activity: ModelActivityKind) -> String {
    match activity {
        ModelActivityKind::Loading {
            done_bytes,
            total_bytes,
        } => {
            let percent = done_bytes * 100 / total_bytes.max(1);
            format!("Loading {percent} %")
        }
        ModelActivityKind::Cooling => String::from("Waiting for GPU to cool"),
        ModelActivityKind::ToolPrefill { done, total } => format!("Tool {done}/{total}"),
        ModelActivityKind::ReadingBusy { done, total } => {
            format!("Reading {done}/{total} (busy cores, Esc to cancel)")
        }
        ModelActivityKind::Reading { done, total } => format!("Reading {done}/{total}"),
        ModelActivityKind::WritingBusy => String::from("Writing (busy cores, Esc to cancel)"),
        ModelActivityKind::WritingRate { tok_per_sec_x10 } => {
            let tenths = format!("{}.{}", tok_per_sec_x10 / 10, tok_per_sec_x10 % 10);
            format!("Writing, {tenths} tok/s")
        }
        ModelActivityKind::Writing => String::from("Writing"),
    }
}

fn ref_keyboard_pill(
    layout_name: &str,
    layout_short: &str,
    can_switch: bool,
    caps_lock: bool,
) -> Option<(String, String)> {
    let mut words = Vec::new();
    if can_switch {
        words.push(layout_short);
    }
    if caps_lock {
        words.push("Caps");
    }
    if words.is_empty() {
        return None;
    }
    Some((format!("Keyboard layout: {layout_name}"), words.join(" ")))
}

fn ref_gigabytes(mib: u64) -> String {
    if mib < 10 * 1024 {
        format!("{mib} MB")
    } else {
        format!("{} GB", (mib + 512) / 1024)
    }
}

fn ref_scoped_auto_key(prefix: &[String], kind: &str, seq: u32) -> String {
    if prefix.is_empty() {
        format!("{kind}#{seq}")
    } else {
        format!("{}/{kind}#{seq}", prefix.join("/"))
    }
}

fn ref_scoped_key(prefix: &[String], raw: &str) -> String {
    if prefix.is_empty() {
        String::from(raw)
    } else {
        format!("{}/{raw}", prefix.join("/"))
    }
}

#[test]
fn parity_zero_alloc_and_adversarial_edge_cases() {
    // Canary: verify our thread-local allocator counter actually observes real allocations.
    let (canary_allocs, _) = count_thread_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(64);
        black_box(v.len())
    });
    assert!(
        canary_allocs >= 1,
        "allocator canary must observe at least 1 allocation"
    );

    let mut buf = String::with_capacity(256);
    let mut buf2 = String::with_capacity(128);

    // 1. Menu-bar title truncation parity across ASCII, multibyte UTF-8, emojis, and boundary lengths.
    let title_cases = [
        "",
        "Files",
        "1234567890123456789012345678901",
        "12345678901234567890123456789012",
        "12345678901234567890123456789012345",
        "日本語の長いウィンドウタイトルテスト用の文字列をここに書く😀🚀🎉✨",
        "éééééééééééééééééééééééééééééééé",
    ];
    for &t in &title_cases {
        for max_c in [0, 1, 5, 31, 32, 64] {
            write_truncated_bar_title_into(&mut buf, t, max_c);
            assert_eq!(
                buf,
                ref_truncate_bar_title(t, max_c),
                "title={t:?} max={max_c}"
            );
        }
    }

    // 2. Model activity & keyboard pill & workspace & guest name parity.
    let activities = [
        ModelActivityKind::Loading {
            done_bytes: 0,
            total_bytes: 0,
        },
        ModelActivityKind::Loading {
            done_bytes: 12_345,
            total_bytes: 50_000,
        },
        ModelActivityKind::Cooling,
        ModelActivityKind::ToolPrefill {
            done: 128,
            total: 512,
        },
        ModelActivityKind::ReadingBusy {
            done: 64,
            total: 256,
        },
        ModelActivityKind::Reading {
            done: 12,
            total: 12,
        },
        ModelActivityKind::WritingBusy,
        ModelActivityKind::WritingRate {
            tok_per_sec_x10: 193,
        },
        ModelActivityKind::WritingRate { tok_per_sec_x10: 5 },
        ModelActivityKind::Writing,
    ];
    for act in activities {
        write_model_activity_into(&mut buf, act);
        assert_eq!(buf, ref_model_activity(act));
    }

    for can_switch in [false, true] {
        for caps in [false, true] {
            let shown = write_keyboard_pill_into(&mut buf, &mut buf2, "US", "US", can_switch, caps);
            let expected = ref_keyboard_pill("US", "US", can_switch, caps);
            assert_eq!(shown, expected.is_some());
            if let Some((en, ev)) = expected {
                assert_eq!(buf, en);
                assert_eq!(buf2, ev);
            }
        }
    }

    for ws in 0..=20u8 {
        write_workspace_label_into(&mut buf, ws);
        assert_eq!(buf, format!("{}", ws + 1));
        if ws < 16 {
            assert_eq!(workspace_number_str(ws), Some(buf.as_str()));
        } else {
            assert_eq!(workspace_number_str(ws), None);
        }
    }

    write_percent_into(&mut buf, 97);
    assert_eq!(buf, "97 %");
    write_prefixed_u64_into(&mut buf, "bar:menu:", 42);
    assert_eq!(buf, "bar:menu:42");

    for (app, title, want) in [
        ("Firefox", "", "Firefox"),
        ("Firefox", "firefox", "Firefox"),
        ("", "Untitled", "Untitled"),
        ("Firefox", "Docs", "Firefox — Docs"),
    ] {
        write_guest_name_into(&mut buf, app, title);
        assert_eq!(buf, want);
    }

    // 3. Files browser zero-alloc path matching and volume root matching.
    let is_stick = |v: &str| v.starts_with("usb");
    let paths = [
        "",
        "/",
        "///",
        "/data",
        "/data/",
        "/data/Documents",
        "/data0",
        "/data0/Photos",
        "/data01/other",
        "/esp",
        "/esp/",
        "/esp/EFI/cranos",
        "/esp0/EFI",
        "/esp01/other",
        "vol0:/",
        "vol0:",
        "vol0:/home/user/файлы",
        "vol10:/etc",
        "usb0:/",
        "usb0:///",
        "usb0:/DCIM/IMG_001.JPG",
        "usb1:/notes.txt",
        "/usb0/DCIM",
        "/ram",
        "/ram/apps",
    ];
    let roots = [
        "", "/", "///", "vol0:/", "vol1:/", "vol10:/", "/ntfs0/", "/data0/", "/esp0/", "/usb0/",
        "/usb1/", "/ram",
    ];
    for &p in &paths {
        assert_eq!(
            full_path_cow(p, is_stick).as_ref(),
            ref_full_path(p, is_stick)
        );
        for &r in &roots {
            assert_eq!(
                normalized_path_starts_with_root(p, r, is_stick),
                ref_volume_matches(p, r, is_stick),
                "path={p:?} root={r:?}"
            );
        }
    }

    let bases = [
        "/",
        "///",
        "/ram",
        "/ram/",
        "vol0:/",
        "vol0:/home/user",
        "vol0:/home/user/",
    ];
    let names = ["", "a.txt", ".hidden", "фото 😀.png", "sub/dir"];
    for &b in &bases {
        for &n in &names {
            let exact = format!("{}/{}", b.trim_end_matches('/'), n);
            assert!(path_matches_entry(b, n, &exact));
            assert_eq!(
                path_matches_entry(b, n, &exact),
                ref_path_matches_entry(b, n, &exact)
            );
            let wrong = format!("{exact}x");
            assert!(!path_matches_entry(b, n, &wrong));
        }
    }

    // 4. System settings & diagnostics formatters.
    for mib in [0, 1, 512, 10_239, 10_240, 32_768, 65_535, u64::MAX - 1024] {
        write_gigabytes_into(&mut buf, mib);
        if mib <= u64::MAX - 1024 {
            assert_eq!(buf, ref_gigabytes(mib));
        }
    }
    write_cores_summary_into(&mut buf, 16, 32);
    assert_eq!(buf, "16 cores, 32 threads");
    write_ipv4_into(&mut buf, [192, 168, 1, 42]);
    assert_eq!(buf, "192.168.1.42");
    write_mac_lower_into(&mut buf, [0x00, 0x1a, 0x2b, 0x3c, 0xde, 0xff]);
    assert_eq!(buf, "00:1a:2b:3c:de:ff");
    write_display_mode_into(&mut buf, 2560, 1440, 144, Some(18), false);
    assert_eq!(buf, "2560 x 1440, 144 Hz, 18 modes");
    write_display_mode_into(&mut buf, 1920, 1080, 60, None, true);
    assert_eq!(buf, "1920 x 1080, 60 Hz (best)");
    write_drawing_stats_into(&mut buf, "GPU", 412, 390, 1200, 14, 16 << 20);
    assert_eq!(
        buf,
        "GPU, last 412 us, mean 390 us, 1200 copies by the GPU and 14 by the processor, 16 MiB"
    );

    let crit = "  [CRITICAL]   NVMe timeout";
    let (kind, lbl, off) = report_line_mark(crit).unwrap();
    assert_eq!(
        (kind, lbl, &crit[off..]),
        (ReportMarkKind::Problem, "Problem", "NVMe timeout")
    );
    let warn = "[WARN] Thermal limit";
    let (kind, lbl, off) = report_line_mark(warn).unwrap();
    assert_eq!(
        (kind, lbl, &warn[off..]),
        (ReportMarkKind::Warning, "Warning", "Thermal limit")
    );
    let ok = "[OK] IOMMU active";
    let (kind, lbl, off) = report_line_mark(ok).unwrap();
    assert_eq!(
        (kind, lbl, &ok[off..]),
        (ReportMarkKind::Good, "Good", "IOMMU active")
    );
    assert!(report_line_mark("Section Header:").is_none());

    // 5. Clipping & Compose scoped keys.
    assert_eq!(
        clip_control_rect(-10.0, 20.0, 50.0, 30.0, (0.0, 0.0, 100.0, 100.0)),
        Some((0.0, 20.0, 40.0, 50.0))
    );
    assert_eq!(
        clip_control_rect(120.0, 20.0, 50.0, 30.0, (0.0, 0.0, 100.0, 100.0)),
        None
    );
    assert_eq!(
        clip_control_rect(10.0, 10.0, 0.0, 30.0, (0.0, 0.0, 100.0, 100.0)),
        None
    );
    assert_eq!(
        clip_control_rect(10.0, 10.0, 30.0, 30.0, (0.0, 0.0, 0.0, 0.0)),
        None
    );

    let empty_prefix: Vec<String> = Vec::new();
    let nested_prefix = vec![String::from("root"), String::from("row:7")];
    write_scoped_auto_key_into(&mut buf, &empty_prefix, "af", 19);
    assert_eq!(buf, ref_scoped_auto_key(&empty_prefix, "af", 19));
    write_scoped_auto_key_into(&mut buf, &nested_prefix, "af", 19);
    assert_eq!(buf, ref_scoped_auto_key(&nested_prefix, "af", 19));
    write_scoped_key_into(&mut buf, &empty_prefix, "pulse");
    assert_eq!(buf, ref_scoped_key(&empty_prefix, "pulse"));
    write_scoped_key_into(&mut buf, &nested_prefix, "pulse");
    assert_eq!(buf, ref_scoped_key(&nested_prefix, "pulse"));

    // 6. Strict 0-allocation steady-state proof across 10,000 simulated desktop frames!
    let mut s1 = String::with_capacity(256);
    let mut s2 = String::with_capacity(256);
    let (steady_allocs, checksum) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            write_truncated_bar_title_into(&mut s1, "Code Studio — main.rs", 32);
            acc += s1.len();
            write_model_activity_into(
                &mut s1,
                ModelActivityKind::WritingRate {
                    tok_per_sec_x10: 193 + (i % 10),
                },
            );
            acc += s1.len();
            if write_keyboard_pill_into(&mut s1, &mut s2, "US", "US", true, (i & 1) == 0) {
                acc += s1.len() + s2.len();
            }
            write_workspace_label_into(&mut s1, (i & 1) as u8);
            acc += s1.len();
            write_percent_into(&mut s1, 88);
            acc += s1.len();
            write_prefixed_u64_into(&mut s1, "bar:menu:", i & 7);
            acc += s1.len();
            if path_matches_entry(
                "vol0:/home/user",
                "report.pdf",
                "vol0:/home/user/report.pdf",
            ) {
                acc += 1;
            }
            if normalized_path_starts_with_root("/data/Documents", "/data0/", is_stick) {
                acc += 1;
            }
            if let Cow::Borrowed(p) = full_path_cow("vol0:/home/user", is_stick) {
                acc += p.len();
            }
            write_gigabytes_into(&mut s1, 32_768);
            acc += s1.len();
            write_cores_summary_into(&mut s1, 16, 32);
            acc += s1.len();
            write_ipv4_into(&mut s1, [192, 168, 1, 42]);
            acc += s1.len();
            write_mac_lower_into(&mut s1, [0x00, 0x1a, 0x2b, 0x3c, 0xde, 0xff]);
            acc += s1.len();
            write_display_mode_into(&mut s1, 2560, 1440, 144, Some(18), true);
            acc += s1.len();
            write_drawing_stats_into(&mut s1, "GPU", 412, 390, 1200, 14, 16 << 20);
            acc += s1.len();
            if let Some((_, _, off)) = report_line_mark("  [OK] Display ready") {
                acc += off;
            }
            if clip_control_rect(10.0, 20.0, 80.0, 24.0, (0.0, 0.0, 1920.0, 1080.0)).is_some() {
                acc += 1;
            }
            write_scoped_auto_key_into(&mut s1, &nested_prefix, "af", (i & 31) as u32);
            acc += s1.len();
        }
        acc
    });
    assert_eq!(
        steady_allocs, 0,
        "10,000 steady-state frames must perform 0 heap allocations"
    );
    assert!(checksum > 0);
}

#[test]
#[ignore]
fn bench_ui_frame_hotpaths_abab() {
    let is_stick = |v: &str| v.starts_with("usb");
    let nested_prefix = vec![
        String::from("app"),
        String::from("panel"),
        String::from("row:3"),
    ];
    let entries: Vec<String> = (0..256).map(|i| format!("document_{i:04}.txt")).collect();
    let volumes = ["vol0:/", "/ntfs0/", "/data0/", "/esp0/", "/usb0/", "/ram"];

    let run_baseline_menu_pills = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let (a, n) = if i == 0 {
                count_thread_allocs(|| {
                    let t = ref_truncate_bar_title("Code Studio — src/main.rs", 32);
                    let m = ref_model_activity(ModelActivityKind::WritingRate {
                        tok_per_sec_x10: 193,
                    });
                    let kb = ref_keyboard_pill("US", "US", true, true).unwrap();
                    let ws = format!("{}", (i & 1) + 1);
                    let bat = format!("{} %", 88);
                    let tag = format!("bar:menu:{}", i & 3);
                    t.len() + m.len() + kb.0.len() + kb.1.len() + ws.len() + bat.len() + tag.len()
                })
            } else {
                let t = ref_truncate_bar_title("Code Studio — src/main.rs", 32);
                let m = ref_model_activity(ModelActivityKind::WritingRate {
                    tok_per_sec_x10: 193,
                });
                let kb = ref_keyboard_pill("US", "US", true, true).unwrap();
                let ws = format!("{}", (i & 1) + 1);
                let bat = format!("{} %", 88);
                let tag = format!("bar:menu:{}", i & 3);
                (
                    0,
                    t.len() + m.len() + kb.0.len() + kb.1.len() + ws.len() + bat.len() + tag.len(),
                )
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_menu_pills = |iters: usize| -> (f64, usize) {
        let mut s1 = String::with_capacity(128);
        let mut s2 = String::with_capacity(64);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let mut n = 0usize;
                write_truncated_bar_title_into(&mut s1, "Code Studio — src/main.rs", 32);
                n += s1.len();
                write_model_activity_into(
                    &mut s1,
                    ModelActivityKind::WritingRate {
                        tok_per_sec_x10: 193,
                    },
                );
                n += s1.len();
                if write_keyboard_pill_into(&mut s1, &mut s2, "US", "US", true, true) {
                    n += s1.len() + s2.len();
                }
                write_workspace_label_into(&mut s1, (i & 1) as u8);
                n += s1.len();
                write_percent_into(&mut s1, 88);
                n += s1.len();
                write_prefixed_u64_into(&mut s1, "bar:menu:", (i & 3) as u64);
                n += s1.len();
                n
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_baseline_files_256 = |iters: usize| -> (f64, usize) {
        let target = "vol0:/home/user/document_0200.txt";
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut hits = 0usize;
        for i in 0..iters {
            let body = || {
                let mut h = 0usize;
                for &r in &volumes {
                    if ref_volume_matches("/data/Documents", r, is_stick) {
                        h += 1;
                    }
                }
                for e in &entries {
                    if ref_path_matches_entry("vol0:/home/user", e, target) {
                        h += 1;
                    }
                }
                h
            };
            let (a, h) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            hits = hits.wrapping_add(black_box(h));
        }
        black_box(hits);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_files_256 = |iters: usize| -> (f64, usize) {
        let target = "vol0:/home/user/document_0200.txt";
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut hits = 0usize;
        for i in 0..iters {
            let body = || {
                let mut h = 0usize;
                for &r in &volumes {
                    if normalized_path_starts_with_root("/data/Documents", r, is_stick) {
                        h += 1;
                    }
                }
                for e in &entries {
                    if path_matches_entry("vol0:/home/user", e, target) {
                        h += 1;
                    }
                }
                h
            };
            let (a, h) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            hits = hits.wrapping_add(black_box(h));
        }
        black_box(hits);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_baseline_compose_keys = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let mut n = 0usize;
                for seq in 1..=32u32 {
                    n += ref_scoped_auto_key(&nested_prefix, "af", seq).len();
                }
                n
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_compose_keys = |iters: usize| -> (f64, usize) {
        let mut scratch = String::with_capacity(64);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let mut n = 0usize;
                for seq in 1..=32u32 {
                    write_scoped_auto_key_into(&mut scratch, &nested_prefix, "af", seq);
                    n += scratch.len();
                }
                n
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_baseline_sys_rows = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let a = ref_gigabytes(32_768);
                let b = format!("{} cores, {} threads", 16, 32);
                let c = format!("{}.{}.{}.{}", 192, 168, 1, 42);
                let d = format!(
                    "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                    0x00, 0x1a, 0x2b, 0x3c, 0xde, 0xff
                );
                let e = format!("{} x {}, {} Hz, {} modes", 2560, 1440, 144, 18);
                let f = format!(
                    "{}, last {} us, mean {} us, {} copies by the GPU and {} by the processor, {} MiB",
                    "GPU", 412, 390, 1200, 14, 16
                );
                a.len() + b.len() + c.len() + d.len() + e.len() + f.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_sys_rows = |iters: usize| -> (f64, usize) {
        let mut scratch = String::with_capacity(192);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let mut n = 0usize;
                write_gigabytes_into(&mut scratch, 32_768);
                n += scratch.len();
                write_cores_summary_into(&mut scratch, 16, 32);
                n += scratch.len();
                write_ipv4_into(&mut scratch, [192, 168, 1, 42]);
                n += scratch.len();
                write_mac_lower_into(&mut scratch, [0x00, 0x1a, 0x2b, 0x3c, 0xde, 0xff]);
                n += scratch.len();
                write_display_mode_into(&mut scratch, 2560, 1440, 144, Some(18), false);
                n += scratch.len();
                write_drawing_stats_into(&mut scratch, "GPU", 412, 390, 1200, 14, 16 << 20);
                n += scratch.len();
                n
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    fn abab<F1, F2>(name: &str, iters: usize, base: F1, opt: F2)
    where
        F1: Fn(usize) -> (f64, usize),
        F2: Fn(usize) -> (f64, usize),
    {
        let (a1, alloc_a) = base(iters);
        let (b1, alloc_b) = opt(iters);
        let (a2, _) = base(iters);
        let (b2, _) = opt(iters);
        let a_avg = 0.5 * (a1 + a2);
        let b_avg = 0.5 * (b1 + b2);
        let speedup = a_avg / b_avg.max(1e-9);
        println!(
            "{name}: baseline={a_avg:.3} us ({alloc_a} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_avg:.3} us ({alloc_b} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
    }

    abab(
        "menu_bar_pills_frame",
        50_000,
        run_baseline_menu_pills,
        run_opt_menu_pills,
    );
    abab(
        "files_256_dir_scan_and_vol",
        4_000,
        run_baseline_files_256,
        run_opt_files_256,
    );
    abab(
        "compose_32_scoped_keys",
        20_000,
        run_baseline_compose_keys,
        run_opt_compose_keys,
    );
    abab(
        "system_settings_6_rows",
        30_000,
        run_baseline_sys_rows,
        run_opt_sys_rows,
    );
}
