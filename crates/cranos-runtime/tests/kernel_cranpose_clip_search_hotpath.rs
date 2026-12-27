use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    DecorResizeDir, InlineKeyMap, ResizeDragInput, WindowDebugSummaryItem,
    classify_decor_resize_edge, clipboard_chunk_slice, compute_resize_drag_rect,
    is_probably_binary_fast, join_path_into, parse_paired_keys_hex_into, rgba_resize_zero_once,
    select_top_k_ranked_in_place, should_skip_search_dir, trim_string_in_place,
    write_window_debug_summary_into,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> ((usize, usize, usize), R) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (stats, out)
}

fn assert_canary_alive() {
    let ((allocs, _, bytes), boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        allocs >= 1 && bytes >= 64,
        "thread-local counting allocator canary must observe allocations"
    );
}

const REF_SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "build",
    "__pycache__",
    ".cache",
    "dist",
    ".cargo",
    "proc",
    "sys",
    "dev",
    "run",
    "$Recycle.Bin",
    "System Volume Information",
    "WinSxS",
];

fn ref_should_skip_dir(name: &str) -> bool {
    REF_SKIP_DIRS.iter().any(|&s| s.eq_ignore_ascii_case(name))
}

fn ref_is_probably_binary(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(512)];
    if probe.contains(&0) {
        return true;
    }
    let ctrl = probe
        .iter()
        .filter(|&&b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    !probe.is_empty() && ctrl * 8 > probe.len()
}

fn ref_join_path(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{name}")
    } else if dir.ends_with('/') {
        format!("{dir}{name}")
    } else {
        format!("{dir}/{name}")
    }
}

fn ref_window_debug_summary(
    active_label: &str,
    hovered_label: &str,
    icon_label: &str,
    windows: &[WindowDebugSummaryItem<'_>],
) -> String {
    let mut out = String::with_capacity(64 + windows.len() * 48);
    let _ = write!(
        out,
        "active={active_label} hovered={hovered_label} icon={icon_label} count={} [",
        windows.len()
    );
    for (i, w) in windows.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(
            out,
            "{:?}@({:.0},{:.0},{:.0}x{:.0},d={},v={})",
            w.title,
            w.outer_x,
            w.outer_y,
            w.content_w,
            w.content_h,
            w.decorations as u8,
            w.visible as u8
        );
    }
    out.push(']');
    out
}

fn ref_parse_paired_keys(text: &str) -> Vec<[u8; 32]> {
    let mut keys = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.len() != 64 {
            continue;
        }
        let mut key = [0u8; 32];
        let mut ok = true;
        for (i, slot) in key.iter_mut().enumerate() {
            let Ok(v) = u8::from_str_radix(&trimmed[i * 2..i * 2 + 2], 16) else {
                ok = false;
                break;
            };
            *slot = v;
        }
        if ok && !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

fn make_ranked_dataset(n: usize) -> Vec<(u32, f64)> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(n);
    for id in 0..n as u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Deliberately include ties by quantizing scores to 0.25 steps.
        let score = ((state >> 48) % 2000) as f64 * 0.25;
        out.push((id, score));
    }
    out
}

#[test]
fn bit_exact_parity_all_helpers() {
    // 1. classify_decor_resize_edge across full grid.
    let (ow, oh, edge) = (400.0f32, 300.0f32, 6.0f32);
    for &rx in &[0.0f32, 5.9, 6.0, 200.0, 393.9, 394.0, 399.9] {
        for &ry in &[0.0f32, 5.9, 6.0, 150.0, 293.9, 294.0, 299.9] {
            let left = rx < edge;
            let right = rx >= ow - edge;
            let top = ry < edge;
            let bottom = ry >= oh - edge;
            let expected = match (top, bottom, left, right) {
                (true, _, true, _) => Some(DecorResizeDir::NorthWest),
                (true, _, _, true) => Some(DecorResizeDir::NorthEast),
                (_, true, true, _) => Some(DecorResizeDir::SouthWest),
                (_, true, _, true) => Some(DecorResizeDir::SouthEast),
                (true, _, _, _) => Some(DecorResizeDir::North),
                (_, true, _, _) => Some(DecorResizeDir::South),
                (_, _, true, _) => Some(DecorResizeDir::West),
                (_, _, _, true) => Some(DecorResizeDir::East),
                _ => None,
            };
            assert_eq!(classify_decor_resize_edge(rx, ry, ow, oh, edge), expected);
        }
    }

    // 2. compute_resize_drag_rect anchor preservation across all 8 directions.
    let dirs = [
        DecorResizeDir::North,
        DecorResizeDir::South,
        DecorResizeDir::West,
        DecorResizeDir::East,
        DecorResizeDir::NorthWest,
        DecorResizeDir::NorthEast,
        DecorResizeDir::SouthWest,
        DecorResizeDir::SouthEast,
    ];
    for dir in dirs {
        for &(dx, dy) in &[(-500.0f32, -500.0f32), (40.0, -30.0), (1200.0, 900.0)] {
            let res = compute_resize_drag_rect(ResizeDragInput {
                dir,
                dx,
                dy,
                orig_outer_x: 100.0,
                orig_outer_y: 80.0,
                orig_content_w: 500.0,
                orig_content_h: 400.0,
                min_w: 200.0,
                max_w: 900.0,
                min_h: 150.0,
                max_h: 700.0,
            });
            assert!((200.0..=900.0).contains(&res.content_w));
            assert!((150.0..=700.0).contains(&res.content_h));
            if matches!(
                dir,
                DecorResizeDir::West | DecorResizeDir::NorthWest | DecorResizeDir::SouthWest
            ) {
                assert_eq!(res.outer_x + res.content_w, 600.0);
            } else {
                assert_eq!(res.outer_x, 100.0);
            }
            if matches!(
                dir,
                DecorResizeDir::North | DecorResizeDir::NorthWest | DecorResizeDir::NorthEast
            ) {
                assert_eq!(res.outer_y + res.content_h, 480.0);
            } else {
                assert_eq!(res.outer_y, 80.0);
            }
        }
    }

    // 3. rgba_resize_zero_once grow, shrink, and equal length.
    let mut rgba = vec![0xEEu8; 256];
    for needed in [1024usize, 1024, 128, 0, 4096] {
        rgba.fill(0xCC);
        rgba_resize_zero_once(&mut rgba, needed);
        assert_eq!(rgba.len(), needed);
        assert!(rgba.iter().all(|&b| b == 0));
    }

    // 4. write_window_debug_summary_into exact parity with core::fmt::write!.
    let windows = [
        WindowDebugSummaryItem {
            title: "Files",
            outer_x: 120.5,
            outer_y: 48.4,
            content_w: 800.0,
            content_h: 600.0,
            decorations: false,
            visible: true,
        },
        WindowDebugSummaryItem {
            title: "Café 'é' \"quoted\" \\ slash",
            outer_x: -0.4,
            outer_y: -2.5,
            content_w: 1.5,
            content_h: 2.5,
            decorations: true,
            visible: false,
        },
        WindowDebugSummaryItem {
            title: "Edge Floats",
            outer_x: f32::NAN,
            outer_y: f32::INFINITY,
            content_w: f32::NEG_INFINITY,
            content_h: 1920.0,
            decorations: false,
            visible: true,
        },
    ];
    let mut got = String::new();
    write_window_debug_summary_into(&mut got, "Window(7)", "Primary", "Default", &windows);
    let expected = ref_window_debug_summary("Window(7)", "Primary", "Default", &windows);
    assert_eq!(got, expected);

    // 5. is_probably_binary_fast parity across lengths 0..=600 and boundary control counts.
    for len in [0usize, 1, 7, 8, 9, 15, 16, 64, 511, 512, 600] {
        let mut buf = vec![b'a'; len];
        assert_eq!(is_probably_binary_fast(&buf), ref_is_probably_binary(&buf));
        if len > 0 {
            let boundary = len.min(512) / 8;
            for c in 0..=(boundary + 2).min(len) {
                buf.fill(b'a');
                for slot in buf.iter_mut().take(c) {
                    *slot = 0x07;
                }
                assert_eq!(
                    is_probably_binary_fast(&buf),
                    ref_is_probably_binary(&buf),
                    "len={len} ctrl={c}"
                );
            }
            buf.fill(b'a');
            buf[len - 1] = 0;
            assert_eq!(is_probably_binary_fast(&buf), ref_is_probably_binary(&buf));
        }
    }

    // 6. should_skip_search_dir parity across all 15 dirs + mixed case + normal names.
    for &d in REF_SKIP_DIRS {
        assert!(should_skip_search_dir(d));
        assert!(should_skip_search_dir(&d.to_ascii_uppercase()));
        assert!(should_skip_search_dir(&d.to_ascii_lowercase()));
    }
    for name in [
        "",
        "src",
        "crates",
        "bin",
        "lib",
        "tests",
        "docs",
        "target2",
        "targets",
        ".github",
        "builder",
        "system",
        "windows",
        "System Volume Information!",
    ] {
        assert_eq!(should_skip_search_dir(name), ref_should_skip_dir(name));
    }

    // 7. join_path_into parity.
    let mut p = String::new();
    for &(dir, name) in &[
        ("/", "etc"),
        ("/etc", "hosts"),
        ("/etc/", "hosts"),
        ("/ntfs0/Users", "notes.txt"),
        ("", "rel"),
    ] {
        join_path_into(&mut p, dir, name);
        assert_eq!(p, ref_join_path(dir, name));
    }

    // 8. select_top_k_ranked_in_place exact parity vs full sort + truncate.
    let raw = make_ranked_dataset(512);
    for lim in [0usize, 1, 5, 10, 50, 512, 600] {
        let mut opt = raw.clone();
        let mut expected = raw.clone();
        select_top_k_ranked_in_place(&mut opt, lim);
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        expected.truncate(lim);
        assert_eq!(opt, expected, "top-k mismatch for lim={lim}");
    }

    // 9. InlineKeyMap vs BTreeMap exact parity.
    let mut inline: InlineKeyMap<u32, u64, 4> = InlineKeyMap::new();
    let mut btree: BTreeMap<u32, u64> = BTreeMap::new();
    for (k, v) in [(10, 100), (20, 200), (30, 300), (40, 400)] {
        assert_eq!(inline.insert(k, v).unwrap(), btree.insert(k, v));
    }
    assert!(inline.insert(50, 500).is_err());
    assert_eq!(inline.insert(20, 222).unwrap(), btree.insert(20, 222));
    for k in [10, 20, 30, 40, 50] {
        assert_eq!(inline.get(&k), btree.get(&k));
    }
    if let Some(v) = inline.get_mut(&30) {
        *v += 5;
    }
    *btree.get_mut(&30).unwrap() += 5;
    assert_eq!(inline.remove(&30), btree.remove(&30));
    assert_eq!(inline.len(), btree.len());
    assert_eq!(inline.insert(50, 500).unwrap(), btree.insert(50, 500));
    inline.clear();
    assert!(inline.is_empty());

    // 10. parse_paired_keys_hex_into parity.
    let k1 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let k2 = "FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210";
    let text = format!("# comment\n\n  {k1}  \n{k1}\nshort\n{k2}\nzzzz\n");
    let mut parsed = Vec::new();
    parse_paired_keys_hex_into(&text, &mut parsed);
    assert_eq!(parsed, ref_parse_paired_keys(&text));
    assert_eq!(parsed.len(), 2);

    // 11. trim_string_in_place & clipboard_chunk_slice parity.
    for raw_s in [
        "",
        "   ",
        "rust",
        "  rust",
        "rust  ",
        " \t\n rust lang \r\n ",
        "\u{00A0}café\u{3000}",
    ] {
        let mut s = String::from(raw_s);
        trim_string_in_place(&mut s);
        assert_eq!(s, raw_s.trim());
    }
    let wire = b"CLP1payload";
    assert_eq!(clipboard_chunk_slice(wire, 0, 4), Some(&b"CLP1"[..]));
    assert_eq!(
        clipboard_chunk_slice(wire, 4, usize::MAX),
        Some(&b"payload"[..])
    );
    assert_eq!(clipboard_chunk_slice(wire, wire.len(), 8), Some(&b""[..]));
    assert_eq!(clipboard_chunk_slice(wire, wire.len() + 1, 8), None);
}

#[test]
fn adversarial_700_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // A. Resize edge & drag degenerate floats (120 probes).
    let bad_f32 = [
        -1e20f32,
        -1.0,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e20,
        6.0,
        32.0,
        1000.0,
    ];
    for &a in &bad_f32 {
        for &b in &bad_f32 {
            let _ = classify_decor_resize_edge(a, b, 100.0, 100.0, 6.0);
            let _ = compute_resize_drag_rect(ResizeDragInput {
                dir: DecorResizeDir::NorthWest,
                dx: a,
                dy: b,
                orig_outer_x: 10.0,
                orig_outer_y: 10.0,
                orig_content_w: 100.0,
                orig_content_h: 100.0,
                min_w: 50.0,
                max_w: 20.0, // inverted max < min
                min_h: 50.0,
                max_h: 20.0,
            });
            probes += 2;
        }
    }

    // B. Binary detector & skip dir adversarial bytes/UTF-8 (150 probes).
    let mut bytes = vec![0u8; 600];
    for i in 0..150usize {
        for (j, b) in bytes.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) + j.wrapping_mul(17)) & 0xFF) as u8;
        }
        let slice = &bytes[..(i * 4).min(600)];
        assert_eq!(
            is_probably_binary_fast(slice),
            ref_is_probably_binary(slice)
        );
        probes += 1;
    }

    // C. BM25 select_top_k with NaNs, -inf, +inf, duplicates (120 probes).
    for n in 0..40usize {
        for lim in [0usize, 1, 5, 64] {
            let mut ranked = Vec::with_capacity(n);
            for id in 0..n as u32 {
                let sc = match id % 5 {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    3 => -0.0,
                    _ => (id as f64) * 0.5,
                };
                ranked.push((id, sc));
            }
            let mut expected = ranked.clone();
            select_top_k_ranked_in_place(&mut ranked, lim);
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            expected.truncate(lim);
            assert_eq!(ranked.len(), expected.len());
            for (a, b) in ranked.iter().zip(expected.iter()) {
                assert_eq!(a.0, b.0);
                assert_eq!(a.1.to_bits(), b.1.to_bits());
            }
            probes += 1;
        }
    }

    // D. Paired key parser, InlineKeyMap, trim, clipboard slice adversarial probes (250 probes).
    let mut keys = Vec::new();
    let bad_lines: [String; 10] = [
        String::new(),
        String::from("#"),
        "g".repeat(64),
        "0".repeat(63),
        "0".repeat(65),
        "🔥".repeat(20),
        "\0".repeat(64),
        "ab".repeat(32),
        "AB".repeat(32),
        String::from(" \t\r\n "),
    ];
    for i in 0..150usize {
        parse_paired_keys_hex_into(&bad_lines[i % bad_lines.len()], &mut keys);
        let mut s = bad_lines[i % bad_lines.len()].clone();
        trim_string_in_place(&mut s);
        let _ = clipboard_chunk_slice(s.as_bytes(), i, usize::MAX - (i % 7));
        probes += 1;
    }

    let mut map: InlineKeyMap<u32, u32, 4> = InlineKeyMap::new();
    for i in 0..100u32 {
        let _ = map.insert(i % 7, i);
        let _ = map.get(&(i % 7));
        if i % 3 == 0 {
            let _ = map.remove(&(i % 5));
        }
        probes += 1;
    }

    assert!(probes >= 700, "expected >= 700 probes, got {probes}");
}

#[test]
fn steady_state_zero_alloc_canary_10k_ops() {
    assert_canary_alive();

    // Warm up every reusable buffer before entering the zero-alloc section.
    let mut rgba = vec![0u8; 4096];
    let mut summary = String::with_capacity(512);
    let mut path_buf = String::with_capacity(128);
    let mut keys_buf = Vec::with_capacity(8);
    let mut trim_buf = String::with_capacity(64);
    let mut ranked = make_ranked_dataset(64);
    let ranked_template = ranked.clone();
    let mut inline_map: InlineKeyMap<u32, usize, 4> = InlineKeyMap::new();

    let win_items = [
        WindowDebugSummaryItem {
            title: "Files",
            outer_x: 100.0,
            outer_y: 48.0,
            content_w: 800.0,
            content_h: 600.0,
            decorations: false,
            visible: true,
        },
        WindowDebugSummaryItem {
            title: "Terminal",
            outer_x: 240.0,
            outer_y: 96.0,
            content_w: 720.0,
            content_h: 480.0,
            decorations: false,
            visible: true,
        },
    ];
    let text_blob = b"pub fn kernel_main() -> ! { loop {} }\n".repeat(16);
    let key_doc = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n";
    let wire = b"CLP1sample-clipboard-wire-payload";

    // Run 1,000 iterations x 12 operations = 12,000 steady-state operations at (0, 0, 0).
    let (stats, acc) = count_thread_allocs(|| {
        let mut checksum = 0usize;
        for i in 0..1000usize {
            checksum +=
                usize::from(classify_decor_resize_edge(3.0, 4.0, 400.0, 300.0, 6.0).is_some());
            let r = compute_resize_drag_rect(ResizeDragInput {
                dir: DecorResizeDir::SouthEast,
                dx: (i % 16) as f32,
                dy: (i % 12) as f32,
                orig_outer_x: 100.0,
                orig_outer_y: 60.0,
                orig_content_w: 640.0,
                orig_content_h: 480.0,
                min_w: 120.0,
                max_w: 1920.0,
                min_h: 120.0,
                max_h: 1080.0,
            });
            checksum += r.content_w as usize;
            rgba_resize_zero_once(&mut rgba, 1024 + (i % 4) * 512);
            write_window_debug_summary_into(
                &mut summary,
                "Window(1)",
                "Primary",
                "Default",
                &win_items,
            );
            checksum += usize::from(is_probably_binary_fast(&text_blob));
            checksum += usize::from(should_skip_search_dir("target"));
            checksum += usize::from(should_skip_search_dir("cranos-kernel"));
            join_path_into(
                &mut path_buf,
                "/crates/cranos-kernel/src",
                "cranpose_host.rs",
            );
            ranked.clear();
            ranked.extend_from_slice(&ranked_template);
            select_top_k_ranked_in_place(&mut ranked, 10);
            let k = (i % 4) as u32;
            let _ = inline_map.insert(k, i);
            checksum += inline_map.get(&k).copied().unwrap_or(0);
            if i % 4 == 3 {
                inline_map.clear();
            }
            parse_paired_keys_hex_into(key_doc, &mut keys_buf);
            trim_buf.clear();
            trim_buf.push_str("  firefox-esr  ");
            trim_string_in_place(&mut trim_buf);
            checksum += clipboard_chunk_slice(wire, 4, 16).map_or(0, <[u8]>::len);
            checksum +=
                summary.len() + path_buf.len() + keys_buf.len() + trim_buf.len() + ranked.len();
        }
        checksum
    });
    assert!(acc > 0);
    assert_eq!(
        stats,
        (0, 0, 0),
        "steady-state kernel helpers must perform (0, 0, 0) allocs/reallocs/bytes, got {stats:?}"
    );
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(6);
    let mut o = Vec::with_capacity(6);
    for pair in 0..6 {
        if pair % 2 == 0 {
            b.push(run_base());
            o.push(run_opt());
        } else {
            o.push(run_opt());
            b.push(run_base());
        }
    }
    b.sort_by(f64::total_cmp);
    o.sort_by(f64::total_cmp);
    ((b[2] + b[3]) * 0.5, (o[2] + o[3]) * 0.5)
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. BM25 top-10 selection over 4,096 ranked docs (partial select vs full sort).
    let dataset = make_ranked_dataset(4096);
    let mut work_b = Vec::with_capacity(4096);
    let mut work_o = Vec::with_capacity(4096);
    let iters_bm25 = 120usize;
    let (b_bm, o_bm) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_bm25 {
                work_b.clear();
                work_b.extend_from_slice(&dataset);
                work_b.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                work_b.truncate(10);
                std::hint::black_box(work_b.as_slice());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_bm25 as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_bm25 {
                work_o.clear();
                work_o.extend_from_slice(&dataset);
                select_top_k_ranked_in_place(&mut work_o, 10);
                std::hint::black_box(work_o.as_slice());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_bm25 as f64
        },
    );
    assert_eq!(work_b, work_o);
    println!(
        "[abab] search_bm25_top10_of_4096: base={b_bm:.2} us -> opt={o_bm:.2} us | speedup={:.2}x",
        b_bm / o_bm
    );

    // 2. Directory skip filter across 64 realistic directory names (length-bucketed vs linear 15-entry scan).
    let dirs = [
        "src",
        "crates",
        "tests",
        "examples",
        "docs",
        "scripts",
        "target",
        ".git",
        "node_modules",
        "assets",
        "fonts",
        "shaders",
        "include",
        "vendor",
        "third_party",
        "build",
        "dist",
        "bin",
        "lib",
        "config",
        "kernel",
        "runtime",
        "shell",
        "boot",
        "user",
        "hosted",
        "llm",
        "vr",
        "audio",
        "video",
        "images",
        "cache",
    ];
    let iters_dir = 4000usize;
    let (b_dir, o_dir) = paired_abab(
        || {
            let t0 = Instant::now();
            let mut hits = 0usize;
            for _ in 0..iters_dir {
                for &d in &dirs {
                    hits += usize::from(ref_should_skip_dir(d));
                }
            }
            std::hint::black_box(hits);
            t0.elapsed().as_secs_f64() * 1e6 / iters_dir as f64
        },
        || {
            let t0 = Instant::now();
            let mut hits = 0usize;
            for _ in 0..iters_dir {
                for &d in &dirs {
                    hits += usize::from(should_skip_search_dir(d));
                }
            }
            std::hint::black_box(hits);
            t0.elapsed().as_secs_f64() * 1e6 / iters_dir as f64
        },
    );
    println!(
        "[abab] search_skip_dir_32: base={b_dir:.2} us -> opt={o_dir:.2} us | speedup={:.2}x",
        b_dir / o_dir
    );

    // 3. Binary file heuristic over 512 B payload with control bytes (single-pass early-exit vs 2-pass).
    let mut ctrl_heavy = vec![b'x'; 512];
    for b in ctrl_heavy.iter_mut().take(96) {
        *b = 0x05;
    }
    let text_512 = vec![b'a'; 512];
    let iters_bin = 4000usize;
    let (b_bin, o_bin) = paired_abab(
        || {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters_bin {
                acc += usize::from(ref_is_probably_binary(&ctrl_heavy));
                acc += usize::from(ref_is_probably_binary(&text_512));
            }
            std::hint::black_box(acc);
            t0.elapsed().as_secs_f64() * 1e6 / iters_bin as f64
        },
        || {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters_bin {
                acc += usize::from(is_probably_binary_fast(&ctrl_heavy));
                acc += usize::from(is_probably_binary_fast(&text_512));
            }
            std::hint::black_box(acc);
            t0.elapsed().as_secs_f64() * 1e6 / iters_bin as f64
        },
    );
    println!(
        "[abab] search_is_probably_binary_512b: base={b_bin:.2} us -> opt={o_bin:.2} us | speedup={:.2}x",
        b_bin / o_bin
    );

    // 4. VR capture in-flight 4-slot transfer table (InlineKeyMap 0 allocs vs BTreeMap).
    let iters_vr = 4000usize;
    let (b_vr, o_vr) = paired_abab(
        || {
            let t0 = Instant::now();
            let mut sum = 0u64;
            for i in 0..iters_vr as u32 {
                let mut m = BTreeMap::new();
                for k in 0..4u32 {
                    m.insert(i + k, u64::from(k));
                }
                for _ in 0..8 {
                    for k in 0..4u32 {
                        if let Some(v) = m.get_mut(&(i + k)) {
                            *v += 1;
                            sum += *v;
                        }
                    }
                }
                for k in 0..4u32 {
                    m.remove(&(i + k));
                }
            }
            std::hint::black_box(sum);
            t0.elapsed().as_secs_f64() * 1e6 / iters_vr as f64
        },
        || {
            let t0 = Instant::now();
            let mut sum = 0u64;
            for i in 0..iters_vr as u32 {
                let mut m: InlineKeyMap<u32, u64, 4> = InlineKeyMap::new();
                for k in 0..4u32 {
                    let _ = m.insert(i + k, u64::from(k));
                }
                for _ in 0..8 {
                    for k in 0..4u32 {
                        if let Some(v) = m.get_mut(&(i + k)) {
                            *v += 1;
                            sum += *v;
                        }
                    }
                }
                for k in 0..4u32 {
                    let _ = m.remove(&(i + k));
                }
            }
            std::hint::black_box(sum);
            t0.elapsed().as_secs_f64() * 1e6 / iters_vr as f64
        },
    );
    let ((bt_allocs, _, _), _) = count_thread_allocs(|| {
        let mut m = BTreeMap::new();
        for k in 0..4u32 {
            m.insert(k, u64::from(k));
        }
        m.len()
    });
    let ((inl_allocs, _, _), _) = count_thread_allocs(|| {
        let mut m: InlineKeyMap<u32, u64, 4> = InlineKeyMap::new();
        for k in 0..4u32 {
            let _ = m.insert(k, u64::from(k));
        }
        m.len()
    });
    assert_eq!(inl_allocs, 0);
    println!(
        "[abab] vr_inline_keymap_4slot: base={b_vr:.2} us ({bt_allocs} allocs) -> opt={o_vr:.2} us ({inl_allocs} allocs) | speedup={:.2}x",
        b_vr / o_vr
    );

    // 5. Window debug summary (12 windows, zero-fmt fast path vs core::fmt::write!).
    let titles = [
        "Files",
        "AI Chat",
        "Code Studio",
        "Terminal",
        "Web Search",
        "Settings",
        "System Monitor",
        "CranVR",
        "Firefox",
        "Installer",
        "Library",
        "Notes",
    ];
    let win_list: Vec<WindowDebugSummaryItem<'_>> = titles
        .iter()
        .enumerate()
        .map(|(i, &t)| WindowDebugSummaryItem {
            title: t,
            outer_x: 40.0 + i as f32 * 32.0,
            outer_y: 36.0 + i as f32 * 24.0,
            content_w: 800.0,
            content_h: 600.0,
            decorations: false,
            visible: true,
        })
        .collect();
    let mut sum_buf = String::with_capacity(1024);
    let iters_sum = 2000usize;
    let (b_sum, o_sum) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_sum {
                let s = ref_window_debug_summary("Window(3)", "Primary", "Default", &win_list);
                std::hint::black_box(s.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_sum as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_sum {
                write_window_debug_summary_into(
                    &mut sum_buf,
                    "Window(3)",
                    "Primary",
                    "Default",
                    &win_list,
                );
                std::hint::black_box(sum_buf.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_sum as f64
        },
    );
    assert_eq!(
        sum_buf,
        ref_window_debug_summary("Window(3)", "Primary", "Default", &win_list)
    );
    println!(
        "[abab] cranpose_window_summary_12: base={b_sum:.2} us -> opt={o_sum:.2} us | speedup={:.2}x",
        b_sum / o_sum
    );

    // 6. VR paired keys hex parser (16 keys, zero-alloc reused buffer vs allocating parser).
    let mut keys_text = String::new();
    for i in 0..16u8 {
        for _ in 0..32 {
            let _ = write!(keys_text, "{:02x}", i.wrapping_mul(13).wrapping_add(5));
        }
        keys_text.push('\n');
    }
    let mut keys_out = Vec::with_capacity(16);
    parse_paired_keys_hex_into(&keys_text, &mut keys_out);
    let iters_k = 2000usize;
    let (b_k, o_k) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_k {
                let v = ref_parse_paired_keys(&keys_text);
                std::hint::black_box(v.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_k as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_k {
                parse_paired_keys_hex_into(&keys_text, &mut keys_out);
                std::hint::black_box(keys_out.len());
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_k as f64
        },
    );
    assert_eq!(keys_out, ref_parse_paired_keys(&keys_text));
    println!(
        "[abab] vr_parse_paired_keys_16: base={b_k:.2} us -> opt={o_k:.2} us (0 allocs) | speedup={:.2}x",
        b_k / o_k
    );
}
