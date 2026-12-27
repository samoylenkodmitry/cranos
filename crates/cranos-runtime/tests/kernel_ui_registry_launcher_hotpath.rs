use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_apps_bridge_hotpath::write_lowercase_ext_into;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    CompactCaptureExt, StackOrSpillList, append_debug_str_into, apply_pref_batch_in_map,
    classify_capture_sink, move_indexed_items_into, normalize_win_image_path_into,
    remove_pref_in_map, resolve_sorted_image_program_labels, sort_and_dedup_strings,
    trim_string_in_place, upsert_pref_in_map,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOC_COUNT.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = REALLOC_COUNT.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn touch_tls() {
    COUNTING.with(|c| c.set(false));
    ALLOC_COUNT.with(|n| n.set(0));
    REALLOC_COUNT.with(|n| n.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    touch_tls();
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

enum DummyExecErr {
    TimedOut { ns: u64, tag: &'static str },
    BadPage(u32),
}

impl fmt::Debug for DummyExecErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TimedOut { ns, tag } => write!(f, "TimedOut {{ ns: {ns}, tag: {tag:?} }}"),
            Self::BadPage(page) => write!(f, "BadPage({page})"),
        }
    }
}

fn baseline_classify<'a>(
    mime: &str,
    ext: &'a str,
    prefix: &str,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'a str,
) {
    let mime_static: &'static str = match mime {
        "image/jpeg" | "image/jpg" => "image/jpeg",
        "image/webp" => "image/webp",
        "video/mp4" => "video/mp4",
        "video/x-matroska" => "video/x-matroska",
        "" | "image/png" => "image/png",
        _ => "application/octet-stream",
    };
    let is_video = mime_static == "video/mp4"
        || mime_static == "video/x-matroska"
        || ext.eq_ignore_ascii_case("mp4")
        || ext.eq_ignore_ascii_case("mkv");
    let kind = if is_video {
        "video"
    } else if prefix == "cranshot" {
        "cutout"
    } else {
        "screenshot"
    };
    let verb = if is_video {
        "Saved recording"
    } else {
        "Saved cut"
    };
    let re = if ext.is_empty() {
        if is_video { "mp4" } else { "png" }
    } else {
        ext
    };
    (
        mime_static,
        kind,
        verb,
        if prefix.is_empty() { "cranshot" } else { "" },
        re,
    )
}

#[test]
fn parity_capture_prefs_and_paths_exact() {
    // 1. CompactCaptureExt exact byte parity with write_lowercase_ext_into
    for (fname, fallback) in [
        ("shot.PNG", "png"),
        ("clip.Mp4", "png"),
        ("archive.Mkv", "png"),
        ("no_extension", "png"),
        ("dot.", "png"),
        (".hidden", "png"),
        ("photo.JPeG", "png"),
        ("multi.dot.WebP", "png"),
        ("long.verylongextensionpast16bytes", "png"),
        ("unicode.Ümlaut", "png"),
        ("", "png"),
    ] {
        let mut expected = String::new();
        write_lowercase_ext_into(&mut expected, fname, fallback);
        let compact = CompactCaptureExt::from_filename(fname, fallback);
        assert_eq!(compact.as_str(), expected, "fname={fname}");
    }

    // 2. classify_capture_sink parity
    for mime in [
        "",
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "video/mp4",
        "video/x-matroska",
        "application/pdf",
    ] {
        for ext in ["", "png", "MP4", "mkv", "jpeg"] {
            for prefix in ["", "cranshot", "cranos"] {
                let spec = classify_capture_sink(mime, ext, prefix);
                let (bm, bk, bv, _, be) = baseline_classify(mime, ext, prefix);
                assert_eq!(spec.mime, bm);
                assert_eq!(spec.kind, bk);
                assert_eq!(spec.verb, bv);
                assert_eq!(spec.ext, be);
                assert_eq!(
                    spec.prefix,
                    if prefix.is_empty() {
                        "cranshot"
                    } else {
                        prefix
                    }
                );
            }
        }
    }

    // 3. Preference upsert/batch/remove exact parity vs naive insert/remove
    let mut opt = BTreeMap::new();
    let mut naive = BTreeMap::new();
    assert!(upsert_pref_in_map(&mut opt, "theme", "dark"));
    naive.insert(String::from("theme"), String::from("dark"));
    assert!(!upsert_pref_in_map(&mut opt, "theme", "dark"));
    assert!(upsert_pref_in_map(&mut opt, "theme", "light"));
    naive.insert(String::from("theme"), String::from("light"));
    assert_eq!(opt, naive);

    let mut batch = BTreeMap::new();
    batch.insert(String::from("theme"), String::from("light"));
    batch.insert(String::from("zoom"), String::from("125"));
    assert!(apply_pref_batch_in_map(
        &mut opt,
        &batch,
        &[String::from("missing")]
    ));
    assert!(!apply_pref_batch_in_map(&mut opt, &batch, &[]));
    assert!(remove_pref_in_map(&mut opt, "zoom"));
    assert!(!remove_pref_in_map(&mut opt, "zoom"));
    naive.remove("zoom");
    assert_eq!(opt, naive);

    // 4. trim_string_in_place & normalize_win_image_path_into
    for raw in [
        "",
        "   ",
        "\t\n  win11.img  \r\n",
        "vol1:/images/win11.img",
        "  vol0:/cranos/win11.img  ",
        "custom.img",
        "C:\\Program Files\\App\\app.exe",
        "  C:\\Games\\Game.exe  ",
    ] {
        let mut s = String::from(raw);
        trim_string_in_place(&mut s);
        assert_eq!(s, raw.trim(), "raw={raw:?}");

        let mut path = String::from("STALE_PREFIX");
        normalize_win_image_path_into(&mut path, raw);
        let expected_path = if raw.trim().contains(":/") {
            String::from(raw.trim())
        } else {
            format!("vol0:/cranos/{}", raw.trim())
        };
        assert_eq!(path, expected_path);
    }

    // 5. append_debug_str_into non-clear check
    let errs = [
        DummyExecErr::TimedOut {
            ns: 1000,
            tag: "run",
        },
        DummyExecErr::BadPage(0xDEAD),
    ];
    for e in &errs {
        let mut out = String::from("ERR=");
        append_debug_str_into(&mut out, e);
        assert_eq!(out, format!("ERR={e:?}"));
    }
}

#[test]
fn parity_collections_stack_list_sort_and_move_indexed() {
    // 1. StackOrSpillList inline (<= 4) and spill (> 4)
    for count in [0usize, 1, 2, 4, 5, 17] {
        let mut list = StackOrSpillList::<String, 4>::new();
        assert!(list.is_empty());
        for i in 0..count {
            list.push(format!("item-{i}"));
        }
        assert_eq!(list.len(), count);
        assert_eq!(list.is_empty(), count == 0);
        let expected: Vec<String> = (0..count).map(|i| format!("item-{i}")).collect();
        let mut drained = Vec::with_capacity(count);
        let mut list2 = StackOrSpillList::<String, 4>::new();
        for i in 0..count {
            list2.push(format!("item-{i}"));
        }
        list2.drain_each(|s| drained.push(s));
        assert_eq!(drained, expected);
        assert!(list2.is_empty());

        let iter = list.into_iter();
        assert_eq!(iter.len(), count);
        let collected: Vec<String> = iter.collect();
        assert_eq!(collected, expected);
    }

    // 2. sort_and_dedup_strings & resolve_sorted_image_program_labels
    let mut progs = vec![
        String::from("xterm"),
        String::from("firefox"),
        String::from("firefox"),
    ];
    let extras = vec![
        String::from("alacritty"),
        String::from("xterm"),
        String::from("gimp"),
    ];
    let mut resolved = vec![(String::from("stale"), String::from("stale"))];
    resolve_sorted_image_program_labels(
        &mut progs,
        extras,
        |p| match p {
            "firefox" => Some(String::from("Firefox Browser")),
            "gimp" => Some(String::from("GIMP")),
            _ => None,
        },
        |p| format!("App:{p}"),
        &mut resolved,
    );
    assert_eq!(
        resolved,
        vec![
            (String::from("alacritty"), String::from("App:alacritty")),
            (String::from("firefox"), String::from("Firefox Browser")),
            (String::from("gimp"), String::from("GIMP")),
            (String::from("xterm"), String::from("App:xterm")),
        ]
    );

    // 3. sort_and_dedup_strings on 0/1/dup
    let mut empty: Vec<String> = Vec::new();
    sort_and_dedup_strings(&mut empty);
    assert!(empty.is_empty());
    let mut one = vec![String::from("a")];
    sort_and_dedup_strings(&mut one);
    assert_eq!(one, vec![String::from("a")]);

    // 4. move_indexed_items_into exact order + dedup + >256 heap bitmask path
    for total in [0usize, 1, 8, 64, 300] {
        let mut pool: Vec<String> = (0..total).map(|i| format!("slot-{i}")).collect();
        let indices: Vec<usize> = if total == 0 {
            vec![0, 5]
        } else {
            vec![total - 1, 0, total / 2, total - 1, total + 10]
        };
        let mut out = vec![String::from("stale")];
        move_indexed_items_into(&mut pool, &indices, &mut out, || String::from(""));
        if total == 0 {
            assert!(out.is_empty());
        } else {
            let mut expected = vec![format!("slot-{}", total - 1)];
            if total - 1 != 0 {
                expected.push(String::from("slot-0"));
            }
            if total / 2 != 0 && total / 2 != total - 1 {
                expected.push(format!("slot-{}", total / 2));
            }
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn adversarial_fail_closed_700_probes_zero_panics() {
    let mut map = BTreeMap::new();
    let mut scratch = String::with_capacity(64);
    let mut out_items: Vec<String> = Vec::with_capacity(8);

    // 250 CompactCaptureExt probes (weird dots, UTF-8, NULs, long exts, empty)
    for i in 0..250usize {
        let fname = match i % 5 {
            0 => "....",
            1 => "weird.\0\x7f\u{e9}ext_longer_than_sixteen_bytes_total",
            2 => "plainfile",
            3 => "UPPER.MKV",
            _ => "",
        };
        let ext = CompactCaptureExt::from_filename(fname, "png");
        let spec = classify_capture_sink(
            if i % 3 == 0 { "unknown/x-bin" } else { "" },
            ext.as_str(),
            if i % 2 == 0 { "" } else { "cranshot" },
        );
        assert!(!spec.mime.is_empty());
        assert!(!spec.prefix.is_empty());
        assert!(!spec.ext.is_empty());
    }

    // 250 trim + normalize_win_image_path_into + pref upsert/remove probes
    for i in 0..250usize {
        let key = if i % 2 == 0 { "k\0a" } else { "pref_key" };
        let val = match i % 4 {
            0 => "   ",
            1 => "\t  vol0:/x\n",
            2 => "img_only.img",
            _ => "  \u{2003}spaced\u{3000} ",
        };
        upsert_pref_in_map(&mut map, key, val);
        normalize_win_image_path_into(&mut scratch, val);
        assert!(!scratch.contains('\n'));
        trim_string_in_place(&mut scratch);
        if i % 7 == 0 {
            let _ = remove_pref_in_map(&mut map, key);
        }
    }

    // 200 move_indexed_items_into & StackOrSpillList edge probes (OOB indices, empty, duplicates)
    for i in 0..200usize {
        let len = i % 9;
        let mut pool: Vec<String> = (0..len).map(|j| format!("p{j}")).collect();
        let bad_indices = [0usize, usize::MAX, usize::MAX - 1, 1, 1, len, len + 500];
        move_indexed_items_into(&mut pool, &bad_indices, &mut out_items, String::new);
        assert!(out_items.len() <= len);

        let mut list = StackOrSpillList::<usize, 4>::new();
        for k in 0..(i % 7) {
            list.push(k);
        }
        assert_eq!(list.into_iter().count(), i % 7);
    }
}

#[test]
fn canary_steady_state_zero_allocs_16000_ops() {
    // Pre-seed maps and reusable scratch buffers outside the counted window.
    let mut prefs = BTreeMap::new();
    for k in ["theme", "scale", "last_tab", "audio_out"] {
        prefs.insert(String::from(k), String::with_capacity(32));
        upsert_pref_in_map(&mut prefs, k, "initial_val");
    }
    let mut batch = BTreeMap::new();
    batch.insert(String::from("theme"), String::with_capacity(16));
    batch.insert(String::from("scale"), String::with_capacity(16));
    let batch_vals = ["dark", "light", "system", "high"];
    let mut path_buf = String::with_capacity(64);
    let mut pool = [
        "app_a", "app_b", "app_c", "app_d", "app_e", "app_f", "app_g", "app_h",
    ];
    let mut moved: Vec<&'static str> = Vec::with_capacity(8);
    let mut trim_buf = String::with_capacity(64);

    let (check, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..4_000usize {
            let v = batch_vals[i & 3];
            upsert_pref_in_map(&mut prefs, "theme", v);
            upsert_pref_in_map(&mut prefs, "scale", "100pct");
            apply_pref_batch_in_map(&mut prefs, &batch, &[]);

            let ext = CompactCaptureExt::from_filename(
                if i.is_multiple_of(2) {
                    "frame_001.PNG"
                } else {
                    "video_002.MKV"
                },
                "png",
            );
            let spec = classify_capture_sink("image/png", ext.as_str(), "cranshot");
            acc = acc.wrapping_add(spec.ext.len() + spec.verb.len());

            let mut list = StackOrSpillList::<usize, 4>::new();
            for slot in 0..4 {
                list.push(slot ^ (i & 3));
            }
            for v in list {
                acc = acc.wrapping_add(v);
            }

            normalize_win_image_path_into(&mut path_buf, "  win11_dev.img  ");
            trim_buf.clear();
            trim_buf.push_str("  C:\\Games\\App.exe  ");
            trim_string_in_place(&mut trim_buf);
            acc = acc.wrapping_add(path_buf.len() + trim_buf.len());

            move_indexed_items_into(&mut pool, &[6, 2, 0, 5], &mut moved, || "");
            for (idx, item) in moved.iter().enumerate() {
                acc = acc.wrapping_add(item.len());
                pool[[6, 2, 0, 5][idx]] = *item;
            }
        }
        black_box(acc)
    });

    assert_ne!(check, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state UI/registry/capture/launcher ops must perform 0 heap allocs/reallocs/bytes"
    );
}

fn bench_pair(
    name: &str,
    iters: usize,
    mut base: impl FnMut() -> u64,
    mut opt: impl FnMut() -> u64,
) {
    let mut base_min = u128::MAX;
    let mut opt_min = u128::MAX;
    let mut checksum = 0u64;

    for round in 0..4usize {
        let (base_sum, opt_sum) = if round % 2 == 0 {
            let t0 = Instant::now();
            let b = black_box(base());
            base_min = base_min.min(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let o = black_box(opt());
            opt_min = opt_min.min(t1.elapsed().as_nanos());
            (b, o)
        } else {
            let t1 = Instant::now();
            let o = black_box(opt());
            opt_min = opt_min.min(t1.elapsed().as_nanos());

            let t0 = Instant::now();
            let b = black_box(base());
            base_min = base_min.min(t0.elapsed().as_nanos());
            (b, o)
        };
        assert_eq!(base_sum, opt_sum, "{name}: checksum mismatch");
        checksum = opt_sum;
    }

    let speedup = (base_min as f64) / (opt_min.max(1) as f64);
    println!(
        "[ABAB {name}] iters={iters} base_min_ns={base_min} opt_min_ns={opt_min} speedup={speedup:.2}x checksum={checksum:#x}"
    );
}

#[derive(Clone, Debug)]
struct BenchLauncherItem {
    tag: String,
    name: String,
    detail: String,
    running: bool,
}

impl fmt::Display for DummyExecErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[test]
fn paired_release_abab_benchmarks() {
    // 1. CranosPreferences::set existing keys (reused key/value buffers vs BTreeMap::insert clones)
    let mut pref_base = BTreeMap::new();
    let mut pref_opt = BTreeMap::new();
    for map in [&mut pref_base, &mut pref_opt] {
        for k in ["ui.theme", "ui.scale", "win.geom", "audio.vol"] {
            map.insert(String::from(k), String::from("preset_value_000"));
        }
    }
    let vals = [
        "preset_value_001",
        "preset_value_002",
        "preset_value_003",
        "preset_value_004",
    ];
    let iters_pref = if cfg!(debug_assertions) {
        256usize
    } else {
        60_000usize
    };
    bench_pair(
        "prefs_upsert_reuse",
        iters_pref,
        || {
            let mut acc = 0u64;
            for i in 0..iters_pref {
                let v = black_box(vals[i & 3]);
                pref_base.insert(String::from("ui.theme"), String::from(v));
                acc = acc.wrapping_add(pref_base["ui.theme"].as_bytes()[15] as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_pref {
                let v = black_box(vals[i & 3]);
                let _ = upsert_pref_in_map(&mut pref_opt, "ui.theme", v);
                acc = acc.wrapping_add(pref_opt["ui.theme"].as_bytes()[15] as u64);
            }
            acc
        },
    );

    // 2. Capture sink extension normalization (`CompactCaptureExt` inline stack vs String + clone)
    let names = [
        "Screenshot_01.PNG",
        "Capture_02.JPEG",
        "Movie_03.MKV",
        "Clip_04.mp4",
    ];
    let iters_ext = if cfg!(debug_assertions) {
        256usize
    } else {
        100_000usize
    };
    bench_pair(
        "capture_compact_ext_stack",
        iters_ext,
        || {
            let mut acc = 0u64;
            for i in 0..iters_ext {
                let f = black_box(names[i & 3]);
                let mut ext = String::with_capacity(8);
                write_lowercase_ext_into(&mut ext, f, "png");
                let ext2 = ext.clone();
                acc = acc.wrapping_add(ext2.len() as u64 + ext2.as_bytes()[0] as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_ext {
                let f = black_box(names[i & 3]);
                let ext = CompactCaptureExt::from_filename(f, "png");
                let ext2 = ext.clone();
                let s = ext2.as_str();
                acc = acc.wrapping_add(s.len() as u64 + s.as_bytes()[0] as u64);
            }
            acc
        },
    );

    // 3. `interactive::Windows` 4-slot inline list vs Vec::with_capacity when allocation is not DCE'd
    let app_names = ["ButtonApp", "CounterApp", "TimerApp", "NotesApp"];
    let iters_win = if cfg!(debug_assertions) {
        256usize
    } else {
        40_000usize
    };
    bench_pair(
        "interactive_inline_4slots",
        iters_win,
        || {
            let mut acc = 0u64;
            for i in 0..iters_win {
                let mut v = Vec::with_capacity(black_box(4));
                for slot in 0..4usize {
                    v.push((slot as u64 + 1, app_names[(i + slot) & 3].len() as u64));
                }
                let v = black_box(v);
                for (id, len) in v {
                    acc = acc.wrapping_add(id ^ len);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_win {
                let mut v = StackOrSpillList::<(u64, u64), 4>::new();
                for slot in 0..4usize {
                    v.push((slot as u64 + 1, app_names[(i + slot) & 3].len() as u64));
                }
                v.drain_each(|(id, len)| {
                    acc = acc.wrapping_add(id ^ len);
                });
            }
            acc
        },
    );

    // 4. Launcher match move (`move_indexed_items_into` vs cloning matched `BenchLauncherItem`s)
    let source_items: Vec<BenchLauncherItem> = (0..48usize)
        .map(|i| BenchLauncherItem {
            tag: format!("launcher:container:{i}"),
            name: format!("Container Application {i}"),
            detail: String::from("Venus GPU · Saved"),
            running: i % 3 == 0,
        })
        .collect();
    let match_indices = [0usize, 3, 7, 12, 18, 25, 33, 41];
    let iters_move = if cfg!(debug_assertions) {
        128usize
    } else {
        20_000usize
    };
    bench_pair(
        "launcher_move_matched_items",
        iters_move,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_move {
                let pool = source_items.clone();
                let mut matched = Vec::with_capacity(match_indices.len());
                for &idx in black_box(&match_indices) {
                    matched.push(pool[idx].clone());
                }
                for item in &matched {
                    acc = acc.wrapping_add(
                        item.tag.len() as u64
                            + item.name.len() as u64
                            + item.detail.len() as u64
                            + u64::from(item.running),
                    );
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut matched = Vec::with_capacity(match_indices.len());
            for _ in 0..iters_move {
                let mut pool = source_items.clone();
                move_indexed_items_into(&mut pool, black_box(&match_indices), &mut matched, || {
                    BenchLauncherItem {
                        tag: String::new(),
                        name: String::new(),
                        detail: String::new(),
                        running: false,
                    }
                });
                for item in &matched {
                    acc = acc.wrapping_add(
                        item.tag.len() as u64
                            + item.name.len() as u64
                            + item.detail.len() as u64
                            + u64::from(item.running),
                    );
                }
            }
            acc
        },
    );

    // 5. Windows VM image path normalization (reused scratch buffer vs per-profile String alloc)
    let raw_imgs = [
        "  win11.img ",
        "vol1:/cranos/win11_pro.img",
        "win_work.img",
        "  vol0:/cranos/win.img  ",
    ];
    let iters_norm = if cfg!(debug_assertions) {
        256usize
    } else {
        80_000usize
    };
    bench_pair(
        "registry_win_image_norm_reuse",
        iters_norm,
        || {
            let mut acc = 0u64;
            for i in 0..iters_norm {
                let raw = black_box(raw_imgs[i & 3]);
                let trimmed = raw.trim();
                let s = if trimmed.contains(":/") {
                    String::from(trimmed)
                } else {
                    format!("vol0:/cranos/{trimmed}")
                };
                acc = acc.wrapping_add(s.len() as u64 + s.as_bytes()[0] as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut scratch = String::with_capacity(48);
            for i in 0..iters_norm {
                let raw = black_box(raw_imgs[i & 3]);
                normalize_win_image_path_into(&mut scratch, raw);
                acc = acc.wrapping_add(scratch.len() as u64 + scratch.as_bytes()[0] as u64);
            }
            acc
        },
    );

    // 6. `trim_string_in_place` vs `String::from(s.trim())`
    let iters_trim = if cfg!(debug_assertions) {
        256usize
    } else {
        80_000usize
    };
    bench_pair(
        "registry_trim_in_place",
        iters_trim,
        || {
            let mut acc = 0u64;
            for i in 0..iters_trim {
                let mut cmd = if i.is_multiple_of(2) {
                    String::from("  C:\\Program Files\\App\\app.exe  ")
                } else {
                    String::from("C:\\Games\\Steam\\game.exe")
                };
                cmd = String::from(black_box(cmd.as_str()).trim());
                acc = acc.wrapping_add(cmd.len() as u64 + cmd.as_bytes()[0] as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_trim {
                let mut cmd = if i.is_multiple_of(2) {
                    String::from("  C:\\Program Files\\App\\app.exe  ")
                } else {
                    String::from("C:\\Games\\Steam\\game.exe")
                };
                trim_string_in_place(black_box(&mut cmd));
                acc = acc.wrapping_add(cmd.len() as u64 + cmd.as_bytes()[0] as u64);
            }
            acc
        },
    );
}
