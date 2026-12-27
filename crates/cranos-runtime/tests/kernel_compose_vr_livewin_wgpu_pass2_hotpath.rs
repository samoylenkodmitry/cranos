// Integration, parity, adversarial, zero-allocation canary, and paired `--release` ABAB
// microbenchmark suite for Stream 319 (`compose_rt`, `vr_host`, `live_window`, `wgpu_custom` Pass 2).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    ComposeSnapshotHasher, InlineCopyList, InlineItemList, append_lifted_summary_into,
    append_vr_channel_diag_json_into, collect_unique_app_tabs_into,
    refresh_cached_display_title_into, str_slice_differs, vr_assign_single_slice,
    vr_cursor_should_send, vr_cursor_uv, vr_pick_free_slot,
};

struct CountingAlloc;

std::thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get().saturating_add(1)));
                let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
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
                let _ = REALLOCS.try_with(|r| r.set(r.get().saturating_add(1)));
                let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOCS.set(0);
    REALLOCS.set(0);
    BYTES.set(0);
    COUNTING.set(true);
    let out = f();
    COUNTING.set(false);
    (out, (ALLOCS.get(), REALLOCS.get(), BYTES.get()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TestRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

#[derive(Clone, Debug)]
struct DropTracker {
    id: u32,
    drops: Arc<AtomicUsize>,
}

impl Drop for DropTracker {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn inline_copy_and_item_lists_match_vec_parity_and_drop_exact() {
    for count in [0usize, 1, 4, 8, 9, 16, 17, 40] {
        let mut inline_u32 = InlineCopyList::<u32, 8>::new(0);
        let mut expected = Vec::new();
        for i in 0..count {
            let val = ((i as u32).wrapping_mul(2654435761) ^ 0x55) & 0xFFFF;
            inline_u32.push(val);
            expected.push(val);
        }
        assert_eq!(inline_u32.len(), count);
        assert_eq!(inline_u32.is_empty(), count == 0);
        assert_eq!(inline_u32.as_slice(), expected.as_slice());

        inline_u32.sort_unstable();
        expected.sort_unstable();
        assert_eq!(inline_u32.as_slice(), expected.as_slice());

        inline_u32.clear();
        assert!(inline_u32.is_empty());
        inline_u32.push(99);
        assert_eq!(inline_u32.as_slice(), &[99]);
    }

    // Non-Copy InlineItemList tracks Drops across inline, spill, clone, and clear boundaries.
    for count in [0usize, 1, 8, 9, 25] {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut list = InlineItemList::<DropTracker, 8>::new();
            for i in 0..count {
                list.push(DropTracker {
                    id: i as u32,
                    drops: Arc::clone(&drops),
                });
            }
            assert_eq!(list.len(), count);
            assert_eq!(list.iter().len(), count);
            for (idx, item) in list.iter().enumerate() {
                assert_eq!(item.id, idx as u32);
            }
            let fwd: Vec<u32> = list.iter().map(|d| d.id).collect();
            let rev: Vec<u32> = list.iter().rev().map(|d| d.id).collect();
            assert_eq!(rev, fwd.iter().copied().rev().collect::<Vec<u32>>());
            let cloned = list.clone();
            assert_eq!(cloned.len(), count);
            drop(cloned);
            assert_eq!(drops.load(Ordering::Relaxed), count);

            list.clear();
            assert!(list.is_empty());
            assert_eq!(drops.load(Ordering::Relaxed), count * 2);
        }
        assert_eq!(drops.load(Ordering::Relaxed), count * 2);
    }
}

#[test]
fn compose_snapshot_hasher_tabs_and_cached_title_parity() {
    let mut h1 = ComposeSnapshotHasher::new();
    h1.write_str_framed("ab");
    h1.write_str_framed("c");
    h1.write_f32(-0.0);

    let mut h2 = ComposeSnapshotHasher::new();
    h2.write_str_framed("a");
    h2.write_str_framed("bc");
    h2.write_f32(0.0);
    assert_ne!(
        h1.finish(),
        h2.finish(),
        "domain framing must separate slices"
    );

    let mut h3 = ComposeSnapshotHasher::new();
    h3.write_str_framed("ab");
    h3.write_str_framed("c");
    h3.write_f32(0.0);
    assert_eq!(
        h1.finish(),
        h3.finish(),
        "signed zeros must canonicalize identically"
    );

    let sample_paths = [
        "/ram/apps/zeta.cp.cs",
        "/ram/apps/alpha.cp.cs",
        "/ram/apps/showcase.cp.cs",
        "/ram/apps/alpha.cp.cs",
        "/ram/apps/.cp.cs",
        "/ram/other/foo.cp.cs",
        "/ram/apps/beta.txt",
        "/ram/apps/beta.cp.cs",
    ];
    let mut got_tabs = vec![String::from("stale_entry")];
    collect_unique_app_tabs_into(
        sample_paths.iter().copied(),
        "/ram/apps/",
        ".cp.cs",
        "showcase",
        &mut got_tabs,
    );
    let mut ref_set = BTreeSet::new();
    for p in sample_paths {
        if let Some(stem) = p
            .strip_prefix("/ram/apps/")
            .and_then(|s| s.strip_suffix(".cp.cs"))
            && !stem.is_empty()
            && stem != "showcase"
        {
            ref_set.insert(String::from(stem));
        }
    }
    let mut expected_tabs = vec![String::from("showcase")];
    expected_tabs.extend(ref_set);
    assert_eq!(got_tabs, expected_tabs);
    assert!(!str_slice_differs(&got_tabs, &expected_tabs));

    // Cached display title stays bit-exact with resolve_v2_display_title_into across mutations.
    let mut cached = String::new();
    let mut prev_t = String::new();
    let mut prev_a = String::new();
    let mut prev_id = 0u32;
    let mut reference = String::new();
    for (title, app_id, win_id) in [
        ("Document.txt - Editor", "org.example.editor", 1),
        ("Document.txt - Editor", "org.example.editor", 1),
        ("", "com.browser.app", 4),
        ("", "", 99),
        ("Final Title", "app.id", 99),
    ] {
        refresh_cached_display_title_into(
            &mut cached,
            &mut prev_t,
            &mut prev_a,
            &mut prev_id,
            title,
            app_id,
            win_id,
        );
        resolve_v2_display_title_into(title, app_id, win_id, &mut reference);
        assert_eq!(cached, reference);
    }
}

#[test]
fn vr_helpers_and_prefix_safe_json_appenders() {
    let mut slices = Vec::new();
    for i in 0..8u32 {
        let rect = TestRect {
            x: i,
            y: i + 1,
            w: 1920,
            h: 1080,
        };
        vr_assign_single_slice(&mut slices, rect);
        assert_eq!(slices, [rect]);
    }

    assert_eq!(vr_pick_free_slot(0b0, 3), Some(0));
    assert_eq!(vr_pick_free_slot(0b101, 3), Some(1));
    assert_eq!(vr_pick_free_slot(0b111, 3), None);
    assert_eq!(vr_pick_free_slot(0, 0), None);
    assert_eq!(vr_pick_free_slot(u32::MAX, 32), None);
    assert_eq!(vr_pick_free_slot(!(1u32 << 31), 32), Some(31));

    assert!(!vr_cursor_should_send(false, 10, 5, 1_000, 0, 100));
    assert!(vr_cursor_should_send(true, 10, 9, 100, 100, 1_000));
    assert!(!vr_cursor_should_send(true, 10, 10, 150, 100, 100));
    assert!(vr_cursor_should_send(true, 10, 10, 200, 100, 100));

    assert_eq!(vr_cursor_uv(0, 540, 1920, 1080), [0.0, 0.5]);
    assert_eq!(vr_cursor_uv(9999, 9999, 0, 0), [1.0, 1.0]);

    // Prefix-safety: embedded append_*_into must NEVER clear existing prefix bytes.
    let mut json = String::from(r#"{"ok":true,"diag":"#);
    append_vr_channel_diag_json_into(&mut json, 1, 2, 1920, 1080, 90, 42);
    json.push_str(r#","label":"#);
    append_lifted_summary_into(&mut json, "Term \"App\"\n\\1", 1280, 720);
    json.push('}');
    assert!(json.starts_with(r#"{"ok":true,"diag":{"channel":1,"#));
    assert!(json.contains(r#","label":"Term \"App\"\n\\1 (1280x720)"}"#));
}

#[test]
fn adversarial_probes_never_panic_over_600_cases() {
    let mut s = String::with_capacity(256);
    let mut tabs = Vec::with_capacity(8);
    let mut cached = String::with_capacity(64);
    let mut prev_t = String::with_capacity(64);
    let mut prev_a = String::with_capacity(64);
    let mut prev_id = 0u32;

    for probe in 0u64..700 {
        let mask = probe.wrapping_mul(0x9E37_79B9_7F4A_7C15) as u32;
        let max_slots = (probe % 40) as usize;
        let _ = vr_pick_free_slot(mask, max_slots);

        let uv = vr_cursor_uv(
            (probe as u32).wrapping_mul(100),
            (probe as u32).wrapping_mul(17),
            (probe % 4) as u32 * 640,
            ((probe / 4) % 4) as u32 * 360,
        );
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));

        s.clear();
        s.push_str("{\"prefix\":true,\"v\":");
        append_vr_channel_diag_json_into(
            &mut s,
            (probe % 8) as usize,
            (probe & 0xFF) as u8,
            (probe * 13) as u32,
            (probe * 7) as u32,
            ((probe % 120) + 1) as u32,
            probe as u32,
        );
        assert!(s.starts_with("{\"prefix\":true,\"v\":"));

        let nasty = match probe % 5 {
            0 => "",
            1 => "\x00\x01\x1f\"\\",
            2 => "multi\nline\t\rtext",
            3 => "🦀rust\\os/\"test\"",
            _ => "normal_title",
        };
        append_lifted_summary_into(&mut s, nasty, probe as u32, (probe ^ 0xFF) as u32);
        refresh_cached_display_title_into(
            &mut cached,
            &mut prev_t,
            &mut prev_a,
            &mut prev_id,
            nasty,
            "org.probe.app",
            (probe % 5) as u32,
        );

        let p_slice = [
            "/ram/apps/one.cp.cs",
            "/ram/apps/",
            "/ram/apps/two.cp.cs",
            "/wrong/dir/three.cp.cs",
        ];
        collect_unique_app_tabs_into(
            p_slice.iter().copied(),
            "/ram/apps/",
            ".cp.cs",
            if probe.is_multiple_of(3) {
                "showcase"
            } else {
                ""
            },
            &mut tabs,
        );
    }
}

#[test]
fn steady_state_zero_alloc_canaries_across_10000_iters() {
    let mut slices = vec![TestRect {
        x: 0,
        y: 0,
        w: 1920,
        h: 1080,
    }];
    let mut json = String::with_capacity(1024);
    let mut tabs = Vec::with_capacity(8);
    let paths = [
        "/ram/apps/showcase.cp.cs",
        "/ram/apps/bench.cp.cs",
        "/ram/apps/notes.cp.cs",
        "/ram/apps/weather.cp.cs",
    ];
    collect_unique_app_tabs_into(
        paths.iter().copied(),
        "/ram/apps/",
        ".cp.cs",
        "showcase",
        &mut tabs,
    );

    let mut cached_title = String::with_capacity(64);
    let mut prev_t = String::with_capacity(64);
    let mut prev_a = String::with_capacity(64);
    let mut prev_id = 0u32;
    refresh_cached_display_title_into(
        &mut cached_title,
        &mut prev_t,
        &mut prev_a,
        &mut prev_id,
        "Editor - untitled.rs",
        "org.cranos.editor",
        7,
    );

    let ((), stats) = measure_allocs(|| {
        for i in 0..10_000u32 {
            let mut copy_list = InlineCopyList::<u32, 8>::new(0);
            let mut item_list = InlineItemList::<(u32, u64), 8>::new();
            for j in 0..8u32 {
                copy_list.push(i.wrapping_add(j));
                item_list.push((j, u64::from(i)));
            }
            copy_list.sort_unstable();
            black_box(copy_list.as_slice());
            black_box(item_list.len());

            vr_assign_single_slice(
                &mut slices,
                TestRect {
                    x: i & 15,
                    y: 0,
                    w: 1920,
                    h: 1080,
                },
            );
            black_box(vr_pick_free_slot(0b010, 3));

            let mut hasher = ComposeSnapshotHasher::new();
            hasher.write_u64(u64::from(i));
            hasher.write_str_framed("editor_state");
            hasher.write_f32(1.25);
            black_box(hasher.finish());

            collect_unique_app_tabs_into(
                paths.iter().copied(),
                "/ram/apps/",
                ".cp.cs",
                "showcase",
                &mut tabs,
            );
            refresh_cached_display_title_into(
                &mut cached_title,
                &mut prev_t,
                &mut prev_a,
                &mut prev_id,
                "Editor - untitled.rs",
                "org.cranos.editor",
                7,
            );

            json.clear();
            json.push_str("{\"ok\":true,\"data\":");
            append_vr_channel_diag_json_into(&mut json, 0, 1, 1920, 1080, 120, i);
            append_lifted_summary_into(&mut json, "Terminal", 1280, 720);
            json.push('}');
            black_box(json.as_str());
        }
    });
    assert_eq!(stats, (0, 0, 0), "expected strictly zero heap allocations");
}

#[test]
fn paired_abab_benchmarks_pass2() {
    #[cfg(debug_assertions)]
    let iters = 5_000usize;
    #[cfg(not(debug_assertions))]
    let iters = 250_000usize;

    let run_pair = |mut bench_a: Box<dyn FnMut()>, mut bench_b: Box<dyn FnMut()>| -> (f64, f64) {
        let mut ns_a = 0u128;
        let mut ns_b = 0u128;
        for round in 0..4 {
            if round % 2 == 0 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    bench_a();
                }
                ns_a += t0.elapsed().as_nanos();
                let t1 = Instant::now();
                for _ in 0..iters {
                    bench_b();
                }
                ns_b += t1.elapsed().as_nanos();
            } else {
                let t1 = Instant::now();
                for _ in 0..iters {
                    bench_b();
                }
                ns_b += t1.elapsed().as_nanos();
                let t0 = Instant::now();
                for _ in 0..iters {
                    bench_a();
                }
                ns_a += t0.elapsed().as_nanos();
            }
        }
        (ns_a as f64 / 1e6, ns_b as f64 / 1e6)
    };

    // 1. wgpu_custom BindGroupLayout + BindGroup inline list (8 entries) vs fresh Vec allocs
    let (vec_ms, inline_ms) = run_pair(
        Box::new(|| {
            let mut dyn_b = vec![3u32, 1u32];
            dyn_b.sort_unstable();
            let mut entries = Vec::with_capacity(8);
            for k in 0..8u32 {
                entries.push((k, u64::from(k) * 256));
            }
            black_box((dyn_b, entries));
        }),
        Box::new(|| {
            let mut dyn_b = InlineCopyList::<u32, 8>::new(0);
            dyn_b.push(3u32);
            dyn_b.push(1u32);
            dyn_b.sort_unstable();
            let mut entries = InlineItemList::<(u32, u64), 8>::new();
            for k in 0..8u32 {
                entries.push((k, u64::from(k) * 256));
            }
            black_box((dyn_b, entries));
        }),
    );

    // 2. vr_host FrameMeta single-rect slice reuse vs per-frame vec![Rect]
    let mut reusable_slices = vec![TestRect {
        x: 0,
        y: 0,
        w: 1920,
        h: 1080,
    }];
    let (fm_alloc_ms, fm_reuse_ms) = run_pair(
        Box::new(|| {
            let s = vec![TestRect {
                x: 0,
                y: 0,
                w: 1920,
                h: 1080,
            }];
            black_box(s);
        }),
        Box::new(|| {
            vr_assign_single_slice(
                &mut reusable_slices,
                TestRect {
                    x: 0,
                    y: 0,
                    w: 1920,
                    h: 1080,
                },
            );
            black_box(&reusable_slices);
        }),
    );

    // 3. compose_rt collect_unique_app_tabs_into reuse vs Vec<String> + sort collect
    let paths = [
        "/ram/apps/showcase.cp.cs",
        "/ram/apps/clock.cp.cs",
        "/ram/apps/sys_mon.cp.cs",
        "/ram/apps/notes.cp.cs",
    ];
    let mut tabs_buf = Vec::with_capacity(8);
    let (tabs_alloc_ms, tabs_reuse_ms) = run_pair(
        Box::new(|| {
            let mut names: Vec<String> = paths
                .iter()
                .filter_map(|p| {
                    p.strip_prefix("/ram/apps/")
                        .and_then(|s| s.strip_suffix(".cp.cs"))
                        .map(String::from)
                })
                .collect();
            names.sort();
            let mut out = vec![String::from("showcase")];
            for n in names {
                if n != "showcase" {
                    out.push(n);
                }
            }
            black_box(out);
        }),
        Box::new(|| {
            collect_unique_app_tabs_into(
                paths.iter().copied(),
                "/ram/apps/",
                ".cp.cs",
                "showcase",
                &mut tabs_buf,
            );
            black_box(&tabs_buf);
        }),
    );

    // 4. live_window cached display title vs resolving per frame
    let mut cache_str = String::with_capacity(64);
    let mut prev_t = String::with_capacity(64);
    let mut prev_a = String::with_capacity(64);
    let mut prev_id = 0u32;
    refresh_cached_display_title_into(
        &mut cache_str,
        &mut prev_t,
        &mut prev_a,
        &mut prev_id,
        "Terminal - zsh",
        "org.cranos.terminal",
        1,
    );
    let (title_uncached_ms, title_cached_ms) = run_pair(
        Box::new(|| {
            let mut dt = String::new();
            resolve_v2_display_title_into("Terminal - zsh", "org.cranos.terminal", 1, &mut dt);
            black_box(dt);
        }),
        Box::new(|| {
            refresh_cached_display_title_into(
                &mut cache_str,
                &mut prev_t,
                &mut prev_a,
                &mut prev_id,
                "Terminal - zsh",
                "org.cranos.terminal",
                1,
            );
            black_box(cache_str.as_str());
        }),
    );

    println!(
        "[ABAB iters={iters}] wgpu_inline_bg={:.2}ms vs vec={:.2}ms ({:.2}x) | \
         vr_framemeta_reuse={:.2}ms vs vec={:.2}ms ({:.2}x) | \
         compose_tabs_reuse={:.2}ms vs vec={:.2}ms ({:.2}x) | \
         livewin_title_cache={:.2}ms vs uncached={:.2}ms ({:.2}x)",
        inline_ms,
        vec_ms,
        vec_ms / inline_ms.max(0.001),
        fm_reuse_ms,
        fm_alloc_ms,
        fm_alloc_ms / fm_reuse_ms.max(0.001),
        tabs_reuse_ms,
        tabs_alloc_ms,
        tabs_alloc_ms / tabs_reuse_ms.max(0.001),
        title_cached_ms,
        title_uncached_ms,
        title_uncached_ms / title_cached_ms.max(0.001),
    );
}
