use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_shell::chrome::{Bar, FramedBody, LightActions, resize_edge_rects};
use cranos_shell::controls::{
    Action, CursorText, PopUpButton, Segments, popup_description_into, segment_tag_into,
};
use cranos_shell::icons::AppIcon;
use cranos_shell::shell::{
    Dock, DockItem, DockSink, dock_label, dock_label_str, dock_pull_step, sync_dock_places,
};
use cranos_shell::theme::{metric, palette, size, text};
use cranpose::WindowResizeDirection;
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_pixels::PixelsRenderer;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    (count, res)
}

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
}

fn sample_dock_groups() -> Vec<Vec<DockItem>> {
    let noop = Action::new(|| {});
    let make = |tag: &str, name: &str, movable: bool, running: bool| DockItem {
        tag: String::from(tag),
        name: String::from(name),
        icon: AppIcon::Terminal,
        badge: String::new(),
        running,
        open: false,
        movable,
        on_click: noop.clone(),
    };
    vec![
        vec![make("dock:launcher", "Launcher", false, false)],
        vec![
            make("dock:files", "Files", true, true),
            make("dock:chat", "AI Chat", true, true),
            make("dock:web", "Web Search", true, false),
            make("dock:code", "Code Studio", true, true),
            make("dock:term", "Terminal", true, true),
            make("dock:models", "Models & GPU", true, false),
            make("dock:system", "System & Triage", true, false),
            make("dock:cranvr", "CranVR", true, false),
        ],
        vec![
            make("dock:guest:0", "Firefox", false, true),
            make("dock:guest:1", "VS Code", false, true),
        ],
    ]
}

fn ref_collect_dock_places(groups: &[Vec<DockItem>]) -> Vec<(String, f32)> {
    let step = metric::DOCK_ICON + metric::DOCK_GAP;
    let mut next = metric::DOCK_GAP * 0.5 + 1.0;
    let mut out = Vec::new();
    for group in groups.iter().filter(|g| !g.is_empty()) {
        let left = next;
        next += step * group.len() as f32 + 9.0;
        for (at, item) in group.iter().enumerate() {
            if item.movable {
                out.push((item.tag.clone(), left + step * at as f32));
            }
        }
    }
    out
}

#[test]
fn dock_places_pull_resize_and_controls_parity_zero_alloc() {
    assert_alloc_canary_active();

    let mut groups = sample_dock_groups();
    let expected = ref_collect_dock_places(&groups);
    let mut cached = Vec::new();
    assert!(sync_dock_places(&mut cached, &groups));
    assert_eq!(cached, expected);

    // Steady-state 5,000 recompositions must allocate 0 times and report unchanged.
    let (allocs, changed_count) = count_thread_allocs(|| {
        let mut c = 0usize;
        for _ in 0..5000 {
            if sync_dock_places(&mut cached, &groups) {
                c += 1;
            }
        }
        c
    });
    assert_eq!(
        allocs, 0,
        "steady-state sync_dock_places must allocate 0 times"
    );
    assert_eq!(changed_count, 0);

    // Mutation (swap two icons + truncate) updates in-place cleanly.
    groups[1].swap(1, 3);
    assert!(sync_dock_places(&mut cached, &groups));
    assert_eq!(cached, ref_collect_dock_places(&groups));
    groups[1].pop();
    assert!(sync_dock_places(&mut cached, &groups));
    assert_eq!(cached, ref_collect_dock_places(&groups));

    // Zero-alloc borrowed dock_label_str parity vs dock_label.
    let (allocs_lbl, found) = count_thread_allocs(|| {
        let mut hits = 0usize;
        for _ in 0..2000 {
            if let Some((name, cx)) = dock_label_str(&groups, "dock:term")
                && name == "Terminal"
                && cx > 0.0
            {
                hits += 1;
            }
        }
        hits
    });
    assert_eq!(allocs_lbl, 0);
    assert_eq!(found, 2000);
    let owned = dock_label(&groups, "dock:term").unwrap();
    let borrowed = dock_label_str(&groups, "dock:term").unwrap();
    assert_eq!(owned.0, borrowed.0);
    assert_eq!(owned.1.to_bits(), borrowed.1.to_bits());
    assert!(dock_label_str(&groups, "dock:nonexistent").is_none());

    // Dock pull step hysteresis, clamping, and zero allocs.
    let range = (66.0f32, 430.0f32);
    assert_eq!(
        dock_pull_step(200.0, 205.0, 170.0, range, false, 0),
        (false, 170.0, None)
    );
    assert_eq!(
        dock_pull_step(200.0, 208.0, 170.0, range, false, 0),
        (false, 170.0, None)
    );
    let (pulling, left, emit) = dock_pull_step(200.0, 260.0, 170.0, range, false, 0);
    assert!(pulling);
    assert_eq!(left, 230.0);
    assert_eq!(emit, Some(1));
    let (pulling2, left2, emit2) = dock_pull_step(200.0, 900.0, 170.0, range, true, 1);
    assert!(pulling2);
    assert_eq!(left2, range.1);
    assert!(emit2.is_some());

    // Resize edge rects geometry parity across standard and narrow windows.
    let rects = resize_edge_rects(800.0, 600.0);
    assert_eq!(
        rects[0],
        (10.0, 0.0, 780.0, 4.0, WindowResizeDirection::North)
    );
    assert_eq!(
        rects[1],
        (10.0, 596.0, 772.0, 4.0, WindowResizeDirection::South)
    );
    assert_eq!(
        rects[2],
        (0.0, 10.0, 4.0, 580.0, WindowResizeDirection::West)
    );
    assert_eq!(
        rects[3],
        (796.0, 10.0, 4.0, 572.0, WindowResizeDirection::East)
    );
    assert_eq!(
        rects[7],
        (782.0, 582.0, 18.0, 18.0, WindowResizeDirection::SouthEast)
    );

    // Segment tags & popup descriptions zero-alloc parity.
    let mut tag_buf = String::with_capacity(32);
    let mut desc_buf = String::with_capacity(64);
    let (allocs_ctl, ()) = count_thread_allocs(|| {
        for i in 0..2000usize {
            segment_tag_into(&mut tag_buf, "mode", i % 5);
            popup_description_into(&mut desc_buf, "Resolution", "1920x1080");
        }
    });
    assert_eq!(allocs_ctl, 0);
    segment_tag_into(&mut tag_buf, "mode", 3);
    assert_eq!(tag_buf, "mode:3");
    segment_tag_into(&mut tag_buf, "", 3);
    assert_eq!(tag_buf, "");
    assert_eq!(desc_buf, "Resolution: 1920x1080");
}

#[test]
fn headless_shell_composables_render_cleanly() {
    let groups = sample_dock_groups();
    let content = move || {
        let bar = Bar {
            title: String::from("AI Chat"),
            detail: String::from("Qwen4-35B"),
            active: true,
            maximized: false,
            actions: LightActions {
                close: Some(Action::new(|| {})),
                minimize: Some(Action::new(|| {})),
                zoom: Some(Action::new(|| {})),
            },
            drag: Modifier::empty(),
            inset: 64.0,
        };
        let groups = groups.clone();
        FramedBody(
            28.0,
            Some(bar),
            palette().window,
            Modifier::empty(),
            || {},
            move || {
                Column(Modifier::empty().fill_max_size(), ColumnSpec::default(), {
                    let groups = groups.clone();
                    move || {
                        Segments(
                            String::from("seg"),
                            vec![String::from("Floating"), String::from("Tiled")],
                            0,
                            |_| {},
                        );
                        PopUpButton(
                            String::from("pop"),
                            String::from("Theme"),
                            String::from("Dark"),
                            || {},
                        );
                        CursorText(
                            String::from("Hello CranOS"),
                            0..0,
                            None,
                            true,
                            Modifier::empty(),
                            text(palette().label, size::BODY),
                        );
                        CursorText(
                            String::from("Selected text"),
                            0..8,
                            Some(8),
                            true,
                            Modifier::empty(),
                            text(palette().label, size::BODY),
                        );
                        Dock(groups.clone(), DockSink::new(|_, _| {}));
                    }
                });
            },
        );
    };
    let mut shell = AppShell::new_with_size_and_density(
        PixelsRenderer::default(),
        default_root_key(),
        content,
        (640, 240),
        (640.0, 240.0),
        1.0,
    );
    let mut frame = vec![0u8; 640 * 240 * 4];
    shell.renderer().draw(&mut frame, 640, 240);
    // Verify non-blank pixels were rendered.
    assert!(
        frame.iter().any(|&b| b != 0),
        "rendered desktop shell frame must not be all-zero"
    );
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(4);
    let mut o = Vec::with_capacity(4);
    for pair in 0..4 {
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
    ((b[1] + b[2]) * 0.5, (o[1] + o[2]) * 0.5)
}

#[test]
#[ignore]
fn bench_desktop_shell_hotpaths() {
    let groups = sample_dock_groups();
    let mut cached = Vec::new();
    sync_dock_places(&mut cached, &groups);

    // 1. Steady-state Dock place sync (every Dock recomposition).
    let iters_dock = 4000usize;
    let (b_dock, o_dock) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_dock {
                let p = ref_collect_dock_places(&groups);
                std::hint::black_box(&p);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_dock as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_dock {
                let changed = sync_dock_places(&mut cached, &groups);
                std::hint::black_box(changed);
                std::hint::black_box(&cached);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_dock as f64
        },
    );
    let (base_dock_allocs, _) = count_thread_allocs(|| ref_collect_dock_places(&groups));
    let (opt_dock_allocs, _) = count_thread_allocs(|| sync_dock_places(&mut cached, &groups));
    println!(
        "[bench_dock] Dock places sync (8 movable): base={b_dock:.3} us ({base_dock_allocs} allocs) -> opt={o_dock:.3} us ({opt_dock_allocs} allocs) | speedup={:.2}x",
        b_dock / o_dock
    );

    // 2. Segments 4-choice tag + PopUpButton description formatting.
    let iters_seg = 4000usize;
    let mut tag_buf = String::with_capacity(32);
    let mut desc_buf = String::with_capacity(64);
    let (b_seg, o_seg) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_seg {
                for idx in 0..4usize {
                    let s = format!("layout:{idx}");
                    std::hint::black_box(&s);
                }
                let d = format!("{}: {}", "Display Mode", "1920x1080 @ 144Hz");
                std::hint::black_box(&d);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_seg as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_seg {
                for idx in 0..4usize {
                    segment_tag_into(&mut tag_buf, "layout", idx);
                    std::hint::black_box(&tag_buf);
                }
                popup_description_into(&mut desc_buf, "Display Mode", "1920x1080 @ 144Hz");
                std::hint::black_box(&desc_buf);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_seg as f64
        },
    );
    println!(
        "[bench_controls] Segments(4) + PopUp desc: base={b_seg:.3} us (5 allocs) -> opt={o_seg:.3} us (0 allocs) | speedup={:.2}x",
        b_seg / o_seg
    );
}
