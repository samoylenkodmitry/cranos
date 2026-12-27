use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    GpuServiceActiveHeaderView, GpuServiceActiveMetricsView, LiveWindowStatusTailView,
    quote_to_single_quote_cow, resolve_stage_entry_key, resolve_v2_display_title_into,
    resolve_v2_display_title_slice, write_gpu_service_active_metrics_into,
    write_gpu_service_active_prefix_into, write_gpu_service_fence_tail_into,
    write_live_window_status_tail_into, write_nak_sm_mismatch_err_into, write_vulkan_slab_oom_into,
};
use cranos_runtime::live_surface_batch::{
    LiveRenderJson, LiveTimingJson, write_live_render_json, write_live_timing_json,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_unmap_cancel_json_into;
use cranos_runtime::wgpu_batch::semantic_entry_key;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    let _ = TRACKING.with(|t| t.get());
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    (
        THREAD_ALLOCS.with(|c| c.get()),
        THREAD_REALLOCS.with(|c| c.get()),
        THREAD_BYTES.with(|b| b.get()),
    )
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = if x == 0 { 0x9E37_79B9_7F4A_7C15 } else { x };
        self.0
    }

    fn bool(&mut self) -> bool {
        (self.next() & 1) == 1
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() as usize) % bound
        }
    }
}

fn fnv1a_mix(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc ^ 0x9E37_79B9_7F4A_7C15;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        h ^= u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    for &b in tail {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h ^ (bytes.len() as u64)
}

struct BaselineGpuTail<'a> {
    service_fence_polls: u64,
    fence_notifications: u64,
    last_unmap_cancel: Option<(u64, u64, u64)>,
    telemetry_state: &'a str,
}

fn baseline_gpu_service_active_fragment(
    hdr: &GpuServiceActiveHeaderView,
    kept_raw: &str,
    metrics: &GpuServiceActiveMetricsView,
    displays_raw: &str,
    tail: &BaselineGpuTail<'_>,
) -> String {
    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        r#"{{"active":true,"alive":{},"stopping":{},"ready":{},"resident_idle":{},"nvenc_available":{},"host_vr_refs":{},"host_nvenc_pins":{},"host_nvenc_frames":{},"card_open":{},"card_lost":{},"refcount":{},"clients":{},"kept":["#,
        hdr.alive,
        hdr.stopping,
        hdr.ready,
        hdr.resident_idle,
        hdr.nvenc_available,
        hdr.host_vr_refs,
        hdr.host_nvenc_pins,
        hdr.host_nvenc_frames,
        hdr.card_open,
        hdr.card_lost,
        hdr.refcount,
        hdr.clients,
    );
    out.push_str(kept_raw);
    let _ = write!(
        out,
        r#"],"active_spans":{},"pending_unmaps":{},"waiting_fences":{},"inflight":{},"queued":{},"tx_bytes":{},"ready_completions":{},"display_copies":{},"display_outputs":"#,
        metrics.active_spans,
        metrics.pending_unmaps,
        metrics.waiting_fences,
        metrics.inflight,
        metrics.queued,
        metrics.tx_bytes,
        metrics.ready_completions,
        metrics.display_copies,
    );
    out.push_str(displays_raw);
    out.push_str(r#","fence_clients":["#);
    let _ = write!(
        out,
        r#"],"service_fence_polls":{},"fence_notifications":{},"last_unmap_cancel":"#,
        tail.service_fence_polls, tail.fence_notifications,
    );
    write_unmap_cancel_json_into(&mut out, tail.last_unmap_cancel);
    let _ = write!(
        out,
        r#","gpu_telemetry_state":"{}","gpu_telemetry":null}}"#,
        tail.telemetry_state,
    );
    out
}

fn baseline_live_window_tail(v: &LiveWindowStatusTailView<'_>) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        concat!(
            r#"],"menu":{},"saved":{},"instance":{},"surface_id":{},"focused":{},"width":{},"height":{},"viewport":[{},{}],"#,
            r#""frames":{},"rejected":{},"presented":{},"pending":{},"frame_bytes":{},"queued":{},"consumed":{},"dropped":{},"#,
            r#""gpu_imports":{},"cpu_imports":{},"venus_imports":{},"fast_blits":{},"inbox_supported":{},"import_us":{},"render":"#
        ),
        v.menu,
        v.saved,
        v.instance,
        v.surface_id,
        v.focused,
        v.width,
        v.height,
        v.viewport_w,
        v.viewport_h,
        v.frames,
        v.rejected,
        v.presented,
        v.pending,
        v.frame_bytes,
        v.queued,
        v.consumed,
        v.dropped,
        v.gpu_imports,
        v.cpu_imports,
        v.venus_imports,
        v.fast_blits,
        v.inbox_supported,
        v.import_us,
    );
    write_live_render_json(&mut out, v.render);
    let _ = write!(
        out,
        r#","web":{},"input_frames":{},"input_to_present_us":{},"max_tick_us":{},"frame_timing":"#,
        v.web_json, v.input_frames, v.input_to_present_us, v.max_tick_us,
    );
    write_live_timing_json(&mut out, v.timing);
    out.push('}');
    out
}

#[test]
fn alloc_counter_canary_detects_intentional_heap_allocations() {
    let (allocs, _reallocs, bytes) = measure_allocs(|| {
        let mut s = String::with_capacity(64);
        s.push_str("canary-heap-alloc");
        black_box(&s);
    });
    assert!(allocs >= 1, "canary must observe String::with_capacity(64)");
    assert!(bytes >= 64, "canary must observe byte volume >= 64");
}

#[test]
fn gpu_service_and_live_window_json_streaming_bit_exact_and_zero_alloc() {
    let mut fast_buf = String::with_capacity(2048);
    let headers = [
        GpuServiceActiveHeaderView {
            alive: false,
            stopping: true,
            ready: false,
            resident_idle: false,
            nvenc_available: false,
            host_vr_refs: 0,
            host_nvenc_pins: 0,
            host_nvenc_frames: 0,
            card_open: false,
            card_lost: true,
            refcount: 0,
            clients: 0,
        },
        GpuServiceActiveHeaderView {
            alive: true,
            stopping: false,
            ready: true,
            resident_idle: true,
            nvenc_available: true,
            host_vr_refs: 2,
            host_nvenc_pins: 7,
            host_nvenc_frames: 123_456_789,
            card_open: true,
            card_lost: false,
            refcount: u32::MAX as usize,
            clients: 8,
        },
    ];
    let metrics_cases = [
        GpuServiceActiveMetricsView {
            active_spans: 0,
            pending_unmaps: 0,
            waiting_fences: false,
            inflight: 0,
            queued: 0,
            tx_bytes: 0,
            ready_completions: 0,
            display_copies: 0,
        },
        GpuServiceActiveMetricsView {
            active_spans: 512,
            pending_unmaps: 17,
            waiting_fences: true,
            inflight: 42,
            queued: 9,
            tx_bytes: 65_536,
            ready_completions: 3,
            display_copies: u64::MAX,
        },
    ];
    for hdr in &headers {
        for metrics in &metrics_cases {
            for cancel in [None, Some((0, 0, 0)), Some((4, 99, u64::MAX))] {
                for state in ["idle", "streaming", "stale"] {
                    let expected = baseline_gpu_service_active_fragment(
                        hdr,
                        r#"{"program":"chrome","seconds":5,"blob_bytes":4096}"#,
                        metrics,
                        "null",
                        &BaselineGpuTail {
                            service_fence_polls: 91,
                            fence_notifications: 77,
                            last_unmap_cancel: cancel,
                            telemetry_state: state,
                        },
                    );
                    write_gpu_service_active_prefix_into(&mut fast_buf, hdr);
                    fast_buf.push_str(r#"{"program":"chrome","seconds":5,"blob_bytes":4096}"#);
                    write_gpu_service_active_metrics_into(&mut fast_buf, metrics);
                    fast_buf.push_str("null");
                    fast_buf.push_str(r#","fence_clients":["#);
                    write_gpu_service_fence_tail_into(&mut fast_buf, 91, 77, cancel, state);
                    fast_buf.push_str("null}");
                    assert_eq!(fast_buf, expected);
                }
            }
        }
    }

    let guest_us_empty: [u32; 0] = [];
    let guest_us_full: [u32; 4] = [10, 22, 333, 4444];
    let renders = [
        None,
        Some(LiveRenderJson {
            backend: "venus",
            clears: 12,
            readbacks: 0,
            fences: 9,
            errors: 0,
        }),
        Some(LiveRenderJson {
            backend: "direct",
            clears: u64::MAX,
            readbacks: 3,
            fences: 7,
            errors: 1,
        }),
    ];
    let timings = [
        None,
        Some(LiveTimingJson {
            event: 0,
            frame: 1,
            delivered_us: 15,
            guest_us: &guest_us_empty,
            marked_us: 20,
            published_us: 40,
            presented_us: 55,
        }),
        Some(LiveTimingJson {
            event: 88,
            frame: 99,
            delivered_us: 120,
            guest_us: &guest_us_full,
            marked_us: 340,
            published_us: 780,
            presented_us: 1200,
        }),
    ];
    for render in renders {
        for timing in &timings {
            let view = LiveWindowStatusTailView {
                menu: render.is_none(),
                saved: timing.is_some(),
                instance: 3,
                surface_id: 42,
                focused: true,
                width: 1920,
                height: 1080,
                viewport_w: 1920,
                viewport_h: 1052,
                frames: 3600,
                rejected: 1,
                presented: 3599,
                pending: false,
                frame_bytes: 1920u32.wrapping_mul(1080).wrapping_mul(4),
                queued: 0,
                consumed: 3599,
                dropped: 2,
                gpu_imports: 3500,
                cpu_imports: 99,
                venus_imports: 3400,
                fast_blits: 3300,
                inbox_supported: true,
                import_us: 185,
                render,
                web_json: r#"{"ports":0}"#,
                input_frames: 600,
                input_to_present_us: 4200,
                max_tick_us: 16500,
                timing: *timing,
            };
            let expected = baseline_live_window_tail(&view);
            fast_buf.clear();
            write_live_window_status_tail_into(&mut fast_buf, &view);
            assert_eq!(fast_buf, expected);
        }
    }

    let hdr = &headers[1];
    let met = &metrics_cases[1];
    let tail_view = LiveWindowStatusTailView {
        menu: false,
        saved: true,
        instance: 4,
        surface_id: 77,
        focused: true,
        width: 1280,
        height: 720,
        viewport_w: 1280,
        viewport_h: 720,
        frames: 100,
        rejected: 0,
        presented: 100,
        pending: false,
        frame_bytes: 1280 * 720 * 4,
        queued: 1,
        consumed: 100,
        dropped: 0,
        gpu_imports: 90,
        cpu_imports: 10,
        venus_imports: 80,
        fast_blits: 75,
        inbox_supported: true,
        import_us: 90,
        render: renders[1],
        web_json: "null",
        input_frames: 50,
        input_to_present_us: 1100,
        max_tick_us: 4500,
        timing: timings[2],
    };
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for _ in 0..10_000 {
            write_gpu_service_active_prefix_into(&mut fast_buf, hdr);
            write_gpu_service_active_metrics_into(&mut fast_buf, met);
            write_gpu_service_fence_tail_into(&mut fast_buf, 12, 34, Some((1, 2, 3)), "streaming");
            black_box(fast_buf.len());
            fast_buf.clear();
            write_live_window_status_tail_into(&mut fast_buf, &tail_view);
            black_box(fast_buf.len());
        }
    });
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
}

#[test]
fn error_title_quote_and_stage_key_helpers_exact_and_zero_alloc() {
    let mut buf = String::with_capacity(128);
    for &(need, free, largest) in &[(0u64, 0u64, 0u64), (256, 4096, 2048), (u64::MAX, 1024, 512)] {
        write_vulkan_slab_oom_into(&mut buf, need, free, largest);
        assert_eq!(
            buf,
            format!("Vulkan slab OOM (need {need} KiB, free {free} KiB, largest {largest} KiB)")
        );
    }

    for &(emitted, target) in &[(70u32, 75u32), (89, 75), (u32::MAX, 0)] {
        write_nak_sm_mismatch_err_into(&mut buf, emitted, target);
        assert_eq!(
            buf,
            format!("builder guest emitted SM {emitted} instead of requested SM {target}")
        );
    }

    let mut stack = [0u8; 28];
    assert_eq!(
        resolve_v2_display_title_slice("Firefox", "org.mozilla", 9, &mut stack),
        "Firefox"
    );
    assert_eq!(
        resolve_v2_display_title_slice("", "org.mozilla", 9, &mut stack),
        "org.mozilla"
    );
    assert_eq!(
        resolve_v2_display_title_slice("", "", 0, &mut stack),
        "Window #0"
    );
    assert_eq!(
        resolve_v2_display_title_slice("", "", u32::MAX, &mut stack),
        "Window #4294967295"
    );
    resolve_v2_display_title_into("", "", 42, &mut buf);
    assert_eq!(buf, "Window #42");

    assert_eq!(
        quote_to_single_quote_cow("clean error text", &mut buf),
        "clean error text"
    );
    assert_eq!(
        quote_to_single_quote_cow("err \"foo\" and \"\"bar\"", &mut buf),
        "err 'foo' and ''bar'"
    );
    assert_eq!(
        quote_to_single_quote_cow("αβ \"γ\" δ", &mut buf),
        "αβ 'γ' δ"
    );

    let consts = [("alpha", 1.5_f64), ("beta", 2.0_f64)];
    assert_eq!(resolve_stage_entry_key("fs_main", &[], &mut buf), "fs_main");
    assert_eq!(
        resolve_stage_entry_key("fullscreen_vs", &consts, &mut buf),
        "fullscreen_vs"
    );
    assert_eq!(
        resolve_stage_entry_key("fs_main", &consts, &mut buf),
        semantic_entry_key("fs_main", &consts)
    );

    let (allocs, reallocs, bytes) = measure_allocs(|| {
        let mut s_stack = [0u8; 28];
        for i in 0..10_000u32 {
            write_vulkan_slab_oom_into(&mut buf, u64::from(i), 4096, 2048);
            write_nak_sm_mismatch_err_into(&mut buf, 75, i);
            let s = resolve_v2_display_title_slice("", "", i, &mut s_stack);
            black_box(s.len());
            resolve_v2_display_title_into("Title", "app.id", i, &mut buf);
            let q = quote_to_single_quote_cow("plain-no-quotes", &mut buf);
            black_box(q.len());
            let q2 = quote_to_single_quote_cow("with \"quote\"", &mut buf);
            black_box(q2.len());
            let k1 = resolve_stage_entry_key("vs_main", &[], &mut buf).len();
            let k2 = resolve_stage_entry_key("fullscreen_vs", &consts, &mut buf).len();
            black_box((k1, k2));
        }
    });
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
}

#[test]
fn adversarial_fuzz_640_probes_parity_no_panic() {
    let mut rng = Rng(0x2840_60C0_DEAD_BEEF);
    let mut scratch = String::with_capacity(2048);
    let mut stack = [0u8; 28];
    let states = ["idle", "streaming", "stale", "disconnected"];
    let backends = ["gpu", "cpu", "venus", "direct"];

    for probe in 0..640usize {
        let hdr = GpuServiceActiveHeaderView {
            alive: rng.bool(),
            stopping: rng.bool(),
            ready: rng.bool(),
            resident_idle: rng.bool(),
            nvenc_available: rng.bool(),
            host_vr_refs: rng.usize(64),
            host_nvenc_pins: rng.usize(1024),
            host_nvenc_frames: rng.next(),
            card_open: rng.bool(),
            card_lost: rng.bool(),
            refcount: rng.usize(1024),
            clients: rng.usize(16),
        };
        let metrics = GpuServiceActiveMetricsView {
            active_spans: rng.usize(2048),
            pending_unmaps: rng.usize(512),
            waiting_fences: rng.bool(),
            inflight: rng.usize(256),
            queued: rng.usize(256),
            tx_bytes: rng.usize(1 << 20),
            ready_completions: rng.usize(128),
            display_copies: rng.next(),
        };
        let cancel = if rng.bool() {
            Some((rng.next(), rng.next(), rng.next()))
        } else {
            None
        };
        let tel_state = states[rng.usize(states.len())];
        let polls = rng.next();
        let notifs = rng.next();

        let expected_gpu = baseline_gpu_service_active_fragment(
            &hdr,
            "",
            &metrics,
            "null",
            &BaselineGpuTail {
                service_fence_polls: polls,
                fence_notifications: notifs,
                last_unmap_cancel: cancel,
                telemetry_state: tel_state,
            },
        );
        write_gpu_service_active_prefix_into(&mut scratch, &hdr);
        write_gpu_service_active_metrics_into(&mut scratch, &metrics);
        scratch.push_str("null");
        scratch.push_str(r#","fence_clients":["#);
        write_gpu_service_fence_tail_into(&mut scratch, polls, notifs, cancel, tel_state);
        scratch.push_str("null}");
        assert_eq!(scratch, expected_gpu, "gpu probe {probe}");

        let guest_us = [
            (rng.next() & 0xFFFF) as u32,
            (rng.next() & 0xFFFF) as u32,
            (rng.next() & 0xFFFF) as u32,
        ];
        let guest_slice = &guest_us[..rng.usize(4)];
        let render = rng.bool().then(|| LiveRenderJson {
            backend: backends[rng.usize(backends.len())],
            clears: rng.next(),
            readbacks: rng.next(),
            fences: rng.next(),
            errors: rng.next(),
        });
        let timing = rng.bool().then(|| LiveTimingJson {
            event: rng.next(),
            frame: rng.next(),
            delivered_us: rng.next(),
            guest_us: guest_slice,
            marked_us: rng.next(),
            published_us: rng.next(),
            presented_us: rng.next(),
        });
        let tail_view = LiveWindowStatusTailView {
            menu: rng.bool(),
            saved: rng.bool(),
            instance: rng.next(),
            surface_id: rng.next(),
            focused: rng.bool(),
            width: rng.next() as u32,
            height: rng.next() as u32,
            viewport_w: rng.next() as u32,
            viewport_h: rng.next() as u32,
            frames: rng.next(),
            rejected: rng.next(),
            presented: rng.next(),
            pending: rng.bool(),
            frame_bytes: rng.next() as u32,
            queued: rng.usize(4096),
            consumed: rng.next(),
            dropped: rng.next(),
            gpu_imports: rng.next(),
            cpu_imports: rng.next(),
            venus_imports: rng.next(),
            fast_blits: rng.next(),
            inbox_supported: rng.bool(),
            import_us: rng.next(),
            render,
            web_json: "{}",
            input_frames: rng.next(),
            input_to_present_us: rng.next(),
            max_tick_us: rng.next(),
            timing,
        };
        let expected_lw = baseline_live_window_tail(&tail_view);
        scratch.clear();
        write_live_window_status_tail_into(&mut scratch, &tail_view);
        assert_eq!(scratch, expected_lw, "live_window probe {probe}");

        let title = if rng.bool() { "" } else { "T\u{00e9}st" };
        let app_id = if rng.bool() { "" } else { "app.example" };
        let win_id = rng.next() as u32;
        let expected_title = if !title.is_empty() {
            title.to_string()
        } else if !app_id.is_empty() {
            app_id.to_string()
        } else {
            format!("Window #{win_id}")
        };
        assert_eq!(
            resolve_v2_display_title_slice(title, app_id, win_id, &mut stack),
            expected_title
        );
        resolve_v2_display_title_into(title, app_id, win_id, &mut scratch);
        assert_eq!(scratch, expected_title);

        let raw_q = if probe % 3 == 0 {
            "\"nested\" \"quote\" text"
        } else if probe % 3 == 1 {
            "no-quotes-at-all"
        } else {
            ""
        };
        let got_q = quote_to_single_quote_cow(raw_q, &mut scratch);
        assert_eq!(got_q, raw_q.replace('"', "'"));
    }
}

#[test]
#[ignore = "paired --release ABAB benchmark; run explicitly with --ignored --nocapture"]
fn abab_release_benchmarks() {
    const ITERS: usize = 20_000;
    let hdr = GpuServiceActiveHeaderView {
        alive: true,
        stopping: false,
        ready: true,
        resident_idle: false,
        nvenc_available: true,
        host_vr_refs: 2,
        host_nvenc_pins: 5,
        host_nvenc_frames: 48_000,
        card_open: true,
        card_lost: false,
        refcount: 3,
        clients: 2,
    };
    let met = GpuServiceActiveMetricsView {
        active_spans: 128,
        pending_unmaps: 3,
        waiting_fences: true,
        inflight: 6,
        queued: 2,
        tx_bytes: 4096,
        ready_completions: 1,
        display_copies: 7200,
    };
    let guest_us = [110u32, 240, 95, 180];
    let tail = LiveWindowStatusTailView {
        menu: false,
        saved: true,
        instance: 2,
        surface_id: 9,
        focused: true,
        width: 1920,
        height: 1080,
        viewport_w: 1920,
        viewport_h: 1052,
        frames: 7200,
        rejected: 0,
        presented: 7200,
        pending: false,
        frame_bytes: 1920 * 1080 * 4,
        queued: 0,
        consumed: 7200,
        dropped: 0,
        gpu_imports: 7100,
        cpu_imports: 100,
        venus_imports: 7000,
        fast_blits: 6900,
        inbox_supported: true,
        import_us: 140,
        render: Some(LiveRenderJson {
            backend: "venus",
            clears: 7200,
            readbacks: 0,
            fences: 7200,
            errors: 0,
        }),
        web_json: r#"{"ports":0}"#,
        input_frames: 600,
        input_to_present_us: 3200,
        max_tick_us: 15900,
        timing: Some(LiveTimingJson {
            event: 42,
            frame: 7200,
            delivered_us: 18,
            guest_us: &guest_us,
            marked_us: 140,
            published_us: 280,
            presented_us: 390,
        }),
    };

    fn bench_pair<FA, FB>(name: &str, mut baseline: FA, mut optimized: FB)
    where
        FA: FnMut() -> u64,
        FB: FnMut() -> u64,
    {
        let _ = black_box(baseline());
        let _ = black_box(optimized());
        let t0 = Instant::now();
        let c_a1 = baseline();
        let d_a1 = t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();
        let c_b1 = optimized();
        let d_b1 = t1.elapsed().as_nanos() as u64;
        let t2 = Instant::now();
        let c_a2 = baseline();
        let d_a2 = t2.elapsed().as_nanos() as u64;
        let t3 = Instant::now();
        let c_b2 = optimized();
        let d_b2 = t3.elapsed().as_nanos() as u64;
        assert_eq!(c_a1, c_b1, "{name}: checksum mismatch leg 1");
        assert_eq!(c_a2, c_b2, "{name}: checksum mismatch leg 2");
        let a_med = d_a1.min(d_a2).max(1);
        let b_med = d_b1.min(d_b2).max(1);
        let speedup = a_med as f64 / b_med as f64;
        eprintln!(
            "ABAB {name}: A1={d_a1}ns B1={d_b1}ns A2={d_a2}ns B2={d_b2}ns | best {speedup:.2}x | csum={c_b1:#x}"
        );
    }

    bench_pair(
        "gpu_service_active_status_json_x20k",
        || {
            let mut acc = 0u64;
            for i in 0..ITERS {
                let mut h = hdr;
                h.host_nvenc_frames = 48_000 + i as u64;
                let s = baseline_gpu_service_active_fragment(
                    &h,
                    "",
                    &met,
                    "null",
                    &BaselineGpuTail {
                        service_fence_polls: 91 + i as u64,
                        fence_notifications: 77,
                        last_unmap_cancel: Some((1, 2, i as u64)),
                        telemetry_state: "streaming",
                    },
                );
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut out = String::with_capacity(1024);
            for i in 0..ITERS {
                let mut h = hdr;
                h.host_nvenc_frames = 48_000 + i as u64;
                write_gpu_service_active_prefix_into(&mut out, &h);
                write_gpu_service_active_metrics_into(&mut out, &met);
                out.push_str("null");
                out.push_str(r#","fence_clients":["#);
                write_gpu_service_fence_tail_into(
                    &mut out,
                    91 + i as u64,
                    77,
                    Some((1, 2, i as u64)),
                    "streaming",
                );
                out.push_str("null}");
                acc = fnv1a_mix(acc, out.as_bytes());
                black_box(&out);
            }
            acc
        },
    );

    bench_pair(
        "live_window_status_tail_json_x20k",
        || {
            let mut acc = 0u64;
            for i in 0..ITERS {
                let mut v = tail;
                v.frames = 7200 + i as u64;
                let s = baseline_live_window_tail(&v);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut out = String::with_capacity(768);
            for i in 0..ITERS {
                let mut v = tail;
                v.frames = 7200 + i as u64;
                out.clear();
                write_live_window_status_tail_into(&mut out, &v);
                acc = fnv1a_mix(acc, out.as_bytes());
                black_box(&out);
            }
            acc
        },
    );

    bench_pair(
        "resolve_v2_display_title_fallback_x20k",
        || {
            let mut acc = 0u64;
            for i in 0..ITERS {
                let s = format!("Window #{}", i as u32);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut stack = [0u8; 28];
            for i in 0..ITERS {
                let s = resolve_v2_display_title_slice("", "", i as u32, &mut stack);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(s);
            }
            acc
        },
    );

    bench_pair(
        "vulkan_slab_oom_err_x20k",
        || {
            let mut acc = 0u64;
            for i in 0..ITERS {
                let s = format!(
                    "Vulkan slab OOM (need {} KiB, free {} KiB, largest {} KiB)",
                    i as u64, 4096u64, 2048u64,
                );
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut out = String::with_capacity(96);
            for i in 0..ITERS {
                write_vulkan_slab_oom_into(&mut out, i as u64, 4096, 2048);
                acc = fnv1a_mix(acc, out.as_bytes());
                black_box(&out);
            }
            acc
        },
    );

    bench_pair(
        "stage_entry_key_fullscreen_vs_x20k",
        || {
            let mut acc = 0u64;
            let consts = [("k", 1.0f64)];
            for _ in 0..ITERS {
                let s = semantic_entry_key("fullscreen_vs", &consts);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let consts = [("k", 1.0f64)];
            let mut scratch = String::with_capacity(64);
            for _ in 0..ITERS {
                let s = resolve_stage_entry_key("fullscreen_vs", &consts, &mut scratch);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(s);
            }
            acc
        },
    );

    let msgs = black_box([
        "vkQueuePresentKHR: swapchain ready without quotes",
        "render pass ok: no faults recorded on 0xC597",
        "virtio venus stream completed without warnings",
        "shader cache hit on pinned pipeline stage",
    ]);
    bench_pair(
        "quote_to_single_quote_clean_x20k",
        || {
            let mut acc = 0u64;
            for i in 0..ITERS {
                let s = msgs[i & 3].replace('"', "'");
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(&s);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut scratch = String::with_capacity(64);
            for i in 0..ITERS {
                let s = quote_to_single_quote_cow(msgs[i & 3], &mut scratch);
                acc = fnv1a_mix(acc, s.as_bytes());
                black_box(s);
            }
            acc
        },
    );
}
