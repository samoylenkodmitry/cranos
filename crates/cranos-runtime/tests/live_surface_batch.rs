use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::live_surface_batch::{
    Bar1ConsoleJsonFields, DisplayClientJsonRow, FenceClientJsonRow, FlatHandleMap,
    GpuTelemetryJsonRow, LiveRenderJson, LiveSessionJsonRow, LiveTimingJson,
    MAX_RETAINED_SG_RANGES, ParkedCardJsonRow, ScatterGatherIndex, SmallCopyBatch, V2WindowJsonRow,
    decode_hex_into, merge_damage_rect, write_bar1_fields_json, write_display_client_json,
    write_fence_client_json, write_gpu_telemetry_json, write_hex_lower,
    write_json_escaped_printable, write_json_escaped_rfc8259, write_json_f32,
    write_live_render_json, write_live_session_json, write_live_timing_json,
    write_parked_card_json, write_v2_window_json,
};

struct CountingAlloc;

static TRACKED_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);

std::thread_local! {
    static MY_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_tid() -> u64 {
    MY_TID.with(|&id| id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tid = TRACKED_TID.load(Ordering::Relaxed);
        if tid != 0 && tid == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let tid = TRACKED_TID.load(Ordering::Relaxed);
        if tid != 0 && tid == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let my_tid = current_tid();
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKED_TID.store(my_tid, Ordering::SeqCst);
    let out = f();
    TRACKED_TID.store(0, Ordering::SeqCst);
    let calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, calls, bytes)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn legacy_opt_u32_json(v: Option<u32>) -> String {
    match v {
        Some(n) => format!("{n}"),
        None => String::from("null"),
    }
}

fn legacy_tools_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn legacy_resolve_sg_pixel(ranges: &[Range<u64>], byte_offset: usize) -> Option<u64> {
    let mut rem = byte_offset;
    for r in ranges {
        let len = (r.end - r.start) as usize;
        if rem + 4 <= len {
            return Some(r.start + rem as u64);
        }
        if rem < len {
            return None;
        }
        rem -= len;
    }
    None
}

fn legacy_gpu_status_active_json(
    bar1: &Bar1ConsoleJsonFields<'_>,
    telem: Option<&GpuTelemetryJsonRow>,
    display_clients: &[DisplayClientJsonRow],
    fence_clients: &[FenceClientJsonRow],
    parked: &[ParkedCardJsonRow<'_>],
) -> String {
    let bar1_fields = format!(
        r#","dedicated_ap":{},"direct_gpu":{},"last_renderer_drain":"{}","bar1_writes_allowed":{},"bar1_shift_bytes":{},"bar1_top_shadow":{},"bar1_top_pixel":{},"bar1_mid_shadow":{},"bar1_mid_pixel":{}"#,
        bar1.dedicated_ap,
        bar1.direct_gpu,
        bar1.last_renderer_drain,
        bar1.writes_allowed,
        bar1.shift_bytes,
        legacy_opt_u32_json(bar1.top_shadow),
        legacy_opt_u32_json(bar1.top_pixel),
        legacy_opt_u32_json(bar1.mid_shadow),
        legacy_opt_u32_json(bar1.mid_pixel),
    );
    let display_s = display_clients
        .iter()
        .map(|c| {
            format!(
                r#"{{"instance":{},"surface_id":{},"generation":{},"copies":{}}}"#,
                c.instance, c.surface_id, c.generation, c.copies
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let fence_s = fence_clients
        .iter()
        .map(|f| {
            format!(
                concat!(
                    r#"{{"generation":{},"fused":{},"split":{},"empty":{},"polls":{},"notifications":{},"#,
                    r#""acks":{},"ack_ns":{},"retired":{},"retire_ns":{},"max_retire_ns":{},"#,
                    r#""dequeued":{},"dequeue_ns":{},"max_dequeue_ns":{}}}"#
                ),
                f.generation,
                f.fused,
                f.split,
                f.empty,
                f.polls,
                f.notifications,
                f.acks,
                f.ack_ns,
                f.retired,
                f.retire_ns,
                f.max_retire_ns,
                f.dequeued,
                f.dequeue_ns,
                f.max_dequeue_ns,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let kept_s = parked
        .iter()
        .map(|c| {
            format!(
                r#"{{"program":"{}","seconds":{},"blob_bytes":{},"prepared":{}}}"#,
                legacy_tools_json_escape(c.program),
                c.seconds,
                c.blob_bytes,
                c.prepared
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let telem_s = match telem {
        None => String::from("null"),
        Some(t) => {
            let gpu_w = match t.power_mw {
                Some(mw) => format!("{}.{:02}", mw / 1000, (mw % 1000) / 10),
                None => String::from("null"),
            };
            let (u, f, tot) = match t.vram_mib {
                Some((u, f, tot)) => (format!("{u}"), format!("{f}"), format!("{tot}")),
                None => (
                    String::from("null"),
                    String::from("null"),
                    String::from("null"),
                ),
            };
            format!(
                r#"{{"age_ms":{},"pstate":{},"power_mw":{},"gpu_w":{gpu_w},"temp_c":{},"gpu_util_pct":{},"mem_util_pct":{},"vram_used_mib":{u},"vram_free_mib":{f},"vram_total_mib":{tot}}}"#,
                t.age_ms,
                legacy_opt_u32_json(t.pstate),
                legacy_opt_u32_json(t.power_mw),
                legacy_opt_u32_json(t.temp_c),
                legacy_opt_u32_json(t.gpu_util_pct),
                legacy_opt_u32_json(t.mem_util_pct),
            )
        }
    };
    format!(
        r#"{{"kept":[{kept_s}],"display_clients":[{display_s}],"fence_clients":[{fence_s}],"gpu_telemetry":{telem_s}{bar1_fields}}}"#
    )
}

fn stream_gpu_status_active_json(
    bar1: &Bar1ConsoleJsonFields<'_>,
    telem: Option<&GpuTelemetryJsonRow>,
    display_clients: &[DisplayClientJsonRow],
    fence_clients: &[FenceClientJsonRow],
    parked: &[ParkedCardJsonRow<'_>],
    out: &mut String,
) {
    out.clear();
    out.push_str(r#"{"kept":["#);
    for (i, card) in parked.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_parked_card_json(out, card);
    }
    out.push_str(r#"],"display_clients":["#);
    for (i, c) in display_clients.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_display_client_json(out, c);
    }
    out.push_str(r#"],"fence_clients":["#);
    for (i, f) in fence_clients.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_fence_client_json(out, f);
    }
    out.push_str(r#"],"gpu_telemetry":"#);
    write_gpu_telemetry_json(out, telem);
    write_bar1_fields_json(out, bar1);
    out.push('}');
}

#[test]
fn json_streaming_byte_exact_parity_for_gpu_bridge_and_live_window() {
    let bar1 = Bar1ConsoleJsonFields {
        dedicated_ap: true,
        direct_gpu: false,
        last_renderer_drain: "drained",
        writes_allowed: true,
        shift_bytes: 4096,
        top_shadow: Some(0x11223344),
        top_pixel: None,
        mid_shadow: Some(0),
        mid_pixel: Some(0xAABBCCDD),
    };
    let telem = GpuTelemetryJsonRow {
        age_ms: 42,
        pstate: Some(2),
        power_mw: Some(45_070),
        temp_c: Some(61),
        gpu_util_pct: Some(78),
        mem_util_pct: Some(33),
        vram_mib: Some((1024, 6900, 7952)),
    };
    let display_clients = [
        DisplayClientJsonRow {
            instance: 7,
            surface_id: 101,
            generation: 3,
            copies: 900,
        },
        DisplayClientJsonRow {
            instance: 8,
            surface_id: 102,
            generation: 4,
            copies: 0,
        },
    ];
    let fence_clients = [FenceClientJsonRow {
        generation: 3,
        fused: 10,
        split: 2,
        empty: 1,
        polls: 44,
        notifications: 12,
        acks: 11,
        ack_ns: 55_000,
        retired: 11,
        retire_ns: 90_000,
        max_retire_ns: 14_000,
        dequeued: 11,
        dequeue_ns: 12_000,
        max_dequeue_ns: 2_500,
    }];
    let parked = [
        ParkedCardJsonRow {
            program: "Blender \"4.2\"\nScene\t\\1\x07",
            seconds: 19,
            blob_bytes: 128 << 20,
            prepared: true,
        },
        ParkedCardJsonRow {
            program: "vkcube",
            seconds: 0,
            blob_bytes: 4096,
            prepared: false,
        },
    ];

    let mut streamed = String::with_capacity(1024);
    stream_gpu_status_active_json(
        &bar1,
        Some(&telem),
        &display_clients,
        &fence_clients,
        &parked,
        &mut streamed,
    );
    let legacy = legacy_gpu_status_active_json(
        &bar1,
        Some(&telem),
        &display_clients,
        &fence_clients,
        &parked,
    );
    assert_eq!(streamed, legacy);

    // Also verify None telemetry + None vram/power/util fields.
    stream_gpu_status_active_json(&bar1, None, &[], &[], &[], &mut streamed);
    assert_eq!(
        streamed,
        legacy_gpu_status_active_json(&bar1, None, &[], &[], &[])
    );
    let empty_telem = GpuTelemetryJsonRow {
        age_ms: 0,
        pstate: None,
        power_mw: None,
        temp_c: None,
        gpu_util_pct: None,
        mem_util_pct: None,
        vram_mib: None,
    };
    stream_gpu_status_active_json(&bar1, Some(&empty_telem), &[], &[], &[], &mut streamed);
    assert_eq!(
        streamed,
        legacy_gpu_status_active_json(&bar1, Some(&empty_telem), &[], &[], &[])
    );

    // Verify /vm/window V2 window alphabetical key order, RFC 8259 escaping, and float formatting.
    let v2_row = V2WindowJsonRow {
        host_id: 1004,
        local_win_id: 2,
        launch_id: 7,
        has_frame: false,
        title: "Editor \"main.rs\"\x08\x0c\n\r\t\x01\\",
        app_id: "org.cranos.editor",
        x: 64.0,
        y: 20.5,
        w: 1280.0,
        h: 720.0,
        picture_w: 1280,
        picture_h: 690,
        commit_seq: 55,
        scene_seq: 54,
        focused: true,
        minimized: false,
        maximized: false,
        fullscreen: false,
    };
    streamed.clear();
    write_v2_window_json(&mut streamed, &v2_row);
    assert_eq!(
        streamed,
        r#"{"app_id":"org.cranos.editor","commit_seq":55,"focused":true,"fullscreen":false,"h":720.0,"has_frame":false,"host_id":1004,"launch_id":7,"local_win_id":2,"maximized":false,"minimized":false,"picture_h":690,"picture_w":1280,"scene_seq":54,"title":"Editor \"main.rs\"\b\f\n\r\t\u0001\\","w":1280.0,"x":64.0,"y":20.5}"#
    );

    // Verify non-finite f32 -> null, negative zero -> -0.0.
    let mut fbuf = String::new();
    write_json_f32(&mut fbuf, f32::NAN);
    assert_eq!(fbuf, "null");
    fbuf.clear();
    write_json_f32(&mut fbuf, f32::INFINITY);
    assert_eq!(fbuf, "null");
    fbuf.clear();
    write_json_f32(&mut fbuf, -0.0);
    assert_eq!(fbuf, "-0.0");

    // Verify session, render, timing writers.
    let mut sbuf = String::new();
    write_live_session_json(
        &mut sbuf,
        &LiveSessionJsonRow {
            surface_id: 9,
            instance: 3,
            saved: true,
            frames: 120,
            consumed: 119,
            focused: true,
        },
    );
    assert_eq!(
        sbuf,
        r#"{"surface_id":9,"instance":3,"saved":true,"frames":120,"consumed":119,"focused":true}"#
    );

    sbuf.clear();
    write_live_render_json(&mut sbuf, None);
    assert_eq!(sbuf, "null");
    sbuf.clear();
    write_live_render_json(
        &mut sbuf,
        Some(LiveRenderJson {
            backend: "venus",
            clears: 5,
            readbacks: 1,
            fences: 40,
            errors: 0,
        }),
    );
    assert_eq!(
        sbuf,
        r#"{"backend":"venus","clears":5,"readbacks":1,"fences":40,"errors":0}"#
    );

    sbuf.clear();
    write_live_timing_json(&mut sbuf, None);
    assert_eq!(sbuf, "null");
    sbuf.clear();
    write_live_timing_json(
        &mut sbuf,
        Some(LiveTimingJson {
            event: 7,
            frame: 8,
            delivered_us: 100,
            guest_us: &[10, 20, 30, 40, 50],
            marked_us: 150,
            published_us: 200,
            presented_us: 250,
        }),
    );
    assert_eq!(
        sbuf,
        r#"{"event":7,"frame":8,"delivered_us":100,"guest_us":[10, 20, 30, 40, 50],"marked_us":150,"published_us":200,"presented_us":250}"#
    );

    // Exhaustive control-char parity for printable escape vs legacy_tools_json_escape.
    let mut all_ascii = String::new();
    for b in 0u8..128 {
        all_ascii.push(b as char);
    }
    let mut p_out = String::new();
    write_json_escaped_printable(&mut p_out, &all_ascii);
    assert_eq!(p_out, legacy_tools_json_escape(&all_ascii));

    let mut r_out = String::new();
    write_json_escaped_rfc8259(&mut r_out, &all_ascii);
    assert!(r_out.contains("\\u0000"));
    assert!(r_out.contains("\\b"));
    assert!(r_out.contains("\\f"));
    assert!(r_out.contains("\\u001f"));
}

#[test]
fn scatter_gather_index_parity_and_adversarial_probes() {
    // Build a realistic fragmented 1080p scatter-gather map (2,025 non-contiguous 4 KiB pages).
    let mut ranges = Vec::with_capacity(2025);
    for i in 0..2025u64 {
        let base = 0x1_0000_0000 + i * 0x3000;
        ranges.push(base..(base + 4096));
    }
    let mut sg = ScatterGatherIndex::new();
    assert!(sg.rebuild_from(&ranges));
    assert_eq!(sg.total_bytes(), 2025 * 4096);
    assert!(!sg.is_empty());

    // Exact match with legacy linear resolver across 600+ offsets including every boundary type.
    for probe in 0..600usize {
        let off = match probe % 5 {
            0 => probe * 4096,                             // page start
            1 => probe * 4096 + 4092,                      // last valid 4-byte pixel in page
            2 => probe * 4096 + 4094, // straddles page boundary -> must be None!
            3 => probe * 13_372,      // interior pixels
            _ => (2025usize * 4096).saturating_sub(probe), // near tail / OOB
        };
        assert_eq!(
            sg.resolve_span(off, 4),
            legacy_resolve_sg_pixel(&ranges, off),
            "mismatch at offset {off}"
        );
    }
    // Zero-width and overflowing spans return None cleanly.
    assert_eq!(sg.resolve_span(0, 0), None);
    assert_eq!(sg.resolve_span(usize::MAX - 2, 4), None);
    assert_eq!(sg.resolve_span(2025 * 4096, 4), None);

    // Adversarial malformed ranges fail closed without panicking.
    let inverted = Range {
        start: 0x2000,
        end: 0x1000,
    };
    assert!(!sg.rebuild_from(&[inverted]));
    assert!(sg.is_empty());
    assert_eq!(sg.total_bytes(), 0);
    assert!(!sg.rebuild_from(&[0..(u64::MAX - 10), 0..100]));
    assert!(sg.is_empty());

    // Retention cap trims oversized capacity cleanly.
    let big: Vec<Range<u64>> = (0..5000u64).map(|i| (i * 4096)..((i + 1) * 4096)).collect();
    assert!(sg.rebuild_from(&big));
    sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
    assert!(sg.is_empty());
}

#[test]
fn flat_handle_map_small_batch_damage_and_hex_adversarial_probes() {
    // 1. FlatHandleMap parity vs BTreeMap over 600 randomized ops.
    let mut flat = FlatHandleMap::new();
    let mut btree = BTreeMap::new();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for step in 0..600u64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let key = (rng >> 32) % 97;
        match step % 4 {
            0 | 1 => {
                assert_eq!(flat.insert(key, step), btree.insert(key, step));
            }
            2 => {
                assert_eq!(flat.get(key), btree.get(&key));
                if let Some(v) = flat.get_mut(key) {
                    *v = v.wrapping_add(1);
                }
                if let Some(v) = btree.get_mut(&key) {
                    *v = v.wrapping_add(1);
                }
            }
            _ => {
                assert_eq!(flat.remove(key), btree.remove(&key));
            }
        }
        assert_eq!(flat.len(), btree.len());
    }
    flat.clear();
    assert!(flat.is_empty());

    // 2. SmallCopyBatch inline (<=16) and heap spill (>16).
    let mut batch: SmallCopyBatch<u32, 16> = SmallCopyBatch::new();
    assert!(batch.is_empty());
    for i in 0..16u32 {
        batch.push(i * 3);
    }
    assert_eq!(batch.len(), 16);
    let mut seen = Vec::new();
    batch.for_each(|v| seen.push(v));
    assert_eq!(seen.len(), 16);
    for i in 16..40u32 {
        batch.push(i * 3);
    }
    assert_eq!(batch.len(), 40);
    seen.clear();
    batch.for_each(|v| seen.push(v));
    assert_eq!(seen, (0..40u32).map(|i| i * 3).collect::<Vec<_>>());
    batch.clear();
    assert!(batch.is_empty());

    // 3. merge_damage_rect adversarial overflow/OOB/zero cases.
    assert_eq!(merge_damage_rect(None, [0, 0, 0, 10], 1920, 1080), None);
    assert_eq!(merge_damage_rect(None, [1920, 0, 10, 10], 1920, 1080), None);
    assert_eq!(
        merge_damage_rect(None, [1900, 1070, u32::MAX, u32::MAX], 1920, 1080),
        Some([1900, 1070, 20, 10])
    );
    assert_eq!(
        merge_damage_rect(Some([10, 20, 30, 40]), [25, 10, 50, 100], 1920, 1080),
        Some([10, 10, 65, 100])
    );

    // 4. Hex decoder/encoder parity and malformed probes.
    let mut decoded = Vec::new();
    decode_hex_into("  00ffA5c3 \n", 1024, &mut decoded).unwrap();
    assert_eq!(decoded, &[0x00, 0xff, 0xa5, 0xc3]);
    let mut encoded = String::new();
    write_hex_lower(&mut encoded, &decoded);
    assert_eq!(encoded, "00ffa5c3");

    for bad in ["", "   ", "0", "012", "zz", "0g", "0102030405"] {
        assert!(decode_hex_into(bad, 8, &mut decoded).is_err());
    }
}

#[test]
fn zero_alloc_steady_state_10000_frames() {
    let ranges: Vec<Range<u64>> = (0..64u64)
        .map(|i| (0x2_0000_0000 + i * 0x2000)..(0x2_0000_0000 + i * 0x2000 + 4096))
        .collect();
    let mut sg = ScatterGatherIndex::new();
    assert!(sg.rebuild_from(&ranges));

    let mut json_buf = String::with_capacity(2048);
    let mut hex_bytes = Vec::with_capacity(64);
    let mut hex_str = String::with_capacity(128);
    let mut batch: SmallCopyBatch<(u64, u32), 16> = SmallCopyBatch::new();

    let bar1 = Bar1ConsoleJsonFields {
        dedicated_ap: true,
        direct_gpu: false,
        last_renderer_drain: "drained",
        writes_allowed: true,
        shift_bytes: 0,
        top_shadow: Some(1),
        top_pixel: Some(1),
        mid_shadow: None,
        mid_pixel: None,
    };
    let telem = GpuTelemetryJsonRow {
        age_ms: 15,
        pstate: Some(0),
        power_mw: Some(52_340),
        temp_c: Some(65),
        gpu_util_pct: Some(90),
        mem_util_pct: Some(45),
        vram_mib: Some((2048, 5900, 7952)),
    };
    let disp = [DisplayClientJsonRow {
        instance: 1,
        surface_id: 2,
        generation: 3,
        copies: 4,
    }];
    let fence = [FenceClientJsonRow {
        generation: 3,
        fused: 1,
        split: 0,
        empty: 0,
        polls: 2,
        notifications: 1,
        acks: 1,
        ack_ns: 100,
        retired: 1,
        retire_ns: 200,
        max_retire_ns: 200,
        dequeued: 1,
        dequeue_ns: 50,
        max_dequeue_ns: 50,
    }];
    let parked = [ParkedCardJsonRow {
        program: "vkcube",
        seconds: 12,
        blob_bytes: 65536,
        prepared: true,
    }];
    let v2_row = V2WindowJsonRow {
        host_id: 1001,
        local_win_id: 1,
        launch_id: 2,
        has_frame: false,
        title: "Terminal",
        app_id: "org.cranos.term",
        x: 64.0,
        y: 20.0,
        w: 960.0,
        h: 680.0,
        picture_w: 960,
        picture_h: 650,
        commit_seq: 10,
        scene_seq: 10,
        focused: true,
        minimized: false,
        maximized: false,
        fullscreen: false,
    };

    // Warm up once before measuring.
    stream_gpu_status_active_json(&bar1, Some(&telem), &disp, &fence, &parked, &mut json_buf);
    decode_hex_into("deadbeef01234567", 64, &mut hex_bytes).unwrap();
    write_hex_lower(&mut hex_str, &hex_bytes);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for frame in 0..10_000u64 {
            assert!(sg.rebuild_from(&ranges));
            let off = ((frame as usize * 256) % (64 * 4096 - 4)) & !3;
            acc = acc.wrapping_add(sg.resolve_span(off, 4).unwrap_or(0));

            batch.clear();
            for i in 0..8u32 {
                batch.push((frame.wrapping_add(u64::from(i)), i));
            }
            batch.for_each(|(a, b)| acc = acc.wrapping_add(a ^ u64::from(b)));

            stream_gpu_status_active_json(
                &bar1,
                Some(&telem),
                &disp,
                &fence,
                &parked,
                &mut json_buf,
            );
            acc = acc.wrapping_add(json_buf.len() as u64);

            json_buf.clear();
            write_v2_window_json(&mut json_buf, &v2_row);
            acc = acc.wrapping_add(json_buf.len() as u64);

            decode_hex_into("deadbeef01234567", 64, &mut hex_bytes).unwrap();
            hex_str.clear();
            write_hex_lower(&mut hex_str, &hex_bytes);
            acc = acc.wrapping_add(hex_str.len() as u64);

            if let Some(r) =
                merge_damage_rect(Some([0, 0, 100, 100]), [50, 50, 200, 200], 1920, 1080)
            {
                acc = acc.wrapping_add(u64::from(r[2] + r[3]));
            }
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "steady-state 10,000 frames allocated {allocs} times ({bytes} B)"
    );
    assert_eq!(
        bytes, 0,
        "steady-state 10,000 frames allocated {bytes} bytes"
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let is_release = !cfg!(debug_assertions);
    let sg_frames = if is_release { 60usize } else { 4usize };
    let status_iters = if is_release { 2_000usize } else { 100usize };
    let map_iters = if is_release { 2_000usize } else { 100usize };

    // Workload 1: 60 Hz 1080p DRM scanout cursor blit across 2,025 fragmented 4 KiB pages.
    let ranges: Vec<Range<u64>> = (0..2025u64)
        .map(|i| (0x1_0000_0000 + i * 0x2000)..(0x1_0000_0000 + i * 0x2000 + 4096))
        .collect();
    let cursor_offs: Vec<usize> = (0..512usize)
        .map(|i| ((i / 16 + 500) * 1920 * 4 + (i % 16 + 900) * 4) % (2025 * 4096 - 4))
        .collect();
    let mut sg = ScatterGatherIndex::new();
    assert!(sg.rebuild_from(&ranges));

    let run_sg_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..sg_frames {
            let owned = ranges.to_vec();
            for &off in &cursor_offs {
                h = h.wrapping_add(legacy_resolve_sg_pixel(&owned, off).unwrap_or(0));
            }
        }
        (t0.elapsed().as_nanos(), h)
    };
    let run_sg_b = |idx: &mut ScatterGatherIndex| {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..sg_frames {
            assert!(idx.rebuild_from(&ranges));
            for &off in &cursor_offs {
                h = h.wrapping_add(idx.resolve_span(off, 4).unwrap_or(0));
            }
        }
        (t0.elapsed().as_nanos(), h)
    };
    let ((sa1, sah1), sa_allocs, sa_bytes) = measure_allocs(run_sg_a);
    let ((sb1, sbh1), sb_allocs, sb_bytes) = measure_allocs(|| run_sg_b(&mut sg));
    let (sa2, sah2) = run_sg_a();
    let (sb2, sbh2) = run_sg_b(&mut sg);
    assert_eq!(sah1, sbh1);
    assert_eq!(sah2, sbh2);
    assert_eq!(sb_allocs, 0);
    assert_eq!(sb_bytes, 0);
    assert!(sa_allocs >= sg_frames);

    // Workload 2: /gpu/service/status JSON telemetry streaming (4 Venus clients + 2 parked cards).
    let bar1 = Bar1ConsoleJsonFields {
        dedicated_ap: true,
        direct_gpu: false,
        last_renderer_drain: "drained",
        writes_allowed: true,
        shift_bytes: 0,
        top_shadow: Some(0x11223344),
        top_pixel: Some(0x11223344),
        mid_shadow: Some(0x55667788),
        mid_pixel: Some(0x55667788),
    };
    let telem = GpuTelemetryJsonRow {
        age_ms: 21,
        pstate: Some(2),
        power_mw: Some(48_250),
        temp_c: Some(63),
        gpu_util_pct: Some(82),
        mem_util_pct: Some(40),
        vram_mib: Some((1536, 6400, 7952)),
    };
    let disp: Vec<DisplayClientJsonRow> = (0..4u64)
        .map(|i| DisplayClientJsonRow {
            instance: i + 1,
            surface_id: i + 10,
            generation: i + 1,
            copies: i * 120,
        })
        .collect();
    let fence: Vec<FenceClientJsonRow> = (0..4u64)
        .map(|i| FenceClientJsonRow {
            generation: i + 1,
            fused: 20,
            split: 3,
            empty: 1,
            polls: 50,
            notifications: 18,
            acks: 18,
            ack_ns: 80_000,
            retired: 18,
            retire_ns: 120_000,
            max_retire_ns: 9_000,
            dequeued: 18,
            dequeue_ns: 22_000,
            max_dequeue_ns: 3_000,
        })
        .collect();
    let parked = [
        ParkedCardJsonRow {
            program: "Blender",
            seconds: 15,
            blob_bytes: 64 << 20,
            prepared: false,
        },
        ParkedCardJsonRow {
            program: "Firefox",
            seconds: 40,
            blob_bytes: 32 << 20,
            prepared: true,
        },
    ];
    let mut status_buf = String::with_capacity(2048);
    stream_gpu_status_active_json(&bar1, Some(&telem), &disp, &fence, &parked, &mut status_buf);

    let run_js_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..status_iters {
            let s = legacy_gpu_status_active_json(&bar1, Some(&telem), &disp, &fence, &parked);
            h ^= fnv1a64(s.as_bytes());
        }
        (t0.elapsed().as_nanos(), h)
    };
    let run_js_b = |buf: &mut String| {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..status_iters {
            stream_gpu_status_active_json(&bar1, Some(&telem), &disp, &fence, &parked, buf);
            h ^= fnv1a64(buf.as_bytes());
        }
        (t0.elapsed().as_nanos(), h)
    };
    let ((ja1, jah1), ja_allocs, ja_bytes) = measure_allocs(run_js_a);
    let ((jb1, jbh1), jb_allocs, jb_bytes) = measure_allocs(|| run_js_b(&mut status_buf));
    let (ja2, jah2) = run_js_a();
    let (jb2, jbh2) = run_js_b(&mut status_buf);
    assert_eq!(jah1, jbh1);
    assert_eq!(jah2, jbh2);
    assert_eq!(jb_allocs, 0);
    assert_eq!(jb_bytes, 0);
    assert!(ja_allocs >= status_iters * 20);

    // Workload 3: FlatHandleMap vs BTreeMap (32 Vulkan pipelines, 64 lookups/submit).
    let mut btree = BTreeMap::new();
    let mut flat = FlatHandleMap::with_capacity(32);
    for k in 1..=32u64 {
        btree.insert(k * 7, k.wrapping_mul(0x1000));
        flat.insert(k * 7, k.wrapping_mul(0x1000));
    }
    let run_map_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for i in 0..map_iters {
            for k in 1..=64u64 {
                let key = (((k + i as u64) & 31) + 1) * 7;
                h = h.wrapping_add(*btree.get(&key).unwrap_or(&0));
            }
        }
        (t0.elapsed().as_nanos(), h)
    };
    let run_map_b = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for i in 0..map_iters {
            for k in 1..=64u64 {
                let key = (((k + i as u64) & 31) + 1) * 7;
                h = h.wrapping_add(*flat.get(key).unwrap_or(&0));
            }
        }
        (t0.elapsed().as_nanos(), h)
    };
    let (ma1, mah1) = run_map_a();
    let (mb1, mbh1) = run_map_b();
    let (ma2, mah2) = run_map_a();
    let (mb2, mbh2) = run_map_b();
    assert_eq!(mah1, mbh1);
    assert_eq!(mah2, mbh2);

    println!(
        "ABAB_DRM_CURSOR_SG frames={sg_frames} A1_ns={sa1} B1_ns={sb1} A2_ns={sa2} B2_ns={sb2} A_allocs={sa_allocs}({sa_bytes}B) B_allocs={sb_allocs}({sb_bytes}B)"
    );
    println!(
        "ABAB_GPU_STATUS_JSON iters={status_iters} A1_ns={ja1} B1_ns={jb1} A2_ns={ja2} B2_ns={jb2} A_allocs={ja_allocs}({ja_bytes}B) B_allocs={jb_allocs}({jb_bytes}B)"
    );
    println!(
        "ABAB_FLAT_HANDLE_MAP iters={map_iters} A1_ns={ma1} B1_ns={mb1} A2_ns={ma2} B2_ns={mb2}"
    );
}
