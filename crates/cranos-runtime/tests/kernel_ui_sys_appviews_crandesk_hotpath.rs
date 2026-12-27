use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedRcSnapshot, CachedString, UiFingerprint, UiFingerprintHasher, app_views_chat_prompt_tag,
    app_views_terminal_action_tag, append_container_stale_detail_into,
    append_free_of_total_gb_into, append_gigabytes_into, append_image_add_tag_into,
    append_image_detail_into, append_joined_strs_into, append_memory_gb_rounded_into,
    append_numbered_volume_name_into, append_quoted_earlier_hotkey_into, append_stream_title_into,
    crandesk_fit_rect, crandesk_input_modifiers, crandesk_pointer_norm, format_prefixed_str_stack,
    format_prefixed_u64_stack, str_char_count_fast, ui_value_wraps_below,
    write_container_stale_detail_into, write_free_of_total_gb_into, write_image_add_tag_into,
    write_image_detail_into, write_memory_gb_rounded_into, write_numbered_volume_name_into,
    write_quoted_earlier_hotkey_into, write_stream_title_into,
};

// Pure thread-local allocation counter (zero global atomics; race-free under --test-threads=8).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|on| on.set(true));
    let out = f();
    TRACK_ALLOCS.with(|on| on.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (out, stats)
}

fn assert_canary_alive() {
    let (_, (allocs, _, bytes)) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 128]));
        black_box(&bx);
        let len = bx.len();
        drop(black_box(bx));
        len
    });
    assert!(
        allocs >= 1 && bytes >= 128,
        "CountingAlloc must observe real Box allocation: ({allocs}, {bytes})"
    );
}

// ============================================================================
// Reference Legacy Implementations for Parity & ABAB Benchmarks
// ============================================================================

fn legacy_gigabytes(mib: u64) -> String {
    if mib < 10 * 1024 {
        format!("{mib} MB")
    } else {
        format!("{} GB", mib.saturating_add(512) / 1024)
    }
}

fn legacy_free_of_total(free_mib: u64, total_mib: u64) -> String {
    format!(
        "{} free of {}",
        legacy_gigabytes(free_mib),
        legacy_gigabytes(total_mib)
    )
}

fn legacy_image_detail(
    size_mib: u64,
    has_venus: bool,
    has_audio: bool,
    has_home: bool,
    has_vfs_ro: bool,
) -> String {
    let mut detail = legacy_gigabytes(size_mib);
    for (enabled, label) in [
        (has_venus, "graphics"),
        (has_audio, "sound"),
        (has_home, "home"),
        (has_vfs_ro, "host files"),
    ] {
        if enabled {
            detail.push_str(", ");
            detail.push_str(label);
        }
    }
    detail
}

fn legacy_numbered_name(kind: &str, vol: &str, same_kind_count: usize) -> String {
    let alone = same_kind_count <= 1;
    let number = vol
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .parse::<usize>()
        .ok()
        .filter(|_| !alone);
    number.map_or_else(|| String::from(kind), |n| format!("{kind} {}", n + 1))
}

fn legacy_fit_rect(
    canvas_w: f32,
    canvas_h: f32,
    frame_w: u32,
    frame_h: u32,
) -> (f32, f32, f32, f32) {
    if canvas_w <= 1.0 || canvas_h <= 1.0 || frame_w == 0 || frame_h == 0 {
        return (0.0, 0.0, canvas_w.max(1.0), canvas_h.max(1.0));
    }
    let scale = (canvas_w / frame_w as f32).min(canvas_h / frame_h as f32);
    let draw_w = (frame_w as f32 * scale).max(1.0);
    let draw_h = (frame_h as f32 * scale).max(1.0);
    let ox = ((canvas_w - draw_w) * 0.5).max(0.0);
    let oy = ((canvas_h - draw_h) * 0.5).max(0.0);
    (ox, oy, draw_w, draw_h)
}

#[derive(Clone)]
struct SimChatMessage {
    is_user: bool,
    text: String,
    meta: String,
}

#[derive(Clone)]
struct SimChatSnapshot {
    messages: Vec<SimChatMessage>,
    scripts: Vec<String>,
    draft: String,
    model_name: String,
    model_detail: String,
}

impl SimChatSnapshot {
    fn sample() -> Self {
        let mut messages = Vec::with_capacity(24);
        for i in 0..24usize {
            messages.push(SimChatMessage {
                is_user: i % 2 == 0,
                text: format!(
                    "Message #{i}: Inspecting zero-allocation 60 Hz UI snapshot path across CranOS."
                ),
                meta: format!("{} tok/s", 42 + i),
            });
        }
        Self {
            messages,
            scripts: vec![
                String::from("/ram/bench_a.cs"),
                String::from("/ram/bench_b.asm"),
                String::from("/ram/triage.cs"),
            ],
            draft: String::from("Summarize GPU and NVMe status"),
            model_name: String::from("Qwen4-35B-A3B"),
            model_detail: String::from("Q4_K_M · Turing RTX 2060 Mobile"),
        }
    }

    fn fingerprint(&self) -> UiFingerprint {
        let mut h = UiFingerprintHasher::new();
        h.write_usize(self.messages.len());
        for m in &self.messages {
            h.write_bool(m.is_user);
            h.write_str(&m.text);
            h.write_str(&m.meta);
        }
        h.write_usize(self.scripts.len());
        for s in &self.scripts {
            h.write_str(s);
        }
        h.write_str(&self.draft);
        h.write_str(&self.model_name);
        h.write_str(&self.model_detail);
        h.finish()
    }
}

// ============================================================================
// 1. Bit-Exact Parity & Prefix-Preservation Tests (All 4 Kernel UI Modules)
// ============================================================================

#[test]
fn bit_exact_parity_and_prefix_preservation_all_4_modules() {
    assert_canary_alive();

    // 1. UiFingerprintHasher domain separation & sensitivity.
    let fp_ab_c = {
        let mut h = UiFingerprintHasher::new();
        h.write_str("ab");
        h.write_str("c");
        h.finish()
    };
    let fp_a_bc = {
        let mut h = UiFingerprintHasher::new();
        h.write_str("a");
        h.write_str("bc");
        h.finish()
    };
    assert_ne!(
        fp_ab_c, fp_a_bc,
        "length domain separation must distinguish splits"
    );

    let fp_some_empty = {
        let mut h = UiFingerprintHasher::new();
        h.write_opt_str(Some(""));
        h.finish()
    };
    let fp_none_str = {
        let mut h = UiFingerprintHasher::new();
        h.write_opt_str(None);
        h.finish()
    };
    assert_ne!(fp_some_empty, fp_none_str);

    let fp_pos_zero = {
        let mut h = UiFingerprintHasher::new();
        h.write_f32_bits(0.0);
        h.finish()
    };
    let fp_neg_zero = {
        let mut h = UiFingerprintHasher::new();
        h.write_f32_bits(-0.0);
        h.finish()
    };
    assert_ne!(fp_pos_zero, fp_neg_zero);

    // 2. CachedRcSnapshot hit/miss/clear semantics.
    let sample = SimChatSnapshot::sample();
    let fp1 = sample.fingerprint();
    let mut snap_cache = CachedRcSnapshot::<SimChatSnapshot>::new();
    assert!(!snap_cache.is_valid_for(fp1));
    let mut builds = 0usize;
    let r1 = snap_cache.get_or_build(fp1, || {
        builds += 1;
        sample.clone()
    });
    assert!(snap_cache.is_valid_for(fp1));
    let r2 = snap_cache.get_or_build(fp1, || {
        builds += 1;
        sample.clone()
    });
    assert_eq!(builds, 1);
    assert!(Rc::ptr_eq(&r1, &r2));
    snap_cache.clear();
    assert!(!snap_cache.is_valid_for(fp1));

    // 3. CachedString reuse semantics.
    let mut cs = CachedString::with_capacity(64);
    let mut writes = 0usize;
    assert_eq!(
        cs.get_or_write(fp1, |out| {
            writes += 1;
            out.push_str("hud-v1");
        }),
        "hud-v1"
    );
    assert_eq!(
        cs.get_or_write(fp1, |out| {
            writes += 1;
            out.push_str("should-not-run");
        }),
        "hud-v1"
    );
    assert_eq!(writes, 1);
    assert_eq!(
        cs.get_or_write(fp_ab_c, |out| {
            writes += 1;
            out.push_str("hud-v2");
        }),
        "hud-v2"
    );
    assert_eq!(writes, 2);

    // 4. Stack tag formatters (exact fit, overflow -> None, u64::MAX).
    let mut buf16 = [0u8; 16];
    assert_eq!(
        format_prefixed_str_stack("startup:", "terminal", &mut buf16),
        Some("startup:terminal")
    );
    assert_eq!(
        format_prefixed_str_stack("startup:", "terminal!", &mut buf16),
        None
    );
    let mut buf32 = [0u8; 32];
    assert_eq!(
        format_prefixed_u64_stack("card:end:", 0, &mut buf32),
        Some("card:end:0")
    );
    assert_eq!(
        format_prefixed_u64_stack("id:", u64::MAX, &mut buf32),
        Some("id:18446744073709551615")
    );
    let mut tiny = [0u8; 4];
    assert_eq!(format_prefixed_u64_stack("id:", 123, &mut tiny), None);

    // 5. All append_*_into vs write_*_into pairs & prefix preservation.
    let mut buf = String::new();
    for &(free, total) in &[
        (0u64, 0u64),
        (512, 1024),
        (10239, 10240),
        (15360, 512000),
        (u64::MAX, u64::MAX),
    ] {
        let want = legacy_free_of_total(free, total);
        buf.clear();
        buf.push_str("KEEP:");
        append_free_of_total_gb_into(&mut buf, free, total);
        assert_eq!(&buf[..5], "KEEP:");
        assert_eq!(&buf[5..], want);

        write_free_of_total_gb_into(&mut buf, free, total);
        assert_eq!(buf, want);
    }

    for ram_mib in [0usize, 511, 512, 16384, 32768, 65536] {
        let want = format!("{} GB", (ram_mib + 512) / 1024);
        buf.clear();
        buf.push_str("RAM=");
        append_memory_gb_rounded_into(&mut buf, ram_mib);
        assert_eq!(&buf[4..], want);
        write_memory_gb_rounded_into(&mut buf, ram_mib);
        assert_eq!(buf, want);
    }

    for mask in 0u8..16 {
        let (v, a, h, r) = (
            (mask & 1) != 0,
            (mask & 2) != 0,
            (mask & 4) != 0,
            (mask & 8) != 0,
        );
        let want = legacy_image_detail(12_288, v, a, h, r);
        buf.clear();
        buf.push_str("IMG:");
        append_image_detail_into(&mut buf, 12_288, v, a, h, r);
        assert_eq!(&buf[4..], want);
        write_image_detail_into(&mut buf, 12_288, v, a, h, r);
        assert_eq!(buf, want);
    }

    buf.clear();
    buf.push_str("TAG=");
    append_image_add_tag_into(&mut buf, "arch.img", "firefox");
    assert_eq!(buf, "TAG=image:add:arch.img:firefox");
    write_image_add_tag_into(&mut buf, "arch.img", "firefox");
    assert_eq!(buf, "image:add:arch.img:firefox");

    buf.clear();
    buf.push_str("S=");
    append_stream_title_into(&mut buf, "Linux", 42);
    assert_eq!(buf, "S=Linux 42");
    write_stream_title_into(&mut buf, "Linux", 42);
    assert_eq!(buf, "Linux 42");

    buf.clear();
    buf.push_str("P:");
    append_quoted_earlier_hotkey_into(&mut buf, "Lock Screen");
    assert_eq!(
        buf,
        "P:These keys already belong to “Lock Screen”. Choose other keys."
    );
    write_quoted_earlier_hotkey_into(&mut buf, "Lock Screen");
    assert_eq!(
        buf,
        "These keys already belong to “Lock Screen”. Choose other keys."
    );

    buf.clear();
    buf.push_str("D:");
    append_container_stale_detail_into(&mut buf, "saved");
    assert_eq!(buf, "D:Session setting (saved) without a container");
    write_container_stale_detail_into(&mut buf, "saved");
    assert_eq!(buf, "Session setting (saved) without a container");

    for &(kind, vol, cnt) in &[
        ("Linux Disk", "ext4_0", 1usize),
        ("Linux Disk", "ext4_0", 2),
        ("Linux Disk", "ext4_1", 3),
        ("Windows Disk", "ntfs0", 2),
        ("Boot Volume", "esp", 4),
    ] {
        let want = legacy_numbered_name(kind, vol, cnt);
        buf.clear();
        buf.push_str("V:");
        append_numbered_volume_name_into(&mut buf, kind, vol, cnt);
        assert_eq!(&buf[2..], want);
        write_numbered_volume_name_into(&mut buf, kind, vol, cnt);
        assert_eq!(buf, want);
    }

    buf.clear();
    buf.push_str("OWN=");
    append_joined_strs_into(&mut buf, core::iter::empty::<&str>(), ", ", "not in use");
    assert_eq!(buf, "OWN=not in use");
    buf.clear();
    buf.push_str("OWN=");
    append_joined_strs_into(&mut buf, ["Firefox", "KeePassXC"], ", ", "not in use");
    assert_eq!(buf, "OWN=Firefox, KeePassXC");

    // 6. Fast UTF-8 char count, value wrapping, CranDesk geometry, and static tags.
    for s in [
        "",
        "pure ascii 12345",
        "日本語テスト🚀",
        "mix αβγ + ascii",
        "é".repeat(40).as_str(),
    ] {
        assert_eq!(str_char_count_fast(s), s.chars().count());
    }
    assert!(!ui_value_wraps_below("1234567890", &"a".repeat(24), true));
    assert!(ui_value_wraps_below("1234567890", &"a".repeat(25), true));
    assert!(!ui_value_wraps_below("1234567890", &"a".repeat(50), false));
    assert!(ui_value_wraps_below("1234567890", &"a".repeat(51), false));
    assert!(!ui_value_wraps_below("αβγδε", &"ж".repeat(29), true));
    assert!(ui_value_wraps_below("αβγδε", &"ж".repeat(30), true));

    for &(cw, ch, fw, fh) in &[
        (960.0f32, 600.0, 1920u32, 1080u32),
        (800.0, 900.0, 1920, 1080),
        (1920.0, 1080.0, 1080, 1920),
        (0.0, 600.0, 1920, 1080),
        (960.0, 600.0, 0, 1080),
    ] {
        assert_eq!(
            crandesk_fit_rect(cw, ch, fw, fh),
            legacy_fit_rect(cw, ch, fw, fh)
        );
    }
    let (nx, ny) = crandesk_pointer_norm(480.0, 300.0, 960.0, 600.0, 1920, 1080);
    assert!((nx - 0.5).abs() < 1e-5 && (ny - 0.5).abs() < 1e-5);
    assert_eq!(crandesk_input_modifiers(true, false, true, true), 0b1101);
    assert_eq!(app_views_terminal_action_tag("help"), Some("terminal:help"));
    assert_eq!(app_views_terminal_action_tag("sys"), Some("terminal:sys"));
    assert_eq!(
        app_views_terminal_action_tag("smart"),
        Some("terminal:smart")
    );
    assert_eq!(app_views_terminal_action_tag("other"), None);
    for i in 0..4 {
        assert_eq!(
            app_views_chat_prompt_tag(i).unwrap(),
            format!("chat:prompt:{i}")
        );
    }
    assert_eq!(app_views_chat_prompt_tag(4), None);
}

// ============================================================================
// 2. Adversarial Edge Probes (>= 700 probes, 0 panics)
// ============================================================================

#[test]
fn adversarial_700_plus_edge_probes_zero_panics() {
    let mut probes = 0usize;
    let mut buf = String::with_capacity(256);

    // A. Non-finite / zero / extreme CranDesk viewport & pointer probes (200 probes).
    let weird_f32s = [
        0.0f32,
        -0.0,
        -1.0,
        1.0,
        0.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        1.0e9,
    ];
    let weird_dims = [0u32, 1, 16, 1920, 7680, u32::MAX];
    for i in 0..200usize {
        let cw = weird_f32s[i % weird_f32s.len()];
        let ch = weird_f32s[(i / 10) % weird_f32s.len()];
        let fw = weird_dims[i % weird_dims.len()];
        let fh = weird_dims[(i / 6) % weird_dims.len()];
        let (ox, oy, dw, dh) = crandesk_fit_rect(cw, ch, fw, fh);
        assert!(ox.is_finite() && oy.is_finite() && dw.is_finite() && dh.is_finite());
        assert!(dw >= 1.0 && dh >= 1.0);
        let (nx, ny) = crandesk_pointer_norm(cw, ch, cw, ch, fw, fh);
        assert!((0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny));
        probes += 1;
    }

    // B. Stack buffer boundary probes with ASCII & multi-byte UTF-8 (200 probes).
    let mut stack8 = [0u8; 8];
    let mut stack24 = [0u8; 24];
    let prefixes = ["", "a:", "startup:", "🚀:"];
    let suffixes = ["", "x", "1234567", "αβγδεζηθ", "very_long_identifier_name"];
    for i in 0..200usize {
        let p = prefixes[i % prefixes.len()];
        let s = suffixes[(i / 4) % suffixes.len()];
        let r8 = format_prefixed_str_stack(p, s, &mut stack8);
        if p.len() + s.len() <= 8 {
            assert_eq!(r8.unwrap().len(), p.len() + s.len());
        } else {
            assert!(r8.is_none());
        }
        let val = match i % 5 {
            0 => 0,
            1 => 9,
            2 => 10,
            3 => u64::MAX,
            _ => (i as u64).wrapping_mul(999_983),
        };
        if let Some(out) = format_prefixed_u64_stack("p:", val, &mut stack24) {
            assert!(out.starts_with("p:"));
        }
        probes += 1;
    }

    // C. Extreme numeric & volume-name edge probes (150 probes).
    let bad_vols = [
        "",
        "vol",
        "vol9999999999999999999999999999",
        "ext4_18446744073709551615",
        "ntfs0",
        "esp0",
        "🚀99",
    ];
    for i in 0..150usize {
        buf.clear();
        append_numbered_volume_name_into(&mut buf, "Disk", bad_vols[i % bad_vols.len()], i % 4);
        assert!(buf.starts_with("Disk"));
        buf.clear();
        append_gigabytes_into(
            &mut buf,
            if i % 3 == 0 {
                u64::MAX
            } else {
                (i as u64) * 1024
            },
        );
        assert!(buf.ends_with(" MB") || buf.ends_with(" GB"));
        probes += 1;
    }

    // D. Fingerprint distinctness probes across single-byte & length perturbations (200 probes).
    let mut prev = UiFingerprint::default();
    for i in 0..200usize {
        let mut h = UiFingerprintHasher::new();
        let data = [i as u8; 33];
        h.write_bytes(&data[..(i % 33) + 1]);
        h.write_u64(i as u64);
        let fp = h.finish();
        assert_ne!(fp, prev);
        prev = fp;
        probes += 1;
    }

    assert!(probes >= 700, "expected >= 700 probes, got {probes}");
}

// ============================================================================
// 3. Steady-State Zero-Allocation Canary (>= 10,000 ops, (0, 0, 0) allocs)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_10k_ops() {
    assert_canary_alive();

    // Warm up every reusable cache and buffer before entering steady state.
    let chat = SimChatSnapshot::sample();
    let mut chat_cache = CachedRcSnapshot::<SimChatSnapshot>::new();
    let _ = chat_cache.get_or_build(chat.fingerprint(), || chat.clone());

    let mut hud_cache = CachedString::with_capacity(96);
    let hud_fp = {
        let mut h = UiFingerprintHasher::new();
        h.write_str("workstation-desktop");
        h.write_u64(1920);
        h.write_u64(1080);
        h.write_u64(60);
        h.finish()
    };
    let _ = hud_cache.get_or_write(hud_fp, |out| {
        out.push_str("workstation-desktop · 1920x1080 · 60 fps");
    });

    let mut scratch = String::with_capacity(256);
    let mut tag_buf = [0u8; 48];
    let article = "CranOS bare-metal Rust desktop UI hot path text. ".repeat(120);
    let bound_apps = ["Firefox", "KeePassXC", "Obsidian"];

    let (ops, allocs) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_250usize {
            // 1. ui.rs 60 Hz cached Rc snapshot hit.
            let snap = chat_cache.get_or_build(chat.fingerprint(), || unreachable!());
            black_box(snap.messages.len());
            ops += 1;

            // 2. crandesk_app.rs 60 Hz cached HUD hit + geometry/pointer math.
            let hud = hud_cache.get_or_write(hud_fp, |_| unreachable!());
            let (nx, ny) =
                crandesk_pointer_norm((i % 960) as f32, (i % 600) as f32, 960.0, 600.0, 1920, 1080);
            black_box((hud.len(), nx, ny));
            ops += 1;

            // 3. system_ui.rs stack tag formatting.
            let tag_len = format_prefixed_str_stack("startup:", "terminal", &mut tag_buf)
                .unwrap()
                .len();
            let u_tag_len = format_prefixed_u64_stack("card:end:", i as u64, &mut tag_buf)
                .unwrap()
                .len();
            black_box(tag_len + u_tag_len);
            ops += 1;

            // 4. system_ui.rs volume & image formatting into reused buffer.
            write_free_of_total_gb_into(&mut scratch, 24_576, 512_000);
            black_box(scratch.len());
            ops += 1;

            write_image_detail_into(&mut scratch, 4_096, true, true, true, false);
            black_box(scratch.len());
            ops += 1;

            // 5. system_ui.rs bound_apps join + numbered volume name + quoted hotkey.
            scratch.clear();
            append_joined_strs_into(&mut scratch, bound_apps, ", ", "not in use");
            append_numbered_volume_name_into(&mut scratch, "Linux Disk", "ext4_1", 2);
            append_quoted_earlier_hotkey_into(&mut scratch, "Lock Screen");
            black_box(scratch.len());
            ops += 1;

            // 6. system_ui.rs ASCII fast-path value wrapping.
            black_box(ui_value_wraps_below(
                "Processor",
                "AMD Ryzen 7 4800H",
                false,
            ));
            ops += 1;

            // 7. app_views.rs 6 KiB ASCII char count + static toolbar/prompt tags.
            let n = str_char_count_fast(&article);
            let t = app_views_terminal_action_tag("help").unwrap();
            let p = app_views_chat_prompt_tag(i & 3).unwrap();
            black_box(n + t.len() + p.len());
            ops += 1;
        }
        ops
    });

    assert_eq!(ops, 10_000);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state 60 Hz UI hot path must do (0, 0, 0) allocs, got {allocs:?}"
    );
}

// ============================================================================
// 4. Paired --release ABAB Microbenchmarks (All 4 Kernel UI Modules)
// ============================================================================

fn run_abab(
    name: &str,
    iters: usize,
    mut base_fn: impl FnMut() -> usize,
    mut opt_fn: impl FnMut() -> usize,
) -> (f64, f64, f64) {
    for _ in 0..2 {
        black_box(base_fn());
        black_box(opt_fn());
    }
    let mut base_ns = Vec::with_capacity(6);
    let mut opt_ns = Vec::with_capacity(6);
    for round in 0..6 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
        }
    }
    base_ns.sort_by(f64::total_cmp);
    opt_ns.sort_by(f64::total_cmp);
    let b = (base_ns[2] + base_ns[3]) * 0.5;
    let o = (opt_ns[2] + opt_ns[3]) * 0.5;
    let sp = b / o.max(0.001);
    println!(
        "[abab] {name}: base={:.3} us -> opt={:.3} us | speedup={:.2}x",
        b / 1000.0,
        o / 1000.0,
        sp
    );
    (b, o, sp)
}

#[test]
fn paired_abab_release_benchmarks() {
    assert_canary_alive();

    // 1. ui.rs: 60 Hz Chat snapshot deep-clone vs UiFingerprint + CachedRcSnapshot hit.
    let chat = SimChatSnapshot::sample();
    let mut chat_cache = CachedRcSnapshot::<SimChatSnapshot>::new();
    let _ = chat_cache.get_or_build(chat.fingerprint(), || chat.clone());
    let (_, base_ui_allocs) = measure_allocs(|| Rc::new(chat.clone()).messages.len());
    let (_, opt_ui_allocs) = measure_allocs(|| {
        chat_cache
            .get_or_build(chat.fingerprint(), || chat.clone())
            .messages
            .len()
    });
    println!(
        "[alloc] ui_rc_snapshot_cache_60hz: base={:?} -> opt={:?}",
        base_ui_allocs, opt_ui_allocs
    );
    assert_eq!(opt_ui_allocs, (0, 0, 0));
    let _ = run_abab(
        "ui_rc_snapshot_cache_60hz",
        1_500,
        || Rc::new(chat.clone()).messages.len(),
        || {
            chat_cache
                .get_or_build(chat.fingerprint(), || chat.clone())
                .messages
                .len()
        },
    );

    // 2. system_ui.rs: volume + image + tag formatting (legacy multi-alloc vs zero-alloc into/stack).
    let mut scratch = String::with_capacity(128);
    let mut tag_buf = [0u8; 48];
    let (_, base_sys_allocs) = measure_allocs(|| {
        let a = legacy_free_of_total(48_000, 512_000);
        let b = legacy_image_detail(6_144, true, true, true, true);
        let c = format!("startup:{}", "terminal");
        let d = legacy_numbered_name("Linux Disk", "ext4_1", 2);
        a.len() + b.len() + c.len() + d.len()
    });
    let (_, opt_sys_allocs) = measure_allocs(|| {
        write_free_of_total_gb_into(&mut scratch, 48_000, 512_000);
        let a = scratch.len();
        write_image_detail_into(&mut scratch, 6_144, true, true, true, true);
        let b = scratch.len();
        let c = format_prefixed_str_stack("startup:", "terminal", &mut tag_buf)
            .unwrap()
            .len();
        write_numbered_volume_name_into(&mut scratch, "Linux Disk", "ext4_1", 2);
        a + b + c + scratch.len()
    });
    println!(
        "[alloc] system_ui_volume_image_tags: base={:?} -> opt={:?}",
        base_sys_allocs, opt_sys_allocs
    );
    assert_eq!(opt_sys_allocs, (0, 0, 0));
    let _ = run_abab(
        "system_ui_volume_image_tags",
        3_000,
        || {
            let a = legacy_free_of_total(48_000, 512_000);
            let b = legacy_image_detail(6_144, true, true, true, true);
            let c = format!("startup:{}", "terminal");
            let d = legacy_numbered_name("Linux Disk", "ext4_1", 2);
            a.len() + b.len() + c.len() + d.len()
        },
        || {
            write_free_of_total_gb_into(&mut scratch, 48_000, 512_000);
            let a = scratch.len();
            write_image_detail_into(&mut scratch, 6_144, true, true, true, true);
            let b = scratch.len();
            let c = format_prefixed_str_stack("startup:", "terminal", &mut tag_buf)
                .unwrap()
                .len();
            write_numbered_volume_name_into(&mut scratch, "Linux Disk", "ext4_1", 2);
            a + b + c + scratch.len()
        },
    );

    // 3. app_views.rs: 6 KiB article char count + toolbar/prompt tags vs fast ASCII + static tags.
    let article = "CranOS offline ZIM article content with pure ASCII prose. ".repeat(104);
    let (_, base_av_allocs) = measure_allocs(|| {
        let n = black_box(article.as_str()).chars().count();
        let mut t = 0usize;
        for cmd in ["help", "sys", "smart"] {
            t += format!("terminal:{cmd}").len();
        }
        for i in 0..4usize {
            t += format!("chat:prompt:{i}").len();
        }
        n + t
    });
    let (_, opt_av_allocs) = measure_allocs(|| {
        let n = str_char_count_fast(black_box(article.as_str()));
        let mut t = 0usize;
        for cmd in ["help", "sys", "smart"] {
            t += app_views_terminal_action_tag(cmd).unwrap().len();
        }
        for i in 0..4usize {
            t += app_views_chat_prompt_tag(i).unwrap().len();
        }
        n + t
    });
    println!(
        "[alloc] app_views_article_and_tags: base={:?} -> opt={:?}",
        base_av_allocs, opt_av_allocs
    );
    assert_eq!(opt_av_allocs, (0, 0, 0));
    let _ = run_abab(
        "app_views_article_and_tags",
        3_000,
        || {
            let n = black_box(article.as_str()).chars().count();
            let mut t = 0usize;
            for cmd in ["help", "sys", "smart"] {
                t += format!("terminal:{cmd}").len();
            }
            for i in 0..4usize {
                t += format!("chat:prompt:{i}").len();
            }
            n + t
        },
        || {
            let n = str_char_count_fast(black_box(article.as_str()));
            let mut t = 0usize;
            for cmd in ["help", "sys", "smart"] {
                t += app_views_terminal_action_tag(cmd).unwrap().len();
            }
            for i in 0..4usize {
                t += app_views_chat_prompt_tag(i).unwrap().len();
            }
            n + t
        },
    );

    // 4. crandesk_app.rs: 60 Hz HUD/detail triple-bounce (String -> Rc<str> -> String) vs CachedString.
    let mut detail_cache = CachedString::with_capacity(64);
    let mut hud_cache = CachedString::with_capacity(96);
    let host = "workstation-01";
    let ip = [192u8, 168, 1, 42];
    let port = 9970u16;
    let (_, base_cd_allocs) = measure_allocs(|| {
        let d_raw = format!("{host} ({}.{}.{}.{}:{port})", ip[0], ip[1], ip[2], ip[3]);
        let h_raw = format!("{host} · 1920x1080 · 60 fps · 4 ms");
        let h_rc: Rc<str> = Rc::from(h_raw);
        let h_txt = String::from(&*h_rc);
        d_raw.len() + h_txt.len()
    });
    let warm_fp = || {
        let mut h = UiFingerprintHasher::new();
        h.write_str(host);
        h.write_bytes(&ip);
        h.write_u64(u64::from(port));
        h.write_u64(1920);
        h.write_u64(1080);
        h.write_u64(60);
        h.write_opt_u64(Some(4_000));
        h.finish()
    };
    let _ = detail_cache.get_or_write(warm_fp(), |out| {
        cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_detail_into(out, host, ip, port);
    });
    let _ = hud_cache.get_or_write(warm_fp(), |out| {
        cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_hud_line_into(
            out,
            host,
            1920,
            1080,
            60,
            Some(4_000),
        );
    });
    let (_, opt_cd_allocs) = measure_allocs(|| {
        let fp = warm_fp();
        let d = detail_cache.get_or_write(fp, |out| {
            cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_detail_into(
                out, host, ip, port,
            );
        });
        let h = hud_cache.get_or_write(fp, |out| {
            cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_hud_line_into(
                out,
                host,
                1920,
                1080,
                60,
                Some(4_000),
            );
        });
        d.len() + h.len()
    });
    println!(
        "[alloc] crandesk_60hz_hud_detail_cache: base={:?} -> opt={:?}",
        base_cd_allocs, opt_cd_allocs
    );
    assert_eq!(opt_cd_allocs, (0, 0, 0));
    let _ = run_abab(
        "crandesk_60hz_hud_detail_cache",
        3_000,
        || {
            let d_raw = format!("{host} ({}.{}.{}.{}:{port})", ip[0], ip[1], ip[2], ip[3]);
            let h_raw = format!("{host} · 1920x1080 · 60 fps · 4 ms");
            let h_rc: Rc<str> = Rc::from(h_raw);
            let h_txt = String::from(&*h_rc);
            d_raw.len() + h_txt.len()
        },
        || {
            let fp = warm_fp();
            let d = detail_cache.get_or_write(fp, |out| {
                cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_detail_into(
                    out, host, ip, port,
                );
            });
            let h = hud_cache.get_or_write(fp, |out| {
                cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_hud_line_into(
                    out,
                    host,
                    1920,
                    1080,
                    60,
                    Some(4_000),
                );
            });
            d.len() + h.len()
        },
    );
}
