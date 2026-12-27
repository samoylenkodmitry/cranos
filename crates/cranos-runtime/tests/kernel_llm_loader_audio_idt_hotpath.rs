use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::audio::{AudioConfig, gaps::Causes, spare_core::Counts};
use cranos_runtime::gpu_audio_session_hotpath::{
    AudioStatusView, AudioStreamView, write_audio_status_json_into,
};
use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    ExceptionBannerInput, FaultShortInput, format_exception_banner_stack, format_fault_short,
    write_fault_short_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::stored_guest_hash_buf_cap;
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::{
    WinSnapshotSha256, append_invalid_q8_len_err_into, append_local_time_source_text_into,
    append_vram_shortfall_err_into, vr_menu_json_buffer_cap,
};
use cranos_runtime::old_memory::{Kept, Question};
use cranos_runtime::sntp;
use cranos_runtime::time_zone::{ClockStyle, DateTime, Zone};
use cranos_runtime::win_snapshot::sha256_bytes;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static ALLOC_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = ALLOC_COUNT.try_with(|c| c.get());
    let _ = ALLOC_BYTES.try_with(|b| b.get());
    let _ = ALLOC_DEPTH.try_with(|d| d.get());
}

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let ptr = unsafe { System.alloc(layout) };
            if active && !ptr.is_null() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            if active && !out.is_null() && new_size > layout.size() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ =
                    ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size - layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    touch_tls();
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));
    let out = f();
    let count = ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let bytes = ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (count, bytes, out)
}

#[inline]
fn rot_hash(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc;
    for &b in bytes {
        h = h
            .rotate_left(7)
            .wrapping_add(u64::from(b).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA5A5_5A5A_1234_5678;
    }
    h
}

#[test]
fn bit_exact_parity_and_prefix_preservation() {
    // 1. nvgpu_llm error builders (non-clearing)
    let mut out = String::with_capacity(256);
    for len in [0usize, 1, 33, 35, 68001, usize::MAX] {
        let expected = format!("invalid Q8_0 byte length {len}");
        out.clear();
        out.push_str("PREFIX:");
        append_invalid_q8_len_err_into(len, &mut out);
        assert_eq!(out, format!("PREFIX:{expected}"));
    }

    for (need, free, reserve) in [
        (0u64, 0u64, 0u64),
        (2200, 1400, 512),
        (u64::MAX, 8192, 1024),
    ] {
        let expected =
            format!("model needs ~{need} MiB VRAM, only {free} MiB free (ui_reserve={reserve}MiB)");
        out.clear();
        out.push_str("VRAM:");
        append_vram_shortfall_err_into(need, free, reserve, &mut out);
        assert_eq!(out, format!("VRAM:{expected}"));
    }

    // 2. local_time::source_text parity across all clock styles, zones & answer states
    let sample_zones = [
        Zone::UTC,
        Zone::find("America/Los_Angeles").unwrap_or(Zone::UTC),
        Zone::find("Asia/Tokyo").unwrap_or(Zone::UTC),
        Zone::find("Asia/Kolkata").unwrap_or(Zone::UTC),
    ];
    let sample_unix = [
        0i64,
        1_766_500_000, // ~2025-12-23
        1_766_534_400, // midnight boundary
        1_766_577_600, // noon boundary
        1_766_599_140, // afternoon
    ];
    for on in [false, true] {
        for servers in [false, true] {
            for clock in [ClockStyle::Hours24, ClockStyle::Hours12] {
                for z in sample_zones {
                    for maybe_unix in [None].into_iter().chain(sample_unix.into_iter().map(Some)) {
                        let dt = maybe_unix.map(|u| DateTime::local(u, z));
                        let ref_at = dt.as_ref().map(|d| clock.time(d));
                        let expected = sntp::source_text(on, servers, ref_at.as_deref());
                        out.clear();
                        out.push_str("TIME:");
                        append_local_time_source_text_into(
                            on,
                            servers,
                            dt.as_ref(),
                            clock,
                            &mut out,
                        );
                        assert_eq!(out, format!("TIME:{expected}"));
                    }
                }
            }
        }
    }

    // 3. WinSnapshotSha256 streaming parity vs Vec-concatenated sha256_bytes
    let part_table = [0xAAu8; 512];
    let page_a = [0x11u8; 4096];
    let page_b = [0x22u8; 8192];
    let page_c = [0x33u8; 67];

    let mut concat = Vec::new();
    concat.extend_from_slice(&part_table);
    concat.extend_from_slice(&page_a);
    concat.extend_from_slice(&page_b);
    concat.extend_from_slice(&page_c);
    let expected_digest = sha256_bytes(&concat);

    let (allocs, bytes, got_digest) = measure_allocs(|| {
        let mut h = WinSnapshotSha256::new();
        h.update(&part_table);
        h.update(&page_a);
        h.update(&page_b);
        h.update(&page_c);
        h.finalize()
    });
    assert_eq!(got_digest, expected_digest);
    assert_eq!((allocs, bytes), (0, 0));

    // StoredGuest::hash layout parity: chunk digests + (index_le + page_digest)
    let fake_chunks: [[u8; 32]; 3] = [
        sha256_bytes(b"ram0"),
        sha256_bytes(b"ram1"),
        sha256_bytes(b"fb0"),
    ];
    let fake_disk_pages: [(usize, [u8; 32]); 2] =
        [(0, sha256_bytes(b"blk0")), (42, sha256_bytes(b"blk42"))];
    let mut ref_sums = Vec::with_capacity(stored_guest_hash_buf_cap(2, 1, 2));
    for c in &fake_chunks {
        ref_sums.extend_from_slice(c);
    }
    for (idx, digest) in &fake_disk_pages {
        ref_sums.extend_from_slice(&idx.to_le_bytes());
        ref_sums.extend_from_slice(digest);
    }
    let expected_guest = sha256_bytes(&ref_sums);

    let (g_allocs, g_bytes, got_guest) = measure_allocs(|| {
        let mut h = WinSnapshotSha256::new();
        for c in &fake_chunks {
            h.update(c);
        }
        for (idx, digest) in &fake_disk_pages {
            h.update(&idx.to_le_bytes());
            h.update(digest);
        }
        h.finalize()
    });
    assert_eq!(got_guest, expected_guest);
    assert_eq!((g_allocs, g_bytes), (0, 0));

    // 4. vr_menu_json_buffer_cap sizing invariants
    let base_cap = vr_menu_json_buffer_cap(false, 0, 0);
    assert_eq!(base_cap, 4096);
    assert!(vr_menu_json_buffer_cap(true, 0, 0) > base_cap);
    assert!(vr_menu_json_buffer_cap(false, 10, 5) > base_cap);

    // 5. Regression parity for idt / old_memory / audio runtime helpers used by those kernel modules
    let fault = FaultShortInput {
        vector_name: "#PF Page Fault",
        vector: 14,
        error_code: 0x06,
        rip: 0xFFFF_8000_0010_1234,
        cr2: 0x0000_0000_DEAD_BEEF,
        rax: 1,
        rdi: 2,
        rsi: 3,
    };
    let expected_fault = format_fault_short(&fault);
    out.clear();
    out.push_str("IDT:");
    write_fault_short_into(&fault, &mut out);
    assert_eq!(out, format!("IDT:{expected_fault}"));

    let mut stack_buf = [0u8; 320];
    let banner = format_exception_banner_stack(
        &ExceptionBannerInput {
            name: "#GP General Protection Fault",
            vector: 13,
            rip: 0x1234,
            error_code: 0,
            cr2: 0,
            rsp: 0x7000,
            rax: 0xA,
            rbx: 0xB,
            rcx: 0xC,
            rdx: 0xD,
        },
        &mut stack_buf,
    );
    assert!(banner.starts_with("CPU EXCEPTION: #GP General Protection Fault (VEC=13)"));

    let q = Question::about_all(vec![Kept {
        name: String::from("app_a"),
        label: Some(String::from("Browser")),
        has_password: true,
        has_files: true,
    }]);
    let mut title_buf = String::with_capacity(64);
    let mut text_buf = String::with_capacity(128);
    q.write_title_into(&mut title_buf);
    q.write_text_into(&mut text_buf);
    assert_eq!(title_buf, q.title());
    assert_eq!(text_buf, q.text());

    let audio_view = AudioStatusView {
        cfg: AudioConfig::default_const(),
        speakers_active: true,
        headset_active: false,
        hda_ready: true,
        hda_summary: "Realtek ALC293",
        headset_connected: false,
        mic_packets: 12,
        mic_buffered_bytes: 1920,
        out_peak_pct: 40,
        mic_peak_pct: 5,
        underruns: 0,
        causes: Causes::default(),
        spare: Counts::default(),
        now_us: 99_000,
        dropped_frames: 0,
        start_ahead: Some(4),
        output: "playing",
        output_disconnects: 0,
        output_restarts: 0,
        active_sources: 1,
        frames_mixed: 48_000,
        silence_frames_after_exit: 0,
        exit_flushes: 0,
        post_exit_silent: false,
    };
    let mut audio_json = String::with_capacity(1024);
    let stream_item = [AudioStreamView {
        kind: "native",
        id: 7,
        gain_pct: 100,
        muted: false,
        queued_frames: 8,
        underruns: 0,
        causes: Causes::default(),
        dropped_frames: 0,
    }];
    write_audio_status_json_into(
        &mut audio_json,
        &audio_view,
        std::iter::empty(),
        |_| ("native", 0),
        stream_item,
    );
    assert!(audio_json.contains("\"hda_summary\":\"Realtek ALC293\""));
}

#[test]
fn adversarial_probes_640_no_panics_and_parity() {
    let mut out = String::with_capacity(512);
    let mut stack_buf = [0u8; 320];
    let mut chunk_data = [0u8; 257];
    for (idx, b) in chunk_data.iter_mut().enumerate() {
        *b = (idx as u8).wrapping_mul(37).wrapping_add(11);
    }

    let mut probes = 0usize;
    for i in 0..640usize {
        out.clear();
        let bad_len = i.wrapping_mul(34).wrapping_add((i % 33).max(1));
        append_invalid_q8_len_err_into(bad_len, &mut out);
        assert!(out.starts_with("invalid Q8_0 byte length "));

        out.clear();
        append_vram_shortfall_err_into(
            (i as u64).saturating_mul(17),
            (i as u64) % 8192,
            512,
            &mut out,
        );
        assert!(out.contains(" MiB VRAM, only "));

        let unix = ((i as i64) - 320) * 1_000_003;
        let dt = DateTime::local(unix, Zone::UTC);
        let clock = if (i & 1) == 0 {
            ClockStyle::Hours24
        } else {
            ClockStyle::Hours12
        };
        let on = (i & 2) != 0;
        let servers = (i & 4) != 0;
        let has_dt = (i & 8) != 0;
        let ref_at = if has_dt { Some(clock.time(&dt)) } else { None };
        let expected = sntp::source_text(on, servers, ref_at.as_deref());
        out.clear();
        append_local_time_source_text_into(
            on,
            servers,
            if has_dt { Some(&dt) } else { None },
            clock,
            &mut out,
        );
        assert_eq!(out, expected);

        let split_a = i % chunk_data.len();
        let split_b = (split_a + (i * 13) % (chunk_data.len() - split_a + 1)).min(chunk_data.len());
        let mut h = WinSnapshotSha256::new();
        h.update(&chunk_data[..split_a]);
        h.update(&chunk_data[split_a..split_b]);
        h.update(&chunk_data[split_b..]);
        assert_eq!(h.finalize(), sha256_bytes(&chunk_data));

        let cap = vr_menu_json_buffer_cap((i & 1) == 0, i % 500, i % 200);
        assert!(cap >= 4096);

        let banner = format_exception_banner_stack(
            &ExceptionBannerInput {
                name: "#UD",
                vector: (i % 256) as u64,
                rip: i as u64,
                error_code: u64::MAX.wrapping_sub(i as u64),
                cr2: (i as u64).rotate_left(19),
                rsp: 0xDEAD,
                rax: i as u64,
                rbx: 0,
                rcx: 0,
                rdx: 0,
            },
            &mut stack_buf,
        );
        assert!(!banner.is_empty());

        probes += 1;
    }
    assert!(probes >= 640);
}

#[test]
fn zero_alloc_steady_state_canary_12000_ops() {
    let mut out = String::with_capacity(4096);
    let mut banner_buf = [0u8; 320];
    let block_a = [0x5Au8; 512];
    let block_b = [0xA5u8; 4096];
    let dt = DateTime::local(1_766_577_600, Zone::UTC);
    let fault = FaultShortInput {
        vector_name: "#GP General Protection Fault",
        vector: 13,
        error_code: 0,
        rip: 0xFFFF_8000_0000_1234,
        cr2: 0,
        rax: 1,
        rdi: 2,
        rsi: 3,
    };
    let banner_in = ExceptionBannerInput {
        name: "#GP General Protection Fault",
        vector: 13,
        rip: 0xFFFF_8000_0000_1234,
        error_code: 0,
        cr2: 0,
        rsp: 0x10_0000,
        rax: 1,
        rbx: 2,
        rcx: 3,
        rdx: 4,
    };

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000usize {
            out.clear();
            append_invalid_q8_len_err_into(i * 34 + 1, &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_vram_shortfall_err_into(2500 + i as u64, 1500, 512, &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_local_time_source_text_into(
                (i & 1) == 0,
                (i & 2) == 0,
                Some(&dt),
                ClockStyle::Hours24,
                &mut out,
            );
            acc = rot_hash(acc, out.as_bytes());

            let mut h = WinSnapshotSha256::new();
            h.update(&block_a);
            h.update(&block_b);
            h.update(&(i as u64).to_le_bytes());
            let d = h.finalize();
            acc = rot_hash(acc, &d);

            out.clear();
            write_fault_short_into(&fault, &mut out);
            acc = rot_hash(acc, out.as_bytes());

            let banner = format_exception_banner_stack(&banner_in, &mut banner_buf);
            acc = rot_hash(acc, banner.as_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state Stream 314 hot paths must allocate 0 bytes across 12,000 ops"
    );
}

trait PipeRes {
    fn pipe_res(self) -> (usize, u64);
}

impl PipeRes for (usize, usize, u64) {
    fn pipe_res(self) -> (usize, u64) {
        (self.0, self.2)
    }
}

#[test]
fn paired_abab_benchmarks_report_measured_gains() {
    fn run_abab<F1, F2>(name: &str, iters: usize, mut base: F1, mut opt: F2)
    where
        F1: FnMut() -> (usize, u64),
        F2: FnMut() -> (usize, u64),
    {
        let mut t_a = 0f64;
        let mut t_b = 0f64;
        let mut a_allocs = 0usize;
        let mut b_allocs = 0usize;
        let mut hash_a = 0u64;
        let mut hash_b = 0u64;
        for round in 0..2 {
            let t0 = Instant::now();
            let (ac, ha) = base();
            t_a += t0.elapsed().as_secs_f64();
            if round == 0 {
                a_allocs = ac;
                hash_a = ha;
            }
            let t1 = Instant::now();
            let (bc, hb) = opt();
            t_b += t1.elapsed().as_secs_f64();
            if round == 0 {
                b_allocs = bc;
                hash_b = hb;
            }
            assert_eq!(ha, hb, "checksum mismatch on {name}");
            assert_ne!(ha, 0);
        }
        assert_eq!(hash_a, hash_b);
        let ns_a = (t_a * 1e9) / ((iters * 2) as f64);
        let ns_b = (t_b * 1e9) / ((iters * 2) as f64);
        let speedup = ns_a / ns_b.max(1e-9);
        println!(
            "[ABAB] {name:<32} before={ns_a:8.1}ns ({a_allocs:>7} allocs) -> after={ns_b:7.1}ns ({b_allocs:>5} allocs) | {speedup:5.2}x"
        );
    }

    let mut scratch = String::with_capacity(512);

    // 1. nvgpu_llm Q8_0 validation error format
    let iters_q8 = if cfg!(debug_assertions) {
        256usize
    } else {
        100_000usize
    };
    run_abab(
        "nvgpu_llm_q8_len_err",
        iters_q8,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_q8 {
                    let s = format!("invalid Q8_0 byte length {}", black_box(i * 34 + 3));
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_q8 {
                    scratch.clear();
                    append_invalid_q8_len_err_into(black_box(i * 34 + 3), &mut scratch);
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 2. nvgpu_llm VRAM shortfall error format
    let iters_vram = if cfg!(debug_assertions) {
        256usize
    } else {
        100_000usize
    };
    run_abab(
        "nvgpu_llm_vram_shortfall",
        iters_vram,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_vram as u64 {
                    let need = black_box(3200 + (i & 255));
                    let free = black_box(1800 + (i & 63));
                    let reserve = black_box(512u64);
                    let s = format!(
                        "model needs ~{need} MiB VRAM, only {free} MiB free (ui_reserve={reserve}MiB)"
                    );
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_vram as u64 {
                    let need = black_box(3200 + (i & 255));
                    let free = black_box(1800 + (i & 63));
                    let reserve = black_box(512u64);
                    scratch.clear();
                    append_vram_shortfall_err_into(need, free, reserve, &mut scratch);
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 3. local_time::source_text (eliminates intermediate clock.time String + core::fmt)
    let iters_time = if cfg!(debug_assertions) {
        256usize
    } else {
        100_000usize
    };
    let dt = DateTime::local(1_766_577_600, Zone::UTC);
    run_abab(
        "local_time_source_text",
        iters_time,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_time {
                    let style = if (i & 1) == 0 {
                        ClockStyle::Hours24
                    } else {
                        ClockStyle::Hours12
                    };
                    let at = style.time(black_box(&dt));
                    let s = sntp::source_text((i & 2) == 0, true, Some(&at));
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_time {
                    let style = if (i & 1) == 0 {
                        ClockStyle::Hours24
                    } else {
                        ClockStyle::Hours12
                    };
                    scratch.clear();
                    append_local_time_source_text_into(
                        (i & 2) == 0,
                        true,
                        Some(black_box(&dt)),
                        style,
                        &mut scratch,
                    );
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 4. stored::disk_stamp streaming SHA-256 vs Vec-concatenated 32 KiB buffer
    let iters_stamp = if cfg!(debug_assertions) {
        32usize
    } else {
        4_000usize
    };
    let table = [0x3Cu8; 512];
    let ntfs_pages = [[0x5Au8; 8192]; 4];
    run_abab(
        "stored_disk_stamp_sha256",
        iters_stamp,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_stamp {
                    let tag = [(i & 0xFF) as u8];
                    let mut sums = Vec::with_capacity(512 + ntfs_pages.len() * 8192 + 1);
                    sums.extend_from_slice(black_box(&table));
                    for p in &ntfs_pages {
                        sums.extend_from_slice(black_box(p));
                    }
                    sums.extend_from_slice(black_box(&tag));
                    let sum = sha256_bytes(&sums);
                    acc = rot_hash(acc, &sum);
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_stamp {
                    let tag = [(i & 0xFF) as u8];
                    let mut h = WinSnapshotSha256::new();
                    h.update(black_box(&table));
                    for p in &ntfs_pages {
                        h.update(black_box(p));
                    }
                    h.update(black_box(&tag));
                    let sum = h.finalize();
                    acc = rot_hash(acc, &sum);
                }
                acc
            })
            .pipe_res()
        },
    );

    // 5. stored::StoredGuest::hash streaming SHA-256 vs Vec-concatenated ~32 KiB buffer
    let iters_hash = if cfg!(debug_assertions) {
        64usize
    } else {
        10_000usize
    };
    let chunk_digests = vec![sha256_bytes(b"guest-2m-chunk"); 512];
    let disk_digests: Vec<(usize, [u8; 32])> = (0..256)
        .map(|idx| (idx, sha256_bytes(b"disk-4k")))
        .collect();
    run_abab(
        "stored_guest_hash_stream",
        iters_hash,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_hash {
                    let mut sums = Vec::with_capacity(stored_guest_hash_buf_cap(500, 12, 256));
                    for (ci, d) in black_box(&chunk_digests).iter().enumerate() {
                        if ci == 0 {
                            let mut first = *d;
                            first[0] = (i & 0xFF) as u8;
                            sums.extend_from_slice(&first);
                        } else {
                            sums.extend_from_slice(d);
                        }
                    }
                    for (idx, d) in black_box(&disk_digests) {
                        sums.extend_from_slice(&idx.to_le_bytes());
                        sums.extend_from_slice(d);
                    }
                    let sum = sha256_bytes(&sums);
                    acc = rot_hash(acc, &sum);
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_hash {
                    let mut h = WinSnapshotSha256::new();
                    for (ci, d) in black_box(&chunk_digests).iter().enumerate() {
                        if ci == 0 {
                            let mut first = *d;
                            first[0] = (i & 0xFF) as u8;
                            h.update(&first);
                        } else {
                            h.update(d);
                        }
                    }
                    for (idx, d) in black_box(&disk_digests) {
                        h.update(&idx.to_le_bytes());
                        h.update(d);
                    }
                    let sum = h.finalize();
                    acc = rot_hash(acc, &sum);
                }
                acc
            })
            .pipe_res()
        },
    );
}
