use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    AX200_CSR_INT_ALIVE, AX200_CSR_INT_FH_RX, AX200_CSR_INT_FH_TX, AX200_CSR_INT_HW_ERR,
    AX200_CSR_INT_RF_KILL, AX200_CSR_INT_RX_PERIODIC, AX200_CSR_INT_SW_ERR, AX200_CSR_INT_SW_RX,
    AX200_CSR_INT_WAKEUP, AX200_FH_RSCSR_FRAME_INVALID, AX200_RX_MPDU_CRC_OK,
    AX200_RX_MPDU_DEC_DONE, AX200_RX_MPDU_MFLG2_AMSDU, AX200_RX_MPDU_MFLG2_PAD,
    AX200_RX_MPDU_MIC_OK, AX200_RX_MPDU_OVERRUN_OK, AX200_RX_MPDU_SEC_CCM_ENC, BgraFrameSummary,
    ESP_PATH_STACK_CAP, EncodeScoreSummary, GspAutostartStatusView, HwWatchdogStateSnapshot,
    HwWatchdogStatusView, NVME_BG_MAX_CHUNK_BYTES, NVME_BG_PAGE_BYTES, SmpSelftestView,
    SmpWakesView, TlsCheckView, WgpuDemoProbeView, ax200_tx_cmd_offld_mh_size,
    decode_ax200_csr_int, decode_ax200_fh_rscsr_len, decode_ax200_rx_mpdu_status,
    decode_tristate_flag, encode_tristate_flag, fill_synthetic_nvenc_frame_bgrx8,
    format_esp_path_stack, nvme_admin_get_log_cdw10, nvme_io_is_slow, project_hw_watchdog_status,
    project_hw_watchdog_status_with_kind, should_rearm_watchdog_after_s3, summarize_bgra_frame,
    summarize_encode_durations_ns, validate_nvme_admin_log_len, validate_nvme_page_transfer,
    write_ax200_csr_int_json_into, write_esp_path_into, write_gsp_autostart_status_json_into,
    write_hw_watchdog_status_json_into, write_smp_selftest_json_into, write_tls_check_json_into,
    write_vr_bench_err_into, write_wgpu_demo_probe_json_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                REALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ============================================================================
// Verbatim Legacy Baselines for Bit-Exact Parity & Paired ABAB Benchmarks
// ============================================================================

fn legacy_fill_synthetic_frame(buf: &mut [u8], w: usize, h: usize) {
    let row_bytes = w * 4;
    for y in 0..h {
        let row_off = y * row_bytes;
        let gy = (y & 0xFF) as u8;
        for x in 0..w {
            let px = row_off + x * 4;
            let gx = (x & 0xFF) as u8;
            let checker = if ((x >> 4) ^ (y >> 4)) & 1 == 0 {
                40u8
            } else {
                190u8
            };
            buf[px] = gx.wrapping_add(checker);
            buf[px + 1] = gy.wrapping_add(checker >> 1);
            buf[px + 2] = (gx ^ gy).wrapping_add(32);
            buf[px + 3] = 255;
        }
    }
}

fn legacy_summarize_encode_durations_ns(
    durations_ns: &[u64],
    total_bytes: u64,
) -> EncodeScoreSummary {
    let count = durations_ns.len().max(1);
    let sum_ns: u64 = durations_ns.iter().copied().sum();
    let mean_ms = (sum_ns as f64) / (count as f64) / 1_000_000.0;
    let mut sorted = durations_ns.to_vec();
    sorted.sort_unstable();
    let p95_idx = ((sorted.len() * 95) / 100).min(sorted.len().saturating_sub(1));
    let p95_ms = (sorted.get(p95_idx).copied().unwrap_or(1_000_000) as f64) / 1_000_000.0;
    let max_fps = if mean_ms > 0.05 {
        1000.0 / mean_ms
    } else {
        1000.0
    };
    let avg_kb = (total_bytes as f64) / (count as f64) / 1024.0;
    EncodeScoreSummary {
        mean_ms,
        p95_ms,
        max_fps,
        avg_kb,
    }
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn legacy_summarize_bgra_frame(bgra: &[u8], w: u32, h: u32) -> BgraFrameSummary {
    let mut non_zero_px = 0u64;
    for chunk in bgra.chunks_exact(4) {
        if chunk[0] != 0 || chunk[1] != 0 || chunk[2] != 0 || chunk[3] != 0 {
            non_zero_px += 1;
        }
    }
    let corner_s = bgra.get(0..4).unwrap_or(&[0; 4]);
    let center_off = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
    let center_s = bgra.get(center_off..center_off + 4).unwrap_or(&[0; 4]);
    BgraFrameSummary {
        non_zero_px,
        corner: [corner_s[0], corner_s[1], corner_s[2], corner_s[3]],
        center: [center_s[0], center_s[1], center_s[2], center_s[3]],
    }
}

fn legacy_wgpu_demo_probe_json(view: &WgpuDemoProbeView<'_>, misses: &[String]) -> String {
    let misses_json = misses
        .iter()
        .map(|m| format!("\"{}\"", m.replace('"', "'")))
        .collect::<Vec<_>>()
        .join(",");
    let err_esc = view.render_err.replace('\\', "\\\\").replace('"', "'");
    format!(
        "{{\"ok\":{},\"hw_0xc597\":{},\"tab\":\"{}\",\"size\":\"{}x{}\",\"drew_frames\":{},\"flips\":{},\"present_gop\":{},\"present_us\":{},\"present_seq\":{},\"skipped_busy\":{},\"elapsed_ms\":{},\"pack_entries\":{},\"pack_source\":\"{}\",\"shaders\":{},\"naga_shaders\":{},\"pipelines\":{},\"render_passes\":{},\"draws\":{},\"pack_hits\":{},\"pack_misses\":{},\"misses\":[{}],\"non_zero_px\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\",\"err\":\"{}\"}}\n",
        view.ok,
        view.hw,
        view.tab_slug.unwrap_or("default").replace('"', ""),
        view.w,
        view.h,
        view.drew_frames,
        view.flips,
        view.present_gop,
        view.present_us,
        view.present_seq,
        view.skipped_busy,
        view.elapsed_ms,
        view.pack_entries,
        view.pack_source,
        view.shaders,
        view.naga_shaders,
        view.pipelines,
        view.render_passes,
        view.draws,
        view.pack_hits,
        view.pack_misses,
        misses_json,
        view.frame.non_zero_px,
        view.frame.corner[0],
        view.frame.corner[1],
        view.frame.corner[2],
        view.frame.corner[3],
        view.frame.center[0],
        view.frame.center[1],
        view.frame.center[2],
        view.frame.center[3],
        view.fnv1a64,
        err_esc,
    )
}

fn legacy_tls_check_json(view: &TlsCheckView) -> String {
    format!(
        "{{\"ok\":{},\"fs_base\":\"{:#x}\",\"self_ptr\":\"{:#x}\",\"scratch_addr\":\"{:#x}\",\"scratch_val\":\"{:#x}\",\"tdata_ok\":{},\"tbss_ok\":{},\"pt_tls_filesz\":{},\"pt_tls_memsz\":{},\"pt_tls_align\":{},\"tcb_offset\":{},\"active_futex_waiters\":{}}}\n",
        view.ok,
        view.fs_base,
        view.self_ptr,
        view.scratch_addr,
        view.scratch_val,
        view.tdata_ok,
        view.tbss_ok,
        view.pt_tls_filesz,
        view.pt_tls_memsz,
        view.pt_tls_align,
        view.tcb_offset,
        view.active_futex_waiters,
    )
}

fn legacy_smp_selftest_json(view: &SmpSelftestView<'_>) -> String {
    format!(
        "{{\"ok\":{},\"physical_cores\":{},\"ran_cores\":{},\"distinct_fs\":{},\"distinct_tls\":{},\"tls_errors\":{},\"std_mutex_sum\":{},\"spin_mutex_sum\":{},\"expected_mutex\":{},\"rw_sum\":{},\"expected_rw\":{},\"once_inits\":{},\"arc_sum\":{},\"arc_strong\":{},\"cond_timeout_ok\":{},\"cond_cancel_ok\":{},\"cond_publish_ok\":{},\"futex_unchanged_ok\":{},\"futex_wake_ret\":{},\"recovery_ownership_ok\":{},\"ap_msr_ok\":{},\"fault_tls_ok\":{},\"svm_tested\":{},\"svm_tls_ok\":{},\"svm_note\":\"{}\",\"wakes\":{{\"ok\":{},\"by_interrupt\":{},\"asleep\":{},\"jobs\":{},\"short_jobs\":{},\"longest_us\":{},\"device\":{},\"spare\":{},\"timer_us\":{}}},\"active_futex_waiters\":{}}}\n",
        view.ok,
        view.physical_cores,
        view.ran_cores,
        view.distinct_fs,
        view.distinct_tls,
        view.tls_errors,
        view.std_mutex_sum,
        view.spin_mutex_sum,
        view.expected_mutex,
        view.rw_sum,
        view.expected_rw,
        view.once_inits,
        view.arc_sum,
        view.arc_strong,
        view.cond_timeout_ok,
        view.cond_cancel_ok,
        view.cond_publish_ok,
        view.futex_unchanged_ok,
        view.futex_wake_ret,
        view.recovery_ownership_ok,
        view.ap_msr_ok,
        view.fault_tls_ok,
        view.svm_tested,
        view.svm_tls_ok,
        view.svm_note.replace('"', "'"),
        view.wakes.ok,
        view.wakes.by_interrupt,
        view.wakes.asleep,
        view.wakes.jobs,
        view.wakes.short_jobs,
        view.wakes.longest_us,
        view.wakes.device,
        view.wakes.spare,
        view.wakes.timer_us,
        view.active_futex_waiters,
    )
}

fn legacy_hw_watchdog_status_json(status: &HwWatchdogStatusView) -> String {
    let bdf_json = match status.bdf {
        Some((bus, dev, func)) => format!("\"{bus:02x}:{dev:02x}.{func}\""),
        None => String::from("null"),
    };
    format!(
        "{{\"kind\":\"{}\",\"bdf\":{},\"armed\":{},\"fired_prev\":{},\"hw_timeout_secs\":{},\"active_timeout_secs\":{},\"explicit_timeout_secs\":{},\"trial_timeout_secs\":{},\"pets\":{}}}",
        status.kind,
        bdf_json,
        status.armed,
        status.fired_prev,
        status.hw_timeout_secs,
        status.active_timeout_secs,
        status.explicit_timeout_secs,
        status.trial_timeout_secs,
        status.pets,
    )
}

fn legacy_ax200_csr_int_json(csr_int: u32) -> String {
    let s = decode_ax200_csr_int(csr_int);
    format!(
        "{{\"raw\":\"{:#x}\",\"fh_rx\":{},\"sw_rx\":{},\"rx_periodic\":{},\"fh_tx\":{},\"hw_err\":{},\"sw_err\":{},\"rf_kill\":{},\"wakeup\":{},\"alive\":{},\"fatal\":{},\"unknown\":\"{:#x}\"}}",
        s.raw,
        s.fh_rx,
        s.sw_rx,
        s.rx_periodic,
        s.fh_tx,
        s.hw_err,
        s.sw_err,
        s.rf_kill,
        s.wakeup,
        s.alive,
        s.has_fatal_err(),
        s.unknown_bits,
    )
}

// ============================================================================
// 1. Bit-Exact Parity Tests Across All 8 Kernel Modules
// ============================================================================

#[test]
fn vr_bench_synthetic_frame_score_and_errors_bit_exact() {
    let dims = [
        (1, 1),
        (15, 17),
        (16, 16),
        (17, 33),
        (31, 19),
        (255, 257),
        (256, 256),
        (257, 257),
        (300, 520),
        (2368, 1232),
    ];
    for (w, h) in dims {
        let len = w * h * 4;
        let mut legacy = vec![0xA5u8; len];
        let mut fast = vec![0xA5u8; len];
        legacy_fill_synthetic_frame(&mut legacy, w, h);
        let written = fill_synthetic_nvenc_frame_bgrx8(&mut fast, w, h);
        assert_eq!(written, len);
        assert_eq!(fast, legacy, "frame mismatch at {w}x{h}");
    }

    let sample_sets: [&[u64]; 5] = [
        &[],
        &[4_250_000],
        &[
            3_100_000, 2_900_000, 4_750_000, 3_050_000, 3_200_000, 2_980_000, 3_410_000, 5_100_000,
            3_010_000, 3_150_000,
        ],
        &[20_000; 32],
        &[1_234_567; 48],
    ];
    for (idx, samples) in sample_sets.iter().enumerate() {
        let total_bytes = (idx as u64 + 1) * 192_384;
        let legacy = legacy_summarize_encode_durations_ns(samples, total_bytes);
        let fast = summarize_encode_durations_ns(samples, total_bytes);
        assert_eq!(fast.mean_ms.to_bits(), legacy.mean_ms.to_bits());
        assert_eq!(fast.p95_ms.to_bits(), legacy.p95_ms.to_bits());
        assert_eq!(fast.max_fps.to_bits(), legacy.max_fps.to_bits());
        assert_eq!(fast.avg_kb.to_bits(), legacy.avg_kb.to_bits());
    }

    let mut err_buf = String::new();
    write_vr_bench_err_into(
        &mut err_buf,
        "NVENC init failed for ",
        Some("hevc_high_8"),
        "timeout",
    );
    assert_eq!(err_buf, "NVENC init failed for hevc_high_8: timeout");
    write_vr_bench_err_into(
        &mut err_buf,
        "NVENC benchmark submit failed: ",
        None,
        "busy",
    );
    assert_eq!(err_buf, "NVENC benchmark submit failed: busy");
}

#[test]
fn demo_host_bgra_summary_and_probe_json_bit_exact() {
    let mut bgra = vec![0u8; 128 * 96 * 4];
    bgra[0..4].copy_from_slice(&[12, 34, 56, 255]);
    let center_off = ((96 / 2) * 128 + (128 / 2)) * 4;
    bgra[center_off..center_off + 4].copy_from_slice(&[99, 88, 77, 255]);
    bgra[center_off + 40..center_off + 44].copy_from_slice(&[0, 0, 1, 0]);

    assert_eq!(
        summarize_bgra_frame(&bgra, 128, 96),
        legacy_summarize_bgra_frame(&bgra, 128, 96)
    );
    assert_eq!(
        summarize_bgra_frame(&[], 128, 96),
        legacy_summarize_bgra_frame(&[], 128, 96)
    );
    assert_eq!(
        summarize_bgra_frame(&[1, 2, 3, 4, 5], 1, 1),
        legacy_summarize_bgra_frame(&[1, 2, 3, 4, 5], 1, 1)
    );

    let frame = summarize_bgra_frame(&bgra, 128, 96);
    let cases = [
        (None, vec![], "", 0u64, true),
        (
            Some("liquid\"tab"),
            vec![
                String::from("shader_a"),
                String::from("bad\"quote\"shader"),
                String::from("plain"),
            ],
            "path\\to\\shader \"failed\"",
            0x0123_4567_89ab_cdefu64,
            false,
        ),
        (
            Some("shaders"),
            vec![String::from("only_one")],
            "\\\\double\\\\\"quote\"",
            u64::MAX,
            true,
        ),
    ];

    let mut out = String::new();
    for (tab_slug, misses, render_err, hash, ok) in cases {
        let view = WgpuDemoProbeView {
            ok,
            hw: true,
            tab_slug,
            w: 128,
            h: 96,
            drew_frames: 2,
            flips: 5,
            present_gop: false,
            present_us: 412,
            present_seq: 9,
            skipped_busy: false,
            elapsed_ms: 14,
            pack_entries: 42,
            pack_source: "esp_crnp",
            shaders: 6,
            naga_shaders: 1,
            pipelines: 4,
            render_passes: 2,
            draws: 18,
            pack_hits: 5,
            pack_misses: misses.len() as u64,
            frame,
            fnv1a64: hash,
            render_err,
        };
        let expected = legacy_wgpu_demo_probe_json(&view, &misses);
        write_wgpu_demo_probe_json_into(&mut out, &view, &misses);
        assert_eq!(out, expected);
    }
}

#[test]
fn smp_selftest_tls_and_full_json_bit_exact() {
    let tls_cases = [
        TlsCheckView {
            ok: false,
            fs_base: 0,
            self_ptr: 0,
            scratch_addr: 0,
            scratch_val: 0,
            tdata_ok: false,
            tbss_ok: true,
            pt_tls_filesz: 0,
            pt_tls_memsz: 0,
            pt_tls_align: 8,
            tcb_offset: 64,
            active_futex_waiters: 0,
        },
        TlsCheckView {
            ok: true,
            fs_base: 0xffff_8800_1234_5000,
            self_ptr: 0xffff_8800_1234_5000,
            scratch_addr: 0xffff_8800_1234_4fe0,
            scratch_val: 0xb5b5_1234_5678_9abc,
            tdata_ok: true,
            tbss_ok: true,
            pt_tls_filesz: 128,
            pt_tls_memsz: 512,
            pt_tls_align: 64,
            tcb_offset: 576,
            active_futex_waiters: 3,
        },
    ];
    let mut out = String::new();
    for view in &tls_cases {
        write_tls_check_json_into(&mut out, view);
        assert_eq!(out, legacy_tls_check_json(view));
    }

    let selftest_notes = ["ok", "svm_unavailable", "vmrun \"err\" #GP"];
    for note in selftest_notes {
        let view = SmpSelftestView {
            ok: note == "ok",
            physical_cores: 16,
            ran_cores: 14,
            distinct_fs: true,
            distinct_tls: true,
            tls_errors: 0,
            std_mutex_sum: 5_600,
            spin_mutex_sum: 5_600,
            expected_mutex: 5_600,
            rw_sum: 1_400,
            expected_rw: 1_400,
            once_inits: 1,
            arc_sum: 2_800,
            arc_strong: 1,
            cond_timeout_ok: true,
            cond_cancel_ok: true,
            cond_publish_ok: true,
            futex_unchanged_ok: true,
            futex_wake_ret: 1,
            recovery_ownership_ok: true,
            ap_msr_ok: true,
            fault_tls_ok: true,
            svm_tested: note != "svm_unavailable",
            svm_tls_ok: note != "vmrun \"err\" #GP",
            svm_note: note,
            wakes: SmpWakesView {
                ok: true,
                by_interrupt: true,
                asleep: 13,
                jobs: 128,
                short_jobs: 0,
                longest_us: 342,
                device: 13,
                spare: 13,
                timer_us: 2_018,
            },
            active_futex_waiters: 0,
        };
        write_smp_selftest_json_into(&mut out, &view);
        assert_eq!(out, legacy_smp_selftest_json(&view));
    }
}

#[test]
fn memory_check_wifi_gsp_nvme_watchdog_bit_exact() {
    // memory_check ESP paths
    let mut out = String::new();
    for name in ["CRANMEM.DAT", "CRANMEMU.DAT", "EFI/cranos/GSP.TRY", ""] {
        let stack = format_esp_path_stack(name).expect("fits stack");
        assert_eq!(stack.as_str(), format!("/esp/{name}"));
        assert_eq!(stack.len(), 5 + name.len());
        assert!(!stack.is_empty());
        write_esp_path_into(&mut out, name);
        assert_eq!(out, stack.as_str());
    }
    let exact_91 = "a".repeat(ESP_PATH_STACK_CAP - 5);
    assert_eq!(
        format_esp_path_stack(&exact_91).map(|p| p.len()),
        Some(ESP_PATH_STACK_CAP)
    );
    let over_92 = "b".repeat(ESP_PATH_STACK_CAP - 4);
    assert!(format_esp_path_stack(&over_92).is_none());
    write_esp_path_into(&mut out, &over_92);
    assert_eq!(out, format!("/esp/{over_92}"));

    // wifi/regs bitfield codecs
    for w in 0u16..=256 {
        assert_eq!(ax200_tx_cmd_offld_mh_size(w), (w & 0x1F) << 8);
    }
    assert_eq!(ax200_tx_cmd_offld_mh_size(u16::MAX), 0x1F00);

    let csr_samples = [
        0u32,
        AX200_CSR_INT_FH_RX | AX200_CSR_INT_ALIVE,
        AX200_CSR_INT_HW_ERR | AX200_CSR_INT_SW_ERR | 0x0000_0040,
        AX200_CSR_INT_SW_RX
            | AX200_CSR_INT_RX_PERIODIC
            | AX200_CSR_INT_FH_TX
            | AX200_CSR_INT_RF_KILL
            | AX200_CSR_INT_WAKEUP,
        u32::MAX,
    ];
    for csr in csr_samples {
        let s = decode_ax200_csr_int(csr);
        assert_eq!(s.has_fatal_err(), s.hw_err || s.sw_err);
        assert_eq!(s.has_rx_work(), s.fh_rx || s.sw_rx || s.rx_periodic);
        write_ax200_csr_int_json_into(&mut out, csr);
        assert_eq!(out, legacy_ax200_csr_int_json(csr));
    }

    let plain_ok = decode_ax200_rx_mpdu_status(
        AX200_RX_MPDU_CRC_OK | AX200_RX_MPDU_OVERRUN_OK,
        AX200_RX_MPDU_MFLG2_PAD,
        0,
    );
    assert!(plain_ok.is_valid_frame());
    assert!(plain_ok.padded);
    assert!(!plain_ok.is_amsdu);

    let ccmp_ok = decode_ax200_rx_mpdu_status(
        AX200_RX_MPDU_CRC_OK
            | AX200_RX_MPDU_OVERRUN_OK
            | AX200_RX_MPDU_SEC_CCM_ENC
            | AX200_RX_MPDU_DEC_DONE
            | AX200_RX_MPDU_MIC_OK,
        AX200_RX_MPDU_MFLG2_AMSDU,
        0x85,
    );
    assert!(ccmp_ok.is_valid_frame());
    assert!(ccmp_ok.ccmp_encrypted);
    assert!(ccmp_ok.is_amsdu);
    assert_eq!(ccmp_ok.amsdu_subframe_idx, 5);

    let ccmp_bad_mic = decode_ax200_rx_mpdu_status(
        AX200_RX_MPDU_CRC_OK
            | AX200_RX_MPDU_OVERRUN_OK
            | AX200_RX_MPDU_SEC_CCM_ENC
            | AX200_RX_MPDU_DEC_DONE,
        0,
        0,
    );
    assert!(!ccmp_bad_mic.is_valid_frame());

    assert_eq!(
        decode_ax200_fh_rscsr_len(AX200_FH_RSCSR_FRAME_INVALID),
        None
    );
    assert_eq!(decode_ax200_fh_rscsr_len(0), None);
    assert_eq!(decode_ax200_fh_rscsr_len(0x8000_05DC), Some(0x05DC));

    // gsp_autostart tri-state codec & JSON
    for raw in 0u8..=255 {
        let expected = match raw {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        };
        assert_eq!(decode_tristate_flag(raw), expected);
    }
    assert_eq!(
        decode_tristate_flag(encode_tristate_flag(false)),
        Some(false)
    );
    assert_eq!(decode_tristate_flag(encode_tristate_flag(true)), Some(true));
    write_gsp_autostart_status_json_into(
        &mut out,
        &GspAutostartStatusView {
            phase: "ready\"ok",
            image_available: Some(true),
            ivrs_available: None,
            crash_mark_present: false,
        },
    );
    assert_eq!(
        out,
        "{\"phase\":\"ready'ok\",\"image_available\":true,\"ivrs_available\":null,\"crash_mark_present\":false}"
    );

    // nvme/background validation & CDW10
    assert_eq!(validate_nvme_admin_log_len(512, NVME_BG_PAGE_BYTES), Ok(()));
    assert_eq!(
        nvme_admin_get_log_cdw10(0x02, 512, NVME_BG_PAGE_BYTES),
        Some((((512 / 4 - 1) as u32) << 16) | 0x02)
    );
    assert!(validate_nvme_admin_log_len(0, NVME_BG_PAGE_BYTES).is_err());
    assert!(validate_nvme_admin_log_len(514, NVME_BG_PAGE_BYTES).is_err());
    assert!(validate_nvme_admin_log_len(NVME_BG_PAGE_BYTES + 4, NVME_BG_PAGE_BYTES).is_err());

    assert_eq!(
        validate_nvme_page_transfer(512, 0, 4096, 256 * 1024),
        Ok(NVME_BG_MAX_CHUNK_BYTES)
    );
    assert_eq!(
        validate_nvme_page_transfer(4096, 8192, 16384, 12 * 1024 + 512),
        Ok(12 * 1024)
    );
    assert_eq!(
        validate_nvme_page_transfer(1024, 0, 4096, 65536),
        Err("invalid NVMe page range")
    );
    assert_eq!(
        validate_nvme_page_transfer(512, 0, 4096, 2048),
        Err("invalid NVMe transfer limit")
    );
    assert!(nvme_io_is_slow(1_000, 500_001_000, 500_000_000));
    assert!(!nvme_io_is_slow(500_001_000, 1_000, 500_000_000));

    // hw_watchdog projection, S3 re-arm, JSON
    let with_dev = project_hw_watchdog_status(&HwWatchdogStateSnapshot {
        bdf: Some((0x00, 0x1f, 0)),
        armed: true,
        fired_prev: false,
        hw_timeout_secs: 90,
        active_timeout_secs: 90,
        explicit_timeout_secs: 90,
        trial_timeout_secs: 60,
        pets: 42,
    });
    assert_eq!(with_dev.kind, "i6300esb");
    write_hw_watchdog_status_json_into(&mut out, &with_dev);
    assert_eq!(out, legacy_hw_watchdog_status_json(&with_dev));

    let without_dev = project_hw_watchdog_status(&HwWatchdogStateSnapshot {
        bdf: None,
        armed: true,
        fired_prev: true,
        hw_timeout_secs: 90,
        active_timeout_secs: 60,
        explicit_timeout_secs: 0,
        trial_timeout_secs: 60,
        pets: 99,
    });
    assert_eq!(without_dev.kind, "none");
    assert!(!without_dev.armed);
    assert!(!without_dev.fired_prev);
    assert_eq!(without_dev.hw_timeout_secs, 0);
    assert_eq!(without_dev.pets, 0);
    assert_eq!(without_dev.active_timeout_secs, 60);
    write_hw_watchdog_status_json_into(&mut out, &without_dev);
    assert_eq!(out, legacy_hw_watchdog_status_json(&without_dev));

    let wdat_mmio = project_hw_watchdog_status_with_kind(
        Some("acpi-wdat"),
        &HwWatchdogStateSnapshot {
            bdf: None,
            armed: true,
            fired_prev: true,
            hw_timeout_secs: 120,
            active_timeout_secs: 120,
            explicit_timeout_secs: 0,
            trial_timeout_secs: 120,
            pets: 7,
        },
    );
    assert_eq!(wdat_mmio.kind, "acpi-wdat");
    assert_eq!(wdat_mmio.bdf, None);
    assert!(wdat_mmio.armed);
    assert!(wdat_mmio.fired_prev);
    assert_eq!(wdat_mmio.hw_timeout_secs, 120);
    assert_eq!(wdat_mmio.pets, 7);
    write_hw_watchdog_status_json_into(&mut out, &wdat_mmio);
    assert_eq!(out, legacy_hw_watchdog_status_json(&wdat_mmio));
    assert!(out.contains("\"kind\":\"acpi-wdat\",\"bdf\":null,\"armed\":true,\"fired_prev\":true"));

    assert!(should_rearm_watchdog_after_s3(true, false, 60));
    assert!(should_rearm_watchdog_after_s3(false, true, 1));
    assert!(!should_rearm_watchdog_after_s3(true, true, 0));
    assert!(!should_rearm_watchdog_after_s3(false, false, 60));
}

// ============================================================================
// 2. Parallel-Safe Steady-State (0, 0, 0) Allocation Canary (10,000 Cycles)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    let mut frame_buf = vec![0u8; 64 * 32 * 4];
    let durations = [
        3_100_000u64,
        2_950_000,
        4_200_000,
        3_050_000,
        3_150_000,
        2_980_000,
        3_410_000,
        4_800_000,
        3_010_000,
        3_120_000,
    ];
    let misses = ["shader_blur", "shader_glass\"v2"];
    let mut json_buf = String::with_capacity(2048);
    let mut err_buf = String::with_capacity(256);
    let mut path_buf = String::with_capacity(128);

    // Pre-warm once outside measurement.
    let _ = fill_synthetic_nvenc_frame_bgrx8(&mut frame_buf, 64, 32);
    let frame_sum = summarize_bgra_frame(&frame_buf, 64, 32);
    let probe_view = WgpuDemoProbeView {
        ok: true,
        hw: true,
        tab_slug: Some("liquid\"test"),
        w: 64,
        h: 32,
        drew_frames: 2,
        flips: 4,
        present_gop: false,
        present_us: 320,
        present_seq: 11,
        skipped_busy: false,
        elapsed_ms: 9,
        pack_entries: 30,
        pack_source: "esp",
        shaders: 4,
        naga_shaders: 0,
        pipelines: 3,
        render_passes: 2,
        draws: 14,
        pack_hits: 4,
        pack_misses: 2,
        frame: frame_sum,
        fnv1a64: 0x0123_4567_89ab_cdef,
        render_err: "warn\\quote\"",
    };
    let tls_view = TlsCheckView {
        ok: true,
        fs_base: 0xffff_8800_0010_0000,
        self_ptr: 0xffff_8800_0010_0000,
        scratch_addr: 0xffff_8800_000f_ffe0,
        scratch_val: 0xb5b5_1234_5678_9abc,
        tdata_ok: true,
        tbss_ok: true,
        pt_tls_filesz: 64,
        pt_tls_memsz: 256,
        pt_tls_align: 64,
        tcb_offset: 320,
        active_futex_waiters: 0,
    };
    let smp_view = SmpSelftestView {
        ok: true,
        physical_cores: 16,
        ran_cores: 14,
        distinct_fs: true,
        distinct_tls: true,
        tls_errors: 0,
        std_mutex_sum: 5600,
        spin_mutex_sum: 5600,
        expected_mutex: 5600,
        rw_sum: 1400,
        expected_rw: 1400,
        once_inits: 1,
        arc_sum: 2800,
        arc_strong: 1,
        cond_timeout_ok: true,
        cond_cancel_ok: true,
        cond_publish_ok: true,
        futex_unchanged_ok: true,
        futex_wake_ret: 1,
        recovery_ownership_ok: true,
        ap_msr_ok: true,
        fault_tls_ok: true,
        svm_tested: true,
        svm_tls_ok: true,
        svm_note: "ok",
        wakes: SmpWakesView {
            ok: true,
            by_interrupt: true,
            asleep: 13,
            jobs: 64,
            short_jobs: 0,
            longest_us: 210,
            device: 13,
            spare: 13,
            timer_us: 2005,
        },
        active_futex_waiters: 0,
    };
    let gsp_view = GspAutostartStatusView {
        phase: "shared_gpu_ready",
        image_available: Some(true),
        ivrs_available: Some(true),
        crash_mark_present: false,
    };
    let wdt_snap = HwWatchdogStateSnapshot {
        bdf: Some((0x00, 0x1f, 0)),
        armed: true,
        fired_prev: false,
        hw_timeout_secs: 90,
        active_timeout_secs: 90,
        explicit_timeout_secs: 90,
        trial_timeout_secs: 0,
        pets: 100,
    };

    write_wgpu_demo_probe_json_into(&mut json_buf, &probe_view, &misses);
    write_tls_check_json_into(&mut json_buf, &tls_view);
    write_smp_selftest_json_into(&mut json_buf, &smp_view);
    write_ax200_csr_int_json_into(&mut json_buf, AX200_CSR_INT_FH_RX);
    write_gsp_autostart_status_json_into(&mut json_buf, &gsp_view);
    let wdt_view = project_hw_watchdog_status(&wdt_snap);
    write_hw_watchdog_status_json_into(&mut json_buf, &wdt_view);
    write_vr_bench_err_into(
        &mut err_buf,
        "NVENC init failed for ",
        Some("hevc_high_8"),
        "err",
    );
    write_esp_path_into(&mut path_buf, "CRANMEM.DAT");

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut checksum = 0u64;
        for i in 0u64..10_000 {
            if i < 64 {
                checksum ^= fill_synthetic_nvenc_frame_bgrx8(&mut frame_buf, 64, 32) as u64;
            }
            let score = summarize_encode_durations_ns(&durations, 250_000 + i);
            checksum ^= score.mean_ms.to_bits();
            write_vr_bench_err_into(
                &mut err_buf,
                "NVENC init failed for ",
                Some("hevc_high_8"),
                "err",
            );
            checksum ^= err_buf.len() as u64;

            let fsum = summarize_bgra_frame(&frame_buf, 64, 32);
            checksum ^= fsum.non_zero_px;
            write_wgpu_demo_probe_json_into(&mut json_buf, &probe_view, &misses);
            checksum ^= json_buf.len() as u64;

            write_tls_check_json_into(&mut json_buf, &tls_view);
            checksum ^= json_buf.len() as u64;
            write_smp_selftest_json_into(&mut json_buf, &smp_view);
            checksum ^= json_buf.len() as u64;

            let p = format_esp_path_stack("CRANMEMU.DAT").expect("fits");
            checksum ^= p.as_str().len() as u64;
            write_esp_path_into(&mut path_buf, "CRANMEM.DAT");
            checksum ^= path_buf.len() as u64;

            let csr = (i as u32).wrapping_mul(0x9E37_79B9);
            checksum ^= u64::from(ax200_tx_cmd_offld_mh_size(i as u16));
            let csr_dec = decode_ax200_csr_int(csr);
            checksum ^= u64::from(csr_dec.has_fatal_err());
            write_ax200_csr_int_json_into(&mut json_buf, csr);
            checksum ^= json_buf.len() as u64;
            let mpdu = decode_ax200_rx_mpdu_status(csr, i as u8, (i >> 8) as u8);
            checksum ^= u64::from(mpdu.is_valid_frame());
            checksum ^= decode_ax200_fh_rscsr_len(csr).unwrap_or(0) as u64;

            let tri = encode_tristate_flag((i & 1) == 0);
            checksum ^= u64::from(decode_tristate_flag(tri).unwrap_or(false));
            write_gsp_autostart_status_json_into(&mut json_buf, &gsp_view);
            checksum ^= json_buf.len() as u64;

            checksum ^= u64::from(validate_nvme_admin_log_len(512, NVME_BG_PAGE_BYTES).is_ok());
            checksum ^=
                u64::from(nvme_admin_get_log_cdw10(0x02, 512, NVME_BG_PAGE_BYTES).unwrap_or(0));
            checksum ^= validate_nvme_page_transfer(512, 4096, 8192, 65536).unwrap_or(0) as u64;
            checksum ^= u64::from(nvme_io_is_slow(100, 100 + i, 5_000));

            let wv = project_hw_watchdog_status(&wdt_snap);
            checksum ^= u64::from(should_rearm_watchdog_after_s3(true, false, 60));
            write_hw_watchdog_status_json_into(&mut json_buf, &wv);
            checksum ^= json_buf.len() as u64;
        }
        black_box(checksum)
    });

    assert_ne!(acc, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hot paths must allocate zero bytes"
    );
}

// ============================================================================
// 3. 700+ Fail-Closed Adversarial Probes (Zero Panics)
// ============================================================================

#[test]
fn adversarial_probes_700_plus_fail_closed() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut probe_count = 0usize;
    let mut out = String::with_capacity(1024);

    // 100 vr_bench synthetic frame bounds/overflow probes
    let mut scratch = vec![0u8; 4096];
    for i in 0..100 {
        let w = match i {
            0 => 0,
            1 => usize::MAX,
            2 => usize::MAX / 2,
            3 => 1025,
            _ => (splitmix64(&mut rng) % 48) as usize,
        };
        let h = match i {
            0 => 0,
            1 => usize::MAX,
            2 => 4,
            3 => 4,
            _ => (splitmix64(&mut rng) % 48) as usize,
        };
        let buf_len = (splitmix64(&mut rng) % 4097) as usize;
        let written = fill_synthetic_nvenc_frame_bgrx8(&mut scratch[..buf_len], w, h);
        let expected_ok = w > 0
            && h > 0
            && w.checked_mul(4)
                .and_then(|rb| rb.checked_mul(h))
                .is_some_and(|tot| tot <= buf_len);
        if expected_ok {
            assert_eq!(written, w * h * 4);
        } else {
            assert_eq!(written, 0);
        }
        probe_count += 1;
    }

    // 100 vr_bench latency summary probes (including u64::MAX stress & >32 spill)
    for i in 0..100 {
        let len = match i {
            0 => 0,
            1 => 1,
            2 => 32,
            3 => 33,
            4 => 64,
            _ => (splitmix64(&mut rng) % 45) as usize,
        };
        let mut samples = Vec::with_capacity(len);
        for _ in 0..len {
            let v = if i % 7 == 0 {
                u64::MAX
            } else {
                splitmix64(&mut rng) % 100_000_000
            };
            samples.push(v);
        }
        let s = summarize_encode_durations_ns(&samples, splitmix64(&mut rng));
        assert!(s.mean_ms.is_finite());
        assert!(s.p95_ms.is_finite());
        assert!(s.max_fps.is_finite());
        assert!(s.avg_kb.is_finite());
        probe_count += 1;
    }

    // 100 demo_host BGRA + probe JSON probes
    let hostile_strings = [
        "",
        "\"\"",
        "\\\\\\\"",
        "tab\0with\nctrl\"quote",
        "héllo\"🌍\\world",
        "\"a\"b\\c\"d\\",
    ];
    for i in 0..100 {
        let len = (splitmix64(&mut rng) % 64) as usize;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = (splitmix64(&mut rng) & 0xFF) as u8;
        }
        let w = if i == 0 {
            u32::MAX
        } else {
            (splitmix64(&mut rng) % 256) as u32
        };
        let h = if i == 0 {
            u32::MAX
        } else {
            (splitmix64(&mut rng) % 256) as u32
        };
        let frame = summarize_bgra_frame(&buf, w, h);
        assert!(frame.non_zero_px <= (len / 4) as u64);
        let tab = hostile_strings[i % hostile_strings.len()];
        let err = hostile_strings[(i + 2) % hostile_strings.len()];
        let view = WgpuDemoProbeView {
            ok: (i & 1) == 0,
            hw: (i & 2) == 0,
            tab_slug: if i % 5 == 0 { None } else { Some(tab) },
            w,
            h,
            drew_frames: i as u32,
            flips: splitmix64(&mut rng),
            present_gop: (i & 4) != 0,
            present_us: splitmix64(&mut rng),
            present_seq: splitmix64(&mut rng),
            skipped_busy: (i & 8) != 0,
            elapsed_ms: splitmix64(&mut rng),
            pack_entries: i,
            pack_source: "none",
            shaders: i as u64,
            naga_shaders: 0,
            pipelines: 0,
            render_passes: 0,
            draws: 0,
            pack_hits: 0,
            pack_misses: 0,
            frame,
            fnv1a64: splitmix64(&mut rng),
            render_err: err,
        };
        write_wgpu_demo_probe_json_into(
            &mut out,
            &view,
            &hostile_strings[..(i % hostile_strings.len())],
        );
        assert!(out.starts_with("{\"ok\":"));
        assert!(out.ends_with("\"}\n"));
        probe_count += 1;
    }

    // 100 smp_selftest TLS & full JSON probes
    for i in 0..100 {
        let tls = TlsCheckView {
            ok: (i & 1) == 0,
            fs_base: splitmix64(&mut rng),
            self_ptr: splitmix64(&mut rng),
            scratch_addr: splitmix64(&mut rng),
            scratch_val: splitmix64(&mut rng),
            tdata_ok: (i & 2) == 0,
            tbss_ok: (i & 4) == 0,
            pt_tls_filesz: i * 16,
            pt_tls_memsz: i * 32,
            pt_tls_align: 64,
            tcb_offset: i * 64,
            active_futex_waiters: i,
        };
        write_tls_check_json_into(&mut out, &tls);
        assert!(out.ends_with("}\n"));

        let smp = SmpSelftestView {
            ok: (i & 1) == 0,
            physical_cores: i,
            ran_cores: i,
            distinct_fs: true,
            distinct_tls: true,
            tls_errors: i,
            std_mutex_sum: splitmix64(&mut rng),
            spin_mutex_sum: splitmix64(&mut rng),
            expected_mutex: splitmix64(&mut rng),
            rw_sum: splitmix64(&mut rng),
            expected_rw: splitmix64(&mut rng),
            once_inits: i,
            arc_sum: splitmix64(&mut rng),
            arc_strong: 1,
            cond_timeout_ok: true,
            cond_cancel_ok: true,
            cond_publish_ok: true,
            futex_unchanged_ok: true,
            futex_wake_ret: i as u32,
            recovery_ownership_ok: true,
            ap_msr_ok: true,
            fault_tls_ok: true,
            svm_tested: true,
            svm_tls_ok: false,
            svm_note: hostile_strings[i % hostile_strings.len()],
            wakes: SmpWakesView {
                ok: false,
                by_interrupt: true,
                asleep: i,
                jobs: i,
                short_jobs: 0,
                longest_us: splitmix64(&mut rng),
                device: i,
                spare: i,
                timer_us: splitmix64(&mut rng),
            },
            active_futex_waiters: i,
        };
        write_smp_selftest_json_into(&mut out, &smp);
        assert!(out.ends_with("}\n"));
        probe_count += 1;
    }

    // 100 memory_check ESP path probes
    for i in 0..100 {
        let len = i * 2;
        let name = "x".repeat(len);
        let stack = format_esp_path_stack(&name);
        write_esp_path_into(&mut out, &name);
        if 5 + len <= ESP_PATH_STACK_CAP {
            assert_eq!(stack.expect("fits").as_str(), out);
        } else {
            assert!(stack.is_none());
            assert_eq!(out.len(), 5 + len);
        }
        probe_count += 1;
    }

    // 100 wifi/regs CSR + MPDU + FH probes
    for i in 0..100 {
        let raw = match i {
            0 => 0,
            1 => u32::MAX,
            2 => AX200_FH_RSCSR_FRAME_INVALID,
            _ => splitmix64(&mut rng) as u32,
        };
        let csr = decode_ax200_csr_int(raw);
        assert_eq!(csr.raw, raw);
        write_ax200_csr_int_json_into(&mut out, raw);
        assert!(out.starts_with("{\"raw\":\"0x"));
        let mpdu = decode_ax200_rx_mpdu_status(raw, (raw >> 8) as u8, (raw >> 16) as u8);
        assert!(mpdu.amsdu_subframe_idx <= 0x7F);
        let fh = decode_ax200_fh_rscsr_len(raw);
        if raw == AX200_FH_RSCSR_FRAME_INVALID || (raw & 0x3FFF) == 0 {
            assert_eq!(fh, None);
        } else {
            assert_eq!(fh, Some((raw & 0x3FFF) as usize));
        }
        probe_count += 1;
    }

    // 120 nvme/background + hw_watchdog + gsp_autostart probes
    let sectors = [0usize, 1, 511, 512, 513, 1024, 2048, 4096, 8192];
    for i in 0..120 {
        let sector = sectors[i % sectors.len()];
        let offset = (splitmix64(&mut rng) % 32_768) as usize;
        let data_len = (splitmix64(&mut rng) % 32_768) as usize;
        let max_xfer = (splitmix64(&mut rng) % (256 * 1024)) as usize;
        let res = validate_nvme_page_transfer(sector, offset, data_len, max_xfer);
        if matches!(sector, 512 | 4096)
            && offset.is_multiple_of(NVME_BG_PAGE_BYTES)
            && data_len > 0
            && data_len.is_multiple_of(NVME_BG_PAGE_BYTES)
            && max_xfer >= NVME_BG_PAGE_BYTES
        {
            let chunk = res.expect("valid transfer");
            assert!((NVME_BG_PAGE_BYTES..=NVME_BG_MAX_CHUNK_BYTES).contains(&chunk));
            assert!(chunk.is_multiple_of(NVME_BG_PAGE_BYTES));
        } else {
            assert!(res.is_err());
        }

        let log_len = if i == 0 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 8196) as usize
        };
        let valid_log = validate_nvme_admin_log_len(log_len, NVME_BG_PAGE_BYTES).is_ok();
        assert_eq!(
            nvme_admin_get_log_cdw10(i as u8, log_len, NVME_BG_PAGE_BYTES).is_some(),
            valid_log
        );

        let snap = HwWatchdogStateSnapshot {
            bdf: if (i & 1) == 0 {
                Some(((i as u8), (i.wrapping_mul(3) as u8), (i & 7) as u8))
            } else {
                None
            },
            armed: (i & 2) != 0,
            fired_prev: (i & 4) != 0,
            hw_timeout_secs: i as u32,
            active_timeout_secs: (i * 10) as u32,
            explicit_timeout_secs: (i * 5) as u32,
            trial_timeout_secs: (i * 3) as u32,
            pets: splitmix64(&mut rng),
        };
        let wdt = project_hw_watchdog_status(&snap);
        if snap.bdf.is_none() {
            assert_eq!(wdt.kind, "none");
            assert!(!wdt.armed && !wdt.fired_prev && wdt.hw_timeout_secs == 0 && wdt.pets == 0);
        } else {
            assert_eq!(wdt.kind, "i6300esb");
        }
        write_hw_watchdog_status_json_into(&mut out, &wdt);
        assert!(out.starts_with("{\"kind\":\""));

        let tri = decode_tristate_flag(i as u8);
        assert_eq!(tri.is_some(), i == 1 || i == 2);
        probe_count += 1;
    }

    assert!(
        probe_count >= 700,
        "expected >= 700 adversarial probes, ran {probe_count}"
    );
}

// ============================================================================
// 4. Paired ABAB (--release) Benchmarks Across All 8 Module Workloads
// ============================================================================

fn run_abab<A, B>(name: &str, iters: usize, mut legacy: A, mut fast: B)
where
    A: FnMut() -> u64,
    B: FnMut() -> u64,
{
    // Warm up caches once.
    black_box(legacy());
    black_box(fast());

    let mut leg_ns = [0u128; 2];
    let mut opt_ns = [0u128; 2];
    let mut leg_allocs = (0usize, 0usize, 0usize);
    let mut opt_allocs = (0usize, 0usize, 0usize);

    for pair in 0..2 {
        let t0 = Instant::now();
        let (acc_a, a_c, a_r, a_b) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(legacy());
            }
            acc
        });
        leg_ns[pair] = t0.elapsed().as_nanos();
        black_box(acc_a);
        if pair == 0 {
            leg_allocs = (a_c, a_r, a_b);
        }

        let t1 = Instant::now();
        let (acc_b, b_c, b_r, b_b) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(fast());
            }
            acc
        });
        opt_ns[pair] = t1.elapsed().as_nanos();
        black_box(acc_b);
        if pair == 0 {
            opt_allocs = (b_c, b_r, b_b);
        }
    }

    let leg_avg = ((leg_ns[0] + leg_ns[1]) as f64) / 2.0 / (iters as f64);
    let opt_avg = ((opt_ns[0] + opt_ns[1]) as f64) / 2.0 / (iters as f64);
    let speedup = leg_avg / opt_avg.max(0.001);
    println!(
        "[ABAB] {name:<42} legacy={leg_avg:9.1} ns/op ({} allocs, {} B) | fast={opt_avg:8.1} ns/op ({} allocs, {} B) | speedup={speedup:5.2}x",
        leg_allocs.0 + leg_allocs.1,
        leg_allocs.2,
        opt_allocs.0 + opt_allocs.1,
        opt_allocs.2,
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let iters_frame = if cfg!(debug_assertions) { 2 } else { 40 };
    let iters_json = if cfg!(debug_assertions) { 200 } else { 20_000 };

    // 1. vr_bench: 1280x720 BGRX8 synthetic frame fill + 10-frame score summary
    let (fw, fh) = (1280usize, 720usize);
    let mut leg_frame = vec![0u8; fw * fh * 4];
    let mut opt_frame = vec![0u8; fw * fh * 4];
    let durations = [
        3_120_000u64,
        2_950_000,
        4_100_000,
        3_020_000,
        3_340_000,
        2_990_000,
        3_500_000,
        4_600_000,
        3_050_000,
        3_180_000,
    ];
    run_abab(
        "vr_bench_synthetic_frame_and_score",
        iters_frame,
        || {
            legacy_fill_synthetic_frame(&mut leg_frame, fw, fh);
            let s = legacy_summarize_encode_durations_ns(&durations, 240_000);
            (leg_frame[0] as u64) ^ s.p95_ms.to_bits()
        },
        || {
            let n = fill_synthetic_nvenc_frame_bgrx8(&mut opt_frame, fw, fh);
            let s = summarize_encode_durations_ns(&durations, 240_000);
            (n as u64) ^ (opt_frame[0] as u64) ^ s.p95_ms.to_bits()
        },
    );

    // 2. demo_host: 160x90 BGRA frame summary + wgpu probe JSON
    let mut bgra = vec![0u8; 160 * 90 * 4];
    fill_synthetic_nvenc_frame_bgrx8(&mut bgra, 160, 90);
    let misses = vec![
        String::from("shader_rounded_rect"),
        String::from("shader_backdrop\"blur"),
        String::from("shader_glyph_atlas"),
    ];
    let mut demo_out = String::with_capacity(1024);
    run_abab(
        "demo_host_bgra_summary_and_probe_json",
        iters_json / 4,
        || {
            let frame = legacy_summarize_bgra_frame(&bgra, 160, 90);
            let view = WgpuDemoProbeView {
                ok: true,
                hw: true,
                tab_slug: Some("liquid\"demo"),
                w: 160,
                h: 90,
                drew_frames: 2,
                flips: 10,
                present_gop: true,
                present_us: 390,
                present_seq: 17,
                skipped_busy: false,
                elapsed_ms: 12,
                pack_entries: 44,
                pack_source: "esp_crnp",
                shaders: 8,
                naga_shaders: 1,
                pipelines: 6,
                render_passes: 2,
                draws: 24,
                pack_hits: 7,
                pack_misses: 3,
                frame,
                fnv1a64: 0x0123_4567_89ab_cdef,
                render_err: "warn\\path \"check\"",
            };
            let s = legacy_wgpu_demo_probe_json(&view, &misses);
            s.len() as u64
        },
        || {
            let frame = summarize_bgra_frame(&bgra, 160, 90);
            let view = WgpuDemoProbeView {
                ok: true,
                hw: true,
                tab_slug: Some("liquid\"demo"),
                w: 160,
                h: 90,
                drew_frames: 2,
                flips: 10,
                present_gop: true,
                present_us: 390,
                present_seq: 17,
                skipped_busy: false,
                elapsed_ms: 12,
                pack_entries: 44,
                pack_source: "esp_crnp",
                shaders: 8,
                naga_shaders: 1,
                pipelines: 6,
                render_passes: 2,
                draws: 24,
                pack_hits: 7,
                pack_misses: 3,
                frame,
                fnv1a64: 0x0123_4567_89ab_cdef,
                render_err: "warn\\path \"check\"",
            };
            write_wgpu_demo_probe_json_into(&mut demo_out, &view, &misses);
            demo_out.len() as u64
        },
    );

    // 3. smp_selftest: TLS check + full SMP selftest JSON
    let tls_view = TlsCheckView {
        ok: true,
        fs_base: 0xffff_8800_1234_5000,
        self_ptr: 0xffff_8800_1234_5000,
        scratch_addr: 0xffff_8800_1234_4fe0,
        scratch_val: 0xb5b5_1234_5678_9abc,
        tdata_ok: true,
        tbss_ok: true,
        pt_tls_filesz: 128,
        pt_tls_memsz: 512,
        pt_tls_align: 64,
        tcb_offset: 576,
        active_futex_waiters: 0,
    };
    let smp_view = SmpSelftestView {
        ok: true,
        physical_cores: 16,
        ran_cores: 14,
        distinct_fs: true,
        distinct_tls: true,
        tls_errors: 0,
        std_mutex_sum: 5600,
        spin_mutex_sum: 5600,
        expected_mutex: 5600,
        rw_sum: 1400,
        expected_rw: 1400,
        once_inits: 1,
        arc_sum: 2800,
        arc_strong: 1,
        cond_timeout_ok: true,
        cond_cancel_ok: true,
        cond_publish_ok: true,
        futex_unchanged_ok: true,
        futex_wake_ret: 1,
        recovery_ownership_ok: true,
        ap_msr_ok: true,
        fault_tls_ok: true,
        svm_tested: true,
        svm_tls_ok: true,
        svm_note: "ok",
        wakes: SmpWakesView {
            ok: true,
            by_interrupt: true,
            asleep: 13,
            jobs: 128,
            short_jobs: 0,
            longest_us: 342,
            device: 13,
            spare: 13,
            timer_us: 2018,
        },
        active_futex_waiters: 0,
    };
    let mut smp_out = String::with_capacity(1024);
    run_abab(
        "smp_selftest_tls_and_full_json",
        iters_json,
        || {
            let a = legacy_tls_check_json(&tls_view);
            let b = legacy_smp_selftest_json(&smp_view);
            (a.len() + b.len()) as u64
        },
        || {
            write_tls_check_json_into(&mut smp_out, &tls_view);
            let n1 = smp_out.len();
            write_smp_selftest_json_into(&mut smp_out, &smp_view);
            (n1 + smp_out.len()) as u64
        },
    );

    // 4. memory_check ESP path + hw_watchdog status JSON
    let wdt_snap = HwWatchdogStateSnapshot {
        bdf: Some((0x00, 0x1f, 0)),
        armed: true,
        fired_prev: false,
        hw_timeout_secs: 90,
        active_timeout_secs: 90,
        explicit_timeout_secs: 90,
        trial_timeout_secs: 0,
        pets: 412,
    };
    let mut wdt_out = String::with_capacity(256);
    run_abab(
        "memory_check_esp_path_and_watchdog_json",
        iters_json,
        || {
            let p = format!("/esp/{}", "CRANMEMU.DAT");
            let v = project_hw_watchdog_status(&wdt_snap);
            let j = legacy_hw_watchdog_status_json(&v);
            (p.len() + j.len()) as u64
        },
        || {
            let p = format_esp_path_stack("CRANMEMU.DAT").expect("fits");
            let v = project_hw_watchdog_status(&wdt_snap);
            write_hw_watchdog_status_json_into(&mut wdt_out, &v);
            (p.as_str().len() + wdt_out.len()) as u64
        },
    );

    // 5. wifi/regs AX200 CSR JSON + gsp_autostart + nvme/background scheduling
    let mut wifi_out = String::with_capacity(256);
    let csr_word = AX200_CSR_INT_FH_RX | AX200_CSR_INT_SW_RX | AX200_CSR_INT_ALIVE;
    run_abab(
        "wifi_regs_csr_json_and_nvme_bg_sched",
        iters_json,
        || {
            let j = legacy_ax200_csr_int_json(csr_word);
            let chunk = validate_nvme_page_transfer(512, 4096, 16384, 131_072).unwrap_or(0);
            let cdw = nvme_admin_get_log_cdw10(0x02, 512, NVME_BG_PAGE_BYTES).unwrap_or(0);
            (j.len() + chunk) as u64 ^ u64::from(cdw)
        },
        || {
            write_ax200_csr_int_json_into(&mut wifi_out, csr_word);
            let chunk = validate_nvme_page_transfer(512, 4096, 16384, 131_072).unwrap_or(0);
            let cdw = nvme_admin_get_log_cdw10(0x02, 512, NVME_BG_PAGE_BYTES).unwrap_or(0);
            (wifi_out.len() + chunk) as u64 ^ u64::from(cdw)
        },
    );
}
