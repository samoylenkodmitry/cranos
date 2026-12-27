use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_pipeline::CapturePipelineError;
use cranos_runtime::dev_acceptance::{
    AcceptanceSuiteReport, AcceptanceTaskKind, AcceptanceTaskResult, run_acceptance_suite,
    write_status_json_into,
};
use cranos_runtime::gpu_driver_sdk::{
    GpuAllocId, GpuBarIndex, GpuDoorbellId, GpuDriverLifecycle, GpuFaultReason, GpuFenceId,
    GpuRpcSeq, GpuSdkError,
};
use cranos_runtime::kernel_tail_13mod_hotpath::{
    append_acceptance_report_json_into, append_acceptance_status_json_into,
    append_capture_pipeline_error_into, append_gpu_sdk_error_into, append_power_header_pill_into,
    append_smp_snapshot_name_into, append_url_deny_reason_into, build_smp_snapshot_names,
    format_power_header_pill, push_capped_trace_owned, url_deny_reason_str,
};
use cranos_runtime::url_scheme_router::UrlDenyReason;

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

fn ref_power_header_pill(
    cpu: Option<u8>,
    gpu: Option<u8>,
    mhz: u32,
    fan_duty: Option<u8>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.extend(cpu.map(|t| format!("{t} °C")));
    parts.extend(gpu.map(|t| format!("graphics {t} °C")));
    if mhz > 0 {
        parts.push(format!("{}.{} GHz", mhz / 1000, mhz / 100 % 10));
    }
    parts.extend(fan_duty.map(|duty| format!("fan {} %", u32::from(duty) * 100 / 255)));
    parts.join(", ")
}

fn ref_smp_snapshot_names(capture_key: Option<&str>, is_base_template: bool) -> (String, String) {
    let app_key = capture_key.map_or_else(|| String::from("smp_app"), String::from);
    let snap_name = if is_base_template {
        if app_key.starts_with("base:") {
            app_key.clone()
        } else {
            format!("base:{app_key}")
        }
    } else {
        format!("app:{app_key}")
    };
    let store_key = if is_base_template {
        snap_name.clone()
    } else {
        app_key
    };
    (snap_name, store_key)
}

fn all_url_deny_reasons() -> [UrlDenyReason; 15] {
    [
        UrlDenyReason::UrlLengthInvalid,
        UrlDenyReason::UnsafeControlOrBidi,
        UrlDenyReason::MissingScheme,
        UrlDenyReason::InvalidSchemeSyntax,
        UrlDenyReason::DangerousSchemeBlocked,
        UrlDenyReason::CrossBoundaryFileSchemeForbidden,
        UrlDenyReason::InvalidAuthority,
        UrlDenyReason::BlockedLockScreen,
        UrlDenyReason::BlockedAirgap,
        UrlDenyReason::UnregisteredScheme,
        UrlDenyReason::PopupRateLimited,
        UrlDenyReason::InvalidRouteConfig,
        UrlDenyReason::TooManyRoutes,
        UrlDenyReason::InvalidPolicyConfig,
        UrlDenyReason::CorruptLedger,
    ]
}

fn sample_capture_pipeline_errors() -> Vec<CapturePipelineError> {
    vec![
        CapturePipelineError::InvalidSavePolicy("empty capture root"),
        CapturePipelineError::InvalidCaptureGeometry("zero width"),
        CapturePipelineError::VrEyeViewUnavailable,
        CapturePipelineError::UnknownDisplay(0),
        CapturePipelineError::UnknownDisplay(u32::MAX),
        CapturePipelineError::UnknownSurface(42),
        CapturePipelineError::UnknownSurface(u64::MAX),
        CapturePipelineError::UnredactedProtectedFrame {
            required_regions: 0,
        },
        CapturePipelineError::UnredactedProtectedFrame {
            required_regions: 7,
        },
        CapturePipelineError::InvalidPixelBuffer,
        CapturePipelineError::InvalidPayload("truncated RGBA"),
        CapturePipelineError::InvalidTimestamp,
        CapturePipelineError::InsufficientDiskSpace {
            available: 4096,
            required: 8_388_608,
        },
        CapturePipelineError::RecordingAlreadyActive,
        CapturePipelineError::NoMatchingRecording,
        CapturePipelineError::InvalidAudioTrack {
            track: 3,
            max_tracks: 2,
        },
        CapturePipelineError::NonMonotonicTimestamp,
        CapturePipelineError::CorruptLedger("bad CRC32"),
    ]
}

fn sample_gpu_sdk_errors() -> Vec<GpuSdkError> {
    vec![
        GpuSdkError::InvalidManifest("name", String::from("must be printable ASCII")),
        GpuSdkError::ForbiddenBarWindow {
            bar: GpuBarIndex::Bar0,
            offset: 0,
            len: 4096,
        },
        GpuSdkError::ForbiddenBarWindow {
            bar: GpuBarIndex::Bar1,
            offset: u64::MAX - 8,
            len: 64,
        },
        GpuSdkError::OverlappingBarWindow {
            bar: GpuBarIndex::Bar0,
        },
        GpuSdkError::OverlappingBarWindow {
            bar: GpuBarIndex::Bar1,
        },
        GpuSdkError::InvalidCapabilityToken,
        GpuSdkError::GrantRevoked,
        GpuSdkError::InvalidLifecycleState {
            expected: "active",
            actual: GpuDriverLifecycle::Faulted,
        },
        GpuSdkError::BarAccessDenied {
            bar: GpuBarIndex::Bar0,
            offset: 0x10_4000,
            width: 4,
            write: false,
            reason: "unlisted",
        },
        GpuSdkError::BarAccessDenied {
            bar: GpuBarIndex::Bar1,
            offset: 0,
            width: 8,
            write: true,
            reason: "read-only window",
        },
        GpuSdkError::VramQuotaExceeded {
            requested: 1 << 30,
            available: 4096,
        },
        GpuSdkError::DmaQuotaExceeded {
            requested: 8192,
            available: 0,
        },
        GpuSdkError::InvalidAllocation("non-page size"),
        GpuSdkError::UnmappedGpuVa {
            va: 0x1_0000_2000,
            len: 0x4000,
        },
        GpuSdkError::DmaOutOfBounds {
            alloc: GpuAllocId(9),
            offset: 128,
            len: 512,
        },
        GpuSdkError::InvalidDoorbell(GpuDoorbellId(0xdead)),
        GpuSdkError::CommandRingFull,
        GpuSdkError::InvalidPushbuffer("odd length"),
        GpuSdkError::RpcOpcodeDenied(0x0001),
        GpuSdkError::RpcOpcodeDenied(0xBEEF),
        GpuSdkError::RpcPayloadTooLarge(8192),
        GpuSdkError::RpcTimeout(GpuRpcSeq(17)),
        GpuSdkError::MalformedFirmwareReply(GpuRpcSeq(99)),
        GpuSdkError::DeviceFaulted(GpuFaultReason::MmuFault {
            fault_va: 0x1000_0000,
        }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::PushbufferHang {
            fence: GpuFenceId(5),
        }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::GspRpcTimeout { seq: GpuRpcSeq(3) }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::BarTimeout {
            bar: GpuBarIndex::Bar0,
            offset: 0x100,
        }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::DmaOverrun {
            addr: 0x20000,
            len: 4096,
        }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::MalformedFirmwareReply { seq: GpuRpcSeq(8) }),
        GpuSdkError::DeviceFaulted(GpuFaultReason::OperatorReset),
        GpuSdkError::RevisionRollbackRejected {
            current: 9,
            attempted: 3,
        },
        GpuSdkError::DriverSlotUnavailable("no hardware device"),
        GpuSdkError::CodecError(String::from("bad magic header")),
    ]
}

#[test]
fn bit_exact_parity_and_prefix_preservation() {
    // 1. power::format_header_pill
    for cpu in [None, Some(0), Some(42), Some(95), Some(255)] {
        for gpu in [None, Some(25), Some(78), Some(255)] {
            for mhz in [0, 400, 999, 1000, 3499, 4950] {
                for fan in [None, Some(0), Some(128), Some(255)] {
                    let expected = ref_power_header_pill(cpu, gpu, mhz, fan);
                    assert_eq!(format_power_header_pill(cpu, gpu, mhz, fan), expected);
                    let mut out = String::from("PREFIX:");
                    append_power_header_pill_into(cpu, gpu, mhz, fan, &mut out);
                    assert_eq!(out, format!("PREFIX:{expected}"));
                }
            }
        }
    }
    assert_eq!(
        measure_allocs(|| format_power_header_pill(None, None, 0, None)).0,
        0
    );

    // 2. svm_smp snapshot names
    for key in [
        None,
        Some(""),
        Some("chrome"),
        Some("base:chrome"),
        Some("base:"),
    ] {
        for is_base in [false, true] {
            let (exp_snap, exp_store) = ref_smp_snapshot_names(key, is_base);
            let (got_snap, got_store) = build_smp_snapshot_names(key, is_base);
            assert_eq!(got_snap, exp_snap);
            assert_eq!(got_store, exp_store);
            let mut out = String::from("SMP:");
            append_smp_snapshot_name_into(key, is_base, &mut out);
            assert_eq!(out, format!("SMP:{exp_snap}"));
        }
    }

    // 3. UrlDenyReason
    for reason in all_url_deny_reasons() {
        let expected = reason.to_string();
        assert_eq!(url_deny_reason_str(reason), expected);
        let mut out = String::from("URL_ERR:");
        append_url_deny_reason_into(reason, &mut out);
        assert_eq!(out, format!("URL_ERR:{expected}"));
    }

    // 4. CapturePipelineError
    for err in sample_capture_pipeline_errors() {
        let expected = err.to_string();
        let mut out = String::from("CAP_ERR:");
        append_capture_pipeline_error_into(&err, &mut out);
        assert_eq!(out, format!("CAP_ERR:{expected}"));
    }

    // 5. GpuSdkError (all 23 variants + all GpuFaultReason variants)
    for err in sample_gpu_sdk_errors() {
        let expected = err.to_string();
        let mut out = String::from("GPU_ERR:");
        append_gpu_sdk_error_into(&err, &mut out);
        assert_eq!(out, format!("GPU_ERR:{expected}"));
    }

    // 6. dev_acceptance JSON (live report + crafted failing control-char report + None status)
    let mut report = run_acceptance_suite();
    let mut ref_buf = String::with_capacity(4096);
    let mut opt_buf = String::with_capacity(4096);

    report.write_json_into(&mut ref_buf);
    append_acceptance_report_json_into(&report, None, &mut opt_buf);
    assert_eq!(opt_buf, ref_buf);

    for runs in [0u64, 1, 42, u64::MAX] {
        report.write_report_with_runs_json_into(runs, &mut ref_buf);
        opt_buf.clear();
        opt_buf.push_str("acceptance suite failed: ");
        append_acceptance_report_json_into(&report, Some(runs), &mut opt_buf);
        assert_eq!(opt_buf, format!("acceptance suite failed: {ref_buf}"));

        write_status_json_into(None, runs, &mut ref_buf);
        opt_buf.clear();
        opt_buf.push_str("PREFIX:");
        append_acceptance_status_json_into(None, runs, &mut opt_buf);
        assert_eq!(opt_buf, format!("PREFIX:{ref_buf}"));

        write_status_json_into(Some(&report), runs, &mut ref_buf);
        opt_buf.clear();
        opt_buf.push_str("PREFIX:");
        append_acceptance_status_json_into(Some(&report), runs, &mut opt_buf);
        assert_eq!(opt_buf, format!("PREFIX:{ref_buf}"));
    }

    report.passed = 9;
    report.tasks.push(AcceptanceTaskResult {
        id: 10,
        kind: AcceptanceTaskKind::PowerLossAndModelFreeRebootRestore,
        name: "synthetic_failure",
        ok: false,
        receipts_emitted: 3,
        policy_denied_count: 1,
        detail: String::from("err \"quote\" \\ \n\r\t ctrl:\x00\x1f\x7f\u{0085} ok-°C"),
    });
    report.write_report_with_runs_json_into(7, &mut ref_buf);
    opt_buf.clear();
    opt_buf.push_str("acceptance suite failed: ");
    append_acceptance_report_json_into(&report, Some(7), &mut opt_buf);
    assert_eq!(opt_buf, format!("acceptance suite failed: {ref_buf}"));

    // 7. push_capped_trace_owned parity with remove(0)+push across cap transitions
    let mut ref_log: Vec<String> = Vec::new();
    let mut opt_log: Vec<String> = Vec::new();
    for i in 0..160usize {
        let s = format!("trace-{i:04}-payload");
        if ref_log.len() >= 32 {
            ref_log.remove(0);
        }
        ref_log.push(s.clone());
        push_capped_trace_owned(&mut opt_log, 32, s);
        assert_eq!(opt_log, ref_log);
    }
    let mut cap0 = Vec::new();
    push_capped_trace_owned(&mut cap0, 0, String::from("ignored"));
    assert!(cap0.is_empty());

    let mut over_cap: Vec<String> = (0..40).map(|i| format!("old-{i}")).collect();
    push_capped_trace_owned(&mut over_cap, 32, String::from("fresh"));
    assert_eq!(over_cap.len(), 32);
    assert_eq!(over_cap[0], "old-9");
    assert_eq!(over_cap[31], "fresh");
}

#[test]
fn adversarial_tail_formatters_and_ring_boundaries_640_probes() {
    let mut buf = String::with_capacity(4096);
    let url_reasons = all_url_deny_reasons();
    let cap_errs = sample_capture_pipeline_errors();
    let gpu_errs = sample_gpu_sdk_errors();
    let mut trace_ring: Vec<String> = Vec::with_capacity(32);

    let mut bad_json_detail = String::new();
    for code in 0u32..=0x9F {
        if let Some(ch) = char::from_u32(code) {
            bad_json_detail.push(ch);
        }
    }
    bad_json_detail.push_str("\"\\");
    let synth_report = AcceptanceSuiteReport {
        passed: 0,
        total: 10,
        receipt_count: usize::MAX,
        chain_verified: false,
        ledger_generation: u64::MAX,
        registry_generation: 0,
        linux_guest_launches: 1,
        network_calls: 2,
        leaked_grants: 3,
        restored_drivers: 0,
        policy_denials_logged: 99,
        tasks: vec![AcceptanceTaskResult {
            id: u8::MAX,
            kind: AcceptanceTaskKind::SimPeripheralDevelopAndInstall,
            name: "adversarial",
            ok: false,
            receipts_emitted: 0,
            policy_denied_count: 1,
            detail: bad_json_detail,
        }],
    };
    let mut ref_synth = String::with_capacity(2048);
    synth_report.write_report_with_runs_json_into(999, &mut ref_synth);

    let mut probes = 0usize;
    for i in 0..640usize {
        buf.clear();
        buf.push_str("HDR:");
        append_power_header_pill_into(
            Some((i % 256) as u8),
            Some(((i * 7) % 256) as u8),
            (i as u32).saturating_mul(113),
            Some(((i * 13) % 256) as u8),
            &mut buf,
        );
        assert!(buf.starts_with("HDR:"));
        assert!(buf.contains(" °C"));

        buf.clear();
        let u_err = url_reasons[i % url_reasons.len()];
        append_url_deny_reason_into(u_err, &mut buf);
        assert_eq!(buf, u_err.to_string());

        buf.clear();
        let c_err = &cap_errs[i % cap_errs.len()];
        append_capture_pipeline_error_into(c_err, &mut buf);
        assert_eq!(buf, c_err.to_string());

        buf.clear();
        let g_err = &gpu_errs[i % gpu_errs.len()];
        append_gpu_sdk_error_into(g_err, &mut buf);
        assert_eq!(buf, g_err.to_string());

        buf.clear();
        let dyn_key = if i % 3 == 0 {
            "base:adversarial\u{202E}"
        } else {
            "app/\\..\0"
        };
        append_smp_snapshot_name_into(Some(dyn_key), (i & 1) == 0, &mut buf);
        assert!(!buf.is_empty());

        buf.clear();
        append_acceptance_report_json_into(&synth_report, Some(999), &mut buf);
        assert_eq!(buf, ref_synth);
        assert!(!buf.contains('\0'));
        assert!(!buf.contains('\x7f'));

        push_capped_trace_owned(&mut trace_ring, 32, String::new());
        assert!(trace_ring.len() <= 32);
        probes += 1;
    }
    assert!(probes >= 640);
}

#[test]
fn zero_alloc_steady_state_canary() {
    let report = run_acceptance_suite();
    let url_reasons = all_url_deny_reasons();
    let cap_errs = sample_capture_pipeline_errors();
    let gpu_errs = sample_gpu_sdk_errors();
    let mut out = String::with_capacity(8192);
    let mut trace_ring: Vec<String> = Vec::with_capacity(32);
    for _ in 0..32 {
        trace_ring.push(String::new());
    }

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000usize {
            out.clear();
            append_power_header_pill_into(Some(62), Some(58), 3500, Some(128), &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_smp_snapshot_name_into(Some("chrome"), (i & 1) == 0, &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_url_deny_reason_into(url_reasons[i % url_reasons.len()], &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_capture_pipeline_error_into(&cap_errs[i % cap_errs.len()], &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_gpu_sdk_error_into(&gpu_errs[i % gpu_errs.len()], &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            out.push_str("acceptance suite failed: ");
            append_acceptance_report_json_into(&report, Some(i as u64), &mut out);
            acc = rot_hash(acc, out.as_bytes());

            out.clear();
            append_acceptance_status_json_into(None, i as u64, &mut out);
            acc = rot_hash(acc, out.as_bytes());

            push_capped_trace_owned(&mut trace_ring, 32, String::new());
            acc = rot_hash(acc, &[trace_ring.len() as u8]);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state Stream 306 kernel tail hot paths must perform 0 heap allocations across 10,000+ ops"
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

    let mut scratch = String::with_capacity(8192);

    // 1. power::format_header_pill
    let iters_pill = 100_000usize;
    run_abab(
        "power_header_pill",
        iters_pill,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_pill {
                    let s = ref_power_header_pill(
                        Some(black_box((55 + (i % 40)) as u8)),
                        Some(black_box((48 + (i % 35)) as u8)),
                        black_box(3400 + ((i % 15) * 100) as u32),
                        Some(black_box((64 + (i % 128)) as u8)),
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
                for i in 0..iters_pill {
                    scratch.clear();
                    append_power_header_pill_into(
                        Some(black_box((55 + (i % 40)) as u8)),
                        Some(black_box((48 + (i % 35)) as u8)),
                        black_box(3400 + ((i % 15) * 100) as u32),
                        Some(black_box((64 + (i % 128)) as u8)),
                        &mut scratch,
                    );
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 2. svm_smp snapshot names
    let iters_smp = 100_000usize;
    run_abab(
        "svm_smp_snapshot_name",
        iters_smp,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_smp {
                    let key = if (i & 1) == 0 {
                        Some("chrome_wayland")
                    } else {
                        Some("base:ubuntu_noble")
                    };
                    let (snap_name, _) = ref_smp_snapshot_names(black_box(key), (i & 2) != 0);
                    acc = rot_hash(acc, snap_name.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_smp {
                    let key = if (i & 1) == 0 {
                        Some("chrome_wayland")
                    } else {
                        Some("base:ubuntu_noble")
                    };
                    scratch.clear();
                    append_smp_snapshot_name_into(black_box(key), (i & 2) != 0, &mut scratch);
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 3. GpuSdkError formatter vs Display::to_string
    let iters_gpu = 100_000usize;
    let gpu_errs = sample_gpu_sdk_errors();
    run_abab(
        "gpu_sdk_error_format",
        iters_gpu,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_gpu {
                    let s = black_box(&gpu_errs[i % gpu_errs.len()]).to_string();
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_gpu {
                    scratch.clear();
                    append_gpu_sdk_error_into(
                        black_box(&gpu_errs[i % gpu_errs.len()]),
                        &mut scratch,
                    );
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 4. CapturePipelineError formatter vs Display::to_string
    let iters_cap = 100_000usize;
    let cap_errs = sample_capture_pipeline_errors();
    run_abab(
        "capture_pipeline_error_fmt",
        iters_cap,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_cap {
                    let s = black_box(&cap_errs[i % cap_errs.len()]).to_string();
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_cap {
                    scratch.clear();
                    append_capture_pipeline_error_into(
                        black_box(&cap_errs[i % cap_errs.len()]),
                        &mut scratch,
                    );
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 5. dev_acceptance run_json (with prefix preservation)
    let iters_acc = 10_000usize;
    let acc_report = run_acceptance_suite();
    let mut base_buf = String::with_capacity(4096);
    run_abab(
        "dev_acceptance_run_json",
        iters_acc,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_acc as u64 {
                    acc_report.write_report_with_runs_json_into(black_box(i), &mut base_buf);
                    base_buf.insert_str(0, "acceptance suite failed: ");
                    acc = rot_hash(acc, base_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_acc as u64 {
                    scratch.clear();
                    scratch.push_str("acceptance suite failed: ");
                    append_acceptance_report_json_into(
                        black_box(&acc_report),
                        Some(black_box(i)),
                        &mut scratch,
                    );
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 6. dev_acceptance status_json (None branch)
    let iters_st = 50_000usize;
    run_abab(
        "dev_acceptance_status_none",
        iters_st,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_st as u64 {
                    write_status_json_into(None, black_box(i), &mut base_buf);
                    acc = rot_hash(acc, base_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_st as u64 {
                    scratch.clear();
                    append_acceptance_status_json_into(None, black_box(i), &mut scratch);
                    acc = rot_hash(acc, scratch.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );
}
