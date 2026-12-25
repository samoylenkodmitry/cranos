use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::app_watchdog_policy::{
    APP_WATCHDOG_MAGIC, AnomalyKind, AppHealthSample, AppId, AppRegistration, AppSubjectKind,
    AppWatchdogEngine, ContainmentAction, ContainmentState, DEFAULT_BG_THROTTLE_CAP_PERMILLE,
    WatchdogCodecError, WatchdogPolicyConfig, compute_energy_impact, decode_policy,
    decode_policy_or_default, encode_policy, run_selftest,
};

struct CountingAlloc;

static TRACKED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static TRACKED_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn sample_with_cpu(app_id: AppId, ts: u64, cpu_permille: u16, rss_kib: u64) -> AppHealthSample {
    AppHealthSample {
        app_id,
        timestamp_ms: ts,
        cpu_permille,
        gpu_permille: 0,
        rss_kib,
        nvme_iops: 0,
        net_kib_per_sec: 0,
        wakeups_per_sec: 10,
        ms_since_last_ping_ack: 15,
    }
}

#[test]
fn energy_impact_scoring_app_nap_dwell_hysteresis_and_instant_refocus() {
    // Deterministic integer Energy Impact bounds and monotonicity (0..=1000, zero floats).
    let idle = compute_energy_impact(&AppHealthSample {
        app_id: AppId(1),
        timestamp_ms: 1_000,
        cpu_permille: 0,
        gpu_permille: 0,
        rss_kib: 64 * 1024,
        nvme_iops: 0,
        net_kib_per_sec: 0,
        wakeups_per_sec: 0,
        ms_since_last_ping_ack: 0,
    });
    let medium = compute_energy_impact(&AppHealthSample {
        app_id: AppId(1),
        timestamp_ms: 2_000,
        cpu_permille: 500,
        gpu_permille: 500,
        rss_kib: 128 * 1024,
        nvme_iops: 2_000,
        net_kib_per_sec: 10_000,
        wakeups_per_sec: 1_000,
        ms_since_last_ping_ack: 0,
    });
    let saturated = compute_energy_impact(&AppHealthSample {
        app_id: AppId(1),
        timestamp_ms: 3_000,
        cpu_permille: 2_000,
        gpu_permille: 2_000,
        rss_kib: 256 * 1024,
        nvme_iops: 50_000,
        net_kib_per_sec: 500_000,
        wakeups_per_sec: 50_000,
        ms_since_last_ping_ack: 0,
    });
    assert_eq!(idle.value(), 0);
    assert_eq!(medium.value(), 500);
    assert_eq!(saturated.value(), 1_000);

    let mut engine = AppWatchdogEngine::default();
    let fg = AppId(10);
    let bg = AppId(20);
    engine
        .register_app(AppRegistration {
            app_id: fg,
            kind: AppSubjectKind::ForegroundFocusedApp,
            has_unsaved_work: false,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: bg,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: true,
        })
        .unwrap();

    // Brief 4-sample background CPU burst (< default 5 dwell) is ignored, then cools down.
    for tick in 1u64..=4 {
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(bg, tick * 1_000, 900, 100 * 1024))
            .unwrap();
        assert_eq!(eval.action, ContainmentAction::None);
        assert_eq!(eval.state, ContainmentState::Normal);
    }
    let calm = engine
        .ingest_sample_and_evaluate(&sample_with_cpu(bg, 5_000, 50, 100 * 1024))
        .unwrap();
    assert_eq!(calm.action, ContainmentAction::None);
    assert_eq!(engine.app_summary(bg).unwrap().runaway_dwell, 0);

    // Sustained runaway escalates: samples 1..4 None -> 5..9 ThrottleCpuQuota -> 10 SuspendPreserveState!
    for step in 1u64..=12 {
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(
                bg,
                10_000 + step * 1_000,
                800,
                100 * 1024,
            ))
            .unwrap();
        match step {
            1..=4 => assert_eq!(eval.action, ContainmentAction::None),
            5..=9 => assert_eq!(
                eval.action,
                ContainmentAction::ThrottleCpuQuota {
                    cap_permille: DEFAULT_BG_THROTTLE_CAP_PERMILLE,
                    anomaly: AnomalyKind::BackgroundCpuRunaway,
                }
            ),
            10 => assert_eq!(
                eval.action,
                ContainmentAction::SuspendPreserveState {
                    anomaly: AnomalyKind::BackgroundCpuRunaway,
                }
            ),
            _ => {
                // Unsaved BackgroundUserApp is NEVER silently killed; only WarnOwner.
                assert!(matches!(eval.action, ContainmentAction::WarnOwner { .. }));
                assert_eq!(eval.state, ContainmentState::SuspendedPreserveState);
            }
        }
    }

    // Returning interactive focus immediately restores full unthrottled quota!
    assert_eq!(
        engine.set_focused(bg),
        Ok(ContainmentAction::RestoreFullQuota)
    );
    let summary = engine.app_summary(bg).unwrap();
    assert_eq!(summary.kind, AppSubjectKind::ForegroundFocusedApp);
    assert_eq!(summary.state, ContainmentState::Normal);
    assert_eq!(
        engine.app_summary(fg).unwrap().kind,
        AppSubjectKind::BackgroundUserApp
    );

    // Battery strict mode applies tighter CPU threshold & throttle cap on background apps.
    engine.set_on_battery(true);
    let mut saw_battery_throttle = false;
    for step in 1u64..=5 {
        // 300 permille is below AC threshold (350) but above battery-strict threshold (262).
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(
                fg,
                30_000 + step * 1_000,
                300,
                100 * 1024,
            ))
            .unwrap();
        if let ContainmentAction::ThrottleCpuQuota { cap_permille, .. } = eval.action {
            assert!(cap_permille < DEFAULT_BG_THROTTLE_CAP_PERMILLE);
            saw_battery_throttle = true;
        }
    }
    assert!(saw_battery_throttle);
}

#[test]
fn eight_window_monotonic_leak_slope_vs_gc_sawtooth_and_foreground_hang() {
    let mut engine = AppWatchdogEngine::default();
    let sawtooth_app = AppId(100);
    let leaking_app = AppId(101);
    let fg_app = AppId(102);
    let eph_app = AppId(103);

    engine
        .register_app(AppRegistration {
            app_id: sawtooth_app,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: false,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: leaking_app,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: true,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: fg_app,
            kind: AppSubjectKind::ForegroundFocusedApp,
            has_unsaved_work: true,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: eph_app,
            kind: AppSubjectKind::EphemeralSandbox,
            has_unsaved_work: false,
        })
        .unwrap();

    // 40 samples of GC sawtooth oscillation -> ZERO false positive leak detections!
    for i in 0u64..40 {
        let cycle_mb = 100 + (i % 4) * 32;
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(
                sawtooth_app,
                (i + 1) * 1_000,
                20,
                cycle_mb * 1024,
            ))
            .unwrap();
        assert_eq!(
            eval.leak_slope_kib_per_sample, 0,
            "GC sawtooth sample #{i} falsely flagged as memory leak"
        );
        assert_eq!(eval.detected_anomaly, None);
    }

    // 14 samples of true monotonic 8 MiB/sample leak -> flagged starting at sample #8, throttled after dwell.
    let mut saw_leak_throttle = false;
    for i in 0u64..14 {
        let rss_kib = (128 + i * 8) * 1024;
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(leaking_app, (i + 1) * 1_000, 30, rss_kib))
            .unwrap();
        if i < 7 {
            assert_eq!(eval.leak_slope_kib_per_sample, 0);
        } else {
            assert_eq!(eval.leak_slope_kib_per_sample, 8 * 1024);
            assert_eq!(
                eval.detected_anomaly,
                Some(AnomalyKind::SustainedMemoryLeakSlope)
            );
        }
        if matches!(
            eval.action,
            ContainmentAction::ThrottleCpuQuota {
                anomaly: AnomalyKind::SustainedMemoryLeakSlope,
                ..
            }
        ) {
            saw_leak_throttle = true;
        }
    }
    assert!(saw_leak_throttle);

    // Hung foreground UI emits strictly PromptOwnerForceQuit and NEVER throttles/suspends/kills!
    let fg_hang = engine
        .ingest_sample_and_evaluate(&AppHealthSample {
            app_id: fg_app,
            timestamp_ms: 50_000,
            cpu_permille: 1_000,
            gpu_permille: 900,
            rss_kib: 512 * 1024,
            nvme_iops: 3_000,
            net_kib_per_sec: 10_000,
            wakeups_per_sec: 2_000,
            ms_since_last_ping_ack: 7_500,
        })
        .unwrap();
    assert_eq!(
        fg_hang.action,
        ContainmentAction::PromptOwnerForceQuit { hung_for_ms: 7_500 }
    );
    assert_eq!(fg_hang.state, ContainmentState::Normal);

    // EphemeralSandbox leaking past 2 GiB hard ceiling receives TerminateEphemeralSandbox.
    let mut terminated = false;
    for i in 0u64..8 {
        let rss_kib = (2 * 1024 + i * 16) * 1024;
        let eval = engine
            .ingest_sample_and_evaluate(&sample_with_cpu(eph_app, 60_000 + i * 1_000, 100, rss_kib))
            .unwrap();
        if eval.action
            == (ContainmentAction::TerminateEphemeralSandbox {
                anomaly: AnomalyKind::SustainedMemoryLeakSlope,
            })
        {
            terminated = true;
            assert_eq!(eval.state, ContainmentState::Terminated);
        }
    }
    assert!(terminated);
}

#[test]
fn hot_path_zero_allocations_over_5000_evaluations() {
    let mut engine = AppWatchdogEngine::default();
    for id in 1u64..=16 {
        let kind = match id % 4 {
            0 => AppSubjectKind::SystemEssential,
            1 => AppSubjectKind::ForegroundFocusedApp,
            2 => AppSubjectKind::BackgroundUserApp,
            _ => AppSubjectKind::EphemeralSandbox,
        };
        engine
            .register_app(AppRegistration {
                app_id: AppId(id),
                kind,
                has_unsaved_work: id % 2 == 0,
            })
            .unwrap();
    }

    // Touch thread-local flag before enabling strict zero-allocation tracking.
    TRACK_THIS_THREAD.with(|active| active.set(false));
    let before_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst);
    let before_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst);

    TRACK_THIS_THREAD.with(|active| active.set(true));
    for tick in 0u64..5_000 {
        let id = AppId((tick % 16) + 1);
        let sample = AppHealthSample {
            app_id: id,
            timestamp_ms: 1_000 + tick * 50,
            cpu_permille: ((tick * 37) % 1_001) as u16,
            gpu_permille: ((tick * 19) % 1_001) as u16,
            rss_kib: 64 * 1024 + ((tick % 16) * 1_024),
            nvme_iops: ((tick * 97) % 4_500) as u32,
            net_kib_per_sec: ((tick * 13) % 12_000) as u32,
            wakeups_per_sec: ((tick * 29) % 2_500) as u32,
            ms_since_last_ping_ack: if tick % 100 == 0 { 6_000 } else { 15 },
        };
        let _ = engine.ingest_sample_and_evaluate(&sample).unwrap();
    }
    TRACK_THIS_THREAD.with(|active| active.set(false));

    let alloc_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst) - before_calls;
    let alloc_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst) - before_bytes;
    assert_eq!(engine.stats().samples_evaluated, 5_000);
    assert_eq!(
        alloc_calls, 0,
        "hot-path ingest_sample_and_evaluate allocated {alloc_calls} times ({alloc_bytes} bytes)"
    );
    assert_eq!(alloc_bytes, 0);
}

#[test]
fn adversarial_1600_immunity_probes_and_crnwat01_codec_tamper() {
    let mut engine = AppWatchdogEngine::default();
    engine.set_on_battery(true);

    let sys = AppId(1);
    let vr = AppId(2);
    let fg = AppId(3);
    let bg_unsaved = AppId(4);
    let eph_unsaved = AppId(5);

    for (app_id, kind, has_unsaved_work) in [
        (sys, AppSubjectKind::SystemEssential, false),
        (vr, AppSubjectKind::ActiveVrApp, false),
        (fg, AppSubjectKind::ForegroundFocusedApp, true),
        (bg_unsaved, AppSubjectKind::BackgroundUserApp, true),
        (eph_unsaved, AppSubjectKind::EphemeralSandbox, true),
    ] {
        engine
            .register_app(AppRegistration {
                app_id,
                kind,
                has_unsaved_work,
            })
            .unwrap();
    }

    // 1,600 adversarial extreme-stress probes -> ZERO forbidden kills or throttles of protected classes!
    let mut tested = 0u32;
    for i in 0u32..1_600 {
        tested += 1;
        let target = match i % 5 {
            0 => sys,
            1 => vr,
            2 => fg,
            3 => bg_unsaved,
            _ => eph_unsaved,
        };
        let eval = engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: target,
                timestamp_ms: 1_000 + u64::from(i) * 200,
                cpu_permille: 1_000,
                gpu_permille: 1_000,
                rss_kib: 1024 * 1024 + u64::from(i) * 16_384,
                nvme_iops: 10_000,
                net_kib_per_sec: 50_000,
                wakeups_per_sec: 10_000,
                ms_since_last_ping_ack: 15_000,
            })
            .unwrap();

        match eval.kind {
            AppSubjectKind::SystemEssential | AppSubjectKind::ActiveVrApp => {
                assert_eq!(eval.state, ContainmentState::Normal);
                assert!(
                    matches!(
                        eval.action,
                        ContainmentAction::None | ContainmentAction::WarnOwner { .. }
                    ),
                    "protected class {:?} received forbidden action {:?}",
                    eval.kind,
                    eval.action
                );
            }
            AppSubjectKind::ForegroundFocusedApp => {
                assert_eq!(eval.state, ContainmentState::Normal);
                assert!(
                    matches!(eval.action, ContainmentAction::PromptOwnerForceQuit { .. }),
                    "hung foreground app received forbidden action {:?}",
                    eval.action
                );
            }
            AppSubjectKind::BackgroundUserApp | AppSubjectKind::EphemeralSandbox => {
                // Both have has_unsaved_work == true, so NEITHER may ever be silently terminated!
                assert!(
                    !matches!(
                        eval.action,
                        ContainmentAction::TerminateEphemeralSandbox { .. }
                    ),
                    "unsaved app {:?} was silently terminated!",
                    eval.app_id
                );
            }
        }
    }
    assert_eq!(tested, 1_600);
    assert_eq!(engine.stats().ephemeral_terminations, 0);

    // CRNWAT01 binary codec exact round-trip + every-byte bit-flip tamper rejection!
    let custom = WatchdogPolicyConfig {
        app_nap_enabled: true,
        bg_cpu_threshold_permille: 420,
        runaway_dwell_samples: 6,
        hang_threshold_ms: 7_500,
        leak_slope_kib_per_sample: 8_192,
        battery_strict_mode: false,
        bg_throttle_cap_permille: 125,
        disk_thrash_iops: 3_500,
        energy_drain_threshold: 750,
        ephemeral_hard_rss_kib: 3 * 1024 * 1024,
    };
    let encoded = encode_policy(&custom).expect("encode CRNWAT01");
    assert_eq!(&encoded[..8], &APP_WATCHDOG_MAGIC);
    assert_eq!(decode_policy(&encoded), Ok(custom));

    for idx in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[idx] ^= 0x01;
        assert!(
            decode_policy(&flipped).is_err(),
            "CRNWAT01 byte {idx} bit flip was not rejected"
        );
        let (fallback, was_corrupt) = decode_policy_or_default(&flipped);
        assert!(was_corrupt);
        assert_eq!(fallback, WatchdogPolicyConfig::default());
    }
    assert_eq!(
        decode_policy(&encoded[..10]),
        Err(WatchdogCodecError::Truncated)
    );
}

#[test]
fn selftest_report_passes_all_app_watchdog_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "app_watchdog_policy selftest failed: {report:?}"
    );
    assert!(report.energy_scoring_verified);
    assert!(report.app_nap_and_refocus_verified);
    assert!(report.leak_slope_detector_verified);
    assert!(report.safety_invariants_verified);
    assert!(report.adversarial_probes_tested >= 1_500);
    assert_eq!(report.forbidden_containment_actions, 0);
    assert!(report.codec_roundtrip_verified);
}
