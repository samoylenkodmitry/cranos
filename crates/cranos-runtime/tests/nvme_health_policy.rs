use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::nvme_health_policy::{
    CriticalWarningFlags, DriveHealthTier, DriveId, DriveProtectionAction, MAX_NVME_DRIVES,
    NVME_CODEC_LEN, NVME_CODEC_MAGIC, NvmeHealthError, NvmeHealthMonitor, NvmeHealthPolicyConfig,
    NvmeSmartSample, run_selftest,
};

struct CountingAlloc;

static THREAD_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static THREAD_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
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
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn thermal_hysteresis_multi_drive_and_log_page_parsing() {
    let mut monitor = NvmeHealthMonitor::new();
    let d0 = DriveId(0);
    let d1 = DriveId(1);

    // Baseline both drives as healthy.
    let e0 = monitor
        .ingest_smart_sample(NvmeSmartSample::healthy_default(d0, 10))
        .unwrap();
    let e1 = monitor
        .ingest_smart_sample(NvmeSmartSample::healthy_default(d1, 10))
        .unwrap();
    assert_eq!(e0.tier, DriveHealthTier::Healthy);
    assert_eq!(e1.tier, DriveHealthTier::Healthy);

    // Drive 0 walks 69 -> 70 (throttle) -> 80 (critical pause) -> 76 (critical held)
    // -> 68 (warning throttle held above 64) -> 65 (held) -> 64 (cleared).
    let steps = [
        (20, 69, DriveHealthTier::Healthy, false, false),
        (30, 70, DriveHealthTier::ThermalThrottleActive, true, false),
        (40, 80, DriveHealthTier::CriticalFailureImminent, true, true),
        (50, 76, DriveHealthTier::CriticalFailureImminent, true, true),
        (60, 68, DriveHealthTier::ThermalThrottleActive, true, false),
        (70, 65, DriveHealthTier::ThermalThrottleActive, true, false),
        (80, 64, DriveHealthTier::Healthy, false, false),
    ];

    for (ts, temp, expected_tier, expect_throttle, expect_pause) in steps {
        let mut s = NvmeSmartSample::healthy_default(d0, ts);
        s.composite_temp_c = temp;
        let eval = monitor.ingest_smart_sample(s).unwrap();
        assert_eq!(eval.tier, expected_tier, "temp={temp}");
        assert_eq!(
            eval.actions
                .contains(DriveProtectionAction::ThrottleBackgroundWrites),
            expect_throttle,
            "throttle mismatch at temp={temp}"
        );
        assert_eq!(
            eval.actions
                .contains(DriveProtectionAction::PauseAllNonEssentialIo),
            expect_pause,
            "pause mismatch at temp={temp}"
        );
        assert_eq!(eval.throttle_release_temp_c, 64);
    }

    // Drive 1 stays independently healthy through Drive 0's thermal spike, and also hits WearAdvisory.
    let mut s1 = NvmeSmartSample::healthy_default(d1, 80);
    s1.percentage_used = 85;
    let eval1 = monitor.ingest_smart_sample(s1).unwrap();
    assert_eq!(eval1.tier, DriveHealthTier::WearAdvisory);
    assert!(eval1.actions.is_empty());

    // Verify NVMe Admin Log Page 0x02 raw binary decoder maps fields accurately.
    let mut page = [0u8; 512];
    page[0] = CriticalWarningFlags::SPARE_BELOW_THRESHOLD.bits();
    page[1..3].copy_from_slice(&(345u16).to_le_bytes()); // 345 K = 72 C
    page[3] = 8; // 8% spare
    page[4] = 10; // 10% threshold
    page[5] = 92; // 92% worn
    page[48..64].copy_from_slice(&(2_097_152u128).to_le_bytes()); // 2,097,152 * 512,000 B = 1,024,000 MiB
    page[144..160].copy_from_slice(&(4u128).to_le_bytes());
    page[160..176].copy_from_slice(&(2u128).to_le_bytes());

    let parsed = NvmeSmartSample::from_log_page_02(&page, DriveId(5), 500, false).unwrap();
    assert_eq!(parsed.composite_temp_c, 72);
    assert_eq!(parsed.available_spare_pct, 8);
    assert_eq!(parsed.available_spare_threshold_pct, 10);
    assert_eq!(parsed.percentage_used, 92);
    assert_eq!(parsed.host_written_mib, 1_024_000);
    assert_eq!(parsed.unsafe_shutdowns, 4);
    assert_eq!(parsed.media_errors, 2);
}

#[test]
fn critical_warnings_media_errors_spare_exhaustion_and_endurance_write_guard() {
    let mut monitor = NvmeHealthMonitor::new();
    let d_spare = DriveId(10);
    let d_crit = DriveId(11);
    let d_rel = DriveId(12);
    let d_write = DriveId(13);

    // 1. SPARE_BELOW_THRESHOLD + low spare percentage -> SpareDegraded + urgent backup + disable prewarm.
    let mut spare = NvmeSmartSample::healthy_default(d_spare, 100);
    spare.available_spare_pct = 9;
    spare.available_spare_threshold_pct = 10;
    spare.critical_warning = CriticalWarningFlags::SPARE_BELOW_THRESHOLD;
    let ev_spare = monitor.ingest_smart_sample(spare).unwrap();
    assert_eq!(ev_spare.tier, DriveHealthTier::SpareDegraded);
    assert!(
        ev_spare
            .actions
            .contains(DriveProtectionAction::TriggerUrgentBackup)
    );
    assert!(
        ev_spare
            .actions
            .contains(DriveProtectionAction::DisableOptionalPrewarmWrites)
    );
    assert!(
        !ev_spare
            .actions
            .contains(DriveProtectionAction::RemountReadOnlyRecommended)
    );

    // 2. RELIABILITY_DEGRADED -> CriticalFailureImminent + urgent backup + prewarm off.
    let mut rel = NvmeSmartSample::healthy_default(d_rel, 100);
    rel.critical_warning = CriticalWarningFlags::RELIABILITY_DEGRADED;
    let ev_rel = monitor.ingest_smart_sample(rel).unwrap();
    assert_eq!(ev_rel.tier, DriveHealthTier::CriticalFailureImminent);
    assert!(
        ev_rel
            .actions
            .contains(DriveProtectionAction::TriggerUrgentBackup)
    );
    assert!(
        ev_rel
            .actions
            .contains(DriveProtectionAction::DisableOptionalPrewarmWrites)
    );

    // 3. MEDIA_READ_ONLY + media error delta spike -> RemountReadOnlyRecommended.
    let base_crit = NvmeSmartSample::healthy_default(d_crit, 100);
    monitor.ingest_smart_sample(base_crit).unwrap();
    let mut spike = base_crit;
    spike.timestamp_secs = 110;
    spike.media_errors = 6;
    spike.critical_warning = CriticalWarningFlags::MEDIA_READ_ONLY;
    let ev_crit = monitor.ingest_smart_sample(spike).unwrap();
    assert_eq!(ev_crit.tier, DriveHealthTier::CriticalFailureImminent);
    assert_eq!(ev_crit.delta_media_errors, 6);
    assert!(
        ev_crit
            .actions
            .contains(DriveProtectionAction::TriggerUrgentBackup)
    );
    assert!(
        ev_crit
            .actions
            .contains(DriveProtectionAction::DisableOptionalPrewarmWrites)
    );
    assert!(
        ev_crit
            .actions
            .contains(DriveProtectionAction::RemountReadOnlyRecommended)
    );

    // 4. Write-rate guard: attributed 40 GiB/min LLM/snapshot save passes, unattributed 36 GiB/min alerts.
    let mut wr = NvmeSmartSample::healthy_default(d_write, 1_000);
    wr.host_written_mib = 5_000_000;
    monitor.ingest_smart_sample(wr).unwrap();

    wr.timestamp_secs = 1_060;
    wr.host_written_mib = 5_040_000;
    wr.active_user_or_snapshot_write = true;
    let ev_attr = monitor.ingest_smart_sample(wr).unwrap();
    assert_eq!(ev_attr.rolling_unattributed_mib_per_min, 0);
    assert!(ev_attr.rolling_total_mib_per_min >= 40_000);
    assert!(
        !ev_attr
            .actions
            .contains(DriveProtectionAction::AlertExcessiveWriteAmplification)
    );

    for step in 1..=3u64 {
        wr.timestamp_secs = 1_060 + step * 20;
        wr.host_written_mib += 12_000; // 36,000 MiB/min > 24,576 MiB/min cap
        wr.active_user_or_snapshot_write = false;
        let ev_unattr = monitor.ingest_smart_sample(wr).unwrap();
        if step == 3 {
            assert!(
                ev_unattr
                    .actions
                    .contains(DriveProtectionAction::AlertExcessiveWriteAmplification)
            );
            assert!(ev_unattr.rolling_unattributed_mib_per_min > 24_576);
        }
    }

    let snap = monitor.snapshot();
    assert_eq!(snap.tracked_drives, 4);
    assert!(snap.any_urgent_backup_required);
    assert!(snap.any_prewarm_writes_disabled);
    assert!(snap.any_ro_remount_recommended);
    assert_eq!(snap.worst_tier, DriveHealthTier::CriticalFailureImminent);
}

#[test]
fn adversarial_1200_probes_codec_tamper_and_zero_alloc_hot_path() {
    let mut handled_safely = 0usize;

    // A. Invalid policy thresholds rejected fail-closed without mutating live policy.
    let mut monitor = NvmeHealthMonitor::new();
    let baseline_policy = monitor.policy();
    let bad_policies = [
        NvmeHealthPolicyConfig {
            warn_temp_c: 39,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            warn_temp_c: 91,
            critical_temp_c: 100,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            warn_temp_c: 75,
            critical_temp_c: 76,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            critical_temp_c: 106,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            thermal_hysteresis_c: 1,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            warn_temp_c: 40,
            thermal_hysteresis_c: 15,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            wear_warn_pct: 49,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            wear_warn_pct: 101,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            media_error_ro_threshold: 0,
            ..baseline_policy
        },
        NvmeHealthPolicyConfig {
            max_sustained_write_mib_per_min: 64,
            ..baseline_policy
        },
    ];
    for i in 0..300usize {
        let bad = bad_policies[i % bad_policies.len()];
        assert_eq!(
            monitor.set_policy(bad),
            Err(NvmeHealthError::InvalidPolicyThreshold)
        );
        assert_eq!(monitor.policy(), baseline_policy);
        handled_safely += 1;
    }

    // B. Thermal-flap & counter-wrap adversarial stream on DriveId(0).
    let d0 = DriveId(0);
    let mut ts = 100u64;
    let mut written = 5_000u64;
    let mut media_errs = 0u64;
    for i in 0..350usize {
        ts += if i % 7 == 0 { 0 } else { 5 };
        // Flap aggressively between 65..=74 once throttled above 70 -> never clears until <= 64.
        let temp = if i % 3 == 0 {
            70 + (i as i16 % 5)
        } else {
            65 + (i as i16 % 4)
        };
        // Inject periodic counter wraps (decreasing host_written_mib / media_errors / unsafe_shutdowns).
        if i % 19 == 0 {
            written = written.saturating_sub(1_000);
            media_errs = media_errs.saturating_sub(1);
        } else {
            written = written.saturating_add(250);
            if i == 100 {
                media_errs = 2;
            }
        }
        let mut s = NvmeSmartSample::healthy_default(d0, ts);
        s.composite_temp_c = temp;
        s.host_written_mib = written;
        s.media_errors = media_errs;
        let eval = monitor.ingest_smart_sample(s).unwrap();
        assert!(eval.tier >= DriveHealthTier::ThermalThrottleActive);
        if i > 0 && i % 19 == 0 {
            assert!(eval.counter_wrap_detected);
        }
        handled_safely += 1;
    }

    // C. Invalid sample, backward timestamp, and multi-drive table overflow probes.
    let mut multi = NvmeHealthMonitor::new();
    for idx in 0..MAX_NVME_DRIVES {
        multi
            .ingest_smart_sample(NvmeSmartSample::healthy_default(DriveId(idx as u16), 1_000))
            .unwrap();
    }
    for i in 0..350usize {
        let probe = i % 5;
        match probe {
            0 => {
                // Overflow past MAX_NVME_DRIVES fails closed without disturbing existing 8 drives.
                let res = multi.ingest_smart_sample(NvmeSmartSample::healthy_default(
                    DriveId(100 + (i as u16)),
                    1_050,
                ));
                assert_eq!(res, Err(NvmeHealthError::DriveTableFull));
            }
            1 => {
                // Backward timestamp rejected fail-closed.
                let res = multi.ingest_smart_sample(NvmeSmartSample::healthy_default(
                    DriveId(0),
                    999 - (i as u64 % 500),
                ));
                assert_eq!(res, Err(NvmeHealthError::NonMonotonicTimestamp));
            }
            2 => {
                // Bogus spare > 100 rejected fail-closed.
                let mut s = NvmeSmartSample::healthy_default(DriveId(0), 1_100 + i as u64);
                s.available_spare_pct = 101;
                assert_eq!(
                    multi.ingest_smart_sample(s),
                    Err(NvmeHealthError::InvalidSmartSample)
                );
            }
            3 => {
                // Bogus sensor temperature (< -55 or > 250) rejected fail-closed.
                let mut s = NvmeSmartSample::healthy_default(DriveId(0), 1_100 + i as u64);
                s.composite_temp_c = if i % 2 == 0 { -273 } else { 300 };
                assert_eq!(
                    multi.ingest_smart_sample(s),
                    Err(NvmeHealthError::InvalidSmartSample)
                );
            }
            _ => {
                // CRNNVM01 every-byte tamper rejection.
                let frame = NvmeHealthPolicyConfig::default().encode().unwrap();
                let mut corrupt = frame;
                corrupt[i % NVME_CODEC_LEN] ^= 1u8 << (i % 8);
                assert!(NvmeHealthPolicyConfig::decode(&corrupt).is_err());
                let (fallback, ok) = NvmeHealthPolicyConfig::decode_or_default(&corrupt);
                assert!(!ok);
                assert_eq!(fallback, NvmeHealthPolicyConfig::default());
            }
        }
        handled_safely += 1;
    }

    // D. Truncated / reserved-bit CRNNVM01 probes to surpass 1,200 total safe probes.
    let valid_frame = NvmeHealthPolicyConfig::default().encode().unwrap();
    assert_eq!(&valid_frame[0..8], NVME_CODEC_MAGIC);
    for len in 0..250usize {
        if len == NVME_CODEC_LEN {
            let mut bad_reserved = valid_frame;
            bad_reserved[10] |= 0x02;
            assert!(NvmeHealthPolicyConfig::decode(&bad_reserved).is_err());
        } else {
            let mut short = vec![0u8; len];
            let copy_len = len.min(NVME_CODEC_LEN);
            short[..copy_len].copy_from_slice(&valid_frame[..copy_len]);
            assert!(NvmeHealthPolicyConfig::decode(&short).is_err());
        }
        handled_safely += 1;
    }

    assert!(
        handled_safely >= 1_200,
        "expected >= 1,200 probes, got {handled_safely}"
    );

    // E. Zero heap allocation proof across 5,000 ingest_smart_sample calls on the hot path.
    let mut hot = NvmeHealthMonitor::new();
    hot.ingest_smart_sample(NvmeSmartSample::healthy_default(DriveId(0), 1))
        .unwrap();
    hot.ingest_smart_sample(NvmeSmartSample::healthy_default(DriveId(1), 1))
        .unwrap();

    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|active| active.set(true));

    for step in 0..5_000u64 {
        let drive = DriveId((step % 2) as u16);
        let mut s = NvmeSmartSample::healthy_default(drive, 10 + step);
        s.composite_temp_c = if step % 500 < 250 { 74 } else { 58 };
        s.host_written_mib = step * 100;
        let eval = hot.ingest_smart_sample(s).unwrap();
        assert!(eval.throttle_release_temp_c == 64);
    }

    TRACK_THIS_THREAD.with(|active| active.set(false));
    assert_eq!(
        THREAD_ALLOC_CALLS.load(Ordering::SeqCst),
        0,
        "ingest_smart_sample hot path must allocate 0 bytes"
    );
    assert_eq!(
        THREAD_ALLOC_BYTES.load(Ordering::SeqCst),
        0,
        "ingest_smart_sample hot path must allocate 0 bytes"
    );

    // F. Built-in kernel-compatible selftest passes cleanly.
    let selftest = run_selftest();
    assert!(selftest.ok, "selftest failed: {}", selftest.to_json());
}
