use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::time_sync_policy::{
    ClockGuardDecision, ClockSample, DEFAULT_BUILD_TIME_FLOOR_SEC, GuestClockMode, GuestClockState,
    MAX_SLEW_PPM, PeerId, RtcHoldover, SampleRejectReason, TIME_SYNC_MAGIC, TimeSyncArbiter,
    TimeSyncConfig, TimeSyncPolicy, run_selftest, status_json,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

const HOST_2026_MS: i64 = 1_767_225_600_000; // 2026-01-01T00:00:00Z

#[test]
fn anti_rollback_pre_build_1970_and_far_future_2500_spoof_rejection() {
    let mut arbiter = TimeSyncArbiter::new(TimeSyncPolicy::default());

    // Stratum 0 (Kiss-o'-Death) and Stratum 16 must be rejected before buffering.
    assert_eq!(
        arbiter.submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: 10,
            rtt_ms: 15,
            stratum: 0,
            received_mono_ms: 1_000,
        }),
        Err(SampleRejectReason::InvalidStratum)
    );
    assert_eq!(
        arbiter.submit_sample(ClockSample {
            peer_id: PeerId(2),
            offset_ms: 10,
            rtt_ms: 15,
            stratum: 16,
            received_mono_ms: 1_000,
        }),
        Err(SampleRejectReason::InvalidStratum)
    );

    // High RTT (> 2,000 ms) discarded.
    assert_eq!(
        arbiter.submit_sample(ClockSample {
            peer_id: PeerId(3),
            offset_ms: 10,
            rtt_ms: 2_500,
            stratum: 2,
            received_mono_ms: 1_000,
        }),
        Err(SampleRejectReason::HighRtt)
    );
    assert_eq!(arbiter.peer_count(), 0);

    // 1970 rollback attack (offset pulls Unix time below DEFAULT_BUILD_TIME_FLOOR_SEC).
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: -HOST_2026_MS, // pushes target to 0 sec (1970)
            rtt_ms: 12,
            stratum: 1,
            received_mono_ms: 1_100,
        })
        .unwrap();
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 2_000),
        ClockGuardDecision::RejectedAntiRollback {
            proposed_unix_sec: 0,
            floor_unix_sec: DEFAULT_BUILD_TIME_FLOOR_SEC,
        }
    );

    // Year-2500 spoof jump (> DEFAULT_MAX_SANE_UNIX_SEC = 2100).
    arbiter.clear_samples();
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: 16_000_000_000_000,
            rtt_ms: 12,
            stratum: 1,
            received_mono_ms: 2_100,
        })
        .unwrap();
    assert!(matches!(
        arbiter.evaluate(HOST_2026_MS, 2_500),
        ClockGuardDecision::RejectedFarFuture { .. }
    ));

    let tel = arbiter.telemetry();
    assert_eq!(tel.rejected_kod, 2);
    assert_eq!(tel.rejected_high_rtt, 1);
    assert_eq!(tel.rejected_rollback, 1);
    assert_eq!(tel.rejected_far_future, 1);
}

#[test]
fn multi_peer_median_outlier_rejection_single_peer_denial_and_quorum_step() {
    let mut arbiter = TimeSyncArbiter::new(TimeSyncPolicy::default());

    // Two honest peers (+120 ms, +140 ms) + one rogue peer (+1,200,000 ms) -> median selects +140 ms!
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: 120,
            rtt_ms: 18,
            stratum: 1,
            received_mono_ms: 5_000,
        })
        .unwrap();
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(2),
            offset_ms: 140,
            rtt_ms: 22,
            stratum: 2,
            received_mono_ms: 5_000,
        })
        .unwrap();
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(3),
            offset_ms: 1_200_000,
            rtt_ms: 35,
            stratum: 2,
            received_mono_ms: 5_000,
        })
        .unwrap();

    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 6_000),
        ClockGuardDecision::Slew {
            rate_ppm: 140,
            remaining_ms: 140,
        }
    );

    // Single uncorroborated large jump (> 60s) must be rejected fail-closed.
    arbiter.clear_samples();
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(10),
            offset_ms: 600_000,
            rtt_ms: 15,
            stratum: 1,
            received_mono_ms: 7_000,
        })
        .unwrap();
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 7_500),
        ClockGuardDecision::RejectedUncorroboratedJump {
            proposed_offset_ms: 600_000,
            agreeing_peers: 1,
            required_peers: 2,
        }
    );

    // Second agreeing peer satisfies quorum -> StepForward approved cleanly.
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(11),
            offset_ms: 600_400,
            rtt_ms: 19,
            stratum: 1,
            received_mono_ms: 7_500,
        })
        .unwrap();
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 8_000),
        ClockGuardDecision::StepForward {
            delta_ms: 600_200,
            target_unix_ms: HOST_2026_MS + 600_200,
        }
    );

    // Backward jump within floor: rejected unless allow_backward_step_on_quorum = true.
    arbiter.clear_samples();
    let back_ms = -120_000;
    for peer in [20, 21] {
        arbiter
            .submit_sample(ClockSample {
                peer_id: PeerId(peer),
                offset_ms: back_ms,
                rtt_ms: 14,
                stratum: 1,
                received_mono_ms: 9_000,
            })
            .unwrap();
    }
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 9_100),
        ClockGuardDecision::RejectedBackwardStep {
            proposed_offset_ms: back_ms,
        }
    );

    let mut pol = arbiter.policy();
    pol.allow_backward_step_on_quorum = true;
    arbiter.set_policy(pol);
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 9_200),
        ClockGuardDecision::StepBackwardAllowed {
            delta_ms: back_ms,
            target_unix_ms: HOST_2026_MS + back_ms,
        }
    );

    // Even with allow_backward_step_on_quorum = true, anti-rollback floor is STILL absolute!
    arbiter.clear_samples();
    for peer in [20, 21] {
        arbiter
            .submit_sample(ClockSample {
                peer_id: PeerId(peer),
                offset_ms: -4_000_000_000_000,
                rtt_ms: 14,
                stratum: 1,
                received_mono_ms: 9_500,
            })
            .unwrap();
    }
    assert!(matches!(
        arbiter.evaluate(HOST_2026_MS, 9_600),
        ClockGuardDecision::RejectedAntiRollback { .. }
    ));
}

#[test]
fn small_offset_smooth_slew_bounds_stale_pruning_and_airgap_ntp_block() {
    let mut arbiter = TimeSyncArbiter::new(TimeSyncPolicy::default());
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: 0,
            rtt_ms: 10,
            stratum: 1,
            received_mono_ms: 1_000,
        })
        .unwrap();
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 1_500),
        ClockGuardDecision::InSync
    );

    // Negative offset within slew_threshold_ms -> smooth negative PPM slew bounded >= -500 ppm.
    arbiter
        .submit_sample(ClockSample {
            peer_id: PeerId(1),
            offset_ms: -420,
            rtt_ms: 10,
            stratum: 1,
            received_mono_ms: 2_000,
        })
        .unwrap();
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 2_500),
        ClockGuardDecision::Slew {
            rate_ppm: -420,
            remaining_ms: -420,
        }
    );

    // Sample ages past max_sample_age_ms (600_000 ms) -> NoValidSamples.
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 700_000),
        ClockGuardDecision::NoValidSamples
    );

    // Airgap blocks both new samples and evaluation cleanly.
    let mut air = arbiter.policy();
    air.airgap_block_ntp = true;
    arbiter.set_policy(air);
    assert_eq!(
        arbiter.submit_sample(ClockSample {
            peer_id: PeerId(2),
            offset_ms: 50,
            rtt_ms: 10,
            stratum: 1,
            received_mono_ms: 700_100,
        }),
        Err(SampleRejectReason::AirgapActive)
    );
    assert_eq!(
        arbiter.evaluate(HOST_2026_MS, 700_200),
        ClockGuardDecision::BlockedByAirgap
    );
}

#[test]
fn offline_rtc_holdover_drift_learning_and_sub_ms_accumulation() {
    let mut rtc = RtcHoldover::default();
    assert!(rtc.learn_interval(5_000, 1).is_err());

    // Over 100s (100_000 ms), true reference gained +25 ms ahead of raw TSC -> +250 ppm!
    let learned = rtc.learn_interval(100_000, 25).unwrap();
    assert_eq!(learned, 250);
    assert!(learned.abs() <= MAX_SLEW_PPM);

    // Second interval with +21 ms over 100s (+210 ppm) EWMA-smooths: (250*3 + 210)/4 = 240 ppm.
    let smoothed = rtc.learn_interval(100_000, 21).unwrap();
    assert_eq!(smoothed, 240);

    // Reset to +250 ppm and feed 1,000 small 1,000 ms ticks -> exact +250 ms accumulated!
    let mut exact = RtcHoldover::new(250);
    let mut total_ms = 0u64;
    for _ in 0..1_000 {
        total_ms += exact.compensate_elapsed_ms(1_000);
    }
    assert_eq!(total_ms, 1_000_250);
}

#[test]
fn container_snapshot_resume_clock_modes_and_strict_monotonic_invariant() {
    let sec_ns = 1_000_000_000i64;
    let host_start_wall = 1_767_225_600 * sec_ns;
    let stale_14h_wall = host_start_wall - 14 * 3600 * sec_ns;

    // 1. FollowHostSmoothSlew avoids jumping a 14-hour stale snapshot forward in one tick.
    let mut smooth = GuestClockState::new(
        GuestClockMode::FollowHostSmoothSlew {
            max_catchup_rate_ppm: 100_000, // +10%
            max_single_step_ms: 200,
        },
        stale_14h_wall,
        1_000_000,
    );
    let s1 = smooth.advance(host_start_wall + sec_ns, sec_ns as u64);
    assert!(!s1.jumped);
    assert!(s1.catchup_active);
    assert_eq!(s1.new_mono_ns, 1_001_000_000);
    // 1s tick + 100ms bonus catchup = 1.1s wall delta instead of +14 hours!
    assert_eq!(s1.applied_wall_delta_ns, 1_100_000_000);
    assert!(s1.remaining_skew_ms > 50_000_000);

    // Small skew (200ms) converges fully inside 3 seconds at 10% rate without jumping!
    let mut near = GuestClockState::new(
        GuestClockMode::FollowHostSmoothSlew {
            max_catchup_rate_ppm: 100_000,
            max_single_step_ms: 200,
        },
        host_start_wall - 200_000_000,
        0,
    );
    let mut prev_mono = 0u64;
    for t in 1..=3 {
        let step = near.advance(host_start_wall + t * sec_ns, sec_ns as u64);
        assert!(step.new_mono_ns > prev_mono);
        assert!(!step.jumped);
        prev_mono = step.new_mono_ns;
    }
    let settled = near.advance(host_start_wall + 4 * sec_ns, sec_ns as u64);
    assert_eq!(settled.remaining_skew_ms, 0);
    assert!(!settled.catchup_active);

    // 2. ImmediateHostSync steps ephemeral TLS guest directly to host wall time cleanly.
    let mut imm = GuestClockState::new(GuestClockMode::ImmediateHostSync, stale_14h_wall, 50_000);
    let step_imm = imm.advance(host_start_wall, 10_000_000);
    assert!(step_imm.jumped);
    assert_eq!(step_imm.new_wall_ns, host_start_wall);
    assert_eq!(step_imm.remaining_skew_ms, 0);
    assert_eq!(step_imm.new_mono_ns, 10_050_000);

    // 3. FrozenDeterministic locks guest wall clock for Track F builds while advancing mono_ns!
    let build_epoch = 1_760_000_000i64;
    let mut frozen = GuestClockState::new(
        GuestClockMode::FrozenDeterministic {
            fixed_unix_sec: build_epoch,
        },
        stale_14h_wall,
        100,
    );
    for tick in 1..=5u64 {
        let st = frozen.advance(host_start_wall + (tick as i64) * sec_ns, sec_ns as u64);
        assert_eq!(st.new_wall_ns, build_epoch * sec_ns);
        assert_eq!(st.applied_wall_delta_ns, 0);
        assert_eq!(st.new_mono_ns, 100 + tick * (sec_ns as u64));
    }
}

#[test]
fn crntim01_codec_roundtrip_all_modes_and_fail_closed_tamper_recovery() {
    let configs = [
        TimeSyncConfig {
            policy: TimeSyncPolicy {
                build_time_floor_sec: 1_750_000_000,
                max_sane_unix_sec: 4_000_000_000,
                slew_threshold_ms: 400,
                large_step_threshold_ms: 45_000,
                max_rtt_ms: 1_500,
                max_sample_age_ms: 300_000,
                min_quorum_for_large_step: 3,
                allow_backward_step_on_quorum: true,
                allow_single_peer_override: false,
                airgap_block_ntp: true,
            },
            rtc_drift_ppm: -125,
            default_guest_mode: GuestClockMode::FollowHostSmoothSlew {
                max_catchup_rate_ppm: 75_000,
                max_single_step_ms: 300,
            },
        },
        TimeSyncConfig {
            policy: TimeSyncPolicy::default(),
            rtc_drift_ppm: 320,
            default_guest_mode: GuestClockMode::ImmediateHostSync,
        },
        TimeSyncConfig {
            policy: TimeSyncPolicy::default(),
            rtc_drift_ppm: 0,
            default_guest_mode: GuestClockMode::FrozenDeterministic {
                fixed_unix_sec: 1_740_000_000,
            },
        },
    ];

    for cfg in &configs {
        let bytes = cfg.encode();
        assert_eq!(&bytes[..8], &TIME_SYNC_MAGIC);
        let (decoded, err) = TimeSyncConfig::decode_or_default(&bytes);
        assert_eq!(err, None);
        assert_eq!(&decoded, cfg);

        // Truncated, extended, wrong magic, wrong version, reserved != 0, and bit-flips fail closed.
        assert!(TimeSyncConfig::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(TimeSyncConfig::decode(&extra).is_err());

        for pos in [0usize, 8, 9, 10, 54, 55, 60, bytes.len() - 1] {
            let mut flipped = bytes.clone();
            flipped[pos] ^= 0x01;
            let (fallback, err) = TimeSyncConfig::decode_or_default(&flipped);
            assert!(err.is_some(), "bit flip at {pos} must fail closed");
            assert_eq!(fallback, TimeSyncConfig::default());
        }
    }
}

#[test]
fn hot_path_zero_heap_allocations_over_five_thousand_evaluations() {
    let mut arbiter = TimeSyncArbiter::new(TimeSyncPolicy::default());
    let mut holdover = RtcHoldover::new(180);
    let mut guest = GuestClockState::new(
        GuestClockMode::default(),
        (HOST_2026_MS - 30_000) * 1_000_000,
        1_000_000,
    );

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let peer = PeerId(((i % 4) + 1) as u32);
            let mono = (i + 1) * 100;
            let _ = arbiter.submit_sample(ClockSample {
                peer_id: peer,
                offset_ms: 120 + ((i % 40) as i64),
                rtt_ms: 15,
                stratum: 1,
                received_mono_ms: mono,
            });
            let _ = arbiter.evaluate(HOST_2026_MS + (mono as i64), mono);
            let _ = holdover.compensate_elapsed_ms(100);
            let _ = guest.advance((HOST_2026_MS + (mono as i64)) * 1_000_000, 100_000_000);
        }
    });

    assert_eq!(
        allocs, 0,
        "time sync hot path must perform 0 heap allocations"
    );
}

#[test]
fn selftest_and_status_json_report_expected_fields() {
    let (ok, selftest) = run_selftest();
    assert!(ok, "time_sync_policy selftest failed: {selftest}");
    assert!(selftest.contains("\"passed\":true"));
    assert!(selftest.contains("\"crntim01_ok\":true"));

    let arbiter = TimeSyncArbiter::default();
    let holdover = RtcHoldover::new(-45);
    let status = status_json(&arbiter, &holdover, GuestClockMode::default());
    assert!(status.contains("\"slew_threshold_ms\":500"));
    assert!(status.contains("\"rtc_drift_ppm\":-45"));
    assert!(status.contains("\"default_guest_mode\":\"follow_host_smooth_slew\""));
}
