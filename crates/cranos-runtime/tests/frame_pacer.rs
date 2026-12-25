use cranos_runtime::frame_pacer::{
    DEFAULT_MAX_LOOKAHEAD_US, DEFAULT_STOP_DECAY_US, DisplayError, DisplayId, DisplaySpec,
    DragMotionCoalescer, FramePacer, GlassLodConfig, GlassLodController, GlassLodTier,
    MAX_PACED_DISPLAYS, P99_INPUT_TO_PRESENT_BUDGET_US, PointerSample, PresentLatencyRing,
    run_selftest,
};

#[test]
fn mixed_refresh_144hz_and_60hz_present_independently_with_zero_cross_throttling() {
    // Reject invalid connectors, out-of-range refresh, and mismatched VRR bounds fail-closed.
    let bad_spec = DisplaySpec {
        id: DisplayId(99),
        connector: String::from(""),
        refresh_mhz: 60_000,
        vrr_range_mhz: None,
        vblank_phase_us: 0,
    };
    assert_eq!(bad_spec.validate(), Err(DisplayError::InvalidConnector));

    let bad_vrr = DisplaySpec {
        id: DisplayId(99),
        connector: String::from("DP-2"),
        refresh_mhz: 144_000,
        vrr_range_mhz: Some([48_000, 120_000]),
        vblank_phase_us: 0,
    };
    assert_eq!(bad_vrr.validate(), Err(DisplayError::InvalidRefreshRate));

    let mut pacer = FramePacer::default();
    let edp = DisplayId(1);
    let hdmi = DisplayId(2);
    pacer
        .add_or_update_display(DisplaySpec {
            id: edp,
            connector: String::from("eDP-1"),
            refresh_mhz: 144_014,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
    pacer
        .add_or_update_display(DisplaySpec {
            id: hdmi,
            connector: String::from("HDMI-A-1"),
            refresh_mhz: 60_000,
            vrr_range_mhz: None,
            vblank_phase_us: 2_200,
        })
        .unwrap();

    // Simulate 1.000 s driving both outputs at 250 us granularity.
    for tick in 1..=4_000u64 {
        let now_us = tick * 250;
        pacer.mark_display_dirty(edp, Some(now_us)).unwrap();
        pacer.mark_display_dirty(hdmi, Some(now_us)).unwrap();
        let _grants = pacer.poll_due_presents(now_us, true);
    }

    let edp_frames = pacer.display(edp).unwrap().presented_frames();
    let hdmi_frames = pacer.display(hdmi).unwrap().presented_frames();
    assert!(
        (143..=145).contains(&edp_frames),
        "expected ~144 frames on 144 Hz eDP-1, got {edp_frames}"
    );
    assert!(
        (59..=61).contains(&hdmi_frames),
        "expected ~60 frames on 60 Hz HDMI-A-1, got {hdmi_frames}"
    );
    assert_eq!(pacer.display(edp).unwrap().missed_vblanks(), 0);
    assert_eq!(pacer.display(hdmi).unwrap().missed_vblanks(), 0);

    // Bounded display count enforced cleanly; removing HDMI leaves eDP cadence uninterrupted.
    for slot in 3..=(MAX_PACED_DISPLAYS as u32) {
        pacer
            .add_or_update_display(DisplaySpec {
                id: DisplayId(slot),
                connector: format!("DP-{slot}"),
                refresh_mhz: 75_000,
                vrr_range_mhz: None,
                vblank_phase_us: 0,
            })
            .unwrap();
    }
    assert_eq!(
        pacer.add_or_update_display(DisplaySpec {
            id: DisplayId(999),
            connector: String::from("DP-overflow"),
            refresh_mhz: 60_000,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        }),
        Err(DisplayError::DisplayLimitExceeded)
    );
    assert!(pacer.remove_display(hdmi));
    assert!(pacer.display(hdmi).is_none());
}

#[test]
fn high_rate_drag_coalescer_absorbs_1000hz_events_with_zero_overshoot_on_reversal_or_stop() {
    let mut coalescer = DragMotionCoalescer::new(DEFAULT_MAX_LOOKAHEAD_US, DEFAULT_STOP_DECAY_US);

    // Reject NaN/Inf samples fail-closed.
    assert_eq!(
        coalescer.push_sample(PointerSample {
            x: f32::NAN,
            y: 10.0,
            timestamp_us: 100,
        }),
        Err(DisplayError::InvalidPointerSample)
    );

    // Ingest 1,000 raw 1000 Hz samples across 1 second while flushing only at 144 Hz vblanks!
    let mut pacer = FramePacer::default();
    let edp = DisplayId(1);
    pacer
        .add_or_update_display(DisplaySpec {
            id: edp,
            connector: String::from("eDP-1"),
            refresh_mhz: 144_014,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();

    let mut prev_x = 100.0f32;
    for ms in 1..=1000u64 {
        let ts = ms * 1_000;
        // Smooth monotonic forward sweep for 1 second (1 px/ms).
        let x = 100.0 + (ms as f32);
        coalescer
            .push_sample(PointerSample {
                x,
                y: 200.0,
                timestamp_us: ts,
            })
            .unwrap();
        pacer.mark_display_dirty(edp, Some(ts)).unwrap();
        for g in pacer.poll_due_presents(ts + 500, true) {
            if let Some(step) = coalescer.flush_for_vblank(g.target_vblank_us, g.frame_budget_us) {
                assert!(step.x.is_finite() && step.y.is_finite());
                assert!(step.lookahead_applied_us <= g.frame_budget_us);
                assert!(
                    step.x >= prev_x,
                    "forward sweep regressed: {} < {}",
                    step.x,
                    prev_x
                );
                prev_x = step.x;
            }
        }
    }

    assert_eq!(coalescer.total_raw_samples(), 1000);
    assert!(
        (143..=145).contains(&coalescer.total_coalesced_frames()),
        "expected ~144 coalesced drag frames, got {}",
        coalescer.total_coalesced_frames()
    );

    // Sharp reversal guard: moving rapidly right (+20 px/ms), then sharply reversing -8 px!
    coalescer.reset();
    for i in 1..=6u64 {
        coalescer
            .push_sample(PointerSample {
                x: 100.0 + (i as f32) * 20.0,
                y: 50.0,
                timestamp_us: 10_000 + i * 1_000,
            })
            .unwrap();
    }
    let reversed_sample_x = 220.0 - 8.0;
    coalescer
        .push_sample(PointerSample {
            x: reversed_sample_x,
            y: 50.0,
            timestamp_us: 17_000,
        })
        .unwrap();
    let rev_flush = coalescer.flush_for_vblank(19_000, 6_944).unwrap();
    assert!(
        rev_flush.x <= reversed_sample_x,
        "reversal overshot right: {} > {}",
        rev_flush.x,
        reversed_sample_x
    );

    // Sudden stop guard: two identical coordinates at end must not creep past final resting position.
    coalescer
        .push_sample(PointerSample {
            x: 212.0,
            y: 50.0,
            timestamp_us: 18_000,
        })
        .unwrap();
    let stop_flush = coalescer.flush_for_vblank(20_000, 6_944).unwrap();
    assert!(
        (stop_flush.x - 212.0).abs() <= 1e-4,
        "stop drifted: {}",
        stop_flush.x
    );
}

#[test]
fn adaptive_glass_lod_hysteresis_and_p99_responsiveness_gate_and_selftest() {
    let mut lod = GlassLodController::new(GlassLodConfig::default());
    let budget = 6_944u64;
    assert_eq!(lod.current_tier(), GlassLodTier::FullBackdropBlur);

    // Heavy load burst degrades glass backdrop quality smoothly before dropping drags.
    for _ in 0..8 {
        lod.observe_frame(6_600, budget, true, false);
    }
    assert!(
        lod.current_tier() >= GlassLodTier::HalfResBlur,
        "expected step-down under heavy load, still {:?}",
        lod.current_tier()
    );
    let tier_after_spike = lod.current_tier();
    let transitions_before_deadband = lod.downgrade_count() + lod.upgrade_count();

    // Deadband hovering (~66% of budget between 55% upgrade and 80% downgrade) MUST NOT oscillate!
    for i in 0..40 {
        let render = if i % 2 == 0 { 4_400 } else { 4_900 };
        let t = lod.observe_frame(render, budget, false, false);
        assert_eq!(t, tier_after_spike);
    }
    assert_eq!(
        lod.downgrade_count() + lod.upgrade_count(),
        transitions_before_deadband
    );

    // Sustained headroom (<55%) cleanly steps back up to FullBackdropBlur.
    for _ in 0..50 {
        lod.observe_frame(2_000, budget, false, false);
    }
    assert_eq!(lod.current_tier(), GlassLodTier::FullBackdropBlur);

    // Rolling 128-frame latency percentiles & < 50 ms p99 gate.
    let mut ring = PresentLatencyRing::new();
    let coalescer = DragMotionCoalescer::default();
    for frame in 0..128u64 {
        // 126 fast frames (~6.5 ms) + 2 slightly heavier frames (14 ms): well below 50 ms p99.
        let lat = if frame == 10 || frame == 90 {
            14_000
        } else {
            6_500
        };
        ring.record_present(lat, false);
    }
    let stats = ring.snapshot(&coalescer, &lod);
    assert_eq!(stats.sample_count, 128);
    assert!(stats.p50_us <= stats.p95_us && stats.p95_us <= stats.p99_us);
    assert!(stats.p99_us < P99_INPUT_TO_PRESENT_BUDGET_US);
    assert!(stats.p99_budget_passed);

    // Built-in deterministic selftest report used by /desktop/pacer/selftest must pass.
    let report = run_selftest();
    assert!(report.passed, "run_selftest failed: {report:?}");
    assert!((143..=145).contains(&report.edp_frames_in_1s));
    assert!((59..=61).contains(&report.hdmi_frames_in_1s));
    assert_eq!(report.raw_drag_samples, 1000);
    assert!(report.lod_stepped_down);
    assert!(report.lod_recovered_to_full);
    assert!(report.p99_budget_passed);
}
