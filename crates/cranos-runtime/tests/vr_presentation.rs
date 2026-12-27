use cranos_runtime::vr_bus::Codec;
use cranos_runtime::vr_presentation::{
    BITRATE_PRESETS_MBPS, DEFAULT_IDR_COOLDOWN_NS, EyeFrameQueue, FrameTimingStats, GameHorizon,
    GamePredictor, HEAD_MAX_HORIZON_S, IdrGate, MotionPose, REFRESH_PRESETS, SCALE_PRESETS,
    StreamPreferences,
};

const MS: u64 = 1_000_000;

#[test]
fn stream_preferences_scale_stays_even_and_applies_settings() {
    let mut prefs = StreamPreferences::new();
    let quest3 = [2064, 2208];
    assert_eq!(prefs.target_eye_width(quest3), 1680);
    assert_eq!(prefs.effective_bitrate_bps(true), 120_000_000);
    assert_eq!(prefs.effective_bitrate_bps(false), 80_000_000);
    assert_eq!(prefs.codec_priority(), [Codec::Hevc, Codec::H264]);

    assert_eq!(prefs.apply_setting("stream.scale", "85"), Ok(true));
    assert_eq!(prefs.apply_setting("stream.scale", "85"), Ok(false));
    assert_eq!(prefs.target_eye_width(quest3), 1428);

    assert_eq!(prefs.apply_setting("stream.scale", "70"), Ok(true));
    assert_eq!(prefs.target_eye_width(quest3), 1176);

    assert_eq!(prefs.apply_setting("stream.scale", "60"), Ok(true));
    assert_eq!(prefs.target_eye_width(quest3), 1008);

    assert_eq!(prefs.apply_setting("stream.scale", "50"), Ok(true));
    assert_eq!(prefs.target_eye_width(quest3), 840);

    assert_eq!(prefs.apply_setting("stream.scale", "40"), Ok(true));
    assert_eq!(prefs.target_eye_width(quest3), 672);

    assert_eq!(prefs.apply_setting("stream.scale", "125"), Ok(true));
    assert_eq!(prefs.target_eye_width(quest3), 2048);

    for &pct in &SCALE_PRESETS {
        assert!(
            prefs
                .apply_setting("stream.scale", &pct.to_string())
                .is_ok()
        );
    }
    assert!(prefs.apply_setting("stream.scale", "75").is_err());

    assert_eq!(StreamPreferences::snap_scale_pct(40), 40);
    assert_eq!(StreamPreferences::snap_scale_pct(50), 50);
    assert_eq!(StreamPreferences::snap_scale_pct(100), 100);
    assert_eq!(StreamPreferences::snap_scale_pct(125), 125);

    for &hz in &REFRESH_PRESETS {
        assert!(prefs.apply_setting("stream.fps", &hz.to_string()).is_ok());
        assert_eq!(prefs.refresh_hz, hz);
    }
    assert!(prefs.apply_setting("stream.fps", "60").is_err());
    assert!(prefs.apply_setting("stream.fps", "144").is_err());

    for &mbps in &BITRATE_PRESETS_MBPS {
        assert!(
            prefs
                .apply_setting("stream.mbps", &mbps.to_string())
                .is_ok()
        );
        assert_eq!(
            prefs.effective_bitrate_bps(false),
            u64::from(mbps) * 1_000_000
        );
    }
    assert_eq!(StreamPreferences::snap_bitrate_mbps(210), 200);
    assert_eq!(StreamPreferences::snap_bitrate_mbps(350), 300);
    assert_eq!(prefs.apply_setting("stream.mbps", "auto"), Ok(true));
    assert_eq!(prefs.effective_bitrate_bps(false), 80_000_000);

    assert_eq!(prefs.apply_setting("stream.codec", "h264"), Ok(true));
    assert_eq!(prefs.codec_priority(), [Codec::H264, Codec::Hevc]);

    assert!(!prefs.predict_poses);
    assert_eq!(prefs.apply_setting("stream.predict", "on"), Ok(true));
    assert!(prefs.predict_poses);
    assert_eq!(prefs.apply_setting("stream.predict", "off"), Ok(true));
    assert!(!prefs.predict_poses);
}

#[test]
fn frame_timing_stats_tracks_rolling_means_and_rejects_outliers() {
    let mut stats = FrameTimingStats::new();
    assert_eq!(stats.samples(), 0);
    assert!(stats.mean_pose_to_display_ms().is_none());

    // Invalid, missing-received, reversed, and outlier samples are all ignored.
    stats.record(10 * MS, 16 * MS, 40 * MS, 0);
    stats.record(0, 16 * MS, 40 * MS, MS);
    stats.record(20 * MS, 16 * MS, 40 * MS, MS);
    stats.record(10 * MS, 45 * MS, 40 * MS, MS);
    stats.record(10 * MS, 16 * MS, 900 * MS, MS);
    stats.record(10 * MS, 16 * MS, 5 * MS, 20 * MS);
    assert_eq!(stats.samples(), 0);

    // Valid samples: pose->display 44 ms and 48 ms, decode 6 ms and 8 ms.
    let base = 100 * MS;
    stats.record(base + 18 * MS, base + 24 * MS, base + 44 * MS, base);
    stats.record(base + 18 * MS, base + 26 * MS, base + 48 * MS, base);
    assert_eq!(stats.samples(), 2);
    assert!((stats.mean_decode_ms().unwrap() - 7.0).abs() < 0.05);
    assert!((stats.mean_pose_to_display_ms().unwrap() - 46.0).abs() < 0.05);
    assert!((stats.min_pose_to_display_ms().unwrap() - 44.0).abs() < 0.05);
    assert!((stats.max_pose_to_display_ms().unwrap() - 48.0).abs() < 0.05);

    stats.reset();
    assert_eq!(stats.samples(), 0);
}

#[test]
fn game_horizon_computes_median_and_ignores_pause_outliers() {
    let mut h = GameHorizon::new();
    let base = 1_000 * MS;
    h.note_tracking_sample(1, base);
    h.note_tracking_sample(2, base + 8 * MS);
    h.note_tracking_sample(3, base + 16 * MS);

    h.note_eye_frame_sent(1);
    h.note_eye_frame_sent(2);
    h.note_eye_frame_sent(3);

    h.on_frame_shown(1, base + 24 * MS);
    h.on_frame_shown(2, base + 8 * MS + 32 * MS);
    h.on_frame_shown(3, base + 16 * MS + 28 * MS);
    assert!((h.median_seconds().unwrap() - 0.028).abs() < 1e-4);

    // Pause outlier (>150 ms) is ignored.
    h.note_tracking_sample(4, base + 24 * MS);
    h.note_eye_frame_sent(4);
    h.on_frame_shown(4, base + 24 * MS + 500 * MS);
    assert!((h.median_seconds().unwrap() - 0.028).abs() < 1e-4);
}

#[test]
fn game_predictor_clamps_head_damps_braking_and_locks_aim_to_grip() {
    let raw_head = MotionPose {
        orientation: [0.0, 0.0, 0.0, 1.0],
        position: [0.0, 1.6, 0.0],
        linear_velocity: [1.0, 0.0, 0.0],
        angular_velocity: [0.0, 0.0, 0.0],
    };
    let pred_head = GamePredictor::predict_head(&raw_head, 0.120);
    assert!((pred_head.position[0] - HEAD_MAX_HORIZON_S).abs() < 1e-4);

    // Braking controller moves less far forward than steady motion at the same instantaneous speed.
    let mut predictor = GamePredictor::new();
    let t0 = 1_000 * MS;
    let dt_sample = 8 * MS;
    let s0 = MotionPose {
        orientation: [0.0, 0.0, 0.0, 1.0],
        position: [0.0, 1.0, 0.0],
        linear_velocity: [2.0, 0.0, 0.0],
        angular_velocity: [0.0, 0.0, 0.0],
    };
    let s1 = MotionPose {
        position: [0.016, 1.0, 0.0],
        linear_velocity: [2.0, 0.0, 0.0],
        ..s0
    };
    let s2 = MotionPose {
        position: [0.032, 1.0, 0.0],
        linear_velocity: [1.0, 0.0, 0.0],
        ..s0
    };
    let _ = predictor.predict_controller(1, t0, &s0, None, 0.030);
    let (smooth, _) = predictor.predict_controller(1, t0 + dt_sample, &s1, None, 0.030);
    let (braking, _) = predictor.predict_controller(1, t0 + 2 * dt_sample, &s2, None, 0.030);
    let smooth_dx = smooth.position[0] - s1.position[0];
    let braking_dx = braking.position[0] - s2.position[0];
    assert!(
        braking_dx < smooth_dx * 0.5,
        "smooth_dx={smooth_dx} braking_dx={braking_dx}"
    );

    // Aim pose stays rigidly locked to grip pose under rotation + translation.
    let grip = MotionPose {
        orientation: [0.0, 0.0, 0.0, 1.0],
        position: [0.2, 1.1, -0.3],
        linear_velocity: [0.5, -0.2, 0.1],
        angular_velocity: [0.0, 3.0, 0.0],
    };
    let aim = MotionPose {
        orientation: [0.0, 0.0, 0.0, 1.0],
        position: [0.2, 1.1, -0.4],
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
    };
    let (grip_pred, aim_pred) = predictor.predict_controller(0, t0, &grip, Some(&aim), 0.030);
    let aim_pred = aim_pred.unwrap();
    let dx = aim_pred.position[0] - grip_pred.position[0];
    let dy = aim_pred.position[1] - grip_pred.position[1];
    let dz = aim_pred.position[2] - grip_pred.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(
        (dist - 0.1).abs() < 1e-4,
        "rigid grip-to-aim distance drifted: {dist}"
    );

    // Non-finite inputs fail closed without poisoning subsequent valid samples.
    let nan_pose = MotionPose {
        orientation: [f32::NAN, 0.0, 0.0, 1.0],
        position: [0.0, 1.0, 0.0],
        linear_velocity: [f32::INFINITY, 0.0, 0.0],
        angular_velocity: [0.0; 3],
    };
    let head_out = GamePredictor::predict_head(&nan_pose, 0.020);
    assert!(head_out.orientation[0].is_nan());
    let (ctrl_out, _) = predictor.predict_controller(0, t0 + dt_sample, &nan_pose, None, 0.020);
    assert!(ctrl_out.orientation[0].is_nan());
    let (recovered, _) =
        predictor.predict_controller(0, t0 + 2 * dt_sample, &grip, Some(&aim), 0.020);
    assert!(recovered.position.iter().all(|v| v.is_finite()));
    assert!(recovered.orientation.iter().all(|v| v.is_finite()));
}

#[test]
fn rolling_timing_and_horizon_windows_evict_stale_spikes_on_wrap() {
    let mut stats = FrameTimingStats::new();
    // Initial 120 ms spike followed by 32 steady 42 ms samples -> rolling mean must reflect 42 ms
    // while session max preserves the 120 ms peak.
    let base0 = 100 * MS;
    stats.record(base0 + 20 * MS, base0 + 26 * MS, base0 + 120 * MS, base0);
    for i in 0..32u64 {
        let base = base0 + (i + 1) * 10 * MS;
        stats.record(base + 18 * MS, base + 22 * MS, base + 42 * MS, base);
    }
    assert_eq!(stats.samples(), 33);
    assert!((stats.mean_pose_to_display_ms().unwrap() - 42.0).abs() < 0.1);
    assert!((stats.max_pose_to_display_ms().unwrap() - 120.0).abs() < 0.1);
    assert!((stats.min_pose_to_display_ms().unwrap() - 42.0).abs() < 0.1);

    let mut h = GameHorizon::new();
    let t0 = 10_000 * MS;
    h.note_tracking_sample(10, t0);
    h.note_eye_frame_sent(10);
    h.note_tracking_sample(11, t0 + 8 * MS);
    h.note_eye_frame_sent(11);
    // Out-of-order / skipped frame 10: completing 11 drains 10 too.
    h.on_frame_shown(11, t0 + 8 * MS + 30 * MS);
    assert!((h.median_seconds().unwrap() - 0.030).abs() < 1e-4);

    // reset_samples clears old cadence median while keeping new in-flight mappings intact.
    h.note_tracking_sample(12, t0 + 16 * MS);
    h.note_eye_frame_sent(12);
    h.reset_samples();
    assert!(h.median_seconds().is_none());
    h.on_frame_shown(12, t0 + 16 * MS + 20 * MS);
    assert!((h.median_seconds().unwrap() - 0.020).abs() < 1e-4);
}

#[test]
fn eye_frame_queue_and_idr_gate_eliminate_burst_idr_storms() {
    let mut gate = IdrGate::new(DEFAULT_IDR_COOLDOWN_NS);
    let mut queue: EyeFrameQueue<u32> = EyeFrameQueue::new(4);
    let t0 = 1_000_000_000u64;

    // Initial connect triggers one mandatory IDR.
    gate.request_mandatory(t0);
    assert!(gate.take_bus_request());
    assert!(!gate.take_bus_request());
    assert!(!queue.push(true, 10, t0, &mut gate));
    gate.on_frame_sent(t0 + MS, 10, true);
    let sent: Vec<u32> = queue.drain().collect();
    assert_eq!(sent, [10]);

    // Beat Saber frame burst (12 rapid P-frames in 24 ms): overflows occur, but the cooldown
    // prevents flooding NVENC with IDR requests after keyframe 10 just left.
    for i in 1..=12u32 {
        let now = t0 + (i as u64 + 1) * 2 * MS;
        assert!(!queue.push(false, 10 + i, now, &mut gate));
        assert!(!gate.request_recovery(now, Some(10)));
    }
    assert_eq!(queue.overflows(), 8);
    assert_eq!(gate.idr_requests_issued(), 1);
    assert!(gate.idr_requests_suppressed() >= 8);
    assert!(!gate.take_bus_request());
    let drained: Vec<u32> = queue.drain().collect();
    assert_eq!(drained, [19, 20, 21, 22]);

    // Stale client recovery for frame <= 10 (already replaced by keyframe 10) is suppressed even past cooldown.
    let later = t0 + DEFAULT_IDR_COOLDOWN_NS + 20 * MS;
    assert!(!gate.request_recovery(later, Some(10)));
    assert!(!gate.request_recovery(later, Some(9)));
    // Missing newer frame past cooldown triggers one bounded recovery IDR, then gates follow-ups.
    assert!(gate.request_recovery(later, Some(20)));
    assert!(!gate.request_recovery(later + 100 * MS, Some(21)));
    assert!(gate.take_bus_request());

    // Incoming keyframe in a full queue clears stale P-frames without triggering another IDR.
    let burst_t = later + 200 * MS;
    for p in 30..34u32 {
        assert!(!queue.push(false, p, burst_t, &mut gate));
    }
    assert!(!queue.push(true, 34, burst_t + MS, &mut gate));
    assert_eq!(queue.coalesced_with_keyframe(), 1);
    let after_key: Vec<u32> = queue.drain().collect();
    assert_eq!(after_key, [34]);

    // A later keyframe already sitting in the queue also coalesces overflow with zero extra IDR.
    let t_coal = later + 2 * DEFAULT_IDR_COOLDOWN_NS;
    assert!(!queue.push(false, 40, t_coal, &mut gate));
    assert!(!queue.push(false, 41, t_coal, &mut gate));
    assert!(!queue.push(true, 42, t_coal, &mut gate));
    assert!(!queue.push(false, 43, t_coal, &mut gate));
    assert!(!queue.push(false, 44, t_coal, &mut gate));
    assert_eq!(queue.coalesced_with_keyframe(), 2);
    let kept: Vec<u32> = queue.drain().collect();
    assert_eq!(kept, [42, 43, 44]);

    // Wrapping u32 sequence comparison handles boundary cleanly.
    gate.on_frame_sent(t_coal + MS, u32::MAX - 1, true);
    assert!(!gate.request_recovery(t_coal + 2 * DEFAULT_IDR_COOLDOWN_NS, Some(u32::MAX - 2)));
    assert!(gate.request_recovery(t_coal + 2 * DEFAULT_IDR_COOLDOWN_NS, Some(1)));
    assert!(gate.take_bus_request());

    // Focus regain or game attach bypasses recovery cooldown immediately.
    gate.request_mandatory(t_coal + 2 * DEFAULT_IDR_COOLDOWN_NS + MS);
    assert!(gate.take_bus_request());
}
