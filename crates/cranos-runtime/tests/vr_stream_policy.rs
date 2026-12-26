//! Integration tests for `cranos_runtime::vr_stream_policy`.

use cranos_runtime::vr_bus::Codec;
use cranos_runtime::vr_stream_policy::{
    AdaptiveStreamController, CalibrationError, DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US,
    LOSS_FAILOVER_PPM, MAX_SEATED_EYE_MM, MAX_STANDING_EYE_MM, MIN_SEATED_EYE_MM,
    MIN_STANDING_EYE_MM, POLICY_MAGIC, POLICY_WIRE_BYTES, PlayspaceMode, PolicyError,
    RTT_FAILOVER_US, ReprojectionMode, StreamFrameMetrics, TARGET_120HZ_MTP_US, TransportArbiter,
    TransportHealth, TransportSwitchReason, VrCodec, VrLinkProbe, VrPersistedPolicy,
    VrPlayspaceCalibration, VrRecommendedProfile, VrTransportKind, decode_policy,
    decode_policy_or_default, encode_policy, recommend_settings, run_selftest,
};

fn link(
    kind: VrTransportKind,
    connected: bool,
    rtt_us: u32,
    loss_ppm: u32,
    throughput_kbps: u32,
    last_heartbeat_us: u64,
) -> TransportHealth {
    TransportHealth {
        kind,
        connected,
        rtt_us,
        jitter_us: rtt_us / 8,
        loss_ppm,
        throughput_kbps,
        last_heartbeat_us,
    }
}

#[test]
fn mid_session_usb_to_wifi_failover_and_anti_flap_dwell_hysteresis() {
    let mut arbiter = TransportArbiter::default();
    let t0 = 10_000_000u64;

    arbiter.update_health(link(
        VrTransportKind::UsbTunnel,
        true,
        1_200,
        0,
        260_000,
        t0,
    ));
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        5_500,
        300,
        145_000,
        t0,
    ));

    let d0 = arbiter.evaluate(t0);
    assert_eq!(d0.selected, Some(VrTransportKind::UsbTunnel));
    assert!(d0.switched);
    assert_eq!(d0.reason, Some(TransportSwitchReason::InitialSelection));
    assert_eq!(d0.failover_count, 0);

    // Physical USB unplug triggers immediate failover onto healthy Wi-Fi without tearing down session.
    arbiter.update_health(link(VrTransportKind::UsbTunnel, false, 0, 0, 0, t0));
    let t1 = t0 + 16_000;
    let d1 = arbiter.evaluate(t1);
    assert_eq!(d1.selected, Some(VrTransportKind::WifiLan));
    assert!(d1.switched);
    assert_eq!(d1.reason, Some(TransportSwitchReason::PrimaryLost));
    assert_eq!(d1.failover_count, 1);

    // USB reconnects 500 ms later: dwell hysteresis prevents flapping immediately before DEFAULT_DWELL_US.
    let t2 = t1 + 500_000;
    arbiter.update_health(link(
        VrTransportKind::UsbTunnel,
        true,
        1_300,
        0,
        250_000,
        t2,
    ));
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        5_500,
        300,
        145_000,
        t2,
    ));
    let d2 = arbiter.evaluate(t2);
    assert_eq!(d2.selected, Some(VrTransportKind::WifiLan));
    assert!(!d2.switched);

    // Once dwell window elapses, arbiter promotes healthy USB tunnel back cleanly.
    let t3 = t1 + DEFAULT_DWELL_US + 1_000;
    arbiter.update_health(link(
        VrTransportKind::UsbTunnel,
        true,
        1_300,
        0,
        250_000,
        t3,
    ));
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        5_500,
        300,
        145_000,
        t3,
    ));
    let d3 = arbiter.evaluate(t3);
    assert_eq!(d3.selected, Some(VrTransportKind::UsbTunnel));
    assert!(d3.switched);
    assert_eq!(d3.reason, Some(TransportSwitchReason::CongestionFallback));
    assert_eq!(d3.failover_count, 2);

    // Severe packet loss on USB immediately swaps to Wi-Fi without waiting for dwell.
    let t4 = t3 + 50_000;
    arbiter.update_health(link(
        VrTransportKind::UsbTunnel,
        true,
        2_000,
        LOSS_FAILOVER_PPM + 5_000,
        200_000,
        t4,
    ));
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        5_000,
        200,
        145_000,
        t4,
    ));
    let d4 = arbiter.evaluate(t4);
    assert_eq!(d4.selected, Some(VrTransportKind::WifiLan));
    assert!(d4.switched);
    assert_eq!(d4.reason, Some(TransportSwitchReason::HighPacketLoss));

    // Severe RTT spike on USB also moves off USB after dwell even if USB base bonus is higher.
    let t5 = t4 + DEFAULT_DWELL_US + 5_000;
    arbiter.update_health(link(
        VrTransportKind::UsbTunnel,
        true,
        RTT_FAILOVER_US + 10_000,
        1_000,
        40_000,
        t5,
    ));
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        4_500,
        100,
        150_000,
        t5,
    ));
    let d5 = arbiter.evaluate(t5);
    assert_eq!(d5.selected, Some(VrTransportKind::WifiLan));
    assert!(!d5.switched);

    // Explicit user preference moves to healthy WiredEthernetBridge immediately.
    arbiter.update_health(link(
        VrTransportKind::WiredEthernetBridge,
        true,
        2_200,
        0,
        200_000,
        t5,
    ));
    arbiter.set_user_preference(Some(VrTransportKind::WiredEthernetBridge));
    let d6 = arbiter.evaluate(t5 + 1_000);
    assert_eq!(d6.selected, Some(VrTransportKind::WiredEthernetBridge));
    assert!(d6.switched);
    assert_eq!(d6.reason, Some(TransportSwitchReason::UserPreferred));

    // Heartbeat timeout marks Ethernet lost and falls back cleanly to Wi-Fi.
    let t6 = t5 + DEFAULT_STALE_TIMEOUT_US + 10_000;
    arbiter.update_health(link(
        VrTransportKind::WifiLan,
        true,
        4_500,
        100,
        150_000,
        t6,
    ));
    let d7 = arbiter.evaluate(t6);
    assert_eq!(d7.selected, Some(VrTransportKind::WifiLan));
    assert!(d7.switched);
    assert_eq!(d7.reason, Some(TransportSwitchReason::PrimaryLost));
}

#[test]
fn recommended_settings_auto_tuner_scales_across_usb_wifi6e_and_congested_links() {
    // High-headroom USB tunnel locks 120 Hz + 120% scale + HEVC + sliced encoding.
    let usb = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::UsbTunnel,
        encode_us: 2_200,
        decode_us: 4_000,
        throughput_kbps: 240_000,
        rtt_us: 1_200,
        loss_ppm: 0,
        supports_hevc: true,
        supports_av1: true,
    })
    .expect("USB probe should tune cleanly");
    assert_eq!(usb.refresh_hz, 120);
    assert_eq!(usb.resolution_scale_pct, 120);
    assert_eq!(usb.codec, VrCodec::Hevc);
    assert_eq!(usb.codec.to_bus_codec(), Codec::Hevc);
    assert!(usb.sliced_encoding);
    assert!(usb.target_bitrate_kbps >= 150_000);

    // Clean Wi-Fi 6E hits 120 Hz; mid throughput (< 110 Mbps) with AV1 picks AV1 efficiency.
    let wifi6e_av1 = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::WifiLan,
        encode_us: 3_500,
        decode_us: 4_400,
        throughput_kbps: 95_000,
        rtt_us: 7_500,
        loss_ppm: 800,
        supports_hevc: true,
        supports_av1: true,
    })
    .expect("Wi-Fi 6E AV1 probe should succeed");
    assert_eq!(wifi6e_av1.refresh_hz, 120);
    assert_eq!(wifi6e_av1.resolution_scale_pct, 100);
    assert_eq!(wifi6e_av1.codec, VrCodec::Av1);

    // Moderate Wi-Fi steps smoothly down to 90 Hz instead of hitching at 120 Hz.
    let wifi_mid = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::WifiLan,
        encode_us: 5_000,
        decode_us: 5_800,
        throughput_kbps: 68_000,
        rtt_us: 16_000,
        loss_ppm: 4_000,
        supports_hevc: true,
        supports_av1: false,
    })
    .expect("Mid Wi-Fi probe should tune to 90 Hz");
    assert_eq!(wifi_mid.refresh_hz, 90);
    assert_eq!(wifi_mid.resolution_scale_pct, 90);
    assert_eq!(wifi_mid.codec, VrCodec::Hevc);

    // Congested/legacy H.264-only link drops safely to 72 Hz / 75% scale.
    let congested = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::WifiLan,
        encode_us: 7_200,
        decode_us: 6_500,
        throughput_kbps: 34_000,
        rtt_us: 26_000,
        loss_ppm: 25_000,
        supports_hevc: false,
        supports_av1: false,
    })
    .expect("Congested probe should tune to safe 72 Hz fallback");
    assert_eq!(congested.refresh_hz, 72);
    assert_eq!(congested.resolution_scale_pct, 75);
    assert_eq!(congested.codec, VrCodec::H264);
    assert_eq!(congested.codec.to_bus_codec(), Codec::H264);

    // Invalid zero or > 1_000_000 ppm probes fail closed.
    assert!(matches!(
        recommend_settings(&VrLinkProbe {
            transport: VrTransportKind::UsbTunnel,
            encode_us: 0,
            decode_us: 3_000,
            throughput_kbps: 100_000,
            rtt_us: 1_000,
            loss_ppm: 0,
            supports_hevc: true,
            supports_av1: false,
        }),
        Err(PolicyError::InvalidProbe(_))
    ));
    assert!(matches!(
        recommend_settings(&VrLinkProbe {
            transport: VrTransportKind::WifiLan,
            encode_us: 3_000,
            decode_us: 3_000,
            throughput_kbps: 100_000,
            rtt_us: 1_000,
            loss_ppm: 1_000_001,
            supports_hevc: true,
            supports_av1: false,
        }),
        Err(PolicyError::InvalidProbe(_))
    ));
}

#[test]
fn beat_saber_120hz_adaptive_bitrate_asw_and_mtp_budget() {
    let mut ctrl = AdaptiveStreamController::new(120, 30_000, 150_000);
    assert_eq!(ctrl.frame_budget_us(), 8_333);
    assert_eq!(ctrl.reprojection_mode(), ReprojectionMode::Off);

    // Phase 1: Clean 120 Hz Beat Saber run (20 frames under 8.33 ms host pipeline & <= 15 ms MTP).
    for i in 0..20u64 {
        let st = ctrl.observe_frame(StreamFrameMetrics {
            timestamp_us: i * 8_333,
            render_us: 3_200,
            encode_us: 2_100,
            transport_us: 2_000,
            decode_us: 4_000,
            display_wait_us: 1_400,
            queue_depth: 0,
            packet_loss_ppm: 0,
            frame_dropped: false,
        });
        assert_eq!(st.reprojection, ReprojectionMode::Off);
        assert!(st.mtp_budget_passed);
    }

    // Phase 2: Sudden GPU wall + Wi-Fi packet-loss spike triggers congestion backoff and ASW.
    for i in 20..28u64 {
        ctrl.observe_frame(StreamFrameMetrics {
            timestamp_us: i * 8_333,
            render_us: 7_100,
            encode_us: 3_900,
            transport_us: 6_500,
            decode_us: 4_800,
            display_wait_us: 2_200,
            queue_depth: 4,
            packet_loss_ppm: 32_000,
            frame_dropped: false,
        });
    }
    let after_spike = ctrl.snapshot();
    assert!(after_spike.bitrate_kbps < 150_000);
    assert!(after_spike.backoffs >= 2);
    assert_eq!(after_spike.reprojection, ReprojectionMode::HalfRateAsw);
    let low_bitrate = after_spike.bitrate_kbps;

    // Phase 3: Link clears; controller conservatively ramps bitrate back up and exits ASW cleanly.
    for i in 28..160u64 {
        ctrl.observe_frame(StreamFrameMetrics {
            timestamp_us: i * 8_333,
            render_us: 3_000,
            encode_us: 2_000,
            transport_us: 1_800,
            decode_us: 3_900,
            display_wait_us: 1_200,
            queue_depth: 0,
            packet_loss_ppm: 0,
            frame_dropped: false,
        });
    }
    let recovered = ctrl.snapshot();
    assert!(recovered.bitrate_kbps > low_bitrate);
    assert!(recovered.recoveries >= 1);
    assert_eq!(recovered.reprojection, ReprojectionMode::Off);
    assert!(recovered.p99_mtp_us <= TARGET_120HZ_MTP_US);
    assert!(recovered.mtp_budget_passed);
}

#[test]
fn calibration_guard_rejects_100_plus_floor_collapsed_and_non_finite_poses() {
    let mut cal =
        VrPlayspaceCalibration::new(PlayspaceMode::Standing, 1_720, 40).expect("valid setup");

    // Seated calibration records independent valid seated fallback height.
    let seated_ok = cal.apply_head_floor_reading(PlayspaceMode::Seated, 1_290, 40);
    assert!(!seated_ok.guard_triggered);
    assert_eq!(seated_ok.effective_eye_height_mm, 1_250);

    // Return to calibrated standing height before fuzzing 120 invalid readings.
    let standing_ok = cal.apply_head_floor_reading(PlayspaceMode::Standing, 1_760, 40);
    assert!(!standing_ok.guard_triggered);
    assert_eq!(standing_ok.effective_eye_height_mm, 1_720);

    let mut invalid_cases = 0usize;
    for step in -40..=40 {
        let mode = if step % 2 == 0 {
            PlayspaceMode::Standing
        } else {
            PlayspaceMode::Seated
        };
        let expected_fallback = if mode == PlayspaceMode::Standing {
            1_720
        } else {
            1_250
        };
        let res = cal.apply_head_floor_reading(mode, step * 10, 40);
        assert!(res.guard_triggered);
        assert!(res.warning.is_some());
        assert!(matches!(
            res.error,
            Some(
                CalibrationError::EyeHeightCollapsedToFloor { .. }
                    | CalibrationError::EyeHeightOutOfBounds { .. }
            )
        ));
        assert_eq!(res.effective_eye_height_mm, expected_fallback);
        assert_eq!(res.floor_y_mm, 40);
        invalid_cases += 1;
    }

    // Extreme heights, out-of-range floors, and NaN/Inf float poses (40+ additional cases).
    for &bad_floor in &[-5_000, -2_001, 2_001, 99_999] {
        let res = cal.apply_head_floor_reading(PlayspaceMode::Standing, 1_700, bad_floor);
        assert!(res.guard_triggered);
        assert_eq!(
            res.error,
            Some(CalibrationError::InvalidFloorOffset(bad_floor))
        );
        assert_eq!(res.effective_eye_height_mm, 1_720);
        invalid_cases += 1;
    }

    for &bad_eye in &[
        MIN_STANDING_EYE_MM as i32 - 1,
        MAX_STANDING_EYE_MM as i32 + 1,
        3_500,
        70_000,
    ] {
        let res = cal.apply_head_floor_reading(PlayspaceMode::Standing, bad_eye + 40, 40);
        assert!(res.guard_triggered);
        assert_eq!(res.effective_eye_height_mm, 1_720);
        invalid_cases += 1;
    }

    for &bad_eye in &[MIN_SEATED_EYE_MM as i32 - 1, MAX_SEATED_EYE_MM as i32 + 1] {
        let res = cal.apply_head_floor_reading(PlayspaceMode::Seated, bad_eye + 40, 40);
        assert!(res.guard_triggered);
        assert_eq!(res.effective_eye_height_mm, 1_250);
        invalid_cases += 1;
    }

    for &(head_m, floor_m) in &[
        (0.0_f32, 0.0_f32),
        (-0.25, 0.0),
        (f32::NAN, 0.0),
        (1.7, f32::NAN),
        (f32::INFINITY, 0.0),
        (f32::NEG_INFINITY, 0.0),
        (1.6, f32::INFINITY),
    ] {
        for _ in 0..5 {
            let res = cal.apply_float_pose_reading(PlayspaceMode::Standing, head_m, floor_m);
            assert!(res.guard_triggered);
            assert_eq!(res.effective_eye_height_mm, 1_720);
            invalid_cases += 1;
        }
    }

    assert!(invalid_cases >= 120);
    assert_eq!(cal.guard_triggers() as usize, invalid_cases);
}

#[test]
fn crnvrs01_persistence_round_trip_tamper_rejection_and_selftest() {
    let policy = VrPersistedPolicy {
        user_preferred_transport: Some(VrTransportKind::UsbTunnel),
        profile: VrRecommendedProfile {
            refresh_hz: 120,
            resolution_scale_pct: 115,
            codec: VrCodec::Av1,
            target_bitrate_kbps: 140_000,
            sliced_encoding: true,
            safety_margin_pct: 28,
        },
        playspace_mode: PlayspaceMode::Seated,
        eye_height_mm: 1_260,
        floor_y_mm: -80,
        last_valid_standing_mm: 1_750,
        last_valid_seated_mm: 1_260,
    };

    let wire = encode_policy(&policy).expect("valid policy must encode");
    assert_eq!(wire.len(), POLICY_WIRE_BYTES);
    assert_eq!(&wire[0..8], POLICY_MAGIC);
    assert_eq!(decode_policy(&wire), Ok(policy));

    // Every single byte flip in header, payload, or CRC must be rejected fail-closed.
    for idx in 0..wire.len() {
        let mut tampered = wire.clone();
        tampered[idx] ^= 0x01;
        assert!(
            matches!(decode_policy(&tampered), Err(PolicyError::CorruptLedger(_))),
            "bit flip at offset {idx} must fail validation"
        );
        let (fallback, loaded) = decode_policy_or_default(&tampered);
        assert!(!loaded);
        assert_eq!(fallback, VrPersistedPolicy::default());
    }

    // Truncated or trailing-garbage records fail cleanly.
    assert!(matches!(
        decode_policy(&wire[..wire.len() - 1]),
        Err(PolicyError::CorruptLedger(_))
    ));
    let mut extended = wire.clone();
    extended.push(0);
    assert!(matches!(
        decode_policy(&extended),
        Err(PolicyError::CorruptLedger(_))
    ));

    // End-to-end runtime selftest passes cleanly.
    let report = run_selftest();
    assert!(report.passed);
    assert!(report.failover_passed);
    assert!(report.auto_tuner_passed);
    assert!(report.adaptive_120hz_passed);
    assert!(report.calibration_guard_passed);
    assert!(report.persistence_passed);
    assert!(report.p99_mtp_us <= TARGET_120HZ_MTP_US);
}
