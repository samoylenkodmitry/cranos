use cranos_runtime::capture_pipeline::{
    AudioCaptureMix, CaptureEnvironment, CapturePipeline, CapturePipelineError, CaptureRect,
    CaptureSaveMode, CaptureSavePolicy, CaptureSource, EncodedMediaChunk, LedgerRecoveryOutcome,
    MAX_LEDGER_ENTRIES, MediaChunkKind, PipelineState, RecordingChunkOutcome, RecordingStartConfig,
    RedactionReason, ScreenshotRequest, StopReason, VideoCodec, VisibleSurfaceDescriptor,
    VrEyeMode, apply_redaction_masks_rgba, decode_ledger, recover_ledger_or_reset, run_selftest,
};

const FIXED_UNIX_SECS: u64 = 1_766_620_800; // 2025-12-25 00:00:00 UTC

#[test]
fn vr_eye_view_captures_directly_and_never_substitutes_desktop() {
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    assert_eq!(policy.save_mode, CaptureSaveMode::DirectHostWrite);
    assert!(!policy.save_mode.requires_external_permission());

    let mut pipe = CapturePipeline::new(policy).unwrap();

    // When VR eye frames are absent, VR-triggered captures MUST fail closed instead of falling back to 2D desktop.
    let desktop_only_env = CaptureEnvironment {
        vr_eye_dims: None,
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };
    for eye in [
        VrEyeMode::LeftEye,
        VrEyeMode::RightEye,
        VrEyeMode::SideBySideStereo,
        VrEyeMode::CenterCrop,
    ] {
        assert_eq!(
            pipe.capture_screenshot(
                ScreenshotRequest {
                    source: CaptureSource::VrEyeView {
                        eye,
                        include_spatial_panels: true,
                    },
                    unix_secs: FIXED_UNIX_SECS,
                    now_ms: 10,
                    free_bytes_remaining: 64 * 1024 * 1024,
                    payload_bytes: b"PNG",
                    redaction_applied: false,
                },
                &desktop_only_env,
            ),
            Err(CapturePipelineError::VrEyeViewUnavailable)
        );
        assert_eq!(
            pipe.start_recording(
                RecordingStartConfig {
                    source: CaptureSource::VrEyeView {
                        eye,
                        include_spatial_panels: false,
                    },
                    codec: VideoCodec::H264,
                    fps: 90,
                    bitrate_kbps: 20_000,
                    audio_mix: AudioCaptureMix::SystemAndVrGame,
                    started_ms: 20,
                    unix_secs: FIXED_UNIX_SECS,
                },
                &desktop_only_env,
                64 * 1024 * 1024,
            ),
            Err(CapturePipelineError::VrEyeViewUnavailable)
        );
    }

    // With HMD eye textures live, LeftEye/RightEye/SideBySideStereo resolve exact VR dimensions & canonical path.
    let vr_env = CaptureEnvironment {
        vr_eye_dims: Some((2064, 2208)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };
    let left_shot = pipe
        .capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::LeftEye,
                    include_spatial_panels: true,
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 100,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"LEFT_EYE_PNG",
                redaction_applied: false,
            },
            &vr_env,
        )
        .unwrap();
    assert_eq!(left_shot.save_mode, CaptureSaveMode::DirectHostWrite);
    assert_eq!(left_shot.receipt.width, 2064);
    assert_eq!(left_shot.receipt.height, 2208);
    assert!(
        left_shot
            .receipt
            .canonical_path
            .starts_with("/data0/Captures/screenshots/cranos-vr-")
            && left_shot.receipt.canonical_path.ends_with(".png")
    );

    // Same-second collision automatically disambiguates without overwriting.
    let right_shot = pipe
        .capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::RightEye,
                    include_spatial_panels: true,
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 105,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"RIGHT_EYE_PNG",
                redaction_applied: false,
            },
            &vr_env,
        )
        .unwrap();
    assert_ne!(
        right_shot.receipt.canonical_path,
        left_shot.receipt.canonical_path
    );
    assert!(right_shot.receipt.canonical_path.ends_with("-01.png"));

    // Invalid crops, zero dimensions, unsupported fps/bitrates, and unknown displays/surfaces fail cleanly.
    assert!(matches!(
        pipe.capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: Some(CaptureRect {
                        x: 1900,
                        y: 0,
                        width: 40,
                        height: 100,
                    }),
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 110,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"PNG",
                redaction_applied: false,
            },
            &vr_env,
        ),
        Err(CapturePipelineError::InvalidCaptureGeometry(_))
    ));
    assert!(matches!(
        pipe.start_recording(
            RecordingStartConfig {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: Some(CaptureRect {
                        x: 0,
                        y: 0,
                        width: 32,
                        height: 32,
                    }),
                },
                codec: VideoCodec::Hevc,
                fps: 60,
                bitrate_kbps: 10_000,
                audio_mix: AudioCaptureMix::Silent,
                started_ms: 120,
                unix_secs: FIXED_UNIX_SECS,
            },
            &vr_env,
            64 * 1024 * 1024,
        ),
        Err(CapturePipelineError::InvalidCaptureGeometry(_))
    ));
    assert!(matches!(
        pipe.start_recording(
            RecordingStartConfig {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::SideBySideStereo,
                    include_spatial_panels: true,
                },
                codec: VideoCodec::Hevc,
                fps: 0,
                bitrate_kbps: 20_000,
                audio_mix: AudioCaptureMix::Silent,
                started_ms: 130,
                unix_secs: FIXED_UNIX_SECS,
            },
            &vr_env,
            64 * 1024 * 1024,
        ),
        Err(CapturePipelineError::InvalidCaptureGeometry(_))
    ));
    assert!(matches!(
        pipe.start_recording(
            RecordingStartConfig {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::SideBySideStereo,
                    include_spatial_panels: true,
                },
                codec: VideoCodec::Hevc,
                fps: 60,
                bitrate_kbps: 10,
                audio_mix: AudioCaptureMix::Silent,
                started_ms: 130,
                unix_secs: FIXED_UNIX_SECS,
            },
            &vr_env,
            64 * 1024 * 1024,
        ),
        Err(CapturePipelineError::InvalidCaptureGeometry(_))
    ));
}

#[test]
fn protected_content_and_lock_screen_redaction_gate() {
    let policy = CaptureSavePolicy::with_root("/vol0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy).unwrap();

    let surfaces = [
        VisibleSurfaceDescriptor {
            surface_id: 10,
            bounds: CaptureRect {
                x: 40,
                y: 20,
                width: 80,
                height: 40,
            },
            protected_content: true,
            lock_screen_active: false,
            on_vr_eye: true,
            display_id: Some(0),
        },
        VisibleSurfaceDescriptor {
            surface_id: 11,
            bounds: CaptureRect {
                x: 20,
                y: 10,
                width: 60,
                height: 30,
            },
            protected_content: false,
            lock_screen_active: true,
            on_vr_eye: false,
            display_id: Some(0),
        },
    ];
    let env = CaptureEnvironment {
        vr_eye_dims: Some((640, 480)),
        desktop_displays: &[(0, 640, 480)],
        surfaces: &surfaces,
    };

    // Unredacted screenshot over protected/lock-screen surfaces is blocked fail-closed.
    assert_eq!(
        pipe.capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: None,
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 200,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"RAW_UNREDACTED",
                redaction_applied: false,
            },
            &env,
        ),
        Err(CapturePipelineError::UnredactedProtectedFrame {
            required_regions: 2,
        })
    );

    // VR capture redacts both the VR protected surface and the active lock screen.
    let vr_redacted = pipe
        .capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::LeftEye,
                    include_spatial_panels: false,
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 210,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"VR_REDACTED",
                redaction_applied: true,
            },
            &env,
        )
        .unwrap();
    assert_eq!(vr_redacted.redaction_masks.len(), 2);
    assert_eq!(vr_redacted.receipt.redacted_regions, 2);
    assert!(
        vr_redacted
            .redaction_masks
            .iter()
            .any(|m| m.reason == RedactionReason::ProtectedContent)
    );
    assert!(
        vr_redacted
            .redaction_masks
            .iter()
            .any(|m| m.reason == RedactionReason::LockScreenActive)
    );

    // Physical pixel masking zeroes RGB and enforces opaque alpha strictly within mask bounds.
    let mut rgba = vec![0xAAu8; 640 * 480 * 4];
    apply_redaction_masks_rgba(&mut rgba, 640, 480, &vr_redacted.redaction_masks).unwrap();
    let redacted_off = (25 * 640 + 45) * 4;
    assert_eq!(&rgba[redacted_off..redacted_off + 4], &[0, 0, 0, 255]);
    assert_eq!(&rgba[0..4], &[0xAA, 0xAA, 0xAA, 0xAA]);

    // Isolated SingleSurface capture at non-zero origin redacts the entire surface accurately.
    let single = pipe
        .capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::SingleSurface { surface_id: 10 },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 220,
                free_bytes_remaining: 64 * 1024 * 1024,
                payload_bytes: b"SURFACE_REDACTED",
                redaction_applied: true,
            },
            &env,
        )
        .unwrap();
    assert_eq!(single.redaction_masks.len(), 1);
    assert_eq!(
        single.redaction_masks[0].rect,
        CaptureRect {
            x: 0,
            y: 0,
            width: 80,
            height: 40,
        }
    );

    // Active NVENC video recording also rejects unredacted VideoFrame chunks fail-closed.
    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: None,
                },
                codec: VideoCodec::H264,
                fps: 60,
                bitrate_kbps: 15_000,
                audio_mix: AudioCaptureMix::SystemAndVrGame,
                started_ms: 300,
                unix_secs: FIXED_UNIX_SECS,
            },
            &env,
            64 * 1024 * 1024,
        )
        .unwrap();
    assert_eq!(
        pipe.push_encoded_chunk(
            EncodedMediaChunk {
                session_id: sid,
                kind: MediaChunkKind::VideoFrame,
                timestamp_ms: 316,
                payload: b"RAW_H264_IDR",
                redaction_applied: false,
            },
            64 * 1024 * 1024,
            &surfaces,
        ),
        Err(CapturePipelineError::UnredactedProtectedFrame {
            required_regions: 2,
        })
    );
    pipe.abort_recording(sid, "test cleanup").unwrap();
}

#[test]
fn nvenc_dual_audio_concurrent_screenshot_and_low_disk_auto_finalize() {
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let reserve = policy.min_free_reserve_bytes;
    let mut pipe = CapturePipeline::new(policy).unwrap();

    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 2560, 1440)],
        surfaces: &[],
    };

    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: CaptureSource::VrEyeView {
                    eye: VrEyeMode::SideBySideStereo,
                    include_spatial_panels: true,
                },
                codec: VideoCodec::Hevc,
                fps: 90,
                bitrate_kbps: 35_000,
                audio_mix: AudioCaptureMix::SystemAndMicrophone,
                started_ms: 1_000,
                unix_secs: FIXED_UNIX_SECS,
            },
            &env,
            128 * 1024 * 1024,
        )
        .unwrap();

    // Starting a second video recording while one is active fails cleanly.
    assert_eq!(
        pipe.start_recording(
            RecordingStartConfig {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: None,
                },
                codec: VideoCodec::H264,
                fps: 60,
                bitrate_kbps: 12_000,
                audio_mix: AudioCaptureMix::Silent,
                started_ms: 1_010,
                unix_secs: FIXED_UNIX_SECS,
            },
            &env,
            128 * 1024 * 1024,
        ),
        Err(CapturePipelineError::RecordingAlreadyActive)
    );

    // Push video frame + both audio tracks (system track 0, mic track 1), rejecting invalid track 2.
    assert!(matches!(
        pipe.push_encoded_chunk(
            EncodedMediaChunk {
                session_id: sid,
                kind: MediaChunkKind::VideoFrame,
                timestamp_ms: 1_011,
                payload: b"HEVC_FRAME_0",
                redaction_applied: false,
            },
            128 * 1024 * 1024,
            &[],
        )
        .unwrap(),
        RecordingChunkOutcome::Recorded {
            frames_encoded: 1,
            ..
        }
    ));
    pipe.push_encoded_chunk(
        EncodedMediaChunk {
            session_id: sid,
            kind: MediaChunkKind::AudioPacket { track_index: 0 },
            timestamp_ms: 1_020,
            payload: b"AAC_SYS_AUDIO",
            redaction_applied: false,
        },
        128 * 1024 * 1024,
        &[],
    )
    .unwrap();
    pipe.push_encoded_chunk(
        EncodedMediaChunk {
            session_id: sid,
            kind: MediaChunkKind::AudioPacket { track_index: 1 },
            timestamp_ms: 1_025,
            payload: b"AAC_MIC_AUDIO",
            redaction_applied: false,
        },
        128 * 1024 * 1024,
        &[],
    )
    .unwrap();
    assert_eq!(
        pipe.push_encoded_chunk(
            EncodedMediaChunk {
                session_id: sid,
                kind: MediaChunkKind::AudioPacket { track_index: 2 },
                timestamp_ms: 1_030,
                payload: b"BAD_TRACK",
                redaction_applied: false,
            },
            128 * 1024 * 1024,
            &[],
        ),
        Err(CapturePipelineError::InvalidAudioTrack {
            track: 2,
            max_tracks: 2,
        })
    );

    // Concurrent screenshot succeeds during active recording without stopping it.
    let concurrent = pipe
        .capture_screenshot(
            ScreenshotRequest {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: Some(CaptureRect {
                        x: 100,
                        y: 100,
                        width: 800,
                        height: 600,
                    }),
                },
                unix_secs: FIXED_UNIX_SECS,
                now_ms: 1_040,
                free_bytes_remaining: 128 * 1024 * 1024,
                payload_bytes: b"CONCURRENT_SHOT",
                redaction_applied: false,
            },
            &env,
        )
        .unwrap();
    assert!(
        concurrent
            .receipt
            .canonical_path
            .starts_with("/data0/Captures/screenshots/cranos-desktop-")
    );
    assert!(matches!(pipe.state(), PipelineState::Recording(_)));

    // Dropping below reserve triggers graceful trailer finalization preserving all prior frames.
    let fin = pipe
        .push_encoded_chunk(
            EncodedMediaChunk {
                session_id: sid,
                kind: MediaChunkKind::VideoFrame,
                timestamp_ms: 2_500,
                payload: &[0x55u8; 4096],
                redaction_applied: false,
            },
            reserve + 1024,
            &[],
        )
        .unwrap();
    let RecordingChunkOutcome::AutoFinalized {
        receipt,
        stop_reason,
        ..
    } = fin
    else {
        panic!("expected low-disk auto-finalization");
    };
    assert_eq!(stop_reason, StopReason::LowDiskSpaceFinalized);
    assert_eq!(receipt.stop_reason, Some(StopReason::LowDiskSpaceFinalized));
    assert_eq!(
        receipt.audio_mix,
        Some(AudioCaptureMix::SystemAndMicrophone)
    );
    assert_eq!(receipt.width, 3840);
    assert_eq!(receipt.height, 1920);
    assert_eq!(receipt.duration_ms, 1_500);
    assert!(
        receipt
            .canonical_path
            .starts_with("/data0/Captures/recordings/cranos-vr-")
            && receipt.canonical_path.ends_with(".mp4")
    );
    assert!(matches!(pipe.state(), PipelineState::Completed { .. }));
}

#[test]
fn churn_100_cycles_ledger_crc32_persistence_and_selftest() {
    let mut policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    policy.max_ledger_entries = MAX_LEDGER_ENTRIES;
    let mut pipe = CapturePipeline::new(policy.clone()).unwrap();
    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };

    for i in 0u64..100 {
        let shot = pipe
            .capture_screenshot(
                ScreenshotRequest {
                    source: CaptureSource::VrEyeView {
                        eye: VrEyeMode::CenterCrop,
                        include_spatial_panels: true,
                    },
                    unix_secs: FIXED_UNIX_SECS + i * 2,
                    now_ms: 100 + i * 100,
                    free_bytes_remaining: 256 * 1024 * 1024,
                    payload_bytes: format!("SHOT_{i}").as_bytes(),
                    redaction_applied: false,
                },
                &env,
            )
            .unwrap();
        assert!(shot.receipt.canonical_path.ends_with(".png"));

        let sid = pipe
            .start_recording(
                RecordingStartConfig {
                    source: CaptureSource::DesktopDisplay {
                        display_id: 0,
                        crop: None,
                    },
                    codec: if i % 2 == 0 {
                        VideoCodec::H264
                    } else {
                        VideoCodec::Hevc
                    },
                    fps: 60,
                    bitrate_kbps: 15_000,
                    audio_mix: AudioCaptureMix::MicrophoneOnly,
                    started_ms: 10_000 + i * 1_000,
                    unix_secs: FIXED_UNIX_SECS + i * 2 + 1,
                },
                &env,
                256 * 1024 * 1024,
            )
            .unwrap();
        pipe.push_encoded_chunk(
            EncodedMediaChunk {
                session_id: sid,
                kind: MediaChunkKind::VideoFrame,
                timestamp_ms: 10_016 + i * 1_000,
                payload: b"VIDEO_IDR",
                redaction_applied: false,
            },
            256 * 1024 * 1024,
            &[],
        )
        .unwrap();
        let rec = pipe
            .finish_recording(sid, 10_500 + i * 1_000, b"FINAL_MOOV")
            .unwrap();
        assert_eq!(rec.stop_reason, Some(StopReason::UserStopped));
        assert_eq!(rec.duration_ms, 500);
        pipe.reset_to_idle().unwrap();
    }

    assert_eq!(pipe.receipts().count(), 200);
    let encoded = pipe.encode_ledger();
    assert!(encoded.starts_with("CRNCAP01\ncrc32="));

    let decoded = decode_ledger(&encoded).unwrap();
    assert_eq!(decoded.receipts.len(), 200);
    let restored = CapturePipeline::from_ledger(policy, decoded).unwrap();
    assert_eq!(restored.encode_ledger(), encoded);

    // Corrupting any ledger byte trips CRC32 and triggers safe backup or empty reset recovery.
    let mut tampered = encoded.clone();
    tampered.push_str("RECEIPT 999 screenshot_png x /data0/Captures/screenshots/evil.png 1 1 0 1 ");
    tampered.push_str(&"0".repeat(64));
    tampered.push_str(" 0 none none\n");
    assert!(matches!(
        decode_ledger(&tampered),
        Err(CapturePipelineError::CorruptLedger(
            "CRC32 checksum mismatch"
        ))
    ));
    assert!(matches!(
        recover_ledger_or_reset(&tampered, Some(&encoded)),
        LedgerRecoveryOutcome::BackupRecovered { .. }
    ));
    assert!(matches!(
        recover_ledger_or_reset(&tampered, Some("BAD_MAGIC\n")),
        LedgerRecoveryOutcome::CorruptResetEmpty { .. }
    ));

    // Built-in runtime selftest succeeds cleanly.
    let summary = run_selftest().unwrap();
    assert_eq!(summary.vr_eye_captures, 2);
    assert_eq!(summary.desktop_captures, 1);
    assert!(summary.direct_host_write_only);
    assert!(summary.vr_fallback_blocked);
}
