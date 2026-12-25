use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::media_codec_arbiter::{
    CodecSessionId, CodecSessionRequest, ContainerId, ENCODED_POLICY_BYTES, EngineDirection,
    FallbackReason, MEDIA_CODEC_MAGIC, MediaArbiterError, MediaCodecArbiter, MediaCodecPolicy,
    MediaSiliconProfile, MediaWorkloadClass, RebalanceAction, SessionDecision, VideoCodec,
    compute_pixel_rate_mpps, run_selftest,
};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn blank_actions() -> [RebalanceAction; 16] {
    [RebalanceAction::PreemptSession {
        session_id: CodecSessionId(0),
        class: MediaWorkloadClass::BackgroundTranscode,
        freed_mpps: 0,
    }; 16]
}

#[test]
fn silicon_capability_matrices_and_exact_pixel_rate_math() {
    let turing = MediaSiliconProfile::turing_sm75();
    let ampere = MediaSiliconProfile::ampere_sm86();
    let ada = MediaSiliconProfile::ada_sm89();
    let sw = MediaSiliconProfile::software_only();

    // Turing sm_75: H264/HEVC enc, H264/HEVC/VP9 dec, NO AV1 enc or dec.
    assert!(turing.supports(VideoCodec::H264, EngineDirection::Encode));
    assert!(turing.supports(VideoCodec::Hevc, EngineDirection::Encode));
    assert!(!turing.supports(VideoCodec::Av1, EngineDirection::Encode));
    assert!(turing.supports(VideoCodec::Vp9, EngineDirection::Decode));
    assert!(!turing.supports(VideoCodec::Av1, EngineDirection::Decode));

    // Ampere sm_86: adds AV1 decode, still no AV1 encode.
    assert!(!ampere.supports(VideoCodec::Av1, EngineDirection::Encode));
    assert!(ampere.supports(VideoCodec::Av1, EngineDirection::Decode));

    // Ada sm_89: dual NVENC with full AV1 encode & decode.
    assert!(ada.supports(VideoCodec::Av1, EngineDirection::Encode));
    assert!(ada.supports(VideoCodec::Av1, EngineDirection::Decode));

    // SoftwareOnly supports zero hardware codecs.
    assert!(!sw.supports(VideoCodec::H264, EngineDirection::Encode));
    assert_eq!(sw.preferred_vr_hardware_codec(true), None);

    // Exact overflow-safe pixel-rate math:
    // Stereo 2x1832x1920 @ 120 Hz = 3664*1920*120 = 844,185,600 -> 845 MP/s.
    assert_eq!(compute_pixel_rate_mpps(3664, 1920, 120), Ok(845));
    // Full 4K120 = 3840*2160*120 = 995,328,000 -> 996 MP/s.
    assert_eq!(compute_pixel_rate_mpps(3840, 2160, 120), Ok(996));
    // 4K60 = 498 MP/s, 1080p60 = 125 MP/s.
    assert_eq!(compute_pixel_rate_mpps(3840, 2160, 60), Ok(498));
    assert_eq!(compute_pixel_rate_mpps(1920, 1080, 60), Ok(125));

    // Invalid bounds rejected fail-closed.
    assert_eq!(
        compute_pixel_rate_mpps(0, 1080, 60),
        Err(MediaArbiterError::InvalidDimensions)
    );
    assert_eq!(
        compute_pixel_rate_mpps(16384, 1080, 60),
        Err(MediaArbiterError::InvalidDimensions)
    );
    assert_eq!(
        compute_pixel_rate_mpps(1920, 1080, 0),
        Err(MediaArbiterError::InvalidFps)
    );
    assert_eq!(
        compute_pixel_rate_mpps(1920, 1080, 300),
        Err(MediaArbiterError::InvalidFps)
    );
}

#[test]
fn vr_120hz_admission_preempts_transcode_throttles_kvm_and_respects_silicon_caps() {
    let policy = MediaCodecPolicy::default();
    let mut actions = blank_actions();

    // On Turing sm_75 (960 MP/s enc): 2x1832x1920@120 (845 MP/s) succeeds by preempting
    // BackgroundTranscode (4K60 = 498 MP/s) and throttling RemoteKvmStream (1080p60 -> 30fps).
    let mut turing_arb =
        MediaCodecArbiter::new(MediaSiliconProfile::turing_sm75(), policy).unwrap();
    let _ = turing_arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(1),
                container_id: ContainerId(10),
                class: MediaWorkloadClass::BackgroundTranscode,
                direction: EngineDirection::Encode,
                codec: VideoCodec::Hevc,
                width: 3840,
                height: 2160,
                fps: 60,
                min_fps: 60,
            },
            Some(64),
            &mut actions,
        )
        .unwrap();
    let _ = turing_arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(2),
                container_id: ContainerId(11),
                class: MediaWorkloadClass::RemoteKvmStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::H264,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 30,
            },
            Some(64),
            &mut actions,
        )
        .unwrap();

    let vr_dec = turing_arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(3),
                container_id: ContainerId(1),
                class: MediaWorkloadClass::CranVrLiveStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::Hevc,
                width: 3664,
                height: 1920,
                fps: 120,
                min_fps: 120,
            },
            Some(68),
            &mut actions,
        )
        .unwrap();
    match vr_dec {
        SessionDecision::AdmittedHardware {
            grant,
            action_count,
        } => {
            assert_eq!(grant.reserved_mpps, 845);
            assert!(actions[..action_count].iter().any(|a| matches!(
                *a,
                RebalanceAction::PreemptSession {
                    session_id: CodecSessionId(1),
                    ..
                }
            )));
            assert!(actions[..action_count].iter().any(|a| matches!(
                *a,
                RebalanceAction::ThrottleSessionFps {
                    session_id: CodecSessionId(2),
                    previous_fps: 60,
                    target_fps: 30,
                    ..
                }
            )));
        }
        other => panic!("expected hardware admission, got {other:?}"),
    }
    assert!(turing_arb.conservation_holds());
    assert!(turing_arb.session(CodecSessionId(1)).is_none());
    assert_eq!(
        turing_arb.session(CodecSessionId(2)).unwrap().active_fps,
        30
    );

    // 4K120 (996 MP/s) exceeds Turing's 960 MP/s cap -> clean FallbackSoftware without harming active VR!
    let over_turing = turing_arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(4),
                container_id: ContainerId(2),
                class: MediaWorkloadClass::CranVrLiveStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::Hevc,
                width: 3840,
                height: 2160,
                fps: 120,
                min_fps: 120,
            },
            Some(68),
            &mut actions,
        )
        .unwrap();
    assert!(matches!(
        over_turing,
        SessionDecision::FallbackSoftware {
            reason: FallbackReason::HardwareCapacitySaturated,
            ..
        }
    ));
    assert!(turing_arb.session(CodecSessionId(3)).is_some());

    // On Ada sm_89 (2400 MP/s dual NVENC), 4K120 AV1 CranVR admits natively on hardware!
    let mut ada_arb = MediaCodecArbiter::new(MediaSiliconProfile::ada_sm89(), policy).unwrap();
    let ada_vr = ada_arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(9),
                container_id: ContainerId(1),
                class: MediaWorkloadClass::CranVrLiveStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::Av1,
                width: 3840,
                height: 2160,
                fps: 120,
                min_fps: 120,
            },
            Some(65),
            &mut actions,
        )
        .unwrap();
    assert!(matches!(
        ada_vr,
        SessionDecision::AdmittedHardware {
            grant,
            action_count: 0,
        } if grant.codec == VideoCodec::Av1 && grant.reserved_mpps == 996
    ));
}

#[test]
fn per_container_nvdec_quota_and_thermal_rebalance_protect_system() {
    let policy = MediaCodecPolicy {
        max_sessions_per_container: 4,
        thermal_throttle_c: 85,
        ..MediaCodecPolicy::default()
    };
    let mut arb = MediaCodecArbiter::new(MediaSiliconProfile::ampere_sm86(), policy).unwrap();
    let mut actions = blank_actions();

    // Browser container 50 opens 4 AV1 1080p60 hardware decode tabs on Ampere sm_86.
    for i in 0..4u32 {
        let dec = arb
            .request_session_into(
                CodecSessionRequest {
                    session_id: CodecSessionId(10 + i),
                    container_id: ContainerId(50),
                    class: MediaWorkloadClass::ForegroundAppVideo,
                    direction: EngineDirection::Decode,
                    codec: VideoCodec::Av1,
                    width: 1920,
                    height: 1080,
                    fps: 60,
                    min_fps: 30,
                },
                Some(65),
                &mut actions,
            )
            .unwrap();
        assert!(matches!(dec, SessionDecision::AdmittedHardware { .. }));
    }

    // 5th simultaneous tab from container 50 MUST be blocked by ContainerSessionQuotaExceeded.
    assert_eq!(
        arb.request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(14),
                container_id: ContainerId(50),
                class: MediaWorkloadClass::ForegroundAppVideo,
                direction: EngineDirection::Decode,
                codec: VideoCodec::Av1,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 30,
            },
            Some(65),
            &mut actions,
        ),
        Err(MediaArbiterError::ContainerSessionQuotaExceeded)
    );

    // Another container 51 still gets NVDEC cleanly!
    let other_dec = arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(20),
                container_id: ContainerId(51),
                class: MediaWorkloadClass::ForegroundAppVideo,
                direction: EngineDirection::Decode,
                codec: VideoCodec::Av1,
                width: 3840,
                height: 2160,
                fps: 60,
                min_fps: 30,
            },
            Some(65),
            &mut actions,
        )
        .unwrap();
    assert!(matches!(
        other_dec,
        SessionDecision::AdmittedHardware { .. }
    ));

    // Thermal rebalance at 86C preempts BackgroundTranscode and throttles RemoteKvmStream
    // while keeping CranVrLiveStream 100% untouched!
    let _ = arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(30),
                container_id: ContainerId(1),
                class: MediaWorkloadClass::CranVrLiveStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::Hevc,
                width: 3664,
                height: 1920,
                fps: 120,
                min_fps: 120,
            },
            Some(65),
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(31),
                container_id: ContainerId(52),
                class: MediaWorkloadClass::BackgroundTranscode,
                direction: EngineDirection::Encode,
                codec: VideoCodec::H264,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 60,
            },
            Some(65),
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(32),
                container_id: ContainerId(53),
                class: MediaWorkloadClass::RemoteKvmStream,
                direction: EngineDirection::Encode,
                codec: VideoCodec::H264,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 24,
            },
            Some(65),
            &mut actions,
        )
        .unwrap();

    let n = arb.rebalance_into(86, &mut actions);
    assert_eq!(n, 2);
    assert!(arb.session(CodecSessionId(30)).is_some());
    assert!(arb.session(CodecSessionId(31)).is_none());
    assert_eq!(arb.session(CodecSessionId(32)).unwrap().active_fps, 24);
    assert!(arb.conservation_holds());
}

#[test]
fn adversarial_1600_overcommit_vr_starvation_unsupported_and_invalid_probes() {
    let profiles = [
        MediaSiliconProfile::turing_sm75(),
        MediaSiliconProfile::ampere_sm86(),
        MediaSiliconProfile::ada_sm89(),
        MediaSiliconProfile::software_only(),
    ];
    let classes = [
        MediaWorkloadClass::CranVrLiveStream,
        MediaWorkloadClass::ActiveCaptureRecording,
        MediaWorkloadClass::ForegroundAppVideo,
        MediaWorkloadClass::RemoteKvmStream,
        MediaWorkloadClass::BackgroundTranscode,
    ];
    let codecs = [
        VideoCodec::H264,
        VideoCodec::Hevc,
        VideoCodec::Vp9,
        VideoCodec::Av1,
    ];
    let policy = MediaCodecPolicy::default();
    let mut actions = blank_actions();

    for (p_idx, &profile) in profiles.iter().enumerate() {
        let mut arb = MediaCodecArbiter::new(profile, policy).unwrap();

        // Anchor a live CranVR session on hardware profiles and prove ZERO adversarial probes
        // can ever preempt it!
        let anchor_id = CodecSessionId(9000);
        let has_vr_anchor = if profile.supports(VideoCodec::Hevc, EngineDirection::Encode) {
            let dec = arb
                .request_session_into(
                    CodecSessionRequest {
                        session_id: anchor_id,
                        container_id: ContainerId(1),
                        class: MediaWorkloadClass::CranVrLiveStream,
                        direction: EngineDirection::Encode,
                        codec: VideoCodec::Hevc,
                        width: 2560,
                        height: 1440,
                        fps: 90,
                        min_fps: 90,
                    },
                    Some(65),
                    &mut actions,
                )
                .unwrap();
            matches!(dec, SessionDecision::AdmittedHardware { .. })
        } else {
            false
        };

        for step in 0..400u32 {
            let sid = CodecSessionId(1 + (step % 28));
            let cid = ContainerId(2 + (step % 6));
            let class = classes[(step as usize + p_idx) % classes.len()];
            let dir = if step.is_multiple_of(2) {
                EngineDirection::Encode
            } else {
                EngineDirection::Decode
            };
            let codec = codecs[(step as usize * 3 + p_idx) % codecs.len()];
            let (w, h, fps, min_fps) = match step % 6 {
                0 => (0, 1080, 60, 30),     // invalid dim
                1 => (1920, 1080, 0, 0),    // invalid fps
                2 => (1920, 1080, 60, 90),  // min_fps > fps
                3 => (7680, 4320, 120, 60), // 8K120 huge overcommit
                4 => (3840, 2160, 60, 30),  // 4K60
                _ => (1920, 1080, 60, 30),  // 1080p60
            };

            match step % 4 {
                0 | 1 => {
                    let _ = arb.request_session_into(
                        CodecSessionRequest {
                            session_id: sid,
                            container_id: cid,
                            class,
                            direction: dir,
                            codec,
                            width: w,
                            height: h,
                            fps,
                            min_fps,
                        },
                        Some(60 + (step % 35) as u8),
                        &mut actions,
                    );
                }
                2 => {
                    let _ = arb.rebalance_into(75 + (step % 20) as u8, &mut actions);
                }
                _ => {
                    let _ = arb.release_session(sid);
                }
            }

            assert!(
                arb.conservation_holds(),
                "profile {:?} step {step}: conservation violated: {:?}",
                profile.arch,
                arb.telemetry()
            );
            if has_vr_anchor {
                assert!(
                    arb.session(anchor_id).is_some(),
                    "profile {:?} step {step}: CranVrLiveStream anchor must NEVER be preempted!",
                    profile.arch
                );
            }
        }
    }
}

#[test]
fn hot_path_1000_acquire_preempt_release_cycles_perform_zero_heap_allocations() {
    let policy = MediaCodecPolicy::default();
    let mut arb = MediaCodecArbiter::new(MediaSiliconProfile::turing_sm75(), policy).unwrap();
    let mut actions = blank_actions();

    THREAD_ALLOCS.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));

    for cycle in 0..1000u32 {
        let _ = arb
            .request_session_into(
                CodecSessionRequest {
                    session_id: CodecSessionId(1),
                    container_id: ContainerId(10),
                    class: MediaWorkloadClass::BackgroundTranscode,
                    direction: EngineDirection::Encode,
                    codec: VideoCodec::Hevc,
                    width: 3840,
                    height: 2160,
                    fps: 60,
                    min_fps: 60,
                },
                Some(64),
                &mut actions,
            )
            .unwrap();
        let _ = arb
            .request_session_into(
                CodecSessionRequest {
                    session_id: CodecSessionId(2),
                    container_id: ContainerId(1),
                    class: MediaWorkloadClass::CranVrLiveStream,
                    direction: EngineDirection::Encode,
                    codec: VideoCodec::Hevc,
                    width: 3664,
                    height: 1920,
                    fps: 120,
                    min_fps: 120,
                },
                Some(68),
                &mut actions,
            )
            .unwrap();
        let _ = arb.rebalance_into(if cycle.is_multiple_of(2) { 88 } else { 68 }, &mut actions);
        arb.release_session(CodecSessionId(2)).unwrap();
    }

    TRACK_ALLOCS.with(|t| t.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    assert_eq!(
        allocs, 0,
        "1,000 acquire/preempt/rebalance/release cycles must perform zero heap allocations"
    );
    assert!(arb.conservation_holds());
}

#[test]
fn crnmcd01_codec_round_trips_and_rejects_every_byte_tamper_and_truncation() {
    let policy = MediaCodecPolicy {
        vr_reserved_mpps: 500,
        max_sessions_per_container: 6,
        prefer_hevc_over_h264: false,
        allow_software_fallback: false,
        thermal_throttle_c: 84,
    };

    let encoded = policy.encode();
    assert_eq!(encoded.len(), ENCODED_POLICY_BYTES);
    assert_eq!(&encoded[..8], &MEDIA_CODEC_MAGIC);
    assert_eq!(MediaCodecPolicy::decode(&encoded).unwrap(), policy);

    for byte_idx in 0..ENCODED_POLICY_BYTES {
        let mut tampered = encoded;
        tampered[byte_idx] ^= 0x08;
        assert_eq!(
            MediaCodecPolicy::decode(&tampered),
            Err(MediaArbiterError::CorruptPolicyRecord),
            "byte {byte_idx} flip must fail closed"
        );
        assert_eq!(
            MediaCodecPolicy::decode_or_default(&tampered),
            MediaCodecPolicy::default()
        );
    }

    assert_eq!(
        MediaCodecPolicy::decode(&encoded[..ENCODED_POLICY_BYTES - 1]),
        Err(MediaArbiterError::CorruptPolicyRecord)
    );
    let mut extra = encoded.to_vec();
    extra.push(0);
    assert_eq!(
        MediaCodecPolicy::decode(&extra),
        Err(MediaArbiterError::CorruptPolicyRecord)
    );
}

#[test]
fn builtin_selftest_passes_all_invariants() {
    let report = run_selftest().expect("media codec arbiter selftest must pass");
    assert!(report.turing_av1_fallback_verified);
    assert!(report.vr_120hz_admission_verified);
    assert!(report.container_quota_verified);
    assert!(report.conservation_verified);
    assert!(report.codec_verified);
}
