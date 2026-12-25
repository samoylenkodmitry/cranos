use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::audio_router::{
    AUDIO_ROUTER_CODEC_MAGIC, AudioEndpoint, AudioQuantum, AudioRouter, AudioRouterError,
    AudioStream, DuckingConfig, EndpointClass, EndpointId, EndpointKind, EndpointState, MixPlan,
    OutputRouteMode, OwnerKind, RouteChangeReason, StreamDirection, StreamId, StreamRole,
    StreamTarget, apply_soft_clip_s16, mix_s16le_for_sink, run_selftest,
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
fn hotplug_connect_disconnect_and_fault_failover_chain() {
    let spk = EndpointId(1);
    let hdmi = EndpointId(2);
    let jack = EndpointId(3);
    let usb = EndpointId(4);
    let vr = EndpointId(5);
    let mic_int = EndpointId(10);
    let mic_usb = EndpointId(11);
    let mic_vr = EndpointId(12);

    let mut router = AudioRouter::new();
    assert_eq!(router.active_output(), None);
    assert_eq!(router.active_input(), None);

    router
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(mic_int, EndpointKind::InternalMic))
        .unwrap();
    assert_eq!(router.active_output(), Some(spk));
    assert_eq!(router.active_input(), Some(mic_int));

    // HDMI monitor hotplug takes precedence over internal speakers.
    router
        .connect_endpoint(AudioEndpoint::new(
            hdmi,
            EndpointKind::HdmiDisplayAudio { display_id: 2 },
        ))
        .unwrap();
    assert_eq!(router.active_output(), Some(hdmi));

    // Unplugging HDMI fails over seamlessly back to speakers.
    router.disconnect_endpoint(hdmi).unwrap();
    assert_eq!(router.active_output(), Some(spk));
    assert_eq!(router.failover_count(), 1);
    assert_eq!(
        router.snapshot().last_route_reason,
        RouteChangeReason::Failover
    );

    // Attach jack -> USB DAC -> VR headset + USB/VR mics.
    router
        .connect_endpoint(AudioEndpoint::new(jack, EndpointKind::HeadphonesJack))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            usb,
            EndpointKind::UsbAudioDac { bus: 1, addr: 4 },
        ))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 77 },
        ))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            mic_usb,
            EndpointKind::UsbMic { bus: 1, addr: 5 },
        ))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            mic_vr,
            EndpointKind::VrHeadsetMic { session_id: 77 },
        ))
        .unwrap();
    assert_eq!(router.active_output(), Some(vr));
    assert_eq!(router.active_input(), Some(mic_vr));

    // Cascade unplug & fault chain never drops to silence or leaves dangling IDs.
    router.disconnect_endpoint(vr).unwrap();
    router.disconnect_endpoint(mic_vr).unwrap();
    assert_eq!(router.active_output(), Some(usb));
    assert_eq!(router.active_input(), Some(mic_usb));

    router
        .set_endpoint_state(usb, EndpointState::Faulted)
        .unwrap();
    router
        .set_endpoint_state(mic_usb, EndpointState::Suspended)
        .unwrap();
    assert_eq!(router.active_output(), Some(jack));
    assert_eq!(router.active_input(), Some(mic_int));

    router.disconnect_endpoint(jack).unwrap();
    assert_eq!(router.active_output(), Some(spk));
    assert_eq!(router.failover_count(), 4);
}

#[test]
fn vr_dual_mirror_and_per_stream_target_failover() {
    let spk = EndpointId(1);
    let vr = EndpointId(2);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(
            AudioEndpoint::new(spk, EndpointKind::InternalSpeakers).with_volume_pct(80),
        )
        .unwrap();
    router
        .connect_endpoint(
            AudioEndpoint::new(vr, EndpointKind::VrHeadsetSink { session_id: 1 })
                .with_volume_pct(100),
        )
        .unwrap();

    // User pins desktop default route to speakers while VR is attached.
    router
        .set_route_mode(OutputRouteMode::SingleActive(spk))
        .unwrap();

    let game_stream = StreamId(101);
    let notify_stream = StreamId(102);
    router
        .register_stream(
            AudioStream::new(
                game_stream,
                OwnerKind::Container(3),
                StreamDirection::Playback,
                StreamRole::GameVr,
            )
            .with_target(StreamTarget::PreferClass(EndpointClass::VrHeadsetSink)),
        )
        .unwrap();
    router
        .register_stream(
            AudioStream::new(
                notify_stream,
                OwnerKind::System,
                StreamDirection::Playback,
                StreamRole::SystemNotification,
            )
            .with_target(StreamTarget::Default),
        )
        .unwrap();

    // GameVr targets Quest VR automatically while notifications remain on speakers.
    let plan = router.plan_mix();
    assert_eq!(
        plan.route_for(game_stream, vr)
            .map(|r| r.effective_gain_pct),
        Some(100)
    );
    assert_eq!(
        plan.route_for(notify_stream, spk)
            .map(|r| r.effective_gain_pct),
        Some(80)
    );
    assert!(plan.route_for(notify_stream, vr).is_none());

    // VR detaches -> GameVr seamlessly falls back to speakers with zero silence.
    router.disconnect_endpoint(vr).unwrap();
    let fallback_plan = router.plan_mix();
    assert_eq!(
        fallback_plan
            .route_for(game_stream, spk)
            .map(|r| r.effective_gain_pct),
        Some(80)
    );

    // Reattach VR and activate DualMirror (VR 100%, Speakers secondary 50% * 80% endpoint = 40%).
    router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 2 },
        ))
        .unwrap();
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 50,
        })
        .unwrap();

    let mirror_plan = router.plan_mix();
    assert_eq!(
        mirror_plan
            .route_for(game_stream, vr)
            .map(|r| (r.effective_gain_pct, r.is_mirror_secondary)),
        Some((100, false))
    );
    assert_eq!(
        mirror_plan
            .route_for(game_stream, spk)
            .map(|r| (r.effective_gain_pct, r.is_mirror_secondary)),
        Some((40, true))
    );

    // Verify independent dual-sink PCM output scaling without hardcoding.
    let game_pcm = [10_000i16, -20_000, 12_000, -8_000];
    let notify_pcm = [0i16; 4];
    let mut vr_out = [0i16; 4];
    let mut spk_out = [0i16; 4];
    mix_s16le_for_sink(
        &mirror_plan,
        vr,
        &[(game_stream, &game_pcm), (notify_stream, &notify_pcm)],
        &mut vr_out,
    );
    mix_s16le_for_sink(
        &mirror_plan,
        spk,
        &[(game_stream, &game_pcm), (notify_stream, &notify_pcm)],
        &mut spk_out,
    );
    assert_eq!(vr_out, [10_000, -20_000, 12_000, -8_000]);
    assert_eq!(spk_out, [4_000, -8_000, 4_800, -3_200]);

    // Disconnect primary VR in DualMirror -> degrades cleanly to SingleActive(spk), zero dangling sink.
    router.disconnect_endpoint(vr).unwrap();
    assert_eq!(
        router.route_mode(),
        Some(OutputRouteMode::SingleActive(spk))
    );
    assert_eq!(router.active_output(), Some(spk));
}

#[test]
fn per_app_gain_soft_clip_and_communication_ducking() {
    let spk = EndpointId(1);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .unwrap();
    router
        .set_ducking_config(DuckingConfig {
            enabled: true,
            duck_pct: 40,
            attack_step_pct: 15,
            release_step_pct: 20,
        })
        .unwrap();

    let music = StreamId(1);
    let game = StreamId(2);
    let alert = StreamId(3);
    let call = StreamId(4);

    router
        .register_stream(
            AudioStream::new(
                music,
                OwnerKind::NativeApp(7),
                StreamDirection::Playback,
                StreamRole::Media,
            )
            .with_gain_pct(250),
        )
        .unwrap();
    // 250% must clamp strictly to 150%.
    assert_eq!(router.stream(music).map(|s| s.gain_pct), Some(150));

    // Cross-owner isolation: container cannot modify native app's volume or mute.
    assert_eq!(
        router.set_stream_gain_as(OwnerKind::Container(9), music, 10),
        Err(AudioRouterError::PermissionDenied)
    );
    assert_eq!(
        router.set_stream_muted_as(OwnerKind::Container(9), music, true),
        Err(AudioRouterError::PermissionDenied)
    );

    // Owner can adjust cleanly within ceiling.
    assert_eq!(
        router.set_stream_gain_as(OwnerKind::NativeApp(7), music, 120),
        Ok(120)
    );

    router
        .register_stream(AudioStream::new(
            game,
            OwnerKind::Container(2),
            StreamDirection::Playback,
            StreamRole::GameVr,
        ))
        .unwrap();
    router
        .register_stream(AudioStream::new(
            alert,
            OwnerKind::System,
            StreamDirection::Playback,
            StreamRole::SystemNotification,
        ))
        .unwrap();

    // Soft-clipping check: <=24576 passes bit-exact; extreme overdriven samples clip smoothly without wrap or panic.
    assert_eq!(apply_soft_clip_s16(24_000), 24_000);
    assert_eq!(apply_soft_clip_s16(-24_000), -24_000);
    let over = apply_soft_clip_s16(40_000);
    assert!(
        over > 24_576 && over < 32_767,
        "expected knee compression, got {over}"
    );
    assert_eq!(apply_soft_clip_s16(i32::MAX), 32_767);
    assert_eq!(apply_soft_clip_s16(i32::MIN), -32_767);

    // Register VoiceCall and step ducking attack curve: 0 -> 15 -> 30 -> 40%.
    router
        .register_stream(AudioStream::new(
            call,
            OwnerKind::NativeApp(8),
            StreamDirection::Playback,
            StreamRole::VoiceCall,
        ))
        .unwrap();

    router.tick_quantum(false, 100);
    assert_eq!(router.duck_attenuation_pct(), 15);
    router.tick_quantum(false, 100);
    assert_eq!(router.duck_attenuation_pct(), 30);
    router.tick_quantum(false, 100);
    assert_eq!(router.duck_attenuation_pct(), 40);

    let ducked = router.plan_mix();
    assert!(ducked.ducking_active);
    // Music 120% * (100 - 40)% = 72%; Game 100% * 60% = 60%; Alert & Call remain 100%.
    assert_eq!(
        ducked
            .route_for(music, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((72, true))
    );
    assert_eq!(
        ducked
            .route_for(game, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((60, true))
    );
    assert_eq!(
        ducked
            .route_for(alert, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((100, false))
    );
    assert_eq!(
        ducked
            .route_for(call, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((100, false))
    );

    // Call ends -> smooth release 40 -> 20 -> 0%, restoring exact original gains.
    router.unregister_stream(call).unwrap();
    router.tick_quantum(false, 100);
    assert_eq!(router.duck_attenuation_pct(), 20);
    router.tick_quantum(false, 100);
    assert_eq!(router.duck_attenuation_pct(), 0);

    let restored = router.plan_mix();
    assert!(!restored.ducking_active);
    assert_eq!(
        restored
            .route_for(music, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((120, false))
    );
    assert_eq!(
        restored
            .route_for(game, spk)
            .map(|r| (r.effective_gain_pct, r.ducked)),
        Some((100, false))
    );
}

#[test]
fn hardware_mic_mute_blocks_150_adversarial_container_unmute_attempts() {
    let mic = EndpointId(10);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic))
        .unwrap();

    // Register a container capture stream while mic switch is off, then engage hardware mute.
    let existing_cap = StreamId(200);
    router
        .register_stream(AudioStream::new(
            existing_cap,
            OwnerKind::Container(1),
            StreamDirection::Capture,
            StreamRole::VoiceCall,
        ))
        .unwrap();
    assert_eq!(router.plan_mix().captures()[0].effective_gain_pct, 100);

    router.set_hardware_mic_mute(true);

    // 150 adversarial attempts (registering new unmuted streams + calling set_stream_muted_as(..., false)).
    let mut denied_attempts = 0usize;
    for i in 0..150u64 {
        let owner = OwnerKind::Container((i % 10 + 1) as u32);
        let probe_id = StreamId(1_000 + i);
        let reg_res = router.register_stream(AudioStream::new(
            probe_id,
            owner,
            StreamDirection::Capture,
            StreamRole::VoiceCall,
        ));
        if reg_res == Err(AudioRouterError::HardwareMicMuted) {
            denied_attempts += 1;
        }
        if router.set_stream_muted_as(OwnerKind::Container(1), existing_cap, false)
            == Err(AudioRouterError::HardwareMicMuted)
        {
            denied_attempts += 1;
        }
    }
    assert_eq!(denied_attempts, 300);

    let plan = router.plan_mix();
    assert!(plan.hardware_mic_mute);
    assert!(
        plan.captures()
            .iter()
            .all(|c| { c.silenced && c.silenced_by_hardware_switch && c.effective_gain_pct == 0 })
    );

    // Capture PCM slice must be strictly zeroed at router boundary.
    let mut cap_buf = [12_345i16, -22_000, 9_999, -1];
    router.filter_capture_s16le(&mut cap_buf);
    assert_eq!(cap_buf, [0, 0, 0, 0]);

    // Clearing hardware mic-mute resumes clean capture.
    router.set_hardware_mic_mute(false);
    let mut live_buf = [10_000i16, -10_000];
    router.filter_capture_s16le(&mut live_buf);
    assert_eq!(live_buf, [10_000, -10_000]);
}

#[test]
fn vr_pacing_underrun_recovery_and_codec_corruption_rejection() {
    let spk = EndpointId(1);
    let vr = EndpointId(2);
    let mic = EndpointId(3);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(
            AudioEndpoint::new(spk, EndpointKind::InternalSpeakers).with_volume_pct(75),
        )
        .unwrap();
    router
        .connect_endpoint(
            AudioEndpoint::new(vr, EndpointKind::VrHeadsetSink { session_id: 4 })
                .with_volume_pct(95),
        )
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic).with_muted(true))
        .unwrap();
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 60,
        })
        .unwrap();
    router.set_hardware_mic_mute(true);
    router
        .configure_pacing(48_000, AudioQuantum::VrLowLatency128, 12_000)
        .unwrap();
    assert_eq!(router.pacing().quantum.frames(), 128);
    assert_eq!(router.pacing().quantum.period_us(48_000), 2_666);
    assert_eq!(router.pacing().drift_ppm, 5_000); // clamped strictly at MAX_DRIFT_PPM

    router.set_quantum(AudioQuantum::PowerSave512);
    assert_eq!(router.pacing().quantum.frames(), 512);
    router.set_quantum(AudioQuantum::VrLowLatency128);

    // Inject 3 consecutive underruns then recover cleanly over 1,000 normal quanta.
    for _ in 0..3 {
        router.tick_quantum(true, 3_000);
    }
    assert!(!router.pacing().within_budget());
    for _ in 0..1_000 {
        router.tick_quantum(false, 200);
    }
    let pacing = router.pacing();
    assert_eq!(pacing.underruns, 3);
    assert_eq!(pacing.consecutive_underruns, 0);
    assert_eq!(pacing.recovery_count, 1);
    assert!(pacing.within_budget());

    // Codec round-trip onto fresh router restores levels, mute, mirror, ducking, and quantum.
    let encoded = router.encode_codec();
    assert_eq!(&encoded[..8], AUDIO_ROUTER_CODEC_MAGIC);

    let mut fresh = AudioRouter::new();
    fresh
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .unwrap();
    fresh
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 4 },
        ))
        .unwrap();
    fresh
        .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic))
        .unwrap();
    let restored_mirror = fresh.apply_codec(&encoded).unwrap();
    assert_eq!(restored_mirror.map(|m| m.secondary_gain_pct), Some(60));
    assert_eq!(fresh.endpoint(spk).map(|e| e.volume_pct), Some(75));
    assert_eq!(fresh.endpoint(vr).map(|e| e.volume_pct), Some(95));
    assert_eq!(fresh.endpoint(mic).map(|e| e.muted), Some(true));
    assert!(fresh.hardware_mic_mute());
    assert_eq!(fresh.pacing().quantum, AudioQuantum::VrLowLatency128);
    assert_eq!(
        fresh.route_mode(),
        Some(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 60,
        })
    );

    // Snapshot state prior to corrupt codec rejection must remain strictly unchanged.
    let before = fresh.snapshot();
    assert_eq!(
        fresh.apply_codec(&encoded[..20]),
        Err(AudioRouterError::InvalidCodecLength)
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        fresh.apply_codec(&bad_magic),
        Err(AudioRouterError::BadMagic)
    );
    let mut bad_ver = encoded.clone();
    bad_ver[8] = 99;
    assert_eq!(
        fresh.apply_codec(&bad_ver),
        Err(AudioRouterError::UnsupportedVersion)
    );
    let mut bad_crc = encoded.clone();
    bad_crc[15] ^= 0x01;
    assert_eq!(
        fresh.apply_codec(&bad_crc),
        Err(AudioRouterError::ChecksumMismatch)
    );
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert_eq!(
        fresh.apply_codec(&trailing),
        Err(AudioRouterError::InvalidCodecLength)
    );
    let mut truncated_ep = encoded.clone();
    truncated_ep.truncate(encoded.len() - 8);
    assert_eq!(
        fresh.apply_codec(&truncated_ep),
        Err(AudioRouterError::InvalidCodecLength)
    );
    assert_eq!(fresh.snapshot(), before);
}

#[test]
fn steady_state_mix_plan_and_pcm_mixing_perform_zero_heap_allocations() {
    let spk = EndpointId(1);
    let vr = EndpointId(2);
    let mic = EndpointId(3);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 1 },
        ))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic))
        .unwrap();
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 70,
        })
        .unwrap();

    let s1 = StreamId(1);
    let s2 = StreamId(2);
    let cap = StreamId(3);
    router
        .register_stream(AudioStream::new(
            s1,
            OwnerKind::Container(1),
            StreamDirection::Playback,
            StreamRole::GameVr,
        ))
        .unwrap();
    router
        .register_stream(AudioStream::new(
            s2,
            OwnerKind::NativeApp(2),
            StreamDirection::Playback,
            StreamRole::VoiceCall,
        ))
        .unwrap();
    router
        .register_stream(AudioStream::new(
            cap,
            OwnerKind::Container(1),
            StreamDirection::Capture,
            StreamRole::VoiceCall,
        ))
        .unwrap();

    let mut plan = MixPlan::new();
    let pcm1 = [1_000i16; 128];
    let pcm2 = [500i16; 128];
    let mut out_vr = [0i16; 128];
    let mut out_spk = [0i16; 128];
    let mut cap_buf = [2_000i16; 128];

    // Warm up allocator bookkeeping outside measurement window, then verify 0 allocs over 1,000 cycles.
    router.plan_mix_into(&mut plan);
    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|flag| flag.set(true));

    for idx in 0..1_000u32 {
        router.tick_quantum(false, 100);
        router.plan_mix_into(&mut plan);
        mix_s16le_for_sink(&plan, vr, &[(s1, &pcm1), (s2, &pcm2)], &mut out_vr);
        mix_s16le_for_sink(&plan, spk, &[(s1, &pcm1), (s2, &pcm2)], &mut out_spk);
        if idx % 2 == 0 {
            router.filter_capture_s16le(&mut cap_buf);
        }
    }

    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    let calls = THREAD_ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = THREAD_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(calls, 0, "expected 0 heap alloc calls, got {calls}");
    assert_eq!(bytes, 0, "expected 0 heap alloc bytes, got {bytes}");

    let report = run_selftest();
    assert!(report.ok, "selftest report failed: {}", report.to_json());
}
