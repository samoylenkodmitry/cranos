use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::media_session_policy::{
    ActionReason, AudioFocusMode, MAX_ARTIST_BYTES, MAX_MEDIA_SESSIONS, MAX_TITLE_BYTES,
    MEDIA_POLICY_CODEC_MAGIC, MediaBroker, MediaCapabilities, MediaKeyCommand, MediaMetadata,
    MediaOwner, MediaPolicyError, MediaSession, MediaSessionPolicyConfig, PlaybackState, SessionId,
    TransportCommand, run_selftest,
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
fn multi_owner_registration_and_mru_hardware_media_key_routing() {
    let mut broker = MediaBroker::new();
    assert_eq!(broker.active_control_target(), None);

    assert_eq!(
        broker.register_session(MediaSession::new(SessionId(0), MediaOwner::NativeApp(1))),
        Err(MediaPolicyError::InvalidId)
    );

    let s_native = SessionId(1);
    let s_container = SessionId(2);
    let s_vr = SessionId(3);

    broker
        .register_session(
            MediaSession::new(s_native, MediaOwner::NativeApp(10))
                .with_state(PlaybackState::Paused)
                .with_metadata(MediaMetadata::from_raw(
                    "Initial Track",
                    "Artist A",
                    "Album A",
                ))
                .with_progress(15_000, 120_000),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(s_container, MediaOwner::Container(20))
                .with_state(PlaybackState::Playing)
                .with_progress(30_000, 90_000),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(s_vr, MediaOwner::VrSession(30))
                .with_state(PlaybackState::Paused)
                .with_capabilities(MediaCapabilities {
                    can_play: true,
                    can_pause: true,
                    can_stop: true,
                    can_next: false,
                    can_prev: false,
                    can_seek: false,
                }),
        )
        .unwrap();

    // Duplicate ID rejected; cross-owner updates rejected.
    assert_eq!(
        broker.register_session(MediaSession::new(s_native, MediaOwner::NativeApp(10))),
        Err(MediaPolicyError::AlreadyExists)
    );
    assert_eq!(
        broker.update_state_as(MediaOwner::Container(99), s_native, PlaybackState::Playing),
        Err(MediaPolicyError::PermissionDenied)
    );

    // Hardware PlayPause hits the active playing container session first.
    let batch = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.actions()[0].session_id, s_container);
    assert_eq!(batch.actions()[0].command, TransportCommand::Pause);
    assert_eq!(batch.actions()[0].reason, ActionReason::HardwareMediaKey);

    // With all sessions paused, MRU target is the just-paused container session.
    let resumed = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed.actions()[0].session_id, s_container);
    assert_eq!(resumed.actions()[0].command, TransportCommand::Play);

    // Seek clamping & Next/Prev work on s_container.
    let seek_fwd = broker.dispatch_media_key(MediaKeyCommand::SeekByMs(500_000));
    assert_eq!(
        seek_fwd.actions()[0].command,
        TransportCommand::SeekToMs(90_000)
    );
    let seek_back = broker.dispatch_media_key(MediaKeyCommand::SeekByMs(-1_000_000));
    assert_eq!(
        seek_back.actions()[0].command,
        TransportCommand::SeekToMs(0)
    );
    assert_eq!(
        broker
            .dispatch_media_key(MediaKeyCommand::NextTrack)
            .actions()[0]
            .command,
        TransportCommand::NextTrack
    );
    assert_eq!(
        broker
            .dispatch_media_key(MediaKeyCommand::PrevTrack)
            .actions()[0]
            .command,
        TransportCommand::PrevTrack
    );

    // Update VR session to Playing -> becomes MRU target; lacks next/seek capabilities cleanly.
    broker
        .update_state_as(MediaOwner::VrSession(30), s_vr, PlaybackState::Playing)
        .unwrap();
    assert_eq!(broker.active_control_target(), Some(s_vr));
    assert!(
        broker
            .dispatch_media_key(MediaKeyCommand::NextTrack)
            .is_empty()
    );
    assert!(
        broker
            .dispatch_media_key(MediaKeyCommand::SeekByMs(5_000))
            .is_empty()
    );
    assert_eq!(
        broker.dispatch_media_key(MediaKeyCommand::Stop).actions()[0].command,
        TransportCommand::Stop
    );

    // Capacity bound enforcement up to MAX_MEDIA_SESSIONS.
    for extra in 4..=(MAX_MEDIA_SESSIONS as u64) {
        broker
            .register_session(MediaSession::new(
                SessionId(extra),
                MediaOwner::NativeApp(extra as u32),
            ))
            .unwrap();
    }
    assert_eq!(
        broker.register_session(MediaSession::new(SessionId(999), MediaOwner::NativeApp(1))),
        Err(MediaPolicyError::CapacityExceeded)
    );
}

#[test]
fn audio_focus_exclusive_transient_duck_and_call_pause_resume() {
    let mut broker = MediaBroker::new();
    let player_a = SessionId(1);
    let player_b = SessionId(2);
    let tts_alert = SessionId(3);
    let voice_call = SessionId(4);
    let paused_user = SessionId(5);

    broker
        .register_session(
            MediaSession::new(player_a, MediaOwner::NativeApp(1))
                .with_state(PlaybackState::Playing),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(player_b, MediaOwner::Container(2)).with_state(PlaybackState::Paused),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(paused_user, MediaOwner::NativeApp(3))
                .with_state(PlaybackState::Paused),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(tts_alert, MediaOwner::NativeApp(4))
                .with_state(PlaybackState::Playing),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(voice_call, MediaOwner::Container(5))
                .with_state(PlaybackState::Playing),
        )
        .unwrap();

    // GainExclusive on player_b starts player_b and pauses player_a, tts_alert, voice_call (competing active ones).
    let exc = broker
        .request_audio_focus(player_b, AudioFocusMode::GainExclusive)
        .unwrap();
    assert!(exc.actions().iter().any(|a| a.session_id == player_a
        && a.command == TransportCommand::Pause
        && a.reason == ActionReason::FocusPreempt));
    assert_eq!(
        broker.session(player_b).map(|s| s.state),
        Some(PlaybackState::Playing)
    );

    // Re-activate tts_alert transiently with GainTransientDuck -> ducks player_b to 40% without pausing.
    broker
        .update_state_as(MediaOwner::NativeApp(4), tts_alert, PlaybackState::Playing)
        .unwrap();
    let duck = broker
        .request_audio_focus(tts_alert, AudioFocusMode::GainTransientDuck)
        .unwrap();
    assert_eq!(duck.len(), 1);
    assert_eq!(duck.actions()[0].session_id, player_b);
    assert_eq!(duck.actions()[0].command, TransportCommand::DuckPct(40));
    assert_eq!(duck.actions()[0].reason, ActionReason::FocusDuck);
    assert!(broker.session(player_b).unwrap().ducked);

    // Unregistering transient duck holder automatically restores gain without permanent ducking!
    let restore_duck = broker.unregister_session(tts_alert).unwrap();
    assert_eq!(restore_duck.len(), 1);
    assert_eq!(restore_duck.actions()[0].session_id, player_b);
    assert_eq!(
        restore_duck.actions()[0].command,
        TransportCommand::RestoreGain
    );
    assert!(!broker.session(player_b).unwrap().ducked);

    // Incoming call takes GainTransientMayPause -> pauses player_b, leaves user-paused paused_user paused.
    broker
        .update_state_as(MediaOwner::Container(5), voice_call, PlaybackState::Playing)
        .unwrap();
    let call_start = broker
        .request_audio_focus(voice_call, AudioFocusMode::GainTransientMayPause)
        .unwrap();
    assert_eq!(call_start.len(), 1);
    assert_eq!(call_start.actions()[0].session_id, player_b);
    assert_eq!(call_start.actions()[0].command, TransportCommand::Pause);

    // Releasing call resumes player_b automatically, leaving paused_user paused.
    let call_end = broker.release_audio_focus(voice_call).unwrap();
    assert_eq!(call_end.len(), 1);
    assert_eq!(call_end.actions()[0].session_id, player_b);
    assert_eq!(call_end.actions()[0].command, TransportCommand::Play);
    assert_eq!(call_end.actions()[0].reason, ActionReason::FocusRestore);
    assert_eq!(
        broker.session(paused_user).map(|s| s.state),
        Some(PlaybackState::Paused)
    );

    // If screen locks while call is running, releasing the call must NOT blast audio over locked screen!
    let _ = broker
        .request_audio_focus(voice_call, AudioFocusMode::GainTransientMayPause)
        .unwrap();
    let _ = broker.on_lock_screen(true);
    let locked_release = broker.release_audio_focus(voice_call).unwrap();
    assert!(locked_release.is_empty());
    assert_eq!(
        broker.session(player_b).map(|s| s.state),
        Some(PlaybackState::Paused)
    );
}

#[test]
fn hardware_unplug_vr_detach_lock_screen_and_unconditional_s3_pause() {
    let mut broker = MediaBroker::new();
    let s1 = SessionId(10);
    let s2 = SessionId(11);
    broker
        .register_session(
            MediaSession::new(s1, MediaOwner::NativeApp(1)).with_state(PlaybackState::Playing),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(s2, MediaOwner::VrSession(2)).with_state(PlaybackState::Buffering),
        )
        .unwrap();

    // Headphone unplug pauses both active sessions cleanly.
    let hp = broker.on_headphones_unplugged();
    assert_eq!(hp.len(), 2);
    assert!(
        hp.actions()
            .iter()
            .all(|a| a.command == TransportCommand::Pause
                && a.reason == ActionReason::HeadphoneUnplug)
    );

    // Resume and test VR detach pause.
    broker
        .update_state_as(MediaOwner::NativeApp(1), s1, PlaybackState::Playing)
        .unwrap();
    broker
        .update_state_as(MediaOwner::VrSession(2), s2, PlaybackState::Playing)
        .unwrap();
    let vr = broker.on_vr_detached();
    assert_eq!(vr.len(), 2);
    assert!(
        vr.actions()
            .iter()
            .all(|a| a.command == TransportCommand::Pause && a.reason == ActionReason::VrDetach)
    );

    // Turn off pause_on_output_unplug & pause_on_lock -> unplug and lock do not pause, yet S3 still pauses unconditionally!
    broker
        .set_policy(MediaSessionPolicyConfig {
            pause_on_output_unplug: false,
            pause_on_lock: false,
            redact_metadata_on_lock: true,
            auto_resume_after_transient_call: true,
            exclusive_media_focus: true,
            transient_duck_pct: 40,
        })
        .unwrap();
    broker
        .update_state_as(MediaOwner::NativeApp(1), s1, PlaybackState::Playing)
        .unwrap();
    assert!(broker.on_headphones_unplugged().is_empty());
    assert!(broker.on_vr_detached().is_empty());
    assert!(broker.on_lock_screen(true).is_empty());
    assert!(broker.is_screen_locked());
    assert_eq!(
        broker.session(s1).map(|s| s.state),
        Some(PlaybackState::Playing)
    );

    // S3 sleep ALWAYS pauses unconditionally.
    let s3 = broker.on_suspend_s3();
    assert_eq!(s3.len(), 1);
    assert_eq!(s3.actions()[0].session_id, s1);
    assert_eq!(s3.actions()[0].command, TransportCommand::Pause);
    assert_eq!(s3.actions()[0].reason, ActionReason::SuspendS3);
    assert_eq!(
        broker.session(s1).map(|s| s.state),
        Some(PlaybackState::Paused)
    );
}

#[test]
fn metadata_redaction_and_120_malformed_bidi_control_sanitization() {
    let mut broker = MediaBroker::new();
    let sid = SessionId(42);
    broker
        .register_session(
            MediaSession::new(sid, MediaOwner::Container(7)).with_state(PlaybackState::Playing),
        )
        .unwrap();

    let bidi_samples = [
        "\u{202E}evil_exe.mp3",
        "\u{2066}Track\u{2069}\x00\x07",
        "\u{200F}\u{061C}Secret\nTitle\t\r",
        "   Leading\u{001B}[31mANSI\x7f   ",
        "🎵🎶🎧🔥",
    ];

    // Run 120 fuzz-like sanitization rounds with injected control/bidi chars and >MAX_TITLE_BYTES strings.
    for i in 0..120usize {
        let base = bidi_samples[i % bidi_samples.len()];
        let overlong = format!("{base}_{i}_{}", "🎵🎶".repeat(30));
        let artist_raw = format!("\u{202A}Artist\u{0000}{i}_{}", "A".repeat(80));
        let album_raw = format!("\u{202D}Album\n{i}");
        broker
            .update_metadata_as(
                MediaOwner::Container(7),
                sid,
                &overlong,
                &artist_raw,
                &album_raw,
            )
            .unwrap();

        let vis = broker.visible_metadata(sid).unwrap();
        assert!(!vis.redacted);
        assert!(vis.title.len() <= MAX_TITLE_BYTES);
        assert!(vis.artist.len() <= MAX_ARTIST_BYTES);
        assert!(!vis.title.as_str().chars().any(|c| {
            c.is_control()
                || matches!(c, '\u{061C}' | '\u{200E}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
        }));
    }

    // Verify exact sanitization and lock-screen redaction preservation.
    broker
        .update_metadata_as(
            MediaOwner::Container(7),
            sid,
            "  Private \u{202E}Confidential \nPodcast  ",
            "Host\u{2066} Name",
            "Season 1\t",
        )
        .unwrap();
    let unlocked = broker.visible_metadata(sid).unwrap();
    assert_eq!(unlocked.title.as_str(), "Private Confidential Podcast");
    assert_eq!(unlocked.artist.as_str(), "Host Name");
    assert_eq!(unlocked.album.as_str(), "Season 1");

    let _ = broker.on_lock_screen(true);
    let locked = broker.visible_metadata(sid).unwrap();
    assert!(locked.redacted);
    assert_eq!(locked.title.as_str(), "Hidden while locked");
    assert!(locked.artist.is_empty());
    assert!(locked.album.is_empty());

    let _ = broker.on_lock_screen(false);
    let after_unlock = broker.visible_metadata(sid).unwrap();
    assert!(!after_unlock.redacted);
    assert_eq!(after_unlock.title.as_str(), "Private Confidential Podcast");
}

#[test]
fn codec_crnmed01_roundtrip_and_tamper_rejection() {
    let cfg = MediaSessionPolicyConfig {
        pause_on_output_unplug: false,
        pause_on_lock: true,
        redact_metadata_on_lock: false,
        auto_resume_after_transient_call: false,
        exclusive_media_focus: true,
        transient_duck_pct: 65,
    };
    let encoded = cfg.encode();
    assert_eq!(&encoded[..8], MEDIA_POLICY_CODEC_MAGIC);
    assert_eq!(MediaSessionPolicyConfig::decode(&encoded), Ok(cfg));

    // Truncated & overlong fail.
    assert_eq!(
        MediaSessionPolicyConfig::decode(&encoded[..19]),
        Err(MediaPolicyError::InvalidCodecLength)
    );
    let mut overlong = cfg.encode_vec();
    overlong.push(0);
    assert_eq!(
        MediaSessionPolicyConfig::decode(&overlong),
        Err(MediaPolicyError::InvalidCodecLength)
    );

    // Bad magic & unsupported version fail.
    let mut bad_magic = encoded;
    bad_magic[0] = b'X';
    assert_eq!(
        MediaSessionPolicyConfig::decode(&bad_magic),
        Err(MediaPolicyError::BadMagic)
    );
    let mut bad_ver = encoded;
    bad_ver[8] = 2;
    assert_eq!(
        MediaSessionPolicyConfig::decode(&bad_ver),
        Err(MediaPolicyError::UnsupportedVersion)
    );

    // Bit-flip triggers CRC32 mismatch; decode_or_default falls back safely without mutating live broker.
    let mut tampered = encoded;
    tampered[12] ^= 0x04;
    assert_eq!(
        MediaSessionPolicyConfig::decode(&tampered),
        Err(MediaPolicyError::ChecksumMismatch)
    );
    assert_eq!(
        MediaSessionPolicyConfig::decode_or_default(&tampered),
        MediaSessionPolicyConfig::default_const()
    );

    let mut broker = MediaBroker::with_policy(cfg);
    assert_eq!(
        broker.apply_codec(&tampered),
        Err(MediaPolicyError::ChecksumMismatch)
    );
    assert_eq!(broker.policy(), cfg);
}

#[test]
fn zero_allocation_hot_path_1000_dispatches_and_selftest() {
    let mut broker = MediaBroker::new();
    let s1 = SessionId(1);
    let s2 = SessionId(2);
    let call = SessionId(3);
    broker
        .register_session(
            MediaSession::new(s1, MediaOwner::NativeApp(1))
                .with_state(PlaybackState::Playing)
                .with_progress(10_000, 60_000),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(s2, MediaOwner::Container(2)).with_state(PlaybackState::Paused),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(call, MediaOwner::VrSession(3)).with_state(PlaybackState::Stopped),
        )
        .unwrap();

    // Warm up outside measured region, then measure 1,000 hot-path cycles on this thread.
    let _ = broker.dispatch_media_key(MediaKeyCommand::NextTrack);
    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|flag| flag.set(true));

    for idx in 0..1_000u32 {
        let _ = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
        let _ = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
        let _ = broker.dispatch_media_key(MediaKeyCommand::SeekByMs(250));
        let _ = broker.request_audio_focus(call, AudioFocusMode::GainTransientDuck);
        let _ = broker.release_audio_focus(call);
        if idx % 10 == 0 {
            let _ = broker.on_headphones_unplugged();
            let _ = broker.dispatch_media_key(MediaKeyCommand::Play);
        }
        if idx % 20 == 0 {
            let _ = broker.on_lock_screen(true);
            let _ = broker.on_lock_screen(false);
            let _ = broker.on_vr_detached();
            let _ = broker.on_suspend_s3();
            let _ = broker.dispatch_media_key(MediaKeyCommand::Play);
        }
    }

    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    let calls = THREAD_ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = THREAD_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(calls, 0, "expected 0 heap alloc calls, got {calls}");
    assert_eq!(bytes, 0, "expected 0 heap alloc bytes, got {bytes}");

    let report = run_selftest();
    assert!(report.ok, "selftest failed: {}", report.to_json());
}
