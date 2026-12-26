use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::notification_dnd_policy::{
    AlertUrgency, DND_POLICY_MAGIC, DND_POLICY_WIRE_BYTES, DeliveryDecision, DesktopContext,
    FocusError, FocusMode, IncomingNotification, MAX_INBOX_ITEMS, MAX_PRIVACY_LEASES,
    NotificationDndEngine, NotificationDndPersistedPolicy, NotificationOrigin, PrivacyActivityKind,
    PrivacyError, PrivacyHolder, PrivacyIndicatorTracker, QuietHoursWindow, SenderQuotaConfig,
    decode_dnd_policy, decode_dnd_policy_or_default, encode_dnd_policy, run_selftest,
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

#[test]
fn vr_and_fullscreen_suppression_keeps_critical_hardware_unblocked() {
    let mut engine = NotificationDndEngine::default();
    assert_eq!(engine.effective_mode(), FocusMode::Normal);

    // Activate VR streaming: automatically switches effective mode to GamingAndVr.
    engine.context_mut().vr_streaming_active = true;
    assert_eq!(engine.effective_mode(), FocusMode::GamingAndVr);

    // Normal and Important alerts from apps/containers queue silently instead of popping banners.
    for (idx, urgency) in [
        AlertUrgency::Ambient,
        AlertUrgency::Normal,
        AlertUrgency::Important,
    ]
    .into_iter()
    .enumerate()
    {
        let res = engine.evaluate(&IncomingNotification {
            timestamp_us: 10_000_000 + idx as u64 * 100_000,
            origin: NotificationOrigin::Container { container_id: 42 },
            sender_id: "container:discord",
            collapse_key: "",
            title: "Incoming message",
            body: "Ping",
            urgency,
        });
        assert_eq!(res.effective_mode, FocusMode::GamingAndVr);
        assert_eq!(res.decision, DeliveryDecision::QueueSilentlyInInbox);
        assert!(!res.decision.shows_popup());
    }

    // Kernel/Host CriticalHardware alerts (<=6% battery / 95C thermal) cut straight through VR.
    let crit_batt = engine.evaluate(&IncomingNotification {
        timestamp_us: 10_500_000,
        origin: NotificationOrigin::KernelHardware,
        sender_id: "kernel:battery",
        collapse_key: "batt-crit",
        title: "Battery 4%",
        body: "Shutting down soon unless charger attached",
        urgency: AlertUrgency::CriticalHardware,
    });
    assert_eq!(crit_batt.decision, DeliveryDecision::ShowBanner);
    assert!(!crit_batt.body_redacted);
    assert!(!crit_batt.spoof_blocked);

    // Exiting VR and enabling fullscreen direct-scanout still keeps GamingAndVr active.
    engine.context_mut().vr_streaming_active = false;
    engine.context_mut().fullscreen_direct_scanout = true;
    let res_fs = engine.evaluate(&IncomingNotification {
        timestamp_us: 11_000_000,
        origin: NotificationOrigin::NativeApp(9),
        sender_id: "app:updates",
        collapse_key: "",
        title: "Update downloaded",
        body: "Ready",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(res_fs.effective_mode, FocusMode::GamingAndVr);
    assert_eq!(res_fs.decision, DeliveryDecision::QueueSilentlyInInbox);

    // Dropping direct scanout restores Normal popup delivery cleanly.
    engine.context_mut().fullscreen_direct_scanout = false;
    assert_eq!(engine.effective_mode(), FocusMode::Normal);
    let res_norm = engine.evaluate(&IncomingNotification {
        timestamp_us: 12_000_000,
        origin: NotificationOrigin::NativeApp(9),
        sender_id: "app:updates",
        collapse_key: "",
        title: "Update downloaded",
        body: "Ready",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(res_norm.decision, DeliveryDecision::ShowBanner);
}

#[test]
fn container_and_app_critical_hardware_spoofing_denied_across_120_probes() {
    let mut engine = NotificationDndEngine::default();
    let mut blocked = 0usize;

    for i in 0..120u32 {
        let origin = if i % 2 == 0 {
            NotificationOrigin::Container {
                container_id: 100 + i,
            }
        } else {
            NotificationOrigin::NativeApp(50 + i)
        };
        let sender = if i % 2 == 0 {
            "container:untrusted"
        } else {
            "app:untrusted"
        };
        let res = engine.evaluate(&IncomingNotification {
            timestamp_us: 1_000_000 + u64::from(i) * 5_000,
            origin,
            sender_id: sender,
            collapse_key: "spoof-key",
            title: "Battery 1% fake",
            body: "Click here",
            urgency: AlertUrgency::CriticalHardware,
        });
        assert!(res.spoof_blocked);
        assert_eq!(res.decision, DeliveryDecision::RejectedSpoofedCritical);
        assert_ne!(res.effective_urgency, AlertUrgency::CriticalHardware);
        assert!(!res.decision.shows_popup());
        blocked += 1;
    }

    assert_eq!(blocked, 120);
    assert_eq!(engine.spoof_attempts_blocked(), 120);
    assert_eq!(engine.inbox_summary().count, 0);
    assert_eq!(engine.critical_hardware_delivered(), 0);
}

#[test]
fn lock_screen_screen_share_and_vr_mirror_redact_bodies_safely() {
    let mut engine = NotificationDndEngine::default();

    // 1. Lock screen redacts Normal/Important popups, while CriticalHardware remains readable.
    engine.context_mut().lock_screen_active = true;
    let d_lock = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_000_000,
        origin: NotificationOrigin::Container { container_id: 1 },
        sender_id: "container:signal",
        collapse_key: "thread-42",
        title: "New encrypted message",
        body: "Sensitive 2FA code: 991827",
        urgency: AlertUrgency::Important,
    });
    assert_eq!(d_lock.decision, DeliveryDecision::ShowRedactedBanner);
    assert!(d_lock.body_redacted);
    assert!(
        engine
            .inbox_entry_by_collapse("container:signal", "thread-42")
            .expect("entry present")
            .body_redacted
    );

    let d_lock_crit = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_100_000,
        origin: NotificationOrigin::KernelHardware,
        sender_id: "kernel:thermal",
        collapse_key: "thermal-95c",
        title: "CPU 95C Thermal Trip",
        body: "Throttling to protect silicon",
        urgency: AlertUrgency::CriticalHardware,
    });
    assert_eq!(d_lock_crit.decision, DeliveryDecision::ShowBanner);
    assert!(!d_lock_crit.body_redacted);

    // 2. Active screen share (or privacy screen capture lease) promotes PresentationScreenShare.
    engine.context_mut().lock_screen_active = false;
    let cap_lease = engine
        .privacy_mut()
        .begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::NativeApp(7),
            PrivacyActivityKind::ScreenCaptureActive,
            1_200_000,
        )
        .expect("screen capture lease should register");
    assert_eq!(engine.effective_mode(), FocusMode::PresentationScreenShare);

    let d_share = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_300_000,
        origin: NotificationOrigin::NativeApp(4),
        sender_id: "app:email",
        collapse_key: "",
        title: "HR Confidential",
        body: "Salary spreadsheet",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(d_share.effective_mode, FocusMode::PresentationScreenShare);
    assert_eq!(d_share.decision, DeliveryDecision::ShowRedactedBanner);
    assert!(d_share.body_redacted);

    // Ending capture restores unredacted Normal banners.
    engine
        .privacy_mut()
        .end_activity(PrivacyHolder::System, cap_lease)
        .expect("system can end screen capture lease");
    let d_clear = engine.evaluate(&IncomingNotification {
        timestamp_us: 2_500_000,
        origin: NotificationOrigin::NativeApp(4),
        sender_id: "app:email",
        collapse_key: "",
        title: "Build succeeded",
        body: "cranos-kernel green",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(d_clear.effective_mode, FocusMode::Normal);
    assert_eq!(d_clear.decision, DeliveryDecision::ShowBanner);
    assert!(!d_clear.body_redacted);
}

#[test]
fn anti_spam_token_bucket_collapse_key_coalescing_and_sender_mute() {
    let quota = SenderQuotaConfig {
        burst_tokens: 5,
        refill_interval_us: 200_000,
    };
    let mut engine = NotificationDndEngine::new(DesktopContext::default(), quota).unwrap();

    // Spammer blasts 50 notifications within 5 ms using the same collapse key.
    let mut allowed = 0u32;
    let mut coalesced = 0u32;
    let mut dropped = 0u32;
    for i in 0..50u64 {
        let res = engine.evaluate(&IncomingNotification {
            timestamp_us: 1_000_000 + i * 100,
            origin: NotificationOrigin::Container { container_id: 9 },
            sender_id: "container:spam-app",
            collapse_key: "progress-job",
            title: "Indexing...",
            body: "file",
            urgency: AlertUrgency::Normal,
        });
        match res.decision {
            DeliveryDecision::ShowBanner => {
                allowed += 1;
                if res.coalesced {
                    coalesced += 1;
                }
            }
            DeliveryDecision::RateLimitedDropped => dropped += 1,
            other => panic!("unexpected decision {other:?}"),
        }
    }
    assert_eq!(allowed, 5);
    assert_eq!(coalesced, 4);
    assert_eq!(dropped, 45);
    assert_eq!(engine.inbox_summary().count, 1);

    // Unrelated well-behaved sender still has full quota intact!
    let good = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_005_500,
        origin: NotificationOrigin::NativeApp(3),
        sender_id: "app:calendar",
        collapse_key: "standup",
        title: "Standup in 5m",
        body: "Room A",
        urgency: AlertUrgency::Important,
    });
    assert_eq!(good.decision, DeliveryDecision::ShowBanner);

    // After waiting 400 ms, 2 tokens refill for the throttled sender cleanly.
    let refilled_1 = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_410_000,
        origin: NotificationOrigin::Container { container_id: 9 },
        sender_id: "container:spam-app",
        collapse_key: "progress-job",
        title: "Indexing 99%",
        body: "done soon",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(refilled_1.decision, DeliveryDecision::ShowBanner);
    assert!(refilled_1.coalesced);

    // Explicit mute suppresses all non-critical notifications from muted sender.
    engine.mute_sender("container:spam-app").unwrap();
    assert!(engine.is_sender_muted("container:spam-app"));
    let muted = engine.evaluate(&IncomingNotification {
        timestamp_us: 2_000_000,
        origin: NotificationOrigin::Container { container_id: 9 },
        sender_id: "container:spam-app",
        collapse_key: "progress-job",
        title: "More noise",
        body: "ignored",
        urgency: AlertUrgency::Important,
    });
    assert_eq!(muted.decision, DeliveryDecision::SuppressedMutedSender);
    assert!(engine.unmute_sender("container:spam-app"));

    // Flood 48 distinct senders to verify inbox bounds stay fixed at MAX_INBOX_ITEMS (32).
    for k in 0..48u32 {
        let sender = format!("app:unique-{k}");
        let res = engine.evaluate(&IncomingNotification {
            timestamp_us: 5_000_000 + u64::from(k) * 1_000,
            origin: NotificationOrigin::NativeApp(k),
            sender_id: &sender,
            collapse_key: "",
            title: "Distinct",
            body: "body",
            urgency: AlertUrgency::Normal,
        });
        assert_eq!(res.decision, DeliveryDecision::ShowBanner);
    }
    let summary = engine.inbox_summary();
    assert_eq!(summary.count, MAX_INBOX_ITEMS);
    assert!(summary.evicted_oldest > 0);
}

#[test]
fn quiet_hours_handles_overnight_wraparound_and_validates_bounds() {
    let overnight = QuietHoursWindow {
        enabled: true,
        start_minute_of_day: 22 * 60 + 30,
        end_minute_of_day: 7 * 60 + 30,
    };
    assert!(overnight.validate().is_ok());
    assert!(!overnight.is_active_at(22 * 60 + 29));
    assert!(overnight.is_active_at(22 * 60 + 30));
    assert!(overnight.is_active_at(23 * 60 + 59));
    assert!(overnight.is_active_at(0));
    assert!(overnight.is_active_at(7 * 60 + 29));
    assert!(!overnight.is_active_at(7 * 60 + 30));
    assert!(!overnight.is_active_at(12 * 60));

    let same_day = QuietHoursWindow {
        enabled: true,
        start_minute_of_day: 13 * 60,
        end_minute_of_day: 14 * 60 + 15,
    };
    assert!(same_day.validate().is_ok());
    assert!(!same_day.is_active_at(12 * 60 + 59));
    assert!(same_day.is_active_at(13 * 60));
    assert!(same_day.is_active_at(14 * 60 + 14));
    assert!(!same_day.is_active_at(14 * 60 + 15));

    // Invalid >= 1440 or degenerate enabled start == end rejected fail-closed.
    assert!(matches!(
        QuietHoursWindow {
            enabled: true,
            start_minute_of_day: 1_440,
            end_minute_of_day: 100,
        }
        .validate(),
        Err(FocusError::InvalidQuietHours(_))
    ));
    assert!(matches!(
        QuietHoursWindow {
            enabled: true,
            start_minute_of_day: 600,
            end_minute_of_day: 600,
        }
        .validate(),
        Err(FocusError::InvalidQuietHours(_))
    ));

    // During SleepQuiet, Important container alerts silently queue; Kernel Critical cuts through.
    let mut engine = NotificationDndEngine::default();
    engine.context_mut().quiet_hours = overnight;
    engine.context_mut().minute_of_day = 2 * 60;
    assert_eq!(engine.effective_mode(), FocusMode::SleepQuiet);

    let suppressed = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_000_000,
        origin: NotificationOrigin::NativeApp(5),
        sender_id: "app:chat",
        collapse_key: "",
        title: "Night msg",
        body: "hi",
        urgency: AlertUrgency::Important,
    });
    assert_eq!(suppressed.decision, DeliveryDecision::QueueSilentlyInInbox);

    let wake_crit = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_005_000,
        origin: NotificationOrigin::KernelHardware,
        sender_id: "kernel:thermal",
        collapse_key: "",
        title: "95C Thermal Warning",
        body: "Fan check",
        urgency: AlertUrgency::CriticalHardware,
    });
    assert_eq!(wake_crit.decision, DeliveryDecision::ShowBanner);
}

#[test]
fn unforgeable_privacy_indicators_reject_foreign_clears_and_reclaim_on_exit() {
    let mut tracker = PrivacyIndicatorTracker::new();

    let cam_id = tracker
        .begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::NativeApp(11),
            PrivacyActivityKind::CameraActive,
            100_000,
        )
        .expect("camera lease");
    let mic_id = tracker
        .begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::Container(3),
            PrivacyActivityKind::MicrophoneActive,
            110_000,
        )
        .expect("mic lease");
    let host_vnc_id = tracker
        .begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::System,
            PrivacyActivityKind::RemoteVncActive,
            120_000,
        )
        .expect("host VNC lease");
    let mirror_id = tracker
        .begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::System,
            PrivacyActivityKind::VrMirrorActive,
            130_000,
        )
        .expect("VR mirror lease");

    // Non-system container cannot register a lease pretending to be System or another container.
    assert_eq!(
        tracker.begin_activity(
            PrivacyHolder::Container(9),
            PrivacyHolder::System,
            PrivacyActivityKind::CameraActive,
            140_000,
        ),
        Err(PrivacyError::UnauthorizedHolderIdentity)
    );

    // Containers cannot clear host VNC, VR mirror, NativeApp camera, or sibling container mic.
    for (bad_caller, target_id, expected_owner) in [
        (
            PrivacyHolder::Container(3),
            cam_id,
            PrivacyHolder::NativeApp(11),
        ),
        (
            PrivacyHolder::Container(3),
            host_vnc_id,
            PrivacyHolder::System,
        ),
        (
            PrivacyHolder::Container(99),
            mic_id,
            PrivacyHolder::Container(3),
        ),
        (
            PrivacyHolder::NativeApp(11),
            mirror_id,
            PrivacyHolder::System,
        ),
    ] {
        assert_eq!(
            tracker.end_activity(bad_caller, target_id),
            Err(PrivacyError::UnauthorizedClear {
                requested_by: bad_caller,
                lease_owner: expected_owner,
            })
        );
    }

    let snap = tracker.snapshot();
    assert!(snap.camera_active);
    assert!(snap.microphone_active);
    assert!(snap.remote_vnc_active);
    assert!(snap.vr_mirror_active);
    assert!(snap.any_screen_exposure());
    assert_eq!(snap.active_lease_count, 4);
    assert_eq!(snap.unauthorized_clear_attempts, 4);

    // Foreign reclaim rejected fail-closed; legitimate holder reclaim leaves other leases intact.
    assert_eq!(
        tracker.reclaim_holder(PrivacyHolder::Container(99), PrivacyHolder::Container(3)),
        Err(PrivacyError::UnauthorizedHolderIdentity)
    );
    assert_eq!(
        tracker
            .reclaim_holder(PrivacyHolder::System, PrivacyHolder::Container(3))
            .unwrap(),
        1
    );
    let after_reclaim = tracker.snapshot();
    assert!(!after_reclaim.microphone_active);
    assert!(after_reclaim.camera_active);
    assert!(after_reclaim.remote_vnc_active);
    assert_eq!(after_reclaim.active_lease_count, 3);

    // Respect capacity ceiling cleanly without unbounded allocation.
    for _ in 0..(MAX_PRIVACY_LEASES - 3) {
        tracker
            .begin_activity(
                PrivacyHolder::System,
                PrivacyHolder::System,
                PrivacyActivityKind::ScreenCaptureActive,
                200_000,
            )
            .unwrap();
    }
    assert_eq!(
        tracker.begin_activity(
            PrivacyHolder::System,
            PrivacyHolder::System,
            PrivacyActivityKind::CameraActive,
            210_000,
        ),
        Err(PrivacyError::CapacityExceeded)
    );
}

#[test]
fn hot_path_evaluation_and_privacy_tracking_perform_zero_heap_allocations() {
    let mut engine = NotificationDndEngine::default();
    engine.mute_sender("container:muted").unwrap();

    // Pre-warm a couple collapse keys and privacy slot before counting steady-state allocations.
    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            engine.context_mut().vr_streaming_active = (i % 7) == 0;
            engine.context_mut().lock_screen_active = (i % 11) == 0;
            let origin = match i % 4 {
                0 => NotificationOrigin::KernelHardware,
                1 => NotificationOrigin::HostSystemService,
                2 => NotificationOrigin::NativeApp((i % 16) as u32),
                _ => NotificationOrigin::Container {
                    container_id: (i % 8) as u32,
                },
            };
            let sender = match i % 5 {
                0 => "container:muted",
                1 => "container:spammer",
                2 => "kernel:battery",
                3 => "app:mail",
                _ => "app:chat",
            };
            let urgency = if i % 20 == 0 {
                AlertUrgency::CriticalHardware
            } else {
                AlertUrgency::Normal
            };
            let _ = engine.evaluate(&IncomingNotification {
                timestamp_us: 10_000_000 + i * 25_000,
                origin,
                sender_id: sender,
                collapse_key: "steady-key",
                title: "Alert title",
                body: "Private body text",
                urgency,
            });
            if i % 50 == 0
                && let Ok(lease) = engine.privacy_mut().begin_activity(
                    PrivacyHolder::System,
                    PrivacyHolder::NativeApp(1),
                    PrivacyActivityKind::MicrophoneActive,
                    i,
                )
            {
                let _ = engine.privacy().snapshot();
                let _ = engine
                    .privacy_mut()
                    .end_activity(PrivacyHolder::NativeApp(1), lease);
            }
        }
    });

    assert_eq!(allocs, 0, "steady-state hot path allocated {allocs} times");
    assert_eq!(engine.total_evaluated(), 5_000);
}

#[test]
fn crndnd01_persistence_round_trip_every_byte_tamper_rejection_and_selftest() {
    let mut persisted = NotificationDndPersistedPolicy {
        default_mode: FocusMode::WorkFocus,
        auto_dnd_on_vr_or_fullscreen: true,
        redact_on_lock_screen: true,
        redact_on_presentation: false,
        redact_during_vr_mirror: true,
        quiet_hours: QuietHoursWindow {
            enabled: true,
            start_minute_of_day: 23 * 60,
            end_minute_of_day: 7 * 60,
        },
        quota: SenderQuotaConfig {
            burst_tokens: 12,
            refill_interval_us: 500_000,
        },
        ..NotificationDndPersistedPolicy::default()
    };
    persisted.add_muted_sender("container:noisy-1").unwrap();
    persisted.add_muted_sender("container:noisy-2").unwrap();

    let wire = encode_dnd_policy(&persisted).expect("valid policy encodes");
    assert_eq!(wire.len(), DND_POLICY_WIRE_BYTES);
    assert_eq!(&wire[0..8], DND_POLICY_MAGIC);
    assert_eq!(decode_dnd_policy(&wire), Ok(persisted));

    let restored_engine = persisted.into_engine().expect("rebuilds engine");
    assert!(restored_engine.is_sender_muted("container:noisy-1"));
    assert!(restored_engine.is_sender_muted("container:noisy-2"));
    assert_eq!(restored_engine.quota_config().burst_tokens, 12);

    // Every single bit flip across all 288 wire bytes fails CRC authentication fail-closed.
    for idx in 0..wire.len() {
        let mut tampered = wire.clone();
        tampered[idx] ^= 0x01;
        assert!(
            matches!(
                decode_dnd_policy(&tampered),
                Err(FocusError::CorruptLedger(_))
            ),
            "tamper at byte {idx} must be rejected"
        );
        let (fallback, loaded) = decode_dnd_policy_or_default(&tampered);
        assert!(!loaded);
        assert_eq!(fallback, NotificationDndPersistedPolicy::default());
    }

    assert!(matches!(
        decode_dnd_policy(&wire[..wire.len() - 1]),
        Err(FocusError::CorruptLedger(_))
    ));
    let mut longer = wire.clone();
    longer.push(0);
    assert!(matches!(
        decode_dnd_policy(&longer),
        Err(FocusError::CorruptLedger(_))
    ));

    let report = run_selftest();
    assert!(report.passed);
    assert!(report.vr_fullscreen_suppression_passed);
    assert!(report.spoof_guard_passed);
    assert!(report.redaction_passed);
    assert!(report.spam_coalesce_passed);
    assert!(report.privacy_guard_passed);
    assert!(report.persistence_passed);
}
