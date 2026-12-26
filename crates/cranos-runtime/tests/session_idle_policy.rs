use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::session_idle_policy::{
    IDLE_POLICY_MAGIC, IDLE_POLICY_WIRE_BYTES, IdleError, IdlePolicyConfig, IdleStage,
    IdleTickInput, IdleTimers, InhibitorHolder, InhibitorReason, InhibitorScope,
    MAX_INHIBITOR_LEASES, PowerSource, SessionIdleEngine, SessionIdlePersistedPolicy,
    decode_idle_policy, decode_idle_policy_or_default, encode_idle_policy, run_selftest,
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
fn dual_ac_battery_staged_ladder_and_activity_wake_never_bypass_lock() {
    let mut engine = SessionIdleEngine::default();
    let tick = |eng: &mut SessionIdleEngine, now: u64, src: PowerSource| {
        eng.evaluate_idle_tick(IdleTickInput {
            now_secs: now,
            power_source: src,
            battery_pct: 80,
        })
    };

    // On Battery defaults: dim=180, blank=300, lock=+30 (330), suspend=900.
    assert_eq!(
        tick(&mut engine, 179, PowerSource::OnBattery).stage,
        IdleStage::Active
    );
    assert_eq!(
        tick(&mut engine, 180, PowerSource::OnBattery).stage,
        IdleStage::Dimmed
    );
    assert_eq!(
        tick(&mut engine, 300, PowerSource::OnBattery).stage,
        IdleStage::DisplayBlanked
    );

    // Real user input wakes DisplayBlanked back to Active before lock engages.
    engine.note_user_activity(310);
    assert_eq!(
        tick(&mut engine, 311, PowerSource::OnBattery).stage,
        IdleStage::Active
    );

    // Same elapsed time (450s) on AC (dim=600) stays Active, while on Battery it Locks!
    assert_eq!(
        tick(&mut engine, 760, PowerSource::OnAcPower).stage,
        IdleStage::Active
    );
    assert_eq!(
        tick(&mut engine, 640, PowerSource::OnBattery).stage,
        IdleStage::Locked
    );

    // Once Locked, user mouse/key activity NEVER clears Locked without unlock_session()!
    engine.note_user_activity(645);
    assert_eq!(
        tick(&mut engine, 646, PowerSource::OnBattery).stage,
        IdleStage::Locked
    );

    // Explicit unlock restores Active cleanly and resets idle countdown.
    engine.unlock_session(650);
    assert_eq!(
        tick(&mut engine, 651, PowerSource::OnBattery).stage,
        IdleStage::Active
    );

    // Inverted timer bounds fail closed cleanly.
    assert!(matches!(
        IdleTimers {
            dim_secs: 400,
            blank_secs: 300,
            lock_after_blank_secs: 30,
            suspend_secs: 900,
        }
        .validate(),
        Err(IdleError::InvalidTimers(_))
    ));
    assert!(matches!(
        IdleTimers {
            dim_secs: 100,
            blank_secs: 0,
            lock_after_blank_secs: 60,
            suspend_secs: 900,
        }
        .validate(),
        Err(IdleError::InvalidTimers(_))
    ));
    assert!(matches!(
        IdleTimers {
            dim_secs: 100,
            blank_secs: 500,
            lock_after_blank_secs: 0,
            suspend_secs: 400,
        }
        .validate(),
        Err(IdleError::InvalidTimers(_))
    ));
}

#[test]
fn scoped_inhibitors_protect_vr_and_movies_while_allowing_compiler_screen_lock() {
    let mut engine = SessionIdleEngine::default();
    let tick = |eng: &mut SessionIdleEngine, now: u64, batt: u8| {
        eng.evaluate_idle_tick(IdleTickInput {
            now_secs: now,
            power_source: PowerSource::OnBattery,
            battery_pct: batt,
        })
    };

    // 1. Compiler build keeps CPU awake (blocks S3) while letting display dim/blank/lock normally!
    let build = engine
        .acquire_inhibitor(
            InhibitorHolder::Container(12),
            InhibitorHolder::Container(12),
            InhibitorScope::KeepSystemAwakeAllowBlank,
            InhibitorReason::CompilerBuild,
            0,
            1_800,
        )
        .unwrap();
    assert_eq!(tick(&mut engine, 200, 80).stage, IdleStage::Dimmed);
    assert_eq!(tick(&mut engine, 310, 80).stage, IdleStage::DisplayBlanked);
    assert_eq!(tick(&mut engine, 350, 80).stage, IdleStage::Locked);
    let build_at_s3 = tick(&mut engine, 1_500, 80);
    assert_eq!(build_at_s3.stage, IdleStage::Locked);
    assert!(build_at_s3.suspend_inhibited);
    assert!(!build_at_s3.display_inhibited);
    engine
        .release_inhibitor(InhibitorHolder::Container(12), build)
        .unwrap();

    // After compiler finishes, unlock + 900s idle reaches SuspendPending cleanly.
    engine.unlock_session(1_510);
    assert_eq!(
        tick(&mut engine, 2_500, 80).stage,
        IdleStage::SuspendPending
    );

    // 2. HostSystem VR session (KeepVrAndDisplayAwake) prevents dim/blank/S3 indefinitely via renewal.
    engine.unlock_session(3_000);
    let vr = engine
        .acquire_inhibitor(
            InhibitorHolder::HostSystem,
            InhibitorHolder::HostSystem,
            InhibitorScope::KeepVrAndDisplayAwake,
            InhibitorReason::VrStreaming,
            3_000,
            1_200,
        )
        .unwrap();
    assert_eq!(tick(&mut engine, 4_000, 80).stage, IdleStage::Active);
    engine
        .renew_inhibitor(InhibitorHolder::HostSystem, vr, 4_000, 1_200)
        .unwrap();
    assert_eq!(tick(&mut engine, 5_000, 80).stage, IdleStage::Active);
    engine
        .release_inhibitor(InhibitorHolder::HostSystem, vr)
        .unwrap();

    // 3. Video playback protects display until TTL expires or holder exits cleanly.
    engine.unlock_session(5_100);
    let _video = engine
        .acquire_inhibitor(
            InhibitorHolder::NativeApp(9),
            InhibitorHolder::NativeApp(9),
            InhibitorScope::KeepDisplayAwake,
            InhibitorReason::VideoPlayback,
            5_100,
            600,
        )
        .unwrap();
    assert_eq!(tick(&mut engine, 5_600, 80).stage, IdleStage::Active);
    let expired = tick(&mut engine, 5_750, 80);
    assert_eq!(expired.expired_leases_pruned, 1);
    assert_eq!(expired.active_inhibitors, 0);
    assert_eq!(expired.stage, IdleStage::Locked);
}

#[test]
fn manual_lock_and_critical_battery_override_inhibitors_and_1200_adversarial_probes() {
    let mut engine = SessionIdleEngine::default();

    // Manual lock_now() ALWAYS locks immediately even with active media AND VR locks!
    let _media = engine
        .acquire_inhibitor(
            InhibitorHolder::NativeApp(1),
            InhibitorHolder::NativeApp(1),
            InhibitorScope::KeepDisplayAwake,
            InhibitorReason::VideoPlayback,
            100,
            1_800,
        )
        .unwrap();
    engine.lock_now();
    let locked = engine.evaluate_idle_tick(IdleTickInput {
        now_secs: 105,
        power_source: PowerSource::OnBattery,
        battery_pct: 95,
    });
    assert_eq!(locked.stage, IdleStage::Locked);
    assert!(locked.manually_locked);

    // Unlock and let forgotten media tab hold KeepDisplayAwake; battery <= 5% overrides it!
    engine.unlock_session(200);
    let crit = engine.evaluate_idle_tick(IdleTickInput {
        now_secs: 1_500,
        power_source: PowerSource::OnBattery,
        battery_pct: 5,
    });
    assert!(crit.critical_battery_override_active);
    assert!(!crit.display_inhibited);
    assert!(!crit.suspend_inhibited);
    assert_eq!(crit.stage, IdleStage::SuspendPending);

    // 1,200+ adversarial probes: privileged scope spoofs, unauthorized release, bad TTLs, flood churn.
    engine.unlock_session(2_000);
    assert_eq!(
        engine
            .on_holder_exit(InhibitorHolder::HostSystem, InhibitorHolder::NativeApp(1))
            .unwrap(),
        1
    );

    let mut handled = 0usize;
    for i in 0..400u32 {
        // Container trying KeepVrAndDisplayAwake must always be denied.
        assert_eq!(
            engine.acquire_inhibitor(
                InhibitorHolder::Container(i + 1),
                InhibitorHolder::Container(i + 1),
                InhibitorScope::KeepVrAndDisplayAwake,
                InhibitorReason::VrStreaming,
                2_000,
                300,
            ),
            Err(IdleError::PrivilegedInhibitorScopeDenied)
        );
        handled += 1;

        // Native app trying KeepVrAndDisplayAwake must also be denied.
        assert_eq!(
            engine.acquire_inhibitor(
                InhibitorHolder::NativeApp(i + 1),
                InhibitorHolder::NativeApp(i + 1),
                InhibitorScope::KeepVrAndDisplayAwake,
                InhibitorReason::VrStreaming,
                2_000,
                300,
            ),
            Err(IdleError::PrivilegedInhibitorScopeDenied)
        );
        handled += 1;

        // Zero or oversized TTL (> max_inhibitor_ttl_secs) denied.
        let bad_ttl = if i % 2 == 0 { 0 } else { 10_000 };
        assert_eq!(
            engine.acquire_inhibitor(
                InhibitorHolder::NativeApp(1),
                InhibitorHolder::NativeApp(1),
                InhibitorScope::KeepDisplayAwake,
                InhibitorReason::VideoPlayback,
                2_000,
                bad_ttl,
            ),
            Err(IdleError::InvalidTtl(bad_ttl))
        );
        handled += 1;
    }

    // 100-cycle container acquire + crash (on_holder_exit) leaks ZERO slots!
    let mut ids = Vec::new();
    for cycle in 0..120u32 {
        let holder = InhibitorHolder::Container(10 + cycle);
        let id = engine
            .acquire_inhibitor(
                holder,
                holder,
                InhibitorScope::KeepDisplayAwake,
                InhibitorReason::VideoPlayback,
                3_000 + u64::from(cycle),
                300,
            )
            .unwrap();
        ids.push(id);
        // Foreign container fails to steal/release another holder's lease.
        assert_eq!(
            engine.release_inhibitor(InhibitorHolder::Container(999), id),
            Err(IdleError::UnauthorizedLeaseControl)
        );
        assert_eq!(
            engine
                .on_holder_exit(InhibitorHolder::HostSystem, holder)
                .unwrap(),
            1
        );
        handled += 2;
    }
    assert_eq!(engine.inhibitors().active_count(), 0);
    assert!(handled >= 1_400);

    // Exhaust capacity cleanly at MAX_INHIBITOR_LEASES (32) without panicking.
    for slot in 0..MAX_INHIBITOR_LEASES {
        engine
            .acquire_inhibitor(
                InhibitorHolder::NativeApp(slot as u32),
                InhibitorHolder::NativeApp(slot as u32),
                InhibitorScope::KeepSystemAwakeAllowBlank,
                InhibitorReason::BackgroundSync,
                4_000,
                300,
            )
            .unwrap();
    }
    assert_eq!(
        engine.acquire_inhibitor(
            InhibitorHolder::NativeApp(99),
            InhibitorHolder::NativeApp(99),
            InhibitorScope::KeepSystemAwakeAllowBlank,
            InhibitorReason::BackgroundSync,
            4_000,
            300,
        ),
        Err(IdleError::InhibitorTableFull)
    );
}

#[test]
fn hot_path_5000_idle_ticks_and_lease_operations_perform_zero_heap_allocations() {
    let mut engine = SessionIdleEngine::default();
    let app = InhibitorHolder::NativeApp(7);

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let now = 10_000 + i * 5;
            if i % 25 == 0
                && let Ok(lease) = engine.acquire_inhibitor(
                    app,
                    app,
                    InhibitorScope::KeepDisplayAwake,
                    InhibitorReason::VideoPlayback,
                    now,
                    90,
                )
            {
                let _ = engine.renew_inhibitor(app, lease, now + 1, 90);
                if i % 50 == 0 {
                    let _ = engine.release_inhibitor(app, lease);
                }
            }
            if i % 100 == 0 {
                engine.note_user_activity(now);
            }
            let _out = engine.evaluate_idle_tick(IdleTickInput {
                now_secs: now,
                power_source: if i % 2 == 0 {
                    PowerSource::OnAcPower
                } else {
                    PowerSource::OnBattery
                },
                battery_pct: (10 + (i % 90)) as u8,
            });
        }
    });

    assert_eq!(
        allocs, 0,
        "idle hot path performed {allocs} heap allocations"
    );
    assert_eq!(engine.ticks_evaluated(), 5_000);
}

#[test]
fn crnidl01_persistence_round_trip_every_byte_tamper_rejection_and_selftest() {
    let persisted = SessionIdlePersistedPolicy {
        config: IdlePolicyConfig {
            ac_timers: IdleTimers {
                dim_secs: 900,
                blank_secs: 1_200,
                lock_after_blank_secs: 120,
                suspend_secs: 7_200,
            },
            battery_timers: IdleTimers {
                dim_secs: 120,
                blank_secs: 240,
                lock_after_blank_secs: 15,
                suspend_secs: 600,
            },
            lock_on_suspend: true,
            allow_container_display_inhibit: false,
            max_inhibitor_ttl_secs: 900,
            critical_battery_override_pct: 6,
        },
    };

    let wire = encode_idle_policy(&persisted).expect("valid policy encodes");
    assert_eq!(wire.len(), IDLE_POLICY_WIRE_BYTES);
    assert_eq!(&wire[0..8], IDLE_POLICY_MAGIC);
    assert_eq!(decode_idle_policy(&wire), Ok(persisted));

    let mut restored = persisted.into_engine(0).expect("rebuilds engine");
    assert_eq!(
        restored.acquire_inhibitor(
            InhibitorHolder::Container(1),
            InhibitorHolder::Container(1),
            InhibitorScope::KeepDisplayAwake,
            InhibitorReason::VideoPlayback,
            10,
            100,
        ),
        Err(IdleError::PrivilegedInhibitorScopeDenied)
    );

    // Every single bit flip across all 56 bytes fails CRC authentication fail-closed.
    for idx in 0..wire.len() {
        let mut tampered = wire.clone();
        tampered[idx] ^= 0x01;
        assert!(
            matches!(
                decode_idle_policy(&tampered),
                Err(IdleError::CorruptLedger(_))
            ),
            "tamper at byte {idx} must be rejected"
        );
        let (fallback, loaded) = decode_idle_policy_or_default(&tampered);
        assert!(!loaded);
        assert_eq!(fallback, SessionIdlePersistedPolicy::default());
    }

    assert!(matches!(
        decode_idle_policy(&wire[..wire.len() - 1]),
        Err(IdleError::CorruptLedger(_))
    ));
    let mut longer = wire.clone();
    longer.push(0);
    assert!(matches!(
        decode_idle_policy(&longer),
        Err(IdleError::CorruptLedger(_))
    ));

    let report = run_selftest();
    assert!(report.passed);
    assert!(report.staged_ladder_passed);
    assert!(report.scoped_inhibitors_passed);
    assert!(report.anti_leak_security_passed);
    assert!(report.safety_overrides_passed);
    assert!(report.persistence_passed);
}
