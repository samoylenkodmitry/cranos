use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cranos_runtime::service_supervisor::{
    DependencyEdge, FaultKind, POLICY_CODEC_MAGIC, RestartPolicy, ServiceDag, ServiceId,
    ServicePolicyOverride, ServiceSpec, ServiceState, ServiceSupervisor, ServiceTier, StopReason,
    SupervisorAction, SupervisorError, SupervisorPolicyOverlay, WatchdogConfig,
    canonical_cranos_services, run_selftest,
};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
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
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn dummy_action() -> SupervisorAction {
    SupervisorAction::StartService {
        service_id: ServiceId(1),
    }
}

fn spec(id: u16, name: &str, tier: ServiceTier, deps: Vec<DependencyEdge>) -> ServiceSpec {
    ServiceSpec {
        id: ServiceId(id),
        name: name.to_string(),
        tier,
        enabled: true,
        dependencies: deps,
        watchdog: None,
        restart: RestartPolicy::default(),
    }
}

#[test]
fn canonical_10_service_parallel_waves_and_exact_reverse_shutdown_order() {
    let specs = canonical_cranos_services();
    let dag = ServiceDag::build(&specs).expect("canonical 10-service DAG must build");

    let waves = dag.compute_startup_waves();
    assert_eq!(
        waves.len(),
        3,
        "10 CranOS services must start in 3 minimal waves"
    );
    assert_eq!(
        waves[0],
        vec![
            ServiceId(1), // storage-service (BootCritical)
            ServiceId(2), // gpu-service (BootCritical)
            ServiceId(3), // net-stack (CoreSystem)
            ServiceId(4), // audio-host (CoreSystem)
            ServiceId(5), // peripheral-driver-host (OnDemandHelper)
        ]
    );
    assert_eq!(
        waves[1],
        vec![
            ServiceId(6), // wifi-host
            ServiceId(7), // cranvr-host
            ServiceId(8), // llm-worker
            ServiceId(9), // native-compiler-host
        ]
    );
    assert_eq!(waves[2], vec![ServiceId(10)]); // pkg-builder

    let shutdown = dag.compute_shutdown_order();
    assert_eq!(shutdown.len(), 10);
    let pos = |id: ServiceId| {
        shutdown
            .iter()
            .position(|&x| x == id)
            .expect("service in shutdown order")
    };
    for s in &specs {
        for edge in &s.dependencies {
            assert!(
                pos(s.id) < pos(edge.target),
                "dependent {:?} must stop before dependency {:?}",
                s.id,
                edge.target
            );
        }
    }

    // Drive live boot wave-by-wave and verify asynchronous reverse-topological shutdown.
    let mut sup = ServiceSupervisor::from_specs(&specs).expect("build supervisor");
    let mut actions = [dummy_action(); 64];

    // Wave 0 starts in parallel.
    let n0 = sup.tick_into(0, &mut actions);
    assert_eq!(n0, 5);
    for act in &actions[..n0] {
        let SupervisorAction::StartService { service_id } = *act else {
            panic!("expected StartService, got {act:?}");
        };
        assert!(waves[0].contains(&service_id));
        sup.report_ready(service_id, 20).expect("wave 0 ready");
    }

    // Wave 1 starts in parallel once Wave 0 is Ready.
    let n1 = sup.tick_into(25, &mut actions);
    assert_eq!(n1, 4);
    for act in &actions[..n1] {
        let SupervisorAction::StartService { service_id } = *act else {
            panic!("expected StartService, got {act:?}");
        };
        assert!(waves[1].contains(&service_id));
        sup.report_ready(service_id, 60).expect("wave 1 ready");
    }

    // Wave 2 (`pkg-builder`) starts once Wave 1 is Ready.
    let n2 = sup.tick_into(65, &mut actions);
    assert_eq!(n2, 1);
    assert_eq!(
        actions[0],
        SupervisorAction::StartService {
            service_id: ServiceId(10)
        }
    );
    sup.report_ready(ServiceId(10), 90).expect("wave 2 ready");

    // Initiate graceful shutdown and confirm strict reverse topological wave stops.
    sup.begin_shutdown();
    assert!(sup.is_shutting_down());

    let mut stop_sequence: Vec<ServiceId> = Vec::new();
    for step in 0..5u64 {
        let now = 200 + step * 10;
        let n = sup.tick_into(now, &mut actions);
        if n == 0 {
            break;
        }
        for act in &actions[..n] {
            let SupervisorAction::StopService { service_id, reason } = *act else {
                panic!("expected StopService during shutdown, got {act:?}");
            };
            assert_eq!(reason, StopReason::ShutdownCascade);
            stop_sequence.push(service_id);
            sup.report_stopped(service_id, now + 5)
                .expect("confirm stopped");
        }
    }
    assert_eq!(stop_sequence.len(), 10);
    let stop_pos = |id: ServiceId| stop_sequence.iter().position(|&x| x == id).unwrap();
    for s in &specs {
        for edge in &s.dependencies {
            assert!(
                stop_pos(s.id) < stop_pos(edge.target),
                "live shutdown stopped {:?} after its dependency {:?}",
                s.id,
                edge.target
            );
        }
        assert_eq!(sup.state(s.id), Some(ServiceState::Stopped));
    }
}

#[test]
fn cycle_missing_dep_and_invalid_spec_rejection() {
    // Self-dependency.
    let self_loop = vec![spec(
        1,
        "self-svc",
        ServiceTier::CoreSystem,
        vec![DependencyEdge::hard(ServiceId(1))],
    )];
    assert_eq!(
        ServiceDag::build(&self_loop).unwrap_err(),
        SupervisorError::SelfDependency(ServiceId(1))
    );

    // 3-node cycle: 1 -> 2 -> 3 -> 1.
    let cycle3 = vec![
        spec(
            1,
            "s1",
            ServiceTier::CoreSystem,
            vec![DependencyEdge::hard(ServiceId(2))],
        ),
        spec(
            2,
            "s2",
            ServiceTier::CoreSystem,
            vec![DependencyEdge::soft(ServiceId(3))],
        ),
        spec(
            3,
            "s3",
            ServiceTier::CoreSystem,
            vec![DependencyEdge::hard(ServiceId(1))],
        ),
    ];
    assert!(matches!(
        ServiceDag::build(&cycle3),
        Err(SupervisorError::DependencyCycle(_))
    ));

    // Missing dependency.
    let missing = vec![spec(
        1,
        "lonely",
        ServiceTier::InteractiveHost,
        vec![DependencyEdge::hard(ServiceId(42))],
    )];
    assert_eq!(
        ServiceDag::build(&missing).unwrap_err(),
        SupervisorError::MissingDependency {
            service: ServiceId(1),
            dependency: ServiceId(42),
        }
    );

    // Duplicate dependency edge.
    let dup_dep = vec![
        spec(1, "base", ServiceTier::BootCritical, vec![]),
        spec(
            2,
            "child",
            ServiceTier::CoreSystem,
            vec![
                DependencyEdge::hard(ServiceId(1)),
                DependencyEdge::soft(ServiceId(1)),
            ],
        ),
    ];
    assert_eq!(
        ServiceDag::build(&dup_dep).unwrap_err(),
        SupervisorError::DuplicateDependency {
            service: ServiceId(2),
            dependency: ServiceId(1),
        }
    );

    // Disabled BootCritical rejected at build time.
    let mut crit_disabled = spec(1, "storage", ServiceTier::BootCritical, vec![]);
    crit_disabled.enabled = false;
    assert_eq!(
        ServiceDag::build(&[crit_disabled]).unwrap_err(),
        SupervisorError::CannotDisableBootCritical(ServiceId(1))
    );

    // Invalid ID, invalid name, invalid watchdog, invalid restart policy.
    assert_eq!(
        ServiceDag::build(&[spec(0, "zero", ServiceTier::CoreSystem, vec![])]).unwrap_err(),
        SupervisorError::InvalidServiceId
    );
    assert_eq!(
        ServiceDag::build(&[spec(1, "bad name!", ServiceTier::CoreSystem, vec![])]).unwrap_err(),
        SupervisorError::InvalidServiceName
    );
    let mut bad_wd = spec(1, "wd", ServiceTier::CoreSystem, vec![]);
    bad_wd.watchdog = Some(WatchdogConfig {
        interval_ms: 0,
        max_missed_heartbeats: 3,
        startup_timeout_ms: 100,
    });
    assert_eq!(
        ServiceDag::build(&[bad_wd]).unwrap_err(),
        SupervisorError::InvalidWatchdogConfig(ServiceId(1))
    );
    let mut bad_restart = spec(1, "rp", ServiceTier::CoreSystem, vec![]);
    bad_restart.restart.max_backoff_ms = 10;
    bad_restart.restart.base_backoff_ms = 20;
    assert_eq!(
        ServiceDag::build(&[bad_restart]).unwrap_err(),
        SupervisorError::InvalidRestartPolicy(ServiceId(1))
    );
}

#[test]
fn hard_requires_cascade_vs_soft_wants_independent_survival() {
    let mut net = spec(1, "net-stack", ServiceTier::CoreSystem, vec![]);
    net.restart = RestartPolicy {
        base_backoff_ms: 50,
        max_backoff_ms: 200,
        crash_window_ms: 10_000,
        max_restarts_in_window: 2,
        healthy_reset_ms: 30_000,
    };
    let wifi = spec(
        2,
        "wifi-host",
        ServiceTier::CoreSystem,
        vec![DependencyEdge::hard(ServiceId(1))],
    );
    let vr = spec(
        3,
        "cranvr-host",
        ServiceTier::InteractiveHost,
        vec![DependencyEdge::soft(ServiceId(1))],
    );

    let mut sup = ServiceSupervisor::from_specs(&[net, wifi, vr]).expect("build");
    let mut actions = [dummy_action(); 32];

    // Boot wave 0 -> net starts; soft dependent waits while net is Starting.
    let n0 = sup.tick_into(0, &mut actions);
    assert_eq!(
        &actions[..n0],
        &[SupervisorAction::StartService {
            service_id: ServiceId(1)
        }]
    );
    sup.report_ready(ServiceId(1), 10).unwrap();

    // Wave 1 -> wifi (hard) and vr (soft) both start.
    let n1 = sup.tick_into(15, &mut actions);
    assert_eq!(n1, 2);
    sup.report_ready(ServiceId(2), 25).unwrap();
    sup.report_ready(ServiceId(3), 25).unwrap();

    // 1st crash of net-stack -> temporary backoff: wifi degrades, vr stays Ready untouched!
    let nc1 = sup
        .report_crash(ServiceId(1), -11, 100, &mut actions)
        .unwrap();
    assert!(actions[..nc1].contains(&SupervisorAction::ScheduleBackoff {
        service_id: ServiceId(1),
        retry_at_ms: 150,
        streak: 1,
    }));
    assert!(actions[..nc1].contains(&SupervisorAction::DegradeService {
        service_id: ServiceId(2),
        dependency: ServiceId(1),
    }));
    assert_eq!(sup.state(ServiceId(2)), Some(ServiceState::Degraded));
    assert_eq!(sup.state(ServiceId(3)), Some(ServiceState::Ready));

    // When net-stack restarts and becomes Ready, wifi automatically recovers to Ready!
    let nr = sup.tick_into(150, &mut actions);
    assert_eq!(
        &actions[..nr],
        &[SupervisorAction::StartService {
            service_id: ServiceId(1)
        }]
    );
    sup.report_ready(ServiceId(1), 160).unwrap();
    let nrec = sup.tick_into(165, &mut actions);
    assert_eq!(
        &actions[..nrec],
        &[SupervisorAction::RecoverService {
            service_id: ServiceId(2)
        }]
    );
    assert_eq!(sup.state(ServiceId(2)), Some(ServiceState::Ready));
    assert_eq!(sup.state(ServiceId(3)), Some(ServiceState::Ready));

    // 2nd crash inside window -> net-stack enters QuarantinedCircuitOpen:
    // wifi (HardRequires) cascades to Stopping, vr (SoftWants) survives Ready!
    let nc2 = sup
        .report_crash(ServiceId(1), -9, 200, &mut actions)
        .unwrap();
    assert!(
        actions[..nc2].contains(&SupervisorAction::QuarantineService {
            service_id: ServiceId(1),
            restarts_in_window: 2,
        })
    );
    assert!(actions[..nc2].contains(&SupervisorAction::StopService {
        service_id: ServiceId(2),
        reason: StopReason::HardDependencyLost(ServiceId(1)),
    }));
    assert_eq!(
        sup.state(ServiceId(1)),
        Some(ServiceState::QuarantinedCircuitOpen)
    );
    assert_eq!(sup.state(ServiceId(2)), Some(ServiceState::Stopping));
    assert_eq!(sup.state(ServiceId(3)), Some(ServiceState::Ready));

    // Also prove a disabled SoftWants dependency at boot never blocks its soft dependent.
    let mut opt_net = spec(1, "opt-net", ServiceTier::CoreSystem, vec![]);
    opt_net.enabled = false;
    let soft_child = spec(
        2,
        "soft-app",
        ServiceTier::InteractiveHost,
        vec![DependencyEdge::soft(ServiceId(1))],
    );
    let mut sup2 = ServiceSupervisor::from_specs(&[opt_net, soft_child]).expect("build sup2");
    let n_boot = sup2.tick_into(0, &mut actions);
    assert_eq!(
        &actions[..n_boot],
        &[SupervisorAction::StartService {
            service_id: ServiceId(2)
        }]
    );
}

#[test]
fn watchdog_timeout_exponential_backoff_and_healthy_dwell_reset() {
    let mut svc = spec(1, "audio-host", ServiceTier::CoreSystem, vec![]);
    svc.watchdog = Some(WatchdogConfig {
        interval_ms: 100,
        max_missed_heartbeats: 3, // 300ms heartbeat deadline
        startup_timeout_ms: 250,
    });
    svc.restart = RestartPolicy {
        base_backoff_ms: 20,
        max_backoff_ms: 1_000,
        crash_window_ms: 100_000,
        max_restarts_in_window: 12,
        healthy_reset_ms: 5_000,
    };

    // Explicitly verify the `min(streak, 6)` shift cap independently of `max_backoff_ms`.
    let shift_cap_policy = RestartPolicy {
        base_backoff_ms: 10,
        max_backoff_ms: 10_000,
        ..RestartPolicy::default()
    };
    assert_eq!(shift_cap_policy.backoff_for_streak(6), 640);
    assert_eq!(shift_cap_policy.backoff_for_streak(9), 640);

    let mut sup = ServiceSupervisor::from_specs(&[svc]).expect("build");
    let mut actions = [dummy_action(); 16];

    // Startup timeout when service never calls report_ready within 250ms.
    assert_eq!(sup.tick_into(0, &mut actions), 1);
    let n_st = sup.tick_into(250, &mut actions);
    assert_eq!(
        &actions[..n_st],
        &[
            SupervisorAction::StopService {
                service_id: ServiceId(1),
                reason: StopReason::StartupTimeout,
            },
            SupervisorAction::ScheduleBackoff {
                service_id: ServiceId(1),
                retry_at_ms: 270, // base << 0 = 20ms
                streak: 1,
            },
        ]
    );

    // Relaunch and prove exact exponential progression: 40, 80, 160, 320, 640, 1000, 1000.
    let expected_delays = [40u64, 80, 160, 320, 640, 1_000, 1_000];
    let mut now = 270u64;
    for (idx, &expected_delay) in expected_delays.iter().enumerate() {
        let n_launch = sup.tick_into(now, &mut actions);
        assert_eq!(
            &actions[..n_launch],
            &[SupervisorAction::StartService {
                service_id: ServiceId(1)
            }]
        );
        sup.report_ready(ServiceId(1), now + 5).unwrap();
        // Send one heartbeat at +150ms (keeps it alive), then stall past +300ms deadline.
        sup.report_heartbeat(ServiceId(1), now + 155).unwrap();
        assert_eq!(sup.tick_into(now + 454, &mut actions), 0);
        let trip_at = now + 455;
        let n_wd = sup.tick_into(trip_at, &mut actions);
        assert_eq!(
            &actions[..n_wd],
            &[
                SupervisorAction::StopService {
                    service_id: ServiceId(1),
                    reason: StopReason::WatchdogTimeout,
                },
                SupervisorAction::ScheduleBackoff {
                    service_id: ServiceId(1),
                    retry_at_ms: trip_at + expected_delay,
                    streak: (idx as u32) + 2,
                },
            ]
        );
        now = trip_at + expected_delay;
    }

    // Recover and stay healthy past healthy_reset_ms (5_000ms) with regular heartbeats.
    assert_eq!(sup.tick_into(now, &mut actions), 1);
    sup.report_ready(ServiceId(1), now + 5).unwrap();
    let ready_at = now + 5;
    for beat in 1..=30u64 {
        let t = ready_at + beat * 200;
        sup.report_heartbeat(ServiceId(1), t).unwrap();
        assert_eq!(sup.tick_into(t, &mut actions), 0);
    }
    let snap = sup.snapshot(ServiceId(1)).unwrap();
    assert_eq!(snap.state, ServiceState::Ready);
    assert_eq!(
        snap.crash_streak, 0,
        "healthy dwell must reset crash streak"
    );
    assert_eq!(snap.restarts_in_window, 0);
}

#[test]
fn crash_loop_circuit_breaker_quarantine_vs_boot_critical_escalation() {
    let tight = RestartPolicy {
        base_backoff_ms: 25,
        max_backoff_ms: 200,
        crash_window_ms: 2_000,
        max_restarts_in_window: 3,
        healthy_reset_ms: 10_000,
    };
    let mut crit = spec(1, "storage-service", ServiceTier::BootCritical, vec![]);
    crit.restart = tight;
    let mut opt = spec(2, "pkg-builder", ServiceTier::OnDemandHelper, vec![]);
    opt.restart = tight;

    let mut sup = ServiceSupervisor::from_specs(&[crit, opt]).expect("build");
    let mut actions = [dummy_action(); 32];

    let mut now = 0u64;
    for cycle in 1..=3u8 {
        let _ = sup.tick_into(now, &mut actions);
        sup.report_ready(ServiceId(1), now + 1).unwrap();
        sup.report_ready(ServiceId(2), now + 1).unwrap();

        let n1 = sup
            .report_crash(ServiceId(1), -1, now + 5, &mut actions)
            .unwrap();
        if cycle == 3 {
            assert!(
                actions[..n1].contains(&SupervisorAction::EscalateBootCriticalFault {
                    service_id: ServiceId(1),
                    fault: FaultKind::ProcessExited { exit_code: -1 },
                    restarts_in_window: 3,
                })
            );
            // BootCritical is NEVER quarantined!
            assert_ne!(
                sup.state(ServiceId(1)),
                Some(ServiceState::QuarantinedCircuitOpen)
            );
            assert!(!sup.snapshot(ServiceId(1)).unwrap().quarantined);
        }

        let n2 = sup
            .report_crash(ServiceId(2), -1, now + 5, &mut actions)
            .unwrap();
        if cycle == 3 {
            assert!(
                actions[..n2].contains(&SupervisorAction::QuarantineService {
                    service_id: ServiceId(2),
                    restarts_in_window: 3,
                })
            );
            assert_eq!(
                sup.state(ServiceId(2)),
                Some(ServiceState::QuarantinedCircuitOpen)
            );
        }
        now += 250;
    }

    // Quarantined service burns zero restarts across future ticks until explicit reset.
    for future in 1..=10u64 {
        let n = sup.tick_into(now + future * 1_000, &mut actions);
        assert!(
            !actions[..n].contains(&SupervisorAction::StartService {
                service_id: ServiceId(2)
            }),
            "quarantined service must never auto-restart"
        );
    }

    // Quarantine bypass attempts all fail closed.
    assert!(sup.report_ready(ServiceId(2), now + 20_000).is_err());
    assert!(sup.report_heartbeat(ServiceId(2), now + 20_000).is_err());
    assert!(
        sup.report_crash(ServiceId(2), 1, now + 20_000, &mut actions)
            .is_err()
    );
    assert!(sup.request_start(ServiceId(2)).is_err());
    // Re-enabling without explicit reset_quarantine also keeps circuit open.
    sup.set_service_enabled(ServiceId(2), true, now + 20_000, &mut actions)
        .unwrap();
    assert_eq!(
        sup.state(ServiceId(2)),
        Some(ServiceState::QuarantinedCircuitOpen)
    );

    // Explicit owner reset clears quarantine and resumes clean start on next tick.
    sup.reset_quarantine(ServiceId(2), now + 21_000).unwrap();
    assert_eq!(sup.state(ServiceId(2)), Some(ServiceState::Stopped));
    let n_resume = sup.tick_into(now + 21_001, &mut actions);
    assert!(
        actions[..n_resume].contains(&SupervisorAction::StartService {
            service_id: ServiceId(2)
        })
    );
}

#[test]
fn zero_allocation_hot_path_over_1000_ticks() {
    let specs = canonical_cranos_services();
    let mut sup = ServiceSupervisor::from_specs(&specs).expect("build canonical supervisor");
    let mut actions = [dummy_action(); 64];

    // Warm up all 10 services to Ready.
    for wave_t in [0u64, 20, 40] {
        let n = sup.tick_into(wave_t, &mut actions);
        for act in &actions[..n] {
            if let SupervisorAction::StartService { service_id } = *act {
                sup.report_ready(service_id, wave_t + 5).unwrap();
            }
        }
    }

    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|a| a.set(true));

    for tick in 0..1_000u64 {
        let now = 100 + tick * 50;
        // Heartbeat all currently Ready/Degraded services.
        for id in 1..=10u16 {
            let sid = ServiceId(id);
            if matches!(
                sup.state(sid),
                Some(ServiceState::Ready | ServiceState::Degraded)
            ) {
                let _ = sup.report_heartbeat(sid, now);
            }
        }
        // Inject periodic transient crashes on helper service 5 every 250 ticks.
        if tick == 200 && sup.state(ServiceId(5)) == Some(ServiceState::Ready) {
            let _ = sup.report_crash(ServiceId(5), -15, now, &mut actions);
        }
        let n = sup.tick_into(now, &mut actions);
        for act in &actions[..n] {
            if let SupervisorAction::StartService { service_id } = *act {
                let _ = sup.report_ready(service_id, now + 1);
            }
        }
    }

    TRACK_THIS_THREAD.with(|a| a.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        calls, 0,
        "tick_into hot path must perform 0 heap allocations over 1,000 ticks (got {calls} calls, {bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_fault_cycle_disable_critical_quarantine_bypass_1200_probes() {
    let mut probes = 0usize;

    // 1. 300 cyclic DAG probes (2-node, 3-node, 4-node cycles).
    for k in 0..100u16 {
        let base = 10 + (k % 20);
        let c2 = vec![
            spec(
                base,
                "a",
                ServiceTier::CoreSystem,
                vec![DependencyEdge::hard(ServiceId(base + 1))],
            ),
            spec(
                base + 1,
                "b",
                ServiceTier::CoreSystem,
                vec![DependencyEdge::hard(ServiceId(base))],
            ),
        ];
        assert!(matches!(
            ServiceDag::build(&c2),
            Err(SupervisorError::DependencyCycle(_))
        ));

        let c3 = vec![
            spec(
                base,
                "a",
                ServiceTier::CoreSystem,
                vec![DependencyEdge::hard(ServiceId(base + 1))],
            ),
            spec(
                base + 1,
                "b",
                ServiceTier::InteractiveHost,
                vec![DependencyEdge::soft(ServiceId(base + 2))],
            ),
            spec(
                base + 2,
                "c",
                ServiceTier::OnDemandHelper,
                vec![DependencyEdge::hard(ServiceId(base))],
            ),
        ];
        assert!(matches!(
            ServiceDag::build(&c3),
            Err(SupervisorError::DependencyCycle(_))
        ));

        let c4 = vec![
            spec(1, "root", ServiceTier::BootCritical, vec![]),
            spec(
                2,
                "x",
                ServiceTier::CoreSystem,
                vec![
                    DependencyEdge::hard(ServiceId(1)),
                    DependencyEdge::hard(ServiceId(4)),
                ],
            ),
            spec(
                3,
                "y",
                ServiceTier::CoreSystem,
                vec![DependencyEdge::hard(ServiceId(2))],
            ),
            spec(
                4,
                "z",
                ServiceTier::CoreSystem,
                vec![DependencyEdge::hard(ServiceId(3))],
            ),
        ];
        assert!(matches!(
            ServiceDag::build(&c4),
            Err(SupervisorError::DependencyCycle(_))
        ));
        probes += 3;
    }

    // 2. 200 missing / self / invalid spec probes.
    for i in 1..=100u16 {
        let missing = vec![spec(
            i,
            "m",
            ServiceTier::OnDemandHelper,
            vec![DependencyEdge::hard(ServiceId(i + 500))],
        )];
        assert!(matches!(
            ServiceDag::build(&missing),
            Err(SupervisorError::MissingDependency { .. })
        ));
        let self_edge = vec![spec(
            i,
            "s",
            ServiceTier::OnDemandHelper,
            vec![DependencyEdge::soft(ServiceId(i))],
        )];
        assert_eq!(
            ServiceDag::build(&self_edge).unwrap_err(),
            SupervisorError::SelfDependency(ServiceId(i))
        );
        probes += 2;
    }

    // 3. 300 BootCritical disable & quarantine probes (live API + atomic overlay).
    let mut sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("build");
    let mut actions = [dummy_action(); 64];
    for i in 0..100u64 {
        assert_eq!(
            sup.set_service_enabled(ServiceId(1), false, i, &mut actions),
            Err(SupervisorError::CannotDisableBootCritical(ServiceId(1)))
        );
        assert_eq!(
            sup.set_service_enabled(ServiceId(2), false, i, &mut actions),
            Err(SupervisorError::CannotDisableBootCritical(ServiceId(2)))
        );
        let bad_overlay = SupervisorPolicyOverlay {
            overrides: vec![
                ServicePolicyOverride {
                    service_id: ServiceId(10),
                    enabled: false,
                    quarantined: false,
                    watchdog: None,
                    restart: RestartPolicy::default(),
                },
                ServicePolicyOverride {
                    service_id: ServiceId(1),
                    enabled: true,
                    quarantined: true,
                    watchdog: None,
                    restart: RestartPolicy::default(),
                },
            ],
        };
        assert_eq!(
            sup.apply_policy_overlay(&bad_overlay, i),
            Err(SupervisorError::CannotQuarantineBootCritical(ServiceId(1)))
        );
        // Atomicity check: ServiceId(10) must remain enabled because the overlay failed.
        assert!(sup.snapshot(ServiceId(10)).unwrap().enabled);
        probes += 3;
    }

    // 4. 300 quarantine bypass attempts on a quarantined helper service.
    let mut fast_helper = spec(50, "flaky-helper", ServiceTier::OnDemandHelper, vec![]);
    fast_helper.restart.max_restarts_in_window = 1;
    let mut qsup = ServiceSupervisor::from_specs(&[fast_helper]).expect("build");
    let _ = qsup.tick_into(0, &mut actions);
    qsup.report_ready(ServiceId(50), 1).unwrap();
    qsup.report_crash(ServiceId(50), -6, 2, &mut actions)
        .unwrap();
    assert_eq!(
        qsup.state(ServiceId(50)),
        Some(ServiceState::QuarantinedCircuitOpen)
    );

    for attempt in 0..60u64 {
        let ts = if attempt % 2 == 0 {
            attempt * 10_000
        } else {
            u64::MAX - attempt
        };
        assert!(qsup.report_ready(ServiceId(50), ts).is_err());
        assert!(qsup.report_heartbeat(ServiceId(50), ts).is_err());
        assert!(
            qsup.report_crash(ServiceId(50), -1, ts, &mut actions)
                .is_err()
        );
        assert!(qsup.request_start(ServiceId(50)).is_err());
        assert_eq!(qsup.tick_into(ts, &mut actions), 0);
        assert_eq!(
            qsup.state(ServiceId(50)),
            Some(ServiceState::QuarantinedCircuitOpen)
        );
        probes += 5;
    }

    // 5. 250 unknown-service & illegal-state probes.
    for id in 200..250u16 {
        let sid = ServiceId(id);
        assert_eq!(
            sup.report_ready(sid, 100),
            Err(SupervisorError::UnknownService(sid))
        );
        assert_eq!(
            sup.report_heartbeat(sid, 100),
            Err(SupervisorError::UnknownService(sid))
        );
        assert_eq!(
            sup.report_crash(sid, 1, 100, &mut actions),
            Err(SupervisorError::UnknownService(sid))
        );
        assert_eq!(
            sup.report_stopped(sid, 100),
            Err(SupervisorError::UnknownService(sid))
        );
        assert_eq!(
            sup.reset_quarantine(sid, 100),
            Err(SupervisorError::UnknownService(sid))
        );
        probes += 5;
    }

    assert!(probes >= 1_300, "expected >= 1300 probes, got {probes}");
}

#[test]
fn codec_crnsvc01_roundtrip_every_byte_tamper_and_selftest() {
    let mut sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("build");
    let mut actions = [dummy_action(); 64];

    // Customize policy: disable pkg-builder and quarantine peripheral-driver-host.
    sup.set_service_enabled(ServiceId(10), false, 10, &mut actions)
        .unwrap();
    let custom_overlay = SupervisorPolicyOverlay {
        overrides: vec![
            ServicePolicyOverride {
                service_id: ServiceId(5),
                enabled: true,
                quarantined: true,
                watchdog: Some(WatchdogConfig {
                    interval_ms: 250,
                    max_missed_heartbeats: 4,
                    startup_timeout_ms: 1_500,
                }),
                restart: RestartPolicy {
                    base_backoff_ms: 20,
                    max_backoff_ms: 1_600,
                    crash_window_ms: 15_000,
                    max_restarts_in_window: 5,
                    healthy_reset_ms: 45_000,
                },
            },
            ServicePolicyOverride {
                service_id: ServiceId(10),
                enabled: false,
                quarantined: false,
                watchdog: None,
                restart: RestartPolicy::default(),
            },
        ],
    };
    sup.apply_policy_overlay(&custom_overlay, 20).unwrap();

    let blob = sup.encode_policy();
    assert_eq!(&blob[..8], &POLICY_CODEC_MAGIC);
    assert_eq!(blob, sup.encode_policy(), "encoding must be deterministic");

    let (decoded, ok) = SupervisorPolicyOverlay::decode_or_default(&blob);
    assert!(ok);
    assert_eq!(decoded.overrides.len(), 10);

    // Apply decoded overlay to a fresh supervisor and verify exact state restoration.
    let mut fresh = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("fresh");
    fresh.apply_policy_overlay(&decoded, 30).unwrap();
    assert_eq!(
        fresh.state(ServiceId(5)),
        Some(ServiceState::QuarantinedCircuitOpen)
    );
    assert!(!fresh.snapshot(ServiceId(10)).unwrap().enabled);

    // Flipping any single bit at every byte offset must fail closed.
    for idx in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[idx] ^= 0x01;
        assert!(
            SupervisorPolicyOverlay::decode(&tampered).is_err(),
            "bit flip at byte {idx} must fail validation/CRC"
        );
        let (fallback, loaded_ok) = SupervisorPolicyOverlay::decode_or_default(&tampered);
        assert!(!loaded_ok);
        assert!(fallback.overrides.is_empty());
    }

    // Truncated and trailing-byte buffers fail closed.
    assert!(SupervisorPolicyOverlay::decode(&blob[..10]).is_err());
    let mut trailing = blob.clone();
    trailing.push(0xFF);
    assert!(SupervisorPolicyOverlay::decode(&trailing).is_err());

    // Built-in deterministic selftest passes all 6 checks and renders clean JSON.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {report:?}");
    assert_eq!(report.checks_passed, report.checks_total);
    assert_eq!(report.checks_total, 6);
    assert_eq!(report.failed_check, None);
    let json = fresh.status_json(1, Some(&report));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"codec_magic\":\"CRNSVC01\""));
    assert!(json.contains("\"passed\":true"));
}
