//! Integration tests for Linux guest sparse-frame OOM pause/wait/resume/cancel state transitions
//! and `PoolScheduler` SMP quiesce/resume coordination.

use cranos_runtime::guest_memory_wait::{
    ASKS_AFTER_NS, GuestMemoryWait, MEMORY_WAIT_POLL_NS, MemoryWaitAction, MemoryWaitEligibility,
    MemoryWaitPhase, ParkedVcpuMask, PausedClock, ROOM_FOR_DEVICES, ROOM_FOR_ENDS, ROOM_FOR_SERVICES, ROOM_TO_GO_ON,
    SPARSE_FRAME_BYTES,
};
use cranos_runtime::vcpu_sched::{InitialVcpuState, PickDecision, PoolScheduler, YieldOutcome};

#[test]
fn eligibility_allows_only_visible_sparse_linux_app_containers() {
    let interactive = MemoryWaitEligibility {
        is_app_slot: true,
        has_surface: true,
        hidden: false,
        has_sparse_ram: true,
        is_infra_service: false,
        serves_disks: false,
        ends: false,
    };
    assert!(interactive.can_pause());

    assert!(
        !MemoryWaitEligibility {
            hidden: true,
            ..interactive
        }
        .can_pause()
    );
    assert!(
        !MemoryWaitEligibility {
            is_app_slot: false,
            ..interactive
        }
        .can_pause()
    );
    assert!(
        !MemoryWaitEligibility {
            has_surface: false,
            ..interactive
        }
        .can_pause()
    );
    assert!(
        !MemoryWaitEligibility {
            has_sparse_ram: false,
            ..interactive
        }
        .can_pause()
    );
    assert!(
        !MemoryWaitEligibility {
            is_infra_service: true,
            ..interactive
        }
        .can_pause()
    );
}

#[test]
fn pause_wait_resume_and_multi_cycle_oom_recovery() {
    let mut wait = GuestMemoryWait::default_linux();
    assert!(!wait.is_waiting());
    assert_eq!(wait.min_resume_bytes(), ROOM_TO_GO_ON);
    assert_eq!(wait.poll(100, 0, true), MemoryWaitAction::None);

    // First sparse-frame OOM enters pause; concurrent second vCPU fault is idempotent.
    assert_eq!(wait.on_oom_fault(1_000_000), MemoryWaitAction::EnterPause);
    assert!(wait.is_waiting());
    assert_eq!(wait.total_pauses(), 1);
    assert_eq!(wait.on_oom_fault(1_000_500), MemoryWaitAction::StayPaused);
    assert_eq!(wait.total_pauses(), 1);

    // While free RAM remains below the limit, polling stays paused and advances next_check_ns.
    assert_eq!(
        wait.poll(5_000_000, ROOM_TO_GO_ON - 1, true),
        MemoryWaitAction::StayPaused
    );
    assert_eq!(
        wait.poll(1_000_000 + MEMORY_WAIT_POLL_NS, 0, true),
        MemoryWaitAction::StayPaused
    );
    assert!(matches!(
        wait.phase(),
        MemoryWaitPhase::WaitingForMemory {
            paused_since_ns: 1_000_000,
            next_check_ns,
        } if next_check_ns == 1_000_000 + 2 * MEMORY_WAIT_POLL_NS
    ));

    // As soon as another program closes and frees enough, resume immediately without waiting
    // for the next 10 ms tick.
    assert_eq!(
        wait.poll(12_500_000, ROOM_TO_GO_ON, true),
        MemoryWaitAction::Resume
    );
    assert!(!wait.is_waiting());
    assert_eq!(wait.total_pauses(), 1);
    assert_eq!(wait.total_resumes(), 1);
    assert_eq!(wait.total_wait_ns(), 11_500_000);

    // Second OOM episode later in the same session pauses and resumes cleanly too, including
    // when `!can_grow` becomes true.
    assert_eq!(wait.on_oom_fault(50_000_000), MemoryWaitAction::EnterPause);
    assert_eq!(wait.poll(53_000_000, 0, false), MemoryWaitAction::Resume);
    assert_eq!(wait.total_pauses(), 2);
    assert_eq!(wait.total_resumes(), 2);
    assert_eq!(wait.total_wait_ns(), 14_500_000);
}

#[test]
fn cancel_while_paused_aborts_cleanly_and_never_resumes() {
    let mut wait = GuestMemoryWait::default_linux();
    assert_eq!(wait.on_oom_fault(2_000_000), MemoryWaitAction::EnterPause);
    assert!(wait.is_waiting());

    // User clicks "End It" or closes the container while paused.
    assert_eq!(wait.cancel(), MemoryWaitAction::AbortCleanly);
    assert!(wait.is_cancelled());
    assert!(!wait.is_waiting());

    // Subsequent polls (even with plenty of free RAM) or late OOM faults never resume.
    assert_eq!(
        wait.poll(3_000_000, 2 * ROOM_TO_GO_ON, true),
        MemoryWaitAction::AbortCleanly
    );
    assert_eq!(wait.on_oom_fault(4_000_000), MemoryWaitAction::AbortCleanly);
    assert_eq!(wait.total_resumes(), 0);
}

#[test]
fn parked_vcpu_mask_and_pool_scheduler_quiesce_resume_and_cancel() {
    let mask = ParkedVcpuMask::new();
    assert!(mask.is_empty());
    mask.mark(0);
    mask.mark(1);
    mask.mark(40); // Out-of-range vCPU ID ignored fail-closed.
    assert_eq!(mask.count(), 2);
    mask.clear(1);
    assert_eq!(mask.snapshot(), 0b01);
    mask.mark(1);
    assert_eq!(mask.take_all(), 0b11);
    assert!(mask.is_empty());

    // End-to-end 3-vCPU pooled Linux VM simulation:
    // vCPU 0 + vCPU 1 active; vCPU 2 still WaitingSipi.
    let mut sched = PoolScheduler::new(64);
    assert_eq!(sched.add_worker(10), Some(0));
    assert_eq!(sched.add_worker(11), Some(1));
    let states = [
        InitialVcpuState::Runnable,
        InitialVcpuState::Runnable,
        InitialVcpuState::WaitingSipi,
    ];
    let (asid, _) = sched
        .register_vm_with_states(0, &states)
        .expect("register 3-vCPU Linux VM");
    assert!(asid >= 1);

    let key0 = match sched.pick_next(0, 100) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected vCPU 0 run, got {other:?}"),
    };
    let key1 = match sched.pick_next(1, 100) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected vCPU 1 run, got {other:?}"),
    };
    assert_eq!(key0.vcpu_id, 0);
    assert_eq!(key1.vcpu_id, 1);

    // vCPU 0 hits sparse-frame OOM -> marks parked, yields Halted(None), BSP freezes VM.
    let mut wait = GuestMemoryWait::default_linux();
    let parked = ParkedVcpuMask::new();
    assert_eq!(wait.on_oom_fault(1_000), MemoryWaitAction::EnterPause);
    parked.mark(key0.vcpu_id);
    let _ = sched.yield_vcpu(0, key0, YieldOutcome::Halted { deadline_tsc: None });

    // BSP freezes VM -> interrupts vCPU 1's AP worker; vCPU 1 parks on memory_wait too.
    let apics = sched.set_vm_frozen(0, true);
    assert_eq!(apics, vec![11]);
    parked.mark(key1.vcpu_id);
    let _ = sched.yield_vcpu(1, key1, YieldOutcome::Halted { deadline_tsc: None });

    // VM is now 100% quiesced with zero runnable work and sleeping APs.
    assert!(sched.is_vm_quiesced(0));
    assert_eq!(sched.runnable_count(), 0);
    assert!(matches!(
        sched.pick_next(0, 200),
        PickDecision::Sleep { .. }
    ));
    assert!(matches!(
        sched.pick_next(1, 200),
        PickDecision::Sleep { .. }
    ));

    // Memory frees -> BSP resumes VM, unfreezes, and wakes ONLY parked vCPUs (0 and 1),
    // leaving vCPU 2 untouched in WaitingSipi.
    assert_eq!(
        wait.poll(5_000, ROOM_TO_GO_ON, true),
        MemoryWaitAction::Resume
    );
    let _ = sched.set_vm_frozen(0, false);
    let mut wake_bits = parked.take_all();
    while wake_bits != 0 {
        let v = wake_bits.trailing_zeros() as usize;
        wake_bits &= wake_bits - 1;
        let _ = sched.wake_vcpu_at(0, v, 5_000);
    }
    assert_eq!(sched.runnable_count(), 2);
    let resumed0 = match sched.pick_next(0, 5_100) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected resumed vCPU run, got {other:?}"),
    };
    let resumed1 = match sched.pick_next(1, 5_100) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected resumed sibling vCPU run, got {other:?}"),
    };
    assert_ne!(resumed0.vcpu_id, resumed1.vcpu_id);
    assert!(resumed0.vcpu_id < 2 && resumed1.vcpu_id < 2);

    // Pause a second time, then simulate user clicking "End It" -> clean stop + unregister.
    assert_eq!(wait.on_oom_fault(10_000), MemoryWaitAction::EnterPause);
    parked.mark(resumed0.vcpu_id);
    let _ = sched.yield_vcpu(0, resumed0, YieldOutcome::Halted { deadline_tsc: None });
    parked.mark(resumed1.vcpu_id);
    let _ = sched.yield_vcpu(1, resumed1, YieldOutcome::Halted { deadline_tsc: None });
    let _ = sched.set_vm_frozen(0, true);
    assert_eq!(wait.cancel(), MemoryWaitAction::AbortCleanly);
    let _ = sched.stop_vm(0);
    assert!(sched.is_vm_quiesced(0));
    assert!(sched.unregister_vm(0));
    assert_eq!(sched.active_vm_count(), 0);
}

#[test]
fn a_program_stops_before_the_devices_lack_memory() {
    // One block above the limit of the processors must not start the program again. It would stop at the next block.
    const { assert!(ROOM_TO_GO_ON >= ROOM_FOR_DEVICES + 4 * SPARSE_FRAME_BYTES) };
    let mut wait = GuestMemoryWait::default_linux();
    wait.on_oom_fault(0);
    assert_eq!(
        wait.poll(1, ROOM_FOR_DEVICES + SPARSE_FRAME_BYTES, true),
        MemoryWaitAction::StayPaused
    );
    assert_eq!(wait.poll(2, ROOM_TO_GO_ON, true), MemoryWaitAction::Resume);

    let program = MemoryWaitEligibility {
        is_app_slot: true,
        has_surface: true,
        hidden: false,
        has_sparse_ram: true,
        is_infra_service: false,
        serves_disks: false,
        ends: false,
    };
    // A prepared program leaves the room too, but nobody can answer for it.
    let prepared = MemoryWaitEligibility {
        hidden: true,
        ..program
    };
    let service = MemoryWaitEligibility {
        is_infra_service: true,
        ..program
    };
    assert!(program.leaves() == ROOM_FOR_DEVICES && program.can_pause());
    assert!(prepared.leaves() == ROOM_FOR_DEVICES && !prepared.can_pause());
    assert!(service.leaves() == 0 && !service.can_pause());
    // The storage service has no window, and it waits all the same.
    let disks = MemoryWaitEligibility {
        has_surface: false,
        serves_disks: true,
        ..service
    };
    assert!(disks.leaves() == ROOM_FOR_ENDS && disks.can_pause() && !disks.is_program());
    // It writes its last changes with the same memory as a program that ends.
    let closes = MemoryWaitEligibility { ends: true, ..disks };
    assert!(closes.leaves() == ROOM_FOR_SERVICES && closes.can_pause());
    // Its files never take the memory for the end of a program.
    const { assert!(ROOM_FOR_ENDS >= ROOM_FOR_SERVICES + 8 * SPARSE_FRAME_BYTES) };
}

#[test]
fn the_time_limit_of_a_request_does_not_run_in_a_pause() {
    let clock = PausedClock::new();
    assert_eq!((clock.time(100), clock.stands_ns(100)), (100, None));
    clock.stop(200);
    // Another processor finds no memory either.
    clock.stop(250);
    assert_eq!((clock.time(900), clock.stands_ns(900)), (200, Some(700)));
    clock.go_on(1_000);
    clock.go_on(1_100);
    assert_eq!((clock.time(1_000), clock.stands_ns(1_000)), (200, None));
    assert_eq!(clock.time(1_300), 500);
    // The second pause adds to the first one.
    clock.stop(1_300);
    assert_eq!(clock.time(5_000), 500);
    clock.go_on(5_000);
    assert_eq!(clock.time(5_001), 501);
}

/// The computer time goes on only in the pauses here, so the clock always shows its first time.
#[test]
fn a_reader_beside_the_end_of_a_pause_counts_it_once() {
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    const FIRST: u64 = 1 << 40;
    const PAUSE: u64 = 40_000_000_000;
    const PAUSES: u64 = 300_000;
    let (clock, now) = (PausedClock::new(), AtomicU64::new(FIRST));
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                loop {
                    let at = now.load(SeqCst);
                    let shows = clock.time(at);
                    // An earlier time of the computer says nothing about a pause after it.
                    if now.load(SeqCst) == at {
                        assert_eq!(shows, FIRST, "{} pauses", (at - FIRST) / PAUSE);
                    }
                    if at == FIRST + PAUSES * PAUSE {
                        break;
                    }
                }
            });
        }
        for _ in 0..PAUSES {
            clock.stop(now.load(SeqCst));
            clock.go_on(now.fetch_add(PAUSE, SeqCst) + PAUSE);
        }
    });
}

#[test]
fn a_program_that_ends_gets_memory_from_the_reserve() {
    // Another program waits at the limit, and this one frees much memory with its end.
    let mut wait = GuestMemoryWait::default_linux();
    wait.on_oom_fault(0);
    let left = ROOM_FOR_DEVICES - SPARSE_FRAME_BYTES;
    assert_eq!(wait.poll(1, left, true), MemoryWaitAction::StayPaused);
    wait.set_ending(true);
    assert_eq!(wait.poll(2, left, true), MemoryWaitAction::Resume);
    // It leaves the rest to the services.
    wait.on_oom_fault(3);
    assert_eq!(wait.poll(4, ROOM_FOR_SERVICES, true), MemoryWaitAction::StayPaused);
    // The person keeps the program after all.
    wait.set_ending(false);
    assert_eq!(wait.poll(5, left, true), MemoryWaitAction::StayPaused);

    let program = MemoryWaitEligibility {
        is_app_slot: true,
        has_surface: true,
        hidden: false,
        has_sparse_ram: true,
        is_infra_service: false,
        serves_disks: false,
        ends: true,
    };
    assert!(program.leaves() == ROOM_FOR_SERVICES && program.can_pause());
    let service = MemoryWaitEligibility {
        is_infra_service: true,
        ..program
    };
    assert!(service.leaves() == 0 && !service.can_pause());
}

#[test]
fn a_short_wait_asks_nobody() {
    let mut wait = GuestMemoryWait::default_linux();
    assert!(!wait.asks(u64::MAX));
    wait.on_oom_fault(1_000);
    assert!(!wait.asks(1_000) && !wait.asks(999 + ASKS_AFTER_NS));
    assert!(wait.asks(1_000 + ASKS_AFTER_NS));
    // The next wait counts from its own start.
    assert_eq!(wait.poll(2_000 + ASKS_AFTER_NS, ROOM_TO_GO_ON, true), MemoryWaitAction::Resume);
    assert!(!wait.asks(u64::MAX));
    wait.on_oom_fault(3_000 + ASKS_AFTER_NS);
    assert!(!wait.asks(4_000 + ASKS_AFTER_NS));
    wait.cancel();
    assert!(!wait.asks(u64::MAX));
}
