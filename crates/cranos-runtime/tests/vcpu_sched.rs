use cranos_runtime::vcpu_sched::{
    PickDecision, PoolScheduler, VcpuKey, YieldOutcome,
};

#[test]
fn oversubscribed_vms_round_robin_preempt_with_distinct_asids() {
    let mut sched = PoolScheduler::new(32_768);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(12).unwrap();
    assert_eq!(sched.active_worker_count(), 2);

    let (asid_a, wake_a) = sched.register_vm(0, 2).unwrap();
    let (asid_b, wake_b) = sched.register_vm(1, 2).unwrap();
    assert_ne!(asid_a, asid_b);
    assert!(asid_a >= 2 && asid_b >= 2);
    assert!(wake_a.is_some() && wake_b.is_some());

    // Bring secondary vCPUs online via SIPI -> 4 runnable vCPUs on 2 physical APs.
    assert!(sched.deliver_sipi(0, 1).is_some());
    assert!(sched.deliver_sipi(1, 1).is_some());
    assert_eq!(sched.runnable_count(), 4);

    let p0 = sched.pick_next(ap0, 1000);
    let p1 = sched.pick_next(ap1, 1000);
    assert_eq!(
        p0,
        PickDecision::Run {
            key: VcpuKey::new(0, 0),
            asid: asid_a,
            force_tlb_flush: true,
        }
    );
    assert_eq!(
        p1,
        PickDecision::Run {
            key: VcpuKey::new(1, 0),
            asid: asid_b,
            force_tlb_flush: true,
        }
    );
    assert_eq!(sched.runnable_count(), 2);

    // Preempt both -> secondary vCPUs run next with their own distinct per-vCPU ASIDs
    // and NO extra TLB flush on the same ASID epoch!
    assert_eq!(sched.yield_vcpu(ap0, VcpuKey::new(0, 0), YieldOutcome::Preempted), None);
    assert_eq!(sched.yield_vcpu(ap1, VcpuKey::new(1, 0), YieldOutcome::Preempted), None);
    let p2 = sched.pick_next(ap0, 2000);
    let p3 = sched.pick_next(ap1, 2000);
    assert_eq!(
        p2,
        PickDecision::Run {
            key: VcpuKey::new(0, 1),
            asid: asid_a + 1,
            force_tlb_flush: false,
        }
    );
    assert_eq!(
        p3,
        PickDecision::Run {
            key: VcpuKey::new(1, 1),
            asid: asid_b + 1,
            force_tlb_flush: false,
        }
    );
    assert_eq!(sched.stats().preemptions, 2);
}

#[test]
fn halted_vcpu_wakes_on_ipi_or_timer_and_prevents_lost_wakeups() {
    let mut sched = PoolScheduler::new(1024);
    let ap0 = sched.add_worker(20).unwrap();
    let (asid, _) = sched.register_vm(0, 2).unwrap();
    sched.deliver_sipi(0, 1);

    // Run vCPU 0, then halt with deadline 5000.
    assert!(matches!(sched.pick_next(ap0, 1000), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0)));
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 0),
            YieldOutcome::Halted {
                deadline_tsc: Some(5000),
                poll_1ms: false,
            },
        ),
        None
    );

    // Run vCPU 1; while running, an IPI arrives for vCPU 1 BEFORE it yields to Halted.
    assert!(matches!(sched.pick_next(ap0, 1100), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 1)));
    assert_eq!(sched.wake_vcpu(0, 1), Some(20)); // Targets running AP 20 directly.
    // Concurrent yield to Halted must notice wake_pending and stay Runnable!
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 1),
            YieldOutcome::Halted {
                deadline_tsc: None,
                poll_1ms: false,
            },
        ),
        None
    );
    assert_eq!(sched.runnable_count(), 1);
    assert!(matches!(sched.pick_next(ap0, 1200), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 1)));
    // Now halt cleanly without concurrent wake -> AP goes to Sleep with vCPU 0's deadline 5000.
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 1),
            YieldOutcome::Halted {
                deadline_tsc: None,
                poll_1ms: true,
            },
        ),
        None
    );
    assert_eq!(
        sched.pick_next(ap0, 2000),
        PickDecision::Sleep {
            earliest_deadline: Some(5000),
            need_1ms_poll: true,
        }
    );

    // Timer expiry at tsc=5000 promotes vCPU 0 automatically.
    assert_eq!(
        sched.pick_next(ap0, 5000),
        PickDecision::Run {
            key: VcpuKey::new(0, 0),
            asid,
            force_tlb_flush: false,
        }
    );

    // Waking halted vCPU 1 queues it immediately.
    assert_eq!(sched.wake_vcpu(0, 1), None); // ap0 is busy, not sleeping
    assert_eq!(sched.runnable_count(), 1);
}

#[test]
fn dynamic_worker_drain_and_vm_stop_quiesce_cleanly() {
    let mut sched = PoolScheduler::new(16);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(12).unwrap();
    let _ = sched.register_vm(2, 3).unwrap();
    sched.deliver_sipi(2, 1);
    sched.deliver_sipi(2, 2);

    assert!(matches!(sched.pick_next(ap0, 0), PickDecision::Run { .. }));
    assert!(matches!(sched.pick_next(ap1, 0), PickDecision::Run { .. }));

    // Request 1 worker to drain (for gpu-service dedicated AP).
    let drained = sched.request_drain_workers(1);
    assert_eq!(drained, vec![(ap1, 12)]);
    assert!(sched.is_worker_draining(ap1));
    assert_eq!(sched.active_worker_count(), 1);

    // Preempted vCPU on ap1 returns to runq, and ap1 exits on next pick_next.
    assert_eq!(sched.yield_vcpu(ap1, VcpuKey::new(2, 1), YieldOutcome::Preempted), None);
    assert_eq!(sched.pick_next(ap1, 100), PickDecision::ExitWorker);
    sched.remove_worker(ap1);
    assert_eq!(sched.total_worker_count(), 1);

    // Stopping VM 2 signals running ap0 and quiesces once ap0 yields Exited.
    let to_ipi = sched.stop_vm(2);
    assert_eq!(to_ipi, vec![10]);
    assert!(!sched.is_vm_quiesced(2));
    assert!(!sched.unregister_vm(2));

    assert_eq!(sched.yield_vcpu(ap0, VcpuKey::new(2, 0), YieldOutcome::Exited), None);
    assert!(sched.is_vm_quiesced(2));
    assert!(sched.unregister_vm(2));
    assert_eq!(sched.active_vm_count(), 0);
}

#[test]
fn a_warm_cache_passes_over_the_queue_head_once() {
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    let busy = VcpuKey::new(0, 0);
    assert!(matches!(sched.pick_next(ap, 0), PickDecision::Run { key, .. } if key == busy));
    sched.register_vm(1, 1).unwrap();

    let mut turns = Vec::new();
    for now in 1..=6 {
        let current = turns.last().copied().unwrap_or(busy);
        sched.yield_vcpu(ap, current, YieldOutcome::Preempted);
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("a vCPU is runnable");
        };
        turns.push(key);
    }
    let other = VcpuKey::new(1, 0);
    assert_eq!(turns, [busy, other, busy, other, busy, other]);
}

/// The storage guest slept with an overdue timer while other guests held each worker.
#[test]
fn a_busy_worker_learns_about_a_due_timer() {
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    let (sleeper, busy) = (VcpuKey::new(0, 0), VcpuKey::new(1, 0));
    assert!(matches!(sched.pick_next(ap, 0), PickDecision::Run { key, .. } if key == sleeper));
    assert_eq!(sched.next_deadline(), None);
    let halted = YieldOutcome::Halted { deadline_tsc: Some(5000), poll_1ms: false };
    sched.yield_vcpu(ap, sleeper, halted);
    assert_eq!(sched.next_deadline(), Some(5000));
    assert!(matches!(sched.pick_next(ap, 100), PickDecision::Run { key, .. } if key == busy));
    assert_eq!((sched.runnable_count(), sched.next_deadline()), (0, Some(5000)));

    // The worker returns at the deadline, and the queue takes the sleeper.
    sched.yield_vcpu(ap, busy, YieldOutcome::Preempted);
    sched.pick_next(ap, 5000);
    assert_eq!((sched.runnable_count(), sched.next_deadline()), (1, None));
}

#[test]
fn a_resumed_guest_keeps_its_timers() {
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.pick_next(ap, 0);
    let halted = YieldOutcome::Halted { deadline_tsc: Some(5000), poll_1ms: false };
    sched.yield_vcpu(ap, VcpuKey::new(0, 0), halted);
    sched.set_vm_frozen(0, true);
    // The only worker takes another guest while the first one is frozen.
    sched.register_vm(1, 1).unwrap();
    sched.pick_next(ap, 100);
    assert_eq!(sched.next_deadline(), None);
    sched.set_vm_frozen(0, false);
    assert_eq!(sched.next_deadline(), Some(5000));
}

#[test]
fn an_idle_worker_serves_the_timers_alone() {
    let mut sched = PoolScheduler::new(1024);
    let (first, second) = (sched.add_worker(10).unwrap(), sched.add_worker(11).unwrap());
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    sched.pick_next(first, 0);
    sched.pick_next(second, 0);
    let halted = YieldOutcome::Halted { deadline_tsc: Some(5000), poll_1ms: false };
    sched.yield_vcpu(second, VcpuKey::new(1, 0), halted);
    // The second worker sleeps until the deadline, so the first one keeps its guest.
    let alarm = PickDecision::Sleep { earliest_deadline: Some(5000), need_1ms_poll: false };
    assert_eq!(sched.pick_next(second, 100), alarm);
    assert_eq!(sched.next_deadline(), None);
    // The second worker leaves the pool. Now the first one must return for the timer.
    assert_eq!(sched.request_drain_workers(1), [(second, 11)]);
    assert_eq!(sched.next_deadline(), Some(5000));
}

#[test]
fn a_guest_that_nobody_waits_for_runs_last() {
    let mut pool = PoolScheduler::new(64);
    assert_eq!(pool.add_worker(1), Some(0));
    pool.register_vm(0, 1).unwrap();
    pool.register_vm(1, 1).unwrap();
    pool.set_vm_background(0, true);
    // Both guests always have work. The other one gets each turn.
    for now in 0..20 {
        let PickDecision::Run { key, .. } = pool.pick_next(0, now) else { panic!("no work") };
        assert_eq!(key.slot, 1);
        pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    }
    // It sleeps, so the background guest runs.
    let PickDecision::Run { key, .. } = pool.pick_next(0, 20) else { panic!("no work") };
    pool.yield_vcpu(0, key, YieldOutcome::Halted { deadline_tsc: Some(1000), poll_1ms: false });
    let PickDecision::Run { key, .. } = pool.pick_next(0, 21) else { panic!("no work") };
    assert_eq!(key.slot, 0);
    pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    // A person opens it.
    pool.set_vm_background(0, false);
    let mut turns = [0; 2];
    for now in 1000..1020 {
        let PickDecision::Run { key, .. } = pool.pick_next(0, now) else { panic!("no work") };
        turns[key.slot as usize] += 1;
        pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    }
    assert_eq!(turns, [10, 10]);
}
