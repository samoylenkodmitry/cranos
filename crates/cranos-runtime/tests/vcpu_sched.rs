use cranos_runtime::vcpu_sched::{
    CoreWaits, InitialVcpuState, MAX_APP_SLOTS, MAX_POOL_SLOTS, PickDecision, PoolScheduler,
    UEFI_SLOT, VcpuKey, YieldOutcome,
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
    assert_eq!(
        sched.yield_vcpu(ap0, VcpuKey::new(0, 0), YieldOutcome::Preempted),
        None
    );
    assert_eq!(
        sched.yield_vcpu(ap1, VcpuKey::new(1, 0), YieldOutcome::Preempted),
        None
    );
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
    assert!(
        matches!(sched.pick_next(ap0, 1000), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0))
    );
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 0),
            YieldOutcome::Halted {
                deadline_tsc: Some(5000)
            },
        ),
        None
    );

    // Run vCPU 1; while running, an IPI arrives for vCPU 1 BEFORE it yields to Halted.
    assert!(
        matches!(sched.pick_next(ap0, 1100), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 1))
    );
    assert_eq!(sched.wake_vcpu(0, 1), Some(20)); // Targets running AP 20 directly.
    // Concurrent yield to Halted must notice wake_pending and stay Runnable!
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 1),
            YieldOutcome::Halted { deadline_tsc: None },
        ),
        None
    );
    assert_eq!(sched.runnable_count(), 1);
    assert!(
        matches!(sched.pick_next(ap0, 1200), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 1))
    );
    // Now halt cleanly without concurrent wake -> AP goes to Sleep with vCPU 0's deadline 5000.
    assert_eq!(
        sched.yield_vcpu(
            ap0,
            VcpuKey::new(0, 1),
            YieldOutcome::Halted { deadline_tsc: None },
        ),
        None
    );
    assert_eq!(
        sched.pick_next(ap0, 2000),
        PickDecision::Sleep { alarm: Some(5000) }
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
    assert_eq!(
        sched.yield_vcpu(ap1, VcpuKey::new(2, 1), YieldOutcome::Preempted),
        None
    );
    assert_eq!(sched.pick_next(ap1, 100), PickDecision::ExitWorker);
    sched.remove_worker(ap1);
    assert_eq!(sched.total_worker_count(), 1);

    // Stopping VM 2 signals running ap0 and quiesces once ap0 yields Exited.
    let to_ipi = sched.stop_vm(2);
    assert_eq!(to_ipi, vec![10]);
    assert!(!sched.is_vm_quiesced(2));
    assert!(!sched.unregister_vm(2));

    assert_eq!(
        sched.yield_vcpu(ap0, VcpuKey::new(2, 0), YieldOutcome::Exited),
        None
    );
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

#[test]
fn a_busy_worker_learns_about_a_due_timer() {
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    let (sleeper, busy) = (VcpuKey::new(0, 0), VcpuKey::new(1, 0));
    assert!(matches!(sched.pick_next(ap, 0), PickDecision::Run { key, .. } if key == sleeper));
    assert_eq!(sched.next_deadline(), None);
    let halted = YieldOutcome::Halted {
        deadline_tsc: Some(5000),
    };
    sched.yield_vcpu(ap, sleeper, halted);
    assert_eq!(sched.next_deadline(), Some(5000));
    assert!(matches!(sched.pick_next(ap, 100), PickDecision::Run { key, .. } if key == busy));
    assert_eq!(
        (sched.runnable_count(), sched.next_deadline()),
        (0, Some(5000))
    );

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
    let halted = YieldOutcome::Halted {
        deadline_tsc: Some(5000),
    };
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
    let halted = YieldOutcome::Halted {
        deadline_tsc: Some(5000),
    };
    sched.yield_vcpu(second, VcpuKey::new(1, 0), halted);
    // The second worker sleeps until the deadline, so the first one keeps its guest.
    let alarm = PickDecision::Sleep { alarm: Some(5000) };
    assert_eq!(sched.pick_next(second, 100), alarm);
    assert_eq!(sched.next_deadline(), None);
    // The second worker leaves the pool. Now the first one must return for the timer.
    assert_eq!(sched.request_drain_workers(1), [(second, 11)]);
    assert_eq!(sched.next_deadline(), Some(5000));
}

struct Pool {
    sched: PoolScheduler,
    now: u64,
    next: Vec<u64>,
    runs: Vec<Option<VcpuKey>>,
    timers: Vec<(VcpuKey, u64, u64)>,
    turns: u64,
    latest: u64,
    random: u64,
}

const WAKE: u64 = 3;

impl Pool {
    fn new(workers: usize, periods: &[&[u64]]) -> Self {
        let mut sched = PoolScheduler::new(32_768);
        for apic in 0..workers {
            assert_eq!(sched.add_worker(apic as u32), Some(apic));
        }
        let mut timers = Vec::new();
        for (slot, periods) in periods.iter().enumerate() {
            sched.register_vm(slot, periods.len()).unwrap();
            for (vcpu, period) in periods.iter().enumerate() {
                sched.deliver_sipi(slot, vcpu);
                timers.push((VcpuKey::new(slot, vcpu), *period, 0));
            }
        }
        Self {
            sched,
            now: 0,
            next: vec![0; workers],
            runs: vec![None; workers],
            timers,
            turns: 0,
            latest: 0,
            random: 1,
        }
    }

    fn random(&mut self, below: u64) -> u64 {
        self.random = self
            .random
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.random >> 33) % below
    }

    fn interrupt(&mut self, apic: Option<u32>) {
        if let Some(worker) = apic {
            assert!(
                self.runs[worker as usize].is_none(),
                "only an idle worker wakes up"
            );
            let next = &mut self.next[worker as usize];
            *next = (*next).min(self.now + WAKE);
        }
    }

    fn run(&mut self, end: u64) {
        loop {
            let worker = (0..self.next.len()).min_by_key(|w| self.next[*w]).unwrap();
            if self.next[worker] >= end {
                return;
            }
            self.now = self.next[worker];
            if let Some(key) = self.runs[worker].take() {
                let timer = self.timers.iter_mut().find(|t| t.0 == key).unwrap();
                let shift = u64::from(key.slot) * 137 + u64::from(key.vcpu_id) * 61;
                let outcome = match self.now.saturating_sub(shift).checked_div(timer.1) {
                    None => YieldOutcome::Preempted,
                    Some(step) => {
                        // The timers of the guests do not run in step.
                        timer.2 = (step + 1) * timer.1 + shift;
                        YieldOutcome::Halted {
                            deadline_tsc: Some(timer.2),
                        }
                    }
                };
                let wake = self.sched.yield_vcpu(worker, key, outcome);
                self.interrupt(wake);
            }
            let pick = self.sched.pick_next(worker, self.now);
            self.next[worker] = match pick {
                PickDecision::Sleep { alarm } => alarm.unwrap_or(u64::MAX).max(self.now + 1),
                PickDecision::Run { key, .. } => {
                    self.runs[worker] = Some(key);
                    let (_, period, due) = *self.timers.iter().find(|t| t.0 == key).unwrap();
                    self.turns += 1;
                    if period != 0 {
                        self.latest = self.latest.max(self.now - due.min(self.now));
                    }
                    self.now
                        + if period == 0 {
                            2_000
                        } else {
                            10 + self.random(40)
                        }
                }
                PickDecision::ExitWorker => panic!("no worker leaves"),
            };
            if !matches!(pick, PickDecision::Sleep { .. }) {
                let wake = self.sched.worker_to_wake();
                self.interrupt(wake);
            }
        }
    }
}

#[test]
fn one_worker_wakes_up_for_one_timer() {
    // Five idle guests with one timer of 1 ms and three slower ones.
    let idle: &[u64] = &[1_000, 4_000, 4_000, 7_300];
    let mut pool = Pool::new(12, &[idle; 5]);
    pool.run(20_000);
    pool.latest = 0;
    let (before, turns) = (pool.sched.stats(), pool.turns);
    pool.run(1_020_000);
    let (after, turns) = (pool.sched.stats(), pool.turns - turns);
    // Each second has 1,000 + 250 + 250 + 137 timers for each guest.
    assert!((8_100..8_300).contains(&turns), "{turns} turns");
    let (sleeps, migrations) = (
        after.sleeps - before.sleeps,
        after.migrations - before.migrations,
    );
    // A worker with a turn can have the next timer too. Then a second worker wakes up and takes the alarm.
    assert!(sleeps <= turns * 3 / 2, "{sleeps} sleeps for {turns} turns");
    assert!(
        migrations <= turns / 10,
        "{migrations} migrations for {turns} turns"
    );
    assert!(pool.latest <= 2 * WAKE, "a timer waited {} us", pool.latest);
}

#[test]
fn no_timer_waits_while_a_worker_is_idle() {
    // Eight vCPUs never sleep, so the workers that ran an idle guest are often busy. With nine workers
    // one of them serves twelve timers.
    for (workers, latest) in [(20, 3 * WAKE), (9, 700)] {
        let idle: &[u64] = &[1_000, 1_700, 4_000, 7_300];
        let mut pool = Pool::new(workers, &[idle, idle, &[0; 8], idle]);
        pool.run(20_000);
        pool.latest = 0;
        pool.run(3_000_000);
        assert!(pool.turns > 20_000);
        assert!(
            pool.latest <= latest,
            "a timer waited {} us with {workers} workers",
            pool.latest
        );
    }
}

#[test]
fn another_worker_takes_the_alarm_of_a_busy_or_leaving_one() {
    let halted = YieldOutcome::Halted {
        deadline_tsc: Some(5_000),
    };
    for leaves in [false, true] {
        let mut sched = PoolScheduler::new(1024);
        let (first, second) = (sched.add_worker(10).unwrap(), sched.add_worker(11).unwrap());
        sched.register_vm(0, 1).unwrap();
        assert!(matches!(
            sched.pick_next(first, 0),
            PickDecision::Run { .. }
        ));
        assert_eq!(
            sched.pick_next(second, 0),
            PickDecision::Sleep { alarm: None }
        );
        sched.yield_vcpu(first, VcpuKey::new(0, 0), halted);
        assert_eq!(
            sched.pick_next(first, 100),
            PickDecision::Sleep { alarm: Some(5_000) }
        );
        // The second worker needs no alarm of its own.
        assert_eq!(
            sched.pick_next(second, 100),
            PickDecision::Sleep { alarm: None }
        );
        assert_eq!(sched.worker_to_wake(), None);
        if leaves {
            assert_eq!(sched.request_drain_workers(2).len(), 2);
            let third = sched.add_worker(12).unwrap();
            sched.pick_next(third, 100);
            assert_eq!(sched.pick_next(first, 200), PickDecision::ExitWorker);
            sched.remove_worker(first);
            assert_eq!(
                sched.pick_next(third, 200),
                PickDecision::Sleep { alarm: Some(5_000) }
            );
        } else {
            sched.register_vm(1, 1).unwrap();
            assert!(matches!(
                sched.pick_next(first, 200),
                PickDecision::Run { .. }
            ));
            assert_eq!(sched.worker_to_wake(), Some(11));
            assert_eq!(
                sched.pick_next(second, 203),
                PickDecision::Sleep { alarm: Some(5_000) }
            );
        }
        assert_eq!(sched.worker_to_wake(), None);
    }
}

#[test]
fn a_resumed_guest_wakes_a_worker_for_its_timers() {
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.pick_next(ap, 0);
    sched.yield_vcpu(
        ap,
        VcpuKey::new(0, 0),
        YieldOutcome::Halted {
            deadline_tsc: Some(5_000),
        },
    );
    sched.set_vm_frozen(0, true);
    assert_eq!(
        sched.pick_next(ap, 100),
        PickDecision::Sleep { alarm: None }
    );
    assert_eq!(sched.set_vm_frozen(0, false), [10]);
    assert_eq!(
        sched.pick_next(ap, 200),
        PickDecision::Sleep { alarm: Some(5_000) }
    );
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
        let PickDecision::Run { key, .. } = pool.pick_next(0, now) else {
            panic!("no work")
        };
        assert_eq!(key.slot, 1);
        pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    }
    // It sleeps, so the background guest runs.
    let PickDecision::Run { key, .. } = pool.pick_next(0, 20) else {
        panic!("no work")
    };
    pool.yield_vcpu(
        0,
        key,
        YieldOutcome::Halted {
            deadline_tsc: Some(1000),
        },
    );
    let PickDecision::Run { key, .. } = pool.pick_next(0, 21) else {
        panic!("no work")
    };
    assert_eq!(key.slot, 0);
    pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    // A person opens it.
    pool.set_vm_background(0, false);
    let mut turns = [0; 2];
    for now in 1000..1020 {
        let PickDecision::Run { key, .. } = pool.pick_next(0, now) else {
            panic!("no work")
        };
        turns[key.slot as usize] += 1;
        pool.yield_vcpu(0, key, YieldOutcome::Preempted);
    }
    assert_eq!(turns, [10, 10]);
}

#[test]
fn a_warm_cache_does_not_bring_a_background_guest_forward() {
    let mut pool = PoolScheduler::new(64);
    let (first, second) = (pool.add_worker(1).unwrap(), pool.add_worker(2).unwrap());
    let run = |pool: &mut PoolScheduler, worker| match pool.pick_next(worker, 0) {
        PickDecision::Run { key, .. } => key,
        _ => panic!("no work"),
    };
    pool.register_vm(0, 1).unwrap();
    pool.register_vm(1, 1).unwrap();
    pool.set_vm_background(0, true);
    // The first worker has the cache of the background guest, the second one has the other.
    let other = run(&mut pool, second);
    let background = run(&mut pool, first);
    assert_eq!((other.slot, background.slot), (1, 0));
    pool.yield_vcpu(second, other, YieldOutcome::Preempted);
    pool.yield_vcpu(first, background, YieldOutcome::Preempted);
    assert_eq!(run(&mut pool, first), other);
}

#[test]
fn waking_audio_vcpu_jumps_ahead_of_four_cpu_bound_vcpus() {
    // 1 physical AP shared by 4 CPU-bound vCPUs (burning 2 ms slices) and 1 audio vCPU.
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..4 {
        sched.register_vm(slot, 1).unwrap();
    }
    sched
        .register_vm_with_states(4, &[InitialVcpuState::Halted])
        .unwrap();
    let audio = VcpuKey::new(4, 0);

    // Let all 4 CPU-bound vCPUs burn a full 2 ms slice so they sit in the normal queue.
    let mut now = 0u64;
    for _ in 0..4 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected cpu-bound vCPU");
        };
        assert!(key.slot < 4);
        now += 2_000;
        sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
    }

    // Start the next CPU-bound slice (so ap has a warm CPU-bound vCPU in the normal queue too),
    // then wake the audio vCPU while all 4 CPU-bound vCPUs are active/queued.
    let PickDecision::Run { key: running, .. } = sched.pick_next(ap, now) else {
        panic!("expected running cpu-bound vCPU");
    };
    assert_eq!(sched.wake_vcpu(4, 0), None);
    now += 2_000;
    sched.yield_vcpu(ap, running, YieldOutcome::Preempted);

    // Audio MUST run immediately ahead of all 4 queued CPU-bound vCPUs (even warm ones).
    let PickDecision::Run { key: picked, .. } = sched.pick_next(ap, now) else {
        panic!("expected waking audio vCPU");
    };
    assert_eq!(picked, audio);
    now += 80;
    sched.yield_vcpu(
        ap,
        audio,
        YieldOutcome::Halted {
            deadline_tsc: Some(now + 5_000),
        },
    );

    // Exercise periodic 5 ms audio timer wakeups over 250 ms alongside 4 CPU-bound guests:
    // worst-case wakeup latency stays bounded by 1 single 2 ms slice (<= 2_000 us),
    // never 4 * 2_000 = 8_000 us.
    let mut pool = Pool::new(1, &[&[0], &[0], &[0], &[0], &[5_000]]);
    pool.run(20_000);
    pool.latest = 0;
    pool.run(270_000);
    assert!(
        pool.latest <= 2_000,
        "audio timer wakeup waited {} us behind 4 CPU-bound vCPUs",
        pool.latest
    );
}

#[test]
fn sleep_spamming_guest_cannot_starve_cpu_bound_vcpus() {
    // Pattern 1: Burn 95% of a 2 ms slice (1_900 us) then HLT briefly (100 us) against 4 CPU-bound vCPUs.
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let spammer = VcpuKey::new(4, 0);
    let mut now = 0u64;
    let mut cpu_us = [0u64; 5];
    for _ in 0..200 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        if key == spammer {
            now += 1_900;
            cpu_us[4] += 1_900;
            sched.yield_vcpu(
                ap,
                key,
                YieldOutcome::Halted {
                    deadline_tsc: Some(now + 100),
                },
            );
        } else {
            now += 2_000;
            cpu_us[key.slot as usize] += 2_000;
            sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
        }
    }
    let total_us: u64 = cpu_us.iter().sum();
    assert!(
        cpu_us[4] * 100 <= total_us * 25,
        "burn-then-halt spammer exceeded fair share: {cpu_us:?}"
    );
    for (slot, &us) in cpu_us[..4].iter().enumerate() {
        assert!(
            us * 100 >= total_us * 18,
            "CPU-bound slot {slot} starved by spammer: {cpu_us:?}"
        );
    }

    // Pattern 2: Immediate wake_vcpu spam (0 peer turns between halt and wake) against 4 CPU-bound vCPUs.
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let mut now = 0u64;
    let mut turns = [0u32; 5];
    for _ in 0..200 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        turns[key.slot as usize] += 1;
        if key == spammer {
            now += 50;
            sched.yield_vcpu(ap, key, YieldOutcome::Halted { deadline_tsc: None });
            let _ = sched.wake_vcpu(4, 0);
        } else {
            now += 2_000;
            sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
        }
    }
    assert!(
        turns[4] <= 45,
        "immediate wake spammer took too many dispatches: {turns:?}"
    );
    for (slot, &t) in turns[..4].iter().enumerate() {
        assert!(t >= 38, "CPU-bound slot {slot} starved: {turns:?}");
    }

    // Pattern 3: Discrete unit-time sleep-spammer (`now += 1` per turn).
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let mut turns = [0u32; 5];
    for now in 0..200u64 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        turns[key.slot as usize] += 1;
        if key == spammer {
            sched.yield_vcpu(
                ap,
                key,
                YieldOutcome::Halted {
                    deadline_tsc: Some(now + 1),
                },
            );
        } else {
            sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
        }
    }
    assert!(
        turns[4] <= 45,
        "unit-time sleep spammer exceeded fair share: {turns:?}"
    );
    for (slot, &t) in turns[..4].iter().enumerate() {
        assert!(t >= 38, "CPU-bound slot {slot} starved: {turns:?}");
    }

    // Pattern 4: A flood of distinct waking vCPUs cannot starve queued CPU-bound vCPUs past the global boost cap.
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    sched.register_vm(0, 1).unwrap();
    let cpu_bound = VcpuKey::new(0, 0);
    for slot in 1..=6 {
        sched
            .register_vm_with_states(slot, &[InitialVcpuState::Halted])
            .unwrap();
        let _ = sched.wake_vcpu(slot, 0);
    }
    let mut saw_cpu_bound_within_cap = false;
    for now in 0..6u64 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
        if key == cpu_bound {
            saw_cpu_bound_within_cap = true;
            break;
        }
    }
    assert!(
        saw_cpu_bound_within_cap,
        "queued CPU-bound vCPU waited past global consecutive boost cap"
    );
}

#[test]
fn waking_vcpu_prefers_warm_idle_ap_and_avoids_redundant_migration() {
    let mut sched = PoolScheduler::new(1024);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();
    let ap2 = sched.add_worker(12).unwrap();

    sched.register_vm(0, 1).unwrap(); // busy on ap0
    sched.register_vm(1, 1).unwrap(); // warm on ap1
    sched.register_vm(2, 1).unwrap(); // warm on ap2
    assert!(
        matches!(sched.pick_next(ap0, 0), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0))
    );
    assert!(
        matches!(sched.pick_next(ap1, 0), PickDecision::Run { key, .. } if key == VcpuKey::new(1, 0))
    );
    assert!(
        matches!(sched.pick_next(ap2, 0), PickDecision::Run { key, .. } if key == VcpuKey::new(2, 0))
    );

    // Put vCPUs 1 and 2 to sleep; ap1 holds a timer alarm while ap2 has no alarm.
    sched.yield_vcpu(
        ap1,
        VcpuKey::new(1, 0),
        YieldOutcome::Halted {
            deadline_tsc: Some(10_000),
        },
    );
    sched.yield_vcpu(
        ap2,
        VcpuKey::new(2, 0),
        YieldOutcome::Halted { deadline_tsc: None },
    );
    assert_eq!(
        sched.pick_next(ap1, 100),
        PickDecision::Sleep {
            alarm: Some(10_000)
        }
    );
    assert_eq!(
        sched.pick_next(ap2, 100),
        PickDecision::Sleep { alarm: None }
    );

    // Back-to-back wakeups target each vCPU's own warm idle AP without colliding on one AP.
    assert_eq!(sched.wake_vcpu(1, 0), Some(11));
    assert_eq!(sched.wake_vcpu(2, 0), Some(12));

    // When both boosted vCPUs are runnable and ap1 is still idle, ap2 picks its warm vCPU (2, 0)
    // and worker_to_wake() wakes ap1 for (1, 0) with zero migrations.
    let before_migrations = sched.stats().migrations;
    assert!(
        matches!(sched.pick_next(ap2, 150), PickDecision::Run { key, .. } if key == VcpuKey::new(2, 0))
    );
    assert_eq!(sched.worker_to_wake(), Some(11));
    assert!(
        matches!(sched.pick_next(ap1, 155), PickDecision::Run { key, .. } if key == VcpuKey::new(1, 0))
    );
    assert_eq!(sched.stats().migrations, before_migrations);

    // If a vCPU whose warm AP is busy wakes while one idle AP holds an alarm and another has none,
    // prefer the idle AP without an alarm first.
    sched
        .register_vm_with_states(3, &[InitialVcpuState::Halted])
        .unwrap();
    sched.yield_vcpu(
        ap1,
        VcpuKey::new(1, 0),
        YieldOutcome::Halted {
            deadline_tsc: Some(20_000),
        },
    );
    sched.yield_vcpu(
        ap2,
        VcpuKey::new(2, 0),
        YieldOutcome::Halted { deadline_tsc: None },
    );
    assert_eq!(
        sched.pick_next(ap1, 200),
        PickDecision::Sleep {
            alarm: Some(20_000)
        }
    );
    assert_eq!(
        sched.pick_next(ap2, 200),
        PickDecision::Sleep { alarm: None }
    );
    assert_eq!(sched.wake_vcpu(3, 0), Some(12));
}

#[test]
fn equal_cpu_bound_guests_preserve_round_robin_fairness() {
    for (workers, vms, min_turns, max_turns) in [
        (1usize, 5usize, 39u32, 41u32),
        (2, 4, 50, 50),
        (2, 5, 32, 52),
    ] {
        let mut sched = PoolScheduler::new(1024);
        for apic in 0..workers {
            sched.add_worker(10 + apic as u32).unwrap();
        }
        for slot in 0..vms {
            sched.register_vm(slot, 1).unwrap();
        }
        let mut turns = vec![0u32; vms];
        let mut running = vec![None; workers];
        let mut now = 0u64;
        for step in 0..200usize {
            let ap = step % workers;
            if let Some(prev) = running[ap].take() {
                sched.yield_vcpu(ap, prev, YieldOutcome::Preempted);
            }
            let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
                panic!("expected runnable vCPU");
            };
            running[ap] = Some(key);
            turns[key.slot as usize] += 1;
            now += 2_000;
        }
        for (slot, &count) in turns.iter().enumerate() {
            assert!(
                (min_turns..=max_turns).contains(&count),
                "unfair round-robin count on {workers} worker(s) / {vms} VMs for slot {slot}: {turns:?}"
            );
        }
    }
}

#[test]
fn waking_audio_under_multi_ap_load_and_halt_race_keeps_priority() {
    // 2 APs serving 6 CPU-bound vCPUs plus a 5 ms periodic audio vCPU:
    // worst-case timer wakeup latency stays bounded by <= 1 slice (2_000 us).
    let mut pool = Pool::new(2, &[&[0], &[0], &[0], &[0], &[0], &[0], &[5_000]]);
    pool.run(20_000);
    pool.latest = 0;
    pool.run(270_000);
    assert!(
        pool.latest <= 2_000,
        "multi-AP audio timer waited {} us behind 6 CPU-bound vCPUs",
        pool.latest
    );

    // Concurrent wake_vcpu arriving while an audio vCPU is about to execute HLT must keep
    // wake priority ahead of queued slice-exhausted CPU-bound vCPUs.
    let mut sched = PoolScheduler::new(1024);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let audio = VcpuKey::new(4, 0);
    let mut now = 0u64;
    loop {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        if key == audio {
            break;
        }
        now += 2_000;
        sched.yield_vcpu(ap, key, YieldOutcome::Preempted);
    }
    assert_eq!(sched.wake_vcpu(4, 0), Some(10));
    now += 60;
    assert_eq!(
        sched.yield_vcpu(ap, audio, YieldOutcome::Halted { deadline_tsc: None }),
        None
    );
    let PickDecision::Run { key: next, .. } = sched.pick_next(ap, now) else {
        panic!("expected raced audio vCPU");
    };
    assert_eq!(next, audio);
}

#[test]
fn background_guest_waking_from_halt_never_preempts_foreground_guest() {
    let mut sched = PoolScheduler::new(64);
    let ap = sched.add_worker(1).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.set_vm_background(0, true);
    assert!(
        matches!(sched.pick_next(ap, 0), PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0))
    );
    sched.yield_vcpu(
        ap,
        VcpuKey::new(0, 0),
        YieldOutcome::Halted { deadline_tsc: None },
    );

    sched.register_vm(1, 1).unwrap();
    assert_eq!(sched.wake_vcpu(0, 0), None);
    let PickDecision::Run { key, .. } = sched.pick_next(ap, 100) else {
        panic!("expected foreground vCPU");
    };
    assert_eq!(key.slot, 1);
}

#[test]
fn the_way_to_a_core_counts_from_the_event_or_the_timer() {
    let mut sched = PoolScheduler::new(32_768);
    let ap = sched.add_worker(10).unwrap();
    let (sleeper, other) = (VcpuKey::new(UEFI_SLOT, 0), VcpuKey::new(1, 0));
    sched.register_vm(UEFI_SLOT, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    let runs = |sched: &mut PoolScheduler, key, now| {
        assert!(matches!(sched.pick_next(ap, now), PickDecision::Run { key: k, .. } if k == key));
    };
    runs(&mut sched, sleeper, 100);
    sched.yield_vcpu(
        ap,
        sleeper,
        YieldOutcome::Halted {
            deadline_tsc: Some(1_000),
        },
    );
    runs(&mut sched, other, 200);
    assert_eq!(
        sched.core_waits(UEFI_SLOT),
        CoreWaits::default(),
        "the first run follows no event"
    );

    // The only worker is busy until 1300. The timer was due at 1000.
    sched.yield_vcpu(ap, other, YieldOutcome::Halted { deadline_tsc: None });
    runs(&mut sched, sleeper, 1_300);
    assert_eq!(
        sched.core_waits(UEFI_SLOT),
        CoreWaits {
            count: 1,
            sum_tsc: 300,
            longest_tsc: 300
        }
    );

    // An event for a processor that runs is no wait. An event for a sleeping one is.
    sched.wake_vcpu_at(UEFI_SLOT, 0, 1_400);
    sched.yield_vcpu(ap, sleeper, YieldOutcome::Preempted);
    runs(&mut sched, sleeper, 1_500);
    sched.yield_vcpu(ap, sleeper, YieldOutcome::Halted { deadline_tsc: None });
    assert_eq!(
        sched.wake_vcpu_at(UEFI_SLOT, 0, 2_000),
        None,
        "no worker sleeps"
    );
    sched.wake_vcpu_at(UEFI_SLOT, 0, 2_050);
    runs(&mut sched, sleeper, 2_100);
    assert_eq!(
        sched.core_waits(UEFI_SLOT),
        CoreWaits {
            count: 2,
            sum_tsc: 400,
            longest_tsc: 300
        }
    );
    assert_eq!(sched.core_waits(1), CoreWaits::default());

    // The next guest in the same place begins a new count.
    sched.yield_vcpu(ap, sleeper, YieldOutcome::Exited);
    assert!(sched.unregister_vm(UEFI_SLOT));
    sched.register_vm(UEFI_SLOT, 1).unwrap();
    assert_eq!(sched.core_waits(UEFI_SLOT), CoreWaits::default());
}

#[test]
fn the_uefi_guest_has_a_place_beside_all_linux_guests() {
    let mut sched = PoolScheduler::new(32_768);
    for slot in 0..MAX_APP_SLOTS {
        assert!(sched.register_vm(slot, 1).is_some());
    }
    assert!(sched.register_vm(UEFI_SLOT, 1).is_some());
    assert_eq!(sched.active_vm_count(), MAX_POOL_SLOTS);
    assert!(sched.register_vm(MAX_POOL_SLOTS, 1).is_none());
}

#[test]
fn an_event_never_gets_lost_between_the_last_look_and_the_sleep() {
    let mut sched = PoolScheduler::new(32_768);
    let ap = sched.add_worker(10).unwrap();
    let guest = VcpuKey::new(UEFI_SLOT, 0);
    sched.register_vm(UEFI_SLOT, 1).unwrap();
    let runs = |sched: &mut PoolScheduler, now| matches!(sched.pick_next(ap, now), PickDecision::Run { key, .. } if key == guest);
    let far = YieldOutcome::Halted {
        deadline_tsc: Some(1_000_000),
    };
    assert!(runs(&mut sched, 100));
    assert_eq!(
        sched.wake_sleeper(UEFI_SLOT, 0, 150),
        None,
        "a running processor needs no interrupt"
    );
    sched.yield_vcpu(ap, guest, far);
    assert!(
        runs(&mut sched, 200),
        "the processor sleeps, and the event waits"
    );
    sched.yield_vcpu(ap, guest, far);
    assert!(!runs(&mut sched, 300));
    assert_eq!(sched.wake_sleeper(UEFI_SLOT, 0, 400), Some(10));
    assert!(runs(&mut sched, 450));
}

#[test]
fn uncontended_multi_ap_sleeper_keeps_wake_priority_across_periods() {
    // Scenario A: 4 APs running 4 CPU-bound hogs (slots 0..4) plus 1 periodic audio sleeper
    // (slot 4: 100 us run, 5_000 us sleep). On every period, audio wakes BEFORE any hog preempts
    // so `turns_slept == 0` at wake time; uninterrupted peer progress must still replenish tokens
    // and clear phantom lag so audio retains Tier-0 priority when more hogs arrive.
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    for apic in 0..4u32 {
        sched.add_worker(10 + apic).unwrap();
    }
    for slot in 0..4 {
        sched.register_vm(slot, 1).unwrap();
    }
    sched
        .register_vm_with_states(4, &[InitialVcpuState::Halted])
        .unwrap();
    let audio = VcpuKey::new(4, 0);

    let mut now = 0u64;
    for ap in 0..4 {
        assert!(
            matches!(sched.pick_next(ap, now), PickDecision::Run { key, .. } if key.slot == ap as u16)
        );
    }

    // 15 periodic 5 ms audio wakeups while AP 1..3 run hogs 1..3 uninterrupted.
    for _ in 0..15 {
        now += 5_000;
        let _ = sched.wake_vcpu_at(4, 0, now);
        // AP 0 preempts hog 0 to serve the waking audio vCPU.
        sched.yield_vcpu_at(0, VcpuKey::new(0, 0), YieldOutcome::Preempted, now);
        let PickDecision::Run { key, .. } = sched.pick_next(0, now) else {
            panic!("expected audio on AP 0");
        };
        assert_eq!(key, audio);
        now += 100;
        sched.yield_vcpu_at(0, audio, YieldOutcome::Halted { deadline_tsc: None }, now);
        let PickDecision::Run { key: back, .. } = sched.pick_next(0, now) else {
            panic!("expected hog 0 back on AP 0");
        };
        assert_eq!(back, VcpuKey::new(0, 0));
    }

    // Now contend Tier 1 with 3 additional CPU-bound hogs queued ahead of AP 0's next pick.
    for slot in 5..8 {
        sched.register_vm(slot, 1).unwrap();
    }
    for _ in 0..5 {
        now += 5_000;
        let _ = sched.wake_vcpu_at(4, 0, now);
        sched.yield_vcpu_at(0, VcpuKey::new(0, 0), YieldOutcome::Preempted, now);
        let PickDecision::Run { key, .. } = sched.pick_next(0, now) else {
            panic!("expected boosted audio ahead of queued hogs");
        };
        assert_eq!(
            key, audio,
            "periodic audio sleeper lost Tier-0 priority after uncontended periods"
        );
        now += 100;
        sched.yield_vcpu_at(0, audio, YieldOutcome::Halted { deadline_tsc: None }, now);
        // Re-park AP 0 on hog 0 by cycling the queued hog.
        let PickDecision::Run { key: hog, .. } = sched.pick_next(0, now) else {
            panic!("expected queued hog");
        };
        assert_ne!(hog, audio);
        now += 2_000;
        sched.yield_vcpu_at(0, hog, YieldOutcome::Preempted, now);
        // Pick hog 0 or another hog to keep AP 0 busy until next period.
        let PickDecision::Run { key: next_hog, .. } = sched.pick_next(0, now) else {
            panic!("expected hog");
        };
        // Swap slot tracking for next yield by running `next_hog` until next period:
        // yield it back right away at next wake by using `next_hog` directly.
        now += 5_000;
        let _ = sched.wake_vcpu_at(4, 0, now);
        sched.yield_vcpu_at(0, next_hog, YieldOutcome::Preempted, now);
        let PickDecision::Run { key: audio2, .. } = sched.pick_next(0, now) else {
            panic!("expected audio2");
        };
        assert_eq!(audio2, audio);
        now += 100;
        sched.yield_vcpu_at(0, audio, YieldOutcome::Halted { deadline_tsc: None }, now);
        // Restore hog 0 on AP 0 for the outer loop.
        loop {
            let PickDecision::Run { key: k, .. } = sched.pick_next(0, now) else {
                panic!("expected hog");
            };
            if k == VcpuKey::new(0, 0) {
                break;
            }
            now += 2_000;
            sched.yield_vcpu_at(0, k, YieldOutcome::Preempted, now);
        }
    }

    // Scenario B: 4 APs with 3 uninterrupted CPU hogs (AP 0..2) and 2 staggered periodic sleepers
    // sharing AP 3 (each 100 us / 5_000 us, offset 2_500 us). Neither sleeper may drift into
    // negative lag and lose wake priority when 4 new hogs start.
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    for apic in 0..4u32 {
        sched.add_worker(20 + apic).unwrap();
    }
    for slot in 0..3 {
        sched.register_vm(slot, 1).unwrap();
    }
    for slot in 3..5 {
        sched
            .register_vm_with_states(slot, &[InitialVcpuState::Halted])
            .unwrap();
    }
    let mut now = 0u64;
    for ap in 0..3 {
        assert!(
            matches!(sched.pick_next(ap, now), PickDecision::Run { key, .. } if key.slot == ap as u16)
        );
    }
    assert_eq!(sched.pick_next(3, now), PickDecision::Sleep { alarm: None });

    for _ in 0..12 {
        for slot in [3usize, 4] {
            now += 2_500;
            assert_eq!(sched.wake_vcpu_at(slot, 0, now), Some(23));
            let PickDecision::Run { key, .. } = sched.pick_next(3, now) else {
                panic!("expected staggered sleeper");
            };
            assert_eq!(key, VcpuKey::new(slot, 0));
            now += 100;
            sched.yield_vcpu_at(3, key, YieldOutcome::Halted { deadline_tsc: None }, now);
            assert_eq!(sched.pick_next(3, now), PickDecision::Sleep { alarm: None });
        }
    }

    // Saturate Tier 1 with 4 new hogs; both sleepers must still beat the queued hogs immediately.
    for slot in 5..9 {
        sched.register_vm(slot, 1).unwrap();
    }
    let PickDecision::Run { key: ap3_hog, .. } = sched.pick_next(3, now) else {
        panic!("expected new hog on AP 3");
    };
    for slot in [3usize, 4] {
        now += 2_500;
        let _ = sched.wake_vcpu_at(slot, 0, now);
        sched.yield_vcpu_at(3, ap3_hog, YieldOutcome::Preempted, now);
        let PickDecision::Run { key, .. } = sched.pick_next(3, now) else {
            panic!("expected boosted sleeper {slot}");
        };
        assert_eq!(
            key,
            VcpuKey::new(slot, 0),
            "staggered sleeper slot {slot} drifted out of wake boost while hogs ran uncontended"
        );
        now += 100;
        sched.yield_vcpu_at(3, key, YieldOutcome::Halted { deadline_tsc: None }, now);
        // Re-occupy AP 3 with `ap3_hog` if needed.
        if slot == 3 {
            loop {
                let PickDecision::Run { key: k, .. } = sched.pick_next(3, now) else {
                    panic!("expected hog");
                };
                if k == ap3_hog {
                    break;
                }
                now += 2_000;
                sched.yield_vcpu_at(3, k, YieldOutcome::Preempted, now);
            }
        }
    }
}

#[test]
fn cross_ap_immediate_wake_cannot_bypass_unsettled_burn_cost() {
    // Part 1: Single-step cross-AP race proof. AP 1 lets attacker (slot 1) burn 97.5% of a slice
    // (1_950 us) and calls legacy `yield_vcpu(Halted)` (leaving an unsettled `PendingSlice`).
    // Before AP 1 calls `pick_next`, another core wakes slot 1 via `wake_vcpu_at(1, 0, 1_950)`.
    // `wake_vcpu_at` must settle the pending burn cost immediately so slot 1 cannot jump ahead of
    // queued normal vCPU (slot 2).
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    sched.register_vm(2, 1).unwrap();
    let peer = VcpuKey::new(0, 0);
    let burner = VcpuKey::new(1, 0);
    let normal = VcpuKey::new(2, 0);

    assert!(matches!(sched.pick_next(ap0, 0), PickDecision::Run { key, .. } if key == peer));
    assert!(matches!(sched.pick_next(ap1, 0), PickDecision::Run { key, .. } if key == burner));

    // Burner burns 1_950 us on AP 1 then calls legacy `yield_vcpu` (leaving PendingSlice).
    sched.yield_vcpu(ap1, burner, YieldOutcome::Halted { deadline_tsc: None });
    // Before AP 1 calls `pick_next`, another core immediately calls `wake_vcpu_at` at 1_950 us.
    let _ = sched.wake_vcpu_at(1, 0, 1_950);
    // A fresh worker picking next must pick `normal` (Tier 1 head), NOT `burner` (which would
    // have stolen Tier-0 boost if `PendingSlice` remained unsettled).
    let ap2 = sched.add_worker(12).unwrap();
    let PickDecision::Run { key: picked, .. } = sched.pick_next(ap2, 1_950) else {
        panic!("expected normal vCPU");
    };
    assert_eq!(
        picked, normal,
        "cross-AP wake_vcpu_at let an unsettled 1_950 us burner steal Tier-0 boost"
    );

    // Part 2: Direct `yield_vcpu_at` with concurrent `wake_pending` latch on a 1_950 us burner
    // against 4 CPU-bound hogs must also enforce fair share (<= 25% CPU for burner, >= 18% each hog).
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let attacker = VcpuKey::new(4, 0);
    let mut now = 0u64;
    let mut cpu_us = [0u64; 5];
    for _ in 0..200 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        if key == attacker {
            now += 1_950;
            cpu_us[4] += 1_950;
            // Concurrent wake arriving right before halt transition.
            let _ = sched.wake_vcpu_at(4, 0, now);
            sched.yield_vcpu_at(ap, key, YieldOutcome::Halted { deadline_tsc: None }, now);
        } else {
            now += 2_000;
            cpu_us[key.slot as usize] += 2_000;
            sched.yield_vcpu_at(ap, key, YieldOutcome::Preempted, now);
        }
    }
    let total_us: u64 = cpu_us.iter().sum();
    assert!(
        cpu_us[4] * 100 <= total_us * 25,
        "yield_vcpu_at burn-then-halt attacker exceeded fair share: {cpu_us:?}"
    );
    for (slot, &us) in cpu_us[..4].iter().enumerate() {
        assert!(
            us * 100 >= total_us * 18,
            "CPU-bound slot {slot} starved by burn-then-halt attacker: {cpu_us:?}"
        );
    }
}

#[test]
fn tier0_wakeups_do_not_clobber_tier1_passed_over_fairness() {
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();

    // Register `warm` (slot 0) on AP 0, `cold` (slot 1) on AP 1, and `audio` (slot 2) halted.
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();
    sched
        .register_vm_with_states(2, &[InitialVcpuState::Halted])
        .unwrap();
    let warm = VcpuKey::new(0, 0);
    let cold = VcpuKey::new(1, 0);
    let audio = VcpuKey::new(2, 0);

    assert!(matches!(sched.pick_next(ap0, 0), PickDecision::Run { key, .. } if key == warm));
    assert!(matches!(sched.pick_next(ap1, 0), PickDecision::Run { key, .. } if key == cold));
    // Drain AP 1 so only AP 0 serves Tier 1 `[cold (last_ap=1), warm (last_ap=0)]`.
    assert_eq!(sched.request_drain_workers(1), vec![(ap1, 11)]);
    sched.yield_vcpu_at(ap1, cold, YieldOutcome::Preempted, 2_000);
    assert_eq!(sched.pick_next(ap1, 2_000), PickDecision::ExitWorker);
    sched.remove_worker(ap1);
    sched.yield_vcpu_at(ap0, warm, YieldOutcome::Preempted, 2_000);

    // Pick #1 on AP 0: `cold` is head of Tier 1, `warm` is warm for AP 0 -> `warm` passes `cold` once.
    let PickDecision::Run { key: first, .. } = sched.pick_next(ap0, 2_000) else {
        panic!("expected warm");
    };
    assert_eq!(first, warm);
    sched.yield_vcpu_at(ap0, warm, YieldOutcome::Preempted, 4_000);

    // Audio wakes into Tier 0 BEFORE AP 0's next pick!
    let _ = sched.wake_vcpu_at(2, 0, 4_000);
    let PickDecision::Run { key: second, .. } = sched.pick_next(ap0, 4_000) else {
        panic!("expected boosted audio");
    };
    assert_eq!(second, audio);
    sched.yield_vcpu_at(
        ap0,
        audio,
        YieldOutcome::Halted { deadline_tsc: None },
        4_080,
    );

    // Pick #3 on AP 0: Tier 1's `passed_over[1]` MUST still remember `cold`, so `cold` MUST run now!
    let PickDecision::Run { key: third, .. } = sched.pick_next(ap0, 4_080) else {
        panic!("expected cold");
    };
    assert_eq!(
        third, cold,
        "Tier-0 audio wakeup clobbered Tier-1 passed_over guard and starved cold head"
    );
}

#[test]
fn one_ap_four_hog_sub_half_slice_attacker_cannot_double_count_credit() {
    // 1 AP with 4 CPU hogs (slots 0..4) + 1 attacker (slot 4) that runs 950 us (< 50% of 2 ms slice)
    // and sleeps exactly 2_000 us (1 full slice), attempting a 32% duty cycle on a 20% fair share.
    // Because hogs on 1 AP preempt at 2_000 us, `uncharged_peer_progress` must add zero extra
    // vruntime credit and keep the attacker strictly bounded near its 20% fair share.
    let mut sched = PoolScheduler::new(1024);
    sched.set_default_slice_tsc(2_000);
    let ap = sched.add_worker(10).unwrap();
    for slot in 0..5 {
        sched.register_vm(slot, 1).unwrap();
    }
    let attacker = VcpuKey::new(4, 0);
    let mut now = 0u64;
    let mut cpu_us = [0u64; 5];
    for _ in 0..240 {
        let PickDecision::Run { key, .. } = sched.pick_next(ap, now) else {
            panic!("expected runnable vCPU");
        };
        if key == attacker {
            now += 950;
            cpu_us[4] += 950;
            sched.yield_vcpu_at(
                ap,
                key,
                YieldOutcome::Halted {
                    deadline_tsc: Some(now + 2_000),
                },
                now,
            );
        } else {
            now += 2_000;
            cpu_us[key.slot as usize] += 2_000;
            sched.yield_vcpu_at(ap, key, YieldOutcome::Preempted, now);
        }
    }
    let total_us: u64 = cpu_us.iter().sum();
    assert!(
        cpu_us[4] * 100 <= total_us * 25,
        "950us/2000us attacker exceeded fair share via double-counted credit: {cpu_us:?}"
    );
    for (slot, &us) in cpu_us[..4].iter().enumerate() {
        assert!(
            us * 100 >= total_us * 18,
            "CPU-bound slot {slot} starved by 950us/2000us attacker: {cpu_us:?}"
        );
    }
}

#[test]
fn tiered_runqueues_handle_background_toggle_freeze_stop_and_high_slots() {
    let mut sched = PoolScheduler::new(32_768);
    sched.set_default_slice_tsc(2_000);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();

    // Register VMs on high dynamic slots (> 32) plus UEFI_SLOT.
    let s_bg = 40usize;
    let s_norm = 72usize;
    let s_boost = UEFI_SLOT;
    sched.register_vm(s_bg, 2).unwrap();
    sched.register_vm(s_norm, 1).unwrap();
    sched
        .register_vm_with_states(s_boost, &[InitialVcpuState::Halted])
        .unwrap();

    // Move `s_bg` (already queued in Tier 1) to background -> must relocate into Tier 2,
    // and secondary vCPU brought up via `deliver_sipi` must also land in Tier 2.
    sched.set_vm_background(s_bg, true);
    let _ = sched.deliver_sipi(s_bg, 1);
    assert_eq!(sched.runnable_count(), 3); // s_bg(0,1) in Tier 2 + s_norm(0) in Tier 1

    // Wake `s_boost` into Tier 0 -> runnable_count == 4; Tier 0 must run first, then Tier 1, then Tier 2.
    let _ = sched.wake_vcpu_at(s_boost, 0, 100);
    assert_eq!(sched.runnable_count(), 4);
    assert!(sched.has_work());

    // Now demote the already-queued boosted `s_boost` to background while it sits in Tier 0!
    // It must move cleanly out of Tier 0 into Tier 2 so `s_norm` (Tier 1) runs first.
    sched.set_vm_background(s_boost, true);
    assert_eq!(sched.runnable_count(), 4);
    let PickDecision::Run { key: p0, .. } = sched.pick_next(ap0, 200) else {
        panic!("expected normal vCPU");
    };
    assert_eq!(p0, VcpuKey::new(s_norm, 0));

    // Promote `s_bg` back to foreground while its vCPUs are queued in Tier 2 -> moves to Tier 1
    // and beats `s_boost` (still in Tier 2).
    sched.set_vm_background(s_bg, false);
    let PickDecision::Run { key: p1, .. } = sched.pick_next(ap1, 200) else {
        panic!("expected promoted s_bg vCPU");
    };
    assert_eq!(p1.slot as usize, s_bg);
    assert_eq!(sched.runnable_count(), 2);

    // Freeze `s_bg` -> removes its queued vCPU from Tier 1 and returns running ap1.
    let frozen_apics = sched.set_vm_frozen(s_bg, true);
    assert_eq!(frozen_apics, vec![11]);
    assert_eq!(sched.runnable_count(), 1); // only s_boost(0) in Tier 2

    // Unfreeze `s_bg` -> re-queues its runnable vCPU without duplicates.
    let _ = sched.set_vm_frozen(s_bg, false);
    assert_eq!(sched.runnable_count(), 2);

    // Stop and unregister all slots cleanly -> queues and work counters drain to exact 0.
    let _ = sched.stop_vm(s_bg);
    let _ = sched.stop_vm(s_norm);
    let _ = sched.stop_vm(s_boost);
    sched.yield_vcpu_at(ap0, p0, YieldOutcome::Exited, 300);
    sched.yield_vcpu_at(ap1, p1, YieldOutcome::Exited, 300);
    assert!(sched.unregister_vm(s_bg));
    assert!(sched.unregister_vm(s_norm));
    assert!(sched.unregister_vm(s_boost));
    assert_eq!(sched.runnable_count(), 0);
    assert!(!sched.has_work());
    assert_eq!(sched.worker_to_wake(), None);
}

#[test]
fn multi_vcpu_registration_and_sipi_prefer_same_l3_domain_workers() {
    let mut sched = PoolScheduler::new(64);
    // Worker 0 sits alone in L3 domain 3; workers 1..=2 share L3 domain 2.
    let ap0 = sched.add_worker_with_domain(24, 3).unwrap();
    let ap1 = sched.add_worker_with_domain(22, 2).unwrap();
    let ap2 = sched.add_worker_with_domain(20, 2).unwrap();

    // Registering a 2-vCPU VM on a warm multi-CCX pool must wake both workers in domain 2
    // instead of splitting across domains 3 and 2.
    let (_, wakes) = sched
        .register_vm_with_states(
            UEFI_SLOT,
            &[InitialVcpuState::Runnable, InitialVcpuState::Runnable],
        )
        .unwrap();
    assert_eq!(wakes, vec![22, 20]);

    // Cleanly stop/unregister UEFI_SLOT, then verify `deliver_sipi` wakes a sibling in the
    // running vCPU's L3 domain when domain 2 runs vCPU 0 and both domain 3 & domain 2 have an
    // idle worker.
    let _ = sched.stop_vm(UEFI_SLOT);
    assert!(sched.unregister_vm(UEFI_SLOT));

    let (_, wake0) = sched.register_vm(0, 2).unwrap();
    assert_eq!(wake0, Some(24));
    // Suppose ap1 (domain 2) picks up vCPU 0 first while ap0 (domain 3) and ap2 (domain 2) sleep.
    let PickDecision::Run { key: k0, .. } = sched.pick_next(ap1, 100) else {
        panic!("expected vCPU 0");
    };
    assert_eq!(k0, VcpuKey::new(0, 0));
    let _ = sched.pick_next(ap0, 100);
    let _ = sched.pick_next(ap2, 100);

    // SIPI for vCPU 1 must prefer ap2 (APIC 20, domain 2) over ap0 (APIC 24, domain 3).
    assert_eq!(sched.deliver_sipi(0, 1), Some(20));

    let _ = sched.stop_vm(0);
    sched.yield_vcpu_at(ap1, k0, YieldOutcome::Exited, 200);
    assert!(sched.unregister_vm(0));
}
