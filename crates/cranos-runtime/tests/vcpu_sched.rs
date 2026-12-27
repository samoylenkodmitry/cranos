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
