use cranos_runtime::ap_service::plan_sparse_parallel_workers;
use cranos_runtime::vcpu_sched::{
    DEFAULT_COMPUTE_POOL_FLOOR, InitialVcpuState, PickDecision, PoolScheduler, VcpuKey,
    YieldOutcome,
};

#[test]
fn sixteen_core_desktop_reclaims_idle_workers_for_llm_while_protecting_moving_windows() {
    // 16 physical cores = Core 0 (BSP) + 15 APs (slots 1..=15).
    // 3 APs held by dedicated services (e.g. gpu-service/audio), 12 APs shared with vcpu_pool.
    // 3 pooled VMs: storage-service (3 vCPUs) + 2 moving Linux windows (4 vCPUs each) = 11 vCPUs.
    let mut sched = PoolScheduler::new(32_768);
    sched.set_demand_window_tsc(10_000);

    let mut worker_ids = Vec::new();
    for i in 0..11usize {
        worker_ids.push(sched.add_worker(10 + i as u32).unwrap());
    }
    assert_eq!(sched.active_worker_count(), 11);

    let _ = sched
        .register_vm_with_states(
            0,
            &[
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
            ],
        )
        .unwrap();
    let _ = sched
        .register_vm_with_states(
            1,
            &[
                InitialVcpuState::Runnable,
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
            ],
        )
        .unwrap();
    let _ = sched
        .register_vm_with_states(
            2,
            &[
                InitialVcpuState::Runnable,
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
                InitialVcpuState::Halted,
            ],
        )
        .unwrap();

    // Two moving windows run on workers 0 and 1; remaining 9 workers sleep idle.
    assert!(matches!(
        sched.pick_next(worker_ids[0], 1_000),
        PickDecision::Run { key, .. } if key == VcpuKey::new(1, 0)
    ));
    assert!(matches!(
        sched.pick_next(worker_ids[1], 1_000),
        PickDecision::Run { key, .. } if key == VcpuKey::new(2, 0)
    ));
    for &w in &worker_ids[2..] {
        assert_eq!(
            sched.pick_next(w, 1_000),
            PickDecision::Sleep { alarm: None }
        );
    }

    // Critical busy-demand telemetry check: runq is 0, yet 2 workers are busy running guests!
    let stats = sched.stats();
    assert_eq!(stats.active_workers, 11);
    assert_eq!(stats.busy_workers, 2);
    assert_eq!(stats.idle_workers, 9);
    assert_eq!(stats.pooled_vms, 3);
    assert_eq!(stats.runnable_vcpus, 0);
    assert_eq!(sched.active_demand(), 2);

    // Before reclaim: 3 dedicated + 11 pool APs = 14 reserved slots -> only 2 cores for parallel_run.
    let before_mask: u64 = ((1u64 << 14) - 1) << 1;
    let before_plan = plan_sparse_parallel_workers(16, 16, before_mask);
    assert_eq!(before_plan.worker_count, 2);

    // Hybrid LLM starts a prompt requesting up to 15 free APs (`avail_aps = 1` initially).
    let mut avail_aps = 1usize;
    sched.reserve_compute_demand(15);
    assert_eq!(sched.pending_compute_demand(), 15);

    let drain_n =
        sched.additional_idle_drain_for_compute(11, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR);
    assert_eq!(
        drain_n, 9,
        "must drain all 9 idle workers while preserving the 2 busy moving-window workers"
    );

    let drained = sched.request_drain_idle_workers(drain_n);
    assert_eq!(drained.len(), 9);
    // Busy workers 0 and 1 must NEVER be marked draining!
    assert!(!sched.is_worker_draining(worker_ids[0]));
    assert!(!sched.is_worker_draining(worker_ids[1]));
    for &(ap_idx, _) in &drained {
        assert!(ap_idx >= 2);
        assert_eq!(sched.pick_next(ap_idx, 1_050), PickDecision::ExitWorker);
        sched.remove_worker(ap_idx);
        avail_aps += 1;
    }

    assert_eq!(avail_aps, 10);
    let after_stats = sched.stats();
    assert_eq!(after_stats.active_workers, 2);
    assert_eq!(after_stats.busy_workers, 2);
    assert_eq!(after_stats.idle_workers, 0);
    assert_eq!(after_stats.runnable_vcpus, 0);

    // Interleaved pooled tick must NOT steal reclaimed APs while compute_demand is active.
    assert_eq!(sched.pool_grow_count(11, avail_aps), 0);

    // Sparse parallel_run now sees 3 dedicated + 2 pool = 5 reserved slots -> 11 model workers!
    let after_mask: u64 = ((1u64 << 5) - 1) << 1;
    let after_plan = plan_sparse_parallel_workers(16, 16, after_mask);
    assert_eq!(after_plan.worker_count, 11);

    // Releasing LLM compute_demand cleanly restores full warm pool capacity.
    sched.release_compute_demand(15);
    assert_eq!(sched.pending_compute_demand(), 0);
    assert_eq!(sched.pool_grow_count(11, avail_aps), 9);
}

#[test]
fn zero_lost_timer_invariant_when_idle_workers_drain_to_zero_or_alarm_holder_exits() {
    // Sub-case A: Prefer draining alarm-less idle workers first; draining the last idle worker
    // immediately surfaces `next_deadline()` to remaining busy workers.
    let mut sched = PoolScheduler::new(1024);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();
    let ap2 = sched.add_worker(12).unwrap();
    sched.register_vm(0, 1).unwrap();
    sched.register_vm(1, 1).unwrap();

    // ap0 runs VM 0; ap1 runs VM 1 then halts with timer deadline 5_000 and sleeps with that alarm;
    // ap2 sleeps with no alarm because ap1 already covers 5_000.
    assert!(matches!(
        sched.pick_next(ap0, 0),
        PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0)
    ));
    assert!(matches!(
        sched.pick_next(ap1, 0),
        PickDecision::Run { key, .. } if key == VcpuKey::new(1, 0)
    ));
    sched.yield_vcpu(
        ap1,
        VcpuKey::new(1, 0),
        YieldOutcome::Halted {
            deadline_tsc: Some(5_000),
        },
    );
    assert_eq!(
        sched.pick_next(ap1, 100),
        PickDecision::Sleep { alarm: Some(5_000) }
    );
    assert_eq!(
        sched.pick_next(ap2, 100),
        PickDecision::Sleep { alarm: None }
    );
    assert_eq!(sched.next_deadline(), None);

    // Draining 1 idle worker must prefer alarm-less ap2 first, leaving ap1's alarm undisturbed.
    assert_eq!(sched.request_drain_idle_workers(1), vec![(ap2, 12)]);
    assert_eq!(sched.next_deadline(), None);
    assert_eq!(sched.worker_to_wake(), None);
    assert_eq!(sched.pick_next(ap2, 110), PickDecision::ExitWorker);
    sched.remove_worker(ap2);

    // Draining the final idle worker (ap1) leaves only busy ap0 -> next_deadline MUST become Some(5_000)!
    assert_eq!(sched.request_drain_idle_workers(1), vec![(ap1, 11)]);
    assert_eq!(sched.idle_worker_count(), 0);
    assert_eq!(sched.next_deadline(), Some(5_000));
    assert_eq!(sched.pick_next(ap1, 120), PickDecision::ExitWorker);
    sched.remove_worker(ap1);

    // Busy ap0 yields at t=5_000 and immediately promotes VM 1's timer vCPU.
    sched.yield_vcpu(ap0, VcpuKey::new(0, 0), YieldOutcome::Preempted);
    let picked = sched.pick_next(ap0, 5_000);
    assert!(matches!(picked, PickDecision::Run { key, .. } if key == VcpuKey::new(1, 0)));

    // Sub-case B: Two idle workers where the higher-index worker holds the alarm (e.g. ap1 holds
    // alarm Some(8_000), ap0 holds alarm None). If ap1 is drained, `worker_to_wake()` MUST wake
    // ap0 so ap0 takes over alarm Some(8_000) and zero timer wakeups are lost!
    let mut sched2 = PoolScheduler::new(1024);
    let w0 = sched2.add_worker(20).unwrap();
    let w1 = sched2.add_worker(21).unwrap();
    sched2.register_vm(0, 1).unwrap();
    assert!(matches!(sched2.pick_next(w1, 0), PickDecision::Run { .. }));
    assert_eq!(sched2.pick_next(w0, 0), PickDecision::Sleep { alarm: None });
    sched2.yield_vcpu(
        w1,
        VcpuKey::new(0, 0),
        YieldOutcome::Halted {
            deadline_tsc: Some(8_000),
        },
    );
    assert_eq!(
        sched2.pick_next(w1, 100),
        PickDecision::Sleep { alarm: Some(8_000) }
    );
    // Drain w1 explicitly via dedicated drain (reverse-index order drains w1 first).
    assert_eq!(sched2.request_drain_workers(1), vec![(w1, 21)]);
    assert_eq!(sched2.worker_to_wake(), Some(20));
    assert_eq!(sched2.pick_next(w1, 110), PickDecision::ExitWorker);
    sched2.remove_worker(w1);
    assert_eq!(
        sched2.pick_next(w0, 120),
        PickDecision::Sleep { alarm: Some(8_000) }
    );
    assert!(matches!(
        sched2.pick_next(w0, 8_000),
        PickDecision::Run { key, .. } if key == VcpuKey::new(0, 0)
    ));
}

#[test]
fn heavy_guest_burst_during_llm_never_starves_and_hysteresis_prevents_thrashing() {
    let mut sched = PoolScheduler::new(32_768);
    sched.set_demand_window_tsc(10_000);

    // 3 pooled VMs (11 vCPUs total), 11 initial workers, 1 free AP.
    for i in 0..11usize {
        sched.add_worker(10 + i as u32).unwrap();
    }
    let _ = sched
        .register_vm_with_states(0, &[InitialVcpuState::Halted; 3])
        .unwrap();
    let _ = sched
        .register_vm_with_states(1, &[InitialVcpuState::Halted; 4])
        .unwrap();
    let _ = sched
        .register_vm_with_states(2, &[InitialVcpuState::Halted; 4])
        .unwrap();
    for w in 0..11 {
        assert_eq!(
            sched.pick_next(w, 1_000),
            PickDecision::Sleep { alarm: None }
        );
    }

    // LLM reserves compute_demand while guests are quiet -> shrinks 11 -> 2 workers.
    let mut avail_aps = 1usize;
    sched.reserve_compute_demand(15);
    let drain_n =
        sched.additional_idle_drain_for_compute(11, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR);
    assert_eq!(drain_n, 9);
    for (ap_idx, _) in sched.request_drain_idle_workers(drain_n) {
        assert_eq!(sched.pick_next(ap_idx, 1_100), PickDecision::ExitWorker);
        sched.remove_worker(ap_idx);
        avail_aps += 1;
    }
    assert_eq!((sched.active_worker_count(), avail_aps), (2, 10));

    // Sudden moving-window burst: 5 vCPUs wake simultaneously!
    let _ = sched.wake_vcpu(1, 0);
    let _ = sched.wake_vcpu(1, 1);
    let _ = sched.wake_vcpu(1, 2);
    let _ = sched.wake_vcpu(2, 0);
    let _ = sched.wake_vcpu(2, 1);
    assert_eq!(sched.active_demand(), 5);
    assert_eq!(sched.recent_peak_demand(), 5);

    // Even with compute_demand = 15, pool_grow_count MUST grow 2 -> 5 workers to absorb burst!
    let grow = sched.pool_grow_count(11, avail_aps);
    assert_eq!(grow, 3);
    for i in 0..grow {
        sched.add_worker(30 + i as u32).unwrap();
        avail_aps -= 1;
    }
    assert_eq!((sched.active_worker_count(), avail_aps), (5, 7));

    // All 5 workers pick and run the 5 waking vCPUs -> idle_workers == 0 -> idle drain MUST be 0!
    let mut running = Vec::new();
    for w in 0..5 {
        let PickDecision::Run { key, .. } = sched.pick_next(w, 2_000) else {
            panic!("expected runnable burst vCPU on worker {w}");
        };
        running.push((w, key));
    }
    assert_eq!(sched.busy_worker_count(), 5);
    assert_eq!(sched.idle_worker_count(), 0);
    assert_eq!(
        sched.additional_idle_drain_for_compute(11, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR),
        0
    );
    assert!(sched.request_drain_idle_workers(5).is_empty());

    // Between frames (dt = 4_000 < window 10_000): all 5 vCPUs halt briefly.
    // Hysteresis keeps recent_peak_demand == 5 so workers do NOT thrash down and back up!
    for &(w, key) in &running {
        sched.yield_vcpu(w, key, YieldOutcome::Halted { deadline_tsc: None });
        assert_eq!(
            sched.pick_next(w, 6_000),
            PickDecision::Sleep { alarm: None }
        );
    }
    assert_eq!(sched.active_demand(), 0);
    assert_eq!(sched.recent_peak_demand(), 5);
    assert_eq!(
        sched.additional_idle_drain_for_compute(11, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR),
        0,
        "hysteresis must hold burst workers across brief inter-frame idle gaps"
    );

    // After 2 full windows (t = 26_000) with no further burst, recent peak decays cleanly and
    // the 3 excess idle workers reclaim back to parallel_run (5 -> 2).
    assert_eq!(sched.observe_demand(26_000), 0);
    let reclaim =
        sched.additional_idle_drain_for_compute(11, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR);
    assert_eq!(reclaim, 3);
    for (ap_idx, _) in sched.request_drain_idle_workers(reclaim) {
        assert_eq!(sched.pick_next(ap_idx, 26_050), PickDecision::ExitWorker);
        sched.remove_worker(ap_idx);
        avail_aps += 1;
    }
    assert_eq!((sched.active_worker_count(), avail_aps), (2, 10));
}

#[test]
fn hundred_cycle_acquire_cancel_drop_churn_and_dedicated_coexistence_zero_leaks() {
    let mut sched = PoolScheduler::new(32_768);
    sched.set_demand_window_tsc(5_000);

    let total_shared_aps = 12usize;
    let mut avail_aps = total_shared_aps;
    let mut active_ap_slots: Vec<usize> = Vec::new();

    // Register 3 pooled VMs (9 vCPUs total).
    for slot in 0..3 {
        let _ = sched
            .register_vm_with_states(slot, &[InitialVcpuState::Halted; 3])
            .unwrap();
    }
    // Grow initial pool to 9 workers.
    let init_grow = sched.pool_grow_count(9, avail_aps);
    assert_eq!(init_grow, 9);
    for i in 0..init_grow {
        let idx = sched.add_worker(100 + i as u32).unwrap();
        assert_eq!(
            sched.pick_next(idx, 100),
            PickDecision::Sleep { alarm: None }
        );
        active_ap_slots.push(idx);
        avail_aps -= 1;
    }

    let mut now = 1_000u64;
    for cycle in 0..100u64 {
        now += 12_000; // Advance past 2 windows so demand decays cleanly each cycle.

        // Optionally wake 1..=3 vCPUs to vary busy load.
        let wake_count = (cycle % 4) as usize;
        let mut running_keys: Vec<(usize, VcpuKey)> = Vec::new();
        for w_i in 0..wake_count {
            let _ = sched.wake_vcpu(w_i % 3, w_i / 3);
        }
        for &ap_idx in &active_ap_slots {
            if running_keys.len() >= wake_count {
                break;
            }
            if let PickDecision::Run { key, .. } = sched.pick_next(ap_idx, now) {
                running_keys.push((ap_idx, key));
            }
        }
        let _ = sched.observe_demand(now);

        // Acquire LLM compute demand (simulating prompt start).
        let req = 8 + (cycle % 5) as usize;
        sched.reserve_compute_demand(req);
        let idle_drain =
            sched.additional_idle_drain_for_compute(9, avail_aps, DEFAULT_COMPUTE_POOL_FLOOR);
        let drained = sched.request_drain_idle_workers(idle_drain);
        assert_eq!(drained.len(), idle_drain);
        for &(ap_idx, _) in &drained {
            assert_eq!(sched.pick_next(ap_idx, now + 10), PickDecision::ExitWorker);
            sched.remove_worker(ap_idx);
            active_ap_slots.retain(|&id| id != ap_idx);
            avail_aps += 1;
        }

        // Every 5th cycle: overlapping dedicated reservation + cancellation (e.g. gpu-service/audio).
        if cycle % 5 == 0 {
            sched.reserve_dedicated_demand(1);
            let ded_drain = sched.additional_drain_for_dedicated(avail_aps);
            assert_eq!(
                ded_drain, 0,
                "free APs already exist from compute reclaim so dedicated needs 0 forced drains"
            );
            sched.release_dedicated_demand(1);
        }

        // Exact conservation invariants mid-cycle.
        let st = sched.stats();
        assert_eq!(st.active_workers, st.busy_workers + st.idle_workers);
        assert_eq!(st.active_workers + avail_aps, total_shared_aps);
        assert_eq!(sched.total_worker_count(), st.active_workers);

        // Yield running vCPUs back to halted.
        for (ap_idx, key) in running_keys {
            sched.yield_vcpu(ap_idx, key, YieldOutcome::Halted { deadline_tsc: None });
            assert_eq!(
                sched.pick_next(ap_idx, now + 50),
                PickDecision::Sleep { alarm: None }
            );
        }

        // Simulate prompt finish / cancel / drop releasing compute_demand and regrowing pool.
        sched.release_compute_demand(req);
        assert_eq!(sched.pending_compute_demand(), 0);
        assert_eq!(sched.pending_dedicated_demand(), 0);

        let regrow = sched.pool_grow_count(9, avail_aps);
        for j in 0..regrow {
            let idx = sched.add_worker(200 + j as u32).unwrap();
            assert_eq!(
                sched.pick_next(idx, now + 60),
                PickDecision::Sleep { alarm: None }
            );
            active_ap_slots.push(idx);
            avail_aps -= 1;
        }
        assert_eq!(sched.active_worker_count(), 9);
        assert_eq!(avail_aps, total_shared_aps - 9);
    }

    assert_eq!(sched.pending_compute_demand(), 0);
    assert_eq!(sched.pending_dedicated_demand(), 0);
    assert_eq!(sched.active_worker_count(), 9);
    assert_eq!(sched.total_worker_count(), 9);
}
